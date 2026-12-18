from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from einops import rearrange
from jaxtyping import Float
from pytorch_lightning import LightningModule
from pytorch_lightning.loggers.logger import Logger
from pytorch_lightning.utilities import rank_zero_only
from torch import nn, optim
import numpy as np
import json
import os
from tqdm import tqdm

from ..dataset.data_module import get_data_shim
from ..dataset.types import BatchedExample
from ..dataset import DatasetCfg
from ..evaluation.metrics import compute_lpips, compute_psnr, compute_ssim
from ..global_cfg import get_cfg
from ..loss import Loss
from ..misc.benchmarker import Benchmarker
from ..misc.image_io import prep_image, save_image
from ..misc.step_tracker import StepTracker
from ..visualization.annotation import add_label
from ..visualization.layout import add_border, hcat, vcat
from .decoder.decoder import Decoder
from .encoder import Encoder
from .ply_export import save_gaussian_ply


@dataclass
class OptimizerCfg:
    lr: float
    lr_monodepth: float
    weight_decay: float


@dataclass
class TestCfg:
    output_path: Path
    compute_scores: bool
    eval_time_skip_steps: int
    save_image: bool
    save_gt_image: bool
    save_input_images: bool
    save_gaussian: bool
    save_bitstream: bool


@dataclass
class TrainCfg:
    print_log_every_n_steps: int
    eval_model_every_n_val: int
    eval_data_length: int
    eval_time_skip_steps: int
    eval_save_model: bool
    l1_loss: bool
    train_ignore_large_loss: float
    intermediate_loss_weight: float


class ModelWrapper(LightningModule):
    logger: Optional[Logger]
    encoder: nn.Module
    decoder: Decoder
    losses: nn.ModuleList
    optimizer_cfg: OptimizerCfg
    test_cfg: TestCfg
    train_cfg: TrainCfg
    step_tracker: StepTracker | None
    eval_data_cfg: Optional[DatasetCfg | None]

    def __init__(
        self,
        optimizer_cfg: OptimizerCfg,
        test_cfg: TestCfg,
        train_cfg: TrainCfg,
        encoder: Encoder,
        decoder: Decoder,
        losses: list[Loss],
        step_tracker: StepTracker | None,
        eval_data_cfg: Optional[DatasetCfg | None] = None,
    ) -> None:
        super().__init__()
        self.optimizer_cfg = optimizer_cfg
        self.test_cfg = test_cfg
        self.train_cfg = train_cfg
        self.step_tracker = step_tracker
        self.eval_data_cfg = eval_data_cfg

        # Set up the model.
        self.encoder = encoder
        self.decoder = decoder
        self.data_shim = get_data_shim(self.encoder)
        self.losses = nn.ModuleList(losses)

        # This is used for testing.
        self.benchmarker = Benchmarker()
        self.eval_cnt = 0

        if self.test_cfg.compute_scores:
            self.test_step_outputs = {}
            self.time_skip_steps_dict = {"compress": 0, "decompress": 0, "render": 0}

    def training_step(self, batch, batch_idx):
        batch: BatchedExample = self.data_shim(batch)
        _, _, _, h, w = batch["target"]["image"].shape

        # Run the model.
        result = self.encoder(
            batch["context"], 
            renderer=self.decoder,
        )

        assert isinstance(result, dict)

        self.log("loss/rate", result["rate"])

        for idx, rate in enumerate(result["rate_list"]):
            self.log(f"train/rate_stage_{idx+1}", rate)

        # Compute and log loss.
        total_loss = result["rate_loss"]

        for idx, gaussians in enumerate(result["gaussians_list"]):
            output = self.decoder.forward(
                gaussians,
                batch["target"]["extrinsics"],
                batch["target"]["intrinsics"],
                batch["target"]["near"],
                batch["target"]["far"],
                (h, w),
                depth_mode=None,
            )

            for loss_fn in self.losses:
                if loss_fn.name == "mse":
                    loss = loss_fn.forward(
                        output.color,
                        batch["target"]["image"],
                        l1_loss=self.train_cfg.l1_loss,
                        clamp_large_error=self.train_cfg.train_ignore_large_loss,
                    )
                else:
                    loss = loss_fn.forward(
                        output.color,
                        batch["target"]["image"],
                        self.global_step,
                    )
                self.log(f"loss/{loss_fn.name}_stage_{idx+1}", loss)
                total_loss = total_loss + loss * self.train_cfg.intermediate_loss_weight ** (len(result["gaussians_list"]) - 1 - idx)

            # Compute metrics.
            if idx == len(result["gaussians_list"]) - 1:
                psnr = compute_psnr(
                    rearrange(batch["target"]["image"], "b v c h w -> (b v) c h w"),
                    rearrange(output.color, "b v c h w -> (b v) c h w"),
                )
                self.log("train/psnr", psnr.mean())

        self.log("loss/total", total_loss)

        if (
            self.global_rank == 0
            and self.global_step % self.train_cfg.print_log_every_n_steps == 0
        ):
            print(
                f"train step {self.global_step}; "
                f"scene = {[x[:20] for x in batch['scene']]}; "
                f"context = {batch['context']['index'].tolist()}; "
                f"bound = [{batch['context']['near'].detach().cpu().numpy().mean()} "
                f"{batch['context']['far'].detach().cpu().numpy().mean()}]; "
                f"loss = {total_loss:.6f} "
                f"#gaussians = {(gaussians.opacities > 1e-6).sum(dim=1).tolist()}",
            )
        self.log("info/near", batch["context"]["near"].detach().cpu().numpy().mean())
        self.log("info/far", batch["context"]["far"].detach().cpu().numpy().mean())
        self.log("info/global_step", self.global_step)  # hack for ckpt monitor

        # Tell the data loader processes about the current step.
        if self.step_tracker is not None:
            self.step_tracker.set_step(self.global_step)

        return total_loss

    def on_test_start(self):
        if hasattr(self.encoder, "update"):
            self.encoder.update()

    def test_step(self, batch, batch_idx):
        batch: BatchedExample = self.data_shim(batch)
        b, v, _, h, w = batch["target"]["image"].shape
        assert b == 1

        skip_timing = (
            self.test_cfg.compute_scores
            and batch_idx < self.test_cfg.eval_time_skip_steps
        )
        if skip_timing:
            self.time_skip_steps_dict["compress"] += 1
            self.time_skip_steps_dict["decompress"] += 1
            self.time_skip_steps_dict["render"] += v

        # save input views for visualization
        if self.test_cfg.save_input_images:
            (scene,) = batch["scene"]
            self.test_cfg.output_path = os.path.join(get_cfg()["output_dir"], "metrics")
            path = Path(get_cfg()["output_dir"])

            input_images = batch["context"]["image"][0]  # [V, 3, H, W]
            index = batch["context"]["index"][0]
            for idx, color in zip(index, input_images):
                save_image(color, path / "images" / scene / f"color/input_{idx:0>6}.png")

        if self.encoder.cfg.test_lmbda is not None:
            test_lmbda = self.encoder.cfg.test_lmbda
        else:
            assert isinstance(self.encoder.cfg.level, int) and 0 <= self.encoder.cfg.level <= 6, f"level must be a integer in range of [0, 6], current is {self.encoder.cfg.level}"
            low, high = torch.log(self.encoder.lmbda_range)
            test_lmbda = torch.exp(low + (high - low) * self.encoder.cfg.level / 6)

        # Render Gaussians.
        with self.benchmarker.time("compress"):
            bitstream = self.encoder.compress(
                batch["context"],
                renderer=self.decoder,
                lmbda=test_lmbda,
            )

        with self.benchmarker.time("decompress"):
            result = self.encoder.decompress(bitstream)
            
        gaussians = result["gaussians"]

        # save gaussians
        if self.test_cfg.save_gaussian:
            scene = batch["scene"][0]
            save_path = Path(get_cfg()['output_dir']) / 'gaussians' / (scene + '.ply')
            save_gaussian_ply(gaussians, batch, save_path, result["gaussian_image_shape"])

        (scene,) = batch["scene"]

        with self.benchmarker.time("render", num_calls=v):
            output = self.decoder.forward(
                gaussians,
                batch["target"]["extrinsics"],
                batch["target"]["intrinsics"],
                batch["target"]["near"],
                batch["target"]["far"],
                (h, w),
                depth_mode=None,
            )

        (scene,) = batch["scene"]
        self.test_cfg.output_path = os.path.join(get_cfg()["output_dir"], "metrics")
        path = Path(get_cfg()["output_dir"])

        rgb = output.color[0]
        rgb_gt = batch["target"]["image"][0]

        if self.test_cfg.save_image:
            for index, color in zip(batch["target"]["index"][0], rgb):
                save_image(color, path / "images" / scene / "color" / f"{int(index):06d}.png")

        if self.test_cfg.save_gt_image:
            for index, gt in zip(batch["target"]["index"][0], rgb_gt):
                save_image(gt, path / "images" / scene / "color" / f"{int(index):06d}_gt.png")

        if self.test_cfg.compute_scores:
            scores = {
                "rate": result["rate"],
                "psnr": compute_psnr(rgb_gt, rgb).mean().item(),
                "ssim": compute_ssim(rgb_gt, rgb).mean().item(),
                "lpips": compute_lpips(rgb_gt, rgb).mean().item(),
            }
            for name, value in scores.items():
                self.test_step_outputs.setdefault(name, []).append(value)

        if self.test_cfg.save_bitstream:
            bitstream_path = path / "bitstreams" / f"{scene}.bin"
            bitstream_path.parent.mkdir(parents=True, exist_ok=True)
            bitstream_path.write_bytes(bytes(bitstream))

    def on_test_end(self) -> None:
        out_dir = Path(self.test_cfg.output_path)
        saved_scores = {}
        if self.test_cfg.compute_scores:
            self.benchmarker.dump_memory(out_dir / "peak_memory.json")
            self.benchmarker.dump(out_dir / "benchmark.json")

            for metric_name, metric_scores in self.test_step_outputs.items():
                avg_scores = sum(metric_scores) / len(metric_scores)
                saved_scores[metric_name] = avg_scores
                print(metric_name, avg_scores)
                with (out_dir / f"scores_{metric_name}_all.json").open("w") as f:
                    json.dump(metric_scores, f)
                metric_scores.clear()

            for tag, times in self.benchmarker.execution_times.items():
                times = times[int(self.time_skip_steps_dict[tag]) :]
                saved_scores[tag] = [len(times), np.mean(times)]
                print(
                    f"{tag}: {len(times)} calls, avg. {np.mean(times)} seconds per call"
                )
                self.time_skip_steps_dict[tag] = 0

            with (out_dir / f"scores_all_avg.json").open("w") as f:
                json.dump(saved_scores, f)
            self.benchmarker.clear_history()
        else:
            self.benchmarker.dump(out_dir / "benchmark.json")
            self.benchmarker.dump_memory(out_dir / "peak_memory.json")
            self.benchmarker.summarize()

    @rank_zero_only
    def validation_step(self, batch, batch_idx):
        batch: BatchedExample = self.data_shim(batch)

        if self.global_rank == 0:
            print(
                f"validation step {self.global_step}; "
                f"scene = {[a[:20] for a in batch['scene']]}; "
                f"context = {batch['context']['index'].tolist()}"
            )

        # Render Gaussians.
        b, _, _, h, w = batch["target"]["image"].shape
        assert b == 1

        reconstructions = {}
        for rate_tag, lmbda in zip(("high", "low"), self.encoder.lmbda_range):
            result = self.encoder(
                batch["context"],
                renderer=self.decoder,
                lmbda=lmbda,
            )
            assert isinstance(result, dict)

            # assert len(result["gaussians_list"]) == 2
            if len(result["gaussians_list"]) == 1:
                first = result["gaussians_list"][0]
                result["gaussians_list"].append(first)
            stage_rgbs = []
            for gaussians in result["gaussians_list"]:
                rgb = self.decoder.forward(
                    gaussians,
                    batch["target"]["extrinsics"],
                    batch["target"]["intrinsics"],
                    batch["target"]["near"],
                    batch["target"]["far"],
                    (h, w),
                ).color[0]
                stage_rgbs.append(rgb)

            reconstructions[rate_tag] = {
                "stage1": stage_rgbs[0],
                "stage2": stage_rgbs[1],
            }

            self.log(f"val/rate_{rate_tag}", result["rate"])

            rgb_gt = batch["target"]["image"][0]
            self.log(
                f"val/psnr_{rate_tag}", compute_psnr(rgb_gt, stage_rgbs[1]).mean()
            )
            self.log(
                f"val/lpips_{rate_tag}", compute_lpips(rgb_gt, stage_rgbs[1]).mean()
            )
            self.log(
                f"val/ssim_{rate_tag}", compute_ssim(rgb_gt, stage_rgbs[1]).mean()
            )

        # Show both Gaussian stages at each rate point.
        comparison_columns = [
            add_label(vcat(*batch["context"]["image"][0]), "Context"),
            add_label(vcat(*rgb_gt), "Target (Ground Truth)"),
        ]
        for rate_tag in ("high", "low"):
            reconstruction = reconstructions[rate_tag]
            comparison_columns.append(
                add_label(
                    vcat(*reconstruction["stage1"]),
                    f"{rate_tag.capitalize()} Rate (Stage1)",
                )
            )
            comparison_columns.append(
                add_label(
                    vcat(*reconstruction["stage2"]),
                    f"{rate_tag.capitalize()} Rate (Stage2)",
                )
            )
        comparison = hcat(*comparison_columns)
        self.logger.log_image(
            "comparison",
            [prep_image(add_border(comparison))],
            step=self.global_step,
            caption=batch["scene"],
        )

    def on_validation_epoch_end(self) -> None:
        """hack to run the full validation"""
        torch.cuda.empty_cache()
        
        if (not self.trainer.sanity_checking) and (self.eval_data_cfg is not None):
            self.eval_cnt = self.eval_cnt + 1
            if self.eval_cnt % self.train_cfg.eval_model_every_n_val == 0:
                # backup current ckpt before running full test sets eval
                if self.train_cfg.eval_save_model:
                    ckpt_saved_path = (
                        self.trainer.checkpoint_callback.format_checkpoint_name(
                            dict(
                                epoch=self.trainer.current_epoch,
                                step=self.trainer.global_step,
                            )
                        )
                    )
                    backup_dir = str(
                        Path(ckpt_saved_path).parent.parent / "checkpoints_backups"
                    )
                    if self.global_rank == 0:
                        os.makedirs(backup_dir, exist_ok=True)
                    ckpt_saved_path = os.path.join(
                        backup_dir, os.path.basename(ckpt_saved_path)
                    )
                    # call save_checkpoint on ALL process as suggested by pytorch_lightning
                    self.trainer.save_checkpoint(
                        ckpt_saved_path,
                        weights_only=True,
                    )
                    if self.global_rank == 0:
                        print(f"backup model to {ckpt_saved_path}.")

                # run full test sets eval on rank=0 device
                self.run_full_test_sets_eval()

    @rank_zero_only
    def run_full_test_sets_eval(self) -> None:
        full_testsets = self.trainer.datamodule.test_dataloader(
            dataset_cfg=self.eval_data_cfg
        )

        for batch_idx, batch in tqdm(
            enumerate(full_testsets),
            total=min(len(full_testsets), self.train_cfg.eval_data_length),
        ):
            if batch_idx >= self.train_cfg.eval_data_length:
                break

            batch = self.data_shim(batch)
            batch = self.transfer_batch_to_device(batch, "cuda", dataloader_idx=0)

            rgb_gt = batch["target"]["image"][0]

            # Render Gaussians.
            b, v, _, h, w = batch["target"]["image"].shape
            assert b == 1

            for tag, lmbda in zip(["high", "low"], self.encoder.lmbda_range):
                result = self.encoder(
                    batch["context"],
                    renderer=self.decoder,
                    lmbda=lmbda,
                )

                assert isinstance(result, dict)
                self.log(f"test/rate_{tag}", result["rate"])

                output_high = self.decoder.forward(
                    result["gaussians"],
                    batch["target"]["extrinsics"],
                    batch["target"]["intrinsics"],
                    batch["target"]["near"],
                    batch["target"]["far"],
                    (h, w),
                )
                rgb = output_high.color[0]

                self.log(f"test/psnr_{tag}", compute_psnr(rgb_gt, rgb).mean().item())
                self.log(f"test/lpips_{tag}", compute_lpips(rgb_gt, rgb).mean().item())
                self.log(f"test/ssim_{tag}", compute_ssim(rgb_gt, rgb).mean().item())

    def configure_optimizers(self):
        if self.optimizer_cfg.lr_monodepth > 0:
            pretrained_params = []
            new_params = []

            for name, param in self.named_parameters():
                if not param.requires_grad:
                    continue

                if "pretrained" in name:
                    pretrained_params.append(param)
                else:
                    new_params.append(param)

            optimizer = torch.optim.AdamW(
                [
                    {
                        "params": pretrained_params,
                        "lr": self.optimizer_cfg.lr_monodepth,
                    },
                    {"params": new_params, "lr": self.optimizer_cfg.lr},
                ],
                weight_decay=self.optimizer_cfg.weight_decay,
            )

            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                [self.optimizer_cfg.lr_monodepth, self.optimizer_cfg.lr],
                self.trainer.max_steps + 10,
                pct_start=0.01,
                div_factor=1.0,
                final_div_factor=1e2,
                cycle_momentum=False,
                anneal_strategy="cos",
            )

        else:
            optimizer = optim.AdamW(
                self.parameters(),
                lr=self.optimizer_cfg.lr,
                weight_decay=self.optimizer_cfg.weight_decay,
            )

            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                self.optimizer_cfg.lr,
                self.trainer.max_steps + 10,
                pct_start=0.01,
                div_factor=1.0,
                final_div_factor=1e2,
                cycle_momentum=False,
                anneal_strategy="cos",
            )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
