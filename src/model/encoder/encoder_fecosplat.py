import math, struct, zlib
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from compressai.ans import BufferedRansEncoder, RansDecoder
from compressai.entropy_models import EntropyBottleneck, GaussianConditional
from compressai.models.base import get_scale_table
from compressai.ops import quantize_ste
from torch import Tensor, nn

from ...dataset.shims.patch_shim import apply_patch_shim
from ...dataset.types import BatchedExample, DataShim
from .encoder import Encoder
from ..decoder import Decoder
from .modules.blocks import (
    LambdaEmbedding,
    CodecEncoder,
    CodecDecoder,
    HyperEncoder,
    HyperDecoder,
    PriorFusion,
    Adapter,
    Wrapper,
    PointTransformer,
    ConvNext
)


STREAM_HEADER = ">fI"  # lambda, camera stream length
CAMERA_STREAM_HEADER = ">III"  # number of views, image height, image width


@dataclass
class EncoderFeCoSplatCfg:
    name: Literal["fecosplat"]

    lmbda_range: list[float | int]
    test_lmbda: float | int | Tensor | None
    level: int
    codec_channels: int
    bottleneck_channels: int
    lowest_feature_resolution: int
    downsample_cost_volume: bool
    gaussian_upsample_factor: int

    sh_degree: int
    gaussian_scale_min: float
    gaussian_scale_max: float

    downscale_factor: int
    shim_patch_size: int

    local_mv_match: int
    mv_feature_extractor_type: str
    mv_feature_extractor_ckpt: str | None = None
    override_lmbda_range: bool = False
    activation_checkpointing: bool = False
    embed_dim: int = 128


class EncoderFeCoSplat(Encoder[EncoderFeCoSplatCfg]):
    def __init__(self, cfg: EncoderFeCoSplatCfg) -> None:
        super().__init__(cfg)

        self.lambda_embedding = LambdaEmbedding(cfg.embed_dim)
        self.encoder = CodecEncoder(
            cfg.codec_channels, 
            cfg.bottleneck_channels, 
            cfg.lowest_feature_resolution,
            cfg.downsample_cost_volume,
            cfg.mv_feature_extractor_type,
            cfg.mv_feature_extractor_ckpt,
            embed_dim=cfg.embed_dim,
        )
        self.decoder = CodecDecoder(
            cfg.codec_channels,
            cfg.bottleneck_channels,
            cfg.gaussian_upsample_factor,    
            cfg.sh_degree,
            cfg.gaussian_scale_min,
            cfg.gaussian_scale_max,
            embed_dim=cfg.embed_dim,
        )

        self.hyper_encoder = HyperEncoder(cfg.bottleneck_channels, embed_dim=cfg.embed_dim)
        self.hyper_decoder = HyperDecoder(cfg.bottleneck_channels, embed_dim=cfg.embed_dim)
        self.prior_fusion = PriorFusion(cfg.codec_channels, cfg.bottleneck_channels, embed_dim=cfg.embed_dim)
        context_channels = 2 * cfg.bottleneck_channels
        self.context_model = Wrapper(*[ConvNext(context_channels, context_channels, embed_dim=cfg.embed_dim) for _ in range(4)])
        self.adapter_in = nn.ModuleList([Adapter(cfg.bottleneck_channels, context_channels) for _ in range(4)])
        self.adapter_out = nn.ModuleList([Adapter(context_channels, 2 * cfg.bottleneck_channels) for _ in range(4)])
        
        self.entropy_bottleneck = EntropyBottleneck(cfg.bottleneck_channels)
        self.gaussian_conditional = GaussianConditional(None)
        self.masks = {}

        self.gaussian_state = nn.Parameter(torch.zeros(1, cfg.codec_channels, 1, 1))
        self.register_buffer("lmbda_range", torch.tensor(cfg.lmbda_range, dtype=torch.float32))
        self.register_load_state_dict_post_hook(self._override_lmbda_range)

        for module in self.modules():
            if isinstance(module, (Wrapper, PointTransformer)):
                module.activation_checkpointing = cfg.activation_checkpointing


    def _override_lmbda_range(self, module, incompatible_keys):
        # Apply the override after both pretrained and resumed checkpoint loads.
        if self.cfg.override_lmbda_range:
            self.lmbda_range.copy_(self.lmbda_range.new_tensor(self.cfg.lmbda_range))

    def process_lmbda(self, value, device) -> Tensor:
        if value is None:
            low, high = self.lmbda_range.to(device).log()
            value = torch.exp(low + (high - low) * torch.rand(1, device=device))
        elif not isinstance(value, Tensor):
            value = torch.tensor([float(value)], device=device)
        value = value.to(device=device, dtype=torch.float32).reshape(-1)
        if value.numel() != 1 or not torch.isfinite(value).all() or value.item() <= 0:
            raise ValueError("lmbda must be one finite positive scalar")
        return value


    def forward(self, context: dict, renderer: Decoder, lmbda: int | float | Tensor | None = None):
        b, v, _, h, w = context["image"].shape
        lmbda = self.process_lmbda(lmbda, context["image"].device)
        emb = self.lambda_embedding(lmbda)
        nn_matrix = self.compute_view_neighbor_indices(context["extrinsics"])

        state = self.gaussian_state.repeat(b * v, 1, h // 4, w // 4)
        rendered = None
        y_likelihoods_list, z_likelihoods_list = [], []
        y_q_likelihoods_list, z_q_likelihoods_list =  [], []
        rate_list, gaussians_list = [], []

        for idx in range(2):
            if idx > 0:
                with torch.autocast(device_type=y.device.type, enabled=False):
                    rendered = renderer(
                        gaussians, 
                        context["extrinsics"], 
                        context["intrinsics"],
                        context["near"], 
                        context["far"], 
                        (h, w)
                    ).color
                    
            y = self.encoder.forward(
                original=context["image"], 
                state=state,
                emb=emb,
                rendered=rendered, 
                extrinsics=context["extrinsics"],
                intrinsics=context["intrinsics"],
                near=context["near"],
                far=context["far"],
                nn_matrix=nn_matrix,
            )

            y_hat, y_likelihoods, z_likelihoods, y_q_likelihoods, z_q_likelihoods = self.entropy_forward(y, state, emb)
            
            gaussians, state = self.decoder.forward(
                y_hat=y_hat, 
                state=state, 
                emb=emb,
                extrinsics=context["extrinsics"],
                intrinsics=context["intrinsics"],
                near=context["near"],
                far=context["far"]
            )

            y_likelihoods_list.append(y_likelihoods)
            z_likelihoods_list.append(z_likelihoods)
            y_q_likelihoods_list.append(y_q_likelihoods)
            z_q_likelihoods_list.append(z_q_likelihoods)
            gaussians_list.append(gaussians)

            rate_list.append(
                sum(torch.log(x).sum() / -math.log(2) 
                for x in (y_q_likelihoods, z_q_likelihoods)) / 8192 / b
            )
            
        bits_q = sum(torch.log(x).sum() / -math.log(2) for x in y_q_likelihoods_list + z_q_likelihoods_list)
        bits = sum(torch.log(x).sum() / -math.log(2) for x in y_likelihoods_list + z_likelihoods_list)

        return {
            "rate": bits_q / 8192 / b,
            "rate_loss": lmbda.item() * bits / 8192 / b, 
            "rate_list": rate_list,
            "gaussians_list": gaussians_list, 
            "gaussians": gaussians_list[-1]
        }

    @torch.autocast("cuda", enabled=False)
    def entropy_forward(self, y: Tensor, state: Tensor, emb: Tensor):
        y, state, emb = y.float(), state.float(), emb.float()
        z = self.hyper_encoder(y, emb)
        z_hat, z_likelihoods = self.entropy_bottleneck(z)
        _, z_q_likelihoods = self.entropy_bottleneck(z, training=False)
        base = self.prior_fusion(self.hyper_decoder(z_hat, emb), state, emb)

        hats, means, scales = [], [], []
        for idx, mask in enumerate(self.get_mask_four_parts(y)):
            mean, scale = self.adapter_out[idx](
                self.context_model(self.adapter_in[idx](base), emb)
            ).chunk(2, 1)
            mean, scale = mean * mask, scale * mask

            part = quantize_ste(y * mask - mean) + mean
            base = base * (1 - mask) + part
            hats.append(part)
            means.append(mean)
            scales.append(scale)

        _, likelihoods = self.gaussian_conditional(y, sum(scales), sum(means))
        _, y_q_likelihoods = self.gaussian_conditional(y, sum(scales), sum(means), training=False)
        return sum(hats), likelihoods, z_likelihoods, y_q_likelihoods, z_q_likelihoods

    def entropy_compress(self, y: Tensor, state: Tensor, emb: Tensor):
        z = self.hyper_encoder(y, emb)
        z_strings = self.entropy_bottleneck.compress(z)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z.shape[-2:])
        base = self.prior_fusion(self.hyper_decoder(z_hat, emb), state, emb)
        symbols, indexes, hats = [], [], []
        for idx, mask in enumerate(self.get_mask_four_parts(y)):
            mean, scale = self.adapter_out[idx](
                self.context_model(self.adapter_in[idx](base), emb)
            ).chunk(2, 1)
            part = self.compress_group(y, scale, mean, mask, symbols, indexes)
            base = base * (1 - mask) + part
            hats.append(part)

        encoder = BufferedRansEncoder()
        encoder.encode_with_indexes(
            symbols, indexes, self.gaussian_conditional.quantized_cdf.tolist(),
            self.gaussian_conditional.cdf_length.reshape(-1).int().tolist(),
            self.gaussian_conditional.offset.reshape(-1).int().tolist(),
        )
        return sum(hats), encoder.flush(), z_strings

    def entropy_decompress(self, y_string: bytes, z_strings: list[bytes], ctx: Tensor, emb: Tensor):
        height, width = ctx.shape[-2:]
        z_size = (height // 8, width // 8)
        z_hat = self.entropy_bottleneck.decompress(z_strings, z_size)
        base = self.prior_fusion(self.hyper_decoder(z_hat, emb), ctx, emb)
        dummy = ctx.new_zeros(ctx.shape[0], self.cfg.bottleneck_channels, height // 2, width // 2)

        decoder = RansDecoder()
        decoder.set_stream(y_string)
        cdf = self.gaussian_conditional.quantized_cdf.tolist()
        lengths = self.gaussian_conditional.cdf_length.reshape(-1).int().tolist()
        offsets = self.gaussian_conditional.offset.reshape(-1).int().tolist()
        hats = []
        for idx, mask in enumerate(self.get_mask_four_parts(dummy)):
            mean, scale = self.adapter_out[idx](
                self.context_model(self.adapter_in[idx](base), emb)
            ).chunk(2, 1)
            part = self.decompress_group(scale, mean, mask, decoder, cdf, lengths, offsets)
            base = base * (1 - mask) + part
            hats.append(part)
        return sum(hats)

    def get_mask_four_parts(self, y: Tensor):
        b, c, h, w = y.shape
        key = f"{b}_{c}_{h}_{w}_{y.device}"
        if key not in self.masks:
            patterns = (((1.,0),(0,0)), ((0,1.),(0,0)), ((0,0),(1.,0)), ((0,0),(0,1.)))
            unit = torch.ones(b, c//4, h, w, device=y.device)
            m0, m1, m2, m3 = [torch.tensor(p, device=y.device).repeat((h+1)//2,(w+1)//2)[:h,:w][None,None] for p in patterns]
            self.masks[key] = [
                torch.cat((unit * m0, unit * m1, unit * m2, unit * m3), 1),
                torch.cat((unit * m3, unit * m2, unit * m1, unit * m0), 1),
                torch.cat((unit * m2, unit * m3, unit * m0, unit * m1), 1),
                torch.cat((unit * m1, unit * m0, unit * m3, unit * m2), 1),
            ]
        return self.masks[key]

    @staticmethod
    def squeeze_mask(x: Tensor, mask: Tensor) -> Tensor:
        x0, x1 = x.chunk(2, 1)
        m0, m1 = mask.chunk(2, 1)
        return x0 * m0 + x1 * m1

    @staticmethod
    def unsqueeze_mask(x: Tensor, mask: Tensor) -> Tensor:
        m0, m1 = mask.chunk(2, 1)
        return torch.cat((x * m0, x * m1), 1)

    def compress_group(self, latent, scales, means, mask, symbols, indexes):
        latent, scales, means = [self.squeeze_mask(x, mask) for x in (latent, scales, means)]
        index = self.gaussian_conditional.build_indexes(scales)
        symbol = self.gaussian_conditional.quantize(latent, "symbols", means)
        symbols.extend(symbol.reshape(-1).tolist())
        indexes.extend(index.reshape(-1).tolist())
        return self.unsqueeze_mask(symbol + means, mask)

    def decompress_group(self, scales, means, mask, decoder, cdf, lengths, offsets):
        scales, means = self.squeeze_mask(scales,mask), self.squeeze_mask(means,mask)
        indexes = self.gaussian_conditional.build_indexes(scales)
        symbols = decoder.decode_stream(indexes.reshape(-1).tolist(), cdf, lengths, offsets)
        symbols = torch.tensor(symbols, device=scales.device, dtype=scales.dtype).reshape(scales.shape)
        return self.unsqueeze_mask(symbols + means, mask)

    def compute_view_neighbor_indices(self, extrinsics: Tensor):
        views = extrinsics.shape[1]
        if views <= 3:
            return None
        with torch.no_grad():
            distances = torch.cdist(extrinsics[:,:,:3,-1].float(),extrinsics[:,:,:3,-1].float())
            return torch.argsort(distances)[:,:,:self.cfg.local_mv_match+1]

    def compress(self, context: dict, renderer: Decoder, lmbda: int | float | Tensor | None = None) -> bytes:
        b, v, _, h, w = context["image"].shape
        if b != 1:
            raise ValueError("compress currently requires batch_size=1")
        lmbda = self.process_lmbda(lmbda, context["image"].device)
        emb = self.lambda_embedding(lmbda)
        nn_matrix = self.compute_view_neighbor_indices(context["extrinsics"])

        state = self.gaussian_state.repeat(
            b * v,
            1,
            h // 4,
            w // 4,
        )
        rendered = None
        y_streams, z_streams = [], []

        for idx in range(2):
            if idx > 0:
                with torch.autocast(device_type=state.device.type, enabled=False):
                    rendered = renderer(
                        gaussians,
                        context["extrinsics"],
                        context["intrinsics"],
                        context["near"],
                        context["far"],
                        (h, w),
                    ).color

            y = self.encoder.forward(
                original=context["image"],
                state=state,
                emb=emb,
                rendered=rendered,
                extrinsics=context["extrinsics"],
                intrinsics=context["intrinsics"],
                near=context["near"],
                far=context["far"],
                nn_matrix=nn_matrix,
            )
            y_hat, y_string, z_string = self.entropy_compress(
                y,
                state,
                emb,
            )
            y_streams.append(y_string)
            z_streams.append(z_string)

            if idx == 1:
                break

            gaussians, state = self.decoder.forward(
                y_hat,
                state=state,
                emb=emb,
                extrinsics=context["extrinsics"],
                intrinsics=context["intrinsics"],
                near=context["near"],
                far=context["far"]
            )
            

        camera = self.encode_camera_stream(context)
        parts = [
            struct.pack(STREAM_HEADER, lmbda.item(), len(camera)),
            camera,
        ]
        for stream in y_streams:
            parts.extend((struct.pack(">I", len(stream)), stream))
        for group in z_streams:
            for stream in group:
                parts.extend((struct.pack(">I", len(stream)), stream))
        return b"".join(parts)

    def decompress(self, bitstream: bytes) -> dict:
        header_size = struct.calcsize(STREAM_HEADER)
        if len(bitstream) < header_size:
            raise ValueError("truncated stream header")
        lmbda, camera_size = struct.unpack(STREAM_HEADER, bitstream[:header_size])
        pos = header_size
        if pos + camera_size > len(bitstream):
            raise ValueError("truncated camera stream")
        camera = bitstream[pos:pos + camera_size]
        pos += camera_size
        context = self.decode_camera_stream(camera)
        v, h, w = context["shape"]

        def read_stream():
            nonlocal pos
            if pos+4 > len(bitstream): 
                raise ValueError("truncated stream length")
            size = struct.unpack(">I",bitstream[pos:pos+4])[0]
            pos += 4
            if pos + size > len(bitstream): 
                raise ValueError("truncated entropy stream")
            value = bitstream[pos:pos+size]
            pos += size
            return value

        y_streams = [read_stream() for _ in range(2)]
        z_streams = [[read_stream() for _ in range(v)] for _ in range(2)]
        if pos != len(bitstream):
            raise ValueError("unexpected trailing bytes in stream")

        emb = self.lambda_embedding(self.process_lmbda(lmbda, next(self.parameters()).device))
        state = self.gaussian_state.repeat(
            v,
            1,
            h // 4,
            w // 4,
        )
        for idx in range(2):
            y_hat=self.entropy_decompress(y_streams[idx], z_streams[idx], state, emb)
            if idx == 0:
                state = self.decoder.decode_state(y_hat, state, emb)
            else:
                gaussians, state = self.decoder.forward(
                    y_hat=y_hat,
                    state=state,
                    emb=emb,
                    extrinsics=context["extrinsics"],
                    intrinsics=context["intrinsics"],
                    near=context["near"],
                    far=context["far"],
                )
        gaussian_image_shape = (
            state.shape[-2] * self.cfg.gaussian_upsample_factor,
            state.shape[-1] * self.cfg.gaussian_upsample_factor,
        )
        return {
            "gaussians": gaussians,
            "gaussian_image_shape": gaussian_image_shape,
            "rate": len(bitstream) / 1024,
        }

    
    @staticmethod
    def encode_camera_stream(context: dict) -> bytes:
        b, v, _, h, w = context["image"].shape
        if b != 1 or min(v, h, w) <= 0:
            raise ValueError("camera encoding requires one sample with positive dimensions")
        intrinsics = context["intrinsics"][0].detach().cpu().float().numpy()
        extrinsics = context["extrinsics"][0].detach().cpu().float().numpy()
        near = context["near"][0].detach().cpu().float().numpy()
        far = context["far"][0].detach().cpu().float().numpy()

        if intrinsics.shape != (v, 3, 3) or extrinsics.shape != (v, 4, 4):
            raise ValueError("camera matrices must have shapes [1, v, 3, 3] and [1, v, 4, 4]")
        if near.shape != (v,) or far.shape != (v,):
            raise ValueError("near and far must have shape [1, v]")

        canonical_intrinsics = np.zeros_like(intrinsics)
        canonical_intrinsics[:, 0, 0] = intrinsics[:, 0, 0]
        canonical_intrinsics[:, 1, 1] = intrinsics[:, 1, 1]
        canonical_intrinsics[:, 0, 2] = intrinsics[:, 0, 2]
        canonical_intrinsics[:, 1, 2] = intrinsics[:, 1, 2]
        canonical_intrinsics[:, 2, 2] = 1.0
        if not np.array_equal(intrinsics, canonical_intrinsics):
            raise ValueError("camera encoding supports only fx, fy, cx, cy intrinsics")
        intrinsics = np.stack(
            (intrinsics[:, 0, 0], intrinsics[:, 1, 1],
             intrinsics[:, 0, 2], intrinsics[:, 1, 2]),
            axis=1,
        )

        homogeneous_row = np.array((0.0, 0.0, 0.0, 1.0), dtype=np.float32)
        # Dataset poses are obtained via a floating-point 4x4 inverse, which
        # can leave round-off in the homogeneous row. Only the top 3x4 is
        # serialized; the decoder restores the exact canonical last row.
        if not np.allclose(
            extrinsics[:, 3, :], homogeneous_row, rtol=0.0, atol=1e-6
        ):
            raise ValueError(
                "camera extrinsics must have homogeneous last row [0, 0, 0, 1] "
                f"within atol=1e-6; got {extrinsics[:, 3, :].tolist()}"
            )
        extrinsics = extrinsics[:, :3, :]

        near = np.ascontiguousarray(near, dtype="<f4")
        far = np.ascontiguousarray(far, dtype="<f4")
        payload = b"".join(
            np.ascontiguousarray(array, dtype="<f4").tobytes()
            for array in (intrinsics, extrinsics, near, far)
        )
        header = struct.pack(CAMERA_STREAM_HEADER, v, h, w)
        return header + zlib.compress(payload, level=9)

    def decode_camera_stream(self, stream: bytes):
        device = next(self.parameters()).device
        header_size = struct.calcsize(CAMERA_STREAM_HEADER)

        if len(stream) < header_size:
            raise ValueError("truncated camera stream header")
        v, h, w = struct.unpack(
            CAMERA_STREAM_HEADER, stream[:header_size]
        )
        if min(v, h, w) <= 0:
            raise ValueError("camera stream dimensions must be positive")
        try:
            payload = zlib.decompress(stream[header_size:])
        except zlib.error as error:
            raise ValueError("invalid camera stream payload") from error

        intrinsics_count = v * 4
        extrinsics_count = v * 12
        expected_size = 4 * (intrinsics_count + extrinsics_count + 2 * v)
        if len(payload) != expected_size:
            raise ValueError("camera stream payload has an invalid size")

        values = np.frombuffer(payload, dtype="<f4").copy()
        offset = 0
        intrinsics_values = values[offset:offset + intrinsics_count]
        offset += intrinsics_count
        intrinsics = np.zeros((v, 3, 3), dtype=np.float32)
        intrinsics[:, 0, 0] = intrinsics_values[0::4]
        intrinsics[:, 1, 1] = intrinsics_values[1::4]
        intrinsics[:, 0, 2] = intrinsics_values[2::4]
        intrinsics[:, 1, 2] = intrinsics_values[3::4]
        intrinsics[:, 2, 2] = 1.0

        extrinsics_values = values[offset:offset + extrinsics_count]
        offset += extrinsics_count
        extrinsics = np.zeros((v, 4, 4), dtype=np.float32)
        extrinsics[:, :3, :] = extrinsics_values.reshape(v, 3, 4)
        extrinsics[:, 3, 3] = 1.0

        near = values[offset:offset + v]
        offset += v
        far = values[offset:offset + v]
        arrays = {"intrinsics": intrinsics, "extrinsics": extrinsics, "near": near, "far": far}

        result = {
            key: torch.from_numpy(array).to(device=device, dtype=torch.float32).unsqueeze(0)
            for key, array in arrays.items()
        }
        result["shape"] = (v, h, w)
        return result

    def update(self, scale_table=None, force=False, update_quantiles=False):
        scale_table=get_scale_table() if scale_table is None else scale_table
        updated=False
        for module in self.modules():
            if isinstance(module,EntropyBottleneck):
                updated |= module.update(force=force, update_quantiles=update_quantiles)
            elif isinstance(module,GaussianConditional):
                updated |= module.update_scale_table(scale_table, force=force)
        return updated

    def get_data_shim(self) -> DataShim:
        def shim(batch: BatchedExample) -> BatchedExample:
            return apply_patch_shim(
                batch,
                patch_size=self.cfg.shim_patch_size * self.cfg.downscale_factor
            )
        return shim
