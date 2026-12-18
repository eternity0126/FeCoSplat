import torch
from torch import nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint
from einops import rearrange
import math, pointops
import torch.nn.functional as F
from .mv_modules.mv_encoder import MultiViewEncoder
from .mv_modules.codecsplat import CodecSplatEncoder
from functools import partial
from ....geometry.projection import get_world_rays, sample_image_grid
from ...gaussians import Gaussians, build_covariance


class LambdaEmbedding(nn.Module):
    def __init__(self, embed_dim: int = 128):
        super().__init__()
        self.embed_dim = embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), 
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, lmbda: Tensor) -> Tensor:
        return self.mlp(self.timestep_embedding(torch.log(lmbda), self.embed_dim))

    def timestep_embedding(self, t: Tensor, dim: int) -> Tensor:
        half = dim // 2
        exponent = -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        angles = t[:, None].float() * torch.exp(exponent)[None]
        embedding = torch.cat((torch.sin(angles), torch.cos(angles)), dim=-1)
        return F.pad(embedding, (0, dim % 2))

class Adapter(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(in_ch, (in_ch + out_ch) // 2, 1),
            nn.GELU(),
            nn.Conv2d((in_ch + out_ch) // 2, (in_ch + out_ch) // 2, 5, padding=2, groups=(in_ch + out_ch) // 2),
            nn.GELU(),
            nn.Conv2d((in_ch + out_ch) // 2, out_ch, 1),
        )
        self.branch2 = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x: Tensor):
        return self.branch1(x) + self.branch2(x)

class Downsample(nn.Conv2d):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__(in_ch, out_ch, kernel_size=2, stride=2)


class Upsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 1, padding: int = 0):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch * 4, kernel_size=kernel_size, padding=padding),
            nn.PixelShuffle(2),
        )

    def forward(self, x: Tensor):
        out = self.conv(x)
        return out

class Wrapper(nn.Module):
    def __init__(self, *args, activation_checkpointing: bool = False):
        super().__init__()
        self.activation_checkpointing = activation_checkpointing
        
        self.blocks = nn.ModuleList([
            *args,
        ])
        
    def forward(self, x: Tensor, emb: Tensor | None = None):
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            return checkpoint(self._forward, x, emb, use_reentrant=False)
        return self._forward(x, emb)

    def _forward(self, x: Tensor, emb: Tensor | None = None):
        for block in self.blocks:
            if hasattr(block, 'adaLN_modulation'):
                x = block(x, emb=emb)
            else:
                x = block(x)
        return x


class GatedFFN(nn.Module):
    def __init__(self, channels: int, ratio: int = 2):
        super().__init__()

        hidden = channels * ratio
        self.fc1 = nn.Conv2d(channels, hidden * 2, kernel_size=1)
        self.act = nn.GELU()
        self.conv = nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, groups=hidden)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: Tensor):
        x1, x2 = torch.chunk(self.fc1(x), 2, dim=1)
        x = self.fc2(self.act(x1) * self.conv(x2))
        return x


class LayerNorm(nn.Module):
    def __init__(self, in_channels: int, eps: float = 1e-6, elementwise_affine: bool = False):
        super().__init__()
        self.norm = nn.LayerNorm(in_channels, eps=eps, elementwise_affine=elementwise_affine)

    def forward(self, x: Tensor):
        x = x.permute(0, 2, 3, 1).contiguous()  # b, h, w, codec_channels
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2).contiguous()  # b, codec_channels, h, w
        return x


class ConvNext(nn.Module):
    def __init__(
        self, 
        in_channels: int,
        out_channels: int, 
        ratio: int = 2,
        embed_dim: int = 128,
    ):  
        super().__init__()

        self.adapter = nn.Identity() if in_channels == out_channels else \
            nn.Conv2d(in_channels, out_channels, 1, 1, 0)

        channels = out_channels
        self.depthconv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.ffn = GatedFFN(channels, ratio=ratio)

        # layer norm
        self.norm = LayerNorm(channels)
        
        # AdaLN
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(embed_dim, out_features=channels * 3),
        )

        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
            
    def forward(self, x: Tensor, emb: Tensor):
        shift, scale, gamma = self.adaLN_modulation(emb).unsqueeze(-1).unsqueeze(-1).chunk(3, dim=1)
        x = self.adapter(x)
        res = x
        x = self.depthconv(x)
        x = self.norm(x)
        x = x * (1 + scale) + shift
        x = self.ffn(x)
        x = x * gamma + res
        return x


class KNNAttention(nn.Module):
    def __init__(
        self,
        channels,
        knn_samples=16,
        num_heads=1,
        proj_channels=None,
    ):
        super().__init__()
        self.proj_channels = proj_channels
        self.knn_samples = knn_samples
        self.num_heads = num_heads
        assert self.num_heads == 1

        if self.proj_channels is not None:
            self.qkv = nn.Linear(channels, self.proj_channels * 3, bias=False)
            self.proj = nn.Linear(self.proj_channels, channels)
        else:
            self.qkv = nn.Linear(channels, channels * 3, bias=False)
            self.proj = nn.Linear(channels, channels)

    def forward(self, pxo, knn_idx=None):
        # [N, 3], [N, C], [B]
        p, x, o = pxo
        c = self.proj_channels if self.proj_channels is not None else x.size(1)

        assert c % self.num_heads == 0
        head_dim = c // self.num_heads
        scale_factor = head_dim**-0.5

        qkv = self.qkv(x)
        x_q, x_k, x_v = torch.chunk(qkv, chunks=3, dim=-1)

        # [N, K, C], [N, K]
        x_k, idx = pointops.knn_query_and_group(
            x_k.contiguous(),
            p,
            o,
            new_xyz=p,
            new_offset=o,
            idx=knn_idx,
            nsample=self.knn_samples,
            with_xyz=False,
        )
        x_v, _ = pointops.knn_query_and_group(
            x_v.contiguous(),
            p,
            o,
            new_xyz=p,
            new_offset=o,
            idx=idx,
            nsample=self.knn_samples,
            with_xyz=False,
        )

        scores = (
            torch.matmul(x_q.unsqueeze(1), x_k.permute(0, 2, 1))
            * scale_factor
        )
        out = torch.matmul(torch.softmax(scores, dim=2), x_v).squeeze(1)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, channels):
        super().__init__()
        expansion = 4
        self.fc1 = nn.Linear(channels, channels * expansion)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(channels * expansion, channels)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        return self.fc2(x)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        channels,
        knn_samples=16,
        num_heads=1,
        attn_proj_channels=None,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = KNNAttention(
            channels,
            knn_samples=knn_samples,
            num_heads=num_heads,
            proj_channels=attn_proj_channels,
        )
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = MLP(channels)

    def forward(self, pxo, knn_idx=None):
        p, x, o = pxo
        x = x + self.attn((p, self.norm1(x), o), knn_idx=knn_idx)
        return x + self.mlp(self.norm2(x))


class PointTransformer(nn.Module):
    def __init__(
        self,
        channels,
        knn_samples: int = 16,
        num_blocks: int = 6,
        num_heads: int = 1,
        attn_proj_channels: int = 64,
        activation_checkpointing: bool = False,
    ):
        super().__init__()

        self.activation_checkpointing = activation_checkpointing
        self.knn_samples = knn_samples

        self.blocks = nn.ModuleList()
        for _ in range(num_blocks):
            self.blocks.append(
                TransformerBlock(
                    channels,
                    knn_samples=knn_samples,
                    num_heads=num_heads,
                    attn_proj_channels=attn_proj_channels,
                )
            )

    def compute_knn(self, p, o):
        knn_idx, _ = pointops.knn_query(self.knn_samples, p, o, p, o)
        return knn_idx

    def pt_forward(
        self,
        pxo,
    ):
        p, x, o = pxo
        knn_idx = self.compute_knn(p, o)

        for blk in self.blocks:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                # Keep KNN lookup outside checkpointing and reuse its indices.
                # Passing blk directly avoids capturing a changing loop variable.
                x = checkpoint(blk, (p, x, o), knn_idx=knn_idx, use_reentrant=False)
            else:
                x = blk((p, x, o), knn_idx=knn_idx)

        return x

    def _world_points(
        self,
        depth: Tensor,
        extrinsics: Tensor,
        intrinsics: Tensor,
    ) -> Tensor:
        batch, views, height, width = depth.shape
        xy_ray, _ = sample_image_grid((height, width), depth.device)
        xy_ray = rearrange(xy_ray, "h w xy -> (h w) () xy")
        coordinates = xy_ray.unsqueeze(0).unsqueeze(0).repeat(
            batch,
            views,
            1,
            1,
            1,
        )
        depth = rearrange(depth, "b v h w -> b v (h w) () ()")
        extrinsics = extrinsics.unsqueeze(2).unsqueeze(2)
        intrinsics = intrinsics.unsqueeze(2).unsqueeze(2)
        origins, directions = get_world_rays(
            coordinates,
            extrinsics,
            intrinsics,
        )
        point_cloud = origins + directions * depth
        return rearrange(
            point_cloud,
            "b v h w c -> (b v h w) c",
        ).contiguous()

    def forward(
        self,
        feature: Tensor,
        depth: Tensor,
        extrinsics: Tensor,
        intrinsics: Tensor,
        near: Tensor,
        far: Tensor,
    ) -> Tensor:
        batch, views = extrinsics.shape[:2]
        if feature.shape[0] != batch * views:
            raise ValueError("feature and camera batch/view dimensions do not match")
        if intrinsics.shape[:2] != (batch, views):
            raise ValueError("intrinsics and extrinsics must have matching B and V")
        if near is None or far is None:
            raise ValueError("near and far are required by SpatialPointTransformer")

        h, w = feature.shape[-2:]
        if depth.shape[-2:] != (h, w):
            depth = F.interpolate(depth, (h, w), mode="bilinear", align_corners=True)
        
        with torch.no_grad():
            point_cloud = self._world_points(
                depth,
                extrinsics.detach().float(),
                intrinsics.detach().float(),
            )

        input_feature = rearrange(
            feature,
            "(b v) c h w -> (b v h w) c",
            b=batch,
            v=views,
        )
        points_per_batch = views * h * w
        offset = (
            torch.arange(
                1,
                batch + 1,
                device=feature.device,
                dtype=torch.int64,
            )
            * points_per_batch
        )

        pt_output = self.pt_forward(
            (point_cloud, input_feature, offset),
        )
        output = input_feature + pt_output
        return rearrange(
            output,
            "(b v h w) c -> (b v) c h w",
            b=batch,
            v=views,
            h=h,
            w=w,
        )

class CodecEncoder(nn.Module):
    def __init__(
        self, 
        codec_channels: int, 
        bottleneck_channels: int, 
        lowest_feature_resolution: int, 
        downsample_cost_volume: bool,
        mv_feature_extractor_type: str, 
        mv_feature_extractor_ckpt: str | None = None,
        embed_dim: int = 128,
    ):
        super().__init__()

        channels = codec_channels

        block = partial(ConvNext, embed_dim=embed_dim)

        self.mv_feature_extractor_ckpt = mv_feature_extractor_ckpt
        if mv_feature_extractor_type == "vits":
            self.mv_feature_extractor = MultiViewEncoder(
                num_scales=1,
                lowest_feature_resolution=lowest_feature_resolution,
                vit_type="vits",
                num_depth_candidates=128, 
                unet_channels=128,
                downsample_cost_volume=downsample_cost_volume
            )

            self.adapter = Wrapper(
                nn.Identity() if codec_channels == 128 else nn.Conv2d(128, codec_channels, 1)
            )
        elif mv_feature_extractor_type == "codecsplat":
            self.mv_feature_extractor = CodecSplatEncoder(
                lowest_feature_resolution=lowest_feature_resolution,
            )
            self.adapter = Wrapper(
                nn.PixelUnshuffle(4),
                block(64 * 4 ** 2, channels),
                block(channels, channels),
                block(channels, channels),
            )
        else:
            raise NotImplementedError()
        
        self.feedback_feature_extractor = Wrapper(
            nn.PixelUnshuffle(4),
            block(6 * 4 ** 2, channels), 
            block(channels, channels), 
            block(channels, channels),
        )

        self.g_a = Wrapper(
            block(2 * channels, channels), 
            block(channels, channels), 
            block(channels, channels),
            nn.Conv2d(channels, bottleneck_channels, 3, 2, 1),
        )

    def forward(
        self, 
        original: Tensor, 
        state: Tensor, 
        emb: Tensor, 
        rendered: Tensor | None = None, 
        extrinsics: Tensor | None = None,
        intrinsics: Tensor | None = None,
        near: Tensor | None = None,
        far: Tensor | None = None,
        nn_matrix: Tensor | None = None,
    ) -> Tensor:
        if rendered is None:
            mv_feature = self.mv_feature_extractor.forward(
                original, 
                near=near,
                far=far,
                intrinsics=intrinsics,
                extrinsics=extrinsics,
                nn_matrix=nn_matrix,
            )
            feature = self.adapter(mv_feature, emb)
        else:
            feature = self.feedback_feature_extractor(
                rearrange(
                    torch.cat((original, rendered), dim=2), 
                    "b v c h w -> (b v) c h w"
                ), emb)

        return self.g_a(torch.cat((feature, state), dim=1), emb)

    def load_pretrained_modules(self) -> None:
        if isinstance(self.mv_feature_extractor, CodecSplatEncoder):
            self.mv_feature_extractor.load_pretrained_modules(self.mv_feature_extractor_ckpt)
            return

        ckpt_path = self.mv_feature_extractor_ckpt or "pretrained/depthsplat-gs-small-re10k-256x256-view2-cfeab6b1.pth"
        state = torch.load(ckpt_path, map_location="cpu")
        if "state_dict" in state:
            prefix = "encoder.depth_predictor."
            state = {k.removeprefix(prefix): v for k, v in state["state_dict"].items()
                     if k.startswith(prefix)}
        elif "model" in state:
            state = state["model"]
        else:
            raise ValueError(f"Unsupported DepthSplat checkpoint: {ckpt_path}")

        mapped = {k: v for k, v in state.items() if "depth_head" not in k and "upsampler" not in k}
        self.mv_feature_extractor.load_state_dict(mapped, strict=True)
        
class CodecDecoder(nn.Module):
    def __init__(
        self, 
        codec_channels: int, 
        bottleneck_channels: int, 
        gaussian_upsample_factor: int,
        sh_degree: int,
        gaussian_scale_min: float | int,
        gaussian_scale_max: float | int,
        embed_dim: int = 128,
    ):
        super().__init__()

        channels = codec_channels
        block = partial(ConvNext, embed_dim=embed_dim)
        self.d_sh = (sh_degree + 1) ** 2
        self.gaussian_scale_min = gaussian_scale_min
        self.gaussian_scale_max = gaussian_scale_max
        num_parameters = 1 + 2 + 3 + 4 + 3 * self.d_sh

        self.g_s = Wrapper(
            Upsample(bottleneck_channels, channels), 
            block(channels, channels), 
            block(channels, channels), 
            block(channels, channels), 
        )
        self.update = Wrapper(
            block(2 * channels, channels), 
            block(channels, channels), 
            block(channels, channels), 
        )

        self.predictor = PointTransformer(channels)

        self.depth_head = Wrapper(
            block(channels, channels), 
            block(channels, channels), 
            block(channels, channels), 
            nn.Conv2d(channels, channels * gaussian_upsample_factor ** 2, 1),
            nn.PixelShuffle(gaussian_upsample_factor),
            nn.Conv2d(channels, channels, 3, 1, 1, padding_mode="replicate"), 
            nn.GELU(),
            nn.Conv2d(channels, 1, 3, 1, 1, padding_mode="replicate"),
            nn.Sigmoid()
        )
        self.gaussian_head = Wrapper(
            nn.Conv2d(channels, channels * gaussian_upsample_factor ** 2, 1),
            nn.PixelShuffle(gaussian_upsample_factor),
            nn.Conv2d(channels, channels, 3, 1, 1, padding_mode="replicate"), 
            nn.GELU(),
            nn.Conv2d(channels, num_parameters, 3, 1, 1, padding_mode="replicate")
        )
                

    def decode_state(self, y_hat: Tensor, state: Tensor, emb: Tensor) -> Tensor:
        decoded = self.g_s(y_hat, emb)
        return self.update(torch.cat((decoded, state), 1), emb)

    def forward(
        self,
        y_hat: Tensor,
        state: Tensor,
        emb: Tensor,
        extrinsics: Tensor | None = None,
        intrinsics: Tensor | None = None,
        near: Tensor | None = None,
        far: Tensor | None = None,
    ):
        state = self.decode_state(y_hat, state, emb)

        depth_norm = self.depth_head(state, emb)
        b, v = extrinsics.shape[:2]
        h, w = depth_norm.shape[-2:]

        with torch.autocast(device_type="cuda", enabled=False):
            inv_min, inv_max = 1. / far, 1. / near
            inverse_depth = inv_min.reshape(-1, 1, 1, 1) + depth_norm * (inv_max - inv_min).reshape(-1, 1, 1, 1)
            depth = inverse_depth.reciprocal().reshape(b, v, h, w)
        
        refine_feature = self.predictor.forward(
            state,
            depth,
            extrinsics,
            intrinsics,
            near,
            far,
        )
        gaussian_feature = self.gaussian_head(refine_feature, emb)

        with torch.autocast(device_type="cuda", enabled=False):
            parameters = rearrange(gaussian_feature.float(), 
                "(b v) c h w -> b v (h w) c", b=b, v=v
            )    
            
            opacity, offset = parameters[..., 0].sigmoid(), parameters[..., 1:3].sigmoid()
            scales, rotations, sh = parameters[..., 3:].split((3, 4, 3 * self.d_sh), dim=-1)
            scales = F.softplus(scales - 4).clamp(self.gaussian_scale_min, self.gaussian_scale_max)
            rotations = rotations / (rotations.norm(dim=-1,keepdim=True) + 1e-8)
            sh = rearrange(sh,"... (xyz d) -> ... xyz d",xyz=3)
            covariance = build_covariance(scales, rotations)
            c2w_rotations = extrinsics[..., :3, :3].unsqueeze(2)
            covariance = c2w_rotations @ covariance @ c2w_rotations.transpose(-1,-2)

            grid, _ = sample_image_grid((h, w), parameters.device)
            grid = rearrange(grid, "h w xy -> () () (h w) xy")
            grid = grid + (offset - .5) / torch.tensor((w, h), device=parameters.device)
            origins, directions = get_world_rays(grid, extrinsics.unsqueeze(2), intrinsics.unsqueeze(2))
            means = origins + directions * rearrange(depth, "b v h w -> b v (h w) ()")

            return Gaussians(
                means=rearrange(means,"b v n d -> b (v n) d"),
                covariances=rearrange(covariance,"b v n i j -> b (v n) i j"),
                harmonics=rearrange(sh,"b v n xyz d -> b (v n) xyz d"),
                opacities=rearrange(opacity,"b v n -> b (v n)"),
                scales=rearrange(scales,"b v n d -> b (v n) d"),
                rotations=rearrange(rotations,"b v n d -> b (v n) d"),
            ), state

class HyperEncoder(nn.Module):
    def __init__(self, bottleneck_channels: int, embed_dim: int = 128):
        super().__init__()
        block = partial(ConvNext, embed_dim=embed_dim)

        self.h_a = Wrapper(
            Downsample(bottleneck_channels, bottleneck_channels), 
            block(bottleneck_channels, bottleneck_channels), 
            Downsample(bottleneck_channels, bottleneck_channels)
        )

    def forward(self, x: Tensor, emb: Tensor):
        return self.h_a(x, emb)

class HyperDecoder(nn.Module):
    def __init__(self, bottleneck_channels: int, embed_dim: int = 128):
        super().__init__()
        block = partial(ConvNext, embed_dim=embed_dim)

        self.h_s = Wrapper(
            Upsample(bottleneck_channels, bottleneck_channels), 
            block(bottleneck_channels, bottleneck_channels), 
            Upsample(bottleneck_channels, bottleneck_channels)
        )

    def forward(self, x: Tensor, emb: Tensor):
        return self.h_s(x, emb)

class PriorFusion(nn.Module):
    def __init__(self, codec_channels: int, bottleneck_channels: int, embed_dim: int = 128):
        super().__init__()
        block = partial(ConvNext, embed_dim=embed_dim)

        self.ctx_adapter = Wrapper(
            Downsample(codec_channels, codec_channels), 
        )
        self.fusion = Wrapper(
            block(codec_channels + bottleneck_channels, codec_channels), 
            nn.Conv2d(codec_channels, bottleneck_channels, 1)
        )

    def forward(self, hyper: Tensor, state: Tensor, emb: Tensor):
        adapted_ctx = self.ctx_adapter(state, emb)
        return self.fusion(
            torch.cat((hyper, adapted_ctx), 1),
            emb,
        )
