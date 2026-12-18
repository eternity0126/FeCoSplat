import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import CNNEncoder
from .mv_transformer import (
    MultiViewFeatureTransformer,
    batch_features_camera_parameters,
)
from .matching import warp_with_pose_depth_candidates
from .utils import mv_feature_add_position
from .ldm_unet.unet import UNetModel, AttentionBlock
from einops import rearrange
from .dinov2.dinov2 import DINOv2

class MultiViewEncoder(nn.Module):
    def __init__(
        self,
        num_scales=1,
        feature_channels=128,
        lowest_feature_resolution=8,
        num_head=1,
        ffn_dim_expansion=4,
        num_transformer_layers=6,
        num_depth_candidates=128,
        vit_type="vits",
        unet_channels=128,
        unet_channel_mult=[1, 1, 1],
        unet_num_res_blocks=1,
        unet_attn_resolutions=[4],
        grid_sample_disable_cudnn=False,
        local_mv_match=2,
        downsample_cost_volume=False,
        **kwargs,
    ):
        super(MultiViewEncoder, self).__init__()

        # CNN
        self.feature_channels = feature_channels
        self.num_scales = num_scales
        self.lowest_feature_resolution = lowest_feature_resolution
        self.local_mv_match = local_mv_match
        self.downsample_cost_volume = downsample_cost_volume

        # monocular backbones: final
        self.vit_type = vit_type

        # cost volume
        self.num_depth_candidates = num_depth_candidates

        # upsampler
        vit_feature_channel_dict = {"vits": 384, "vitb": 768, "vitl": 1024}

        vit_feature_channel = vit_feature_channel_dict[vit_type]

        # CNN
        self.backbone = CNNEncoder(
            output_dim=feature_channels,
            num_output_scales=num_scales,
            lowest_scale=lowest_feature_resolution,
            return_all_scales=True,
        )

        # Transformer
        self.transformer = MultiViewFeatureTransformer(
            num_layers=num_transformer_layers,
            d_model=feature_channels,
            nhead=num_head,
            ffn_dim_expansion=ffn_dim_expansion,
        )

        # monodepth
        self.pretrained = DINOv2(vit_type)
        del self.pretrained.mask_token  # unused

        # UNet regressor
        self.regressor = nn.ModuleList()
        self.regressor_residual = nn.ModuleList()

        for i in range(self.num_scales):
            curr_depth_candidates = num_depth_candidates // (4**i)
            cnn_feature_channels = 128 - (32 * i)
            mv_transformer_feature_channels = 128 // (2**i)

            mono_feature_channels = vit_feature_channel // (2**i)

            # concat(cost volume, cnn feature, mv feature, mono feature)
            in_channels = (
                curr_depth_candidates
                + cnn_feature_channels
                + mv_transformer_feature_channels
                + mono_feature_channels
            )

            # unet channels
            channels = unet_channels // (2**i)

            # unet channel mult & unet_attn_resolutions
            if i > 0:
                unet_channel_mult = unet_channel_mult + [1]
                unet_attn_resolutions = [x * 2 for x in unet_attn_resolutions]

            # unet
            modules = [
                nn.Conv2d(in_channels, channels, 3, 1, 1),
                nn.GroupNorm(8, channels),
                nn.GELU(),
            ]

            modules.append(
                UNetModel(
                    image_size=None,
                    in_channels=channels,
                    model_channels=channels,
                    out_channels=channels,
                    num_res_blocks=unet_num_res_blocks,
                    attention_resolutions=unet_attn_resolutions,
                    channel_mult=unet_channel_mult,
                    num_head_channels=32,
                    dims=2,
                    postnorm=False,
                    num_frames=2,
                    use_cross_view_self_attn=True,
                )
            )

            modules.append(nn.Conv2d(channels, channels, 3, 1, 1))

            self.regressor.append(nn.Sequential(*modules))
            self.regressor_residual.append(nn.Conv2d(in_channels, channels, 1))

        self.grid_sample_disable_cudnn = grid_sample_disable_cudnn

    def normalize_images(self, images):
        """Normalize image to match the pretrained UniMatch model.
        images: (B, V, C, H, W)
        """
        shape = [*[1] * (images.dim() - 3), 3, 1, 1]
        mean = torch.tensor([0.485, 0.456, 0.406]).reshape(*shape).to(images.device)
        std = torch.tensor([0.229, 0.224, 0.225]).reshape(*shape).to(images.device)

        return (images - mean) / std

    def extract_feature(self, images):
        # images: [B, V, C, H, W]
        concat = rearrange(images, "b v c h w -> (b v) c h w")
        # list of [BV, C, H, W], resolution from high to low
        features = self.backbone(concat)
        # reverse: resolution from low to high
        features = features[::-1]

        return features

    def forward(
        self,
        images,
        near=None,
        far=None,
        extrinsics=None,
        intrinsics=None,
        nn_matrix=None,
        attn_splits_list=[2],
    ):
        # first normalize images
        images = self.normalize_images(images)
        b, v, _, ori_h, ori_w = images.shape

        # update the num_views in unet attention, useful for random input views
        set_num_views(self.regressor, num_views=v)

        # NOTE: in this codebase, intrinsics are normalized by image width and height
        # in unimatch's codebase: https://github.com/autonomousvision/unimatch, no normalization
        intrinsics = intrinsics.clone()
        intrinsics[:, :, 0] *= ori_w
        intrinsics[:, :, 1] *= ori_h

        # max_depth, min_depth: [B, V] -> [BV]
        max_depth = 1. / near
        min_depth = 1. / far
        max_depth = max_depth.view(-1)
        min_depth = min_depth.view(-1)

        # use the lowest resolution
        features_cnn = self.extract_feature(images)[0]

        # mv transformer features
        # add position to features
        attn_splits = attn_splits_list[0]

        # [BV, C, H, W]
        features_cnn_pos = mv_feature_add_position(
            features_cnn, attn_splits, self.feature_channels
        )

        # list of [B, C, H, W]
        features_list = list(
            torch.unbind(
                rearrange(features_cnn_pos, "(b v) c h w -> b v c h w", b=b, v=v), dim=1
            )
        )

        features_list_mv = self.transformer(
            features_list,
            attn_num_splits=attn_splits,
            nn_matrix=nn_matrix,
        )

        features_mv = rearrange(
            torch.stack(features_list_mv, dim=1), "b v c h w -> (b v) c h w"
        )  # [BV, C, H, W]

        # mono feature
        ori_h, ori_w = images.shape[-2:]
        resize_h, resize_w = ori_h // 14 * 14, ori_w // 14 * 14
        concat = rearrange(images, "b v c h w -> (b v) c h w")
        concat = F.interpolate(concat, (resize_h, resize_w), mode="bilinear", align_corners=True)

        # get last features
        features_mono = self.pretrained.get_intermediate_layers(
            concat, [11], return_class_token=False
        )[0]

        features_mono = (
            features_mono
            .reshape(concat.shape[0], resize_h // 14, resize_w // 14, -1)
            .permute(0, 3, 1, 2)
            .contiguous()
        )

        # resize to cnn feature resolution
        features_mono = F.interpolate(
            features_mono,
            (ori_h // self.lowest_feature_resolution, ori_w // self.lowest_feature_resolution),
            mode="bilinear",
            align_corners=True,
        )

        # scale intrinsics
        intrinsics_curr = intrinsics.clone()  # [B, V, 3, 3]
        intrinsics_curr[:, :, :2] = intrinsics_curr[:, :, :2] / self.lowest_feature_resolution

        # build cost volumn
        # Only the cost-volume branch uses the lower-resolution features. Keep
        # features_mv unchanged because the regressor still operates at the
        # original feature resolution.
        cost_volume_features = features_mv
        if self.downsample_cost_volume:
            cost_volume_features = F.interpolate(
                features_mv,
                scale_factor=0.5,
                mode="bilinear",
                align_corners=True,
            )
            intrinsics_curr[:, :, :2] = intrinsics_curr[:, :, :2] / 2

        # list of [B, C, H, W]
        features_mv_curr = list(
            torch.unbind(
                rearrange(
                    cost_volume_features,
                    "(b v) c h w -> b v c h w",
                    b=b,
                    v=v,
                ),
                dim=1,
            )
        )

        intrinsics_curr = list(torch.unbind(intrinsics_curr, dim=1))  # list of [B, 3, 3]
        extrinsics_curr = list(torch.unbind(extrinsics, dim=1))  # list of [B, 4, 4]

        # ref: [BV, C, H, W], [BV, 3, 3], [BV, 4, 4]
        # tgt: [BV, V-1, C, H, W], [BV, V-1, 3, 3], [BV, V-1, 4, 4]
        (
            ref_features,
            ref_intrinsics,
            ref_extrinsics,
            tgt_features,
            tgt_intrinsics,
            tgt_extrinsics,
        ) = batch_features_camera_parameters(
            features_mv_curr,
            intrinsics_curr,
            extrinsics_curr,
            nn_matrix=nn_matrix,
        )

        b_new, _, c, h, w = tgt_features.size()

        # relative pose
        # extrinsics: c2w
        pose_curr = torch.matmul(
            tgt_extrinsics.inverse(), ref_extrinsics.unsqueeze(1)
        )  # [BV, V-1, 4, 4]

        num_depth_candidates = self.num_depth_candidates

        # generate depth candidates
        # min_depth, max_depth: [BV]
        linear_space = (
            torch.linspace(0, 1, num_depth_candidates)
            .type_as(features_cnn)
            .view(1, num_depth_candidates, 1, 1)
        )  # [1, D, 1, 1]

        depth_candidates = min_depth.view(-1, 1, 1, 1) + linear_space * (
            max_depth - min_depth
        ).view(
            -1, 1, 1, 1
        )  # [BV, D, 1, 1]

        # [BV*(V-1), D, H, W]
        depth_candidates_curr = (
            depth_candidates.unsqueeze(1)
            .repeat(1, tgt_features.size(1), 1, h, w)
            .view(-1, num_depth_candidates, h, w)
        )


        intrinsics_input = torch.stack(intrinsics_curr, dim=1).view(
            -1, 3, 3
        )  # [BV, 3, 3]
        intrinsics_input = intrinsics_input.unsqueeze(1).repeat(
            1, tgt_features.size(1), 1, 1
        )  # [BV, V-1, 3, 3]

        warped_tgt_features = warp_with_pose_depth_candidates(
            rearrange(tgt_features, "b v ... -> (b v) ..."),
            rearrange(intrinsics_input, "b v ... -> (b v) ..."),
            rearrange(pose_curr, "b v ... -> (b v) ..."),
            1.0 / depth_candidates_curr,  # convert inverse/log depth to depth
            grid_sample_disable_cudnn=self.grid_sample_disable_cudnn,
        )  # [BV*(V-1), C, D, H, W]

        # ref: [BV, C, H, W]
        # warped: [BV*(V-1), C, D, H, W] -> [BV, V-1, C, D, H, W]
        warped_tgt_features = rearrange(
            warped_tgt_features,
            "(b v) ... -> b v ...",
            b=b_new,
            v=tgt_features.size(1),
        )
        # [BV, V-1, D, H, W] -> [BV, D, H, W]
        # average cross other views
        cost_volume = (
            (ref_features.unsqueeze(-3).unsqueeze(1) * warped_tgt_features).sum(2)
            / (c**0.5)
        ).mean(1)

        if self.downsample_cost_volume:
            cost_volume = F.interpolate(
                cost_volume,
                size=features_mv.shape[-2:],
                mode="bilinear",
                align_corners=True,
            )

        # regressor
        concat = torch.cat(
            (cost_volume, features_cnn, features_mv, features_mono), dim=1
        )

        return self.regressor[0](concat) + self.regressor_residual[0](concat)


def set_num_views(module, num_views):
    if isinstance(module, AttentionBlock):
        module.attention.n_frames = num_views
    elif (
        isinstance(module, nn.ModuleList)
        or isinstance(module, nn.Sequential)
        or isinstance(module, nn.Module)
    ):
        for submodule in module.children():
            set_num_views(submodule, num_views)
