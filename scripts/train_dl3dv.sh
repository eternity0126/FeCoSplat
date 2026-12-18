# To resume training, add: checkpointing.resume=true output_dir=<original_output_dir> logger.id=<wandb_run_id>
# To switch from wandb to swanlab, add: logger.backend=swanlab
# The following models can be trained on 4 x L40S (48GB each), or 4 x 4090 (24GB each) when enabling checkpointing.

export CUDA_VISIBLE_DEVICES=0,1,2,3


# FeCoSplat-S
python -m src.main +experiment=dl3dv_fecosplat \
data_loader.train.batch_size=1 \
dataset.view_sampler.num_context_views=8 \
dataset.view_sampler.num_target_views=6 \
dataset.view_sampler.min_distance_between_context_views=24 \
dataset.view_sampler.max_distance_between_context_views=45 \
dataset.view_sampler.initial_min_distance_between_context_views=20 \
dataset.view_sampler.initial_max_distance_between_context_views=30 \
dataset.image_shape=[256,448] \
trainer.max_steps=300000 \
model.encoder.lmbda_range=[1e-5,5e-4] \
model.encoder.codec_channels=128 \
model.encoder.lowest_feature_resolution=4 \
model.encoder.mv_feature_extractor_type=vits \
trainer.strategy=ddp_find_unused_parameters_true \
trainer.precision=bf16-mixed \
output_dir=checkpoints/fecosplat_small_dl3dv


# FeCoSplat-B
python -m src.main +experiment=dl3dv_fecosplat \
data_loader.train.batch_size=1 \
dataset.view_sampler.num_context_views=8 \
dataset.view_sampler.num_target_views=6 \
dataset.view_sampler.min_distance_between_context_views=24 \
dataset.view_sampler.max_distance_between_context_views=45 \
dataset.view_sampler.initial_min_distance_between_context_views=20 \
dataset.view_sampler.initial_max_distance_between_context_views=30 \
dataset.image_shape=[256,448] \
trainer.max_steps=300000 \
model.encoder.lmbda_range=[1e-5,5e-4] \
model.encoder.codec_channels=128 \
model.encoder.lowest_feature_resolution=8 \
model.encoder.mv_feature_extractor_type=codecsplat \
trainer.strategy=ddp_find_unused_parameters_true \
trainer.precision=bf16-mixed \
output_dir=checkpoints/fecosplat_base_dl3dv


# FeCoSplat-L
python -m src.main +experiment=dl3dv_fecosplat \
data_loader.train.batch_size=1 \
dataset.view_sampler.num_context_views=8 \
dataset.view_sampler.num_target_views=6 \
dataset.view_sampler.min_distance_between_context_views=24 \
dataset.view_sampler.max_distance_between_context_views=45 \
dataset.view_sampler.initial_min_distance_between_context_views=20 \
dataset.view_sampler.initial_max_distance_between_context_views=30 \
dataset.image_shape=[256,448] \
trainer.max_steps=300000 \
model.encoder.lmbda_range=[1e-5,5e-4] \
model.encoder.codec_channels=384 \
model.encoder.lowest_feature_resolution=8 \
model.encoder.mv_feature_extractor_type=codecsplat \
trainer.strategy=ddp_find_unused_parameters_true \
trainer.precision=bf16-mixed \
output_dir=checkpoints/fecosplat_large_dl3dv
