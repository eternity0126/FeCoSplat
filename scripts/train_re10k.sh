# To resume training, add: checkpointing.resume=true output_dir=<original_output_dir> logger.id=<wandb_run_id>
# To switch from wandb to swanlab, add: logger.backend=swanlab
# The following models can be trained on 4 x 4090 (24GB each).

export CUDA_VISIBLE_DEVICES=0,1,2,3


# FeCoSplat-S
python -m src.main +experiment=re10k_fecosplat \
data_loader.train.batch_size=2 \
dataset.test_chunk_interval=10 \
trainer.max_steps=300000 \
model.encoder.lmbda_range=[1e-5,5e-3] \
model.encoder.codec_channels=128 \
model.encoder.mv_feature_extractor_type=vits \
trainer.strategy=ddp_find_unused_parameters_true \
trainer.precision=bf16-mixed \
output_dir=checkpoints/fecosplat_small_re10k


# FeCoSplat-B
python -m src.main +experiment=re10k_fecosplat \
data_loader.train.batch_size=2 \
dataset.test_chunk_interval=10 \
trainer.max_steps=300000 \
model.encoder.lmbda_range=[1e-5,5e-3] \
model.encoder.codec_channels=128 \
model.encoder.mv_feature_extractor_type=codecsplat \
trainer.strategy=ddp_find_unused_parameters_true \
trainer.precision=bf16-mixed \
output_dir=checkpoints/fecosplat_base_re10k


# FeCoSplat-L
python -m src.main +experiment=re10k_fecosplat \
data_loader.train.batch_size=2 \
dataset.test_chunk_interval=10 \
trainer.max_steps=300000 \
model.encoder.lmbda_range=[1e-5,5e-3] \
model.encoder.codec_channels=384 \
model.encoder.mv_feature_extractor_type=codecsplat \
trainer.strategy=ddp_find_unused_parameters_true \
trainer.precision=bf16-mixed \
output_dir=checkpoints/fecosplat_large_re10k
