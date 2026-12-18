# Evaluation on RE10K 2-view 256x256
# Note: This script contains commands for all model variants. Run or comment out blocks as needed.

# FeCoSplat-S
for level in 0 1 2 3 4 5 6
do
    python -m src.main +experiment=re10k_fecosplat \
    mode=test \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.index_path=assets/evaluation_index_re10k.json \
    model.encoder.level=${level} \
    model.encoder.mv_feature_extractor_type=vits \
    model.encoder.codec_channels=128 \
    output_dir=results/re10k/fecosplat-small/${level} \
    checkpointing.pretrained_model=pretrained/fecosplat-small-re10k-256x256-view2.pth
done

# FeCoSplat-B
for level in 0 1 2 3 4 5 6
do
    python -m src.main +experiment=re10k_fecosplat \
    mode=test \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.index_path=assets/evaluation_index_re10k.json \
    model.encoder.level=${level} \
    model.encoder.mv_feature_extractor_type=codecsplat \
    model.encoder.codec_channels=128 \
    output_dir=results/re10k/fecosplat-base/${level} \
    checkpointing.pretrained_model=pretrained/fecosplat-base-re10k-256x256-view2.pth
done

# FeCoSplat-L
for level in 0 1 2 3 4 5 6
do
    python -m src.main +experiment=re10k_fecosplat \
    mode=test \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.index_path=assets/evaluation_index_re10k.json \
    model.encoder.level=${level} \
    model.encoder.mv_feature_extractor_type=codecsplat \
    model.encoder.codec_channels=384 \
    output_dir=results/re10k/fecosplat-large/${level} \
    checkpointing.pretrained_model=pretrained/fecosplat-large-re10k-256x256-view2.pth
done