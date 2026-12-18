# Evaluation on DL3DV 8-view 256x448

# FeCoSplat-S
for level in 0 1 2 3 4 5 6
do
    python -m src.main +experiment=dl3dv_fecosplat \
    mode=test \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.index_path=assets/dl3dv_start_0_distance_40_ctx_8v_tgt_8v.json \
    model.encoder.level=${level} \
    model.encoder.mv_feature_extractor_type=vits \
    model.encoder.codec_channels=128 \
    output_dir=results/dl3dv/fecosplat-small/${level} \
    checkpointing.pretrained_model=pretrained/fecosplat-small-dl3dv-256x448-view8.pth
done

# FeCoSplat-B
for level in 0 1 2 3 4 5 6
do
    python -m src.main +experiment=dl3dv_fecosplat \
    mode=test \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.index_path=assets/dl3dv_start_0_distance_40_ctx_8v_tgt_8v.json \
    model.encoder.level=${level} \
    model.encoder.mv_feature_extractor_type=codecsplat \
    model.encoder.codec_channels=128 \
    model.encoder.lowest_feature_resolution=8 \
    output_dir=results/dl3dv/fecosplat-base/${level} \
    checkpointing.pretrained_model=pretrained/fecosplat-base-dl3dv-256x448-view8.pth
done

# FeCoSplat-L
for level in 0 1 2 3 4 5 6
do
    python -m src.main +experiment=dl3dv_fecosplat \
    mode=test \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.index_path=assets/dl3dv_start_0_distance_40_ctx_8v_tgt_8v.json \
    model.encoder.level=${level} \
    model.encoder.mv_feature_extractor_type=codecsplat \
    model.encoder.codec_channels=384 \
    model.encoder.lowest_feature_resolution=8 \
    output_dir=results/dl3dv/fecosplat-large/${level} \
    checkpointing.pretrained_model=pretrained/fecosplat-large-dl3dv-256x448-view8.pth
done



# Zero-shot generalization

# DL3DV 2-view 256x448
for level in 0 1 2 3 4 5 6
do
    python -m src.main +experiment=dl3dv_fecosplat \
    mode=test \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.index_path=assets/dl3dv_start_0_distance_10_ctx_2v_tgt_4v.json \
    model.encoder.level=${level} \
    model.encoder.mv_feature_extractor_type=codecsplat \
    model.encoder.lowest_feature_resolution=8 \
    output_dir=results/dl3dv/fecosplat-base-2ctx-4tgt/${level} \
    checkpointing.pretrained_model=pretrained/fecosplat-base-dl3dv-256x448-view8.pth
done

# DL3DV 16-view 256x448
for level in 0 1 2 3 4 5 6
do
    python -m src.main +experiment=dl3dv_fecosplat \
    mode=test \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.index_path=assets/dl3dv_start_0_distance_80_ctx_16v_tgt_16v.json \
    model.encoder.level=${level} \
    model.encoder.mv_feature_extractor_type=codecsplat \
    model.encoder.lowest_feature_resolution=8 \
    output_dir=results/dl3dv/fecosplat-base-16ctx-16tgt/${level} \
    checkpointing.pretrained_model=pretrained/fecosplat-base-dl3dv-256x448-view8.pth
done

# DL3DV 32-view 256x448
for level in 0 1 2 3 4 5 6
do
    python -m src.main +experiment=dl3dv_fecosplat \
    mode=test \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.index_path=assets/dl3dv_start_0_distance_160_ctx_32v_tgt_24v.json \
    model.encoder.level=${level} \
    model.encoder.mv_feature_extractor_type=codecsplat \
    model.encoder.lowest_feature_resolution=8 \
    output_dir=results/dl3dv/fecosplat-base-32ctx-24tgt/${level} \
    checkpointing.pretrained_model=pretrained/fecosplat-base-dl3dv-256x448-view8.pth
done


# DL3DV 8-view 256x256
for level in 0 1 2 3 4 5 6
do
    python -m src.main +experiment=dl3dv_fecosplat \
    mode=test \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.index_path=assets/dl3dv_start_0_distance_40_ctx_8v_tgt_8v.json \
    dataset.image_shape=[256,256] \
    model.encoder.level=${level} \
    model.encoder.mv_feature_extractor_type=codecsplat \
    model.encoder.lowest_feature_resolution=8 \
    output_dir=results/dl3dv/fecosplat-base-8ctx-8tgt-256x256/${level} \
    checkpointing.pretrained_model=pretrained/fecosplat-base-dl3dv-256x448-view8.pth
done

# RE10K 8-view 256x448
for level in 0 1 2 3 4 5 6
do
    python -m src.main +experiment=dl3dv_fecosplat \
    mode=test \
    dataset=re10k \
    dataset.roots=[datasets/re10k] \
    dataset/view_sampler=evaluation \
    dataset.view_sampler.index_path=assets/re10k_start_0_distance_200_ctx_8v_tgt_8v.json \
    dataset.image_shape=[256,448] \
    dataset.near=0.5 \
    dataset.far=100.0 \
    model.encoder.level=${level} \
    model.encoder.mv_feature_extractor_type=codecsplat \
    model.encoder.lowest_feature_resolution=8 \
    output_dir=results/re10k/fecosplat-base-8ctx-8tgt/${level} \
    checkpointing.pretrained_model=pretrained/fecosplat-base-dl3dv-256x448-view8.pth
done
