#!/usr/bin/env sh

# NOTE: The original DL3DV Benchmark has inconsistent resolution levels for scene
# 07d9f9724ca854fae07cb4c57d7ea22bf667d5decd4058f547728922f909956b.
# scripts/dl3dv_benchmark.py handles it automatically: for --only_level 8,
# it downloads that scene's images_4 into images_8. No manual adjustment is needed.

# Before running: accept access conditions on both Hugging Face dataset pages.
# And run:
#   hf auth login

set -eu

# -----------------------------------------------------------------------------
# Step 1. Download DL3DV Benchmark for testing.
# --subset full: download all 140 benchmark scenes.
# --only_level 8: download images_8 and Nerfstudio transforms.json only.
# Raw data is saved under raw_dl3dv/benchmark/<hash>/nerfstudio/.
# -----------------------------------------------------------------------------
python scripts/dl3dv_benchmark.py \
    --odir raw_dl3dv/benchmark \
    --subset full \
    --only_level 8 \
    --workers 8

# -----------------------------------------------------------------------------
# Step 2. Convert Benchmark to test chunks and automatically create index.json.
# --output_dir is the dataset root; the converter appends test/ automatically.
# images_8 is checked against 270x480, matching dataset.ori_image_shape.
# -----------------------------------------------------------------------------
python scripts/convert_dl3dv.py \
    --stage test \
    --input_dir raw_dl3dv/benchmark \
    --output_dir dl3dv \
    --img_subdir images_8

# -----------------------------------------------------------------------------
# Step 3. Download DL3DV-480P for training.
# --workers controls concurrent downloads; reduce it if needed.
# -----------------------------------------------------------------------------
python scripts/dl3dv.py --odir raw_dl3dv/train --subset 1K --resolution 480P --file_type images+poses --workers 8
python scripts/dl3dv.py --odir raw_dl3dv/train --subset 2K --resolution 480P --file_type images+poses --workers 8
python scripts/dl3dv.py --odir raw_dl3dv/train --subset 3K --resolution 480P --file_type images+poses --workers 8
python scripts/dl3dv.py --odir raw_dl3dv/train --subset 4K --resolution 480P --file_type images+poses --workers 8
python scripts/dl3dv.py --odir raw_dl3dv/train --subset 5K --resolution 480P --file_type images+poses --workers 8
python scripts/dl3dv.py --odir raw_dl3dv/train --subset 6K --resolution 480P --file_type images+poses --workers 8
python scripts/dl3dv.py --odir raw_dl3dv/train --subset 7K --resolution 480P --file_type images+poses --workers 8
python scripts/dl3dv.py --odir raw_dl3dv/train --subset 8K --resolution 480P --file_type images+poses --workers 8
python scripts/dl3dv.py --odir raw_dl3dv/train --subset 9K --resolution 480P --file_type images+poses --workers 8
python scripts/dl3dv.py --odir raw_dl3dv/train --subset 10K --resolution 480P --file_type images+poses --workers 8
python scripts/dl3dv.py --odir raw_dl3dv/train --subset 11K --resolution 480P --file_type images+poses --workers 8

# -----------------------------------------------------------------------------
# Step 4. Convert all downloaded training batches and automatically create index.
# --test_scenes uses the index from Step 2 to exclude Benchmark scenes from train.
# -----------------------------------------------------------------------------
python scripts/convert_dl3dv.py \
    --stage train \
    --input_dir raw_dl3dv/train \
    --output_dir dl3dv \
    --img_subdir images_8 \
    --test_scenes dl3dv/test/index.json

# Result:
# dl3dv/train/000000.torch, ..., index.json
# dl3dv/test/000000.torch, ..., index.json