<div align="center">

# FeCoSplat: Feedback-Guided Compression for Feed-Forward 3D Gaussian Splatting

### ICLR 2027

<p align="center">
  <a href="https://eternity0126.github.io">Yuxuan Li</a><sup>1</sup>,
  <a href="https://yihangchen-ee.github.io/">Yihang Chen</a><sup>1,2</sup>,
  <a href="https://orcid.org/0000-0002-9570-155X">Yufeng Zhang</a><sup>1</sup>,
  <a href="https://jianfei-cai.github.io/">Jianfei Cai</a><sup>2</sup>,
  <a href="https://weiyaolin.github.io/">Weiyao Lin</a><sup>1</sup>
  <br>
  <sup>1</sup> Shanghai Jiao Tong University &nbsp;&nbsp;
  <sup>2</sup> Monash University
</p>

<p align="center">
  <a href="https://eternity0126.github.io/project/fecosplat/"><img src="https://img.shields.io/badge/Project-Page-2563EB?logo=githubpages&logoColor=white" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2609.33330"><img src="https://img.shields.io/badge/arXiv-2609.33330-B31B1B?logo=arxiv&logoColor=white" alt="arXiv 2609.33330"></a>
  <a href="https://github.com/eternity0126/FeCoSplat"><img src="https://img.shields.io/badge/GitHub-Code-181717?logo=github&logoColor=white" alt="GitHub Code"></a>
  <a href="https://huggingface.co/eternity0126/FeCoSplat"><img src="https://img.shields.io/badge/🤗Hugging Face-Models-FFD21E" alt="Hugging Face Models"></a>
</p>

Official PyTorch implementation of **FeCoSplat: Feedback-Guided Compression for Feed-Forward 3D Gaussian Splatting**.

</div>

## 🔍 Overview

![FeCoSplat Framework](figures/framework.png)

FeCoSplat compresses multi-view images into a compact bitstream, enabling a lightweight decoder to reconstruct a 3D Gaussian scene. Compression proceeds in two stages:

- **Stage I: Multi-View Feature Compression.** Encodes geometry-aware multi-view features to form an initial Gaussian representation at the sender.
- **Stage II: Feedback-Guided Feature Compression.** Uses renderings of the initial representation as feedback to encode complementary information that refines the reconstruction.

An **implicit Gaussian state** accumulates decoded features across both stages. At the receiver, the first stage only updates this state; the final Gaussian representation is generated after the second stage, avoiding intermediate Gaussian reconstruction and rendering.

By combining compact feature coding with lightweight reconstruction, FeCoSplat reduces transmission costs and receiver-side computation.

<a id="installation"></a>

## 🛠️ Installation

```bash
conda create -n fecosplat python=3.10 -y
conda activate fecosplat

pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# Install pointops (kNN)
cd src/model/encoder/pointops && python setup.py install && cd ../../../..
```

<a id="model-zoo"></a>

## 🧩 Model Zoo

| Model | Dataset | Training Resolution | Training Views | Sender Params (M) | Receiver Params (M) |
|:---|:---:|:---:|:---:|:---:|:---:|
| [fecosplat-small-re10k-256x256-view2](https://huggingface.co/eternity0126/FeCoSplat/blob/main/fecosplat-small-re10k-256x256-view2.pth) | RE10K | 256x256 | 2 | 37 | 3 |
| [fecosplat-base-re10k-256x256-view2](https://huggingface.co/eternity0126/FeCoSplat/blob/main/fecosplat-base-re10k-256x256-view2.pth)* | RE10K | 256x256 | 2 | 126 | 3 |
| [fecosplat-large-re10k-256x256-view2](https://huggingface.co/eternity0126/FeCoSplat/blob/main/fecosplat-large-re10k-256x256-view2.pth)* | RE10K | 256x256 | 2 | 155 | 24 |
| [fecosplat-small-dl3dv-256x448-view8](https://huggingface.co/eternity0126/FeCoSplat/blob/main/fecosplat-small-dl3dv-256x448-view8.pth) | DL3DV | 256x448 | 8 | 37 | 3 |
| [fecosplat-base-dl3dv-256x448-view8](https://huggingface.co/eternity0126/FeCoSplat/blob/main/fecosplat-base-dl3dv-256x448-view8.pth)* | DL3DV | 256x448 | 8 | 126 | 3 |
| [fecosplat-large-dl3dv-256x448-view8](https://huggingface.co/eternity0126/FeCoSplat/blob/main/fecosplat-large-dl3dv-256x448-view8.pth)* | DL3DV | 256x448 | 8 | 155 | 24 |

\* FeCoSplat-B (`base`) and FeCoSplat-L (`large`) freeze CodecSplat's depth predictor and feature upsampler during training.

## 📚 Datasets

For RE10K, download the preprocessed dataset directly from [Hugging Face](https://huggingface.co/datasets/lhmd/re10k_torch) and place it under `datasets/re10k/`.

For DL3DV, we provide download and conversion commands in [prepare_dl3dv.sh](datasets/scripts/prepare_dl3dv.sh). Our download scripts extend the original DL3DV scripts with multithreaded downloading and automatically correct the resolution-level mismatch in one DL3DV-Benchmark scene.

```bash
cd datasets
sh scripts/prepare_dl3dv.sh
cd ..
```

The expected dataset directory structure is:

```text
datasets/
├── re10k/
│   ├── train/
│   │   ├── 000000.torch
│   │   ├── ...
│   │   └── index.json
│   └── test/
│       ├── 000000.torch
│       ├── ...
│       └── index.json
└── dl3dv/
    ├── train/
    │   ├── 000000.torch
    │   ├── ...
    │   └── index.json
    └── test/
        ├── 000000.torch
        ├── ...
        └── index.json
```

## 📊 Evaluation

Before evaluation, please download the pretrained FeCoSplat checkpoints from the [Model Zoo](#model-zoo) and place them in the `pretrained/` directory.
All pretrained models support continuous variable bitrate compression. The target bitrate can be controlled using `test_lmbda` or `level`, where a smaller value corresponds to a higher bitrate.

Each script below lists commands for multiple model variants (and zero-shot benchmarks in `test_dl3dv.sh`). Uncomment or run the specific block you need.

**RE10K**

```bash
sh scripts/test_re10k.sh
```

**DL3DV**

```bash
sh scripts/test_dl3dv.sh
```

**Common Evaluation Options**

Append these Hydra overrides to a `python -m src.main ...` evaluation command (or edit the test scripts directly). All paths below are relative to `output_dir`.

- `model.encoder.level=L`: Select an integer rate level from `0` to `6` (default: `0`). A smaller level gives a higher bitrate. Levels interpolate the checkpoint's lambda range in log space.
- `model.encoder.test_lmbda=K`: Set a positive lambda directly for continuous bitrate control. A smaller lambda gives a higher bitrate. This overrides `model.encoder.level`; set it to `null` (the default) to use the level instead.
- `test.save_image=true`: Save final reconstructed target images to `images/<scene>/color/<frame>.png`, with six-digit frame indices such as `000123.png`.
- `test.save_gt_image=true`: Save ground-truth target images to `images/<scene>/color/<frame>_gt.png`. This flag works independently of `test.save_image`.
- `test.save_input_images=true`: Save input context images to `images/<scene>/color/input_<frame>.png`.
- `test.save_bitstream=true`: Save the complete compressed scene bitstream, including camera parameters and features in both stages, to `bitstreams/<scene>.bin`.
- `test.save_gaussian=true`: Export the final reconstructed Gaussians to `gaussians/<scene>.ply`.

## 🏋️ Training

For FeCoSplat-S, training is initialized from the pretrained [DepthSplat-Small](https://huggingface.co/haofeixu/depthsplat/resolve/main/depthsplat-gs-small-re10k-256x256-view2-cfeab6b1.pth) checkpoint. For FeCoSplat-B and FeCoSplat-L, we use the pretrained backbone of CodecSplat ([CodecSplat-RE10K](https://huggingface.co/pengpeng-yu/CodecSplat/resolve/main/codecsplat-base-re10k-256x256-view2-e3a545db.pth), [CodecSplat-DL3DV](https://huggingface.co/pengpeng-yu/CodecSplat/resolve/main/codecsplat-base-dl3dv-256x448-view8-075062d0.pth)) and freeze it during training.

Please download the corresponding pretrained weights and place them in the `pretrained/` directory:

```bash
mkdir -p pretrained
wget https://huggingface.co/haofeixu/depthsplat/resolve/main/depthsplat-gs-small-re10k-256x256-view2-cfeab6b1.pth -P pretrained
wget https://huggingface.co/pengpeng-yu/CodecSplat/resolve/main/codecsplat-base-re10k-256x256-view2-e3a545db.pth -P pretrained
wget https://huggingface.co/pengpeng-yu/CodecSplat/resolve/main/codecsplat-base-dl3dv-256x448-view8-075062d0.pth -P pretrained
```

Each training script below contains commands for FeCoSplat-S, FeCoSplat-B, and FeCoSplat-L; select the block corresponding to the model you want to train.

**RE10K**

```bash
sh scripts/train_re10k.sh
```

**DL3DV**

```bash
sh scripts/train_dl3dv.sh
```

## 📷 Camera Conventions

The camera intrinsic matrices are normalized, with the first row divided by the image width and the second row divided by the image height.

The camera extrinsic matrices follow the OpenCV camera-to-world convention: `+X` right, `+Y` down, and `+Z` pointing into the scene.

## 📝 Citation

If you find our work useful, please consider citing:

```bibtex
@inproceedings{li2027fecosplat,
  title     = {{FeCoSplat}: Feedback-Guided Compression for Feed-Forward {3D} Gaussian Splatting},
  author    = {Li, Yuxuan and Chen, Yihang and Zhang, Yufeng and Cai, Jianfei and Lin, Weiyao},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## 🙏 Acknowledgements

This project builds upon several excellent open-source projects:

- [DepthSplat](https://github.com/cvg/depthsplat)
- [ReSplat](https://github.com/cvg/resplat)
- [CodecSplat](https://github.com/pengpeng-yu/CodecSplat)
- [gsplat](https://github.com/nerfstudio-project/gsplat)
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)
- [UniMatch](https://github.com/autonomousvision/unimatch)

We use the [RealEstate10K (RE10K)](https://github.com/google/stereo-magnification) and [DL3DV](https://github.com/DL3DV-10K/Dataset) datasets, including the preprocessed RE10K data provided by [ZPressor](https://github.com/ziplab/ZPressor).

We sincerely thank the authors and contributors for sharing their code, models, and datasets.
