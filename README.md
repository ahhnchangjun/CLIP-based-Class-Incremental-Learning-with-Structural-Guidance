<div align="center">

# CLIP-based Class-Incremental Learning with Structural Guidance

</div>

<p align="center">
  <img src="assets/intuition.jpg" width="55%" alt="Figure 1"/>
  <br><em><b>Figure 1.</b> Our intuition. CLIP produces entangled prototypes for semantically similar classes, while SSL models keep them dispersed.</em>
</p>

## Abstract

CLIP has recently shown strong potential in Class-Incremental Learning (CIL) due to its zero-shot capability and transferability. However, its similarity-based training objective does not explicitly enforce fine-grained class separation in the visual feature space, leading to ambiguous class boundaries and increasing entanglement between old and new classes as incremental learning progresses. To address this issue, we investigate whether structural information from Self-Supervised Learning (SSL) models can provide complementary guidance for CLIP, and propose leveraging a pretrained SSL model as an external reference model to provide structural guidance for CLIP-based CIL. Specifically, we estimate class-specific prototypes and covariance matrices from pretrained SSL features to provide structural information that complements the semantic representations of CLIP. By leveraging this structural guidance, the proposed approach selectively mitigates representation drift and improves class discrimination while preserving semantic consistency. Extensive experiments on CIFAR-100, ImageNet, CUB-200, VTAB, and X-TAIL demonstrate that we achieve state-of-the-art performance.

<p align="center">
  <img src="assets/overview.jpg" width="100%" alt="Figure 2"/>
  <br><em><b>Figure 2.</b> Overview of Structural Guidance (SG): (a) framework, (b) SPACE, (c) Structure-aware Guidance loss.</em>
</p>

## Experimental Results

### Standard CIL benchmarks (Last / Avg, %)

| Method | Venue | Replay | CIFAR&#8209;100 | ImageNet&#8209;100 | ImageNet&#8209;1K | CUB&#8209;200 | VTAB |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| PROOF | TPAMI'25 | ✓ | 76.29&nbsp;/&nbsp;84.88 | 72.48&nbsp;/&nbsp;84.71 | 65.26&nbsp;/&nbsp;76.23 | 75.50&nbsp;/&nbsp;83.10 | 83.97&nbsp;/&nbsp;89.09 |
| CLAP | NeurIPS'24 | ✓ | 78.21&nbsp;/&nbsp;86.13 | 79.16&nbsp;/&nbsp;87.76 | 73.19&nbsp;/&nbsp;81.72 | 80.70&nbsp;/&nbsp;85.80 | 89.67&nbsp;/&nbsp;91.37 |
| SLCA | ICCV'23 |  | 67.58&nbsp;/&nbsp;80.53 | 59.92&nbsp;/&nbsp;78.63 | 68.27&nbsp;/&nbsp;79.10 | 60.40&nbsp;/&nbsp;73.30 | 82.54&nbsp;/&nbsp;84.25 |
| RAPF | ECCV'24 |  | 79.04&nbsp;/&nbsp;86.19 | 80.23&nbsp;/&nbsp;87.51 | 72.58&nbsp;/&nbsp;81.73 | 76.20&nbsp;/&nbsp;82.70 | 82.31&nbsp;/&nbsp;90.88 |
| L2P++ | CVPR'22 |  | 73.08&nbsp;/&nbsp;81.90 | 67.22&nbsp;/&nbsp;80.51 | 69.60&nbsp;/&nbsp;79.30 | 63.00&nbsp;/&nbsp;71.90 | 38.37&nbsp;/&nbsp;63.23 |
| DualPrompt | ECCV'22 |  | 72.51&nbsp;/&nbsp;81.45 | 67.38&nbsp;/&nbsp;80.65 | 69.79&nbsp;/&nbsp;79.39 | 63.10&nbsp;/&nbsp;71.70 | 37.58&nbsp;/&nbsp;61.89 |
| CODA | CVPR'23 |  | 62.25&nbsp;/&nbsp;76.98 | 34.76&nbsp;/&nbsp;64.13 | 66.96&nbsp;/&nbsp;76.99 | 50.90&nbsp;/&nbsp;66.60 | 38.25&nbsp;/&nbsp;62.51 |
| Continual&#8209;CLIP | – |  | 66.68&nbsp;/&nbsp;75.15 | 75.40&nbsp;/&nbsp;84.98 | 64.44&nbsp;/&nbsp;72.96 | 51.16&nbsp;/&nbsp;60.60 | 31.50&nbsp;/&nbsp;53.64 |
| Aper&#8209;Adapter | IJCV'24 |  | 65.50&nbsp;/&nbsp;75.76 | 76.40&nbsp;/&nbsp;85.84 | 68.74&nbsp;/&nbsp;76.60 | – | 71.21&nbsp;/&nbsp;80.75 |
| MoE4CL | CVPR'24 |  | 78.37&nbsp;/&nbsp;85.36 | 76.66&nbsp;/&nbsp;86.39 | 72.73&nbsp;/&nbsp;81.29 | – | 61.70&nbsp;/&nbsp;68.49 |
| CLAP* | NeurIPS'24 |  | 63.45&nbsp;/&nbsp;74.19 | 72.00&nbsp;/&nbsp;81.07 | 67.36&nbsp;/&nbsp;75.85 | 80.70&nbsp;/&nbsp;85.80 | 80.11&nbsp;/&nbsp;82.11 |
| MagMax | ECCV'24 |  | 79.00&nbsp;/&nbsp;85.63 | 75.92&nbsp;/&nbsp;86.33 | 71.31&nbsp;/&nbsp;80.74 | – | 53.90&nbsp;/&nbsp;64.63 |
| DMNSP | ICCV'25 |  | 79.90&nbsp;/&nbsp;87.10 | 75.34&nbsp;/&nbsp;85.83 | 73.23&nbsp;/&nbsp;81.77 | – | 91.61&nbsp;/&nbsp;95.53 |
| MG&#8209;CLIP | ICCV'25 |  | 80.57&nbsp;/&nbsp;87.00 | 78.38&nbsp;/&nbsp;87.31 | 73.68&nbsp;/&nbsp;81.88 | 72.00&nbsp;/&nbsp;80.60 | 91.53&nbsp;/&nbsp;94.67 |
| **SG&nbsp;(Ours)** | | | **87.15&nbsp;/&nbsp;91.40** | **83.18&nbsp;/&nbsp;90.41** | **78.19&nbsp;/&nbsp;84.76** | **85.16&nbsp;/&nbsp;87.75** | 95.28&nbsp;/&nbsp;97.45 |
| **SG&nbsp;(Ours)&nbsp;w/&nbsp;iBOT** | | | 84.57&nbsp;/&nbsp;89.57 | 81.26&nbsp;/&nbsp;89.44 | 77.12&nbsp;/&nbsp;83.79 | 77.79&nbsp;/&nbsp;81.07 | **97.45&nbsp;/&nbsp;98.56** |

## Experimental Setup

### Benchmarks

| Dataset | Split | Config | Path |
|:--|:--|:--|:--|
| CIFAR-100 | 10 tasks × 10 classes | `cifar100_10-10` | `$DATA_ROOT/cifar100` (auto-downloaded) |
| ImageNet-100 | 10 tasks × 10 classes | `imagenet100_10-10` | `$DATA_ROOT/imagenet` (splits in `dataset_reqs/`) |
| ImageNet-1K | 10 tasks × 100 classes | `imagenet1000_100-100` | `$DATA_ROOT/imagenet1000` (ILSVRC 2012) |
| CUB-200 | 10 tasks × 20 classes | `cub200_20-20` | `$DATA_ROOT/cub200` (CUB-200-2011) |

## Installation

```bash
pip install -r requirements.txt
```

Key dependencies: `torch>=1.13`, `torchvision`, `hydra-core`, `timm`, `open_clip_torch`

## Running

Set `DATA_ROOT` to your dataset root and select a GPU via `CUDA_VISIBLE_DEVICES`.

```bash
# CIFAR-100
DATA_ROOT=/path/to/datasets CUDA_VISIBLE_DEVICES=0 bash scripts/run_cifar100.sh

# ImageNet-100
DATA_ROOT=/path/to/datasets CUDA_VISIBLE_DEVICES=0 bash scripts/run_imagenet100.sh

# ImageNet-1K
DATA_ROOT=/path/to/datasets CUDA_VISIBLE_DEVICES=0 bash scripts/run_imagenet1000.sh

# CUB-200
DATA_ROOT=/path/to/datasets CUDA_VISIBLE_DEVICES=0 bash scripts/run_cub200.sh
```
