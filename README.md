<div align="center">

# CLIP-based Class-Incremental Learning with Structural Guidance

</div>

## Abstract

CLIP has recently shown strong potential in Class-Incremental Learning (CIL) due to its zero-shot capability and transferability. However, its similarity-based training objective does not explicitly enforce fine-grained class separation in the visual feature space, leading to ambiguous class boundaries and increasing entanglement between old and new classes as incremental learning progresses. To address this issue, we investigate whether structural information from Self-Supervised Learning (SSL) models can provide complementary guidance for CLIP, and propose leveraging a pretrained SSL model as an external reference model to provide structural guidance for CLIP-based CIL. Specifically, we estimate class-specific prototypes and covariance matrices from pretrained SSL features to provide structural information that complements the semantic representations of CLIP. By leveraging this structural guidance, the proposed approach selectively mitigates representation drift and improves class discrimination while preserving semantic consistency. Extensive experiments on CIFAR-100, ImageNet, CUB-200, VTAB, and X-TAIL demonstrate that we achieve state-of-the-art performance.

<p align="center">
  <img src="assets/intuition.jpg" width="55%" alt="Figure 1"/>
  <br><em><b>Figure 1.</b> Our intuition. CLIP produces entangled prototypes for semantically similar classes, while SSL models keep them dispersed.</em>
</p>

<p align="center">
  <img src="assets/analysis.jpg" width="95%" alt="Figure 2"/>
  <br><em><b>Figure 2.</b> Structural properties of SSL models: (a) silhouette score, (b) inter/intra-class distance ratio, (c) old/new prototype distance across tasks.</em>
</p>

<p align="center">
  <img src="assets/overview.jpg" width="100%" alt="Figure 3"/>
  <br><em><b>Figure 3.</b> Overview of Structural Guidance (SG): (a) framework, (b) SPACE, (c) Structure-aware Guidance loss.</em>
</p>

## Experimental Results

### Standard CIL benchmarks (Last / Avg, %)

| Method | Venue | Replay | CIFAR-100 | ImageNet-100 | ImageNet-1K | CUB-200 | VTAB |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| PROOF | TPAMI'25 | ✓ | 76.29 / 84.88 | 72.48 / 84.71 | 65.26 / 76.23 | 75.50 / 83.10 | 83.97 / 89.09 |
| CLAP | NeurIPS'24 | ✓ | 78.21 / 86.13 | 79.16 / 87.76 | 73.19 / 81.72 | 80.70 / 85.80 | 89.67 / 91.37 |
| SLCA | ICCV'23 | | 67.58 / 80.53 | 59.92 / 78.63 | 68.27 / 79.10 | 60.40 / 73.30 | 82.54 / 84.25 |
| RAPF | ECCV'24 | | 79.04 / 86.19 | 80.23 / 87.51 | 72.58 / 81.73 | 76.20 / 82.70 | 82.31 / 90.88 |
| L2P++ | CVPR'22 | | 73.08 / 81.90 | 67.22 / 80.51 | 69.60 / 79.30 | 63.00 / 71.90 | 38.37 / 63.23 |
| DualPrompt | ECCV'22 | | 72.51 / 81.45 | 67.38 / 80.65 | 69.79 / 79.39 | 63.10 / 71.70 | 37.58 / 61.89 |
| CODA | CVPR'23 | | 62.25 / 76.98 | 34.76 / 64.13 | 66.96 / 76.99 | 50.90 / 66.60 | 38.25 / 62.51 |
| Continual-CLIP | – | | 66.68 / 75.15 | 75.40 / 84.98 | 64.44 / 72.96 | 51.16 / 60.60 | 31.50 / 53.64 |
| Aper-Adapter | IJCV'24 | | 65.50 / 75.76 | 76.40 / 85.84 | 68.74 / 76.60 | – | 71.21 / 80.75 |
| MoE4CL | CVPR'24 | | 78.37 / 85.36 | 76.66 / 86.39 | 72.73 / 81.29 | – | 61.70 / 68.49 |
| CLAP* | NeurIPS'24 | | 63.45 / 74.19 | 72.00 / 81.07 | 67.36 / 75.85 | 80.70 / 85.80 | 80.11 / 82.11 |
| MagMax | ECCV'24 | | 79.00 / 85.63 | 75.92 / 86.33 | 71.31 / 80.74 | – | 53.90 / 64.63 |
| DMNSP | ICCV'25 | | 79.90 / 87.10 | 75.34 / 85.83 | 73.23 / 81.77 | – | 91.61 / 95.53 |
| MG-CLIP | ICCV'25 | | 80.57 / 87.00 | 78.38 / 87.31 | 73.68 / 81.88 | 72.00 / 80.60 | 91.53 / 94.67 |
| **SG (Ours)** | | | **87.15 / 91.40** | **83.18 / 90.41** | **78.19 / 84.76** | **85.16 / 87.75** | 95.28 / 97.45 |
| **SG (Ours) w/ iBOT** | | | 84.57 / 89.57 | 81.26 / 89.44 | 77.12 / 83.79 | 77.79 / 81.07 | **97.45 / 98.56** |

### Cross-domain X-TAIL (16-shot, average over 10 datasets, %)

| Method | Transfer | Avg | Last |
|:--|:--:|:--:|:--:|
| LwF | 47.7 | 53.2 | 62.8 |
| WiSE-FT | 52.3 | 54.2 | 58.0 |
| ZSCL | 59.0 | 60.0 | 63.4 |
| MoE4CL | 56.0 | 63.0 | 70.5 |
| Primal-RAIL | – | 71.1 | 81.4 |
| Dual-RAIL | – | 71.3 | 82.3 |
| LADA | 61.5 | **72.7** | 83.1 |
| **SG (Ours)** | **62.1** | 72.5 | **84.5** |
| **SG w/ iBOT** | **62.1** | 71.8 | 83.6 |

## Experimental Setup

### Settings

| Item | Setting |
|:--|:--|
| CLIP backbone | ViT-B/16 (text encoder frozen, adapters in the last visual blocks) |
| SSL reference model | DINOv2 ViT-S/14 (default, fully frozen) / iBOT ViT-S/16 |
| Prompt template | `a good photo of a {}.` |
| Fusion weight $\beta$ | 0.3 |
| SAG loss weight $\lambda_{\text{SAG}}$ | 0.9 |
| Learning rate / Batch size | 5e-4 / 128 |
| Metrics | **Last**: accuracy after the final task / **Avg**: average incremental accuracy / **Transfer**: zero-shot accuracy on future tasks (X-TAIL) |
| Protocol | Task labels are not given at test time; prediction over all seen classes |

### Benchmarks

| Dataset | Split | Config | Path |
|:--|:--|:--|:--|
| CIFAR-100 | 10 tasks × 10 classes | `cifar100_10-10` | `$DATA_ROOT/cifar100` (auto-downloaded) |
| ImageNet-100 | 10 tasks × 10 classes | `imagenet100_10-10` | `$DATA_ROOT/imagenet` (splits in `dataset_reqs/`) |
| ImageNet-1K | 10 tasks × 100 classes | `imagenet1000_100-100` | `$DATA_ROOT/imagenet1000` (ILSVRC 2012) |
| CUB-200 | 10 tasks × 20 classes | `cub200_20-20` | `$DATA_ROOT/cub200` (CUB-200-2011) |

### Installation

```bash
pip install -r requirements.txt
```

Key dependencies: `torch>=1.13`, `torchvision`, `hydra-core`, `timm`, `open_clip_torch`

### Running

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
