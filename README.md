# CLIP-based Class-Incremental Learning with Structural Guidance

## Installation

```bash
pip install -r requirements.txt
```

Key dependencies: `torch>=1.13`, `torchvision`, `hydra-core`, `timm`, `open_clip_torch`

## Dataset Preparation

| Dataset | Path | Note |
|:--------|:-----|:-----|
| CIFAR-100 | `$DATA_ROOT/cifar100` | Auto-downloaded |
| ImageNet-100 | `$DATA_ROOT/imagenet` | Uses `train_100.txt` / `val_100.txt` splits in `dataset_reqs/` |
| ImageNet-1K | `$DATA_ROOT/imagenet1000` | ILSVRC 2012 |
| CUB-200 | `$DATA_ROOT/cub200` | CUB-200-2011 |

## Running

Set `DATA_ROOT` to your dataset root and select a GPU via `CUDA_VISIBLE_DEVICES`.

```bash
# CIFAR-100  (10 tasks × 10 classes)
DATA_ROOT=/path/to/datasets CUDA_VISIBLE_DEVICES=0 bash scripts/run_cifar100.sh

# ImageNet-100  (10 tasks × 10 classes)
DATA_ROOT=/path/to/datasets CUDA_VISIBLE_DEVICES=0 bash scripts/run_imagenet100.sh

# ImageNet-1K  (10 tasks × 100 classes)
DATA_ROOT=/path/to/datasets CUDA_VISIBLE_DEVICES=0 bash scripts/run_imagenet1000.sh

# CUB-200  (10 tasks × 20 classes)
DATA_ROOT=/path/to/datasets CUDA_VISIBLE_DEVICES=0 bash scripts/run_cub200.sh
```
