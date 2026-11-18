#!/bin/bash
PROJECT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_DIR"

DATA_ROOT=${DATA_ROOT:-/path/to/datasets}

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python main.py \
    --config-path configs/class \
    --config-name imagenet1000_100-100 \
    dataset_root=${DATA_ROOT}/imagenet1000 \
    method=SPACE \
    batch_size=64 \
    num_workers=6
