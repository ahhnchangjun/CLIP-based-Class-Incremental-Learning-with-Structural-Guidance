#!/bin/bash
PROJECT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$PROJECT_DIR"

DATA_ROOT=${DATA_ROOT:-/path/to/datasets}

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} python main.py \
    --config-path configs/class \
    --config-name cub200_20-20 \
    dataset_root=${DATA_ROOT}/cub200 \
    method=SPACE \
    "prompt_template='a good photo of a {}.'"
