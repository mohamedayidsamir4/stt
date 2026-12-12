#!/bin/bash
set -euo pipefail
cd /workspace/qwencleo-finetune
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
sha256sum --check configs/original.sha256
sha256sum --check training/data.sha256
exec .train/bin/python -u train.py
