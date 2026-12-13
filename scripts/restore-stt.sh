#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
step=${1:-5025}
case "$step" in
  5025) check=configs/merged.sha256 ;;
  5021) check=configs/merged5021.sha256 ;;
  *) echo 'Choose 5025 or 5021' >&2; exit 2 ;;
esac
sha256sum -c configs/checkpoints.sha256
mkdir -p models/original models/finetuned logs
if [[ ! -s models/original/config.json || ! -s models/original/model.safetensors ]]; then
 bash scripts/download.sh
fi
sha256sum -c configs/original.sha256
if [[ ! -d models/finetuned/step-$step ]]; then
 OMP_NUM_THREADS=5 HF_HUB_OFFLINE=1 .train/bin/python "scripts/merge$step.py"
fi
sha256sum -c "$check"
