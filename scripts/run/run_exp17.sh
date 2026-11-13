#!/usr/bin/env bash
# exp17: compress YOLO26n-SHO (sparsity -> prune 50% -> fine-tune -> QAT INT8). Waits for the GPU, every step is resumable.
set -eo pipefail
cd /home/ubuntu/dqh/yolo-ppe-optimizer
nb() { .venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "notebooks/$1"; }
echo "START $(date -Is)"
nb 05_compress.ipynb
echo "PIPELINE_FINISHED $(date -Is)"
