#!/usr/bin/env bash
# exp16: 9-class PPE (six sources), YOLO26 s and n, SHO vs default hyper-parameters. Every notebook is resumable.
# FROM=3 skips notebooks 00-02 (already executed).
set -eo pipefail
cd /home/ubuntu/dqh/yolo-ppe-optimizer
nb() { .venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "notebooks/$1"; }
FROM=${FROM:-0}
echo "START $(date -Is)"
[ "$FROM" -le 0 ] && nb 00_setup.ipynb
[ "$FROM" -le 1 ] && nb 01_dataset.ipynb
[ "$FROM" -le 2 ] && nb 02_eda.ipynb
[ "$FROM" -le 3 ] && nb 03_sho.ipynb
[ "$FROM" -le 4 ] && nb 04_dense.ipynb
echo "PIPELINE_FINISHED $(date -Is)"
