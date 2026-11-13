#!/bin/bash
# Chạy lại toàn bộ phân tích Chương 6 với checkpoint QAT mới (hiệu chuẩn MSE, lr 1e-4):
# A: train/n-sho-qat2-p50, B: kdB/n-kdB-qat2-p50. Mã gốc không đổi, chỉ thay tên checkpoint khi chạy.
cd /home/ubuntu/dqh/yolo-ppe-optimizer
export MLFLOW_ALLOW_FILE_STORE=true
export PYTHONPATH=/home/ubuntu/dqh/pq-2.2.1:/home/ubuntu/dqh/pq-2.2.1/deps
SUB='s/n-sho-qat-p50/n-sho-qat2-p50/g; s/n-kdB-qat-p50/n-kdB-qat2-p50/g'
for f in _anal _fail _c6fig_qat; do sed "$SUB" $f.py > /tmp/run$f.py; done
sed "$SUB" _qual.py > /tmp/run_qual.py
sed "$SUB" _agree.py > /tmp/run_agree.py
for f in _anal _fail _c6fig_qat _qual _agree; do echo "== $f"; .venv/bin/python /tmp/run$f.py 2>&1 | grep -v "it/s" | tail -2; done
echo C6QAT2_FINISHED
