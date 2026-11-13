#!/bin/bash
# Bản p50 chưng cất nhánh A mới (Kaggle, 2026-11-08): đánh giá trước QAT, rồi QAT INT8 cùng cấu hình v2 (histogram + mse, lr hiệu dụng 1e-4), rồi đánh giá sau QAT
cd /home/ubuntu/dqh/yolo-ppe-optimizer
E=$PWD/runs/exp16-ppe9-sho
mkdir -p $E/logs
export MLFLOW_ALLOW_FILE_STORE=true
export PYTHONPATH=/home/ubuntu/dqh/pq-2.2.1:/home/ubuntu/dqh/pq-2.2.1/deps
EVALS="all=dataset/ppe9/ppe-all.yaml baseline=dataset/ppe9/eval-baseline.yaml client1=dataset/ppe9/eval-client1.yaml client2=dataset/ppe9/eval-client2.yaml client3=dataset/ppe9/eval-client3.yaml client4=dataset/ppe9/eval-client4.yaml"
# (đã chạy xong ở lần trước) .venv/bin/python scripts/4_eval/eval_sets.py --name n-sho-distill-p50-v2 --model _c2/A-distill-p50-v2.pt --eval $EVALS --imgsz 960 --batch 8 --device 0 --out $E > $E/logs/eval-n-sho-distill-p50-v2.log 2>&1
.venv/bin/python scripts/3_quantize/qat.py --checkpoint _c2/A-distill-p50-v2.pt --data dataset/ppe9/ppe-all.yaml --epochs 20 --lr0 1e-2 --lrf 0.1 --calib-method histogram --calib-amax mse --batch 8 --imgsz 960 --workers 8 --device 0 --project $E/distill --name n-sho-dqat3-p50 --exist-ok > $E/logs/n-sho-dqat3-p50.log 2>&1
.venv/bin/python scripts/4_eval/eval_sets.py --name n-sho-dqat3-p50 --no-fuse --model $E/distill/n-sho-dqat3-p50/weights/best.pt --eval $EVALS --imgsz 960 --batch 8 --device 0 --out $E > $E/logs/eval-n-sho-dqat3-p50.log 2>&1
echo QATAD3_FINISHED
