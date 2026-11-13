#!/bin/bash
# QAT INT8 nhánh A chưng cất 50% với cấu hình mới (histogram + mse, lr hiệu dụng 1e-4); chờ chuỗi B xong để chỉ chạy một lane GPU
cd /home/ubuntu/dqh/yolo-ppe-optimizer
while pgrep -f "run_evalBd50" > /dev/null; do sleep 30; done
E=$PWD/runs/exp16-ppe9-sho
export MLFLOW_ALLOW_FILE_STORE=true
export PYTHONPATH=/home/ubuntu/dqh/pq-2.2.1:/home/ubuntu/dqh/pq-2.2.1/deps
.venv/bin/python scripts/3_quantize/qat.py --checkpoint _c2/A-distill-p50.pt --data dataset/ppe9/ppe-all.yaml --epochs 20 --lr0 1e-2 --lrf 0.1 --calib-method histogram --calib-amax mse --batch 8 --imgsz 960 --workers 2 --device 0 --project $E/distill --name n-sho-dqat2-p50 --exist-ok > $E/logs/n-sho-dqat2-p50.log 2>&1
EVALS="all=dataset/ppe9/ppe-all.yaml baseline=dataset/ppe9/eval-baseline.yaml client1=dataset/ppe9/eval-client1.yaml client2=dataset/ppe9/eval-client2.yaml client3=dataset/ppe9/eval-client3.yaml client4=dataset/ppe9/eval-client4.yaml"
.venv/bin/python scripts/4_eval/eval_sets.py --name n-sho-dqat2-p50 --no-fuse --model $E/distill/n-sho-dqat2-p50/weights/best.pt --eval $EVALS --imgsz 960 --batch 8 --device 0 --out $E > $E/logs/eval-n-sho-dqat2-p50.log 2>&1
echo QATAD2_FINISHED
