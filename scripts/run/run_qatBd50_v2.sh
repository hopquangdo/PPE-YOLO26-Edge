#!/bin/bash
# QAT INT8 nhánh B chưng cất 50% sau khi sửa hiệu chuẩn: histogram + mse, lr hiệu dụng 1e-4 (lr0 1e-2 chia 100), lrf 0.1
cd /home/ubuntu/dqh/yolo-ppe-optimizer
E=runs/exp16-ppe9-sho
export MLFLOW_ALLOW_FILE_STORE=true
export PYTHONPATH=/home/ubuntu/dqh/pq-2.2.1:/home/ubuntu/dqh/pq-2.2.1/deps
.venv/bin/python scripts/3_quantize/qat.py --checkpoint $E/kdB/n-kdB-distill-p50/weights/best.pt --data dataset/ppe9/ppe-all.yaml --epochs 20 --lr0 1e-2 --lrf 0.1 --calib-method histogram --calib-amax mse --batch 8 --imgsz 960 --workers 2 --device 0 --project $E/kdB --name n-kdB-dqat2-p50 --exist-ok > $E/logs/n-kdB-dqat2-p50.log 2>&1
echo QATBD2_FINISHED
