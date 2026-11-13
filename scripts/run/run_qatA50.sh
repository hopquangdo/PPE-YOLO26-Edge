#!/bin/bash
# QAT INT8 on branch A 50% (provisional finetune best.pt), one lane
cd /home/ubuntu/dqh/yolo-ppe-optimizer
E=runs/exp16-ppe9-sho
export MLFLOW_ALLOW_FILE_STORE=true
export PYTHONPATH=/home/ubuntu/dqh/pq-2.2.1:/home/ubuntu/dqh/pq-2.2.1/deps
.venv/bin/python scripts/3_quantize/qat.py --checkpoint $E/train/n-sho-finetune-p50/weights/best.pt --data dataset/ppe9/ppe-all.yaml --epochs 20 --batch 8 --imgsz 960 --workers 2 --device 0 --project $E/train --name n-sho-qat-p50 --exist-ok > $E/logs/n-sho-qat-p50.log 2>&1
echo QAT_FINISHED
