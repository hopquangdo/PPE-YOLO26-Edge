#!/bin/bash
# So sánh cách hiệu chuẩn activation cho QAT nhánh A 50%: 1 epoch với lr gần 0 (xấp xỉ PTQ), chọn theo val mAP trong results.csv
cd /home/ubuntu/dqh/yolo-ppe-optimizer
E=runs/exp16-ppe9-sho
export MLFLOW_ALLOW_FILE_STORE=true
export PYTHONPATH=/home/ubuntu/dqh/pq-2.2.1:/home/ubuntu/dqh/pq-2.2.1/deps
for v in "percentile:99.99" "entropy:0" "mse:0"; do
  m=${v%%:*}; p=${v##*:}
  .venv/bin/python scripts/3_quantize/qat.py --checkpoint $E/train/n-sho-finetune-p50/weights/best.pt --data dataset/ppe9/ppe-all.yaml --epochs 1 --lr0 1e-6 --lrf 1.0 --calib-method histogram --calib-amax $m --calib-percentile ${p/0/99.99} --batch 8 --imgsz 960 --workers 2 --device 0 --project $E/train --name n-sho-qatcal-$m --exist-ok > $E/logs/n-sho-qatcal-$m.log 2>&1
done
echo QATCAL_FINISHED
