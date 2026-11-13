#!/usr/bin/env bash
# exp16: SHO + full training of the teacher (YOLO26s), run next to the student job so the GPU stays busy.
set -eo pipefail
cd /home/ubuntu/dqh/yolo-ppe-optimizer
echo "START $(date -Is)"
.venv/bin/python scripts/1_sho/experiment.py --model weights/yolo26s.pt --data dataset/ppe9/ppe-all.yaml --space optim --optimizer AdamW \
  --pop 10 --gmax 5 --parallel 2 --proxy-epochs 10 --proxy-imgsz 640 --proxy-batch 32 --proxy-close-mosaic 2 \
  --epochs 100 --imgsz 960 --batch 16 --patience 30 --workers 8 --seed 0 --device 0 --out runs/exp16-ppe9-sho/sho-s
echo "FINISHED $(date -Is)"
