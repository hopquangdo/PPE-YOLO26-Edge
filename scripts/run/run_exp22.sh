#!/usr/bin/env bash
# exp22: the 50% finetune was killed at epoch 81 (host out of memory). Continue the remaining 19 epochs from last.pt
# at the learning rate the schedule had reached (3e-4 * ((1-81/100)*0.99+0.01) = 6e-5), then evaluate it.
set -eo pipefail
cd /home/ubuntu/dqh/yolo-ppe-optimizer
export MLFLOW_ALLOW_FILE_STORE=true
A=$PWD/runs/exp16-ppe9-sho
echo "START $(date -Is)"
.venv/bin/python scripts/2_compress/finetune.py --weights $A/train/n-sho-finetune-p50/weights/last.pt --data dataset/ppe9/ppe-all.yaml --epochs 19 --lr0 0.00006 --patience 30 --batch 8 --imgsz 960 --workers 6 --device 0 --seed 0 --project $A/train --name n-sho-finetune-p50-cont --exist-ok
.venv/bin/python scripts/4_eval/eval_sets.py --name n-sho-finetune-p50 --model $A/train/n-sho-finetune-p50-cont/weights/best.pt \
  --eval all=dataset/ppe9/ppe-all.yaml baseline=dataset/ppe9/eval-baseline.yaml client1=dataset/ppe9/eval-client1.yaml client2=dataset/ppe9/eval-client2.yaml client3=dataset/ppe9/eval-client3.yaml client4=dataset/ppe9/eval-client4.yaml \
  --imgsz 960 --batch 8 --device 0 --out $A
echo "DONE $(date -Is)"
