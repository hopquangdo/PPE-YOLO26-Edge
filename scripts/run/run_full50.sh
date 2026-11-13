#!/usr/bin/env bash
# full 100-epoch runs at 50 percent, one lane: branch A finetune from pruned p50, then branch B distill from pruned p50
set -eo pipefail
cd /home/ubuntu/dqh/yolo-ppe-optimizer
export MLFLOW_ALLOW_FILE_STORE=true
A=$PWD/runs/exp16-ppe9-sho; K=$A/kdB; S=$K/sweep
EVALS="all=dataset/ppe9/ppe-all.yaml baseline=dataset/ppe9/eval-baseline.yaml client1=dataset/ppe9/eval-client1.yaml client2=dataset/ppe9/eval-client2.yaml client3=dataset/ppe9/eval-client3.yaml client4=dataset/ppe9/eval-client4.yaml"
echo "START $(date -Is)"
.venv/bin/python scripts/2_compress/finetune.py --weights $A/prune/n-sho-p50/yolo26_pruned.pt --data dataset/ppe9/ppe-all.yaml --epochs 100 --lr0 0.0003 --patience 30 --batch 8 --imgsz 960 --workers 2 --device 0 --seed 0 --project $A/train --name n-sho-finetune-p50-full --exist-ok > $A/logs/n-sho-finetune-p50-full.log 2>&1
.venv/bin/python scripts/4_eval/eval_sets.py --name n-sho-finetune-p50-full --model $A/train/n-sho-finetune-p50-full/weights/best.pt --eval $EVALS --imgsz 960 --batch 8 --device 0 --out $A > $A/logs/eval-n-sho-finetune-p50-full.log 2>&1
echo "DONE A50 $(date -Is)"
.venv/bin/python scripts/2_compress/distill.py --teacher $A/sho-s/train/sho/weights/best.pt --student-checkpoint $S/p50/yolo26_pruned.pt --data dataset/ppe9/ppe-all.yaml --epochs 100 --lr0 0.0003 --lambda-cwd 2 --patience 30 --batch 8 --imgsz 960 --workers 2 --device 0 --seed 0 --project $K --name n-kdB-distill-p50-full --exist-ok > $K/logs/n-kdB-distill-p50-full.log 2>&1
.venv/bin/python scripts/4_eval/eval_sets.py --name n-kdB-distill-p50-full --model $K/n-kdB-distill-p50-full/weights/best.pt --eval $EVALS --imgsz 960 --batch 8 --device 0 --out $A > $K/logs/eval-n-kdB-distill-p50-full.log 2>&1
echo "DONE B50 distill $(date -Is)"
