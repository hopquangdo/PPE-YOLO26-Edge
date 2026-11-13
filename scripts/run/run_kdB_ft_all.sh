#!/usr/bin/env bash
# Branch B: finetune the remaining prune ratios (60 70 80 30; p40 is byte-identical to p30), one lane, after QAT.
set -eo pipefail
cd /home/ubuntu/dqh/yolo-ppe-optimizer
export MLFLOW_ALLOW_FILE_STORE=true
A=$PWD/runs/exp16-ppe9-sho; K=$A/kdB; S=$K/sweep
EVALS="all=dataset/ppe9/ppe-all.yaml baseline=dataset/ppe9/eval-baseline.yaml client1=dataset/ppe9/eval-client1.yaml client2=dataset/ppe9/eval-client2.yaml client3=dataset/ppe9/eval-client3.yaml client4=dataset/ppe9/eval-client4.yaml"
while pgrep -f "[s]cripts/qat.py" > /dev/null; do sleep 60; done
echo "START $(date -Is)"
for t in 60 70 80 30; do
  [ -f $A/summary/n-kdB-finetune-p$t.csv ] && continue
  .venv/bin/python scripts/2_compress/finetune.py --weights $S/p$t/yolo26_pruned.pt --data dataset/ppe9/ppe-all.yaml --epochs 100 --lr0 0.0003 --patience 30 --batch 8 --imgsz 960 --workers 2 --device 0 --seed 0 --project $K --name n-kdB-finetune-p$t --exist-ok > $K/logs/n-kdB-finetune-p$t.log 2>&1
  .venv/bin/python scripts/4_eval/eval_sets.py --name n-kdB-finetune-p$t --model $K/n-kdB-finetune-p$t/weights/best.pt --eval $EVALS --imgsz 960 --batch 8 --device 0 --out $A > $K/logs/eval-n-kdB-finetune-p$t.log 2>&1
  echo "DONE ft p$t $(date -Is)"
done
echo "DONE ALL"
