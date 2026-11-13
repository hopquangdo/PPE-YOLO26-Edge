#!/usr/bin/env bash
# exp20: finetune the remaining prune ratios of the n-sho sparsity checkpoint, one lane. Usage: run_exp20.sh 30 40 60 ...
set -eo pipefail
cd /home/ubuntu/dqh/yolo-ppe-optimizer
export MLFLOW_ALLOW_FILE_STORE=true
E=runs/exp16-ppe9-sho; S=$E/sweep
echo "START $(date -Is) ratios: $*"
for t in "$@"; do
  if [ ! -f $S/p$t/yolo26_pruned.pt ]; then
    .venv/bin/python scripts/2_compress/prune.py --weights $E/train/n-sho-sparsity/weights/last.pt --model-size n --prune-ratio 0.$t --save-dir $S/p$t > $S/prune-p$t.log 2>&1
  fi
  [ -f $E/summary/n-sho-finetune-p$t.csv ] && continue
  .venv/bin/python scripts/2_compress/finetune.py --weights $S/p$t/yolo26_pruned.pt --data dataset/ppe9/ppe-all.yaml --epochs 100 --lr0 0.0003 --patience 30 --batch 8 --imgsz 960 --workers 2 --device 0 --seed 0 --project $E/train --name n-sho-finetune-p$t --exist-ok > $E/logs/n-sho-finetune-p$t.log 2>&1
  .venv/bin/python scripts/4_eval/eval_sets.py --name n-sho-finetune-p$t --model $E/train/n-sho-finetune-p$t/weights/best.pt \
    --eval all=dataset/ppe9/ppe-all.yaml baseline=dataset/ppe9/eval-baseline.yaml client1=dataset/ppe9/eval-client1.yaml client2=dataset/ppe9/eval-client2.yaml client3=dataset/ppe9/eval-client3.yaml client4=dataset/ppe9/eval-client4.yaml \
    --imgsz 960 --batch 8 --device 0 --out $E > $E/logs/eval-n-sho-finetune-p$t.log 2>&1
  echo "DONE p$t $(date -Is)"
done
echo LANE_FINISHED
