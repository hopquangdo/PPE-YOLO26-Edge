#!/usr/bin/env bash
# exp23: branch B (distill first, then prune) on the 9-class SHO model distilled from YOLO26s (kdB).
# Chain: eval kdB -> sparsity 200 ep -> eval -> prune 30..80 -> finetune/distill recovery -> eval.
# Every stage is skipped when its summary/output exists, so re-running (pm2 restart) resumes at the next stage.
# Waits for the 50% continuation job to finish first so RAM is free. Workers kept low to avoid host OOM.
set -eo pipefail
cd /home/ubuntu/dqh/yolo-ppe-optimizer
export MLFLOW_ALLOW_FILE_STORE=true
A=$PWD/runs/exp16-ppe9-sho; K=$A/kdB; S=$K/sweep
mkdir -p $K/logs $S $A/summary
EVALS="all=dataset/ppe9/ppe-all.yaml baseline=dataset/ppe9/eval-baseline.yaml client1=dataset/ppe9/eval-client1.yaml client2=dataset/ppe9/eval-client2.yaml client3=dataset/ppe9/eval-client3.yaml client4=dataset/ppe9/eval-client4.yaml"
TEACHER=$A/sho-s/train/sho/weights/best.pt

until grep -q "^DONE" /root/.pm2/logs/ppe9-ft-p50-cont-out.log; do sleep 120; done
echo "START $(date -Is)"

evalm() {  # name model
  [ -f $A/summary/$1.csv ] && return
  .venv/bin/python scripts/4_eval/eval_sets.py --name $1 --model $2 --eval $EVALS --imgsz 960 --batch 8 --device 0 --out $A > $K/logs/eval-$1.log 2>&1
}

evalm n-kdB $K/yolo26n_sho_kdB_s1.pt
echo "DONE eval-kdB $(date -Is)"

if [ ! -f $K/n-kdB-sparsity/weights/last.pt ] || [ ! -f $A/summary/n-kdB-sparsity.csv ]; then
  .venv/bin/python scripts/2_compress/train_sparsity.py --weights $K/yolo26n_sho_kdB_s1.pt --data dataset/ppe9/ppe-all.yaml --epochs 200 --patience 200 --batch 16 --imgsz 960 --sr 5e-3 --workers 3 --project $K --name n-kdB-sparsity --exist-ok > $K/logs/n-kdB-sparsity.log 2>&1
fi
evalm n-kdB-sparsity $K/n-kdB-sparsity/weights/last.pt
echo "DONE sparsity $(date -Is)"

for t in 10 20 30 40 50 60 70 80; do
  [ -f $S/p$t/yolo26_pruned.pt ] || .venv/bin/python scripts/2_compress/prune.py --weights $K/n-kdB-sparsity/weights/last.pt --model-size n --prune-ratio 0.$t --save-dir $S/p$t > $S/prune-p$t.log 2>&1
  evalm n-kdB-pruned-p$t $S/p$t/yolo26_pruned.pt
done
echo "DONE prune $(date -Is)"

ft() {  # ratio
  [ -f $A/summary/n-kdB-finetune-p$1.csv ] && return
  .venv/bin/python scripts/2_compress/finetune.py --weights $S/p$1/yolo26_pruned.pt --data dataset/ppe9/ppe-all.yaml --epochs 100 --lr0 0.0003 --patience 30 --batch 8 --imgsz 960 --workers 2 --device 0 --seed 0 --project $K --name n-kdB-finetune-p$1 --exist-ok > $K/logs/n-kdB-finetune-p$1.log 2>&1
  evalm n-kdB-finetune-p$1 $K/n-kdB-finetune-p$1/weights/best.pt
  echo "DONE ft p$1 $(date -Is)"
}
kd() {  # ratio
  [ -f $A/summary/n-kdB-distill-p$1.csv ] && return
  .venv/bin/python scripts/2_compress/distill.py --teacher $TEACHER --student-checkpoint $S/p$1/yolo26_pruned.pt --data dataset/ppe9/ppe-all.yaml --epochs 100 --lr0 0.0003 --lambda-cwd 2 --patience 30 --batch 8 --imgsz 960 --workers 2 --device 0 --seed 0 --project $K --name n-kdB-distill-p$1 --exist-ok > $K/logs/n-kdB-distill-p$1.log 2>&1
  evalm n-kdB-distill-p$1 $K/n-kdB-distill-p$1/weights/best.pt
  echo "DONE kd p$1 $(date -Is)"
}

# 50% first (smallest ratio with >=40% fewer parameters, so the likely pick); while branch A finishes its sweep
ft 50; kd 50

# choose the ratio: best branch-A finetune test mAP50 among ratios with >=40% parameter reduction (2.51M base)
for t in 60 70 80; do until [ -f $A/summary/n-sho-finetune-p$t.csv ]; do sleep 300; done; done
BEST=$(.venv/bin/python - <<PY
import csv,glob,re
best=None
for f in glob.glob("$A/summary/n-sho-finetune-p*.csv"):
    r=[x for x in csv.DictReader(open(f)) if x["dataset"]=="all" and x["split"]=="test"][0]
    t=int(re.search(r"p(\d+)\.csv",f).group(1))
    if 1-float(r["params_M"])/2.50731>=0.40 and (best is None or float(r["mAP50"])>best[0]): best=(float(r["mAP50"]),t)
print(best[1])
PY
)
echo "BEST_RATIO_FROM_A=$BEST $(date -Is)"
ft $BEST; kd $BEST
echo "CHAIN_FINISHED $(date -Is)"
