#!/usr/bin/env bash
# exp24: one-lane queue. Replaces running lane A, the 50% continuation and the branch-B chain side by side (host OOM).
# 1) let lane A finish the 40% finetune + eval, then stop lane A before it starts 60%
# 2) let the 50% continuation finish (its eval rewrites summary/n-sho-finetune-p50.csv), then stop it so pm2 does not rerun it
# 3) branch B: eval kdB, sparsity (batch 8), prune, finetune + distill at 50%
# 4) branch A: remaining ratios 60 70 80 (run_exp20.sh, one lane)
# 5) pick the best branch-A ratio (>=40% fewer parameters) and run branch B finetune + distill there
# Every stage skips when its output exists, so re-running resumes at the next stage.
set -eo pipefail
cd /home/ubuntu/dqh/yolo-ppe-optimizer
export MLFLOW_ALLOW_FILE_STORE=true
A=$PWD/runs/exp16-ppe9-sho; K=$A/kdB; S=$K/sweep
mkdir -p $K/logs $S $A/summary
EVALS="all=dataset/ppe9/ppe-all.yaml baseline=dataset/ppe9/eval-baseline.yaml client1=dataset/ppe9/eval-client1.yaml client2=dataset/ppe9/eval-client2.yaml client3=dataset/ppe9/eval-client3.yaml client4=dataset/ppe9/eval-client4.yaml"
TEACHER=$A/sho-s/train/sho/weights/best.pt
T0=$(mktemp); echo "QUEUE_START $(date -Is)"

# 1) lane A: stop right after 40% is evaluated
until [ -f $A/summary/n-sho-finetune-p40.csv ] || [ -f $A/summary/n-sho-finetune-p60.csv ]; do sleep 15; done
until grep -q "DONE p40" /root/.pm2/logs/ppe9-ft-lane-a-out.log; do sleep 10; done
pm2 stop ppe9-ft-lane-a >/dev/null; sleep 5; pkill -f "sweep/p60/yolo26_pruned.pt" || true
echo "LANE_A_PAUSED $(date -Is)"

# 2) 50% continuation: wait for its final eval, then stop it
until [ $A/summary/n-sho-finetune-p50.csv -nt $T0 ]; do sleep 60; done
sleep 30; pm2 stop ppe9-ft-p50-cont >/dev/null || true
echo "P50_CONT_DONE $(date -Is)"

evalm() {  # name model
  [ -f $A/summary/$1.csv ] && return
  .venv/bin/python scripts/4_eval/eval_sets.py --name $1 --model $2 --eval $EVALS --imgsz 960 --batch 8 --device 0 --out $A > $K/logs/eval-$1.log 2>&1
}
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

# 3) branch B
evalm n-kdB $K/yolo26n_sho_kdB_s1.pt
if [ ! -f $A/summary/n-kdB-sparsity.csv ]; then
  [ -d $K/n-kdB-sparsity ] && mv $K/n-kdB-sparsity $K/stale-sparsity-$(date +%s) || true
  .venv/bin/python scripts/2_compress/train_sparsity.py --weights $K/yolo26n_sho_kdB_s1.pt --data dataset/ppe9/ppe-all.yaml --epochs 200 --patience 200 --batch 8 --imgsz 960 --sr 5e-3 --workers 2 --project $K --name n-kdB-sparsity --exist-ok > $K/logs/n-kdB-sparsity.log 2>&1
  evalm n-kdB-sparsity $K/n-kdB-sparsity/weights/last.pt
fi
echo "DONE sparsity $(date -Is)"
for t in 10 20 30 40 50 60 70 80; do
  [ -f $S/p$t/yolo26_pruned.pt ] || .venv/bin/python scripts/2_compress/prune.py --weights $K/n-kdB-sparsity/weights/last.pt --model-size n --prune-ratio 0.$t --save-dir $S/p$t > $S/prune-p$t.log 2>&1
  evalm n-kdB-pruned-p$t $S/p$t/yolo26_pruned.pt
done
echo "DONE prune $(date -Is)"
ft 50; kd 50

# 4) branch A remaining ratios, one lane
./run_exp20.sh 60 70 80 >> $A/logs/exp24-laneA.log 2>&1

# 5) best branch-A ratio -> branch B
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
echo "QUEUE_FINISHED $(date -Is)"
