#!/usr/bin/env bash
# exp19: resume n-sho sparsity from epoch 43 to 200, then rerun prune, recovery and QAT from the finished sparsity checkpoint.
set -eo pipefail
cd /home/ubuntu/dqh/yolo-ppe-optimizer
export MLFLOW_ALLOW_FILE_STORE=true
E=runs/exp16-ppe9-sho
echo "START $(date -Is)"
sed -i "s/^workers: 16/workers: 8/" $E/train/n-sho-sparsity/args.yaml
.venv/bin/python scripts/2_compress/train_sparsity.py --weights $E/sho-n/train/sho/weights/best.pt --data dataset/ppe9/ppe-all.yaml --epochs 200 --patience 200 --batch 16 --imgsz 960 --sr 5e-3 --workers 8 --project $E/train --name n-sho-sparsity --exist-ok
mkdir -p $E/stale
for n in n-sho-sparsity n-sho-pruned-p50 n-sho-finetune-p50 n-sho-qat-p50; do
  mv $E/summary/$n.csv $E/stale/ 2>/dev/null || true
  mv $E/per_class/$n.csv $E/stale/pc-$n.csv 2>/dev/null || true
done
for d in train/n-sho-finetune-p50 train/n-sho-qat-p50 prune/n-sho-p50; do mv $E/$d $E/stale/$(basename $d)-old 2>/dev/null || true; done
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/ppe/05_compress.ipynb
echo "PIPELINE_FINISHED $(date -Is)"
