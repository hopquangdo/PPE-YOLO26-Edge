#!/usr/bin/env bash
# exp18: finish YOLO26s default training (the first attempt died of OOM), score it, then continue the n-sho compression chain.
# Every step is resumable: finished runs are skipped, the interrupted sparsity run continues from its last epoch.
set -eo pipefail
cd /home/ubuntu/dqh/yolo-ppe-optimizer
export MLFLOW_ALLOW_FILE_STORE=true  # Ultralytics still opens a local MLflow store; newer MLflow refuses it without this
E=runs/exp16-ppe9-sho
echo "START $(date -Is)"
.venv/bin/python scripts/1_sho/experiment.py --model weights/yolo26s.pt --data dataset/ppe9/ppe-all.yaml --space optim --optimizer AdamW \
  --pop 6 --gmax 3 --parallel 2 --proxy-epochs 10 --proxy-imgsz 640 --proxy-batch 32 --proxy-close-mosaic 2 \
  --epochs 100 --imgsz 960 --batch 16 --patience 30 --workers 8 --seed 0 --device 0 --out $E/sho-s
[ -f $E/summary/s-default.csv ] || .venv/bin/python scripts/4_eval/eval_sets.py --name s-default --model $E/sho-s/train/baseline/weights/best.pt \
  --eval all=dataset/ppe9/ppe-all.yaml baseline=dataset/ppe9/eval-baseline.yaml client1=dataset/ppe9/eval-client1.yaml \
  client2=dataset/ppe9/eval-client2.yaml client3=dataset/ppe9/eval-client3.yaml client4=dataset/ppe9/eval-client4.yaml \
  --imgsz 960 --batch 8 --device 0 --out $E
.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/ppe/05_compress.ipynb
echo "PIPELINE_FINISHED $(date -Is)"
