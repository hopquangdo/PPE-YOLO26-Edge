#!/bin/bash
# B chưng cất 50%: đo trước, rồi QAT, rồi đo QAT; một lane GPU
cd /home/ubuntu/dqh/yolo-ppe-optimizer
E=$PWD/runs/exp16-ppe9-sho
export MLFLOW_ALLOW_FILE_STORE=true
export PYTHONPATH=/home/ubuntu/dqh/pq-2.2.1:/home/ubuntu/dqh/pq-2.2.1/deps
EVALS="all=dataset/ppe9/ppe-all.yaml baseline=dataset/ppe9/eval-baseline.yaml client1=dataset/ppe9/eval-client1.yaml client2=dataset/ppe9/eval-client2.yaml client3=dataset/ppe9/eval-client3.yaml client4=dataset/ppe9/eval-client4.yaml"
.venv/bin/python scripts/4_eval/eval_sets.py --name n-kdB-distill-p50 --model $E/kdB/n-kdB-distill-p50/weights/best.pt --eval $EVALS --imgsz 960 --batch 8 --device 0 --out $E > $E/logs/eval-n-kdB-distill-p50.log 2>&1
echo EVAL_DISTILL_DONE
bash run_qatBd50_v2.sh
.venv/bin/python scripts/4_eval/eval_sets.py --name n-kdB-dqat2-p50 --no-fuse --model $E/kdB/n-kdB-dqat2-p50/weights/best.pt --eval $EVALS --imgsz 960 --batch 8 --device 0 --out $E > $E/logs/eval-n-kdB-dqat2-p50.log 2>&1
echo EVALBD_FINISHED
