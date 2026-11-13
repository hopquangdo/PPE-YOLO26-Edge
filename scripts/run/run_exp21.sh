#!/usr/bin/env bash
# exp21: lane B. Waits until the notebook finishes the 50% finetune (RAM frees up), then finetunes 80, 70, 10, 20 with the same config as lane A.
cd /home/ubuntu/dqh/yolo-ppe-optimizer
until [ -f runs/exp16-ppe9-sho/summary/n-sho-finetune-p50.csv ]; do sleep 60; done
echo "LANE B START $(date -Is)"
exec ./run_exp20.sh 80 70 10 20
