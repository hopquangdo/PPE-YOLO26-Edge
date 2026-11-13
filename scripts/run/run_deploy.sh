#!/bin/bash
# pm2 on the 563 server: ONNX -> engines -> latency (Jetson-like limits, 3 repeats) -> engine mAP -> DeepStream pipeline.
#   pm2 start scripts/run/run_deploy.sh --name deploy --no-autorestart
# Set A_CKPT, B_CKPT, DENSE_CKPT (QAT checkpoints) and BASE_PT (YOLO26n baseline) before starting.
# Outputs in runs/deploy/: onnx/, engines/, bench_r{1,2,3}.jsonl, eval/*.json, pipeline.jsonl, progress.txt.
set -u
cd /home/ubuntu/dqh/yolo-ppe-optimizer
R=runs/deploy; mkdir -p $R/onnx $R/eval
P=$R/progress.txt
export QAT_DETECT_INT8=1 PYTHONPATH=/home/ubuntu/dqh/pq-2.2.1:/home/ubuntu/dqh/pq-2.2.1/deps
PY=.venv/bin/python
IMAGE=${IMAGE:-edge-ds:dev}
log() { echo "$(date +%F\ %H:%M) $*" | tee -a $P; }

log "export start"
for item in "${A_CKPT:-}:A_qat" "${B_CKPT:-}:B_qat" "${DENSE_CKPT:-}:dense_qat"; do
  ck=${item%%:*}; name=${item#*:}
  [ -n "$ck" ] && [ ! -f $R/onnx/$name.onnx ] && $PY scripts/3_quantize/tie_qat_scales.py --checkpoint $ck --out-onnx $R/onnx/$name.onnx --imgsz 960 > $R/onnx/$name.log 2>&1
done
[ -n "${BASE_PT:-}" ] && [ ! -f $R/onnx/base.onnx ] && $PY scripts/6_deploy/export_onnx.py --weights $BASE_PT --out $R/onnx/base.onnx > $R/onnx/base.log 2>&1
log "export done"

docker run --rm --gpus all -v "$PWD":/work -w /work $IMAGE bash scripts/6_deploy/build_all.sh /work/$R/engines
log "build done"

ENGS=$(ls $R/engines/*.engine | sed 's#^#/work/#')
for r in 1 2 3; do
  bash scripts/6_deploy/jetson_like.sh python3 scripts/6_deploy/bench_engine.py $ENGS --out /work/$R/bench_r$r.jsonl
done
log "bench done"

for e in $R/engines/*.engine; do
  $PY scripts/6_deploy/eval_engine.py $e --out $R/eval/$(basename $e .engine).json
done
log "eval done"

docker run --rm --gpus all --ipc=host -v "$PWD":/work -w /work -v /home/ubuntu/dqh/data:/data:ro $IMAGE \
  bash scripts/6_deploy/deepstream/bench_pipeline.sh /work/$R/engines/A_int8.engine /work/$R/pipeline.jsonl
log "DEPLOY_DONE"
