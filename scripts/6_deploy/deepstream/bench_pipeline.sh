#!/bin/bash
# Whole-system FPS on the DeepStream pipeline of the edge service (ds_bench.py), inside the edge-ds container.
#
#   bash scripts/6_deploy/deepstream/bench_pipeline.sh ENGINE [OUT]
#
# Needs the edge code at /srv/edge/src and the videos /data/sample.mp4 (native rate) and /data/sample15.mp4 (15 fps copy).
#   1. 4 cameras at 15 fps, 60 s, 3 repeats
#   2. 8 and 16 cameras at 15 fps, 45 s (how many cameras fit)
#   3. 4 cameras saturated (the file as fast as it goes), 30 s
# One JSON line per run: fps per camera and total, gap p50/p95/p99 between frames of a camera, GPU use and memory.
set -u
ENG=$1; OUT=${2:-/work/runs/deploy/pipeline.jsonl}
D=$(dirname "$0")
M=$(basename "$ENG" .engine)
mkdir -p "$(dirname "$OUT")"
run() { VIDEO=$1 WARM=8 python3 "$D/ds_bench.py" "$ENG" "$2" "$3" "$4" 2>&1 | grep "^RESULT" | sed "s/^RESULT {/{\"model\":\"$M\",\"mode\":\"$5\",/" | tee -a "$OUT"; }
for rep in 1 2 3; do run /data/sample15.mp4 4 60 15 "paced4_r$rep"; done
for n in 8 16; do run /data/sample15.mp4 $n 45 15 "paced$n"; done
run /data/sample.mp4 4 30 0 saturated
