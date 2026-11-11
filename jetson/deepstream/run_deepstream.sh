#!/bin/bash
# Chạy TRONG container DeepStream có gói edge (edge-ds:dev trên máy chủ, hoặc image deepstream-l4t trên Jetson).
#   ENGINES="đường_dẫn.engine:tên:fp16|int8|fp32 ..."   engine batch động, dựng bằng trtexec (xem build_engines.sh)
#   CAMS="1 2 4 8"  REPEAT=3  SECONDS_EACH=20  VIDEO=/data/sample.mp4  OUT=/results/ds_<TAG>.jsonl
# Mỗi (engine, số camera) đo REPEAT lần; summarize_deepstream.py lấy trung vị các lần.
HERE="$(cd "$(dirname "$0")" && pwd)"
CAMS=${CAMS:-"1 2 4 8"}; REPEAT=${REPEAT:-3}; SECONDS_EACH=${SECONDS_EACH:-20}
VIDEO=${VIDEO:-/data/sample.mp4}; OUT=${OUT:-/results/ds_${TAG:-run}.jsonl}
EXTRA=${EXTRA:-}   # ví dụ EXTRA=--no-unified-memory trên Jetson
: > "$OUT"
for item in $ENGINES; do
  eng=${item%%:*}; rest=${item#*:}; name=${rest%%:*}; prec=${rest#*:}
  for n in $CAMS; do
    for r in $(seq 1 $REPEAT); do
      line=$(python3 "$HERE/bench_deepstream.py" --engine "$eng" --precision "$prec" --cameras "$n" --video "$VIDEO" \
             --seconds "$SECONDS_EACH" $EXTRA 2>&1 | grep '^{' | tail -1)
      [ -z "$line" ] && { echo "LỖI $name cams=$n run=$r"; continue; }
      echo "$line" | python3 -c "import sys,json;d=json.loads(sys.stdin.read());d['model']='$name';d['run']=$r;print(json.dumps(d,ensure_ascii=False))" | tee -a "$OUT"
    done
  done
done
echo DONE
