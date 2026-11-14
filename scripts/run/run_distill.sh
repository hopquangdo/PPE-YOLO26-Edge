#!/usr/bin/env bash
# Chưng cất bản B (CrossKD + PKD + trọng số đồng thuận hai nhánh), cấu hình của đồ án:
# teacher YOLO26s-SHO đóng băng, siêu tham số SHO của YOLO26n, ảnh 960, 100 epoch, dis = 0.14.
#
# Cách dùng (chạy từ thư mục gốc repo):
#   bash scripts/run/run_distill.sh <teacher.pt> <student.pt> [seed ...]
#
#   student = yolo26n.pt                      -> chưng cất YOLO26s -> YOLO26n
#   student = <prune>/p50/yolo26_pruned.pt    -> phục hồi model đã prune (tự nhận ra nhờ maskbndict)
#   không ghi seed -> seed 0; ghi nhiều seed -> chạy lần lượt từng seed
#
# Biến môi trường tuỳ chọn: DATA (mặc định dataset/ppe9/ppe-all.yaml), DEVICE (0), PROJECT (runs/distill),
#   WORKERS (8), PY (python). Ví dụ: DEVICE=1 bash scripts/run/run_distill.sh t.pt p50.pt 0 1 2
#
# Kết quả: $PROJECT/kd-<tên student>-s<seed>/weights/best_clean.pt  (đã bỏ projector, dùng cho đánh giá/QAT/export)
set -euo pipefail
cd "$(dirname "$0")/../.."

if [ $# -lt 2 ]; then
  sed -n '2,15p' "$0"; exit 1
fi
TEACHER=$1; STUDENT=$2; shift 2
SEEDS=${*:-0}
DATA=${DATA:-dataset/ppe9/ppe-all.yaml}
DEVICE=${DEVICE:-0}
PROJECT=${PROJECT:-runs/distill}
WORKERS=${WORKERS:-8}
PY=${PY:-python}
[ -x .venv/bin/python ] && [ "$PY" = python ] && PY=.venv/bin/python

for f in "$TEACHER" "$STUDENT" "$DATA"; do [ -f "$f" ] || { echo "không thấy file: $f"; exit 1; }; done
mkdir -p "$PROJECT/logs"
STEM=$(basename "$STUDENT" .pt)

for S in $SEEDS; do
  NAME=kd-$STEM-s$S
  echo "[$(date -Is)] bắt đầu $NAME (log: $PROJECT/logs/$NAME.log)"
  $PY scripts/2_compress/distill.py --teacher "$TEACHER" --student "$STUDENT" --data "$DATA" --seed "$S" \
      --device "$DEVICE" --workers "$WORKERS" --project "$PROJECT" --name "$NAME" --exist-ok \
      2>&1 | tee "$PROJECT/logs/$NAME.log"
  echo "[$(date -Is)] xong $NAME -> $PROJECT/$NAME/weights/best_clean.pt"
done
