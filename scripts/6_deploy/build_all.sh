#!/bin/bash
# Builds the engines the report compares: the proposed model (branch A, QAT INT8), branch B (QAT INT8),
# the dense baseline (QAT INT8) and the YOLO26n baseline (FP16).
#
#   bash scripts/6_deploy/build_all.sh [OUT_DIR]
#
# Paths of the ONNX files can be overridden by env. The QAT ONNX come from 3_quantize/tie_qat_scales.py,
# the FP16 one from export_onnx.py.
set -u
D=$(dirname "$0")
OUT=${1:-runs/deploy/engines}
ONNX_DIR=${ONNX_DIR:-runs/deploy/onnx}
A_ONNX=${A_ONNX:-$ONNX_DIR/A_qat.onnx}
B_ONNX=${B_ONNX:-$ONNX_DIR/B_qat.onnx}
DENSE_ONNX=${DENSE_ONNX:-$ONNX_DIR/dense_qat.onnx}
BASE_ONNX=${BASE_ONNX:-$ONNX_DIR/base.onnx}

for item in "$A_ONNX:A_int8:int8" "$B_ONNX:B_int8:int8" "$DENSE_ONNX:dense_int8:int8" "$BASE_ONNX:base_fp16:fp16"; do
  onnx=${item%%:*}; rest=${item#*:}; name=${rest%%:*}; prec=${rest#*:}
  [ -f "$onnx" ] || { echo "missing $onnx, skip $name"; continue; }
  bash "$D/build_engine.sh" "$onnx" "$name" "$prec" "$OUT"
done
