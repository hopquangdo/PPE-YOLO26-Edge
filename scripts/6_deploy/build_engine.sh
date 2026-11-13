#!/bin/bash
# ONNX -> TensorRT engine with trtexec (the same flags as the engines in the report).
#
#   bash scripts/6_deploy/build_engine.sh ONNX NAME int8|fp16 [OUT_DIR]
#
# int8: for a Q/DQ ONNX (QAT, from 3_quantize/tie_qat_scales.py) -> "--int8 --fp16", TensorRT follows the Q/DQ nodes and
#       keeps what is not quantized (the two attention blocks) in FP16.
# fp16: for a plain ONNX (export_onnx.py).
# Input 960x960, dynamic batch 1..8 (opt 4), so one engine serves every camera count of a node.
# Run it where the engine will be used (inside the DeepStream container, or on the Jetson): an engine is tied to the GPU
# and the TensorRT version that built it.
# Writes OUT_DIR/NAME.engine, NAME_build.log and NAME_layer.json (layer precisions, for counting INT8 / Reformat layers).
set -u
ONNX=$1; NAME=$2; PREC=$3; OUT=${4:-runs/deploy/engines}
T=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
IMG=${IMGSZ:-960}
mkdir -p "$OUT"
case $PREC in
  int8) P="--int8 --fp16" ;;
  fp16) P="--fp16" ;;
  *) echo "precision must be int8 or fp16"; exit 2 ;;
esac
if [ -f "$OUT/$NAME.engine" ] && [ -z "${FORCE:-}" ]; then echo "skip $NAME (exists, FORCE=1 to rebuild)"; exit 0; fi
$T --onnx="$ONNX" --saveEngine="$OUT/$NAME.engine" \
   --minShapes=images:1x3x${IMG}x${IMG} --optShapes=images:4x3x${IMG}x${IMG} --maxShapes=images:8x3x${IMG}x${IMG} \
   $P --memPoolSize=workspace:2048 --timingCacheFile="$OUT/timing.cache" \
   --exportLayerInfo="$OUT/${NAME}_layer.json" --profilingVerbosity=detailed > "$OUT/${NAME}_build.log" 2>&1
rc=$?
echo "built $NAME exit=$rc size=$(stat -c %s "$OUT/$NAME.engine" 2>/dev/null || echo -)"
exit $rc
