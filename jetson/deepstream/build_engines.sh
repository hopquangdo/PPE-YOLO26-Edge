#!/bin/bash
# Dựng engine batch động (1 đến 16, tối ưu ở 8) từ ONNX, TRÊN thiết bị sẽ chạy (engine không chuyển giữa các GPU).
# Trong container DeepStream:  BUILD_LIST="onnx:tên:fp32|fp16|int8 ..." OUTDIR=/results bash build_engines.sh
T=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}; E=${OUTDIR:-/results}/engines16; mkdir -p $E
S="--minShapes=images:1x3x960x960 --optShapes=images:8x3x960x960 --maxShapes=images:16x3x960x960"
for item in $BUILD_LIST; do
  onnx=${item%%:*}; rest=${item#*:}; name=${rest%%:*}; kind=${rest#*:}
  [ -f $E/$name.engine ] && { echo "bỏ qua $name"; continue; }
  case $kind in int8) P="--int8 --fp16";; fp32) P="";; *) P="--fp16";; esac
  $T --onnx=$onnx --saveEngine=$E/$name.engine $S $P --memPoolSize=workspace:2048 > $E/${name}_build.log 2>&1
  echo "dựng $name exit=$?"
done
