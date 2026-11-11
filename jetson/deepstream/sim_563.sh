#!/bin/bash
# Chạy trên MÁY CHỦ 563 (root): đo pipeline DeepStream với GPU bị giới hạn như Jetson Orin Nano
# (10% SM qua MPS, xung nhịp 1005 MHz, 8 GB bộ nhớ ghim, 6 lõi CPU, 8 GB RAM), cùng cách giả lập với b16/go_b16.sh.
#   JET=1 TAG=a ENGINES="/results/engines16/G_fp32.engine:Base-FP32:fp32 /results/engines16/B_ds_qatdet.engine:Mo-hinh-de-xuat:int8" bash sim_563.sh
# Không đặt JET=1 thì chạy không giới hạn (chỉ để thử chức năng; số đó không dùng làm số đo).
# Chỉ chạy khi GPU rảnh: một lượt huấn luyện đang chạy cùng GPU làm số đo lệch.
D=/home/ubuntu/dqh/ds; K=$D/dsbench; RES=$D/night/results
mkdir -p $D/mps $D/mpslog $K/out
EXTRA=""
release() {
  echo quit | nvidia-cuda-mps-control 2>/dev/null
  nvidia-smi -rgc > /dev/null 2>&1
  sleep 2
  pgrep -af nvidia-cuda-mps | grep -v pgrep || echo "mps stopped"
  nvidia-smi --query-gpu=clocks.gr,clocks.max.gr --format=csv,noheader
}
if [ "$JET" = "1" ]; then
  trap release EXIT
  nvidia-smi -lgc 1005,1005 > /dev/null 2>&1 && echo "clocks locked at 1005 MHz"
  export CUDA_MPS_PIPE_DIRECTORY=$D/mps CUDA_MPS_LOG_DIRECTORY=$D/mpslog
  nvidia-cuda-mps-control -d
  echo "set_default_device_pinned_mem_limit 0 8G" | nvidia-cuda-mps-control
  EXTRA="-v $D/mps:/mps -e CUDA_MPS_PIPE_DIRECTORY=/mps --ipc=host -e CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=10"
  CPUS="--cpuset-cpus=8-13 --memory=8g"
fi
docker run --rm --gpus all --net host $CPUS $EXTRA -e ENGINES="$ENGINES" -e CAMS="$CAMS" -e REPEAT="$REPEAT" -e SECONDS_EACH="$SECONDS_EACH" \
  -e TAG="$TAG" -e VIDEO=/data/sample.mp4 -e OUT=/out/ds_${TAG:-run}.jsonl \
  -v $RES:/results:ro -v $K:/k:ro -e PYTHONPATH=/k/src -v $K/data:/data:ro -v $K/out:/out \
  edge-ds:dev bash /k/run_deepstream.sh 2>&1 | grep -E "^\{|LỖI|DONE"
