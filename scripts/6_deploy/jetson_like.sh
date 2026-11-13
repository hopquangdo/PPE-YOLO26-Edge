#!/bin/bash
# Runs a command on a desktop GPU limited like a Jetson Orin Nano (the "nền tảng mô phỏng" of the report):
# graphics clock locked at 1005 MHz, 10% of the SMs through CUDA MPS, 8 GB pinned memory, 6 CPU cores, 8 GB RAM.
# Needs root (nvidia-smi -lgc, MPS daemon) and docker with the DeepStream/TensorRT image (default edge-ds:dev).
#
#   sudo bash scripts/6_deploy/jetson_like.sh python3 /work/scripts/6_deploy/bench_engine.py /work/runs/deploy/engines/A_int8.engine
#
# The repo is mounted at /work inside the container. Limits are released on exit.
set -u
IMAGE=${IMAGE:-edge-ds:dev}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
MPS=${MPS_DIR:-/tmp/jetson_like_mps}
mkdir -p "$MPS/pipe" "$MPS/log"
release() {
  echo quit | CUDA_MPS_PIPE_DIRECTORY=$MPS/pipe nvidia-cuda-mps-control 2>/dev/null
  nvidia-smi -rgc > /dev/null 2>&1
  echo "limits released"
}
trap release EXIT
nvidia-smi -lgc 1005,1005 > /dev/null && echo "clocks locked at 1005 MHz"
export CUDA_MPS_PIPE_DIRECTORY=$MPS/pipe CUDA_MPS_LOG_DIRECTORY=$MPS/log
nvidia-cuda-mps-control -d
echo "set_default_device_pinned_mem_limit 0 8G" | nvidia-cuda-mps-control
docker run --rm --gpus all --net host --ipc=host --cpuset-cpus=${CPUS:-8-13} --memory=8g \
  -v "$MPS/pipe":/mps -e CUDA_MPS_PIPE_DIRECTORY=/mps -e CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=10 \
  -v "$REPO":/work -w /work "$IMAGE" "$@"
