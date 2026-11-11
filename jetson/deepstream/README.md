# Đo pipeline DeepStream của Edge

`bench_deepstream.py` chạy đúng lớp `DeepStreamStream` của dịch vụ edge (nvurisrcbin x N, nvstreammux, nvinfer, nvtracker, hai probe Python) với N camera là N bản của một video phát vòng lặp, không chờ nhịp. Ra: FPS mỗi camera, FPS tổng, độ trễ trung vị và p95 (từ lúc lô rời nvstreammux đến sau nvtracker, không gồm giải mã và chờ ghép lô), số đối tượng mỗi khung, số lõi CPU.

| Tệp | Việc |
|---|---|
| `build_engines.sh` | Dựng engine batch động 1 đến 16 từ ONNX, trên thiết bị sẽ chạy |
| `run_deepstream.sh` | Trong container: lặp qua engine, số camera, số lần đo; ghi jsonl |
| `summarize_deepstream.py` | Trung vị các lần chạy, in bảng Markdown |
| `sim_563.sh` | Máy chủ 563: chạy `run_deepstream.sh` trong `edge-ds:dev`, `JET=1` giả lập Orin Nano (MPS 10%, 1005 MHz, 8 GB, 6 lõi CPU) |

## Mô phỏng trên 563

Cần mã edge ở `dsbench/src` (chép `app/services/edge/src/edge` và `app/package/edge_link/src`) và `dsbench/data/sample.mp4`.

    JET=1 TAG=a REPEAT=3 SECONDS_EACH=20 CAMS="1 2 4 8" \
    ENGINES="/results/engines16/G_fp32.engine:Base-FP32:fp32 /results/engines16/G_fp16.engine:Base-FP16:fp16 /results/engines16/B_ds_qatdet.engine:Mo-hinh-de-xuat:int8" \
    bash sim_563.sh
    python3 summarize_deepstream.py out/ds_a.jsonl

Chỉ đo khi GPU rảnh. Đối chiếu bằng một engine đã biết (Prune-FT-QAT) trước và sau để loại số bị nhiễu.

## Trên Jetson

Chạy trong container `deepstream-l4t` đúng với JetPack, dựng engine tại chỗ bằng `build_engines.sh`, rồi `EXTRA=--no-unified-memory bash run_deepstream.sh`.
