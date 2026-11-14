# scripts/

Mã của thí nghiệm hiện tại (exp16: PPE 9 lớp, YOLO26n-SHO, chuỗi nén hai nhánh A và B). Mã cũ nằm trong `archive/legacy_exp01-15.zip`.

Thư mục đánh số theo thứ tự các bước của chuỗi. Thuật toán SHO và hàm mục tiêu nằm trong package `ultralytics/engine/sho/`. Mọi script đều chạy từ thư mục gốc repo, ví dụ `python scripts/2_compress/prune.py ...`.

| Thư mục | Tệp | Vai trò |
|---|---|---|
| `1_sho/` | `search.py`, `experiment.py` | tìm siêu tham số bằng SHO và chạy thí nghiệm SHO |
| `2_compress/` | `train_sparsity.py` | huấn luyện thưa hóa với phạt L1 lên $\gamma$ của BatchNorm |
| | `prune.py`, `check_prune.py` | cắt kênh theo ngưỡng toàn cục và kiểm tra mô hình đã cắt |
| | `finetune.py` | tinh chỉnh sau cắt (nhánh B) |
| | `distill.py` | chưng cất bản B (CrossKD + PKD + trọng số đồng thuận hai nhánh), teacher YOLO26s-SHO; gọi qua `run/run_distill.py` |
| `3_quantize/` | `ptq.py` | lượng tử hóa sau huấn luyện INT8 |
| | `qat.py`, `tie_qat_scales.py`, `export_qat_onnx.py` | QAT INT8, đồng bộ thang lượng tử, xuất ONNX có Q/DQ |
| `4_eval/` | `eval_sets.py` | đánh giá trên 6 tập (all, baseline, client1 đến client4), val và test. Mô hình QAT/PTQ phải thêm `--no-fuse` |
| `5_report/` | `c6_agree.py`, `c6_render_cells.py` | chọn ảnh định tính và dựng ô ảnh (cần `pytorch-quantization`, chạy trên server) |
| | `analysis/` | phân tích lỗi Chương 6 (`anal.py`, `fail.py`, `c6fig*.py`) |
| `6_deploy/` | `export_onnx.py` | xuất ONNX cho mô hình không QAT (baseline YOLO26n); mô hình QAT dùng `3_quantize/tie_qat_scales.py` |
| | `build_engine.py` (`--all` cho cả bộ engine của báo cáo) | ONNX thành engine TensorRT bằng `trtexec`: 960, batch động 1–16 (tối ưu ở 8), INT8 (Q/DQ) hoặc FP16; build tại nơi chạy engine |
| | `bench_engine.py`, `edge_emu.py` | đo độ trễ GPU (median, p95, p99), FPS theo batch; `edge_emu.py` giới hạn GPU như Jetson Orin Nano (nền tảng mô phỏng) |
| | `eval_engine.py` | mAP của engine trên tập test gộp, kiểm tra build engine không tụt độ chính xác |
| | `deepstream/` | `config_infer.txt`, `labels.txt`, `ds_bench.py`, `bench_pipeline.py`: đo FPS toàn hệ thống trên pipeline DeepStream |
| `run/` | | script chạy pm2 trên server 563: `run_exp16`–`run_exp24` (SHO, thưa hóa, nhánh A/B), `run_full50.sh`, `run_kdB_ft_all.sh` (tinh chỉnh nhánh B mọi mức cắt), `run_qat{A50,B50,Ad50}.sh` (QAT), `run_deploy.py` (xuất, build engine, đo tốc độ, đo pipeline) |
