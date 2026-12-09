# Notebooks — exp12: PPE 5 lớp, YOLO26 s→n, cắt tỉa, distill, QAT

> **Lưu ý.** Các notebook ở đây là bản điều phối ban đầu; chuỗi nén của exp16 (PPE 9 lớp) chạy bằng `scripts/run/*.sh`. Notebook exp12 đến exp15 (dense, thưa hóa, QAT, mô phỏng Jetson, 1280) đã chuyển vào `archive/legacy_exp01-15.zip`, bảng mô tả bên dưới chỉ còn đúng cho `00` đến `05`.


Mỗi notebook ứng với một phần của paper (`reports/ppe_paper`). Notebook chỉ điều phối: huấn luyện và đánh giá nằm trong
`scripts/*.py`, kết quả đọc lại từ `runs/exp12-ppe5-distill/{summary,per_class}/*.csv`. Bước nào đã có kết quả sẽ tự bỏ qua,
nên chạy lại từ đầu bất kỳ lúc nào cũng an toàn. Cấu hình dùng chung (lớp, tập đánh giá, độ phân giải, đường dẫn) ở `common.py`.

| Notebook | Mục paper | Nội dung | Chạy ở | Thời gian |
|---|---|---|---|---|
| `01_dataset` | §3 | `ppe_v2` 9 lớp → `ppe_v2_5cls` (person, helmet, no_helmet, vest, no_vest); rò rỉ, độ khó | server / local | ~10 phút |
| `02_dense` | §4.1, §6.1 | teacher YOLO26s và student YOLO26n, 960, 100 epoch | server | ~5 giờ |
| `03_sparsity_prune_recover` | §4.2–4.3, §6.2–6.3 | thưa hóa (sr 0,005) → cắt p30…p80 → phục hồi p50 bằng fine-tune và distill (ablation) → quét tỉ lệ | server | ~8 giờ + ~10 giờ quét |
| `04_qat_export` | §4.4, §6.1 | QAT INT8 cho nhánh phục hồi tốt hơn (`QAT_BOTH=1`: cả hai), ONNX Q/DQ | server | ~1–2 giờ |
| `05a_orin_nano_simulation` | §7 | mô phỏng Orin Nano trên RTX 3090 (MPS + khóa xung, TensorRT 10.3): FPS mô hình và đầu cuối | server, **khi GPU rảnh** | ~1 giờ |
| `05b_jetson_benchmark` | §7 | đo thật trên Jetson: độ trễ mô hình, FPS tuần tự so với vflow; kiểm chứng 05a | Jetson | ~1 giờ |
| `06_paper_results` | §6–7 | không huấn luyện: sinh mọi bảng/hình vào `reports/ppe_paper/{tables,figures}` | bất kỳ | ~1 phút |

## Đánh giá

Ba tập, mỗi tập có val và test, chia theo cảnh (không có ảnh gần trùng với train):

| Tập | Gồm | val / test |
|---|---|---|
| Tổng hợp (`all`) | view ngang + top-down thật | 390 / 391 ảnh |
| View ngang (`baseline`) | Data Hải + Data bổ sung | 380 / 381 ảnh |
| Top-down (`topdown`) | top-down ảnh thật | 10 / 10 ảnh |

Chỉ số chính mAP50, phụ mAP50-95, luôn tính đủ 5 lớp trên cả ba tập. Checkpoint luôn chọn theo
val `all`, test chỉ để báo cáo. Train dùng toàn bộ: view ngang + top-down (ảnh thật, ảnh sinh, bản tăng cường).

## Chạy trên server 563

```bash
cd /home/ubuntu/dqh/yolo-ppe-optimizer
pm2 start ./run_exp12.sh --name exp12 --no-autorestart   # 01 → 02 → 03 (p50) → 04 → 03 (quét tỉ lệ) → 06
pm2 logs exp12
```

Notebook cũ (exp01–10c) đã được lưu trong `runs/_archive/notebooks_exp01-10c.zip`.
