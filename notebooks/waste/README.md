# notebooks/waste

Chuỗi nén YOLO26n cho bộ rác ba lớp, cấu hình mặc định theo Kaggle. Dataset Kaggle `hopquangdo/waste-edgeai-cib` (common.py tự tìm `waste-3cls.yaml` dưới `/kaggle/input`); mỗi notebook đặt tên trên Kaggle đúng như cột Kaggle và thêm output của các notebook ở cột Cần làm input.

| Notebook | Kaggle | Bước | Cần |
|---|---|---|---|
| `00_eda` | `waste-00-eda` | phân tích dữ liệu | dữ liệu |
| `01_sho` | `waste-01-sho` | tìm siêu tham số bằng SHO | dữ liệu |
| `02_base` | `waste-02-base` | mô hình gốc YOLO26n | dữ liệu, 01 nếu có |
| `02s_teacher` | `waste-02s-teacher` | YOLO26s cùng siêu tham số SHO, teacher của 04b; chạy song song với 02 | dữ liệu, 01 |
| `03_sparsity_prune` | `waste-03-sparsity-prune` | thưa hóa, cắt 30% theo bội K = 32 | 02 |
| `04a_finetune` | `waste-04a-finetune` | phục hồi bằng tinh chỉnh | 03 |
| `04b_distill` | `waste-04b-distill` | phục hồi bằng chưng cất từ YOLO26s, so với 04a | 02, 02s, 03 |
| `05_qat_export` | `waste-05-qat-export` | QAT INT8, xuất ONNX | 02, 04a, 04b |
| `06_eval` | `waste-06-eval` | chọn ngưỡng tin cậy, đánh giá | 02–05 |
