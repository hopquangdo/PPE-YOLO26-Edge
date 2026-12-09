# notebooks/waste

Chuỗi nén YOLO26s cho bộ rác ba lớp, cấu hình mặc định theo Kaggle. Dataset Kaggle `hopquangdo/waste-edgeai-cib` (common.py tự tìm `waste-3cls.yaml` dưới `/kaggle/input`); mỗi notebook đặt tên trên Kaggle đúng như cột Kaggle và thêm output của các notebook ở cột Cần làm input.

| Notebook | Kaggle | Bước | Cần |
|---|---|---|---|
| `00_eda` | `waste-00-eda` | phân tích dữ liệu | dữ liệu |
| `01_sho` | `waste-01-sho` | tìm siêu tham số bằng SHO | dữ liệu |
| `02_base` | `waste-02-base` | mô hình gốc YOLO26s | dữ liệu, 01 nếu có |
| `03_sparsity_prune` | `waste-03-sparsity-prune` | thưa hóa, cắt 30% theo bội K = 32 | 02 |
| `04a_finetune` | `waste-04a-finetune` | phục hồi bằng tinh chỉnh | 03 |
| `04b_distill` | `waste-04b-distill` | phục hồi bằng chưng cất, **giữ lại nhưng mặc định không chạy** | 02, 03 |
| `05_qat_export` | `waste-05-qat-export` | QAT INT8, xuất ONNX | 04a (04b nếu bật nhánh distill) |
| `06_eval` | `waste-06-eval` | chọn ngưỡng tin cậy, đánh giá | 02–05 |
