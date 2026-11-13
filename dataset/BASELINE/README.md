# Bộ dữ liệu PPE

Bộ dữ liệu phát hiện trang bị bảo hộ lao động gồm 4 549 ảnh thu thập từ internet. Định dạng YOLO (một tệp `.txt` cho
mỗi ảnh, `class x_center y_center width height` chuẩn hóa về 0–1). Ảnh dùng chung cho mọi bộ nhãn.

## Cấu trúc

| Thư mục / tệp | Nội dung |
|---|---|
| `images/` | Toàn bộ ảnh |
| `label9/` | Nhãn gốc 9 lớp, phẳng: `label9/<tên ảnh>.txt`, kèm `classes.txt` |
| `labels/` | Nhãn 5 lớp, suy ra từ `label9/` |
| `splits/` | Danh sách ảnh train / valid / test |
| `ppe-5cls*.yaml`, `ppe-9cls.yaml` | Cấu hình huấn luyện |

Ultralytics tìm nhãn bằng cách đổi `/images/` thành `/labels/` trong đường dẫn ảnh, nên `images/` + `labels/` dùng
trực tiếp được cho 5 lớp. Nhãn 9 lớp nằm phẳng trong `label9/` nên không dùng trực tiếp; muốn huấn luyện 9 lớp cần dựng
cây `images/` + `labels/` riêng (chưa có).

## Lớp

| id | Lớp | Hộp | Tỉ lệ |
|---|---|---|---|
| 0 | person | 16 630 | 24,4 % |
| 1 | helmet | 9 921 | 14,6 % |
| 2 | no_helmet | 5 222 | 7,7 % |
| 3 | vest | 9 118 | 13,4 % |
| 4 | no_vest | 5 898 | 8,7 % |
| 5 | gloves | 6 205 | 9,1 % |
| 6 | no_gloves | 4 056 | 6,0 % |
| 7 | boots | 7 535 | 11,1 % |
| 8 | no_boots | 3 563 | 5,2 % |

Tổng 68 148 hộp (nhãn `label9/`). 210 ảnh không có hộp nào, được giữ làm ảnh nền. Các lớp `gloves`, `no_gloves`,
`boots`, `no_boots` có hộp rất nhỏ (median khoảng 2–4 % bề rộng ảnh), nên bản 5 lớp bỏ chúng đi (id 0–4 giữ nguyên).

Tạo nhãn 5 lớp từ nhãn 9 lớp: `python scripts/make_5cls_labels.py`.

## Cách chia train / valid / test

Chia theo **cảnh**, không chia theo ảnh, để các khung hình gần giống nhau không rơi vào hai tập khác nhau.

1. Tính embedding DINOv2 cho mọi ảnh.
2. Phân cụm theo embedding; ảnh cùng video và ảnh có pHash gần nhau (Hamming ≤ 10) luôn chung một cụm.
3. Gán nguyên cụm vào train / valid / test theo tỉ lệ 80 / 10 / 10, chọn sao cho tỉ lệ hộp của từng lớp và tỉ lệ ảnh
   sát mục tiêu (`search_split` trong `scripts/resplit_dataset.py`).
4. Kiểm tra rò rỉ: cosine lớn nhất giữa mỗi ảnh valid/test và ảnh train.

Trạng thái: các hàm gom nhóm, tìm kiếm và kiểm tra rò rỉ có trong `scripts/resplit_dataset.py`. Bước phân cụm theo
embedding (bước 2) chưa được viết, và các tệp trong `splits/` hiện là kết quả của lần chia cũ, chưa chia lại.
