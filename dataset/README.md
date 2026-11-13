# Bộ dữ liệu PPE (bản cuối)

Mọi thư mục dữ liệu dùng chung một cấu trúc: `train/`, `valid/`, `test/`, mỗi phần có `images/` và `labels/`
(nhãn YOLO), kèm `data.yaml` và `classes.txt`. Tất cả đều dùng 9 lớp với cùng thứ tự id:

0 person, 1 helmet, 2 no_helmet, 3 vest, 4 no_vest, 5 gloves, 6 no_gloves, 7 boots, 8 no_boots

| Thư mục | Nội dung | Train / valid / test | Ghi chú |
|---|---|---|---|
| `BASELINE/v1` | Data Hải, view ngang | 2218 / 273 / 274 | Chia theo cụm cảnh |
| `BASELINE/v2` | Data bổ sung, view ngang | 861 / 107 / 107 | Chia theo cụm cảnh |
| `CLIENT 1` | Client 1 | 696 / 106 / 164 | Đã đổi id lớp theo BASELINE |
| `CLIENT 2` | Top-down | 197 / 10 / 10 | Nhãn 9 lớp gốc. Train gồm 109 ảnh AI gốc và 88 ảnh thật; ảnh `_aug` đã bỏ |
| `CLIENT 3` | Client 3 (Roboflow) | 672 / 191 / 96 | Đã đổi id lớp theo BASELINE |
| `CLIENT 4` | Client 4 | 1277 / 273 / 273 | Chỉ có 7 lớp, không có boots, no_boots. Đã đổi id lớp theo BASELINE |

`ppe-all.yaml` gom train, valid, test của cả sáu nguồn: 5921 / 960 / 924 ảnh. Ảnh `_aug` có sẵn đã bỏ (để YOLO tự tăng cường). Dùng trực tiếp:
`yolo train data=dataset/ppe-all.yaml`.

`classes_original.txt` trong CLIENT 1, 3, 4 ghi thứ tự lớp gốc của client, trước khi đổi id.

## Lưu ý

- CLIENT 4 không có boots, no_boots; BASELINE/v2 chỉ có no_boots (không có boots).
- Quét trùng ảnh (pHash) giữa valid, test và train: CLIENT 3 có 9 ảnh valid và 3 ảnh test gần giống ảnh train;
  CLIENT 4 có 1 ảnh test; các nguồn khác không có. Chưa loại bỏ.
