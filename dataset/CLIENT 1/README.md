# client1_clean — Client 1 (hầm, thiếu sáng) đã sửa theo báo cáo đánh giá dữ liệu

Dữ liệu gốc (`client1_v1/`, `client1_v2/`) giữ nguyên. Thư mục này là bản đã sửa, 9 lớp giữ nguyên:
`0 boots, 1 gloves, 2 helmet, 3 no_boots, 4 no_gloves, 5 no_helmet, 6 no_vest, 7 person, 8 vest`.

## Số lượng sau khi sửa

| nguồn | train (ảnh / box) | val (ảnh / box) | test (ảnh / box) |
|---|---|---|---|
| CCTV hầm mỏ (CUMT) | 181 / 707 | 12 / 29 | 25 / 67 |
| client1_v2 (CCTV + augment) | 622 / 2203 | 0 / 0 | 0 / 0 |
| Ảnh web MHDD | 380 / 2404 | 90 / 567 | 125 / 912 |
| Video YouTube mới (data_them) | 31 / 184 | 4 / 30 | 14 / 119 |
| **Tổng** | **1214 / 5498** | **106 / 626** | **164 / 1098** |

## Số box theo lớp

| lớp | train | val | test | tổng |
|---|---|---|---|---|
| boots | 360 | 16 | 65 | 441 |
| gloves | 114 | 14 | 29 | 157 |
| helmet | 1289 | 159 | 234 | 1682 |
| no_boots | 57 | 10 | 28 | 95 |
| no_gloves | 260 | 42 | 95 | 397 |
| no_helmet | 395 | 39 | 111 | 545 |
| no_vest | 452 | 85 | 139 | 676 |
| person | 1893 | 206 | 324 | 2423 |
| vest | 678 | 55 | 73 | 806 |

## Độ sáng (trung bình mức xám 0–255)

| split | độ sáng trước | độ sáng sau | ảnh đã giảm sáng |
|---|---|---|---|
| train | 94.4 | 88.0 | 462/1214 |
| val | 106.2 | 88.0 | 72/106 |
| test | 105.7 | 88.0 | 105/164 |
| **tổng** | **96.5** | **88.0** | **639/1484** |

Cách giảm sáng: chỉ giảm phơi sáng (nhân cả ảnh với một hệ số < 1, giữ nguyên màu và tỉ lệ sáng–tối), không đổi nhãn. Ảnh sáng hơn ngưỡng T của split được đưa về độ sáng `T + 0,3 × (độ sáng gốc − T)` để vẫn giữ khác biệt giữa các ảnh. T được chọn riêng cho từng split để cả train, val, test đều ≈ 88. Danh sách ảnh đã chỉnh và độ sáng trước/sau: `giam_sang.csv`. Khi viết luận văn cần ghi rõ đây là bước chỉnh sáng nhân tạo.

## Cách chia (chống rò rỉ)
- Gom nhóm ảnh gần trùng bằng dHash 64 bit (Hamming ≤ 5, tính cả ảnh lật ngang) + gom mỗi bản `_aug` với ảnh gốc của nó → 660 cụm. **Mỗi cụm chỉ nằm trong 1 split** (đã kiểm: 0 cụm nằm ở 2 split).
- `client1_v2` (ảnh augment offline) → train toàn bộ.
- Val/test phần CCTV chỉ lấy 5 camera không xuất hiện trong `client1_v2`: val = trạm biến áp tầng 2 cửa sau, ngõ liên thông Tây 3, phòng 35kV (12 ảnh); test = trạm biến áp tầng 2 cửa trước, camera hồng ngoại vỉa 11-2 (25 ảnh). Các camera còn lại vào train.
- Ảnh MHDD chia ngẫu nhiên theo cụm (seed 42): 380 / 90 / 125.
- Dữ liệu bổ sung `data_them` (49 frame tách từ 2 video YouTube, đã có nhãn, nhiều `no_boots`): video 2 (31 frame, 640×360) → train; video 3 (1920×1080) cảnh tầng nhà đang xây (14 frame) → test, cảnh hành lang gạch cách đó khoảng 1 phút (4 frame) → val. Mỗi cảnh chỉ nằm trong 1 split; không frame nào gần trùng ảnh cũ (Hamming dHash nhỏ nhất = 8). Tên file đổi thành `yt_video2_XXXX.jpg`, `yt_video3_XXXX.jpg`. Các frame này cũng được giảm sáng như ảnh cũ.

## Đối chiếu từng lỗi trong báo cáo

| Lỗi | Trạng thái | Đã làm / số liệu | File |
|---|---|---|---|
| S1 – rò rỉ (augment trước khi chia, 1.048 cặp gần trùng) | **Đã sửa** | Chia theo cụm như trên, giữ ảnh augment nhưng chỉ ở train | — |
| S2 – 213 ảnh có PPE nhưng không có person | **Đã sửa phần lớn** | Dùng YOLO11x (COCO, lớp person) tìm người chứa box PPE; thêm **385 box person vào 197 ảnh** (đã bỏ 17 box trùng nhau). Còn **16 ảnh** không tìm được người; **59 box PPE (41 ảnh)** chưa gắn được với người nào; **40 ảnh** có box thêm với độ tin cậy < 0,4 nên xem lại | `da_them_person.csv`, `con_thieu_person.csv` |
| S3 – gần như không gán giày (0,24 box giày/người) | **Chưa sửa được tự động** (không có model nhận giày đủ tin cậy cho ảnh hầm) | Tỉ lệ hiện tại 0,20 box giày/người (sau khi thêm person). **1.099 người trong 750 ảnh** thấy được chân (đáy box không chạm mép dưới, cao ≥ 15% ảnh) nhưng chưa có box boots/no_boots → cần gán tay | `can_gan_giay.csv` |
| S4 – chưa có tập test | **Đã sửa** | Test 164 ảnh (25 CCTV + 125 MHDD + 14 frame video mới), val 106. Lớp đạt ≥ 30 box ở test: boots, helmet, no_gloves, no_helmet, no_vest, person, vest. **Chưa đạt: gloves 29, no_boots 28** (trước khi thêm video mới chỉ có 3) | — |
| M1 – lớp hiếm (no_boots 28, gloves 157) | **Đã cải thiện một phần** (nhờ `data_them`) | Sau khi làm sạch và thêm `data_them`: no_boots 95 (trước 26), gloves 157. Tỉ lệ nhiều nhất/ít nhất = person 2.423 / no_boots 95 ≈ 26:1 (trước ≈ 90:1) | — |
| S5 – nguồn, license | **Chưa** (không xác minh được bằng script) | 595 ảnh `MHDD_*` chưa rõ nguồn; phần CCTV từ CUMT-HelmeT (bài YOLOv11-SRA, Scientific Reports; repo `ww3312/YOLOv11-SRA-Helmet-Detection`, dataset không ghi license) | — |
| M3 – ảnh dư thừa | Thống kê | 1.484 ảnh nhưng chỉ khoảng 660 cụm ảnh khác nhau (+ 2 video mới) (622 ảnh v2 sinh từ ~120 frame) | — |
| M4 – box nhỏ | Thống kê | 50,5% box nhỏ hơn 1% diện tích ảnh → nên train `imgsz` 960–1280 | — |
| L1 – nhãn mồ côi, 16 nhãn rỗng, 3 box kích thước 0, `classes.txt` | **Đã sửa** | Bỏ nhãn mồ côi và `classes.txt`; bỏ 16 ảnh nhãn rỗng (đều có người/PPE chưa gán); bỏ 3 box kích thước 0 | `loai_bo.csv` |
| L3 – 65 box vượt biên | **Đã sửa** | Cắt về biên ảnh | — |
| (phát hiện thêm) 3 ảnh augment gần như trắng xóa | **Đã sửa** | Bỏ `2019-11-18_161201_aug3`, `2019-11-20_105458_aug5`, `2019-11-23_110503_aug3` (nhãn trỏ vào vùng không còn thấy gì) | `loai_bo.csv` |
| (phát hiện thêm) nhãn sai nghĩa | Chưa | Ví dụ `MHDD_87` mũ rơm gán helmet, `MHDD_1041` biển dừng bị đóng box | — |

Tổng ảnh: 1.454 gốc → bỏ 19 ảnh → 1.435 ảnh, + 49 frame `data_them` → **1.484 ảnh**.

## Việc còn phải làm tay (theo thứ tự ưu tiên)
1. Gán giày cho các người trong `can_gan_giay.csv` (ảnh đã nằm sẵn trong đúng split, mở bằng labelImg trỏ vào `<split>/images` và `<split>/labels`).
2. Xem lại 40 ảnh có box person độ tin cậy thấp và 16 ảnh trong `con_thieu_person.csv`.
3. Bổ sung thêm ảnh có `gloves` (và `no_boots` cho đủ ≥ 30 ở test) (video thi công tầng hầm/ban đêm, tự quay ở tầng hầm), đưa vào train; nếu đủ, tách riêng 1 lần quay làm test.

Thư mục `../_tmp/` chỉ chứa file trung gian (ảnh kiểm tra, 3 ảnh trắng xóa đã bỏ, kết quả dò người) — xóa được.
