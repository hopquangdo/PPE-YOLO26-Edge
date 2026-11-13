# client4 — Client 4 (ngoài trời) theo báo cáo đánh giá dữ liệu

Thư mục này là bản dữ liệu C4 đã chuẩn hóa để dùng với YOLO. Báo cáo gốc mô tả C4 là dữ liệu công trường ngoài trời, lấy từ hai dự án Roboflow và có thêm frame video YouTube. Audit hiện tại ghi nhận 1.823 ảnh.
## Số lượng sau khi chuẩn bị

| split | ảnh | box | box `person` ước lượng đã thêm |
|---|---:|---:|---:|
| train | 1.277 | 9.214 | 561 |
| valid | 273 | 2.306 | 136 |
| test | 273 | 2.632 | 604 |
| **Tổng** | **1.823** | **14.152** | **1.301** |

Nguồn Roboflow chưa được tách theo dự án trong export hiện tại; số ảnh theo từng nguồn chưa có trong audit.

## Số box theo lớp

Hai lớp `boots` và `no_boots` đã bị loại theo đề xuất trong báo cáo. Các lớp còn lại được remap như sau:

| ID | lớp | train | valid | test | tổng |
|---:|---|---:|---:|---:|---:|
| 0 | gloves | 1.072 | 207 | 94 | 1.373 |
| 1 | helmet | 1.446 | 558 | 575 | 2.579 |
| 2 | no_gloves | 477 | 72 | 57 | 606 |
| 3 | no_helmet | 1.033 | 135 | 147 | 1.315 |
| 4 | no_vest | 1.001 | 112 | 157 | 1.270 |
| 5 | person | 2.762 | 739 | 903 | 4.404 |
| 6 | vest | 1.423 | 483 | 699 | 2.605 |

## Cách chia tập và kiểm tra rò rỉ

- Gom ảnh cùng nguồn/video và ảnh gần trùng thành 277 nhóm, rồi chia theo nhóm: 191 train, 43 valid, 43 test. Audit ghi nhận 9 nhóm từng nằm ở nhiều split ban đầu; sau khi chia lại, không nhóm nào bị tách qua các split.
- Audit ghi 0 cặp gần trùng xuyên split theo dHash 64 bit với Hamming ≤ 5 và 0 ảnh trùng MD5 xuyên split.

## Đối chiếu từng lỗi trong báo cáo

| Lỗi | Trạng thái | Đã làm / số liệu |
|---|---|---|
| S1 – rò rỉ giữa các split | **Đã chia lại theo nhóm; cần xác minh augment offline** | 277 nhóm; 0 nhóm chia qua nhiều split mới; 0 cặp gần trùng dHash và 0 ảnh trùng MD5 xuyên split. Chưa có ghi nhận loại augment offline. |
| S2 – thiếu nhãn `person` | **Đã thêm sơ bộ; chưa được người xác nhận** | Báo cáo gốc ghi 461 ảnh; audit hiện ghi 460 tệp và 1.301 box `person` ước lượng. Cả 460 mục đang `PENDING`. Trong đó có 136 box thêm ở valid và 604 ở test. |
| S3 – `boots`/`no_boots` không thống nhất | **Đã sửa** | Loại hai lớp và remap còn 7 lớp: gloves, helmet, no_gloves, no_helmet, no_vest, person, vest. |
| S4 – tập test chuẩn | **Đạt về số lượng** | Test có 273 ảnh; mỗi lớp có ít nhất 57 box, vượt yêu cầu tối thiểu 30. Box `person` trong test vẫn là ước lượng chưa rà soát. |
| M3 – ảnh dư thừa | **Có thống kê nhóm; chưa có thống kê số ảnh sau khử trùng** | 1.823 ảnh được xếp thành 277 nhóm để tránh rò rỉ. Chưa có số ảnh còn lại sau khi loại ảnh dư thừa như báo cáo yêu cầu. |
| M4 – box nhỏ | **Cần ghi cấu hình khi huấn luyện** | Báo cáo ghi khoảng 54% box C4 nhỏ hơn 1% diện tích ảnh; khuyến nghị thử `imgsz=960` hoặc `imgsz=1280`. |
| L2 – dòng polygon | **Đầu ra hiện không còn dòng polygon; cần đối chiếu nguồn** | Nhãn hiện tại có định dạng YOLO 5 trường. Audit ghi `polygon_rows_converted: 0`, trong khi báo cáo gốc nêu 2 dòng polygon. |
| L3 – box vượt biên | **Đã xử lý theo audit** | Audit ghi đã cắt 440 box về biên ảnh; readiness ghi các box hiện nằm trong biên. |
| L4 – gần trùng giữa C3 và C4 | **Chưa có kết quả rà soát liên client** | Báo cáo nêu 7 cặp nghi gần trùng cần xem bằng mắt. |

## Kết luận

C4 đã có cấu trúc YOLO, 7 lớp, split theo nhóm nguồn/video, không phát hiện trùng xuyên split theo audit và có tập test đủ số lượng. **Dữ liệu đã có thể đưa vào pipeline để bắt đầu huấn luyện thử nghiệm.** Tuy nhiên, bộ dữ liệu chưa được xác nhận đầy đủ: 460 nhãn `person` còn chờ rà soát thủ công, provenance/license chưa hoàn thiện và một số yêu cầu khử trùng/đối chiếu liên client chưa có kết quả. Vì vậy, chưa nên dùng chỉ số valid/test hiện tại làm kết luận cuối cùng.

