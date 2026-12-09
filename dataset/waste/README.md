# Bộ dữ liệu rác tái chế

Nhãn YOLO, id lớp thống nhất: 0 paper, 1 plastic, 2 glass, 3 metal.

| Thư mục | Nguồn | Train / val / test (ảnh) | Hộp theo lớp |
|---|---|---|---|
| `internet/` | Ảnh Internet (trước đây `ViTrashNet/datasets`), giai đoạn huấn luyện đầu | 12 386 / 1 498 / 1 500 = 15 384 | paper 6 300, plastic 9 965, glass 8 331 |
| `field/paper` | Ảnh chụp thực địa (8K_LABEL) | 1 639 / 429 / 211 = 2 279 | paper 2 494 |
| `field/plastic` | nt | 1 467 / 183 / 183 = 1 833 | plastic 1 876, paper 6, glass 18 |
| `field/glass` | nt | 1 469 / 400 / 194 = 2 063 | glass 2 154 |
| `field/metal` | nt, chỉ dùng cho máy phân loại | 1 716 / 214 / 214 = 2 144 | metal 2 963 |

- `waste-3cls.yaml`: internet + thực địa 3 lớp = 21 559 ảnh, 31 144 hộp. Bài báo CIB 2026 ghi 21 329 ảnh, 30 834 hộp:
  bản trong bài đã lọc thêm khoảng 230 ảnh trùng/lỗi, danh sách ảnh bị lọc chưa tìm thấy.
- `waste-4cls.yaml`: thêm lớp kim loại.
- Thư mục val tên không đồng nhất (`val` hoặc `valid`) như bản gốc; các yaml đã trỏ đúng.
- `internet/data_original.yaml`: data.yaml gốc của ViTrashNet (đường dẫn cũ, chỉ để tham khảo).

Nguồn gốc: `internet/` chuyển từ `D:\Hop Quang Do\HUCE\Scientific Research\src\ViTrashNet\datasets`;
`field/` giải nén từ `D:\Workspace\Research\8K_LABEL.rar` (đã xoá sau khi kiểm tra đủ 16 681 mục). Ngày 08/12/2026.
