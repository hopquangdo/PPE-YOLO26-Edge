# Chạy lại chưng cất phục hồi với hạt giống 1 và 2

Mục đích: đo dao động giữa các lần huấn luyện của bước **chưng cất phục hồi ở tỉ lệ cắt 50%**, cho cả hai nhánh. Mỗi nhánh đã có seed 0; cần chạy thêm seed 1 và seed 2, tức **4 lượt**. Phía server 563 chạy phần tinh chỉnh (cùng nhánh, cùng seed), không cần làm ở đây.

```
seed/
├── teacher/yolo26s_sho.pt          mô hình thầy (dùng chung cho cả hai nhánh)
├── A/                              nhánh A: YOLO26n-SHO → thưa hóa → cắt
│   ├── prune/p50.pt                mô hình học sinh: đã cắt 50%, chưa phục hồi
│   └── distill/
│       ├── seed_0/                 ĐÃ XONG (Công chạy trên Kaggle): args.yaml, results.csv, weights/best_clean.pt
│       ├── seed_1/args.yaml        CẦN CHẠY
│       └── seed_2/args.yaml        CẦN CHẠY
└── B/                              nhánh B: YOLO26n-SHO-KD → thưa hóa → cắt
    ├── prune/p50.pt
    └── distill/
        ├── seed_0/                 ĐÃ XONG (server 563)
        ├── seed_1/args.yaml        CẦN CHẠY
        └── seed_2/args.yaml        CẦN CHẠY
```

## Cách chạy

1. Dùng đúng script chưng cất và cùng hệ số chưng cất như lượt `A/distill/seed_0` (kdp_s_sho_to_p500000_s0). Thầy: `teacher/yolo26s_sho.pt`.
2. Học sinh: `A/prune/p50.pt` cho nhánh A, `B/prune/p50.pt` cho nhánh B. Đây là điểm khác duy nhất giữa hai nhánh.
3. Cấu hình lấy từ `seed_1/args.yaml`, `seed_2/args.yaml`: giống hệt seed 0 (AdamW, lr0 0,00157, batch 16, 100 epoch, imgsz 960, `deterministic: true`), chỉ đổi `seed` và `name`. Thay dòng `model:` bằng đường dẫn thật tới `prune/p50.pt` trên Kaggle.
4. Không đổi siêu tham số nào khác.

## Gửi lại

Mỗi lượt gửi lại thư mục chạy gồm `args.yaml`, `results.csv` và `weights/best_clean.pt` (không cần `best.pt`, `last.pt`), đặt vào `seed/<nhánh>/distill/seed_<n>/`.

## Kiểm tra tệp (md5, 12 ký tự đầu)

| Tệp | md5 |
|---|---|
| `teacher/yolo26s_sho.pt` | 9e787d03e6d4 |
| `A/prune/p50.pt` | a340b9cf01d6 |
| `B/prune/p50.pt` | 3abfe093e5b4 |
| `A/distill/seed_0/weights/best_clean.pt` | 8893133d6825 |
| `B/distill/seed_0/weights/best_clean.pt` | c0203ac2b816 |

Nếu `p500000.pt` trên Kaggle của lượt seed 0 nhánh A có md5 khác `a340b9cf01d6`, báo lại trước khi chạy.
