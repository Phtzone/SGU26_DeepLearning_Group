# Native-rate CNN-1D — Tổng hợp seed 42, 43 và 44

Ba lượt hoàn tất 15/15 fold và có hậu kiểm đạt. Cấu hình khoa học khớp khi bỏ trường training seed. Phép chia giữ split seed 42, với cùng 15 người và 2.134 cửa sổ OOF mỗi seed. Đã đối chiếu ID cửa sổ, fold, người và nhãn giữa các lượt.

| Chỉ số | Seed 42 | Seed 43 | Seed 44 | Trung bình ± SD giữa 3 seed |
|---|---:|---:|---:|---:|
| macro_f1 | 0.4972 | 0.5003 | 0.5190 | 0.5055 ± 0.0118 |
| balanced_accuracy | 0.5610 | 0.5656 | 0.5681 | 0.5649 ± 0.0036 |
| accuracy | 0.6036 | 0.6045 | 0.6274 | 0.6118 ± 0.0135 |
| stress_recall | 0.6916 | 0.6471 | 0.6493 | 0.6627 ± 0.0251 |

Mỗi điểm là trung bình đều trên 15 người. SD ở cột cuối dùng ddof=1 trên ba trung bình theo seed. CSV seed_metrics.csv còn lưu SD giữa người cho từng seed.

Macro-F1 dao động trong khoảng 0.4972–0.5190, biên độ 0.0218. Seed 44 có Macro-F1 cao nhất trong ba lượt. Stress recall cần được xem cùng Macro-F1 khi diễn giải kết quả.

Ba seed dùng lại cùng cohort. Kết quả mô tả độ nhạy khởi tạo trên 15 người WESAD và có phạm vi exploratory. Thiết bị và phiên bản Python của seed 42 khác máy chạy seed 43–44, do đó mức biến thiên quan sát còn có thể chịu ảnh hưởng môi trường. Thông tin môi trường từng lượt được lưu trong summary.json.

![Kết quả theo seed](seed_metrics.png)

![Macro-F1 theo người và seed](subject_seed_macro_f1.png)

[CSV từng seed](seed_metrics.csv) · [CSV tổng hợp](aggregate_metrics.csv) · [CSV theo người](subject_seed_macro_f1.csv) · [Thông tin kiểm tra và nguồn](summary.json)

- Seed 42, GROUP_ID 20261129T143112Z_8c9f8bcf. [Kết quả](../20261129T143112Z_8c9f8bcf/summary.json) · [Hậu kiểm](../20261129T143112Z_8c9f8bcf/verification.json)
- Seed 43, GROUP_ID 20261211T044417Z_cd8b20f6. [Kết quả](../20261211T044417Z_cd8b20f6/summary.json) · [Hậu kiểm](../20261211T044417Z_cd8b20f6/verification.json)
- Seed 44, GROUP_ID 20261211T053157Z_9887c10d. [Kết quả](../20261211T053157Z_9887c10d/summary.json) · [Hậu kiểm](../20261211T053157Z_9887c10d/verification.json)
