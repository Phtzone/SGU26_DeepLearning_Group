Trạng thái: **completed**. Hoàn tất 5/5 folds. Group: `20261130T175245Z_f7d2d48c`.

Metric chính: Macro-F1 tính riêng từng người rồi trung bình đều trên 15 người, cho mỗi seed. Độ lệch chuẩn giữa người không phải độ lệch chuẩn giữa seeds.

| Seed | Fold | Epochs | Best epoch | Test Macro-F1 | Balanced Accuracy | Duration (s) |
|---|---|---|---|---|---|---|
| 42 | 1 | 37 | 22 | 0.6084 | 0.6440 | 511.8 |
| 42 | 2 | 31 | 16 | 0.3776 | 0.4009 | 408.5 |
| 42 | 3 | 43 | 28 | 0.3803 | 0.4442 | 575.6 |
| 42 | 4 | 19 | 4 | 0.4074 | 0.4127 | 272.9 |
| 42 | 5 | 35 | 20 | 0.4524 | 0.4661 | 481.4 |

Seed 42; sample standard deviation (`ddof=1`):

| Aggregation | Macro-F1 | Balanced Accuracy |
|---|---|---|
| fold_level | 0.4452 ± 0.0960 | 0.4736 ± 0.0987 |
| subject_level | 0.4178 ± 0.1726 | 0.4727 ± 0.1567 |
| pooled_oof | 0.4779 | 0.4714 |

Macro-F1 giữa folds: 0.3776–0.6084; giữa subjects: S7 (0.1494) đến S9 (0.7917). Pooled OOF có 2134 windows; tổng thời lượng folds 2250.1 giây.


| Seed | Subject | Fold | Windows | Macro-F1 | Balanced Accuracy |
|---|---|---|---|---|---|
| 42 | S10 | 1 | 147 | 0.5092 | 0.4749 |
| 42 | S16 | 1 | 143 | 0.4731 | 0.6320 |
| 42 | S9 | 1 | 141 | 0.7917 | 0.8224 |
| 42 | S8 | 2 | 142 | 0.5013 | 0.5385 |
| 42 | S17 | 2 | 147 | 0.2868 | 0.3333 |
| 42 | S15 | 2 | 144 | 0.2900 | 0.3333 |
| 42 | S7 | 3 | 142 | 0.1494 | 0.3333 |
| 42 | S4 | 3 | 140 | 0.6162 | 0.6524 |
| 42 | S11 | 3 | 144 | 0.2925 | 0.3506 |
| 42 | S5 | 4 | 142 | 0.4778 | 0.4835 |
| 42 | S6 | 4 | 142 | 0.3614 | 0.3421 |
| 42 | S14 | 4 | 143 | 0.2955 | 0.4152 |
| 42 | S2 | 5 | 137 | 0.2404 | 0.3333 |
| 42 | S3 | 5 | 136 | 0.3600 | 0.3783 |
| 42 | S13 | 5 | 144 | 0.6217 | 0.6667 |

Các metrics được tính lại từ predictions và kiểm tra với manifest. Một training seed chưa đánh giá được độ ổn định theo khởi tạo. Cần đối chiếu các lượt chạy có cùng giao thức để so sánh kiến trúc.
