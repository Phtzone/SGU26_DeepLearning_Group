Trạng thái: **completed**. Hoàn tất 5/5 folds. Group: `20261204T133859Z_e3d3da98`.

Metric chính: Macro-F1 tính riêng từng người rồi trung bình đều trên 15 người, cho mỗi seed. Độ lệch chuẩn giữa người không phải độ lệch chuẩn giữa seeds.

| Seed | Fold | Epochs | Best epoch | Test Macro-F1 | Balanced Accuracy | Duration (s) |
|---|---|---|---|---|---|---|
| 42 | 1 | 17 | 2 | 0.4876 | 0.5299 | 128.5 |
| 42 | 2 | 32 | 17 | 0.6554 | 0.6718 | 214.5 |
| 42 | 3 | 26 | 11 | 0.4122 | 0.4448 | 184.5 |
| 42 | 4 | 17 | 2 | 0.6483 | 0.6478 | 119.5 |
| 42 | 5 | 45 | 30 | 0.6536 | 0.6669 | 320.1 |

Seed 42; sample standard deviation (`ddof=1`):

| Aggregation | Macro-F1 | Balanced Accuracy |
|---|---|---|
| fold_level | 0.5714 ± 0.1141 | 0.5922 ± 0.1008 |
| subject_level | 0.5351 ± 0.1980 | 0.5924 ± 0.1656 |
| pooled_oof | 0.5801 | 0.5903 |

Macro-F1 giữa folds: 0.4122–0.6554; giữa subjects: S16 (0.1433) đến S9 (0.8564). Pooled OOF có 2134 windows; tổng thời lượng folds 967.1 giây.


| Seed | Subject | Fold | Windows | Macro-F1 | Balanced Accuracy |
|---|---|---|---|---|---|
| 42 | S10 | 1 | 147 | 0.3876 | 0.3548 |
| 42 | S16 | 1 | 143 | 0.1433 | 0.3584 |
| 42 | S9 | 1 | 141 | 0.8564 | 0.8818 |
| 42 | S8 | 2 | 142 | 0.5799 | 0.6470 |
| 42 | S17 | 2 | 147 | 0.5829 | 0.6028 |
| 42 | S15 | 2 | 144 | 0.6937 | 0.7597 |
| 42 | S7 | 3 | 142 | 0.1494 | 0.3333 |
| 42 | S4 | 3 | 140 | 0.4855 | 0.4801 |
| 42 | S11 | 3 | 144 | 0.4774 | 0.5195 |
| 42 | S5 | 4 | 142 | 0.7681 | 0.7745 |
| 42 | S6 | 4 | 142 | 0.4693 | 0.4943 |
| 42 | S14 | 4 | 143 | 0.6435 | 0.6775 |
| 42 | S2 | 5 | 137 | 0.6433 | 0.6726 |
| 42 | S3 | 5 | 136 | 0.6010 | 0.7188 |
| 42 | S13 | 5 | 144 | 0.5461 | 0.6104 |

Các metrics được tính lại từ predictions và kiểm tra với manifest. Một training seed chưa đánh giá được độ ổn định theo khởi tạo. Cần đối chiếu các lượt chạy có cùng giao thức để so sánh kiến trúc.
