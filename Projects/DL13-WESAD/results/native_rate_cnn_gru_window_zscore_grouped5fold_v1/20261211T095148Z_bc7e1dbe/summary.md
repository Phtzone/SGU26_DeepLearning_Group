Trạng thái: **completed**. Hoàn tất 5/5 folds. Group: `20261211T095148Z_bc7e1dbe`.

Metric chính: Macro-F1 tính riêng từng người rồi trung bình đều trên 15 người, cho mỗi seed. Độ lệch chuẩn giữa người không phải độ lệch chuẩn giữa seeds.

| Seed | Fold | Epochs | Best epoch | Test Macro-F1 | Balanced Accuracy | Duration (s) |
|---|---|---|---|---|---|---|
| 43 | 1 | 18 | 3 | 0.5103 | 0.5681 | 265.5 |
| 43 | 2 | 28 | 13 | 0.4952 | 0.5165 | 394.5 |
| 43 | 3 | 30 | 15 | 0.4232 | 0.4793 | 251.9 |
| 43 | 4 | 28 | 13 | 0.5982 | 0.5958 | 140.5 |
| 43 | 5 | 33 | 18 | 0.4634 | 0.4240 | 164.0 |

Seed 43; sample standard deviation (`ddof=1`):

| Aggregation | Macro-F1 | Balanced Accuracy |
|---|---|---|
| fold_level | 0.4981 ± 0.0652 | 0.5167 ± 0.0687 |
| subject_level | 0.4674 ± 0.2252 | 0.5144 ± 0.1817 |
| pooled_oof | 0.5151 | 0.5151 |

Macro-F1 giữa folds: 0.4232–0.5982; giữa subjects: S16 (0.0924) đến S9 (0.9000). Pooled OOF có 2134 windows; tổng thời lượng folds 1216.3 giây.


| Seed | Subject | Fold | Windows | Macro-F1 | Balanced Accuracy |
|---|---|---|---|---|---|
| 43 | S10 | 1 | 147 | 0.3918 | 0.4619 |
| 43 | S16 | 1 | 143 | 0.0924 | 0.3333 |
| 43 | S9 | 1 | 141 | 0.9000 | 0.8981 |
| 43 | S8 | 2 | 142 | 0.3859 | 0.4563 |
| 43 | S17 | 2 | 147 | 0.4625 | 0.4539 |
| 43 | S15 | 2 | 144 | 0.5918 | 0.6341 |
| 43 | S7 | 3 | 142 | 0.1494 | 0.3333 |
| 43 | S4 | 3 | 140 | 0.7434 | 0.7171 |
| 43 | S11 | 3 | 144 | 0.3310 | 0.3896 |
| 43 | S5 | 4 | 142 | 0.6950 | 0.6977 |
| 43 | S6 | 4 | 142 | 0.5077 | 0.5018 |
| 43 | S14 | 4 | 143 | 0.5747 | 0.5883 |
| 43 | S2 | 5 | 137 | 0.3057 | 0.3504 |
| 43 | S3 | 5 | 136 | 0.2587 | 0.2331 |
| 43 | S13 | 5 | 144 | 0.6217 | 0.6667 |

Các metrics được tính lại từ predictions và kiểm tra với manifest. Một training seed chưa đánh giá được độ ổn định theo khởi tạo. Cần đối chiếu các lượt chạy có cùng giao thức để so sánh kiến trúc.
