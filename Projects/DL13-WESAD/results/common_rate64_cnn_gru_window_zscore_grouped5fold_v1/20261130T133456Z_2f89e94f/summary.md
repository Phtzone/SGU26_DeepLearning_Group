Trạng thái: **completed**. Hoàn tất 5/5 folds. Group: `20261130T133456Z_2f89e94f`.

Metric chính: Macro-F1 tính riêng từng người rồi trung bình đều trên 15 người, cho mỗi seed. Độ lệch chuẩn giữa người không phải độ lệch chuẩn giữa seeds.

| Seed | Fold | Epochs | Best epoch | Test Macro-F1 | Balanced Accuracy | Duration (s) |
|---|---|---|---|---|---|---|
| 42 | 1 | 31 | 16 | 0.6621 | 0.6973 | 1403.3 |
| 42 | 2 | 29 | 14 | 0.3310 | 0.3567 | 1260.2 |
| 42 | 3 | 43 | 28 | 0.3806 | 0.4909 | 1755.8 |
| 42 | 4 | 17 | 2 | 0.4516 | 0.4847 | 974.2 |
| 42 | 5 | 41 | 26 | 0.4700 | 0.4826 | 1245.4 |

Seed 42; sample standard deviation (`ddof=1`):

| Aggregation | Macro-F1 | Balanced Accuracy |
|---|---|---|
| fold_level | 0.4590 ± 0.1265 | 0.5024 ± 0.1225 |
| subject_level | 0.4224 ± 0.1995 | 0.5009 ± 0.1762 |
| pooled_oof | 0.4997 | 0.5005 |

Macro-F1 giữa folds: 0.3310–0.6621; giữa subjects: S7 (0.1510) đến S9 (0.7563). Pooled OOF có 2134 windows; tổng thời lượng folds 6638.9 giây.


| Seed | Subject | Fold | Windows | Macro-F1 | Balanced Accuracy |
|---|---|---|---|---|---|
| 42 | S10 | 1 | 147 | 0.6921 | 0.7108 |
| 42 | S16 | 1 | 143 | 0.4307 | 0.5675 |
| 42 | S9 | 1 | 141 | 0.7563 | 0.7967 |
| 42 | S8 | 2 | 142 | 0.3007 | 0.3614 |
| 42 | S17 | 2 | 147 | 0.2900 | 0.3333 |
| 42 | S15 | 2 | 144 | 0.1816 | 0.3810 |
| 42 | S7 | 3 | 142 | 0.1510 | 0.3333 |
| 42 | S4 | 3 | 140 | 0.6823 | 0.7939 |
| 42 | S11 | 3 | 144 | 0.3013 | 0.3474 |
| 42 | S5 | 4 | 142 | 0.5295 | 0.5447 |
| 42 | S6 | 4 | 142 | 0.5121 | 0.5851 |
| 42 | S14 | 4 | 143 | 0.2314 | 0.3290 |
| 42 | S2 | 5 | 137 | 0.2475 | 0.3333 |
| 42 | S3 | 5 | 136 | 0.4070 | 0.4288 |
| 42 | S13 | 5 | 144 | 0.6217 | 0.6667 |

Các metrics được tính lại từ predictions và kiểm tra với manifest. Một training seed chưa đánh giá được độ ổn định theo khởi tạo. Cần đối chiếu các lượt chạy có cùng giao thức để so sánh kiến trúc.
