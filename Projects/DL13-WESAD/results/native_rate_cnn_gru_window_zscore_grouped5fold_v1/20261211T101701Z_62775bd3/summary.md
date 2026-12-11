Trạng thái: **completed**. Hoàn tất 5/5 folds. Group: `20261211T101701Z_62775bd3`.

Metric chính: Macro-F1 tính riêng từng người rồi trung bình đều trên 15 người, cho mỗi seed. Độ lệch chuẩn giữa người không phải độ lệch chuẩn giữa seeds.

| Seed | Fold | Epochs | Best epoch | Test Macro-F1 | Balanced Accuracy | Duration (s) |
|---|---|---|---|---|---|---|
| 44 | 1 | 41 | 26 | 0.6485 | 0.7213 | 199.9 |
| 44 | 2 | 49 | 34 | 0.6785 | 0.7019 | 234.8 |
| 44 | 3 | 30 | 15 | 0.3501 | 0.3776 | 150.6 |
| 44 | 4 | 16 | 1 | 0.5636 | 0.5585 | 81.0 |
| 44 | 5 | 27 | 12 | 0.4865 | 0.4835 | 134.0 |

Seed 44; sample standard deviation (`ddof=1`):

| Aggregation | Macro-F1 | Balanced Accuracy |
|---|---|---|
| fold_level | 0.5455 ± 0.1326 | 0.5686 ± 0.1457 |
| subject_level | 0.5154 ± 0.1817 | 0.5668 ± 0.1751 |
| pooled_oof | 0.5626 | 0.5693 |

Macro-F1 giữa folds: 0.3501–0.6785; giữa subjects: S7 (0.1502) đến S9 (0.8777). Pooled OOF có 2134 windows; tổng thời lượng folds 800.3 giây.


| Seed | Subject | Fold | Windows | Macro-F1 | Balanced Accuracy |
|---|---|---|---|---|---|
| 44 | S10 | 1 | 147 | 0.4320 | 0.4926 |
| 44 | S16 | 1 | 143 | 0.6477 | 0.7671 |
| 44 | S9 | 1 | 141 | 0.8777 | 0.8981 |
| 44 | S8 | 2 | 142 | 0.5789 | 0.6631 |
| 44 | S17 | 2 | 147 | 0.6014 | 0.6102 |
| 44 | S15 | 2 | 144 | 0.7546 | 0.8290 |
| 44 | S7 | 3 | 142 | 0.1502 | 0.3333 |
| 44 | S4 | 3 | 140 | 0.3625 | 0.3902 |
| 44 | S11 | 3 | 144 | 0.3825 | 0.4069 |
| 44 | S5 | 4 | 142 | 0.5729 | 0.5513 |
| 44 | S6 | 4 | 142 | 0.5399 | 0.6104 |
| 44 | S14 | 4 | 143 | 0.4794 | 0.5176 |
| 44 | S2 | 5 | 137 | 0.3375 | 0.3761 |
| 44 | S3 | 5 | 136 | 0.3915 | 0.3892 |
| 44 | S13 | 5 | 144 | 0.6217 | 0.6667 |

Các metrics được tính lại từ predictions và kiểm tra với manifest. Một training seed chưa đánh giá được độ ổn định theo khởi tạo. Cần đối chiếu các lượt chạy có cùng giao thức để so sánh kiến trúc.
