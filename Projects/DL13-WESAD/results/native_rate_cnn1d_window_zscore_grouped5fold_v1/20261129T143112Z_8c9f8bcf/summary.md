Trạng thái: **completed**. Hoàn tất 5/5 folds. Group: `20261129T143112Z_8c9f8bcf`.

Metric chính: Macro-F1 tính riêng từng người rồi trung bình đều trên 15 người, cho mỗi seed. Độ lệch chuẩn giữa người không phải độ lệch chuẩn giữa seeds.

| Seed | Fold | Epochs | Best epoch | Test Macro-F1 | Balanced Accuracy | Duration (s) |
|---|---|---|---|---|---|---|
| 42 | 1 | 23 | 8 | 0.6218 | 0.7242 | 1010.1 |
| 42 | 2 | 36 | 21 | 0.6815 | 0.7171 | 1162.8 |
| 42 | 3 | 20 | 5 | 0.3459 | 0.3620 | 664.4 |
| 42 | 4 | 28 | 13 | 0.5933 | 0.6035 | 885.1 |
| 42 | 5 | 19 | 4 | 0.4274 | 0.4063 | 642.4 |

Seed 42; sample standard deviation (`ddof=1`):

| Aggregation | Macro-F1 | Balanced Accuracy |
|---|---|---|
| fold_level | 0.5340 ± 0.1412 | 0.5626 ± 0.1705 |
| subject_level | 0.4972 ± 0.2098 | 0.5610 ± 0.2010 |
| pooled_oof | 0.5533 | 0.5637 |

Macro-F1 giữa folds: 0.3459–0.6815; giữa subjects: S7 (0.1617) đến S9 (0.8312). Pooled OOF có 2134 windows; tổng thời lượng folds 4364.9 giây.


| Seed | Subject | Fold | Windows | Macro-F1 | Balanced Accuracy |
|---|---|---|---|---|---|
| 42 | S10 | 1 | 147 | 0.5182 | 0.6194 |
| 42 | S16 | 1 | 143 | 0.5075 | 0.6849 |
| 42 | S9 | 1 | 141 | 0.8312 | 0.8694 |
| 42 | S8 | 2 | 142 | 0.4384 | 0.6434 |
| 42 | S17 | 2 | 147 | 0.6163 | 0.6386 |
| 42 | S15 | 2 | 144 | 0.8118 | 0.8669 |
| 42 | S7 | 3 | 142 | 0.1617 | 0.3333 |
| 42 | S4 | 3 | 140 | 0.3154 | 0.3768 |
| 42 | S11 | 3 | 144 | 0.3063 | 0.3723 |
| 42 | S5 | 4 | 142 | 0.6994 | 0.7037 |
| 42 | S6 | 4 | 142 | 0.4003 | 0.3961 |
| 42 | S14 | 4 | 143 | 0.7084 | 0.7106 |
| 42 | S2 | 5 | 137 | 0.2604 | 0.3333 |
| 42 | S3 | 5 | 136 | 0.2865 | 0.2468 |
| 42 | S13 | 5 | 144 | 0.5967 | 0.6202 |

Các metrics được tính lại từ predictions và kiểm tra với manifest. Một training seed chưa đánh giá được độ ổn định theo khởi tạo. Cần đối chiếu các lượt chạy có cùng giao thức để so sánh kiến trúc.
