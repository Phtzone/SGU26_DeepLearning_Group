Trạng thái: **completed**. Hoàn tất 5/5 folds. Group: `20261211T044417Z_cd8b20f6`.

Metric chính: Macro-F1 tính riêng từng người rồi trung bình đều trên 15 người, cho mỗi seed. Độ lệch chuẩn giữa người không phải độ lệch chuẩn giữa seeds.

| Seed | Fold | Epochs | Best epoch | Test Macro-F1 | Balanced Accuracy | Duration (s) |
|---|---|---|---|---|---|---|
| 43 | 1 | 26 | 11 | 0.5990 | 0.7108 | 676.2 |
| 43 | 2 | 18 | 3 | 0.6066 | 0.6126 | 484.8 |
| 43 | 3 | 52 | 37 | 0.3915 | 0.4473 | 677.3 |
| 43 | 4 | 28 | 13 | 0.5328 | 0.5521 | 396.4 |
| 43 | 5 | 17 | 2 | 0.5116 | 0.5167 | 265.5 |

Seed 43; sample standard deviation (`ddof=1`):

| Aggregation | Macro-F1 | Balanced Accuracy |
|---|---|---|
| fold_level | 0.5283 ± 0.0868 | 0.5679 ± 0.0998 |
| subject_level | 0.5003 ± 0.1678 | 0.5656 ± 0.1484 |
| pooled_oof | 0.5570 | 0.5672 |

Macro-F1 giữa folds: 0.3915–0.6066; giữa subjects: S7 (0.1667) đến S9 (0.8351). Pooled OOF có 2134 windows; tổng thời lượng folds 2500.3 giây.


| Seed | Subject | Fold | Windows | Macro-F1 | Balanced Accuracy |
|---|---|---|---|---|---|
| 43 | S10 | 1 | 147 | 0.4940 | 0.5998 |
| 43 | S16 | 1 | 143 | 0.4576 | 0.6555 |
| 43 | S9 | 1 | 141 | 0.8351 | 0.8694 |
| 43 | S8 | 2 | 142 | 0.5451 | 0.5789 |
| 43 | S17 | 2 | 147 | 0.5586 | 0.5674 |
| 43 | S15 | 2 | 144 | 0.6221 | 0.6845 |
| 43 | S7 | 3 | 142 | 0.1667 | 0.3333 |
| 43 | S4 | 3 | 140 | 0.6229 | 0.6667 |
| 43 | S11 | 3 | 144 | 0.2823 | 0.3463 |
| 43 | S5 | 4 | 142 | 0.5514 | 0.5309 |
| 43 | S6 | 4 | 142 | 0.4481 | 0.4755 |
| 43 | S14 | 4 | 143 | 0.5059 | 0.6418 |
| 43 | S2 | 5 | 137 | 0.2475 | 0.3333 |
| 43 | S3 | 5 | 136 | 0.5461 | 0.5335 |
| 43 | S13 | 5 | 144 | 0.6217 | 0.6667 |

Các metrics được tính lại từ predictions và kiểm tra với manifest. Một training seed chưa đánh giá được độ ổn định theo khởi tạo. Cần đối chiếu các lượt chạy có cùng giao thức để so sánh kiến trúc.
