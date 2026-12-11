Trạng thái: **completed**. Hoàn tất 5/5 folds. Group: `20261211T053157Z_9887c10d`.

Metric chính: Macro-F1 tính riêng từng người rồi trung bình đều trên 15 người, cho mỗi seed. Độ lệch chuẩn giữa người không phải độ lệch chuẩn giữa seeds.

| Seed | Fold | Epochs | Best epoch | Test Macro-F1 | Balanced Accuracy | Duration (s) |
|---|---|---|---|---|---|---|
| 44 | 1 | 21 | 6 | 0.5938 | 0.5822 | 301.4 |
| 44 | 2 | 17 | 2 | 0.6692 | 0.6866 | 229.1 |
| 44 | 3 | 28 | 13 | 0.3500 | 0.3808 | 391.5 |
| 44 | 4 | 18 | 3 | 0.6188 | 0.6611 | 264.3 |
| 44 | 5 | 19 | 4 | 0.4952 | 0.5423 | 263.1 |

Seed 44; sample standard deviation (`ddof=1`):

| Aggregation | Macro-F1 | Balanced Accuracy |
|---|---|---|
| fold_level | 0.5454 ± 0.1262 | 0.5706 ± 0.1211 |
| subject_level | 0.5190 ± 0.1724 | 0.5681 ± 0.1438 |
| pooled_oof | 0.5648 | 0.5701 |

Macro-F1 giữa folds: 0.3500–0.6692; giữa subjects: S7 (0.1494) đến S14 (0.8036). Pooled OOF có 2134 windows; tổng thời lượng folds 1449.4 giây.


| Seed | Subject | Fold | Windows | Macro-F1 | Balanced Accuracy |
|---|---|---|---|---|---|
| 44 | S10 | 1 | 147 | 0.4641 | 0.5054 |
| 44 | S16 | 1 | 143 | 0.6968 | 0.6891 |
| 44 | S9 | 1 | 141 | 0.5493 | 0.5352 |
| 44 | S8 | 2 | 142 | 0.5132 | 0.6135 |
| 44 | S17 | 2 | 147 | 0.7396 | 0.7301 |
| 44 | S15 | 2 | 144 | 0.6922 | 0.7117 |
| 44 | S7 | 3 | 142 | 0.1494 | 0.3333 |
| 44 | S4 | 3 | 140 | 0.4449 | 0.4436 |
| 44 | S11 | 3 | 144 | 0.2940 | 0.3636 |
| 44 | S5 | 4 | 142 | 0.4925 | 0.5822 |
| 44 | S6 | 4 | 142 | 0.4753 | 0.5391 |
| 44 | S14 | 4 | 143 | 0.8036 | 0.8567 |
| 44 | S2 | 5 | 137 | 0.4179 | 0.4444 |
| 44 | S3 | 5 | 136 | 0.4388 | 0.5225 |
| 44 | S13 | 5 | 144 | 0.6138 | 0.6512 |

Các metrics được tính lại từ predictions và kiểm tra với manifest. Một training seed chưa đánh giá được độ ổn định theo khởi tạo. Cần đối chiếu các lượt chạy có cùng giao thức để so sánh kiến trúc.
