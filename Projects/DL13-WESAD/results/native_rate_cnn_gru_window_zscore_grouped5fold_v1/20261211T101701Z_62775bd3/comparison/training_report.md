# CNN-GRU Native-rate với Window Z-score và Train Z-score

**Experiment** `native_rate_cnn_gru_window_zscore_grouped5fold_v1` · **Group** `20261211T101701Z_62775bd3` · **Native training seed** `44` ? **Device** `cuda`.
**5/5 fold đã kiểm chứng** (`verification.json`: `passed`, sai số replay tối đa `0.00e+00`), 2.134 OOF windows trên 15 subjects.

## Kết quả chính (Đối chứng Common-rate E3 CNN-GRU `20261130T175245Z_f7d2d48c`, seed 42)

Hai l??t d?ng training seed kh?c nhau. Ch?nh l?ch m? t? k?t qu? c?a hai l??t ch?y.

- **Validation subject-mean Macro-F1 (mean 5 folds):** `0.5406` → **`0.5853`** (`+0.0447`)
- **Test subject-mean Macro-F1 (15 người):** `0.4178` → **`0.5154`** (`+0.0976`)
- **Ghép cặp 15 người:** tăng ở **12** người, giảm ở **2** người, hòa **1**.

## So sánh 3 mức tổng hợp

| Mức tổng hợp | Chỉ số | Common-rate CNN-GRU | Native-rate CNN-GRU | Δ |
|---|---|---:|---:|---:|
| Subject (15) | Macro-F1 | 0.4178 ± 0.1726 | 0.5154 ± 0.1817 | +0.0976 |
| Subject (15) | Balanced Accuracy | 0.4727 ± 0.1567 | 0.5668 ± 0.1751 | +0.0941 |
| Subject (15) | Accuracy | 0.5726 ± 0.1686 | 0.6239 ± 0.1655 | +0.0512 |
| Subject (15) | Stress Recall | 0.4123 ± 0.4031 | 0.6798 ± 0.3485 | +0.2675 |
| Subject (15) | Macro Precision | 0.4477 ± 0.2030 | 0.6002 ± 0.1788 | +0.1526 |
| Subject (15) | Macro Recall | 0.4727 ± 0.1567 | 0.5668 ± 0.1751 | +0.0941 |
| Fold (5) | Macro-F1 | 0.4452 ± 0.0960 | 0.5455 ± 0.1326 | +0.1002 |
| Fold (5) | Balanced Accuracy | 0.4736 ± 0.0987 | 0.5686 ± 0.1457 | +0.0950 |
| Fold (5) | Accuracy | 0.5724 ± 0.0870 | 0.6240 ± 0.1076 | +0.0516 |
| Fold (5) | Stress Recall | 0.4154 ± 0.3409 | 0.6856 ± 0.1640 | +0.2702 |
| Fold (5) | Macro Precision | 0.5261 ± 0.1175 | 0.5790 ± 0.1294 | +0.0529 |
| Fold (5) | Macro Recall | 0.4736 ± 0.0987 | 0.5686 ± 0.1457 | +0.0950 |
| Pooled OOF | Macro-F1 | 0.4779 | 0.5626 | +0.0848 |
| Pooled OOF | Balanced Accuracy | 0.4714 | 0.5693 | +0.0978 |
| Pooled OOF | Accuracy | 0.5722 | 0.6242 | +0.0520 |
| Pooled OOF | Stress Recall | 0.4107 | 0.6897 | +0.2790 |
| Pooled OOF | Macro Precision | 0.5011 | 0.5606 | +0.0595 |
| Pooled OOF | Macro Recall | 0.4714 | 0.5693 | +0.0978 |

## Chi phí mô hình và thời gian

| Hạng mục | Common-rate E3 CNN-GRU | Native-rate CNN-GRU |
|---|---:|---:|
| Số tham số khả huấn | 80,227 | 78,491 |
| Bộ nhớ tensor đầu vào (batch 32) | 3.28 MiB | 21.12 MiB |
| Chiều dài chuỗi vào GRU | 480 bước (64 Hz / 4) | 30 bước (1 bước/giây) |
| Thiết bị huấn luyện | `cpu` | `cuda` |
| Thời lượng 5 folds (giây) | 2250.1 s | 800.3 s |

> Lưu ý: Common-rate E3 CNN-GRU chạy trên CPU còn Native-rate CNN-GRU chạy trên GPU; để so công bằng chi phí tính toán thời gian thực, cần đối chiếu trên cùng thiết bị.

## Hiệu năng theo từng lớp (Pooled OOF)

| Lớp | Support | Precision (Common → Native) | Recall (Common → Native) | F1 (Common → Native) |
|---|---:|---:|---:|---:|
| baseline | 1150 | 0.7511 → 0.7532 | 0.7609 → 0.6713 | 0.7559 → 0.7099 |
| stress | 638 | 0.5928 → 0.6528 | 0.4107 → 0.6897 | 0.4852 → 0.6707 |
| amusement | 346 | 0.1594 → 0.2759 | 0.2428 → 0.3468 | 0.1924 → 0.3073 |

## Bằng chứng liên kết

- [Paired subject metrics](paired_subject_metrics.csv) · [Biểu đồ chênh lệch PNG](figures/paired_subject_differences.png)
- [Verification JSON](../verification.json) · [OOF predictions](../oof_predictions.csv)
