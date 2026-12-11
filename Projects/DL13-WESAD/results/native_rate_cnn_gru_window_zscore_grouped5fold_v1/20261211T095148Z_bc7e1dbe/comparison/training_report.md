# CNN-GRU Native-rate với Window Z-score và Train Z-score

**Experiment** `native_rate_cnn_gru_window_zscore_grouped5fold_v1` · **Group** `20261211T095148Z_bc7e1dbe` · **Native training seed** `43` ? **Device** `cuda`.
**5/5 fold đã kiểm chứng** (`verification.json`: `passed`, sai số replay tối đa `0.00e+00`), 2.134 OOF windows trên 15 subjects.

## Kết quả chính (Đối chứng Common-rate E3 CNN-GRU `20261130T175245Z_f7d2d48c`, seed 42)

Hai l??t d?ng training seed kh?c nhau. Ch?nh l?ch m? t? k?t qu? c?a hai l??t ch?y.

- **Validation subject-mean Macro-F1 (mean 5 folds):** `0.5406` → **`0.6085`** (`+0.0679`)
- **Test subject-mean Macro-F1 (15 người):** `0.4178` → **`0.4674`** (`+0.0496`)
- **Ghép cặp 15 người:** tăng ở **9** người, giảm ở **4** người, hòa **2**.

## So sánh 3 mức tổng hợp

| Mức tổng hợp | Chỉ số | Common-rate CNN-GRU | Native-rate CNN-GRU | Δ |
|---|---|---:|---:|---:|
| Subject (15) | Macro-F1 | 0.4178 ± 0.1726 | 0.4674 ± 0.2252 | +0.0496 |
| Subject (15) | Balanced Accuracy | 0.4727 ± 0.1567 | 0.5144 ± 0.1817 | +0.0417 |
| Subject (15) | Accuracy | 0.5726 ± 0.1686 | 0.5809 ± 0.2335 | +0.0083 |
| Subject (15) | Stress Recall | 0.4123 ± 0.4031 | 0.5721 ± 0.3980 | +0.1598 |
| Subject (15) | Macro Precision | 0.4477 ± 0.2030 | 0.5496 ± 0.2460 | +0.1019 |
| Subject (15) | Macro Recall | 0.4727 ± 0.1567 | 0.5144 ± 0.1817 | +0.0417 |
| Fold (5) | Macro-F1 | 0.4452 ± 0.0960 | 0.4981 ± 0.0652 | +0.0528 |
| Fold (5) | Balanced Accuracy | 0.4736 ± 0.0987 | 0.5167 ± 0.0687 | +0.0432 |
| Fold (5) | Accuracy | 0.5724 ± 0.0870 | 0.5813 ± 0.0897 | +0.0089 |
| Fold (5) | Stress Recall | 0.4154 ± 0.3409 | 0.5791 ± 0.2645 | +0.1637 |
| Fold (5) | Macro Precision | 0.5261 ± 0.1175 | 0.5573 ± 0.0535 | +0.0312 |
| Fold (5) | Macro Recall | 0.4736 ± 0.0987 | 0.5167 ± 0.0687 | +0.0432 |
| Pooled OOF | Macro-F1 | 0.4779 | 0.5151 | +0.0372 |
| Pooled OOF | Balanced Accuracy | 0.4714 | 0.5151 | +0.0437 |
| Pooled OOF | Accuracy | 0.5722 | 0.5815 | +0.0094 |
| Pooled OOF | Stress Recall | 0.4107 | 0.5752 | +0.1646 |
| Pooled OOF | Macro Precision | 0.5011 | 0.5252 | +0.0241 |
| Pooled OOF | Macro Recall | 0.4714 | 0.5151 | +0.0437 |

## Chi phí mô hình và thời gian

| Hạng mục | Common-rate E3 CNN-GRU | Native-rate CNN-GRU |
|---|---:|---:|
| Số tham số khả huấn | 80,227 | 78,491 |
| Bộ nhớ tensor đầu vào (batch 32) | 3.28 MiB | 21.12 MiB |
| Chiều dài chuỗi vào GRU | 480 bước (64 Hz / 4) | 30 bước (1 bước/giây) |
| Thiết bị huấn luyện | `cpu` | `cuda` |
| Thời lượng 5 folds (giây) | 2250.1 s | 1216.3 s |

> Lưu ý: Common-rate E3 CNN-GRU chạy trên CPU còn Native-rate CNN-GRU chạy trên GPU; để so công bằng chi phí tính toán thời gian thực, cần đối chiếu trên cùng thiết bị.

## Hiệu năng theo từng lớp (Pooled OOF)

| Lớp | Support | Precision (Common → Native) | Recall (Common → Native) | F1 (Common → Native) |
|---|---:|---:|---:|---:|
| baseline | 1150 | 0.7511 → 0.7708 | 0.7609 → 0.6696 | 0.7559 → 0.7166 |
| stress | 638 | 0.5928 → 0.6096 | 0.4107 → 0.5752 | 0.4852 → 0.5919 |
| amusement | 346 | 0.1594 → 0.1951 | 0.2428 → 0.3006 | 0.1924 → 0.2366 |

## Bằng chứng liên kết

- [Paired subject metrics](paired_subject_metrics.csv) · [Biểu đồ chênh lệch PNG](figures/paired_subject_differences.png)
- [Verification JSON](../verification.json) · [OOF predictions](../oof_predictions.csv)
