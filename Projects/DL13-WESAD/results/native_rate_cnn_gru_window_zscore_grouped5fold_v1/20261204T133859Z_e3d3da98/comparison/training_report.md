# CNN-GRU Native-rate với Window Z-score và Train Z-score

**Experiment** `native_rate_cnn_gru_window_zscore_grouped5fold_v1` · **Group** `20261204T133859Z_e3d3da98` · **Device** `cuda`.
**5/5 fold đã kiểm chứng** (`verification.json`: `passed`, sai số replay tối đa `0.00e+00`), 2.134 OOF windows trên 15 subjects.

## Kết quả chính (Đối chứng Common-rate E3 CNN-GRU `20261130T175245Z_f7d2d48c`, seed 42)

- **Validation subject-mean Macro-F1 (mean 5 folds):** `0.5406` → **`0.5659`** (`+0.0253`)
- **Test subject-mean Macro-F1 (15 người):** `0.4178` → **`0.5351`** (`+0.1173`)
- **Ghép cặp 15 người:** tăng ở **10** người, giảm ở **4** người, hòa **1**.

## So sánh 3 mức tổng hợp

| Mức tổng hợp | Chỉ số | Common-rate CNN-GRU | Native-rate CNN-GRU | Δ |
|---|---|---:|---:|---:|
| Subject (15) | Macro-F1 | 0.4178 ± 0.1726 | 0.5351 ± 0.1980 | +0.1173 |
| Subject (15) | Balanced Accuracy | 0.4727 ± 0.1567 | 0.5924 ± 0.1656 | +0.1197 |
| Subject (15) | Accuracy | 0.5726 ± 0.1686 | 0.6309 ± 0.1970 | +0.0582 |
| Subject (15) | Stress Recall | 0.4123 ± 0.4031 | 0.6522 ± 0.3144 | +0.2399 |
| Subject (15) | Macro Precision | 0.4477 ± 0.2030 | 0.6342 ± 0.2031 | +0.1865 |
| Subject (15) | Macro Recall | 0.4727 ± 0.1567 | 0.5924 ± 0.1656 | +0.1197 |
| Fold (5) | Macro-F1 | 0.4452 ± 0.0960 | 0.5714 ± 0.1141 | +0.1262 |
| Fold (5) | Balanced Accuracy | 0.4736 ± 0.0987 | 0.5922 ± 0.1008 | +0.1187 |
| Fold (5) | Accuracy | 0.5724 ± 0.0870 | 0.6307 ± 0.1131 | +0.0583 |
| Fold (5) | Stress Recall | 0.4154 ± 0.3409 | 0.6528 ± 0.2485 | +0.2374 |
| Fold (5) | Macro Precision | 0.5261 ± 0.1175 | 0.6197 ± 0.1018 | +0.0936 |
| Fold (5) | Macro Recall | 0.4736 ± 0.0987 | 0.5922 ± 0.1008 | +0.1187 |
| Pooled OOF | Macro-F1 | 0.4779 | 0.5801 | +0.1022 |
| Pooled OOF | Balanced Accuracy | 0.4714 | 0.5903 | +0.1189 |
| Pooled OOF | Accuracy | 0.5722 | 0.6303 | +0.0581 |
| Pooled OOF | Stress Recall | 0.4107 | 0.6473 | +0.2367 |
| Pooled OOF | Macro Precision | 0.5011 | 0.5924 | +0.0913 |
| Pooled OOF | Macro Recall | 0.4714 | 0.5903 | +0.1189 |

## Chi phí mô hình và thời gian

| Hạng mục | Common-rate E3 CNN-GRU | Native-rate CNN-GRU |
|---|---:|---:|
| Số tham số khả huấn | 80,227 | 78,491 |
| Bộ nhớ tensor đầu vào (batch 32) | 3.28 MiB | 21.12 MiB |
| Chiều dài chuỗi vào GRU | 480 bước (64 Hz / 4) | 30 bước (1 bước/giây) |
| Thiết bị huấn luyện | `cpu` | `cuda` |
| Thời lượng 5 folds (giây) | 2250.1 s | 967.1 s |

> Lưu ý: Common-rate E3 CNN-GRU chạy trên CPU còn Native-rate CNN-GRU chạy trên GPU; để so công bằng chi phí tính toán thời gian thực, bảng dưới đây đo trực tiếp cả 4 mô hình RQ3 trên **cùng GPU NVIDIA GeForce GTX 1650** (batch 32, trung bình 20 bước forward + backward sau warm-up).

### Benchmark chi phí tính toán trên cùng GPU (GTX 1650, batch 32)

| Mô hình (RQ3) | Tham số | Bộ nhớ input (batch 32) | Thời gian 1 bước Fwd+Bwd | Peak VRAM | Test Subject Macro-F1 (seed 42) |
|---|---:|---:|---:|---:|---:|
| Common-rate CNN-1D | 47,075 | 3.28 MiB | 10.54 ms | 172.7 MiB | 0.3964 ± 0.2293 |
| Native-rate CNN-1D | 45,339 | 21.12 MiB | 10.56 ms | 169.2 MiB | 0.4972 ± 0.2098 (`+0.1008`) |
| Common-rate E3 CNN-GRU | 80,227 | 3.28 MiB | 11.63 ms | 308.0 MiB | 0.4178 ± 0.1726 |
| **Native-rate CNN-GRU** | **78,491** | **21.12 MiB** | **12.09 ms** | **173.0 MiB** | **0.5351 ± 0.1980 (`+0.1173`)** |

## Hiệu năng theo từng lớp (Pooled OOF)

| Lớp | Support | Precision (Common → Native) | Recall (Common → Native) | F1 (Common → Native) |
|---|---:|---:|---:|---:|
| baseline | 1150 | 0.7511 → 0.8319 | 0.7609 → 0.6757 | 0.7559 → 0.7457 |
| stress | 638 | 0.5928 → 0.6860 | 0.4107 → 0.6473 | 0.4852 → 0.6661 |
| amusement | 346 | 0.1594 → 0.2592 | 0.2428 → 0.4480 | 0.1924 → 0.3284 |

## Bằng chứng liên kết

- [Paired subject metrics](paired_subject_metrics.csv) · [Biểu đồ chênh lệch PNG](figures/paired_subject_differences.png)
- [Verification JSON](../verification.json) · [OOF predictions](../oof_predictions.csv)
