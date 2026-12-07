# Báo cáo RQ2 — Ablation loại bỏ nhóm tín hiệu cảm biến trên E3 CNN-GRU

- **Mô hình nền:** `Common-rate 64 Hz E3 CNN-GRU` (3-block, **80.227 tham số cố định** ở mọi biến thể).
- **Cơ chế loại bỏ:** Đặt các kênh bị loại bằng `0.0` **sau chuẩn hóa** (`Window Z-score` 10 kênh dao động + `Train-only Z-score` 14 kênh) trên cả Train, Validation và Test, rồi **huấn luyện lại từ đầu**.
- **Giao thức:** Grouped Subject-wise 5-Fold (`9/3/3`, `split_seed = 42`), **2.134 cửa sổ OOF / seed**, training seeds = `[42, 43, 44]` (15 folds / biến thể), thiết bị đồng nhất: `cuda`.
- Đối chiếu thêm mốc E3 CNN-GRU lịch sử (CPU) trên cùng seeds `[42, 43, 44]`: Macro-F1 = `0.4044`, Stress Recall = `0.4301`.

## 1. Bảng tổng hợp kết quả (SD giữa 3 seeds)

| Biến thể | Kênh bị vô hiệu hóa | Kênh hoạt động | Subject Macro-F1 | Δ Macro-F1 vs Full | Stress Recall | Δ Stress Recall | Pooled OOF F1 | T/H/G (15 người) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Đầy đủ 14 kênh (Full) | — (0 kênh) | 14/14 | `0.4134 ± 0.0287` | — | `0.4766 ± 0.0803` | — | `0.4839` | — |
| Bỏ EDA (no_eda) | chest_EDA, wrist_EDA (2) | 12/14 | `0.4715 ± 0.0436` | **+0.0581** | `0.5478 ± 0.0226` | +0.0712 | `0.5314` | 8 / 0 / 7 |

## 2. F1 trung bình theo từng lớp (Pooled OOF)

| Biến thể | Baseline F1 | Stress F1 | Amusement F1 | Pooled Accuracy |
|---|---:|---:|---:|---:|
| Đầy đủ 14 kênh (Full) | 0.6853 | 0.5103 | 0.2561 | 0.5515 |
| Bỏ EDA (no_eda) | 0.6872 | 0.5864 | 0.3206 | 0.5778 |

## 3. Chi tiết hậu kiểm & truy xuất Group ID

| Biến thể | GROUP_ID | Verification | Max Replay Prob Diff |
|---|---|---|---:|
| `full` | `20261207T082411Z_2590ff5f` | `passed` | `0.00e+00` |
| `no_eda` | `20261207T084440Z_fc889cdb` | `passed` | `0.00e+00` |

## 4. Biểu đồ & tệp dữ liệu

- [Biểu đồ Macro-F1 & Stress Recall (PNG)](figures/rq2_ablation_macro_f1_and_stress.png) · [SVG](figures/rq2_ablation_macro_f1_and_stress.svg)
- [Biểu đồ chênh lệch Δ Macro-F1 (PNG)](figures/rq2_paired_delta_macro_f1.png) · [SVG](figures/rq2_paired_delta_macro_f1.svg)
- [Biểu đồ F1 từng lớp (PNG)](figures/rq2_per_class_f1.png) · [SVG](figures/rq2_per_class_f1.svg)
- [Tổng hợp CSV](variant_summary.csv) · [Theo từng seed](variant_seed_summary.csv) · [Ghép cặp 15 người](paired_subject_deltas.csv)

> **Lưu ý diễn giải:** Đây là so sánh mô tả nội bộ trên cùng 15 người WESAD (cửa sổ chồng lấp 50%); không dùng Test để chọn lại cấu hình hay siêu tham số.
