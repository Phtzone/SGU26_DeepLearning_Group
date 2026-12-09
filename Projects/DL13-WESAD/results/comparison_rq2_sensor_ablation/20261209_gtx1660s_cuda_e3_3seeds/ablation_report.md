# Báo cáo RQ2 — Ablation loại bỏ nhóm tín hiệu cảm biến trên E3 CNN-GRU

- **Mô hình nền:** `Common-rate 64 Hz E3 CNN-GRU` (3-block, **80.227 tham số cố định** ở mọi biến thể).
- **Cơ chế loại bỏ:** Đặt các kênh bị loại bằng `0.0` **sau chuẩn hóa** (`Window Z-score` 10 kênh dao động + `Train-only Z-score` 14 kênh) trên cả Train, Validation và Test, rồi **huấn luyện lại từ đầu**.
- **Giao thức:** Grouped Subject-wise 5-Fold (`9/3/3`, `split_seed = 42`), **2.134 cửa sổ OOF / seed**, training seeds = `[42, 43, 44]` (15 fits / biến thể), thiết bị đồng nhất: `cuda` (`NVIDIA GeForce GTX 1660 SUPER`), PyTorch `2.10.0+cu128`, CUDA runtime `12.8`.
- **Ước lượng:** SD sau dấu `±` là SD giữa các seed-level means. CI 95% cho chênh lệch ghép cặp được bootstrap trên 15 subject (10.000 lần lấy mẫu có hoàn lại; seed `20261209`); các seed/fold không được xem là quan sát độc lập.
- **Phạm vi:** Đây là ablation tín hiệu cho hiệu năng phân loại; zero-channel giữ nguyên tensor 14 kênh và số tham số, nên không đo giảm chi phí tính toán hay số cảm biến vật lý cần dùng.
- Đối chiếu thêm mốc E3 CNN-GRU lịch sử (CPU) trên cùng seeds `[42, 43, 44]`: Macro-F1 = `0.4044`, Stress Recall = `0.4301`.

## 1. Bảng tổng hợp kết quả (SD giữa 3 seeds)

| Biến thể | Kênh bị vô hiệu hóa | Kênh hoạt động | Subject Macro-F1 | Δ Macro-F1 vs Full [CI 95% ghép cặp] | Stress Recall | Δ Stress Recall | Pooled OOF F1 | T/H/G (15 người) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Đầy đủ 14 kênh (Full) | — (0 kênh) | 14/14 | `0.4384 ± 0.0137` | — | `0.5088 ± 0.0233` | — | `0.5021` | — |
| Bỏ EDA (no_eda) | chest_EDA, wrist_EDA (2) | 12/14 | `0.4664 ± 0.0077` | **+0.0280** [-0.0852, +0.1546] | `0.5163 ± 0.0466` | +0.0074 [-0.1726, +0.2131] | `0.5289` | 6 / 0 / 9 |
| Bỏ tim mạch (no_cardio) | chest_ECG, wrist_BVP (2) | 12/14 | `0.4373 ± 0.0110` | **-0.0011** [-0.0372, +0.0419] | `0.4699 ± 0.0153` | -0.0389 [-0.1005, +0.0130] | `0.5056` | 5 / 0 / 10 |
| Bỏ gia tốc (no_acc) | chest/wrist ACC X,Y,Z (6) | 8/14 | `0.3617 ± 0.0334` | **-0.0768** [-0.1314, -0.0320] | `0.5238 ± 0.0240` | +0.0150 [-0.0309, +0.0657] | `0.4488` | 2 / 0 / 13 |
| Chỉ cổ tay (wrist_only) | 8 kênh ngực RespiBAN (8) | 6/14 | `0.5263 ± 0.0396` | **+0.0879** [+0.0266, +0.1529] | `0.6080 ± 0.0521` | +0.0992 [-0.0038, +0.2161] | `0.5704` | 12 / 0 / 3 |
| Chỉ ngực (chest_only) | 6 kênh cổ tay E4 (6) | 8/14 | `0.3828 ± 0.0094` | **-0.0556** [-0.1682, +0.0532] | `0.5109 ± 0.0305` | +0.0021 [-0.2488, +0.2531] | `0.4487` | 5 / 0 / 10 |

## 2. F1 trung bình theo từng lớp (Pooled OOF)

| Biến thể | Baseline F1 | Stress F1 | Amusement F1 | Pooled Accuracy |
|---|---:|---:|---:|---:|
| Đầy đủ 14 kênh (Full) | 0.7092 | 0.5420 | 0.2552 | 0.5744 |
| Bỏ EDA (no_eda) | 0.7073 | 0.5641 | 0.3153 | 0.5881 |
| Bỏ tim mạch (no_cardio) | 0.7132 | 0.5239 | 0.2798 | 0.5747 |
| Bỏ gia tốc (no_acc) | 0.6170 | 0.5036 | 0.2258 | 0.5062 |
| Chỉ cổ tay (wrist_only) | 0.7345 | 0.6438 | 0.3329 | 0.6314 |
| Chỉ ngực (chest_only) | 0.6361 | 0.5138 | 0.1962 | 0.5245 |

## 3. Chi tiết hậu kiểm & truy xuất Group ID

| Biến thể | GROUP_ID | Verification | Max Replay Prob Diff |
|---|---|---|---:|
| `full` | `20261209T035830Z_144e8f33` | `passed` | `0.00e+00` |
| `no_eda` | `20261209T043217Z_3746fb77` | `passed` | `0.00e+00` |
| `no_cardio` | `20261209T051311Z_b7500b9d` | `passed` | `0.00e+00` |
| `no_acc` | `20261209T055328Z_63e7f5f2` | `passed` | `0.00e+00` |
| `wrist_only` | `20261209T062908Z_f978a898` | `passed` | `0.00e+00` |
| `chest_only` | `20261209T072214Z_71e2d6da` | `passed` | `0.00e+00` |

## 4. Biểu đồ & tệp dữ liệu

- [Biểu đồ Macro-F1 & Stress Recall (PNG)](figures/rq2_ablation_macro_f1_and_stress.png) · [SVG](figures/rq2_ablation_macro_f1_and_stress.svg)
- [Biểu đồ chênh lệch Δ Macro-F1 (PNG)](figures/rq2_paired_delta_macro_f1.png) · [SVG](figures/rq2_paired_delta_macro_f1.svg)
- [Biểu đồ F1 từng lớp (PNG)](figures/rq2_per_class_f1.png) · [SVG](figures/rq2_per_class_f1.svg)
- [Tổng hợp CSV](variant_summary.csv) · [Theo từng seed](variant_seed_summary.csv) · [Ghép cặp 15 người](paired_subject_deltas.csv)

> **Lưu ý diễn giải:** So sánh mô tả trên cùng 15 người WESAD với cửa sổ chồng lấp 50%; CI bootstrap mô tả độ bất định giữa người trong cohort này, không phải xác nhận độc lập. Không dùng Test để chọn lại cấu hình hay siêu tham số. `no_eda` vô hiệu hóa cả EDA ngực và cổ tay; các biến thể khác theo đúng danh sách kênh trong config.
