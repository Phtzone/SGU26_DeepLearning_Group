# CNN-1D native-rate với Window Z-score và Train Z-score

**Experiment `native_rate_cnn1d_window_zscore_grouped5fold_v1` · Group `20261129T143112Z_8c9f8bcf`.**
**5/5 fold đã kiểm chứng**, 126 epoch, 5,107 mini-batch, 2,134 OOF predictions của 15 subject. Thời lượng từ lúc runner bắt đầu đến khi tạo xong hình là 78.0 phút.

## Mục tiêu và đối chứng

Đo khả năng tổng quát hóa theo subject của CNN-1D với tín hiệu WESAD ở tần số gốc. Đối chứng CNN Common-rate `20261124_full_seed42`, variant `window_zscore`, Test hậu kiểm `20261125_cnn_gru_seed42`. Hai phương pháp dùng cùng cửa sổ, nhãn, split, ngân sách, tiêu chí chọn checkpoint và định nghĩa metrics.

**Kết quả chính.** Validation subject-mean Macro-F1 tại best, trung bình qua 5 fold, 0,5654 → 0,5773. Test subject-mean Macro-F1 0,3964 → 0,4972 (+0,1008). Macro-F1 tăng ở 12 subject, giảm ở 3 và giữ nguyên ở 0.

## Dữ liệu, chuẩn hóa và kiến trúc

Khoảng nửa kín 30 s, stride 15 s. Không resampling đầu vào. 8 kênh ngực 700 Hz × 21.000 mẫu, wrist ACC 32 Hz × 960, wrist BVP 64 Hz × 1.920, wrist EDA/TEMP 4 Hz × 120. Các lưới lấy mẫu có thể lệch mốc đầu một phần chu kỳ. Cùng 2.134 cửa sổ với Common-rate sau khi loại hai cửa sổ theo mask đã kiểm. [Header tần số của 15 subject](../../preflight/20261129T143112Z_8c9f8bcf/sampling_clock_verification.json).

Window Z-score float64, ddof=0 và std < 1e−8 → 1 ở 10 kênh ACC hai vị trí, ECG, EMG, Resp và BVP. EDA và Temp hai vị trí giữ giá trị gốc trước scaler Train. Kết quả cục bộ trả về float32. Từng kênh fit riêng trên Train của mỗi fold và tính cả lượt timestep chồng lấp. Cả 5 scaler khớp preflight qua SHA256 và được fit lại từ Train trong hậu kiểm.

Max trị tuyệt đối Z 39,65 ở chest_EMG, `S17_251663_253583`, Fold 1 validation. [Truy vết cực trị](../../preflight/20261129T143112Z_8c9f8bcf/NORMALIZATION_DIAGNOSTICS.md).

Bốn nhánh Conv1D có 45,339 tham số, đối chứng một nhánh có 47,075. Cùng head 128 → 64 → 3, ReLU, dropout 0,3 và lớp logits. Conv đầu nhánh ngực stride 16, mọi conv dilation 1. Pooling trong mô hình thao tác trên đặc trưng.

[Kiến trúc, receptive field và chi phí](../../preflight/20261129T143112Z_8c9f8bcf/ARCHITECTURE.md) · [Preflight](../../preflight/20261129T143112Z_8c9f8bcf/PREFLIGHT_REPORT.md) · [Cấu hình](../../../../runs/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261129T143112Z_8c9f8bcf/config.yaml) · [Đối chứng thực tế](../../preflight/20261129T143112Z_8c9f8bcf/common_rate_reference.json)

## Huấn luyện và đánh giá

Seed 42, Adam, batch 32, LR 0,001 cố định, weight decay 0,0001, weighted CE, gradient clip 1,0, tối đa 100 epoch và patience 15 với min_delta 0,001. Chọn checkpoint bằng Validation subject-mean F1 với Validation loss để xử lý hòa. Test chỉ chạy sau chọn best.

Tổng thời lượng các fold được ghi trong native là 4364.9 s, đối chứng 826.5 s. Thời lượng nguồn cũ và mới có phạm vi ghi nhận và môi trường máy khác nhau. Working set của tiến trình native được ghi theo fold. Hồ sơ Common-rate thiếu phép đo working set. Tensor đầu vào batch 32 chiếm 21.12 MiB native và 3.28 MiB Common-rate.

| Fold | Test subjects | Epochs | Best | Val F1/subject | Test F1 | Test BA | Test Accuracy | Test Stress Recall | Δ Test F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | S10 S16 S9 | 23 | 8 | 0,4820 | 0,6218 | 0,7242 | 0,6241 | 0,7557 | +0,1690 |
| 2 | S8 S17 S15 | 36 | 21 | 0,4743 | 0,6815 | 0,7171 | 0,6975 | 0,8657 | +0,3452 |
| 3 | S7 S4 S11 | 20 | 5 | 0,6751 | 0,3459 | 0,3620 | 0,4061 | 0,6746 | -0,0938 |
| 4 | S5 S6 S14 | 28 | 13 | 0,5658 | 0,5933 | 0,6035 | 0,7447 | 0,7619 | +0,1126 |
| 5 | S2 S3 S13 | 19 | 4 | 0,6894 | 0,4274 | 0,4063 | 0,5492 | 0,4215 | -0,0370 |

Bảng dưới dùng thứ tự Common-rate → Native-rate. Loss Train tại best là eval CE, còn loss online của mini-batch nằm trong logs. Best native đã replay riêng Train, Validation và Test. Các checkpoint, Train/Val accuracy, split, coverage và thời gian nằm trong bảng CSV.

| Fold | Best Common | Best Native | Train CE | Val CE | Test CE | Gap tại best | Epoch đầu Train F1 ≥ 0,99 (native) | Epoch min Val CE (native) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 8 | 0,0681 → 0,0402 | 4,7020 → 2,2118 | 3,1597 → 1,1752 | 0,6194 → 0,4305 | 6 | 1 |
| 2 | 2 | 21 | 0,2786 → 0,0254 | 0,9431 → 3,3133 | 1,6060 → 1,4733 | 0,3484 → 0,4568 | 7 | 1 |
| 3 | 8 | 5 | 0,0590 → 0,1403 | 2,1975 → 0,7145 | 6,0096 → 2,2118 | 0,2753 → 0,2679 | 8 | 4 |
| 4 | 1 | 13 | 0,5916 → 0,0433 | 1,3907 → 2,1513 | 0,9963 → 1,3894 | 0,1578 → 0,4001 | 7 | 1 |
| 5 | 16 | 4 | 0,0057 → 0,1918 | 1,4101 → 0,6149 | 6,0295 → 1,9701 | 0,1352 → 0,2277 | 12 | 4 |

[Kết quả theo fold](fold_training_evaluation.csv) · [Chênh lệch Test fold](paired_fold_metrics.csv) · [Learning curves PNG](figures/learning_curves_comparison.png) · [SVG](figures/learning_curves_comparison.svg).

## Test theo subject, fold và OOF

Hai mức trung bình dùng SD mẫu, pooled OOF tính một lần trên tất cả cửa sổ. Cùng ba nhãn cố định và quy tắc zero_division=0 khi một lớp vắng mặt. Balanced Accuracy trùng Macro Recall theo định nghĩa này.

| Đơn vị | Chỉ số | Common-rate | Native-rate | Δ |
| --- | --- | --- | --- | --- |
| Pooled OOF | Macro-F1 | 0,4790 | 0,5533 | +0,0743 |
| Pooled OOF | Balanced Accuracy | 0,4840 | 0,5637 | +0,0797 |
| Pooled OOF | Accuracy | 0,5398 | 0,6050 | +0,0651 |
| Pooled OOF | Stress Recall | 0,5078 | 0,7006 | +0,1928 |
| Pooled OOF | Macro Precision | 0,4835 | 0,5627 | +0,0791 |
| Pooled OOF | Macro Recall | 0,4840 | 0,5637 | +0,0797 |
| Fold (5) | Macro-F1 | 0,4348 ± 0,0571 | 0,5340 ± 0,1412 | +0,0992 |
| Fold (5) | Balanced Accuracy | 0,4862 ± 0,0458 | 0,5626 ± 0,1705 | +0,0764 |
| Fold (5) | Accuracy | 0,5405 ± 0,0956 | 0,6043 ± 0,1333 | +0,0638 |
| Fold (5) | Stress Recall | 0,5130 ± 0,3586 | 0,6959 ± 0,1677 | +0,1829 |
| Fold (5) | Macro Precision | 0,5385 ± 0,1579 | 0,5725 ± 0,1329 | +0,0339 |
| Fold (5) | Macro Recall | 0,4862 ± 0,0458 | 0,5626 ± 0,1705 | +0,0764 |
| Subject (15) | Macro-F1 | 0,3964 ± 0,2293 | 0,4972 ± 0,2098 | +0,1008 |
| Subject (15) | Balanced Accuracy | 0,4848 ± 0,1796 | 0,5610 ± 0,2010 | +0,0762 |
| Subject (15) | Accuracy | 0,5412 ± 0,2292 | 0,6036 ± 0,2107 | +0,0624 |
| Subject (15) | Stress Recall | 0,5079 ± 0,4613 | 0,6916 ± 0,3518 | +0,1838 |
| Subject (15) | Macro Precision | 0,4684 ± 0,2164 | 0,5486 ± 0,2511 | +0,0802 |
| Subject (15) | Macro Recall | 0,4848 ± 0,1796 | 0,5610 ± 0,2010 | +0,0762 |

Ba subject có Macro-F1 native thấp nhất là S7 (0,1617), S2 (0,2604), S3 (0,2865). Số liệu ghép cặp, support và Stress Recall từng subject nằm trong CSV.

[Metrics đủ độ chính xác](metric_aggregation.csv) · [Ghép cặp subject](paired_subject_metrics.csv) · [Hình chênh lệch subject](figures/paired_subject_differences.svg) · [OOF dự đoán](../oof_predictions.csv).

## Sai số lớp và overfitting

| Lớp thật | Support | Precision | Recall | F1 | False negatives |
| --- | --- | --- | --- | --- | --- |
| baseline | 1150 | 0,7392 → 0,8083 | 0,6235 → 0,6235 | 0,6764 → 0,7040 | 433 → 433 |
| stress | 638 | 0,4917 → 0,6545 | 0,5078 → 0,7006 | 0,4996 → 0,6768 | 314 → 191 |
| amusement | 346 | 0,2198 → 0,2252 | 0,3208 → 0,3671 | 0,2609 → 0,2791 | 235 → 219 |

Stress Recall Test Fold 1 0,6107 → 0,7557. Độ tự tin trên dự đoán sai: Common-rate 982 lỗi, max softmax trung bình 0,8547, Native-rate 843 lỗi, max softmax trung bình 0,8160. Xác suất softmax tối đa mô tả độ tự tin của dự đoán.

Gap pooled F1 tại best trung bình 0,3072 → 0,3566. Train Macro-F1 đạt ít nhất 0,99 ở 5/5 fold (epoch đầu từ 6 đến 12). Validation loss tăng ngay ở epoch 2 trong 4/5 fold và đạt min trong hai epoch đầu ở 3/5 fold. Validation subject-mean F1 tại best tăng ở 3/5 fold. Các số liệu này mô tả độ khớp Train, diễn biến Validation và mức biến thiên giữa các fold.

[Metrics theo lớp, fold và subject](class_metrics.csv) · [Confusion counts và row-normalized](confusion_matrices.json) · [Ma trận OOF SVG](figures/pooled_confusion_comparison.svg) · [Prediction confidence](prediction_confidence.csv).

## Kiểm chứng và phạm vi kết luận

10 checkpoint, 18 event files, 139 cặp hình khoa học. Sai số tuyệt đối tối đa của xác suất Test replay 0. Đã xác minh SHA256 của 359 tệp đối chứng, input audit và journal được bảo vệ. Kiểm thử tập trung 77 passed, 0 failed, 1 skipped. [Kết quả pytest](../../preflight/20261129T143112Z_8c9f8bcf/pytest_evidence.json).

**Nhật ký kỹ thuật.** Fold 1 vướng xuất metrics theo subject sau epoch 23. Ép true_label về số nguyên tại export, rồi resume cùng group. Trước đó, wrapper tạo cache được chạy lại sau khi sửa cách đóng FileHandler. [Chi tiết](../../preflight/20261129T143112Z_8c9f8bcf/test_export_recovery.json).

Đây là so sánh mô tả ở một seed và 15 subject. Test của đối chứng đã được xem trong quá trình hình thành giả thuyết. Khác biệt biểu diễn cùng với kiến trúc nhánh, receptive field và pooling đều có thể đóng góp vào chênh lệch.

[Hậu kiểm checkpoint và OOF](../verification.json) · [Hình khoa học](../enhanced_visualizations/generation_manifest.json) · [Logs và checkpoints theo fold](../../../../runs/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261129T143112Z_8c9f8bcf/seed_42).
