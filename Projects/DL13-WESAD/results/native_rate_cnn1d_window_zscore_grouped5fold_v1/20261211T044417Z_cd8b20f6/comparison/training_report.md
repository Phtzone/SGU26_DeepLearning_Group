# CNN-1D native-rate với Window Z-score và Train Z-score

**Experiment `native_rate_cnn1d_window_zscore_grouped5fold_v1` · Group `20261211T044417Z_cd8b20f6`.**
**5/5 fold đã kiểm chứng**, 141 epoch, 5,737 mini-batch, 2,134 OOF predictions của 15 subject. Thời lượng từ lúc runner bắt đầu đến khi tạo xong hình là 42.5 phút.

## Mục tiêu và đối chứng

Đo khả năng tổng quát hóa theo subject của CNN-1D với tín hiệu WESAD ở tần số gốc. Đối chứng CNN Common-rate `20261124_full_seed42`, variant `window_zscore`, Test hậu kiểm `20261125_cnn_gru_seed42`. Hai phương pháp dùng cùng cửa sổ, nhãn, split, ngân sách, tiêu chí chọn checkpoint và định nghĩa metrics.

**Kết quả chính.** Validation subject-mean Macro-F1 tại best, trung bình qua 5 fold, 0,5654 → 0,5750. Test subject-mean Macro-F1 0,3964 → 0,5003 (+0,1039). Macro-F1 tăng ở 12 subject, giảm ở 3 và giữ nguyên ở 0.

## Dữ liệu, chuẩn hóa và kiến trúc

Khoảng nửa kín 30 s, stride 15 s. Không resampling đầu vào. 8 kênh ngực 700 Hz × 21.000 mẫu, wrist ACC 32 Hz × 960, wrist BVP 64 Hz × 1.920, wrist EDA/TEMP 4 Hz × 120. Các lưới lấy mẫu có thể lệch mốc đầu một phần chu kỳ. Cùng 2.134 cửa sổ với Common-rate sau khi loại hai cửa sổ theo mask đã kiểm.

Window Z-score float64, ddof=0 và std < 1e−8 → 1 ở 10 kênh ACC hai vị trí, ECG, EMG, Resp và BVP. EDA và Temp hai vị trí giữ giá trị gốc trước scaler Train. Kết quả cục bộ trả về float32. Từng kênh fit riêng trên Train của mỗi fold và tính cả lượt timestep chồng lấp. Cả 5 scaler khớp preflight qua SHA256 và được fit lại từ Train trong hậu kiểm.

Max trị tuyệt đối Z 39,65 ở chest_EMG, `S17_251663_253583`, Fold 1 validation. [Truy vết cực trị](../../preflight/20261211T044417Z_cd8b20f6/NORMALIZATION_DIAGNOSTICS.md).

Bốn nhánh Conv1D có 45,339 tham số, đối chứng một nhánh có 47,075. Cùng head 128 → 64 → 3, ReLU, dropout 0,3 và lớp logits. Conv đầu nhánh ngực stride 16, mọi conv dilation 1. Pooling trong mô hình thao tác trên đặc trưng.

[Kiến trúc, receptive field và chi phí](../../preflight/20261211T044417Z_cd8b20f6/ARCHITECTURE.md) · [Preflight](../../preflight/20261211T044417Z_cd8b20f6/PREFLIGHT_REPORT.md) · [Cấu hình](../../../../runs/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261211T044417Z_cd8b20f6/config.yaml) · [Đối chứng thực tế](../../preflight/20261211T044417Z_cd8b20f6/common_rate_reference.json)

## Huấn luyện và đánh giá

Seed 43, Adam, batch 32, LR 0,001 cố định, weight decay 0,0001, weighted CE, gradient clip 1,0, tối đa 100 epoch và patience 15 với min_delta 0,001. Chọn checkpoint bằng Validation subject-mean F1 với Validation loss để xử lý hòa. Test chỉ chạy sau chọn best.

Tổng thời lượng các fold được ghi trong native là 2500.3 s, đối chứng 826.5 s. Thời lượng nguồn cũ và mới có phạm vi ghi nhận và môi trường máy khác nhau. Working set của tiến trình native được ghi theo fold. Hồ sơ Common-rate thiếu phép đo working set. Tensor đầu vào batch 32 chiếm 21.12 MiB native và 3.28 MiB Common-rate.

| Fold | Test subjects | Epochs | Best | Val F1/subject | Test F1 | Test BA | Test Accuracy | Test Stress Recall | Δ Test F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | S10 S16 S9 | 26 | 11 | 0,4556 | 0,5990 | 0,7108 | 0,6032 | 0,8702 | +0,1462 |
| 2 | S8 S17 S15 | 18 | 3 | 0,4443 | 0,6066 | 0,6126 | 0,6813 | 0,4552 | +0,2703 |
| 3 | S7 S4 S11 | 52 | 37 | 0,7161 | 0,3915 | 0,4473 | 0,4812 | 1,0000 | -0,0482 |
| 4 | S5 S6 S14 | 28 | 13 | 0,5207 | 0,5328 | 0,5521 | 0,5644 | 0,4603 | +0,0521 |
| 5 | S2 S3 S13 | 17 | 2 | 0,7383 | 0,5116 | 0,5167 | 0,6906 | 0,4876 | +0,0472 |

Bảng dưới dùng thứ tự Common-rate → Native-rate. Loss Train tại best là eval CE, còn loss online của mini-batch nằm trong logs. Best native đã replay riêng Train, Validation và Test. Các checkpoint, Train/Val accuracy, split, coverage và thời gian nằm trong bảng CSV.

| Fold | Best Common | Best Native | Train CE | Val CE | Test CE | Gap tại best | Epoch đầu Train F1 ≥ 0,99 (native) | Epoch min Val CE (native) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 11 | 0,0681 → 0,0335 | 4,7020 → 2,6882 | 3,1597 → 1,3499 | 0,6194 → 0,4503 | 10 | 1 |
| 2 | 2 | 3 | 0,2786 → 0,2000 | 0,9431 → 1,2085 | 1,6060 → 0,9258 | 0,3484 → 0,4504 | 5 | 3 |
| 3 | 8 | 37 | 0,0590 → 0,0031 | 2,1975 → 1,0465 | 6,0096 → 5,5046 | 0,2753 → 0,2798 | 8 | 4 |
| 4 | 1 | 13 | 0,5916 → 0,0438 | 1,3907 → 2,2652 | 0,9963 → 1,4285 | 0,1578 → 0,3840 | 11 | 1 |
| 5 | 16 | 2 | 0,0057 → 0,4856 | 1,4101 → 0,6741 | 6,0295 → 1,2113 | 0,1352 → 0,1309 | 6 | 2 |

[Kết quả theo fold](fold_training_evaluation.csv) · [Chênh lệch Test fold](paired_fold_metrics.csv) · [Learning curves PNG](figures/learning_curves_comparison.png) · [SVG](figures/learning_curves_comparison.svg).

## Test theo subject, fold và OOF

Hai mức trung bình dùng SD mẫu, pooled OOF tính một lần trên tất cả cửa sổ. Cùng ba nhãn cố định và quy tắc zero_division=0 khi một lớp vắng mặt. Balanced Accuracy trùng Macro Recall theo định nghĩa này.

| Đơn vị | Chỉ số | Common-rate | Native-rate | Δ |
| --- | --- | --- | --- | --- |
| Pooled OOF | Macro-F1 | 0,4790 | 0,5570 | +0,0780 |
| Pooled OOF | Balanced Accuracy | 0,4840 | 0,5672 | +0,0831 |
| Pooled OOF | Accuracy | 0,5398 | 0,6040 | +0,0642 |
| Pooled OOF | Stress Recall | 0,5078 | 0,6552 | +0,1473 |
| Pooled OOF | Macro Precision | 0,4835 | 0,5625 | +0,0789 |
| Pooled OOF | Macro Recall | 0,4840 | 0,5672 | +0,0831 |
| Fold (5) | Macro-F1 | 0,4348 ± 0,0571 | 0,5283 ± 0,0868 | +0,0935 |
| Fold (5) | Balanced Accuracy | 0,4862 ± 0,0458 | 0,5679 ± 0,0998 | +0,0817 |
| Fold (5) | Accuracy | 0,5405 ± 0,0956 | 0,6042 ± 0,0868 | +0,0636 |
| Fold (5) | Stress Recall | 0,5130 ± 0,3586 | 0,6547 ± 0,2604 | +0,1417 |
| Fold (5) | Macro Precision | 0,5385 ± 0,1579 | 0,5896 ± 0,0929 | +0,0511 |
| Fold (5) | Macro Recall | 0,4862 ± 0,0458 | 0,5679 ± 0,0998 | +0,0817 |
| Subject (15) | Macro-F1 | 0,3964 ± 0,2293 | 0,5003 ± 0,1678 | +0,1039 |
| Subject (15) | Balanced Accuracy | 0,4848 ± 0,1796 | 0,5656 ± 0,1484 | +0,0808 |
| Subject (15) | Accuracy | 0,5412 ± 0,2292 | 0,6045 ± 0,1822 | +0,0633 |
| Subject (15) | Stress Recall | 0,5079 ± 0,4613 | 0,6471 ± 0,3764 | +0,1393 |
| Subject (15) | Macro Precision | 0,4684 ± 0,2164 | 0,5967 ± 0,2082 | +0,1283 |
| Subject (15) | Macro Recall | 0,4848 ± 0,1796 | 0,5656 ± 0,1484 | +0,0808 |

Ba subject có Macro-F1 native thấp nhất là S7 (0,1667), S2 (0,2475), S11 (0,2823). Số liệu ghép cặp, support và Stress Recall từng subject nằm trong CSV.

[Metrics đủ độ chính xác](metric_aggregation.csv) · [Ghép cặp subject](paired_subject_metrics.csv) · [Hình chênh lệch subject](figures/paired_subject_differences.svg) · [OOF dự đoán](../oof_predictions.csv).

## Sai số lớp và overfitting

| Lớp thật | Support | Precision | Recall | F1 | False negatives |
| --- | --- | --- | --- | --- | --- |
| baseline | 1150 | 0,7392 → 0,7623 | 0,6235 → 0,6330 | 0,6764 → 0,6917 | 433 → 422 |
| stress | 638 | 0,4917 → 0,6656 | 0,5078 → 0,6552 | 0,4996 → 0,6603 | 314 → 220 |
| amusement | 346 | 0,2198 → 0,2595 | 0,3208 → 0,4133 | 0,2609 → 0,3188 | 235 → 203 |

Stress Recall Test Fold 1 0,6107 → 0,8702. Độ tự tin trên dự đoán sai: Common-rate 982 lỗi, max softmax trung bình 0,8547, Native-rate 845 lỗi, max softmax trung bình 0,8162. Xác suất softmax tối đa mô tả độ tự tin của dự đoán.

Gap pooled F1 tại best trung bình 0,3072 → 0,3391. Train Macro-F1 đạt ít nhất 0,99 ở 5/5 fold (epoch đầu từ 5 đến 11). Validation loss tăng ngay ở epoch 2 trong 3/5 fold và đạt min trong hai epoch đầu ở 3/5 fold. Validation subject-mean F1 tại best tăng ở 2/5 fold. Các số liệu này mô tả độ khớp Train, diễn biến Validation và mức biến thiên giữa các fold.

[Metrics theo lớp, fold và subject](class_metrics.csv) · [Confusion counts và row-normalized](confusion_matrices.json) · [Ma trận OOF SVG](figures/pooled_confusion_comparison.svg) · [Prediction confidence](prediction_confidence.csv).

## Kiểm chứng và phạm vi kết luận

10 checkpoint, 15 event files, 139 cặp hình khoa học. Sai số tuyệt đối tối đa của xác suất Test replay 0. Đã xác minh SHA256 của 359 tệp đối chứng, input audit và journal được bảo vệ. 

**Nhật ký kỹ thuật.** Không ghi nhận lỗi thực thi ở cấp group.  [Chi tiết](../../../../runs/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261211T044417Z_cd8b20f6/logs/events.jsonl).

Đây là so sánh mô tả ở một seed và 15 subject. Test của đối chứng đã được xem trong quá trình hình thành giả thuyết. Khác biệt biểu diễn cùng với kiến trúc nhánh, receptive field và pooling đều có thể đóng góp vào chênh lệch.

[Hậu kiểm checkpoint và OOF](../verification.json) · [Hình khoa học](../enhanced_visualizations/generation_manifest.json) · [Logs và checkpoints theo fold](../../../../runs/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261211T044417Z_cd8b20f6/seed_43).
