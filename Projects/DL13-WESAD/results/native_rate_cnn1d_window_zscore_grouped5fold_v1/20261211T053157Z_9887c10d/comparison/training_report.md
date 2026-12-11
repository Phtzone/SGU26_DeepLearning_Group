# CNN-1D native-rate với Window Z-score và Train Z-score

**Experiment `native_rate_cnn1d_window_zscore_grouped5fold_v1` · Group `20261211T053157Z_9887c10d`.**
**5/5 fold đã kiểm chứng**, 103 epoch, 4,185 mini-batch, 2,134 OOF predictions của 15 subject. Thời lượng từ lúc runner bắt đầu đến khi tạo xong hình là 24.9 phút.

## Mục tiêu và đối chứng

Đo khả năng tổng quát hóa theo subject của CNN-1D với tín hiệu WESAD ở tần số gốc. Đối chứng CNN Common-rate `20261124_full_seed42`, variant `window_zscore`, Test hậu kiểm `20261125_cnn_gru_seed42`. Hai phương pháp dùng cùng cửa sổ, nhãn, split, ngân sách, tiêu chí chọn checkpoint và định nghĩa metrics.

**Kết quả chính.** Validation subject-mean Macro-F1 tại best, trung bình qua 5 fold, 0,5654 → 0,6027. Test subject-mean Macro-F1 0,3964 → 0,5190 (+0,1226). Macro-F1 tăng ở 9 subject, giảm ở 5 và giữ nguyên ở 1.

## Dữ liệu, chuẩn hóa và kiến trúc

Khoảng nửa kín 30 s, stride 15 s. Không resampling đầu vào. 8 kênh ngực 700 Hz × 21.000 mẫu, wrist ACC 32 Hz × 960, wrist BVP 64 Hz × 1.920, wrist EDA/TEMP 4 Hz × 120. Các lưới lấy mẫu có thể lệch mốc đầu một phần chu kỳ. Cùng 2.134 cửa sổ với Common-rate sau khi loại hai cửa sổ theo mask đã kiểm.

Window Z-score float64, ddof=0 và std < 1e−8 → 1 ở 10 kênh ACC hai vị trí, ECG, EMG, Resp và BVP. EDA và Temp hai vị trí giữ giá trị gốc trước scaler Train. Kết quả cục bộ trả về float32. Từng kênh fit riêng trên Train của mỗi fold và tính cả lượt timestep chồng lấp. Cả 5 scaler khớp preflight qua SHA256 và được fit lại từ Train trong hậu kiểm.

Max trị tuyệt đối Z 39,65 ở chest_EMG, `S17_251663_253583`, Fold 1 validation. [Truy vết cực trị](../../preflight/20261211T053157Z_9887c10d/NORMALIZATION_DIAGNOSTICS.md).

Bốn nhánh Conv1D có 45,339 tham số, đối chứng một nhánh có 47,075. Cùng head 128 → 64 → 3, ReLU, dropout 0,3 và lớp logits. Conv đầu nhánh ngực stride 16, mọi conv dilation 1. Pooling trong mô hình thao tác trên đặc trưng.

[Kiến trúc, receptive field và chi phí](../../preflight/20261211T053157Z_9887c10d/ARCHITECTURE.md) · [Preflight](../../preflight/20261211T053157Z_9887c10d/PREFLIGHT_REPORT.md) · [Cấu hình](../../../../runs/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261211T053157Z_9887c10d/config.yaml) · [Đối chứng thực tế](../../preflight/20261211T053157Z_9887c10d/common_rate_reference.json)

## Huấn luyện và đánh giá

Seed 44, Adam, batch 32, LR 0,001 cố định, weight decay 0,0001, weighted CE, gradient clip 1,0, tối đa 100 epoch và patience 15 với min_delta 0,001. Chọn checkpoint bằng Validation subject-mean F1 với Validation loss để xử lý hòa. Test chỉ chạy sau chọn best.

Tổng thời lượng các fold được ghi trong native là 1449.4 s, đối chứng 826.5 s. Thời lượng nguồn cũ và mới có phạm vi ghi nhận và môi trường máy khác nhau. Working set của tiến trình native được ghi theo fold. Hồ sơ Common-rate thiếu phép đo working set. Tensor đầu vào batch 32 chiếm 21.12 MiB native và 3.28 MiB Common-rate.

| Fold | Test subjects | Epochs | Best | Val F1/subject | Test F1 | Test BA | Test Accuracy | Test Stress Recall | Δ Test F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | S10 S16 S9 | 21 | 6 | 0,5367 | 0,5938 | 0,5822 | 0,6497 | 0,6947 | +0,1410 |
| 2 | S8 S17 S15 | 17 | 2 | 0,5232 | 0,6692 | 0,6866 | 0,6998 | 0,7090 | +0,3328 |
| 3 | S7 S4 S11 | 28 | 13 | 0,6338 | 0,3500 | 0,3808 | 0,4225 | 0,7540 | -0,0897 |
| 4 | S5 S6 S14 | 18 | 3 | 0,5628 | 0,6188 | 0,6611 | 0,6792 | 0,3571 | +0,1381 |
| 5 | S2 S3 S13 | 19 | 4 | 0,7572 | 0,4952 | 0,5423 | 0,6882 | 0,7686 | +0,0308 |

Bảng dưới dùng thứ tự Common-rate → Native-rate. Loss Train tại best là eval CE, còn loss online của mini-batch nằm trong logs. Best native đã replay riêng Train, Validation và Test. Các checkpoint, Train/Val accuracy, split, coverage và thời gian nằm trong bảng CSV.

| Fold | Best Common | Best Native | Train CE | Val CE | Test CE | Gap tại best | Epoch đầu Train F1 ≥ 0,99 (native) | Epoch min Val CE (native) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10 | 6 | 0,0681 → 0,3924 | 4,7020 → 1,6696 | 3,1597 → 1,0702 | 0,6194 → 0,2776 | 14 | 1 |
| 2 | 2 | 2 | 0,2786 → 0,3416 | 0,9431 → 0,9854 | 1,6060 → 0,7298 | 0,3484 → 0,3488 | 8 | 2 |
| 3 | 8 | 13 | 0,0590 → 0,0643 | 2,1975 → 1,3005 | 6,0096 → 4,2521 | 0,2753 → 0,3501 | 11 | 3 |
| 4 | 1 | 3 | 0,5916 → 0,2619 | 1,3907 → 1,1263 | 0,9963 → 0,8838 | 0,1578 → 0,2914 | 10 | 2 |
| 5 | 16 | 4 | 0,0057 → 0,2053 | 1,4101 → 0,5584 | 6,0295 → 1,8746 | 0,1352 → 0,1542 | 7 | 4 |

[Kết quả theo fold](fold_training_evaluation.csv) · [Chênh lệch Test fold](paired_fold_metrics.csv) · [Learning curves PNG](figures/learning_curves_comparison.png) · [SVG](figures/learning_curves_comparison.svg).

## Test theo subject, fold và OOF

Hai mức trung bình dùng SD mẫu, pooled OOF tính một lần trên tất cả cửa sổ. Cùng ba nhãn cố định và quy tắc zero_division=0 khi một lớp vắng mặt. Balanced Accuracy trùng Macro Recall theo định nghĩa này.

| Đơn vị | Chỉ số | Common-rate | Native-rate | Δ |
| --- | --- | --- | --- | --- |
| Pooled OOF | Macro-F1 | 0,4790 | 0,5648 | +0,0859 |
| Pooled OOF | Balanced Accuracy | 0,4840 | 0,5701 | +0,0860 |
| Pooled OOF | Accuracy | 0,5398 | 0,6279 | +0,0881 |
| Pooled OOF | Stress Recall | 0,5078 | 0,6567 | +0,1489 |
| Pooled OOF | Macro Precision | 0,4835 | 0,5620 | +0,0784 |
| Pooled OOF | Macro Recall | 0,4840 | 0,5701 | +0,0860 |
| Fold (5) | Macro-F1 | 0,4348 ± 0,0571 | 0,5454 ± 0,1262 | +0,1106 |
| Fold (5) | Balanced Accuracy | 0,4862 ± 0,0458 | 0,5706 ± 0,1211 | +0,0844 |
| Fold (5) | Accuracy | 0,5405 ± 0,0956 | 0,6279 ± 0,1163 | +0,0874 |
| Fold (5) | Stress Recall | 0,5130 ± 0,3586 | 0,6567 ± 0,1702 | +0,1437 |
| Fold (5) | Macro Precision | 0,5385 ± 0,1579 | 0,5759 ± 0,1366 | +0,0374 |
| Fold (5) | Macro Recall | 0,4862 ± 0,0458 | 0,5706 ± 0,1211 | +0,0844 |
| Subject (15) | Macro-F1 | 0,3964 ± 0,2293 | 0,5190 ± 0,1724 | +0,1226 |
| Subject (15) | Balanced Accuracy | 0,4848 ± 0,1796 | 0,5681 ± 0,1438 | +0,0833 |
| Subject (15) | Accuracy | 0,5412 ± 0,2292 | 0,6274 ± 0,1632 | +0,0863 |
| Subject (15) | Stress Recall | 0,5079 ± 0,4613 | 0,6493 ± 0,3704 | +0,1414 |
| Subject (15) | Macro Precision | 0,4684 ± 0,2164 | 0,6114 ± 0,1828 | +0,1430 |
| Subject (15) | Macro Recall | 0,4848 ± 0,1796 | 0,5681 ± 0,1438 | +0,0833 |

Ba subject có Macro-F1 native thấp nhất là S7 (0,1494), S11 (0,2940), S2 (0,4179). Số liệu ghép cặp, support và Stress Recall từng subject nằm trong CSV.

[Metrics đủ độ chính xác](metric_aggregation.csv) · [Ghép cặp subject](paired_subject_metrics.csv) · [Hình chênh lệch subject](figures/paired_subject_differences.svg) · [OOF dự đoán](../oof_predictions.csv).

## Sai số lớp và overfitting

| Lớp thật | Support | Precision | Recall | F1 | False negatives |
| --- | --- | --- | --- | --- | --- |
| baseline | 1150 | 0,7392 → 0,7502 | 0,6235 → 0,6922 | 0,6764 → 0,7200 | 433 → 354 |
| stress | 638 | 0,4917 → 0,6263 | 0,5078 → 0,6567 | 0,4996 → 0,6412 | 314 → 219 |
| amusement | 346 | 0,2198 → 0,3094 | 0,3208 → 0,3613 | 0,2609 → 0,3333 | 235 → 221 |

Stress Recall Test Fold 1 0,6107 → 0,6947. Độ tự tin trên dự đoán sai: Common-rate 982 lỗi, max softmax trung bình 0,8547, Native-rate 794 lỗi, max softmax trung bình 0,7649. Xác suất softmax tối đa mô tả độ tự tin của dự đoán.

Gap pooled F1 tại best trung bình 0,3072 → 0,2844. Train Macro-F1 đạt ít nhất 0,99 ở 5/5 fold (epoch đầu từ 7 đến 14). Validation loss tăng ngay ở epoch 2 trong 1/5 fold và đạt min trong hai epoch đầu ở 3/5 fold. Validation subject-mean F1 tại best tăng ở 3/5 fold. Các số liệu này mô tả độ khớp Train, diễn biến Validation và mức biến thiên giữa các fold.

[Metrics theo lớp, fold và subject](class_metrics.csv) · [Confusion counts và row-normalized](confusion_matrices.json) · [Ma trận OOF SVG](figures/pooled_confusion_comparison.svg) · [Prediction confidence](prediction_confidence.csv).

## Kiểm chứng và phạm vi kết luận

10 checkpoint, 15 event files, 139 cặp hình khoa học. Sai số tuyệt đối tối đa của xác suất Test replay 0. Đã xác minh SHA256 của 359 tệp đối chứng, input audit và journal được bảo vệ. 

**Nhật ký kỹ thuật.** Không ghi nhận lỗi thực thi ở cấp group.  [Chi tiết](../../../../runs/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261211T053157Z_9887c10d/logs/events.jsonl).

Đây là so sánh mô tả ở một seed và 15 subject. Test của đối chứng đã được xem trong quá trình hình thành giả thuyết. Khác biệt biểu diễn cùng với kiến trúc nhánh, receptive field và pooling đều có thể đóng góp vào chênh lệch.

[Hậu kiểm checkpoint và OOF](../verification.json) · [Hình khoa học](../enhanced_visualizations/generation_manifest.json) · [Logs và checkpoints theo fold](../../../../runs/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261211T053157Z_9887c10d/seed_44).
