# Research Journal

## 1. Thí nghiệm

|  | Thí Nghiệm | Ngày chạy | Người làm | Nội dung | Kết quả | code/notebook | log | Trạng Thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | `native_rate_cnn1d_window_zscore_grouped5fold_v1` · `20261211T044417Z_cd8b20f6` | 11/12/2026 |  | CNN-1D bốn nhánh WESAD giữ tần số gốc. Window Z-score trên 10 kênh và scaler Train trên 14 kênh, grouped 5-fold. | Test theo 15 subject, mean ± SD mẫu. Macro-F1 0,5003 ± 0,1678, Balanced Accuracy 0,5656 ± 0,1484, Accuracy 0,6045 ± 0,1822, Stress Recall 0,6471 ± 0,3764. | [Config và source snapshot](../../../runs/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261211T044417Z_cd8b20f6/source_checksums.json) | [Logs](../../../runs/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261211T044417Z_cd8b20f6/logs/events.jsonl) | Hoàn tất và kiểm chứng 5/5 fold |

## 2. Hình

|  | Thí nghiệm | mô tả ảnh | Dán ảnh tại đây |
| --- | --- | --- | --- |
|  | `native_rate_cnn1d_window_zscore_grouped5fold_v1` · `20261211T044417Z_cd8b20f6` | Kiến trúc bốn nhánh, learning curves, chênh lệch ghép cặp và confusion OOF. | [Sơ đồ](../../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/preflight/20261211T044417Z_cd8b20f6/figures/architecture.svg) · [Hình đối chứng](../../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261211T044417Z_cd8b20f6/comparison/figures/learning_curves_comparison.svg) · [Danh mục hình](../../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261211T044417Z_cd8b20f6/enhanced_visualizations/generation_manifest.json) |

## 3. Nhật ký

|  | Ngày | người làm | Thí nghiệm | đã làm | kết quả | Minh chứng | làm tiếp |
| --- | --- | --- | --- | --- | --- | --- | --- |
|  | 11/12/2026 |  | `native_rate_cnn1d_window_zscore_grouped5fold_v1` · `20261211T044417Z_cd8b20f6` | Đã kiểm Train-only scaler, chạy 141 epoch và 5,737 mini-batch. | 2.134 OOF. Val F1/subject 0,5654 → 0,5750. Gap tại best 0,3072 → 0,3391. | [Báo cáo](../../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261211T044417Z_cd8b20f6/comparison/training_report.md) | Xem chênh lệch cùng subject và sai số Stress. |

## 4. Debug

|  | Ngày | Thí nghiệm | Lỗi | nguyên nhân | cách sửa | kiểm tra lại | Log |
| --- | --- | --- | --- | --- | --- | --- | --- |
|  | 11/12/2026 | `native_rate_cnn1d_window_zscore_grouped5fold_v1` · `20261211T044417Z_cd8b20f6` | Không ghi nhận lỗi thực thi ở cấp group. |  |  | Đã hậu kiểm 5 fold và OOF. | [Bằng chứng](../../../runs/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261211T044417Z_cd8b20f6/logs/events.jsonl) |

## 5. Tham khảo

|  | Nghiên cứu | Bài toán / đầu vào | Cách làm | Đánh giá | Kết quả tiêu biểu | Điểm cần lưu ý khi so với nhóm |
| --- | --- | --- | --- | --- | --- | --- |
|  | [Kiểm toán codebase](../CODEBASE_AUDIT.md) · [Nhánh Window Z-score đã xác minh](../../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/preflight/20261211T044417Z_cd8b20f6/common_rate_reference.json) | WESAD ba lớp và chung 2.134 cửa sổ. | Giữ split, chọn best bằng Validation và chỉ fit scaler trên Train. | Ghép cặp từng Test subject. | Common-rate Window Z-score có Val F1/subject 0,5654, Test F1/subject 0,3964. | So sánh mô tả với kiến trúc khác nhau và một seed. |

## 6. Việc cần làm

|  | vịêc cần làm | người làm | vị trí | hoàn tất khi | trạng thái |
| --- | --- | --- | --- | --- | --- |
|  | Xem độ ổn định lặp lại và sai số Stress theo subject. |  | [Chênh lệch ghép cặp](../../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261211T044417Z_cd8b20f6/comparison/paired_subject_metrics.csv) | Xác định tiêu chí bằng Validation trước lượt kiểm chứng tiếp theo. | Chờ review |
