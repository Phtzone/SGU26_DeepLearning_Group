# Research Journal

## 1. Thí nghiệm

|  | Thí Nghiệm | Ngày chạy | Người làm | Nội dung | Kết quả | code/notebook | log | Trạng Thái |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | `native_rate_cnn1d_window_zscore_grouped5fold_v1` · `20261129T143112Z_8c9f8bcf` | 29/11/2026 |  | CNN-1D bốn nhánh WESAD giữ tần số gốc. Window Z-score trên 10 kênh và scaler Train trên 14 kênh, grouped 5-fold. | Test theo 15 subject, mean ± SD mẫu. Macro-F1 0,4972 ± 0,2098, Balanced Accuracy 0,5610 ± 0,2010, Accuracy 0,6036 ± 0,2107, Stress Recall 0,6916 ± 0,3518. | [Config và source snapshot](../../runs/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261129T143112Z_8c9f8bcf/source_checksums.json) | [Logs](../../runs/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261129T143112Z_8c9f8bcf/logs/events.jsonl) | Hoàn tất và kiểm chứng 5/5 fold |

## 2. Hình

|  | Thí nghiệm | mô tả ảnh | Dán ảnh tại đây |
| --- | --- | --- | --- |
|  | `native_rate_cnn1d_window_zscore_grouped5fold_v1` · `20261129T143112Z_8c9f8bcf` | Kiến trúc bốn nhánh, learning curves, chênh lệch ghép cặp và confusion OOF. | [Sơ đồ](../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/preflight/20261129T143112Z_8c9f8bcf/figures/architecture.svg) · [Hình đối chứng](../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261129T143112Z_8c9f8bcf/comparison/figures/learning_curves_comparison.svg) · [Danh mục hình](../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261129T143112Z_8c9f8bcf/enhanced_visualizations/generation_manifest.json) |

## 3. Nhật ký

|  | Ngày | người làm | Thí nghiệm | đã làm | kết quả | Minh chứng | làm tiếp |
| --- | --- | --- | --- | --- | --- | --- | --- |
|  | 29/11/2026 |  | `native_rate_cnn1d_window_zscore_grouped5fold_v1` · `20261129T143112Z_8c9f8bcf` | Đã kiểm Train-only scaler, chạy 126 epoch và 5,107 mini-batch. | 2.134 OOF. Val F1/subject 0,5654 → 0,5773. Gap tại best 0,3072 → 0,3566. | [Báo cáo](../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261129T143112Z_8c9f8bcf/comparison/training_report.md) | Xem chênh lệch cùng subject và sai số Stress. |

## 4. Debug

|  | Ngày | Thí nghiệm | Lỗi | nguyên nhân | cách sửa | kiểm tra lại | Log |
| --- | --- | --- | --- | --- | --- | --- | --- |
|  | 29/11/2026 | `native_rate_cnn1d_window_zscore_grouped5fold_v1` · `20261129T143112Z_8c9f8bcf` | Fold 1 vướng xuất metrics theo subject sau epoch 23. | Nhãn trong metadata native được lưu dạng chuỗi. | Ép true_label về số nguyên tại export, rồi resume cùng group. Trước đó, wrapper tạo cache được chạy lại sau khi sửa cách đóng FileHandler. | Checkpoint last, tensor best và 431 prediction byte-identical. Không chạy thêm epoch Fold 1. | [Bằng chứng](../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/preflight/20261129T143112Z_8c9f8bcf/test_export_recovery.json) |

## 5. Tham khảo

|  | Nghiên cứu | Bài toán / đầu vào | Cách làm | Đánh giá | Kết quả tiêu biểu | Điểm cần lưu ý khi so với nhóm |
| --- | --- | --- | --- | --- | --- | --- |
|  | [Kiểm toán codebase](CODEBASE_AUDIT.md) · [Nhánh Window Z-score đã xác minh](../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/preflight/20261129T143112Z_8c9f8bcf/common_rate_reference.json) | WESAD ba lớp và chung 2.134 cửa sổ. | Giữ split, chọn best bằng Validation và chỉ fit scaler trên Train. | Ghép cặp từng Test subject. | Common-rate Window Z-score có Val F1/subject 0,5654, Test F1/subject 0,3964. | So sánh mô tả với kiến trúc khác nhau và một seed. |

## 6. Việc cần làm

|  | vịêc cần làm | người làm | vị trí | hoàn tất khi | trạng thái |
| --- | --- | --- | --- | --- | --- |
|  | Xem độ ổn định lặp lại và sai số Stress theo subject. |  | [Chênh lệch ghép cặp](../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261129T143112Z_8c9f8bcf/comparison/paired_subject_metrics.csv) | Xác định tiêu chí bằng Validation trước lượt kiểm chứng tiếp theo. | Chờ review |
