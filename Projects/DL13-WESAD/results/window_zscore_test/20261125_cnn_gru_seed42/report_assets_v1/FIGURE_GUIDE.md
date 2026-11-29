# Bộ hình window z-score cho báo cáo và slide

Bộ hình mô tả nhánh thử nghiệm Common-rate 64 Hz + window z-score; không xác nhận đây là quy trình đã chốt của cả nhóm. Chỉ có CNN và GRU, không chứa E3. Hình xuất từ dữ liệu/log/dự đoán đã có, không huấn luyện hoặc đánh giá mô hình thêm.

## Chọn hình để dùng

- Tiền xử lý: pipeline, số cửa sổ, cùng cửa sổ trước/sau chuẩn hóa và mean theo người.
- Huấn luyện: mỗi mô hình có loss, F1 gộp cửa sổ và tiêu chí chọn checkpoint theo người; đều hiển thị đủ 5 folds.
- Test: bảng so sánh chính, điểm/chênh lệch theo người, confusion matrix và metric từng lớp.
- PNG để dán Excel/slide; SVG để phóng to hoặc chỉnh hình trong công cụ hỗ trợ vector. Mỗi hình có cùng tên ở cả hai định dạng.

## Cách đọc và giới hạn

Hai nhánh chuẩn hóa là phương án thay thế. Control dùng scaler từ Train; window z-score chuẩn hóa từng cửa sổ trên 10 kênh rồi dùng scaler Train sau biến đổi. Hai kênh EDA và hai kênh nhiệt độ giữ nguyên trước scaler Train.
Minh chứng tiền xử lý chỉ đọc Train/Validation fold 1; không đại diện thống kê cho toàn bộ các fold. Hình dạng sóng chọn cố định cửa sổ đầu của người đầu trong manifest, không chọn theo điểm mô hình.
Mỗi model Test vẫn gồm 15 người/2.134 cửa sổ. Metric chính là trung bình Macro-F1 từng người. Confusion matrix và per-class metrics dùng OOF gộp cửa sổ nên phải ghi rõ cách tổng hợp.
Test lịch sử đã được xem trước khi khám phá chuẩn hóa mới. Kết quả mang tính thăm dò trên cùng cohort và một seed; không khẳng định cải thiện độc lập hay ổn định.

## Danh mục hình và chú thích

### preprocessing/01_pipeline

[PNG](preprocessing/01_pipeline.png) · [SVG](preprocessing/01_pipeline.svg)

Quy trình Common-rate và hai nhánh khảo sát chuẩn hóa. Hai nhánh là lựa chọn thay thế; không chạy nối tiếp control rồi window z-score.

Nguồn: `Frozen config.json and split manifest`.

### preprocessing/02_window_counts

[PNG](preprocessing/02_window_counts.png) · [SVG](preprocessing/02_window_counts.svg)

Số cửa sổ theo người và lớp sau lọc nhãn/chất lượng. Đây là thống kê dữ liệu, chưa phải điểm mô hình.

Nguồn: `Window index and notebook quality policy`.

### preprocessing/03_waveforms_train

[PNG](preprocessing/03_waveforms_train.png) · [SVG](preprocessing/03_waveforms_train.svg)

Cùng một cửa sổ của S7 (train, fold 1) trước chuẩn hóa và sau hai cách xử lý. ECG/BVP có window z-score; EDA/nhiệt độ giữ nguyên trước scaler Train. Đơn vị gốc ở cột đầu, giá trị chuẩn hóa ở hai cột sau.

Nguồn: `{'subject_id': 'S7', 'window_id': 'S7_6441_8361', 'start_index': 6441, 'end_index': 8361, 'start_time': '100.640625', 'end_time': '130.640625', 'original_label': '1', 'label': 0, 'quality_status': 'valid'}`.

### preprocessing/03_waveforms_validation

[PNG](preprocessing/03_waveforms_validation.png) · [SVG](preprocessing/03_waveforms_validation.svg)

Cùng một cửa sổ của S8 (validation, fold 1) trước chuẩn hóa và sau hai cách xử lý. ECG/BVP có window z-score; EDA/nhiệt độ giữ nguyên trước scaler Train. Đơn vị gốc ở cột đầu, giá trị chuẩn hóa ở hai cột sau.

Nguồn: `{'subject_id': 'S8', 'window_id': 'S8_10147_12067', 'start_index': 10147, 'end_index': 12067, 'start_time': '158.546875', 'end_time': '188.546875', 'original_label': '1', 'label': 0, 'quality_status': 'valid'}`.

### preprocessing/04_subject_offsets

[PNG](preprocessing/04_subject_offsets.png) · [SVG](preprocessing/04_subject_offsets.svg)

Mean sau chuẩn hóa của từng kênh/người ở fold 1. Dùng cùng thang màu, không cắt giá trị cực trị. Đây là mô tả phân phối, không chứng minh điểm phân loại tăng.

Nguồn: `tables/preprocessing_statistics.csv`.

### preprocessing/05_window_scales

[PNG](preprocessing/05_window_scales.png) · [SVG](preprocessing/05_window_scales.svg)

Phân bố độ lệch chuẩn trong cửa sổ sau chuẩn hóa. Mỗi điểm thống kê đại diện một người; đường 1 là mức tham chiếu, không phải mục tiêu bắt buộc cho bốn kênh được giữ mức nền.

Nguồn: `tables/preprocessing_statistics.csv`.

### preprocessing/06_quality_mask

[PNG](preprocessing/06_quality_mask.png) · [SVG](preprocessing/06_quality_mask.svg)

Vùng S3 đã bị đánh dấu không hợp lệ, gồm khoảng đệm. 265 điểm thời gian không tương đương 265 cửa sổ; pipeline loại hai cửa sổ giao vùng này. Quy tắc mask đã có trước khảo sát z-score.

Nguồn: `Notebook 02 arrays and frozen window index`.

### training/CNN_loss

[PNG](training/CNN_loss.png) · [SVG](training/CNN_loss.svg)

CNN: Weighted cross-entropy ở đủ 5 folds, đối chiếu control và window z-score. Nét đứt là Train khi có; điểm tròn ở hình selection là checkpoint được chọn bằng Validation, không phải điểm Test.

Nguồn: `results\preprocessing_window_zscore_cnn_full\20261124_full_seed42/fold_XX/{mode}/epochs.csv`.

### training/CNN_f1

[PNG](training/CNN_f1.png) · [SVG](training/CNN_f1.svg)

CNN: Macro-F1 (pooled windows) ở đủ 5 folds, đối chiếu control và window z-score. Nét đứt là Train khi có; điểm tròn ở hình selection là checkpoint được chọn bằng Validation, không phải điểm Test.

Nguồn: `results\preprocessing_window_zscore_cnn_full\20261124_full_seed42/fold_XX/{mode}/epochs.csv`.

### training/CNN_selection

[PNG](training/CNN_selection.png) · [SVG](training/CNN_selection.svg)

CNN: Validation Macro-F1 (mean/person) ở đủ 5 folds, đối chiếu control và window z-score. Nét đứt là Train khi có; điểm tròn ở hình selection là checkpoint được chọn bằng Validation, không phải điểm Test.

Nguồn: `results\preprocessing_window_zscore_cnn_full\20261124_full_seed42/fold_XX/{mode}/epochs.csv`.

### training/GRU_loss

[PNG](training/GRU_loss.png) · [SVG](training/GRU_loss.svg)

GRU: Weighted cross-entropy ở đủ 5 folds, đối chiếu control và window z-score. Nét đứt là Train khi có; điểm tròn ở hình selection là checkpoint được chọn bằng Validation, không phải điểm Test.

Nguồn: `results\preprocessing_window_zscore_gru_full\20261124_full_seed42/fold_XX/{mode}/epochs.csv`.

### training/GRU_f1

[PNG](training/GRU_f1.png) · [SVG](training/GRU_f1.svg)

GRU: Macro-F1 (pooled windows) ở đủ 5 folds, đối chiếu control và window z-score. Nét đứt là Train khi có; điểm tròn ở hình selection là checkpoint được chọn bằng Validation, không phải điểm Test.

Nguồn: `results\preprocessing_window_zscore_gru_full\20261124_full_seed42/fold_XX/{mode}/epochs.csv`.

### training/GRU_selection

[PNG](training/GRU_selection.png) · [SVG](training/GRU_selection.svg)

GRU: Validation Macro-F1 (mean/person) ở đủ 5 folds, đối chiếu control và window z-score. Nét đứt là Train khi có; điểm tròn ở hình selection là checkpoint được chọn bằng Validation, không phải điểm Test.

Nguồn: `results\preprocessing_window_zscore_gru_full\20261124_full_seed42/fold_XX/{mode}/epochs.csv`.

### test/01_primary_comparison

[PNG](test/01_primary_comparison.png) · [SVG](test/01_primary_comparison.svg)

Macro-F1 Test trung bình theo người. Phân biệt baseline lịch sử với control chạy lại; chênh lệch do khảo sát chuẩn hóa dùng control cùng đợt làm đối chứng. Một seed chưa chứng minh độ ổn định.

Nguồn: `summary.json and per-model subject_metrics.csv`.

### test/02_subject_scores

[PNG](test/02_subject_scores.png) · [SVG](test/02_subject_scores.svg)

Kết quả ghép cặp theo người giữa hai cách xử lý. Điểm trung bình có thể tăng dù một số người giảm; đây là mô tả trên Test đã đánh giá.

Nguồn: `CNN|GRU/control|window_zscore/subject_metrics.csv`.

### test/02_subject_differences

[PNG](test/02_subject_differences.png) · [SVG](test/02_subject_differences.svg)

Kết quả ghép cặp theo người giữa hai cách xử lý. Điểm trung bình có thể tăng dù một số người giảm; đây là mô tả trên Test đã đánh giá.

Nguồn: `CNN|GRU/control|window_zscore/subject_metrics.csv`.

### test/CNN_confusion

[PNG](test/CNN_confusion.png) · [SVG](test/CNN_confusion.svg)

CNN: nhầm lẫn Test gộp 2.134 cửa sổ; số và tỷ lệ theo hàng. Hình này không phải cách tính metric chính trung bình theo người.

Nguồn: `OOF predictions.csv`.

### test/CNN_classes

[PNG](test/CNN_classes.png) · [SVG](test/CNN_classes.svg)

CNN: Recall và F1 từng lớp tính trên dự đoán OOF gộp. Không đồng nhất với Macro-F1 trung bình theo người.

Nguồn: `OOF predictions.csv`.

### test/GRU_confusion

[PNG](test/GRU_confusion.png) · [SVG](test/GRU_confusion.svg)

GRU: nhầm lẫn Test gộp 2.134 cửa sổ; số và tỷ lệ theo hàng. Hình này không phải cách tính metric chính trung bình theo người.

Nguồn: `OOF predictions.csv`.

### test/GRU_classes

[PNG](test/GRU_classes.png) · [SVG](test/GRU_classes.svg)

GRU: Recall và F1 từng lớp tính trên dự đoán OOF gộp. Không đồng nhất với Macro-F1 trung bình theo người.

Nguồn: `OOF predictions.csv`.

## Tái lập

Từ thư mục Projects/DL13-WESAD:

```powershell
python -B -m scripts.report_window_zscore_figures --output results/window_zscore_test/20261125_cnn_gru_seed42/report_assets_v2
```

Dùng thư mục output mới; script từ chối ghi đè. Xem verification.json, generation_manifest.json và tables/ để đối chiếu số liệu.
