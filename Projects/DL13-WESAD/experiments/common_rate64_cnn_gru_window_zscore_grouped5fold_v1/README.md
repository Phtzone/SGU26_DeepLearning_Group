# E3 CNN-GRU common-rate 64 Hz

Lượt `20261130T133456Z_2f89e94f` hoàn tất ngày 01/12/2026, seed 42. Test Macro-F1 trung bình trên 15 người đạt 0,4224 ± 0,1995. Đã phát lại đủ 2.134 dự đoán từ năm checkpoint. [Bảng so sánh](../../results/common_rate64_cnn_gru_window_zscore_grouped5fold_v1/20261130T133456Z_2f89e94f/comparison.md) · [Nhật ký](../../results/common_rate64_cnn_gru_window_zscore_grouped5fold_v1/20261130T133456Z_2f89e94f/Research_journal.md).

Mỗi cửa sổ 30 giây gồm 14 kênh, 1.920 mẫu/kênh. Hai khối Conv1D–BatchNorm–ReLU–MaxPool có 32 và 64 bộ lọc, kernel 7 và 5. GRU một chiều nhận 480 bước × 64 đặc trưng. Hidden state cuối đi qua Linear 64, ReLU, dropout 0,3 và Linear 3.

Chạy trong `Projects/DL13-WESAD` với PyTorch CPU và TensorBoard. Đặt 33 tệp của cache đối chứng tại `data/processed/common_rate_64hz`. Có thể tạo cache từ WESAD bằng notebook 02. Dry-run đối chiếu fingerprint, nhãn, split và ID cửa sổ với run tham chiếu.

```powershell
python -m pip install -r requirements.txt -r requirements-tracking.txt
$experiment = "experiments/common_rate64_cnn_gru_window_zscore_grouped5fold_v1/config.yaml"
python -m scripts.run_grouped_cv --experiment $experiment --dry-run
python -m scripts.run_grouped_cv --experiment $experiment
```

Ghi lại GROUP_ID mà runner in ra. Để tiếp tục cùng lượt, thêm `--resume --group-id <GROUP_ID>` vào lệnh huấn luyện. Trước epoch đầu, runner thực hiện một bước thử trên Train của fold 1 và nạp lại checkpoint để đối chiếu logits trên Validation. Mỗi fold chính thức khởi tạo lại từ seed 42.

Window Z-score áp dụng cho 10 kênh dao động. EDA và nhiệt độ của ngực/cổ tay giữ mức tuyệt đối trước bước scaler 14 kênh fit từ Train. Mean/std của mỗi fold được đối chiếu với cả hai scaler CNN/GRU đã lưu. Chọn best bằng Validation Macro-F1 trung bình theo người.

Sau khi đủ 5 fold, xem `results/common_rate64_cnn_gru_window_zscore_grouped5fold_v1/<GROUP_ID>/comparison.md`, `paired_subject_metrics.csv`, `replay_verification.json` và `Research_journal.md`. Báo cáo ghép đủ 2.134 cửa sổ Test với hai đối chứng Window Z-score và phát lại dự đoán của 5 checkpoint best. Mỗi người có trọng số bằng nhau trong Macro-F1 chính. [Hai đối chứng](../../results/window_zscore_test/20261125_cnn_gru_seed42/report.md).
