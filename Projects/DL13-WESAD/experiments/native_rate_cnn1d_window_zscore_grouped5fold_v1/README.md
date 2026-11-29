# CNN-1D native-rate với Window Z-score

Phân loại Baseline, Stress và Amusement từ 14 kênh WESAD ở tần số gốc. Giao thức dùng cửa sổ 30 giây, stride 15 giây và grouped 5-fold (9/3/3, seed 42). Hai bước chuẩn hóa là Window Z-score trên 10 kênh dao động, rồi Train Z-score độc lập theo fold trên cả 14 kênh.

[Kiểm toán codebase](CODEBASE_AUDIT.md) · [Cấu hình](config.yaml).

Chạy từ thư mục dự án bằng môi trường có PyTorch và TensorBoard.

```powershell
python -B -u -X utf8 -m scripts.run_native_rate
python -B -u -X utf8 -m scripts.run_native_rate --resume --group-id <GROUP_ID>
```

Preflight lưu riêng dưới `results/native_rate_cnn1d_window_zscore_grouped5fold_v1/preflight/<GROUP_ID>/`. Các fold được chạy tuần tự. Chỉ dùng Test sau khi chọn best checkpoint từ Validation. Đường dẫn run và kết quả có GROUP_ID riêng, bao gồm cache fingerprint, source snapshot, logs, checkpoint, dữ liệu OOF, hình và kiểm chứng.

## Lượt chạy chính thức

Group `20261129T143112Z_8c9f8bcf` hoàn tất và đã hậu kiểm 5/5 fold với 126 epoch, 5.107 mini-batch và 2.134 dự đoán OOF. Test subject-mean Macro-F1 đạt 0,4972 ± 0,2098. Đối chứng CNN-1D Common-rate Window Z-score đạt 0,3964 ± 0,2293.

- [Preflight và kiểm chứng](../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/preflight/20261129T143112Z_8c9f8bcf/PREFLIGHT_REPORT.md) · [Kiến trúc và sơ đồ](../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/preflight/20261129T143112Z_8c9f8bcf/ARCHITECTURE.md)
- [Báo cáo huấn luyện và đối chứng](../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261129T143112Z_8c9f8bcf/comparison/training_report.md) · [Hậu kiểm](../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/20261129T143112Z_8c9f8bcf/verification.json) · [Research Journal](Research_journal.md)
