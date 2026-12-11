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

## Kết quả training seed 43 và 44

Hai cấu hình [seed 43](config_seed_43.yaml) và [seed 44](config_seed_44.yaml) chỉ thay đổi training seed so với cấu hình seed 42. Mỗi group đã chạy đủ năm fold trên cùng split seed 42.

- Seed 43 — Group `20261211T044417Z_cd8b20f6`: 5/5 fold hoàn tất, subject-mean Macro-F1 `0.5003`; CPU, Python 3.14.6, PyTorch 2.14.0.
- Seed 44 — Group `20261211T053157Z_9887c10d`: 5/5 fold hoàn tất, subject-mean Macro-F1 `0.5190`; CPU, Python 3.14.6, PyTorch 2.14.0.
- Tổng hợp ba seed: Macro-F1 `0.5055 ± 0.0118`; [báo cáo ba seed](../../results/native_rate_cnn1d_window_zscore_grouped5fold_v1/seeds_42_43_44/report.md).

Đối chiếu ở cấp artifact đã khớp cấu hình khoa học, split, ID cửa sổ, subject, nhãn và dự đoán OOF. Tuy nhiên, seed 42, 43 và 44 chưa chạy trên cùng hardware/runtime: seed 42 là CPU trên máy và phiên bản runtime khác. Vì vậy kết quả mô tả độ nhạy seed nhưng chưa phải batch multi-seed hoàn toàn matched-hardware.

Lệnh tái chạy seed bổ sung:

~~~powershell
python -B -u -X utf8 -m scripts.run_native_rate --experiment experiments/native_rate_cnn1d_window_zscore_grouped5fold_v1/config_seed_43.yaml
python -B -u -X utf8 -m scripts.run_native_rate --experiment experiments/native_rate_cnn1d_window_zscore_grouped5fold_v1/config_seed_44.yaml
~~~

Sau mỗi group, ghi seed, GROUP_ID, số fold hoàn tất, kết quả và đường dẫn log, checkpoint, verification vào nhật ký. Sau đó lưu một bản chụp thư mục dự án theo [hướng dẫn lưu lịch sử](../../docs/review_20261211/README.md#lưu-thư-mục-dự-án-sau-mỗi-lượt-chạy). Báo cáo của runner dùng đối chứng Common-rate đã khóa trong cấu hình baseline.
