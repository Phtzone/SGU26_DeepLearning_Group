# Kiểm tra Dataset/DataLoader Multi-rate

Đã tạo cache cửa sổ native-rate, chưa chuẩn hóa, cho 15 người và 2.134 cửa sổ. Cache giữ nguyên mẫu tín hiệu gốc và ID/nhãn từ bước kiểm tra đầu vào; dữ liệu raw và Common-rate không bị thay đổi.

Cache: `data/processed/multirate_native_windows_30s_15s` (1.377 GiB; được Git bỏ qua).

## Phạm vi kiểm tra

- Chỉ fold 1 của manifest 5 folds, 9 Train / 3 Validation / 3 Test. Chỉ tạo loader Train và Validation.
- Kiểm tra hai chế độ: control (Train z-score) và window_zscore (10 kênh dao động theo cửa sổ, rồi Train z-score toàn bộ 14 kênh).
- EDA và nhiệt độ giữ nguyên trước bước Train z-score. Không áp dụng median centering nhiệt độ ngực.
- Mỗi nhánh/kênh có mean/std riêng, fit từ các timestep của cửa sổ Train, tính cả phần chồng lấn; ddof=0, std < 1e-8 thay bằng 1.
- Batch 4, trộn người trên Train, không bỏ batch cuối. Dùng memory map và num_workers=0 để hạn chế RAM.
- Lưu/đọc lại scaler cho kết quả trùng chính xác. Validation dùng scaler Train và không làm thay đổi thống kê đã fit.
- Mỗi cửa sổ Train/Validation đi qua loader đúng một lần; nhãn, ID, shape, float32 và tính hữu hạn đều được kiểm tra.

| Chế độ | Train windows / batches | Validation windows / batches |
|---|---:|---:|
| control | 1270 / 318 | 433 / 109 |
| window_zscore | 1270 / 318 | 433 / 109 |

## Minh chứng

- `figures/01_native_batch_shapes.png`: cấu trúc một batch bốn nhánh.
- `figures/02_train_validation_channel_statistics.png`: mean/std Train và Validation sau chuẩn hóa; chênh lệch Validation không phải lỗi tự động.
- `fold_01/<mode>/train_scaler.json`: scaler, người dùng để fit và fingerprint dữ liệu.
- `fold_01/<mode>/batch_coverage.csv`: ID cửa sổ/người theo batch.
- `fold_01/<mode>/channel_statistics.csv`: thống kê từng kênh sau chuẩn hóa.
- `execution.log`, `verification.json`, `source_checksums.json`, `generation_manifest.json`: log và kiểm tra tái lập.

## Giới hạn và bước tiếp theo

Đây là kiểm tra kỹ thuật đầu vào, chưa chốt cách tiền xử lý cho so sánh mô hình. Chưa xây mô hình, chưa huấn luyện, chưa có loss/F1 mới, chưa đánh giá Test và chưa chuyển LOSO. Số mẫu native-rate lớn hơn không đồng nghĩa chạy nhanh hơn hay F1 cao hơn. Bước tiếp theo là chốt đối chứng Common-rate và thiết kế mô hình Multi-branch, rồi thử Train/Validation với cùng split và ngân sách tuning.
