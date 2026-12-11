# Preflight CNN-GRU native-rate

**Đạt** cho group `20261211T095148Z_bc7e1dbe`.

SHA256 raw và cache đã kiểm. 15 subject, 2.134 cửa sổ, 2 cửa sổ loại theo quality mask đóng băng. Các khoảng nửa kín, nhãn, thứ tự kênh và số mẫu khớp input audit. Cùng subject split 9/3/3, mỗi subject Test đúng một lần.

Cả 5 bộ scaler fit trên Train, khớp phép tính độc lập bằng moments của các subject Train. EDA và nhiệt độ giữ nguyên qua biến đổi cục bộ. Tất cả giá trị đầu vào sau transform đều hữu hạn.

Kiểm cửa sổ phát hiện 27 trường hợp std bằng 0 và 0 trường hợp 0 < std < 1e−8. Max trị tuyệt đối Z sau scaler: 39.6533 ở chest_EMG, S17_251663_253583, Fold 1 validation. Bảng theo fold và theo subject ghi min/max, std và số mẫu vượt ngưỡng. Các mẫu hợp lệ được giữ theo mask.

Forward/backward trên batch Train thật 32, đủ nhánh có gradient hữu hạn. Đã kiểm Adam update, reload checkpoint, Eval giữ nguyên parameters và BatchNorm buffers, cùng TensorBoard EventAccumulator. Smoke chỉ gọi mô hình trên Train và Validation.

CUDA (NVIDIA GeForce RTX 4050 Laptop GPU). Torch 2.6.0+cu124. 0.154 s đọc batch, 0.121 s forward/loss, 0.276 s backward. Batch đầu vào 21.12 MiB. Đĩa trống 6.9 GiB.

[Đối chứng đã khóa](common_rate_reference.json) · [Bằng chứng batch](batch_verification.json) · [Chuẩn hóa](normalization/audit.json) · [Kiến trúc](ARCHITECTURE.md).
