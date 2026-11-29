# Kiểm toán codebase phục vụ CNN-1D native-rate

## Thành phần hiện có

Checkout gốc `a4ad311` đã có trình đọc WESAD theo subject, căn cửa sổ theo đồng hồ gốc, cache float32 bất biến, DataLoader nhiều nhánh và scaler Train-only. Pipeline legacy chạy CNN-1D hoặc GRU trên tín hiệu cổ tay đã đưa về 32 Hz. Pipeline Common-rate chạy CNN-1D hoặc GRU trên các timeline thống nhất ở 64 Hz. CNN-GRU có cấu hình dự kiến. Notebook 02 sinh timeline và mask, notebook 03 dựng cửa sổ. [README dự án](../../README.md) · [Native input audit](../../results/multirate_input_check/20261129_native_v1/report.md) · [Kiểm chứng loader trước đây](../../results/multirate_loader_check/20261129_fold01_v2/report.md).

| Nguồn | Thành phần tái sử dụng |
| --- | --- |
| Dữ liệu | Reader native, biên ceil của khoảng nửa kín, cache memmap và scaler tách theo kênh |
| Giao thức | Split 42 cố định, 9/3/3, một seed huấn luyện 42 và mỗi subject Test đúng một lần |
| Huấn luyện | Runner theo fold, Adam, class weights Train, early stopping, best/last, resume và ghi log |
| Đánh giá | Weighted CE ở eval, class labels 0/1/2 cố định, confusion matrix, OOF và TensorBoard |
| Trực quan hóa | Hình khoa học sinh từ lịch sử đã lưu. Bổ sung Stress Recall và mốc early stop cho nhóm native-rate |

## Đối chứng Common-rate thực tế

Experiment ID hiệu lực `common_rate64_cnn1d_grouped5fold_v1`, variant `window_zscore` trong training group `20261124_full_seed42`. Test được chạy sau chọn best bằng evaluator riêng `20261125_cnn_gru_seed42`. Nhánh CNN được ghép trực tiếp. GRU chỉ xuất hiện trong hồ sơ tham chiếu. [Config đã lưu](../../results/preprocessing_window_zscore_cnn_full/20261124_full_seed42/config.json) · [Training summary](../../results/preprocessing_window_zscore_cnn_full/20261124_full_seed42/summary.json) · [Frozen Test inputs](../../results/window_zscore_test/20261125_cnn_gru_seed42/frozen_inputs.json).

Window Z-score tính mean và std quần thể bằng float64 theo từng cửa sổ ở 10 kênh `chest_ACC_X/Y/Z`, `chest_ECG`, `chest_EMG`, `chest_Resp`, `wrist_ACC_X/Y/Z` và `wrist_BVP`. Std < 1e−8 được thay bằng 1 trong mẫu số. Phép biến đổi trả về dtype gốc. `chest_EDA`, `chest_Temp`, `wrist_EDA`, `wrist_TEMP` giữ thang gốc qua bước này. Sau đó scaler fit mean và std quần thể cho cả 14 kênh trên toàn bộ timestep của các cửa sổ Train, tính cả overlap và dùng cùng quy tắc std nhỏ. Validation và Test dùng scaler Train tương ứng. [Mã Window Z-score](../../src/data/window_preprocessing.py) · [Scaler Common-rate](../../src/data/normalization.py) · [Scaler native-rate](../../src/data/multirate_dataset.py).

CNN đối chứng có 47.075 tham số. Batch 32, Adam lr 0,001, weight decay 0,0001, dropout 0,3, weighted cross-entropy theo tần suất nhãn Train, gradient clip 1,0, tối đa 100 epoch, patience 15 và min_delta 0,001. Best tối đa Macro-F1 trung bình theo subject Validation, phá hòa bằng Validation loss thấp hơn. Giá trị đối chứng Test 0,3964 là trung bình Macro-F1 của 15 subject. Giá trị Validation 0,5654 là trung bình điểm best của năm fold. Hàm transform khớp SHA với hồ sơ training. SHA của script probe hiện hành khác file được ghi lúc training. Preflight đối chiếu log chọn best, hash checkpoint và scaler tái fit để xác định chính sách thực thi. [Mã selection](../../src/training/callbacks.py) · [Kết quả Test](../../results/window_zscore_test/20261125_cnn_gru_seed42/summary.json).

Hai mốc phụ trong brief cũng khớp hiện vật lưu. CNN median centering có Validation 0,4181 và Test 0,3918. GRU Window Z-score có Validation 0,5027 và Test 0,3567. Đối chứng ghép cặp của báo cáo native dùng nhánh CNN Window Z-score. [CNN median centering](../../results/common_rate64_cnn1d_chest_temp_median_centering_grouped5fold_v1/20261126T062337Z_7760c683/comparison/training_verification.json) · [Validation GRU](../../results/preprocessing_window_zscore_gru_full/20261124_full_seed42/summary.json).

## Thay đổi native-rate và giới hạn

- Bốn tensor giữ 700, 32, 64 và 4 Hz. Cùng 2.134 khoảng thời gian và nhãn của đối chứng. Hai cửa sổ bị loại theo quality mask đã đóng băng. Mỗi mẫu được lấy theo timestamp thuộc khoảng nửa kín, với sai số mốc mẫu đầu nhỏ hơn một chu kỳ lấy mẫu của nhánh.
- Cấu hình định danh nguồn native-rate và yêu cầu preflight khớp config, split, cache và mã huấn luyện. Trainer nhận batch bốn nhánh và tái sử dụng loss, log, checkpoint, TensorBoard và OOF.
- Kiến trúc tách branch theo đồng hồ, ghép đặc trưng sau pooling, giữ head 128 → 64 → 3. Stride của conv đầu nhánh ngực giảm chi phí feature map. Preflight đo batch 32 trên CPU và ghi RAM sẵn có, working set, kích thước tensor cùng chi phí forward/backward.
- Chênh lệch hiệu năng phản ánh đồng thời biểu diễn đầu vào và kiến trúc. Mask đóng băng giữ khả năng ghép cặp, đồng thời thừa kế giới hạn phát hiện lỗi của mask ban đầu. Đánh giá có 15 subject, một seed và Test đối chứng đã được xem khi xây giả thuyết.

[Cấu hình thí nghiệm](config.yaml) · [Mô hình](../../src/models/native_cnn.py) · [Runner](../../scripts/run_native_rate.py) · [Preflight](../../scripts/preflight_native_rate.py).
