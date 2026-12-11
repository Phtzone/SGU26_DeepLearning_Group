# Chẩn đoán đuôi Z-score native-rate

Có 27 cặp cửa sổ/kênh với std bằng 0: wrist_ACC_Y 20, wrist_ACC_X 7. Quy tắc std < 1e−8 dùng mẫu số 1. Cửa sổ hằng của kênh được chọn trở thành 0 ở bước Window Z-score.

Ngưỡng trị tuyệt đối Z > 10 xuất hiện trong 5383 lượt fold/tập/cửa sổ/kênh. Gộp lần lặp theo fold có 1077 cặp cửa sổ/kênh riêng. Các lượt timestep trong cửa sổ chồng lấp cũng có thể lặp. [Bảng thống kê](normalization/audit.json).

Cực trị Train/Validation lớn nhất ở `S17_251663_253583`, chest_EMG Fold 1 validation. Biên mẫu gốc -0.450256, mean -0.00442248, std 0.0112433, khoảng P01 đến P99 từ -0.0266895 đến 0.0168915. Đỉnh xuất hiện 16.2371 s sau mẫu đầu. Z cục bộ -39.6533, sau scaler Train -39.6533. Std Train 1. Cửa sổ có 11 mẫu vượt 10.

Đỉnh đã có trong tín hiệu cache native khóa bằng SHA256. Window Z-score làm nổi bật đỉnh so với phần lớn mẫu. Scaler Train gần đơn vị trên kênh này. Dạng sóng và quality mask hiện có chưa phân biệt được nguồn sinh lý với nhiễu đầu đo. Cửa sổ được giữ theo mask đã khóa.

[PNG](figures/extreme_native_trace.png) · [SVG](figures/extreme_native_trace.svg) · [Số liệu](normalization_extreme_evidence.json).
