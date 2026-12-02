# So sánh E1/E2 với E3 qua sáu seed

Cập nhật ngày 2026-12-01, chỉ sử dụng các dự đoán OOF đã lưu. Không thực hiện huấn luyện cho phân tích này. Tất cả chênh lệch chỉ mang tính mô tả; không báo cáo p-value hay khẳng định ý nghĩa thống kê.

## Kiểm tra khả năng so sánh

- Tất cả các lần chạy đều vượt qua báo cáo xác minh đã lưu. Fingerprint dữ liệu và checksum của phép chia tập khớp giữa CNN, GRU và E3.
- Toàn bộ 2.134 cửa sổ OOF ở mỗi seed được đối chiếu giữa các mô hình và các seed E3 theo window ID, đối tượng, fold, nhãn và khoảng thời gian.
- Các seed E3: 42-47; CNN và GRU mỗi mô hình chỉ có seed 42. E3 áp dụng z-score cho từng cửa sổ trên 10 kênh dao động; các mô hình cơ sở CNN/GRU không áp dụng bước này. Vì vậy, phép so sánh này không cô lập riêng ảnh hưởng của kiến trúc.
- Mỗi seed E3 được ghép cặp với cùng một bộ dự đoán cố định của CNN/GRU. Các lần lặp seed không phải là các nhóm kiểm thử độc lập; không được xem 90 quan sát đối tượng-seed là 90 người độc lập.

## Macro-F1 ghép cặp theo từng đối tượng, theo seed E3

Mỗi ô là chênh lệch ghép cặp trung bình (E3 trừ mô hình cơ sở) +/- độ lệch chuẩn mẫu của chênh lệch trên 15 đối tượng. Số thắng/hòa/thua đếm số đối tượng có chênh lệch dương/bằng 0/âm.

| Seed E3 | So với CNN: chênh lệch +/- SD (T/H/Th) | So với GRU: chênh lệch +/- SD (T/H/Th) |
|---:|---:|---:|
| 42 | +0.1216 +/- 0.1708 (11/1/3) | +0.1314 +/- 0.2606 (9/1/5) |
| 43 | +0.1251 +/- 0.1726 (10/1/4) | +0.1349 +/- 0.2752 (10/1/4) |
| 44 | +0.0778 +/- 0.1346 (11/1/3) | +0.0876 +/- 0.1735 (11/0/4) |
| 45 | +0.1307 +/- 0.1785 (11/2/2) | +0.1405 +/- 0.2644 (9/1/5) |
| 46 | +0.1216 +/- 0.1457 (10/2/3) | +0.1314 +/- 0.2152 (10/1/4) |
| 47 | +0.1319 +/- 0.1667 (12/1/2) | +0.1417 +/- 0.2460 (11/0/4) |

## Chênh lệch các chỉ số và recall từng lớp, trung bình trên sáu seed E3

Với mỗi đối tượng, recall của E3 được lấy trung bình trên sáu seed trước, sau đó tính chênh lệch so với kết quả CNN hoặc GRU một seed của chính đối tượng đó. Bảng tóm tắt chênh lệch của 15 đối tượng này.

| Mô hình cơ sở | Chỉ số | Chênh lệch ghép cặp trung bình +/- SD giữa các đối tượng | Thắng / hòa / thua |
|---|---|---:|---:|
| CNN | macro_f1 | +0.1181 +/- 0.1357 | 14 / 0 / 1 |
| CNN | balanced_accuracy | +0.1020 +/- 0.1423 | 11 / 2 / 2 |
| CNN | accuracy | +0.1247 +/- 0.1203 | 12 / 2 / 1 |
| CNN | recall_baseline | +0.1684 +/- 0.2937 | 10 / 2 / 3 |
| CNN | recall_stress | +0.0888 +/- 0.3984 | 6 / 2 / 7 |
| CNN | recall_amusement | +0.0488 +/- 0.4013 | 6 / 4 / 5 |
| GRU | macro_f1 | +0.1279 +/- 0.2248 | 10 / 0 / 5 |
| GRU | balanced_accuracy | +0.1268 +/- 0.2126 | 10 / 1 / 4 |
| GRU | accuracy | +0.1541 +/- 0.1960 | 10 / 1 / 4 |
| GRU | recall_baseline | +0.2036 +/- 0.2708 | 10 / 2 / 3 |
| GRU | recall_stress | +0.1195 +/- 0.3589 | 7 / 2 / 6 |
| GRU | recall_amusement | +0.0575 +/- 0.3505 | 6 / 3 / 6 |

## Kết luận và giới hạn

- Macro-F1 trung bình theo đối tượng của E3 trên các seed 42-47 là 0.4143 +/- 0.0202 khi tính trên các giá trị trung bình theo seed (khoảng dao động 0.3740-0.4281). Kết quả này mô tả độ nhạy theo seed của E3 trên nhóm dữ liệu hiện tại, không phản ánh độ bất định trên các đối tượng mới.
- So sánh ghép cặp cho thấy E3 khác các dự đoán CNN/GRU đã lưu như thế nào trên cùng các đối tượng; việc diễn giải bị giới hạn bởi mỗi mô hình cơ sở chỉ có một seed và E3 có thêm bước chuẩn hóa z-score theo cửa sổ.
- Không điều chỉnh mô hình dựa trên các kết quả Test này. So sánh kiến trúc có thể quy kết nguyên nhân cần một quy trình được xác định trước riêng, với tiền xử lý đồng nhất và nhiều seed cho mọi kiến trúc; cần các đối tượng độc lập để xác nhận bên ngoài.

## Các tệp dữ liệu

- Chênh lệch ghép cặp theo seed và theo đối tượng: `paired_subject_seed_deltas.csv`.
- Tổng hợp ghép cặp theo seed: `paired_delta_by_seed.csv`.
- Giá trị trung bình E3 theo đối tượng qua các seed và chênh lệch: `paired_subject_mean_over_seeds.csv`.
- Chênh lệch ghép cặp tổng hợp: `mean_seed_paired_summary.csv`.
- Báo cáo kiểm tra khả năng so sánh ở định dạng máy đọc được: `comparison_summary.json`.
