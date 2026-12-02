# So sánh CNN, GRU và CNN-GRU với tiền xử lý đã khớp

So sánh mô tả chỉ dựa trên các dự đoán OOF đã lưu. Tập lệnh so sánh không thực hiện huấn luyện; không báo cáo p-value hay khẳng định ý nghĩa thống kê.

## Kiểm tra khả năng so sánh

- Tất cả nhóm nguồn đều vượt qua báo cáo xác minh đã lưu và có cùng dataset fingerprint `9f2f09b7aee2ec94134a4734d7b9a1382e03936a49ecb9e8c5952e3b92760772` cùng split checksum `239949dfebabd802091d14a4494d2216aee9809b0e2993dacdbdfbcdc7133f2c`.
- Tất cả mô hình đều sử dụng cùng cửa sổ 14 kênh Common-rate, phép chia 5-fold theo từng đối tượng và z-score theo từng cửa sổ trên mười kênh dao động, sau đó fit scaler chỉ trên các cửa sổ Train.
- Mỗi mô hình có dự đoán cho các seed 42-47 trên cùng 2.134 cửa sổ OOF ở mỗi seed; window ID, đối tượng, fold, nhãn và khoảng thời gian đã được kiểm tra khớp giữa các mô hình.
- Ba phép so sánh theo từng đối tượng khớp seed đều sử dụng lại cùng 15 người. Các lần lặp seed không phải là các nhóm Test độc lập, và kết quả Test đã được xem xét trước đó.

Nhóm nguồn: cnn1d seed [42, 43, 44, 45, 46, 47]: `20261201T125826Z_45215396`; gru seed [42, 43, 44, 45, 46, 47]: `20261201T125824Z_bc4f6900`; cnn_gru seed [42]: `20261130T175245Z_f7d2d48c`; cnn_gru seed [43, 44, 45, 46, 47]: `20261201T045021Z_seed43_47`

## Chênh lệch Macro-F1 theo từng đối tượng và seed đã khớp

Mỗi ô là mô hình được so sánh trừ mô hình cơ sở, được lấy trung bình trên 15 đối tượng, kèm độ lệch chuẩn mẫu trên các đối tượng này. T/H/Th thể hiện số đối tượng có chênh lệch dương/bằng 0/âm.

| Seed | CNN-GRU so với CNN | CNN-GRU so với GRU | CNN so với GRU |
|---:|---:|---:|---:|
| 42 | +0.0541 +/- 0.1895 (7/1/7) | +0.0299 +/- 0.1739 (9/1/5) | -0.0242 +/- 0.1704 (5/0/10) |
| 43 | +0.0664 +/- 0.1212 (12/1/2) | +0.0344 +/- 0.2070 (8/2/5) | -0.0320 +/- 0.1967 (5/1/9) |
| 44 | -0.0216 +/- 0.1365 (5/1/9) | -0.0202 +/- 0.0794 (7/1/7) | +0.0014 +/- 0.1320 (5/1/9) |
| 45 | -0.0189 +/- 0.1797 (7/1/7) | +0.0925 +/- 0.1988 (6/2/7) | +0.1114 +/- 0.2661 (8/2/5) |
| 46 | -0.0424 +/- 0.1778 (6/2/7) | +0.0401 +/- 0.1299 (8/0/7) | +0.0826 +/- 0.1954 (8/0/7) |
| 47 | +0.0352 +/- 0.1585 (10/1/4) | +0.0099 +/- 0.1584 (7/0/8) | -0.0253 +/- 0.1570 (7/0/8) |

## Chênh lệch các chỉ số ghép cặp trung bình trên sáu seed

Với mỗi đối tượng và mô hình, các chỉ số trước tiên được lấy trung bình trên sáu seed đã khớp; sau đó chênh lệch mô hình được so sánh trừ mô hình cơ sở được tổng hợp trên 15 đối tượng.

| Mô hình được so sánh | Mô hình cơ sở | Chỉ số | Chênh lệch ghép cặp trung bình +/- SD | Thắng / hòa / thua |
|---|---|---|---:|---:|
| CNN | GRU | macro_f1 | +0.0190 +/- 0.1013 | 8 / 0 / 7 |
| CNN-GRU | CNN | macro_f1 | +0.0121 +/- 0.0487 | 11 / 0 / 4 |
| CNN-GRU | GRU | macro_f1 | +0.0311 +/- 0.0983 | 7 / 0 / 8 |
| CNN | GRU | balanced_accuracy | +0.0254 +/- 0.0962 | 10 / 0 / 5 |
| CNN-GRU | CNN | balanced_accuracy | -0.0004 +/- 0.0529 | 8 / 0 / 7 |
| CNN-GRU | GRU | balanced_accuracy | +0.0251 +/- 0.0968 | 8 / 2 / 5 |
| CNN | GRU | accuracy | -0.0117 +/- 0.0749 | 7 / 0 / 8 |
| CNN-GRU | CNN | accuracy | +0.0176 +/- 0.0468 | 9 / 1 / 5 |
| CNN-GRU | GRU | accuracy | +0.0059 +/- 0.0733 | 7 / 2 / 6 |
| CNN | GRU | recall_baseline | -0.0725 +/- 0.2045 | 7 / 0 / 8 |
| CNN-GRU | CNN | recall_baseline | +0.0497 +/- 0.0857 | 10 / 0 / 5 |
| CNN-GRU | GRU | recall_baseline | -0.0229 +/- 0.1687 | 7 / 2 / 6 |
| CNN | GRU | recall_stress | +0.0145 +/- 0.3117 | 4 / 5 / 6 |
| CNN-GRU | CNN | recall_stress | -0.0030 +/- 0.0657 | 5 / 3 / 7 |
| CNN-GRU | GRU | recall_stress | +0.0116 +/- 0.2870 | 4 / 2 / 9 |
| CNN | GRU | recall_amusement | +0.1343 +/- 0.2612 | 8 / 5 / 2 |
| CNN-GRU | CNN | recall_amusement | -0.0478 +/- 0.1309 | 3 / 4 / 8 |
| CNN-GRU | GRU | recall_amusement | +0.0865 +/- 0.2188 | 6 / 5 / 4 |

## Diễn giải và giới hạn

- Phép so sánh này đã kiểm soát khác biệt tiền xử lý làm ảnh hưởng đến so sánh trước đó giữa CNN/GRU và E3, đồng thời khớp danh sách seed huấn luyện và các đối tượng giữ lại.
- Vì cùng nhóm Test gồm 15 đối tượng đã được kiểm tra trước đó, kết quả vẫn mang tính thăm dò. Chúng không phải là xác nhận độc lập và không được dùng để điều chỉnh các thiết lập mô hình.
- Một phép so sánh kiến trúc có tính xác nhận cần quy trình được đóng băng riêng và các đối tượng/dữ liệu độc lập. Mọi điều chỉnh đặc thù cho kiến trúc chỉ nên thực hiện trong dữ liệu development/Validation.

## Các tệp dữ liệu

- `paired_subject_seed_deltas.csv`: chỉ số và chênh lệch theo từng đối tượng và seed đã khớp.
- `paired_delta_by_seed.csv`: tổng hợp ghép cặp theo từng seed trên các đối tượng.
- `paired_subject_mean_over_seeds.csv`: các chỉ số của từng đối tượng được lấy trung bình trên sáu seed rồi ghép cặp.
- `mean_seed_paired_summary.csv`: tổng hợp ghép cặp từ các giá trị trung bình trên sáu seed theo đối tượng.
- `architecture_seed_summary.csv`: chỉ số trung bình theo từng đối tượng cho từng mô hình và seed.
- `comparison_summary.json`: báo cáo máy đọc được về lượt chạy và khả năng căn chỉnh dữ liệu.
