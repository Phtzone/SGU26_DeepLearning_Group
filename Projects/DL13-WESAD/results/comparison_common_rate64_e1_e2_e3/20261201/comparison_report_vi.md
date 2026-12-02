# So sánh các lần chạy đã lưu E1/E2/E3 ở Common-rate

Tính đến ngày 2026-12-01. Đây chỉ là so sánh mô tả; không thực hiện huấn luyện. Báo cáo gốc này sử dụng E3 seed 42. Để xem phân tích ghép cặp E3 qua sáu seed, hãy xem [phần bổ sung sáu seed](multiseed_addendum/comparison_report_vi.md). Bản [báo cáo phần bổ sung bằng tiếng Anh](multiseed_addendum/comparison_report.md) cũng có sẵn.

## Kiểm tra khả năng so sánh

- Cả ba lần chạy đều vượt qua báo cáo xác minh đã lưu và hoàn thành 5/5 fold.
- Fingerprint dữ liệu giống nhau: `9f2f09b7aee2ec94134a4734d7b9a1382e03936a49ecb9e8c5952e3b92760772`.
- Checksum của phép chia nhóm thành 5 fold giống nhau: `239949dfebabd802091d14a4494d2216aee9809b0e2993dacdbdfbcdc7133f2c`; seed huấn luyện là 42.
- Toàn bộ 2.134 cửa sổ OOF khớp giữa các mô hình theo window ID, đối tượng, fold, nhãn và khoảng thời gian. Các chỉ số theo đối tượng được tính lại chính xác từ dự đoán OOF và khớp với CSV/tóm tắt của từng lần chạy.
- Cài đặt dữ liệu, cài đặt huấn luyện và cài đặt chọn mô hình trên tập Validation dùng chung đều khớp. E3 có thêm bước z-score theo từng cửa sổ trên 10 kênh dao động; E1/E2 không có bước này. Vì vậy, so sánh E3 với E1/E2 không chỉ phản ánh khác biệt kiến trúc.
- Các snapshot mã nguồn được lưu trữ có số lượng tệp khác nhau (CNN 61, GRU 72, CNN-GRU 102); đây là so sánh các lần chạy được lưu riêng biệt, không khẳng định toàn bộ cây mã nguồn của chúng giống hệt nhau.

| Mô hình | Nhóm chạy | Macro-F1 theo đối tượng (trung bình +/- SD) | Balanced Accuracy theo đối tượng (trung bình +/- SD) | Accuracy theo đối tượng (trung bình +/- SD) | Recall stress trung bình theo đối tượng | Macro-F1 OOF gộp | Accuracy OOF gộp |
|---|---|---:|---:|---:|---:|---:|---:|
| CNN | `20261123T072126Z_2c81daac` | 0.2962 +/- 0.1467 | 0.3858 +/- 0.1365 | 0.4325 +/- 0.1733 | 0.3783 | 0.3866 | 0.4311 |
| GRU | `20261124T100241Z_204cb671` | 0.2864 +/- 0.1913 | 0.3609 +/- 0.1890 | 0.4031 +/- 0.2279 | 0.3477 | 0.3614 | 0.4021 |
| CNN-GRU | `20261130T175245Z_f7d2d48c` | 0.4178 +/- 0.1726 | 0.4727 +/- 0.1567 | 0.5726 +/- 0.1686 | 0.4123 | 0.4779 | 0.5722 |

SD theo đối tượng là độ lệch chuẩn mẫu trên 15 người. Các chỉ số OOF gộp kết hợp tất cả các cửa sổ, nên không cùng đại lượng ước lượng với trung bình có trọng số bằng nhau theo đối tượng.

### Recall trung bình từng lớp giữa các đối tượng

| Mô hình | Recall baseline | Recall stress | Recall amusement |
|---|---:|---:|---:|
| CNN | 0.5123 | 0.3783 | 0.2667 |
| GRU | 0.4772 | 0.3477 | 0.2580 |
| CNN-GRU | 0.7622 | 0.4123 | 0.2435 |

## Chênh lệch ghép cặp theo đối tượng

Mỗi delta là challenger trừ mô hình cơ sở, được tính trong từng đối tượng rồi tổng hợp thành trung bình +/- độ lệch chuẩn mẫu trên 15 đối tượng được ghép cặp. Số thắng/hòa/thua lần lượt đếm chênh lệch dương/bằng 0/âm; các so sánh chỉ mang tính mô tả, không có kiểm định ý nghĩa thống kê.

| So sánh | Chỉ số | Chênh lệch ghép cặp trung bình +/- SD | Thắng / hòa / thua |
|---|---|---:|---:|
| GRU trừ CNN | macro_f1 | -0.0097 +/- 0.1564 | 5 / 2 / 8 |
| GRU trừ CNN | balanced_accuracy | -0.0248 +/- 0.1276 | 6 / 3 / 6 |
| GRU trừ CNN | accuracy | -0.0294 +/- 0.1932 | 6 / 3 / 6 |
| GRU trừ CNN | recall_baseline | -0.0351 +/- 0.3576 | 3 / 7 / 5 |
| GRU trừ CNN | recall_stress | -0.0307 +/- 0.1962 | 5 / 6 / 4 |
| GRU trừ CNN | recall_amusement | -0.0087 +/- 0.3009 | 2 / 10 / 3 |
| CNN-GRU trừ CNN | macro_f1 | +0.1216 +/- 0.1708 | 11 / 1 / 3 |
| CNN-GRU trừ CNN | balanced_accuracy | +0.0869 +/- 0.1680 | 9 / 3 / 3 |
| CNN-GRU trừ CNN | accuracy | +0.1401 +/- 0.1498 | 11 / 3 / 1 |
| CNN-GRU trừ CNN | recall_baseline | +0.2499 +/- 0.2948 | 10 / 3 / 2 |
| CNN-GRU trừ CNN | recall_stress | +0.0340 +/- 0.4244 | 4 / 6 / 5 |
| CNN-GRU trừ CNN | recall_amusement | -0.0232 +/- 0.3139 | 4 / 8 / 3 |
| CNN-GRU trừ GRU | macro_f1 | +0.1314 +/- 0.2606 | 9 / 1 / 5 |
| CNN-GRU trừ GRU | balanced_accuracy | +0.1117 +/- 0.2490 | 10 / 1 / 4 |
| CNN-GRU trừ GRU | accuracy | +0.1695 +/- 0.2452 | 11 / 1 / 3 |
| CNN-GRU trừ GRU | recall_baseline | +0.2850 +/- 0.3432 | 10 / 4 / 1 |
| CNN-GRU trừ GRU | recall_stress | +0.0647 +/- 0.3985 | 5 / 5 / 5 |
| CNN-GRU trừ GRU | recall_amusement | -0.0145 +/- 0.4140 | 4 / 6 / 5 |

## Diễn giải và giới hạn

- CNN-GRU có Macro-F1 quan sát được cao nhất theo đối tượng trong các lần chạy đã lưu này. So với CNN, chênh lệch Macro-F1 ghép cặp theo đối tượng là dương ở 11 người, hòa ở 1 người và âm ở 3 người.
- Recall amusement trung bình theo đối tượng của CNN-GRU (0.2435) thấp hơn CNN (0.2667) và GRU (0.2580); mức tăng Macro-F1 không đồng nghĩa với mức tăng ở mọi lớp.
- Kết quả này không cô lập ảnh hưởng của kiến trúc CNN-GRU vì E3 cũng thay đổi phương pháp chuẩn hóa. Mỗi mô hình chỉ có một seed và tất cả mô hình dùng cùng nhóm 15 người; hãy xem đây là kết quả thăm dò.
- Không điều chỉnh mô hình dựa trên các kết quả Test này. Có thể lặp lại E3 với cấu hình cố định qua nhiều seed để ước lượng độ nhạy theo seed, nhưng cần dữ liệu/đối tượng độc lập để xác nhận chắc chắn hơn.

## Tệp nguồn

- CNN: `results/common_rate64_cnn1d_grouped5fold_v1/20261123T072126Z_2c81daac/summary.json`, `subject_metrics.csv`, `oof_predictions.csv`, `verification.json`.
- GRU: `results/common_rate64_gru_grouped5fold_v1/20261124T100241Z_204cb671/summary.json`, `subject_metrics.csv`, `oof_predictions.csv`, `verification.json`.
- CNN-GRU: `results/common_rate64_cnn_gru_window_zscore_grouped5fold_v1/20261130T175245Z_f7d2d48c/summary.json`, `subject_metrics.csv`, `oof_predictions.csv`, `verification.json`.

- Chỉ số ghép cặp theo từng đối tượng: `paired_subject_metrics.csv`.
- Tổng hợp các so sánh theo cặp, bao gồm recall từng lớp: `paired_differences.csv`.
- Báo cáo kiểm tra và các chỉ số tổng hợp ở định dạng máy đọc được: `comparison_summary.json`.
