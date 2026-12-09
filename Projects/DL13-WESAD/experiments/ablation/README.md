# RQ2 — Ablation tín hiệu cảm biến

## Câu hỏi và phạm vi

RQ2 đánh giá việc vô hiệu hóa các nhóm tín hiệu cảm biến được xác định trước ảnh hưởng thế nào đến hiệu năng phân loại của mô hình E3 CNN-GRU (3 khối), Common-rate 64 Hz, trên bộ dữ liệu WESAD.

Mô hình đủ 14 kênh là đối chứng. Trong các thí nghiệm ablation, một số kênh đầu vào đã chuẩn hóa được đặt bằng 0 sau tiền xử lý; tensor 14 kênh và kiến trúc mô hình (80.227 tham số có thể huấn luyện) vẫn được giữ nguyên. Mỗi biến thể được huấn luyện lại từ đầu. Thiết kế này ước lượng ảnh hưởng dự đoán khi không cung cấp các tín hiệu đó cho mô hình; không đo mức giảm kích thước mô hình, thời gian chạy hay chi phí thu nhận cảm biến vật lý.

## Các biến thể được cố định

| Biến thể | Các kênh được đặt bằng 0 | Số kênh còn thông tin | Diễn giải |
|---|---|---:|---|
| `full` | Không có | 14 | Đối chứng cùng giao thức |
| `no_eda` | `chest_EDA`, `wrist_EDA` | 12 | Ablation bổ sung cho nhóm EDA, gồm cả ngực và cổ tay |
| `no_cardio` | `chest_ECG`, `wrist_BVP` | 12 | Ablation kết hợp ECG+BVP; không tách riêng ảnh hưởng từng kênh |
| `no_acc` | `chest_ACC_X/Y/Z`, `wrist_ACC_X/Y/Z` | 8 | Ablation kết hợp gia tốc kế ngực và cổ tay |
| `wrist_only` | Toàn bộ 8 kênh ngực | 6 | Chỉ sử dụng tín hiệu cổ tay |
| `chest_only` | Toàn bộ 6 kênh cổ tay | 8 | Chỉ sử dụng tín hiệu ngực |

`wrist_only` và `chest_only` khác nhau cả vị trí cảm biến lẫn số lượng/loại kênh. Vì vậy, hãy diễn giải đây là phép so sánh giữa hai nhóm đầu vào hoàn chỉnh, không phải hiệu ứng riêng của một yếu tố vị trí.

## Giao thức chung

- Dùng phân chia Grouped Subject-wise 5-fold với manifest cố định, split seed 42; mỗi fold gồm 9 subject Train / 3 Validation / 3 Test.
- Dùng training seeds 42, 43 và 44; mỗi biến thể có 15 lượt huấn luyện trên cùng cohort 15 subject. Seed và fold là các lượt đánh giá lặp lại, không phải 15 cohort độc lập.
- Common-rate 64 Hz, cửa sổ 30 giây, bước trượt 15 giây và cùng 2.134 cửa sổ hợp lệ.
- Áp dụng cùng Window Z-score và chuẩn hóa kênh chỉ trên Train cho mọi biến thể. Các kênh được chọn sẽ được đặt bằng 0 sau chuẩn hóa trên Train, Validation và Test.
- Giữ nguyên kiến trúc CNN-GRU, bộ tối ưu, hàm mất mát, batch size, early stopping, quy tắc chọn checkpoint và thiết bị. Chọn checkpoint theo subject-mean Macro-F1 trên Validation.
- Xác minh từng lượt chạy hoàn tất và chạy lại suy luận xác suất Test từ checkpoint đã lưu. Báo cáo ghi lại trạng thái xác minh và mặt nạ các kênh bị đặt bằng 0.

## Phân tích và diễn giải

- **Chỉ số chính:** Macro-F1 trung bình theo subject trên Test; trước tiên lấy trung bình qua ba seed cho từng subject, sau đó tính trung bình đồng trọng số giữa các subject.
- **Chỉ số bổ sung:** Stress Recall, F1 từng lớp, balanced accuracy, các chỉ số pooled OOF và chênh lệch ghép cặp theo subject so với `full`.
- Giá trị `±` bên cạnh chỉ số chính là độ lệch chuẩn mẫu giữa ba giá trị trung bình theo seed. Khoảng tin cậy 95% cho chênh lệch trung bình ghép cặp được tính bằng percentile bootstrap trên 15 subject ghép cặp (10.000 lần lấy mẫu); khoảng này mô tả cohort hiện tại, không xác nhận kết quả trên cohort độc lập.
- Báo cáo số subject có Macro-F1 ghép cặp tăng, hòa hoặc giảm. Không xem seed, fold hay cửa sổ chồng lấp là subject độc lập; không dùng kết quả Test để tinh chỉnh các biến thể.
- Delta dương trong một ablation không chứng minh rằng các cảm biến bị loại vốn có hại. Kết quả có thể phản ánh regularization, sự dư thừa tín hiệu hoặc đặc điểm riêng của cohort.

## Chạy thí nghiệm và tạo báo cáo

Chạy tất cả biến thể (runner sẽ bỏ qua các biến thể đã xác minh và tiếp tục các group được ghi trong manifest):

```powershell
python -m scripts.run_rq2_ablation --tag 20261209_gtx1660s_cuda_e3_3seeds --device cuda
```

Chạy một tập con với cùng các seed đã cố định:

```powershell
python -m scripts.run_rq2_ablation --tag <new-tag> --device cuda --variants full no_cardio no_acc wrist_only chest_only
```

Báo cáo so sánh, các tệp CSV tổng hợp, chênh lệch ghép cặp theo subject, biểu đồ và run manifest được lưu tại `results/comparison_rq2_sensor_ablation/<tag>/`.

## Batch mới nhất đã xác minh

Batch CUDA matched `20261209_gtx1660s_cuda_e3_3seeds` đã hoàn tất cả sáu biến thể (90 lượt huấn luyện với seeds 42–44 và năm fold). Tất cả group đều vượt qua bước xác minh và chạy lại dự đoán từ checkpoint; sai khác xác suất Test tối đa là `0.0`. Môi trường chạy: NVIDIA GeForce GTX 1660 SUPER, PyTorch 2.10.0+cu128, CUDA runtime 12.8.

Xem [báo cáo đầy đủ](../../results/comparison_rq2_sensor_ablation/20261209_gtx1660s_cuda_e3_3seeds/ablation_report.md) để biết khoảng tin cậy ghép cặp theo subject, kết quả theo seed và biểu đồ. Hãy xem kết quả là exploratory: các khoảng tin cậy mô tả cùng cohort 15 subject WESAD, không phải xác nhận trên cohort độc lập.
