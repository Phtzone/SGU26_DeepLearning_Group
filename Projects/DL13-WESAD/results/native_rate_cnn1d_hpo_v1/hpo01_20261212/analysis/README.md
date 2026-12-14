# HPO-01 · Vì sao điểm Validation tăng nhưng Test giảm?

**Giữ cấu hình gốc của Native-rate CNN-1D làm mốc so sánh.** Trên 15 người, tuning tăng Macro-F1 Validation từ 0,5824 lên 0,6508 nhưng Test giảm từ 0,5065 xuống 0,4748. Sáu người tăng điểm, chín người giảm. CI 95% của chênh lệch Test là [−0,0892, +0,0231], bao gồm 0. Kết quả chưa chứng minh tuning cải thiện khả năng tổng quát hóa, cũng chưa đủ để khẳng định tuning luôn gây hại.

![Chênh lệch theo fold và người](macro_f1.png)

## 1. Mức giảm tập trung ở đâu?

Bảng dùng Macro-F1 từng người, lấy trung bình đều qua ba người mỗi tập trong fold và ba seed. Δ là điểm sau tuning trừ điểm cấu hình gốc. Validation và Test của mỗi fold gồm những người khác nhau.

| Fold | Δ Validation | Test gốc | Test tuned | Δ Test | Δ Recall Stress |
|---|---:|---:|---:|---:|---:|
| 1 | +0,1055 | 0,6217 | 0,6375 | +0,0158 | −0,1624 |
| 2 | +0,0876 | 0,5064 | 0,4546 | −0,0518 | −0,1685 |
| 3 | +0,0458 | 0,3215 | 0,3539 | +0,0324 | −0,0208 |
| 4 | +0,0672 | 0,6784 | 0,5519 | −0,1265 | +0,1982 |
| 5 | +0,0359 | 0,4043 | 0,3763 | −0,0280 | −0,1827 |

**Fold 4 đóng góp khoảng 80% mức giảm ròng** vì mỗi fold có cùng trọng số và −0,1265 / 5 ≈ −0,0253 trên tổng −0,0316. Khi tạm bỏ Fold 4 để đo độ nhạy, Δ của bốn fold còn lại là −0,0079. Kết quả chính vẫn giữ đủ năm fold. S14 giảm nhiều nhất (−0,248), kế đến S9 (−0,195) và S15 (−0,190). S16 tăng nhiều nhất (+0,129). Fold 3 có Test thấp nhất nhưng lại cải thiện sau tuning.

## 2. Mô hình nhầm những lớp nào?

| Lớp | F1 gốc | F1 tuned | Δ F1 | Recall gốc → tuned |
|---|---:|---:|---:|---:|
| Nghỉ (Baseline) | 0,5959 | 0,6458 | +0,0499 | 59,2% → 66,4% |
| Stress | 0,6165 | 0,5482 | −0,0683 | 67,0% → 60,3% |
| Amusement | 0,3069 | 0,2305 | −0,0764 | 46,4% → 35,7% |

Ba lớp có trọng số bằng nhau trong Macro-F1. Mức tăng F1 của lớp nghỉ chỉ bù được một phần mức giảm ở hai lớp còn lại. Lớp nghỉ chiếm trung bình 53,9% số cửa sổ mỗi người, còn Amusement chiếm 16,2%. Vì vậy, dự đoán đúng thêm nhiều cửa sổ nghỉ giúp Accuracy gần như giữ nguyên (59,59% → 59,71%) dù Macro-F1 giảm. Các tỷ lệ nhầm dưới đây tính trong từng lớp thật, sau đó trung bình đều qua người và seed.

- **Fold 4 (S5, S6, S14)** tăng tỷ lệ dự đoán Stress từ 27,1% lên 47,4%, trong khi tỷ lệ Stress thực là 29,5%. Recall Stress tăng nhưng tỷ lệ nhầm nghỉ thành Stress tăng từ 5,0% lên 20,5%, nhầm Amusement thành Stress tăng từ 27,1% lên 64,7%. F1 Amusement giảm từ 0,5396 xuống 0,2139. Cả ba người đều giảm Macro-F1.
- **Fold 2** nhầm Stress thành Amusement nhiều hơn (49,0% → 66,8%). F1 Stress giảm 0,2228.
- **Fold 5** nhầm Stress thành nghỉ nhiều hơn (16,5% → 51,7%). Tỷ lệ nhầm Amusement thành nghỉ tăng từ 62,8% lên 85,7%. F1 Amusement của nhóm tuned bằng 0 trên cả ba seed.

## 3. Điều gì có thể giải thích chênh lệch?

| Seed | Δ Validation | Δ Test | Δ Recall Stress |
|---|---:|---:|---:|
| 42, dùng để chọn cấu hình | +0,1058 | −0,0452 | −0,1387 |
| 43 | +0,0510 | +0,0247 | +0,0526 |
| 44 | +0,0483 | −0,0744 | −0,1156 |

**Lựa chọn trên nhóm Validation nhỏ là giả thuyết đáng kiểm tra nhất.** Mỗi fold dùng cùng ba người để chọn epoch và chọn cấu hình tốt nhất trong 12 trial. Mức tăng Validation ở seed dùng tìm kiếm lớn khoảng gấp đôi hai seed còn lại. Trên Test, hướng thay đổi còn phụ thuộc seed. Các seed 43–44 vẫn dùng lại đúng nhóm Validation, nên chúng chỉ kiểm tra độ nhạy khởi tạo. Các số liệu này phù hợp với hiện tượng chọn cấu hình quá sát nhóm Validation. Chưa có đối chứng thay đổi nhóm Validation để xác định nguyên nhân.

**Không thấy một kiểu lỗi chung cho mọi fold.** Với Fold 4, cấu hình chọn learning rate 0,002897 và weight decay 0,00000146, trong khi Fold 5 chọn 0,000251 và dropout 0,5. Năm cấu hình đều có weight decay thấp hơn mức gốc 0,0001. Nhiều tham số và nhóm người cùng thay đổi nên chưa thể quy lỗi cho riêng weight decay hoặc learning rate. Ở Fold 5, checkpoint tốt nhất của seed 42 và 43 nằm ngay epoch 1 và 2. Do đó chỉ tăng số epoch tối đa khó giải quyết vấn đề chọn mô hình. Tỷ lệ cửa sổ dự đoán sai với xác suất lớn nhất từ 90% trở lên còn giảm từ 22,9% xuống 21,3%, nên cũng thiếu căn cứ quy toàn bộ mức giảm cho dự đoán quá tự tin.

## 4. Hướng thử tiếp theo

1. Giữ nguyên kết quả HPO-01. Không chọn lại cấu hình, seed hay fold dựa trên Test đã xem.
2. Để kiểm tra độ nhạy với nhóm Validation, giữ nguyên ba người Test mỗi fold. Chia 12 người còn lại thành bốn nhóm ba người theo manifest, lần lượt lấy một nhóm Validation và chín người Train. Dùng cùng danh sách ứng viên xác định trước cho cả bốn lượt. Fit lại scaler và trọng số lớp riêng mỗi lượt.
3. So sánh cấu hình gốc với cấu hình chọn theo Macro-F1 trung bình trên 12 người Validation ghép từ bốn lượt. Ghi cả độ phân tán, Recall Stress và F1 Amusement. Khóa cấu hình trước bước Test. Với 12 ứng viên và một seed cần 240 lượt tìm kiếm cho cả năm fold. Nếu hạn chế tài nguyên, ưu tiên báo cáo hiện tại và ghi kiểm chứng này vào hướng phát triển.
4. Với cùng 15 người đã được xem nhiều lần, kết quả vẫn mang tính thăm dò. Muốn xác nhận kết luận cần dữ liệu người mới.

## Dữ liệu và kiểm chứng

Nhóm hpo01_20261212, 5 fold theo người, seed 42–44. Phân tích lại 6 tệp dự đoán ngoài tập huấn luyện (OOF), mỗi tệp 2.134 cửa sổ. Đã đối chiếu ID, nhãn và khoảng mẫu, kiểm tra các biên bản replay sẵn có, điểm Validation seed 42 với trial đã chọn và bốn chỉ số Test với comparison.csv. Khoảng tin cậy lấy từ báo cáo gốc dùng bootstrap ghép cặp trên 15 người, 10.000 lần sau khi trung bình qua seed. Không huấn luyện lại.

[Theo fold](fold.csv) · [Theo seed](seed.csv) · [Theo người](subjects.csv) · [Theo lớp](metrics.csv) · [30 lượt đánh giá](fits.csv)

Tái tạo bảng CSV và biểu đồ từ thư mục DL13-WESAD bằng PowerShell

```powershell
.\.venv-cuda\Scripts\python.exe scripts/analyze_native_hpo.py "$HOME/WESAD-HPO/groups/hpo01_20261212" results/native_rate_cnn1d_hpo_v1/hpo01_20261212/analysis
```
