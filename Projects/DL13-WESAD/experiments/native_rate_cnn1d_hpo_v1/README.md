# HPO-01 · Native-rate CNN-1D

Mục tiêu là đo thay đổi Macro-F1 trung bình theo người sau khi tối ưu siêu tham số. Đây là nghiên cứu thăm dò trên 15 người đã được đánh giá trước đây. Mốc 0,5055 của ba seed lịch sử chỉ dùng để tham khảo. Báo cáo mới so sánh với baseline chạy lại trên cùng GPU.

## Chạy trên Windows

Mở PowerShell tại `Projects/DL13-WESAD`. Dùng môi trường CUDA của dự án có thư viện trong `requirements.txt` và `requirements-tracking.txt` cùng TensorBoard. Cài phần bổ sung và dùng một mã nhóm duy nhất cho toàn bộ quy trình.

```powershell
.\.venv-cuda\Scripts\python.exe -m pip install -r requirements-hpo.txt
.\scripts\Run-NativeHpo.ps1 -GroupId hpo01_20261212
```

Dùng lại lệnh thứ hai sau khi gián đoạn. Trình điều phối bỏ qua các giai đoạn đã có biên nhận snapshot hoàn tất. Chỉ chạy một tiến trình cho một nhóm. Xem lỗi nếu giai đoạn dừng. Không sửa cơ sở dữ liệu hoặc các tệp khóa để chạy tiếp.

Có thể chạy riêng từng giai đoạn. Dùng cùng mã nhóm, thêm `--resume` khi tiếp tục một giai đoạn dở dang.

```powershell
$py = '.\.venv-cuda\Scripts\python.exe'
$id = 'hpo01_new'
& $py -m scripts.run_native_hpo --group-id $id --stage preflight
& $py -m scripts.run_native_hpo --group-id $id --stage pilot --fold 1
& $py -m scripts.run_native_hpo --group-id $id --stage search --trials 12
& $py -m scripts.run_native_hpo --group-id $id --stage evaluate
& $py -m scripts.run_native_hpo --group-id $id --stage report
```

## Giao thức

- Kiểm tra chữ ký split, SHA-256 của cache, 15 người và 2.134 cửa sổ. Pilot dùng Fold 1, seed 42, hai epoch cho mỗi batch 16/32/64 và một baseline có early stopping. Chỉ các batch chạy được mới vào tìm kiếm. Batch 32 bắt buộc cho đối chứng.
- Giữ nguyên 14 kênh, cửa sổ 30 giây, bước 15 giây, chuẩn hóa từng cửa sổ trên 10 kênh rồi chuẩn hóa theo Train. Mỗi fold có 9 người Train, 3 Validation, 3 Test. Chỉ fit scaler và trọng số lớp trên Train. Khi RAM trống từ 4 GiB, giữ cửa sổ Train và Validation đã chuẩn hóa trong RAM trong phạm vi một lượt fit.
- Năm study SQLite tách biệt. TPE seed 42 + fold, 5 startup trials, không pruning. Tìm learning rate và weight decay theo thang log, dropout theo bước 0,1 và batch theo danh mục trong [search.yaml](search.yaml). Mỗi fold cần 12 trial thành công với seed 42, gồm baseline đầu tiên. Dừng sau ba lỗi liên tiếp. Lỗi dữ liệu dừng ngay.
- Chọn theo Macro-F1 trung bình trên ba người Validation, tiếp đó loss thấp nhất tại epoch đã chọn, cuối cùng là số thứ tự trial nhỏ nhất. Khóa cả năm cấu hình trước khi đánh giá. Pilot và search không tạo tập Test. Không có một cấu hình thắng chung cho mọi fold.
- Huấn luyện từ đầu hai nhóm với seed 42, 43, 44 và cùng 5 fold. Mỗi lần đánh giá đều replay best.pt. Báo cáo SD giữa seed và CI bootstrap 95% ghép cặp 10.000 lần theo người sau khi lấy trung bình từng người qua ba seed. Không coi seed hoặc cửa sổ là người độc lập. Chi phí tìm kiếm được báo riêng.

## Theo dõi

Kết quả nằm tại `$HOME\WESAD-HPO\groups\<GROUP_ID>`. Thư mục `history` bên cạnh `groups` chứa bản lưu. Lệnh Python có thể đổi gốc bằng `--output` ngoài repository. Dữ liệu WESAD gốc không được nhân bản vào bản lưu.

- `preflight.json`, `pilot.json` ghi môi trường, kích thước và dự toán.
- `optuna.db`, `trials.csv`, `search/<fold>/<trial>` ghi tiến độ tìm kiếm và checkpoint.
- `best_params_by_fold.json`, `search_summary.json` lưu tham số và checksum.
- `baseline/<seed>/<fold>`, `tuned/<seed>/<fold>` chứa checkpoint, dự đoán, log, TensorBoard và replay.
- `report.md`, `comparison.csv`, `resource_usage.csv`, các tệp OOF và PNG chỉ có sau bước tổng hợp. Không kết luận cải thiện từ pilot hay từ điểm Validation.
- Mỗi lần chạy một giai đoạn được ghi vào sáu bảng nhật ký của thí nghiệm rồi chạy công cụ snapshot của dự án. Kiểm tra biên nhận `stage_*.snapshot.json` và `snapshot.json` trong bản lưu. Nếu snapshot lỗi, kiểm tra dung lượng, quyền và thư mục partial trước khi tiếp tục.
