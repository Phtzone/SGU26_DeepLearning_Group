# Multi-rate: chuẩn bị và kiểm tra đầu vào

Đây là bước chuẩn bị dữ liệu cho hướng khảo sát Common-rate so với Multi-rate/Multi-branch. Chưa huấn luyện, chưa chọn chuẩn hóa, chưa đổi cách chia người và chưa thực hiện LOSO. Kết quả là kiểm tra dữ liệu, không phải Accuracy hay Macro-F1.

## Đầu vào và đầu ra

Đọc raw WESAD theo từng người, giữ tần số gốc: 8 kênh ngực 700 Hz, 3 kênh ACC cổ tay 32 Hz, BVP cổ tay 64 Hz, EDA/TEMP cổ tay 4 Hz. Không xuất thêm bản sao toàn bộ tín hiệu gốc hoặc cache toàn bộ cửa sổ để tiết kiệm dung lượng.

Mốc cửa sổ, ID người, nhãn và quality mask lấy từ chỉ mục đã khóa của bài Common-rate. Mỗi cửa sổ cùng khoảng 30 giây, stride 15 giây; mỗi nhánh có số mẫu khác nhau. Chọn các mẫu có timestamp thuộc [start,end), dùng ceil nguyên ở hai biên, không nội suy.

| Nhánh | Kích thước mỗi cửa sổ |
|---|---|
| chest | 8 × 21.000 |
| wrist_acc | 3 × 960 |
| wrist_bvp | 1 × 1.920 |
| wrist_slow | 2 × 120 |

Lượt kiểm tra: `results/multirate_input_check/20261129_native_v1/`. Đọc live.json để xem trạng thái thực tế; chỉ coi hoàn tất khi live.json và summary.json đều completed, verification.json passed=true.

- report.md: giải thích kiểm tra, giới hạn và bước tiếp.
- windows.csv: chỉ số đầu/cuối cho bốn nhánh, giữ nguyên ID và nhãn.
- windows_by_subject.csv: kết quả theo từng người và lớp.
- raw_source_checks.json: SHA256 các file raw và kiểm tra cấu trúc/giá trị hữu hạn.
- verification.json, generation_manifest.json: bằng chứng kiểm tra và hash hiện vật.
- execution.log, progress.json: tiến trình kiểm tra.
- figures/: PNG/SVG của tần số, cửa sổ đồng bộ, số cửa sổ và kích thước đầu vào.

## Tái lập

Từ thư mục Projects/DL13-WESAD:

```powershell
python -u -B -X utf8 -m scripts.check_multirate_inputs
```

Mặc định sinh group mới. Dùng --output để chọn tên; chương trình từ chối ghi đè thư mục có sẵn.

`NativeRecording.load(raw_root, subject)` đọc một người và kiểm tra cấu trúc. `.window(row)` nhận dòng từ windows.csv đã xác minh và trả bốn mảng float32 [channels,time]. Không gọi nó với cửa sổ tùy ý chưa qua kiểm tra quality mask. Đây là loader phục vụ kiểm tra theo người; chưa phải DataLoader/cache tối ưu cho huấn luyện trộn batch nhiều người.

## Giới hạn và kế hoạch tiếp

Giữ nguyên giả định gốc thời gian tương đối của WESAD, không tự ước lượng độ trễ giữa thiết bị. Tần số khác nhau nên mẫu đầu các nhánh có thể cách mốc đầu cửa sổ một phần chu kỳ lấy mẫu; không ép đồng nhất timestamp bằng nội suy.

Dữ liệu finite và khớp nhãn chưa chứng minh chất lượng sinh lý hay điểm phân loại cao hơn. Quy tắc mask hiện tại được tái sử dụng để giữ phép so sánh nhất quán, không điều chỉnh ngưỡng bằng Test.

Tiếp theo: thiết kế DataLoader/cache vừa RAM, chốt chuẩn hóa fit Train, xây mô hình nhiều nhánh và kiểm tra Train/Validation. So sánh hai cách biểu diễn trên cùng giao thức. LOSO là lựa chọn đánh giá riêng, chưa tự thay manifest 5-fold của bài chính.

Kiểm thử lưu trong checks/pytest.xml: biên mẫu nửa kín ở bốn tần số, thứ tự 14 kênh, đúng kích thước, không resampling, không sửa dữ liệu gốc, từ chối thiếu kênh, NaN, sai người, thiếu mẫu và cửa sổ qua chuyển nhãn.
