# Kiểm tra đầu vào Multi-rate — chưa huấn luyện

Đã đối chiếu 15 người, giữ đúng 2.134 cửa sổ, ID và nhãn của bản Common-rate. Đọc trực tiếp raw WESAD, giữ tần số từng nhóm; không tạo thêm bản sao toàn bộ tín hiệu.

| Nhánh | Tần số | Đầu vào mỗi cửa sổ 30 giây |
|---|---:|---|
| Ngực | 700 Hz | 8 × 21.000 |
| ACC cổ tay | 32 Hz | 3 × 960 |
| BVP cổ tay | 64 Hz | 1 × 1.920 |
| EDA/TEMP cổ tay | 4 Hz | 2 × 120 |

## Đã kiểm tra

- Đúng ID người và đủ tín hiệu; kích thước, độ dài bản ghi và tính hữu hạn của tín hiệu gốc.
- Các nhánh lấy mẫu theo cùng khoảng thời gian nửa kín [start,end); dùng ceil nguyên để chọn mẫu gốc, không nội suy.
- Nhãn gốc 700 Hz phải đồng nhất trong toàn cửa sổ. Không dùng nhãn đa số.
- Giữ quality mask đã công bố: hai cửa sổ S3 bị loại vẫn không được đưa vào chỉ mục mới.
- BVP vốn có 64 Hz khớp từng phần tử với bản Common-rate ở toàn bộ cửa sổ.
- 2.134 cửa sổ, gồm 1.150 Baseline, 638 Stress, 346 Amusement. Không đổi split.

## Cách dùng và giới hạn

`windows.csv` chứa chỉ số đầu/cuối cho từng nhánh. `NativeRecording.load()` đọc một người, `.window(row)` trả dict bốn tensor NumPy float32 [kênh,thời gian]. Không ghép thẳng bốn nhánh thành một tensor vì độ dài khác nhau.
Chỉ số thời gian giả định cùng gốc thời gian tương đối của dữ liệu WESAD đã cung cấp; không tự suy ra hay hiệu chỉnh độ trễ phần cứng. Mẫu đầu mỗi nhánh có thể lệch mốc bắt đầu dưới một chu kỳ lấy mẫu của chính nhánh đó.
Giữ tần số gốc không chứng minh chất lượng sinh lý hay độ chính xác tốt hơn. Kiểm tra finite không thay kiểm tra hợp lý vật lý; quy tắc quality mask hiện tại được giữ, chưa bổ sung ngưỡng mới.
Đầu vào native có 173,040 giá trị/cửa sổ, gấp 6.4375 lần Common-rate. Đây là số phần tử, không phải kết luận về thời gian chạy hoặc số tham số.
Đây mới là kiểm tra dữ liệu. Chưa chọn chuẩn hóa chung, chưa fit scaler, chưa xây mô hình Multi-branch, chưa đo F1/Accuracy và chưa tạo LOSO. Loader một người dùng cho kiểm tra; DataLoader/cache hiệu quả cho huấn luyện sẽ là bước tiếp theo.

## Minh chứng

- `verification.json`, `windows.csv`, `windows_by_subject.csv`: kết quả kiểm tra và chỉ mục.
- `raw_source_checks.json`, `source_checksums.json`, `generation_manifest.json`: nguồn và hash.
- `execution.log`, `progress.json`, `live.json`: quá trình thực thi.
- `figures/01_sampling_rates.png` và `.svg`: tần số từng nhánh.
- `figures/02_aligned_window.png` và `.svg`: cùng cửa sổ ở bốn tần số; chọn trước từ Train fold 1.
- `figures/03_window_counts.png` và `.svg`: số cửa sổ đã giữ theo người/lớp.
- `figures/04_input_sizes.png` và `.svg`: số phần tử đầu vào mỗi cửa sổ.

## Tiếp theo

Chuẩn bị DataLoader/cache phục vụ huấn luyện, thống nhất chuẩn hóa fit Train và thiết kế mô hình nhiều nhánh. So sánh Common-rate với Multi-rate trên cùng giao thức. Nếu chọn LOSO thì cần manifest riêng và chạy cả hai chiến lược theo cùng LOSO; bước này chưa đổi 5-fold.

Tái lập từ thư mục Projects/DL13-WESAD:

```powershell
python -u -B -X utf8 -m scripts.check_multirate_inputs
```

Lệnh tạo thư mục kết quả mới, không ghi đè các lượt trước.
