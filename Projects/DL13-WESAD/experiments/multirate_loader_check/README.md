# Dataset/DataLoader Multi-rate — kiểm tra kỹ thuật

Tiếp nối `experiments/multirate_input_check/`. Giữ 2.134 cửa sổ, nhãn ba lớp,
quality mask và manifest 5 folds cũ. Chưa xây hay huấn luyện mô hình.

Mỗi cửa sổ 30 giây được đọc thành bốn nhánh, giữ tần số gốc:

| Nhánh | Hz | Shape một mẫu `[C,T]` |
|---|---:|---:|
| Ngực | 700 | 8 × 21.000 |
| ACC cổ tay | 32 | 3 × 960 |
| BVP cổ tay | 64 | 1 × 1.920 |
| EDA và nhiệt độ cổ tay | 4 | 2 × 120 |

Cache float32 chưa chuẩn hóa nằm tại
`data/processed/multirate_native_windows_30s_15s/` (khoảng 1,38 GiB, Git bỏ qua).
Tạo từ từng người một; raw phải khớp SHA-256 của bước kiểm tra đầu vào.
Cache được kiểm tra hash trước khi dùng, đọc bằng memory map, không sửa raw/Common-rate.
Cache hợp lệ được dùng lại khi chạy tiếp; nguồn khác hoặc file hỏng bị từ chối.

Hai chế độ kiểm tra: `control` (Train z-score) và `window_zscore`
(chuẩn hóa 10 kênh dao động trong từng cửa sổ, rồi Train z-score cả 14 kênh).
EDA/nhiệt độ không bị chuẩn hóa cục bộ. Bước này chưa chốt chính sách cho thí nghiệm
so sánh Common-rate/Multi-rate; không dùng median centering nhiệt độ ngực.

Mỗi nhánh/kênh dùng mean/std riêng, chỉ fit từ Train. Timestep trong vùng cửa sổ
chồng lấn được tính lặp theo các cửa sổ Train, giống cách tính của đối chứng
window z-score. Lưu danh sách người Train, fold digest và cache fingerprint cùng scaler.

Chỉ kiểm tra fold 1: 9 người Train và 3 Validation; 3 Test không đi vào loader/scaler.
Batch 4, Train shuffle giữa nhiều người, giữ batch cuối, `num_workers=0`.
Đọc cache Test để kiểm tra toàn vẹn file không phải đánh giá mô hình trên Test.

Chạy từ thư mục `Projects/DL13-WESAD`:

```powershell
python -B -m scripts.check_multirate_loader --output results/multirate_loader_check/<new-run-name>
python -B -m pytest tests/test_multirate.py tests/test_multirate_dataset.py -q
```

Thư mục kết quả phải mới. Lần chạy đầu ở `20261129_fold01_v1` dừng vì Windows
chặn đổi tên thư mục cache S4. Code đã thêm retry hữu hạn cho lỗi khóa tạm thời;
cache S2/S3 được kiểm tra hash và dùng lại. Log lỗi được giữ để đối chiếu.

Kết quả hoàn chỉnh ở `results/multirate_loader_check/20261129_fold01_v2/`:
`report.md`, hai hình PNG/SVG, scaler từng chế độ, thống kê kênh, ID theo batch,
log, verification và manifest hash. Không có checkpoint/loss/F1 vì chưa huấn luyện.

Bước tiếp theo: chốt đối chứng Common-rate, thiết kế mô hình Multi-branch,
thử trên Train/Validation cùng split và cùng ngân sách tuning. Giữ thay đổi
giao thức LOSO thành thí nghiệm riêng nếu nhóm quyết định làm sau.
