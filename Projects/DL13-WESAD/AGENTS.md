# Nhật ký và bản lưu DL13-WESAD

Sau mỗi lượt thử nghiệm tạo ra kết quả, kể cả lượt chạy dở hoặc lỗi có log, hoàn tất các bước sau trước khi bàn giao kết quả:

1. Cập nhật nhật ký theo [quy ước nghiên cứu](experiments/journal/README.md). Ghi ngày giờ UTC+07, người thực hiện nếu đã xác minh, mục tiêu, thay đổi đã thử, lệnh và cấu hình, GROUP_ID nếu đã cấp, seed/fold, trạng thái và kết quả. Dẫn đường dẫn tới log, metrics, checkpoint, hình hoặc tệp lỗi hiện có. Ghi số fold đã xong nếu lượt chạy chưa hoàn tất.
2. Sau khi ghi nhật ký, chạy [Save-ProjectSnapshot.ps1](scripts/Save-ProjectSnapshot.ps1) theo [hướng dẫn lưu thư mục](docs/review_20261211/README.md#lưu-thư-mục-dự-án-sau-mỗi-lượt-chạy). Điền tham số Note bằng mục tiêu, GROUP_ID nếu có và trạng thái. Mỗi lượt dùng bản lưu có dấu thời gian riêng ở thư mục lịch sử cạnh repo.
3. Xác nhận công cụ báo thành công và thư mục bản lưu có snapshot.json. Khi báo kết quả, kèm đường dẫn nhật ký và bản lưu. Nếu bản lưu chưa qua kiểm tra, báo rõ tình trạng và lỗi còn lại.

Các bước này áp dụng khi có kết quả thực nghiệm hoặc log từ một lượt chạy thực tế.
