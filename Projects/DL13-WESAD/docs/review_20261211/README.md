# Hồ sơ rà soát công việc và minh chứng DL13-WESAD

Ngày lập hồ sơ 11/12/2026 (UTC+07). Mốc mã nguồn được rà soát là `bc755c5c`, nhánh làm việc `wesad-next`. Hồ sơ được tổng hợp hồi cứu từ Git, tài liệu và hiện vật đã lưu. Ngày commit thể hiện thời điểm ghi nhận trong Git. Thời gian huấn luyện cần lấy từ metadata của từng run. Người thực hiện từng phần cần được nhóm xác nhận từ nhật ký và phân công.

Phạm vi chính là DL13-WESAD. Repo còn có BTL01 xấp xỉ hàm MLP, BTL02 nhận dạng biểu cảm và BTL03 chuyển Keras sang PyTorch. Đã đọc README các bài này để xác định phạm vi, mức rà soát hiện tại tập trung vào WESAD.

## Quá trình đã được ghi nhận

| Giai đoạn | Việc đã làm và kết quả được lưu | Minh chứng để trình bày |
|---|---|---|
| Baseline 5 kênh cổ tay | E1 CNN, sau đó E2 GRU, grouped 5-fold theo người. E1 có 2.136 OOF windows, pooled Macro-F1 0.4500 | [E1](../../experiments/e1_cnn/README.md), [E2](../../experiments/e2_gru/README.md), [xác minh E1](../../results/experiment_e1/20261108T154303Z_474b38f9/baseline_verification.json) |
| 20–24/11, theo lịch sử commit | Chuẩn bị 14 kênh 64 Hz, windowing, kiểm tra chất lượng và huấn luyện CNN/GRU | [CNN common-rate](../../experiments/common_rate64_cnn1d_grouped5fold_v1/README.md), [GRU common-rate](../../experiments/common_rate64_gru_grouped5fold_v1/README.md) |
| 25–26/11 | Khảo sát window z-score và centering nhiệt độ ngực, lưu đối chứng | [Window z-score](../../results/window_zscore_test/20261125_cnn_gru_seed42/report.md), [centering](../../experiments/common_rate64_cnn1d_chest_temp_median_centering_grouped5fold_v1/Research_journal.md) |
| 29/11 | Chuẩn bị multi-rate loader và Native-rate CNN-1D | [Input](../../experiments/multirate_input_check/README.md), [loader](../../experiments/multirate_loader_check/README.md), [native CNN](../../experiments/native_rate_cnn1d_window_zscore_grouped5fold_v1/README.md) |
| 01–02/12, theo lịch sử commit | Hoàn tất E3 CNN-GRU, thêm seeds 43–47, so sánh ba kiến trúc cùng preprocessing trên sáu seeds | [E3](../../experiments/e3_cnn_gru/README.md), [RQ1 matched](../../results/comparison_common_rate64_matched_preprocessing/20261201/comparison_report.md) |
| 02/12 | Bổ sung CLI inference PyTorch | [Mã inference](../../src/evaluation/inference.py), [CLI](../../scripts/predict.py), commit `559d0790` |
| 04/12 | Native-rate CNN-GRU, 5 folds seed 42. Subject-mean Macro-F1 0.5351 ± 0.1980, báo cáo replay sai số 0 | [RQ3 và benchmark cùng GPU](../../results/native_rate_cnn_gru_window_zscore_grouped5fold_v1/20261204T133859Z_e3d3da98/comparison/training_report.md), [verification](../../results/native_rate_cnn_gru_window_zscore_grouped5fold_v1/20261204T133859Z_e3d3da98/verification.json) |
| 07–09/12 | RQ2 hoàn tất 6 biến thể × 3 seeds × 5 folds, 90 fits. Báo cáo có GROUP_ID và replay cho từng biến thể | [Protocol](../../experiments/ablation/README.md), [RQ2](../../results/comparison_rq2_sensor_ablation/20261209_gtx1660s_cuda_e3_3seeds/ablation_report.md), [runner](../../scripts/run_rq2_ablation.py) |
| 09/12 | Commit sửa kiểm thử safe checkpoint | Commit `bc755c5c`, xem diff bằng `git show bc755c5c`. Trạng thái kiểm thử trên máy hiện tại cần xác minh riêng |
| 11/12 | Khắc phục checkout đường dẫn dài, tạo bản clone E:/SGU26-DL và nhánh wesad-next. Kiểm tra 25.501 tệp tracked và Git index | Sự kiện quản lý môi trường được ghi hồi cứu từ phiên làm việc. Bản clone mới bật core.longpaths=true |

## Các phát hiện cần xử lý khi chuẩn bị nộp

- README cấp Projects ghi E3 chưa huấn luyện và ablation còn là kế hoạch, lệch với kết quả đã lưu. Đã cập nhật đoạn tiến độ và thêm liên kết hồ sơ này.
- Thông tin họ tên, MSSV, công việc từng thành viên và tỷ lệ đóng góp trong README dự án còn là chỗ trống. Nhóm cần xác nhận. Tên tác giả Git là dữ liệu truy xuất bổ sung và chưa đủ xác định ai trực tiếp huấn luyện hoặc đóng góp bao nhiêu phần trăm.
- Link gói chia sẻ và video demo trong README còn chờ cập nhật. Cần gắn sản phẩm thật trước khi nộp.
- Nhật ký CSV theo quy ước sáu bảng mới chỉ hiện diện ở một số thí nghiệm. Dùng evidence_inventory.csv để kiểm tra số dòng từng bảng. Các experiment còn lại cần đối chiếu nhật ký XLSX cũ và metadata trước khi bổ sung hồi cứu.
- Hồ sơ hiện tại đã đọc README, báo cáo RQ1/RQ2/RQ3, verification native CNN-GRU, lịch sử commit và một số mã nguồn model/runner/journal. Các kết quả số được dẫn từ hiện vật lưu trữ. Chưa chạy lại huấn luyện, replay hay toàn bộ tests trong đợt rà soát này. Lệnh python trong môi trường công cụ hiện tại chưa khởi chạy được.
- Nội dung workbook XLSX cũ chưa được kiểm tra theo từng ô trong đợt này. Cần đối chiếu trước khi kết luận nhật ký đầy đủ cho tất cả buổi làm.
- Giữ rõ 5 kênh và 14 kênh, train z-score và window z-score, SD giữa người và SD giữa seeds. RQ2 là nghiên cứu exploratory trên cùng 15 người. RQ3 cần dùng bảng cùng GPU để diễn giải chi phí tính toán.

## Cách trình bày minh chứng với giảng viên

1. Chọn một công việc trong bảng và mở commit liên quan bằng `git show HASH` để chỉ ra phần mã đã thêm hoặc sửa.
2. Mở YAML, split manifest, seed và GROUP_ID của thí nghiệm để mô tả đầu vào và thiết lập.
3. Mở log epoch/batch, checkpoint và source snapshot của đúng group để giải thích quá trình thực thi.
4. Mở dự đoán OOF, metrics, verification và hình của cùng group. Nêu rõ cách tổng hợp chỉ số và giới hạn đã ghi trong báo cáo.
5. Dùng nhật ký để trình bày lý do thay đổi, lỗi gặp phải, cách xử lý, người thực hiện và bài học rút ra.

[Toàn bộ lịch sử commit WESAD](commit_history.csv) chứa hash, ngày tác giả Git và nội dung commit. [Danh mục hiện vật](evidence_inventory.csv) chứa đường dẫn từ Git root, trạng thái tồn tại, số dòng nhật ký CSV và SHA-256 tại lần rà soát này. Hash hỗ trợ đối chiếu phiên bản hiện vật khi bàn giao. Việc tệp tồn tại và có hash chưa xác nhận nội dung khoa học bên trong đã đúng.

## Quy ước ghi tiếp từ buổi làm sau

Dùng [quy ước nhật ký sáu CSV](../../experiments/journal/README.md) và trình ghi `scripts/research_journal.py`. Mỗi buổi ghi ngày giờ, người làm, mục tiêu, thay đổi, lệnh đã chạy, GROUP_ID, kết quả, đường dẫn minh chứng, lỗi và bước tiếp theo. Mỗi thử nghiệm ghi riêng trạng thái planned/running/completed/failed. Điền số liệu sau khi có kết quả thực tế.

Khi bổ sung một buổi cũ, ghi ngày bổ sung hiện tại và ghi rõ nguồn dùng để khôi phục ngày sự kiện. Những trường chưa xác minh được để trống hoặc ghi chưa xác minh. Cần xác nhận người thực hiện với các thành viên trước khi hoàn thiện bảng đóng góp.

## Lưu thư mục dự án sau mỗi lượt chạy

Sau mỗi lượt có kết quả hoặc có log lỗi, cập nhật nhật ký trước rồi chạy lệnh dưới đây từ Git root. Trong tham số Note, ghi việc đã thử, GROUP_ID nếu đã cấp và trạng thái của lượt chạy. Sau khi công cụ báo thành công, ghi đường dẫn bản lưu cùng kết quả.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File Projects/DL13-WESAD/scripts/Save-ProjectSnapshot.ps1 -Note "Mo ta viec da lam va GROUP_ID"
```

Mỗi lần chạy tạo thư mục mới theo giờ UTC+07 ở thư mục cạnh repo, mặc định là E:/SGU26-DL-history trên máy hiện tại. Có thể chọn vị trí khác qua tham số HistoryRoot. Bản lưu chứa mã nguồn, cấu hình, nhật ký, logs, checkpoints và kết quả hiện có, kể cả tệp chưa commit. snapshot.json ghi nội dung công việc, Git HEAD và trạng thái checkout. Dữ liệu WESAD cục bộ, thông tin xác thực, môi trường ảo và cache được loại khỏi bản lưu. Thư mục có đuôi .partial là lượt sao chép chưa qua kiểm tra.
