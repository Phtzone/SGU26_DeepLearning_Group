# DL13-WESAD — Nhận diện trạng thái stress từ tín hiệu sinh lý

Dự án xây dựng quy trình học sâu bằng **PyTorch** để phân loại ba trạng thái cảm xúc/sinh lý (**Baseline, Stress, Amusement**) từ tín hiệu cảm biến đa phương thức ngực và cổ tay trên bộ dữ liệu **WESAD** (15 subjects: `S2–S11`, `S13–S17`). Mục tiêu trọng tâm là đánh giá khả năng **tổng quát hóa sang người mới (subject-wise generalization)** với quy trình thực nghiệm minh bạch, chống rò rỉ dữ liệu và có thể tái lập hoàn toàn từ cấu hình, split, log, checkpoint đến dự đoán.

> **Phạm vi chính hiện tại**: **14 kênh ngực & cổ tay, 3 lớp**, đánh giá bằng **Grouped Subject-wise 5-fold CV** (9 Train / 3 Validation / 3 Test, split seed `42`).  
> Các thí nghiệm 5 kênh cổ tay ban đầu (`E1/E2` cũ) được tách riêng ở **Mục 9 (Lịch sử thử nghiệm)** và không trộn lẫn với benchmark 14 kênh.

---

## 1. Câu hỏi nghiên cứu (Research Questions) & Bảng kết quả tổng hợp

### Các câu hỏi nghiên cứu
- **RQ1 (So sánh kiến trúc)**: `CNN-1D`, `GRU` và `CNN-GRU` khác nhau thế nào khi phân loại ba trạng thái trên đầy đủ 14 kênh WESAD theo cùng giao thức đánh giá theo người?
- **RQ2 (Ablation cảm biến)**: Khi vô hiệu hóa các nhóm tín hiệu định trước (ECG+BVP, ACC, toàn bộ tín hiệu cổ tay hoặc toàn bộ tín hiệu ngực), hiệu năng phân loại thay đổi thế nào so với đầu vào đầy đủ? Biến thể `no_eda` bổ sung vô hiệu hóa EDA ở cả ngực và cổ tay.
- **RQ3 (Biểu diễn Common-rate và Multi-rate/Multi-branch)**: Hai chiến lược khác nhau thế nào về hiệu quả phân loại và chi phí tính toán trên WESAD?

Chỉ số chính là subject-mean Macro-F1; Stress recall là chỉ số bổ sung. Với RQ2 và RQ3, các biến thể được đối chiếu với CNN-GRU đầy đủ kênh. RQ1 đã có so sánh matched-preprocessing qua sáu training seeds. RQ2 sử dụng 3 training seeds × 5 subject-wise folds trên cùng 15 người; đây là kiểm tra độ nhạy khởi tạo sơ bộ, không phải 15 cohort độc lập. Các lượt Test hiện tại vẫn mang tính exploratory vì cùng 15 subjects đã được xem.

### Tổng hợp kết quả Benchmark 14 kênh (2.134 cửa sổ hợp lệ, 15 subjects)

Chỉ số chính là **Test subject-mean Macro-F1** (tính Macro-F1 riêng từng người rồi trung bình đều trên 15 người; độ lệch chuẩn mẫu `ddof=1`). Mọi lượt chạy dưới đây đều đã qua hậu kiểm tái tạo dự đoán từ `best.pt`.

| Thí nghiệm / Mô hình | Tiền xử lý & Đầu vào | Seed(s) | Test Subject-Mean Macro-F1 | Trạng thái & Minh chứng |
|---|---|---:|---:|---|
| **CNN-1D (Baseline)** | 64 Hz, Train Z-score | 42 | `0.2962 ± 0.1467` | Hoàn tất 5/5 fold · [README](experiments/common_rate64_cnn1d_grouped5fold_v1/README.md) · [Audit](docs/audits/common_rate64_cnn1d_grouped5fold_v1/AUDIT_REPORT.md) |
| **GRU (Baseline)** | 64 Hz, Train Z-score | 42 | `0.2864` | Hoàn tất 5/5 fold · [README](experiments/common_rate64_gru_grouped5fold_v1/README.md) |
| **CNN-1D + Chest-Temp Centering** | 64 Hz, trừ median `chest_Temp` + Train Z-score | 42 | `0.3918 ± 0.1783` | Hoàn tất 5/5 fold · [Summary](results/common_rate64_cnn1d_chest_temp_median_centering_grouped5fold_v1/20261126T062337Z_7760c683/summary.md) |
| **GRU + Window Z-score** | 64 Hz, Window Z-score (10 kênh dao động) + Train Z-score | 42 | `0.3567 ± 0.1638` | Hoàn tất 5/5 fold · [Report](results/window_zscore_test/20261125_cnn_gru_seed42/report.md) |
| **CNN-1D + Window Z-score** | 64 Hz, Window Z-score (10 kênh dao động) + Train Z-score | 42 | `0.3964 ± 0.2293` | Hoàn tất 5/5 fold · [Report](results/window_zscore_test/20261125_cnn_gru_seed42/report.md) |
| **E3 CNN-GRU (3-block)** | 64 Hz, Window Z-score + Train Z-score | 42 | `0.4178 ± 0.1726` | Hoàn tất 5/5 fold · [README](experiments/e3_cnn_gru/README.md) |
| **E3 CNN-GRU (Seed Sensitivity)** | 64 Hz, Window Z-score + Train Z-score | 42–47 (6 seeds) | `0.4143 ± 0.0202` *(SD giữa 6 seeds)* | Hoàn tất 30 folds (25 folds mới) · [README](experiments/e3_cnn_gru_seed_sensitivity/README.md) |
| **E3 CNN-GRU (2-block)** | 64 Hz, Window Z-score + Train Z-score | 42 | `0.4224 ± 0.1995` | Hoàn tất 5/5 fold · [So sánh](results/common_rate64_cnn_gru_window_zscore_grouped5fold_v1/20261130T133456Z_2f89e94f/comparison.md) |
| **Native-rate CNN-1D (4 nhánh)** | Tần số gốc (700/32/64/4 Hz), Window Z-score + Train Z-score | 42–44 (3 seeds) | **`0.5055 ± 0.0118`** *(SD giữa 3 seed)* | Hoàn tất 15/15 fold · [Báo cáo ba seed](results/native_rate_cnn1d_window_zscore_grouped5fold_v1/seeds_42_43_44/report.md) · [README](experiments/native_rate_cnn1d_window_zscore_grouped5fold_v1/README.md) |
| **Native-rate CNN-GRU (4 nhánh)** | Tần số gốc (700/32/64/4 Hz), Window Z-score + Train Z-score | 42–44 (3 seeds) | `0.5060 ± 0.0348` *(SD giữa 3 seed)* | Hoàn tất 15/15 fold · [Báo cáo ba seed](results/native_rate_cnn_gru_window_zscore_grouped5fold_v1/seeds_42_43_44/report.md) · [README](experiments/native_rate_cnn_gru_window_zscore_grouped5fold_v1/README.md) |
| **RQ2 sensor ablations (E3 CNN-GRU)** | Zero-channel sau chuẩn hóa; Common-rate 64 Hz | 42–44 (3 seeds) | Hoàn tất 6 biến thể, 90/90 fits; tất cả đã xác minh và replay chính xác | [Protocol](experiments/ablation/README.md) · [Báo cáo](results/comparison_rq2_sensor_ablation/20261209_gtx1660s_cuda_e3_3seeds/ablation_report.md) |

**Nhận định chính từ kiểm toán & đối chứng**:
- Kiểm toán hậu thực nghiệm ([AUDIT_REPORT.md](docs/audits/common_rate64_cnn1d_grouped5fold_v1/AUDIT_REPORT.md)) xác nhận pipeline chuẩn hóa và đánh giá đúng tuyệt đối, đồng thời chỉ ra nguyên nhân hiệu năng thấp ở baseline 14 kênh là **overfitting** và **subject distribution shift** mạnh (ví dụ `chest_Temp` ở Validation Fold 4 lệch `-3.35` độ lệch chuẩn Train).
- Áp dụng **Window Z-score** trên 10 kênh dao động giúp tăng đồng loạt cả `GRU` (`+0.0703`) và `CNN-1D` (`+0.0562` so với control hiện hành); kết hợp **CNN-GRU** tăng tiếp lên `0.4178–0.4224` và ổn định qua 6 seeds (`0.4143 ± 0.0202`).
- Trong benchmark kiến trúc/biểu diễn RQ1–RQ3, Native-rate CNN-1D đạt `0.5055 ± 0.0118` theo trung bình ba seed; Native-rate CNN-GRU đạt `0.5060 ± 0.0348`. Ba seed Native-rate hiện mô tả độ nhạy khởi tạo nhưng chưa phải batch matched-hardware hoàn toàn: seed 42–44 từng chạy trên nhiều máy/runtime khác nhau. Kết quả `wrist_only` cao hơn trong RQ2 là một ablation exploratory và cần diễn giải riêng theo giao thức, cohort và môi trường.
- Báo cáo Native-rate CNN-GRU hiện bổ sung CI bootstrap ghép cặp theo 15 subject giữa CNN-GRU và CNN-1D: tính trung bình từng subject qua seed 42–44 rồi bootstrap subject 10.000 lần. Đây là độ bất định mô tả trong cùng cohort, không loại bỏ khác biệt hardware/runtime giữa các seed và không thay thế xác nhận trên cohort độc lập; xem [báo cáo so sánh Native-rate](results/native_rate_cnn_gru_window_zscore_grouped5fold_v1/seeds_42_43_44/report.md).
- Trong RQ2 matched-run, `wrist_only` đạt `0.5263 ± 0.0396` Macro-F1 (Δ `+0.0879`, CI bootstrap ghép cặp 95% `[+0.0266, +0.1529]`; thắng 12/15 người), còn `no_acc` giảm `0.0768` (CI `[-0.1314, -0.0320]`). CI của `no_eda`, `no_cardio` và `chest_only` chứa 0. Đây là kết quả mô tả trên cùng cohort WESAD, chưa phải xác nhận độc lập; zero-channel cũng không đo chi phí tính toán.

---

## 2. Dữ liệu, Tiền xử lý & Giao thức khoa học

- **Nguồn dữ liệu**: [WESAD — Wearable Stress and Affect Detection (UCI)](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection), gồm **15 subjects (`S2–S11`, `S13–S17`)**.
- **Nhãn**: Giữ nhãn gốc `1, 2, 3` ánh xạ sang `0 = baseline`, `1 = stress`, `2 = amusement`; loại bỏ nhãn chuyển tiếp/không hợp lệ.
- **14 kênh đầu vào** ([common_rate.py](src/data/common_rate.py)):
  - **Ngực (RespiBAN, gốc 700 Hz — 8 kênh)**: `chest_ACC_X/Y/Z`, `chest_ECG`, `chest_EMG`, `chest_EDA`, `chest_Temp`, `chest_Resp`.
  - **Cổ tay (Empatica E4 — 6 kênh)**: `wrist_ACC_X/Y/Z` (32 Hz), `wrist_BVP` (64 Hz), `wrist_EDA` (4 Hz), `wrist_TEMP` (4 Hz).
- **Hai chiến lược biểu diễn**:
  1. **Common-rate 64 Hz** ([02_preprocessing_common_rate.ipynb](notebooks/02_preprocessing_common_rate.ipynb), [Common_rate_windowing.md](docs/Common_rate_windowing.md)): đồng bộ 14 kênh về 64 Hz (`scipy.signal.resample_poly`), cửa sổ **30s (`1.920` mẫu)**, stride **15s (`960` mẫu)**, lọc theo `quality_mask` (loại 2 cửa sổ lỗi của S3) → **2.134 cửa sổ**, tensor `[B, 14, 1920]`.
  2. **Native-rate 4 nhánh** ([multirate.py](src/data/multirate.py)): trích đúng cùng 2.134 khoảng thời gian 30s ở tần số gốc từng cảm biến (`chest` 700 Hz, `wrist_acc` 32 Hz, `wrist_bvp` 64 Hz, `wrist_slow` 4 Hz), không nội suy.
- **Tiền xử lý chống lệch phân phối** ([window_preprocessing.py](src/data/window_preprocessing.py)):
  - `window_zscore`: chuẩn hóa Z-score theo từng cửa sổ cho **10 kênh dao động** (ACC ngực/cổ tay, ECG, EMG, Resp, BVP) và giữ nguyên thang đo tuyệt đối cho 4 kênh chậm (`chest_EDA`, `chest_Temp`, `wrist_EDA`, `wrist_TEMP`).
  - Sau đó fit `ChannelScaler` / `MultiRateScaler` **chỉ trên các cửa sổ Train** của từng fold (`ddof=0`), rồi transform Validation và Test.
- **Giao thức chia tập & chọn mô hình**:
  - Manifest cố định tại [splits/grouped_5fold_seed42.json](splits/grouped_5fold_seed42.json) (SHA-256: `239949dfebabd802091d14a4494d2216aee9809b0e2993dacdbdfbcdc7133f2c`).
  - Mỗi fold: **9 Train / 3 Validation / 3 Test** (không trùng người giữa các tập). Trọng số lớp `weighted_cross_entropy` chỉ tính từ Train.
  - Chọn `best.pt` theo **Validation subject-mean Macro-F1** lớn nhất (hòa trong tolerance thì chọn `val_loss` thấp hơn). Test chỉ được chấm sau khi nạp `best.pt`.

---

## 3. Cấu trúc Repository

```text
DL13-WESAD/
├── src/
│   ├── data/             # Kiểm tra dữ liệu, resampling, common-rate, multirate, windowing, chuẩn hóa, splits
│   ├── models/           # CNN1D, GRUClassifier, CNNGRUClassifier (2-block & 3-block), NativeCNN1D
│   ├── training/         # Trainer, optimizer, early stopping, checkpoint nguyên tử (last.pt/best.pt)
│   ├── evaluation/       # Metrics, evaluator, OOF aggregation, inference độc lập, trực quan hóa
│   └── utils/            # Config, logging CSV/JSON, reproducibility, TensorBoard tracker
├── scripts/              # Runner huấn luyện (run_grouped_cv, run_native_rate), predict.py, hậu kiểm, báo cáo
├── configs/              # Cấu hình nền (default.yaml)
├── experiments/          # Cấu hình & Research Journal CSV của từng thí nghiệm + kế hoạch ablation
├── splits/               # Manifest subject-wise 5-fold (JSON + SHA-256)
├── tests/                # Unit & regression tests (pytest)
├── notebooks/            # EDA, tiền xử lý Common-rate 64 Hz và windowing
├── docs/                 # Tài liệu thiết kế, Chương 3 dữ liệu, hồ sơ kiểm toán (docs/audits/)
├── data/                 # Raw/interim/processed cục bộ (bị .gitignore chặn không đẩy lên GitHub)
├── runs/                 # Effective config, source snapshot, logs, TensorBoard events, checkpoints
└── results/              # Kết quả tổng hợp, OOF predictions, biểu đồ và bằng chứng hậu kiểm
```

> **Research Journal**: Các thí nghiệm mới dùng 6 tệp CSV chuẩn hóa trong `research_journal/` của từng experiment ([Quy ước Research Journal CSV](experiments/journal/README.md#research-journal-cho-thí-nghiệm-mới) · [Sổ XLSX lịch sử](experiments/journal/research_journal.xlsx)).

---

## 4. Cài đặt môi trường

Yêu cầu **Python >= 3.11** (môi trường thực nghiệm chính sử dụng Python 3.14, PyTorch CPU, TensorBoard 2.21; **không cần TensorFlow**).

```powershell
# Di chuyển vào thư mục dự án
cd Projects/DL13-WESAD

# Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Cài đặt thư viện huấn luyện, kiểm thử và TensorBoard
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-tracking.txt

# Kiểm tra nhanh môi trường
python -c "import sys, torch, tensorboard; print(sys.version); print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
```

---

## 5. Hướng dẫn chạy lại: Huấn luyện, Suy luận (Inference), Kiểm chứng & TensorBoard

### 5.1. Chuẩn bị dữ liệu
1. Tải bộ dữ liệu **WESAD** từ UCI (hoặc link Google Drive của nhóm ở Mục 6) và đặt vào `data/raw/`.
2. Chạy notebook [notebooks/02_preprocessing_common_rate.ipynb](notebooks/02_preprocessing_common_rate.ipynb) để sinh bộ 33 tệp đã đồng bộ 64 Hz tại `data/processed/common_rate_64hz/`.

### 5.2. Huấn luyện & Resume

**[HPO-01 · Tối ưu Native-rate CNN-1D](experiments/native_rate_cnn1d_hpo_v1/README.md)** có quy trình riêng dùng Optuna, gồm pilot, 12 trial thành công mỗi fold, khóa cấu hình theo Validation và đánh giá lại hai nhóm trên cùng GPU với seed 42–44. Điểm pilot và điểm tìm kiếm không được đưa vào bảng Test.

```powershell
# Kiểm tra kế hoạch & toàn vẹn dữ liệu ở chế độ chỉ đọc (không huấn luyện)
python -m scripts.run_grouped_cv --experiment experiments/e3_cnn_gru/config.yaml --dry-run

# Chạy huấn luyện đủ 5 folds (tự sinh GROUP_ID mới, không ghi đè group cũ)
python -m scripts.run_grouped_cv --experiment experiments/e3_cnn_gru/config.yaml

# Chạy thí nghiệm Native-rate CNN-1D
python -m scripts.run_native_rate

# Tiếp tục (resume) đúng group bị gián đoạn từ epoch đã commit trong last.pt
python -m scripts.run_grouped_cv --experiment experiments/e3_cnn_gru/config.yaml --resume --group-id <GROUP_ID>
```

### 5.3. Suy luận độc lập (Inference)
Module [src/evaluation/inference.py](src/evaluation/inference.py) và CLI [scripts/predict.py](scripts/predict.py) tự động nạp kiến trúc từ `best.pt`, đọc `normalization.json` cùng fold, áp dụng đúng tiền xử lý (`window_zscore` / `window_centering` / Train Z-score) và xuất nhãn + xác suất 3 lớp:

```powershell
# Suy luận trực tiếp trên chuỗi 64 Hz liên tục (T, 14) của một subject và lưu kết quả JSON
python -m scripts.predict `
  --checkpoint runs/common_rate64_cnn_gru_window_zscore_grouped5fold_v1/20261130T175245Z_f7d2d48c/seed_42/fold_01/checkpoints/best.pt `
  --input data/processed/common_rate_64hz/S10_X.npy `
  --quality-mask data/processed/common_rate_64hz/S10_quality_mask.npy `
  --timeline --max-windows 10 --output results/sample_inference_s10.json

# Suy luận trên tệp cửa sổ .npy có sẵn dạng (C, T) hoặc (N, C, T) và xuất CSV
python -m scripts.predict `
  --checkpoint runs/common_rate64_cnn_gru_window_zscore_grouped5fold_v1/20261130T175245Z_f7d2d48c/seed_42/fold_01/checkpoints/best.pt `
  --input sample_windows.npy --output predictions.csv
```

### 5.4. Kiểm thử & TensorBoard
```powershell
# Chạy bộ kiểm thử tự động (pytest)
python -m pytest -q

# Mở TensorBoard xem quá trình huấn luyện của tất cả experiments
python -m tensorboard.main --logdir runs --port 6006
# Sau đó mở trình duyệt tại http://localhost:6006
```

---

## 6. Tài nguyên dung lượng lớn (Dataset, Checkpoints, Video Demo)

Do giới hạn dung lượng GitHub, dataset gốc (`WESAD.zip`) và các tệp dữ liệu đã xử lý (`.npy`) được chặn trong [`.gitignore`](.gitignore). Nhóm cung cấp liên kết lưu trữ ngoài (đã bật quyền xem cho giảng viên):

- **Dataset WESAD gốc (UCI)**: https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection
- **Google Drive / Hugging Face (Dataset đã tiền xử lý 64 Hz + gói Checkpoints + Video Demo)**: *(Nhóm trưởng cập nhật link tại đây trước khi nộp)*

---

## 7. Tài liệu tham khảo & Minh bạch công cụ AI

### Tài liệu tham khảo chính
1. Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., & Van Laerhoven, K. (2018). *Introducing WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection*. ICMI 2018, pp. 400–408.
2. Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library*. NeurIPS 2019.

### Minh bạch nguồn mã & công cụ AI
- Toàn bộ kiến trúc mô hình (`CNN1D`, `GRUClassifier`, `CNNGRUClassifier`, `NativeCNN1D`), pipeline tiền xử lý và giao thức đánh giá được triển khai bằng PyTorch bởi nhóm; **không** sử dụng trọng số pretrained ngoài dự án.
- Trong quá trình phát triển, nhóm có sử dụng công cụ trợ lý lập trình AI hỗ trợ rà soát mã nguồn, viết unit tests, chuẩn hóa kịch bản hậu kiểm (`verification`/`audit`) và biên tập tài liệu. Mọi quyết định khoa học, thực thi huấn luyện và xác minh số liệu từ artifacts đều do nhóm trực tiếp kiểm tra và chịu trách nhiệm.

---

## 8. Bảng thông tin thành viên & Tỷ lệ đóng góp

> *(Nhóm trưởng điền đầy đủ thông tin trước khi nộp; tổng tỷ lệ đóng góp phải bằng **100%**)*

| STT | Họ và tên | MSSV | GitHub | Vai trò / Nhiệm vụ | Công việc đã thực hiện | Tỷ lệ đóng góp (%) |
|---:|---|---|---|---|---|---:|
| 1 | *(Điền họ tên — Nhóm trưởng)* | *(MSSV)* | `@phtzone` | Nhóm trưởng | *(Cập nhật)* | *(%) * |
| 2 | *(Điền họ tên)* | *(MSSV)* | `@ntthach-hub` | Thành viên | *(Cập nhật)* | *(%) * |
| 3 | *(Điền họ tên)* | *(MSSV)* | `@bhk` | Thành viên | *(Cập nhật)* | *(%) * |
| 4 | *(Điền họ tên)* | *(MSSV)* | `@jackal-2307` | Thành viên | *(Cập nhật)* | *(%) * |
| | **Tổng cộng** | | | | | **100%** |

---

## 9. Lịch sử thử nghiệm — Nhánh 5 kênh cổ tay (E1/E2 cũ)

Phần này lưu lại hồ sơ benchmark 5 kênh cổ tay (`ACC x/y/z`, `BVP`, `EDA` tại 32 Hz, cửa sổ 30s = 960 mẫu, stride 15s = 480 mẫu, **2.136 cửa sổ hợp lệ**) để đối chiếu lịch sử; không trộn lẫn với benchmark 14 kênh ở Mục 1.

<!-- ACTUAL_RESULTS_START -->
Canonical E1 5-channel GROUP_ID: `20261108T154303Z_474b38f9`. **5/5 folds, 15 Test subjects duy nhất, 137 epochs, 5.554 mini-batches, 2.136 OOF windows.**

| Cách tổng hợp | Accuracy | Macro-F1 | Balanced Accuracy |
|---|---|---|---|
| Trung bình ± độ lệch chuẩn mẫu giữa 5 folds | 0.5072 ± 0.1117 | 0.4493 ± 0.0933 | 0.4567 ± 0.0886 |
| Pooled OOF trên 2.136 windows | 0.5066 | 0.4500 | 0.4547 |

Độ lệch chuẩn giữa folds dùng `ddof=1`. [Chi tiết E1 5 kênh](experiments/e1_cnn/README.md) · [Registry E1](experiments/e1_cnn/baseline_registry.json) · [Chi tiết E2 5 kênh](experiments/e2_gru/README.md) · [So sánh CNN–GRU 5 kênh](results/experiment_e2/20261117T075316Z_14889891/cnn_gru_comparison.md).
<!-- ACTUAL_RESULTS_END -->

---

## 10. Giới hạn hiện tại & Kế hoạch giai đoạn cuối kỳ

- **Giới hạn**: Bộ dữ liệu chỉ gồm 15 subjects trong điều kiện phòng thí nghiệm WESAD; điểm số biến thiên đáng kể giữa các subjects (SD ~`0.17–0.23`). RQ2 dùng ba seed để mô tả độ nhạy khởi tạo; cần cohort độc lập để xác nhận khả năng tổng quát hóa.
- **Kế hoạch cuối kỳ**:
  1. Hoàn thiện báo cáo RQ3 Common-rate vs Multi-rate/Multi-branch, giữ rõ giới hạn exploratory.
  2. Chuẩn hóa Native-rate CNN-1D và Native-rate CNN-GRU trên cùng GPU/runtime để loại phần chênh lệch hardware khỏi ba seed; hoàn thiện ứng dụng demo tương tác (Streamlit/Gradio) sử dụng trực tiếp [src/evaluation/inference.py](src/evaluation/inference.py).
  3. Xác nhận các kết quả RQ2 trên cohort độc lập trước khi đưa ra kết luận về khả năng tổng quát hóa.
