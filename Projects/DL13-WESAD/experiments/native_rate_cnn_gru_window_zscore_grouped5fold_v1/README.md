# CNN-GRU native-rate với Window Z-score

Phân loại Baseline, Stress và Amusement từ 14 kênh WESAD ở tần số gốc (không nội suy/resampling) kết hợp kiến trúc lai **4 nhánh Conv1D + GRU**. Giao thức giữ nguyên cửa sổ 30 giây, stride 15 giây, 2.134 cửa sổ hợp lệ và grouped subject-wise 5-fold (`9/3/3`, split seed 42, training seed 42).

- **Cấu hình:** [config.yaml](config.yaml)
- **Kiến trúc:** [src/models/native_cnn_gru.py](../../src/models/native_cnn_gru.py) (`78.491` tham số khả huấn — tương đương Common-rate E3 CNN-GRU `80.227` tham số). Bốn nhánh Conv1D trích xuất đặc trưng ở tần số gốc (`700 / 32 / 64 / 4 Hz`) và căn chỉnh chính xác bằng `AvgPool1d` tất định về **30 bước thời gian** (1 bước = 1 giây) → ghép thành `[B, 30, 128]` → 1 lớp `GRU(64)` → `Linear(64→64) + ReLU + Dropout(0.3) + Linear(64→3)`.

## Lệnh chạy (CUDA GTX 1650 trong `torch_env`)

```powershell
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
python -B -u -X utf8 -m scripts.run_native_rate --experiment experiments/native_rate_cnn_gru_window_zscore_grouped5fold_v1/config.yaml
```

## Lượt chạy chính thức

Group `20261204T133859Z_e3d3da98` hoàn tất và đã hậu kiểm **5/5 fold** trên **NVIDIA GeForce GTX 1650 (CUDA)** với 2.134 dự đoán OOF (`verification.json`: `passed`, sai số replay xác suất tối đa `0.00e+00`):

- **Test subject-mean Macro-F1 (15 người):** **`0.5351 ± 0.1980`** (tăng **`+0.1173`** so với Common-rate E3 CNN-GRU `0.4178 ± 0.1726`; tăng ở **10/15** người)
- **Pooled OOF Macro-F1 / Accuracy:** **`0.5801` / `0.6303`**
- **Test subject-mean Stress Recall:** **`0.6522 ± 0.3144`** (tăng **`+0.2399`** so với Common-rate E3 CNN-GRU `0.4123`)

### Minh chứng & báo cáo
- [Preflight](../../results/native_rate_cnn_gru_window_zscore_grouped5fold_v1/preflight/20261204T133859Z_e3d3da98/PREFLIGHT_REPORT.md) · [Kiến trúc & sơ đồ](../../results/native_rate_cnn_gru_window_zscore_grouped5fold_v1/preflight/20261204T133859Z_e3d3da98/ARCHITECTURE.md)
- [Báo cáo huấn luyện & đối chứng RQ3](../../results/native_rate_cnn_gru_window_zscore_grouped5fold_v1/20261204T133859Z_e3d3da98/comparison/training_report.md) · [Hậu kiểm](../../results/native_rate_cnn_gru_window_zscore_grouped5fold_v1/20261204T133859Z_e3d3da98/verification.json)


## Lượt training seed 43 và 44

Hai seed bổ sung đã hoàn tất 5/5 fold:

- Seed 43 — Group `20261211T095148Z_bc7e1dbe`: subject-mean Macro-F1 `0.4674 ± 0.2252`.
- Seed 44 — Group `20261211T101701Z_62775bd3`: subject-mean Macro-F1 `0.5154 ± 0.1817`.
- Tổng hợp ba seed: CNN-GRU `0.5060 ± 0.0348` Macro-F1 theo SD giữa 3 seed; CNN-1D native-rate trong cùng đợt tổng hợp đạt `0.5055 ± 0.0118`.

Kết quả đầy đủ, biểu đồ và CI bootstrap ghép cặp theo subject giữa CNN-GRU và CNN-1D: [báo cáo seed 42, 43 và 44](../../results/native_rate_cnn_gru_window_zscore_grouped5fold_v1/seeds_42_43_44/report.md). CI được tính sau khi lấy trung bình từng subject qua ba seed, rồi bootstrap 10.000 lần trên 15 subject ghép cặp; đây là kết quả exploratory trong cùng cohort và không loại bỏ khác biệt hardware/runtime.

Seed 43 và 44 chạy trên cùng RTX 4050 Laptop, PyTorch 2.6.0+cu124 và CUDA 12.4. Seed 42 trước đó chạy trên GTX 1650 cùng phiên bản PyTorch/CUDA nhưng là thiết bị khác. Vì vậy batch ba seed mô tả độ nhạy khởi tạo và là bước bổ sung ổn định, chưa phải phép so sánh hoàn toàn controlled.

## Quy trình tái chạy seed 43 và 44

From the DL13-WESAD project directory on a Windows host with a CUDA-capable
NVIDIA GPU, use a separate Python environment. The seed 42 environment is
recorded in its run's `system.json` (Python 3.11 and PyTorch 2.6.0+cu124).
For a GPU and driver that support this combination, install the dependencies
with the following commands. Ensure the history destination has room for
three copies of the project excluding raw data, caches and environments,
plus space on the training volume for new run artifacts.

```powershell
py -3.11 -m venv .venv-cuda
$gpuPython = '.venv-cuda/Scripts/python.exe'
& $gpuPython -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
& $gpuPython -m pip install -r requirements.txt -r requirements-tracking.txt
& $gpuPython -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))"
& $gpuPython -m scripts.run_native_cnn_gru_seeds --history-root 'X:/DL13-WESAD-history' --operator phtzone
```

Replace the history path with a writable folder outside the repository and
supply the actual operator. Prepare the verified WESAD files and the frozen
Common-rate cache before launching. The native runner validates the input,
checks a deterministic CUDA batch, runs the five folds, and replays
evaluation before reporting a seed as complete. The wrapper runs seed 43
first, saves the logs and a snapshot before proceeding to seed 44, and
creates the paired CNN-1D comparison after both seeds pass.

Resume on the same host with the original files, runtime and config by
passing `--seed43 GROUP_ID` and/or `--seed44 GROUP_ID` to the same command.
Get the group ID from the journal or `results/<experiment>/session_logs`.
Supply the seed 43 group when continuing after a seed 44 interruption.
