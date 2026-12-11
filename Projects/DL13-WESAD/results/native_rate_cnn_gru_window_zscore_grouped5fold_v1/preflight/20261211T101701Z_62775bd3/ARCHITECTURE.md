# CNN-GRU native-rate

78,491 tham số khả huấn. Bốn nhánh dùng trực tiếp tensor theo đồng hồ gốc. Lớp conv đầu nhánh ngực dùng stride 25 và các nhánh căn về đúng 30 bước thời gian (1 bước/giây) trước GRU. Receptive field dưới đây tính trên lý thuyết cho điểm trong feature map. Padding ở biên làm giảm số mẫu thực.

[PNG](figures/architecture.png) · [SVG](figures/architecture.svg)

## chest · 700 Hz

| Tầng | Input [C,T] | Output | Tham số | Receptive field mẫu / giây |
| --- | --- | --- | ---: | --- |
| `Conv1d(8, 28, kernel_size=(35,), stride=(25,), padding=(17,))` | [8, 21000] | [28, 840] | 7868 | 35 / 0.0500 |
| `BatchNorm1d(28, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)` | [28, 840] | [28, 840] | 56 | 35 / 0.0500 |
| `ReLU()` | [28, 840] | [28, 840] | 0 | 35 / 0.0500 |
| `MaxPool1d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)` | [28, 840] | [28, 420] | 0 | 60 / 0.0857 |
| `Conv1d(28, 56, kernel_size=(5,), stride=(1,), padding=(2,))` | [28, 420] | [56, 420] | 7896 | 260 / 0.3714 |
| `BatchNorm1d(56, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)` | [56, 420] | [56, 420] | 112 | 260 / 0.3714 |
| `ReLU()` | [56, 420] | [56, 420] | 0 | 260 / 0.3714 |
| `MaxPool1d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)` | [56, 420] | [56, 210] | 0 | 310 / 0.4429 |
| `Conv1d(56, 80, kernel_size=(3,), stride=(1,), padding=(1,))` | [56, 210] | [80, 210] | 13520 | 510 / 0.7286 |
| `BatchNorm1d(80, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)` | [80, 210] | [80, 210] | 160 | 510 / 0.7286 |
| `ReLU()` | [80, 210] | [80, 210] | 0 | 510 / 0.7286 |
| `AvgPool1d(kernel_size=(7,), stride=(7,), padding=(0,))` | [80, 210] | [80, 30] | 0 | 1110 / 1.5857 |

## wrist_acc · 32 Hz

| Tầng | Input [C,T] | Output | Tham số | Receptive field mẫu / giây |
| --- | --- | --- | ---: | --- |
| `Conv1d(3, 16, kernel_size=(3,), stride=(1,), padding=(1,))` | [3, 960] | [16, 960] | 160 | 3 / 0.0938 |
| `BatchNorm1d(16, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)` | [16, 960] | [16, 960] | 32 | 3 / 0.0938 |
| `ReLU()` | [16, 960] | [16, 960] | 0 | 3 / 0.0938 |
| `MaxPool1d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)` | [16, 960] | [16, 480] | 0 | 4 / 0.1250 |
| `Conv1d(16, 24, kernel_size=(3,), stride=(1,), padding=(1,))` | [16, 480] | [24, 480] | 1176 | 8 / 0.2500 |
| `BatchNorm1d(24, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)` | [24, 480] | [24, 480] | 48 | 8 / 0.2500 |
| `ReLU()` | [24, 480] | [24, 480] | 0 | 8 / 0.2500 |
| `MaxPool1d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)` | [24, 480] | [24, 240] | 0 | 10 / 0.3125 |
| `Conv1d(24, 16, kernel_size=(3,), stride=(1,), padding=(1,))` | [24, 240] | [16, 240] | 1168 | 18 / 0.5625 |
| `BatchNorm1d(16, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)` | [16, 240] | [16, 240] | 32 | 18 / 0.5625 |
| `ReLU()` | [16, 240] | [16, 240] | 0 | 18 / 0.5625 |
| `AvgPool1d(kernel_size=(8,), stride=(8,), padding=(0,))` | [16, 240] | [16, 30] | 0 | 46 / 1.4375 |

## wrist_bvp · 64 Hz

| Tầng | Input [C,T] | Output | Tham số | Receptive field mẫu / giây |
| --- | --- | --- | ---: | --- |
| `Conv1d(1, 16, kernel_size=(7,), stride=(1,), padding=(3,))` | [1, 1920] | [16, 1920] | 128 | 7 / 0.1094 |
| `BatchNorm1d(16, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)` | [16, 1920] | [16, 1920] | 32 | 7 / 0.1094 |
| `ReLU()` | [16, 1920] | [16, 1920] | 0 | 7 / 0.1094 |
| `MaxPool1d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)` | [16, 1920] | [16, 960] | 0 | 8 / 0.1250 |
| `Conv1d(16, 24, kernel_size=(5,), stride=(1,), padding=(2,))` | [16, 960] | [24, 960] | 1944 | 16 / 0.2500 |
| `BatchNorm1d(24, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)` | [24, 960] | [24, 960] | 48 | 16 / 0.2500 |
| `ReLU()` | [24, 960] | [24, 960] | 0 | 16 / 0.2500 |
| `MaxPool1d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)` | [24, 960] | [24, 480] | 0 | 18 / 0.2812 |
| `Conv1d(24, 24, kernel_size=(3,), stride=(1,), padding=(1,))` | [24, 480] | [24, 480] | 1752 | 26 / 0.4062 |
| `BatchNorm1d(24, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)` | [24, 480] | [24, 480] | 48 | 26 / 0.4062 |
| `ReLU()` | [24, 480] | [24, 480] | 0 | 26 / 0.4062 |
| `AvgPool1d(kernel_size=(16,), stride=(16,), padding=(0,))` | [24, 480] | [24, 30] | 0 | 86 / 1.3438 |

## wrist_slow · 4 Hz

| Tầng | Input [C,T] | Output | Tham số | Receptive field mẫu / giây |
| --- | --- | --- | ---: | --- |
| `Conv1d(2, 8, kernel_size=(3,), stride=(1,), padding=(1,))` | [2, 120] | [8, 120] | 56 | 3 / 0.7500 |
| `BatchNorm1d(8, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)` | [8, 120] | [8, 120] | 16 | 3 / 0.7500 |
| `ReLU()` | [8, 120] | [8, 120] | 0 | 3 / 0.7500 |
| `MaxPool1d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)` | [8, 120] | [8, 60] | 0 | 4 / 1.0000 |
| `Conv1d(8, 12, kernel_size=(3,), stride=(1,), padding=(1,))` | [8, 60] | [12, 60] | 300 | 8 / 2.0000 |
| `BatchNorm1d(12, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)` | [12, 60] | [12, 60] | 24 | 8 / 2.0000 |
| `ReLU()` | [12, 60] | [12, 60] | 0 | 8 / 2.0000 |
| `MaxPool1d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)` | [12, 60] | [12, 30] | 0 | 10 / 2.5000 |
| `Conv1d(12, 8, kernel_size=(3,), stride=(1,), padding=(1,))` | [12, 30] | [8, 30] | 296 | 18 / 4.5000 |
| `BatchNorm1d(8, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True)` | [8, 30] | [8, 30] | 16 | 18 / 4.5000 |
| `ReLU()` | [8, 30] | [8, 30] | 0 | 18 / 4.5000 |

## Fusion, GRU và chi phí

Ghép bốn chuỗi đặc trưng về tensor `[B, 128, 30]`, chuyển vị `[B, 30, 128]` đưa vào 1 lớp GRU một chiều (64 hidden units), sau đó lấy trạng thái cuối qua `Linear(64→64) + ReLU + Dropout(0.3) + Linear(64→3)`. Weighted cross-entropy nhận logits.

Common-rate E3 CNN-GRU dùng một nhánh Conv1D (480 bước) + GRU 64 với 80.227 tham số. Khác biệt kiến trúc, stride và căn chỉnh chuỗi là một phần của đối chứng.

Batch 32 có 21.12 MiB tensor đầu vào. Thiết bị preflight: `cuda`. Peak working set: 2043604992 byte.
