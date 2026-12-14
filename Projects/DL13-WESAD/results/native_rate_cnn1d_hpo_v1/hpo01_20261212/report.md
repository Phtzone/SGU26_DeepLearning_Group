# HPO-01 | Native CNN-1D

## Chương 4 — Phương pháp
TPE 12 trial/fold, seed 42. Chọn Macro-F1 trung bình theo người trên Validation, sau đó xét loss thấp hơn. Giữ nguyên chia 9/3/3. Hai nhóm dùng seed 42–44 trên cùng GPU.

## Chương 5 — Kết quả

|Metric|Baseline ± SD|Tuned ± SD|Δ [CI 95%]|Tăng/Hòa/Giảm|
|---|---|---|---|---|
|macro_f1|0.5065 ± 0.0235|0.4748 ± 0.0281|-0.0316 [-0.0892, +0.0231]|6/0/9|
|stress_recall|0.6704 ± 0.0439|0.6031 ± 0.0784|-0.0672 [-0.1669, +0.0368]|5/2/8|
|balanced_accuracy|0.5755 ± 0.0171|0.5417 ± 0.0375|-0.0338 [-0.0777, +0.0076]|6/0/9|
|accuracy|0.5959 ± 0.0313|0.5971 ± 0.0371|+0.0011 [-0.0483, +0.0501]|7/0/8|

SD giữa ba seed. Bootstrap ghép cặp 10.000 lần trên 15 người sau khi lấy trung bình qua seed. CI chứa 0 chưa cho thấy hướng thay đổi rõ ràng. Cùng cohort đã được xem trước. Độ quan trọng siêu tham số chỉ mang tính thăm dò. Ma trận nhầm lẫn gộp ba seed.

Thời gian train các trial hoàn tất (giây) 16354.092656599976
- baseline — 795.9 s, peak VRAM 167.4 MiB
- tuned — 2712.6 s, peak VRAM 167.4 MiB
