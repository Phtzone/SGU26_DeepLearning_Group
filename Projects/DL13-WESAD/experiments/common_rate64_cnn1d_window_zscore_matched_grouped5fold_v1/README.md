# Matched-preprocessing Common-rate CNN-1D

This is a separate follow-up benchmark run, not a change to the completed E1, E2, or E3 experiments. Its purpose is to compare the three architectures with the same input preprocessing.

## Frozen protocol

- Use the same Common-rate 14-channel windows, grouped 5-fold subject split, split seed 42, window IDs, labels, and intervals as E1/E2/E3.
- Apply E3's per-window z-score to the same ten oscillatory channels, then fit the channel scaler on Train windows only in each fold. Validation and Test use only that fold's Train-fitted scaler.
- Preserve the canonical CNN architecture and training/selection settings. The only intended scientific changes from the canonical CNN are the preprocessing policy and training seeds.
- Train with seeds 42-47, matching the six E3 seeds and the companion GRU follow-up. No Test result is used to tune parameters or select runs.
- The reference gate checks the original data, split, labels, intervals, and shared training settings before training. Seed variation is explicitly allowed; preprocessing differs by design and is recorded here.

## Run and verify

```powershell
python -m scripts.run_grouped_cv --experiment experiments/common_rate64_cnn1d_window_zscore_matched_grouped5fold_v1/config.yaml --dry-run
python -m scripts.run_grouped_cv --experiment experiments/common_rate64_cnn1d_window_zscore_matched_grouped5fold_v1/config.yaml
python -m scripts.verify_common_rate --group-id GROUP_ID
```

This reuses the already inspected 15-subject cohort and is exploratory, not independent confirmation. Keep its artifacts separate from the canonical CNN run. See the [companion GRU experiment](../common_rate64_gru_window_zscore_matched_grouped5fold_v1/README.md) and [E3 protocol/results](../e3_cnn_gru/README.md).

After both follow-up groups pass verification, produce the paired comparison:

```powershell
python -m scripts.compare_matched_architectures --cnn-group-id 20261201T125826Z_45215396 --gru-group-id 20261201T125824Z_bc4f6900 --e3-seed42-group-id 20261130T175245Z_f7d2d48c --e3-seeds43-47-group-id 20261201T045021Z_seed43_47 --output results\comparison_common_rate64_matched_preprocessing\20261201
```
