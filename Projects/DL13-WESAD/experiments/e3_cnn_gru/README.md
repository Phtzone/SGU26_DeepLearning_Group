# E3 — Common-rate CNN-GRU with window z-score

E3 continues the active 14-channel Common-rate protocol used by the consolidated CNN and GRU experiments. It is not the historical 5-channel wrist-only E3 plan and does not use native-rate inputs.

## Frozen design

- 15 WESAD subjects, grouped subject-wise 5-fold split, seed 42, 9 Train / 3 Validation / 3 Test subjects per fold.
- Common-rate input: 14 channels at 64 Hz; 30-second windows with 15-second stride; all 2,134 valid windows.
- Window z-score each window over time for the 10 oscillatory channels (ACC, ECG, EMG, respiration, BVP). Preserve EDA and temperature values before fitting the per-channel population scaler on transformed Train windows only. Apply that fold's scaler to Train, Validation, and Test.
- CNN front end matches the common CNN's three Conv1D blocks (32, 64, 128 filters, two pooling stages) without global average pooling. The resulting 480-step sequence with 128 features feeds a one-layer unidirectional 64-unit GRU. The final state is classified by Linear 64→64, ReLU, Dropout 0.3, Linear 64→3.
- Keep the Common-rate CNN protocol's optimizer, loss, batch size, epoch limit, early stopping, and subject-mean Validation Macro-F1 checkpoint selection. Test is evaluated only after selection.

The E3 YAML references the canonical Common-rate CNN run. The runner must verify source windows, labels, intervals, subject roster, split, and shared training/selection settings before training.

## Completed run

- Group: `20261130T175245Z_f7d2d48c`; seed 42; all five folds completed.
- The primary result, subject-level macro-F1 averaged over 15 held-out subjects, was **0.4178 ± 0.1726** (mean ± standard deviation across subjects).
- Pooled out-of-fold metrics across 2,134 windows: macro-F1 **0.4779**, balanced accuracy **0.4714**, accuracy **0.5722**, and stress recall **0.4107**.
- Post-run verification passed for all folds, Train-only normalization, validation checkpoint selection, 10 checkpoints, 15 TensorBoard files, and generated figures. See [verification evidence](../../results/common_rate64_cnn_gru_window_zscore_grouped5fold_v1/20261130T175245Z_f7d2d48c/verification.json) and [summary metrics](../../results/common_rate64_cnn_gru_window_zscore_grouped5fold_v1/20261130T175245Z_f7d2d48c/summary.json).
- The run is exploratory on this cohort; its Test/OOF results must not be used to tune this configuration.
- Five additional frozen training seeds (43-47) completed and passed verification. Across seeds 42-47, subject-level Macro-F1 means averaged **0.4143 ± 0.0202** (sample SD across six seed means; range **0.3740-0.4281**). See the [seed-sensitivity report](../e3_cnn_gru_seed_sensitivity/README.md) and [detailed summary](../../results/common_rate64_cnn_gru_window_zscore_grouped5fold_seed_sensitivity_v1/20261201T045021Z_seed43_47/seed_sensitivity_summary.md).

## Implementation checks

The model, Common-rate configuration validation, and Train-only window-z-score/scaler path are integrated. Focused checks:

```powershell
python -m pytest -q tests/test_cnn_gru.py tests/test_window_preprocessing.py tests/test_gru.py tests/test_reference_check.py
```

To repeat the experiment, rebuild/verify the Common-rate cache and run a new group:

```powershell
python -m scripts.run_grouped_cv --experiment experiments/e3_cnn_gru/config.yaml --dry-run
```

Use a new GROUP_ID for a complete five-fold run. Do not use the already inspected Test results to adjust preprocessing, architecture, or hyperparameters. The current run is not independent confirmation.
