# E3 CNN-GRU seed sensitivity

This follow-up repeats the completed E3 protocol with five additional training seeds: 43-47. It is intended to estimate sensitivity to model initialization and training randomness, not to provide an independent subject cohort or a basis for Test-driven tuning.

The model, Common-rate inputs, window-z-score preprocessing, fixed grouped subject-wise folds (split seed 42), optimizer, training budget, and Validation checkpoint-selection rule are held constant with E3. The only intentional protocol difference from the seed-42 reference is the list of training seeds. The reference gate explicitly permits this seed-list difference and continues to require exact matches for all other training settings, the data, split, and selection protocol.

## Completed run

- Group `20261201T045021Z_seed43_47`; all 25 folds completed and passed verification.
- Across seeds 42-47, the mean of the six subject-level Macro-F1 means was **0.4143** (sample SD across seed means **0.0202**, range **0.3740-0.4281**). This SD is across six training seeds, not across subjects.
- Results, per-subject class recalls, and interpretation limits are in the [seed-sensitivity summary](../../results/common_rate64_cnn_gru_window_zscore_grouped5fold_seed_sensitivity_v1/20261201T045021Z_seed43_47/seed_sensitivity_summary.md). The new seeds' [verification evidence](../../results/common_rate64_cnn_gru_window_zscore_grouped5fold_seed_sensitivity_v1/20261201T045021Z_seed43_47/verification.json) records 25 verified folds, 10,670 OOF predictions, 50 checkpoints, and 75 TensorBoard files.
- The original seed-42 run is documented in [E3](../e3_cnn_gru/README.md). These repeats use the same 15 subjects and do not provide independent-cohort validation.

## Run

Preflight without training:

```powershell
python -m scripts.run_grouped_cv --experiment experiments/e3_cnn_gru_seed_sensitivity/config.yaml --dry-run
```

After confirming the preflight, run the complete five-fold CV for each seed:

```powershell
python -m scripts.run_grouped_cv --experiment experiments/e3_cnn_gru_seed_sensitivity/config.yaml
```

Expected workload for a new reproduction: 25 folds. Results are written to the experiment-specific `runs/` and `results/` directories and must be verified before interpretation.
