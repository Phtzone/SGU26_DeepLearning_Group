# E3 training-seed sensitivity (seeds 42-47)

All six runs use the frozen E3 model, preprocessing, data, subject folds, training settings, and Validation checkpoint selection. Seed 42 is the original completed group; seeds 43-47 are the new five-seed group. No settings were tuned from Test results.

## Verification and alignment

- Seed 42: all 5 folds passed `scripts.verify_common_rate`.
- Seeds 43-47: all 25 folds passed; 10,670 OOF predictions, 50 checkpoints, 75 TensorBoard files, and 634 generated figures verified.
- Same verified dataset fingerprint and split checksum across both groups. Each seed has 2,134 OOF windows; subject, fold, label, and interval identities match across all six seeds.
- Saved subject metrics were recomputed from OOF predictions and matched the run exports and summaries.

## Results by training seed

Each subject-level mean is an equal-weight average over 15 subjects; its +/- SD describes variation across subjects within that seed. The pooled OOF columns aggregate all windows and are not the same metric aggregation.

| Seed | Subject Macro-F1 (mean +/- SD) | Subject Balanced Accuracy (mean +/- SD) | Subject Accuracy (mean +/- SD) | Mean subject recall B/S/A | Pooled OOF Macro-F1 | Pooled OOF Accuracy |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.4178 +/- 0.1726 | 0.4727 +/- 0.1567 | 0.5726 +/- 0.1686 | 0.7622 / 0.4123 / 0.2435 | 0.4779 | 0.5722 |
| 43 | 0.4213 +/- 0.2142 | 0.4858 +/- 0.1898 | 0.5397 +/- 0.2056 | 0.6268 / 0.4886 / 0.3420 | 0.4817 | 0.5389 |
| 44 | 0.3740 +/- 0.1728 | 0.4661 +/- 0.1524 | 0.5436 +/- 0.1908 | 0.7045 / 0.3895 / 0.3043 | 0.4658 | 0.5431 |
| 45 | 0.4269 +/- 0.1821 | 0.5047 +/- 0.1625 | 0.5705 +/- 0.1620 | 0.6872 / 0.4906 / 0.3362 | 0.5011 | 0.5703 |
| 46 | 0.4178 +/- 0.1704 | 0.5091 +/- 0.1495 | 0.5455 +/- 0.1680 | 0.5976 / 0.5298 / 0.4000 | 0.5007 | 0.5455 |
| 47 | 0.4281 +/- 0.2026 | 0.4884 +/- 0.1702 | 0.5713 +/- 0.1988 | 0.7064 / 0.4921 / 0.2667 | 0.4917 | 0.5708 |

## Variation across the six seeds

Mean +/- sample SD here is computed over the six per-seed metric means (n=6), not over folds or subjects. Ranges are shown to make the seed-to-seed spread explicit.

| Metric | Mean across seed means +/- SD | Range |
|---|---:|---:|
| Subject Macro-F1 | 0.4143 +/- 0.0202 | 0.3740 to 0.4281 |
| Subject Balanced Accuracy | 0.4878 +/- 0.0170 | 0.4661 to 0.5091 |
| Subject Accuracy | 0.5572 +/- 0.0158 | 0.5397 to 0.5726 |
| Mean subject baseline recall | 0.6808 +/- 0.0595 | 0.5976 to 0.7622 |
| Mean subject stress recall | 0.4671 +/- 0.0540 | 0.3895 to 0.5298 |
| Mean subject amusement recall | 0.3155 +/- 0.0565 | 0.2435 to 0.4000 |
| Pooled OOF Macro-F1 | 0.4865 +/- 0.0139 | 0.4658 to 0.5011 |
| Pooled OOF Accuracy | 0.5568 +/- 0.0158 | 0.5389 to 0.5722 |

Mean within-subject SD across the six seed results:

| Metric | Mean within-subject SD |
|---|---:|
| Macro-F1 | 0.0836 |
| Balanced Accuracy | 0.0725 |
| Accuracy | 0.0872 |
| Baseline recall | 0.1511 |
| Stress recall | 0.1387 |
| Amusement recall | 0.1238 |

## Interpretation and limits

- Per-seed subject Macro-F1 means are relatively close (0.3740-0.4281; sample SD 0.0202), while individual subject scores remain seed-sensitive: the average within-subject SD is 0.0836.
- E3 had a higher average subject Macro-F1 than the single-seed CNN/GRU runs in the previous comparison, but this multi-seed repeat does not remove E3's preprocessing difference or establish an architecture-only effect.
- All runs share the same 15-person cohort. These repeats measure optimization/initialization sensitivity, not generalization to independent people or sites. Do not select or tune a model from these Test scores.

## Artifacts

- Per-seed metrics: `seed_metrics.csv`.
- Per-subject metrics for every seed, including all three class recalls: `seed_subject_metrics.csv`.
- Machine-readable verification and aggregate data: `seed_sensitivity_summary.json`.
- Five-seed run: [verification.json](verification.json), [summary.json](summary.json). Original seed-42 E3: `../../common_rate64_cnn_gru_window_zscore_grouped5fold_v1/20261130T175245Z_f7d2d48c/verification.json`.
