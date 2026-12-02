# Common-rate E1/E2/E3 saved-run comparison

As-of 2026-12-01. Descriptive comparison only; no training was performed. This original snapshot uses E3 seed 42. For the six-seed E3 paired analysis, see the [multi-seed addendum](multiseed_addendum/comparison_report.md).

## Comparability audit

- All three runs passed their saved verifier reports and completed 5/5 folds.
- Same dataset fingerprint: `9f2f09b7aee2ec94134a4734d7b9a1382e03936a49ecb9e8c5952e3b92760772`.
- Same grouped 5-fold split checksum: `239949dfebabd802091d14a4494d2216aee9809b0e2993dacdbdfbcdc7133f2c`; training seed 42.
- All 2,134 OOF windows align across models by window ID, subject, fold, label, and interval. Subject metrics reproduced exactly from OOF predictions and matched each run CSV/summary.
- Shared data settings, training settings, and Validation selection settings match. E3 additionally uses window z-score on 10 oscillatory channels; E1/E2 do not. Therefore E3 vs E1/E2 is not an architecture-only comparison.
- The archived source snapshots have different file counts (CNN 61, GRU 72, CNN-GRU 102); this is a comparison of the saved, separately captured runs, not a claim that their complete source trees are identical.

| Model | Group | Subject Macro-F1 (mean +/- SD) | Subject Balanced Accuracy (mean +/- SD) | Subject Accuracy (mean +/- SD) | Mean subject stress recall | Pooled OOF Macro-F1 | Pooled OOF accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| CNN | `20261123T072126Z_2c81daac` | 0.2962 +/- 0.1467 | 0.3858 +/- 0.1365 | 0.4325 +/- 0.1733 | 0.3783 | 0.3866 | 0.4311 |
| GRU | `20261124T100241Z_204cb671` | 0.2864 +/- 0.1913 | 0.3609 +/- 0.1890 | 0.4031 +/- 0.2279 | 0.3477 | 0.3614 | 0.4021 |
| CNN-GRU | `20261130T175245Z_f7d2d48c` | 0.4178 +/- 0.1726 | 0.4727 +/- 0.1567 | 0.5726 +/- 0.1686 | 0.4123 | 0.4779 | 0.5722 |

Subject-level SD is sample SD across 15 people. Pooled OOF metrics combine all windows and are not the same estimand as the equal-subject mean.

### Mean per-class recall across subjects

| Model | Baseline recall | Stress recall | Amusement recall |
|---|---:|---:|---:|
| CNN | 0.5123 | 0.3783 | 0.2667 |
| GRU | 0.4772 | 0.3477 | 0.2580 |
| CNN-GRU | 0.7622 | 0.4123 | 0.2435 |

## Paired subject differences

Each delta is challenger minus baseline, computed within subject and summarized as mean +/- sample SD across 15 paired subjects. Wins/ties/losses count positive/zero/negative differences; comparisons are descriptive, with no significance tests.

| Comparison | Metric | Mean paired delta +/- SD | Wins / ties / losses |
|---|---|---:|---:|
| GRU minus CNN | macro_f1 | -0.0097 +/- 0.1564 | 5 / 2 / 8 |
| GRU minus CNN | balanced_accuracy | -0.0248 +/- 0.1276 | 6 / 3 / 6 |
| GRU minus CNN | accuracy | -0.0294 +/- 0.1932 | 6 / 3 / 6 |
| GRU minus CNN | recall_baseline | -0.0351 +/- 0.3576 | 3 / 7 / 5 |
| GRU minus CNN | recall_stress | -0.0307 +/- 0.1962 | 5 / 6 / 4 |
| GRU minus CNN | recall_amusement | -0.0087 +/- 0.3009 | 2 / 10 / 3 |
| CNN-GRU minus CNN | macro_f1 | +0.1216 +/- 0.1708 | 11 / 1 / 3 |
| CNN-GRU minus CNN | balanced_accuracy | +0.0869 +/- 0.1680 | 9 / 3 / 3 |
| CNN-GRU minus CNN | accuracy | +0.1401 +/- 0.1498 | 11 / 3 / 1 |
| CNN-GRU minus CNN | recall_baseline | +0.2499 +/- 0.2948 | 10 / 3 / 2 |
| CNN-GRU minus CNN | recall_stress | +0.0340 +/- 0.4244 | 4 / 6 / 5 |
| CNN-GRU minus CNN | recall_amusement | -0.0232 +/- 0.3139 | 4 / 8 / 3 |
| CNN-GRU minus GRU | macro_f1 | +0.1314 +/- 0.2606 | 9 / 1 / 5 |
| CNN-GRU minus GRU | balanced_accuracy | +0.1117 +/- 0.2490 | 10 / 1 / 4 |
| CNN-GRU minus GRU | accuracy | +0.1695 +/- 0.2452 | 11 / 1 / 3 |
| CNN-GRU minus GRU | recall_baseline | +0.2850 +/- 0.3432 | 10 / 4 / 1 |
| CNN-GRU minus GRU | recall_stress | +0.0647 +/- 0.3985 | 5 / 5 / 5 |
| CNN-GRU minus GRU | recall_amusement | -0.0145 +/- 0.4140 | 4 / 6 / 5 |

## Interpretation and limits

- CNN-GRU has the highest observed subject-level Macro-F1 in these saved runs. Against CNN, its paired subject Macro-F1 difference is positive for 11 subjects, tied for 1, and negative for 3.
- CNN-GRU's mean per-subject amusement recall (0.2435) is lower than CNN (0.2667) and GRU (0.2580); the Macro-F1 gain is not a gain in every class.
- This result does not isolate a CNN-GRU architecture effect because E3 also changes normalization. Each model has only one training seed, and all models use the same 15-person cohort; treat this as exploratory.
- Do not tune from these Test results. A frozen multi-seed E3 repeat can estimate seed sensitivity, but independent subjects/data are needed for stronger confirmation.

## Source artifacts

- CNN: `results/common_rate64_cnn1d_grouped5fold_v1/20261123T072126Z_2c81daac/summary.json`, `subject_metrics.csv`, `oof_predictions.csv`, `verification.json`.
- GRU: `results/common_rate64_gru_grouped5fold_v1/20261124T100241Z_204cb671/summary.json`, `subject_metrics.csv`, `oof_predictions.csv`, `verification.json`.
- CNN-GRU: `results/common_rate64_cnn_gru_window_zscore_grouped5fold_v1/20261130T175245Z_f7d2d48c/summary.json`, `subject_metrics.csv`, `oof_predictions.csv`, `verification.json`.

- Paired per-subject metrics: `paired_subject_metrics.csv`.
- Pairwise summaries including per-class recalls: `paired_differences.csv`.
- Machine-readable audit and aggregate metrics: `comparison_summary.json`.
