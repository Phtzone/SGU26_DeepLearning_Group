# Native-rate CNN-GRU seeds 42, 43, 44

| Model | Metric | Seed 42 | Seed 43 | Seed 44 | Mean | SD across seeds |
|---|---|---:|---:|---:|---:|---:|
| CNN-1D | macro_f1 | 0.4972 | 0.5003 | 0.5190 | 0.5055 | 0.0118 |
| CNN-1D | balanced_accuracy | 0.5610 | 0.5656 | 0.5681 | 0.5649 | 0.0036 |
| CNN-1D | accuracy | 0.6036 | 0.6045 | 0.6274 | 0.6118 | 0.0135 |
| CNN-1D | stress_recall | 0.6916 | 0.6471 | 0.6493 | 0.6627 | 0.0251 |
| CNN-GRU | macro_f1 | 0.5351 | 0.4674 | 0.5154 | 0.5060 | 0.0348 |
| CNN-GRU | balanced_accuracy | 0.5924 | 0.5144 | 0.5668 | 0.5579 | 0.0398 |
| CNN-GRU | accuracy | 0.6309 | 0.5809 | 0.6239 | 0.6119 | 0.0271 |
| CNN-GRU | stress_recall | 0.6522 | 0.5721 | 0.6798 | 0.6347 | 0.0559 |

Each seed uses 15 subjects and 2,134 aligned OOF windows. The SD column uses sample SD of three seed means (ddof=1). These seeds reuse the same cohort.

## Paired subject-level comparison: CNN-GRU vs CNN-1D

For each subject, metrics are averaged over seeds 42–44 within each architecture; the paired difference is CNN-GRU minus CNN-1D. The 95% percentile interval resamples the 15 paired subjects 10,000 times (seed 20261211). Seeds and folds are not treated as independent subjects.

| Metric | Mean paired Δ | 95% bootstrap CI | Subjects | CNN-GRU wins | Ties | CNN-1D wins |
|---|---:|---:|---:|---:|---:|---:|
| macro_f1 | +0.0004 | [-0.0535, +0.0493] | 15 | 7 | 0 | 8 |
| balanced_accuracy | -0.0071 | [-0.0549, +0.0382] | 15 | 8 | 1 | 6 |
| accuracy | +0.0000 | [-0.0498, +0.0455] | 15 | 7 | 1 | 7 |
| stress_recall | -0.0280 | [-0.1704, +0.1058] | 15 | 6 | 2 | 7 |

This is an exploratory within-cohort comparison, not independent validation. Native-rate runs differ in hardware/runtime across some seeds, so the interval does not remove those environmental confounders or establish generalization.

![Paired Native-rate subject Macro-F1 differences](paired_subject_macro_f1.png)

Devices and software are recorded per group in [summary.json](summary.json). Results are descriptive and hardware differences prevent a controlled runtime comparison.

[Per-seed paired subject metrics](paired_subject_metrics.csv) · [Subject means across seeds and metrics](paired_subject_mean_metrics.csv) · [Paired comparison summary](paired_comparison.csv)

![Metrics by training seed](seed_metrics.png)
