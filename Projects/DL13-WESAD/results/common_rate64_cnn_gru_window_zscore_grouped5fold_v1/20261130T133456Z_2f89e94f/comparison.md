# CNN-GRU common-rate 64 Hz

Group `20261130T133456Z_2f89e94f`, seed 42, 5 folds, 15 subjects.

| Model | Test subject Macro-F1 (mean ± SD) | E3 higher / lower / tied |
|---|---:|---:|
| E3 | 0.4224 ± 0.1995 | — |
| CNN | 0.3964 ± 0.2293 | 7 / 7 / 1 |
| GRU | 0.3567 ± 0.1638 | 11 / 3 / 1 |

Checkpoint selection used Validation subject-mean Macro-F1. One training seed.
[Subject comparisons](paired_subject_metrics.csv) · [OOF and pooled metrics](summary.json)
