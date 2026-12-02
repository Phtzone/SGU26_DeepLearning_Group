# Paired E1/E2 vs six-seed E3 comparison

Updated 2026-12-01 using saved OOF predictions only. No training was performed for this analysis. All differences are descriptive; no p-values or claims of statistical significance are reported.

## Comparability audit

- All runs passed their saved verifier reports. Dataset fingerprint and split checksum match across CNN, GRU, and E3.
- For each of the 15 subjects, all 2,134 windows per seed match by window ID, fold, label, and interval across models and E3 seeds.
- E3 seeds: 42-47; CNN and GRU each have only seed 42. E3 uses per-window z-score on 10 oscillatory channels; the CNN/GRU baselines do not. Therefore this does not isolate architecture effects.
- Each E3 seed is paired to the same fixed CNN/GRU baseline predictions. Seed repetitions are not independent test cohorts; the 90 subject-seed observations must not be treated as 90 independent people.

## Paired subject-level Macro-F1 by E3 seed

Each cell is mean paired difference (E3 minus baseline) +/- sample SD of the 15 subject-level differences. Wins/ties/losses count subjects with a positive/zero/negative difference.

| E3 seed | vs CNN: delta +/- SD (W/T/L) | vs GRU: delta +/- SD (W/T/L) |
|---:|---:|---:|
| 42 | +0.1216 +/- 0.1708 (11/1/3) | +0.1314 +/- 0.2606 (9/1/5) |
| 43 | +0.1251 +/- 0.1726 (10/1/4) | +0.1349 +/- 0.2752 (10/1/4) |
| 44 | +0.0778 +/- 0.1346 (11/1/3) | +0.0876 +/- 0.1735 (11/0/4) |
| 45 | +0.1307 +/- 0.1785 (11/2/2) | +0.1405 +/- 0.2644 (9/1/5) |
| 46 | +0.1216 +/- 0.1457 (10/2/3) | +0.1314 +/- 0.2152 (10/1/4) |
| 47 | +0.1319 +/- 0.1667 (12/1/2) | +0.1417 +/- 0.2460 (11/0/4) |

## Paired metric and class-recall differences averaged over six E3 seeds

For each subject, E3 recall was first averaged over six seeds, then differenced from that subject's single-seed CNN or GRU result. The table summarizes those 15 subject-level differences.

| Baseline | Metric | Mean paired delta +/- SD across subjects | Wins / ties / losses |
|---|---|---:|---:|
| CNN | macro_f1 | +0.1181 +/- 0.1357 | 14 / 0 / 1 |
| CNN | balanced_accuracy | +0.1020 +/- 0.1423 | 11 / 2 / 2 |
| CNN | accuracy | +0.1247 +/- 0.1203 | 12 / 2 / 1 |
| CNN | recall_baseline | +0.1684 +/- 0.2937 | 10 / 2 / 3 |
| CNN | recall_stress | +0.0888 +/- 0.3984 | 6 / 2 / 7 |
| CNN | recall_amusement | +0.0488 +/- 0.4013 | 6 / 4 / 5 |
| GRU | macro_f1 | +0.1279 +/- 0.2248 | 10 / 0 / 5 |
| GRU | balanced_accuracy | +0.1268 +/- 0.2126 | 10 / 1 / 4 |
| GRU | accuracy | +0.1541 +/- 0.1960 | 10 / 1 / 4 |
| GRU | recall_baseline | +0.2036 +/- 0.2708 | 10 / 2 / 3 |
| GRU | recall_stress | +0.1195 +/- 0.3589 | 7 / 2 / 6 |
| GRU | recall_amusement | +0.0575 +/- 0.3505 | 6 / 3 / 6 |

## Conclusion and limits

- E3 mean subject-level Macro-F1 across seeds 42-47 is 0.4143 +/- 0.0202 across seed means (range 0.3740-0.4281). This describes E3 seed sensitivity on this cohort, not uncertainty over new subjects.
- Paired comparisons show how E3 differs from the saved CNN/GRU predictions across the same people; interpretation is limited by the single seed for each baseline and E3's added window-z-score preprocessing.
- Do not tune from these Test results. A causal architecture comparison would require a separately prespecified protocol with matched preprocessing and multiple seeds for every architecture; independent subjects are needed for external confirmation.

## Data files

- Per-seed and per-subject paired deltas: `paired_subject_seed_deltas.csv`.
- Per-seed paired summaries: `paired_delta_by_seed.csv`.
- E3 per-subject means across seeds and deltas: `paired_subject_mean_over_seeds.csv`.
- Aggregate paired differences: `mean_seed_paired_summary.csv`.
- Machine-readable comparability audit: `comparison_summary.json`.
