import numpy as np
import pytest

from scripts.summarize_native_cnn_gru_seeds import (
    METRICS,
    paired_subject_bootstrap_ci,
    paired_subject_mean_comparison,
)


def _subject_metrics(value):
    return {metric: value for metric in METRICS}


def test_native_paired_subject_bootstrap_ci_is_reproducible():
    differences = np.asarray([-0.10, -0.02, 0.03, 0.08, 0.12])

    first = paired_subject_bootstrap_ci(differences, resamples=2000, seed=7)
    second = paired_subject_bootstrap_ci(differences, resamples=2000, seed=7)

    assert first == second
    assert first[0] <= differences.mean() <= first[1]


def test_native_comparison_pairs_subject_seed_means():
    deltas = {'S2': -0.1, 'S3': 0.0, 'S4': 0.2}
    cnn_by_seed = {
        seed: {subject: _subject_metrics(0.4) for subject in deltas}
        for seed in (42, 43, 44)
    }
    gru_by_seed = {
        seed: {
            subject: _subject_metrics(0.4 + delta + (seed - 43) * 0.01)
            for subject, delta in deltas.items()
        }
        for seed in (42, 43, 44)
    }

    subject_rows, summary_rows = paired_subject_mean_comparison(cnn_by_seed, gru_by_seed)
    macro_f1_subjects = [row for row in subject_rows if row['metric'] == 'macro_f1']
    macro_f1_summary = next(row for row in summary_rows if row['metric'] == 'macro_f1')

    assert len(subject_rows) == len(deltas) * len(METRICS)
    observed_deltas = {row['subject_id']: row['delta_cnn_gru_minus_cnn1d'] for row in macro_f1_subjects}
    for subject, delta in deltas.items():
        assert observed_deltas[subject] == pytest.approx(delta)
    assert macro_f1_summary['mean_delta_cnn_gru_minus_cnn1d'] == pytest.approx(np.mean(list(deltas.values())))
    assert (
        macro_f1_summary['cnn_gru_wins'],
        macro_f1_summary['ties'],
        macro_f1_summary['cnn1d_wins'],
    ) == (1, 1, 1)


def test_native_comparison_rejects_misaligned_subjects():
    cnn_by_seed = {
        42: {'S2': _subject_metrics(0.4), 'S3': _subject_metrics(0.5)},
        43: {'S2': _subject_metrics(0.4), 'S3': _subject_metrics(0.5)},
    }
    gru_by_seed = {
        42: {'S2': _subject_metrics(0.4), 'S4': _subject_metrics(0.5)},
        43: {'S2': _subject_metrics(0.4), 'S4': _subject_metrics(0.5)},
    }

    with pytest.raises(ValueError, match='same subjects'):
        paired_subject_mean_comparison(cnn_by_seed, gru_by_seed)
