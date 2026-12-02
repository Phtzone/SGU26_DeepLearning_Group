import pytest

from scripts.compare_matched_architectures import summarize_rows


def test_paired_summary_uses_subject_deltas_and_counts_directions():
    rows = [
        {'challenger_model': 'CNN-GRU', 'baseline_model': 'CNN', 'subject_id': 'S2',
         'delta_macro_f1': 0.2},
        {'challenger_model': 'CNN-GRU', 'baseline_model': 'CNN', 'subject_id': 'S3',
         'delta_macro_f1': 0.0},
        {'challenger_model': 'CNN-GRU', 'baseline_model': 'CNN', 'subject_id': 'S4',
         'delta_macro_f1': -0.1},
    ]

    [summary] = summarize_rows(rows, ['challenger_model', 'baseline_model'], 'delta_macro_f1')

    assert summary['mean_delta'] == pytest.approx(0.1 / 3)
    assert summary['sd_across_subjects'] == pytest.approx(0.152752523)
    assert (summary['wins'], summary['ties'], summary['losses'], summary['n_subjects']) == (1, 1, 1, 3)
