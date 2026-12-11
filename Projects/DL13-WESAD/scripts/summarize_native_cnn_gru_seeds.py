"""Aggregate verified native CNN-GRU runs and pair them with native CNN-1D."""
import argparse
from copy import deepcopy
from statistics import mean, stdev

from scripts.report_native_cnn_gru import breakdown, plt
from scripts.summarize_native_cnn_seeds import GROUPS as CNN_GROUPS, METRICS, NAME as CNN
from src.data.common_rate import read_rows
from src.evaluation.evaluator import write_csv
from src.utils.config import ROOT
from src.utils.tracking import file_hash, read_json, write_json

GRU = 'native_rate_cnn_gru_window_zscore_grouped5fold_v1'
GRU_SEED42 = '20261204T133859Z_e3d3da98'
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261211


def paired_subject_bootstrap_ci(differences, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """Return a percentile CI for the mean paired difference, resampling subjects."""
    import numpy as np

    values = np.asarray(differences, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError('Paired subject differences must be a finite 1D array with at least two subjects.')
    if resamples < 1:
        raise ValueError('resamples must be positive.')

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(resamples, values.size))
    bootstrap_means = values[indices].mean(axis=1)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    return float(low), float(high)


def paired_subject_mean_comparison(cnn_by_seed, gru_by_seed):
    """Compare models after averaging each subject's metric over matched seeds."""
    import numpy as np

    if set(cnn_by_seed) != set(gru_by_seed) or len(cnn_by_seed) < 2:
        raise ValueError('Both models must contain the same set of at least two seeds.')

    subjects = sorted(next(iter(cnn_by_seed.values())), key=lambda subject: int(subject[1:]))
    if not subjects or any(
            set(by_subject) != set(subjects)
            for by_seed in (cnn_by_seed, gru_by_seed)
            for by_subject in by_seed.values()):
        raise ValueError('Every model and seed must contain the same subjects.')

    subject_rows = []
    summary_rows = []
    for metric in METRICS:
        deltas = []
        wins = ties = losses = 0
        for subject in subjects:
            cnn_values = [cnn_by_seed[seed][subject][metric] for seed in sorted(cnn_by_seed)]
            gru_values = [gru_by_seed[seed][subject][metric] for seed in sorted(gru_by_seed)]
            cnn_mean = float(np.mean(cnn_values))
            gru_mean = float(np.mean(gru_values))
            delta = gru_mean - cnn_mean
            if not np.isfinite([cnn_mean, gru_mean, delta]).all():
                raise ValueError(f'Non-finite {metric} for subject {subject}.')
            deltas.append(delta)
            if abs(delta) <= 1e-12:
                ties += 1
            elif delta > 0:
                wins += 1
            else:
                losses += 1
            subject_rows.append({
                'subject_id': subject,
                'metric': metric,
                'cnn1d_seed_mean': cnn_mean,
                'cnn_gru_seed_mean': gru_mean,
                'delta_cnn_gru_minus_cnn1d': delta,
            })

        ci_low, ci_high = paired_subject_bootstrap_ci(deltas)
        summary_rows.append({
            'metric': metric,
            'mean_delta_cnn_gru_minus_cnn1d': float(np.mean(deltas)),
            'ci95_low': ci_low,
            'ci95_high': ci_high,
            'n_subjects': len(subjects),
            'cnn_gru_wins': wins,
            'ties': ties,
            'cnn1d_wins': losses,
        })
    return subject_rows, summary_rows


def plot_paired_subject_macro_f1(rows, summary, out_path):
    metric_rows = [row for row in rows if row['metric'] == 'macro_f1']
    ordered = sorted(metric_rows, key=lambda row: row['delta_cnn_gru_minus_cnn1d'])
    deltas = [row['delta_cnn_gru_minus_cnn1d'] for row in ordered]
    subjects = [row['subject_id'] for row in ordered]
    colors = ['#2E7D5B' if value >= 0 else '#B84A39' for value in deltas]
    comparison = next(row for row in summary if row['metric'] == 'macro_f1')

    fig, ax = plt.subplots(figsize=(10, 5), layout='constrained')
    ax.barh(subjects, deltas, color=colors)
    ax.axvline(0, color='#333333', linewidth=1)
    ax.axvline(comparison['mean_delta_cnn_gru_minus_cnn1d'], color='#1F4E79',
               linestyle='--', linewidth=1.5, label='Mean paired Δ')
    ax.set_xlabel('Δ subject-mean Macro-F1 (CNN-GRU − CNN-1D)')
    ax.set_title(
        'Native-rate Macro-F1 by subject; '
        f"mean Δ={comparison['mean_delta_cnn_gru_minus_cnn1d']:+.4f}, "
        f"95% CI [{comparison['ci95_low']:+.4f}, {comparison['ci95_high']:+.4f}]"
    )
    ax.legend()
    ax.grid(axis='x', linestyle='--', alpha=0.3)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def load_run(model, seed, group):
    folder = ROOT / 'results' / model / group
    paths = {name: folder / name for name in (
        'summary.json', 'verification.json', 'experiment_manifest.json', 'oof_predictions.csv')}
    system_path = ROOT / 'runs' / model / group / 'system.json'
    summary = read_json(paths['summary.json'])
    proof = read_json(paths['verification.json'])
    manifest = read_json(paths['experiment_manifest.json'])
    config = deepcopy(manifest['effective_config'])
    if (config['training'].pop('seeds') != [seed] or manifest['group_id'] != group
            or proof['group_id'] != group or proof['status'] != 'passed'
            or proof['verified_folds'] != 5 or summary['status'] != 'completed'
            or summary['completed_folds'] != 5 or manifest['manifest_checksum'] != summary['manifest_checksum']):
        raise ValueError(f'Invalid or incomplete group: {group}')
    rows = read_rows(paths['oof_predictions.csv'])
    keys = {(r['subject_id'], r['window_id'], r['fold_id'], r['true_label']) for r in rows}
    if (len(keys) != len(rows) or len(rows) != 2134 or len({r['window_id'] for r in rows}) != 2134
            or {int(r['training_seed']) for r in rows} != {seed}
            or len({r['fold_id'] for r in rows}) != 5):
        raise ValueError(f'Invalid OOF identities: {group}')
    subjects = breakdown(rows)['subject_level']
    if len(subjects) != 15:
        raise ValueError(f'Expected 15 test subjects: {group}')
    stats = {}
    for metric in METRICS:
        values = [item[metric] for item in subjects.values()]
        stats[metric] = (mean(values), stdev(values))
        saved = summary['per_seed'][str(seed)]['subject_level'][metric]
        if any(abs(a - b) > 1e-12 for a, b in zip(stats[metric], (saved['mean'], saved['std']), strict=True)):
            raise ValueError(f'Stored metrics differ from OOF: {group}, {metric}')
    paths['system.json'] = system_path
    return config, (manifest['manifest_checksum'], keys), subjects, stats, read_json(system_path), {
        p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths.values()}


def summarize(gru_groups):
    results, systems, hashes, paired = [], {}, {}, []
    subjects_by_seed = {'CNN-1D': {}, 'CNN-GRU': {}}
    config_reference = {}
    alignment = None
    for seed in (42, 43, 44):
        by_model = {}
        for model, label, groups in ((CNN, 'CNN-1D', CNN_GROUPS), (GRU, 'CNN-GRU', gru_groups)):
            group = groups[seed]
            config, identity, subjects, stats, system, evidence = load_run(model, seed, group)
            config['runtime'].pop('device')
            if config != config_reference.setdefault(model, config):
                raise ValueError(f'Configuration differs: {group}')
            if alignment is None:
                alignment = identity
            if identity != alignment:
                raise ValueError(f'Split or OOF identities differ: {group}')
            by_model[label] = subjects
            subjects_by_seed[label][seed] = subjects
            systems[group] = system
            hashes.update(evidence)
            results.extend(dict(model=label, seed=seed, group_id=group, metric=k,
                                subject_mean=v[0], subject_sd=v[1]) for k, v in stats.items())
        for subject, gru in sorted(by_model['CNN-GRU'].items()):
            cnn = by_model['CNN-1D'][subject]
            paired.extend(dict(seed=seed, subject_id=subject, metric=k, cnn1d=cnn[k],
                               cnn_gru=gru[k], delta=gru[k] - cnn[k]) for k in METRICS)
    aggregate = []
    for model in ('CNN-1D', 'CNN-GRU'):
        for metric in METRICS:
            values = [r['subject_mean'] for r in results if (r['model'], r['metric']) == (model, metric)]
            aggregate.append(dict(model=model, metric=metric, mean=mean(values), seed_sd=stdev(values)))
    paired_subject_means, paired_comparison = paired_subject_mean_comparison(
        subjects_by_seed['CNN-1D'], subjects_by_seed['CNN-GRU'])
    out = ROOT / 'results' / GRU / 'seeds_42_43_44'
    out.mkdir(exist_ok=True)
    for name, rows in [
            ('seed_metrics', results),
            ('aggregate_metrics', aggregate),
            ('paired_subject_metrics', paired),
            ('paired_subject_mean_metrics', paired_subject_means),
            ('paired_comparison', paired_comparison)]:
        write_csv(out / f'{name}.csv', rows)
    summary = dict(status='verified_summary', groups=gru_groups, aggregate=aggregate,
                   paired_comparison={
                       'difference': 'CNN-GRU minus CNN-1D',
                       'subject_aggregation': 'Mean over seeds 42, 43, 44 per subject',
                       'bootstrap': 'Percentile bootstrap resampling paired subjects',
                       'resamples': BOOTSTRAP_RESAMPLES,
                       'seed': BOOTSTRAP_SEED,
                       'metrics': paired_comparison,
                   },
                   systems=systems, source_sha256=hashes, split_checksum=alignment[0])
    write_json(out / 'summary.json', summary)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    for ax, metric in zip(axes.flat, METRICS, strict=True):
        for model in ('CNN-1D', 'CNN-GRU'):
            values = [r['subject_mean'] for r in results if (r['model'], r['metric']) == (model, metric)]
            ax.plot([42, 43, 44], values, 'o-', label=model)
        ax.set(title=metric, xticks=[42, 43, 44], ylim=(0, 1), xlabel='Training seed')
    axes[0, 0].legend()
    fig.savefig(out / 'seed_metrics.png', dpi=180)
    plt.close(fig)
    plot_paired_subject_macro_f1(paired_subject_means, paired_comparison, out / 'paired_subject_macro_f1.png')
    report = ['# Native-rate CNN-GRU seeds 42, 43, 44', '',
              '| Model | Metric | Seed 42 | Seed 43 | Seed 44 | Mean | SD across seeds |',
              '|---|---|---:|---:|---:|---:|---:|']
    for row in aggregate:
        model, metric = row['model'], row['metric']
        per_seed = [r['subject_mean'] for r in results if (r['model'], r['metric']) == (model, metric)]
        values = [*per_seed, row['mean'], row['seed_sd']]
        report.append(f"| {model} | {metric} | " + ' | '.join(f'{v:.4f}' for v in values) + ' |')
    report += ['', 'Each seed uses 15 subjects and 2,134 aligned OOF windows. The SD column uses sample SD '
                   'of three seed means (ddof=1). These seeds reuse the same cohort.',
               '', '## Paired subject-level comparison: CNN-GRU vs CNN-1D', '',
               'For each subject, metrics are averaged over seeds 42–44 within each architecture; '
               'the paired difference is CNN-GRU minus CNN-1D. The 95% percentile interval resamples '
               f'the 15 paired subjects {BOOTSTRAP_RESAMPLES:,} times (seed {BOOTSTRAP_SEED}). '
               'Seeds and folds are not treated as independent subjects.',
               '', '| Metric | Mean paired Δ | 95% bootstrap CI | Subjects | CNN-GRU wins | Ties | CNN-1D wins |',
               '|---|---:|---:|---:|---:|---:|---:|']
    for row in paired_comparison:
        report.append(
            f"| {row['metric']} | {row['mean_delta_cnn_gru_minus_cnn1d']:+.4f} | "
            f"[{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}] | {row['n_subjects']} | "
            f"{row['cnn_gru_wins']} | {row['ties']} | {row['cnn1d_wins']} |"
        )
    report += ['', 'This is an exploratory within-cohort comparison, not independent validation. '
                   'Native-rate runs differ in hardware/runtime across some seeds, so the interval '
                   'does not remove those environmental confounders or establish generalization.',
               '', '![Paired Native-rate subject Macro-F1 differences](paired_subject_macro_f1.png)',
               '', 'Devices and software are recorded per group in [summary.json](summary.json). '
                   'Results are descriptive and hardware differences prevent a controlled runtime comparison.',
               '', '[Per-seed paired subject metrics](paired_subject_metrics.csv) · '
                   '[Subject means across seeds and metrics](paired_subject_mean_metrics.csv) · '
                   '[Paired comparison summary](paired_comparison.csv)', '',
               '![Metrics by training seed](seed_metrics.png)', '']
    (out / 'report.md').write_text('\n'.join(report), encoding='utf-8')
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed43', required=True, metavar='GROUP_ID')
    parser.add_argument('--seed44', required=True, metavar='GROUP_ID')
    args = parser.parse_args()
    print(summarize({42: GRU_SEED42, 43: args.seed43, 44: args.seed44}))


if __name__ == '__main__':
    main()
