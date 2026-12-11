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
    out = ROOT / 'results' / GRU / 'seeds_42_43_44'
    out.mkdir(exist_ok=True)
    for name, rows in [('seed_metrics', results), ('aggregate_metrics', aggregate), ('paired_subject_metrics', paired)]:
        write_csv(out / f'{name}.csv', rows)
    write_json(out / 'summary.json', dict(status='verified_summary', groups=gru_groups, aggregate=aggregate,
                                          systems=systems, source_sha256=hashes, split_checksum=alignment[0]))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    for ax, metric in zip(axes.flat, METRICS, strict=True):
        for model in ('CNN-1D', 'CNN-GRU'):
            values = [r['subject_mean'] for r in results if (r['model'], r['metric']) == (model, metric)]
            ax.plot([42, 43, 44], values, 'o-', label=model)
        ax.set(title=metric, xticks=[42, 43, 44], ylim=(0, 1), xlabel='Training seed')
    axes[0, 0].legend()
    fig.savefig(out / 'seed_metrics.png', dpi=180)
    plt.close(fig)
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
               '', 'Devices and software are recorded per group in [summary.json](summary.json). '
                   'Results are descriptive and hardware differences prevent a controlled runtime comparison.',
               '', '[Paired subject metrics](paired_subject_metrics.csv)', '',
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
