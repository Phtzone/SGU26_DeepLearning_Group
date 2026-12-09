"""Create a descriptive paired comparison for matched Common-rate CNN, GRU, and CNN-GRU runs."""
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

from src.evaluation.history import resolve_group
from src.evaluation.metrics import metrics_by_subject
from src.utils.config import ROOT
from src.utils.tracking import read_json, write_json


SEEDS = [42, 43, 44, 45, 46, 47]
METRICS = ['macro_f1', 'balanced_accuracy', 'accuracy',
           'recall_baseline', 'recall_stress', 'recall_amusement']
PAIRS = [('CNN-GRU', 'CNN'), ('CNN-GRU', 'GRU'), ('CNN', 'GRU')]


def fail_if(condition, message):
    if condition:
        raise ValueError(message)


def read_group(group_id, expected_model):
    group = resolve_group(group_id)
    manifest = read_json(group / 'experiment_manifest.json')
    result = ROOT / 'results' / group.parent.name / group.name
    verification = read_json(result / 'verification.json')
    config = manifest['effective_config']
    fail_if(manifest['status'] != 'completed' or verification.get('status') != 'passed',
            f'{group_id} is not completed and verified.')
    fail_if(config['experiment']['model'] != expected_model,
            f'{group_id} must be a {expected_model} run.')
    preprocessing = config.get('preprocessing', {})
    fail_if(not (preprocessing.get('window_zscore') is True
                 or preprocessing.get('mode') == 'window_zscore'),
            f'{group_id} does not use window z-score.')
    fail_if(manifest.get('dataset_fingerprint') != verification.get('data_fingerprint'),
            f'{group_id} verification fingerprint mismatch.')
    fail_if(manifest.get('manifest_checksum') != verification.get('split_manifest_sha256'),
            f'{group_id} verification split checksum mismatch.')
    fail_if(verification.get('test_subjects') != 15,
            f'{group_id} verification did not cover all 15 Test subjects.')
    with (result / 'oof_predictions.csv').open(encoding='utf-8', newline='') as stream:
        predictions = list(csv.DictReader(stream))
    return {
        'group_id': group_id,
        'model': expected_model,
        'config': config,
        'manifest': manifest,
        'verification': verification,
        'predictions': predictions,
    }


def combine_groups(groups, expected_model):
    seed_rows = defaultdict(list)
    reference = groups[0]
    for group in groups:
        fail_if(group['model'] != expected_model, 'Cannot combine different architectures.')
        fail_if(group['manifest']['dataset_fingerprint'] != reference['manifest']['dataset_fingerprint'],
                f'{group["group_id"]} dataset fingerprint differs.')
        fail_if(group['manifest']['manifest_checksum'] != reference['manifest']['manifest_checksum'],
                f'{group["group_id"]} split checksum differs.')
        fail_if(group['config']['data'] != reference['config']['data']
                or group['config']['split'] != reference['config']['split'],
                f'{group["group_id"]} data/split configuration differs.')
        configured_seeds = group['config']['training']['seeds']
        fail_if(group['verification'].get('verified_seeds') != configured_seeds,
                f'{group["group_id"]} verified seeds differ from its config.')
        for row in group['predictions']:
            seed_rows[int(row['training_seed'])].append(row)
    fail_if(sorted(seed_rows) != SEEDS, f'{expected_model} must include seeds {SEEDS}.')
    identity_by_seed = {}
    indexed = {}
    for seed in SEEDS:
        rows = seed_rows[seed]
        fail_if(len(rows) != 2134, f'{expected_model} seed {seed} must have 2,134 OOF rows.')
        identities = set()
        subject_rows = defaultdict(list)
        for row in rows:
            subject = row['subject_id']
            identity = (subject, row['window_id'], int(row['fold_id']), int(row['true_label']),
                        float(row['start_time']), float(row['end_time']))
            identities.add(identity)
            subject_rows[subject].append(row)
        fail_if(len(identities) != len(rows), f'{expected_model} seed {seed} has duplicate OOF windows.')
        identity_by_seed[seed] = identities
        indexed[seed] = subject_rows
    return indexed, identity_by_seed


def subject_metrics(subject_rows):
    labels = [int(row['true_label']) for rows in subject_rows.values() for row in rows]
    predicted = [int(row['predicted_label']) for rows in subject_rows.values() for row in rows]
    subjects = [row['subject_id'] for rows in subject_rows.values() for row in rows]
    values = metrics_by_subject(labels, predicted, subjects)
    metadata = {}
    for subject, rows in subject_rows.items():
        fold_ids = {int(row['fold_id']) for row in rows}
        fail_if(len(fold_ids) != 1, f'{subject} appears in multiple Test folds.')
        metadata[subject] = {'fold_id': fold_ids.pop(), 'windows': len(rows)}
    return {
        subject: {
            **metadata[subject],
            'macro_f1': metrics['macro_f1'],
            'balanced_accuracy': metrics['balanced_accuracy'],
            'accuracy': metrics['accuracy'],
            'recall_baseline': metrics['recall_per_class'][0],
            'recall_stress': metrics['recall_per_class'][1],
            'recall_amusement': metrics['recall_per_class'][2],
        }
        for subject, metrics in values.items()
    }


def paired_rows(model_metrics, seeds):
    by_seed, averaged = [], []
    subjects = sorted(next(iter(model_metrics.values()))[seeds[0]])
    for challenger, baseline in PAIRS:
        for seed in seeds:
            for subject in subjects:
                left, right = model_metrics[challenger][seed][subject], model_metrics[baseline][seed][subject]
                row = {'challenger_model': challenger, 'baseline_model': baseline, 'training_seed': seed,
                       'subject_id': subject, 'fold_id': left['fold_id'], 'windows': left['windows']}
                for metric in METRICS:
                    row[f'challenger_{metric}'] = left[metric]
                    row[f'baseline_{metric}'] = right[metric]
                    row[f'delta_{metric}'] = left[metric] - right[metric]
                by_seed.append(row)
        for subject in subjects:
            row = {'challenger_model': challenger, 'baseline_model': baseline, 'subject_id': subject,
                   'fold_id': model_metrics[challenger][seeds[0]][subject]['fold_id'],
                   'windows': model_metrics[challenger][seeds[0]][subject]['windows']}
            for metric in METRICS:
                left = statistics.mean(model_metrics[challenger][seed][subject][metric] for seed in seeds)
                right = statistics.mean(model_metrics[baseline][seed][subject][metric] for seed in seeds)
                row[f'challenger_{metric}'] = left
                row[f'baseline_{metric}'] = right
                row[f'delta_{metric}'] = left - right
            averaged.append(row)
    return by_seed, averaged


def summarize_rows(rows, group_fields, delta_field):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(float(row[delta_field]))
    result = []
    for key, deltas in sorted(groups.items()):
        record = dict(zip(group_fields, key))
        record.update(
            mean_delta=statistics.mean(deltas),
            sd_across_subjects=statistics.stdev(deltas),
            wins=sum(delta > 0 for delta in deltas),
            ties=sum(delta == 0 for delta in deltas),
            losses=sum(delta < 0 for delta in deltas),
            n_subjects=len(deltas),
        )
        result.append(record)
    return result


def architecture_seed_rows(model_metrics, seeds):
    rows = []
    for model in ('CNN', 'GRU', 'CNN-GRU'):
        for seed in seeds:
            for metric in METRICS:
                values = [model_metrics[model][seed][subject][metric]
                          for subject in sorted(model_metrics[model][seed])]
                rows.append({'model': model, 'training_seed': seed, 'metric': metric,
                             'mean_across_subjects': statistics.mean(values),
                             'sd_across_subjects': statistics.stdev(values),
                             'n_subjects': len(values)})
    return rows


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No rows to write to {path}.')
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markdown_report(summary, seed_summary, groups):
    lines = [
        '# Matched-preprocessing CNN, GRU, and CNN-GRU comparison',
        '',
        'Descriptive comparison of saved OOF predictions only. No training was performed by the comparison script; no p-values or claims of statistical significance are reported.',
        '',
        '## Comparability audit',
        '',
        f"- All source groups passed their saved verifier reports and share dataset fingerprint `{summary['dataset_fingerprint']}` and split checksum `{summary['split_checksum']}`.",
        '- All models use the same Common-rate 14-channel windows, grouped 5-fold subject split, and per-window z-score on the ten oscillatory channels, followed by a scaler fit on Train windows only.',
        '- Each model has predictions for seeds 42-47 on the same 2,134 OOF windows per seed; window ID, subject, fold, label, and interval identity were checked across models.',
        '- The three seed-matched subject-level comparisons reuse the same 15 people. Seed repetitions are not independent test cohorts, and the Test results have already been examined.',
        '',
        'Source groups: ' + '; '.join(
            f"{item['model']} seeds {item['config']['training']['seeds']}: `{item['group_id']}`"
            for item in groups
        ),
        '',
        '## Seed-matched subject-level Macro-F1 differences',
        '',
        'Each cell is challenger minus baseline, averaged over 15 subjects, with sample SD across those subjects. W/T/L counts positive/zero/negative subject differences.',
        '',
        '| Seed | CNN-GRU vs CNN | CNN-GRU vs GRU | CNN vs GRU |',
        '|---:|---:|---:|---:|',
    ]
    for seed in SEEDS:
        entries = []
        for challenger, baseline in PAIRS:
            row = next(item for item in seed_summary
                       if item['training_seed'] == seed and item['challenger_model'] == challenger
                       and item['baseline_model'] == baseline and item['metric'] == 'macro_f1')
            entries.append(f"{row['mean_delta']:+.4f} +/- {row['sd_across_subjects']:.4f} "
                           f"({row['wins']}/{row['ties']}/{row['losses']})")
        lines.append(f"| {seed} | " + " | ".join(entries) + " |")
    lines += [
        '',
        '## Paired metric differences averaged over six seeds',
        '',
        'For each subject and model, metrics were averaged across the six matched seeds first; then challenger-minus-baseline differences were summarized across 15 subjects.',
        '',
        '| Challenger | Baseline | Metric | Mean paired delta +/- SD | Wins / ties / losses |',
        '|---|---|---|---:|---:|',
    ]
    for row in summary['paired_subject_mean_summary']:
        lines.append(f"| {row['challenger_model']} | {row['baseline_model']} | {row['metric']} | "
                     f"{row['mean_delta']:+.4f} +/- {row['sd_across_subjects']:.4f} | "
                     f"{row['wins']} / {row['ties']} / {row['losses']} |")
    lines += [
        '',
        '## Interpretation and limits',
        '',
        '- This comparison controls the preprocessing difference that affected the earlier CNN/GRU versus E3 comparison, and matches the training seed list and held-out subjects.',
        '- Because the same 15-subject Test cohort has already been inspected, these results remain exploratory. They are not independent confirmation and must not be used to tune model settings.',
        '- A confirmatory architecture comparison needs a separately frozen protocol and independent subjects/data. Any architecture-specific tuning must be performed only inside development/Validation data.',
        '',
        '## Data files',
        '',
        '- `paired_subject_seed_deltas.csv`: subject-level model metrics and deltas for each matched seed.',
        '- `paired_delta_by_seed.csv`: per-seed paired summaries across subjects.',
        '- `paired_subject_mean_over_seeds.csv`: each subject’s metrics averaged across six seeds, then paired.',
        '- `mean_seed_paired_summary.csv`: paired summary of subject-level six-seed means.',
        '- `architecture_seed_summary.csv`: per-model, per-seed metrics averaged across subjects.',
        '- `comparison_summary.json`: machine-readable run and alignment audit.',
    ]
    return '\n'.join(lines) + '\n'


def compare(cnn_group, gru_group, e3_seed42_group, e3_seeds43_47_group, output):
    groups = [
        read_group(cnn_group, 'cnn1d'),
        read_group(gru_group, 'gru'),
        read_group(e3_seed42_group, 'cnn_gru'),
        read_group(e3_seeds43_47_group, 'cnn_gru'),
    ]
    reference = groups[0]
    for group in groups[1:]:
        fail_if(group['manifest']['dataset_fingerprint'] != reference['manifest']['dataset_fingerprint']
                or group['manifest']['manifest_checksum'] != reference['manifest']['manifest_checksum'],
                f"{group['group_id']} data fingerprint or split checksum differs from {reference['group_id']}.")
        fail_if(group['config']['data'] != reference['config']['data']
                or group['config']['split'] != reference['config']['split']
                or group['config']['selection'] != reference['config']['selection'],
                f"{group['group_id']} data/split/selection config differs from {reference['group_id']}.")
        training = {key: value for key, value in group['config']['training'].items() if key != 'seeds'}
        reference_training = {
            key: value for key, value in reference['config']['training'].items() if key != 'seeds'
        }
        fail_if(training != reference_training,
                f"{group['group_id']} training settings differ from {reference['group_id']}.")

    model_groups = {
        'CNN': [groups[0]],
        'GRU': [groups[1]],
        'CNN-GRU': [groups[2], groups[3]],
    }
    indexed, identities = {}, {}
    for model, runs in model_groups.items():
        indexed[model], identities[model] = combine_groups(runs, runs[0]['model'])
    for model in ('GRU', 'CNN-GRU'):
        for seed in SEEDS:
            fail_if(identities[model][seed] != identities['CNN'][seed],
                    f'{model} seed {seed} OOF windows do not align with CNN.')

    model_metrics = {
        model: {seed: subject_metrics(subject_rows) for seed, subject_rows in seed_rows.items()}
        for model, seed_rows in indexed.items()
    }
    expected_subjects = set(model_metrics['CNN'][SEEDS[0]])
    for model in model_metrics:
        for seed in SEEDS:
            fail_if(set(model_metrics[model][seed]) != expected_subjects,
                    f'{model} seed {seed} subject roster differs.')

    per_seed_rows, mean_rows = paired_rows(model_metrics, SEEDS)
    seed_summary = []
    for seed in SEEDS:
        rows_for_seed = [item for item in per_seed_rows if item['training_seed'] == seed]
        for metric in METRICS:
            seed_summary.extend(
                {**row, 'training_seed': seed, 'metric': metric}
                for row in summarize_rows(rows_for_seed, ['challenger_model', 'baseline_model'],
                                          f'delta_{metric}')
            )
    mean_summary = []
    for metric in METRICS:
        mean_summary.extend(
            {**row, 'metric': metric}
            for row in summarize_rows(mean_rows, ['challenger_model', 'baseline_model'],
                                      f'delta_{metric}')
        )
    architecture_summary = architecture_seed_rows(model_metrics, SEEDS)

    destination = (ROOT / output).resolve()
    results_root = (ROOT / 'results').resolve()
    fail_if(destination == results_root or not destination.is_relative_to(results_root),
            'Output must be a new directory under results/.')
    destination.mkdir(parents=True, exist_ok=False)
    write_csv(destination / 'paired_subject_seed_deltas.csv', per_seed_rows)
    write_csv(destination / 'paired_delta_by_seed.csv', seed_summary)
    write_csv(destination / 'paired_subject_mean_over_seeds.csv', mean_rows)
    write_csv(destination / 'mean_seed_paired_summary.csv', mean_summary)
    write_csv(destination / 'architecture_seed_summary.csv', architecture_summary)

    summary = {
        'status': 'passed',
        'analysis': 'matched_preprocessing_seed_paired_architecture_comparison',
        'models': ['CNN', 'GRU', 'CNN-GRU'],
        'groups': {
            'CNN': [run['group_id'] for run in model_groups['CNN']],
            'GRU': [run['group_id'] for run in model_groups['GRU']],
            'CNN-GRU': [run['group_id'] for run in model_groups['CNN-GRU']],
        },
        'seeds': SEEDS,
        'subjects': len(expected_subjects),
        'windows_per_seed': 2134,
        'dataset_fingerprint': reference['manifest']['dataset_fingerprint'],
        'split_checksum': reference['manifest']['manifest_checksum'],
        'preprocessing_matched': True,
        'matched_window_subject_fold_label_intervals': True,
        'comparability_note': 'All models use the same window z-score policy and Train-only channel scaler; this is descriptive on an already inspected cohort.',
        'paired_subject_mean_summary': mean_summary,
    }
    write_json(destination / 'comparison_summary.json', summary)
    (destination / 'comparison_report.md').write_text(
        markdown_report(summary, seed_summary, groups), encoding='utf-8')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cnn-group-id', required=True)
    parser.add_argument('--gru-group-id', required=True)
    parser.add_argument('--e3-seed42-group-id', required=True)
    parser.add_argument('--e3-seeds43-47-group-id', required=True)
    parser.add_argument('--output', required=True, help='New results-relative output directory.')
    args = parser.parse_args()
    summary = compare(args.cnn_group_id, args.gru_group_id, args.e3_seed42_group_id,
                      args.e3_seeds43_47_group_id, Path(args.output))
    print(f"PASS: {summary['subjects']} subjects, {len(summary['seeds'])} matched seeds, "
          f"{summary['windows_per_seed']} windows per seed; wrote {args.output}.")


if __name__ == '__main__':
    main()
