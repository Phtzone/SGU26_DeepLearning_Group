"""Replay and verify the five completed native-rate CNN-1D folds."""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.native_rate_reference import row_identity
from scripts.preflight_native_rate import require_preflight
from scripts.verify_common_rate import verify_fold
from scripts.verify_e1_baseline import close, compare_metrics, safe_load_checkpoint
from src.data.multirate_dataset import MultiRateDataset, MultiRateScaler
from src.data.splits import load_manifest
from src.evaluation.aggregation import stats
from src.evaluation.evaluator import evaluate
from src.evaluation.history import resolve_group
from src.evaluation.metrics import LABEL_NAMES, classification_metrics, metrics_by_subject
from src.data.common_rate import read_rows
from src.models import build_model
from src.utils.config import ROOT
from src.utils.tracking import digest, file_hash, now, read_json, write_json


def replay_best(folder, cache, manifest, fold, config, recorded):
    meta = read_json(folder / 'metadata.json')
    device = torch.device(meta['device'])
    best = safe_load_checkpoint(folder / 'checkpoints/best.pt')
    last = safe_load_checkpoint(folder / 'checkpoints/last.pt')
    assert best['scheduler'] is last['scheduler'] is None
    epoch = last['history'][meta['best_epoch'] - 1]
    scaler = MultiRateScaler.load(folder / 'normalization.json')
    outputs = {}
    with ExitStack() as stack:
        datasets = {}
        for role in ('train', 'validation', 'test'):
            ds = MultiRateDataset(cache, fold, role, scaler=scaler, verified_manifest=manifest)
            stack.callback(ds.close)
            datasets[role] = ds
        model = build_model(config, datasets['train'].input_channels).to(device)
        model.load_state_dict(best['model'])
        weights = torch.tensor(meta['class_weights'], device=device)
        for role, dataset in datasets.items():
            batches = DataLoader(dataset, batch_size=config['training']['batch_size'], shuffle=False)
            metrics, probability, indices = evaluate(model, batches, device, weights)
            assert not model.training and not any(p.grad is not None for p in model.parameters())
            assert all(torch.equal(p.cpu(), best['model'][k]) for k, p in model.state_dict().items())
            assert indices.tolist() == list(range(len(dataset)))
            metrics['stress_recall'] = metrics['recall_per_class'][1]
            if role == 'test':
                close(metrics['loss'], meta['test_metrics']['loss'], 1e-6)
                compare_metrics(metrics, meta['test_metrics'])
                assert [row_identity(r) for r in dataset.rows] == [row_identity(r) for r in recorded]
                p = np.asarray([[float(row['p_' + c]) for c in LABEL_NAMES] for row in recorded])
                np.testing.assert_allclose(probability, p, atol=1e-6, rtol=1e-6)
                np.testing.assert_array_equal(probability.argmax(axis=1), [int(r['predicted_label']) for r in recorded])
                max_difference = float(np.max(np.abs(p - probability)))
            else:
                prefix = 'val_' if role == 'validation' else 'train_'
                close(metrics['loss'], epoch['val_loss' if role == 'validation' else 'train_eval_loss'], 1e-6)
                for key in ('macro_f1', 'accuracy', 'balanced_accuracy', 'stress_recall'):
                    close(metrics[key], epoch[prefix + key], 1e-10)
                if role == 'validation':
                    by = metrics_by_subject(dataset.labels, probability.argmax(1), [r['subject_id'] for r in dataset.rows])
                    score = float(np.mean([m['macro_f1'] for m in by.values()]))
                    close(score, epoch['val_subject_macro_f1'])
                    metrics['subject_macro_f1'] = score
            outputs[role] = metrics
    return {'best_epoch': meta['best_epoch'], 'metrics_at_best_replayed': outputs,
            'max_test_probability_difference': max_difference, 'model_and_buffers_unchanged': True}


def verify(group_id):
    group = resolve_group(group_id)
    result = ROOT / 'results' / group.parent.name / group_id
    master = read_json(group / 'experiment_manifest.json')
    config = master['effective_config']
    assert config['data']['source'] == 'native_rate' and master['group_id'] == group_id
    assert master == read_json(result / 'experiment_manifest.json')
    summary = read_json(result / 'summary.json')
    assert master['status'] == summary['status'] == 'completed' and summary['completed_folds'] == 5
    split = load_manifest(group / 'split_manifest.json')
    checksum = digest(split)
    assert checksum == master['manifest_checksum'] == summary['manifest_checksum']
    assert split == load_manifest(ROOT / config['split']['manifest'])
    cache, manifest, preflight = require_preflight(config, split, group_id)
    index = Path(master['window_index_path'])
    assert index == group / 'window_index' and Path(master['cache_path']) == cache
    assert master['dataset_fingerprint'] == manifest['fingerprint'] and master['cache_keys'] == manifest['subjects']
    assert file_hash(index / 'common_rate_index.json') == preflight['frozen_index_metadata_sha256']
    assert file_hash(index / 'windows.csv') == master['reference_window_index_sha256']
    assert file_hash(group / 'native_windows.csv') == manifest['spec']['window_index_sha256']
    for name, checksum_file in read_json(index / 'common_rate_index.json')['index_file_sha256'].items():
        assert file_hash(index / name) == checksum_file
    for name, expected in preflight['protected_inputs_sha256'].items():
        assert file_hash(ROOT.parent / name) == expected, name
    raw_audit = read_json(ROOT / config['data']['input_audit'] / 'raw_source_checks.json')
    for entry in raw_audit:
        assert file_hash(ROOT / entry['path']) == entry['sha256'] == manifest['spec']['raw_sources'][entry['subject']]
    reference = read_json((ROOT / master['preflight_verification']).parent / 'common_rate_reference.json')
    old_source = ROOT / reference['effective_config']['data']['processed_dir']
    common_inputs = read_json(index / 'common_rate_index.json')['audit']['source_file_sha256']
    for name, expected in common_inputs.items():
        assert file_hash(old_source / name) == expected, name
    source = read_json(group / 'source_checksums.json')
    for name, expected in source.items():
        assert file_hash(group / 'source' / name) == expected
    for name, expected in preflight['runtime_source_sha256'].items():
        assert source[name] == expected
    import os
    if config['runtime']['deterministic'] and torch.cuda.is_available():
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(config['runtime']['torch_threads'])
    torch.use_deterministic_algorithms(config['runtime']['deterministic'])
    seed, = config['training']['seeds']
    folds, all_rows = [], []
    for fold, normalization in zip(split['folds'], preflight['normalization']['folds'], strict=True):
        fid = fold['fold_id']
        path = group / f'seed_{seed}/fold_{fid:02d}'
        evidence, predictions = verify_fold(path, group_id, fold, seed, config, checksum, cache,
                                            native_manifest=manifest, window_index=index)
        assert evidence['trainable_parameters'] == preflight['smoke']['trainable_parameters']
        assert fid == normalization['fold'] and file_hash(path / 'normalization.json') == normalization['scaler_sha256']
        assert all(evidence['window_counts'][role] == rec['windows'] for role, rec in normalization['coverage'].items())
        folds.append({**evidence, **replay_best(path, cache, manifest, fold, config, predictions),
                      'normalization_sha256': normalization['scaler_sha256']})
        all_rows.extend({'training_seed': str(seed), **row} for row in predictions)
        print(f'PASS Fold {fid}: checkpoint, epoch scalars and Test probabilities replayed', flush=True)
    assert len({f['run_id'] for f in folds}) == 5
    recover_path = (ROOT / master['preflight_verification']).parent / 'test_export_recovery.json'
    export_recovery = None
    if recover_path.is_file():
        repair = read_json(recover_path)
        assert repair['group_id'] == group_id and repair['validation'] == 'passed'
        fid = repair['fold_id']
        fixed = next(row for row in folds if row['fold_id'] == fid)
        folder = group / f'seed_{seed}/fold_{fid:02d}'
        archive = recover_path.parent / 'export_recovery'
        last = folder / 'checkpoints/last.pt'
        assert file_hash(last) == repair['last_checkpoint_sha256']
        assert safe_load_checkpoint(last)['global_step'] == repair['global_steps_before_resume']
        assert fixed['epochs'] == repair['last_epoch_before_resume'] and fixed['best_epoch'] == repair['best_epoch_before_resume']
        assert file_hash(folder / 'metrics/predictions.csv') == repair['original_predictions_sha256']
        prior_best = archive / 'fold01_best_before_resume.pt'
        assert file_hash(prior_best) == repair['original_best_checkpoint_sha256']
        prior = safe_load_checkpoint(prior_best)['model']
        resumed = safe_load_checkpoint(folder / 'checkpoints/best.pt')['model']
        assert prior.keys() == resumed.keys() and all(torch.equal(v, resumed[k]) for k, v in prior.items())
        export_recovery = {'fold_id': fid, 'last_checkpoint_unchanged': True,
                           'best_model_weights_unchanged': True, 'predictions_bytes_unchanged': True,
                           'new_training_epochs_in_recovered_fold': 0, 'epoch': fixed['epochs']}
    oof = read_rows(result / 'oof_predictions.csv')
    frozen = read_rows(ROOT / config['data']['common_rate_test'] / 'CNN/window_zscore/oof_predictions.csv')
    assert oof == all_rows and len(oof) == len({r['window_id'] for r in oof}) == len(frozen) == 2134
    fields = lambda rows: Counter((*row_identity(r), r['fold_id'], r['true_label']) for r in rows)
    assert fields(oof) == fields(frozen)
    assert Counter(s for f in split['folds'] for s in f['test']) == Counter(split['original_subject_order'])
    labels = [int(r['true_label']) for r in oof]
    predicted = [int(r['predicted_label']) for r in oof]
    pooled = classification_metrics(labels, predicted)
    saved = summary['per_seed'][str(seed)]
    compare_metrics(pooled, saved['pooled_oof'])
    close(pooled['recall_per_class'][1], saved['pooled_oof']['stress_recall'])
    close(pooled['confusion_matrix'], np.loadtxt(result / 'aggregate_confusion_matrix.csv', delimiter=',', skiprows=1))
    subject = metrics_by_subject(labels, predicted, [r['subject_id'] for r in oof])
    subject_rows = read_rows(result / 'subject_metrics.csv')
    assert len(subject_rows) == len(subject) == 15 and set(subject) == {r['subject_id'] for r in subject_rows}
    for r in subject_rows:
        m = subject[r['subject_id']]
        assert int(r['windows']) == sum(m['support'])
        for k in ('macro_f1', 'balanced_accuracy', 'accuracy'):
            close(float(r[k]), m[k])
        close(float(r['stress_recall']), m['recall_per_class'][1])
    for level, rows in [('subject_level', subject_rows), ('fold_level', read_rows(result / 'fold_results.csv'))]:
        for metric, value in stats(rows).items():
            for key in ('n', 'mean', 'std'):
                close(value[key], saved[level][metric][key])
    figures = result / 'enhanced_visualizations'
    generation = read_json(figures / 'generation_manifest.json')
    assert generation['status'] == 'completed' and generation['group_id'] == group_id
    files = [v for item in generation['images'] for v in item['files']]
    assert len(files) == generation['file_count'] == generation['figure_count'] * 2
    assert sum('stress_recall' in i['figure'] and i['figure'].startswith('training/') for i in generation['images']) == 5
    for item in files:
        assert file_hash(figures / generation['generation_directory'] / item['path']) == item['sha256']
    report = {'status': 'passed', 'group_id': group_id, 'verified_at': now(), 'verified_folds': 5,
              'windows': len(oof), 'test_subjects': len(subject), 'folds': folds, 'normalization_train_only': True,
              'raw_cache_sha256_verified': manifest['fingerprint'], 'no_subject_overlap': True,
              'reference_windows_exact_match': True, 'protected_original_files': len(preflight['protected_inputs_sha256']),
              'raw_sources_sha256_after_run': len(raw_audit), 'common_rate_inputs_sha256_after_run': len(common_inputs),
              'verification_source_sha256': file_hash(Path(__file__)),
              'test_export_recovery': export_recovery,
              'source_snapshot_files': len(source), 'checkpoint_count': 10,
              'tensorboard_files': sum(len(f['tensorboard_files']) for f in folds),
              'figure_count': generation['figure_count'], 'figure_files': len(files),
              'max_test_probability_difference': max(f['max_test_probability_difference'] for f in folds)}
    write_json(result / 'verification.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group-id', required=True)
    args = parser.parse_args()
    v = verify(args.group_id)
    print(f"PASS {v['verified_folds']} folds, {v['windows']} OOF windows, "
          f"{v['checkpoint_count']} checkpoints, {v['tensorboard_files']} event files")


if __name__ == '__main__':
    main()
