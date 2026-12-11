"""Verify the frozen Common-rate CNN Window Z-score comparison inputs."""
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory

import numpy as np

from src.data.common_rate import INDEX_METADATA, build_index, prepare_index, read_rows
from src.data.multirate import BRANCHES, native_window_row
from src.data.normalization import ChannelScaler
from src.data.window_preprocessing import OSCILLATORY_CHANNELS, PreprocessedWindowDataset
from src.evaluation.aggregation import validate_predictions
from src.evaluation.metrics import metrics_by_subject
from src.training.callbacks import SelectionState
from src.training.checkpoint import load_checkpoint
from src.utils.config import ROOT
from src.utils.tracking import digest, file_hash, read_json


def row_identity(row):
    return tuple(str(row[key]) for key in (
        'subject_id', 'window_id', 'start_index', 'end_index', 'start_time', 'end_time',
        'original_label', 'quality_status'))


def reference_paths(config):
    data = config['data']
    return [ROOT / data[key] for key in ('common_rate_train', 'common_rate_test', 'input_audit')]


def verify_reference(config, split):
    with TemporaryDirectory(prefix='wesad-reference-', dir=ROOT / 'results') as temporary:
        if config['experiment']['model'] == 'cnn_gru':
            return verify_frozen_cnn_gru_comparison(config, split, Path(temporary) / 'index')
        return verify_frozen_comparison(config, split, Path(temporary) / 'index')


def verify_frozen_cnn_gru_comparison(config, split, local_index):
    """Verify the frozen Common-rate E3 CNN-GRU Window Z-score comparator."""
    run_root, evaluation, native = reference_paths(config)
    comparator_results = ROOT / config['data']['common_rate_comparator_results']
    manifest = read_json(run_root / 'experiment_manifest.json')
    control = manifest['effective_config']
    assert control['experiment']['model'] == 'cnn_gru'
    assert control['preprocessing']['window_zscore'] is True
    assert control['training'] == {**config['training'], 'seeds': [42]}, 'training'
    for key in ('selection', 'split', 'model'):
        assert control[key] == config[key], key
    for key in ('window_seconds', 'stride_seconds', 'channels', 'sensors', 'labels'):
        assert control['data'][key] == config['data'][key], key
    assert manifest['manifest_checksum'] == digest(split)
    unchanged = [c for c in config['data']['channels'] if c not in OSCILLATORY_CHANNELS]

    index = evaluation / 'window_index'
    index_manifest = read_json(index / INDEX_METADATA)
    run_index = run_root / 'window_index'
    assert index_manifest['audit']['dataset_fingerprint'] == manifest['dataset_fingerprint']
    assert index_manifest['audit']['rejected_quality_windows'] == 2
    for name, expected in index_manifest['index_file_sha256'].items():
        assert file_hash(index / name) == expected
        assert file_hash(run_index / name) == expected
    source = ROOT / control['data']['processed_dir']
    rebuilt, rebuilt_rows = build_index(source, control['data'], split['original_subject_order'])
    assert rebuilt['dataset_fingerprint'] == manifest['dataset_fingerprint']
    prepare_index(local_index, rebuilt, rebuilt_rows)
    assert file_hash(local_index / 'windows.csv') == file_hash(index / 'windows.csv')

    native_audit = read_json(native / 'verification.json')
    assert native_audit['passed'] and native_audit['reference_quality_mask_reused']
    assert native_audit['native_64hz_bvp_matches_common_rate_exactly']
    assert native_audit['raw_label_transitions_checked']
    rows = read_rows(index / 'windows.csv')
    native_rows = read_rows(native / 'windows.csv')
    assert len(rows) == len(native_rows) == native_audit['windows'] == 2134
    assert len({r['window_id'] for r in rows}) == len(rows)
    assert Counter(r['subject_id'] for r in rows).keys() == set(split['original_subject_order'])
    assert Counter(int(r['label']) for r in rows) == {0: 1150, 1: 638, 2: 346}
    assert Counter(r['quality_status'] for r in rows) == {'valid': len(rows)}
    native_keys = (*[f'{name}_{side}' for name in BRANCHES for side in ('start', 'end')], 'label')
    for row, raw in zip(rows, native_rows, strict=True):
        assert row_identity(row) == row_identity(raw)
        bounds = native_window_row(row)
        assert all(str(bounds[key]) == raw[key] for key in native_keys)

    summary = read_json(comparator_results / 'summary.json')
    verification = read_json(comparator_results / 'verification.json')
    assert summary['status'] == 'completed' and summary['completed_folds'] == 5
    assert verification['status'] == 'passed'
    old_oof = read_rows(comparator_results / 'oof_predictions.csv')
    assert Counter(map(row_identity, old_oof)) == Counter(map(row_identity, rows))
    best = []
    for fold in split['folds']:
        fid = fold['fold_id']
        fold_dir = run_root / f'seed_42/fold_{fid:02d}'
        meta = read_json(fold_dir / 'metadata.json')
        history = read_rows(fold_dir / 'logs/epochs.csv')
        best.append({
            'fold': fid,
            'best_epoch': meta['best_epoch'],
            'best_val_subject_macro_f1': meta['best_val_subject_macro_f1'],
            'epochs': len(history),
            'batches': len(read_rows(fold_dir / 'logs/iterations.csv')),
            'training_seconds': meta['training_duration_seconds'],
            'trainable_parameters': meta['trainable_parameters'],
            'normalization_sha256': file_hash(fold_dir / 'normalization.json'),
            'checkpoint_sha256': file_hash(fold_dir / 'checkpoints/best.pt'),
        })
    subject = metrics_by_subject(
        [int(x['true_label']) for x in old_oof],
        [int(x['predicted_label']) for x in old_oof],
        [x['subject_id'] for x in old_oof],
    )
    val_mean = float(np.mean([x['best_val_subject_macro_f1'] for x in best]))
    test_mean = float(np.mean([x['macro_f1'] for x in subject.values()]))
    assert np.isclose(test_mean, summary['per_seed']['42']['subject_level']['macro_f1']['mean'], atol=1e-12, rtol=0)
    return {
        'experiment_id': control['experiment']['id'],
        'variant': 'window_zscore',
        'training_group_id': run_root.name,
        'test_evaluation_id': comparator_results.name,
        'effective_config': control,
        'folds': best,
        'mean_best_validation_subject_macro_f1': val_mean,
        'test_subject_macro_f1_mean': test_mean,
        'windows': len(rows),
        'window_ids_and_raw_labels_equal': True,
        'window_zscore_channels': list(OSCILLATORY_CHANNELS),
        'train_zscore_only_channels': unchanged,
        'std_floor': 1e-8,
        'ddof': 0,
        'train_scalers_refitted_and_verified': 0,
        'frozen_index_metadata_sha256': file_hash(index / INDEX_METADATA),
        'frozen_windows_sha256': file_hash(index / 'windows.csv'),
        'common_rate_fingerprint': manifest['dataset_fingerprint'],
        'split_checksum': digest(split),
        'comparison_recorded_device': read_json(run_root / 'seed_42/fold_01/metadata.json').get('device', 'cpu'),
    }


def verify_frozen_comparison(config, split, local_index):
    train, evaluation, native = reference_paths(config)
    record = read_json(train / 'config.json')
    control = record.get('effective_cnn', record.get('effective_model'))
    probe = record['probe']
    assert control['experiment']['model'] == 'cnn1d'
    for key in ('selection', 'split', 'model'):
        assert control[key] == config[key], key
    # The reference remains seed 42 while the native runs vary initialization.
    assert control['training'] == {**config['training'], 'seeds': [42]}, 'training'
    for key in ('window_seconds', 'stride_seconds', 'channels', 'sensors', 'labels'):
        assert control['data'][key] == config['data'][key], key
    unchanged = [c for c in config['data']['channels'] if c not in OSCILLATORY_CHANNELS]
    assert probe['preprocessing'] == {
        'mode': 'window_local_zscore_oscillatory_channels', 'keep_absolute_channels': unchanged,
        'std_floor': 1e-8, 'fit_fold_scaler_after_transform': True}
    assert probe['experiment']['seed'] == 42 and probe['experiment']['early_stopping']
    assert probe['experiment']['epochs_per_variant'] == config['training']['max_epochs']
    recorded_sources = {Path(p).as_posix(): h for p, h in read_json(train / 'source_checksums.json').items()}
    preprocessing_source = 'src/data/window_preprocessing.py'
    expected_preprocessing = recorded_sources[preprocessing_source]
    dataset_type = PreprocessedWindowDataset
    if file_hash(ROOT / preprocessing_source) != expected_preprocessing:
        snapshot = (ROOT / 'runs/native_rate_cnn1d_window_zscore_grouped5fold_v1'
                    / '20261129T143112Z_8c9f8bcf/source' / preprocessing_source)
        if not snapshot.is_file() or file_hash(snapshot) != expected_preprocessing:
            raise ValueError('Frozen Common-rate preprocessing source does not match its recorded SHA-256.')
        spec = spec_from_file_location('_wesad_frozen_window_preprocessing', snapshot)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        dataset_type = module.PreprocessedWindowDataset
    frozen = read_json(evaluation / 'frozen_inputs.json')
    assert frozen['manifest_checksum'] == digest(split)
    assert frozen['dataset_fingerprint'] == record['dataset_fingerprint']
    index = evaluation / 'window_index'
    index_manifest = read_json(index / INDEX_METADATA)
    assert index_manifest['audit']['dataset_fingerprint'] == record['dataset_fingerprint']
    assert index_manifest['audit']['rejected_quality_windows'] == 2
    for name, expected in index_manifest['index_file_sha256'].items():
        assert file_hash(index / name) == expected
        assert file_hash(train / 'window_index' / name) == expected
    source = ROOT / control['data']['processed_dir']
    rebuilt, rebuilt_rows = build_index(source, control['data'], split['original_subject_order'])
    assert rebuilt['dataset_fingerprint'] == record['dataset_fingerprint']
    prepare_index(local_index, rebuilt, rebuilt_rows)
    assert file_hash(local_index / 'windows.csv') == file_hash(index / 'windows.csv')
    native_audit = read_json(native / 'verification.json')
    assert native_audit['passed'] and native_audit['reference_quality_mask_reused']
    assert native_audit['native_64hz_bvp_matches_common_rate_exactly']
    assert native_audit['raw_label_transitions_checked']
    rows = read_rows(index / 'windows.csv')
    native_rows = read_rows(native / 'windows.csv')
    assert len(rows) == len(native_rows) == native_audit['windows'] == 2134
    assert len({r['window_id'] for r in rows}) == len(rows)
    assert Counter(r['subject_id'] for r in rows).keys() == set(split['original_subject_order'])
    assert Counter(int(r['label']) for r in rows) == {0: 1150, 1: 638, 2: 346}
    assert Counter(r['quality_status'] for r in rows) == {'valid': len(rows)}
    native_keys = (*[f'{name}_{side}' for name in BRANCHES for side in ('start', 'end')], 'label')
    for row, raw in zip(rows, native_rows, strict=True):
        assert row_identity(row) == row_identity(raw)
        bounds = native_window_row(row)
        assert all(str(bounds[key]) == raw[key] for key in native_keys)

    training = read_json(train / 'summary.json')
    test_summary = read_json(evaluation / 'summary.json')
    assert training['status'] == test_summary['status'] == 'completed'
    assert training['test_evaluated'] is False and test_summary['training_performed'] is False
    assert read_json(train / 'verification.json')['passed']
    test_verification = read_json(evaluation / 'verification.json')
    assert test_verification['passed']
    test_root = evaluation / 'CNN/window_zscore'
    old_oof = read_rows(test_root / 'oof_predictions.csv')
    assert Counter(map(row_identity, old_oof)) == Counter(map(row_identity, rows))
    source_inputs = {}
    for old_path, checksum in frozen['inputs'].items():
        parts = PureWindowsPath(old_path).parts
        try:
            relative = Path(*parts[parts.index(ROOT.name) + 1:])
        except ValueError:
            continue
        source_inputs[relative.as_posix()] = checksum
    best = []
    for fold in split['folds']:
        fid = fold['fold_id']
        fold_dir = train / f'fold_{fid:02d}' / 'window_zscore'
        history = read_rows(fold_dir / 'epochs.csv')
        stats = next(x for x in training['folds'] if x['fold'] == fid and x['mode'] == 'window_zscore')
        select = SelectionState(config['training']['early_stopping_patience'], config['training']['early_stopping_min_delta'])
        for row in history:
            select.update(float(row['val_subject_macro_f1']), float(row['val_loss']), int(row['epoch']))
        assert select.best_epoch == stats['best_epoch'] and len(history) == stats['epochs']
        assert np.isclose(select.best_score, stats['best_val_subject_f1'], atol=1e-12, rtol=0)
        report = next(x for x in test_verification['checks']
                      if x['model'] == 'CNN' and x['mode'] == 'window_zscore' and x['fold'] == fid)
        assert report['best_epoch'] == select.best_epoch and report['passed']
        assert report['validation_probabilities_replayed_exactly'] and report['test_subjects'] == fold['test']
        for name in ('best.pt', 'normalization.json', 'epochs.csv', 'validation_predictions.csv'):
            path = fold_dir / name
            assert file_hash(path) == source_inputs[path.relative_to(ROOT).as_posix()], path
        state = load_checkpoint(fold_dir / 'best.pt')
        parameters = sum(x.numel() for name, x in state['model'].items()
                         if not name.endswith(('running_mean', 'running_var', 'num_batches_tracked')))
        assert state['epoch'] == select.best_epoch and state['mode'] == 'window_zscore' and parameters == 47075
        scaler = read_json(fold_dir / 'normalization.json')
        train_set = dataset_type(local_index, fold['train'], control['data']['channels'], 'window_zscore')
        refit = ChannelScaler().fit(train_set)
        assert scaler['train_subjects'] == fold['train'] and scaler['ddof'] == 0
        assert scaler['sample_count_per_channel'] == refit.count == len(train_set) * 1920
        for key in ('mean', 'std'):
            np.testing.assert_allclose(getattr(refit, key), scaler[key], atol=5e-8, rtol=1e-6)
        del train_set
        test_rows = [r for r in old_oof if int(r['fold_id']) == fid]
        expected = [r for r in rows if r['subject_id'] in fold['test']]
        metrics = validate_predictions(test_rows, fold, expected)
        stored = read_json(test_root / f'fold_{fid:02d}/test.json')
        for key in ('macro_f1', 'accuracy', 'balanced_accuracy', 'confusion_matrix'):
            np.testing.assert_allclose(metrics[key], stored[key], atol=1e-12, rtol=0)
        best.append({'fold': fid, 'best_epoch': select.best_epoch, 'best_val_subject_macro_f1': select.best_score,
                     'epochs': len(history), 'batches': len(read_rows(fold_dir / 'batches.csv')),
                     'training_seconds': stats['seconds'], 'trainable_parameters': parameters,
                     'normalization_sha256': file_hash(fold_dir / 'normalization.json'),
                     'checkpoint_sha256': file_hash(fold_dir / 'best.pt')})
    subject = metrics_by_subject([int(x['true_label']) for x in old_oof], [int(x['predicted_label']) for x in old_oof],
                                 [x['subject_id'] for x in old_oof])
    val_mean = float(np.mean([x['best_val_subject_macro_f1'] for x in best]))
    test_mean = float(np.mean([x['macro_f1'] for x in subject.values()]))
    assert np.isclose(val_mean, training['means']['window_zscore'], atol=1e-12, rtol=0)
    assert np.isclose(test_mean, test_summary['models']['CNN_window_zscore']['macro_f1'], atol=1e-12, rtol=0)
    return {'experiment_id': control['experiment']['id'], 'variant': 'window_zscore',
            'training_group_id': train.name, 'test_evaluation_id': evaluation.name,
            'effective_config': control, 'folds': best, 'mean_best_validation_subject_macro_f1': val_mean,
            'test_subject_macro_f1_mean': test_mean, 'windows': len(rows), 'window_ids_and_raw_labels_equal': True,
            'window_zscore_channels': list(OSCILLATORY_CHANNELS), 'train_zscore_only_channels': unchanged,
            'std_floor': 1e-8, 'ddof': 0, 'train_scalers_refitted_and_verified': 5,
            'window_zscore_source_sha256': recorded_sources['src/data/window_preprocessing.py'],
            'probe_script_sha256_at_training': recorded_sources['scripts/probe_window_preprocessing.py'],
            'probe_script_sha256_in_checkout': file_hash(ROOT / 'scripts/probe_window_preprocessing.py'),
            'frozen_index_metadata_sha256': file_hash(index / INDEX_METADATA),
            'frozen_windows_sha256': file_hash(index / 'windows.csv'),
            'common_rate_fingerprint': frozen['dataset_fingerprint'], 'split_checksum': digest(split),
            'comparison_recorded_process_memory': None, 'comparison_recorded_device': 'cpu'}
