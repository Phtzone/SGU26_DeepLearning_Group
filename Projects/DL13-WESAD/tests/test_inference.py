"""Unit tests for standalone PyTorch inference and CLI."""
import csv
import json
import numpy as np
import torch

from src.data.common_rate import CHANNELS
from src.data.multirate import BRANCHES
from src.evaluation.inference import StressPredictor
from src.models import build_model
from src.training.checkpoint import save_checkpoint
from src.utils.tracking import write_json
import scripts.predict as predict_cli


def _make_common_rate_checkpoint(tmp_path, model_name='cnn1d', preprocessing=None):
    config = {
        'experiment': {'id': f'test_{model_name}', 'model': model_name, 'status': 'implemented'},
        'data': {
            'source': 'common_rate',
            'sampling_rate': 64,
            'window_seconds': 30,
            'stride_seconds': 15,
            'channels': list(CHANNELS),
        },
        'model': {},
        'preprocessing': preprocessing or {},
    }
    model = build_model(config, len(CHANNELS))
    fold_dir = tmp_path / 'fold_01'
    ckpt_path = fold_dir / 'checkpoints' / 'best.pt'
    save_checkpoint(ckpt_path, {'model': model.state_dict(), 'effective_config': config, 'epoch': 1})
    scaler = {
        'mean': [0.0] * len(CHANNELS),
        'std': [1.0] * len(CHANNELS),
        'train_subjects': ['S2'],
        'sample_count_per_channel': 1920,
    }
    write_json(fold_dir / 'normalization.json', scaler)
    return ckpt_path


def test_predict_common_rate_cnn_window_zscore(tmp_path):
    ckpt = _make_common_rate_checkpoint(tmp_path, 'cnn1d', {'mode': 'window_zscore'})
    predictor = StressPredictor.from_checkpoint(ckpt, device='cpu')
    rng = np.random.default_rng(0)
    window = rng.normal(size=(len(CHANNELS), 1920)).astype(np.float32)

    results = predictor.predict(window)
    assert len(results) == 1
    assert results[0]['predicted_label'] in (0, 1, 2)
    assert results[0]['predicted_class'] in ('baseline', 'stress', 'amusement')
    assert np.isclose(sum(results[0]['probabilities'].values()), 1.0, atol=1e-5)


def test_predict_cnn_gru_variants_and_centering(tmp_path):
    rng = np.random.default_rng(1)
    batch = rng.normal(size=(3, len(CHANNELS), 1920)).astype(np.float32)

    ckpt_2block = _make_common_rate_checkpoint(tmp_path / 'two', 'cnn_gru', {'mode': 'window_zscore'})
    res_2 = StressPredictor.from_checkpoint(ckpt_2block, device='cpu').predict(batch, batch_size=2)
    assert len(res_2) == 3

    ckpt_3block = _make_common_rate_checkpoint(tmp_path / 'three', 'cnn_gru', {'window_zscore': True})
    res_3 = StressPredictor.from_checkpoint(ckpt_3block, device='cpu').predict(batch, batch_size=2)
    assert len(res_3) == 3

    ckpt_center = _make_common_rate_checkpoint(
        tmp_path / 'center',
        'cnn1d',
        {'window_centering': {'enabled': True, 'method': 'median', 'channels': ['chest_Temp']}},
    )
    res_c = StressPredictor.from_checkpoint(ckpt_center, device='cpu').predict(batch)
    assert len(res_c) == 3


def test_predict_native_rate_cnn(tmp_path):
    config = {
        'experiment': {'id': 'test_native', 'model': 'cnn1d', 'status': 'implemented'},
        'data': {'source': 'native_rate', 'channels': list(CHANNELS)},
        'model': {},
        'preprocessing': {'mode': 'window_zscore'},
    }
    model = build_model(config, len(CHANNELS))
    fold_dir = tmp_path / 'native_fold'
    ckpt = fold_dir / 'checkpoints' / 'best.pt'
    save_checkpoint(ckpt, {'model': model.state_dict(), 'effective_config': config, 'epoch': 1})
    scaler = {
        'version': 'native-branch-scaler-v1',
        'mode': 'window_zscore',
        'branches': {
            name: {'mean': [0.0] * len(spec['channels']), 'std': [1.0] * len(spec['channels'])}
            for name, spec in BRANCHES.items()
        },
    }
    write_json(fold_dir / 'normalization.json', scaler)

    rng = np.random.default_rng(2)
    inputs = {
        name: rng.normal(size=(2, len(spec['channels']), 30 * spec['rate'])).astype(np.float32)
        for name, spec in BRANCHES.items()
    }
    results = StressPredictor.from_checkpoint(ckpt, device='cpu').predict(inputs, batch_size=1)
    assert len(results) == 2
    assert all(np.isclose(sum(r['probabilities'].values()), 1.0, atol=1e-5) for r in results)


def test_cli_timeline_json_and_csv(tmp_path):
    ckpt = _make_common_rate_checkpoint(tmp_path, 'cnn1d', {'mode': 'window_zscore'})
    rng = np.random.default_rng(3)
    timeline = rng.normal(size=(3840, len(CHANNELS))).astype(np.float32)
    mask = np.ones(3840, dtype=np.bool_)
    timeline_path = tmp_path / 'S10_X.npy'
    mask_path = tmp_path / 'S10_quality_mask.npy'
    np.save(timeline_path, timeline)
    np.save(mask_path, mask)

    out_json = tmp_path / 'preds.json'
    out_csv = tmp_path / 'preds.csv'
    predict_cli.main([
        '--checkpoint', str(ckpt),
        '--input', str(timeline_path),
        '--quality-mask', str(mask_path),
        '--timeline',
        '--device', 'cpu',
        '--output', str(out_json),
    ])
    payload = json.loads(out_json.read_text(encoding='utf-8'))
    assert payload['metadata']['num_windows'] == 3
    assert len(payload['predictions']) == 3

    predict_cli.main([
        '--checkpoint', str(ckpt),
        '--input', str(timeline_path),
        '--timeline',
        '--max-windows', '2',
        '--device', 'cpu',
        '--output', str(out_csv),
    ])
    with out_csv.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert {'predicted_label', 'predicted_class', 'p_baseline', 'p_stress', 'p_amusement'} <= set(rows[0])
