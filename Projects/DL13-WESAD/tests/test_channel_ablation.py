import copy
import numpy as np
import pytest
import torch
import yaml

from src.data.common_rate import CHANNELS, build_index, prepare_index
from src.data.dataset import make_window_dataset
from src.data.normalization import ChannelScaler
from src.evaluation.inference import _apply_standard_preprocessing
from src.models import build_model
from src.utils.config import ROOT, load_config
from scripts.report_rq2_ablation import paired_subject_bootstrap_ci


def _base_rq2_config(zero_channels=None):
    cfg = load_config('experiments/ablation/rq2_full.yaml')
    if zero_channels is not None:
        cfg['preprocessing']['zero_channels'] = list(zero_channels)
    return cfg


def test_rq2_configs_load_and_preserve_parameter_count():
    expected = {
        'rq2_full.yaml': [],
        'rq2_no_eda.yaml': ['chest_EDA', 'wrist_EDA'],
        'rq2_no_cardio.yaml': ['chest_ECG', 'wrist_BVP'],
        'rq2_no_acc.yaml': ['chest_ACC_X', 'chest_ACC_Y', 'chest_ACC_Z', 'wrist_ACC_X', 'wrist_ACC_Y', 'wrist_ACC_Z'],
        'rq2_wrist_only.yaml': ['chest_ACC_X', 'chest_ACC_Y', 'chest_ACC_Z', 'chest_ECG', 'chest_EMG', 'chest_EDA', 'chest_Temp', 'chest_Resp'],
        'rq2_chest_only.yaml': ['wrist_ACC_X', 'wrist_ACC_Y', 'wrist_ACC_Z', 'wrist_BVP', 'wrist_EDA', 'wrist_TEMP'],
    }
    for filename, zero_list in expected.items():
        cfg = load_config(f'experiments/ablation/{filename}')
        assert cfg['experiment']['model'] == 'cnn_gru'
        assert cfg['preprocessing']['window_zscore'] is True
        assert cfg['preprocessing'].get('zero_channels', []) == zero_list
        model = build_model(cfg, 14)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 80227


def test_paired_subject_bootstrap_ci_is_reproducible_and_contains_mean():
    differences = np.asarray([-0.10, -0.02, 0.03, 0.08, 0.12])
    first = paired_subject_bootstrap_ci(differences, resamples=2000, seed=7)
    second = paired_subject_bootstrap_ci(differences, resamples=2000, seed=7)

    assert first == second
    assert first[0] <= differences.mean() <= first[1]


@pytest.mark.parametrize('bad', [
    ['unknown_channel'],
    ['chest_EDA', 'chest_EDA'],
    list(CHANNELS),
    'chest_EDA',
])
def test_invalid_zero_channels_rejected(tmp_path, bad):
    cfg = _base_rq2_config()
    cfg['preprocessing']['zero_channels'] = bad
    p = tmp_path / 'bad.yaml'
    p.write_text(yaml.safe_dump(cfg), encoding='utf-8')
    with pytest.raises(ValueError, match='zero_channels'):
        load_config(p)


def test_zero_channels_masks_only_selected_after_scaler(tmp_path):
    import csv
    from src.utils.tracking import write_json

    channels = list(CHANNELS)
    source = tmp_path / 'source'
    cache = tmp_path / 'index'
    source.mkdir()
    (cache / 'S2').mkdir(parents=True)
    rng = np.random.RandomState(42)
    x = (rng.randn(2880, 14) * 5.0 + 10.0).astype(np.float32)
    np.save(source / 'S2_X.npy', x)
    write_json(cache / 'S2/metadata.json', {'cache_key': 'S2'})
    with (cache / 'S2/windows.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['subject_id', 'window_id', 'label', 'start_index', 'end_index'])
        w.writeheader()
        w.writerow({'subject_id': 'S2', 'window_id': 'S2_0_1920', 'label': 0, 'start_index': 0, 'end_index': 1920})
        w.writerow({'subject_id': 'S2', 'window_id': 'S2_960_2880', 'label': 1, 'start_index': 960, 'end_index': 2880})
    write_json(cache / 'common_rate_index.json', {
        'audit': {'source': str(source), 'notebook_config': {'channels': channels}, 'policy': {'channels': channels}},
    })

    cfg_full = _base_rq2_config([])
    cfg_masked = _base_rq2_config(['chest_EDA', 'wrist_EDA'])

    ds_full = make_window_dataset(cache, ['S2'], cfg_full)
    ds_masked = make_window_dataset(cache, ['S2'], cfg_masked)
    scaler_full = ChannelScaler().fit(ds_full)
    scaler_masked = ChannelScaler().fit(ds_masked)
    np.testing.assert_allclose(scaler_full.mean, scaler_masked.mean, rtol=0, atol=0)
    np.testing.assert_allclose(scaler_full.std, scaler_masked.std, rtol=0, atol=0)

    ds_full.scaler = scaler_full
    ds_masked.scaler = scaler_masked
    w_full, _, _ = ds_full[0]
    w_masked, _, _ = ds_masked[0]
    eda_idx = [CHANNELS.index('chest_EDA'), CHANNELS.index('wrist_EDA')]
    keep_idx = [i for i in range(14) if i not in eda_idx]
    assert torch.all(w_masked[eda_idx] == 0.0)
    assert torch.any(w_full[eda_idx] != 0.0)
    assert torch.equal(w_masked[keep_idx], w_full[keep_idx])

    scaler_dict = {'mean': scaler_full.mean.tolist(), 'std': scaler_full.std.tolist()}
    raw_win = x[:1920].T.copy()
    inf_masked = _apply_standard_preprocessing(raw_win, list(CHANNELS), scaler_dict, True, (), ('chest_EDA', 'wrist_EDA'))
    np.testing.assert_allclose(inf_masked[0], w_masked.numpy(), rtol=1e-6, atol=1e-6)
