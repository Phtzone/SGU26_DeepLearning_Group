from pathlib import Path

import pytest
import torch

from src.models import build_model
from src.utils.config import load_config


@pytest.mark.parametrize('batch', [1, 32])
def test_e3_temporal_layout_gradient_and_reload(batch):
    config = load_config('experiments/common_rate64_cnn_gru_window_zscore_grouped5fold_v1/config.yaml')
    torch.set_num_threads(2)
    model = build_model(config, 14)
    shapes = []
    model.gru.register_forward_pre_hook(lambda _, args: shapes.append(tuple(args[0].shape)))
    x = torch.randn(batch, 14, 1920)
    logits = model(x)
    assert shapes == [(batch, 480, 64)]
    assert logits.shape == (batch, 3)
    loss = torch.nn.functional.cross_entropy(logits, torch.arange(batch) % 3)
    loss.backward()
    for weight in (model.features[0].weight, model.gru.weight_ih_l0):
        assert torch.isfinite(weight.grad).all() and weight.grad.abs().sum() > 0
    torch.optim.Adam(model.parameters()).step()
    restored = build_model(config, 14).eval()
    restored.load_state_dict(model.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(restored(x), model.eval()(x), atol=0, rtol=0)


def test_e3_smoke_train_and_resume_with_window_scaler(tmp_path):
    import numpy as np
    from scripts.e3_validation import dataset, smoke
    from src.data.normalization import ChannelScaler
    from src.evaluation.evaluator import write_csv
    from src.training.trainer import train_fold, completed_fold
    from src.utils.tracking import read_json, write_json

    config = load_config('experiments/common_rate64_cnn_gru_window_zscore_grouped5fold_v1/config.yaml')
    config['training']['max_epochs'] = 1
    config['logging']['console']['enabled'] = False
    config['tracking']['backend'] = 'local'
    config['tracking']['tensorboard']['enabled'] = False
    config['comparison']['scaler_sources'] = [str(tmp_path / 'cnn'), str(tmp_path / 'gru')]
    fold = {'fold_id': 1, 'train': ['S2'], 'validation': ['S3'], 'test': ['S4']}
    index = tmp_path / 'window_index'
    channels = config['data']['channels']
    write_json(index / 'common_rate_index.json', {'audit': {
        'source': str(tmp_path), 'policy': {'channels': channels}, 'notebook_config': {'channels': channels}}})
    for seed, subject in enumerate(['S2', 'S3', 'S4']):
        values = np.random.default_rng(seed).normal(size=(96, 14)).astype('float32')
        np.save(tmp_path / f'{subject}_X.npy', values)
        write_json(index / subject / 'metadata.json', {'cache_key': subject})
        write_csv(index / subject / 'windows.csv', [
            dict(subject_id=subject, window_id=f'{subject}_{i}', label=i, original_label=i+1,
                 start_index=i*32, end_index=(i+1)*32, start_time=i, end_time=i+1,
                 quality_status='valid') for i in range(3)])
    reference = ChannelScaler().fit(dataset(index, fold['train'], config))
    for source in config['comparison']['scaler_sources']:
        reference.save(Path(source) / 'fold_01/window_zscore/normalization.json')
    smoke(tmp_path, config, fold)
    folder = tmp_path / 'seed_42/fold_01'
    train_fold(folder, index, fold, 42, config, 'synthetic')
    assert completed_fold(folder)
    assert read_json(folder / 'normalization.json')['mean'] == reference.mean.tolist()
    assert train_fold(folder, index, fold, 42, config, 'synthetic', resume=True)['completed_epochs'] == 1
