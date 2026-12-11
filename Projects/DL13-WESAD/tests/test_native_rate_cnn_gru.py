import pytest
import torch
from torch import nn
import yaml

from src.data.multirate_cache import branch_shapes
from src.evaluation.evaluator import evaluate
from src.models import build_model
from src.models.native_cnn_gru import NativeCNNGRU
from src.utils.config import experiment_folder, load_config


def test_native_cnn_gru_config_dispatch_alignment_and_gradients():
    config = load_config('experiments/native_rate_cnn_gru_window_zscore_grouped5fold_v1/config.yaml')
    assert config['experiment']['model'] == 'cnn_gru'
    assert experiment_folder(config) == config['experiment']['id']
    model = build_model(config, 14)
    assert isinstance(model, NativeCNNGRU)

    batch = {name: torch.randn(3, *shape) for name, shape in branch_shapes().items()}
    for name, branch in model.branches.items():
        seq = branch(batch[name])
        assert seq.shape[0] == 3 and seq.shape[2] == 30

    labels = torch.arange(3)
    logits = model(batch)
    assert logits.shape == (3, 3) and torch.isfinite(logits).all()

    nn.functional.cross_entropy(logits, labels).backward()
    for branch in model.branches.values():
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in branch.parameters())
        assert any(torch.count_nonzero(p.grad) for p in branch.parameters())
    assert model.gru.weight_ih_l0.grad is not None and torch.isfinite(model.gru.weight_ih_l0.grad).all()
    assert model.classifier[-1].weight.grad is not None

    before = {name: value.clone() for name, value in model.state_dict().items()}
    metrics, probabilities, indices = evaluate(model, [(batch, labels, labels)], torch.device('cpu'), torch.ones(3))
    assert probabilities.shape == (3, 3) and list(indices) == [0, 1, 2] and metrics['loss'] > 0
    assert not model.training
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())


@pytest.mark.parametrize('options', [{'hidden_size': 0}, {'hidden_size': True}, {'dropout': 1}])
def test_native_cnn_gru_invalid_options(options):
    with pytest.raises(ValueError):
        NativeCNNGRU(**options)


@pytest.mark.parametrize('seed', [43, 44])
def test_native_cnn_gru_training_seed_keeps_split(seed, tmp_path):
    folder = 'experiments/native_rate_cnn_gru_window_zscore_grouped5fold_v1'
    config = load_config(f'{folder}/config_seed{seed}.yaml')
    assert config['training']['seeds'] == [seed]
    assert config['runtime']['device'] == 'cuda'
    base = load_config(f'{folder}/config.yaml')
    assert config['split'] == base['split']
    assert config['training'] == {**base['training'], 'seeds': [seed]}
    config['training']['seeds'] = [43, 44]
    path = tmp_path / 'multi_seed.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    with pytest.raises(ValueError, match='one training seed'):
        load_config(path)
