import pytest
import torch
import yaml

from src.models import build_model
from src.models.cnn_gru import CNNGRUClassifier
from src.utils.config import experiment_folder, load_config


def test_cnn_gru_uses_cnn_sequence_and_backpropagates_through_gru():
    model = CNNGRUClassifier()
    x = torch.randn(2, 14, 1920)

    features = model.feature_extractor(x)
    assert features.shape == (2, 128, 480)
    logits = model(x)
    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()

    logits.sum().backward()
    assert model.feature_extractor[0].weight.grad is not None
    assert model.gru.weight_ih_l0.grad is not None
    assert model.classifier[-1].weight.grad is not None


def test_e3_config_and_factory_match_common_rate_protocol():
    e1 = load_config('experiments/common_rate64_cnn1d_grouped5fold_v1/config.yaml')
    e3 = load_config('experiments/e3_cnn_gru/config.yaml')

    for section in ('data', 'split', 'training', 'selection', 'runtime', 'tracking'):
        assert e3[section] == e1[section]
    assert e3['experiment']['model'] == 'cnn_gru'
    assert e3['preprocessing']['window_zscore'] is True
    assert isinstance(build_model(e3, 14), CNNGRUClassifier)
    assert experiment_folder(e3) == e3['experiment']['id']


@pytest.mark.parametrize('options', [{'hidden_size': 0}, {'hidden_size': True}, {'dropout': 1}])
def test_invalid_cnn_gru_options(options):
    with pytest.raises(ValueError):
        CNNGRUClassifier(**options)


def test_e3_config_rejects_disabling_required_window_zscore(tmp_path):
    config = load_config('experiments/e3_cnn_gru/config.yaml')
    config['preprocessing']['window_zscore'] = False
    path = tmp_path / 'e3.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')

    with pytest.raises(ValueError, match='window_zscore enabled'):
        load_config(path)


def test_e3_config_requires_all_common_rate_channels(tmp_path):
    config = load_config('experiments/e3_cnn_gru/config.yaml')
    config['data']['channels'].pop()
    path = tmp_path / 'e3.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')

    with pytest.raises(ValueError, match='all 14 Common-rate channels'):
        load_config(path)
