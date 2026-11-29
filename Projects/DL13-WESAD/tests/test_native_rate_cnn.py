import csv
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from src.data.multirate_cache import branch_shapes
from src.evaluation.evaluator import evaluate, export_test
from src.evaluation.metrics import classification_metrics
from src.models import build_model
from src.utils.config import load_config


def test_native_config_dispatch_and_gradients():
    config = load_config('experiments/native_rate_cnn1d_window_zscore_grouped5fold_v1/config.yaml')
    model = build_model(config, 14)
    batch = {name: torch.randn(3, *shape) for name, shape in branch_shapes().items()}
    labels = torch.arange(3)
    logits = model(batch)
    assert logits.shape == (3, 3) and torch.isfinite(logits).all()
    nn.functional.cross_entropy(logits, labels).backward()
    for branch in model.branches.values():
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in branch.parameters())
        assert any(torch.count_nonzero(p.grad) for p in branch.parameters())
    before = {name: value.clone() for name, value in model.state_dict().items()}
    metrics, probabilities, indices = evaluate(model, [(batch, labels, labels)], torch.device('cpu'), torch.ones(3))
    assert probabilities.shape == (3, 3) and list(indices) == [0, 1, 2] and metrics['loss'] > 0
    assert not model.training
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())


def test_export_test_accepts_integer_labels_stored_as_strings(tmp_path):
    dataset = SimpleNamespace(subjects=['S2'], rows=[
        {'subject_id': 'S2', 'window_id': f'S2_{i}', 'start_time': 15*i, 'end_time': 15*i+30, 'label': str(i)}
        for i in range(3)])
    labels = [0, 1, 2]
    export_test(tmp_path, dataset, classification_metrics(labels, labels), np.eye(3), labels, fold_id=1)
    with (tmp_path / 'subject_metrics.csv').open(encoding='utf-8', newline='') as stream:
        subject, = csv.DictReader(stream)
    assert subject['subject_id'] == 'S2'
    assert float(subject['macro_f1']) == 1.0 and float(subject['accuracy']) == 1.0
