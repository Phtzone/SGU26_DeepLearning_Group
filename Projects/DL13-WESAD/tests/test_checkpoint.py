import os
import torch
from src.training.checkpoint import save_checkpoint, load_checkpoint
import src.training.checkpoint as checkpoint
from src.utils.reproducibility import seed_everything, rng_state, restore_rng


def test_atomic_checkpoint_and_rng(tmp_path):
    seed_everything(42)
    state = rng_state()
    expected = torch.rand(3)
    path = tmp_path / 'last.pt'
    save_checkpoint(path, {'rng': state, 'model': {'weight': expected}})
    restored = load_checkpoint(path)
    restore_rng(restored['rng'])
    assert torch.equal(expected, torch.rand(3))
    assert not list(tmp_path.glob('*.tmp'))


def test_atomic_checkpoint_retries_transient_replace_permission_error(tmp_path, monkeypatch):
    real_replace = os.replace
    attempts = 0

    def replace_with_transient_lock(source, destination):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError('temporary file lock')
        return real_replace(source, destination)

    monkeypatch.setattr(checkpoint.os, 'replace', replace_with_transient_lock)
    monkeypatch.setattr(checkpoint.time, 'sleep', lambda _: None)
    path = tmp_path / 'last.pt'

    save_checkpoint(path, {'epoch': 3})

    assert load_checkpoint(path)['epoch'] == 3
    assert attempts == 3
    assert not list(tmp_path.glob('*.tmp'))
