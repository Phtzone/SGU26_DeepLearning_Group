"""Verify the E3 training path and compare completed folds with frozen baselines."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.evaluate_window_zscore_test import restore_scaler
from src.data.normalization import ChannelScaler
from src.data.window_preprocessing import PreprocessedWindowDataset, verify_reference_scalers
from src.evaluation.evaluator import evaluate, write_csv
from src.evaluation.metrics import LABEL_NAMES, metrics_by_subject
from src.models import build_model
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.optimizer import class_weights, make_optimizer
from src.utils.config import ROOT
from src.utils.reproducibility import seed_everything
from src.utils.tracking import write_json


def dataset(index, subjects, config):
    return PreprocessedWindowDataset(index, subjects, config['data']['channels'], 'window_zscore')


def smoke(group, config, fold):
    """One disposable Train update followed by Validation replay."""
    seed_everything(42, threads=2)
    train = dataset(group / 'window_index', fold['train'], config)
    val = dataset(group / 'window_index', fold['validation'], config)
    scaler = ChannelScaler().fit(train)
    verify_reference_scalers(config, fold, scaler)
    train.scaler = val.scaler = scaler
    model = build_model(config, 14)
    x, y, _ = next(iter(DataLoader(train, batch_size=32)))
    optimizer = make_optimizer(model, config['training'])
    loss = torch.nn.functional.cross_entropy(model(x), y, weight=class_weights(train.labels))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    optimizer.step()
    x, _, _ = next(iter(DataLoader(val, batch_size=32)))
    restored = build_model(config, 14).eval()
    with TemporaryDirectory(dir=group) as tmp, torch.inference_mode():
        path = Path(tmp) / 'smoke.pt'
        logits = model.eval()(x)
        save_checkpoint(path, {'model': model.state_dict()})
        restored.load_state_dict(load_checkpoint(path)['model'])
        torch.testing.assert_close(restored(x), logits, atol=0, rtol=0)
    write_json(group / 'smoke.json', {'fold': fold['fold_id'], 'train_loss': loss.item(),
                                     'validation_batch': len(x), 'train_subjects': scaler.subjects})


def read_predictions(path):
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    indexed = {row['window_id']: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f'Duplicate OOF window in {path}')
    return indexed


def subject_metrics(rows):
    return metrics_by_subject([int(row['true_label']) for row in rows],
                              [int(row['predicted_label']) for row in rows],
                              [row['subject_id'] for row in rows])


def finalize(group, output, config, split):
    frozen = ROOT / config['comparison']['frozen_test']
    current = read_predictions(output / 'oof_predictions.csv')
    if len(current) != 2134:
        raise ValueError('E3 requires all 2134 OOF windows.')
    scores = {'E3': subject_metrics(current.values())}
    for name in ('CNN', 'GRU'):
        prior = read_predictions(frozen / name / 'window_zscore/oof_predictions.csv')
        if current.keys() != prior.keys() or any(
            current[key][col] != prior[key][col] for key in current
            for col in ('subject_id', 'fold_id', 'true_label', 'start_index', 'end_index')
        ):
            raise ValueError(f'OOF identities differ from {name}.')
        scores[name] = subject_metrics(prior.values())

    replayed = set()
    for fold in split['folds']:
        folder = group / 'seed_42' / f"fold_{fold['fold_id']:02d}"
        test = dataset(group / 'window_index', fold['test'], config)
        test.scaler = restore_scaler(folder / 'normalization.json', fold)
        model = build_model(config, 14)
        model.load_state_dict(load_checkpoint(folder / 'checkpoints/best.pt')['model'])
        weights = class_weights(dataset(group / 'window_index', fold['train'], config).labels)
        _, probabilities, indices = evaluate(model, DataLoader(test, batch_size=32), 'cpu', weights)
        keys = [test.rows[i]['window_id'] for i in indices]
        expected = [[float(current[k]['p_' + label]) for label in LABEL_NAMES] for k in keys]
        np.testing.assert_allclose(probabilities, expected, rtol=0, atol=0)
        replayed.update(keys)
    if replayed != current.keys() or set(scores['E3']) != set(split['original_subject_order']):
        raise ValueError('Incomplete E3 replay.')

    paired = []
    for subject in split['original_subject_order']:
        row = {'subject_id': subject}
        for name, subjects in scores.items():
            metrics = subjects[subject]
            row[name] = metrics['macro_f1']
            row[name + '_stress_recall'] = metrics['recall_per_class'][1]
            row[name + '_balanced_accuracy'] = metrics['balanced_accuracy']
        for name in ('CNN', 'GRU'):
            row['delta_' + name] = row['E3'] - row[name]
        paired.append(row)
    write_csv(output / 'paired_subject_metrics.csv', paired)
    lines = ['# CNN-GRU common-rate 64 Hz', '', f"Group `{group.name}`, seed 42, 5 folds, 15 subjects.",
             '', '| Model | Test subject Macro-F1 (mean ± SD) | E3 higher / lower / tied |',
             '|---|---:|---:|']
    for name in scores:
        values = [r[name] for r in paired]
        deltas = np.array([r['E3'] - r[name] for r in paired])
        counts = f'{sum(deltas > 0)} / {sum(deltas < 0)} / {sum(deltas == 0)}' if name != 'E3' else '—'
        lines.append(f'| {name} | {np.mean(values):.4f} ± {np.std(values, ddof=1):.4f} | {counts} |')
    lines.extend(['', 'Checkpoint selection used Validation subject-mean Macro-F1. One training seed.',
                  '[Subject comparisons](paired_subject_metrics.csv) · [OOF and pooled metrics](summary.json)'])
    (output / 'comparison.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_json(output / 'replay_verification.json', {'passed': True, 'folds': 5, 'windows': len(replayed),
                                                    'reference_models': ['CNN', 'GRU'], 'probability_atol': 0})
    (output / 'Research_journal.md').write_text(
        f'# Research Journal\n\nGroup `{group.name}` completed 5 folds. '
        'All 2134 OOF probabilities replayed from the selected checkpoints.\n\n'
        '[Model comparison](comparison.md) · [Verification](replay_verification.json)\n', encoding='utf-8')
