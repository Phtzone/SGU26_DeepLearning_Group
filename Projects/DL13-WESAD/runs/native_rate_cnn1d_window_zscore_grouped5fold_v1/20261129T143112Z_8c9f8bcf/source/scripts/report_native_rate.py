"""Produce paired Common-rate/native-rate results and the verified research journal."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZipFile

from matplotlib.lines import Line2D
import numpy as np

from scripts.native_rate_reference import reference_paths
from scripts.preflight_native_rate import preflight_directory
from scripts.verify_native_rate import verify
from src.data.common_rate import read_rows
from src.evaluation.enhanced_visualization import row_normalize
from src.evaluation.evaluator import write_csv
from src.evaluation.history import resolve_group
from src.evaluation.metrics import LABEL_NAMES, classification_metrics
from src.evaluation.visualization import plt
from src.utils.config import ROOT
from src.utils.tracking import file_hash, now, read_json, write_json


METHODS = ('common_rate', 'native_rate')
TITLES = {'common_rate': 'Common-rate', 'native_rate': 'Native-rate'}
COLORS = {'common_rate': '#355D7C', 'native_rate': '#AB4933'}
METRICS = ('macro_f1', 'balanced_accuracy', 'accuracy', 'stress_recall', 'macro_precision', 'macro_recall')
NAMES = ('Macro-F1', 'Balanced Accuracy', 'Accuracy', 'Stress Recall', 'Macro Precision', 'Macro Recall')


def metrics(rows):
    report = classification_metrics([int(r['true_label']) for r in rows], [int(r['predicted_label']) for r in rows])
    report['stress_recall'] = report['recall_per_class'][1]
    report['macro_precision'] = float(np.mean(report['precision_per_class']))
    report['macro_recall'] = float(np.mean(report['recall_per_class']))
    return report


def breakdown(rows):
    output = {'pooled_oof': {'all': metrics(rows)}}
    for level, key in [('fold_level', 'fold_id'), ('subject_level', 'subject_id')]:
        units = defaultdict(list)
        for row in rows:
            units[row[key]].append(row)
        output[level] = {k: metrics(v) for k, v in units.items()}
    return output


def metric_tables(arms):
    aggregates, by_class, confusion = [], [], {}
    for method, levels in arms.items():
        confusion[method] = {}
        for level, units in levels.items():
            results = list(units.values())
            for key in METRICS:
                values = [m[key] for m in results]
                aggregates.append({'method': method, 'aggregation': level, 'n': len(values), 'metric': key,
                                   'mean': float(np.mean(values)),
                                   'sample_std': float(np.std(values, ddof=1)) if len(values) > 1 else None})
            confusion[method][level] = {}
            for unit, m in units.items():
                matrix = m['confusion_matrix']
                confusion[method][level][unit] = {'counts': matrix, 'row_normalized': row_normalize(matrix).tolist()}
                for i, label in enumerate(LABEL_NAMES):
                    by_class.append({'method': method, 'aggregation': level, 'unit': unit, 'class': label,
                                     'precision': m['precision_per_class'][i], 'recall': m['recall_per_class'][i],
                                     'f1': m['f1_per_class'][i], 'support': m['support'][i],
                                     'false_negatives': m['support'][i] - matrix[i][i]})
    return aggregates, by_class, confusion


def pair_rows(arms, level):
    before, after = (arms[m][level] for m in METHODS)
    assert before.keys() == after.keys()
    rows = []
    for key, old in before.items():
        new = after[key]
        assert old['support'] == new['support']
        row = {'unit': key, 'windows': sum(new['support']), 'stress_support': new['support'][1]}
        for metric in METRICS:
            row.update({f'common_rate_{metric}': old[metric], f'native_rate_{metric}': new[metric],
                        f'delta_{metric}': new[metric] - old[metric]})
        rows.append(row)
    return rows


def confidence(rows_by_method):
    result = []
    for method, rows in rows_by_method.items():
        for correct in (False, True):
            scores = [max(float(r['p_' + c]) for c in LABEL_NAMES) for r in rows
                      if (r['true_label'] == r['predicted_label']) == correct]
            result.append({'method': method, 'correct': correct, 'windows': len(scores),
                           'mean_max_probability': float(np.mean(scores)) if scores else None,
                           'p50_max_probability': float(np.median(scores)) if scores else None,
                           'confidence_ge_0_9': sum(s >= .9 for s in scores)})
    return result


def histories(group, reference, split, verification, ref):
    curves, details = {}, []
    for fold in split['folds']:
        fid = fold['fold_id']
        old_dir = reference / f'fold_{fid:02d}/window_zscore'
        folder = group / f'seed_42/fold_{fid:02d}'
        metadata = read_json(folder / 'metadata.json')
        old = read_rows(old_dir / 'epochs.csv')
        new = read_rows(folder / 'logs/epochs.csv')
        curves[fid] = {}
        older = next(x for x in ref['folds'] if x['fold'] == fid)
        replay = next(x for x in verification['folds'] if x['fold_id'] == fid)
        for method, rows, best in [('common_rate', old, older['best_epoch']), ('native_rate', new, metadata['best_epoch'])]:
            loss_key = 'train_eval_loss' if method == 'native_rate' else 'train_loss'
            history = [{'epoch': int(row['epoch']), 'train_loss': float(row[loss_key]), 'val_loss': float(row['val_loss']),
                        'train_f1': float(row['train_macro_f1']), 'val_f1': float(row['val_macro_f1']),
                        'val_subject_f1': float(row['val_subject_macro_f1'])} for row in rows]
            best_row = next(x for x in history if x['epoch'] == best)
            info = {'fold_id': fid, 'method': method,
                    'train_subjects': ' '.join(fold['train']), 'validation_subjects': ' '.join(fold['validation']),
                    'test_subjects': ' '.join(fold['test']), 'epochs': len(history), 'best_epoch': best,
                    'train_loss_at_best': best_row['train_loss'], 'validation_loss_at_best': best_row['val_loss'],
                    'train_macro_f1_at_best': best_row['train_f1'], 'validation_pooled_macro_f1_at_best': best_row['val_f1'],
                    'validation_subject_macro_f1_at_best': best_row['val_subject_f1'],
                    'train_validation_gap_at_best': best_row['train_f1'] - best_row['val_f1'],
                    'train_validation_gap_at_last': history[-1]['train_f1'] - history[-1]['val_f1'],
                    'first_epoch_train_f1_ge_099': next((h['epoch'] for h in history if h['train_f1'] >= .99), None),
                    'min_validation_loss_epoch': min(history, key=lambda r: r['val_loss'])['epoch'],
                    'first_epoch_validation_loss_rises': next((b['epoch'] for a, b in zip(history, history[1:])
                                                               if b['val_loss'] > a['val_loss']), None)}
            if method == 'native_rate':
                ms = replay['metrics_at_best_replayed']
                info.update(batches=replay['iterations']['committed_iterations'],
                            seconds=metadata['training_duration_seconds'],
                            parameters=metadata['trainable_parameters'],
                            test_loss=ms['test']['loss'], train_accuracy=ms['train']['accuracy'],
                            validation_accuracy=ms['validation']['accuracy'],
                            train_windows=metadata['window_counts']['train'],
                            validation_windows=metadata['window_counts']['validation'], test_windows=metadata['window_counts']['test'],
                            early_stopped=int(rows[-1]['early_stopping_counter']) >= metadata['effective_config']['training']['early_stopping_patience'],
                            best_checkpoint=replay['checkpoints']['best']['path'],
                            process_peak_working_set_bytes=metadata['process_memory']['process_peak_working_set_bytes'])
            else:
                _, test_path, _ = reference_paths(metadata['effective_config'])
                test = read_json(test_path / f'CNN/window_zscore/fold_{fid:02d}/test.json')
                val = read_rows(old_dir / 'validation_predictions.csv')
                info.update(batches=older['batches'], seconds=older['training_seconds'],
                            parameters=older['trainable_parameters'], test_loss=test['loss'], train_accuracy=None,
                            validation_accuracy=sum(v['true_label'] == v['predicted_label'] for v in val) / len(val),
                            train_windows=metadata['window_counts']['train'],
                            validation_windows=metadata['window_counts']['validation'], test_windows=metadata['window_counts']['test'],
                            early_stopped=len(history) < ref['effective_config']['training']['max_epochs'],
                            best_checkpoint=(old_dir / 'best.pt').relative_to(ROOT).as_posix(),
                            process_peak_working_set_bytes=None)
            curves[fid][method] = history
            details.append(info)
    return curves, details


def comparison_figures(folder, curves, details, paired, confusion, group_id):
    outputs = []

    def save(name, figure):
        for extension in ('png', 'svg'):
            path = folder / f'{name}.{extension}'
            figure.savefig(path, dpi=180)
            outputs.append(path)
        plt.close(figure)

    fig, axes = plt.subplots(3, 5, figsize=(15, 9), layout='constrained', sharex='col')
    for fid, arms in curves.items():
        col = fid - 1
        axes[0, col].set_title(f'Fold {fid}')
        for method, history in arms.items():
            xs = [r['epoch'] for r in history]
            color = COLORS[method]
            info = next(r for r in details if r['method'] == method and r['fold_id'] == fid)
            ax = axes[0, col]
            ax.plot(xs, [r['train_loss'] for r in history], ls='--', color=color, linewidth=1)
            ax.plot(xs, [r['val_loss'] for r in history], color=color, linewidth=1)
            ax.set_yscale('symlog', linthresh=.001)
            ax = axes[1, col]
            ax.plot(xs, [r['val_subject_f1'] for r in history], color=color, linewidth=1.2)
            best = info['best_epoch']
            ax.scatter([best], [history[best-1]['val_subject_f1']], color=color, s=18, zorder=3)
            axes[2, col].plot(xs, [r['train_f1'] - r['val_f1'] for r in history], color=color)
            axes[2, col].axvline(best, color=color, alpha=.4, ls=':')
        for ax in axes[:, col]:
            ax.grid(axis='y', alpha=.25)
        axes[2, col].set_xlabel('Epoch')
    for ax, name in zip(axes[:, 0], ['Weighted CE', 'Validation subject-mean Macro-F1', 'Train–Validation pooled F1 gap']):
        ax.set_ylabel(name)
    legend = [Line2D([0], [0], color=COLORS[m], label=TITLES[m]) for m in METHODS]
    legend += [Line2D([0], [0], color='.25', ls='--', label='Train loss'),
               Line2D([0], [0], color='.25', marker='o', ls='', label='Best epoch')]
    axes[0, -1].legend(handles=legend, fontsize=7)
    fig.suptitle(f'CNN-1D · Common-rate vs Native-rate · {group_id}')
    save('learning_curves_comparison', fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout='constrained')
    subjects = [r['unit'] for r in paired]
    for ax, metric, title in zip(axes, ('macro_f1', 'stress_recall'), ('Macro-F1', 'Stress Recall')):
        v = [r[f'delta_{metric}'] for r in paired]
        ax.bar(subjects, v, color=['#23756C' if x >= 0 else '#B14F3C' for x in v])
        ax.axhline(0, color='.5', linewidth=.8)
        ax.set(ylabel='Native-rate − Common-rate', title=title)
        ax.tick_params(axis='x', labelrotation=45)
    fig.suptitle(f'Paired Test outcomes for the same 15 subjects · {group_id}')
    save('paired_subject_differences', fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.7), layout='constrained')
    for method, ax in zip(METHODS, axes, strict=True):
        mat = np.array(confusion[method]['pooled_oof']['all']['row_normalized'])
        ax.imshow(mat, cmap='Blues', vmin=0, vmax=1)
        ax.set(xticks=range(3), yticks=range(3), xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
               xlabel='Predicted', ylabel='True', title=TITLES[method])
        for i, j in np.ndindex(mat.shape):
            ax.text(j, i, f'{mat[i,j]:.1%}', ha='center', va='center', color='white' if mat[i,j] > .6 else '#202D39')
    fig.suptitle(f'Pooled OOF row-normalized confusion · {group_id}')
    save('pooled_confusion_comparison', fig)
    return outputs
