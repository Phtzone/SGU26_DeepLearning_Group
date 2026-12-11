"""Produce paired Common-rate/native-rate results and the verified research journal."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
import os
import posixpath
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from xml.etree import ElementTree
from zipfile import ZipFile

from matplotlib.lines import Line2D
import numpy as np

from scripts.native_rate_reference import reference_paths
from scripts.native_rate_extremes import explain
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


def histories(group, reference, split, verification, ref, training_seed):
    curves, details = {}, []
    for fold in split['folds']:
        fid = fold['fold_id']
        old_dir = reference / f'fold_{fid:02d}/window_zscore'
        folder = group / f'seed_{training_seed}/fold_{fid:02d}'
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


def relative(directory, path):
    return Path(os.path.relpath(path, directory)).as_posix()


def link(directory, label, path):
    return f'[{label}]({relative(directory, path)})'


def fmt(value, digits=4):
    return '—' if value is None else f'{value:.{digits}f}'.replace('.', ',')


def delta(value):
    return f'{value:+.4f}'.replace('.', ',')


def table(header, rows):
    return '\n'.join(['| ' + ' | '.join(header) + ' |',
                      '| ' + ' | '.join('---' for _ in header) + ' |',
                      *('| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows)])


def metric_index(rows):
    return {(r['method'], r['aggregation'], r['metric']): r for r in rows}


def combined_counts(rows, key):
    return {label: sum(predicate(r[key]) for r in rows)
            for label, predicate in [('increased', lambda x: x > 1e-12), ('decreased', lambda x: x < -1e-12),
                                     ('unchanged', lambda x: abs(x) <= 1e-12)]}


def local_datetime(value):
    return datetime.fromisoformat(value).astimezone(timezone(timedelta(hours=7)))


def report_text(group, result, preflight, ref, summary, aggregated, folds, subjects, details, classes, confident, debug, training_seed):
    destination = result / 'comparison'
    v = read_json(result / 'verification.json')
    p = read_json(preflight / 'preflight_verification.json')
    cache_audit = p['normalization']
    names = {'pooled_oof': 'Pooled OOF', 'fold_level': 'Fold (5)', 'subject_level': 'Subject (15)'}
    indices = metric_index(aggregated)
    rows = []
    for level, unit in names.items():
        for key, title in zip(METRICS, NAMES, strict=True):
            old, new = (indices[m, level, key] for m in METHODS)
            displayed = [fmt(r['mean']) + (' ± ' + fmt(r['sample_std']) if r['sample_std'] is not None else '')
                         for r in (old, new)]
            rows.append([unit, title, *displayed, delta(new['mean'] - old['mean'])])
    fold_rows = []
    learning_rows = []
    result_method = lambda fid, method: next(r for r in details if r['fold_id'] == fid and r['method'] == method)
    native = [r for r in details if r['method'] == 'native_rate']
    prior = [r for r in details if r['method'] == 'common_rate']
    for pair in folds:
        fid = int(pair['unit'])
        old, new = (result_method(fid, m) for m in METHODS)
        fold_rows.append([fid, new['test_subjects'], new['epochs'], new['best_epoch'],
                          fmt(new['validation_subject_macro_f1_at_best']),
                          *(fmt(pair[f'native_rate_{k}']) for k in METRICS[:4]),
                          delta(pair['delta_macro_f1'])])
        learning_rows.append([fid, old['best_epoch'], new['best_epoch'],
                              f"{fmt(old['train_loss_at_best'])} → {fmt(new['train_loss_at_best'])}",
                              f"{fmt(old['validation_loss_at_best'])} → {fmt(new['validation_loss_at_best'])}",
                              f"{fmt(old['test_loss'])} → {fmt(new['test_loss'])}",
                              f"{fmt(old['train_validation_gap_at_best'])} → {fmt(new['train_validation_gap_at_best'])}",
                              new['first_epoch_train_f1_ge_099'] or '—', new['min_validation_loss_epoch']])
    class_rows = []
    for name in LABEL_NAMES:
        old, new = (next(r for r in classes if r['class'] == name and r['aggregation'] == 'pooled_oof' and r['method'] == m)
                    for m in METHODS)
        class_rows.append([name, new['support'], *[f"{fmt(old[k])} → {fmt(new[k])}" for k in ('precision','recall','f1')],
                           f"{old['false_negatives']} → {new['false_negatives']}"])
    coverage = sum(r['windows'] for r in subjects)
    grouping = combined_counts(subjects, 'delta_macro_f1')
    first = next(r for r in folds if r['unit'] == '1')
    peak = cache_audit['largest_abs_z']
    peak_note = (f"Max trị tuyệt đối Z {fmt(peak['max_abs_z'], 2)} ở {peak['channel']}, `{peak['window_id']}`, "
                 f"Fold {peak['fold']} {peak['role']}." if peak else 'Không có cửa sổ/kênh vượt ngưỡng 10.')
    elapsed = (datetime.fromisoformat(summary['ended_at'])-datetime.fromisoformat(summary['started_at'])).total_seconds()
    config = p['effective_config']
    subjects_worst = sorted(subjects, key=lambda r: r['native_rate_macro_f1'])[:3]
    poorest = ', '.join(f"{x['unit']} ({fmt(x['native_rate_macro_f1'])})" for x in subjects_worst)
    wrong = [r for r in confident if not r['correct']]
    bad = ', '.join(f"{TITLES[r['method']]} {r['windows']} lỗi, max softmax trung bình {fmt(r['mean_max_probability'])}"
                    for r in wrong)
    high_train = [r['first_epoch_train_f1_ge_099'] for r in native if r['first_epoch_train_f1_ge_099'] is not None]
    val_increase = sum(r['first_epoch_validation_loss_rises'] == 2 for r in native)
    early_loss_min = sum(r['min_validation_loss_epoch'] <= 2 for r in native)
    val_wins = sum(a['validation_subject_macro_f1_at_best'] > b['validation_subject_macro_f1_at_best'] + 1e-12
                   for a, b in zip(native, prior, strict=True))
    high_note = (f"Train Macro-F1 đạt ít nhất 0,99 ở {len(high_train)}/5 fold "
                 f"(epoch đầu từ {min(high_train)} đến {max(high_train)})." if high_train
                 else 'Train Macro-F1 dưới 0,99 trong toàn bộ lịch sử native.')
    regression = preflight / 'pytest_evidence.json'
    clocks = preflight / 'sampling_clock_verification.json'
    clock_note = (' ' + link(destination, 'Header tần số của 15 subject', clocks) + '.') if clocks.is_file() else ''
    tests = ''
    if regression.is_file():
        check = read_json(regression)
        tests = (f"Kiểm thử tập trung {check['passed']} passed, {check['failed']} failed, {check['skipped']} skipped. "
                 + link(destination, 'Kết quả pytest', regression) + '.')
    lines = [
        '# CNN-1D native-rate với Window Z-score và Train Z-score', '',
        f"**Experiment `{group.parent.name}` · Group `{group.name}`.**",
        f"**5/5 fold đã kiểm chứng**, {summary['native_epochs']} epoch, {summary['native_batches']:,} mini-batch, "
        f"{coverage:,} OOF predictions của 15 subject. Thời lượng từ lúc runner bắt đầu đến khi tạo xong hình là {elapsed/60:.1f} phút.",
        '', '## Mục tiêu và đối chứng', '',
        'Đo khả năng tổng quát hóa theo subject của CNN-1D với tín hiệu WESAD ở tần số gốc. '
        f"Đối chứng CNN Common-rate `{ref['training_group_id']}`, variant `window_zscore`, Test hậu kiểm `{ref['test_evaluation_id']}`. "
        'Hai phương pháp dùng cùng cửa sổ, nhãn, split, ngân sách, tiêu chí chọn checkpoint và định nghĩa metrics.',
        '', '**Kết quả chính.** Validation subject-mean Macro-F1 tại best, trung bình qua 5 fold, '
        f"{fmt(summary['common_validation_f1'])} → {fmt(summary['native_validation_f1'])}. "
        f"Test subject-mean Macro-F1 {fmt(summary['common_test_f1'])} → {fmt(summary['native_test_f1'])} "
        f"({delta(summary['native_test_f1']-summary['common_test_f1'])}). "
        f"Macro-F1 tăng ở {grouping['increased']} subject, giảm ở {grouping['decreased']} và giữ nguyên ở {grouping['unchanged']}.",
        '', '## Dữ liệu, chuẩn hóa và kiến trúc', '',
        'Khoảng nửa kín 30 s, stride 15 s. Không resampling đầu vào. 8 kênh ngực 700 Hz × 21.000 mẫu, wrist ACC 32 Hz × 960, '
        'wrist BVP 64 Hz × 1.920, wrist EDA/TEMP 4 Hz × 120. Các lưới lấy mẫu có thể lệch mốc đầu một phần chu kỳ. '
        'Cùng 2.134 cửa sổ với Common-rate sau khi loại hai cửa sổ theo mask đã kiểm.' + clock_note,
        '', 'Window Z-score float64, ddof=0 và std < 1e−8 → 1 ở 10 kênh ACC hai vị trí, ECG, EMG, Resp và BVP. '
        'EDA và Temp hai vị trí giữ giá trị gốc trước scaler Train. Kết quả cục bộ trả về float32. Từng kênh fit riêng trên Train '
        'của mỗi fold và tính cả lượt timestep chồng lấp. Cả 5 scaler khớp preflight qua SHA256 và được fit lại từ Train trong hậu kiểm.',
        '', peak_note + ' ' + link(destination, 'Truy vết cực trị', preflight / 'NORMALIZATION_DIAGNOSTICS.md') + '.', '',
        f"Bốn nhánh Conv1D có {native[0]['parameters']:,} tham số, đối chứng một nhánh có {prior[0]['parameters']:,}. "
        'Cùng head 128 → 64 → 3, ReLU, dropout 0,3 và lớp logits. Conv đầu nhánh ngực stride 16, mọi conv dilation 1. '
        'Pooling trong mô hình thao tác trên đặc trưng.',
        '', ' · '.join((link(destination, 'Kiến trúc, receptive field và chi phí', preflight / 'ARCHITECTURE.md'),
                         link(destination, 'Preflight', preflight / 'PREFLIGHT_REPORT.md'),
                         link(destination, 'Cấu hình', group / 'config.yaml'),
                         link(destination, 'Đối chứng thực tế', preflight / 'common_rate_reference.json'))), '',
        '## Huấn luyện và đánh giá', '',
        f"Seed {config['training']['seeds'][0]}, Adam, batch {config['training']['batch_size']}, LR 0,001 cố định, "
        'weight decay 0,0001, weighted CE, gradient clip 1,0, tối đa 100 epoch và patience 15 với min_delta 0,001. '
        'Chọn checkpoint bằng Validation subject-mean F1 với Validation loss để xử lý hòa. Test chỉ chạy sau chọn best.',
        '', f"Tổng thời lượng các fold được ghi trong native là {summary['native_fold_seconds']:.1f} s, đối chứng {summary['common_fold_seconds']:.1f} s. "
        'Thời lượng nguồn cũ và mới có phạm vi ghi nhận và môi trường máy khác nhau. '
        'Working set của tiến trình native được ghi theo fold. Hồ sơ Common-rate thiếu phép đo working set. '
        f"Tensor đầu vào batch 32 chiếm {p['smoke']['input_batch_bytes']/2**20:.2f} MiB native và {32*14*1920*4/2**20:.2f} MiB Common-rate.",
        '', table(['Fold','Test subjects','Epochs','Best','Val F1/subject','Test F1','Test BA','Test Accuracy','Test Stress Recall','Δ Test F1'], fold_rows),
        '', 'Bảng dưới dùng thứ tự Common-rate → Native-rate. Loss Train tại best là eval CE, còn loss online của mini-batch nằm trong logs. '
        'Best native đã replay riêng Train, Validation và Test. Các checkpoint, Train/Val accuracy, split, coverage và thời gian nằm trong bảng CSV.',
        '', table(['Fold','Best Common','Best Native','Train CE','Val CE','Test CE','Gap tại best','Epoch đầu Train F1 ≥ 0,99 (native)','Epoch min Val CE (native)'], learning_rows),
        '', '[Kết quả theo fold](fold_training_evaluation.csv) · [Chênh lệch Test fold](paired_fold_metrics.csv) · '
        '[Learning curves PNG](figures/learning_curves_comparison.png) · [SVG](figures/learning_curves_comparison.svg).',
        '', '## Test theo subject, fold và OOF', '',
        'Hai mức trung bình dùng SD mẫu, pooled OOF tính một lần trên tất cả cửa sổ. '
        'Cùng ba nhãn cố định và quy tắc zero_division=0 khi một lớp vắng mặt. Balanced Accuracy trùng Macro Recall theo định nghĩa này.',
        '', table(['Đơn vị','Chỉ số','Common-rate','Native-rate','Δ'], rows),
        '', f"Ba subject có Macro-F1 native thấp nhất là {poorest}. Số liệu ghép cặp, support và Stress Recall từng subject nằm trong CSV.",
        '', '[Metrics đủ độ chính xác](metric_aggregation.csv) · [Ghép cặp subject](paired_subject_metrics.csv) · '
        '[Hình chênh lệch subject](figures/paired_subject_differences.svg) · [OOF dự đoán](../oof_predictions.csv).',
        '', '## Sai số lớp và overfitting', '',
        table(['Lớp thật','Support','Precision','Recall','F1','False negatives'], class_rows),
        '', f"Stress Recall Test Fold 1 {fmt(first['common_rate_stress_recall'])} → {fmt(first['native_rate_stress_recall'])}. "
        f"Độ tự tin trên dự đoán sai: {bad}. Xác suất softmax tối đa mô tả độ tự tin của dự đoán.",
        '', f"Gap pooled F1 tại best trung bình {fmt(summary['common_gap'])} → {fmt(summary['native_gap'])}. "
        f"{high_note} Validation loss tăng ngay ở epoch 2 trong {val_increase}/5 fold và đạt min trong hai epoch đầu ở {early_loss_min}/5 fold. "
        f"Validation subject-mean F1 tại best tăng ở {val_wins}/5 fold. "
        'Các số liệu này mô tả độ khớp Train, diễn biến Validation và mức biến thiên giữa các fold.',
        '', '[Metrics theo lớp, fold và subject](class_metrics.csv) · [Confusion counts và row-normalized](confusion_matrices.json) · '
        '[Ma trận OOF SVG](figures/pooled_confusion_comparison.svg) · [Prediction confidence](prediction_confidence.csv).',
        '', '## Kiểm chứng và phạm vi kết luận', '',
        f"{v['checkpoint_count']} checkpoint, {v['tensorboard_files']} event files, {v['figure_count']} cặp hình khoa học. "
        f"Sai số tuyệt đối tối đa của xác suất Test replay {v['max_test_probability_difference']:.3g}. "
        f"Đã xác minh SHA256 của {v['protected_original_files']} tệp đối chứng, input audit và journal được bảo vệ. {tests}",
        '', debug,
        '', 'Đây là so sánh mô tả ở một seed và 15 subject. Test của đối chứng đã được xem trong quá trình hình thành giả thuyết. '
        'Khác biệt biểu diễn cùng với kiến trúc nhánh, receptive field và pooling đều có thể đóng góp vào chênh lệch.',
        '', '[Hậu kiểm checkpoint và OOF](../verification.json) · [Hình khoa học](../enhanced_visualizations/generation_manifest.json) · '
        + link(destination, 'Logs và checkpoints theo fold', group / f'seed_{training_seed}') + '.']
    return '\n'.join(lines) + '\n'


def workbook_headers(template):
    ns = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    relation = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
    output = []
    with ZipFile(template) as archive:
        relationship = {e.get('Id'): e.get('Target') for e in ElementTree.fromstring(archive.read('xl/_rels/workbook.xml.rels'))}
        strings = []
        if 'xl/sharedStrings.xml' in archive.namelist():
            strings = [''.join(t.text or '' for t in node.findall('.//m:t', ns))
                       for node in ElementTree.fromstring(archive.read('xl/sharedStrings.xml'))]
        for sheet in ElementTree.fromstring(archive.read('xl/workbook.xml')).findall('m:sheets/m:sheet', ns):
            target = relationship[sheet.attrib[relation]]
            part = target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/' + target)
            first = ElementTree.fromstring(archive.read(part)).find("m:sheetData/m:row[@r='1']", ns)
            values = {}
            for cell in first.findall('m:c', ns):
                v = cell.findtext('m:v', default='', namespaces=ns)
                if cell.get('t') == 's' and v:
                    v = strings[int(v)]
                elif cell.get('t') == 'inlineStr':
                    v = ''.join(t.text or '' for t in cell.findall('.//m:t', ns))
                if v:
                    values[ord(cell.attrib['r'][0])-ord('A')] = v
            output.append((sheet.attrib['name'], tuple(values.get(i, '') for i in range(max(values)+1))))
    assert [s for s, _ in output] == ['Thí nghiệm','Hình','Nhật ký','Debug','Tham khảo','Việc cần làm']
    return output


def journal(group, result, preflight, summary, aggregated, debug):
    experiment = ROOT / 'experiments' / group.parent.name
    target = experiment / 'Research_journal.md'
    if target.exists() and group.name not in target.read_text(encoding='utf-8'):
        target = experiment / group.name / 'Research_journal.md'
        target.parent.mkdir(exist_ok=True)
    comparison = result / 'comparison'
    date = local_datetime(summary['started_at']).strftime('%d/%m/%Y')
    subject = metric_index(aggregated)
    measures = []
    for m, title in zip(METRICS[:4], NAMES[:4], strict=True):
        s = subject['native_rate','subject_level',m]
        measures.append(f"{title} {fmt(s['mean'])} ± {fmt(s['sample_std'])}")
    evidence = lambda label, path: link(target.parent, label, path)
    name = f'`{group.parent.name}` · `{group.name}`'
    refs = ' · '.join((evidence('Kiểm toán codebase', experiment / 'CODEBASE_AUDIT.md'),
                        evidence('Nhánh Window Z-score đã xác minh', preflight / 'common_rate_reference.json')))
    rows = [
        ['', name, date, '', 'CNN-1D bốn nhánh WESAD giữ tần số gốc. Window Z-score trên 10 kênh và scaler Train trên 14 kênh, grouped 5-fold.',
         'Test theo 15 subject, mean ± SD mẫu. ' + ', '.join(measures) + '.',
         evidence('Config và source snapshot', group / 'source_checksums.json'),
         evidence('Logs', group / 'logs/events.jsonl'), 'Hoàn tất và kiểm chứng 5/5 fold'],
        ['', name, 'Kiến trúc bốn nhánh, learning curves, chênh lệch ghép cặp và confusion OOF.',
         ' · '.join((evidence('Sơ đồ', preflight / 'figures/architecture.svg'),
                     evidence('Hình đối chứng', comparison / 'figures/learning_curves_comparison.svg'),
                     evidence('Danh mục hình', result / 'enhanced_visualizations/generation_manifest.json')))],
        ['', date, '', name, f"Đã kiểm Train-only scaler, chạy {summary['native_epochs']} epoch và {summary['native_batches']:,} mini-batch.",
         f"2.134 OOF. Val F1/subject {fmt(summary['common_validation_f1'])} → {fmt(summary['native_validation_f1'])}. "
         f"Gap tại best {fmt(summary['common_gap'])} → {fmt(summary['native_gap'])}.",
         evidence('Báo cáo', comparison / 'training_report.md'), 'Xem chênh lệch cùng subject và sai số Stress.'],
        ['', date, name, debug['issue'], debug['cause'], debug['fix'], debug['retest'], evidence('Bằng chứng', debug['path'])],
        ['', refs, 'WESAD ba lớp và chung 2.134 cửa sổ.', 'Giữ split, chọn best bằng Validation và chỉ fit scaler trên Train.',
         'Ghép cặp từng Test subject.',
         f"Common-rate Window Z-score có Val F1/subject {fmt(summary['common_validation_f1'])}, Test F1/subject {fmt(summary['common_test_f1'])}.",
         'So sánh mô tả với kiến trúc khác nhau và một seed.'],
        ['', 'Xem độ ổn định lặp lại và sai số Stress theo subject.', '',
         evidence('Chênh lệch ghép cặp', comparison / 'paired_subject_metrics.csv'),
         'Xác định tiêu chí bằng Validation trước lượt kiểm chứng tiếp theo.', 'Chờ review'],
    ]
    template = ROOT.parent / 'Research_journal.xlsx'
    original = file_hash(template)
    chunks = ['# Research Journal']
    for i, ((sheet, fields), values) in enumerate(zip(workbook_headers(template), rows, strict=True), 1):
        assert len(fields) == len(values) and fields[0] == values[0] == ''
        assert all(value == '' for key, value in zip(fields, values, strict=True) if key.casefold() == 'người làm')
        assert all('|' not in value and '\n' not in value for value in values)
        chunks.extend((f'## {i}. {sheet}', table(fields, [values])))
    content = '\n\n'.join(chunks) + '\n'
    if target.exists():
        assert target.read_text(encoding='utf-8') == content, 'Existing native Research Journal differs.'
    else:
        with target.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(content)
    assert target.read_text(encoding='utf-8') == content and file_hash(template) == original
    return target


def debug_note(preflight, group):
    cache_log = preflight / 'cache_preparation.log'
    errors = preflight / 'preflight_failures.log'
    runner = group / 'logs/errors.log'
    prior = cache_log.is_file() and 'FileHandler is not a context manager' in cache_log.read_text(encoding='utf-8')
    recovery = preflight / 'test_export_recovery.json'
    if recovery.is_file():
        context = ' Trước đó, wrapper tạo cache được chạy lại sau khi sửa cách đóng FileHandler.' if prior else ''
        return {'issue': 'Fold 1 vướng xuất metrics theo subject sau epoch 23.',
                'cause': 'Nhãn trong metadata native được lưu dạng chuỗi.',
                'fix': 'Ép true_label về số nguyên tại export, rồi resume cùng group.' + context,
                'retest': 'Checkpoint last, tensor best và 431 prediction byte-identical. Không chạy thêm epoch Fold 1.',
                'path': recovery}
    if errors.is_file() or runner.stat().st_size:
        path = errors if errors.is_file() else runner
        return {'issue': 'Có lần thực thi kỹ thuật chưa đạt.', 'cause': 'Chi tiết và traceback được giữ trong nhật ký.',
                'fix': 'Tiếp tục sau khi xác minh lại đầu vào và checkpoint hiện hành.',
                'retest': 'Đã qua hậu kiểm đủ 5 fold.', 'path': path}
    if prior:
        return {'issue': 'Lỗi FileHandler trước khi tạo cache.', 'cause': 'Wrapper dùng context manager với FileHandler.',
                'fix': 'Đóng handler tường minh rồi chạy lại.', 'retest': 'SHA256 raw/cache và 5 fold đều đạt.', 'path': cache_log}
    return {'issue': 'Không ghi nhận lỗi thực thi ở cấp group.', 'cause': '', 'fix': '',
            'retest': 'Đã hậu kiểm 5 fold và OOF.', 'path': group / 'logs/events.jsonl'}


def finalize(group_id):
    group = resolve_group(group_id)
    result = ROOT / 'results' / group.parent.name / group_id
    manifest = read_json(group / 'experiment_manifest.json')
    config = manifest['effective_config']
    training_seed, = config['training']['seeds']
    preflight = preflight_directory(config, group_id)
    verification = read_json(result / 'verification.json') if (result / 'verification.json').exists() else verify(group_id)
    assert verification['status'] == 'passed' and verification['group_id'] == group_id
    ref = read_json(preflight / 'common_rate_reference.json')
    explain(preflight, Path(manifest['cache_path']))
    reference_train, reference_test, _ = reference_paths(config)
    split = read_json(group / 'split_manifest.json')
    predictions = {'common_rate': read_rows(reference_test / 'CNN/window_zscore/oof_predictions.csv'),
                   'native_rate': read_rows(result / 'oof_predictions.csv')}
    arms = {m: breakdown(rows) for m, rows in predictions.items()}
    aggregate, classes, confusion = metric_tables(arms)
    paired_folds, paired_subjects = (pair_rows(arms, level) for level in ('fold_level', 'subject_level'))
    curves, details = histories(group, reference_train, split, verification, ref, training_seed)
    for row in details:
        test = arms[row['method']]['fold_level'][str(row['fold_id'])]
        row.update({f'test_{metric}': test[metric] for metric in METRICS})
    for row in paired_subjects:
        row['fold_id'], = {r['fold_id'] for r in predictions['native_rate'] if r['subject_id'] == row['unit']}
    index = metric_index(aggregate)
    assert np.isclose(index['common_rate','subject_level','macro_f1']['mean'], ref['test_subject_macro_f1_mean'])
    events = [json.loads(s) for s in (group / 'logs/events.jsonl').read_text(encoding='utf-8').splitlines()]
    comparison = result / 'comparison'
    summary = {'status': 'verified', 'group_id': group_id, 'verified_folds': 5,
               'started_at': next(row['timestamp'] for row in events if row['event'] == 'experiment_start'),
               'ended_at': next(row['timestamp'] for row in reversed(events) if row['event'] == 'experiment_end'),
               'subject_changes': {m: combined_counts(paired_subjects, 'delta_' + m) for m in METRICS}}
    for method, key in [('common_rate','common'), ('native_rate','native')]:
        rows = [r for r in details if r['method'] == method]
        summary.update({f'{key}_validation_f1': float(np.mean([r['validation_subject_macro_f1_at_best'] for r in rows])),
                        f'{key}_test_f1': index[method,'subject_level','macro_f1']['mean'],
                        f'{key}_test_f1_sd': index[method,'subject_level','macro_f1']['sample_std'],
                        f'{key}_gap': float(np.mean([r['train_validation_gap_at_best'] for r in rows])),
                        f'{key}_epochs': sum(r['epochs'] for r in rows), f'{key}_batches': sum(r['batches'] for r in rows),
                        f'{key}_fold_seconds': sum(r['seconds'] for r in rows), f'{key}_parameters': rows[0]['parameters']})
    debug = debug_note(preflight, group)
    evidence = f"**Nhật ký kỹ thuật.** {debug['issue']} {debug['fix']} {link(comparison, 'Chi tiết', debug['path'])}."
    if not comparison.exists():
        with TemporaryDirectory(dir=result, prefix='.native-report-') as temporary:
            stage = Path(temporary) / 'comparison'
            (stage / 'figures').mkdir(parents=True)
            confident = confidence(predictions)
            for filename, values in [('metric_aggregation.csv', aggregate), ('class_metrics.csv', classes),
                                     ('paired_fold_metrics.csv', paired_folds), ('paired_subject_metrics.csv', paired_subjects),
                                     ('fold_training_evaluation.csv', details), ('prediction_confidence.csv', confident)]:
                write_csv(stage / filename, values)
            write_json(stage / 'confusion_matrices.json', {'labels': LABEL_NAMES, 'methods': confusion})
            figures = comparison_figures(stage / 'figures', curves, details, paired_subjects, confusion, group_id)
            summary['figure_hashes'] = {p.relative_to(stage).as_posix(): file_hash(p) for p in figures}
            summary['analysis_source_sha256'] = file_hash(Path(__file__))
            write_json(stage / 'comparison_summary.json', summary)
            text = report_text(group, result, preflight, ref, summary, aggregate, paired_folds, paired_subjects,
                               details, classes, confident, evidence, training_seed)
            (stage / 'training_report.md').write_text(text, encoding='utf-8')
            stage.rename(comparison)
    else:
        summary = read_json(comparison / 'comparison_summary.json')
        assert summary['group_id'] == group_id and summary['status'] == 'verified'
        assert all(file_hash(comparison / name) == h for name, h in summary['figure_hashes'].items())
    research = journal(group, result, preflight, summary, aggregate, debug)
    report = comparison / 'training_report.md'
    for doc in (research, report):
        for filename in re.findall(r'\]\(([^)]+)\)', doc.read_text(encoding='utf-8')):
            assert Path(os.path.normpath(doc.parent / filename)).exists(), filename
    marker = result / 'delivery_verification.json'
    if not marker.exists():
        files = {*comparison.rglob('*'), research, result / 'verification.json', preflight / 'preflight_verification.json',
                 preflight / 'NORMALIZATION_DIAGNOSTICS.md', preflight / 'sampling_clock_verification.json',
                 preflight / 'normalization_extreme_evidence.json', *list((preflight / 'figures').glob('extreme_native_trace.*'))}
        write_json(marker, {'status': 'complete', 'group_id': group_id, 'verified_at': now(),
                           'report': (comparison / 'training_report.md').relative_to(ROOT).as_posix(),
                           'research_journal': research.relative_to(ROOT).as_posix(),
                           'artifact_sha256': {p.relative_to(ROOT).as_posix(): file_hash(p) for p in sorted(files) if p.is_file()}})
    else:
        evidence = read_json(marker)
        assert evidence['status'] == 'complete' and evidence['group_id'] == group_id
        assert all(file_hash(ROOT / p) == h for p, h in evidence['artifact_sha256'].items())
    print('COMPLETE ' + group_id, flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group-id', required=True)
    finalize(parser.parse_args().group_id)


if __name__ == '__main__':
    main()
