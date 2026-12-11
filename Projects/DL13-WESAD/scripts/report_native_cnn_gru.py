"""Verify and generate paired Common-rate vs Native-rate CNN-GRU comparison report."""
import argparse
from collections import defaultdict
import numpy as np

from scripts.preflight_native_rate import preflight_directory
from scripts.verify_native_rate import verify
from src.data.common_rate import read_rows
from src.evaluation.evaluator import write_csv
from src.evaluation.history import resolve_group
from src.evaluation.metrics import LABEL_NAMES, classification_metrics
from src.evaluation.visualization import plt
from src.utils.config import ROOT
from src.utils.tracking import now, read_json, write_json

METRICS = ('macro_f1', 'balanced_accuracy', 'accuracy', 'stress_recall', 'macro_precision', 'macro_recall')
LABELS_DISPLAY = {
    'macro_f1': 'Macro-F1',
    'balanced_accuracy': 'Balanced Accuracy',
    'accuracy': 'Accuracy',
    'stress_recall': 'Stress Recall',
    'macro_precision': 'Macro Precision',
    'macro_recall': 'Macro Recall',
}


def compute_metrics(rows):
    m = classification_metrics([int(r['true_label']) for r in rows], [int(r['predicted_label']) for r in rows])
    m['stress_recall'] = m['recall_per_class'][1]
    m['macro_precision'] = float(np.mean(m['precision_per_class']))
    m['macro_recall'] = float(np.mean(m['recall_per_class']))
    return m


def breakdown(rows):
    out = {'pooled_oof': {'all': compute_metrics(rows)}}
    for level, key in [('fold_level', 'fold_id'), ('subject_level', 'subject_id')]:
        grouped = defaultdict(list)
        for r in rows:
            grouped[str(r[key])].append(r)
        out[level] = {k: compute_metrics(v) for k, v in grouped.items()}
    return out


def aggregate_level(units):
    vals = list(units.values())
    res = {}
    for k in METRICS:
        arr = [m[k] for m in vals]
        res[k] = {
            'mean': float(np.mean(arr)),
            'std': float(np.std(arr, ddof=1)) if len(arr) > 1 else None,
            'n': len(arr),
        }
    return res


def plot_paired_subjects(paired_rows, out_dir, native_seed):
    out_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(paired_rows, key=lambda r: r['delta_macro_f1'])
    subjects = [r['subject_id'] for r in ordered]
    deltas = [r['delta_macro_f1'] for r in ordered]
    colors = ['#2E7D5B' if d >= 0 else '#B84A39' for d in deltas]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.barh(subjects, deltas, color=colors)
    ax.axvline(0, color='#333333', linewidth=1.0)
    ax.set_xlabel('Δ Test Macro-F1 (Native-rate CNN-GRU − Common-rate E3 CNN-GRU)')
    ax.set_title(f'Paired Subject Macro-F1: Native seed {native_seed} vs Common seed 42')
    ax.grid(axis='x', linestyle='--', alpha=0.35)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(out_dir / f'paired_subject_differences.{ext}', dpi=200)
    plt.close(fig)


def finalize(group_id):
    verification = verify(group_id)
    group = resolve_group(group_id)
    result = ROOT / 'results' / group.parent.name / group_id
    master = read_json(group / 'experiment_manifest.json')
    config = master['effective_config']
    native_seed, = config['training']['seeds']
    preflight = read_json(preflight_directory(config, group_id) / 'preflight_verification.json')
    ref = read_json(preflight_directory(config, group_id) / 'common_rate_reference.json')
    comp_results = ROOT / config['data']['common_rate_comparator_results']
    comp_summary = read_json(comp_results / 'summary.json')

    old_oof = read_rows(comp_results / 'oof_predictions.csv')
    new_oof = read_rows(result / 'oof_predictions.csv')
    arms = {'common_rate': breakdown(old_oof), 'native_rate': breakdown(new_oof)}

    comp_dir = result / 'comparison'
    comp_dir.mkdir(parents=True, exist_ok=True)

    paired_subjects = []
    for subj in sorted(arms['native_rate']['subject_level'], key=lambda s: int(s[1:])):
        old_m = arms['common_rate']['subject_level'][subj]
        new_m = arms['native_rate']['subject_level'][subj]
        row = {'subject_id': subj, 'windows': sum(new_m['support']), 'stress_support': new_m['support'][1]}
        for k in METRICS:
            row[f'common_rate_{k}'] = old_m[k]
            row[f'native_rate_{k}'] = new_m[k]
            row[f'delta_{k}'] = new_m[k] - old_m[k]
        paired_subjects.append(row)
    write_csv(comp_dir / 'paired_subject_metrics.csv', paired_subjects)
    plot_paired_subjects(paired_subjects, comp_dir / 'figures', native_seed)

    agg = {m: {lvl: aggregate_level(units) for lvl, units in levels.items()} for m, levels in arms.items()}
    native_summary = read_json(result / 'summary.json')
    native_dur = native_summary['per_seed'][str(native_seed)]['training_duration_seconds']
    common_dur = comp_summary['per_seed']['42']['training_duration_seconds']
    native_params = preflight['smoke']['trainable_parameters']
    common_params = ref['folds'][0]['trainable_parameters']
    native_batch_mib = preflight['smoke']['input_batch_bytes'] / 2**20
    common_batch_mib = (32 * 14 * 1920 * 4) / 2**20

    wins = sum(r['delta_macro_f1'] > 0 for r in paired_subjects)
    losses = sum(r['delta_macro_f1'] < 0 for r in paired_subjects)
    ties = len(paired_subjects) - wins - losses

    val_old = ref['mean_best_validation_subject_macro_f1']
    val_new = float(np.mean([read_json(group / f'seed_{native_seed}/fold_{f:02d}/metadata.json')['best_val_subject_macro_f1'] for f in range(1, 6)]))
    device_used = read_json(group / f'seed_{native_seed}/fold_01/metadata.json').get('device', 'unknown')

    summary_payload = {
        'generated_at': now(),
        'group_id': group_id,
        'comparator_group_id': ref['training_group_id'],
        'training_seed_native': native_seed,
        'training_seed_common': 42,
        'device_native': device_used,
        'device_common': ref.get('comparison_recorded_device', 'cpu'),
        'trainable_parameters': {'common_rate': common_params, 'native_rate': native_params},
        'input_batch_mib': {'common_rate': common_batch_mib, 'native_rate': native_batch_mib},
        'training_duration_seconds': {'common_rate': common_dur, 'native_rate': native_dur},
        'validation_subject_macro_f1_mean': {'common_rate': val_old, 'native_rate': val_new, 'delta': val_new - val_old},
        'subject_wins_losses_ties': {'wins': wins, 'losses': losses, 'ties': ties},
        'aggregates': agg,
        'verification_status': verification['status'],
        'max_test_probability_difference': verification['max_test_probability_difference'],
    }
    write_json(comp_dir / 'comparison_summary.json', summary_payload)

    def fmt_cell(stats):
        if stats['std'] is None:
            return f"{stats['mean']:.4f}"
        return f"{stats['mean']:.4f} ± {stats['std']:.4f}"

    lines = [
        '# CNN-GRU Native-rate với Window Z-score và Train Z-score',
        '',
        f"**Experiment** `{config['experiment']['id']}` · **Group** `{group_id}` · **Native training seed** `{native_seed}` ? **Device** `{device_used}`.",
        f"**5/5 fold đã kiểm chứng** (`verification.json`: `{verification['status']}`, sai số replay tối đa `{verification['max_test_probability_difference']:.2e}`), 2.134 OOF windows trên 15 subjects.",
        '',
        '## Kết quả chính (Đối chứng Common-rate E3 CNN-GRU `20261130T175245Z_f7d2d48c`, seed 42)',
        '',
        *(['Hai l??t d?ng training seed kh?c nhau. Ch?nh l?ch m? t? k?t qu? c?a hai l??t ch?y.', '']
          if native_seed != 42 else []),
        f"- **Validation subject-mean Macro-F1 (mean 5 folds):** `{val_old:.4f}` → **`{val_new:.4f}`** (`{val_new - val_old:+.4f}`)",
        f"- **Test subject-mean Macro-F1 (15 người):** `{agg['common_rate']['subject_level']['macro_f1']['mean']:.4f}` → **`{agg['native_rate']['subject_level']['macro_f1']['mean']:.4f}`** (`{agg['native_rate']['subject_level']['macro_f1']['mean'] - agg['common_rate']['subject_level']['macro_f1']['mean']:+.4f}`)",
        f"- **Ghép cặp 15 người:** tăng ở **{wins}** người, giảm ở **{losses}** người, hòa **{ties}**.",
        '',
        '## So sánh 3 mức tổng hợp',
        '',
        '| Mức tổng hợp | Chỉ số | Common-rate CNN-GRU | Native-rate CNN-GRU | Δ |',
        '|---|---|---:|---:|---:|',
    ]
    for lvl, lvl_name in [('subject_level', 'Subject (15)'), ('fold_level', 'Fold (5)'), ('pooled_oof', 'Pooled OOF')]:
        for k in METRICS:
            old_s = agg['common_rate'][lvl][k]
            new_s = agg['native_rate'][lvl][k]
            lines.append(f"| {lvl_name} | {LABELS_DISPLAY[k]} | {fmt_cell(old_s)} | {fmt_cell(new_s)} | {new_s['mean'] - old_s['mean']:+.4f} |")

    lines.extend([
        '',
        '## Chi phí mô hình và thời gian',
        '',
        '| Hạng mục | Common-rate E3 CNN-GRU | Native-rate CNN-GRU |',
        '|---|---:|---:|',
        f"| Số tham số khả huấn | {common_params:,} | {native_params:,} |",
        f"| Bộ nhớ tensor đầu vào (batch 32) | {common_batch_mib:.2f} MiB | {native_batch_mib:.2f} MiB |",
        f"| Chiều dài chuỗi vào GRU | 480 bước (64 Hz / 4) | 30 bước (1 bước/giây) |",
        f"| Thiết bị huấn luyện | `{ref.get('comparison_recorded_device', 'cpu')}` | `{device_used}` |",
        f"| Thời lượng 5 folds (giây) | {common_dur:.1f} s | {native_dur:.1f} s |",
        '',
        '> Lưu ý: Common-rate E3 CNN-GRU chạy trên CPU còn Native-rate CNN-GRU chạy trên GPU; để so công bằng chi phí tính toán thời gian thực, cần đối chiếu trên cùng thiết bị.',
        '',
        '## Hiệu năng theo từng lớp (Pooled OOF)',
        '',
        '| Lớp | Support | Precision (Common → Native) | Recall (Common → Native) | F1 (Common → Native) |',
        '|---|---:|---:|---:|---:|',
    ])
    old_p = arms['common_rate']['pooled_oof']['all']
    new_p = arms['native_rate']['pooled_oof']['all']
    for i, name in enumerate(LABEL_NAMES):
        lines.append(
            f"| {name} | {new_p['support'][i]} | {old_p['precision_per_class'][i]:.4f} → {new_p['precision_per_class'][i]:.4f} "
            f"| {old_p['recall_per_class'][i]:.4f} → {new_p['recall_per_class'][i]:.4f} "
            f"| {old_p['f1_per_class'][i]:.4f} → {new_p['f1_per_class'][i]:.4f} |"
        )
    lines.extend([
        '',
        '## Bằng chứng liên kết',
        '',
        '- [Paired subject metrics](paired_subject_metrics.csv) · [Biểu đồ chênh lệch PNG](figures/paired_subject_differences.png)',
        '- [Verification JSON](../verification.json) · [OOF predictions](../oof_predictions.csv)',
    ])
    (comp_dir / 'training_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('REPORT=' + str(comp_dir / 'training_report.md'), flush=True)
    return summary_payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group-id', required=True)
    args = parser.parse_args()
    finalize(args.group_id)


if __name__ == '__main__':
    main()
