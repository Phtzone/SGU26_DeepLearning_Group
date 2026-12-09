"""Verify and generate publication-ready RQ2 sensor-ablation report and figures."""
import argparse
import copy
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scripts.verify_common_rate import verify as verify_common_rate
from scripts.verify_e1_baseline import safe_load_checkpoint
from src.data.common_rate import read_rows
from src.data.dataset import make_window_dataset
from src.data.normalization import ChannelScaler
from src.data.splits import load_manifest
from src.evaluation.evaluator import evaluate, write_csv
from src.evaluation.history import resolve_group
from src.evaluation.metrics import LABEL_NAMES, classification_metrics, metrics_by_subject
from src.models import build_model
from src.utils.config import ROOT
from src.utils.tracking import now, read_json, write_json

plt.rcParams['font.sans-serif'] = ['Segoe UI', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

VARIANT_META = {
    'full': ('Đầy đủ 14 kênh (Full)', '— (0 kênh)', 14),
    'no_eda': ('Bỏ EDA (no_eda)', 'chest_EDA, wrist_EDA (2)', 12),
    'no_cardio': ('Bỏ tim mạch (no_cardio)', 'chest_ECG, wrist_BVP (2)', 12),
    'no_acc': ('Bỏ gia tốc (no_acc)', 'chest/wrist ACC X,Y,Z (6)', 8),
    'wrist_only': ('Chỉ cổ tay (wrist_only)', '8 kênh ngực RespiBAN (8)', 6),
    'chest_only': ('Chỉ ngực (chest_only)', '6 kênh cổ tay E4 (6)', 8),
}

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261209


def paired_subject_bootstrap_ci(values, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """Return a percentile CI for a paired mean difference, resampling subjects."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError('Paired subject differences must be a finite 1D array with at least two subjects.')
    if resamples < 1:
        raise ValueError('resamples must be positive.')

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(resamples, values.size))
    bootstrap_means = values[indices].mean(axis=1)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    return float(low), float(high)


def replay_group_probabilities(group_id):
    """Replay every best checkpoint across all seeds/folds and check exact Test probability match."""
    import os
    group = resolve_group(group_id)
    manifest = read_json(group / 'experiment_manifest.json')
    config = manifest['effective_config']
    if config['runtime'].get('deterministic') and torch.cuda.is_available():
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(bool(config['runtime'].get('deterministic', True)))
    split = load_manifest(group / 'split_manifest.json')
    cache = Path(manifest['cache_path'])
    zero_channels = list(config.get('preprocessing', {}).get('zero_channels') or ())

    max_diff = 0.0
    checked_folds = 0
    for seed in config['training']['seeds']:
        for fold in split['folds']:
            fid = fold['fold_id']
            folder = group / f'seed_{seed}/fold_{fid:02d}'
            meta = read_json(folder / 'metadata.json')
            device = torch.device(meta['device'])
            best = safe_load_checkpoint(folder / 'checkpoints/best.pt')
            scaler_json = read_json(folder / 'normalization.json')
            scaler = ChannelScaler()
            scaler.mean = np.asarray(scaler_json['mean'], dtype=np.float32)
            scaler.std = np.asarray(scaler_json['std'], dtype=np.float32)

            test_ds = make_window_dataset(cache, fold['test'], config)
            test_ds.scaler = scaler
            if zero_channels:
                sample_x, _, _ = test_ds[0]
                for ch in zero_channels:
                    idx = config['data']['channels'].index(ch)
                    assert torch.all(sample_x[idx] == 0.0), f'Channel {ch} not zeroed in {group_id} fold {fid}'

            model = build_model(config, test_ds.input_channels).to(device)
            model.load_state_dict(best['model'], strict=True)
            weights = torch.tensor(meta['class_weights'], device=device)
            loader = DataLoader(test_ds, batch_size=config['training']['batch_size'], shuffle=False)
            _, probs, _ = evaluate(model, loader, device, weights)
            recorded = read_rows(folder / 'metrics/predictions.csv')
            rec_probs = np.asarray([[float(r['p_' + c]) for c in LABEL_NAMES] for r in recorded], dtype=np.float64)
            diff = float(np.max(np.abs(probs.astype(np.float64) - rec_probs)))
            assert diff <= 1e-5, f'Replay mismatch {diff} in {group_id} seed {seed} fold {fid}'
            np.testing.assert_array_equal(probs.argmax(axis=1), [int(r['predicted_label']) for r in recorded])
            max_diff = max(max_diff, diff)
            checked_folds += 1
    return {'group_id': group_id, 'replayed_folds': checked_folds, 'max_test_probability_difference': max_diff, 'zero_channels_verified': zero_channels}


def summarize_oof(oof_rows, seeds):
    per_seed = {}
    subj_by_seed = defaultdict(list)
    for seed in seeds:
        srows = [r for r in oof_rows if str(r['training_seed']) == str(seed)]
        y_true = [int(r['true_label']) for r in srows]
        y_pred = [int(r['predicted_label']) for r in srows]
        subjs = [r['subject_id'] for r in srows]
        pooled = classification_metrics(y_true, y_pred)
        by_subj = metrics_by_subject(y_true, y_pred, subjs)
        per_seed[seed] = {
            'subject_macro_f1': float(np.mean([m['macro_f1'] for m in by_subj.values()])),
            'subject_macro_f1_sd': float(np.std([m['macro_f1'] for m in by_subj.values()], ddof=1)),
            'subject_balanced_accuracy': float(np.mean([m['balanced_accuracy'] for m in by_subj.values()])),
            'subject_accuracy': float(np.mean([m['accuracy'] for m in by_subj.values()])),
            'subject_stress_recall': float(np.mean([m['recall_per_class'][1] for m in by_subj.values()])),
            'subject_stress_recall_sd': float(np.std([m['recall_per_class'][1] for m in by_subj.values()], ddof=1)),
            'subject_baseline_recall': float(np.mean([m['recall_per_class'][0] for m in by_subj.values()])),
            'subject_amusement_recall': float(np.mean([m['recall_per_class'][2] for m in by_subj.values()])),
            'pooled_macro_f1': pooled['macro_f1'],
            'pooled_balanced_accuracy': pooled['balanced_accuracy'],
            'pooled_accuracy': pooled['accuracy'],
            'pooled_stress_recall': pooled['recall_per_class'][1],
            'pooled_f1_baseline': pooled['f1_per_class'][0],
            'pooled_f1_stress': pooled['f1_per_class'][1],
            'pooled_f1_amusement': pooled['f1_per_class'][2],
        }
        for s, m in by_subj.items():
            subj_by_seed[s].append(m)

    subj_mean = {}
    for s, mlist in subj_by_seed.items():
        subj_mean[s] = {
            'macro_f1': float(np.mean([m['macro_f1'] for m in mlist])),
            'balanced_accuracy': float(np.mean([m['balanced_accuracy'] for m in mlist])),
            'accuracy': float(np.mean([m['accuracy'] for m in mlist])),
            'stress_recall': float(np.mean([m['recall_per_class'][1] for m in mlist])),
            'baseline_recall': float(np.mean([m['recall_per_class'][0] for m in mlist])),
            'amusement_recall': float(np.mean([m['recall_per_class'][2] for m in mlist])),
        }
    return per_seed, subj_mean


def plot_figures(summary_rows, out_dir):
    fig_dir = out_dir / 'figures'
    fig_dir.mkdir(parents=True, exist_ok=True)
    labels = [r['display_name'] for r in summary_rows]
    f1s = [r['subject_macro_f1_mean'] for r in summary_rows]
    srs = [r['subject_stress_recall_mean'] for r in summary_rows]
    f1_err = [r['subject_macro_f1_seed_sd'] or 0.0 for r in summary_rows]
    sr_err = [r['subject_stress_recall_seed_sd'] or 0.0 for r in summary_rows]
    colors = ['#1D4ED8' if r['variant'] == 'full' else ('#0D9488' if r['variant'] in ('wrist_only', 'chest_only') else '#4F46E5') for r in summary_rows]

    # 1. Dual bar chart: Macro-F1 & Stress Recall
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), sharey=True)
    y = np.arange(len(labels))
    for ax, vals, errs, title, base in [
        (axes[0], f1s, f1_err, 'Test Subject-Mean Macro-F1', f1s[0]),
        (axes[1], srs, sr_err, 'Test Subject-Mean Stress Recall', srs[0]),
    ]:
        bars = ax.barh(y, vals, xerr=errs if any(e > 0 for e in errs) else None,
                       color=colors, alpha=0.88, capsize=4, edgecolor='#1E293B', linewidth=0.7)
        ax.axvline(base, color='#DC2626', linestyle='--', linewidth=1.2, label=f'Mốc Full 14 kênh ({base:.4f})')
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9.5, fontweight='semibold')
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals) + 0.16)
        ax.set_title(title + '\n(error bars: SD giữa seed means)', fontsize=11.5, fontweight='bold', color='#102A43')
        ax.grid(axis='x', linestyle=':', alpha=0.45)
        ax.legend(loc='lower right', fontsize=8.5)
        for bar, v in zip(bars, vals):
            delta = v - base
            txt = f'{v:.4f}' if abs(delta) < 1e-12 else f'{v:.4f} ({delta:+.4f})'
            ax.text(v + (max(errs) * 0.35 if any(e > 0 for e in errs) else 0) + 0.012,
                    bar.get_y() + bar.get_height() / 2, txt, va='center', fontsize=8.4, fontweight='bold', color='#102A43')
    fig.suptitle('RQ2 — Ảnh hưởng của việc loại bỏ nhóm cảm biến trên E3 CNN-GRU (Common-rate 64 Hz)',
                 fontsize=12.8, fontweight='bold', color='#102A43', y=0.98)
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(fig_dir / f'rq2_ablation_macro_f1_and_stress.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # 2. Delta Macro-F1 chart (excluding full)
    sub = [r for r in summary_rows if r['variant'] != 'full']
    sub_sorted = sorted(sub, key=lambda r: r['delta_macro_f1'])
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    d_labels = [r['display_name'] for r in sub_sorted]
    deltas = [r['delta_macro_f1'] for r in sub_sorted]
    d_colors = ['#DC2626' if d < 0 else '#059669' for d in deltas]
    bars = ax.barh(
        d_labels, deltas, color=d_colors, alpha=0.72,
        edgecolor='#1E293B', linewidth=0.7,
    )
    ax.axvline(0, color='#102A43', linewidth=1.2)
    span = max(max(abs(d) for d in deltas), 0.05) + 0.045
    ax.set_xlim(-span, span)
    ax.set_xlabel('Δ Test Subject-Mean Macro-F1 (Biến thể − Đầy đủ 14 kênh); thanh sai số = CI 95% bootstrap theo subject', fontsize=10)
    ax.set_title('Mức thay đổi Macro-F1 khi vô hiệu hóa từng nhóm cảm biến (RQ2)', fontsize=12, fontweight='bold', color='#102A43')
    ax.grid(axis='x', linestyle='--', alpha=0.4)
    for bar, d, r in zip(bars, deltas, sub_sorted):
        y_center = bar.get_y() + bar.get_height() / 2
        ci_low, ci_high = r['delta_macro_f1_ci95_low'], r['delta_macro_f1_ci95_high']
        ax.hlines(y_center, ci_low, ci_high, color='#102A43', linewidth=2.0, zorder=4)
        ax.vlines([ci_low, ci_high], y_center - 0.10, y_center + 0.10,
                  color='#102A43', linewidth=1.5, zorder=4)
        ha = 'right' if d < 0 else 'left'
        off = -0.005 if d < 0 else 0.005
        ax.text(d + off, bar.get_y() + bar.get_height() / 2,
                f"{d:+.4f}  ({r['wins']}/{r['ties']}/{r['losses']})",
                va='center', ha=ha, fontsize=8.6, fontweight='bold', color='#102A43')
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(fig_dir / f'rq2_paired_delta_macro_f1.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    # 3. Per-class OOF F1 grouped bars
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    x = np.arange(len(labels))
    w = 0.25
    ax.bar(x - w, [r['pooled_f1_baseline_mean'] for r in summary_rows], w, label='Baseline', color='#64748B')
    ax.bar(x, [r['pooled_f1_stress_mean'] for r in summary_rows], w, label='Stress', color='#DC2626')
    ax.bar(x + w, [r['pooled_f1_amusement_mean'] for r in summary_rows], w, label='Amusement', color='#D97706')
    ax.set_xticks(x)
    ax.set_xticklabels([r['variant'] for r in summary_rows], fontsize=9.5, fontweight='semibold')
    ax.set_ylabel('Pooled OOF F1 (trung bình qua seeds)', fontsize=10)
    ax.set_ylim(0, 0.92)
    ax.set_title('F1 theo từng lớp cảm xúc khi loại bỏ nhóm cảm biến (RQ2)', fontsize=12, fontweight='bold', color='#102A43')
    ax.grid(axis='y', linestyle=':', alpha=0.45)
    ax.legend(fontsize=9.5)
    for idx, r in enumerate(summary_rows):
        for off, key in [(-w, 'pooled_f1_baseline_mean'), (0, 'pooled_f1_stress_mean'), (w, 'pooled_f1_amusement_mean')]:
            v = r[key]
            ax.text(idx + off, v + 0.015, f'{v:.2f}', ha='center', fontsize=7.5, fontweight='bold', color='#102A43')
    fig.tight_layout()
    for ext in ('png', 'svg'):
        fig.savefig(fig_dir / f'rq2_per_class_f1.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def generate_report(manifest_path, skip_verify=False):
    manifest_path = Path(manifest_path)
    run_manifest = read_json(manifest_path)
    out_dir = manifest_path.parent
    variants = run_manifest['variants']
    full_order = ['full', 'no_eda', 'no_cardio', 'no_acc', 'wrist_only', 'chest_only']
    order = [k for k in full_order if k in variants and variants[k].get('status') == 'verified']
    if 'full' not in order or len(order) < 2:
        raise ValueError(f'Need verified "full" and at least one ablation variant; found {order}.')

    verifications, replays, per_seed_map, subj_mean_map, seed_rows = {}, {}, {}, {}, []
    seeds = None
    shared_settings = None
    actual_device = None
    shared_environment = None
    for key in order:
        entry = variants[key]
        gid = entry['group_id']
        group = resolve_group(gid)
        res_dir = ROOT / 'results' / group.parent.name / gid
        cfg = read_json(group / 'experiment_manifest.json')['effective_config']
        v_seeds = cfg['training']['seeds']
        settings = copy.deepcopy(cfg)
        settings.get('experiment', {}).pop('id', None)
        settings.get('preprocessing', {}).pop('zero_channels', None)
        if shared_settings is None:
            shared_settings = settings
        elif settings != shared_settings:
            raise ValueError(f'RQ2 variants do not share the same effective settings: {key}.')

        group_devices = {
            read_json(group / f'seed_{seed}/fold_{fold:02d}/metadata.json').get('device', 'unknown')
            for seed in v_seeds
            for fold in range(1, 6)
        }
        if len(group_devices) != 1:
            raise ValueError(f'RQ2 variant {key} used multiple devices: {sorted(group_devices)}.')
        variant_device = next(iter(group_devices))
        if actual_device is None:
            actual_device = variant_device
        elif variant_device != actual_device:
            raise ValueError(
                f'RQ2 variants must use the same device; {key} used {variant_device}, '
                f'expected {actual_device}.'
            )
        environment = entry.get('environment', {})
        if shared_environment is None:
            shared_environment = environment
        elif environment != shared_environment:
            raise ValueError(f'RQ2 variants do not share the same runtime environment: {key}.')
        if seeds is None:
            seeds = v_seeds
        elif v_seeds != seeds:
            raise ValueError(f'Seed mismatch for {key}: {v_seeds} vs {seeds}')

        if not skip_verify:
            verifications[key] = verify_common_rate(gid)['status']
            replays[key] = replay_group_probabilities(gid)
        else:
            v_file = res_dir / 'verification.json'
            verifications[key] = read_json(v_file)['status'] if v_file.is_file() else 'unverified'
            replays[key] = entry.get('replay', {})

        oof = read_rows(res_dir / 'oof_predictions.csv')
        ps, sm = summarize_oof(oof, seeds)
        per_seed_map[key] = ps
        subj_mean_map[key] = sm
        for s in seeds:
            seed_rows.append({'variant': key, 'group_id': gid, 'seed': s, **ps[s]})

    write_csv(out_dir / 'variant_seed_summary.csv', seed_rows)

    base_sm = subj_mean_map['full']
    subjects_sorted = sorted(base_sm.keys(), key=lambda x: int(x[1:]))
    paired_rows = []
    summary_rows = []

    for key in order:
        disp, dropped_desc, active_ch = VARIANT_META[key]
        ps = per_seed_map[key]
        sm = subj_mean_map[key]
        f1_seeds = [ps[s]['subject_macro_f1'] for s in seeds]
        sr_seeds = [ps[s]['subject_stress_recall'] for s in seeds]
        ba_seeds = [ps[s]['subject_balanced_accuracy'] for s in seeds]
        acc_seeds = [ps[s]['subject_accuracy'] for s in seeds]
        oof_f1_seeds = [ps[s]['pooled_macro_f1'] for s in seeds]
        oof_acc_seeds = [ps[s]['pooled_accuracy'] for s in seeds]

        df1 = [sm[s]['macro_f1'] - base_sm[s]['macro_f1'] for s in subjects_sorted]
        dsr = [sm[s]['stress_recall'] - base_sm[s]['stress_recall'] for s in subjects_sorted]
        df1_ci = paired_subject_bootstrap_ci(df1)
        dsr_ci = paired_subject_bootstrap_ci(dsr)
        wins = sum(d > 1e-12 for d in df1)
        losses = sum(d < -1e-12 for d in df1)
        ties = len(df1) - wins - losses

        for s in subjects_sorted:
            paired_rows.append({
                'variant': key,
                'subject_id': s,
                'full_macro_f1': base_sm[s]['macro_f1'],
                'variant_macro_f1': sm[s]['macro_f1'],
                'delta_macro_f1': sm[s]['macro_f1'] - base_sm[s]['macro_f1'],
                'full_stress_recall': base_sm[s]['stress_recall'],
                'variant_stress_recall': sm[s]['stress_recall'],
                'delta_stress_recall': sm[s]['stress_recall'] - base_sm[s]['stress_recall'],
            })

        summary_rows.append({
            'variant': key,
            'display_name': disp,
            'dropped_channels': dropped_desc,
            'active_channels': active_ch,
            'group_id': variants[key]['group_id'],
            'n_seeds': len(seeds),
            'subject_macro_f1_mean': float(np.mean(f1_seeds)),
            'subject_macro_f1_seed_sd': float(np.std(f1_seeds, ddof=1)) if len(seeds) > 1 else None,
            'subject_macro_f1_subj_sd': float(np.std([sm[s]['macro_f1'] for s in subjects_sorted], ddof=1)),
            'delta_macro_f1': float(np.mean(df1)),
            'delta_macro_f1_sd': float(np.std(df1, ddof=1)),
            'delta_macro_f1_ci95_low': df1_ci[0],
            'delta_macro_f1_ci95_high': df1_ci[1],
            'subject_stress_recall_mean': float(np.mean(sr_seeds)),
            'subject_stress_recall_seed_sd': float(np.std(sr_seeds, ddof=1)) if len(seeds) > 1 else None,
            'delta_stress_recall': float(np.mean(dsr)),
            'delta_stress_recall_ci95_low': dsr_ci[0],
            'delta_stress_recall_ci95_high': dsr_ci[1],
            'subject_balanced_accuracy_mean': float(np.mean(ba_seeds)),
            'subject_accuracy_mean': float(np.mean(acc_seeds)),
            'pooled_oof_macro_f1_mean': float(np.mean(oof_f1_seeds)),
            'pooled_oof_accuracy_mean': float(np.mean(oof_acc_seeds)),
            'pooled_f1_baseline_mean': float(np.mean([ps[s]['pooled_f1_baseline'] for s in seeds])),
            'pooled_f1_stress_mean': float(np.mean([ps[s]['pooled_f1_stress'] for s in seeds])),
            'pooled_f1_amusement_mean': float(np.mean([ps[s]['pooled_f1_amusement'] for s in seeds])),
            'wins': wins,
            'ties': ties,
            'losses': losses,
            'verification': verifications[key],
            'max_replay_diff': replays[key].get('max_test_probability_difference'),
        })

    write_csv(out_dir / 'paired_subject_deltas.csv', paired_rows)
    write_csv(out_dir / 'variant_summary.csv', summary_rows)
    plot_figures(summary_rows, out_dir)

    # Load historical CPU E3 CNN-GRU reference for matching seeds transparency
    hist_oof = []
    hist_s42 = ROOT / 'results/common_rate64_cnn_gru_window_zscore_grouped5fold_v1/20261130T175245Z_f7d2d48c/oof_predictions.csv'
    hist_s43 = ROOT / 'results/common_rate64_cnn_gru_window_zscore_grouped5fold_seed_sensitivity_v1/20261201T045021Z_seed43_47/oof_predictions.csv'
    if hist_s42.is_file():
        hist_oof.extend(read_rows(hist_s42))
    if hist_s43.is_file():
        hist_oof.extend(read_rows(hist_s43))
    hist_note = ''
    if hist_oof:
        hist_ps, _ = summarize_oof(hist_oof, [s for s in seeds if any(str(r['training_seed']) == str(s) for r in hist_oof)])
        if hist_ps:
            h_f1 = float(np.mean([v['subject_macro_f1'] for v in hist_ps.values()]))
            h_sr = float(np.mean([v['subject_stress_recall'] for v in hist_ps.values()]))
            hist_note = f"Đối chiếu thêm mốc E3 CNN-GRU lịch sử (CPU) trên cùng seeds `{sorted(hist_ps)}`: Macro-F1 = `{h_f1:.4f}`, Stress Recall = `{h_sr:.4f}`."

    device_used = actual_device or 'unknown'
    runtime_environment = shared_environment or {}
    device_name = runtime_environment.get('device_name', 'not recorded')
    torch_version = runtime_environment.get('torch_version', 'not recorded')
    cuda_version = runtime_environment.get('cuda_version') or 'not recorded'
    payload = {
        'generated_at': now(),
        'seeds': seeds,
        'device': device_used,
        'device_name': device_name,
        'torch_version': torch_version,
        'cuda_version': cuda_version,
        'summary': summary_rows,
        'replays': replays,
    }
    write_json(out_dir / 'ablation_summary.json', payload)

    def fmt_ms(mean_v, sd_v):
        return f"{mean_v:.4f} ± {sd_v:.4f}" if sd_v is not None else f"{mean_v:.4f}"

    sd_label = f'SD giữa {len(seeds)} seeds' if len(seeds) > 1 else '1 seed'
    lines = [
        '# Báo cáo RQ2 — Ablation loại bỏ nhóm tín hiệu cảm biến trên E3 CNN-GRU',
        '',
        f"- **Mô hình nền:** `Common-rate 64 Hz E3 CNN-GRU` (3-block, **80.227 tham số cố định** ở mọi biến thể).",
        f"- **Cơ chế loại bỏ:** Đặt các kênh bị loại bằng `0.0` **sau chuẩn hóa** (`Window Z-score` 10 kênh dao động + `Train-only Z-score` 14 kênh) trên cả Train, Validation và Test, rồi **huấn luyện lại từ đầu**.",
        f"- **Giao thức:** Grouped Subject-wise 5-Fold (`9/3/3`, `split_seed = 42`), **2.134 cửa sổ OOF / seed**, training seeds = `{seeds}` ({5 * len(seeds)} fits / biến thể), thiết bị đồng nhất: `{device_used}` (`{device_name}`), PyTorch `{torch_version}`, CUDA runtime `{cuda_version}`.",
        f"- **Ước lượng:** SD sau dấu `±` là SD giữa các seed-level means. CI 95% cho chênh lệch ghép cặp được bootstrap trên 15 subject (10.000 lần lấy mẫu có hoàn lại; seed `{BOOTSTRAP_SEED}`); các seed/fold không được xem là quan sát độc lập.",
        "- **Phạm vi:** Đây là ablation tín hiệu cho hiệu năng phân loại; zero-channel giữ nguyên tensor 14 kênh và số tham số, nên không đo giảm chi phí tính toán hay số cảm biến vật lý cần dùng.",
    ]
    if hist_note:
        lines.append(f"- {hist_note}")

    lines.extend([
        '',
        f'## 1. Bảng tổng hợp kết quả ({sd_label})',
        '',
        '| Biến thể | Kênh bị vô hiệu hóa | Kênh hoạt động | Subject Macro-F1 | Δ Macro-F1 vs Full [CI 95% ghép cặp] | Stress Recall | Δ Stress Recall | Pooled OOF F1 | T/H/G (15 người) |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|',
    ])
    for r in summary_rows:
        delta_f1_str = '—' if r['variant'] == 'full' else (
            f"**{r['delta_macro_f1']:+.4f}** "
            f"[{r['delta_macro_f1_ci95_low']:+.4f}, {r['delta_macro_f1_ci95_high']:+.4f}]"
        )
        delta_sr_str = '—' if r['variant'] == 'full' else (
            f"{r['delta_stress_recall']:+.4f} "
            f"[{r['delta_stress_recall_ci95_low']:+.4f}, {r['delta_stress_recall_ci95_high']:+.4f}]"
        )
        wtl = '—' if r['variant'] == 'full' else f"{r['wins']} / {r['ties']} / {r['losses']}"
        lines.append(
            f"| {r['display_name']} | {r['dropped_channels']} | {r['active_channels']}/14 "
            f"| `{fmt_ms(r['subject_macro_f1_mean'], r['subject_macro_f1_seed_sd'])}` | {delta_f1_str} "
            f"| `{fmt_ms(r['subject_stress_recall_mean'], r['subject_stress_recall_seed_sd'])}` | {delta_sr_str} "
            f"| `{r['pooled_oof_macro_f1_mean']:.4f}` | {wtl} |"
        )

    lines.extend([
        '',
        '## 2. F1 trung bình theo từng lớp (Pooled OOF)',
        '',
        '| Biến thể | Baseline F1 | Stress F1 | Amusement F1 | Pooled Accuracy |',
        '|---|---:|---:|---:|---:|',
    ])
    for r in summary_rows:
        lines.append(
            f"| {r['display_name']} | {r['pooled_f1_baseline_mean']:.4f} | {r['pooled_f1_stress_mean']:.4f} "
            f"| {r['pooled_f1_amusement_mean']:.4f} | {r['pooled_oof_accuracy_mean']:.4f} |"
        )

    lines.extend([
        '',
        '## 3. Chi tiết hậu kiểm & truy xuất Group ID',
        '',
        '| Biến thể | GROUP_ID | Verification | Max Replay Prob Diff |',
        '|---|---|---|---:|',
    ])
    for r in summary_rows:
        mdiff = f"{r['max_replay_diff']:.2e}" if r['max_replay_diff'] is not None else '—'
        lines.append(f"| `{r['variant']}` | `{r['group_id']}` | `{r['verification']}` | `{mdiff}` |")

    lines.extend([
        '',
        '## 4. Biểu đồ & tệp dữ liệu',
        '',
        '- [Biểu đồ Macro-F1 & Stress Recall (PNG)](figures/rq2_ablation_macro_f1_and_stress.png) · [SVG](figures/rq2_ablation_macro_f1_and_stress.svg)',
        '- [Biểu đồ chênh lệch Δ Macro-F1 (PNG)](figures/rq2_paired_delta_macro_f1.png) · [SVG](figures/rq2_paired_delta_macro_f1.svg)',
        '- [Biểu đồ F1 từng lớp (PNG)](figures/rq2_per_class_f1.png) · [SVG](figures/rq2_per_class_f1.svg)',
        '- [Tổng hợp CSV](variant_summary.csv) · [Theo từng seed](variant_seed_summary.csv) · [Ghép cặp 15 người](paired_subject_deltas.csv)',
        '',
        '> **Lưu ý diễn giải:** So sánh mô tả trên cùng 15 người WESAD với cửa sổ chồng lấp 50%; CI bootstrap mô tả độ bất định giữa người trong cohort này, không phải xác nhận độc lập. Không dùng Test để chọn lại cấu hình hay siêu tham số. `no_eda` vô hiệu hóa cả EDA ngực và cổ tay; các biến thể khác theo đúng danh sách kênh trong config.',
    ])
    (out_dir / 'ablation_report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('RQ2_REPORT=' + str(out_dir / 'ablation_report.md'), flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--skip-verify', action='store_true')
    args = parser.parse_args()
    generate_report(args.manifest, skip_verify=args.skip_verify)


if __name__ == '__main__':
    main()
