"""Trace the largest Train/Validation normalized excursion to its cached native samples."""
from collections import Counter
from pathlib import Path

import numpy as np

from src.data.common_rate import read_rows
from src.data.multirate import BRANCHES
from src.data.window_preprocessing import window_zscore
from src.evaluation.visualization import plt
from src.utils.tracking import file_hash, read_json, write_json


def explain(preflight, cache):
    folder = preflight / 'normalization'
    report = preflight / 'NORMALIZATION_DIAGNOSTICS.md'
    if report.exists():
        return report
    extremes = read_rows(folder / 'extreme_windows.csv') if (folder / 'extreme_windows.csv').is_file() else []
    eligible = [r for r in extremes if r['role'] in ('train', 'validation')]
    records = read_rows(folder / 'window_statistics.csv')
    zero = Counter(r['channel'] for r in records if r['zero_variance'] == 'True')
    lines = ['# Chẩn đoán đuôi Z-score native-rate', '',
             f"Có {sum(zero.values())} cặp cửa sổ/kênh với std bằng 0: "
             + ', '.join(f'{k} {v}' for k, v in zero.items()) + '. '
             'Quy tắc std < 1e−8 dùng mẫu số 1. Cửa sổ hằng của kênh được chọn trở thành 0 ở bước Window Z-score.',
             '', f"Ngưỡng trị tuyệt đối Z > 10 xuất hiện trong {len(extremes)} lượt fold/tập/cửa sổ/kênh. "
             f"Gộp lần lặp theo fold có {len({(r['window_id'],r['channel']) for r in extremes})} cặp cửa sổ/kênh riêng. "
             'Các lượt timestep trong cửa sổ chồng lấp cũng có thể lặp. [Bảng thống kê](normalization/audit.json).']
    if eligible:
        worst = max(eligible, key=lambda r: float(r['max_abs_z']))
        branch, = [name for name, s in BRANCHES.items() if worst['channel'] in s['channels']]
        spec = BRANCHES[branch]
        channel = spec['channels'].index(worst['channel'])
        subject = cache / worst['subject_id']
        meta = read_json(subject / 'metadata.json')
        index, row = next((i, r) for i,r in enumerate(meta['rows']) if r['window_id'] == worst['window_id'])
        array = np.load(subject/(branch + '.npy'), mmap_mode='r', allow_pickle=False)
        try:
            values = np.array(array[index], copy=True)
        finally:
            array._mmap.close()
        current = window_zscore(values, spec['channels'])[channel]
        raw = values[channel].astype(np.float64)
        s = read_json(folder / f"fold_{int(worst['fold']):02d}/normalization.json")['branches'][branch]
        scaled = (current - np.float32(s['mean'][channel])) / np.float32(s['std'][channel])
        peak = int(np.argmax(np.abs(scaled)))
        assert float(np.abs(scaled[peak])) == float(worst['max_abs_z'])
        time = np.arange(len(raw)) / spec['rate']
        p01, p99 = map(float, np.quantile(raw, [.01,.99]))
        scale = float(raw.std())
        mean = float(raw.mean())
        region = max(1, spec['rate'] // 5)
        section = slice(max(0, peak-region), min(len(raw), peak+region+1))
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout='constrained')
        axes[0].plot(time, raw, color='#345E7A', linewidth=.65)
        axes[0].axvline(time[peak], color='#AD4D32', ls=':')
        axes[0].set(ylabel='Native amplitude', xlabel='Time from first sample (s)')
        axes[1].plot(time[section], scaled[section], color='#AD4D32', linewidth=1)
        axes[1].scatter(time[peak], scaled[peak], color='#173F55', s=24)
        axes[1].set(xlabel='Time from first sample (s)', ylabel='Final Z-score')
        fig.suptitle(f"{worst['window_id']} · {worst['channel']} · {spec['rate']} Hz")
        files = {}
        for extension in ('png','svg'):
            name = f'extreme_native_trace.{extension}'
            path = preflight / 'figures' / name
            fig.savefig(path, dpi=180)
            files[name] = file_hash(path)
        plt.close(fig)
        evidence = {'case': worst, 'first_native_index': int(row[branch+'_start']), 'native_peak_index': int(row[branch+'_start'])+peak,
                    'raw_mean': mean, 'raw_std': scale, 'raw_p01_p99': [p01,p99], 'raw_peak': float(raw[peak]),
                    'window_zscore_peak': float(current[peak]), 'final_zscore_peak': float(scaled[peak]),
                    'train_mean': s['mean'][channel], 'train_std': s['std'][channel],
                    'samples_abs_z_gt_10': int(np.sum(np.abs(scaled)>10)), 'figures': files}
        write_json(preflight / 'normalization_extreme_evidence.json', evidence)
        lines.extend(['', f"Cực trị Train/Validation lớn nhất ở `{worst['window_id']}`, {worst['channel']} "
                      f"Fold {worst['fold']} {worst['role']}. Biên mẫu gốc {raw[peak]:.6g}, mean {mean:.6g}, std {scale:.6g}, "
                      f"khoảng P01 đến P99 từ {p01:.6g} đến {p99:.6g}. Đỉnh xuất hiện {time[peak]:.4f} s sau mẫu đầu. "
                      f"Z cục bộ {current[peak]:.4f}, sau scaler Train {scaled[peak]:.4f}. "
                      f"Std Train {s['std'][channel]:.8g}. Cửa sổ có {evidence['samples_abs_z_gt_10']} mẫu vượt 10.",
                      '', 'Đỉnh đã có trong tín hiệu cache native khóa bằng SHA256. Window Z-score làm nổi bật đỉnh so với phần lớn mẫu. '
                      'Scaler Train gần đơn vị trên kênh này. Dạng sóng và quality mask hiện có chưa phân biệt được nguồn sinh lý với nhiễu đầu đo. '
                      'Cửa sổ được giữ theo mask đã khóa.',
                      '', '[PNG](figures/extreme_native_trace.png) · [SVG](figures/extreme_native_trace.svg) · [Số liệu](normalization_extreme_evidence.json).'])
    with report.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines) + '\n')
    return report
