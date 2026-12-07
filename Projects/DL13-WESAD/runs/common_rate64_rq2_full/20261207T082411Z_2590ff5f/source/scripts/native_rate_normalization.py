"""Audit pre/post transform statistics on the native cache without model inference."""
from contextlib import ExitStack
from collections import Counter

import numpy as np

from src.data.multirate import BRANCHES
from src.data.multirate_dataset import MultiRateDataset, MultiRateScaler
from src.data.window_preprocessing import OSCILLATORY_CHANNELS, window_zscore
from src.evaluation.evaluator import write_csv
from src.utils.tracking import file_hash


ROLES = ('train', 'validation', 'test')
THRESHOLDS = (3, 5, 10, 20, 50)


class ChannelMoments:
    def __init__(self, channels):
        self.count = 0
        self.sums = np.zeros(channels, dtype=np.float64)
        self.squared = self.sums.copy()
        self.low = np.full(channels, np.inf)
        self.high = np.full(channels, -np.inf)
        self.tail = np.zeros((len(THRESHOLDS), channels), dtype=np.int64)

    def add(self, x, tails=False):
        self.count += x.shape[1]
        self.sums += x.sum(axis=1, dtype=np.float64)
        self.squared += np.einsum('ij,ij->i', x, x, dtype=np.float64)
        np.minimum(self.low, x.min(axis=1), out=self.low)
        np.maximum(self.high, x.max(axis=1), out=self.high)
        if tails:
            absolute = np.abs(x)
            for i, t in enumerate(THRESHOLDS):
                self.tail[i] += (absolute > t).sum(axis=1)

    def merge(self, other):
        self.count += other.count
        self.sums += other.sums
        self.squared += other.squared
        self.tail += other.tail
        np.minimum(self.low, other.low, out=self.low)
        np.maximum(self.high, other.high, out=self.high)

    def mean_std(self):
        mean = self.sums / self.count
        return mean, np.sqrt(np.maximum(self.squared / self.count - mean**2, 0))

    def records(self, channels):
        mean, std = self.mean_std()
        return [{'channel': channel, 'samples': self.count, 'mean': mean[i], 'std_ddof0': std[i],
                 'min': self.low[i], 'max': self.high[i],
                 **{f'abs_z_gt_{t}': int(self.tail[j, i]) for j, t in enumerate(THRESHOLDS)}}
                for i, channel in enumerate(channels)]


def new_moments():
    return {name: ChannelMoments(len(spec['channels'])) for name, spec in BRANCHES.items()}


def local_window_audit(cache, manifest, split, output):
    fold = split['folds'][0]
    moments = {s: new_moments() for s in split['original_subject_order']}
    records = []
    for role in ROLES:
        ds = MultiRateDataset(cache, fold, role, verified_manifest=manifest)
        try:
            for i, row in enumerate(ds.rows):
                for branch, original in ds.raw_window(i).items():
                    channels = BRANCHES[branch]['channels']
                    prepared = window_zscore(original, channels)
                    assert original.dtype == prepared.dtype == np.float32 and np.isfinite(prepared).all()
                    raw = original.astype(np.float64)
                    after = prepared.astype(np.float64)
                    mu, sd = raw.mean(axis=1), raw.std(axis=1)
                    new_mu, new_sd = after.mean(axis=1), after.std(axis=1)
                    moments[row['subject_id']][branch].add(prepared)
                    lows, highs = raw.min(axis=1), raw.max(axis=1)
                    after_lows, after_highs = after.min(axis=1), after.max(axis=1)
                    for c, channel in enumerate(channels):
                        enabled = channel in OSCILLATORY_CHANNELS
                        if enabled:
                            np.testing.assert_allclose([new_mu[c], new_sd[c]],
                                                       [0, sd[c] if sd[c] < 1e-8 else 1], atol=2e-6, rtol=0)
                        else:
                            np.testing.assert_array_equal(prepared[c], original[c])
                        records.append({'subject_id': row['subject_id'], 'window_id': row['window_id'],
                                        'label': row['label'], 'channel': channel, 'branch': branch,
                                        'window_zscore': enabled, 'raw_mean': mu[c], 'raw_std': sd[c],
                                        'raw_min': lows[c], 'raw_max': highs[c], 'window_mean': new_mu[c],
                                        'window_std': new_sd[c], 'window_min': after_lows[c], 'window_max': after_highs[c],
                                        'zero_variance': sd[c] == 0, 'near_zero_std': 0 < sd[c] < 1e-8})
        finally:
            ds.close()
    assert len({(r['window_id'], r['channel']) for r in records}) == len(records) == 2134 * 14
    write_csv(output / 'window_statistics.csv', records)
    return moments, {'channel_windows': len(records), 'zero_variance': int(sum(r['zero_variance'] for r in records)),
                     'near_zero_variance': int(sum(r['near_zero_std'] for r in records)),
                     'nan': 0, 'inf': 0, 'windows': len(records) // 14}


def verify_train_fit(scaler, moments, subjects):
    assert scaler.subjects == subjects
    for name, stats in scaler.stats.items():
        total = ChannelMoments(len(BRANCHES[name]['channels']))
        for subject in subjects:
            total.merge(moments[subject][name])
        mean, std = total.mean_std()
        std[std < 1e-8] = 1
        assert stats['count'] == total.count
        np.testing.assert_allclose(stats['mean'], mean, atol=2e-7, rtol=1e-6)
        np.testing.assert_allclose(stats['std'], std, atol=2e-7, rtol=1e-6)


def fold_audit(cache, manifest, split, output, moments):
    fold_records, subject_records, extremes, checks = [], [], [], []
    subjects = set(split['original_subject_order'])
    assert len(subjects) == 15
    assert Counter(s for f in split['folds'] for s in f['test']) == Counter(subjects)
    for fold in split['folds']:
        fid = fold['fold_id']
        groups = [set(fold[role]) for role in ROLES]
        assert list(map(len, groups)) == [9, 3, 3] and set.union(*groups) == subjects
        assert sum(map(len, groups)) == len(subjects)
        with ExitStack() as stack:
            datasets = {}
            for role in ROLES:
                ds = MultiRateDataset(cache, fold, role, verified_manifest=manifest)
                stack.callback(ds.close)
                datasets[role] = ds
            scaler = MultiRateScaler().fit(datasets['train'])
            verify_train_fit(scaler, moments, fold['train'])
            dest = output / f'fold_{fid:02d}'
            dest.mkdir(exist_ok=False)
            scaler.save(dest / 'normalization.json')
            coverage = {}
            for role, ds in datasets.items():
                ds.set_scaler(scaler)
                combined = new_moments()
                subjects_stats = {s: new_moments() for s in ds.subjects}
                for i, row in enumerate(ds.rows):
                    data, label, index = ds[i]
                    assert label == int(row['label']) and index == i
                    for branch, tensor in data.items():
                        x = tensor.numpy()
                        assert x.dtype == np.float32 and np.isfinite(x).all()
                        subjects_stats[row['subject_id']][branch].add(x, tails=True)
                        peak = np.abs(x).max(axis=1)
                        for j in np.flatnonzero(peak > 10):
                            extremes.append({'fold': fid, 'role': role, 'subject_id': row['subject_id'],
                                             'window_id': row['window_id'], 'label': label,
                                             'channel': BRANCHES[branch]['channels'][j], 'max_abs_z': float(peak[j])})
                for subject, all_branches in subjects_stats.items():
                    for branch, stats in all_branches.items():
                        combined[branch].merge(stats)
                        for r in stats.records(BRANCHES[branch]['channels']):
                            subject_records.append({'fold': fid, 'role': role, 'subject_id': subject, **r})
                for branch, stats in combined.items():
                    if role == 'train':
                        mean, std = stats.mean_std()
                        active = ~np.asarray(scaler.stats[branch]['std_floor_applied'])
                        np.testing.assert_allclose(mean, 0, atol=1e-5, rtol=0)
                        np.testing.assert_allclose(std[active], 1, atol=2e-5, rtol=0)
                    for r in stats.records(BRANCHES[branch]['channels']):
                        fold_records.append({'fold': fid, 'role': role, **r})
                coverage[role] = {'subjects': ds.subjects, 'windows': len(ds),
                                  'class_counts': np.bincount(ds.labels, minlength=3).tolist()}
            assert sum(v['windows'] for v in coverage.values()) == 2134
            checks.append({'fold': fid, 'fit_subjects': scaler.subjects, 'coverage': coverage,
                           'scaler_sha256': file_hash(dest / 'normalization.json'),
                           'independent_train_moments_agree': True})
            print(f'PASS native normalization fold {fid}: all roles scanned, Train-only fit', flush=True)
    write_csv(output / 'fold_channel_statistics.csv', fold_records)
    write_csv(output / 'subject_channel_statistics.csv', subject_records)
    if extremes:
        write_csv(output / 'extreme_windows.csv', sorted(extremes, key=lambda r: r['max_abs_z'], reverse=True))
    return {'folds': checks, 'abs_z_gt_10_window_channel_records': len(extremes),
            'largest_abs_z': max(extremes, key=lambda r: r['max_abs_z']) if extremes else None,
            'fold_channel_records': len(fold_records), 'subject_channel_records': len(subject_records)}
