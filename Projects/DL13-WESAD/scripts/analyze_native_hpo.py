"""Diagnose HPO-01 using saved validation logs and aligned OOF predictions only."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ('baseline', 'tuned')
SEEDS = (42, 43, 44)
CLASSES = ('baseline', 'stress', 'amusement')


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, records):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def scores(data):
    y = np.array([int(r['true_label']) for r in data])
    p = np.array([[float(r['p_'+k]) for k in CLASSES] for r in data])
    pred = p.argmax(1)
    np.testing.assert_array_equal(pred, [int(r['predicted_label']) for r in data])
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    cm = np.bincount(y*3+pred, minlength=9).reshape(3, 3)
    support, counts = cm.sum(1), cm.sum(0)
    if min(support) == 0:
        raise ValueError('Missing class')
    f1 = 2*cm.diagonal()/(support+counts)
    recall = cm.diagonal()/support
    metrics = dict(macro_f1=f1.mean(), accuracy=(pred == y).mean(),
                   balanced_accuracy=recall.mean(), brier=((p-np.eye(3)[y])**2).sum(1).mean(),
                   confident_errors=((pred != y) & (p.max(1) >= .9)).mean())
    for i, name in enumerate(CLASSES):
        metrics.update({name+'_f1': f1[i], name+'_recall': recall[i],
                        name+'_share': counts[i]/len(y), name+'_true': support[i]/len(y)})
        for j, dest in enumerate(CLASSES):
            metrics[name+'_to_'+dest] = cm[i,j]/support[i]
    return metrics


def mean(records, key):
    return float(np.mean([r[key] for r in records]))


def paired(records, groups, metrics):
    pairs = defaultdict(lambda: defaultdict(list))
    for r in records:
        pairs[tuple(r[k] for k in groups)][r['arm']].append(r)
    for key, arms in pairs.items():
        result = dict(zip(groups, key))
        for metric in metrics:
            b, t = [mean(arms[a], metric) for a in ARMS]
            result.update({metric+'_base': b, metric+'_tuned': t, metric+'_delta': t-b})
        yield result


def plot(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folds = rows(out/'fold.csv')
    people = rows(out/'subjects.csv')
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 6), layout='constrained')
    fig.suptitle('HPO-01   /   Thay đổi Macro-F1 sau tối ưu', fontsize=17, weight='bold')
    for panel in (ax, bx):
        panel.spines[:].set_visible(False)
        panel.axvline(0, color='#334155', lw=1)
        panel.tick_params(length=0, pad=6)
        panel.set_xlabel('Tuned − Baseline')
        panel.invert_yaxis()
    y = np.arange(len(folds))
    for offset, field, label, color in [(-.19, 'val_delta', 'Validation', '#128277'),
                                         (.19, 'test_delta', 'Test', '#374c85')]:
        bars = ax.barh(y+offset, [float(r[field]) for r in folds], .33, label=label, color=color)
        ax.bar_label(bars, fmt='%+.3f', padding=4, fontsize=9)
    ax.set_yticks(y, ['Fold '+r['fold'] for r in folds])
    ax.set_xlim(-.20, .18)
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0,1), ncol=2)
    vals = [float(r['macro_f1_delta']) for r in people]
    bars = bx.barh(range(len(vals)), vals, color=['#be5038' if x<0 else '#128277' for x in vals])
    bx.bar_label(bars, fmt='%+.3f', padding=4, fontsize=9)
    bx.set_yticks(range(len(vals)), [f"F{r['fold']} · {r['subject']}" for r in people])
    bx.set_xlim(-.34, .22)
    bx.set_title('Test theo người, trung bình seed 42–44', pad=12)
    for line in (2.5,5.5,8.5,11.5):
        bx.axhline(line, color='#d4dce4', lw=.8)
    fig.savefig(out/'macro_f1.png', dpi=160)
    plt.close(fig)


def analyze(root, out):
    trials = rows(root/'trials.csv')
    choices = read(root/'best_params_by_fold.json')
    reference = None
    subjects, fits = [], []
    for arm in ARMS:
        for seed in SEEDS:
            data = rows(root/f'oof_{arm}_{seed}.csv')
            identity = sorted((r['subject_id'], r['window_id'], r['fold_id'], r['true_label'],
                               r['start_index'], r['end_index']) for r in data)
            if len({k[:2] for k in identity}) != 2134 or len(data) != 2134 or (
                    reference is not None and reference != identity):
                raise ValueError('OOF mismatch')
            reference = identity
            for fold in range(1,6):
                path = root/arm/str(seed)/str(fold)
                meta = read(path/'metadata.json')
                split = meta['subjects']
                if ([len(split[k]) for k in ('train','validation','test')] != [9,3,3] or
                        len(set(split['train']+split['validation']+split['test'])) != 15):
                    raise ValueError('Overlapping groups')
                if read(path/'replay.json')['max_test_probability_difference'] > 1e-6:
                    raise ValueError('Replay mismatch')
                hist = rows(path/'logs/epochs.csv')
                best = hist[meta['best_epoch']-1]
                params = [r for r in trials if int(r['fold']) == fold and r['state']=='COMPLETE']
                params.sort(key=lambda r: (-float(r['score']),float(r['val_loss']),int(r['trial'])))
                if len(params)!=12 or int(params[0]['trial']) != choices[str(fold)]['trial']:
                    raise ValueError('Selection mismatch')
                chosen = params[0] if arm=='tuned' else next(r for r in params if r['trial']=='0')
                val = float(best['val_subject_macro_f1'])
                if seed == 42:
                    np.testing.assert_allclose(val,float(chosen['score']),atol=1e-7)
                key = dict(arm=arm, seed=seed, fold=fold)
                local = []
                for subject in split['test']:
                    selected = [r for r in data if r['subject_id']==subject and int(r['fold_id'])==fold]
                    local.append(dict(**key, subject=subject, windows=len(selected), **scores(selected)))
                subjects.extend(local)
                fits.append(dict(**key, trial=chosen['trial'], epoch=meta['best_epoch'],
                                 train_pooled=float(best['train_macro_f1']), val=val,
                                 val_loss=float(best['val_loss']), test=mean(local,'macro_f1'),
                                 stress=mean(local,'stress_recall')))
    metrics = list(subjects[0])[5:]
    summary = list(paired(subjects, [], metrics))[0]
    for row in rows(root/'comparison.csv'):
        for name, column in [('base','baseline'), ('tuned','tuned'), ('delta','delta')]:
            np.testing.assert_allclose(summary[row['metric']+'_'+name], float(row[column]), atol=1e-10)
    out.mkdir(parents=True, exist_ok=True)
    save(out/'fits.csv',fits)
    save(out/'subjects.csv',list(paired(subjects,['fold','subject'],metrics)))
    save(out/'metrics.csv',[dict(metric=m, **{k:summary[m+'_'+k] for k in ('base','tuned','delta')})
                            for m in metrics])
    for group in ('fold','seed'):
        save(out/(group+'.csv'),list(paired(fits,[group],['val','test','stress','val_loss','epoch','train_pooled'])))
    plot(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    analyze(args.group,args.output)
