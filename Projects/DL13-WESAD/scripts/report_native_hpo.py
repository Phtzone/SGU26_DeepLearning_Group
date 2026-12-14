"""Matched evaluation of two arms, three training seeds and 15 subjects."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import optuna

from scripts.native_hpo import ARMS, SEEDS, configure, study_for
from scripts.native_rate_reference import row_identity
from scripts.verify_e1_baseline import safe_load_checkpoint
from src.data.common_rate import read_rows
from src.evaluation.evaluator import write_csv
from src.evaluation.metrics import metrics_by_subject, LABEL_NAMES
from src.training.trainer import completed_fold
from src.utils.tracking import read_json, write_json

METRICS = ('macro_f1','stress_recall','balanced_accuracy','accuracy')


def compare(values):
    # Shape: arm, seed, subject. Subjects, not windows or seeds, are sampling units.
    means = values.mean(axis=1)
    delta = means[1] - means[0]
    draws = np.random.default_rng(20261212).choice(delta, size=(10000,len(delta)))
    low, high = np.percentile(draws.mean(axis=1), [2.5,97.5])
    return dict(baseline=float(means[0].mean()), tuned=float(means[1].mean()),
                baseline_sd=float(values[0].mean(axis=1).std(ddof=1)),
                tuned_sd=float(values[1].mean(axis=1).std(ddof=1)),
                delta=float(delta.mean()), low=float(low), high=float(high),
                wins=int(sum(delta>0)), ties=int(sum(delta==0)), losses=int(sum(delta<0)))


def save(root, name):
    plt.tight_layout()
    plt.savefig(root / (name+'.png'), dpi=150, bbox_inches='tight')
    plt.close()


def search_plots(run):
    for i in range(1,6):
        study = study_for(run.root, i, run.spec)
        if len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))) != run.spec['trials']:
            raise ValueError('Incomplete search')
        for name, plot in [('optimization_history',optuna.visualization.matplotlib.plot_optimization_history),
                           ('parallel_coordinate',optuna.visualization.matplotlib.plot_parallel_coordinate)]:
            plot(study)
            save(run.root, f'{name}_fold_{i}')
        importance = optuna.importance.get_param_importances(study,
            evaluator=optuna.importance.FanovaImportanceEvaluator(seed=42+i))
        plt.barh(list(importance), list(importance.values()))
        plt.title(f'Fold {i} | Exploratory importance (12 trials)')
        save(run.root, f'importance_fold_{i}')


def report(run):
    root = run.root
    choices = run.locked()
    subjects = sorted(run.manifest['subjects'])
    reference = None
    resources, rows = [], []
    matrices = np.zeros((2,3,3),dtype=int)
    curves = {arm: [] for arm in ARMS}
    for a, arm in enumerate(ARMS):
        for seed in SEEDS:
            oof = []
            for fold in run.split['folds']:
                i = str(fold['fold_id'])
                path = root / arm / str(seed) / i
                meta = read_json(path / 'metadata.json')
                params = run.baseline if a == 0 else choices[i]['params']
                if (not completed_fold(path) or not (path/'replay.json').exists() or
                        meta['effective_config'] != configure(run.base,params,seed) or meta['subjects'] != fold):
                    raise ValueError(f'Unverified evaluation: {path}')
                pred = read_rows(path/'metrics/predictions.csv')
                if {r['subject_id'] for r in pred} != set(fold['test']):
                    raise ValueError('Test subjects mismatch')
                oof.extend(pred)
                matrices[a] += np.asarray(meta['test_metrics']['confusion_matrix'])
                resources.append(dict(arm=arm,seed=seed,fold=i,seconds=meta['training_duration_seconds'],
                    epochs=meta['completed_epochs'],**meta['process_memory']))
                history = safe_load_checkpoint(path/'checkpoints/last.pt')['history']
                curves[arm].append(([r['epoch'] for r in history],
                                    [r['val_subject_macro_f1'] for r in history]))
            keys = sorted((row_identity(r),r['true_label'],r['fold_id']) for r in oof)
            if (len(keys)!=2134 or len({k[0][:2] for k in keys})!=2134 or
                    reference is not None and keys != reference):
                raise ValueError('OOF alignment failed')
            reference = keys
            write_csv(root/f'oof_{arm}_{seed}.csv',oof)
            by = metrics_by_subject([int(r['true_label']) for r in oof],
                [int(r['predicted_label']) for r in oof],[r['subject_id'] for r in oof])
            for s in subjects:
                m = by[s]
                rows.append(dict(arm=arm,seed=seed,subject=s,macro_f1=m['macro_f1'],
                    stress_recall=m['recall_per_class'][1],accuracy=m['accuracy'],
                    balanced_accuracy=m['balanced_accuracy']))
    fig, axes = plt.subplots(1,2,figsize=(11,4),sharey=True)
    for ax, arm in zip(axes, ARMS):
        for epochs, scores in curves[arm]:
            ax.plot(epochs, scores, alpha=.55)
        ax.set(title=arm,xlabel='Epoch',ylabel='Validation subject Macro-F1')
    save(root,'learning_curves')
    write_csv(root/'resource_usage.csv',resources)
    write_csv(root/'subject_metrics.csv',rows)
    values = {k: np.array([r[k] for r in rows]).reshape(2,3,15) for k in METRICS}
    results = {k: compare(v) for k,v in values.items()}
    write_csv(root/'comparison.csv',[dict(metric=k,**v) for k,v in results.items()])
    write_json(root/'comparison.json',results)
    f1 = values['macro_f1']
    plt.bar(ARMS,f1.mean(axis=(1,2)),yerr=f1.mean(axis=2).std(axis=1,ddof=1),capsize=6)
    plt.ylabel('Subject Macro-F1 ± seed SD')
    save(root,'macro_f1')
    plt.bar(subjects,(f1[1]-f1[0]).mean(axis=0))
    plt.axhline(0,color='black')
    plt.ylabel('Tuned minus baseline Macro-F1')
    save(root,'paired_subject_differences')
    fig,axes = plt.subplots(1,2,figsize=(11,5))
    for ax,arm,m in zip(axes,ARMS,matrices):
        ax.imshow(m,cmap='Blues',vmin=0,vmax=matrices.max())
        for i,j in np.ndindex(m.shape):
            ax.text(j,i,str(m[i,j]),ha='center')
        ax.set(title=arm,xticks=range(3),yticks=range(3),xticklabels=LABEL_NAMES,
               yticklabels=LABEL_NAMES,xlabel='Predicted',ylabel='True')
    save(root,'confusion_matrices')
    search_plots(run)
    lines = ['# HPO-01 | Native CNN-1D', '',
        '## Chương 4 — Phương pháp',
        'TPE 12 trial/fold, seed 42. Chọn Macro-F1 trung bình theo người trên Validation, '
        'sau đó xét loss thấp hơn. Giữ nguyên chia 9/3/3. Hai nhóm dùng seed 42–44 trên cùng GPU.',
        '', '## Chương 5 — Kết quả', '',
        '|Metric|Baseline ± SD|Tuned ± SD|Δ [CI 95%]|Tăng/Hòa/Giảm|','|---|---|---|---|---|']
    for k,v in results.items():
        lines.append(('|'+k+'|{baseline:.4f} ± {baseline_sd:.4f}|{tuned:.4f} ± {tuned_sd:.4f}|'
                      '{delta:+.4f} [{low:+.4f}, {high:+.4f}]|{wins}/{ties}/{losses}|').format(**v))
    lines += ['', 'SD giữa ba seed. Bootstrap ghép cặp 10.000 lần trên 15 người sau khi lấy trung bình '
              'qua seed. CI chứa 0 chưa cho thấy hướng thay đổi rõ ràng. Cùng cohort đã được xem trước. '
              'Độ quan trọng siêu tham số chỉ mang tính thăm dò. Ma trận nhầm lẫn gộp ba seed.',
              '', 'Thời gian train các trial hoàn tất (giây) ' + str(read_json(root/'search_summary.json')['seconds'])]
    for arm in ARMS:
        group = [r for r in resources if r['arm']==arm]
        lines.append(f"- {arm} — {sum(r['seconds'] for r in group):.1f} s, "
                     f"peak VRAM {max(r['peak_cuda_allocated_bytes'] for r in group)/2**20:.1f} MiB")
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
