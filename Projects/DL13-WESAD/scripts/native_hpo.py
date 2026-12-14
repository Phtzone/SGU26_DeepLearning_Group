"""Fold-local, sequential Native CNN search. No test scores enter Optuna."""
import copy
import gc
import math
from pathlib import Path
import shutil

import optuna
import psutil
from optuna.trial import TrialState
import torch
import yaml

from src.data.multirate_cache import verify_cache
from src.data.splits import load_manifest
from src.evaluation.evaluator import write_csv
from src.training.trainer import train_fold
from src.utils.config import ROOT, load_config
from src.utils.tracking import digest, read_json, write_json

ID = 'native_rate_cnn1d_hpo_v1'
EXPERIMENT = ROOT / 'experiments' / ID
SEEDS = (42, 43, 44)
ARMS = ('baseline', 'tuned')
GIB = 1024**3


def size(folder):
    return sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())


def check_space(folder, required):
    free = shutil.disk_usage(folder).free
    if free < required:
        raise OSError(f'Need {required/GIB:.2f} GiB, available {free/GIB:.2f} GiB')


def parameters(config):
    return dict(dropout=config['model']['dropout'], **{
        k: config['training'][k] for k in ('batch_size', 'learning_rate', 'weight_decay')})


def configure(base, params, seed, epochs=None):
    config = copy.deepcopy(base)
    config['model']['dropout'] = params['dropout']
    config['training'].update({k: params[k] for k in ('batch_size', 'learning_rate', 'weight_decay')})
    config['training']['seeds'] = [seed]
    if epochs:
        config['training']['max_epochs'] = epochs
    return config


def suggest(trial, spec):
    low, high, step = spec['dropout']
    return dict(learning_rate=trial.suggest_float('learning_rate', *spec['learning_rate'], log=True),
                weight_decay=trial.suggest_float('weight_decay', *spec['weight_decay'], log=True),
                dropout=trial.suggest_float('dropout', low, high, step=step),
                batch_size=trial.suggest_categorical('batch_size', spec['batch_size']))


def winner(trials):
    return min((t for t in trials if t.state == TrialState.COMPLETE),
               key=lambda t: (-t.value, t.user_attrs['val_loss'], t.number))


def study_for(root, fold, spec):
    return optuna.create_study(storage='sqlite:///' + (root / 'optuna.db').as_posix(),
        study_name=f'fold_{fold}', direction='maximize', load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42+fold, n_startup_trials=spec['startup_trials']),
        pruner=optuna.pruners.NopPruner())


def next_trial(study, spec, baseline):
    trials = study.trials
    if len(trials) >= 3 and all(t.state == TrialState.FAIL for t in trials[-3:]):
        raise RuntimeError('Three consecutive failed trials. Inspect logs before a new study.')
    if trials and trials[-1].state == TrialState.RUNNING:
        # Parameters were enqueued atomically before ask(), even for a partial trial.
        trial = optuna.Trial(study, trials[-1]._trial_id)
    else:
        if not trials:
            study.enqueue_trial(baseline)
        elif trials[-1].state != TrialState.WAITING:
            # Restore TPE's RNG by replaying suggestions against each prefix of
            # the history. Optuna's SQLite backend does not persist sampler RNG.
            fold = int(study.study_name.split('_')[-1])
            replay = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(
                seed=42+fold, n_startup_trials=spec['startup_trials']))
            replay.enqueue_trial(baseline)
            for previous in trials:
                past = replay.ask()
                if suggest(past, spec) != previous.params:
                    raise ValueError('Sampler history mismatch')
                replay.tell(past, previous.value, state=previous.state)
            study.enqueue_trial(suggest(replay.ask(), spec))
        trial = study.ask()
    return trial, suggest(trial, spec)


def export_trials(root, studies):
    rows = []
    for fold, study in studies.items():
        for t in study.trials:
            rows.append(dict(fold=fold, trial=t.number, state=t.state.name, seed=42,
                             score=t.value, **{k: t.params.get(k) for k in
                             ('learning_rate','weight_decay','dropout','batch_size')},
                             **{k: t.user_attrs.get(k) for k in
                             ('val_loss','best_epoch','seconds','vram','rss','error')}))
    if rows:
        write_csv(root / 'trials.csv', rows)


class Experiment:
    def __init__(self, root):
        self.root = Path(root)
        self.spec = yaml.safe_load((EXPERIMENT / 'search.yaml').read_text())
        self.base = load_config(self.spec['baseline'])
        self.base['experiment']['id'] = ID
        self.base['runtime']['device'] = 'cuda'
        self.baseline = parameters(self.base)
        self.split = load_manifest(ROOT / self.base['split']['manifest'])
        self.cache = ROOT / self.base['data']['processed_dir']
        self.manifest = verify_cache(self.cache)
        subjects = self.manifest['subjects']
        if (set(subjects) != set(self.split['original_subject_order']) or
                sum(read_json(self.cache / s / 'metadata.json')['windows'] for s in subjects) != 2134):
            raise ValueError('Expected 15 subjects and 2134 windows')
        if not torch.cuda.is_available() or not __debug__:
            raise RuntimeError('CUDA and enabled verification assertions required')
        self.identity = dict(config=self.base, spec=copy.deepcopy(self.spec), split=digest(self.split),
                             cache=self.manifest['fingerprint'], gpu=torch.cuda.get_device_name(),
                             torch=str(torch.__version__), cuda=torch.version.cuda, optuna=optuna.__version__)
        path = root / 'preflight.json'
        if path.exists() and read_json(path) != self.identity:
            raise ValueError('Group environment/config/cache mismatch')
        if not path.exists():
            write_json(path, self.identity)

    def fit(self, folder, fold, params, seed=42, epochs=None, final=False):
        check_space(self.root, 2*GIB)
        torch.cuda.reset_peak_memory_stats()
        config = configure(self.base, params, seed, epochs)
        return train_fold(folder, self.cache, fold, seed, config, digest(self.split),
                          resume=(folder / 'metadata.json').exists(), group_id=self.root.name,
                          total_folds=5, native_manifest=self.manifest, validation_only=not final,
                          cache_windows=psutil.virtual_memory().available >= 4*GIB)

    def pilot(self):
        fold = self.split['folds'][0]
        folder = self.root / 'pilot'
        available = []
        for batch in self.spec['batch_size']:
            try:
                self.fit(folder / str(batch), fold, dict(self.baseline, batch_size=batch), epochs=2)
                available.append(batch)
            except torch.cuda.OutOfMemoryError:
                print('Pilot OOM', batch, flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        if self.baseline['batch_size'] not in available:
            raise RuntimeError('Baseline must fit on the selected GPU')
        result = self.fit(folder / 'baseline', fold, self.baseline)
        count = 5*self.spec['trials'] + 30
        estimate = count * max(16*1024**2, size(folder/'baseline')*2)
        summary = dict(batch_size=available, seconds_per_epoch=result['training_duration_seconds'] /
                       result['completed_epochs'], projected_seconds=count*result['training_duration_seconds'],
                       projected_bytes=estimate, memory=result['process_memory'], fits=count)
        write_json(self.root / 'pilot.json', summary)
        print(summary, flush=True)

    def search(self):
        pilot = read_json(self.root / 'pilot.json')
        check_space(self.root, pilot['projected_bytes'] + 2*GIB)
        spec = dict(self.spec, batch_size=pilot['batch_size'])
        studies, choices = {}, {}
        for fold in self.split['folds']:
            i = fold['fold_id']
            study = studies[i] = study_for(self.root, i, spec)
            while len(study.get_trials(states=(TrialState.COMPLETE,))) < spec['trials']:
                trial, params = next_trial(study, spec, self.baseline)
                folder = self.root / 'search' / str(i) / str(trial.number)
                try:
                    meta = self.fit(folder, fold, params)
                    val = read_json(folder / 'metrics/best_validation.json')
                    score = val['val_subject_macro_f1']
                    if not all(map(math.isfinite, [score, val['val_loss']])):
                        raise FloatingPointError('Non-finite validation result')
                    memory = meta['process_memory']
                    for key, value in dict(best_epoch=meta['best_epoch'], val_loss=val['val_loss'],
                            seconds=meta['training_duration_seconds'], vram=memory['peak_cuda_allocated_bytes'],
                            rss=memory['final_rss_bytes']).items():
                        trial.set_user_attr(key, value)
                    study.tell(trial, score)
                except (torch.cuda.OutOfMemoryError, FloatingPointError) as error:
                    trial.set_user_attr('error', str(error))
                    study.tell(trial, state=TrialState.FAIL)
                finally:
                    export_trials(self.root, studies)
                gc.collect()
                torch.cuda.empty_cache()
            best = winner(study.trials)
            choices[str(i)] = dict(trial=best.number, params=best.params, score=best.value,
                                   val_loss=best.user_attrs['val_loss'])
        write_json(self.root / 'best_params_by_fold.json', choices)
        write_json(self.root / 'search_summary.json', dict(checksum=digest([self.identity, pilot, choices]),
                   complete=5*spec['trials'], seconds=sum(t.user_attrs.get('seconds',0)
                   for s in studies.values() for t in s.trials)))

    def locked(self):
        choices = read_json(self.root / 'best_params_by_fold.json')
        pilot = read_json(self.root / 'pilot.json')
        summary = read_json(self.root / 'search_summary.json')
        if (set(choices) != set('12345') or summary['complete'] != 5*self.spec['trials']
                or summary['checksum'] != digest([self.identity, pilot, choices])):
            raise ValueError('Incomplete or modified search lock')
        return choices

    def evaluate(self):
        from scripts.verify_native_rate import replay_best
        from src.data.common_rate import read_rows
        choices = self.locked()
        for arm in ARMS:
            for seed in SEEDS:
                for fold in self.split['folds']:
                    i = str(fold['fold_id'])
                    params = self.baseline if arm == 'baseline' else choices[i]['params']
                    folder = self.root / arm / str(seed) / i
                    meta = self.fit(folder, fold, params, seed, final=True)
                    rows = read_rows(folder / 'metrics/predictions.csv')
                    replay = replay_best(folder, self.cache, self.manifest, fold, meta['effective_config'], rows)
                    write_json(folder / 'replay.json', replay)
