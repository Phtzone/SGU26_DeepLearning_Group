"""HPO protocol and failure recovery without access to WESAD."""
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

optuna = pytest.importorskip('optuna')
from scripts.native_hpo import (EXPERIMENT, Experiment, configure, next_trial, parameters,
                                study_for, winner)
from scripts.report_native_hpo import compare
from src.data.splits import create_manifest
from src.training import trainer
from src.utils.config import load_config
from src.utils.tracking import write_json, digest


def test_validation_only_never_constructs_test(tiny_cache, tmp_path, monkeypatch):
    config = load_config('experiments/e1_cnn/config.yaml')
    config['training']['max_epochs'] = 1
    fold = create_manifest()['folds'][0]
    seen = []
    original = trainer.make_window_dataset

    def guard(cache, subjects, config):
        assert set(subjects).isdisjoint(fold['test'])
        seen.append(subjects)
        return original(cache, subjects, config)

    monkeypatch.setattr(trainer,'make_window_dataset',guard)
    folder = tmp_path/'trial'
    args = folder,tiny_cache,fold,42,config,'split'
    result = trainer.train_fold(*args,validation_only=True)
    assert seen == [fold['train'],fold['validation']]
    assert 'test_metrics' not in result
    assert not (folder/'metrics/test.json').exists()
    assert (folder/'metrics/best_validation.json').exists()
    with pytest.raises(ValueError,match='mismatch'):
        trainer.train_fold(*args,resume=True)


def test_study_resume(tmp_path):
    spec = yaml.safe_load((EXPERIMENT/'search.yaml').read_text())
    base = load_config(spec['baseline'])
    baseline = parameters(base)
    for i in range(7):
        study = study_for(tmp_path,1,spec)
        t,params = next_trial(study,spec,baseline)
        if i==0:
            assert params==baseline
        reopened = study_for(tmp_path,1,spec)
        resumed,recovered = next_trial(reopened,spec,baseline)
        assert recovered == params and resumed.number == t.number == i
        assert parameters(configure(base,params,43)) == params
        assert parameters(base) == baseline
        resumed.set_user_attr('val_loss',1 if i>=3 else 2)
        reopened.tell(resumed,0.5)
    assert winner(reopened.trials).number == 3
    assert not study_for(tmp_path,2,spec).trials


def test_failed_trials(tmp_path):
    spec = yaml.safe_load((EXPERIMENT/'search.yaml').read_text())
    study = study_for(tmp_path,1,spec)
    for _ in range(3):
        study.tell(study.ask(),state=optuna.trial.TrialState.FAIL)
    with pytest.raises(RuntimeError,match='consecutive'):
        next_trial(study,spec,{})


def test_lock(tmp_path):
    obj = SimpleNamespace(root=tmp_path,identity={},spec={'trials':12})
    choices = dict.fromkeys('12345',{})
    write_json(tmp_path/'pilot.json',{})
    write_json(tmp_path/'best_params_by_fold.json',choices)
    write_json(tmp_path/'search_summary.json',dict(complete=60,checksum=digest([{}, {},choices])))
    assert Experiment.locked(obj)==choices
    write_json(tmp_path/'best_params_by_fold.json',dict(choices,extra=1))
    with pytest.raises(ValueError):
        Experiment.locked(obj)


def test_paired_subject_bootstrap():
    scores = np.zeros((2,3,15))
    scores[1,0,:] = .75
    result = compare(scores)
    assert result['low']==result['high']==result['delta']==.25
    assert result['wins']==15 and result['tuned_sd']>0


def test_search_oom_and_reopen(tmp_path, monkeypatch):
    from scripts import native_hpo
    import torch
    run = Experiment.__new__(Experiment)
    run.root = tmp_path
    run.spec = yaml.safe_load((EXPERIMENT/'search.yaml').read_text())
    run.spec['trials'] = 3
    run.identity = {}
    run.split = create_manifest()
    run.baseline = parameters(load_config(run.spec['baseline']))
    write_json(tmp_path/'pilot.json', dict(batch_size=[16,32,64],projected_bytes=1))
    monkeypatch.setattr(native_hpo, 'check_space', lambda *args: None)
    def fake_fit(folder, fold, params):
        if folder.name == '1':
            raise torch.cuda.OutOfMemoryError('simulated')
        write_json(folder/'metrics/best_validation.json', dict(val_loss=.5,val_subject_macro_f1=.6))
        return dict(best_epoch=1,training_duration_seconds=.01,
                    process_memory=dict(peak_cuda_allocated_bytes=1,final_rss_bytes=1))
    run.fit = fake_fit
    run.search()
    assert len(run.locked()) == 5
    assert all(c['trial']==0 for c in run.locked().values())
    assert len(study_for(tmp_path,1,run.spec).trials) == 4


def test_search_plots(tmp_path):
    from scripts.report_native_hpo import search_plots
    spec = yaml.safe_load((EXPERIMENT/'search.yaml').read_text())
    for i in range(1,6):
        study = study_for(tmp_path,i,spec)
        for j in range(12):
            t = study.ask()
            from scripts.native_hpo import suggest
            suggest(t,spec)
            study.tell(t,j/12)
    search_plots(SimpleNamespace(root=tmp_path,spec=spec))
    assert len(list(tmp_path.glob('*.png'))) == 15


def test_native_cache_and_replay(tmp_path, monkeypatch):
    from src.data import multirate_dataset
    from src.data.common_rate import read_rows
    from src.data.multirate_cache import branch_shapes, finish_cache
    from src.utils.tracking import file_hash
    from scripts.verify_native_rate import replay_best
    fold = dict(train=['S2'],validation=['S3'],test=['S4'],fold_id=1)
    cache = tmp_path/'cache'
    hashes = {}
    rng = np.random.default_rng(42)
    for s in ['S2','S3','S4']:
        directory = cache/s
        directory.mkdir(parents=True)
        rows = [dict(subject_id=s,window_id=f'{s}_{i}',label=i,original_label=i+1,
                     start_index=960*i,end_index=960*i+1920,start_time=i*15,end_time=i*15+30,
                     quality_status='valid') for i in range(3)]
        for branch, shape in branch_shapes().items():
            np.save(directory/(branch+'.npy'),rng.normal(size=(3,*shape)).astype('float32'))
        write_json(directory/'metadata.json',dict(identity={'subject':s},rows=rows,windows=3))
        hashes[s] = file_hash(directory/'metadata.json')
    manifest = finish_cache(cache,{},hashes)
    spec = yaml.safe_load((EXPERIMENT/'search.yaml').read_text())
    config = load_config(spec['baseline'])
    config['training']['max_epochs'] = 2
    seen = []
    original = multirate_dataset.MultiRateDataset
    def guarded(cache, fold, role, **kwargs):
        seen.append(role)
        return original(cache, fold, role, **kwargs)
    monkeypatch.setattr(multirate_dataset,'MultiRateDataset',guarded)
    args = cache,fold,42,config,'checksum'
    search = trainer.train_fold(tmp_path/'search',*args,native_manifest=manifest,
                                cache_windows=True,validation_only=True)
    assert seen==['train','validation']
    final = tmp_path/'final'
    meta = trainer.train_fold(final,*args,native_manifest=manifest)
    assert meta['best_val_subject_macro_f1']==search['best_val_subject_macro_f1']
    preds = read_rows(final/'metrics/predictions.csv')
    assert replay_best(final,cache,manifest,fold,config,preds)['max_test_probability_difference']<1e-6


def test_full_report_and_alignment(tmp_path, monkeypatch):
    from scripts import report_native_hpo as reporting
    from src.evaluation.evaluator import write_csv
    from src.utils.tracking import read_json
    split = create_manifest()
    subjects = split['original_subject_order']
    spec = yaml.safe_load((EXPERIMENT/'search.yaml').read_text())
    base = load_config(spec['baseline'])
    params = parameters(base)
    run = SimpleNamespace(root=tmp_path,split=split,base=base,baseline=params,
                          manifest={'subjects':subjects},
                          locked=lambda: {str(i):dict(params=params) for i in range(1,6)})
    monkeypatch.setattr(reporting,'search_plots',lambda run: None)
    monkeypatch.setattr(reporting,'safe_load_checkpoint',
                        lambda path: dict(history=[dict(epoch=1,val_subject_macro_f1=.4)]))
    write_json(tmp_path/'search_summary.json',dict(seconds=10))
    for arm in reporting.ARMS:
        for seed in reporting.SEEDS:
            for fold in split['folds']:
                i = fold['fold_id']
                path = tmp_path/arm/str(seed)/str(i)
                (path/'metrics').mkdir(parents=True)
                write_json(path/'completion.json',dict(files={}))
                write_json(path/'replay.json',dict(max_test_probability_difference=0))
                write_json(path/'metadata.json',dict(status='completed',subjects=fold,
                    effective_config=configure(base,params,seed),training_duration_seconds=1,
                    completed_epochs=1,process_memory=dict(peak_cuda_allocated_bytes=10),
                    test_metrics=dict(confusion_matrix=np.eye(3,dtype=int).tolist())))
                preds = [dict(subject_id=s,window_id=j,start_index=j,end_index=j+1,start_time=j,
                              end_time=j+1,original_label=j%3+1,true_label=j%3,predicted_label=j%3,
                              quality_status='valid',fold_id=i)
                         for s in fold['test'] for j in range(142 + int(subjects.index(s)<4))]
                write_csv(path/'metrics/predictions.csv',preds)
    reporting.report(run)
    assert read_json(tmp_path/'comparison.json')['macro_f1']['ties']==15
    assert (tmp_path/'report.md').is_file()
    preds[0]['window_id']='modified'
    write_csv(path/'metrics/predictions.csv',preds)
    with pytest.raises(ValueError,match='alignment'):
        reporting.report(run)
