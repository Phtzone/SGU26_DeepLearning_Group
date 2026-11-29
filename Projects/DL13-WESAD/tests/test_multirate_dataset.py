"""Check split isolation, native batching, persistence, and immutable caches."""
import numpy as np
import pytest
import torch
from pathlib import Path

from src.data.multirate import BRANCHES, NativeRecording
from src.data.multirate_cache import finish_cache, write_subject
from src.data.multirate_dataset import MultiRateDataset, MultiRateScaler, make_multirate_loader
from src.utils.tracking import file_hash
from tests.test_multirate import fake_recording


@pytest.fixture
def cached(tmp_path):
    fold={'fold_id':1,'train':['S2','S3'],'validation':['S4'],'test':['S5']}
    metadata={}
    for number,subject in enumerate(['S2','S3','S4','S5']):
        data=fake_recording();data['subject']=subject
        for signals in data['signal'].values():
            for sensor in signals:signals[sensor]+=number*100000
        recording=NativeRecording(data,subject)
        rows=[{'subject_id':subject,'window_id':f'{subject}_{start}_{start+1920}',
               'start_index':start,'end_index':start+1920,'original_label':1,'label':0}
              for start in (0,960,1920)]
        write_subject(tmp_path/subject,recording,rows,'unit-test-source')
        # JSON tuple/list conversion must not prevent cache reuse.
        write_subject(tmp_path/subject,recording,rows,'unit-test-source')
        metadata[subject]=file_hash(tmp_path/subject/'metadata.json')
    finish_cache(tmp_path,{'test':True},metadata)
    finish_cache(tmp_path,{'test':True},metadata)
    yield tmp_path,fold


def test_batches_keep_shapes_labels_ids_and_source_immutable(cached):
    cache,fold=cached
    ds=MultiRateDataset(cache,fold,'train','control')
    before=ds.raw_window(0)
    try:
        values,labels,indices=next(iter(make_multirate_loader(ds,batch_size=4)))
        assert labels.dtype==torch.int64 and labels.tolist()==[0]*4
        assert len(set(indices.tolist()))==4
        for name,spec in BRANCHES.items():
            assert values[name].shape==(4,len(spec['channels']),30*spec['rate'])
            assert values[name].dtype==torch.float32 and torch.isfinite(values[name]).all()
        values['chest'].fill_(0)
        np.testing.assert_array_equal(ds.raw_window(0)['chest'],before['chest'])
        assert not ds.arrays['S2']['chest'].flags.writeable
    finally:ds.close()


def test_train_statistics_match_independent_numpy_and_exclude_validation(cached,tmp_path):
    cache,fold=cached
    train=MultiRateDataset(cache,fold,'train','control')
    val=MultiRateDataset(cache,fold,'validation','control')
    try:
        scaler=MultiRateScaler().fit(train,block_size=2)
        for name,spec in BRANCHES.items():
            a=np.concatenate([train.raw_window(i)[name] for i in range(len(train))],axis=1).astype(np.float64)
            np.testing.assert_allclose(scaler.stats[name]['mean'],a.mean(axis=1),rtol=1e-6)
            np.testing.assert_allclose(scaler.stats[name]['std'],a.std(axis=1),rtol=1e-6)
            assert scaler.stats[name]['count']==len(train)*30*spec['rate']
        path=tmp_path/'scaler.json';scaler.save(path);before=file_hash(path)
        restored=MultiRateScaler.load(path);val.set_scaler(restored)
        for name,x in scaler.transform(train.prepared_window(0)).items():
            np.testing.assert_array_equal(x,restored.transform(train.prepared_window(0))[name])
        assert file_hash(path)==before
        assert val[0][0]['chest'].mean()>1  # Held-out offset was not fit away.
        with pytest.raises(ValueError,match='Train'):MultiRateScaler().fit(val)
        train.set_scaler(scaler)
        with pytest.raises(ValueError,match='unscaled'):MultiRateScaler().fit(train)
    finally:train.close();val.close()


def test_local_zscore_preserves_eda_temperature_and_normalizes_ten_channels(cached):
    cache,fold=cached;ds=MultiRateDataset(cache,fold,'train','window_zscore')
    try:
        raw=ds.raw_window(0);prepared=ds.prepared_window(0);selected=0
        for name,spec in BRANCHES.items():
            for channel,c in enumerate(spec['channels']):
                a=prepared[name][channel]
                if 'EDA' in c or 'Temp' in c or 'TEMP' in c:
                    np.testing.assert_array_equal(a,raw[name][channel])
                else:
                    selected+=1
                    np.testing.assert_allclose(a.mean(),0,atol=1e-6)
                    np.testing.assert_allclose(a.std(),1,atol=1e-6)
        assert selected==10
    finally:ds.close()


def test_scaler_cannot_cross_normalization_policy_or_fold(cached):
    cache,fold=cached
    train=MultiRateDataset(cache,fold,'train','control')
    other=MultiRateDataset(cache,fold,'train','window_zscore')
    different=dict(fold,train=['S2','S4'],validation=['S3'])
    changed=MultiRateDataset(cache,different,'validation','control')
    try:
        scaler=MultiRateScaler().fit(train)
        with pytest.raises(ValueError,match='identity'):other.set_scaler(scaler)
        with pytest.raises(ValueError,match='identity'):changed.set_scaler(scaler)
    finally:train.close();other.close();changed.close()


def test_shuffling_is_seeded_mixes_subjects_and_visits_every_window_once(cached):
    cache,fold=cached;ds=MultiRateDataset(cache,fold,'train','control')
    try:
        orders=[]
        for _ in range(2):
            orders.append([i for _,_,idx in make_multirate_loader(ds,batch_size=4,seed=42) for i in idx.tolist()])
        assert orders[0]==orders[1] and sorted(orders[0])==list(range(len(ds)))
        assert len({ds.rows[i]['subject_id'] for i in orders[0][:4]})==2
        with pytest.raises(ValueError,match='num_workers'):make_multirate_loader(ds,num_workers=2)
        with pytest.raises(ValueError,match='disjoint'):MultiRateDataset(cache,dict(fold,test=['S2']),'train')
    finally:ds.close()


def test_corrupted_cache_is_rejected(cached):
    cache,fold=cached
    with (cache/'S2/chest.npy').open('r+b') as stream:
        stream.seek(-4,2);stream.write(b'bad!')
    with pytest.raises(ValueError,match='changed'):MultiRateDataset(cache,fold,'train')


def test_transient_windows_publish_failure_can_retry_without_overwrite(tmp_path,monkeypatch):
    recording=NativeRecording(fake_recording(),'S2')
    rows=[{'subject_id':'S2','window_id':'S2_0_1920','start_index':0,'end_index':1920,'original_label':1,'label':0}]
    original=Path.rename;calls=[]
    def transient(path,target):
        calls.append(str(target))
        if len(calls)==1:raise PermissionError('simulated temporary Windows file lock')
        return original(path,target)
    monkeypatch.setattr(Path,'rename',transient)
    monkeypatch.setattr('src.data.multirate_cache.time.sleep',lambda _:None)
    write_subject(tmp_path/'S2',recording,rows,'original-hash')
    assert len(calls)==2
    before=file_hash(tmp_path/'S2/chest.npy')
    with pytest.raises(ValueError,match='mismatch'):
        write_subject(tmp_path/'S2',recording,rows,'different-source-hash')
    assert file_hash(tmp_path/'S2/chest.npy')==before


def test_completed_manifest_reuse_compares_json_content_not_python_tuples(tmp_path):
    spec={'branches':BRANCHES}
    original=finish_cache(tmp_path,spec,{})
    assert finish_cache(tmp_path,spec,{})==original
    with pytest.raises(ValueError,match='different completed'):
        finish_cache(tmp_path,dict(spec,window_seconds=60),{})
