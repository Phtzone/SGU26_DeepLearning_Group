import numpy as np
import pytest
from src.data.multirate import BRANCHES,NativeRecording,native_bounds,native_window_row
from src.data.common_rate import CHANNELS


def fake_recording():
    signals={}
    for spec in BRANCHES.values():
        for device,sensor in spec['sources']:
            count=3 if sensor=='ACC' else 1
            n=61*spec['rate']
            signals.setdefault(device,{})[sensor]=np.arange(n*count,dtype=np.float32).reshape(n,count)
    return {'subject':'S2','signal':signals,'label':np.ones(61*700,dtype=np.int32)}


def row():
    return {'subject_id':'S2','window_id':'S2_33_1953','start_index':33,'end_index':1953,'original_label':1,'label':0}


def test_native_timestamps_in_half_open_interval():
    for rate in [4,32,64,700]:
        for start in [0,1,17,33,63,64,129,19620]:
            lo,hi=native_bounds(start,start+1920,rate)
            assert hi-lo==30*rate
            assert lo*64>=start*rate and (lo-1)*64<start*rate
            assert (hi-1)*64<(start+1920)*rate and hi*64>=(start+1920)*rate


def test_extract_all_four_branches_without_resampling_or_mutating_source():
    data=fake_recording();recording=NativeRecording(data,'S2');r=row();native=native_window_row(r)
    windows=recording.window(r)
    assert sum(len(s['channels']) for s in BRANCHES.values())==14
    assert tuple(c for spec in BRANCHES.values() for c in spec['channels'])==CHANNELS
    assert set(windows)==set(BRANCHES)
    for name,spec in BRANCHES.items():
        assert windows[name].shape==(len(spec['channels']),30*spec['rate'])
        assert windows[name].dtype==np.float32
        lo=native[name+'_start'];hi=native[name+'_end']
        expected=np.concatenate([data['signal'][dev][sensor][lo:hi] for dev,sensor in spec['sources']],axis=1).T
        np.testing.assert_array_equal(windows[name],expected)
    windows['chest'][0,0]=-100
    assert data['signal']['chest']['ACC'][native['chest_start'],0]>=0


def test_transition_is_rejected_even_if_majority_label_matches():
    data=fake_recording();data['label'][500:600]=2
    with pytest.raises(ValueError,match='Raw labels'):
        NativeRecording(data,'S2').window(row())


def test_missing_signal_is_rejected():
    data=fake_recording();del data['signal']['wrist']['TEMP']
    with pytest.raises(ValueError,match='Missing native signal'):
        NativeRecording(data,'S2')


def test_nonfinite_raw_signal_is_rejected():
    data=fake_recording();data['signal']['chest']['ECG'][100]=np.nan
    with pytest.raises(ValueError):NativeRecording(data,'S2')


def test_wrong_subject_and_incomplete_window_rejected():
    data=fake_recording();recording=NativeRecording(data,'S2')
    with pytest.raises(ValueError,match='another subject'):recording.window(dict(row(),subject_id='S3'))
    with pytest.raises(ValueError):recording.window(dict(row(),start_index=64*50,end_index=64*80))
    with pytest.raises(ValueError):native_window_row(dict(row(),label=1))


@pytest.mark.parametrize('values',[(-1,10,4),(10,10,64),(1.5,20,700),(True,20,32)])
def test_invalid_bounds_rejected(values):
    with pytest.raises(ValueError):native_bounds(*values)
