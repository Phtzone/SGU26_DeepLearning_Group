"""Native-rate windows sharing the frozen common-rate temporal intervals."""
import numpy as np
from src.data.inspection import inspect_subject, load_subject

BRANCHES = {
    'chest': {'rate':700, 'channels':['chest_ACC_X','chest_ACC_Y','chest_ACC_Z','chest_ECG','chest_EMG','chest_EDA','chest_Temp','chest_Resp'],
              'sources':[('chest','ACC'),('chest','ECG'),('chest','EMG'),('chest','EDA'),('chest','Temp'),('chest','Resp')]},
    'wrist_acc': {'rate':32, 'channels':['wrist_ACC_X','wrist_ACC_Y','wrist_ACC_Z'], 'sources':[('wrist','ACC')]},
    'wrist_bvp': {'rate':64, 'channels':['wrist_BVP'], 'sources':[('wrist','BVP')]},
    'wrist_slow': {'rate':4, 'channels':['wrist_EDA','wrist_TEMP'], 'sources':[('wrist','EDA'),('wrist','TEMP')]},
}


def native_bounds(start_64, end_64, rate):
    """Select sample timestamps in [start_64/64, end_64/64); no interpolation."""
    if any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) for v in (start_64,end_64,rate)):
        raise ValueError('Sample indices and rate must be integers.')
    if start_64 < 0 or end_64 <= start_64 or rate <= 0:
        raise ValueError('Invalid half-open time interval or sampling rate.')
    return (int(start_64)*int(rate)+63)//64, (int(end_64)*int(rate)+63)//64


def native_window_row(row):
    result=dict(row)
    for field in ['start_index','end_index','original_label','label']:
        result[field]=int(result[field])
    if result['end_index']-result['start_index'] != 1920:
        raise ValueError('Expected a frozen 30-second reference window.')
    if result['original_label'] not in (1,2,3) or result['label'] != result['original_label']-1:
        raise ValueError('Label mapping must remain 1/2/3 -> 0/1/2.')
    for name,spec in BRANCHES.items():
        start,end=native_bounds(result['start_index'],result['end_index'],spec['rate'])
        if end-start != 30*spec['rate']:
            raise ValueError('Native duration mismatch.')
        result[name+'_start']=start;result[name+'_end']=end
    return result


class NativeRecording:
    """Keep one trusted WESAD subject in memory; return independent float32 windows."""
    def __init__(self, data, subject):
        if data.get('subject') != subject:
            raise ValueError('Subject identity mismatch.')
        for spec in BRANCHES.values():
            for device,sensor in spec['sources']:
                if device not in data['signal'] or sensor not in data['signal'][device]:
                    raise ValueError(f'Missing native signal: {device}/{sensor}')
        self.data,self.subject=data,subject
        self.inspection=inspect_subject(data,subject)

    @classmethod
    def load(cls, root, subject):
        return cls(load_subject(root,subject),subject)

    def window(self, row):
        row=native_window_row(row)
        if row['subject_id'] != self.subject:
            raise ValueError('Window belongs to another subject.')
        labels=np.asarray(self.data['label'])
        start,end=native_bounds(row['start_index'],row['end_index'],700)
        if end>len(labels) or not np.all(labels[start:end]==row['original_label']):
            raise ValueError('Raw labels disagree with the frozen label or cross a transition.')
        result={}
        for name,spec in BRANCHES.items():
            start,end=row[name+'_start'],row[name+'_end']
            arrays=[self.data['signal'][device][sensor] for device,sensor in spec['sources']]
            if any(end>len(a) for a in arrays):
                raise ValueError(f'{name}: incomplete native window.')
            x=np.concatenate([a[start:end] for a in arrays],axis=1).astype(np.float32).T
            if x.shape != (len(spec['channels']),30*spec['rate']) or not np.isfinite(x).all():
                raise ValueError(f'{name}: unexpected shape or non-finite float32 values.')
            result[name]=x
        return result
