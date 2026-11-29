"""Memory-mapped four-branch Dataset, Train-only scaler and mixed-subject loader."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from src.data.multirate import BRANCHES
from src.data.multirate_cache import branch_shapes,verify_cache
from src.data.window_preprocessing import window_zscore
from src.utils.tracking import digest,read_json,write_json


def fold_identity(fold):
    return digest({k:fold[k] for k in ['fold_id','train','validation','test']})


class MultiRateDataset(Dataset):
    def __init__(self,cache,fold,role,mode='window_zscore',scaler=None,*,verified_manifest=None):
        if role not in ('train','validation','test') or mode not in ('control','window_zscore'):
            raise ValueError('Unsupported role or normalization mode.')
        groups=[set(fold[r]) for r in ('train','validation','test')]
        if any(not g for g in groups) or any(groups[i]&groups[j] for i in range(3) for j in range(i)):
            raise ValueError('Fold subjects must be nonempty and disjoint.')
        if any(len(fold[r])!=len(set(fold[r])) for r in ('train','validation','test')):
            raise ValueError('Duplicate subjects in split.')
        self.cache=Path(cache)
        self.manifest=verify_cache(self.cache) if verified_manifest is None else verified_manifest
        if verified_manifest is not None and digest(read_json(self.cache/'cache_manifest.json')) != digest(verified_manifest):
            raise ValueError('Verified manifest does not belong to this cache.')
        self.fold,self.role,self.mode=fold,role,mode
        self.subjects=list(fold[role]);self.rows=[];self.indices=[];self.arrays={};self.scaler=None
        if not set.union(*groups)<=set(self.manifest['subjects']):raise ValueError('Missing cached subjects.')
        self.cache_keys={s:self.manifest['subjects'][s] for s in self.subjects}
        self.input_channels=sum(shape[0] for shape in self.manifest['branch_shapes'].values())
        for subject in self.subjects:
            meta=read_json(self.cache/subject/'metadata.json')
            if meta['identity']['subject']!=subject:raise ValueError('Cached subject identity mismatch.')
            if meta['windows']!=len(meta['rows']) or not meta['rows']:raise ValueError('Cached row count mismatch.')
            self.arrays[subject]={}
            for name,shape in branch_shapes().items():
                a=np.load(self.cache/subject/(name+'.npy'),mmap_mode='r',allow_pickle=False)
                if a.shape!=(meta['windows'],*shape) or a.dtype!=np.float32:raise ValueError('Unexpected cached branch shape/type.')
                self.arrays[subject][name]=a
            for offset,row in enumerate(meta['rows']):
                if row['subject_id']!=subject or int(row['label']) not in (0,1,2):raise ValueError('Invalid cached labels.')
                self.rows.append(row);self.indices.append((subject,offset))
        if len({(r['subject_id'],r['window_id']) for r in self.rows})!=len(self.rows):raise ValueError('Duplicate window IDs.')
        self.labels=np.array([int(r['label']) for r in self.rows],dtype=np.int64)
        if scaler is not None:self.set_scaler(scaler)

    def __len__(self):return len(self.rows)

    def raw_window(self,index):
        subject,offset=self.indices[index]
        return {name:np.array(a[offset],copy=True,order='C') for name,a in self.arrays[subject].items()}

    def prepared_window(self,index):
        values=self.raw_window(index)
        if self.mode=='window_zscore':
            values={name:window_zscore(x,BRANCHES[name]['channels']) for name,x in values.items()}
        return values

    def prepared_blocks(self,block_size=4):
        if block_size<=0:raise ValueError('Block size must be positive.')
        for first in range(0,len(self),block_size):
            values=[self.prepared_window(i) for i in range(first,min(first+block_size,len(self)))]
            yield {name:np.stack([v[name] for v in values]) for name in BRANCHES}

    def set_scaler(self,scaler):
        scaler.validate_dataset(self);self.scaler=scaler;return self

    def __getitem__(self,index):
        values=self.prepared_window(index)
        if self.scaler is not None:values=self.scaler.transform(values)
        return {name:torch.from_numpy(x) for name,x in values.items()},int(self.labels[index]),index

    def close(self):
        for values in self.arrays.values():
            for a in values.values():a._mmap.close()
        self.arrays.clear()


class MultiRateScaler:
    def fit(self,dataset,block_size=4):
        if dataset.role!='train' or dataset.scaler is not None:
            raise ValueError('Fit requires an unscaled Train dataset.')
        self.mode=dataset.mode;self.fold_digest=fold_identity(dataset.fold)
        self.cache_fingerprint=dataset.manifest['fingerprint'];self.subjects=dataset.subjects.copy()
        state={}
        for block in dataset.prepared_blocks(block_size):
            for name,windows in block.items():
                a=windows.astype(np.float64).transpose(1,0,2).reshape(windows.shape[1],-1)
                n=a.shape[1];mean=a.mean(axis=1);m2=((a-mean[:,None])**2).sum(axis=1)
                if name not in state:state[name]=(n,mean,m2)
                else:
                    count,old,old_m2=state[name];delta=mean-old
                    state[name]=(count+n,old+delta*n/(count+n),old_m2+m2+delta**2*count*n/(count+n))
        if not state:raise ValueError('Empty Train dataset.')
        self.stats={}
        for name,(count,mean,m2) in state.items():
            std=np.sqrt(m2/count).astype(np.float32);small=std<1e-8;std[small]=1
            self.stats[name]={'mean':mean.astype(np.float32),'std':std,'count':count,'std_floor_applied':small.tolist()}
        return self

    def validate_dataset(self,dataset):
        if (self.mode!=dataset.mode or self.fold_digest!=fold_identity(dataset.fold)
                or self.cache_fingerprint!=dataset.manifest['fingerprint'] or self.subjects!=dataset.fold['train']):
            raise ValueError('Scaler mode/fold/cache/Train-subject identity mismatch.')

    def transform(self,values):
        if set(values)!=set(BRANCHES):raise ValueError('Expected four native branches.')
        result={}
        for name,x in values.items():
            if x.shape!=tuple(branch_shapes()[name]) or not np.isfinite(x).all():raise ValueError('Invalid native window.')
            s=self.stats[name];a=((x-s['mean'][:,None])/s['std'][:,None]).astype(np.float32)
            if not np.isfinite(a).all():raise ValueError('Nonfinite normalized input.')
            result[name]=a
        return result

    def save(self,path):
        write_json(path,{'version':'native-branch-scaler-v1','mode':self.mode,'fold_digest':self.fold_digest,
            'cache_fingerprint':self.cache_fingerprint,'train_subjects':self.subjects,
            'weighting':'all native timesteps in Train windows, including overlap; each channel scaled separately',
            'ddof':0,'branches':{name:{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in s.items()} for name,s in self.stats.items()}})

    @classmethod
    def load(cls,path):
        r=read_json(path)
        if r['version']!='native-branch-scaler-v1' or set(r['branches'])!=set(BRANCHES):raise ValueError('Invalid scaler schema.')
        obj=cls();obj.mode=r['mode'];obj.fold_digest=r['fold_digest'];obj.cache_fingerprint=r['cache_fingerprint'];obj.subjects=r['train_subjects']
        if obj.mode not in ('control','window_zscore') or not obj.subjects:raise ValueError('Invalid scaler policy.')
        obj.stats={}
        for name,s in r['branches'].items():
            s=dict(s);s['mean']=np.asarray(s['mean'],dtype=np.float32);s['std']=np.asarray(s['std'],dtype=np.float32)
            if (s['mean'].shape!=(len(BRANCHES[name]['channels']),) or s['std'].shape!=s['mean'].shape
                    or not np.isfinite(s['mean']).all() or not np.isfinite(s['std']).all() or (s['std']<=0).any() or s['count']<=0):
                raise ValueError('Invalid saved scaler statistics.')
            obj.stats[name]=s
        return obj


def make_multirate_loader(dataset,batch_size=4,shuffle=None,seed=42,num_workers=0):
    if num_workers!=0:raise ValueError('Use num_workers=0 on this RAM-constrained configuration.')
    if batch_size<=0:raise ValueError('Batch size must be positive.')
    if shuffle is None:shuffle=dataset.role=='train'
    return DataLoader(dataset,batch_size=batch_size,shuffle=shuffle,drop_last=False,num_workers=0,
                      pin_memory=False,generator=torch.Generator().manual_seed(seed))
