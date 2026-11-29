"""Atomic, unnormalized float32 window caches for mixed-person native-rate batches."""
import gc
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from numpy.lib.format import open_memmap
from src.data.multirate import BRANCHES
from src.utils.tracking import digest, file_hash, read_json, write_json

VERSION='multirate-native-windows-float32-v1'


def branch_shapes():
    return {name:[len(s['channels']),30*s['rate']] for name,s in BRANCHES.items()}


def write_subject(folder, recording, rows, raw_sha256):
    """Publish one subject once. Never overwrite an existing completed cache."""
    folder=Path(folder)
    if not rows or any(r['subject_id']!=recording.subject for r in rows):
        raise ValueError('Expected nonempty windows from this subject.')
    identity={'version':VERSION,'subject':recording.subject,'raw_sha256':raw_sha256,
              'row_digest':digest(rows),'branches':BRANCHES,'normalized':False}
    if folder.exists():
        meta=read_json(folder/'metadata.json')
        if digest(meta['identity'])!=digest(identity) or any(file_hash(folder/k)!=h for k,h in meta['file_sha256'].items()):
            raise ValueError('Existing native cache identity or content mismatch.')
        return meta
    folder.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=folder.parent,prefix='.native-') as tmp:
        stage=Path(tmp)/'subject';stage.mkdir()
        arrays={name:open_memmap(stage/(name+'.npy'),mode='w+',dtype=np.float32,
                    shape=(len(rows),*shape)) for name,shape in branch_shapes().items()}
        try:
            for offset,row in enumerate(rows):
                window=recording.window(row)
                for name,x in window.items():arrays[name][offset]=x
            for a in arrays.values():a.flush()
        finally:
            for a in arrays.values():a._mmap.close()
            arrays.clear();gc.collect()
        files={p.name:file_hash(p) for p in stage.glob('*.npy')}
        meta={'identity':identity,'rows':rows,'windows':len(rows),'file_sha256':files}
        write_json(stage/'metadata.json',meta)
        # Windows indexers/virus scanners can briefly hold a newly written .npy.
        # Retry only transient sharing/access errors; keep the original failure
        # if the directory cannot be published. Existing destinations are never replaced.
        for attempt in range(6):
            try:
                stage.rename(folder)
                break
            except PermissionError:
                if folder.exists() or attempt==5:raise
                time.sleep(0.1*2**attempt)
    return meta


def finish_cache(root, spec, subject_meta):
    value={'version':VERSION,'spec':spec,'subjects':subject_meta,'normalized':False,'branch_shapes':branch_shapes()}
    value['fingerprint']=digest(value)
    path=Path(root)/'cache_manifest.json'
    if path.exists() and digest(read_json(path))!=digest(value):
        raise ValueError('Refusing to replace a different completed native cache.')
    write_json(path,value)
    return value


def verify_cache(root):
    root=Path(root);m=read_json(root/'cache_manifest.json');fingerprint=m.pop('fingerprint')
    if digest(m)!=fingerprint or m['version']!=VERSION or m['normalized'] or m['branch_shapes']!=branch_shapes():
        raise ValueError('Invalid native cache manifest.')
    m['fingerprint']=fingerprint
    for subject,meta_hash in m['subjects'].items():
        path=root/subject/'metadata.json'
        if file_hash(path)!=meta_hash:raise ValueError('Subject metadata changed.')
        meta=read_json(path)
        for name,h in meta['file_sha256'].items():
            if file_hash(path.parent/name)!=h:raise ValueError('Native cached array changed.')
    return m
