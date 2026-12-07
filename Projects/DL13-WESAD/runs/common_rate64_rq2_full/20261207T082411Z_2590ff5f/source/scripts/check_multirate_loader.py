"""Build an immutable native window cache; verify Train/Val loaders, without models.

Run as: python -m scripts.check_multirate_loader --output <new-result-directory>
Torch is deliberately imported only after the one-person-at-a-time raw cache build.
"""
import argparse
import csv
import gc
import logging
from pathlib import Path
import shutil
import time

import numpy as np
import yaml

from src.data.multirate import BRANCHES, NativeRecording
from src.data.multirate_cache import VERSION, branch_shapes, finish_cache, verify_cache, write_subject
from src.utils.tracking import digest, file_hash, identifier, now, read_json, write_json

ROOT=Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    with Path(path).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def build_cache(cfg, logger, output):
    source=ROOT/cfg['input']['verified_input'];cache=ROOT/cfg['input']['cache']
    previous=read_json(source/'generation_manifest.json')
    if not read_json(source/'verification.json')['passed']:
        raise ValueError('Native inputs have not passed verification.')
    for name,expected in previous['files'].items():
        if file_hash(source/name)!=expected:raise ValueError(f'Input audit changed: {name}')
    split_path=ROOT/cfg['input']['split'];split=read_json(split_path)
    if digest(split)!=previous['split_checksum']:raise ValueError('Split changed since input audit.')
    with (source/'windows.csv').open(encoding='utf-8',newline='') as stream:
        rows=list(csv.DictReader(stream))
    raw=read_json(source/'raw_source_checks.json')
    spec={'version':VERSION,'window_index_sha256':file_hash(source/'windows.csv'),
          'raw_sources':{r['subject']:r['sha256'] for r in raw},'branches':BRANCHES,
          'window_seconds':30,'stride_seconds':15,'labels':[1,2,3],'normalized':False}
    expected_bytes=len(rows)*sum(c*t for c,t in branch_shapes().values())*4
    if not (cache/'cache_manifest.json').exists() and shutil.disk_usage(ROOT).free<expected_bytes+1024**3:
        raise OSError('Need native cache size plus 1 GiB free space.')
    if (cache/'cache_manifest.json').exists():
        old=verify_cache(cache)
        if digest(old['spec'])!=digest(spec):raise ValueError('Existing cache uses different source inputs.')
    metadata={}
    for entry in raw:
        subject=entry['subject'];path=ROOT/entry['path'];before=path.stat()
        write_json(output/'live.json',{'status':'running','stage':'cache','subject':subject,'model_training':False})
        print(f'CACHE {subject}: checking raw hash',flush=True)
        if file_hash(path)!=entry['sha256']:raise ValueError(f'Raw source differs from audit: {subject}')
        subject_rows=[r for r in rows if r['subject_id']==subject]
        if (cache/subject/'metadata.json').exists():
            meta=read_json(cache/subject/'metadata.json')
            if (meta['identity']['raw_sha256']!=entry['sha256']
                    or meta['identity']['row_digest']!=digest(subject_rows)
                    or digest(meta['identity']['branches'])!=digest(BRANCHES)):
                raise ValueError(f'Resumable cache identity mismatch: {subject}')
            if any(file_hash(cache/subject/k)!=h for k,h in meta['file_sha256'].items()):
                raise ValueError(f'Resumable cache is corrupt: {subject}')
        else:
            recording=NativeRecording.load(path.parent.parent,subject)
            write_subject(cache/subject,recording,subject_rows,entry['sha256'])
            del recording;gc.collect()
        after=path.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
            raise ValueError(f'Raw source changed while caching: {subject}')
        metadata[subject]=file_hash(cache/subject/'metadata.json')
        logger.info('PASS cache %s: %s windows, raw SHA-256 matches input audit',subject,len(subject_rows))
        print(f'PASS cache {subject}: {len(subject_rows)} windows',flush=True)
    if set(metadata)!=set(split['original_subject_order']):raise ValueError('Incomplete subjects.')
    manifest=finish_cache(cache,spec,metadata)
    verify_cache(cache)
    return cache,split,manifest,source


def check_loader(cache, fold, mode, batch_size, seed, dest, logger):
    import torch
    from src.data.multirate_dataset import MultiRateDataset, MultiRateScaler, make_multirate_loader
    torch.set_num_threads(2)
    dest.mkdir(parents=True,exist_ok=False)
    train=MultiRateDataset(cache,fold,'train',mode)
    val=MultiRateDataset(cache,fold,'validation',mode)
    try:
        started=time.perf_counter();scaler=MultiRateScaler().fit(train,block_size=batch_size)
        scaler_path=dest/'train_scaler.json';scaler.save(scaler_path)
        loaded=MultiRateScaler.load(scaler_path)
        for name,x in scaler.transform(train.prepared_window(0)).items():
            np.testing.assert_array_equal(x,loaded.transform(train.prepared_window(0))[name])
        scaler_hash=file_hash(scaler_path)
        train.set_scaler(loaded);val.set_scaler(loaded)
        fitted_seconds=time.perf_counter()-started
        stats=[];coverage=[];roles={}
        for role,dataset in [('train',train),('validation',val)]:
            start=time.perf_counter();seen=[];state={};mixed=0;first_shapes=None
            loader=make_multirate_loader(dataset,batch_size=batch_size,seed=seed)
            for batch,(values,labels,indices) in enumerate(loader):
                ids=indices.tolist();seen.extend(ids)
                expected=torch.tensor(dataset.labels[ids],dtype=torch.int64)
                if not torch.equal(labels,expected):raise ValueError('Label/index misalignment.')
                if set(values)!=set(BRANCHES):raise ValueError('Expected four branches.')
                subjects=[dataset.rows[i]['subject_id'] for i in ids]
                mixed+=int(len(set(subjects))>1)
                for name,x in values.items():
                    if tuple(x.shape)!=(len(ids),*branch_shapes()[name]) or x.dtype!=torch.float32 or not torch.isfinite(x).all():
                        raise ValueError('Invalid batch shape, dtype, or nonfinite value.')
                    a=x.numpy().astype(np.float64).transpose(1,0,2).reshape(x.shape[1],-1)
                    n=a.shape[1];mean=a.mean(axis=1);m2=((a-mean[:,None])**2).sum(axis=1)
                    if name not in state:state[name]=(n,mean,m2)
                    else:
                        count,old,old_m2=state[name];delta=mean-old
                        state[name]=(count+n,old+delta*n/(count+n),old_m2+m2+delta**2*count*n/(count+n))
                if first_shapes is None:first_shapes={k:list(v.shape) for k,v in values.items()}
                coverage.append({'role':role,'batch':batch,'windows':len(ids),'subjects':','.join(subjects),
                                 'window_ids':','.join(dataset.rows[i]['window_id'] for i in ids)})
            if sorted(seen)!=list(range(len(dataset))):raise ValueError('Missing or repeated windows in loader.')
            if role=='train' and mixed==0:raise ValueError('Train batches do not mix subjects.')
            for name,(count,mean,m2) in state.items():
                std=np.sqrt(m2/count)
                for channel,c in enumerate(BRANCHES[name]['channels']):
                    stats.append({'role':role,'branch':name,'channel':c,'samples':count,
                                  'mean':float(mean[channel]),'std':float(std[channel])})
                if role=='train':
                    np.testing.assert_allclose(mean,0,atol=5e-4)
                    expected_std=np.where(scaler.stats[name]['std_floor_applied'],0.,1.)
                    np.testing.assert_allclose(std,expected_std,atol=5e-4)
            roles[role]={'subjects':dataset.subjects,'windows':len(dataset),'batches':len(loader),
                         'mixed_subject_batches':mixed,'first_batch_shapes':first_shapes,
                         'full_iteration_seconds':time.perf_counter()-start,'each_window_once':True}
            logger.info('PASS %s/%s: %s windows, %s batches',mode,role,len(dataset),len(loader))
            print(f'PASS {mode}/{role}: {len(dataset)} windows, {len(loader)} batches',flush=True)
        if file_hash(scaler_path)!=scaler_hash:raise ValueError('Validation changed fitted scaler.')
        if set(train.subjects)&set(val.subjects):raise ValueError('Train/Val subject leakage.')
        if (set(train.subjects)|set(val.subjects))&set(fold['test']):raise ValueError('Test entered loader check.')
        summary={'mode':mode,'fold_id':fold['fold_id'],'roles':roles,'fit_train_only':True,
                 'scaler_roundtrip_exact':True,'scaler_unchanged_after_validation':True,
                 'train_normalized_mean_std_checked':True,'scaler_fit_seconds':fitted_seconds,
                 'test_loader_created':False,'test_scoring':False,'model_training':False}
        write_json(dest/'verification.json',{'passed':True,**summary})
        write_csv(dest/'channel_statistics.csv',stats);write_csv(dest/'batch_coverage.csv',coverage)
        return summary,stats
    finally:train.close();val.close();gc.collect()


def figures(output,all_stats,batch_size):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    dest=output/'figures';dest.mkdir()
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','svg'):fig.savefig(dest/f'{name}.{ext}',dpi=220,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,3.5));ax.axis('off')
    table=ax.table(cellText=[[n,s['rate'],f'({batch_size}, {len(s["channels"])}, {30*s["rate"]})']
                           for n,s in BRANCHES.items()],colLabels=['Branch','Native Hz','Batch shape [B, C, T]'],
                   cellLoc='center',loc='center');table.auto_set_font_size(False);table.set_fontsize(11);table.scale(1,1.7)
    ax.set_title('Native-rate DataLoader: four tensors, one label per window')
    save(fig,'01_native_batch_shapes')
    fig,axes=plt.subplots(2,2,figsize=(14,7),sharex=True)
    for row,(mode,stats) in enumerate(all_stats.items()):
        for role,color in [('train','#177d9a'),('validation','#df793b')]:
            values=[r for r in stats if r['role']==role]
            for col,field in enumerate(['mean','std']):
                axes[row,col].plot([r[field] for r in values],marker='o',label=role,color=color)
                axes[row,col].set_title(mode+' / '+field);axes[row,col].set_ylabel('Normalized '+field)
        for col,expected in enumerate([0,1]):
            axes[row,col].axhline(expected,color='grey',ls='--',lw=1);axes[row,col].legend()
    channels=[c for s in BRANCHES.values() for c in s['channels']]
    for ax in axes[-1]:ax.set_xticks(range(14),channels,rotation=65,ha='right')
    fig.suptitle('Fold 1: Train-only scaling; Validation retains held-out shifts',y=1.01)
    save(fig,'02_train_validation_channel_statistics')


def run(output):
    config_path=ROOT/'experiments/multirate_loader_check/config.yaml'
    cfg=yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if cfg['experiment']['model_training'] or cfg['experiment']['test_evaluation']:
        raise ValueError('This command only checks data input.')
    output.mkdir(parents=True,exist_ok=False)
    logger=logging.getLogger('multirate_loader');logger.setLevel(logging.INFO)
    handler=logging.FileHandler(output/'execution.log',encoding='utf-8');logger.addHandler(handler)
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    try:
        write_json(output/'config.json',cfg)
        protected={str(p.relative_to(ROOT)):file_hash(p) for p in [config_path,Path(__file__),
                   ROOT/'src/data/multirate.py',ROOT/'src/data/multirate_cache.py',ROOT/'src/data/multirate_dataset.py',
                   ROOT/'src/data/window_preprocessing.py',ROOT/cfg['input']['split']]}
        write_json(output/'source_checksums.json',protected)
        cache,split,manifest,source=build_cache(cfg,logger,output)
        reports=[];plot_stats={}
        for fold_id in cfg['loader']['folds_to_check']:
            fold=next(f for f in split['folds'] if f['fold_id']==fold_id)
            for mode in cfg['normalization']['modes']:
                write_json(output/'live.json',{'status':'running','stage':'loader_scaler','fold':fold_id,'mode':mode,'model_training':False})
                report,stats=check_loader(cache,fold,mode,cfg['loader']['batch_size'],cfg['loader']['seed'],
                                          output/f'fold_{fold_id:02d}'/mode,logger)
                reports.append(report);plot_stats[mode]=stats
        if any(file_hash(ROOT/p)!=h for p,h in protected.items()):raise ValueError('Source or split changed during check.')
        verify_cache(cache)
        figures(output,plot_stats,cfg['loader']['batch_size'])
        import torch
        cache_bytes=sum(p.stat().st_size for p in cache.rglob('*') if p.is_file())
        summary={'passed':True,'stage':'dataset_loader_scaler_verified','cache':str(cache.relative_to(ROOT)),
                 'cache_bytes':cache_bytes,'cache_fingerprint':manifest['fingerprint'],'cache_normalized':False,
                 'subjects_cached':len(manifest['subjects']),'input_windows':2134,'checks':reports,
                 'source_files_unchanged':True,'model_training':False,'test_evaluated':False,
                 'split_changed':False,'LOSO_created':False,'torch_version':torch.__version__,
                 'normalization_policy_locked_for_future_experiments':False}
        write_json(output/'summary.json',summary);write_json(output/'verification.json',summary)
        report=['# Kiểm tra Dataset/DataLoader Multi-rate','',
            'Đã tạo cache cửa sổ native-rate, chưa chuẩn hóa, cho 15 người và 2.134 cửa sổ. '
            'Cache giữ nguyên mẫu tín hiệu gốc và ID/nhãn từ bước kiểm tra đầu vào; dữ liệu raw và Common-rate không bị thay đổi.',
            '',f'Cache: `{cache.relative_to(ROOT).as_posix()}` ({cache_bytes/1024**3:.3f} GiB; được Git bỏ qua).',
            '', '## Phạm vi kiểm tra','',
            '- Chỉ fold 1 của manifest 5 folds, 9 Train / 3 Validation / 3 Test. Chỉ tạo loader Train và Validation.',
            '- Kiểm tra hai chế độ: control (Train z-score) và window_zscore (10 kênh dao động theo cửa sổ, rồi Train z-score toàn bộ 14 kênh).',
            '- EDA và nhiệt độ giữ nguyên trước bước Train z-score. Không áp dụng median centering nhiệt độ ngực.',
            '- Mỗi nhánh/kênh có mean/std riêng, fit từ các timestep của cửa sổ Train, tính cả phần chồng lấn; ddof=0, std < 1e-8 thay bằng 1.',
            '- Batch 4, trộn người trên Train, không bỏ batch cuối. Dùng memory map và num_workers=0 để hạn chế RAM.',
            '- Lưu/đọc lại scaler cho kết quả trùng chính xác. Validation dùng scaler Train và không làm thay đổi thống kê đã fit.',
            '- Mỗi cửa sổ Train/Validation đi qua loader đúng một lần; nhãn, ID, shape, float32 và tính hữu hạn đều được kiểm tra.',
            '', '| Chế độ | Train windows / batches | Validation windows / batches |','|---|---:|---:|']
        for r in reports:
            a=r['roles']['train'];b=r['roles']['validation']
            report.append(f'| {r["mode"]} | {a["windows"]} / {a["batches"]} | {b["windows"]} / {b["batches"]} |')
        report.extend(['','## Minh chứng','',
            '- `figures/01_native_batch_shapes.png`: cấu trúc một batch bốn nhánh.',
            '- `figures/02_train_validation_channel_statistics.png`: mean/std Train và Validation sau chuẩn hóa; chênh lệch Validation không phải lỗi tự động.',
            '- `fold_01/<mode>/train_scaler.json`: scaler, người dùng để fit và fingerprint dữ liệu.',
            '- `fold_01/<mode>/batch_coverage.csv`: ID cửa sổ/người theo batch.',
            '- `fold_01/<mode>/channel_statistics.csv`: thống kê từng kênh sau chuẩn hóa.',
            '- `execution.log`, `verification.json`, `source_checksums.json`, `generation_manifest.json`: log và kiểm tra tái lập.',
            '', '## Giới hạn và bước tiếp theo','',
            'Đây là kiểm tra kỹ thuật đầu vào, chưa chốt cách tiền xử lý cho so sánh mô hình. '
            'Chưa xây mô hình, chưa huấn luyện, chưa có loss/F1 mới, chưa đánh giá Test và chưa chuyển LOSO. '
            'Số mẫu native-rate lớn hơn không đồng nghĩa chạy nhanh hơn hay F1 cao hơn. '
            'Bước tiếp theo là chốt đối chứng Common-rate và thiết kế mô hình Multi-branch, rồi thử Train/Validation với cùng split và ngân sách tuning.'])
        (output/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
        logger.info('COMPLETE: Dataset/loader/scaler checks passed. No model or Test scoring.')
        write_json(output/'live.json',{'status':'completed','model_training':False,'test_evaluated':False})
        handler.flush()
        write_json(output/'generation_manifest.json',{'created_at':now(),
            'files':{p.relative_to(output).as_posix():file_hash(p) for p in output.rglob('*') if p.is_file()},
            'verified_input_manifest_sha256':file_hash(source/'generation_manifest.json'),
            'cache_manifest_sha256':file_hash(cache/'cache_manifest.json'),'source_files_sha256':protected})
        print('REPORT='+str(output),flush=True)
    except BaseException as exc:
        write_json(output/'live.json',{'status':'failed','error':repr(exc),'model_training':False})
        logger.exception('Loader check failed.');raise
    finally:
        logger.removeHandler(handler);handler.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/multirate_loader_check'/identifier())
    run(parser.parse_args().output.resolve())
