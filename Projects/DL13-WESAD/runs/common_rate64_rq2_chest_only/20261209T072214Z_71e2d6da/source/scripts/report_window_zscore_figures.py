"""Export audited PNG/SVG figures from frozen CNN/GRU artifacts; no training."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLORS = ['#31688e', '#e1812c', '#2b8c6b']
LABELS = ['Baseline', 'Stress', 'Amusement']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def write_rows(path, values):
    with path.open('w', encoding='utf-8', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(values[0])); w.writeheader(); w.writerows(values)


def render(output):
    from src.data.common_rate import build_index
    from src.data.dataset import WindowDataset
    from src.data.window_preprocessing import window_zscore, OSCILLATORY_CHANNELS
    from src.utils.tracking import file_hash, write_json, now
    sources = {
        'CNN': ROOT/'results/preprocessing_window_zscore_cnn_full/20261124_full_seed42',
        'GRU': ROOT/'results/preprocessing_window_zscore_gru_full/20261124_full_seed42',
    }
    test_root = ROOT/'results/window_zscore_test/20261125_cnn_gru_seed42'
    configs = {name: read(p/'config.json') for name,p in sources.items()}
    config = configs['CNN'].get('effective_model', configs['CNN'].get('effective_cnn'))
    channels = config['data']['channels']
    split = read(ROOT/config['split']['manifest'])
    summaries = {name:read(p/'summary.json') for name,p in sources.items()}
    test_summary = read(test_root/'summary.json')
    audit, index_rows = build_index(ROOT/config['data']['processed_dir'], config['data'], split['original_subject_order'])
    assert audit['dataset_fingerprint'] == configs['CNN']['dataset_fingerprint'] == configs['GRU']['dataset_fingerprint']
    protected_paths = [p for source in sources.values() for p in source.rglob('*') if p.is_file()]
    protected_paths += [p for p in test_root.rglob('*') if p.is_file()]
    protected = {str(p.relative_to(ROOT)):file_hash(p) for p in protected_paths}
    assert not output.exists(), 'Use a new report directory; do not overwrite evidence.'
    output.mkdir(parents=True)
    for stage in ['preprocessing', 'training', 'test', 'tables']:
        (output/stage).mkdir()
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10,
        'axes.spines.top':False, 'axes.spines.right':False, 'svg.fonttype':'none'})
    catalog = []

    def save(fig, name, caption, evidence, slide=False):
        fig.tight_layout()
        for ext in ['png','svg']:
            fig.savefig(output/(name+'.'+ext), dpi=260, bbox_inches='tight')
        plt.close(fig)
        catalog.append({'figure':name,'caption_vi':caption,'source':evidence,'suggested_for_slides':slide})
        print('EXPORTED '+name, flush=True)

    # Verify identical preprocessing between the two model families, all folds.
    scaler_checks = []
    for fold in split['folds']:
        for mode in ['control','window_zscore']:
            a,b=[read(p/f'fold_{fold["fold_id"]:02d}'/mode/'normalization.json') for p in sources.values()]
            assert a['train_subjects'] == b['train_subjects'] == fold['train']
            for field in ['mean','std']:
                np.testing.assert_array_equal(a[field],b[field])
            scaler_checks.append({'fold':fold['fold_id'],'mode':mode,'CNN_GRU_scalers_equal':True})

    fig,ax=plt.subplots(figsize=(12,6)); ax.axis('off'); ax.set(xlim=(-.02,1.03),ylim=(-.04,1))
    boxes=[(.01,.73,.27,'WESAD: 15 people\n14 chest/wrist channels'),(.35,.73,.29,'Common-rate 64 Hz\n30 s windows / 15 s stride'),
           (.72,.73,.27,'Subject-wise 5-fold\n9 Train / 3 Val / 3 Test'),
           (.15,.35,.39,'Control\nTrain-only channel scaler'),(.15,.02,.39,'Window z-score: 10 channels\nThen Train-only channel scaler'),
           (.75,.20,.24,'CNN / GRU\nVal checkpoint selection\nThen frozen Test')]
    for x,y,width,label in boxes:
        ax.add_patch(FancyBboxPatch((x,y),width,.22,boxstyle='round,pad=0.012',fc='#edf4fa',ec=COLORS[0]))
        ax.text(x+width/2,y+.11,label,ha='center',va='center',fontsize=9)
    for start,end in [((.28,.84),(.34,.84)),((.64,.84),(.71,.84)),((.85,.72),(.85,.64)),
                      ((.85,.64),(.34,.64)),((.34,.64),(.34,.58)),
                      ((.34,.64),(.06,.64)),((.06,.64),(.06,.13)),((.06,.13),(.14,.13)),
                      ((.54,.46),(.64,.46)),((.64,.46),(.64,.31)),
                      ((.54,.13),(.64,.13)),((.64,.13),(.64,.31)),((.64,.31),(.74,.31))]:
        ax.annotate('',xy=end,xytext=start,arrowprops={'arrowstyle':'->','color':'#555'})
    ax.text(.35,.65,'Two alternatives',ha='center',va='bottom',fontsize=10)
    save(fig,'preprocessing/01_pipeline','Quy trình Common-rate và hai nhánh khảo sát chuẩn hóa. Hai nhánh là lựa chọn thay thế; không chạy nối tiếp control rồi window z-score.', 'Frozen config.json and split manifest',True)

    counts=np.array([[sum(int(r['label'])==c for r in index_rows[s]) for c in range(3)] for s in split['original_subject_order']])
    fig,ax=plt.subplots(figsize=(10,4)); bottom=np.zeros(15)
    for c,label in enumerate(LABELS):
        ax.bar(split['original_subject_order'],counts[:,c],bottom=bottom,color=COLORS[c],label=f'{label}: {counts[:,c].sum():,}')
        bottom+=counts[:,c]
    ax.set(ylabel='Valid windows',title=f'Window inventory | {counts.sum():,} windows | 15 people'); ax.legend(ncol=3,fontsize=8)
    save(fig,'preprocessing/02_window_counts','Số cửa sổ theo người và lớp sau lọc nhãn/chất lượng. Đây là thống kê dữ liệu, chưa phải điểm mô hình.','Window index and notebook quality policy',True)
    write_rows(output/'tables/window_counts.csv',[{'subject':s,**{LABELS[c]:int(counts[i,c]) for c in range(3)}} for i,s in enumerate(split['original_subject_order'])])

    fold=split['folds'][0]
    scalers={mode:read(sources['CNN']/f'fold_01/{mode}/normalization.json') for mode in ['control','window_zscore']}
    def transform(x, mode):
        s=scalers[mode]; return ((x-np.array(s['mean'],dtype=np.float32)[...,None])/np.array(s['std'],dtype=np.float32)[...,None]).astype(np.float32)
    keep=[i for i,c in enumerate(channels) if c not in OSCILLATORY_CHANNELS]
    selected=[i for i,c in enumerate(channels) if c in OSCILLATORY_CHANNELS]
    for field in ['mean','std']:
        np.testing.assert_array_equal(np.array(scalers['control'][field])[keep],np.array(scalers['window_zscore'][field])[keep])
    stats=[]; checks=[]
    for role in ['train','validation']:
        for subject in fold[role]:
            ds=WindowDataset(sources['CNN']/'window_index',[subject]); n=0
            accum={stage:{'sum':np.zeros(14),'sum2':np.zeros(14),'min':np.full(14,np.inf),'max':np.full(14,-np.inf),
                          'window_std_sum':np.zeros(14)} for stage in ['raw','control','window_zscore']}
            for offset in range(len(ds)):
                x=ds.raw_window(subject,offset); z=window_zscore(x,channels)
                np.testing.assert_array_equal(z[keep],x[keep])
                assert np.isfinite(z).all()
                raw_std=x[selected].astype(np.float64).std(axis=1)
                np.testing.assert_allclose(z[selected].astype(np.float64).mean(axis=1),0,atol=1e-6)
                np.testing.assert_allclose(z[selected].astype(np.float64).std(axis=1),np.where(raw_std<1e-8,0.,1.),atol=1e-6)
                versions={'raw':x,'control':transform(x,'control'),'window_zscore':transform(z,'window_zscore')}
                for stage,a in versions.items():
                    a=a.astype(np.float64); record=accum[stage]
                    record['sum']+=a.sum(axis=1);record['sum2']+=(a*a).sum(axis=1)
                    record['min']=np.minimum(record['min'],a.min(axis=1));record['max']=np.maximum(record['max'],a.max(axis=1))
                    record['window_std_sum']+=a.std(axis=1)
                n+=x.shape[1]
            for stage,a in accum.items():
                mean=a['sum']/n;std=np.sqrt(np.maximum(0,a['sum2']/n-mean*mean))
                for c,name in enumerate(channels):
                    stats.append({'fold':1,'split':role,'subject':subject,'stage':stage,'channel':name,'windows':len(ds),
                                  'mean':float(mean[c]),'std':float(std[c]),'min':float(a['min'][c]),'max':float(a['max'][c]),
                                  'mean_within_window_std':float(a['window_std_sum'][c]/len(ds))})
            checks.append({'subject':subject,'split':role,'windows':len(ds),'preserved_EDA_temperature':True,'selected_channel_local_zscore_checked':True})
        # Fixed first window of first listed subject; not chosen by performance.
        subject=fold[role][0];ds=WindowDataset(sources['CNN']/'window_index',[subject]);x=ds.raw_window(subject,0)
        versions=[x,transform(x,'control'),transform(window_zscore(x,channels),'window_zscore')]
        chosen=['chest_ECG','wrist_BVP','chest_EDA','chest_Temp'];titles=['Before normalization','Control: Train scaler','Window z-score + Train scaler']
        fig,axes=plt.subplots(4,3,figsize=(13,9),sharex=True)
        t=np.arange(x.shape[1])/64
        for j,a in enumerate(versions):
            for i,name in enumerate(chosen):
                axes[i,j].plot(t,a[channels.index(name)],lw=.75,color=COLORS[j]);axes[i,j].grid(alpha=.15)
                if i==0:axes[i,j].set_title(titles[j],fontsize=10)
                if j==0:axes[i,j].set_ylabel(name+'\n(raw units)' if j==0 else 'z-score')
                if i==3:axes[i,j].set_xlabel('Time within window (s)')
        fig.suptitle(f'Fold 1 {role} | {subject} | {ds.rows[0]["window_id"]} | Same 30 s window',fontsize=12)
        save(fig,f'preprocessing/03_waveforms_{role}',f'Cùng một cửa sổ của {subject} ({role}, fold 1) trước chuẩn hóa và sau hai cách xử lý. ECG/BVP có window z-score; EDA/nhiệt độ giữ nguyên trước scaler Train. Đơn vị gốc ở cột đầu, giá trị chuẩn hóa ở hai cột sau.',str(ds.rows[0]),role=='validation')
    write_rows(output/'tables/preprocessing_statistics.csv',stats)
    subjects=fold['train']+fold['validation']; matrices=[]
    for stage in ['control','window_zscore']:
        matrices.append(np.array([[next(r['mean'] for r in stats if r['subject']==s and r['stage']==stage and r['channel']==c) for s in subjects] for c in channels]))
    limit=max(1.,float(np.max(np.abs(matrices))));fig=plt.figure(figsize=(15,7))
    grid=fig.add_gridspec(1,3,width_ratios=[1,1,.035])
    axes=[fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1])];cax=fig.add_subplot(grid[0,2])
    for ax,matrix,title in zip(axes,matrices,['Control','Window z-score']):
        im=ax.imshow(matrix,aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.set(xticks=range(12),xticklabels=[s+('\nTrain' if s in fold['train'] else '\nVal') for s in subjects],
               yticks=range(14),yticklabels=channels,title=title)
        ax.tick_params(axis='x',labelsize=8);ax.axvline(8.5,color='black',lw=1.5)
    axes[1].tick_params(axis='y',labelleft=False)
    fig.colorbar(im,cax=cax,label='Mean normalized value per person')
    fig.suptitle('Fold 1 | Subject-level offsets after normalization | Train/Validation only')
    save(fig,'preprocessing/04_subject_offsets','Mean sau chuẩn hóa của từng kênh/người ở fold 1. Dùng cùng thang màu, không cắt giá trị cực trị. Đây là mô tả phân phối, không chứng minh điểm phân loại tăng.','tables/preprocessing_statistics.csv',True)

    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
    for j,stage in enumerate(['control','window_zscore']):
        data=[[r['mean_within_window_std'] for r in stats if r['channel']==c and r['stage']==stage] for c in channels]
        pos=np.arange(14)
        box=axes[j].boxplot(data,positions=pos,widths=.5,patch_artist=True)
        for patch in box['boxes']:patch.set_facecolor(COLORS[j]);patch.set_alpha(.5)
        axes[j].set_yscale('symlog',linthresh=1);axes[j].set(title=stage,ylabel='Mean within-window std\nper person (symlog scale)')
        axes[j].axhline(1,color='#777',ls='--',lw=.7)
    axes[-1].set_xticks(range(14),channels,rotation=40,ha='right',fontsize=8)
    fig.suptitle('Fold 1 | 12 Train/Validation people | Relative within-window amplitudes')
    save(fig,'preprocessing/05_window_scales','Phân bố độ lệch chuẩn trong cửa sổ sau chuẩn hóa. Mỗi điểm thống kê đại diện một người; đường 1 là mức tham chiếu, không phải mục tiêu bắt buộc cho bốn kênh được giữ mức nền.','tables/preprocessing_statistics.csv')

    source=ROOT/config['data']['processed_dir'];mask=np.load(source/'S3_quality_mask.npy',mmap_mode='r');bad=np.flatnonzero(~mask)
    assert len(bad)==265
    signal=np.load(source/'S3_X.npy',mmap_mode='r');lo=max(0,int(bad[0])-20*64);hi=min(len(mask),int(bad[-1])+20*64)
    t=np.arange(lo,hi)/64; fig,axes=plt.subplots(2,1,figsize=(10,5),sharex=True)
    axes[0].plot(t,signal[lo:hi,channels.index('chest_Temp')],lw=.8,color=COLORS[0]);axes[0].set_ylabel('chest_Temp (source units)')
    axes[1].step(t,mask[lo:hi].astype(int),where='post',color=COLORS[2]);axes[1].set(yticks=[0,1],yticklabels=['Invalid','Valid'],xlabel='Time in S3 recording (s)')
    for ax in axes:ax.axvspan(bad[0]/64,(bad[-1]+1)/64,color='#d73027',alpha=.18)
    fig.suptitle('Existing quality mask | S3 | 265 invalid timepoints at 64 Hz')
    save(fig,'preprocessing/06_quality_mask','Vùng S3 đã bị đánh dấu không hợp lệ, gồm khoảng đệm. 265 điểm thời gian không tương đương 265 cửa sổ; pipeline loại hai cửa sổ giao vùng này. Quy tắc mask đã có trước khảo sát z-score.','Notebook 02 arrays and frozen window index')

    learning_tables=[]
    for model,source in sources.items():
        summary=summaries[model]
        for metric,ylabel in [('loss','Weighted cross-entropy'),('f1','Macro-F1 (pooled windows)'),('selection','Validation Macro-F1 (mean/person)')]:
            fig,axes=plt.subplots(2,3,figsize=(13,7),sharey=metric!='loss');axes=axes.ravel()
            for fid,ax in enumerate(axes[:5],1):
                for j,mode in enumerate(['control','window_zscore']):
                    h=rows(source/f'fold_{fid:02d}'/mode/'epochs.csv')
                    s=next(r for r in summary['folds'] if r['fold']==fid and r['mode']==mode)
                    assert len(h)==s['epochs']
                    best=next(r for r in h if int(r['epoch'])==s['best_epoch'])
                    assert abs(float(best['val_subject_macro_f1'])-s['best_val_subject_f1'])<1e-12
                    epochs=[int(r['epoch']) for r in h]
                    fields=[('val_subject_macro_f1','-',mode)] if metric=='selection' else [
                        ('train_loss' if metric=='loss' else 'train_macro_f1','--',mode+' Train'),
                        ('val_loss' if metric=='loss' else 'val_macro_f1','-',mode+' Val')]
                    for field,style,label in fields:ax.plot(epochs,[float(r[field]) for r in h],style,color=COLORS[j],label=label,lw=1.2)
                    if metric=='selection':ax.scatter(s['best_epoch'],s['best_val_subject_f1'],color=COLORS[j],s=28,zorder=4)
                    if metric=='selection':learning_tables.append({'model':model,'mode':mode,**s})
                ax.set(title=f'Fold {fid}',xlabel='Epoch',ylabel=ylabel);ax.grid(alpha=.15)
                if metric!='loss':ax.set_ylim(0,1)
            axes[5].axis('off');handles,labels=axes[0].get_legend_handles_labels();axes[5].legend(handles,labels,loc='center',fontsize=10)
            fig.suptitle(f'{model} | Same full training budget and early stopping | {ylabel}')
            save(fig,f'training/{model}_{metric}',f'{model}: {ylabel} ở đủ 5 folds, đối chiếu control và window z-score. Nét đứt là Train khi có; điểm tròn ở hình selection là checkpoint được chọn bằng Validation, không phải điểm Test.',str(source.relative_to(ROOT))+'/fold_XX/{mode}/epochs.csv',metric=='loss')
    write_rows(output/'tables/training_summary.csv',learning_tables)

    test_tables=[];predictions={};person={}
    def class_metrics(preds):
        matrix=np.zeros((3,3),dtype=int)
        for r in preds:matrix[int(r['true_label']),int(r['predicted_label'])]+=1
        tp=np.diag(matrix);precision=np.divide(tp,matrix.sum(axis=0),out=np.zeros(3),where=matrix.sum(axis=0)>0)
        recall=np.divide(tp,matrix.sum(axis=1),out=np.zeros(3),where=matrix.sum(axis=1)>0)
        f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(3),where=precision+recall>0)
        return matrix,precision,recall,f1
    for model in sources:
        for mode in ['control','window_zscore']:
            preds=rows(test_root/model/mode/'oof_predictions.csv');subjects_data=rows(test_root/model/mode/'subject_metrics.csv')
            assert len(preds)==2134 and len({(r['subject_id'],r['window_id']) for r in preds})==2134
            assert len(subjects_data)==15 and len({r['subject_id'] for r in subjects_data})==15
            person[model,mode]={r['subject_id']:float(r['macro_f1']) for r in subjects_data};predictions[model,mode]=preds
            f1=float(np.mean(list(person[model,mode].values())))
            np.testing.assert_allclose(f1,test_summary['models'][model+'_'+mode]['macro_f1'],rtol=0,atol=1e-12)
            test_tables.append({'model':model,'mode':mode,**test_summary['models'][model+'_'+mode]})
    write_rows(output/'tables/test_summary.csv',test_tables)

    fig,ax=plt.subplots(figsize=(8,4)); x=np.arange(2)
    for j,mode in enumerate(['historical','control','window_zscore']):
        values=[test_summary['historical_test'][m]['macro_f1'] if mode=='historical' else test_summary['models'][m+'_'+mode]['macro_f1'] for m in sources]
        bars=ax.bar(x+(j-1)*.24,values,.23,color=COLORS[j],label=mode);ax.bar_label(bars,fmt='%.4f',fontsize=9,padding=3)
    ax.set(xticks=x,xticklabels=list(sources),ylim=(0,1),ylabel='Test Macro-F1 (mean/person)',title='Primary Test metric | 15 people');ax.legend(ncol=3,fontsize=9)
    save(fig,'test/01_primary_comparison','Macro-F1 Test trung bình theo người. Phân biệt baseline lịch sử với control chạy lại; chênh lệch do khảo sát chuẩn hóa dùng control cùng đợt làm đối chứng. Một seed chưa chứng minh độ ổn định.','summary.json and per-model subject_metrics.csv',True)

    for kind in ['scores','differences']:
        fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True,sharey=True)
        for ax,model in zip(axes,sources):
            subjects=split['original_subject_order'];x=np.arange(15)
            a=np.array([person[model,'control'][s] for s in subjects]);b=np.array([person[model,'window_zscore'][s] for s in subjects])
            if kind=='scores':
                ax.bar(x-.18,a,.36,color=COLORS[0],label='Control');ax.bar(x+.18,b,.36,color=COLORS[1],label='Window z-score');ax.set_ylim(0,1);ax.legend(fontsize=8)
            else:
                ax.bar(x,b-a,color=np.where(b-a>=0,COLORS[2],'#c64d45'));ax.axhline(0,color='black',lw=.8);ax.set_ylim(-1,1)
            ax.set(title=model,ylabel='Test Macro-F1' if kind=='scores' else 'Window z-score minus control')
            ax.set_xticks(x,subjects)
        axes[-1].set_xlabel('Test person');fig.suptitle('Paired comparison | Same person in both experiments')
        save(fig,f'test/02_subject_{kind}','Kết quả ghép cặp theo người giữa hai cách xử lý. Điểm trung bình có thể tăng dù một số người giảm; đây là mô tả trên Test đã đánh giá.','CNN|GRU/control|window_zscore/subject_metrics.csv',kind=='scores')

    perclass=[]
    for model in sources:
        fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
        fig2,axs=plt.subplots(1,2,figsize=(10,4),sharey=True)
        for j,mode in enumerate(['control','window_zscore']):
            matrix,precision,recall,f1=class_metrics(predictions[model,mode]);norm=matrix/matrix.sum(axis=1,keepdims=True)
            im=axes[j].imshow(norm,cmap='Blues',vmin=0,vmax=1)
            axes[j].set(xticks=range(3),yticks=range(3),xticklabels=LABELS,yticklabels=LABELS,xlabel='Predicted class',title=mode)
            for i in range(3):
                for k in range(3):axes[j].text(k,i,f'{matrix[i,k]}\n{norm[i,k]:.1%}',ha='center',va='center',color='white' if norm[i,k]>.6 else 'black')
            for metric,values,ax in [('Recall',recall,axs[0]),('F1',f1,axs[1])]:
                bars=ax.bar(np.arange(3)+(j-.5)*.32,values,.32,color=COLORS[j],label=mode);ax.bar_label(bars,fmt='%.2f',fontsize=8)
                ax.set(xticks=range(3),xticklabels=LABELS,ylim=(0,1.12),title=metric)
            for c,label in enumerate(LABELS):perclass.append({'model':model,'mode':mode,'class':label,'precision':precision[c],'recall':recall[c],'f1':f1[c],'support':int(matrix[c].sum()),'aggregation':'pooled OOF windows'})
        axes[0].set_ylabel('True class');fig.suptitle(f'{model} | Test confusion | Counts and row percentages | 2,134 OOF windows')
        save(fig,f'test/{model}_confusion',f'{model}: nhầm lẫn Test gộp 2.134 cửa sổ; số và tỷ lệ theo hàng. Hình này không phải cách tính metric chính trung bình theo người.','OOF predictions.csv',True)
        axs[0].legend(fontsize=8);fig2.suptitle(f'{model} | Per-class Test metrics | Pooled OOF windows')
        save(fig2,f'test/{model}_classes',f'{model}: Recall và F1 từng lớp tính trên dự đoán OOF gộp. Không đồng nhất với Macro-F1 trung bình theo người.','OOF predictions.csv')
    write_rows(output/'tables/per_class_test.csv',perclass)
    assert all(file_hash(ROOT/p)==h for p,h in protected.items()),'An original artifact changed.'
    write_json(output/'verification.json',{'passed':True,'data_fingerprint':audit['dataset_fingerprint'],
        'original_artifacts_unchanged':True,'training_performed':False,'model_evaluation_performed':False,
        'Test_used_for_preprocessing_statistics':False,'preprocessing_scope':'Fold 1 Train/Validation only',
        'scalers_shared_across_models':scaler_checks,'preprocessing_checks':checks,
        'windows':audit['windows'],'rejected_quality_windows':audit['rejected_quality_windows'],
        'Test_variant_counts':4,'Test_windows_each':2134,'Test_people_each':15})
    write_rows(output/'figure_catalog.csv',catalog)
    guide=['# Bộ hình window z-score cho báo cáo và slide','',
        'Bộ hình mô tả nhánh thử nghiệm Common-rate 64 Hz + window z-score; không xác nhận đây là quy trình đã chốt của cả nhóm. Chỉ có CNN và GRU, không chứa E3. Hình xuất từ dữ liệu/log/dự đoán đã có, không huấn luyện hoặc đánh giá mô hình thêm.',
        '', '## Chọn hình để dùng','',
        '- Tiền xử lý: pipeline, số cửa sổ, cùng cửa sổ trước/sau chuẩn hóa và mean theo người.',
        '- Huấn luyện: mỗi mô hình có loss, F1 gộp cửa sổ và tiêu chí chọn checkpoint theo người; đều hiển thị đủ 5 folds.',
        '- Test: bảng so sánh chính, điểm/chênh lệch theo người, confusion matrix và metric từng lớp.',
        '- PNG để dán Excel/slide; SVG để phóng to hoặc chỉnh hình trong công cụ hỗ trợ vector. Mỗi hình có cùng tên ở cả hai định dạng.',
        '', '## Cách đọc và giới hạn','',
        'Hai nhánh chuẩn hóa là phương án thay thế. Control dùng scaler từ Train; window z-score chuẩn hóa từng cửa sổ trên 10 kênh rồi dùng scaler Train sau biến đổi. Hai kênh EDA và hai kênh nhiệt độ giữ nguyên trước scaler Train.',
        'Minh chứng tiền xử lý chỉ đọc Train/Validation fold 1; không đại diện thống kê cho toàn bộ các fold. Hình dạng sóng chọn cố định cửa sổ đầu của người đầu trong manifest, không chọn theo điểm mô hình.',
        'Mỗi model Test vẫn gồm 15 người/2.134 cửa sổ. Metric chính là trung bình Macro-F1 từng người. Confusion matrix và per-class metrics dùng OOF gộp cửa sổ nên phải ghi rõ cách tổng hợp.',
        'Test lịch sử đã được xem trước khi khám phá chuẩn hóa mới. Kết quả mang tính thăm dò trên cùng cohort và một seed; không khẳng định cải thiện độc lập hay ổn định.',
        '', '## Danh mục hình và chú thích','']
    for item in catalog:
        name=item['figure'];guide += [f'### {name}', '', f'[PNG]({name}.png) · [SVG]({name}.svg)', '', item['caption_vi'], '', f'Nguồn: `{item["source"]}`.', '']
    guide+=['## Tái lập','', 'Từ thư mục Projects/DL13-WESAD:', '', '```powershell',
        'python -B -m scripts.report_window_zscore_figures --output results/window_zscore_test/20261125_cnn_gru_seed42/report_assets_v2', '```', '',
        'Dùng thư mục output mới; script từ chối ghi đè. Xem verification.json, generation_manifest.json và tables/ để đối chiếu số liệu.']
    (output/'FIGURE_GUIDE.md').write_text('\n'.join(guide)+'\n',encoding='utf-8')
    (output/'execution.log').write_text('\n'.join([f'{now()} Generated {len(catalog)} PNG/SVG figure pairs from frozen data.',
        'No training; no model evaluation; original artifacts unchanged.',*['EXPORT '+r['figure'] for r in catalog]])+'\n',encoding='utf-8')
    files={p.relative_to(output).as_posix():file_hash(p) for p in output.rglob('*') if p.is_file()}
    write_json(output/'generation_manifest.json',{'created_at':now(),'script_sha256':file_hash(Path(__file__)),
        'input_sha256':protected,'outputs_sha256':files,'figure_pairs':len(catalog),'training_performed':False,'evaluation_performed':False})
    print(f'COMPLETE: {len(catalog)} figure pairs. Guide: {output / "FIGURE_GUIDE.md"}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    render(p.parse_args().output)
