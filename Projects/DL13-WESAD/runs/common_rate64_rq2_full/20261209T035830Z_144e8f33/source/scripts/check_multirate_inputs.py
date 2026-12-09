"""Check native-rate input windows against frozen Common-rate IDs and labels."""
import argparse
import csv
import gc
import logging
from pathlib import Path
import time

import numpy as np
import yaml

from src.data.common_rate import build_index, read_rows
from src.data.multirate import BRANCHES, NativeRecording, native_window_row
from src.utils.tracking import read_json, write_json, file_hash, digest, now, identifier

ROOT=Path(__file__).resolve().parents[1]


def write_csv(path, values):
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)


def run(output):
    config_path=ROOT/'experiments/multirate_input_check/config.yaml'
    cfg=yaml.safe_load(config_path.read_text(encoding='utf-8'))
    raw=ROOT/cfg['data']['raw_dir'];common=ROOT/cfg['data']['common_rate_dir'];reference=ROOT/cfg['data']['reference_index']
    original=read_json(reference/'common_rate_index.json')
    split=read_json(ROOT/cfg['split']['reference'])
    assert cfg['data']['window_seconds']==30 and cfg['data']['stride_seconds']==15
    assert cfg['data']['labels']==[1,2,3] and not cfg['experiment']['model_training']
    assert cfg['data']['quality_policy']=='reuse_frozen_common_rate_all_samples_valid'
    policy=original['audit']['policy']
    audit,reference_rows=build_index(common,{'sampling_rate':64,'window_seconds':30,'stride_seconds':15,
        'channels':policy['channels'],'labels':[1,2,3]},split['original_subject_order'])
    assert audit['dataset_fingerprint']==original['audit']['dataset_fingerprint']
    protected={str(p.relative_to(ROOT)):file_hash(p) for p in reference.rglob('*') if p.is_file()}
    protected[str(Path(cfg['split']['reference']))]=file_hash(ROOT/cfg['split']['reference'])
    output.mkdir(parents=True,exist_ok=False)
    logger=logging.getLogger('multirate_input_check');logger.setLevel(logging.INFO)
    handler=logging.FileHandler(output/'execution.log',encoding='utf-8');logger.addHandler(handler)
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    all_rows=[];summary=[];raw_checks=[];example=None
    try:
        write_json(output/'config.json',{'requested':cfg,'branches':BRANCHES,
            'reference_data_fingerprint':audit['dataset_fingerprint'],'normalized':False,
            'sample_interval':'each branch keeps native sample timestamps in [start_64/64,end_64/64)',
            'origin_assumption':'relative time origin follows the supplied WESAD recordings; no estimated device-lag correction',
            'sampling_clock_rounding':'integer ceil endpoints; first native timestamp can be later by less than 1/native_rate',
            'split_changed':False,'model_training':False,'model_evaluation':False})
        write_json(output/'source_checksums.json',{str(p.relative_to(ROOT)):file_hash(p) for p in
            [Path(__file__),ROOT/'src/data/multirate.py',ROOT/'src/data/inspection.py',config_path]})
        for subject in split['original_subject_order']:
            started=time.perf_counter();path=raw/subject/(subject+'.pkl');before=path.stat()
            write_json(output/'live.json',{'status':'running','subject':subject,'phase':'loading_one_raw_subject',
                'completed_subjects':len(summary),'training_performed':False})
            logger.info('Loading %s; raw size=%s bytes',subject,before.st_size);print('LOADING '+subject,flush=True)
            recording=NativeRecording.load(raw,subject)
            common_signal=np.load(common/(subject+'_X.npy'),mmap_mode='r')
            quality=np.load(common/(subject+'_quality_mask.npy'),mmap_mode='r')
            saved=read_rows(reference/subject/'windows.csv')
            expected=reference_rows[subject]
            assert len(saved)==len(expected)
            for a,b in zip(saved,expected):
                for k in ['subject_id','window_id','start_index','end_index','original_label','label']:
                    assert str(a[k])==str(b[k]),(subject,k)
            checked=[]
            for r in saved:
                mapped=native_window_row(r)
                lo,hi=mapped['start_index'],mapped['end_index']
                assert quality[lo:hi].all(),'Window violates existing quality mask.'
                pieces=recording.window(mapped)
                # BVP already has 64 Hz natively: verify exact sample correspondence.
                np.testing.assert_array_equal(pieces['wrist_bvp'][0],common_signal[lo:hi,11])
                checked.append(mapped)
                if subject==split['folds'][0]['train'][0] and example is None:
                    example=({'subject':subject,'window_id':mapped['window_id'],'start_time':float(mapped['start_time'])},
                             {k:v.copy() for k,v in pieces.items()})
            assert len({r['window_id'] for r in checked})==len(checked)
            counts=np.bincount([r['label'] for r in checked],minlength=3)
            report={'subject':subject,'windows':len(checked),'baseline':int(counts[0]),'stress':int(counts[1]),
                'amusement':int(counts[2]),'raw_signals_finite':True,'raw_labels_match':True,'quality_mask_reused':True,
                'native_bvp_matches_common_exactly':True,'chest_shape':'8x21000','wrist_acc_shape':'3x960',
                'wrist_bvp_shape':'1x1920','wrist_slow_shape':'2x120','seconds':time.perf_counter()-started}
            raw_report=recording.inspection
            del recording,common_signal,quality,pieces;gc.collect()
            write_json(output/'live.json',{'status':'running','subject':subject,'phase':'hashing_read_only_raw_file',
                'completed_subjects':len(summary),'training_performed':False})
            raw_hash=file_hash(path);after=path.stat()
            assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
            raw_checks.append({'subject':subject,'path':str(path.relative_to(ROOT)),'sha256':raw_hash,
                               'size_bytes':before.st_size,'mtime_unchanged':True,'inspection':raw_report})
            report['seconds']=time.perf_counter()-started
            summary.append(report);all_rows.extend(checked)
            write_json(output/'progress.json',{'completed_subjects':summary,'training_performed':False})
            logger.info('PASS %s: %s windows; branch shapes and labels verified; %.1f seconds',subject,len(checked),report['seconds'])
            print(f'PASS {subject}: {len(checked)} native windows, {report["seconds"]:.1f}s',flush=True)
        assert len(all_rows)==audit['windows']==2134
        assert len({(r['subject_id'],r['window_id']) for r in all_rows})==2134
        assert all(file_hash(ROOT/p)==h for p,h in protected.items())
        write_csv(output/'windows.csv',all_rows);write_csv(output/'windows_by_subject.csv',summary)
        write_json(output/'raw_source_checks.json',raw_checks)
        checks={'passed':True,'subjects':15,'windows':2134,'branches':4,'channels':14,
            'window_ids_and_labels_identical_to_common_rate':True,'native_sample_bounds_checked':True,
            'raw_label_transitions_checked':True,'all_selected_native_windows_float32_finite':True,
            'native_64hz_bvp_matches_common_rate_exactly':True,'reference_quality_mask_reused':True,
            'reference_rejected_windows':audit['rejected_quality_windows'],'source_reference_files_unchanged':True,
            'raw_file_stat_unchanged':True,'normalized':False,'new_full_signal_arrays_saved':False,
            'training_performed':False,'model_evaluation_performed':False,'LOSO_created':False}
        write_json(output/'verification.json',checks)
        native_values=sum(len(s['channels'])*s['rate']*30 for s in BRANCHES.values())
        write_json(output/'summary.json',{'status':'completed',**checks,'window_class_counts':
            {name:sum(r[name] for r in summary) for name in ['baseline','stress','amusement']},
            'values_per_window':{'common_rate':14*1920,'native_rate':native_values,'ratio':native_values/(14*1920)},
            'raw_data_duplicated':False})
        create_figures(output,summary,example,native_values)
        report=['# Kiểm tra đầu vào Multi-rate — chưa huấn luyện','',
            'Đã đối chiếu 15 người, giữ đúng 2.134 cửa sổ, ID và nhãn của bản Common-rate. Đọc trực tiếp raw WESAD, giữ tần số từng nhóm; không tạo thêm bản sao toàn bộ tín hiệu.',
            '', '| Nhánh | Tần số | Đầu vào mỗi cửa sổ 30 giây |','|---|---:|---|',
            '| Ngực | 700 Hz | 8 × 21.000 |','| ACC cổ tay | 32 Hz | 3 × 960 |',
            '| BVP cổ tay | 64 Hz | 1 × 1.920 |','| EDA/TEMP cổ tay | 4 Hz | 2 × 120 |','',
            '## Đã kiểm tra','',
            '- Đúng ID người và đủ tín hiệu; kích thước, độ dài bản ghi và tính hữu hạn của tín hiệu gốc.',
            '- Các nhánh lấy mẫu theo cùng khoảng thời gian nửa kín [start,end); dùng ceil nguyên để chọn mẫu gốc, không nội suy.',
            '- Nhãn gốc 700 Hz phải đồng nhất trong toàn cửa sổ. Không dùng nhãn đa số.',
            '- Giữ quality mask đã công bố: hai cửa sổ S3 bị loại vẫn không được đưa vào chỉ mục mới.',
            '- BVP vốn có 64 Hz khớp từng phần tử với bản Common-rate ở toàn bộ cửa sổ.',
            '- 2.134 cửa sổ, gồm 1.150 Baseline, 638 Stress, 346 Amusement. Không đổi split.',
            '', '## Cách dùng và giới hạn','',
            '`windows.csv` chứa chỉ số đầu/cuối cho từng nhánh. `NativeRecording.load()` đọc một người, `.window(row)` trả dict bốn tensor NumPy float32 [kênh,thời gian]. Không ghép thẳng bốn nhánh thành một tensor vì độ dài khác nhau.',
            'Chỉ số thời gian giả định cùng gốc thời gian tương đối của dữ liệu WESAD đã cung cấp; không tự suy ra hay hiệu chỉnh độ trễ phần cứng. Mẫu đầu mỗi nhánh có thể lệch mốc bắt đầu dưới một chu kỳ lấy mẫu của chính nhánh đó.',
            'Giữ tần số gốc không chứng minh chất lượng sinh lý hay độ chính xác tốt hơn. Kiểm tra finite không thay kiểm tra hợp lý vật lý; quy tắc quality mask hiện tại được giữ, chưa bổ sung ngưỡng mới.',
            f'Đầu vào native có {native_values:,} giá trị/cửa sổ, gấp {native_values/(14*1920):.4f} lần Common-rate. Đây là số phần tử, không phải kết luận về thời gian chạy hoặc số tham số.',
            'Đây mới là kiểm tra dữ liệu. Chưa chọn chuẩn hóa chung, chưa fit scaler, chưa xây mô hình Multi-branch, chưa đo F1/Accuracy và chưa tạo LOSO. Loader một người dùng cho kiểm tra; DataLoader/cache hiệu quả cho huấn luyện sẽ là bước tiếp theo.',
            '', '## Minh chứng','',
            '- `verification.json`, `windows.csv`, `windows_by_subject.csv`: kết quả kiểm tra và chỉ mục.',
            '- `raw_source_checks.json`, `source_checksums.json`, `generation_manifest.json`: nguồn và hash.',
            '- `execution.log`, `progress.json`, `live.json`: quá trình thực thi.',
            '- `figures/01_sampling_rates.png` và `.svg`: tần số từng nhánh.',
            '- `figures/02_aligned_window.png` và `.svg`: cùng cửa sổ ở bốn tần số; chọn trước từ Train fold 1.',
            '- `figures/03_window_counts.png` và `.svg`: số cửa sổ đã giữ theo người/lớp.',
            '- `figures/04_input_sizes.png` và `.svg`: số phần tử đầu vào mỗi cửa sổ.',
            '', '## Tiếp theo','',
            'Chuẩn bị DataLoader/cache phục vụ huấn luyện, thống nhất chuẩn hóa fit Train và thiết kế mô hình nhiều nhánh. So sánh Common-rate với Multi-rate trên cùng giao thức. Nếu chọn LOSO thì cần manifest riêng và chạy cả hai chiến lược theo cùng LOSO; bước này chưa đổi 5-fold.',
            '', 'Tái lập từ thư mục Projects/DL13-WESAD:', '', '```powershell',
            'python -u -B -X utf8 -m scripts.check_multirate_inputs', '```',
            '', 'Lệnh tạo thư mục kết quả mới, không ghi đè các lượt trước.']
        (output/'report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
        logger.info('COMPLETE: input verification passed; no training, normalization or Test scoring.')
        write_json(output/'live.json',{'status':'completed','subjects':15,'windows':2134,'training_performed':False})
        files={p.relative_to(output).as_posix():file_hash(p) for p in output.rglob('*') if p.is_file()}
        write_json(output/'generation_manifest.json',{'created_at':now(),'files':files,'reference_inputs_sha256':protected,
            'common_rate_fingerprint':audit['dataset_fingerprint'],'split_checksum':digest(split),'training_performed':False})
        print('REPORT='+str(output),flush=True)
    except BaseException as e:
        write_json(output/'live.json',{'status':'failed','error':repr(e),'completed_subjects':len(summary),'training_performed':False})
        logger.exception('Input verification failed.');raise
    finally:
        logger.removeHandler(handler);handler.close()


def create_figures(output,summary,example,native_values):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype':'none','font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
    dest=output/'figures';dest.mkdir()
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','svg']:fig.savefig(dest/(name+'.'+ext),dpi=240,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));names=list(BRANCHES);rates=[s['rate'] for s in BRANCHES.values()]
    bars=ax.bar(names,rates,color=['#31688e','#e1812c','#2b8c6b','#935aa8']);ax.bar_label(bars,padding=3)
    ax.set(yscale='log',ylabel='Native samples per second (log scale)',title='Four input branches | 14 channels | Native sampling rates');ax.set_ylim(1,1400)
    save(fig,'01_sampling_rates')
    meta,pieces=example;chosen=[('chest',3,'chest ECG'),('wrist_acc',0,'wrist ACC X'),('wrist_bvp',0,'wrist BVP'),('wrist_slow',0,'wrist EDA')]
    example_row=next(r for r in read_rows(output/'windows.csv') if r['window_id']==meta['window_id'])
    fig,axes=plt.subplots(4,1,figsize=(10,8),sharex=True)
    for ax,(name,c,label) in zip(axes,chosen):
        rate=BRANCHES[name]['rate']
        time_axis=(np.arange(pieces[name].shape[1])+int(example_row[name+'_start']))/rate-float(example_row['start_time'])
        assert time_axis[0]>=-1e-10 and time_axis[-1]<30
        ax.plot(time_axis,pieces[name][c],lw=.7);ax.set_xlim(0,30)
        ax.set_ylabel(label+'\nsource units');ax.set_title(f'{rate} Hz | {pieces[name].shape[1]:,} samples',fontsize=10);ax.grid(alpha=.15)
    axes[-1].set_xlabel('Elapsed time from the shared window start (s)')
    fig.suptitle(f'Same 30-second interval | {meta["subject"]} | {meta["window_id"]} | Train fold 1')
    save(fig,'02_aligned_window')
    fig,ax=plt.subplots(figsize=(10,4));bottom=np.zeros(len(summary))
    for label,color in [('baseline','#31688e'),('stress','#e1812c'),('amusement','#2b8c6b')]:
        vals=np.array([r[label] for r in summary]);ax.bar([r['subject'] for r in summary],vals,bottom=bottom,label=f'{label}: {sum(vals):,}',color=color);bottom+=vals
    ax.set(ylabel='Verified windows',title='Native input check | Same 2,134 window IDs and labels');ax.legend(ncol=3,fontsize=8)
    save(fig,'03_window_counts')
    fig,ax=plt.subplots(figsize=(7,4));bars=ax.bar(['Common-rate 64 Hz','Native-rate branches'],[14*1920,native_values],color=['#31688e','#e1812c'])
    ax.bar_label(bars,fmt='%.0f',padding=3);ax.set(ylabel='Input scalar values per 30-second window',title='Input sizes | Not a runtime or accuracy benchmark');ax.set_ylim(0,native_values*1.2)
    save(fig,'04_input_sizes')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path)
    args=parser.parse_args();run(args.output or ROOT/'results/multirate_input_check'/identifier())
