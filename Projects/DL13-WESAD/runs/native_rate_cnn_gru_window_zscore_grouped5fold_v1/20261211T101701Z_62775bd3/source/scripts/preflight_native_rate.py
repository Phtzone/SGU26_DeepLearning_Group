"""Gate native-rate training on frozen comparison, normalization, and an actual batch."""
from contextlib import ExitStack
import logging
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
import traceback

import numpy as np
import psutil
import torch
from torch import nn
from torch.utils.data import DataLoader

from scripts.check_multirate_loader import build_cache
from scripts.native_rate_normalization import fold_audit, local_window_audit
from scripts.native_rate_reference import reference_paths, verify_reference
from scripts.verify_e1_baseline import verify_scalars
from src.data.multirate import BRANCHES
from src.data.multirate_cache import branch_shapes, verify_cache
from src.data.multirate_dataset import MultiRateDataset, MultiRateScaler
from src.evaluation.evaluator import evaluate
from src.evaluation.visualization import plt
from src.models import build_model
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.optimizer import class_weights, make_optimizer
from src.utils.config import ROOT, same_training_config
from src.utils.reproducibility import seed_everything
from src.utils.system_info import system_info
from src.utils.tensorboard_tracker import TensorBoardTracker
from src.utils.tracking import digest, file_hash, now, read_json, write_json


def preflight_directory(config, group_id):
    if not re.fullmatch(r'[A-Za-z0-9_-]+', group_id):
        raise ValueError('Invalid native training group ID.')
    return ROOT / 'results' / config['experiment']['id'] / 'preflight' / group_id


def runtime_hashes():
    paths = sorted((ROOT / 'src').rglob('*.py'))
    paths.append(ROOT / 'scripts/run_grouped_cv.py')
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in paths}


def require_preflight(config, split, group_id):
    folder = preflight_directory(config, group_id)
    path = folder / 'preflight_verification.json'
    if not path.is_file():
        raise ValueError('Native preflight is required. Run scripts.run_native_rate with this group ID.')
    proof = read_json(path)
    expected_source = dict(proof['runtime_source_sha256'])
    recovery_path = folder / 'test_export_recovery.json'
    if recovery_path.is_file():
        recovery = read_json(recovery_path)
        evaluator = 'src/evaluation/evaluator.py'
        if (recovery['group_id'] != group_id or recovery['preflight_sha256'] != file_hash(path)
                or recovery['before_evaluator_sha256'] != expected_source[evaluator]
                or recovery['after_evaluator_sha256'] != file_hash(folder / 'export_recovery/evaluator_after.py')
                or recovery['validation'] != 'passed'):
            raise ValueError('Native Test export recovery evidence does not match preflight.')
        expected_source[evaluator] = recovery['after_evaluator_sha256']
    if (proof['status'] != 'passed' or proof['group_id'] != group_id or digest(split) != proof['split_sha256']
            or not same_training_config(proof['effective_config'], config) or runtime_hashes() != expected_source):
        raise ValueError('Native preflight does not match this group, split, config or training source.')
    for relative, expected in proof['preflight_artifacts_sha256'].items():
        if file_hash(folder / relative) != expected:
            raise ValueError(f'Native preflight artifact changed: {relative}')
    cache = ROOT / config['data']['processed_dir']
    manifest = verify_cache(cache)
    if manifest['fingerprint'] != proof['cache_fingerprint']:
        raise ValueError('Native cache changed since preflight.')
    return cache, manifest, proof


def module_layout(model, inputs):
    rows, handles = {}, []
    for name, branch in model.branches.items():
        records = []
        rows[name] = records
        for layer in branch:
            def receive(layer, args, out, records=records):
                records.append({'layer': str(layer), 'input_shape': list(args[0].shape[1:]),
                                'output_shape': list(out.shape[1:]),
                                'parameters': sum(p.numel() for p in layer.parameters())})
            handles.append(layer.register_forward_hook(receive))
    try:
        with torch.inference_mode():
            model.eval()
            logits = model(inputs)
    finally:
        for handle in handles:
            handle.remove()
    assert logits.shape == (len(next(iter(inputs.values()))), 3)
    for name, branch in model.branches.items():
        rf = jump = 1
        for layer, row in zip(branch, rows[name], strict=True):
            if isinstance(layer, (nn.Conv1d, nn.MaxPool1d, nn.AvgPool1d)):
                kernel, stride = (getattr(layer, k) for k in ('kernel_size', 'stride'))
                dilation = getattr(layer, 'dilation', 1)
                kernel, stride, dilation = (value[0] if isinstance(value, tuple) else value for value in (kernel, stride, dilation))
                rf += (kernel - 1) * dilation * jump
                jump *= stride
            if isinstance(layer, (nn.AdaptiveAvgPool1d, nn.Flatten)):
                row['receptive_field_samples'] = branch_shapes()[name][1]
            else:
                row['receptive_field_samples'] = rf
            row['receptive_field_seconds'] = row['receptive_field_samples'] / BRANCHES[name]['rate']
    return rows


def smoke_batch(config, split, cache, manifest, folder, group_id):
    seed = config['training']['seeds'][0]
    seed_everything(seed, True, config['runtime']['torch_threads'])
    tc, fold = config['training'], split['folds'][0]
    requested = config['runtime']['device']
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if requested == 'auto' else requested)
    process = psutil.Process()
    with ExitStack() as stack:
        train, val = [MultiRateDataset(cache, fold, role, verified_manifest=manifest) for role in ('train', 'validation')]
        stack.callback(train.close)
        stack.callback(val.close)
        scaler = MultiRateScaler.load(folder / 'normalization/fold_01/normalization.json')
        train.set_scaler(scaler)
        val.set_scaler(scaler)
        start = perf_counter()
        inputs, labels, idx = next(iter(DataLoader(train, batch_size=tc['batch_size'], shuffle=False)))
        fetch = perf_counter() - start
        assert idx.tolist() == list(range(tc['batch_size'])) and labels.tolist() == train.labels[idx].tolist()
        for name, x in inputs.items():
            assert list(x.shape) == [tc['batch_size'], *branch_shapes()[name]]
            assert x.dtype == torch.float32 and torch.isfinite(x).all()
        inputs = {name: x.to(device) for name, x in inputs.items()}
        labels = labels.to(device)
        bytes_per_batch = sum(x.numel() * x.element_size() for x in inputs.values())
        seed_everything(seed, True, config['runtime']['torch_threads'])
        model = build_model(config, train.input_channels).to(device)
        seed_everything(seed, True, config['runtime']['torch_threads'])
        duplicate = build_model(config, train.input_channels).to(device)
        assert all(torch.equal(x, y) for x, y in zip(model.state_dict().values(), duplicate.state_dict().values(), strict=True))
        del duplicate
        layers = module_layout(model, inputs)
        trainable = sum(p.numel() for p in model.parameters())
        weights = class_weights(train.labels).to(device)
        assert class_weights(train.labels).tolist() == weights.cpu().tolist()
        optimizer = make_optimizer(model, tc)
        prior = {name: p.detach().clone() for name, p in model.named_parameters()}
        model.train()
        start = perf_counter()
        logits = model(inputs)
        loss = nn.functional.cross_entropy(logits, labels, weight=weights)
        forward = perf_counter() - start
        assert logits.shape == (tc['batch_size'], 3) and torch.isfinite(logits).all() and torch.isfinite(loss)
        start = perf_counter()
        loss.backward()
        backward = perf_counter() - start
        gradients = {name: float(sum(p.grad.detach().square().sum() for p in branch.parameters()).sqrt())
                     for name, branch in model.branches.items()}
        assert all(np.isfinite(x) and x > 0 for x in gradients.values())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc['gradient_clip_norm'], error_if_nonfinite=True)
        optimizer.step()
        assert any(not torch.equal(p, prior[name]) for name, p in model.named_parameters())
        model_state = {k: v.clone() for k, v in model.state_dict().items()}
        val_batch = next(iter(DataLoader(val, batch_size=tc['batch_size'], shuffle=False)))
        metrics, probability, _ = evaluate(model, [val_batch], device, weights)
        assert not model.training and np.allclose(probability.sum(axis=1), 1, rtol=0, atol=1e-6)
        assert all(torch.equal(p, model_state[k]) for k, p in model.state_dict().items())
        with TemporaryDirectory(dir=folder, prefix='.smoke-') as temporary:
            temp = Path(temporary)
            save_checkpoint(temp / 'checkpoint.pt', {'model': model.state_dict(), 'optimizer': optimizer.state_dict()})
            state = load_checkpoint(temp / 'checkpoint.pt')
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            assert all(torch.equal(p, model_state[k]) for k, p in model.state_dict().items())
            tracker = TensorBoardTracker(config, temp / 'tensorboard')
            tracker.start_run({'group_id': group_id, 'run_id': 'preflight', 'fold_id': 1, 'training_seed': seed,
                               'manifest_checksum': digest(split), 'effective_config': config}, group_id)
            batch = {'global_step': 1, 'train_loss': float(loss.detach()), 'learning_rate': tc['learning_rate'],
                     'gradient_norm': float(norm)}
            tracker.log_batch(batch)
            tracker.finish_run()
            verify_scalars(temp / 'tensorboard/batches', {'batch/loss': 'train_loss', 'batch/gradient_norm': 'gradient_norm'},
                           [batch], 'global_step')
        memory = process.memory_info()
    return {'layers': layers, 'trainable_parameters': trainable, 'input_shapes': branch_shapes(),
            'device': str(device), 'batch_size': tc['batch_size'], 'input_batch_bytes': bytes_per_batch,
            'loader_seconds': fetch, 'forward_and_loss_seconds': forward, 'backward_seconds': backward,
            'windows_per_second_forward_backward': tc['batch_size'] / (forward + backward),
            'process_rss_bytes': memory.rss, 'process_peak_working_set_bytes': getattr(memory, 'peak_wset', None),
            'model_type': config['experiment']['model'],
            'gradients_before_clip_by_branch': gradients, 'global_gradient_norm_before_clip': float(norm),
            'class_weights_fold_1': weights.cpu().tolist(), 'scheduler': None, 'validation_mode_state_unchanged': True,
            'validation_batch_loss': metrics['loss'], 'test_model_calls': 0, 'checkpoint_reload': True,
            'tensorboard_readback': True, 'seeded_initial_state_equal': True}


def architecture_artifacts(folder, smoke):
    output = folder / 'figures'
    output.mkdir(exist_ok=False)
    is_gru = smoke.get('model_type') == 'cnn_gru'
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis('off')
    names = {'chest': 'Chest', 'wrist_acc': 'Wrist ACC', 'wrist_bvp': 'Wrist BVP', 'wrist_slow': 'Wrist EDA/Temp'}
    for i, (branch, layers) in enumerate(smoke['layers'].items()):
        y = .82 - i * .20
        c, n = smoke['input_shapes'][branch]
        ax.text(.12, y, f"{names[branch]}\n{c} × {n:,} at {BRANCHES[branch]['rate']} Hz", ha='center', va='center',
                bbox={'boxstyle': 'round,pad=.55', 'fc': '#E5EEF7', 'ec': '#325C7B'})
        out_shape = layers[-1]['output_shape']
        branch_desc = (f"3 Conv1D blocks · align 30 steps\n{out_shape[0]} × {out_shape[1]}" if is_gru
                       else f"3 Conv1D blocks · global mean\n{out_shape[0]} features")
        ax.text(.43, y, branch_desc,
                ha='center', va='center', bbox={'boxstyle': 'round,pad=.55', 'fc': '#E8F3E9', 'ec': '#30694D'})
        ax.annotate('', xy=(.30, y), xytext=(.22, y), arrowprops={'arrowstyle': '->', 'color': '#526273'})
        ax.annotate('', xy=(.68, .51), xytext=(.56, y), arrowprops={'arrowstyle': '->', 'color': '#526273'})
    fusion_text = ('Concat [128, 30] → GRU(64)\nLinear 64 · ReLU · Dropout 0.3\n3 raw logits' if is_gru
                   else 'Concatenate 128 features\nLinear 64 · ReLU · Dropout 0.3\n3 raw logits')
    ax.text(.83, .51, fusion_text, ha='center', va='center',
            bbox={'boxstyle': 'round,pad=.6', 'fc': '#F8EDDF', 'ec': '#8A5933'})
    title = ('Native-rate CNN-GRU for synchronized 30-second WESAD windows' if is_gru
             else 'Native-rate CNN-1D for synchronized 30-second WESAD windows')
    ax.set_title(title, pad=12, fontsize=14)
    fig.tight_layout()
    for suffix in ('png', 'svg'):
        fig.savefig(output / f'architecture.{suffix}', dpi=200)
    plt.close(fig)
    heading = '# CNN-GRU native-rate' if is_gru else '# CNN-1D native-rate'
    stride_note = ('Lớp conv đầu nhánh ngực dùng stride 25 và các nhánh căn về đúng 30 bước thời gian (1 bước/giây) trước GRU.'
                   if is_gru else 'Lớp conv đầu nhánh ngực học lọc cục bộ với stride 16.')
    lines = [heading, '', f"{smoke['trainable_parameters']:,} tham số khả huấn. "
             f'Bốn nhánh dùng trực tiếp tensor theo đồng hồ gốc. {stride_note} '
             'Receptive field dưới đây tính trên lý thuyết cho điểm trong feature map. Padding ở biên làm giảm số mẫu thực.',
             '', '[PNG](figures/architecture.png) · [SVG](figures/architecture.svg)', '']
    for name, layers in smoke['layers'].items():
        lines.extend([f"## {name} · {BRANCHES[name]['rate']} Hz", '',
                      '| Tầng | Input [C,T] | Output | Tham số | Receptive field mẫu / giây |',
                      '| --- | --- | --- | ---: | --- |'])
        for row in layers:
            lines.append(f"| `{row['layer']}` | {row['input_shape']} | {row['output_shape']} | {row['parameters']} | "
                         f"{row['receptive_field_samples']} / {row['receptive_field_seconds']:.4f} |")
        lines.append('')
    if is_gru:
        lines.extend(['## Fusion, GRU và chi phí', '',
                      'Ghép bốn chuỗi đặc trưng về tensor `[B, 128, 30]`, chuyển vị `[B, 30, 128]` đưa vào 1 lớp GRU một chiều (64 hidden units), '
                      'sau đó lấy trạng thái cuối qua `Linear(64→64) + ReLU + Dropout(0.3) + Linear(64→3)`. '
                      'Weighted cross-entropy nhận logits.',
                      '', 'Common-rate E3 CNN-GRU dùng một nhánh Conv1D (480 bước) + GRU 64 với 80.227 tham số. '
                      'Khác biệt kiến trúc, stride và căn chỉnh chuỗi là một phần của đối chứng.',
                      '', f"Batch {smoke['batch_size']} có {smoke['input_batch_bytes'] / 2**20:.2f} MiB tensor đầu vào. "
                      f"Thiết bị preflight: `{smoke['device']}`. Peak working set: {smoke['process_peak_working_set_bytes']} byte."])
    else:
        lines.extend(['## Fusion và chi phí', '',
                      'Ghép vector 128 đặc trưng, Linear 128 → 64, ReLU, Dropout 0,3 và Linear 64 → 3. '
                      'Weighted cross-entropy nhận logits. Softmax dùng để lưu xác suất. AdaptiveAvgPool1d làm vector mỗi nhánh bao phủ toàn cửa sổ.',
                      '', 'Common-rate dùng một nhánh Conv1D với receptive field cục bộ 26 mẫu ở 64 Hz và 47.075 tham số. '
                      'Khác biệt kiến trúc, stride và pooling là một phần của đối chứng.',
                      '', f"Batch {smoke['batch_size']} có {smoke['input_batch_bytes'] / 2**20:.2f} MiB tensor đầu vào. "
                      f"Peak working set đo được trong tiến trình preflight là {smoke['process_peak_working_set_bytes']} byte."])
    (folder / 'ARCHITECTURE.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def protected_inputs(config):
    paths = {p for folder in reference_paths(config) for p in folder.rglob('*') if p.is_file()}
    for relative in (config['split']['manifest'], 'experiments/preprocessing_window_zscore_full/config.yaml',
                     'experiments/common_rate64_cnn1d_chest_temp_median_centering_grouped5fold_v1/Research_journal.md'):
        paths.add(ROOT / relative)
    paths.add(ROOT.parent / 'Research_journal.xlsx')
    return {str(p.relative_to(ROOT.parent)): file_hash(p) for p in sorted(paths)}


def run_preflight(config, split, group_id):
    out = preflight_directory(config, group_id)
    if (out / 'preflight_verification.json').exists():
        return require_preflight(config, split, group_id)[2]
    out.mkdir(parents=True, exist_ok=True)
    try:
        if (out / 'cache_preparation.json').exists():
            cache = ROOT / config['data']['processed_dir']
            manifest = verify_cache(cache)
            prep = read_json(out / 'cache_preparation.json')
            assert prep['status'] == 'passed' and prep['group_id'] == group_id and prep['fingerprint'] == manifest['fingerprint']
        else:
            data = config['data']
            source = {'input': {'verified_input': data['input_audit'], 'cache': data['processed_dir'], 'split': config['split']['manifest']}}
            cache, audited_split, manifest, _ = build_cache(source, logging.getLogger(__name__), out)
            assert split == audited_split
            manifest = verify_cache(cache)
            write_json(out / 'cache_preparation.json', {'status': 'passed', 'group_id': group_id,
                       'cache': str(cache), 'fingerprint': manifest['fingerprint']})
        protected = protected_inputs(config)
        reference_file = out / 'common_rate_reference.json'
        if reference_file.exists():
            ref = read_json(reference_file)
            assert ref['split_checksum'] == digest(split)
            assert ref['effective_config']['training'] == {**config['training'], 'seeds': [42]}
            assert ref['frozen_windows_sha256'] == file_hash(ROOT / config['data']['common_rate_test'] / 'window_index/windows.csv')
        else:
            ref = verify_reference(config, split)
            write_json(reference_file, ref)
        print('PASS frozen comparison and aligned window index', flush=True)
        stats_dir = out / 'normalization'
        if not stats_dir.exists():
            with TemporaryDirectory(dir=out, prefix='.audit-') as temporary:
                target = Path(temporary) / 'normalization'
                target.mkdir()
                moments, stage = local_window_audit(cache, manifest, split, target)
                write_json(target / 'audit.json', {'local': stage, **fold_audit(cache, manifest, split, target, moments)})
                target.rename(stats_dir)
        normalized = read_json(stats_dir / 'audit.json')
        smoke = smoke_batch(config, split, cache, manifest, out, group_id)
        architecture_artifacts(out, smoke)
        write_json(out / 'batch_verification.json', smoke)
        system = system_info()
        free = shutil.disk_usage(cache).free
        peak = normalized['largest_abs_z']
        peak_note = (f"{peak['max_abs_z']:.4f} ở {peak['channel']}, {peak['window_id']}, "
                     f"Fold {peak['fold']} {peak['role']}." if peak else 'Không ghi nhận mẫu vượt 10.')
        since = f"{smoke['loader_seconds']:.3f} s đọc batch, {smoke['forward_and_loss_seconds']:.3f} s forward/loss, {smoke['backward_seconds']:.3f} s backward."
        model_title = 'CNN-GRU' if config['experiment']['model'] == 'cnn_gru' else 'CNN-1D'
        device_label = (f"CUDA ({torch.cuda.get_device_name(0)})" if smoke['device'].startswith('cuda') and torch.cuda.is_available()
                        else f"CPU, {config['runtime']['torch_threads']} threads")
        report = [f'# Preflight {model_title} native-rate', '', f"**Đạt** cho group `{group_id}`.", '',
                  'SHA256 raw và cache đã kiểm. 15 subject, 2.134 cửa sổ, 2 cửa sổ loại theo quality mask đóng băng. '
                  'Các khoảng nửa kín, nhãn, thứ tự kênh và số mẫu khớp input audit. Cùng subject split 9/3/3, mỗi subject Test đúng một lần.',
                  '', 'Cả 5 bộ scaler fit trên Train, khớp phép tính độc lập bằng moments của các subject Train. '
                  'EDA và nhiệt độ giữ nguyên qua biến đổi cục bộ. Tất cả giá trị đầu vào sau transform đều hữu hạn.',
                  '', f"Kiểm cửa sổ phát hiện {normalized['local']['zero_variance']} trường hợp std bằng 0 và "
                  f"{normalized['local']['near_zero_variance']} trường hợp 0 < std < 1e−8. "
                  f"Max trị tuyệt đối Z sau scaler: {peak_note} "
                  'Bảng theo fold và theo subject ghi min/max, std và số mẫu vượt ngưỡng. Các mẫu hợp lệ được giữ theo mask.',
                  '', f"Forward/backward trên batch Train thật {smoke['batch_size']}, đủ nhánh có gradient hữu hạn. "
                  'Đã kiểm Adam update, reload checkpoint, Eval giữ nguyên parameters và BatchNorm buffers, cùng TensorBoard EventAccumulator. '
                  'Smoke chỉ gọi mô hình trên Train và Validation.',
                  '', f"{device_label}. Torch {torch.__version__}. {since} "
                  f"Batch đầu vào {smoke['input_batch_bytes'] / 2**20:.2f} MiB. Đĩa trống {free / 2**30:.1f} GiB.",
                  '', '[Đối chứng đã khóa](common_rate_reference.json) · [Bằng chứng batch](batch_verification.json) · '
                  '[Chuẩn hóa](normalization/audit.json) · [Kiến trúc](ARCHITECTURE.md).']
        (out / 'PREFLIGHT_REPORT.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
        for name, expected in protected.items():
            assert file_hash(ROOT.parent / name) == expected, name
        files = [p for p in out.rglob('*') if p.is_file() and p.name not in ('live.json', 'preflight_failures.log')]
        proof = {'status': 'passed', 'group_id': group_id, 'verified_at': now(), 'effective_config': config,
                 'split_sha256': digest(split), 'cache_fingerprint': manifest['fingerprint'], 'windows': ref['windows'],
                 'frozen_index_metadata_sha256': ref['frozen_index_metadata_sha256'], 'frozen_windows_sha256': ref['frozen_windows_sha256'],
                 'relative_verification': (out / 'preflight_verification.json').relative_to(ROOT).as_posix(),
                 'runtime_source_sha256': runtime_hashes(), 'protected_inputs_sha256': protected,
                 'preflight_artifacts_sha256': {p.relative_to(out).as_posix(): file_hash(p) for p in files},
                 'environment': system, 'disk_available_bytes': free, 'normalization': normalized, 'smoke': smoke}
        write_json(out / 'preflight_verification.json', proof)
        write_json(out / 'live.json', {'status': 'passed', 'group_id': group_id})
        return proof
    except BaseException:
        with (out / 'preflight_failures.log').open('a', encoding='utf-8') as stream:
            stream.write(now() + '\n' + traceback.format_exc())
        write_json(out / 'live.json', {'status': 'failed', 'group_id': group_id})
        raise
