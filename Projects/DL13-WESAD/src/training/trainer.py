"""Train a fold, recover at epoch boundaries, select exclusively on validation."""
import copy
import time
import warnings
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from src.data.dataset import make_window_dataset
from src.data.normalization import ChannelScaler
from src.models import build_model
from src.training.optimizer import make_optimizer, class_weights
from src.training.callbacks import SelectionState
from src.training.checkpoint import save_checkpoint, load_checkpoint
from src.evaluation.evaluator import evaluate, export_test, inputs_to_device
from src.evaluation.metrics import metrics_by_subject
from src.evaluation.visualization import training_plots, confusion_plot
from src.utils.experiment_tracking import TrainingTracker
from src.utils.config import same_training_config
from src.utils.reproducibility import seed_everything, rng_state, restore_rng
from src.utils.tracking import now, identifier, write_json, read_json, file_hash


def completed_fold(folder):
    marker = folder / 'completion.json'
    if not marker.exists():
        return False
    recorded = read_json(marker)
    if not all((folder / f).is_file() and file_hash(folder / f) == h for f, h in recorded['files'].items()):
        raise ValueError(f'Completed fold artifacts were modified or are missing: {folder}')
    return read_json(folder / 'metadata.json')['status'] == 'completed'


def recover_epoch_logs(logger, history):
    """Repair the small crash interval after checkpoint commit but before log append."""
    for field, method in [('epoch_log', logger.epoch), ('validation_log', logger.validation)]:
        for record in history:
            row = record[field]
            # Idempotent writes also reconcile a missing v2 sidecar after a crash.
            method(row)


def train_fold(folder, cache, fold, seed, config, manifest_checksum, resume=False, interrupt=None, group_id=None,
               total_folds=None, *, native_manifest=None, validation_only=False, cache_windows=False):
    folder.mkdir(parents=True, exist_ok=True)
    roles = ('train', 'validation') if validation_only else ('train', 'validation', 'test')
    metadata_path = folder / 'metadata.json'
    previous = read_json(metadata_path) if metadata_path.exists() else None
    if previous is not None:
        if (previous.get('validation_only', False) != validation_only
                or not same_training_config(previous['effective_config'], config)
                or previous['manifest_checksum'] != manifest_checksum
                or previous['subjects'] != fold or previous['training_seed'] != seed):
            raise ValueError('Resume metadata/config/split/seed mismatch.')
    if completed_fold(folder):
        if not resume:
            raise FileExistsError('Completed fold exists; use resume to skip it.')
        print(f'[SKIP] seed={seed} fold={fold["fold_id"]}', flush=True)
        return read_json(folder / 'metadata.json')
    logger = TrainingTracker(folder / 'logs', config)
    attempt = identifier()
    metadata = previous if previous is not None else {
        'run_id': identifier(), 'fold_id': fold['fold_id'], 'training_seed': seed,
        'subjects': fold, 'started_at': now(), 'manifest_checksum': manifest_checksum,
        'effective_config': config, 'attempts': []}
    if validation_only:
        metadata['validation_only'] = True
    metadata['attempts'].append({'attempt_id': attempt, 'started_at': now()})
    metadata['status'] = 'running'
    metadata['effective_config'] = config
    write_json(metadata_path, metadata)
    started = time.perf_counter()
    history, elapsed_before = [], 0.0
    datasets = {}
    native = config['data'].get('source') == 'native_rate'
    try:
        seed_everything(seed, config['runtime']['deterministic'], config['runtime']['torch_threads'])
        requested = config['runtime']['device']
        device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if requested == 'auto' else requested)
        logger.event('fold_start', run_id=metadata['run_id'], attempt_id=attempt, fold_id=fold['fold_id'], seed=seed, device=str(device))
        if native:
            from src.data.multirate_dataset import MultiRateDataset, MultiRateScaler

            for role in roles:
                datasets[role] = MultiRateDataset(cache, fold, role, verified_manifest=native_manifest)
            scaler = MultiRateScaler().fit(datasets['train'])
            for dataset in datasets.values():
                dataset.set_scaler(scaler)
        else:
            datasets = {
                role: make_window_dataset(cache, fold[role], config)
                for role in roles
            }
            scaler = ChannelScaler().fit(datasets['train'])
            if config.get('comparison') and config.get('preprocessing', {}).get('mode') == 'window_zscore':
                from src.data.window_preprocessing import verify_reference_scalers

                verify_reference_scalers(config, fold, scaler)
            for dataset in datasets.values():
                dataset.scaler = scaler
        scaler.save(folder / 'normalization.json')
        logger.event(
            'preprocessing', train_subjects=fold['train'], validation_subjects=fold['validation'],
            test_subjects=fold['test'], window_counts={k: len(v) for k, v in datasets.items()},
            window_zscore_channels=list(getattr(
                scaler, 'window_zscore_channels', config['data'].get('window_zscore_channels', ())
            )),
        )
        tc = config['training']
        sources = dict(datasets)
        if native and cache_windows:
            # Materialize only this fold's deterministic, already scaled windows.
            # Index order, batch collation and the sampler's RNG stay unchanged.
            for role in ('train', 'validation'):
                sources[role] = [datasets[role][i] for i in range(len(datasets[role]))]
            metadata['cached_roles'] = ['train', 'validation']
        loaders = {role: DataLoader(dataset, batch_size=tc['batch_size'], shuffle=False, num_workers=config['runtime']['num_workers']) for role, dataset in sources.items()}
        train_loader = DataLoader(sources['train'], batch_size=tc['batch_size'], shuffle=True, num_workers=config['runtime']['num_workers'])
        model = build_model(config, datasets['train'].input_channels).to(device)
        optimizer = make_optimizer(model, tc)
        weights = class_weights(datasets['train'].labels).to(device)
        criterion = torch.nn.CrossEntropyLoss(weight=weights)
        selection = SelectionState(tc['early_stopping_patience'], tc['early_stopping_min_delta'])
        subject_selection = config['selection']['metric'] == 'val_subject_macro_f1'
        if native or datasets['train'].timeline:
            input_shape = datasets['train'].manifest['branch_shapes'] if native else list(
                datasets['train'].raw_window(fold['train'][0], 0).shape)
            metadata.update(group_id=group_id or folder.parent.parent.name, selection_metric=config['selection']['metric'],
                            input_shape=input_shape)
        last_path, best_path = folder / 'checkpoints/last.pt', folder / 'checkpoints/best.pt'
        epoch_start, step, best_state = 1, 0, None
        cache_keys = {s: key for dataset in datasets.values() for s, key in dataset.cache_keys.items()}
        if last_path.exists():
            if not resume:
                raise FileExistsError('Checkpoint exists; explicit resume required.')
            state = load_checkpoint(last_path)
            if not same_training_config(state['effective_config'], config) or state['manifest_checksum'] != manifest_checksum or state['cache_keys'] != cache_keys or state['run_id'] != metadata['run_id']:
                raise ValueError('Checkpoint identity/config/cache checksum mismatch.')
            model.load_state_dict(state['model'])
            optimizer.load_state_dict(state['optimizer'])
            selection.__dict__.update(state['early_stopping'])
            epoch_start, step = state['epoch'] + 1, state['global_step']
            history, best_state, elapsed_before = state['history'], state['best_model'], state['training_duration_seconds']
            # last.pt is authoritative even if an interrupted future epoch wrote best.pt.
            save_checkpoint(best_path, {**state, 'model': best_state, 'epoch': selection.best_epoch, 'checkpoint_kind': 'best'})
            recover_epoch_logs(logger, history)
            restore_rng(state['rng'])
            logger.event('resume', epoch_start=epoch_start, committed_global_step=step, attempt_id=attempt)
        elif resume:
            logger.event('resume', epoch_start=1, reason='No committed epoch; replay with a new attempt ID', attempt_id=attempt)
        metadata.update(logging_schema_version=2, device=str(device), architecture=str(model), trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                        window_counts={k: len(v) for k, v in datasets.items()},
                        label_distribution={k: np.bincount(v.labels, minlength=3).tolist() for k, v in datasets.items()},
                        class_weights=weights.cpu().tolist(), cache_keys=cache_keys)
        (folder / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        write_json(metadata_path, metadata)
        logger.event('model', parameters=metadata['trainable_parameters'])
        logger.start_run(metadata, group_id or folder.parent.parent.name, total_folds or fold['fold_id'],
                         {'history': history, 'epoch': epoch_start - 1, 'global_step': step} if resume else None)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', RuntimeWarning)
            for epoch in range(epoch_start, tc['max_epochs'] + 1):
                if selection.bad_epochs >= selection.patience:
                    break
                epoch_time = time.perf_counter()
                logger.event('epoch_start', epoch=epoch, attempt_id=attempt)
                logger.start_epoch(epoch, tc['max_epochs'], len(train_loader))
                model.train()
                numerator, denominator = 0.0, 0.0
                for batch_index, (x, y, _) in enumerate(train_loader):
                    batch_time = time.perf_counter()
                    x, y = inputs_to_device(x, device), y.to(device)
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(x)
                    loss = criterion(logits, y)
                    if not torch.isfinite(loss):
                        raise FloatingPointError('NaN/Inf training loss')
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc['gradient_clip_norm'], error_if_nonfinite=True)
                    optimizer.step()
                    step += 1
                    weight_sum = weights[y].sum().item()
                    numerator += loss.item() * weight_sum
                    denominator += weight_sum
                    logger.log_batch({'run_id': metadata['run_id'], 'attempt_id': attempt, 'fold_id': fold['fold_id'], 'training_seed': seed,
                                      'epoch': epoch, 'batch_index': batch_index, 'global_step': step, 'batch_size': len(y),
                                      'train_loss': loss.item(), 'learning_rate': optimizer.param_groups[0]['lr'], 'gradient_norm': norm.item(),
                                      'batch_duration_ms': (time.perf_counter() - batch_time) * 1000, 'timestamp': now()})
                    if interrupt:
                        interrupt(epoch, batch_index)
                train_metrics, _, _ = evaluate(model, loaders['train'], device, weights)
                val, val_probabilities, val_indices = evaluate(model, loaders['validation'], device, weights)
                score = val['macro_f1']
                if subject_selection:
                    validation = datasets['validation']
                    subject_metrics = metrics_by_subject(validation.labels[val_indices], val_probabilities.argmax(axis=1),
                                                         [validation.rows[i]['subject_id'] for i in val_indices])
                    subject_f1 = {subject: m['macro_f1'] for subject, m in subject_metrics.items()}
                    score = float(np.mean(list(subject_f1.values())))
                better, stop = selection.update(score, val['loss'], epoch)
                if better:
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epoch_row = {'attempt_id': attempt, 'epoch': epoch, 'train_online_loss': numerator / denominator, 'train_eval_loss': train_metrics['loss'],
                             'early_stopping_counter': selection.bad_epochs,
                             'train_accuracy': train_metrics['accuracy'], 'val_accuracy': val['accuracy'],
                             'train_macro_f1': train_metrics['macro_f1'], 'train_balanced_accuracy': train_metrics['balanced_accuracy'],
                             'val_loss': val['loss'], 'val_macro_f1': val['macro_f1'], 'val_balanced_accuracy': val['balanced_accuracy'],
                             'learning_rate': optimizer.param_groups[0]['lr'], 'epoch_duration_seconds': time.perf_counter() - epoch_time,
                             'best_epoch': selection.best_epoch, 'best_val_macro_f1': selection.best_score}
                val_row = {'attempt_id': attempt, 'epoch': epoch, 'val_loss': val['loss'], 'val_macro_f1': val['macro_f1'], 'val_balanced_accuracy': val['balanced_accuracy'],
                           'val_accuracy': val['accuracy'],
                           'val_precision_per_class': val['precision_per_class'], 'val_recall_per_class': val['recall_per_class'], 'val_f1_per_class': val['f1_per_class'], 'is_best_checkpoint': better}
                if subject_selection:
                    pooled_at_best = val['macro_f1'] if better else history[selection.best_epoch - 1]['val_macro_f1']
                    epoch_row.update(val_subject_macro_f1=score, best_val_subject_macro_f1=selection.best_score,
                                     best_val_macro_f1=pooled_at_best)
                    val_row.update(val_subject_macro_f1=score, val_macro_f1_by_subject=subject_f1)
                if native or scaler.window_centering:
                    epoch_row.update(train_stress_recall=train_metrics['recall_per_class'][1],
                                     val_stress_recall=val['recall_per_class'][1])
                history.append({**epoch_row, 'epoch_log': epoch_row, 'validation_log': val_row})
                state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': None, 'epoch': epoch,
                         'best_epoch': selection.best_epoch, 'best_validation_score': selection.best_score, 'early_stopping': copy.deepcopy(selection.__dict__),
                         'rng': rng_state(), 'effective_config': config, 'manifest_checksum': manifest_checksum, 'cache_keys': cache_keys,
                         'run_id': metadata['run_id'], 'attempt_id': attempt, 'global_step': step, 'history': history, 'best_model': best_state,
                         'training_duration_seconds': elapsed_before + time.perf_counter() - started, 'checkpoint_kind': 'last'}
                if better:
                    save_checkpoint(best_path, {**state, 'model': best_state, 'checkpoint_kind': 'best'})
                save_checkpoint(last_path, state)
                logger.log_epoch(epoch_row, val_row, {'is_best': better, 'bad_epochs': selection.bad_epochs,
                    'elapsed': elapsed_before + time.perf_counter() - started})
                if better:
                    logger.log_checkpoint(best_path, selection.best_epoch, selection.best_score)
                logger.event('validation_completed', epoch=epoch, val_macro_f1=val['macro_f1'], val_loss=val['loss'])
                logger.event('checkpoint_saved', epoch=epoch, best=better)
                logger.event('epoch_end', epoch=epoch, **{k: epoch_row[k] for k in ('train_online_loss', 'val_macro_f1', 'best_epoch')})
                if stop:
                    logger.event('early_stopping', epoch=epoch, patience=selection.patience)
                    break
            if not history:
                raise ValueError('No completed training epochs.')
            # Test loader is first consumed only after model selection has finished.
            if not validation_only:
                model.load_state_dict(load_checkpoint(best_path)['model'])
                test, probabilities, indices = evaluate(model, loaders['test'], device, weights)
                if native or datasets['test'].timeline:
                    test['stress_recall'] = test['recall_per_class'][1]
                export_test(folder / 'metrics', datasets['test'], test, probabilities, indices, fold['fold_id'])
                metadata['test_metrics'] = test
            write_json(folder / 'metrics/best_validation.json', history[selection.best_epoch - 1]['validation_log'])
            training_plots(history, folder / 'plots')
            if not validation_only:
                confusion_plot(test['confusion_matrix'], folder / 'plots/confusion_matrix.png')
            for warning in caught:
                with (logger.folder / 'errors.log').open('a', encoding='utf-8') as stream:
                    stream.write(f'{now()} WARNING {warning.message}\n')
        metadata.update(status='completed', ended_at=now(), completed_epochs=len(history), best_epoch=selection.best_epoch,
                        best_val_macro_f1=selection.best_score,
                        training_duration_seconds=elapsed_before + time.perf_counter() - started,
                        checkpoints={'best': str(best_path), 'last': str(last_path)})
        if subject_selection:
            metadata.update(best_val_subject_macro_f1=selection.best_score,
                            best_val_macro_f1=history[selection.best_epoch - 1]['val_macro_f1'])
        if native:
            import psutil

            memory = psutil.Process().memory_info()
            metadata['process_memory'] = {'final_rss_bytes': memory.rss,
                                          'process_peak_working_set_bytes': getattr(memory, 'peak_wset', None),
                                          'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None}
        write_json(metadata_path, metadata)
        if not validation_only:
            logger.event('test_completed', macro_f1=test['macro_f1'], balanced_accuracy=test['balanced_accuracy'])
        logger.event('fold_end', status='completed')
        if not validation_only:
            logger.log_test(test, metadata, sorted((folder / 'plots').glob('*.png')))
        logger.finish_run('completed')
        files = [p for p in folder.rglob('*') if p.is_file() and p.name != 'completion.json' and '.tmp' not in p.name]
        write_json(folder / 'completion.json', {'files': {p.relative_to(folder).as_posix(): file_hash(p) for p in files}})
        return metadata
    except BaseException as exc:
        metadata.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=repr(exc), ended_at=now())
        write_json(metadata_path, metadata)
        logger.error(exc)
        raise
    finally:
        logger.finish_run(metadata.get('status', 'failed'))
        if native:
            for dataset in datasets.values():
                dataset.close()
