"""Standalone inference engine for trained DL13-WESAD PyTorch checkpoints."""
from pathlib import Path
import numpy as np
import torch

from src.data.multirate import BRANCHES
from src.data.normalization import window_centering_channels
from src.data.window_preprocessing import window_zscore
from src.evaluation.evaluator import inputs_to_device
from src.evaluation.metrics import LABEL_NAMES
from src.models import build_model
from src.training.checkpoint import load_checkpoint
from src.utils.tracking import read_json


def resolve_device(device='auto'):
    if device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device)


def resolve_scaler_path(checkpoint_path, scaler_path=None):
    if scaler_path is not None:
        return Path(scaler_path)
    checkpoint_path = Path(checkpoint_path)
    candidate = checkpoint_path.parent.parent / 'normalization.json'
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f'Could not find normalization.json next to {checkpoint_path}. '
        'Pass --scaler explicitly.'
    )


def _uses_window_zscore(config, scaler_data):
    preprocessing = config.get('preprocessing', {})
    if preprocessing.get('window_zscore', False) or preprocessing.get('mode') == 'window_zscore':
        return True
    if scaler_data.get('mode') == 'window_zscore' or 'window_zscore' in scaler_data:
        return True
    return False


def _center_channels(config, scaler_data, channels):
    options = config.get('preprocessing', {}).get('window_centering')
    if options is None:
        options = scaler_data.get('window_centering')
    if not options:
        return ()
    return window_centering_channels(options, channels)


def _apply_standard_preprocessing(windows, channels, scaler_data, use_window_zscore, centered_channels, zero_channels=()):
    arr = np.asarray(windows, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]
    if arr.ndim != 3:
        raise ValueError(f'Expected 2D (C, T) or 3D (N, C, T) array, got shape {arr.shape}.')
    if not np.isfinite(arr).all():
        raise ValueError('Input windows contain NaN or Inf values.')

    mean = np.asarray(scaler_data['mean'], dtype=np.float32)
    std = np.asarray(scaler_data['std'], dtype=np.float32)
    if arr.shape[1] != len(mean):
        raise ValueError(
            f'Channel count mismatch: input has {arr.shape[1]} channels, '
            f'scaler expects {len(mean)}.'
        )

    prepared = np.array(arr, copy=True, order='C')
    if use_window_zscore:
        if not channels or len(channels) != arr.shape[1]:
            raise ValueError('Named channel list is required for window_zscore preprocessing.')
        for i in range(len(prepared)):
            prepared[i] = window_zscore(prepared[i], channels)
    if centered_channels:
        center_indices = [channels.index(ch) for ch in centered_channels]
        selected = prepared[:, center_indices, :].astype(np.float64)
        prepared[:, center_indices, :] = (
            selected - np.median(selected, axis=-1, keepdims=True)
        ).astype(np.float32)

    normalized = ((prepared - mean[None, :, None]) / std[None, :, None]).astype(np.float32)
    if zero_channels:
        zero_indices = [channels.index(ch) for ch in zero_channels]
        normalized[:, zero_indices, :] = 0.0
    return normalized


def _apply_native_preprocessing(branch_inputs, scaler_data, use_window_zscore):
    if set(branch_inputs.keys()) != set(BRANCHES.keys()):
        raise ValueError(
            f'Expected native branches {sorted(BRANCHES.keys())}, '
            f'got {sorted(branch_inputs.keys())}.'
        )
    batch_size = None
    normalized = {}
    for name, spec in BRANCHES.items():
        arr = np.asarray(branch_inputs[name], dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, ...]
        if arr.ndim != 3 or arr.shape[1] != len(spec['channels']):
            raise ValueError(
                f'Branch {name}: expected shape (N, {len(spec["channels"])}, T), got {arr.shape}.'
            )
        if not np.isfinite(arr).all():
            raise ValueError(f'Branch {name}: input contains NaN or Inf values.')
        if batch_size is None:
            batch_size = arr.shape[0]
        elif arr.shape[0] != batch_size:
            raise ValueError('All native branches must have the same number of windows.')

        prepared = np.array(arr, copy=True, order='C')
        if use_window_zscore:
            for i in range(batch_size):
                prepared[i] = window_zscore(prepared[i], spec['channels'])
        stats = scaler_data['branches'][name]
        mean = np.asarray(stats['mean'], dtype=np.float32)
        std = np.asarray(stats['std'], dtype=np.float32)
        normalized[name] = ((prepared - mean[None, :, None]) / std[None, :, None]).astype(np.float32)
    return normalized, batch_size


class StressPredictor:
    """Self-contained predictor loaded from a trained checkpoint and its fold scaler."""

    def __init__(self, model, config, scaler_data, device):
        self.model = model.to(device)
        self.model.eval()
        self.config = config
        self.scaler_data = scaler_data
        self.device = device
        self.is_native = config.get('data', {}).get('source') == 'native_rate'
        self.channels = list(config.get('data', {}).get('channels', []))
        self.use_window_zscore = _uses_window_zscore(config, scaler_data)
        self.centered_channels = (
            () if self.is_native else _center_channels(config, scaler_data, self.channels)
        )
        self.zero_channels = (
            () if self.is_native else tuple(config.get('preprocessing', {}).get('zero_channels') or ())
        )

    @classmethod
    def from_checkpoint(cls, checkpoint_path, scaler_path=None, device='auto'):
        checkpoint_path = Path(checkpoint_path)
        state = load_checkpoint(checkpoint_path)
        if 'effective_config' not in state or 'model' not in state:
            raise ValueError(f'Checkpoint {checkpoint_path} is missing effective_config or model weights.')
        config = state['effective_config']
        scaler_file = resolve_scaler_path(checkpoint_path, scaler_path)
        scaler_data = read_json(scaler_file)

        if config.get('data', {}).get('source') == 'native_rate':
            input_channels = sum(len(spec['channels']) for spec in BRANCHES.values())
        else:
            input_channels = len(scaler_data['mean'])

        model = build_model(config, input_channels)
        model.load_state_dict(state['model'], strict=True)
        return cls(model, config, scaler_data, resolve_device(device))

    @torch.inference_mode()
    def predict(self, inputs, *, batch_size=32, already_normalized=False):
        if batch_size <= 0:
            raise ValueError('batch_size must be a positive integer.')
        self.model.eval()

        if self.is_native:
            if not isinstance(inputs, dict):
                raise ValueError('Native-rate predictor requires a dict of branch arrays.')
            if already_normalized:
                prepared = {
                    k: (np.asarray(v, dtype=np.float32)[None, ...] if np.asarray(v).ndim == 2
                        else np.asarray(v, dtype=np.float32))
                    for k, v in inputs.items()
                }
                total = next(iter(prepared.values())).shape[0]
            else:
                prepared, total = _apply_native_preprocessing(
                    inputs, self.scaler_data, self.use_window_zscore
                )
            prob_chunks = []
            for start in range(0, total, batch_size):
                stop = min(start + batch_size, total)
                batch = {name: torch.from_numpy(arr[start:stop]) for name, arr in prepared.items()}
                logits = self.model(inputs_to_device(batch, self.device))
                if not torch.isfinite(logits).all():
                    raise FloatingPointError('NaN/Inf inference logits.')
                prob_chunks.append(logits.softmax(dim=1).cpu().numpy())
            probabilities = np.concatenate(prob_chunks, axis=0)
        else:
            if already_normalized:
                prepared = np.asarray(inputs, dtype=np.float32)
                if prepared.ndim == 2:
                    prepared = prepared[None, ...]
            else:
                prepared = _apply_standard_preprocessing(
                    inputs, self.channels, self.scaler_data,
                    self.use_window_zscore, self.centered_channels,
                    self.zero_channels,
                )
            total = prepared.shape[0]
            prob_chunks = []
            for start in range(0, total, batch_size):
                stop = min(start + batch_size, total)
                batch = torch.from_numpy(prepared[start:stop]).to(self.device)
                logits = self.model(batch)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError('NaN/Inf inference logits.')
                prob_chunks.append(logits.softmax(dim=1).cpu().numpy())
            probabilities = np.concatenate(prob_chunks, axis=0)

        results = []
        for idx, probs in enumerate(probabilities):
            label = int(np.argmax(probs))
            results.append({
                'window_index': idx,
                'predicted_label': label,
                'predicted_class': LABEL_NAMES[label],
                'confidence': float(probs[label]),
                'probabilities': {name: float(probs[c]) for c, name in enumerate(LABEL_NAMES)},
            })
        return results


def extract_timeline_windows(
    timeline,
    *,
    window_size=1920,
    stride=960,
    quality_mask=None,
    max_windows=None,
):
    """Slice a continuous (T, C) timeline into (N, C, window_size) windows."""
    arr = np.asarray(timeline, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f'Expected 2D (T, C) timeline array, got shape {arr.shape}.')
    if quality_mask is not None:
        mask = np.asarray(quality_mask, dtype=np.bool_)
        if mask.shape != (arr.shape[0],):
            raise ValueError('quality_mask length must match timeline length.')
    else:
        mask = None

    windows, metadata = [], []
    for start in range(0, arr.shape[0] - window_size + 1, stride):
        end = start + window_size
        if mask is not None and not mask[start:end].all():
            continue
        windows.append(arr[start:end].T.copy())
        metadata.append({'start_index': start, 'end_index': end})
        if max_windows is not None and len(windows) >= max_windows:
            break
    if not windows:
        raise ValueError('No valid windows could be extracted from the timeline.')
    return np.stack(windows, axis=0), metadata
