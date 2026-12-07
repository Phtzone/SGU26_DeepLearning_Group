"""Standalone CLI for running stress-state inference with a trained checkpoint.

Examples:
    # Predict on a single (C, T) or batch (N, C, T) .npy window file:
    python -m scripts.predict ^
        --checkpoint runs/common_rate64_cnn_gru_window_zscore_grouped5fold_v1/20261130T175245Z_f7d2d48c/seed_42/fold_01/checkpoints/best.pt ^
        --input sample_window.npy

    # Predict on a continuous 64 Hz subject timeline (T, 14) from common_rate_64hz:
    python -m scripts.predict ^
        --checkpoint runs/common_rate64_cnn_gru_window_zscore_grouped5fold_v1/20261130T175245Z_f7d2d48c/seed_42/fold_01/checkpoints/best.pt ^
        --input data/processed/common_rate_64hz/S10_X.npy ^
        --quality-mask data/processed/common_rate_64hz/S10_quality_mask.npy ^
        --timeline --max-windows 10 --output predictions.json
"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

from src.evaluation.inference import StressPredictor, extract_timeline_windows
from src.evaluation.metrics import LABEL_NAMES


def load_inputs(args, predictor):
    input_path = Path(args.input)
    if predictor.is_native:
        if input_path.suffix.lower() != '.npz':
            raise ValueError('Native-rate checkpoints require a .npz input with chest/wrist_acc/wrist_bvp/wrist_slow arrays.')
        with np.load(input_path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}, None

    array = np.load(input_path, allow_pickle=False)
    if args.timeline:
        rate = int(predictor.config.get('data', {}).get('sampling_rate', 64))
        window_size = int(predictor.config.get('data', {}).get('window_seconds', 30)) * rate
        stride = int(predictor.config.get('data', {}).get('stride_seconds', 15)) * rate
        mask = np.load(args.quality_mask, allow_pickle=False) if args.quality_mask else None
        windows, meta = extract_timeline_windows(
            array,
            window_size=window_size,
            stride=stride,
            quality_mask=mask,
            max_windows=args.max_windows,
        )
        if args.window_index is not None:
            windows = windows[args.window_index : args.window_index + 1]
            meta = [meta[args.window_index]]
        return windows, meta

    if args.channels_last:
        if array.ndim == 2:
            array = array.T
        elif array.ndim == 3:
            array = np.transpose(array, (0, 2, 1))
        else:
            raise ValueError(f'Cannot transpose array with ndim={array.ndim}.')

    if args.window_index is not None:
        if array.ndim != 3:
            raise ValueError('--window-index requires a 3D (N, C, T) input array.')
        array = array[args.window_index : args.window_index + 1]
    elif args.max_windows is not None and array.ndim == 3:
        array = array[: args.max_windows]

    return array, None


def save_predictions(output_path, predictions, metadata):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == '.csv':
        fieldnames = [
            'window_index', 'predicted_label', 'predicted_class', 'confidence',
            *(f'p_{name}' for name in LABEL_NAMES),
        ]
        if any('start_index' in row for row in predictions):
            fieldnames.extend(['start_index', 'end_index'])
        with output_path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for row in predictions:
                flat = {
                    'window_index': row['window_index'],
                    'predicted_label': row['predicted_label'],
                    'predicted_class': row['predicted_class'],
                    'confidence': row['confidence'],
                    **{f'p_{name}': row['probabilities'][name] for name in LABEL_NAMES},
                }
                if 'start_index' in row:
                    flat['start_index'] = row['start_index']
                    flat['end_index'] = row['end_index']
                writer.writerow(flat)
    else:
        payload = {'metadata': metadata, 'predictions': predictions}
        output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run PyTorch stress-recognition inference from a trained checkpoint.')
    parser.add_argument('--checkpoint', required=True, help='Path to trained best.pt checkpoint.')
    parser.add_argument('--input', required=True, help='Path to .npy window/timeline or .npz native-rate input.')
    parser.add_argument('--scaler', default=None, help='Optional path to normalization.json (auto-detected if omitted).')
    parser.add_argument('--quality-mask', default=None, help='Optional boolean .npy quality mask for --timeline mode.')
    parser.add_argument('--timeline', action='store_true', help='Treat .npy input as a continuous (T, C) subject timeline.')
    parser.add_argument('--channels-last', action='store_true', help='Transpose (T, C) or (N, T, C) input to channels-first.')
    parser.add_argument('--already-normalized', action='store_true', help='Skip window preprocessing and scaler normalization.')
    parser.add_argument('--window-index', type=int, default=None, help='Predict only a single window index from a batch/timeline.')
    parser.add_argument('--max-windows', type=int, default=None, help='Limit the number of windows predicted.')
    parser.add_argument('--batch-size', type=int, default=32, help='Inference batch size (default: 32).')
    parser.add_argument('--device', default='auto', help='Device: auto, cpu, or cuda.')
    parser.add_argument('--output', default=None, help='Optional output file path (.json or .csv).')
    args = parser.parse_args(argv)

    predictor = StressPredictor.from_checkpoint(args.checkpoint, args.scaler, device=args.device)
    inputs, window_meta = load_inputs(args, predictor)
    predictions = predictor.predict(
        inputs,
        batch_size=args.batch_size,
        already_normalized=args.already_normalized,
    )
    if window_meta is not None:
        for row, meta in zip(predictions, window_meta):
            row.update(meta)

    run_meta = {
        'checkpoint': str(Path(args.checkpoint)),
        'experiment_id': predictor.config.get('experiment', {}).get('id'),
        'model': predictor.config.get('experiment', {}).get('model'),
        'native_rate': predictor.is_native,
        'window_zscore': predictor.use_window_zscore,
        'window_centering': list(predictor.centered_channels),
        'num_windows': len(predictions),
    }

    print(f"Model: {run_meta['model']} | Experiment: {run_meta['experiment_id']} | Windows: {len(predictions)}")
    for row in predictions[:20]:
        probs = ', '.join(f"{k}={v:.4f}" for k, v in row['probabilities'].items())
        span = f" [{row['start_index']}:{row['end_index']}]" if 'start_index' in row else ''
        print(f"  #{row['window_index']:03d}{span}: {row['predicted_class']:<9s} (conf={row['confidence']:.4f}) | {probs}")
    if len(predictions) > 20:
        print(f"  ... ({len(predictions) - 20} more windows; pass --output to save all)")

    if args.output:
        save_predictions(args.output, predictions, run_meta)
        print(f'Saved predictions to {args.output}')
    return predictions


if __name__ == '__main__':
    main()
