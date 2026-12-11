"""Run the six RQ2 sensor ablations with full verification."""
import argparse
import os
import platform
import time
import torch

from scripts.report_rq2_ablation import generate_report, replay_group_probabilities
from scripts.run_grouped_cv import run as run_cv
from scripts.verify_common_rate import verify as verify_common_rate
from src.utils.config import ROOT, load_config
from src.utils.tracking import identifier, now, read_json, write_json

VARIANTS = [
    ('full', 'experiments/ablation/rq2_full.yaml'),
    ('no_eda', 'experiments/ablation/rq2_no_eda.yaml'),
    ('no_cardio', 'experiments/ablation/rq2_no_cardio.yaml'),
    ('no_acc', 'experiments/ablation/rq2_no_acc.yaml'),
    ('wrist_only', 'experiments/ablation/rq2_wrist_only.yaml'),
    ('chest_only', 'experiments/ablation/rq2_chest_only.yaml'),
]


def runtime_info(config):
    requested = config['runtime'].get('device', 'auto')
    if requested == 'cuda' or (requested == 'auto' and torch.cuda.is_available()):
        device = 'cuda'
        device_name = torch.cuda.get_device_name(0)
    else:
        device = 'cpu'
        device_name = platform.processor() or platform.machine()
    return {
        'device': device,
        'device_name': device_name,
        'torch_version': torch.__version__,
        'cuda_version': torch.version.cuda,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='20261207_e3_cnn_gru_3seeds')
    parser.add_argument('--seeds', type=int, nargs='+', help='Optional override list of seeds.')
    parser.add_argument('--variants', nargs='+', choices=[k for k, _ in VARIANTS],
                        help='Subset of variants to run (default: all 6).')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'],
                        help='Override the configured device for every selected variant.')
    args = parser.parse_args()

    selected_variants = [v for v in VARIANTS if not args.variants or v[0] in args.variants]

    if torch.cuda.is_available():
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

    out_dir = ROOT / 'results/comparison_rq2_sensor_ablation' / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / 'run_manifest.json'
    state = read_json(manifest_path) if manifest_path.is_file() else {
        'tag': args.tag,
        'started_at': now(),
        'variants': {},
    }

    t_all = time.perf_counter()
    for key, yaml_path in selected_variants:
        existing = state['variants'].get(key)
        if existing and existing.get('status') == 'verified':
            print(f'[SKIP VERIFIED] {key} -> {existing["group_id"]}', flush=True)
            continue
        config = load_config(yaml_path)
        if args.seeds:
            config['training']['seeds'] = list(args.seeds)
        if args.device:
            config['runtime']['device'] = args.device
        environment = runtime_info(config)
        resume = bool(existing and existing.get('group_id'))
        gid = existing['group_id'] if resume else identifier()
        state['variants'][key] = {
            'config': yaml_path,
            'group_id': gid,
            'seeds': config['training']['seeds'],
            'requested_device': config['runtime'].get('device', 'auto'),
            'environment': environment,
            'zero_channels': config['preprocessing'].get('zero_channels', []),
            'status': 'running',
            'started_at': existing.get('started_at', now()) if existing else now(),
        }
        write_json(manifest_path, state)
        print(f'\n========== RQ2 [{key}] group={gid} seeds={config["training"]["seeds"]} ==========', flush=True)
        t0 = time.perf_counter()
        run_cv(config, group_id=gid, resume=resume, experiment_path=yaml_path)
        print(f'[VERIFY] {key} ({gid}) ...', flush=True)
        v_report = verify_common_rate(gid)
        r_report = replay_group_probabilities(gid)
        elapsed = time.perf_counter() - t0
        state['variants'][key].update({
            'status': 'verified',
            'verification_status': v_report['status'],
            'replay': r_report,
            'elapsed_seconds': elapsed,
            'completed_at': now(),
        })
        write_json(manifest_path, state)
        print(f'[DONE] {key} verified in {elapsed:.1f}s (max_replay_diff={r_report["max_test_probability_difference"]:.2e})', flush=True)

    state['total_elapsed_seconds'] = time.perf_counter() - t_all
    state['completed_at'] = now()
    write_json(manifest_path, state)
    generate_report(manifest_path, skip_verify=True)
    print(f'\nALL RQ2 VARIANTS COMPLETED IN {state["total_elapsed_seconds"]/60:.1f} min!', flush=True)


if __name__ == '__main__':
    main()
