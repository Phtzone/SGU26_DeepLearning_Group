"""Run an audited native-rate experiment end to end."""
import argparse

import torch

from scripts.preflight_native_rate import require_preflight, run_preflight
from scripts.run_grouped_cv import run
from src.data.splits import load_manifest
from src.utils.config import ROOT, load_config
from src.utils.tracking import identifier


EXPERIMENT = 'native_rate_cnn1d_window_zscore_grouped5fold_v1'
CONFIG = f'experiments/{EXPERIMENT}/config.yaml'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', default=CONFIG)
    parser.add_argument('--group-id')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.resume and not args.group_id:
        parser.error('--resume requires --group-id')
    group = args.group_id or identifier()
    config = load_config(args.experiment)
    if config['data'].get('source') != 'native_rate':
        parser.error('This entry point only accepts a native-rate configuration.')
    if config['runtime']['device'] == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is required by this configuration but unavailable.')
    split = load_manifest(ROOT / config['split']['manifest'])
    print('NATIVE_GROUP=' + group, flush=True)
    if args.resume:
        require_preflight(config, split, group)
    else:
        run_preflight(config, split, group)
    print('NATIVE_PREFLIGHT=passed', flush=True)
    run(config, group_id=group, resume=args.resume, experiment_path=args.experiment)

    if config['experiment']['model'] == 'cnn_gru':
        from scripts.report_native_cnn_gru import finalize
    else:
        from scripts.report_native_rate import finalize
    finalize(group)


if __name__ == '__main__':
    main()
