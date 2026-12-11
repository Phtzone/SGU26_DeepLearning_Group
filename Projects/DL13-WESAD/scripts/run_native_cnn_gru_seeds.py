"""Run native CNN-GRU seeds 43 and 44, recording and archiving each result."""
import argparse
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import subprocess
import sys

import torch

from scripts.research_journal import write_journal
from scripts.summarize_native_cnn_gru_seeds import GRU, summarize
from src.utils.config import ROOT
from src.utils.tracking import identifier, read_json


def record(experiment, operator, event, action, outcome, evidence):
    stamp = datetime.now(timezone(timedelta(hours=7))).isoformat()
    write_journal(experiment, {
        'activity_log.csv': [['', stamp, operator, event, action, outcome, evidence, '']],
    })


def snapshot(history, note):
    # Buffer Robocopy output while the snapshot may be copying the launcher log.
    completed = subprocess.run([
        'powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
        str(ROOT / 'scripts/Save-ProjectSnapshot.ps1'), '-HistoryRoot', str(history), '-Note', note,
    ], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    sys.stdout.buffer.write(completed.stdout)
    sys.stdout.flush()
    completed.check_returncode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history-root', required=True, type=Path)
    parser.add_argument('--operator', default='')
    parser.add_argument('--seed43', help='Existing group ID to reuse or resume')
    parser.add_argument('--seed44', help='Existing group ID to reuse or resume')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('CUDA is required for this experiment.')
    history = args.history_root.resolve()
    experiment = ROOT / 'experiments' / GRU
    results = ROOT / 'results' / GRU
    groups = {}
    for seed, previous in ((43, args.seed43), (44, args.seed44)):
        group = previous or identifier()
        if Path(group).name != group or group in ('.', '..'):
            parser.error('Expected a GROUP_ID, not a path.')
        groups[seed] = group
        run = ROOT / 'runs' / GRU / group
        result = results / group
        preflight = results / 'preflight' / group
        config = experiment / f'config_seed{seed}.yaml'
        if previous and not (run.exists() or preflight.exists()):
            parser.error(f'Unknown group {group}')
        proof_path = result / 'verification.json'
        summary_path = result / 'summary.json'
        manifest_path = run / 'experiment_manifest.json'
        if manifest_path.exists() and read_json(manifest_path)['effective_config']['training']['seeds'] != [seed]:
            parser.error(f'Group {group} does not belong to seed {seed}')
        if previous and proof_path.exists() and (result / 'comparison/comparison_summary.json').exists():
            proof = read_json(proof_path)
            if proof['status'] == 'passed' and proof['verified_folds'] == 5:
                continue
        if previous and summary_path.exists() and read_json(summary_path)['status'] == 'completed':
            command = [sys.executable, '-m', 'scripts.report_native_cnn_gru', '--group-id', group]
        else:
            command = [sys.executable, '-m', 'scripts.run_native_rate',
                       '--experiment', str(config), '--group-id', group]
            if previous and manifest_path.exists():
                command.append('--resume')
        session = results / 'session_logs' / group
        session.mkdir(parents=True, exist_ok=True)
        log = session / f'{identifier()}.log'
        evidence = Path(os.path.relpath(log, experiment)).as_posix()
        event = f'Native CNN-GRU seed {seed} / {group}'
        action = subprocess.list2cmdline(command)
        record(experiment, args.operator, event, action, 'Started', evidence)
        with log.open('xb') as stream:
            status = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT).returncode
        folds = sum((run / f'seed_{seed}' / f'fold_{fold:02d}' / 'completion.json').is_file()
                    for fold in range(1, 6))
        if summary_path.exists():
            folds = read_json(summary_path)['completed_folds']
        outcome = 'Verified 5/5 folds' if status == 0 else f'Exit {status}, {folds}/5 folds exported'
        stamp = datetime.now(timezone(timedelta(hours=7))).isoformat()
        rows = {'experiments.csv': [['', event, stamp, args.operator, action, outcome,
                                     config.name, evidence, 'complete' if status == 0 else 'failed']],
                'activity_log.csv': [['', stamp, args.operator, event, action, outcome, evidence, '']]}
        if status:
            rows['debug.csv'] = [['', stamp, event, outcome, '', '', '', evidence]]
        write_journal(experiment, rows)
        snapshot(history, f'{event} - {outcome}')
        if status:
            raise SystemExit(status)
    out = summarize(groups)
    report = Path(os.path.relpath(out / 'report.md', experiment)).as_posix()
    record(experiment, args.operator, 'Native CNN-GRU seeds 42-44', 'Paired summary with CNN-1D',
           '15/15 verified CNN-GRU folds', report)
    write_journal(experiment, {'figures.csv': [['', 'Native CNN-GRU seeds 42-44', 'Metrics by seed',
                                               str(Path(report).with_name('seed_metrics.png').as_posix())]]})
    snapshot(history, 'Native CNN-GRU seeds 42-44 - paired summary')


if __name__ == '__main__':
    main()
