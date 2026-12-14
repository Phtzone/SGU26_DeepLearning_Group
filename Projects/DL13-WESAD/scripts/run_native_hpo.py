"""Run a single HPO-01 stage and archive each invocation, including failures."""
import argparse
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback

from scripts.native_hpo import Experiment, EXPERIMENT, GIB, check_space, ROOT, size
from scripts.research_journal import write_journal
from src.utils.tracking import identifier, read_json, write_json


def archive_budget():
    """Upper bound for one project copy, excluding environments and local datasets."""
    total = 0
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if not d.startswith('.venv') and d not in
                   ('__pycache__', '.git', '.pytest_cache', 'node_modules', 'wandb')]
        if Path(folder) == ROOT / 'data':
            dirs[:] = [d for d in dirs if d not in ('raw','interim','processed')]
        total += sum((Path(folder)/f).stat().st_size for f in files)
    return total + GIB


def snapshot(history, note):
    result = subprocess.run(['powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass',
        '-File', str(ROOT / 'scripts/Save-ProjectSnapshot.ps1'), '-Note', note,
        '-HistoryRoot', str(history)], stdout=subprocess.PIPE, text=True, errors='replace', check=True)
    path = Path(result.stdout.split('Snapshot: ')[-1].strip())
    if not (path / 'snapshot.json').is_file():
        raise RuntimeError(result.stdout)
    print('Snapshot:', path, flush=True)
    return path


def archive(root, stage, status, error, history):
    stamp = datetime.now(timezone(timedelta(hours=7))).isoformat(timespec='seconds')
    command = subprocess.list2cmdline([sys.executable, '-m', 'scripts.run_native_hpo', *sys.argv[1:]])
    name = f'HPO-01 {root.name} {stage}'
    folders = list(root.glob('search/*/*/completion.json'))
    counts = {arm: len(list(root.glob(arm + '/*/*/replay.json'))) for arm in ('baseline','tuned')}
    folds = sorted({p.parent.parent.name for p in folders})
    summary = (f'pilot={len(list(root.glob("pilot/*/completion.json")))}; search fits={len(folders)}; '
               f'folds with fits={folds}; replayed={counts}')
    if (root / 'pilot.json').exists():
        summary += ' ' + str(read_json(root / 'pilot.json'))
    for name_result in ('search_summary.json', 'comparison.json'):
        if (root / name_result).exists():
            summary += ' ' + str(read_json(root / name_result))
    log = root / ('stage_' + identifier() + '.json')
    write_json(log, dict(stamp=stamp, command=command, status=status, summary=summary, error=error))
    evidence = ' | '.join(str(p) for p in (log, root/'preflight.json', root/'pilot', root/'trials.csv',
                          root/'search', root/'baseline', root/'tuned', root/'report.md') if p.exists())
    detail = command + ' | search.yaml; pilot fold 1, search 1-5 seed 42, evaluation 42-44'
    records = {'experiments.csv': [['', name, stamp, '', detail, summary, 'scripts/run_native_hpo.py',
                                    evidence, status]],
               'activity_log.csv': [['', stamp, '', name, detail, summary, evidence,
                                     'Inspect error' if error else 'Review stage outputs']]}
    if error:
        records['debug.csv'] = [['', stamp, name, error.splitlines()[-1], '', '', '', str(log)]]
    if stage == 'report':
        records['figures.csv'] = [['', name, p.stem, str(p)] for p in root.glob('*.png')]
    write_journal(EXPERIMENT, records)
    path = snapshot(history, name + ' ' + status)
    # The standard snapshot covers the repository only. Preserve its external HPO evidence too.
    shutil.copytree(root, path / 'HPO' / root.name, ignore=shutil.ignore_patterns('stage.lock','*.tmp'))
    write_json(log.with_suffix('.snapshot.json'), {'path': str(path)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=['preflight','pilot','search','evaluate','report'])
    parser.add_argument('--group-id')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--fold', type=int, choices=[1])
    parser.add_argument('--trials', type=int, choices=[12])
    parser.add_argument('--output', type=Path, default=Path.home() / 'WESAD-HPO')
    args = parser.parse_args()
    if (args.resume or args.stage in ('evaluate','report')) and not args.group_id:
        parser.error('Provide --group-id for resume, evaluation and reporting')
    if args.group_id and not re.fullmatch('[A-Za-z0-9_-]{1,64}', args.group_id):
        parser.error('Invalid group ID')
    if args.fold and args.stage != 'pilot' or args.trials and args.stage != 'search':
        parser.error('Use --fold for pilot and --trials for search only')
    output = args.output.resolve()
    if output.is_relative_to(ROOT.parent.parent):
        parser.error('Choose an output outside the repository')
    root = output / 'groups' / (args.group_id or identifier())
    history = output / 'history'
    if (args.resume or args.stage in ('evaluate','report')) and not root.exists():
        parser.error('Group does not exist')
    if ((root / args.stage).exists() or
            args.stage == 'evaluate' and (root / 'baseline').exists()) and not args.resume:
        parser.error('Stage exists. Specify --resume')
    if args.stage == 'search' and (root / 'search_summary.json').exists() and not args.resume:
        parser.error('Search is already locked')
    root.mkdir(parents=True, exist_ok=True)
    print('HPO_GROUP=', root, flush=True)
    reserve = archive_budget()
    check_space(root, reserve + size(root) + 2*GIB)
    # Windows releases the byte-range lock automatically on process exit.
    import msvcrt
    with (root / 'stage.lock').open('a+b') as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        error = ''
        try:
            run = Experiment(root)
            if args.stage == 'pilot':
                run.pilot()
            elif args.stage == 'search':
                if (root / 'search_summary.json').exists():
                    run.locked()
                    return  # Only retry the archive, never reopen a locked search.
                if not (root / 'pilot.json').exists():
                    run.pilot()
                budget = read_json(root / 'pilot.json')['projected_bytes']
                check_space(root, 3*reserve + 4*(budget + size(root)) + 2*GIB)
                run.search()
            elif args.stage == 'evaluate':
                run.evaluate()
            elif args.stage == 'report':
                from scripts.report_native_hpo import report
                report(run)
        except BaseException:
            error = traceback.format_exc()
            print(error, file=sys.stderr)
            raise
        finally:
            archive(root, args.stage, 'failed' if error else 'completed', error, history)


if __name__ == '__main__':
    main()
