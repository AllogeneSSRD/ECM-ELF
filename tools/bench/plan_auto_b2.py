"""Run native CUDA Auto B2 planning for one saved point and archive its JSON."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage2', type=Path, required=True, help='Path to the combined ecm executable')
    parser.add_argument('--save', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--tune-file', type=Path, required=True)
    parser.add_argument('--stage1-tune-file', type=Path)
    parser.add_argument('--device', type=int, required=True)
    parser.add_argument('--d', type=int)
    parser.add_argument('--min-b2', type=int)
    parser.add_argument('--max-b2', type=int)
    parser.add_argument('--min-ratio', type=float)
    parser.add_argument('--max-ratio', type=float)
    parser.add_argument('--ratio-adjust', type=float)
    parser.add_argument('--arena-mb', type=int)
    parser.add_argument('--owner-budget-mb', type=int)
    parser.add_argument('--short-calibration-seconds', type=int, help='Allow short calibration and tune writes')
    args = parser.parse_args()

    if args.output.suffix.lower() != '.json':
        parser.error('The plan output must be a .json file.')
    inputs = (args.stage2, args.save, args.config, args.tune_file, args.stage1_tune_file)
    if args.output.resolve() in {path.resolve() for path in inputs if path is not None}:
        parser.error('The plan output must differ from the executable and input files.')

    command = [str(args.stage2.resolve(strict=True)), 'stage2', '--target', 'gpu', '--gpu-backend', 'cuda',
               '--save', str(args.save.resolve(strict=True)), '--device', str(args.device), '--curves', '1',
               '--auto-b2', '--plan-only', '--tune-profile', str(args.tune_file.resolve()), '--short-calibration',
               '1' if args.short_calibration_seconds is not None else '0']
    if args.config:
        command.extend(['--config', str(args.config.resolve(strict=True))])
    if args.stage1_tune_file:
        command.extend(['--stage1-tune-file', str(args.stage1_tune_file.resolve())])
    options = (
        ('--d', args.d), ('--auto-min-b2', args.min_b2), ('--auto-max-b2', args.max_b2),
        ('--ecm-stage2-time-ratio-min', args.min_ratio), ('--ecm-stage2-time-ratio-max', args.max_ratio),
        ('--ecm-stage2-adjust-ratio', args.ratio_adjust), ('--arena-mb', args.arena_mb),
        ('--owner-budget-mb', args.owner_budget_mb), ('--short-calibration-seconds', args.short_calibration_seconds),
    )
    for flag, value in options:
        if value is not None:
            command.extend([flag, str(value)])

    run = subprocess.run(command, capture_output=True, text=True, errors='replace')
    if run.returncode:
        raise SystemExit(run.stderr.strip() or run.stdout.strip())
    records = [json.loads(line) for line in run.stdout.splitlines() if line.startswith('{')]
    chosen = next((row for row in records if row.get('type') == 'auto_b2'), None)
    if chosen is None:
        raise SystemExit('The native backend did not return an Auto B2 plan.')
    result = {
        'executed_curves': 0,
        'binary_sha256': hashlib.sha256(args.stage2.read_bytes()).hexdigest(),
        'stage2_tune_file': str(args.tune_file.resolve()),
        'chosen': chosen,
    }
    if args.stage1_tune_file:
        result['stage1_tune_file'] = str(args.stage1_tune_file.resolve())
    report = json.dumps(result, indent=2) + '\n'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding='utf-8')
    print(report, end='')


if __name__ == '__main__':
    main()
