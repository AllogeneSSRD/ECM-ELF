"""Run Stage1 task or queue contracts using the matching fake-computation fixture."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


CASES = {
    'queue': (
        'empty', 'read_error', 'mark', 'mark_failure', 'complete', 'factor', 'auto_stage2',
        'prepare', 'publication', 'stop_before', 'stop', 'finished_failure', 'advance_failure',
        'device', 'persistence',
    ),
    'task': (
        'concurrent_append', 'legacy_failure', 'complete', 'factor', 'prepare', 'throw',
        'publication', 'stop', 'stop_publication', 'bad_begin', 'execution', 'execution_stop',
        'persistence', 'persistence_stop', 'device', 'device_stop', 'typed_complete',
        'typed_no_point', 'typed_partial_point', 'typed_invalid', 'selection_snapshot',
        'cpu_policy_snapshot', 'cpu_policy_unavailable', 'save_failure',
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contract', choices=CASES, required=True)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    exe, out = args.exe.resolve(), args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    identity = hashlib.sha256(exe.read_bytes()).hexdigest()
    report = dict(complete=False, binary_sha256=identity, cases=[], gpu_runs=0)

    def save():
        (out / 'result.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')

    for mode in CASES[args.contract]:
        proc = subprocess.run([str(exe), mode, str(out / mode)], cwd=out, capture_output=True,
                              text=True, errors='replace', timeout=30)
        log = proc.stdout + proc.stderr
        (out / (mode + '.log')).write_text(log, encoding='utf-8')
        if proc.returncode or f'{args.contract}_contract: mode={mode}' not in log:
            raise AssertionError((args.contract, mode, log))
        report['cases'].append(mode)
        save()
    if hashlib.sha256(exe.read_bytes()).hexdigest() != identity:
        raise AssertionError(f'Fixture changed during the test: {exe}')
    report['complete'] = True
    save()
    print(json.dumps(report))


if __name__ == '__main__':
    main()
