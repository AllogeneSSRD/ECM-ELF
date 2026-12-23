"""Replay a completed point study with independent seed or reduce policy checks."""

import argparse
from pathlib import Path
import shutil
import sys
import tomllib

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/bench'))
from bench_stage2_point_matrix import command, environment
from bench_stage2_point_routes import sha
from bench_stage2_runtime_matrix import completed_records
from bench_stage2_version import load, write
from gpu_telemetry import TelemetryRecorder
from result_format import normalize_result
from stage2_tune_tables import summaries
from stage2_probe import copy_worker, fresh_dir, run_monitored


def execute(out, source, case, name, cell, profile, chain, curves, minimum, learn, options):
    folder = out / name
    folder.mkdir()
    cmd = command(out, folder, case, cell, profile, chain, False)
    points = folder / 'points.save'
    points.write_text(points.read_text() * curves)
    for flag, value in (('--curves', curves), ('--tune-min-repeats', minimum), ('--tune-runtime', int(learn))):
        cmd[cmd.index(flag) + 1] = str(value)
    cmd += options
    write(folder / 'command.json', cmd)
    recorder = TelemetryRecorder(1, folder / 'telemetry.jsonl', interval=0.2)
    try:
        proc = run_monitored(
            cmd, folder, env=environment(), timeout=600, monitor=recorder.monitor, allowed=source['allowed_processes']
        )
    finally:
        recorder.close()
    if proc.returncode:
        raise ValueError(f'{name}: exit {proc.returncode}, see {folder}')
    records = completed_records(folder / 'result.jsonl')
    if len(records) != curves:
        raise ValueError(f'{name}: incomplete curves')
    return folder, records


def best_measured(profile):
    document = tomllib.loads(profile.read_text(encoding='utf-8-sig'))
    rows = (r for r in summaries(document) if r['source'] == 'measured')
    return min(rows, key=lambda r: r['mean_seconds'] + r.get('point_check_seconds', 0))


def check_seed(a, out, source, case, report):
    def run(name, profile, curves, minimum, backend, learn, carrier=0, all_auto=False, chain='32'):
        cell = dict(B2=300750450, D=30030, P=2880, carrier=carrier, layout=1)
        points = 'auto' if all_auto else 'coop32'
        options = ['--reduce-backend', a.reduce_backend, '--baby-backend', points,
                   '--giant-backend', points, '--seed-backend', backend]
        report['active_case'] = name
        folder, records = execute(out, source, case, name, cell, profile, chain, curves, minimum, learn, options)
        if any(r['status'] != 'NF' or r['source-build'] != report['exe_sha256'] for r in records):
            raise ValueError('Incomplete NF curves')
        for r in records:
            value = normalize_result(r)
            if (
                value['N_hex'] != case['N_hex']
                or value['B1'] != case['b1']
                or value['B2'] != cell['B2']
                or value['sigma'] != case['sigma']
                or value['carrier_exponent'] != carrier
                or r['d'] != cell['D']
            ):
                raise ValueError('Input or geometry changed')
        seeds = [r['stage2-engine']['seed_coop'] for r in records]
        report['calls'].append(dict(name=name, seeds=seeds, folder=str(folder)))
        write(out / 'summary.json', report)
        print('seed_auto:', name, seeds, flush=True)
        return records

    profile = out / 'paired.toml'
    records = run('minimum2', profile, 8, 2, 'auto', True)
    seeds = [r['stage2-engine']['seed_coop'] for r in records]
    if seeds[:4] != [0, 0, 32, 32]:
        raise ValueError('Minimum repeats not respected: ' + str(seeds))
    best = best_measured(profile)
    if seeds[4:] != [best['seed_coop']] * 4:
        raise ValueError('Fastest qualified seed not retained')
    before = sha(profile)
    read = run('readonly', profile, 1, 2, 'auto', False)
    if sha(profile) != before or read[0]['stage2-engine']['seed_coop'] != best['seed_coop']:
        raise ValueError('Read-only reuse failed')
    lone = out / 'unpaired.toml'
    run('forced', lone, 1, 1, 'coop32', True)
    before = sha(lone)
    read = run('unpaired_readonly', lone, 1, 1, 'auto', False)
    if sha(lone) != before or read[0]['stage2-engine']['seed_coop'] != 0:
        raise ValueError('Forced alone qualified auto')
    run('minimum1_carrier', out / 'carrier.toml', 4, 1, 'auto', True, case['exponent'])
    all_profile = out / 'all_auto.toml'
    all_auto = run('all_auto', all_profile, 12, 1, 'auto', True, all_auto=True, chain='auto')
    if not any(r['stage2-engine']['seed_coop'] == 32 for r in all_auto):
        raise ValueError('Other automatic backends prevented bounded seed trial')
    best = best_measured(all_profile)
    before = sha(all_profile)
    frozen = run('all_readonly', all_profile, 1, 1, 'auto', False, all_auto=True, chain='auto')[0]['stage2-engine']
    if sha(all_profile) != before or (
        frozen['baby_coop'],
        frozen['giant_coop'],
        frozen['seed_coop'],
        frozen['giant_chain_block'],
    ) != tuple(best[k] for k in ('baby_coop', 'giant_coop', 'seed_coop', 'giant_chain_block')):
        raise ValueError('Read-only lost the qualified chain/backend winner')


def identity(r):
    return tuple(int(r[k]) for k in ('reduce_coop', 'reduce_threads', 'reduce_kernel'))


def check_reduce(out, source, case, report):
    binary = report['exe_sha256']

    def run(name, profile, curves, minimum=2, backend='auto', learn=True, d=30030, kernel=0):
        cell = dict(B2=300750450, D=d, P=2880 if d != 6006 else 720, carrier=0, layout=1)
        options = ['--baby-backend', 'coop32', '--giant-backend', 'coop32', '--seed-backend', 'coop32',
                   '--reduce-backend', backend, '--reduce-kernel', str(kernel)]
        report['active_case'] = name
        folder, records = execute(out, source, case, name, cell, profile, '32', curves, minimum, learn, options)
        for row in records:
            n = normalize_result(row)
            if (
                row['status'] != 'NF'
                or row['source-build'] != binary
                or n['N_hex'] != case['N_hex']
                or n['B2'] != cell['B2']
                or n['sigma'] != case['sigma']
                or n['B1'] != case['b1']
                or row['d'] != d
                or n['carrier_exponent']
                or n['bad_factors']
                or n['factors']
            ):
                raise ValueError('Input/geometry/arithmetic changed')
        modes = [identity(r['stage2-engine']) for r in records]
        report['calls'].append(dict(name=name, modes=modes, folder=str(folder)))
        write(out / 'summary.json', report)
        print('reduce_auto:', name, modes, flush=True)
        return modes

    profile = out / 'paired.toml'
    modes = run('minimum2', profile, 8)
    if modes[:6] != [(0, 0, 0)] * 2 + [(32, 128, 1)] * 2 + [(32, 128, 2)] * 2:
        raise ValueError('S4 repeats/order not respected')
    best = best_measured(profile)
    winner = identity(best)
    if modes[6:] != [winner] * 2:
        raise ValueError('Fastest repeated S4 not retained')
    before = sha(profile)
    if run('readonly', profile, 1, learn=False) != [winner] or sha(profile) != before:
        raise ValueError('Read-only selection failed')
    # Same transform interval: measure only the already qualified winner at a new D.
    if run('nearby_D', profile, 2, d=27300) != [winner] * 2:
        raise ValueError('Paired S4 region not reused')
    # Different NTT cliff: establish a fresh scalar comparison.
    if run('cliff_D', profile, 1, d=6006) != [(0, 0, 0)]:
        raise ValueError('Unmeasured NTT cliff crossed')
    lone = out / 'forced.toml'
    if run('forced', lone, 2, backend='coop32', kernel=2) != [(32, 128, 2)] * 2:
        raise ValueError('Forced S4 variant lost in internal child')
    before = sha(lone)
    if run('unpaired_readonly', lone, 1, learn=False) != [(0, 0, 0)] or sha(lone) != before:
        raise ValueError('Forced-only S4 qualified auto')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=('seed', 'reduce'), required=True)
    for key in ('study', 'exe', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--reduce-backend', choices=('auto', 'scalar', 'coop32'), help='Seed checks only, default scalar')
    a = p.parse_args()
    if a.case == 'reduce' and a.reduce_backend is not None:
        p.error('--reduce-backend requires --case seed')
    a.reduce_backend = a.reduce_backend or 'scalar'
    source = load(a.study / 'plan.json')
    case = next(c for c in source['cases'] if c['bits'] > 8192)
    out = fresh_dir(a.output)
    exe = copy_worker(a.exe, out / 'bin', name='ecm_cuda_stage2.exe')
    shutil.copy2(__file__, out / 'test_snapshot.py')
    report = dict(complete=False, exe_sha256=sha(exe), calls=[])
    try:
        if a.case == 'seed':
            report['failures'] = []
            check_seed(a, out, source, case, report)
        else:
            check_reduce(out, source, case, report)
        report.pop('active_case', None)
        report['complete'] = True
    except Exception as exc:
        if 'active_case' in report:
            report['failed_case'] = report.pop('active_case')
        report.setdefault('failures', []).append(str(exc))
        exc.add_note(f'{a.case}: {out}')
        raise
    finally:
        write(out / 'summary.json', report)


if __name__ == '__main__':
    main()
