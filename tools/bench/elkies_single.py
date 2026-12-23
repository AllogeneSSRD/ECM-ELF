"""Benchmark single-thread point counting and check every order against PARI/GP."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/diagnostics'))

import argparse
import ctypes
import hashlib
import json
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]

from test_elkies_count import FIXTURE, gp_path, oracle, require, verify
from sigma_inputs import MODELS

COUNTS = {122: 16, 139: 16, 157: 16, 192: 8, 256: 4, 288: 1, 384: 1, 416: 1, 512: 1}


def gp_batch(gp, p, model, start, count):
    # The fixtures contain known primes. Time model construction and ellcard
    # together, without charging the benchmark for an extra primality proof.
    cmd = [str(gp), '-fq', '-s', '512M']
    script = f'''default(nbthreads,1);
read("../ecm_dataset/search_sigma.gp");
print(version());print(default(nbthreads));
p={p};
for(s={start},{start+count-1},t=getwalltime();m=ss_model(p,{MODELS[model][0]},s);n=ellcard(m[1]);print(s," ",n," ",getwalltime()-t));
'''
    begin = time.perf_counter()
    run = subprocess.run(cmd, input=script.encode(), cwd=ROOT/'tools/ecm_prob',
                         capture_output=True, timeout=900, check=True)
    wall = time.perf_counter()-begin
    require(not run.stderr, run.stderr)
    version, threads, *lines = run.stdout.decode().splitlines()
    require(threads == '1' and len(lines) == count, 'invalid GP batch')
    rows = []
    for i, line in enumerate(lines):
        sigma, order, ms = map(int, line.split())
        require(sigma == start+i and ms >= 0, 'invalid GP timing or sigma')
        rows.append(dict(sigma=str(sigma), group_order=str(order), elapsed_ms=ms))
    return dict(command=cmd, script=script, version=version, wall_s=wall, rows=rows)


def pin(cpu):
    if not 0 <= cpu < 64:
        raise ValueError('expected a Windows logical CPU from 0 to 63')
    # This process and the children it starts inherit the same affinity.
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    if not kernel.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(1 << cpu)):
        raise ctypes.WinError(ctypes.get_last_error())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--exe', type=Path, default=ROOT/'build_dev/build_elkies_count/elkies_count.exe')
    baseline = ap.add_mutually_exclusive_group()
    baseline.add_argument('--baseline', type=Path, help='older elkies_count, run with --baby 2048')
    baseline.add_argument('--baseline-auto', type=Path, help='compare another build with its default budget')
    ap.add_argument('--compare-gp', action='store_true', help='time single-thread GP in every round')
    ap.add_argument('--fixed', action='store_true', help='also run current binary with --baby 2048')
    ap.add_argument('--cpu', type=int, help='pin to one logical CPU on Windows')
    ap.add_argument('--model', choices=['am', 'param3'], default='am')
    ap.add_argument('--bits', nargs='+', type=int, choices=COUNTS,
                    help='default: 122 through 256 for AM, 416 and 512 for PARAM3')
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--gp')
    args = ap.parse_args()
    if args.rounds < 1:
        ap.error('--rounds must be positive')
    bits_to_run = args.bits or ([b for b in COUNTS if b <= 256] if args.model == 'am' else [416, 512])
    cases = [c for c in json.loads(FIXTURE.read_text(encoding='utf-8'))['cases']
             if c['bits'] in bits_to_run and c['model'] == args.model]
    missing = set(bits_to_run) - {c['bits'] for c in cases}
    if missing:
        ap.error(f'no {args.model} fixture for {sorted(missing)}')
    configs = [('current', args.exe, [])]
    if args.baseline:
        configs.insert(0, ('baseline', args.baseline, ['--baby', '2048']))
    if args.baseline_auto:
        configs.insert(0, ('previous', args.baseline_auto, []))
    if args.fixed:
        configs.append(('fixed', args.exe, ['--baby', '2048']))
    args.output.mkdir(parents=True, exist_ok=False)
    if args.cpu is not None:
        pin(args.cpu)
    gp = gp_path(args.gp)
    if args.compare_gp:
        configs.append(('gp', gp, []))
    hashes = {name: hashlib.sha256(binary.read_bytes()).hexdigest() for name, binary, _ in configs}
    summary = []
    for i, case in enumerate(cases):
        bits, p, start = case['bits'], int(case['prime']), int(case['sigma'])
        count = COUNTS[bits]
        inputs = [(p, args.model, start+j) for j in range(count)]
        refs = None if args.compare_gp else oracle(gp, inputs)
        totals = {name: 0.0 for name, _, _ in configs}
        elapsed = dict.fromkeys(totals, 0.0)
        for rep in range(args.rounds):
            order = configs if (rep+i) % 2 == 0 else configs[::-1]
            samples = {}
            for name, binary, opts in order:
                if name == 'gp':
                    sample = gp_batch(gp, p, args.model, start, count)
                    orders = [int(row['group_order']) for row in sample['rows']]
                    require(refs is None or refs == orders, 'GP rounds disagree')
                    refs = orders
                    samples[name] = sample
                    continue
                cmd = [str(binary.resolve()), '--threads', '1', '--model', args.model, '--prime', str(p),
                       '--sigma', str(start), '--count', str(count), *opts]
                begin = time.perf_counter()
                raw = subprocess.check_output(cmd, cwd=ROOT, timeout=600)
                wall = time.perf_counter()-begin
                rows = [json.loads(line) for line in raw.splitlines()]
                require(len(rows) == count, 'incomplete batch')
                samples[name] = dict(command=cmd, wall_s=wall, rows=rows)
            require(refs[0] == int(case['order']), 'fixture differs from GP')
            if rep == 0:
                (args.output/f'{bits}-gp.json').write_text(json.dumps(refs), encoding='utf-8')
            for name, sample in samples.items():
                for row, entry, ref in zip(sample['rows'], inputs, refs):
                    if name == 'baseline':
                        require((int(row['prime']), row['model'], int(row['sigma'])) == entry
                                and row['status'] == 'complete' and int(row['group_order']) == ref,
                                'baseline mismatch')
                    elif name != 'gp':
                        verify(row, *entry, ref)
                totals[name] += sample['wall_s']
                elapsed[name] += sum(row['elapsed_ms'] for row in sample['rows'])
                sample.update(cpu=args.cpu, sha256=hashes[name])
                (args.output/f'{bits}-{name}-{rep}.json').write_text(json.dumps(sample, indent=2), encoding='utf-8')
        rates = {k: count*args.rounds/v for k, v in totals.items()}
        result = dict(bits=bits, model=args.model, batch_size=count, rounds=args.rounds, orders_per_s=rates,
                      wall_s=totals, internal_ms=elapsed)
        if args.compare_gp:
            result['current_over_gp'] = rates['current']/rates['gp']
        summary.append(result)
        print(json.dumps(result), flush=True)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
