"""Exercise the independent GMP counter. GP is optional and only used as an oracle."""
import argparse
import hashlib
import json
from math import isqrt
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/ecm_dataset'))
from dataset import gp_path
from sigma_inputs import MODELS

FIXTURE = Path(__file__).resolve().parents[1] / 'fixtures' / 'elkies_orders.json'


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def verify(r, p, model, sigma, order):
    require((r['prime'], r['model'], r['sigma']) == (str(p), model, str(sigma)), 'identity mismatch')
    require(r['status'] == 'complete' and r['group_order'] == str(order), (r, order))
    trace = p + 1 - order
    require(trace**2 <= 4*p and order % 4 == 0, 'Hasse/torsion')
    modulus = 4
    seen = set()
    for l, roots, eigen, t in r['residues']:
        require(l not in seen and l > 2, 'duplicate auxiliary prime')
        seen.add(l)
        if eigen:
            require(roots and 0 < eigen < l and t == trace % l, (l, eigen, t, trace % l))
            require((eigen**2 - t*eigen + p) % l == 0, 'characteristic equation')
            modulus *= l
        else:
            require(t == 0, 'unverified residue')
    if r['method'] == 'elkies':
        require(0 <= r['baby_steps'] <= r['baby_limit'] <= 32768, 'baby budget')
        require(modulus.bit_length() == r['crt_bits'], 'CRT product')
        if r['baby_steps'] == 0:
            require((abs(trace)+modulus)**2 > 4*p and (modulus-abs(trace))**2 > 4*p
                    and modulus > abs(trace), 'CRT is not unique')
        else:
            h = isqrt(4*p)
            lo, hi = p + 1 - h, p + 1 + h
            n = (order - lo) // modulus
            count = n + (hi - order) // modulus + 1
            m = r['baby_steps']
            require((m-1)*(2*m-3) < count <= m*(2*m-1), 'signed BSGS block size')
            require(0 <= n < count <= r['baby_limit']**2, 'BSGS interval')


def oracle(gp, cases):
    commands = ['read("../ecm_dataset/search_sigma.gp");']
    for p, model, sigma in cases:
        f = MODELS[model][0]
        commands.append(f'p={p};m=ss_model(p,{f},{sigma});if(!isprime(p),error("composite"));'
                        'print(ellcard(m[1]));')
    run = subprocess.run([gp, '-fq', '-s', '512M'], cwd=ROOT/'tools/ecm_prob',
                         input=('\n'.join(commands)+'\n').encode(), capture_output=True, timeout=900)
    require(run.returncode == 0 and not run.stderr, run.stderr)
    orders = list(map(int, run.stdout.splitlines()))
    require(len(orders) == len(cases), 'incomplete GP reference')
    return orders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, default=ROOT/'build_dev/build_elkies_count/elkies_count.exe')
    parser.add_argument('--output', type=Path, required=True)
    size = parser.add_mutually_exclusive_group()
    size.add_argument('--large', action='store_true', help='include 192 through 512-bit frozen cases')
    size.add_argument('--medium', action='store_true', help='include frozen cases up to 256 bits')
    parser.add_argument('--live', action='store_true', help='check all models and special j against GP')
    parser.add_argument('--gp')
    parser.add_argument('--threads', type=int, default=12)
    args = parser.parse_args()
    exe = args.exe.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    def call(*opts, code=0):
        run = subprocess.run([exe, *map(str, opts)], cwd=ROOT, capture_output=True, timeout=600)
        require(run.returncode == code, (opts, run.stderr, run.stdout[:200]))
        return [json.loads(line) for line in run.stdout.splitlines()]

    arithmetic, = call('--self-test')
    require(arithmetic == {'polynomial_checks': 621, 'power_checks': 614}, arithmetic)
    def check(p, model, sigma, n, *opts):
        r, = call('--prime', p, '--model', model, '--sigma', sigma, *opts)
        verify(r, p, model, sigma, n)
        results.append(r)
        return r

    cases = json.loads(FIXTURE.read_text(encoding='utf-8'))['cases']
    for case in cases:
        if not args.large and case['bits'] > (256 if args.medium else 157):
            continue
        p, sigma, n = (int(case[k]) for k in ('prime','sigma','order'))
        r = check(p, case['model'], sigma, n, '--threads', args.threads)
        budget = {122: 4096, 139: 8192, 157: 8192, 192: 16384, 256: 32768}
        require(r['baby_limit'] == (budget.get(case['bits'], 2048) if args.threads == 1 else 2048), 'default budget')
        if case['bits'] <= 157:
            r = check(p, case['model'], sigma, n, '--baby', 0)
            require(r['baby_steps'] == 0 and r['residues'], 'CRT-only path')
    p = int(cases[0]['prime'])
    r = check(p, 'am', cases[0]['sigma'], int(cases[0]['order']), '--baby', 2048, '--profile')
    require(r['baby_limit'] == 2048 and r['baby_steps'] > 0, 'explicit budget')
    require(0 < sum(r['profile_ms'].values()) <= r['elapsed_ms'] * 1.001, 'overlapping profile')
    call('--prime', p, '--sigma', 26, '--threads', 2, '--profile', code=1)
    r, = call('--prime', p, '--sigma', 26, '--baby', 0, '--limit', 3, code=2)
    require(r['status'] == 'insufficient' and r['group_order'] is None, r)
    for invalid in (['--prime', 91, '--sigma', 26], ['--prime', 2**512+1, '--sigma', 6],
                    ['--prime', p, '--sigma', 0], ['--prime', p, '--sigma', 5, '--model','param0'],
                    ['--prime', p, '--sigma', 2**64-1, '--count', 2],
                    ['--prime', p, '--sigma', 2**32, '--model', 'param3']):
        call(*invalid, code=1)
    if args.live:
        gp = gp_path(args.gp)
        extra = [(2147483713, 'param3', 1190207374), (2147483713, 'param3', 2**31),
                 (2147483783, 'param3', 1768327186), (2147483783, 'param3', 2**31)]
        extra += [(q, model, sigma) for q in (39752927, 32032215596496435569, p)
                  for model, (_, lo, hi) in MODELS.items() for sigma in (lo, 26, hi)]
        for i, ((q, model, sigma), n) in enumerate(zip(extra, oracle(gp, extra))):
            r = check(q, model, sigma, n, '--baby', 0, '--threads', args.threads)
            if i < 4:
                require(r['method'] == ('cornacchia' if i < 2 else 'trace_zero'), r)
            if q == 39752927:
                r = check(q, model, sigma, n, '--baby', 32768)
                require(r['baby_steps'] > 0 and not r['residues'], 'BSGS without Elkies residues')
        batch = call('--prime', p, '--sigma', 50, '--count', 8, '--threads', args.threads)
        require(len(batch) == 8, 'incomplete interval')
        for i, n in enumerate(oracle(gp, [(p, 'am', s) for s in range(50, 58)])):
            verify(batch[i], p, 'am', i+50, n)
        results.extend(batch)
    info = dict(exe_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(), arithmetic=arithmetic,
                live=args.live, large=args.large, medium=args.medium, threads=args.threads, curves=len(results),
                residues=sum(bool(v[2]) for r in results for v in r['residues']))
    (args.output/'orders.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    (args.output/'summary.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info))


if __name__ == '__main__':
    main()
