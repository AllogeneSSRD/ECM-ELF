"""Batch ECM point-order experiments with independent prime/curve panels."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import time


TOOL_DIR = Path(__file__).resolve().parent
FAMILIES = {"gkl_iv": 1, "am": 2, "suyama11": 3, "param0": 4, "param3": 5}
DEFAULT_FAMILIES = ("am", "suyama11", "gkl_iv", "param0", "param3")
SEED_LIMITS = {"am": 2**64, "gkl_iv": 2**64, "suyama11": 2**64,
               "param0": 2**53, "param3": 2**32}


def probable_prime(n):
    d = n-1
    s = (d & -d).bit_length()-1
    for base in (2, 3, 5, 7, 11, 13, 17):
        if n % base == 0:
            return n == base
        x = pow(base, d >> s, n)
        if x in (1, n-1):
            continue
        for _ in range(s-1):
            x = x*x % n
            if x == n-1:
                break
        else:
            return False
    return True


def draw_primes(rng, bits, residue, count, used):
    primes = []
    while len(primes) < count:
        p = 8*rng.randrange(2**(bits-4), 2**(bits-3))+residue
        if p not in used and probable_prime(p):
            used.add(p)
            primes.append(p)
    return primes


def parse_case(value):
    fields = value.split(":")
    if len(fields) != 3 or not all(field.isdecimal() for field in fields):
        raise ValueError("use bits:B1:B2 with integer bounds")
    bits, b1, b2 = map(int, fields)
    if not 16 <= bits <= 128 or not 2 <= b1 <= b2 or b1 > 1000000:
        raise ValueError("require 16..128 bits and 2 <= B1 <= min(B2, 1000000)")
    return bits, b1, b2


def execute_panel(gp, output, panel, families, multiplier, check):
    filename = f"{panel['bits']}_{panel['replicate']:03d}"
    bounds, primes, rosters = panel["bounds"], panel["primes"], panel["rosters"]
    expected_primes = primes["1"] + primes["7"]
    arguments = (list(map(FAMILIES.__getitem__, families)),
                 [rosters[name] for name in families], expected_primes, bounds, multiplier, int(check))
    call = ",".join(json.dumps(arg, separators=(",", ":")) for arg in arguments)
    command = 'read("pari_sweep.gp");\n' + f'pari_scan({call});\n'
    result = subprocess.run([gp, "-fq", "-s", "64000000"], input=command,
                            capture_output=True, text=True, cwd=TOOL_DIR)
    (output / f"{filename}.txt").write_text(result.stdout, encoding="utf-8")
    if result.returncode or result.stderr:
        (output / f"{filename}.stderr.txt").write_text(result.stderr, encoding="utf-8")
        raise RuntimeError(f"PARI panel {filename} failed: {result.stderr.strip()}")
    totals = count_rows(result.stdout.splitlines(), panel, families)
    return {"bits": panel["bits"], "replicate": panel["replicate"], "totals": totals}


def count_rows(rows, panel, families, exclude=()):
    bounds, primes, rosters = panel["bounds"], panel["primes"], panel["rosters"]
    expected_primes = primes["1"] + primes["7"]
    totals = {str(residue): [[[0, 0, 0] for _ in bounds] for _ in families] for residue in (1, 7)}
    if len(rows) != len(expected_primes):
        raise ValueError(f"PARI returned {len(rows)} rows, expected {len(expected_primes)}")
    for p, row in zip(expected_primes, rows):
        fields = list(map(int, re.findall(r"\d+", row)))
        if len(fields) != 1+3*len(families)*len(bounds) or fields[0] != p:
            raise ValueError(f"invalid PARI row: {row}")
        if p in exclude:
            continue
        total = totals[str(p % 8)]
        values = iter(fields[1:])
        for i, name in enumerate(families):
            for j, _ in enumerate(bounds):
                one, two, bad = (next(values) for _ in range(3))
                if not 0 <= one <= two <= two+bad <= len(rosters[name]):
                    raise ValueError(f"invalid hit counts: {row}")
                bucket = total[i][j]
                bucket[0] += one
                bucket[1] += two
                bucket[2] += bad
    return totals


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf-8")


def measure(args):
    gp = shutil.which(args.gp)
    if gp is None:
        raise SystemExit("PARI/GP executable not found. Set --gp to the path of gp.exe.")
    gp = str(Path(gp).resolve())
    requested = sorted(set(args.case))
    cases = {bits: [[b1,b2] for b,b1,b2 in requested if b==bits] for bits,_,_ in requested}
    families = tuple(args.families.split(","))
    if not families or len(set(families)) != len(families) or any(name not in FAMILIES for name in families):
        raise SystemExit(f"--families accepts distinct names from {', '.join(FAMILIES)}")
    if "am" not in families:
        raise SystemExit("the comparison requires am in --families")
    if min(args.replicates, args.sigmas, args.primes, args.workers, args.multiplier) < 1:
        raise SystemExit("sample sizes, multiplier and worker count must be positive")
    if any(args.replicates*args.primes > 2**(bits-5)//bits for bits in cases):
        raise SystemExit("too many primes requested for the selected bit width and residue")

    rng = random.Random(args.seed)
    used_seeds = {name: set() for name in families}
    panels = []
    for bits, bounds in cases.items():
        used_primes = set()
        for replicate in range(args.replicates):
            rosters = {}
            for name in families:
                roster = []
                while len(roster) < args.sigmas:
                    sigma = rng.randrange(1 if name=="param3" else 6, SEED_LIMITS[name])
                    if sigma not in used_seeds[name]:
                        roster.append(sigma)
                        used_seeds[name].add(sigma)
                rosters[name] = roster
            panels.append({"bits":bits, "bounds":bounds, "replicate":replicate, "rosters":rosters,
                           "primes":{str(r):draw_primes(rng,bits,r,args.primes,used_primes) for r in (1,7)}})

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    version = subprocess.run([gp, "--version-short"], capture_output=True, text=True, check=True).stdout.strip()
    manifest = {"seed":args.seed, "families":families, "multiplier":args.multiplier,
                "gp":gp, "gp_version":version, "workers":args.workers, "exact_check":args.verify_orders,
                "sources":{name:hashlib.sha256((TOOL_DIR/name).read_bytes()).hexdigest()
                           for name in ("pari_sweep.gp", "friendly_curves.gp", "pari_sweep.py")},
                "panels":panels}
    write_json(output / "manifest.json", manifest)
    results = []
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(execute_panel,gp,output,p,families,args.multiplier,args.verify_orders) for p in panels]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"{len(results)}/{len(panels)} panels ({result['bits']} bits, panel {result['replicate']+1})", flush=True)
    results.sort(key=lambda p: (p["bits"], p["replicate"]))
    write_json(output / "counts.json", {"elapsed_seconds":time.monotonic()-start, "panels":results})


def add_parser(sub):
    p = sub.add_parser("pari", help="measure random curve families with exact PARI hits")
    p.add_argument("--case", type=parse_case, action="append", required=True, metavar="BITS:B1:B2")
    p.add_argument("--gp", default="gp")
    p.add_argument("--output", type=Path, required=True, help="new directory for raw samples and analysis")
    p.add_argument("--families", default=",".join(DEFAULT_FAMILIES))
    p.add_argument("--replicates", type=int, default=16, help="independent panels per bit width")
    p.add_argument("--primes", type=int, default=128, help="primes per residue class in one panel")
    p.add_argument("--sigmas", type=int, default=32, help="fresh seeds per family in one panel")
    p.add_argument("--seed", type=int, default=20261130)
    p.add_argument("--workers", type=int, default=4, help="simultaneous PARI processes")
    p.add_argument("--multiplier", type=int, default=48)
    p.add_argument("--verify-orders", action="store_true", help="cross-check every pair with ellorder")
    p.set_defaults(func=measure)
