"""Score Brent-Suyama scenarios against archived, matched GWNUM/EDS-GW runs.

This is a research model. Neither the production planner nor rho.py is changed.
Run from any directory with the local stage2_cpu_0933 evidence present.
"""
import argparse
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
import re
from statistics import median

import rho

ROOT = Path(__file__).resolve().parents[2]
MATRIX = ROOT / "data/benchmarks/stage2_cpu_0933/eds-gw"
CHAINS = ROOT / "data/experiments/brent_gw_20261215/chains"


@lru_cache(None)
def weighted(b1, b2, effective, trials):
    """rho._brentsuyama with collision weights on both partial-step endpoints."""
    if not trials or b2 >= effective:
        return 0.
    table = rho._table
    alpha = math.log(effective)/math.log(b1)
    beta = math.log(b2)/math.log(b1)
    i = math.floor((alpha-beta)*table.invh)
    if not 0 < i < table.tablemax*table.invh:
        raise ValueError("outside supported Dickman integration range")
    a = i*table.h
    left = table.local_i(i, effective)/(alpha-a)
    right = table.local(alpha-beta, effective)/beta
    # Subtract only the uncollided part of the original last trapezoid.
    correction = (alpha-beta-a)/2 * (
        left*math.exp(-trials*b1**(a-alpha)) + right*math.exp(-trials/b2))
    return rho._brentsuyama(b1, b2, effective, trials)-correction


def increment(b1, b2, effective, pairs, degree):
    """Degree 2 is the square map. Higher degrees are Dickson with a=-1."""
    def extra(u):
        if degree == 2:
            return math.gcd(u-1, 4)-2
        return (math.gcd(u-1, 2*degree)+math.gcd(u+1, 2*degree)-4)//2

    classes = [extra(u) for u in range(1, 2*degree) if math.gcd(u, 2*degree) == 1]
    return sum(weighted(b1, b2, effective, pairs*c) for c in classes)/len(classes)


@lru_cache(None)
def baby_steps(d, p, threads):
    """Count non-seed xADDs in the archived small-FFT gwpoly baby lanes."""
    workers = min(threads, max(1, p//256))
    stride = math.gcd(d, 30) if p//threads >= 512 else 2
    roots = [j for j in range(1, d//2+1, 2) if math.gcd(j, d) == 1]
    assert len(roots) == p
    steps = 0
    for lane in range(workers):
        previous = {}
        for j in roots[lane*p//workers:(lane+1)*p//workers]:
            key = j % stride
            steps += (j-previous.get(key, j))//stride
            previous[key] = j
    return steps


def chain_ratios(path):
    measurements = {}
    for file in path.glob("m*.csv"):
        with file.open() as stream:
            for row in csv.DictReader(stream):
                if int(row["rep"]):
                    key = (int(row["bits"]), int(row["fft"]), int(row["degree"]))
                    measurements.setdefault(key, []).append(float(row["seconds"])/int(row["steps"]))
    return {key: median(samples)/median(measurements[key[:2]+(1,)])
            for key, samples in measurements.items()}


def scenarios(row, ratios, digits, divisor):
    bits, exponent, b1, b2, threads, fft = (int(row[key]) for key in
        ("bits", "exponent", "b1", "b2", "threads", "gwnum_fft_length"))
    tree, eds = float(row["gwnum_seconds"]), float(row["eds_seconds"])
    best = min(tree, eds)
    sample = MATRIX / "samples" / f"m{bits}-b{b2}-gwpoly-1.meta.json"
    meta = json.loads(sample.read_text())
    log = (ROOT / meta["record"]["archive"] / "run/screen.log").read_text(encoding="utf8", errors="replace")
    p, giants = map(int, re.search(r"^gwpoly: .*? P=(\d+) .*?giants=(\d+)", log, re.M).groups())
    worker = float(re.search(r"step_worker_seconds=([.\d]+)", log)[1])
    if meta["row"]["b2"] != b2 or meta["row"]["d"] != int(row["gwnum_d"]):
        raise ValueError(f"mismatched measurement in {sample}")
    if fft >= 65536:
        raise ValueError("wide FFT uses different baby lanes")
    baby = baby_steps(int(row["gwnum_d"]), p, threads)
    eds_sample = MATRIX / "samples" / f"m{bits}-b{b2}-eds-gw-1.meta.json"
    eds_meta = json.loads(eds_sample.read_text())
    if (eds_meta["row"]["b2"] != b2 or eds_meta["row"]["d"] != int(row["eds_d"])
            or eds_meta["job"]["input_sha256"] != meta["job"]["input_sha256"]):
        raise ValueError(f"mismatched measurement in {eds_sample}")
    engine = eds_meta["row"]["stage2-engine"]
    # Z is symmetric. Collapse opposite offsets and repeated +/- centres.
    first, last = engine["giant-first"], engine["giant-last"]
    eds_pairs = (last-max(first, 0)+1)*(engine["phi-D"]//2)
    target = 10**(digits-.5)
    if not b2 < target/divisor < b1**rho._table.tablemax:
        raise ValueError(f"effective target must be above B2 and within the Dickman table for B1={b1}")
    p1 = rho.stage_prob(b1, b1, target, divisor)
    linear = rho.stage_prob(b1, b2, target, divisor)
    for degree in (2, 3, 6, 12, 30):
        delta = increment(b1, b2, target/divisor, p*giants, degree)
        g, replay = delta/linear, delta/(linear-p1)
        eds_delta = increment(b1, b2, target/divisor, eds_pairs, degree)
        ratio = ratios.get((exponent, fft, degree))
        # Calibrate from worker-seconds, never add nested counters to wall time.
        dt = worker/threads*(1+baby/giants)*(ratio-1) if ratio else None
        yield dict(bits=bits, b1=b1, b2=b2, digits=digits, divisor=divisor, degree=degree,
                   p=p, baby_steps=baby, giants=giants, worker_s=worker, tree_s=tree, eds_s=eds,
                   eds_pairs=eds_pairs, eds_gain=eds_delta/linear,
                   eds_budget_s=eds*eds_delta/(linear-p1),
                   p1=p1, linear=linear, delta=delta, gain=g, replay_gain=replay,
                   free_replay_vs_best=(1+replay)*best/tree-1,
                   budget_s=(1+replay)*best-tree, ratio=ratio, extra_s=dt,
                   replay_vs_best=(1+replay)*best/(tree+dt)-1 if ratio else None,
                   break_even_t1_s=(tree+dt-best)/g-best if ratio else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chains", type=Path, default=CHAINS)
    parser.add_argument("--digits", type=int, help="override 15 for B1=1000 and 25 for B1=50000")
    parser.add_argument("--divisor", type=float, default=32.)
    parser.add_argument("--output", type=Path, default=ROOT / "data/benchmarks/brent_gw/scenarios.csv")
    args = parser.parse_args()
    if not math.isfinite(args.divisor) or args.divisor <= 0:
        parser.error("--divisor must be positive and finite")
    if args.digits is not None and not 1 <= args.digits <= 308:
        parser.error("--digits must be in [1, 308]")
    ratios = chain_ratios(args.chains)
    with (MATRIX / "matrix.csv").open() as f:
        records = [item for row in csv.DictReader(f) for item in
                   scenarios(row, ratios, args.digits or {1000: 15, 50000: 25}[int(row["b1"])], args.divisor)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"{len(records)} scenarios, {sum(r['ratio'] is not None for r in records)} with matched probes")
    for degree in (2, 3, 6, 12, 30):
        rows = [r for r in records if r["degree"] == degree and r["b2"] >= 10**9]
        print(degree, "free replay wins at B2>=1e9:",
              sum(r["free_replay_vs_best"] > 0 for r in rows), "/", len(rows))


if __name__ == "__main__":
    main()
