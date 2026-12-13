"""Paired smoothness experiment. Python 3.10+, PARI/GP 2.17."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, stdev

from curve_research import EXPONENTS, pari


def run(command):
    return pari('read("plane_isogeny.gp");\n' + command)


def panel(bits, reps, out):
    if not 1 <= reps <= 30000:
        raise ValueError("reps must be 1..30000")
    run("pi_check()")
    jobs = [f"pi_panel({p},{r},{reps},{bits})" for p in EXPONENTS for r in (1, 7, 17, 23)]
    with ThreadPoolExecutor(4) as pool:
        data = "".join(pool.map(run, jobs))
    rows = [list(map(int, line.split(","))) for line in data.splitlines()]
    assert len(rows) == len(set(row[1] for row in rows)) == len(jobs) * reps
    assert all(
        len(row) == 21
        and row[1].bit_length() == bits
        and row[1] % (2 * row[0]) == 1
        and row[1] % 8 in (1, 7)
        for row in rows
    )
    names = ("AM", "3/4", "3/7", "161/289", "41/841", "7/25")
    out.mkdir(exist_ok=True, parents=True)
    path = out / f"twist_{bits}_{reps}.csv"
    header = "p,q,sigma," + ",".join(f"{key}_{name}" for name in names for key in ("n", "r", "hit"))
    csv = header + "\n" + data
    if path.exists():
        if path.read_text() != csv:
            raise ValueError("different evidence at destination")
    else:
        path.write_text(csv)
    print(path, len(rows))
    for j, name in enumerate(names):
        hits = [row[5 + 3 * j] for row in rows]
        diff = [int(h > 0) - int(row[5] > 0) for h, row in zip(hits, rows)]
        half = 1.96 * stdev(diff) / len(diff) ** 0.5
        print(
            name,
            "S1",
            hits.count(2),
            "total",
            sum(h > 0 for h in hits),
            "wins",
            diff.count(1),
            "losses",
            diff.count(-1),
            "delta pp %.4f +/- %.4f" % (100 * mean(diff), 100 * half),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=int, choices=(45, 80), default=45)
    parser.add_argument("--reps", type=int, default=2048)
    parser.add_argument("--out", type=Path, default=Path("data/experiments/plane_isogeny"))
    args = parser.parse_args()
    panel(args.bits, args.reps, args.out)
