"""Compare exact root collisions on the saved 45-bit point orders.

Run plane_panel.py --bits 45 --reps 2048 and plane_param3.py first.
This models complete rectangular comparisons, not a production Stage 2 run.
"""
import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import count, islice

from ecmath import batch_s, montgomery_mul, primes_upto
from plane_param3 import ROOT

B1 = 4096
D = 1320
BABY = tuple(j for j in range(1, D//2+1) if math.gcd(j, D) == 1)
FIRST = 2
WIDTH = len(BABY)
LAST = FIRST + 2*WIDTH - 1
UPPER = LAST*D + D//2 - 1
MAPS = ("linear", "linear3", "power2", "D2", "power3", "D3", "D6", "D12", "D30")
GMP_MAPS = ("linear", "linear5", "linear4", "power2", "D3", "D6")


def grid(gmp, name):
    if gmp:
        # Unpadded F roots for d1=1020, d2=7, dF=128, i0=-2.
        blocks = {"linear4": 4, "linear5": 5}.get(name, 3)
        baby = [j*7 for j in range(1, 1020, 6) if math.gcd(j, 1020) == 1]
        giant = list(islice((i*1020 for i in count(-2) if i % 7), 128*blocks))
        assert len(baby) == 128
        return baby, giant
    last = LAST + (WIDTH if name == "linear3" else 0)
    return BABY, [i*D for i in range(FIRST, last+1)]


def poly(name, x):
    if name.startswith("linear"):
        return x
    if name.startswith("power"):
        return x**int(name[5:])
    a, b = 2, x
    for _ in range(1, int(name[1:])):
        a, b = b, x*b+a
    return b


@lru_cache(None)
def roots(name, gmp=False):
    return tuple([poly(name, x) for x in side] for side in grid(gmp, name))


def hit(h, name, gmp):
    # Compare residues modulo the order, never modulo the target factor.
    # Count finite-point collisions only. Pole handling is backend-specific.
    a, b = roots(name, gmp)
    small = {v % h for v in a}
    small.discard(0)
    small.update([h-x for x in small])
    return any(v % h in small for v in b)


def read_orders():
    with (ROOT / "twist_45_2048.csv").open() as f:
        panel = list(csv.DictReader(f))
    with (ROOT / "param3_45_2048.csv").open() as f:
        param = list(csv.DictReader(f))
    assert len(panel) == len(param) == 24576
    assert [r["q"] for r in panel] == [r["q"] for r in param]
    k = 48*batch_s(B1)
    cases = {}
    for name in ("AM", "7/25", "param3"):
        data, key = (param, "") if name == "param3" else (panel, "_"+name)
        rows = []
        for a in data:
            r = int(a["r"+key])
            h = r//math.gcd(k, r)
            tag = int(a["hit"+key])
            assert (h == 1) == (tag == 2)
            rows.append((int(a["q"]), r, h, tag, int(a["sigma"])))
        cases[name] = rows
    return cases


def chunk(job):
    orders, gmp, maps = job
    return [(h, tuple(int(hit(h, name, gmp)) for name in maps)) for h in orders]


def witness(rows, scores):
    k = 48*batch_s(B1)
    for p, _, h, _, sigma in rows:
        if h <= UPPER or scores[h][0] or not scores[h][MAPS.index("D3")]:
            continue
        a, b = roots("D3")
        j, i = next((j, i) for j, v in zip(BABY, a) for i, u in enumerate(b, FIRST)
                    if v % h and ((u-v) % h == 0 or (u+v) % h == 0))
        # Construct a composite and verify a non-trivial projective GCD.
        other = 2**61-1
        n = p*other
        A = (4*sigma*pow(2**32, -1, n)-2) % n
        assert math.gcd((A*A-4)*(10+4*A), n) == 1
        x, z = montgomery_mul(k, 2, A, n)
        assert math.gcd(z, n) == 1
        x = x*pow(z, -1, n) % n
        for name, expected in (("linear", 1), ("D3", p)):
            u, v = poly(name, i*D), poly(name, j)
            X, Z = montgomery_mul(u, x, A, n)
            Y, W = montgomery_mul(v, x, A, n)
            assert math.gcd(Z*W, n) == 1
            assert math.gcd(X*W-Y*Z, n) == expected
        print("D3 witness", p, sigma, h, i*D, j, (u-v) % h, (u+v) % h)
        return
    raise AssertionError("missing D3 witness")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gmp", action="store_true", help="use the GMP-ECM 1020/7 probe grid")
    gmp = parser.parse_args().gmp
    maps = GMP_MAPS if gmp else MAPS
    assert WIDTH == 160 and UPPER == 424379
    upper = 447786 if gmp else UPPER
    primes = primes_upto(upper)
    for name in (n for n in maps if n.startswith("linear")):
        baby, giant = grid(gmp, name)
        bound = giant[-1]-6*1020+6 if gmp else giant[-1]+D//2-1
        covered = {abs(u+sign*v) for u in giant for v in baby for sign in (-1, 1)}
        assert all(q in covered for q in primes_upto(bound) if q > B1)
        print(name, len(baby), len(giant), bound)
    cases = read_orders()
    orders = sorted({r[2] for data in cases.values() for r in data if r[2] > 1})
    print("orders", len(orders), flush=True)
    with ProcessPoolExecutor(5) as pool:
        parts = pool.map(chunk, ((orders[i:i+256], gmp, maps) for i in range(0, len(orders), 256)))
        scores = dict(row for part in parts for row in part)
    scores[1] = (0,)*len(maps)

    def composite(h):
        assert math.isqrt(h) <= upper
        for p in primes:
            if p*p > h:
                break
            if h % p == 0:
                return True
        return False

    lines = ["curve,q,residual,"+",".join(maps)]
    for curve, rows in cases.items():
        counts = []
        for p, _, h, tag, _ in rows:
            vals = scores[h]
            assert not tag == 1 or vals[0]
            assert not vals[0] or all(vals), (h, vals)
            lines.append(",".join(map(str, (curve, p, h, *vals))))
            counts.append(vals)
        s1 = sum(r[2] == 1 for r in rows)
        linear = sum(c[0] for c in counts)
        print(curve, "S1", s1, "linear S2", linear, "combined", s1+linear)
        print("ideal", sum(r[3] > 0 for r in rows), "linear composite",
              sum(composite(r[2]) for c, r in zip(counts, rows) if c[0]))
        for j, name in enumerate(maps):
            extra = sum(c[j]-c[0] for c in counts)
            outside = sum(c[j] and not c[0] and r[2] > upper for c, r in zip(counts, rows))
            unique = sum(c[j] and not c[1] for c in counts)
            comp = sum(composite(r[2]) for c, r in zip(counts, rows) if c[j] and not c[0])
            print(name, "extra", extra, "above", outside, "composite", comp, "vs", maps[1], "unique", unique,
                  "gain %", round(100*extra/(s1+linear), 3), "S2 %", round(100*extra/linear, 3))
        for a, b in (("power3", "D3"), ("D3", "D6"), ("D6", maps[1])):
            if a not in maps:
                continue
            i, j = maps.index(a), maps.index(b)
            print(a, b, "extra intersection", sum(c[i] and c[j] and not c[0] for c in counts))
    if not gmp:
        witness(cases["param3"], scores)
    path = ROOT / ("brent_45_1020_7.csv" if gmp else "brent_45_1320.csv")
    text = "\n".join(lines)+"\n"
    if path.exists():
        assert path.read_text() == text
    else:
        path.write_text(text)


if __name__ == "__main__":
    main()
