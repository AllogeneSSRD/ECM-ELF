"""PARAM3 ladder counts and weighted CRT identities. No GPU timing.

Use --panel after plane_param3.py to reclassify the saved point orders.
"""
import argparse
import csv
import math
from random import Random
from concurrent.futures import ThreadPoolExecutor

from ecmath import mont_ladd, primes_upto
from plane_isogeny import Q, limit
from plane_ntt import Weighted, MODULI
from plane_param3 import ROOT, batch

WORD = 1 << 32


def scalar(b):
    def power(p):
        x = p
        while x * p <= b:
            x *= p
        return x

    return math.prod(power(p) for p in primes_upto(b))


def counts():
    for b in (4096, 50000, 10**6):
        s = scalar(b)
        for k in (1, 12, 48):
            steps = (k*s).bit_length() - 1
            print(b, k, "steps", steps, "M=S", 4*steps, "17T", 17*steps, "16T", 16*steps)
    # Width-8 NAF columns for Edwards, including the leading digit.
    x = 48*s
    raw = x.to_bytes((x.bit_length()+7)//8, "little") + bytes(2)
    carry = h = length = 0
    for i in range(x.bit_length()+1):
        j = i//8
        v = ((raw[j] + 256*raw[j+1]) >> (i % 8)) & 255
        digit = (v+carry+128) % 256-128 if (v+carry) & 1 else 0
        carry = (carry + (v & 1) - digit)//2
        if digit:
            h += 1
            length = i+1
    assert not carry and (length, h) == (1442100, 160094)
    print("AM w8", length, h, "2XY M", 4*length+10*h, "S", 3*length,
          "HWCD M", 3*length+10*h, "S", 4*length,
          "AM T", 14*(length+h), "7/25 T", 12*length+16*h)
    bounds = {}
    for c in (1, 2, 3, 4, 6):
        bounds[c] = [limit(n, c) for n in (192, 256, 384, 512, 768, 1024)]
        print("c", c, bounds[c])
    for c in (1, 2, 3):
        print("shorter than c=4", c, sum(any(a < p <= b for a, b in zip(bounds[4], bounds[c]))
                                         for p in primes_upto(20000) if p >= 5000))


def fixed():
    """The two opposite A values are twists. Compare actual hits and overlaps."""
    with (ROOT / "twist_45_2048.csv").open() as f:
        ref = list(csv.DictReader(f))
    assert len(ref) == 24576
    jobs = [[int(r["q"]), j*WORD//4] for r in ref for j in (1, 2, 3)]
    groups = [jobs[i:i+96] for i in range(0, len(jobs), 96)]
    with ThreadPoolExecutor(6) as pool:
        rows = [r for part in pool.map(lambda group: batch(group, 4096), groups) for r in part]
    assert [r[:2] for r in rows] == jobs
    path = ROOT / "param3_quarters_45_2048.csv"
    data = "q,sigma,n,r,hit\n" + "".join(",".join(map(str, r))+"\n" for r in rows)
    if path.exists():
        assert path.read_text() == data
    else:
        path.write_text(data)
    samples = [rows[i::3] for i in range(3)]
    for i, sample in enumerate(samples):
        hits = [r[-1] for r in sample]
        print("d", i+1, "/4", "S1", hits.count(2), "total", sum(map(bool, hits)),
              "rate", sum(map(bool, hits))/len(hits),
              "by q mod 24", [sum(r[-1] > 0 for r in sample if r[0] % 24 == a)
                               for a in (1, 7, 17, 23)], flush=True)
    print("joint hits d=1/4,3/4", sum(a[-1] > 0 and b[-1] > 0
                                       for a, b in zip(samples[0], samples[2])))
    groups = {1: [0, 0], -1: [0, 0]}
    for a, b in zip(samples[0], samples[2]):
        q = a[0]
        sign = 1 if pow(-21, (q-1)//2, q) == 1 else -1
        assert a[2]-q-1 == sign*(b[2]-q-1)
        groups[sign][0] += 1
        groups[sign][1] += int(a[-1] > 0 and b[-1] > 0)
    print("Legendre(-21/q): [sample size, joint hits]", groups)


def panel(bits, reps, b):
    with (ROOT / f"param3_{bits}_{reps}.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12*reps
    s = scalar(b)
    primes = primes_upto(math.isqrt(b*100))
    for k in (1, 12, 48):
        hits = []
        for row in rows:
            r = int(row["r"])
            z = r // math.gcd(r, k*s)
            hit = 2 if z == 1 else int(b < z <= 100*b and all(z % p for p in primes if p*p <= z))
            if k == 48:
                assert hit == int(row["hit"])
            hits.append(hit)
        print(bits, k, "S1", hits.count(2), "S2 only", hits.count(1),
              "total", sum(map(bool, hits)), "rate", sum(map(bool, hits))/len(rows))


def word_mul(x, sigma, n):
    t = x*sigma
    q = -t*pow(n, -1, WORD) % WORD
    y, rem = divmod(t + q*n, WORD)
    assert not rem and 0 <= y < 2*n
    return y-n if y >= n else y


def step(w, point, sigma, mode):
    """Execute both layers. The 16-transform variant scales (X2,Z2) by t."""
    n = w.n
    w.count = [0, 0]
    x, z, y, v = point

    def f(a):
        return w.forward(a % n)

    def product(a, b):
        return tuple([u*v % q for u, v in zip(s, t)] for s, t, q in zip(a, b, MODULI))

    def mul(a, b):
        return w.inverse(product(a, b), 1)

    a, b, c, d = map(f, (x+z, x-z, y+v, y-v))
    u, v, r, s = mul(a, a), mul(b, b), mul(d, a), mul(c, b)
    h, j = f(r+s), f(r-s)
    add = mul(h, h), 2*mul(j, j) % n
    if mode == "quarters":
        # d=1/4: R=U-V, T=2V. For d=3/4 exchange U,V and negate Z.
        assert sigma in (WORD//4, 3*WORD//4)
        sign = 1 if sigma == WORD//4 else -1
        if sign < 0:
            u, v = v, u
        R, T = f(u-v), f(2*v)
        X = tuple([(2*i+j)*j % q for i, j in zip(a, b)]
                  for a, b, q in zip(R, T, MODULI))
        Z = tuple([i*(i+2*j) % q for i, j in zip(a, b)]
                  for a, b, q in zip(R, T, MODULI))
        dbl = w.inverse(X, 3), sign*w.inverse(Z, 3) % n
        assert w.count == [8, 8]
        return add, dbl
    U, V = f(u), f(v)
    xx = mul(U, V)
    scale = 1
    if mode == "8F9I":
        uu, vv = mul(U, U), mul(V, V)
        zz = xx-vv + word_mul((uu-2*xx+vv) % n, sigma, n)
    elif mode == "9F8I":
        W = f(v + word_mul((u-v) % n, sigma, n))
        Z = tuple([((i-j)*k+offset) % q for i, j, k, offset in zip(a, b, c, bias)]
                  for a, b, c, bias, q in zip(U, V, W, w.bias, MODULI))
        zz = w.inverse(Z, 2)
    else:
        g = math.gcd(WORD, sigma)
        m, scale = sigma//g, WORD//g
        t = scale
        bound = t+abs(t-2*m)
        if bound*w.bound >= Q:
            raise ValueError("insufficient CRT range for direct fusion")
        bias_scale = t-m+max(0, 2*m-t)
        Z = tuple([((i-j)*(m*i+(t-m)*j)+bias_scale*offset) % q
                   for i, j, offset in zip(a, b, bias)]
                  for a, b, bias, q in zip(U, V, w.bias, MODULI))
        zz = w.inverse(Z, bound)
    assert w.count == {"8F9I": [8, 9], "9F8I": [9, 8], "8F8I": [8, 8]}[mode]
    return add, (scale*xx % n, zz % n)


def check():
    rng = Random(20261213)
    for p, length in ((5231, 256), (15889, 768), (18313, 768), (18899, 768),
                      (19301, 768), (19937, 768)):
        w = Weighted(p, length)
        n = w.n
        totals = {}
        for sigma in (1, WORD-1, rng.randrange(1, WORD), WORD//4, WORD//2, 3*WORD//4):
            d = sigma*pow(WORD, -1, n) % n
            assert word_mul(n-1, sigma, n) == -d % n
            t = WORD//math.gcd(WORD, sigma)
            m = t*sigma//WORD
            for point in ((2, 1, 9, (8+64*d) % n), (n-1, 0, 1, n-1),
                          tuple(rng.randrange(n) for _ in range(4))):
                add, dbl = mont_ladd(*point, 2, 1, d, n)
                if t == 4 and 3*w.bound < Q:
                    expected = add, tuple(4*a % n for a in dbl)
                    assert step(w, point, sigma, "quarters") == expected
                    totals["quarters"] = totals.get("quarters", 0)+1
                for mode, c in (("8F9I", 1), ("9F8I", 2), ("8F8I", t+abs(t-2*m))):
                    if c*w.bound >= Q:
                        continue
                    scale = t if mode == "8F8I" else 1
                    assert step(w, point, sigma, mode) == (add, tuple(scale*a % n for a in dbl))
                    totals[mode] = totals.get(mode, 0)+1
        print(p, length, "passed", totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", action="store_true")
    parser.add_argument("--fixed", action="store_true", help="also test d=1/4,1/2,3/4 using PARI")
    args = parser.parse_args()
    counts()
    if args.panel:
        panel(45, 2048, 4096)
        panel(80, 64, 50000)
    if args.fixed:
        fixed()
    check()
