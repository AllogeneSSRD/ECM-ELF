"""Reproduce the Tate C12 and X192i pilot. Needs PARI/GP 2.17 and Python 3.10+."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from math import gcd, isqrt, lcm
from pathlib import Path
from statistics import mean, stdev
import subprocess

HERE = Path(__file__).resolve().parent
EXPONENTS = (6361, 7369, 18313)
# bits, B1, ideal B2, samples per (exponent, residue, split panel)
CASES = [(45, 4096, 409600, 1024), (80, 50000, 5000000, 64)]


def pari(command):
    result = subprocess.run(
        ["gp", "-fq"], cwd=HERE, text=True, capture_output=True, check=True,
        input=f'read("curve_research.gp");\n{command}\n',
    )
    if result.stderr.strip() or not result.stdout.strip():
        raise RuntimeError(result.stderr or "missing PARI output")
    return result.stdout


def ladder(k, x, a24, n):
    """Montgomery X:Z. Maintain a difference of exactly the original point."""
    u, v, w, z = 1, 0, x, 1
    for bit in bin(k)[2:]:
        if bit == "1":
            u, v, w, z = w, z, u, v
        plus, minus = (u + v) % n, (u - v) % n
        da, cb = (w - z) * plus % n, (w + z) * minus % n
        w, z = (da + cb)**2 % n, (da - cb)**2 * x % n
        aa, bb = plus**2 % n, minus**2 % n
        delta = (aa - bb) % n
        u, v = aa * bb % n, delta * (bb + a24 * delta % n) % n
        if bit == "1":
            u, v, w, z = w, z, u, v
    return v


def replay(log):
    records = [line.split("|") for line in log.splitlines() if line.startswith("mont|")]
    if [int(row[1]) for row in records] != list(EXPONENTS):
        raise ValueError("missing curve")
    for _, exponent, a, x in records:
        n = 2**int(exponent) - 1
        def reduce_mod(value):
            r = Fraction(value)
            return r.numerator * pow(r.denominator, -1, n) % n
        a, x = reduce_mod(a), reduce_mod(x)
        if gcd((a*a-4)*x*(x*x+a*x+1), n) != 1:
            raise ValueError("bad Montgomery reduction")
        a24 = (a+2)*pow(4, -1, n) % n
        # B1=5. Independent replay of a single extra prime, not a Stage 2 scan.
        first = 48 * 60
        g1 = gcd(ladder(first, x, a24, n), n)
        log += f"M{exponent} gcd1={g1}\n"
        if exponent == "18313":
            g2 = gcd(ladder(first*42727, x, a24, n), n)
            if g1 != 1 or g2 != 30765841:
                raise ValueError("single prime replay failed")
            log += f"M{exponent} gcd2={g2}\n"
    return log


def panel(case):
    bits, b1, b2, count, p, res, matched, holdout = case
    raw = pari(f"cr_panel({p},{bits},{res},{matched},{count},{b1},{b2},{holdout})")
    if len(raw.splitlines()) != count*4:
        raise ValueError("incomplete panel")
    return raw


def check_hits(raw):
    """Independently check GP's factor-by-factor test with integer LCMs."""
    limits = {bits: (48*lcm(*range(1, b1+1)), b1, b2) for bits, b1, b2, _ in CASES}
    for line in raw.splitlines():
        _, bits, _, matched, _, family, n, r, hit = map(int, line.split(","))
        scalar, b1, b2 = limits[bits]
        divisor = (24 if matched else 12) if family == 1 else 16
        z = r // gcd(r, scalar)
        second = b1 < z <= b2 and all(z % d for d in range(2, isqrt(z)+1))
        if n % divisor or hit != (2 if z == 1 else int(second)):
            raise ValueError(f"order or hit mismatch: {line}")


def summary(raw):
    check_hits(raw)
    groups = defaultdict(dict)
    for line in raw.splitlines():
        p, bits, res, match, q, family, n, r, hit = map(int, line.split(","))
        if q.bit_length() != bits or q % 8 != res or (match and q % (2*p) != 1):
            raise ValueError("invalid sample")
        if n % r or hit not in (0, 1, 2):
            raise ValueError("invalid point order")
        for group in (res, 0):  # 0 denotes both residue classes, equally sampled
            key = bits, match, group, family
            if (p, q) in groups[key]:
                raise ValueError("duplicate sample")
            groups[key][p, q] = n, r, hit
    yield "bits matched mod8 family count v2 v3 min_v2 S1% both% diff_vs_AM_pp 95%_paired_halfwidth_pp"
    for key, sample in sorted(groups.items()):
        base = groups[key[:3]+(4,)]
        if sample.keys() != base.keys():
            raise ValueError("unpaired sample")
        diff = [100*(int(h > 0)-int(base[k][2] > 0)) for k, (_, _, h) in sample.items()]
        v2 = [(n & -n).bit_length()-1 for n, _, _ in sample.values()]
        def v3(n):
            return 0 if n % 3 else 1 + v3(n//3)
        width = 1.96*stdev(diff)/len(diff)**0.5
        if key[-1] != 4 and sum(d != 0 for d in diff) < 30:
            width = float("nan")
        values = [mean(v2), mean(v3(n) for n, _, _ in sample.values()), min(v2),
                  100*mean(h == 2 for _, _, h in sample.values()),
                  100*mean(h > 0 for _, _, h in sample.values()), mean(diff),
                  width]
        yield " ".join(map(str, key)) + f" {len(diff)} " + " ".join(f"{v:.4f}" for v in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new evidence directory")
    parser.add_argument("--workers", type=int, default=3)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--holdout", action="store_true", help="separate matched 45-bit sample")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    checks = replay(pari("print(version());cr_halving();cr_verify();\ncr_search();cr_quartic();"))
    (out/"checks.txt").write_text(checks, encoding="utf-8")
    print(checks, flush=True)
    if args.verify_only:
        return
    specs = [(*CASES[0][:3], 4096)] if args.holdout else CASES
    cases = [case+(p, res, match, int(args.holdout)) for case in specs for p in EXPONENTS
             for res in (1, 7) for match in ((1,) if args.holdout else (0, 1))]
    with ThreadPoolExecutor(args.workers) as pool:
        raw = "".join(pool.map(panel, cases))
    (out/"orders.csv").write_text("p,bits,mod8,matched,q,family,card,order,hit\n"+raw,
                                  encoding="utf-8")
    report = "\n".join(summary(raw)) + "\n"
    (out/"summary.txt").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
