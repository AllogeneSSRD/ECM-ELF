"""Generate and test Mersenne-specific Tate parameters with PARI/GP."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from math import gcd, isqrt, lcm
from pathlib import Path
from statistics import mean, stdev
import subprocess
import sys

from curve_research import ladder

HERE = Path(__file__).resolve().parent


def gp(commands, timeout=None):
    program = 'read("mersenne_tate.gp");\n' + commands + '\n'
    result = subprocess.run(["gp", "-fq", "-s", "128M"], cwd=HERE, input=program,
                            text=True, capture_output=True, check=True, timeout=timeout)
    if result.stderr.strip() or not result.stdout.strip():
        raise RuntimeError(result.stderr or "no GP output")
    return result.stdout


def survey(out, workers, height, effort):
    commands = [f"forprime(p={a},{a+249},mt_candidates(p,{height},{effort}))"
                for a in range(5000, 20000, 250)]
    with ThreadPoolExecutor(workers) as pool, (out/"seeds.txt").open("x") as stream:
        for chunk in pool.map(gp, commands):
            stream.write(chunk)
            stream.flush()
    records = [line.split("|") for line in (out/"seeds.txt").read_text().splitlines()]
    primes = {int(row[1]) for row in records if row[0] == "aux"}
    seeds = [(int(row[1]), Fraction(row[2])) for row in records if row[0] == "seed"]
    print(f"height={height}, effort={effort}, screened={len(primes)}, "
          f"seeds={len(seeds)}, exponents={len(set(p for p, z in seeds))}")
    if len(primes) != 595 or len(set(seeds)) != len(seeds):
        raise ValueError("incomplete or repeated survey")


def read_seeds(path):
    for line in path.read_text().splitlines():
        if line.startswith("seed|"):
            _, p, z, _ = line.split("|")
            yield int(p), Fraction(z)


def starts(out, workers, seeds, height, effort):
    def search(item):
        p, z = item
        if max(z.numerator, z.denominator) > height:
            return f"skip|{p}|{z}|height\n"
        try:
            return gp(f"mt_find({p},{z},{effort})", timeout=60)
        except subprocess.TimeoutExpired:
            return f"skip|{p}|{z}|timeout\n"

    with ThreadPoolExecutor(workers) as pool, (out/"starts.txt").open("x") as stream:
        for chunk in pool.map(search, read_seeds(seeds)):
            stream.write(chunk)
            stream.flush()


def covers(out, workers, ranks, height):
    rows = [line.split("|") for line in ranks.read_text().splitlines()]
    known = {(int(r[1]), Fraction(r[2])) for r in rows if r[0] == "start"}
    jobs = [(int(r[1]), Fraction(r[2])) for r in rows if r[0] == "rank" and int(r[4]) > 0]
    def search(item):
        p, z = item
        return gp(f"mt_cover({p},{z},{height})")
    with ThreadPoolExecutor(workers) as pool, (out/"covers.txt").open("x") as stream:
        for chunk in pool.map(search, [item for item in jobs if item not in known]):
            stream.write(chunk)
            stream.flush()


def coefficient(z, index, modulus):
    """Given a verified seed, return u, A, H (NOT a matched start point).

    The auxiliary x-coordinate is normalized by d. Work entirely on X:Z.
    Nonunits are errors; a proper gcd can instead be used by an ECM caller.
    """
    if index < 1 or index % 2 == 0 or modulus < 5 or modulus % 2 == 0:
        raise ValueError("positive odd index and odd modulus >=5 required")
    n = modulus

    def inv(v):
        g = gcd(v, n)
        if g != 1:
            raise ArithmeticError("nonunit", g)
        return pow(v, -1, n)

    def double(point):
        x, y = point
        a = (x*x + 3*y*y) % n
        b = (4*x*y) % n
        return a*a % n, b*((x-y)*(x+3*y) % n) % n

    z0 = z.numerator * inv(z.denominator) % n
    x0 = 3*z0*z0 % n
    low = (x0, 1)
    high = double(low)
    for bit in bin(index)[3:]:
        x, y = low
        r, s = high
        a, b = (x*r+3*y*s) % n, (x*s-y*r) % n
        mid = (a*a % n, x0*(b*b % n) % n)
        low, high = (double(low), mid) if bit == "0" else (mid, double(high))
    u = low[0] * inv(3*low[1]) % n
    h = (1-u)*(3*u+1) % n
    a = (-2+64*pow(u, 3, n)*inv((u-1)**2 * h)) % n
    g = gcd(a*a-4, n)
    if g != 1:
        raise ArithmeticError("singular model", g)
    return u, a, h


def trial(p, limit):
    for k in range(1, limit+1):
        q = 2*p*k+1
        if q % 8 in (1, 7) and pow(2, p, q) == 1:
            if all(q % i for i in range(3, isqrt(q)+1, 2)):
                yield q


def validate(out, workers, seeds, limit):
    items = list(read_seeds(seeds))
    checks = [gp("mt_symbolic()")]
    with ThreadPoolExecutor(workers) as pool:
        chunks = pool.map(gp, [f"mt_exact({p},{z},4)" for p, z in items])
        with (out/"exact.txt").open("x") as stream:
            for chunk in chunks:
                stream.write(chunk)
                for row in chunk.splitlines():
                    _, p, z, index, u, a = row.split("|")
                    n = 2**int(p)-1
                    def reduce_mod(s):
                        r = Fraction(s)
                        return r.numerator * pow(r.denominator, -1, n) % n
                    if coefficient(Fraction(z), int(index), n)[:2] != (reduce_mod(u), reduce_mod(a)):
                        raise ValueError("full modulus mismatch")
        primes = sorted({p for p, _ in items})
        factors = {p: list(trial(p, limit)) for p in primes}
        cmds = [f"mt_real({p},{z},{q},32)" for p, z in items for q in factors[p]]
        rows = "".join(pool.map(gp, cmds))
    (out/"real.txt").write_text(rows)
    counts = Counter()
    seen = set()
    cardinalities = set()
    for row in rows.splitlines():
        fields = row.split("|")
        if fields[0] == "bad":
            counts["bad"] += 1
            continue
        _, p, z, q, index, a, n, sign, m, r = fields
        p, q, index, a, n, sign, m, r = map(int, (p, q, index, a, n, sign, m, r))
        _, a0, h = coefficient(Fraction(z), index, q)
        legendre = pow(2*(5+2*a)*h, (q-1)//2, q)
        if a != a0 or legendre != sign % q or n % 24 or m % r:
            raise ValueError(f"real factor mismatch: {row}")
        seen.add((p, q, 256*pow(a*a-3, 3, q)*pow(a*a-4, -1, q) % q))
        cardinalities.add((p, q, n))
        counts["valid"] += 1
        counts[f"q%24={q%24}, sign={sign}"] += 1
        counts["Kummer order divisible by 24"] += int(m % 24 == 0)
    checks.append(f"seeds={len(items)} full comparisons={4*len(items)} limit={limit} "
                  f"p with factors={sum(bool(v) for v in factors.values())} "
                  f"factors={sum(map(len,factors.values()))} panels={len(cmds)} "
                  f"distinct (p,q,j)={len(seen)} distinct (p,q,matched order)={len(cardinalities)}")
    checks.extend(f"{k}: {v}" for k, v in sorted(counts.items()))
    (out/"checks.txt").write_text("\n".join(checks)+"\n")
    print("\n".join(checks))


def compare(out, workers, seeds):
    selected = {}
    for p, z in read_seeds(seeds):
        if p not in selected or max(z.as_integer_ratio()) < max(selected[p].as_integer_ratio()):
            selected[p] = z
    with ThreadPoolExecutor(workers) as pool:
        raw = "".join(pool.map(gp, [f"mt_panel({p},{z},2)" for p, z in selected.items()]))
    (out/"panel.csv").write_text("p,q,index,sign,n,r,hit,am_n,am_r,am_hit\n"+raw)
    pairs = [list(map(int, line.split(","))) for line in raw.splitlines()]
    scalar = 48*lcm(*range(1, 4097))
    def status(order):
        z = order//gcd(order, scalar)
        if z == 1:
            return 2
        return int(4096 < z <= 409600 and all(z % i for i in range(2, isqrt(z)+1)))
    if len(pairs) != len(selected)*256 or len(set(r[1] for r in pairs)) != len(pairs):
        raise ValueError("duplicate or missing primes")
    for p,q,idx,sign,n,r,h,na,ra,ha in pairs:
        _, a, coef = coefficient(selected[p],idx,q)
        if (pow(2*(5+2*a)*coef,(q-1)//2,q) != sign%q or q%(2*p) != 1
                or (n if sign == 1 else 2*q+2-n)%24 or na%16 or n%r or na%ra
                or (status(r),status(ra)) != (h,ha)):
            raise ValueError("panel verification failed")
    lines = []
    for label, rows in [("all",pairs), ("same",[r for r in pairs if r[3]==1]),
                        ("twist",[r for r in pairs if r[3]==-1])]:
        lines.append(f"{label} N={len(rows)} S1={sum(r[6]==2 for r in rows)} "
                     f"S12={sum(r[6]>0 for r in rows)} AM12={sum(r[9]>0 for r in rows)}")
    delta = [100*mean(int(r[6]>0)-int(r[9]>0) for r in pairs if r[0]==p) for p in selected]
    lines.append(f"mean pp={mean(delta):.5f} 95% halfwidth pp={1.96*stdev(delta)/len(delta)**0.5:.5f}")
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


def replay(out, seeds, starts_file):
    # Reductions at two fixed good primes suffice to distinguish different
    # rational j's. Mazur's torsion list has exponent dividing 27720.
    witness = {}
    lines = []
    for p, z in read_seeds(seeds):
        for index in range(1, 64, 2):
            js = []
            non_torsion = False
            for q in (1000000007, 1000000009):
                _, a, _ = coefficient(z, index, q)
                if (2*a+5) % q == 0:
                    raise ValueError("bad twist reduction")
                js.append(256*pow(a*a-3, 3, q)*pow(a*a-4, -1, q) % q)
                if ladder(27720, 2, (a+2)*pow(4, -1, q) % q, q):
                    non_torsion = True
            if not non_torsion:
                raise ValueError(f"no infinite order certificate {p} {z} {index}")
            key = tuple(js)
            if key in witness:
                lines.append(f"collision {witness[key]} and {(p,z,index)}")
            witness[key] = (p,z,index)
    lines.append(f"distinct j certificates={len(witness)}")

    def check(p, z, idx, x, bound, extra, expected):
        n = 2**p-1
        a = coefficient(z, idx, n)[1]
        x0 = x.numerator*pow(x.denominator, -1, n) % n
        if gcd(x0*(x0*x0+a*x0+1), n) != 1:
            raise ValueError("degenerate start")
        k = 48*lcm(*range(1, bound+1))*extra
        g = gcd(n, ladder(k, x0, (a+2)*pow(4, -1, n) % n, n))
        if g != expected:
            raise ValueError(f"unexpected gcd on M{p}")
        lines.append(f"M{p} z={z} index={idx} x={x} B1={bound} extra={extra} gcd={g}")

    for idx, bound, expected in [(3,73,470791), (5,11,10463), (9,11,10463), (5,32,437866087)]:
        check(5231, Fraction(7,103), idx, Fraction(2), bound, 1, expected)
    known = {15889: (127,318559,970976791), 18313: (5,42727,30765841)}
    for row in starts_file.read_text().splitlines():
        if not row.startswith("start|"):
            continue
        _, p, z, _, a, x = row.split("|")
        p, z = int(p), Fraction(z)
        n = 2**p-1
        if (coefficient(z, 1, n)[1]*Fraction(a).denominator-Fraction(a).numerator) % n:
            raise ValueError("Tate model mismatch")
        if p in known:
            b, extra, factor = known.pop(p)
            check(p, z, 1, Fraction(x), b, 1, 1)
            check(p, z, 1, Fraction(x), b, extra, factor)
    if known:
        raise ValueError("missing replay curve")
    (out/"replay.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


def matched_panel(out, workers, starts):
    cases = {}
    for row in starts.read_text().splitlines():
        if row.startswith("start|"):
            _, p, z, _, _, x = row.split("|")
            cases[int(p)] = Fraction(z), Fraction(x)
    with ThreadPoolExecutor(workers) as pool:
        raw = "".join(pool.map(gp, [f"mt_panel({p},{z},32,{x})" for p,(z,x) in cases.items()]))
    (out/"matched.csv").write_text("p,q,index,sign,n,r,hit,am_n,am_r,am_hit,matched_r,matched_hit\n"+raw)
    scalar = 48*lcm(*range(1, 4097))
    pairs = [list(map(int, line.split(","))) for line in raw.splitlines()]
    if len(pairs) != len(cases)*4096 or len(set(r[1] for r in pairs)) != len(pairs):
        raise ValueError("duplicate or missing primes")
    for p,q,idx,sign,n,r,h,na,ra,ha,rm,hm in pairs:
        z, x = cases[p]
        _, a, coef = coefficient(z,idx,q)
        v = x.numerator*pow(x.denominator,-1,q)%q
        nm = n if sign == 1 else 2*(q+1)-n
        if (pow(v*(v*v+a*v+1)*coef,(q-1)//2,q) != 1 or nm%24
                or q%(2*p)!=1 or q%24 not in (1,7,17,23) or na%16):
            raise ValueError("bad matched sample")
        for group,order,hit in ((n,r,h),(na,ra,ha),(nm,rm,hm)):
            left = order//gcd(order,scalar)
            s2 = 4096 < left <= 409600 and all(left%i for i in range(2,isqrt(left)+1))
            if group%order or hit != (2 if left==1 else int(s2)):
                raise ValueError("inconsistent hits")
    lines = ["p n matched am X2 diff_pp halfwidth_pp"]
    for p in [*cases,0]:
        rows = [r for r in pairs if not p or r[0]==p]
        counts = [sum(r[i]>0 for r in rows) for i in (11,9,6)]
        delta = [100*(int(r[11]>0)-int(r[9]>0)) for r in rows]
        lines.append(f"{p} {len(rows)} {counts} {mean(delta):.4f} {1.96*stdev(delta)/len(rows)**0.5:.4f}")
    (out/"summary.txt").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new evidence directory")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--height", type=int, default=100000)
    parser.add_argument("--effort", type=int, default=3)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--starts", type=Path, help="search target curves from a seeds.txt file")
    modes.add_argument("--covers", type=Path, help="try 2-covers on unresolved starts.txt records")
    modes.add_argument("--validate", type=Path, help="verify the modular generator from seeds.txt")
    modes.add_argument("--compare", type=Path, help="compare X=2 with AM using seeds.txt")
    modes.add_argument("--replay", nargs=2, type=Path, metavar=("SEEDS", "STARTS"))
    modes.add_argument("--matched", type=Path, help="compare explicit Tate points with AM and X=2")
    parser.add_argument("--tf-limit", type=int, default=200000)
    args = parser.parse_args()
    if min(args.workers, args.height) < 1 or args.effort < 0:
        parser.error("workers and height must be positive, effort nonnegative")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.matched:
        matched_panel(args.output, args.workers, args.matched)
    elif args.replay:
        replay(args.output, *args.replay)
    elif args.compare:
        compare(args.output, args.workers, args.compare)
    elif args.validate:
        # Exact seventh multiples can have coefficients of over 5000 digits.
        if hasattr(sys, "set_int_max_str_digits"):
            sys.set_int_max_str_digits(20000)
        validate(args.output, args.workers, args.validate, args.tf_limit)
    elif args.covers:
        covers(args.output, args.workers, args.covers, args.height)
    elif args.starts:
        starts(args.output, args.workers, args.starts, args.height, args.effort)
    else:
        survey(args.output, args.workers, args.height, args.effort)


if __name__ == "__main__":
    main()
