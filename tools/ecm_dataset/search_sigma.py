"""Parallel, read-only ECM sigma search for known factors and production results."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import secrets
import sqlite3
import subprocess
import sys
import threading
import time

from dataset import ROOT, B2_RATIO, bounds, gp_path, product
from sigma_inputs import MODELS, inputs


class GP:
    """One synchronous request at a time, one GP process per worker."""
    def __init__(self, args):
        self.timeout = args.timeout
        self.proc = subprocess.Popen(
            [str(args.gp), "-fq", "-s", args.stack], cwd=ROOT / "tools/ecm_prob",
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            self.version = self.call("version()", prefix=(
                'default(nbthreads,1);default(factor_proven,1);'
                'read("../ecm_dataset/search_sigma.gp");'))
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        self.proc.stdin.close()
        self.proc.stdout.close()

    def call(self, expr, prefix=""):
        command = f'{prefix}iferr(print("OK|",{expr}),err,print("ERROR|",err))\n'
        timer = threading.Timer(self.timeout, self.proc.kill)
        timer.daemon = True
        timer.start()
        try:
            self.proc.stdin.write(command.encode("ascii"))
            self.proc.stdin.flush()
            line = self.proc.stdout.readline().decode(errors="replace").strip()
        finally:
            timer.cancel()
        if not line.startswith("OK|"):
            raise RuntimeError(line[:500] or f"GP stopped or reached {self.timeout}s batch timeout")
        return json.loads(line[3:])

    def factor(self, n):
        parts = self.call(f"ss_parts({n})")
        if product(parts) != n or not all(p > 1 and e > 0 for p, e in parts):
            raise ValueError("invalid factor decomposition")
        return [p for p, _ in parts]

    def scan(self, p, model, sigmas, multiplier, verify=False, sieve=None):
        f = MODELS[model][0]
        extra = ""
        if sieve:
            b1, b2 = sieve
            if getattr(self, "lcm_bound", None) != b1:
                self.call(f"logint(ss_scalar=ss_lcm({b1}),2)")
                self.lcm_bound = b1
            extra = f",ss_scalar*{multiplier},{b2 if b2 > b1 else 0}"
        rows = self.call(f"apply(s->ss_order({p},{f},s,{int(verify)}{extra}),{sigmas})")
        if [row[0] for row in rows] != sigmas:
            raise ValueError("GP returned an incomplete batch")
        return reduce_rows(p, multiplier, rows, sieve)


def pareto(rows):
    """Ascending B1, strictly decreasing B2. Resolve ties by smallest sigma."""
    out = []
    for row in sorted(rows, key=lambda r: (r["b1"], r["b2"], r["sigma"])):
        if not out or row["b2"] < out[-1]["b2"]:
            out.append(row)
    return out


def reduce_rows(p, multiplier, rows, sieve=None):
    candidates = []
    degenerate = screened = 0
    for row in rows:
        if len(row) == 1:
            degenerate += 1
            continue
        if sieve and len(row) == 2 and row[1] == 0:
            screened += 1
            continue
        sigma, n, r, parts = row
        if r < 1 or n % r or (n-p-1)**2 > 4*p or product(parts) != n:
            raise ValueError(f"invalid group or point order at sigma={sigma}")
        # Derive ord(P) and ord([multiplier]P) factorizations from #E.
        point, effective = [], []
        left, extra = r, multiplier
        for q, e in parts:
            if q < 2 or e < 1:
                raise ValueError("invalid group factor")
            a = 0
            while left % q == 0:
                a += 1
                left //= q
            if a > e:
                raise ValueError("point factor exceeds group factor")
            if a:
                point.append((q, a))
                while a and extra % q == 0:
                    extra //= q
                    a -= 1
                if a:
                    effective.append((q, a))
        if left != 1 or product(effective) != r//math.gcd(r, multiplier):
            raise ValueError("invalid point factorization")
        minimum, pairs = bounds(effective)
        for b1, b2 in pairs:
            if sieve and (b1 > sieve[0] or b2 > sieve[1]):
                continue
            candidates.append(dict(sigma=sigma, b1=b1, b2=b2, stage1_min_b1=minimum,
                                   group_order=n, point_order=r, group_parts=parts,
                                   point_parts=list(map(list, point))))
    return dict(count=len(rows), degenerate=degenerate, screened=screened, frontier=pareto(candidates))


def interval(text):
    try:
        a, b = map(int, text.split(":"))
        if 1 <= a <= b < 2**64:
            return a, b
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected an inclusive positive FIRST:LAST range")


def stream(start, stop, count, seed):
    if count is None:
        yield from range(start, stop+1)
        return
    # Sparse Fisher-Yates, including intervals too large for len(range(...)).
    rng = random.Random(seed)
    swaps = {}
    for last in range(stop, stop-count, -1):
        j = rng.randrange(start, last+1)
        value = swaps.get(j, j)
        swaps[j] = swaps.get(last, last)
        swaps.pop(last, None)
        yield value


def targets(args, gp):
    raw = inputs(args)
    factors = {}
    cases = {}
    for n, source, sigma, exponent in sorted(raw, key=lambda t: (t[0], t[1], t[2] or 0, t[3])):
        if n < 2:
            raise ValueError("a factor must exceed 1")
        if n not in factors:
            factors[n] = gp.factor(n)
        model = source if args.model == "auto" else args.model
        for p in factors[n]:
            if p <= 3:
                print(f"skipping unsupported small component {p}", file=sys.stderr)
                continue
            case = cases.setdefault((p, model), dict(prime=p, model=model, exponents=set(), baseline=set()))
            if exponent:
                case["exponents"].add(exponent)
            if source == model and sigma is not None:
                case["baseline"].add(sigma)
    if not cases:
        raise ValueError("no prime factors > 3")
    for (p, model), c in cases.items():
        c["baseline"] = sorted(c["baseline"])
        c["exponents"] = sorted(c["exponents"])
        _, lo, hi = MODELS[model]
        a, b = args.sigma_range or (lo, hi)
        if not lo <= a <= b <= hi or (args.random and args.random > b-a+1):
            raise ValueError(f"{model}: use sigmas in {lo}..{hi} and sample at most the interval size")
        c.update(first=a, last=b, multiplier=48 if model == "am" else args.lcm)
    return list(cases.values())


def plan_batches(cases, args):
    total = 0
    for c in cases:
        c["trials"] = args.random or c["last"] - c["first"] + 1
        total += c["trials"]
    # Keep partitions independent of worker count so a resume can change it.
    target = 48
    for c in cases:
        bits = c["prime"].bit_length()
        size = 256 if bits <= 64 else 32 if bits <= 100 else 4 if bits <= 160 else 1
        if args.sieve:
            size = max(1, min(max(size, 64), 50000 // (args.max_b1 + math.isqrt(args.max_b2))))
        c["batch_size"] = args.batch_size or min(size, (total+target-1)//target)
    return total


def batches(cases, args, stats):
    for index, c in enumerate(cases):
        step = c["batch_size"]
        if stats[index]["baseline"]["count"] < len(c["baseline"]):
            for i in range(0, len(c["baseline"]), step):
                yield index, "baseline", i, c["baseline"][i:i+step]
        if stats[index]["search"]["count"] == c["trials"]:
            continue
        sigmas = stream(c["first"], c["last"], args.random, args.seed)
        for i in range(0, c["trials"], step):
            yield index, "search", i, [next(sigmas) for _ in range(min(step, c["trials"]-i))]


def run_parallel(args, pool, cases, db, stats, total, start):
    workers = ThreadPoolExecutor(max_workers=len(pool))
    pending = {}
    free = pool.copy()
    last = start
    try:
        jobs = batches(cases, args, stats)
        finished = False
        while pending or not finished:
            while free and not finished:
                task = next(jobs, None)
                if task is None:
                    finished = True
                    break
                index, kind, offset, sigmas = task
                key = f"{index}/{kind}/{offset}"
                if args.resume and db.execute("SELECT 1 FROM batches WHERE id=?", (key,)).fetchone():
                    continue
                case = cases[index]
                gp = free.pop()
                future = workers.submit(gp.scan, case["prime"], case["model"], sigmas, case["multiplier"],
                                        sieve=args.sieve if kind == "search" else None)
                pending[future] = (gp, key, index, kind)
            if not pending:
                continue
            done, _ = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
            for job in done:
                gp, key, index, kind = pending.pop(job)
                free.append(gp)
                try:
                    result = job.result()
                except Exception as exc:
                    raise RuntimeError(f"batch {key}: {exc}") from exc
                db.execute("INSERT INTO batches VALUES (?,?)", (key, json.dumps(result)))
                merge(stats[index][kind], result)
            if done:
                db.commit()
            now = time.monotonic()
            if now-last >= 5:
                scanned = sum(s["search"]["count"] for s in stats)
                print(f"progress {scanned}/{total} elapsed={now-start:.1f}s", file=sys.stderr, flush=True)
                last = now
    finally:
        if pending:
            for gp, *_ in pending.values():
                gp.proc.kill()
        workers.shutdown(wait=True, cancel_futures=True)


def merge(target, result):
    target["count"] += result["count"]
    target["degenerate"] += result["degenerate"]
    target["screened"] += result["screened"]
    target["frontier"] = pareto(target["frontier"]+result["frontier"])


def checkpoint(db, cases, args, gp_version):
    db.execute("CREATE TABLE IF NOT EXISTS config (value TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS batches (id TEXT PRIMARY KEY, result TEXT)")
    old = db.execute("SELECT value FROM config").fetchone()
    if bool(old) != args.resume:
        raise ValueError("missing or inconsistent checkpoint metadata")
    if args.seed is None:
        args.seed = json.loads(old[0])["seed"] if old else secrets.randbits(64)
    sources = [Path(__file__), Path(__file__).with_suffix(".gp"),
               Path(__file__).with_name("dataset.py"), Path(__file__).with_name("sigma_inputs.py"),
               ROOT/"tools/ecm_prob/pari_sweep.gp", ROOT/"tools/ecm_prob/friendly_curves.gp",
               ROOT/"tools/ecm_report/result_format.py"]
    config = dict(cases=cases, random=args.random, seed=args.seed, sieve=args.sieve,
                  gp_version=gp_version, python_version=list(sys.version_info[:2]),
                  sources={s.name: hashlib.sha256(s.read_bytes()).hexdigest() for s in sources})
    if old:
        if json.loads(old[0]) != config:
            raise ValueError("checkpoint inputs, seed, batch size, version or code differ")
    else:
        db.execute("INSERT INTO config VALUES (?)", (json.dumps(config),))
        db.commit()
    stats = [{k: dict(count=0, degenerate=0, screened=0, frontier=[]) for k in ("search", "baseline")} for _ in cases]
    for key, body in db.execute("SELECT id,result FROM batches"):
        i, kind, _ = key.split("/")
        merge(stats[int(i)][kind], json.loads(body))
    return stats


def dominates(candidate, baseline):
    a, b = int(candidate["b1"]), int(candidate["b2"])
    x, y = int(baseline["b1"]), int(baseline["b2"])
    return a <= x and b <= y and (a, b) != (x, y)


def describe(row):
    return f"sigma={row['sigma']} B1={row['b1']} B2={row['b2']}" if row else "none"


def publish(args, gp, cases, stats, start, workers, fresh):
    summary = dict(seed=str(args.seed), random=args.random, batch_size=args.batch_size,
                   gp_version=gp.version, workers=workers, weight=args.weight, sieve=bool(args.sieve),
                   max_b1=args.max_b1, max_b2=args.max_b2, new_search_curves=fresh, cases=[])
    records = []
    for c, stat in zip(cases, stats):
        prime, model = c["prime"], c["model"]
        identity = dict(prime=str(prime), model=model, curve="ed" if model == "am" else "mont",
                        param=None if model == "am" else MODELS[model][0], multiplier=c["multiplier"])
        info = dict(**identity, exponents=c["exponents"], first=str(c["first"]), last=str(c["last"]),
                    batch_size=c["batch_size"],
                    baseline_sigmas=list(map(str, c["baseline"])))
        verified = {}
        for kind in ("baseline", "search"):
            part = stat[kind]
            expected = len(c["baseline"]) if kind == "baseline" else c["trials"]
            if part["count"] != expected:
                raise ValueError("incomplete search")
            ranked = []
            for row in part["frontier"]:
                sigma = row["sigma"]
                if sigma not in verified:
                    verified[sigma] = gp.scan(prime, model, [sigma], c["multiplier"], True)["frontier"]
                if row not in verified[sigma]:
                    raise ValueError(f"verification failed for {prime} {model} {sigma}")
                b1, b2 = row["b1"], row["b2"]
                eligible = ((args.max_b1 is None or b1 <= args.max_b1) and
                            (args.max_b2 is None or b2 <= args.max_b2))
                score = args.weight*b1 + max(b1, b2)
                out = dict(**identity, source=kind, eligible=eligible, score=str(score))
                for k, v in row.items():
                    out[k] = [[str(q), e] for q, e in v] if k.endswith("_parts") else str(v)
                ranked.append(out)
            ranked.sort(key=lambda x: (int(x["score"]), int(x["b1"]), int(x["sigma"])))
            records.extend(ranked)
            info[kind] = dict(count=part["count"], degenerate=part["degenerate"],
                              screened=part["screened"], frontier=ranked,
                              best=next((r for r in ranked if r["eligible"]), None))
        best = info["search"]["best"]
        baseline = info["baseline"]
        old = baseline["best"] or next(iter(baseline["frontier"]), None)
        info["comparison_baseline"] = old
        info["score_improved"] = (int(best["score"]) < int(old["score"]) if old and best else None)
        improved = next((r for r in info["search"]["frontier"]
                         if old and r["eligible"] and dominates(r, old)), None)
        info["dominant_improvement"] = improved
        summary["cases"].append(info)
        outside = " (outside limits)" if old and not old["eligible"] else ""
        print(f"{prime} {model} search {describe(best)} | baseline {describe(old)}{outside}")
        if args.sieve:
            print(f"    skipped order calculation for {info['search']['screened']} trials")
        if old:
            print(f"    B1/B2 dominance over baseline: {describe(improved)}")
    elapsed = time.monotonic()-start
    summary.update(seconds=elapsed, curves_per_second=fresh/elapsed)
    folder = args.output
    fields = ("prime model curve param multiplier source eligible score sigma b1 b2 stage1_min_b1 "
              "group_order point_order group_parts point_parts").split()
    with (folder/"frontier.csv.tmp").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for record in records:
            writer.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in record.items()})
    (folder/"summary.json.tmp").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    for name in ("frontier.csv", "summary.json"):
        (folder/(name+".tmp")).replace(folder/name)
    print(f"{fresh} new trials in {elapsed:.3f}s ({fresh/elapsed:.1f}/s), {folder}")


def execute(args):
    start = time.monotonic()
    args.gp = gp_path(args.gp)
    with ExitStack() as stack:
        first = stack.enter_context(closing(GP(args)))
        cases = targets(args, first)
        total = plan_batches(cases, args)
        if args.output is None:
            args.output = ROOT/"data/experiments/sigma_search"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path = args.output/"checkpoint.sqlite"
        if args.resume:
            if not path.is_file():
                raise ValueError("--resume needs an existing --output checkpoint")
        else:
            args.output.mkdir(parents=True, exist_ok=False)
        db = stack.enter_context(closing(sqlite3.connect(path)))
        stats = checkpoint(db, cases, args, first.version)
        cached = sum(s["search"]["count"] for s in stats)
        jobs = 0
        for c, s in zip(cases, stats):
            for kind, count in (("baseline", len(c["baseline"])), ("search", c["trials"])):
                jobs += (count - s[kind]["count"] + c["batch_size"] - 1) // c["batch_size"]
        workers = max(1, min(args.workers, jobs))
        sizes = sorted({c["batch_size"] for c in cases})
        args.batch_size = sizes[0] if len(sizes) == 1 else None
        print(f"output={args.output} targets={len(cases)} trials={total} cached={cached} "
              f"workers={workers} batch={sizes} seed={args.seed}", file=sys.stderr, flush=True)
        if jobs:
            # Separate cleanup stacks also close successful workers if a sibling fails to start.
            owners = [stack.enter_context(ExitStack()) for _ in range(workers-1)]
            with ThreadPoolExecutor(max_workers=workers) as startup:
                pool = [first, *startup.map(lambda owner: owner.enter_context(closing(GP(args))), owners)]
            run_parallel(args, pool, cases, db, stats, total, start)
        publish(args, first, cases, stats, start, workers, total-cached)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factor", action="append", type=int, default=[], help="known decimal factor, repeatable")
    parser.add_argument("--results", type=Path, action="append", default=[], help="result file or directory, repeatable")
    parser.add_argument("--model", choices=["auto", *MODELS], default="auto",
                        help="default: match result model, AM for --factor")
    parser.add_argument("--sigma-range", type=interval, help="inclusive FIRST:LAST")
    parser.add_argument("--random", type=int, metavar="N", help="N distinct sigmas per target, optionally within range")
    parser.add_argument("--seed", type=int, help="reproducible sampling seed")
    parser.add_argument("--lcm", type=int, choices=[1, 12], default=1, help="Montgomery only, AM always uses 48")
    parser.add_argument("--max-b1", type=int)
    parser.add_argument("--max-b2", type=int, help="0 for Stage 1 only")
    parser.add_argument("--sieve", action="store_true",
                        help="pre-screen using both bound limits, retaining only eligible search results")
    parser.add_argument("--weight", type=int, default=B2_RATIO, help="minimize weight*B1+max(B1,B2)")
    cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    parser.add_argument("--workers", type=int, default=min(12, cpus),
                        help="parallel GP processes (default: available logical CPUs, capped at 12)")
    parser.add_argument("--batch-size", type=int, help="sigmas per GP request, default adapts to factor size")
    parser.add_argument("--gp", help="gp executable, default searches PATH")
    parser.add_argument("--stack", default="64M", help="PARI stack per process")
    parser.add_argument("--timeout", type=float, default=300, help="seconds per GP batch")
    parser.add_argument("--output", type=Path, help="new output directory")
    parser.add_argument("--resume", action="store_true", help="resume matching --output or rerank cached frontier")
    args = parser.parse_args()
    if not (args.factor or args.results) or not (args.sigma_range or args.random is not None):
        parser.error("provide --factor/--results and --sigma-range/--random")
    if (args.workers < 1 or args.weight < 0 or not math.isfinite(args.timeout) or args.timeout <= 0
            or (args.batch_size is not None and args.batch_size < 1)
            or (args.random is not None and args.random < 1)
            or (args.max_b1 is not None and args.max_b1 < 2)
            or (args.max_b2 is not None and args.max_b2 < 0)):
        parser.error("invalid count, weight, limit or timeout")
    if args.sieve and (args.max_b1 is None or args.max_b2 is None):
        parser.error("--sieve requires --max-b1 and --max-b2")
    args.sieve = [args.max_b1, args.max_b2] if args.sieve else None
    try:
        execute(args)
    except KeyboardInterrupt:
        print("Interrupted. Resume committed batches with --output DIR --resume.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
