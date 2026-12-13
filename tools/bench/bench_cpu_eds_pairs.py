"""Compare CPU Stage2 builds or tune matrices on identical saved curves, optionally forecasting Auto B2."""

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import time


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(exe, save, b2, threads, memory, affinity, folder, forecast, exponent, factors,
            backend="eds-gw", profile=None, plan=None):
    folder.mkdir()
    config = folder / "ecm.toml"
    if profile is not None:
        shutil.copyfile(profile, folder / "local.toml")
    text = f"""config_version=4
[shared]
worktodo_file="worktodo.txt"
finished_file="finished.txt"
log_file=""
cpu_affinity={json.dumps(affinity)}
tune_file="local.toml"
[stage2]
stage2_save_dir="."
stage2_results_file="result.jsonl"
cpu_backend="{backend}"
cpu_memory_mib={memory}
b2_round_chain=false
tune_runtime_enabled=false
"""
    cmd = [exe, "stage2", "--target", "cpu", "--config", config, "--threads", str(threads)]
    if forecast:
        # Force one endpoint through the real queue planner without training
        # it on previous timings. Always operate on an isolated save copy.
        text += f"auto_min_b2={b2}\nauto_max_b2={b2}\n"
        shutil.copyfile(save, folder / "point.save")
        task = 'ECMSTAGE2N="point.save",0,0,1'
        if exponent:
            task = f'ECMSTAGE2PART=1,2,{exponent},-1,"point.save",0,0,1'
            if factors:
                task += f',"{",".join(factors)}"'
        (folder / "worktodo.txt").write_text(task + "\n", encoding="ascii")
        cmd += ["--once", "--gui-events"]
    else:
        cmd += ["--save", save, "--b2", str(b2), "--curves", "1", "--results", "result.jsonl"]
        if exponent:
            cmd += ["--exponent", str(exponent)]
            for factor in factors:
                cmd += ["--known-factor", factor]
    if plan:
        cmd += ["--d", str(plan[0]), "--eds-length", str(plan[1])]
    config.write_text(text, encoding="utf-8")
    log = folder / "run.log"
    peak = 0
    with log.open("wb") as output:
        with subprocess.Popen(cmd, cwd=folder, stdout=output, stderr=subprocess.STDOUT) as proc:
            if os.name == "nt":
                # PROCESS_MEMORY_COUNTERS.PeakWorkingSetSize follows two DWORDs.
                # Poll the OS high-water mark. The final poll can miss a late peak.
                class Counters(ct.Structure):
                    _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32), ("sizes", ct.c_size_t * 8)]
                counters = Counters()
                counters.size = ct.sizeof(counters)
                while proc.poll() is None:
                    if ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(proc._handle), ct.byref(counters), counters.size):
                        peak = max(peak, counters.sizes[0])
                    time.sleep(.005)
    if proc.returncode:
        raise RuntimeError(f"exit {proc.returncode}, see {log}")
    line, = (folder / "result.jsonl").read_bytes().splitlines()
    row = json.loads(line)
    engine = row["stage2-engine"]
    if row["status"] not in ("NF", "F") or engine["seconds"] <= 0 or row["errors"]["invariant"]:
        raise ValueError(f"unsuccessful curve in {folder}")
    if row["b2"] != b2 or engine["backend"] != backend or (
            backend == "eds-gw" and engine["planned-bytes"] > memory * 2**20):
        raise ValueError(f"unexpected execution plan in {folder}")
    if plan and (row["d"], engine["polymult-length"]) != plan:
        raise ValueError(f"requested and actual plan differ in {folder}")
    if exponent and row.get("exponent") != exponent:
        raise ValueError(f"wrong carrier in {folder}")
    result = dict(folder=folder.name, status=row["status"], factors=sorted(row.get("factors", [])),
                  sigma=row["Edwards"]["sigma"], b1=row["b1"], b2=b2, d=row["d"],
                  peak_ws=peak or None, **engine)
    log_text = log.read_text(errors="replace")
    built = re.search(r"building Theta_Z on the home window took (\d+)ms", log_text)
    if built:
        result["home_build_ms"] = int(built[1])
    home = re.search(r"EDS GWNUM home product: terms=(\d+) elapsed_ms=(\d+)", log_text)
    if home:
        result["home_terms"], result["home_product_ms"] = map(int, home.groups())
    phases = re.search(r"final shift took (\d+)ms .*? (\d+)ms, polymult (\d+)ms", log_text)
    if phases:
        blocks = re.search(r"EDS GWNUM blocks: first_ms=(\d+) steady_count=(\d+) steady_ms=(\d+) tail_ms=(\d+)", log_text)
        if blocks:
            result.update(zip(("first_ms", "steady_count", "steady_ms", "tail_ms"), map(int, blocks.groups())))
            if result["steady_count"]:
                terms = result["steady_count"] * (engine["polymult-length"] - engine["phi-D"] + 1)
                result["steady_ns_per_term"] = 1e6 * result["steady_ms"] / terms
        seed = re.search(r"EDS GWNUM table seed: skipped=(\d+) rows=(\d+) saved=([01])", log_text)
        if seed:
            result.update(zip(("skipped_terms", "seed_rows", "saved_lag"), map(int, seed.groups())))
            copied = re.search(r"table seed: .* copied=(\d+)", log_text)
            if copied:
                result["copied_inverses"] = int(copied[1])
        reduction = re.search(r"EDS GWNUM reduction: fused_terms=(\d+) product_ms=(\d+)", log_text)
        if reduction:
            result["fused_terms"], result["product_ms"] = map(int, reduction.groups())
            result["kernel_ms"] = int(phases[2]) - result["product_ms"]
            result["polymult_product_ms"] = int(phases[3]) + result["product_ms"]
        stream = re.search(r"(\d+) streamed final inversion batches", log_text)
        result["streamed_batches"] = int(stream[1]) if stream else 0
        result.update(zip(("shift_ms", "sequence_product_ms", "polymult_ms"), map(int, phases.groups())))
    if backend == "gwpoly":
        result["poly_size"] = row["poly-size"]
        phases = re.search(r"gwpoly-phases: .*? fold=([\d.]+)", log_text)
        if phases:
            result["fold_seconds"] = float(phases[1])
    overrides = re.search(r"cpu-polymult: kernel_overrides=(\d+)", log_text)
    result["kernel_overrides"] = int(overrides[1]) if overrides else 0
    if forecast:
        choice = next(line for line in log_text.splitlines() if "cpu-auto-b2:" in line)
        fields = dict(re.findall(r"([\w-]+)=(\S+)", choice))
        result["polymult_hits"] = int(fields.get("polymult_hits", 0))
        result["probe_overrides"] = int(fields.get("probe_overrides", 0))
        key, size = ("L", engine["polymult-length"]) if backend == "eds-gw" else ("P", row["poly-size"])
        if (int(fields["D"]), int(fields[key])) != (row["d"], size):
            raise ValueError(f"forecast and execution differ in {folder}")
        result["forecast"] = float(fields["stage2_seconds"])
        result["probe"] = float(fields["component_probe_seconds"])
        result["source"] = fields["stage2_source"]
        if result["source"] != "component-probe" or result["forecast"] <= 0:
            raise ValueError(f"missing cold estimate in {folder}")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--candidate", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--case", action="append", required=True, nargs=4, metavar=("SAVE", "B2", "THREADS", "MIB"))
    p.add_argument("--affinity", default="auto")
    p.add_argument("--pairs", type=int, default=5)
    p.add_argument("--forecast", action="store_true")
    p.add_argument("--backend", choices=("eds-gw", "gwpoly"), default="eds-gw")
    p.add_argument("--base-tune", type=Path, help="Optional isolated baseline tune file")
    p.add_argument("--candidate-tune", type=Path, help="Optional isolated candidate tune file")
    p.add_argument("--exponent", type=int, help="Mersenne carrier exponent shared by all cases")
    p.add_argument("--known-factor", action="append", default=[], help="Known factor of the carrier (repeatable)")
    p.add_argument("--base-plan", help="Pin D:L on the baseline, direct EDS-GW runs only")
    p.add_argument("--candidate-plan", help="Pin D:L on the candidate, direct EDS-GW runs only")
    args = p.parse_args()
    plans = []
    for spec in (args.base_plan, args.candidate_plan):
        if spec is not None and (args.forecast or args.backend != "eds-gw" or not re.fullmatch("[1-9][0-9]*:[1-9][0-9]*", spec)):
            p.error("fixed plans require D:L, --backend eds-gw and no --forecast")
        plans.append(tuple(map(int, spec.split(":"))) if spec else None)
    if args.known_factor and not args.exponent:
        p.error("--known-factor requires --exponent")
    if args.exponent is not None and args.exponent < 2:
        p.error("--exponent must be at least 2")
    if any(not re.fullmatch("[0-9]+", f) or int(f) < 2 for f in args.known_factor):
        p.error("--known-factor expects an integer greater than 1")
    if args.pairs < 1:
        p.error("at least one pair is required")
    out = args.output.resolve()
    builds = [path.resolve(strict=True) for path in (args.base, args.candidate)]
    profiles = [path.resolve(strict=True) if path else None for path in (args.base_tune, args.candidate_tune)]
    cases = [(Path(path).resolve(strict=True), int(b), int(t), int(m)) for path, b, t, m in args.case]
    out.mkdir(parents=True)
    meta = dict(builds=[(str(f), digest(f), digest(f.with_name("gwnum.dll"))) for f in builds],
                cases=[(str(s), digest(s), b, t, m) for s, b, t, m in cases],
                affinity=args.affinity, plans=plans, pairs=args.pairs, forecast=args.forecast, backend=args.backend,
                profiles=[(str(f), digest(f)) if f else None for f in profiles],
                exponent=args.exponent, known_factors=args.known_factor)
    (out / "inputs.json").write_text(json.dumps(meta, indent=2))
    results = [[] for case in cases]
    with (out / "samples.jsonl").open("w") as samples:
        for i in range(args.pairs):
            for j, case in enumerate(cases):
                pair = {}
                for v in ((0, 1) if (i+j) % 2 == 0 else (1, 0)):
                    row = measure(builds[v], *case, args.affinity, out / f"case{j}_pair{i}_v{v}",
                                  args.forecast, args.exponent, args.known_factor, args.backend, profiles[v], plans[v])
                    pair[v] = row
                    print(json.dumps(dict(pair=i, case=j, build=v, **row)), file=samples, flush=True)
                if any(pair[0][k] != pair[1][k] for k in ("status", "factors", "sigma", "b1", "b2")):
                    raise ValueError(f"curve result differs in case {j}, pair {i}")
                results[j].append(pair)
    for j, rows in enumerate(results):
        for v in (0, 1):
            keys = ("planned-bytes", "mulmods", "seed-mulmods") if args.backend == "eds-gw" else ("poly_size",)
            summary = {k: median(r[v][k] for r in rows) for k in ("seconds", "kernel_overrides", *keys)}
            if all(r[v]["peak_ws"] for r in rows):
                summary["peak_ws"] = median(r[v]["peak_ws"] for r in rows)
            if args.forecast:
                summary["median_ape"] = median(abs(r[v]["forecast"]/r[v]["seconds"]-1) for r in rows)
            print(j, v, json.dumps(summary))
        print(j, "median_speedup", median(r[0]["seconds"]/r[1]["seconds"] for r in rows))


if __name__ == "__main__":
    main()
