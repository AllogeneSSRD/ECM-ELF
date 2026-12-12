"""Compare EDS-GW builds on identical saved curves, with optional cold Auto B2 forecasts."""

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


def measure(exe, save, b2, threads, memory, affinity, folder, forecast):
    folder.mkdir()
    config = folder / "ecm.toml"
    text = f"""config_version=4
[shared]
worktodo_file="worktodo.txt"
finished_file="finished.txt"
log_file=""
cpu_affinity={json.dumps(affinity)}
tune_file="empty.toml"
[stage2]
stage2_save_dir="."
stage2_results_file="result.jsonl"
cpu_backend="eds-gw"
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
        (folder / "worktodo.txt").write_text('ECMSTAGE2N="point.save",0,0,1\n')
        cmd += ["--once", "--gui-events"]
    else:
        cmd += ["--save", save, "--b2", str(b2), "--curves", "1", "--results", "result.jsonl"]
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
    if row["b2"] != b2 or engine["backend"] != "eds-gw" or engine["planned-bytes"] > memory * 2**20:
        raise ValueError(f"unexpected execution plan in {folder}")
    result = dict(folder=folder.name, status=row["status"], factors=sorted(row.get("factors", [])),
                  sigma=row["Edwards"]["sigma"], b1=row["b1"], b2=b2, d=row["d"],
                  peak_ws=peak or None, **engine)
    if forecast:
        choice = next(line for line in log.read_text(errors="replace").splitlines() if "cpu-auto-b2:" in line)
        fields = dict(re.findall(r"([\w-]+)=(\S+)", choice))
        if (int(fields["D"]), int(fields["L"])) != (row["d"], engine["polymult-length"]):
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
    args = p.parse_args()
    if args.pairs < 1:
        p.error("at least one pair is required")
    out = args.output.resolve()
    builds = [path.resolve(strict=True) for path in (args.base, args.candidate)]
    cases = [(Path(path).resolve(strict=True), int(b), int(t), int(m)) for path, b, t, m in args.case]
    out.mkdir(parents=True)
    meta = dict(builds=[(str(f), digest(f), digest(f.with_name("gwnum.dll"))) for f in builds],
                cases=[(str(s), digest(s), b, t, m) for s, b, t, m in cases],
                affinity=args.affinity, pairs=args.pairs, forecast=args.forecast)
    (out / "inputs.json").write_text(json.dumps(meta, indent=2))
    results = [[] for case in cases]
    with (out / "samples.jsonl").open("w") as samples:
        for i in range(args.pairs):
            for j, case in enumerate(cases):
                pair = {}
                for v in ((0, 1) if (i+j) % 2 == 0 else (1, 0)):
                    row = measure(builds[v], *case, args.affinity, out / f"case{j}_pair{i}_v{v}", args.forecast)
                    pair[v] = row
                    print(json.dumps(dict(pair=i, case=j, build=v, **row)), file=samples, flush=True)
                if any(pair[0][k] != pair[1][k] for k in ("status", "factors", "sigma", "b1", "b2")):
                    raise ValueError(f"curve result differs in case {j}, pair {i}")
                results[j].append(pair)
    for j, rows in enumerate(results):
        for v in (0, 1):
            summary = {k: median(r[v][k] for r in rows) for k in ("seconds", "planned-bytes", "mulmods", "seed-mulmods")}
            if all(r[v]["peak_ws"] for r in rows):
                summary["peak_ws"] = median(r[v]["peak_ws"] for r in rows)
            if args.forecast:
                summary["median_ape"] = median(abs(r[v]["forecast"]/r[v]["seconds"]-1) for r in rows)
            print(j, v, json.dumps(summary))
        print(j, "median_speedup", median(r[0]["seconds"]/r[1]["seconds"] for r in rows))


if __name__ == "__main__":
    main()
