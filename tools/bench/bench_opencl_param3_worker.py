"""Compare a resident Stage1 worker with a full batch, another tune file or a previous build on identical queue items."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import time
import tomllib

from bench_opencl_param3 import OFFSETS, SIGMA, endpoints, sha


def worker(a, label, full):
    path = a.out / label
    path.mkdir()
    tune = path / "tune.toml"
    if full:
        raw = a.tune.read_text(encoding="utf-8-sig")
        table = tomllib.loads(raw)["param3"]["opencl"]
        assert table["format"] == 3
        # Preserve the original decimal precision of the derived iter/s column.
        section = raw.split("[param3.opencl]", 1)[1].split("matrix = [", 1)[1]
        header = table["matrix"][0]
        rows = []
        for line in section.splitlines():
            if line.strip() == "]":
                break
            if line.lstrip().startswith("["):
                cells = json.loads(line.strip().removesuffix(","))
                if cells != header and cells[header.index("batch")] == a.curves:
                    rows.append(line)
        if not rows:
            raise ValueError("the control needs a measured full batch")
        tune.write_text("[param3.opencl]\nformat = 3\nmatrix = [\n" + json.dumps(header) +
                        ",\n" + "\n".join(rows) + "\n]\n")
    else:
        source = a.before_tune if label == "before" and a.before_tune else a.tune
        tune.write_bytes(source.read_bytes())
    digest = sha(tune)
    config = path / "ecm.toml"
    policy = "target" if full else a.policy
    config.write_text('config_version = 4\n[shared]\nlog_file = ""\ntune_file = "tune.toml"\n'
                      'worktodo_file = "worktodo.txt"\nfinished_file = "finished.txt"\n'
                      '[stage1]\nparam = "m3"\nhardware = "gpu"\nstage1_gpu_backend = "opencl"\n'
                      f'gpu_algorithm = "param3"\nstage1_gpu_device = {a.device}\nsigma = {SIGMA}\n'
                      'handoff_mode = "off"\nexponent_cache_dir = "off"\n'
                      f'ntt_batch_policy = "{policy}"\n'
                      f'ntt_batch_penalty = {a.penalty}\nntt_batch_max_latency_factor = {0 if full else a.limit}\n')
    queue = path / "worktodo.txt"
    files = [path / f"m3_sample{i}_{a.b1}.save" for i in range(a.samples+1)]
    queue.write_text("".join(f'ECMSTAGE1=1,2,{a.bits},-{OFFSETS[a.bits]},"{file.as_posix()}",0,0,{a.curves}\n'
                             for file in files), encoding="utf8")
    binary = a.before_exe if label == "before" and a.before_exe else a.exe
    cmd = [str(binary), "stage1", "--config", str(config), "--tmp-dir", str(path),
           "--kernel-cache-dir", str(a.out / "cache"), "--kernel-cache-verbose", "--compile-verbose"]
    start = last = time.perf_counter()
    tasks = []
    with (path / "worker.log").open("wb") as log, subprocess.Popen(
            cmd, cwd=path, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
        lines = []
        for raw in proc.stdout:
            log.write(raw)
            lines.append(raw.decode("utf8", "replace"))
            if b"stage1_task_done:" not in raw:
                continue
            now = time.perf_counter()
            text = "".join(lines)
            lines.clear()
            stats, = re.findall(r"stage1_param3_timing: (.*)", text)
            fields = dict(pair.split("=") for pair in stats.split())
            iterations = a.curves * (int(fields["scalar_bits"])-1)
            assert int(fields["iterations"]) == iterations and fields["resume"] == "0"
            ips = iterations * 1e9 / int(fields["active_ns"])
            assert math.isclose(ips, float(fields["iter_per_s"]), abs_tol=.001)
            selected = list(map(int, re.findall(r"stage1_param3_batch_selection: .*? batch=(\d+)", text)))
            assert selected and (not full or selected == [a.curves]) and "PARAM3 tune hit:" in text
            builds = len(re.findall(r"OpenCL (?:clBuildProgram|cache load\+build):", text))
            first = re.search(r"stage1_param3_batch_complete: .*? active_ns=(\d+)", text)
            batch_ns = int(first[1]) if first else int(fields["active_ns"])
            tasks.append(dict(batch=selected, timing=fields, builds=builds, active_ips=ips, first_ms=batch_ns/1e6,
                              queue_ips=iterations/(now-last), seconds=now-last))
            last = now
        assert proc.wait() == 0
    log = (path / "worker.log").read_text(errors="replace")
    assert f"GPU: will use device {a.device}: " in log and a.expect in log and "self-test failed" not in log
    assert len(tasks) == len(files) and sha(tune) == digest and "ECMSTAGE1" not in queue.read_text()
    assert not list(path.glob("*.ckpt"))
    for task, file in zip(tasks, files):
        task["endpoints"] = endpoints(file, a.curves)
    result = dict(command=cmd, profile=digest, tasks=tasks, seconds=last-start,
                  median={k: statistics.median(t[k] for t in tasks[1:])
                          for k in ("active_ips", "queue_ips", "first_ms", "seconds")})
    (path / "summary.json").write_text(json.dumps(result, indent=2))
    print(label, tasks[1]["batch"], result["median"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--before-exe", type=Path,
                        help="compare the same tune file and policy against a compatible previous build")
    parser.add_argument("--before-tune", type=Path, help="use a separate measured profile for the control")
    parser.add_argument("--tune", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--expect", required=True)
    parser.add_argument("--smi", type=int)
    parser.add_argument("--bits", type=int, choices=OFFSETS, default=127)
    parser.add_argument("--curves", type=int, default=24576)
    parser.add_argument("--b1", type=int, default=50000)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--policy", choices=("throughput","balanced","latency","target"), default="balanced")
    parser.add_argument("--penalty", type=float, default=.1)
    parser.add_argument("--limit", type=float, default=0)
    parser.add_argument("--reverse", action="store_true")
    a = parser.parse_args()
    if a.samples < 1 or a.curves < 1 or a.b1 < 2:
        parser.error("invalid workload")
    a.exe = a.exe.resolve(strict=True)
    a.out = a.out.resolve()
    a.out.mkdir(parents=True)

    def identity(exe):
        return {p.name: sha(p) for p in (exe, exe.with_name("ecm_opencl.dll")) if p.exists()}

    binaries = identity(a.exe)
    if a.before_tune:
        a.before_tune = a.before_tune.resolve(strict=True)
    if a.before_exe:
        a.before_exe = a.before_exe.resolve(strict=True)
        binaries["before"] = identity(a.before_exe)
    (a.out / "meta.json").write_text(json.dumps(dict(args=vars(a), binaries=binaries, tune=sha(a.tune)),
                                                default=str, indent=2))
    with (a.out / "gpu.csv").open("wb") as power:
        smi = None
        if a.smi is not None:
            smi = subprocess.Popen(["nvidia-smi", "-i", str(a.smi), "--format=csv", "-lms", "200",
                                    "--query-gpu=timestamp,name,driver_version,power.draw,power.limit,temperature.gpu,clocks.sm,utilization.gpu"],
                                   stdout=power)
        try:
            control = ("before", False) if a.before_exe or a.before_tune else ("full", True)
            order = [control, ("auto", False)]
            results = {name: worker(a,name,full) for name,full in (order[::-1] if a.reverse else order)}
        finally:
            if smi:
                smi.terminate()
                smi.wait()
    assert len({t["endpoints"] for run in results.values() for t in run["tasks"]}) == 1
    print("PASS resident queue, read-only tune and all saved endpoints")


if __name__ == "__main__":
    main()
