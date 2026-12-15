"""Compare resident CUDA CGBN and OpenCL PARAM3 ladders with identical m3 inputs."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import time

from bench_opencl_param3 import OFFSETS, SIGMA, endpoints, sha


def scalar_bits(b1):
    def product(lo, hi):
        if hi-lo < 512:
            return math.lcm(*range(lo, hi))
        mid = (lo+hi)//2
        return math.lcm(product(lo, mid), product(mid, hi))
    return product(1, b1+1).bit_length()


def measure(a, root, backend, bits):
    folder = root / f"{backend}-{bits}"
    folder.mkdir()
    cuda = backend == "cuda"
    algorithm = "cgbn" if cuda else "param3"
    exe = getattr(a, backend)
    config = folder / "ecm.toml"
    config.write_text('config_version = 4\n[shared]\nlog_file = ""\nworktodo_file = "worktodo.txt"\n'
                      'finished_file = "finished.txt"\ntune_file = "empty.toml"\n'
                      '[stage1]\nparam = "m3"\nhardware = "gpu"\n'
                      f'stage1_gpu_backend = "{backend}"\ngpu_algorithm = "{algorithm}"\n'
                      f'stage1_gpu_device = {a.device}\nsigma = {SIGMA}\n'
                      'handoff_mode = "off"\nexponent_cache_dir = "off"\n', encoding="ascii")
    files = [(n, i, folder / f"m3_{n}_{i}_{a.b1}.save") for n in a.batch for i in range(a.samples+1)]
    if a.prime:
        # A long save can put the GPU into an idle clock state. Give each
        # timed task an identical small predecessor and exclude that work.
        files = [entry for n, i, path in files
                 for entry in ((a.prime, -1, folder / f"m3_prime_{n}_{i}_{a.b1}.save"), (n, i, path))]
    queue = folder / "worktodo.txt"
    queue.write_text("".join(f'ECMSTAGE1=1,2,{bits},-{OFFSETS[bits]},"{p.as_posix()}",0,0,{n}\n'
                             for n, _, p in files), encoding="utf8")
    cmd = [str(exe), "stage1", "--config", str(config), "--tmp-dir", str(folder)]
    if not cuda:
        cmd.extend(["--kernel-cache-dir", str(a.cache), "--profile-ops", "--profile-ops-file", str(folder/"ops.csv")])
        if str(bits) in a.recipes:
            mul, sqr, group = a.recipes[str(bits)]
            cmd.extend(["--mul", mul, "--sqr", sqr])
            if group:
                cmd.extend(["--wg", str(group)])
    (folder/"command.json").write_text(json.dumps(cmd, indent=2))
    rows = []
    start = time.perf_counter()
    with (folder/"worker.log").open("wb") as log, subprocess.Popen(
            cmd, cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
        lines = []
        for raw in proc.stdout:
            log.write(raw)
            lines.append(raw.decode("utf-8", "replace"))
            if b"stage1_task_done:" not in raw:
                continue
            now = time.perf_counter()
            text = "".join(lines)
            lines.clear()
            n, i, path = files[len(rows)]
            execution, = re.findall(r"Stage1 execution: (.*)", text)
            fields = dict(token.split("=",1) for token in execution.split() if "=" in token)
            assert fields["curve"] == "mont" and fields["param"] == "m3" and fields["resume"] == "0", execution
            assert f"({n} curves, " in text
            if cuda:
                assert re.search(rf"100\.0%\s+{a.steps+1},", text), text[-1600:]
                assert fields["backend"] == "cgbn" and fields["cursor"] == "1", execution
                seconds, = re.findall(r"Stage1 ladder completed; kernel=([\d.]+) s", text)
                elapsed = float(seconds)
            else:
                assert fields["backend"] == "opencl" and fields["algorithm"] == "param3", execution
                assert int(fields["curves"]) == n and int(fields["iter_total"]) == a.steps
                if str(bits) in a.recipes:
                    assert fields["field_mul"] == mul and fields["field_sqr"] == sqr, execution
                    assert fields["workgroup"] == (str(group) if group else "auto"), execution
                ms, = re.findall(r"ECM_PROFILE_OPS: device_kernel_ms=([\d.]+)", text)
                elapsed = float(ms)*.001
                assert f"batches=1 iterations={a.steps*n}" in text
            assert fields["chain"] == "ladder" and elapsed > 0
            rows.append(dict(batch=n, sample=i, execution=fields, kernel_s=elapsed,
                             ips=a.steps*n/elapsed, queue_ips=a.steps*n/(now-start)))
            start = now
        assert proc.wait() == 0, folder
    text = (folder/"worker.log").read_text(errors="replace")
    assert f"will use device {a.device}:" in text and a.expect in text and "self-test failed" not in text
    assert len(rows) == len(files) and "ECMSTAGE1" not in queue.read_text()
    for row, (n, i, path) in zip(rows, files):
        row["endpoints"] = endpoints(path, n)
    (folder/"samples.json").write_text(json.dumps(rows, indent=2))
    return [row for row in rows if row["sample"] >= 0]


def compare(a):
    root = a.out
    for index, bits in enumerate(a.bits):
        order = ["cuda", "opencl"]
        if (index % 2 == 1) != a.reverse:
            order.reverse()
        runs = {backend: measure(a, root, backend, bits) for backend in order}
        for batch in a.batch:
            digests = {r["endpoints"] for rows in runs.values() for r in rows if r["batch"] == batch}
            if len(digests) != 1:
                raise ValueError(f"endpoint mismatch: {bits} bits, {batch} curves")
            result = dict(bits=bits, batch=batch, b1=a.b1, steps=a.steps)
            for backend, rows in runs.items():
                samples = [r for r in rows if r["batch"] == batch and r["sample"]]
                times = [r["kernel_s"] for r in samples]
                result[backend] = dict(ips=statistics.median(r["ips"] for r in samples),
                                       queue_ips=statistics.median(r["queue_ips"] for r in samples),
                                       spread=(max(times)-min(times))/statistics.median(times),
                                       execution=samples[0]["execution"])
            ratio = result["opencl"]["ips"]/result["cuda"]["ips"]
            result["ratio"] = ratio
            with (root/"comparison.jsonl").open("a") as f:
                print(json.dumps(result), file=f)
            noisy = any(result[backend]["spread"] > .1 for backend in order)
            print(bits, batch, *(round(result[b]["ips"]/1e6,2) for b in ("opencl","cuda")),
                  f"{ratio:.3f}x", "noisy" if noisy else "", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cuda", "opencl", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--bits", nargs="+", type=int, choices=OFFSETS, required=True)
    p.add_argument("--batch", nargs="+", type=int, default=[6144,12288])
    p.add_argument("--b1", type=int, default=2000)
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("--expect", required=True)
    p.add_argument("--smi", type=int, required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--recipes", type=Path, help="JSON mapping bit length to [mul,sqr,work_group]")
    p.add_argument("--prime", type=int, default=0, help="extra warmup curves immediately before every task")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.prime < 0 or len(set(a.bits)) != len(a.bits):
        p.error("expected distinct bit sizes and nonnegative prime batch")
    if a.samples < 1 or a.samples%2 == 0 or a.b1 < 2 or min(a.batch) < 1 or len(set(a.batch)) != len(a.batch):
        p.error("expected positive distinct batches, odd sample count and B1 >= 2")
    a.steps = scalar_bits(a.b1)-1
    a.recipes = json.loads(a.recipes.read_text()) if a.recipes else {}
    a.cuda = a.cuda.resolve(strict=True)
    a.opencl = a.opencl.resolve(strict=True)
    a.out = a.out.resolve()
    a.out.mkdir(parents=True)
    a.cache = a.cache.resolve() if a.cache else a.out/"cache"
    binaries = {str(path): sha(path) for exe in (a.cuda, a.opencl)
                for path in (exe, exe.with_suffix(".dll"), exe.with_name("ecm_opencl.dll")) if path.is_file()}
    (a.out/"meta.json").write_text(json.dumps(dict(args=vars(a), binaries=binaries), default=str, indent=2))
    with (a.out/"gpu.csv").open("wb") as power:
        smi = subprocess.Popen(["nvidia-smi", "-i", str(a.smi), "--format=csv", "-lms", "200",
                                "--query-gpu=timestamp,name,driver_version,power.draw,temperature.gpu,clocks.sm,utilization.gpu"],
                               stdout=power)
        try:
            compare(a)
        finally:
            smi.terminate()
            smi.wait()


if __name__ == "__main__":
    main()
