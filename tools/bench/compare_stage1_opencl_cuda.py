#!/usr/bin/env python3
"""Compare production Stage1 NTT endpoints and wall time on one physical GPU."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Work:
    param: str
    exponent: int
    type: str
    curves: int
    b1: int
    window: int
    length: int = 0


SCREEN = (
    Work("e", 65537, "weighted", 8, 1024, 6, 2560),
    Work("e", 524287, "weighted", 2, 512, 6),
    Work("m0", 521, "weighted", 32, 1024, 0),
    Work("e", 19937, "20", 32, 1024, 6),
    Work("e", 1310723, "71", 1, 256, 6, 131072),
    Work("e", 1310723, "74", 1, 256, 6, 131072),
    Work("e", 521, "weighted", 32, 1024, 6),
    Work("e", 5003, "20", 32, 1024, 6),
    Work("m0", 5003, "weighted", 16, 1024, 0),
)


def measurement(exe, backend, device, work, output, sigma, tune_file):
    output.mkdir()
    config = output / "ecm.toml"
    config.write_text(
        f'config_version=4\n[shared]\nlog_file=""\ntune_file={json.dumps(tune_file)}\n'
        f'[stage1]\nparam="{work.param}"\nstage1_gpu_device={device}\nstage1_gpu_backend="{backend}"\n'
        f'target="gpu"\ngpu_algorithm="ntt"\nntt_convolution="{work.type}"\nntt_length={work.length}\n'
        f'edwards_naf_window_bits={work.window}\nntt_max_batch={work.curves}\nntt_pad_batch=0\n'
        'ntt_curve_init="gmp"\ncurve_prefetch=false\nexponent_cache_dir="off"\n'
        'checkpoint_interval_seconds=0\nhandoff_mode="off"\n[stage2]\ntune_runtime_enabled=false\n',
        encoding="utf-8")
    save = output / "out.save"
    cmd = [str(exe), "--config", str(config), "--gpu-backend", backend, "--ntt-diagnostics",
           "-sigma", str(sigma), "-gpucurves", str(work.curves), "-save", str(save), str(work.b1), "0"]
    started = time.time()
    begin = time.perf_counter()
    process = subprocess.run(cmd, cwd=output, input=f"2^{work.exponent}-1\n", text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             encoding="utf-8", errors="replace", timeout=900)
    seconds = time.perf_counter() - begin
    log = output / "worker.log"
    log.write_text(process.stdout, encoding="utf-8")
    if process.returncode:
        raise RuntimeError(f"{backend} Stage1 exited {process.returncode}: {log}")
    timings = re.findall(
        r"stage1_ntt_timing: (?:bits|columns)=(\d+) device_ms=([.0-9]+) wall_ms=([.0-9]+)"
        r" setup_ms=([.0-9]+) readback_ms=([.0-9]+) stopped=0", process.stdout)
    execution = re.findall(r"Stage1 execution: .*\bbackend=ntt\b[^\n]*", process.stdout)
    if len(timings) != 1 or len(execution) != 1:
        raise RuntimeError(f"expected a single completed NTT batch: {log}")
    timing = dict(zip(("iterations", "device_ms", "wall_ms", "setup_ms", "readback_ms"),
                      (float(value) for value in timings[0])))
    if timing["wall_ms"] <= 0:
        raise RuntimeError(f"Stage1 wall time is below the reported resolution: {log}")
    shape = dict(re.findall(r"([\w_]+)=([^\s]+)", execution[0]))
    version = re.search(r"ECM-ELF (\d+\.\d+\.\d+)", process.stdout)
    expected_shape = {"param": work.param, "device": str(device), "B1": str(work.b1),
                      "ntt_bits": str(work.exponent), "ntt_type": work.type,
                      "ntt_batch": str(work.curves), "naf": str(work.window)}
    if work.length:
        expected_shape["ntt_length"] = str(work.length)
    if any(shape.get(key) != value for key, value in expected_shape.items()):
        raise RuntimeError(f"unexpected Stage1 execution shape: {log}")
    row = dict(timing, started_unix=started, process_seconds=seconds, execution=shape,
               version=version.group(1) if version else None,
               prpll_retries=process.stdout.count("stage1_ntt_prpll_retry:"))
    endpoints = []
    for line in save.read_text(encoding="utf-8").splitlines():
        fields = dict(item.strip().split("=", 1) for item in line.split(";") if "=" in item)
        fields.pop("TIME", None)
        endpoints.append(tuple(sorted(fields.items())))
    if len(endpoints) != work.curves:
        raise RuntimeError(f"expected {work.curves} endpoints: {log}")
    return row, sorted(endpoints)


@contextmanager
def telemetry(device, path):
    with path.open("wb") as log:
        monitor = subprocess.Popen(["nvidia-smi", "-i", str(device), "--query-gpu="
            "timestamp,pstate,utilization.gpu,power.draw,clocks.current.sm,temperature.gpu",
            "--format=csv", "-lms", "150"], stdout=log, stderr=subprocess.STDOUT)
        try:
            yield
        finally:
            monitor.terminate()
            monitor.wait(timeout=10)


def compare(args, works, exe, device, output, report):
    failed = False
    for i, work in enumerate(works):
        runs = {name: [] for name in exe}
        expected = None
        iterations = None
        for repeat in range(args.repeats):
            for name in (exe if repeat % 2 == 0 else reversed(exe)):
                profile = getattr(args, f"{name}_tune")
                row, endpoints = measurement(exe[name], name, device[name], work, output / f"{i:02d}_{repeat}_{name}",
                                             args.sigma, str(profile.resolve()) if profile else "")
                if expected is None:
                    expected = endpoints
                    iterations = row["iterations"]
                elif endpoints != expected:
                    raise RuntimeError(f"Stage1 endpoints differ for {work}: {output / f'{i:02d}_{repeat}_{name}'}")
                if row["iterations"] != iterations:
                    raise RuntimeError(f"Stage1 iteration counts differ for {work}: {output / f'{i:02d}_{repeat}_{name}'}")
                runs[name].append(row)
        elapsed = {name: statistics.median(row["wall_ms"] for row in rows) for name, rows in runs.items()}
        ratio = elapsed["opencl"] / elapsed["cuda"]
        gap = 100 * (max(ratio, 1 / ratio) - 1)
        report["results"].append(dict(work=vars(work), runs=runs, median_ms=elapsed,
                                      opencl_over_cuda=ratio, gap_percent=gap))
        (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"{work.param} M{work.exponent} {work.type} batch={work.curves}"
              f" CUDA={elapsed['cuda']:.3f} ms OpenCL={elapsed['opencl']:.3f} ms ratio={ratio:.3f}",
              flush=True)
        failed |= args.require_gap is not None and gap > args.require_gap
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", type=Path, required=True)
    parser.add_argument("--opencl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cuda-device", type=int, default=1)
    parser.add_argument("--opencl-device", type=int, default=1)
    parser.add_argument("--sigma", type=int, default=20260922)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--work", action="append", metavar="PARAM,P,TYPE,BATCH,B1,NAF[,LENGTH]")
    parser.add_argument("--cuda-tune", type=Path)
    parser.add_argument("--opencl-tune", type=Path)
    parser.add_argument("--require-gap", type=float, metavar="PERCENT")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    works = []
    for spec in args.work or ():
        param, p, mode, batch, b1, window, *length = spec.split(",")
        works.append(Work(param, int(p), mode, int(batch), int(b1), int(window), *(map(int, length))))
    device = {"cuda": args.cuda_device, "opencl": args.opencl_device}
    exe = {name: getattr(args, name).resolve(strict=True) for name in device}
    output = args.output.resolve()
    output.mkdir(parents=True)
    gpu = subprocess.check_output(["nvidia-smi", "-i", str(args.cuda_device), "--query-gpu="
        "name,pci.bus_id,driver_version,power.limit,clocks.current.sm", "--format=csv"], text=True).strip()
    identities = {}
    for name, path in exe.items():
        binary = path.with_name(f"ecm_{name}.dll")
        if not binary.is_file():
            binary = path
        with binary.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        identities[name] = dict(exe=str(path), binary=str(binary), sha256=digest)
        if name == "opencl":
            resources = path.parent / "opencl_resources" / "ntt"
            identities[name]["ntt_resources"] = {
                resource.name: hashlib.sha256(resource.read_bytes()).hexdigest()
                for resource in sorted(resources.iterdir()) if resource.is_file()
            } if resources.is_dir() else {}
    report = dict(gpu=gpu, executable=identities, device=device, repeats=args.repeats, sigma=args.sigma,
                  acceptance_gap_percent=args.require_gap,
                  timing=("production scalar-loop wall time, excluding preparation and final readback, "
                          "with possible first-use JIT inside the loop"), results=[])
    with telemetry(args.cuda_device, output / "device.csv"):
        return compare(args, works or SCREEN, exe, device, output, report)


if __name__ == "__main__":
    raise SystemExit(main())
