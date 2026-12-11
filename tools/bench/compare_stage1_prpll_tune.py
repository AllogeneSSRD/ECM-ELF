#!/usr/bin/env python3
"""Compare warm CUDA and OpenCL Edwards PRPLL Stage1 tune samples."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess

from compare_stage1_opencl_cuda import telemetry


def fields(line):
    return dict(re.findall(r'(\w+)=("[^"]*"|\S+)', line))


def binary_identity(exe, backend):
    version = subprocess.check_output([str(exe), "--version"], text=True, timeout=30).strip()
    root = exe.parent
    library = f"ecm_{backend}.dll"
    paths = [exe, root / library, root / "backends" / backend / library]
    if backend == "opencl":
        paths.extend(sorted((root / "opencl_resources" / "ntt").glob("*")))
    hashes = {}
    for path in paths:
        if path.is_file():
            with path.open("rb") as source:
                hashes[str(path.relative_to(root))] = hashlib.file_digest(source, "sha256").hexdigest()
    return {"executable": str(exe), "version": version, "sha256": hashes}


def measure(exe, backend, device, args, mode, directory, seed):
    directory.mkdir()
    if seed:
        shutil.copyfile(seed, directory / "tune.toml")
    config = directory / "ecm.toml"
    config.write_text(
        'config_version=4\n[shared]\nlog_file=""\n'
        f'tune_file={json.dumps(str(directory / "tune.toml"))}\n'
        '[stage1]\nparam="e"\ntarget="gpu"\ngpu_algorithm="ntt"\nedwards_doubling=1\n'
        f'stage1_gpu_device={device}\nstage1_gpu_backend="{backend}"\nntt_convolution="{mode}"\n'
        f'ntt_length={args.length}\nedwards_naf_window_bits={args.naf}\nntt_max_batch={args.batch}\n'
        '[stage2]\ntune_runtime_enabled=false\n',
        encoding="utf-8")
    # Stage1 NTT's CLI expresses time in units of 100 ms.
    grid = (f"ntt,type={mode},exp={args.exponent},naf={args.naf},batch={args.batch},"
            f"time={args.group_ms / 100:g},repeat={args.groups}:{args.groups}")
    command = [str(exe), "--config", str(config), "--ntt-diagnostics", "--tune-exhaustive",
               "-tune", grid, str(args.b1)]
    log = directory / "tune.log"
    with log.open("wb") as output:
        result = subprocess.run(command, cwd=directory, env={**os.environ, "NO_COLOR": "1"},
                                stdout=output, stderr=subprocess.STDOUT, timeout=1200)
    trace = log.read_text(encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"{backend} tune exited {result.returncode}: {log}")
    prefix = "stage1_ntt_prpll_best:" if backend == "cuda" else "stage1_opencl_ntt:"
    rate_key = "iter_per_s" if backend == "cuda" else "iterations_per_s"
    shape = dict(p=str(args.exponent), type=str(mode), length=str(args.length), batch=str(args.batch))
    if backend == "cuda":
        shape["naf"] = str(args.naf)
    rows = [fields(line) for line in trace.splitlines() if prefix in line]
    matches = [row for row in rows if all(row.get(key) == value for key, value in shape.items())
               and (backend == "cuda" or row.get("source") in ("tune", "force"))]
    if len(matches) != 1:
        raise RuntimeError(f"expected one {backend} tune winner for {shape}: {log}")
    sample = matches[0]
    if int(sample.get("target_ms", 0)) != args.group_ms:
        raise RuntimeError(f"{backend} tune used an unexpected group duration: {log}")
    if backend == "opencl":
        if sample.get("timing") != "device" or not int(sample.get("sampled_columns", 0)):
            raise RuntimeError(f"OpenCL binary did not report a warm device sample: {log}")
    elif seed and "stage1_ntt_prpll_recheck:" not in trace:
        raise RuntimeError(f"CUDA seed profile did not match the requested tune workload: {log}")
    return {"columns_per_second": float(sample[rate_key]), "winner": sample,
            "candidates": [row for row in rows if row.get("source") == "candidate"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", type=Path, required=True)
    parser.add_argument("--opencl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cuda-device", type=int, default=1)
    parser.add_argument("--opencl-device", type=int, default=1)
    parser.add_argument("--nvidia-device", default="1")
    parser.add_argument("--exponent", type=int, default=1310723)
    parser.add_argument("--length", type=int, default=131072)
    parser.add_argument("--b1", type=int, default=256)
    parser.add_argument("--naf", type=int, default=6)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--type", type=int, choices=(71, 74), action="append", dest="types")
    parser.add_argument("--group-ms", type=int, default=100)
    parser.add_argument("--groups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cuda-profile", type=Path,
                        help="seed CUDA with an exact tune record, then measure that recipe again")
    parser.add_argument("--require-gap", type=float)
    args = parser.parse_args()
    if min(args.repeats, args.groups, args.group_ms) < 1:
        parser.error("repeats, groups and group-ms must be positive")
    exe = {"cuda": args.cuda.resolve(strict=True), "opencl": args.opencl.resolve(strict=True)}
    device = {"cuda": args.cuda_device, "opencl": args.opencl_device}
    output = args.output.resolve()
    output.mkdir(parents=True)
    for backend, index in device.items():
        print(f"{backend} device {index}: {exe[backend]}", flush=True)
    identity = subprocess.check_output(
        ["nvidia-smi", "-i", args.nvidia_device, "--query-gpu=name,pci.bus_id,driver_version,power.limit",
         "--format=csv,noheader"], text=True).strip()
    cuda_profile = args.cuda_profile.resolve(strict=True) if args.cuda_profile else None
    report = {**vars(args), "output": str(output), "nvidia_gpu": identity, "results": {},
              "cuda_profile": str(cuda_profile) if cuda_profile else None,
              "binaries": {backend: binary_identity(path, backend) for backend, path in exe.items()},
              "cuda": str(exe["cuda"]), "opencl": str(exe["opencl"])}
    failed = False
    with telemetry(args.nvidia_device, output / "device.csv"):
        for mode in dict.fromkeys(args.types or (71, 74)):
            runs = {"cuda": [], "opencl": []}
            seed = cuda_profile
            for repeat in range(args.repeats):
                for backend in (exe if repeat % 2 == 0 else reversed(exe)):
                    directory = output / f"{mode}_{repeat}_{backend}"
                    run = measure(exe[backend], backend, device[backend], args, mode, directory,
                                  seed if backend == "cuda" else None)
                    if backend == "cuda" and seed is None:
                        seed = directory / "tune.toml"
                    runs[backend].append(run)
                    print(f"type {mode} run {repeat + 1} {backend}: {run['columns_per_second']:.2f} columns/s",
                          flush=True)
            medians = {backend: statistics.median(run["columns_per_second"] for run in samples)
                       for backend, samples in runs.items()}
            schedules = {
                (int(run["winner"]["sampled_columns"]), int(run["winner"]["sampled_additions"]))
                for run in runs["opencl"]
            }
            if len(schedules) != 1:
                raise RuntimeError("OpenCL trials used different NAF schedules")
            (columns, additions), = schedules
            for run in runs["cuda"]:
                sample = run["winner"]
                timed_columns = run["columns_per_second"] * float(sample["actual_ms"]) / (1000 * args.batch)
                if abs(timed_columns - round(timed_columns / columns) * columns) > 0.05:
                    raise RuntimeError(f"CUDA group size did not match the {columns}-column OpenCL block")
            ratio = medians["cuda"] / medians["opencl"]
            gap = 100 * (max(ratio, 1 / ratio) - 1)
            report["results"][mode] = {"runs": runs, "sampled_columns": columns, "sampled_additions": additions,
                                       "median_columns_per_second": medians,
                                       "opencl_over_cuda_time": ratio, "gap_percent": gap}
            (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"type {mode}: CUDA {medians['cuda']:.2f}, OpenCL {medians['opencl']:.2f} columns/s,"
                  f" OpenCL/CUDA time {ratio:.3f}", flush=True)
            failed |= args.require_gap is not None and gap > args.require_gap
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
