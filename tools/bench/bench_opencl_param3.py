"""Paired production PARAM3 measurements, with isolated caches and endpoint checks."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import time

SIGMA = 20261203
# Fixed probable-prime fixtures keep factor reporting out of the timings.
OFFSETS = {122: 3, 127: 1, 186: 371, 224: 63, 250: 207, 378: 417, 506: 45, 521: 1,
           762: 143, 1018: 57, 1274: 825, 1530: 1203, 1786: 1751, 2042: 1011}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity(binary, kernels):
    files = {p.relative_to(kernels).as_posix(): sha(p) for p in sorted(kernels.rglob("*"))
             if p.is_file() and p.suffix in (".cl", ".clh") and "bench" not in p.relative_to(kernels).parts}
    if "ecm_stage1.cl" not in files:
        raise ValueError(f"invalid kernel root {kernels}")
    module = binary.with_name("ecm_opencl.dll")
    if module.exists():
        raise ValueError("use standalone ecm.exe builds so --kernel-root selects the measured sources")
    return dict(exe=sha(binary), kernels=files)


def endpoints(path, curves):
    points = {}
    for line in path.read_text(encoding="utf8", errors="replace").splitlines():
        fields = dict(re.findall(r"(\w+)=([^;]+);", line))
        seed = int(fields["SIGMA"])
        if fields["PARAM"] != "3" or seed in points:
            raise ValueError(f"invalid saved row {path}")
        points[seed] = int(fields["X"], 16)
    if sorted(points) != list(range(SIGMA, SIGMA + curves)):
        raise ValueError(f"incomplete sigma sequence {path}")
    return hashlib.sha256(json.dumps(points, sort_keys=True).encode()).hexdigest()


def run(root, label, binary, kernels, bits, curves, sample, args, operators, normalize):
    work = root / f"{bits}-{curves}-{sample}-{label}"
    work.mkdir()
    cfg = work / "ecm.toml"
    tune = args.after_tune if label == "after" else None
    if tune:
        (work / "matrix.toml").write_bytes(tune.read_bytes())
    algorithm = "param3" if tune else "cgbn"
    cfg.write_text('config_version = 4\n[shared]\nlog_file = ""\ntune_file = "matrix.toml"\n[stage1]\n'
                   'param = "m3"\nhardware = "gpu"\nstage1_gpu_backend = "opencl"\n'
                   f'gpu_algorithm = "{algorithm}"\nstage1_gpu_device = {args.device}\n'
                   'handoff_mode = "off"\nexponent_cache_dir = "off"\n', encoding="ascii")
    saved = work / "point.save"
    command = [str(binary), "stage1", "--config", str(cfg), "--tmp-dir", str(work),
               "-sigma", f"3:{SIGMA}", "-gpucurves", str(curves), "--lcm", "1", "-save", str(saved),
               "--kernel-root", str(kernels), "--kernel-cache-dir", str(root / (label + "-cache")),
               "--kernel-cache-verbose", "--compile-verbose", "--profile-ops",
               "--profile-ops-file", str(work / "ops.csv"), str(args.b1), "0"]
    if label == "before" and args.before_wg is not None:
        command.extend(["--wg", str(args.before_wg)])
    if operators:
        command.extend(["--mul", operators[0], "--sqr", operators[1]])
    if normalize is not None:
        command.extend(["--force-normalize", str(normalize)])
    n = (1 << bits) - OFFSETS[bits]
    (work / "input.txt").write_text(f"{n}\n", encoding="ascii")
    started = time.time()
    start = time.perf_counter()
    with (work / "run.log").open("wb") as log:
        subprocess.run(command, cwd=work, input=f"{n}\n".encode(), stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=600)
    elapsed = (time.perf_counter() - start) * 1000
    log = (work / "run.log").read_text(encoding="utf8", errors="replace")
    device = re.search(r"GPU: will use device (\d+): (.+)", log)
    if not device or int(device[1]) != args.device or args.expect not in device[2]:
        raise RuntimeError(f"unexpected device in {work}")
    profiles = list(re.finditer(r"ECM_PROFILE_OPS: curves=(\d+) s_bits=(\d+) kernel_bits=(\d+) batches=(\d+) gputime_ms=([\d.]+)", log))
    if (not profiles or sum(int(p[1]) for p in profiles) != curves or
            any(int(p[2]) != int(profiles[0][2]) or int(p[2]) != int(p[3]) + 1 for p in profiles)):
        raise RuntimeError(f"incomplete profile in {work}")
    profile = profiles[0]
    active_ms = ips = None
    stats = re.search(r"stage1_param3_timing: (.*)", log)
    work_items = curves * int(profile[3])
    if stats:
        fields = dict(field.split("=") for field in stats[1].split())
        active_ms = int(fields["active_ns"]) / 1e6
        ips = work_items * 1000 / active_ms
        if (int(fields["steps"]) != int(profile[3]) or int(fields["curves"]) != curves or
                not math.isclose(ips, float(fields["iter_per_s"]), abs_tol=.001)):
            raise RuntimeError(f"incorrect ladder throughput in {work}")
    if tune and (not stats or "PARAM3 tune hit:" not in log or
                 (work / "matrix.toml").read_bytes() != tune.read_bytes()):
        raise RuntimeError(f"expected read-only PARAM3 profile hit in {work}")
    times = [float(x) for x in re.findall(r"OpenCL (?:clBuildProgram|cache load\+build): ([\d.]+) ms", log)]
    events = [float(x) for x in re.findall(r"device_kernel_ms=([\d.]+)", log)]
    chosen = re.search(r"stage1 operators: mul=(\w+), sqr=(\w+),", log)
    if operators and (not chosen or any(wanted != "auto" and wanted != actual
                                        for wanted, actual in zip(operators, chosen.groups()))):
        raise RuntimeError(f"requested operators {operators} were not selected in {work}")
    calls = re.findall(r"mont_normalize=(\d+)", log)
    reductions = sum(map(int,calls)) if len(calls) == len(profiles) else None
    policy = re.search(r"extra_normalize=([01]) wide_inputs=([01])", log)
    if policy and reductions != int(policy[1]) * 8 * curves * int(profile[3]):
        raise RuntimeError(f"normalization profile disagrees with the plan in {work}")
    if normalize is not None and reductions != normalize * 8 * curves * int(profile[3]):
        raise RuntimeError(f"unexpected normalization count in {work}")
    if "self-test failed" in log:
        raise RuntimeError(f"self-test failed in {work}")
    if "factor[" in log:
        raise RuntimeError(f"unexpected factor in {work}")
    return dict(label=label, sample=sample, bits=bits, curves=curves, device=device[2],
                operators=chosen.groups() if chosen else None, normalize=normalize, reductions=reductions,
                wide_inputs=int(policy[2]) if policy else None,
                started=started, device_kernel_ms=sum(events) if len(events) == len(profiles) else None,
                scalar_bits=int(profile[2]), batches=sum(int(p[4]) for p in profiles), loop_ms=sum(float(p[5]) for p in profiles),
                active_ms=active_ms, iter_per_s=ips, process_iter_per_s=1000*work_items/elapsed,
                wall_ms=elapsed, build_ms=times, hits=log.count("OpenCL cache hit:"),
                endpoints=endpoints(saved, curves), command=command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("before", "after"):
        parser.add_argument("--" + label, type=Path, required=label == "before", nargs=2, metavar=("EXE", "KERNEL_ROOT"))
        parser.add_argument("--" + label + "-ops", nargs=2, metavar=("MUL", "SQR"),
                            help="force two registry IDs (or auto), rejecting unexpected fallback")
        parser.add_argument("--" + label + "-normalize", type=int, choices=(0, 1),
                            help="override and check the extra normalization pass")
    parser.add_argument("--candidate", action="append", nargs=3, metavar=("NAME", "MUL", "SQR"),
                        help="repeat to compare additional operator IDs on the before binary using automatic normalization")
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--expect", default="", help="device name substring")
    parser.add_argument("--bits", type=int, nargs="+", choices=tuple(OFFSETS), default=[127, 224, 378, 506, 521, 1018])
    parser.add_argument("--curves", type=int, nargs="+", default=[1024])
    parser.add_argument("--b1", type=int, default=2000)
    parser.add_argument("--samples", type=int, default=3, help="measured pairs following one warmup pair")
    parser.add_argument("--smi", type=int, help="sample this NVIDIA GPU index every 200 ms")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--before-wg", type=int, help="pin the baseline work group for identical-operator comparisons")
    parser.add_argument("--after-tune", type=Path, help="require a matching read-only profile on the after side")
    a = parser.parse_args()
    if a.after_tune and (not a.after or a.after_ops or a.after_normalize is not None):
        parser.error("--after-tune requires --after with automatic operators")
    if a.samples < 1 or min(a.curves) < 1 or a.b1 < 2:
        parser.error("invalid workload")
    if not a.after and (not a.candidate or a.after_ops or a.after_normalize is not None):
        parser.error("supply --after or compare --candidate entries on --before")
    builds = {}
    a.settings = {}
    for label in ("before", "after"):
        paths = getattr(a, label)
        if paths:
            builds[label] = tuple(p.resolve(strict=True) for p in paths)
            a.settings[label] = (getattr(a, label + "_ops"), getattr(a, label + "_normalize"))
    for label, mul, sqr in a.candidate or []:
        if not re.fullmatch("[a-z][a-z0-9_]*", label) or label in builds or label == "after":
            parser.error(f"invalid or duplicate candidate name {label}")
        builds[label] = builds["before"]
        a.settings[label] = ((mul, sqr), None)
    root = a.out.resolve()
    root.mkdir(parents=True)
    meta = {label: identity(binary, kernels) for label, (binary, kernels) in builds.items()}
    if a.after_tune:
        (root / "profile.toml").write_bytes(a.after_tune.read_bytes())
        a.after_tune = root / "profile.toml"
    (root / "builds.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    if a.smi is None:
        measure(a, root, builds, meta)
        return
    with (root / "gpu.csv").open("w") as telemetry:
        monitor = subprocess.Popen(["nvidia-smi", "-i", str(a.smi),
            "--query-gpu=timestamp,name,driver_version,power.draw,power.limit,temperature.gpu,clocks.sm,utilization.gpu",
            "--format=csv", "-lms", "200"], stdout=telemetry)
        try:
            measure(a, root, builds, meta)
        finally:
            monitor.terminate()
            monitor.wait()


def measure(a, root, builds, meta):
    summary = []
    for bits in a.bits:
        for curves in a.curves:
            reference = None
            times = []
            for sample in range(a.samples + 1):
                pair = {}
                order = list(builds)
                if len(order) > 2:
                    shift = sample % len(order)
                    order = order[shift:] + order[:shift]
                elif sample % 2:
                    order.reverse()
                for label in order:
                    row = run(root, label, *builds[label], bits, curves, sample, a, *a.settings[label])
                    with (root / "runs.jsonl").open("a", encoding="utf8") as output:
                        print(json.dumps(row), file=output)
                    if reference is None:
                        reference = row["endpoints"]
                    if row["endpoints"] != reference:
                        raise RuntimeError(f"endpoint mismatch {bits} {curves} {sample} {label}")
                    pair[label] = row
                    print(bits, curves, sample, label, row["loop_ms"], row["batches"], row["hits"], flush=True)
                if sample:
                    times.append(pair)
            result = dict(bits=bits, curves=curves)
            for key in ("loop_ms", "wall_ms", "batches"):
                for label in builds:
                    result[label + "_" + key] = statistics.median(t[label][key] for t in times)
            for label in builds:
                for key in ("active_ms", "iter_per_s", "process_iter_per_s"):
                    values = [t[label][key] for t in times]
                    if None not in values:
                        result[label + "_" + key] = statistics.median(values)
                events = [t[label]["device_kernel_ms"] for t in times]
                if None not in events:
                    result[label + "_device_kernel_ms"] = statistics.median(events)
                result[label + "_cache_hits"] = [t[label]["hits"] for t in times]
                result[label + "_operators"] = times[0][label]["operators"]
                result[label + "_wide_inputs"] = times[0][label]["wide_inputs"]
                result[label + "_reductions"] = times[0][label]["reductions"]
                if label != "before":
                    result["speedup" if label == "after" else label + "_speedup"] = (
                        result["before_loop_ms"] / result[label + "_loop_ms"])
            if "after_iter_per_s" in result and "before_iter_per_s" in result:
                result["ips_ratio"] = result["after_iter_per_s"] / result["before_iter_per_s"]
            result["fastest_loop"] = min(builds, key=lambda k: result[k + "_loop_ms"])
            summary.append(result)
            print(result, flush=True)
            (root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")

    for label, (binary, kernels) in builds.items():
        if meta[label] != identity(binary, kernels):
            raise RuntimeError(f"{label} executable or kernels changed during measurement")


if __name__ == "__main__":
    main()
