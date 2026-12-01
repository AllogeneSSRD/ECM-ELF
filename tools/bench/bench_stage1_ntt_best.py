#!/usr/bin/env python3
"""Tune full Mersenne Stage1 shapes, freeze winners, then time real GPU batches."""
import argparse
from functools import cache
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import tomllib

from stage2_tune_matrix import ntt_matrix_lengths
from bench_stage1_ntt_production import EXPONENTS, GPU_FIELDS, records

HISTORICAL_EXPONENTS = (503, 1009, 2003, 3001, 4001, 5003, 6011, 7001, 8011, 10267, 12511, 14401, 16319)
B1_STEPS = tuple(sorted({m * (1 << k) // 4 for m in (4, 5, 6, 7) for k in range(9, 31)}))


class IncompleteBatch(RuntimeError):
    pass


@cache
def ntt_diagnostic_args(exe):
    # Earlier binaries include dataflow in every production plan.
    help_text = subprocess.check_output([str(exe), "--help"], text=True, errors="replace", timeout=30)
    return ("--ntt-diagnostics",) if "--ntt-diagnostics" in help_text else ()


def stepped_b1(pilot_b1, device_ms, target_seconds):
    if pilot_b1 <= 0 or device_ms <= 0 or target_seconds <= 0 or not all(
            math.isfinite(value) for value in (device_ms, target_seconds)):
        raise ValueError("B1, pilot time and target duration must be positive")
    estimate = pilot_b1 * target_seconds * 1000 / device_ms
    if estimate >= B1_STEPS[-1]:
        return B1_STEPS[-1]
    return min(B1_STEPS, key=lambda b1: abs(b1 - estimate))


def run(exe, work, config, flags, expression=None, timeout=600):
    work.mkdir()
    cfg = work / "ecm.toml"
    cfg.write_text(config, encoding="ascii")
    result = subprocess.run([str(exe), "--config", str(cfg), *flags], cwd=work, input=expression,
                            text=True, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)
    log = work / "driver.log"
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        if "degenerate Atkin-Morain construction" in result.stderr:
            raise IncompleteBatch(f"Degenerate Edwards construction. See {log}")
        raise RuntimeError(f"Stage1 failed. See {log}")
    return result.stdout


def tune(exe, work, config, p, exhaustive_batches):
    flags = ["--tune", "ntt", "--bits", str(p)]
    if exhaustive_batches:
        flags.append("--tune-exhaustive")
    run(exe, work, config, flags, timeout=3600)
    table = tomllib.loads((work / "tune.toml").read_text(encoding="utf-8"))
    columns, *values = ntt_matrix_lengths(table["ntt"]["matrix"])
    rows = (dict(zip(columns, row)) for row in values)
    return max((row for row in rows if row["ntt_type"].startswith("stage1_")
                and row.get("benchmark_kind") != "stage1_runtime"),
               key=lambda row: row["iter_per_s"])


def measure(exe, work, config, p, b1, sigma, winner, allow_inactive=False, expected_naf_window=None):
    batch = winner["batch"]
    mode = winner["ntt_type"].removeprefix("stage1_")
    warp_tail = str(bool(winner["warp_tail"])).lower()
    fixed = config + f'ntt_convolution = "{mode}"\nntt_warp_tail = "{warp_tail}"\n'
    options = {"length": "length", "tile": "tile", "outer_max": "max_radix_bits", "window": "graph_bits"}
    # A fixed weighted length determines ceil(p / length), even below the config's explicit bpw range.
    if mode == "linear":
        options["bpw"] = "bpw"
    fixed += "".join(f"ntt_{key} = {winner[field]}\n" for key, field in options.items())
    save_path = work.absolute() / "point.save"
    flags = [*ntt_diagnostic_args(exe), "-sigma", str(sigma), "-gpucurves", str(batch),
             "-save", str(save_path), str(b1), str(b1)]
    log = run(exe, work, fixed, flags, f"2^{p}-1\n")
    plan_line = re.search(r"stage1_ntt_plan: ([^\r\n]+)", log)
    plan = dict(re.findall(r"(\w+)=([^ ]+)", plan_line[1])) if plan_line else {}
    active = int(plan.get("curves", 0))
    if not active or (active < batch and not allow_inactive):
        raise IncompleteBatch(f"Some lanes ended before the ladder. See {work / 'driver.log'}")
    if active > batch or plan["convolution"] != mode:
        raise RuntimeError(f"Actual plan differs from the frozen batch. See {work / 'driver.log'}")
    expected = {"length": winner["length"], "bpw": winner["bpw"], "tile_layers": winner["tile"],
                "outer_max_layers": winner["max_radix_bits"], "graph_bits": winner["graph_bits"],
                "warp_tail": winner["warp_tail"], "forward_passes": winner["passes_forward"],
                "forward_layers": winner["forward"], "inverse_layers": winner["inverse"]}
    if any(plan[key] != str(value) for key, value in expected.items()):
        raise RuntimeError(f"Actual plan differs from the frozen shape. See {work / 'driver.log'}")
    fields = re.search(r"stage1_ntt_timing: (bits|columns)=(\d+) device_ms=([.\d]+) wall_ms=([.\d]+)"
                       r" setup_ms=([.\d]+) readback_ms=([.\d]+) stopped=0", log)
    if fields is None:
        raise RuntimeError(f"Missing complete NTT timing. See {work / 'driver.log'}")
    work_unit, *times = fields.groups()
    sample = dict(zip(("steps", "device_ms", "wall_ms", "setup_ms", "readback_ms"), map(float, times)))
    # Historical builds only logged the curve family and timing unit.
    primary_log = log[:fields.start()]
    execution_line = re.search(r"Stage1 execution: ([^\r\n]+)", primary_log)
    execution = dict(re.findall(r"(\w+)=([^ ]+)", execution_line[1])) if execution_line else {}
    naf_line = re.search(r"stage1_ntt_edwards_naf: window=(\d+)", primary_log)
    fallback_chain = "naf" if work_unit == "columns" else "x-only" if plan["curve"] == "edwards" else "ladder"
    chain = execution.get("chain", fallback_chain)
    naf_window = int(execution.get("naf", naf_line[1] if naf_line else "0"))
    if (chain != fallback_chain or (chain == "naf") != (2 <= naf_window <= 12)
            or (expected_naf_window is not None and naf_window != expected_naf_window)):
        raise RuntimeError(f"Actual Stage1 chain or NAF window differs from the requested run. See {work / 'driver.log'}")
    sample.update(active_curves=active, work_unit=work_unit, chain=chain, naf_window=naf_window)
    if "dataflow" in plan:
        sample["dataflow"] = int(plan["dataflow"])
    save = records(save_path)
    for identity in map(int, re.findall(r"Edwards identity: sigma=(\d+)", log)):
        if identity in save:
            raise RuntimeError(f"Unexpected save for Edwards identity {identity}")
        save[identity] = (str(b1), "identity", "")
    if set(save) != set(range(sigma, sigma + batch)):
        raise RuntimeError(f"Missing saved curves. See {work / 'driver.log'}")
    return sample, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default=1, type=int)
    parser.add_argument("--curve", choices=("mont", "ed"), default="mont")
    parser.add_argument("--edwards-naf-window", "--naf-window", type=int, metavar="W",
                        help="Select the Edwards chain explicitly: 0 uses x-only, 2–12 enables native NAF")
    parser.add_argument("--reuse-tune", type=Path, help="Use measured plans from a summary for the same GPU")
    parser.add_argument("--exhaustive-batches", action="store_true", help="Tune all supported batch sizes")
    parser.add_argument("--allow-inactive", action="store_true",
                        help="For composite inputs, time the active curves after construction and record both counts")
    parser.add_argument("--rounds", default=3, type=int)
    parser.add_argument("--target-main-seconds", type=float,
                        help="Use a short calibration and a stepped B1 targeting this device main-loop duration")
    parser.add_argument("--sigma", type=int, help="Initial sigma (defaults to the reused input, or 20260922)")
    parser.add_argument("--exponents", nargs="+", type=int, default=sorted(set(EXPONENTS + HISTORICAL_EXPONENTS)))
    args = parser.parse_args()
    if args.rounds < 1 or len(set(args.exponents)) != len(args.exponents):
        parser.error("use positive rounds and distinct exponents")
    if args.target_main_seconds is not None and (
            not math.isfinite(args.target_main_seconds) or args.target_main_seconds <= 0):
        parser.error("--target-main-seconds must be positive and finite")
    if args.edwards_naf_window is not None and (args.curve != "ed"
            or args.edwards_naf_window not in (0, *range(2, 13))):
        parser.error("--edwards-naf-window requires --curve ed and a window of 0 or 2–12")
    exe, out = args.exe.resolve(strict=True), args.output.resolve()
    out.mkdir(parents=True)
    version = subprocess.check_output([str(exe), "--version"], cwd=out, text=True, timeout=30).strip()
    gpu_model = subprocess.check_output(["nvidia-smi", "-i", str(args.device), "--query-gpu=name",
                                         "--format=csv,noheader"], text=True, timeout=10).strip()
    plans = {}
    if args.reuse_tune:
        previous = json.loads(args.reuse_tune.read_text(encoding="utf-8"))
        if previous["gpu_model"] != gpu_model or previous["device"] != args.device:
            parser.error("reuse summary must match the selected GPU")
        plans = {group["p"]: group for group in previous["groups"]}
    config = f'config_version = 4\n[shared]\nlog_file = ""\n[stage1]\nstage1_gpu_device = {args.device}\ngpu_algorithm = "ntt"\nparam = "{"e" if args.curve == "ed" else "m0"}"\n' \
             'montgomery_lcm_multiplier = "1"\nexponent_cache_dir = "off"\ncheckpoint_interval_seconds = 0\n'
    if args.edwards_naf_window is not None:
        config += f"edwards_naf_window_bits = {args.edwards_naf_window}\n"
    report = dict(version=version, device=args.device, gpu_model=gpu_model, curve=args.curve,
                  sigma=args.sigma if args.sigma is not None else 20260922, rounds=args.rounds,
                  exponents=args.exponents, reference_b1=1000000, groups=[])
    with (out / "telemetry.csv").open("w", encoding="utf-8") as log:
        telemetry = subprocess.Popen(
            ["nvidia-smi", "-i", str(args.device), "-lms", "200", f"--query-gpu={GPU_FIELDS}",
             "--format=csv,nounits"], stdout=log, stderr=subprocess.STDOUT)
        try:
            for p in args.exponents:
                group = out / f"p{p}"
                group.mkdir()
                if p in plans:
                    winner = plans[p]["tune"]
                    batch_search = plans[p].get("batch_search", "unspecified")
                else:
                    winner = tune(exe, group / "tune", config, p, args.exhaustive_batches)
                    batch_search = "exhaustive" if args.exhaustive_batches else "adaptive"
                short_b1 = 1024 if p > 20000 or p < 128 else 10000
                b1 = short_b1
                calibration = {}
                batch = winner["batch"]
                first_sigma = args.sigma if args.sigma is not None else plans.get(p, {}).get("sigma", report["sigma"])
                for attempt in range(8):
                    sigma = first_sigma + batch * attempt
                    run_group = group if attempt == 0 else group / f"seed{sigma}"
                    run_group.mkdir(exist_ok=True)
                    try:
                        if args.target_main_seconds is not None:
                            pilot, _ = measure(exe, run_group / "calibration", config, p, short_b1, sigma, winner,
                                               args.allow_inactive, args.edwards_naf_window)
                            b1 = stepped_b1(short_b1, pilot["device_ms"], args.target_main_seconds)
                            calibration = dict(calibration_b1=short_b1, calibration_device_ms=pilot["device_ms"],
                                               target_main_seconds=args.target_main_seconds)
                        sample, reference = measure(exe, run_group / "repeat1", config, p, b1, sigma, winner,
                                                    args.allow_inactive, args.edwards_naf_window)
                    except IncompleteBatch:
                        if attempt == 7:
                            raise
                        continue
                    break
                samples = [sample]
                for index in range(2, args.rounds + 1):
                    sample, save = measure(exe, run_group / f"repeat{index}", config, p, b1, sigma, winner,
                                           args.allow_inactive, args.edwards_naf_window)
                    if reference != save or any(sample[k] != samples[0][k] for k in ("active_curves", "chain", "naf_window")):
                        raise RuntimeError(f"Stage1 save differs across repeats for M{p}")
                    samples.append(sample)
                active = samples[0]["active_curves"]
                seconds = [s["device_ms"] / (1000 * active) for s in samples]
                report["groups"].append(dict(p=p, b1=b1, batch=batch, sigma=sigma, tune=winner, samples=samples,
                    active_batch=active, batch_search=batch_search, chain=samples[0]["chain"],
                    naf_window=samples[0]["naf_window"],
                    measured_seconds_per_curve=statistics.median(seconds),
                    projected_seconds_per_curve_1e6=[s * report["reference_b1"] / b1 for s in seconds],
                    **calibration))
                (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                print(f"M{p} B1={b1} {active}/{batch}c {winner['ntt_type']} "
                      f"L={winner['length']} {statistics.median(seconds):.6f} s/curve", flush=True)
        finally:
            telemetry.terminate()
            telemetry.wait()


if __name__ == "__main__":
    main()
