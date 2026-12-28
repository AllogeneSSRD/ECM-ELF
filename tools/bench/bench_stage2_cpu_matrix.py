"""Run CPU Stage 2 performance matrices (full-width, width x B2, and 1/2/4 batch concurrency)."""

from __future__ import annotations

import argparse
import csv
import ctypes as ct
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[2]
REF_0933 = ROOT / "data/benchmarks/stage2_cpu_0933"
INPUTS_DIR = ROOT / "data/stage2/0854/inputs"
DEFAULT_EXE = ROOT / "build_local/cpu/bin/ecm.exe"
DEFAULT_AFFINITY = [0, 2, 4, 6]
BATCH_WIDTHS = (521, 1939, 4667, 7995, 10232, 16272, 19937, 32560, 44497)
BATCH_B2S = (100_000_000, 1_000_000_000, 10_000_000_000, 100_000_000_000)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def power_plan() -> str:
    try:
        out = subprocess.check_output(["powercfg", "/getactivescheme"], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except Exception:
        return "unknown"


def ecm_version_info(exe: Path) -> tuple[str, str]:
    out = subprocess.check_output([str(exe), "stage2", "--target", "cpu", "--version"],
                                  text=True, stderr=subprocess.STDOUT).strip()
    m = re.search(r"ECM-ELF\s+([0-9]+\.[0-9]+\.[0-9]+)", out)
    ver = m.group(1) if m else "current"
    return out, ver


def run_with_peak_memory(cmd: list[str], cwd: Path, log_path: Path) -> tuple[int, float, int]:
    t0 = time.perf_counter()
    peak_ws = 0
    with log_path.open("wb") as log_f:
        with subprocess.Popen(cmd, cwd=cwd, stdout=log_f, stderr=subprocess.STDOUT) as proc:
            if os.name == "nt":
                class Counters(ct.Structure):
                    _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32), ("sizes", ct.c_size_t * 8)]
                counters = Counters()
                counters.size = ct.sizeof(counters)
                while proc.poll() is None:
                    if ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(proc._handle), ct.byref(counters), counters.size):
                        peak_ws = max(peak_ws, int(counters.sizes[0]))
                    time.sleep(0.01)
                if ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(proc._handle), ct.byref(counters), counters.size):
                    peak_ws = max(peak_ws, int(counters.sizes[0]))
            else:
                proc.wait()
            rc = proc.returncode
    elapsed = time.perf_counter() - t0
    return rc, elapsed, peak_ws


def write_minimal_config(cfg_path: Path, affinity: list[int], memory_mib: int) -> None:
    aff = ",".join(str(x) for x in affinity)
    cfg_path.write_text(
        "config_version = 4\n"
        "[shared]\n"
        'log_file = ""\n'
        'tune_file = ""\n'
        f'cpu_affinity = "{aff}"\n'
        "[stage2]\n"
        f"stage2_cpu_memory_mib = {memory_mib}\n"
        "b2_round_chain = false\n"
        "tune_runtime_enabled = false\n",
        encoding="ascii",
    )


def run_single_curve_sample(
    exe: Path,
    cfg: Path,
    item: dict,
    b2: int,
    backend: str,
    threads: int,
    memory_mib: int,
    meta_path: Path,
    work_dir: Path,
) -> dict:
    if meta_path.is_file():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    save_path = (INPUTS_DIR / f"{item['bits']}.save").resolve()
    res_path = work_dir / f"{meta_path.stem}.jsonl"
    log_path = work_dir / f"{meta_path.stem}.log"
    if res_path.exists():
        res_path.unlink()

    cmd = [
        str(exe), "stage2", "--target", "cpu",
        "--config", str(cfg),
        "--backend", backend,
        "--save", str(save_path),
        "--b2", str(b2),
        "--threads", str(threads),
        "--memory-mib", str(memory_mib),
        "--b2-round-chain", "0",
        "--tune-runtime", "0",
        "--curve-workers", "1",
        "--curves", "1",
        "--results", str(res_path),
        "--exponent", str(item["exponent"]),
    ]
    if item.get("known_factor"):
        cmd += ["--known-factor", str(item["known_factor"])]

    rc, wall, peak_ws = run_with_peak_memory(cmd, work_dir, log_path)
    row = None
    if rc == 0 and res_path.is_file():
        lines = [ln for ln in res_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            row = json.loads(lines[0])
    sample = {
        "input_sha256": item["sha256"],
        "state": rc,
        "wall_seconds": wall,
        "peak_working_set_mib": peak_ws / (1024 * 1024) if peak_ws else None,
        "cmd": cmd,
        "row": row,
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(sample, indent=2), encoding="utf-8")
    if rc != 0 or row is None:
        raise RuntimeError(f"Sample failed ({rc}): {meta_path.name}, see {log_path}")
    return sample


def run_paired_suite(
    suite_name: str,
    ref_manifest: Path,
    out_dir: Path,
    exe: Path,
    threads: int,
    memory_mib: int,
    affinity: list[int],
    backends: tuple[str, ...] = ("eds-gw", "gwpoly"),
) -> Path:
    ref = json.loads(ref_manifest.read_text(encoding="utf-8"))
    ver_banner, ver_short = ecm_version_info(exe)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    work_dir = out_dir / "work"
    samples_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    cfg = work_dir / "ecm.toml"
    write_minimal_config(cfg, affinity, memory_mib)

    manifest = {
        "version": ver_banner,
        "executable": str(exe),
        "executable_sha256": sha256_file(exe),
        "dll_sha256": sha256_file(exe.parent / "gwnum.dll") if (exe.parent / "gwnum.dll").is_file() else "",
        "cpu": ref.get("cpu", "AMD Ryzen AI 9 HX 370"),
        "threads": threads,
        "affinity": affinity,
        "memory_mib": memory_mib,
        "control_memory_mib": memory_mib,
        "power": power_plan(),
        "backend_versions": {b: ver_short for b in backends},
        "samples_dir": "samples",
        "inputs": ref["inputs"],
    }
    (out_dir / "matrix.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    total_jobs = sum(len(item["b2"]) * len(backends) for item in ref["inputs"])
    done = 0
    rows_csv: list[dict] = []
    for item in ref["inputs"]:
        bits = item["bits"]
        for b2 in item["b2"]:
            pair: dict[str, dict] = {}
            for backend in backends:
                done += 1
                meta = samples_dir / f"m{bits}-b{b2}-{backend}-1.meta.json"
                cached = meta.is_file()
                sample = run_single_curve_sample(exe, cfg, item, b2, backend, threads, memory_mib, meta, work_dir)
                sec = sample["row"]["stage2-engine"]["seconds"]
                tag = "cached" if cached else "measured"
                print(f"[{suite_name} {done}/{total_jobs}] bits={bits} M{item['exponent']} B2={b2:,} {backend}: {sec:.3f}s ({tag})", flush=True)
                pair[backend] = sample

            eds_eng = pair["eds-gw"]["row"]["stage2-engine"]
            gw_eng = pair["gwpoly"]["row"]["stage2-engine"] if "gwpoly" in pair else None
            row_out = {
                "bits": bits,
                "exponent": item["exponent"],
                "b1": item["b1"],
                "b2": b2,
                "sigma": item["sigma"],
                "threads": threads,
                "memory_mib": memory_mib,
                "eds_samples": 1,
                "eds_seconds": eds_eng["seconds"],
                "eds_d": pair["eds-gw"]["row"]["d"],
                "eds_fft_length": eds_eng.get("fft-length", 0),
                "eds_lanes": eds_eng.get("eds-lanes", ""),
                "eds_cache": eds_eng.get("eds-cache", ""),
                "eds_length": eds_eng.get("polymult-length", ""),
                "eds_planned_mib": round(eds_eng.get("planned-bytes", 0) / (1024 * 1024), 2),
                "eds_outcome": pair["eds-gw"]["row"]["status"],
                "gwnum_samples": 1 if gw_eng else 0,
                "gwnum_seconds": gw_eng["seconds"] if gw_eng else "",
                "gwnum_d": pair["gwpoly"]["row"]["d"] if gw_eng else "",
                "gwnum_fft_length": gw_eng.get("fft-length", 0) if gw_eng else "",
                "gwnum_outcome": pair["gwpoly"]["row"]["status"] if gw_eng else "",
                "ratio_gwnum_over_eds": (gw_eng["seconds"] / eds_eng["seconds"]) if gw_eng else "",
                "comparison": "complete",
            }
            rows_csv.append(row_out)

    csv_path = out_dir / "matrix.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        writer.writeheader()
        writer.writerows(rows_csv)
    print(f"[{suite_name}] wrote {csv_path} ({len(rows_csv)} rows)", flush=True)
    return csv_path


def build_batch_save(src_save: Path, dst_save: Path, count: int) -> None:
    if dst_save.is_file():
        return
    raw = src_save.read_bytes()
    if not raw.endswith(b"\n"):
        raw += b"\n"
    dst_save.write_bytes(raw * count)


def run_batch_concurrency_suite(
    out_dir: Path,
    exe: Path,
    threads: int,
    memory_mib: int,
    affinity: list[int],
    batch_curves: int = 4,
    backend: str = "eds-gw",
) -> Path:
    # Build input lookup from both 0933 manifests so every width has exact exponent/known_factor/b1.
    lookup: dict[int, dict] = {}
    for mf in (REF_0933 / "full-width-historical-b2/matrix.json", REF_0933 / "eds-gw/matrix.json"):
        for item in json.loads(mf.read_text(encoding="utf-8"))["inputs"]:
            lookup[int(item["bits"])] = item

    ver_banner, ver_short = ecm_version_info(exe)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = out_dir / "samples"
    work_dir = out_dir / "work"
    saves_dir = out_dir / "saves"
    for d in (samples_dir, work_dir, saves_dir):
        d.mkdir(parents=True, exist_ok=True)
    cfg = work_dir / "ecm.toml"
    write_minimal_config(cfg, affinity, memory_mib)

    modes = ("1", "2", "4", "auto")
    total_jobs = len(BATCH_WIDTHS) * len(BATCH_B2S) * len(modes)
    done = 0
    rows_csv: list[dict] = []

    for bits in BATCH_WIDTHS:
        item = lookup[bits]
        src_save = (INPUTS_DIR / f"{bits}.save").resolve()
        batch_save = saves_dir / f"{bits}_x{batch_curves}.save"
        build_batch_save(src_save, batch_save, batch_curves)

        for b2 in BATCH_B2S:
            cell_results: dict[str, dict] = {}
            for mode in modes:
                done += 1
                meta_path = samples_dir / f"m{bits}-b{b2}-{backend}-cw{mode}.meta.json"
                if meta_path.is_file():
                    rec = json.loads(meta_path.read_text(encoding="utf-8"))
                    tag = "cached"
                else:
                    res_path = work_dir / f"m{bits}-b{b2}-{backend}-cw{mode}.jsonl"
                    log_path = work_dir / f"m{bits}-b{b2}-{backend}-cw{mode}.log"
                    if res_path.exists():
                        res_path.unlink()
                    cmd = [
                        str(exe), "stage2", "--target", "cpu",
                        "--config", str(cfg),
                        "--backend", backend,
                        "--save", str(batch_save),
                        "--b2", str(b2),
                        "--threads", str(threads),
                        "--memory-mib", str(memory_mib),
                        "--b2-round-chain", "0",
                        "--tune-runtime", "0",
                        "--curve-workers", mode,
                        "--curves", str(batch_curves),
                        "--results", str(res_path),
                        "--exponent", str(item["exponent"]),
                    ]
                    if item.get("known_factor"):
                        cmd += ["--known-factor", str(item["known_factor"])]
                    rc, wall, peak_ws = run_with_peak_memory(cmd, work_dir, log_path)
                    log_text = log_path.read_text(encoding="utf-8", errors="replace")
                    if rc != 0:
                        raise RuntimeError(f"Batch run failed ({rc}): {meta_path.name}, see {log_path}")
                    json_rows = [json.loads(ln) for ln in res_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                    if len(json_rows) != batch_curves:
                        raise RuntimeError(f"Expected {batch_curves} rows, got {len(json_rows)} in {res_path}")
                    eng_secs = [r["stage2-engine"]["seconds"] for r in json_rows]
                    sched_m = re.search(r"stage2_curve_schedule:.*?mode=(\S+).*?reason=(\S+)", log_text)
                    cw_m = re.search(r"curve_workers=(\d+)\s+threads_per_curve=(\d+)\s+memory_mib_per_curve=(\d+)", log_text)
                    if cw_m:
                        eff_cw = int(cw_m.group(1))
                        eff_tc = int(cw_m.group(2))
                        eff_mc = int(cw_m.group(3))
                        eff_mode = f"{eff_cw}x{eff_tc}T"
                    elif sched_m:
                        eff_mode = sched_m.group(1)
                        eff_cw = int(eff_mode.split("x")[0])
                        eff_tc = int(eff_mode.split("x")[1].rstrip("T"))
                        eff_mc = memory_mib // max(1, eff_cw)
                    else:
                        eff_cw = 1 if mode == "1" else int(mode) if mode.isdigit() else 1
                        eff_tc = threads // eff_cw
                        eff_mc = memory_mib // eff_cw
                        eff_mode = f"{eff_cw}x{eff_tc}T"
                    first_eng = json_rows[0]["stage2-engine"]
                    rec = {
                        "bits": bits,
                        "exponent": item["exponent"],
                        "b1": item["b1"],
                        "b2": b2,
                        "backend": backend,
                        "requested_mode": mode,
                        "effective_mode": eff_mode,
                        "effective_cw": eff_cw,
                        "effective_tc": eff_tc,
                        "memory_mib_per_curve": eff_mc,
                        "schedule_reason": sched_m.group(2) if sched_m else "",
                        "curves": batch_curves,
                        "batch_wall_seconds": wall,
                        "wall_per_curve": wall / batch_curves,
                        "slot_engine_median_s": median(eng_secs),
                        "slot_engine_min_s": min(eng_secs),
                        "slot_engine_max_s": max(eng_secs),
                        "d": json_rows[0]["d"],
                        "eds_length": first_eng.get("polymult-length", 0),
                        "eds_lanes": first_eng.get("eds-lanes", 0),
                        "eds_cache": first_eng.get("eds-cache", 0),
                        "planned_mib_per_slot": round(first_eng.get("planned-bytes", 0) / (1024 * 1024), 2),
                        "peak_ws_mib": round(peak_ws / (1024 * 1024), 2) if peak_ws else 0.0,
                    }
                    meta_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
                    tag = "measured"
                cell_results[mode] = rec
                print(
                    f"[batch {done}/{total_jobs}] bits={bits} M{item['exponent']} B2={b2:,} cw={mode}->{rec['effective_mode']}: "
                    f"wall/c={rec['wall_per_curve']:.3f}s (batch={rec['batch_wall_seconds']:.2f}s, cache={rec['eds_cache']}, "
                    f"plan={rec['planned_mib_per_slot']}MiB) ({tag})",
                    flush=True,
                )

            base = cell_results["1"]["wall_per_curve"]
            r1, r2, r4, ra = cell_results["1"], cell_results["2"], cell_results["4"], cell_results["auto"]
            best_mode, best_rec = min(
                (("1x4T", r1), ("2x2T", r2), ("4x1T", r4)),
                key=lambda kv: kv[1]["wall_per_curve"],
            )
            rows_csv.append({
                "bits": bits,
                "exponent": item["exponent"],
                "b1": item["b1"],
                "b2": b2,
                "backend": backend,
                "threads": threads,
                "memory_mib": memory_mib,
                "curves": batch_curves,
                "cw1_wall_per_curve": r1["wall_per_curve"],
                "cw2_wall_per_curve": r2["wall_per_curve"],
                "cw4_wall_per_curve": r4["wall_per_curve"],
                "auto_wall_per_curve": ra["wall_per_curve"],
                "cw2_speedup": base / r2["wall_per_curve"],
                "cw4_speedup": base / r4["wall_per_curve"],
                "auto_speedup": base / ra["wall_per_curve"],
                "best_mode": best_mode,
                "best_speedup": base / best_rec["wall_per_curve"],
                "best_wall_per_curve": best_rec["wall_per_curve"],
                "auto_mode": ra["effective_mode"],
                "auto_reason": ra["schedule_reason"],
                "cw1_cache": r1["eds_cache"],
                "cw2_cache": r2["eds_cache"],
                "cw4_cache": r4["eds_cache"],
                "cw1_planned_mib": r1["planned_mib_per_slot"],
                "cw2_planned_mib": r2["planned_mib_per_slot"],
                "cw4_planned_mib": r4["planned_mib_per_slot"],
                "cw1_peak_ws_mib": r1["peak_ws_mib"],
                "cw2_peak_ws_mib": r2["peak_ws_mib"],
                "cw4_peak_ws_mib": r4["peak_ws_mib"],
            })

    summary = {
        "version": ver_banner,
        "short_version": ver_short,
        "executable": str(exe),
        "executable_sha256": sha256_file(exe),
        "threads": threads,
        "affinity": affinity,
        "memory_mib": memory_mib,
        "batch_curves": batch_curves,
        "backend": backend,
        "power": power_plan(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    csv_path = out_dir / "matrix.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        writer.writeheader()
        writer.writerows(rows_csv)
    print(f"[batch-concurrency] wrote {csv_path} ({len(rows_csv)} rows)", flush=True)
    return csv_path


def plot_and_publish(out_dir: Path, baseline_dir: Path, publish: bool) -> None:
    bench_tools = Path(__file__).resolve().parent
    attachments = ROOT / "docs/performance/attachments"
    figs_dir = out_dir / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)

    # 1) Full-width 16-point overlay (same filename replacement for git diff)
    fw_csv = out_dir / "full-width-historical-b2/matrix.csv"
    if fw_csv.is_file():
        subprocess.run(
            [
                sys.executable, str(bench_tools / "plot_stage2_cpu_full_width.py"),
                "--overlay", str(fw_csv),
                "--out-dir", str(figs_dir),
                "--stem", "stage2-edwards-cpu-gpu-full-0933-overlay",
            ],
            check=True,
        )

    # 2) 49-cell width x B2 matrix (time + ratio) via plot_stage2_eds_gw_matrix.py
    eds_manifest = out_dir / "eds-gw/matrix.json"
    if eds_manifest.is_file():
        subprocess.run(
            [
                sys.executable, str(bench_tools / "plot_stage2_eds_gw_matrix.py"),
                str(eds_manifest),
                "--out-dir", str(figs_dir),
                "--csv-out", str(out_dir / "eds-gw/matrix.csv"),
            ],
            check=True,
        )
        # 3) Version comparison vs baseline (same filename: stage2-cpu-versions-fixed.png)
        base_manifest = baseline_dir / "eds-gw/matrix.json"
        if base_manifest.is_file() and base_manifest.resolve() != eds_manifest.resolve():
            subprocess.run(
                [
                    sys.executable, str(bench_tools / "plot_stage2_cpu_versions.py"),
                    str(base_manifest),
                    str(eds_manifest),
                    "--output", str(figs_dir / "stage2-cpu-versions-fixed"),
                ],
                check=True,
            )

    # 4) 1/2/4 batch concurrency matrix via plot_stage2_eds_gw_matrix.py --batch-concurrency
    batch_csv = out_dir / "batch-concurrency/matrix.csv"
    if batch_csv.is_file():
        subprocess.run(
            [
                sys.executable, str(bench_tools / "plot_stage2_eds_gw_matrix.py"),
                "--batch-concurrency", str(batch_csv),
                "--out-dir", str(figs_dir),
            ],
            check=True,
        )

    if publish:
        attachments.mkdir(parents=True, exist_ok=True)
        published_names = (
            "stage2-edwards-cpu-gpu-full-0933-overlay-log.png",
            "stage2-edwards-cpu-gpu-full-0933-overlay-linear.png",
            "stage2-eds-gw-width-b2-time.png",
            "stage2-eds-gw-width-b2-ratio.png",
            "stage2-cpu-versions-fixed.png",
            "stage2-cpu-batch-concurrency-curves.png",
            "stage2-cpu-batch-concurrency-heatmap.png",
        )
        for name in published_names:
            src = figs_dir / name
            if src.is_file():
                shutil.copyfile(src, attachments / name)
                print(f"[publish] {attachments / name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--out", type=Path, default=ROOT / "data/benchmarks/stage2_cpu_01063")
    parser.add_argument("--baseline", type=Path, default=REF_0933,
                        help="Historical baseline benchmark directory for version comparison plots")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory-mib", type=int, default=4096)
    parser.add_argument("--affinity", default="0,2,4,6")
    parser.add_argument("--suite", choices=("full-width", "eds-gw", "batch-concurrency", "all", "none"), default="all")
    parser.add_argument("--plot", action="store_true", help="Render all figures using unified tools/bench plotters")
    parser.add_argument("--publish", action="store_true", help="Copy rendered PNGs to docs/performance/attachments/ (same filenames)")
    args = parser.parse_args()
    affinity = [int(x) for x in args.affinity.split(",") if x.strip()]

    if args.suite in ("full-width", "all"):
        run_paired_suite(
            "full-width",
            REF_0933 / "full-width-historical-b2/matrix.json",
            args.out / "full-width-historical-b2",
            args.exe, args.threads, args.memory_mib, affinity,
        )
    if args.suite in ("eds-gw", "all"):
        run_paired_suite(
            "eds-gw",
            REF_0933 / "eds-gw/matrix.json",
            args.out / "eds-gw",
            args.exe, args.threads, args.memory_mib, affinity,
        )
    if args.suite in ("batch-concurrency", "all"):
        run_batch_concurrency_suite(
            args.out / "batch-concurrency",
            args.exe, args.threads, args.memory_mib, affinity,
        )
    if args.plot or args.publish:
        plot_and_publish(args.out, args.baseline, args.publish)


if __name__ == "__main__":
    main()
