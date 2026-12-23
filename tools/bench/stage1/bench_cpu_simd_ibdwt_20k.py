#!/usr/bin/env python3
"""Benchmark CPU Stage1 Edwards (<20,000 bits) on a pinned logical core (default: CPU 7).

Follows the Edwards main-chart specification in docs/performance/STAGE1.md:
- Full Mersenne exponents 2^p - 1 covering all Prime95, NTT 0.76.9, and 0.82.1_types
  sampling points below 20,000 bits (35 widths, 61..19937).
- Two independent processes per (backend, width) using sigma = 20260922 and 20261922,
  reporting median, min, and max normalized to B1 = 1,000,000 (s / curve).
- Measures pure Stage1 main loop time via ECM_EDWARDS_NAF_TIMING=1 (for simd_ibdwt,
  ifma, scalar) alongside full process wall clock (with isolated temp exponent cache)
  for all backends including gwnum.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EXE = ROOT / "build_local/opencl/bin/ecm.exe"
DEFAULT_OUT = ROOT / "data/experiments/stage1_cpu_simd_ibdwt_20k_core7"

# Union of Edwards main-chart Prime95 (<20K), NTT 0.76.9 (<20K), and 0.82.1_types (<20K).
EXPONENTS_20K = [
    61, 107, 127, 233, 251, 461, 503, 521, 919, 1009, 1279, 1789, 2003,
    2539, 3001, 3391, 4001, 4003, 5003, 6011, 6653, 7001, 8011, 8191,
    9239, 9689, 10267, 11987, 12511, 14401, 16001, 16319, 17807, 18959, 19937,
]

SIGMAS = (20260922, 20261922)


def sha256_file(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def choose_b1(backend: str, p: int) -> int:
    """Select step-ladder B1 targeting ~1.5-3.5s main loop per batch."""
    if backend in ("simd_ibdwt_avx512", "simd_ibdwt_avx2"):
        if p <= 251:
            return 1_000_000
        if p <= 521:
            return 500_000
        if p <= 1009:
            return 300_000
        if p <= 2539:
            return 200_000
        if p <= 5003:
            return 100_000
        if p <= 9689:
            return 50_000
        return 25_000
    if backend == "ifma":
        if p <= 251:
            return 1_000_000
        if p <= 521:
            return 500_000
        if p <= 1009:
            return 300_000
        if p <= 2539:
            return 100_000
        if p <= 5003:
            return 50_000
        if p <= 9689:
            return 20_000
        return 6_000
    if backend == "gwnum":
        if p <= 1279:
            return 400_000
        if p <= 5003:
            return 300_000
        if p <= 9689:
            return 200_000
        return 100_000
    if backend == "scalar":
        if p <= 521:
            return 500_000
        if p <= 1279:
            return 300_000
        if p <= 2539:
            return 100_000
        if p <= 5003:
            return 40_000
        if p <= 10240:
            return 15_000
        return 3_000
    raise ValueError(f"Unknown backend: {backend}")


def backend_spec(backend: str):
    if backend == "simd_ibdwt_avx512":
        return ("simd_ibdwt", 8, {})
    if backend == "simd_ibdwt_avx2":
        return ("simd_ibdwt", 4, {"ECM_IBDWT_ISA": "avx2"})
    if backend == "ifma":
        return ("simd", 8, {})
    if backend == "gwnum":
        return ("gwnum", 1, {})
    if backend == "scalar":
        return ("scalar", 1, {})
    raise ValueError(f"Unknown backend: {backend}")


def run_single(
    exe: Path,
    cache_dir: Path,
    tmp_dir: Path,
    save_path: Path,
    p: int,
    backend: str,
    b1: int,
    sigma: int,
    affinity: str,
):
    impl, curves, extra_env = backend_spec(backend)
    if save_path.exists():
        save_path.unlink()
    for stale in tmp_dir.glob("*"):
        if stale.is_file():
            stale.unlink()
    env = os.environ.copy()
    env.pop("ECM_IBDWT_ISA", None)
    env["ECM_EDWARDS_NAF_TIMING"] = "1"
    env.update(extra_env)

    cmd = [
        str(exe),
        "--target", "cpu",
        "--curve", "ed",
        "--impl", impl,
        "--cpu-threads", "1",
        "--affinity", affinity,
        "--ckpt", "0",
        "--tmp-dir", str(tmp_dir),
        "--exp-cache", str(cache_dir),
        "-gpucurves", str(curves),
        "--sigma", str(sigma),
        "-save", str(save_path),
        str(b1), str(b1),
    ]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, input=f"2^{p}-1\n", text=True, capture_output=True, env=env)
    wall_s = time.perf_counter() - t0
    if res.returncode not in (0, 2, 8):
        raise RuntimeError(
            f"Run failed: backend={backend} p={p} b1={b1} sigma={sigma} rc={res.returncode}\n"
            f"STDERR:\n{res.stderr[-1500:]}\nSTDOUT:\n{res.stdout[-1500:]}"
        )

    combined = res.stdout + "\n" + res.stderr
    loop_matches = [float(m.group(1)) for m in re.finditer(r"\[naf-window\]\s+cpu_loop_seconds=([0-9.eE+-]+)", combined)]
    gw_matches = [float(m.group(1)) for m in re.finditer(r"cpu_stage1_loop:.*?\bworker_seconds=([0-9.eE+-]+)", combined)]
    if backend == "gwnum" and gw_matches:
        loop_s = sum(gw_matches)
    else:
        loop_s = sum(loop_matches) if loop_matches else None

    fft_len = None
    odd_m = None
    maxerr = None
    naf_w = None
    m_plan = re.search(r"ibdwt plan\s*:\s*M\d+\s+FFT=(\d+)\s+\(odd_m=(\d+)\).*?maxerr=([0-9.eE+-]+)", res.stdout)
    if m_plan:
        fft_len = int(m_plan.group(1))
        odd_m = int(m_plan.group(2))
        maxerr = float(m_plan.group(3))
    m_w = re.search(r"\bnaf=(\d+)\b", res.stdout)
    if m_w:
        naf_w = int(m_w.group(1))
    m_gw = re.search(r"GWNUM Stage1:.*?fft=(\S+)", res.stdout)
    gw_fft = m_gw.group(1) if m_gw else None

    if backend.startswith("simd_ibdwt"):
        if fft_len is None:
            raise RuntimeError(
                f"Expected ibdwt plan (no scalar fallback) for {backend} M{p} sigma={sigma}!\n"
                f"STDOUT:\n{res.stdout[-1500:]}"
            )
        if loop_s is None:
            raise RuntimeError(f"Missing cpu_loop_seconds for {backend} M{p} sigma={sigma}")

    if backend == "ifma":
        if "fallback" in combined.lower() or len(loop_matches) > 1:
            raise RuntimeError(f"IFMA setup fallback/split for M{p} sigma={sigma}")
    if backend == "gwnum" and loop_s is None:
        raise RuntimeError(f"GWNUM setup hit factor / missing worker_seconds for M{p} sigma={sigma}")
    if backend in ("ifma", "scalar") and p <= 10240 and loop_s is None:
        # Wide scalar (>10240) uses mpz binary path without [naf-window] loop timer.
        raise RuntimeError(f"Missing cpu_loop_seconds for {backend} M{p} sigma={sigma}")

    primary_s = loop_s if loop_s is not None else wall_s
    scale = 1_000_000.0 / float(b1)
    return {
        "p": p,
        "b1": b1,
        "sigma": sigma,
        "curves": curves,
        "wall_s": wall_s,
        "loop_s": loop_s,
        "primary_s": primary_s,
        "wall_s_per_curve_1e6": (wall_s / curves) * scale,
        "loop_s_per_curve_1e6": (loop_s / curves) * scale if loop_s is not None else None,
        "primary_s_per_curve_1e6": (primary_s / curves) * scale,
        "fft_len": fft_len,
        "odd_m": odd_m,
        "naf_w": naf_w,
        "maxerr": maxerr,
        "gw_fft": gw_fft,
        "returncode": res.returncode,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=DEFAULT_EXE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--affinity", default="7", help="Logical CPU affinity (default: 7)")
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["simd_ibdwt_avx512", "simd_ibdwt_avx2", "ifma", "gwnum", "scalar"],
    )
    parser.add_argument("--rounds", type=int, default=2, choices=(1, 2))
    parser.add_argument("--exponents", type=int, nargs="*", default=None)
    parser.add_argument("--resume", action="store_true", help="Reuse completed backends in existing summary.json")
    args = parser.parse_args()

    exe = args.exe.resolve(strict=True)
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "exp_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / "tmp.save"

    exponents = args.exponents if args.exponents else list(EXPONENTS_20K)
    sigmas = SIGMAS[: args.rounds]

    existing_modes = {}
    summary_path = out_dir / "summary.json"
    if args.resume and summary_path.exists():
        prev = json.loads(summary_path.read_text(encoding="utf-8"))
        if prev.get("exe_sha256") == sha256_file(exe) and prev.get("affinity") == args.affinity:
            existing_modes = prev.get("modes", {})

    # Pre-warm exponent cache across all unique B1 values so wall_s excludes cold lcm(1..B1).
    unique_b1 = sorted({
        choose_b1(b, p)
        for b in args.backends
        for p in exponents
        if not (b == "scalar" and p > 10267) and b not in existing_modes
    })
    if unique_b1:
        print(f"Pre-warming exponent cache for {len(unique_b1)} B1 levels: {unique_b1}", flush=True)
        for b1 in unique_b1:
            run_single(exe, cache_dir, tmp_dir, save_path, 127, "simd_ibdwt_avx512", b1, SIGMAS[0], args.affinity)

    ver_proc = subprocess.run([str(exe), "--version"], text=True, capture_output=True)
    version_str = (ver_proc.stdout or ver_proc.stderr).strip()

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "exe": str(exe),
        "exe_version": version_str,
        "exe_sha256": sha256_file(exe),
        "gwnum_sha256": sha256_file(exe.with_name("gwnum.dll")),
        "affinity": args.affinity,
        "rounds": args.rounds,
        "sigmas": list(sigmas),
        "exponents": exponents,
        "modes": dict(existing_modes),
    }

    for backend in args.backends:
        if backend in existing_modes:
            print(f"\n=== Backend: {backend} (reusing {len(existing_modes[backend])} points from summary.json) ===", flush=True)
            continue
        print(f"\n=== Backend: {backend} (CPU affinity={args.affinity}, rounds={args.rounds}) ===", flush=True)
        print(f"{'p':>5} {'FFT':>4} {'w':>2} {'B1':>7} | {'loop_med':>9} {'loop_min':>9} {'loop_max':>9} | {'wall_med':>9} | {'maxerr':>8}", flush=True)
        print("-" * 82, flush=True)
        mode_records = []
        for p in exponents:
            if backend == "scalar" and p > 10267:
                continue
            b1 = choose_b1(backend, p)
            runs = []
            for sigma in sigmas:
                # If a tiny factor hits during table setup, bump sigma to keep full-batch timing.
                cur_sigma = sigma
                for attempt in range(8):
                    try:
                        rec = run_single(exe, cache_dir, tmp_dir, save_path, p, backend, b1, cur_sigma, args.affinity)
                        runs.append(rec)
                        break
                    except RuntimeError as exc:
                        msg = str(exc)
                        retryable = (
                            "Expected ibdwt plan" in msg
                            or "setup or dictionary failed" in msg
                            or "IFMA setup fallback" in msg
                            or "GWNUM setup hit factor" in msg
                            or "Missing cpu_loop_seconds" in msg
                        )
                        if retryable and attempt < 7:
                            cur_sigma += 1000
                            continue
                        raise
            prim_vals = [r["primary_s_per_curve_1e6"] for r in runs]
            wall_vals = [r["wall_s_per_curve_1e6"] for r in runs]
            loop_vals = [r["loop_s_per_curve_1e6"] for r in runs if r["loop_s_per_curve_1e6"] is not None]
            agg = {
                "p": p,
                "b1": b1,
                "curves": runs[0]["curves"],
                "fft_len": runs[0]["fft_len"],
                "odd_m": runs[0]["odd_m"],
                "naf_w": runs[0]["naf_w"],
                "maxerr": max((r["maxerr"] for r in runs if r["maxerr"] is not None), default=None),
                "timing_kind": "cpu_loop" if len(loop_vals) == len(runs) else "process_wall",
                "median_s_per_curve_1e6": statistics.median(prim_vals),
                "min_s_per_curve_1e6": min(prim_vals),
                "max_s_per_curve_1e6": max(prim_vals),
                "median_wall_s_per_curve_1e6": statistics.median(wall_vals),
                "min_wall_s_per_curve_1e6": min(wall_vals),
                "max_wall_s_per_curve_1e6": max(wall_vals),
                "runs": runs,
            }
            mode_records.append(agg)
            fft_s = str(agg["fft_len"]) if agg["fft_len"] is not None else "-"
            w_s = str(agg["naf_w"]) if agg["naf_w"] is not None else "-"
            err_s = f"{agg['maxerr']:.5f}" if agg["maxerr"] is not None else "-"
            print(
                f"{p:5d} {fft_s:>4} {w_s:>2} {b1:7d} | "
                f"{agg['median_s_per_curve_1e6']:9.4f} {agg['min_s_per_curve_1e6']:9.4f} {agg['max_s_per_curve_1e6']:9.4f} | "
                f"{agg['median_wall_s_per_curve_1e6']:9.4f} | {err_s:>8}",
                flush=True,
            )
        summary["modes"][backend] = mode_records
        # Persist incrementally after each backend completes.
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Write flat CSV matrix for easy inspection and downstream regression diffing.
    csv_path = out_dir / "matrix_20k_core7.csv"
    by_mode = {m: {r["p"]: r for r in recs} for m, recs in summary["modes"].items()}
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fields = [
            "p", "fft_len", "odd_m", "naf_w_512", "maxerr_512",
            "ibdwt_avx512_loop", "ibdwt_avx512_wall",
            "ibdwt_avx2_loop", "ibdwt_avx2_wall",
            "ifma_loop", "ifma_wall",
            "gwnum_loop", "gwnum_wall",
            "scalar_loop", "scalar_wall",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for p in exponents:
            r512 = by_mode.get("simd_ibdwt_avx512", {}).get(p, {})
            r2 = by_mode.get("simd_ibdwt_avx2", {}).get(p, {})
            rif = by_mode.get("ifma", {}).get(p, {})
            rgw = by_mode.get("gwnum", {}).get(p, {})
            rsc = by_mode.get("scalar", {}).get(p, {})
            fmt = lambda d, k: f"{d[k]:.6f}" if k in d and d[k] is not None else ""
            writer.writerow({
                "p": p,
                "fft_len": r512.get("fft_len", ""),
                "odd_m": r512.get("odd_m", ""),
                "naf_w_512": r512.get("naf_w", ""),
                "maxerr_512": f"{r512['maxerr']:.6f}" if r512.get("maxerr") is not None else "",
                "ibdwt_avx512_loop": fmt(r512, "median_s_per_curve_1e6"),
                "ibdwt_avx512_wall": fmt(r512, "median_wall_s_per_curve_1e6"),
                "ibdwt_avx2_loop": fmt(r2, "median_s_per_curve_1e6"),
                "ibdwt_avx2_wall": fmt(r2, "median_wall_s_per_curve_1e6"),
                "ifma_loop": fmt(rif, "median_s_per_curve_1e6"),
                "ifma_wall": fmt(rif, "median_wall_s_per_curve_1e6"),
                "gwnum_loop": fmt(rgw, "median_s_per_curve_1e6"),
                "gwnum_wall": fmt(rgw, "median_wall_s_per_curve_1e6"),
                "scalar_loop": fmt(rsc, "median_s_per_curve_1e6"),
                "scalar_wall": fmt(rsc, "median_wall_s_per_curve_1e6"),
            })
    print(f"\nWrote {out_dir / 'summary.json'} and {csv_path}", flush=True)


if __name__ == "__main__":
    main()
