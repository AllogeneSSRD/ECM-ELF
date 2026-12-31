"""Paired P-1 Stage 2 performance benchmark and plotter: ECM-ELF vs Prime95.

Runs both Prime95 (polymult) and ECM-ELF (gwnum RLP-Chirp) from identical
Stage 1 saves on the same pinned logical CPUs and memory budget, aligning each
cell to Prime95's actual completed B2 bound, and renders matching-style
comparison curves and a width x B2 speedup heatmap.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FuncFormatter
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.prime95 import evidence, run as p95run  # noqa: E402

DEFAULT_P95 = Path(r"D:\code\GIMPS\p95v3107b01.win64\prime95.exe")
DEFAULT_ECM = REPO / "build_local/cpu/bin/ecm.exe"

# 13 Mersenne targets spanning 521..500,009 bits (mirroring docs/performance/STAGE2.md).
CASES = (
    {"p": 521, "bits": 521, "b1": 1000, "known": (),
     "b2_list": (10**8, 10**9, 10**10, 10**11)},
    {"p": 2003, "bits": 1939, "b1": 1000, "known": ("26400611218791062263",),
     "b2_list": (10**8, 10**9, 10**10, 10**11)},
    {"p": 5003, "bits": 4667, "b1": 1000,
     "known": ("226024016418421435298344442894288706759183133013891943201151261634794580524042962593009658426023377823",),
     "b2_list": (10**8, 10**9, 10**10, 10**11)},
    {"p": 8011, "bits": 7995, "b1": 1000, "known": ("80111",),
     "b2_list": (10**8, 10**9, 10**10, 10**11)},
    {"p": 16319, "bits": 16272, "b1": 1000, "known": ("270811405193137",),
     "b2_list": (10**8, 10**9, 10**10, 10**11)},
    {"p": 19937, "bits": 19937, "b1": 1000, "known": (),
     "b2_list": (10**8, 10**9, 10**10, 10**11)},
    {"p": 32749, "bits": 32710, "b1": 1000, "known": ("817023623953",),
     "b2_list": (10**8, 10**9, 10**10, 10**11)},
    {"p": 44497, "bits": 44497, "b1": 1000, "known": (),
     "b2_list": (10**8, 10**9, 10**10, 10**11)},
    {"p": 65521, "bits": 65482, "b1": 1000, "known": ("790298445919",),
     "b2_list": (10**8, 10**9, 10**10, 10**11)},
    {"p": 106501, "bits": 106478, "b1": 1000, "known": ("15975151",),
     "b2_list": (10**8, 10**9, 10**10)},
    {"p": 131071, "bits": 131008, "b1": 1000, "known": ("231733529", "64296354767"),
     "b2_list": (10**8, 10**9, 10**10)},
    {"p": 262139, "bits": 262139, "b1": 1000, "known": (),
     "b2_list": (10**8, 10**9, 10**10)},
    {"p": 393241, "bits": 393177, "b1": 1000, "known": ("27526871", "774982846679"),
     "b2_list": (10**8, 10**9)},
    {"p": 500009, "bits": 499986, "b1": 1000, "known": ("16000289",),
     "b2_list": (10**8, 10**9)},
)

ECM_COMPLETE_RE = re.compile(
    r"pm1_stage2_complete:\s+M(\d+)\s+B1=(\d+)\s+B2=(\d+)\s+D=(\d+)\s+"
    r"poly=(\d+)x(\d+)\s+fft=(\d+)\s+init_s=([\d.]+)\s+main_s=([\d.]+)\s+"
    r"gcd_s=([\d.]+)\s+maxerr=([\d.]+)\s+result=(\S+)"
)


def pm1_task_line(p: int, b1: int, b2: int, known: tuple[str, ...]) -> str:
    s = f"Pminus1=1,2,{p},-1,{b1},{b2}"
    if known:
        s += ',"' + ",".join(known) + '"'
    return s


def ensure_stage1_save(case: dict, p95_exe: Path, base_dir: Path, cpus: str) -> Path:
    save_name = evidence.pm1_save_name(case["p"])
    s1_dir = base_dir / f"M{case['p']}"
    save_path = s1_dir / save_name
    if save_path.is_file():
        return save_path
    if s1_dir.exists():
        shutil.rmtree(s1_dir)
    task = pm1_task_line(case["p"], case["b1"], case["b1"], case["known"])
    cmd = [
        sys.executable, "-B", str(REPO / "tools/prime95/run.py"), "stage1",
        "--task", task, "--exe", str(p95_exe), "--output", str(s1_dir),
        "--cpus", cpus.split(",")[0], "--timeout", "120",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if not save_path.is_file():
        raise RuntimeError(f"Prime95 Stage1 failed for M{case['p']}: rc={r.returncode}\n{r.stdout}\n{r.stderr}")
    return save_path


def run_prime95_stage2(case: dict, req_b2: int, save_path: Path, p95_exe: Path,
                       out_dir: Path, cpus: str, memory_mib: int, timeout: int) -> dict:
    meas_path = out_dir / "measurement.json"
    if meas_path.is_file():
        return json.loads(meas_path.read_text(encoding="utf-8"))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    task = pm1_task_line(case["p"], case["b1"], req_b2, case["known"])
    cmd = [
        sys.executable, "-B", str(REPO / "tools/prime95/run.py"), "stage2",
        "--task", task, "--exe", str(p95_exe), "--output", str(out_dir),
        "--resume-save", str(save_path), "--cpus", cpus,
        "--memory", str(memory_mib), "--p1-method", "polymult",
        "--timeout", str(timeout),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not meas_path.is_file():
        raise RuntimeError(f"Prime95 Stage2 failed M{case['p']} B2={req_b2}: rc={r.returncode}\n{r.stdout}\n{r.stderr}")
    return json.loads(meas_path.read_text(encoding="utf-8"))


def run_ecm_stage2(case: dict, target_b2: int, save_path: Path, ecm_exe: Path,
                   out_dir: Path, cpus: str, memory_mib: int, timeout: int) -> dict:
    res_path = out_dir / "ecm_result.json"
    if res_path.is_file():
        return json.loads(res_path.read_text(encoding="utf-8"))
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    live_save = out_dir / save_path.name
    shutil.copyfile(save_path, live_save)
    cpu_list = [int(c) for c in cpus.split(",")]
    cmd = [
        str(ecm_exe), "stage2",
        "--pm1-save", str(live_save),
        "--exponent", str(case["p"]),
        "--b2", str(target_b2),
        "--threads", str(len(cpu_list)),
        "--memory-mib", str(memory_mib),
        "--pm1-ckpt-seconds", "0",
    ]
    for f in case["known"]:
        cmd.extend(["--known-factor", f])
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        p95run.windows_affinity(proc, cpu_list, set_mask=True)
    except Exception:
        pass
    stdout, stderr = proc.communicate(timeout=timeout)
    wall = time.perf_counter() - t0
    (out_dir / "stdout.log").write_text(stdout, encoding="utf-8")
    (out_dir / "stderr.log").write_text(stderr, encoding="utf-8")
    m = ECM_COMPLETE_RE.search(stdout)
    if proc.returncode != 0 or not m:
        raise RuntimeError(f"ECM-ELF Stage2 failed M{case['p']} B2={target_b2}: rc={proc.returncode}\n{stdout}\n{stderr}")
    init_s = float(m.group(8))
    main_s = float(m.group(9))
    gcd_s = float(m.group(10))
    data = {
        "p": int(m.group(1)),
        "b1": int(m.group(2)),
        "actual_b2": int(m.group(3)),
        "d": int(m.group(4)),
        "poly1": int(m.group(5)),
        "poly2": int(m.group(6)),
        "fft": int(m.group(7)),
        "init_s": init_s,
        "main_s": main_s,
        "gcd_s": gcd_s,
        "seconds": init_s + main_s + gcd_s,
        "wall_s": wall,
        "maxerr": float(m.group(11)),
        "result": m.group(12),
    }
    res_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def fmt_b2_label(b2: int) -> str:
    exp = int(round(math.log10(b2)))
    return rf"$B_2 = 10^{{{exp}}}$"


def fmt_bits_short(bits: int) -> str:
    if bits >= 100000:
        return f"{bits / 1000:.0f}K"
    if bits >= 10000:
        return f"{bits / 1000:.1f}K"
    return f"{bits:,}"


def plot_results(rows: list[dict], fig_dir: Path, title_meta: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 10,
        "font.weight": "normal",
        "axes.titleweight": "normal",
        "axes.labelweight": "normal",
    })

    b2_tiers = sorted({int(r["requested_b2"]) for r in rows})
    widths = sorted({int(r["bits"]) for r in rows})
    width_to_p = {int(r["bits"]): int(r["p"]) for r in rows}

    # --- Figure 1a (log y-axis) & 1b (linear y-axis): Faceted timing curves across B2 tiers ---
    for yscale, fname, scale_label in (
        ("log", "stage2-pm1-vs-prime95-time-log.png", "Log Scale"),
        ("linear", "stage2-pm1-vs-prime95-time-linear.png", "Linear Scale"),
    ):
        ncols = 2
        nrows = math.ceil(len(b2_tiers) / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(12.4, 4.3 * nrows), dpi=180, squeeze=False)
        for idx, b2 in enumerate(b2_tiers):
            ax = axes[idx // ncols][idx % ncols]
            sub = sorted([r for r in rows if int(r["requested_b2"]) == b2], key=lambda x: int(x["bits"]))
            xs = [int(r["bits"]) for r in sub]
            y_ecm = [float(r["ecm_seconds"]) for r in sub]
            y_p95 = [float(r["p95_seconds"]) for r in sub]
            ax.plot(xs, y_p95, color="#b2182b", marker="s", markersize=5.2, linewidth=1.6,
                    linestyle="--", label="Prime95 31.7 b01 (polymult)")
            ax.plot(xs, y_ecm, color="#2166ac", marker="o", markersize=5.2, linewidth=1.8,
                    linestyle="-", label="ECM-ELF 0.109.1 (GWNUM RLP-Chirp)")
            ax.set_xscale("log")
            ax.set_yscale(yscale)
            if yscale == "linear":
                ax.set_ylim(bottom=0.0)
            ax.set_title(fmt_b2_label(b2), fontsize=11, pad=7)
            ax.set_xlabel("Target modulus width (bits)", fontsize=9.5)
            ax.set_ylabel("Stage 2 time (s)", fontsize=9.5)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_bits_short(int(round(v))) if v >= 100 else ""))
            ax.grid(True, which="major", color="#d9d9d9", linewidth=0.7)
            ax.grid(True, which="minor", color="#efefef", linewidth=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if idx == 0:
                leg_loc = "upper right" if yscale == "linear" else "lower right"
                ax.legend(frameon=True, facecolor="white", edgecolor="#dddddd", fontsize=9, loc=leg_loc)
        for idx in range(len(b2_tiers), nrows * ncols):
            axes[idx // ncols][idx % ncols].axis("off")
        fig.suptitle(f"P-1 Stage 2 Wall Time ({scale_label}): ECM-ELF vs Prime95 ({title_meta})", fontsize=12, y=0.985)
        fig.tight_layout(rect=(0, 0, 1, 0.955))
        fig.savefig(fig_dir / fname, dpi=180)
        plt.close(fig)

    # --- Figure 2: Width x B2 Speedup Heatmap (matching ECM Stage 2 square-cell style) ---
    grid = np.full((len(b2_tiers), len(widths)), np.nan, dtype=float)
    cell_text = [["" for _ in widths] for _ in b2_tiers]
    lookup = {(int(r["bits"]), int(r["requested_b2"])): r for r in rows}
    for i, b2 in enumerate(b2_tiers):
        for j, w in enumerate(widths):
            r = lookup.get((w, b2))
            if not r:
                continue
            ratio = float(r["p95_over_ecm"])
            grid[i, j] = math.log2(ratio)
            cell_text[i][j] = f"{ratio:.2f}\u00d7"

    vmax = math.log2(4.0)
    grid_clipped = np.where(np.isfinite(grid), np.clip(grid, -vmax, vmax), np.nan)
    norm = plt.Normalize(vmin=-vmax, vmax=vmax)
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad(color="#e6e6e6")

    cell_in = 0.84
    fig_w = max(10.5, cell_in * len(widths) + 2.0)
    fig_h = cell_in * len(b2_tiers) + 1.55
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=180)
    im = ax.imshow(grid_clipped, cmap=cmap, norm=norm, aspect="equal", origin="lower")

    xlabels = [
        f"M{width_to_p[w]}" if width_to_p[w] == w else f"M{width_to_p[w]}\n{w:,}"
        for w in widths
    ]
    ylabels = [rf"$10^{{{int(round(math.log10(b2)))}}}$" for b2 in b2_tiers]
    ax.set_xticks(np.arange(len(widths)))
    ax.set_yticks(np.arange(len(b2_tiers)))
    ax.set_xticklabels(xlabels, fontsize=8.8)
    ax.set_yticklabels(ylabels, fontsize=9.2)
    ax.set_xlabel("Mersenne carrier and cofactor width (bits)", fontsize=9.5, labelpad=6)
    ax.set_ylabel(r"Requested $B_2$", fontsize=9.5, labelpad=6)

    # White inner cell dividers + crisp black outer frame
    ax.set_xticks(np.arange(-0.5, len(widths), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(b2_tiers), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.4)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#111111")
        spine.set_linewidth(0.9)

    for i in range(len(b2_tiers)):
        for j in range(len(widths)):
            val = grid_clipped[i, j]
            if not np.isfinite(val):
                continue
            txt_color = "white" if abs(val) > 0.58 * vmax else "#111111"
            ax.text(j, i, cell_text[i][j], ha="center", va="center", color=txt_color, fontsize=8.8)

    cbar = fig.colorbar(im, ax=ax, pad=0.018, fraction=0.022, aspect=20)
    ticks = (0.25, 0.5, 1.0, 2.0, 4.0)
    cbar.set_ticks([math.log2(t) for t in ticks])
    cbar.set_ticklabels([f"{t:g}\u00d7" for t in ticks])
    cbar.ax.tick_params(labelsize=8.8)
    cbar.outline.set_edgecolor("#111111")
    cbar.outline.set_linewidth(0.9)
    cbar.set_label("Prime95 time / ECM-ELF time\nBlue: ECM-ELF faster", fontsize=9.0, labelpad=8)

    ax.set_title(
        "P-1 Stage 2 speed ratio\n"
        f"ECM-ELF 0.109.1 vs Prime95 31.7 b01  |  AMD Ryzen AI 9 HX 370  |  {title_meta}",
        fontsize=10.5, loc="left", pad=8,
    )
    fig.tight_layout()
    fig.savefig(fig_dir / "stage2-pm1-vs-prime95-ratio.png", dpi=180)
    plt.close(fig)
    print(
        f"[plot] wrote {fig_dir / 'stage2-pm1-vs-prime95-time-log.png'}, "
        "stage2-pm1-vs-prime95-time-linear.png, and stage2-pm1-vs-prime95-ratio.png",
        flush=True,
    )


def publish_figures(fig_dir: Path) -> None:
    attachments = REPO / "docs/performance/attachments"
    attachments.mkdir(parents=True, exist_ok=True)
    for name in (
        "stage2-pm1-vs-prime95-time-log.png",
        "stage2-pm1-vs-prime95-time-linear.png",
        "stage2-pm1-vs-prime95-ratio.png",
    ):
        src = fig_dir / name
        if src.is_file():
            shutil.copyfile(src, attachments / name)
            print(f"[publish] {attachments / name}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prime95-exe", type=Path, default=DEFAULT_P95)
    parser.add_argument("--ecm-exe", type=Path, default=DEFAULT_ECM)
    parser.add_argument("--output", type=Path, default=REPO / "data/benchmarks/pm1_stage2_vs_prime95_01090")
    parser.add_argument("--cpus", default="0,2,4,6")
    parser.add_argument("--memory-mib", type=int, default=4096)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--publish", action="store_true",
                        help="Copy rendered PNGs to docs/performance/attachments/")
    args = parser.parse_args()

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "matrix.csv"
    title_meta = f"4T ({args.cpus}), {args.memory_mib} MiB"

    if args.plot_only:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        plot_results(rows, out / "figures", title_meta)
        if args.publish:
            publish_figures(out / "figures")
        return

    s1_dir = out / "stage1_saves"
    runs_dir = out / "runs"
    s1_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for case in CASES:
        save_path = ensure_stage1_save(case, args.prime95_exe, s1_dir, args.cpus)
        for req_b2 in case["b2_list"]:
            tag = f"M{case['p']}_B2_{req_b2}"
            p95_dir = runs_dir / tag / "prime95"
            ecm_dir = runs_dir / tag / "ecm"
            try:
                p95 = run_prime95_stage2(case, req_b2, save_path, args.prime95_exe,
                                         p95_dir, args.cpus, args.memory_mib, args.timeout)
                actual_b2 = int(p95.get("actual") or req_b2)
                ecm = run_ecm_stage2(case, actual_b2, save_path, args.ecm_exe,
                                     ecm_dir, args.cpus, args.memory_mib, args.timeout)
                p95_sec = float(p95["seconds"])
                ecm_sec = float(ecm["seconds"])
                ratio = p95_sec / ecm_sec if ecm_sec > 0 else float("nan")
                row = {
                    "p": case["p"],
                    "bits": case["bits"],
                    "b1": case["b1"],
                    "requested_b2": req_b2,
                    "p95_actual_b2": actual_b2,
                    "ecm_actual_b2": ecm["actual_b2"],
                    "b2_match_ratio": ecm["actual_b2"] / actual_b2 if actual_b2 else 1.0,
                    "p95_seconds": p95_sec,
                    "p95_init": p95.get("init"),
                    "p95_main": p95.get("main"),
                    "p95_gcd": p95.get("gcd"),
                    "p95_d": p95.get("d"),
                    "p95_fft": p95.get("fft"),
                    "p95_poly": f"{p95.get('poly1_size')}x{p95.get('poly2_size')}",
                    "ecm_seconds": ecm_sec,
                    "ecm_init": ecm["init_s"],
                    "ecm_main": ecm["main_s"],
                    "ecm_gcd": ecm["gcd_s"],
                    "ecm_d": ecm["d"],
                    "ecm_fft": ecm["fft"],
                    "ecm_poly": f"{ecm['poly1']}x{ecm['poly2']}",
                    "ecm_maxerr": ecm["maxerr"],
                    "p95_over_ecm": ratio,
                }
                rows.append(row)
                print(
                    f"[PASS] M{case['p']:<6d} ({case['bits']:>6d}b) B2={req_b2:<12d} "
                    f"P95={p95_sec:6.3f}s (D={p95.get('d')}, fft={p95.get('fft')})  "
                    f"ECM={ecm_sec:6.3f}s (D={ecm['d']}, fft={ecm['fft']})  "
                    f"P95/ECM={ratio:5.2f}x  B2_ratio={row['b2_match_ratio']:.3f}",
                    flush=True,
                )
            except Exception as err:
                print(f"[FAIL] {tag}: {err}", flush=True)

            if rows:
                with csv_path.open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)

    if rows:
        plot_results(rows, out / "figures", title_meta)
        if args.publish:
            publish_figures(out / "figures")


if __name__ == "__main__":
    main()
