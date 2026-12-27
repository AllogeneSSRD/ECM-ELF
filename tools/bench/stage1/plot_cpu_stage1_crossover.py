#!/usr/bin/env python3
"""Plot CPU Stage1 backend crossover curves (61..65,521 bits) in ECM-ELF Stage1 chart style."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = ROOT / "data/experiments/cpu_stage1_crossover_20261227"
DEFAULT_OUTPUT = ROOT / "data/figures/stage1_cpu_crossover"

STYLES = {
    "ibdwt_avx512": ("simd_ibdwt · AVX-512 (8c)", "#b73339", "o", "-"),
    "ibdwt_avx2":   ("simd_ibdwt · AVX2+FMA (4c)", "#d4771d", "s", "--"),
    "ifma":         ("simd · AVX-512 IFMA (8c)", "#2866a2", "D", "-"),
    "gwnum_avx512": ("gwnum · AVX-512 (1c)", "#14804a", "P", "-"),
    "gwnum_avx2":   ("gwnum · AVX2 (1c)", "#3fa36d", "^", "--"),
    "gwnum_sse2":   ("gwnum · SSE2 (1c)", "#74b891", "v", ":"),
    "scalar":       ("scalar · GMP (1c, <=10K)", "#666666", "x", ":"),
}


def load_suite(base: Path, name: str):
    post = base / "post_opt" / f"{name}.json"
    src = post if post.exists() else (base / f"{name}.json")
    return json.loads(src.read_text(encoding="utf-8")), src


def extract_series(data: dict, backends: list[str]):
    out = {}
    for b in backends:
        xs, ys, los, his = [], [], [], []
        for bits_s, row in sorted(data["results"].items(), key=lambda kv: int(kv[0])):
            if b not in row:
                continue
            vals = [r["s_per_c_1e6"] for r in row[b]["runs"]]
            xs.append(int(bits_s))
            ys.append(float(row[b]["median"]))
            los.append(min(vals))
            his.append(max(vals))
        if xs:
            out[b] = (xs, ys, los, his)
    return out


def plot_panel(ax, title: str, series: dict, vlines: list[tuple[int, str]], y_label: bool):
    ax.set_title(title, fontsize=11, fontweight="medium")
    handles = {}
    for b, (xs, ys, los, his) in series.items():
        label, color, marker, ls = STYLES[b]
        hollow = ls != "-"
        line, = ax.plot(
            xs, ys, label=label, color=color, marker=marker, markersize=4.2,
            linewidth=1.7, linestyle=ls,
            markerfacecolor="none" if hollow else color,
            zorder=4 if b in ("ibdwt_avx512", "gwnum_avx512", "ifma") else 3,
        )
        handles[b] = line
        if not hollow and any(hi > lo for lo, hi in zip(los, his)):
            ax.fill_between(xs, los, his, color=color, alpha=0.12, linewidth=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Actual arithmetic modulus width (bits)")
    if y_label:
        ax.set_ylabel("Seconds per curve at B1 = 1,000,000 (scaled)")
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    for idx, (x_cut, note) in enumerate(vlines):
        ax.axvline(x_cut, color="#444444", linestyle="-.", linewidth=0.95, alpha=0.72, zorder=2)
        y_pos = ymax * (0.62 if idx % 2 == 0 else 0.28)
        place_left = x_cut > xmax * 0.55
        ax.text(
            x_cut * (0.94 if place_left else 1.05), y_pos, note, fontsize=7.8, color="#333333",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.88),
            horizontalalignment="right" if place_left else "left",
            verticalalignment="top", zorder=6,
        )
    return handles


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    suites = {
        "ed_mersenne": load_suite(args.input, "ed_mersenne")[0],
        "ed_general": load_suite(args.input, "ed_general")[0],
        "mont_mersenne": load_suite(args.input, "mont_mersenne")[0],
        "mont_general": load_suite(args.input, "mont_general")[0],
    }

    with plt.style.context("seaborn-v0_8-whitegrid"):
        # 1. 2x2 full crossover overview across all 4 suites
        fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2), layout="constrained")
        fig.suptitle(
            "CPU Stage1 Backend Crossover Matrix · Ryzen AI 9 HX 370 (Windows, logical CPU 7)\n"
            "Full-batch per-curve cost normalized to B1 = 1,000,000   |   "
            "Dashed vertical markers show auto routing cutoffs (with gwnum.dll)",
            fontsize=12.5, fontweight="medium", linespacing=1.4,
        )
        all_handles = {}
        specs = [
            (axes[0, 0], "Edwards · Full Mersenne (61–65,521 bits)", "ed_mersenne",
             ["ibdwt_avx512", "ibdwt_avx2", "gwnum_avx512", "gwnum_avx2", "gwnum_sse2", "ifma", "scalar"],
             [(768, "768b\nifma→ibdwt"), (1792, "1792b\nscalar→gw")], True),
            (axes[0, 1], "Edwards · General Odd Modulus (127–32,749 bits)", "ed_general",
             ["ifma", "gwnum_avx512", "gwnum_avx2", "gwnum_sse2", "scalar"],
             [(1792, "1792b\nAVX2→gw"), (5120, "5120b\nifma→gw")], False),
            (axes[1, 0], "Montgomery PARAM0 · Full Mersenne (127–32,749 bits)", "mont_mersenne",
             ["ifma", "gwnum_avx512", "gwnum_avx2", "gwnum_sse2", "scalar"],
             [(1792, "1792b\nAVX2→gw"), (3584, "3584b\nifma→gw")], True),
            (axes[1, 1], "Montgomery PARAM0 · General Odd Modulus (521–16,319 bits)", "mont_general",
             ["ifma", "gwnum_avx512", "gwnum_avx2", "gwnum_sse2", "scalar"],
             [(1792, "1792b\nAVX2→gw"), (5120, "5120b\nifma→gw")], False),
        ]
        for ax, title, key, bks, vlines, ylabel in specs:
            h = plot_panel(ax, title, extract_series(suites[key], bks), vlines, ylabel)
            all_handles.update(h)

        order = ["ibdwt_avx512", "ibdwt_avx2", "ifma", "gwnum_avx512", "gwnum_avx2", "gwnum_sse2", "scalar"]
        handles = [all_handles[k] for k in order if k in all_handles]
        labels = [STYLES[k][0] for k in order if k in all_handles]
        fig.legend(handles, labels, loc="outside lower center", ncols=4, fontsize=9, frameon=False)
        out_grid = args.output / "stage1-cpu-crossover-all-suites.png"
        fig.savefig(out_grid, dpi=180)
        plt.close(fig)
        print(f"Wrote {out_grid}")

        # 2. Dedicated 61..65,521b Edwards Mersenne crossover log plot
        fig, ax = plt.subplots(1, 1, figsize=(11.2, 6.2), layout="constrained")
        fig.suptitle(
            "CPU Stage1 Edwards (Full Mersenne, 61–65,521 bits) · Post-Optimization Comparison\n"
            "Ryzen AI 9 HX 370 (Windows, logical CPU 7, 2 runs / width, pure main loop scaled to B1 = 1,000,000)",
            fontsize=12.5, fontweight="medium", linespacing=1.4,
        )
        ed_series = extract_series(
            suites["ed_mersenne"],
            ["ibdwt_avx512", "ibdwt_avx2", "gwnum_avx512", "gwnum_avx2", "gwnum_sse2", "ifma", "scalar"],
        )
        h = plot_panel(
            ax, "Full Mersenne Edwards · simd_ibdwt (Waves 1–3) vs GWNUM 31.6 vs IFMA vs GMP scalar",
            ed_series,
            [(768, "768b: ifma→simd_ibdwt\n(AVX-512+IFMA)"),
             (1792, "1792b: small batch\nscalar→gwnum"),
             (65536, "65536b:\nibdwt limit")],
            True,
        )
        handles = [h[k] for k in order if k in h]
        labels = [STYLES[k][0] for k in order if k in h]
        fig.legend(handles, labels, loc="outside lower center", ncols=4, fontsize=9, frameon=False)
        out_ed = args.output / "stage1-cpu-crossover-ed-mersenne-log.png"
        fig.savefig(out_ed, dpi=180)
        plt.close(fig)
        print(f"Wrote {out_ed}")


if __name__ == "__main__":
    main()
