#!/usr/bin/env python3
"""Plot ECM-ELF CPU Stage1 Edwards (<20,000 bits, pinned single core) in Edwards main-chart style."""

import argparse
import csv
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stage1.plot_ntt_cgbn_prime95 import plot
from stage1.plot_ntt_tune import reference_points

ROOT = Path(__file__).resolve().parents[3]
SUMMARY = ROOT / "data/experiments/stage1_cpu_simd_ibdwt_20k_core7/summary.json"
BASELINE = ROOT / "data/figures/stage1_dual_production_20261128/comparison.csv"
OUTPUT = ROOT / "data/figures/stage1_cpu_simd_ibdwt_20k"

STYLES = {
    ("ibdwt_avx512", ""): ("simd_ibdwt · AVX-512 (8 curves)", "#b73339", "o", False),
    ("ibdwt_avx2", ""): ("simd_ibdwt · AVX2+FMA (4 curves)", "#d4771d", "s", False),
    ("ifma", ""): ("simd · AVX-512 IFMA (8 curves)", "#2866a2", "D", False),
    ("gwnum", ""): ("gwnum · GWNUM 31.6 (1 curve)", "#14804a", "P", False),
    ("scalar", ""): ("scalar · GMP (1 curve, <=10K)", "#666666", "x", True),
    ("prime95", ""): ("Prime95 GWNUM · 1 core at 4 GHz", "#000000", "^", False),
    ("ntt_4060", ""): ("RTX 4060 Laptop · NTT 0.76.9", "#784788", "v", True),
    ("ntt_4070ti", ""): ("RTX 4070 Ti · NTT 0.76.9", "#008392", "*", True),
}

MODE_TO_ROLE = {
    "simd_ibdwt_avx512": "ibdwt_avx512",
    "simd_ibdwt_avx2": "ibdwt_avx2",
    "ifma": "ifma",
    "gwnum": "gwnum",
    "scalar": "scalar",
}


def load_summary_points(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    points = {}
    for mode, role in MODE_TO_ROLE.items():
        if mode not in data.get("modes", {}):
            continue
        rows = []
        for rec in data["modes"][mode]:
            p = int(rec["p"])
            rows.append((
                p,
                p,
                float(rec["median_s_per_curve_1e6"]),
                float(rec["min_s_per_curve_1e6"]),
                float(rec["max_s_per_curve_1e6"]),
            ))
        points[role, ""] = sorted(rows, key=lambda r: r[1])
    return data, points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--max-bits", type=int, default=20500)
    args = parser.parse_args()

    data, points = load_summary_points(args.summary)
    refs = reference_points(args.baseline)
    points["prime95", ""] = sorted(
        (row for row in refs["prime95", ""] if row[1] <= args.max_bits),
        key=lambda r: r[1],
    )
    points["ntt_4060", ""] = sorted(
        (row for row in refs["ntt", "0.76.9"] if row[1] <= args.max_bits),
        key=lambda r: r[1],
    )
    points["ntt_4070ti", ""] = sorted(
        (row for row in refs["ntt_overlay", "0.76.9"] if row[1] <= args.max_bits),
        key=lambda r: r[1],
    )

    affinity = data.get("affinity", "7")
    rounds = data.get("rounds", 2)
    args.output.mkdir(parents=True, exist_ok=True)

    legend_groups = (
        (f"ECM-ELF CPU Edwards · Ryzen AI 9 HX 370 (Windows, logical CPU {affinity})",
         tuple(r for r in ("ibdwt_avx512", "ibdwt_avx2", "ifma", "gwnum", "scalar") if (r, "") in points)),
        ("Reference baselines (full Mersenne)",
         ("prime95", "ntt_4060", "ntt_4070ti")),
    )
    subtitle = (
        f"ECM-ELF CPU Edwards · full Mersenne, {rounds} runs / width, pinned logical CPU {affinity} "
        "(pure Stage1 main loop, normalized to B1 = 1,000,000)"
        "\nPrime95 · 4 GHz single-core native Stage1, 3 runs   |   ECM-ELF NTT 0.76.9 · 2 runs"
    )
    for scale in ("log", "linear"):
        scale_subtitle = subtitle if scale == "log" else (
            subtitle + "\nLinear y-axis zoomed to 0–20 s/curve (scalar >5K and ifma >10K exceed top)"
        )
        plot(
            points,
            args.output / f"stage1-ed-cpu-simd-ibdwt-20k-{scale}.png",
            scale == "log",
            "ed",
            "Ryzen AI 9 HX 370",
            None,
            "",
            max_bits=args.max_bits,
            style_overrides=STYLES,
            legend_groups=legend_groups,
            subtitle=scale_subtitle,
            y_max=20.0 if scale == "linear" else None,
        )

    with (args.output / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "series", "version", "mersenne_exponent", "arithmetic_bits",
            "median_s_per_curve_at_1e6", "min_s_per_curve_at_1e6", "max_s_per_curve_at_1e6",
        ))
        ver = data.get("exe_version", "").split()[-1] if data.get("exe_version") else "local"
        for (role, _), series in points.items():
            row_ver = "0.76.9" if role.startswith("ntt_") else ("" if role == "prime95" else ver)
            writer.writerows((role, row_ver, *row) for row in series)


if __name__ == "__main__":
    main()
