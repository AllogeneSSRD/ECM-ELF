#!/usr/bin/env python3
"""Plot mersenne-avx-ecm (<=20,000 bits, Zen 5 P-cores) alongside Prime95 and GPU NTT baselines."""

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
SUMMARY = ROOT / "data/experiments/mersenne_avx_ecm_20k/summary_pcore.json"
BASELINE = ROOT / "data/figures/stage1_dual_production_20261128/comparison.csv"
OUTPUT = ROOT / "data/figures/stage1_mersenne_avx_ecm_20k"

STYLES = {
    ("avx512_1p", ""): ("1 P-core · 8 curves (AVX-512)", "#b73339", "o", False),
    ("avx2_1p", ""): ("1 P-core · 4 curves (AVX2)", "#d4771d", "s", False),
    ("avx512_4p", ""): ("4 P-cores · 32 curves (AVX-512)", "#14804a", "D", False),
    ("avx2_4p", ""): ("4 P-cores · 16 curves (AVX2)", "#2866a2", "P", False),
    ("prime95", ""): ("Prime95 GWNUM · 1 core at 4 GHz", "#000000", "^", False),
    ("ntt_4060", ""): ("RTX 4060 Laptop · NTT 0.76.9", "#784788", "v", True),
    ("ntt_4070ti", ""): ("RTX 4070 Ti · NTT 0.76.9", "#008392", "*", True),
}

MODE_TO_ROLE = {
    "1p_8c_avx512": "avx512_1p",
    "1p_4c_avx2": "avx2_1p",
    "4p_32c_avx512": "avx512_4p",
    "4p_16c_avx2": "avx2_4p",
}


def load_summary_points(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    points = {}
    for mode, role in MODE_TO_ROLE.items():
        rows = []
        for rec in data["modes"][mode]:
            p = int(rec["p"])
            rows.append((
                p,
                p,
                float(rec["median_wall_s_per_curve_1e6"]),
                float(rec["min_wall_s_per_curve_1e6"]),
                float(rec["max_wall_s_per_curve_1e6"]),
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

    _, points = load_summary_points(args.summary)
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

    args.output.mkdir(parents=True, exist_ok=True)
    legend_groups = (
        ("mersenne-avx-ecm · Ryzen AI 9 HX 370 (Zen 5 P-cores, WSL2)",
         ("avx512_1p", "avx2_1p", "avx512_4p", "avx2_4p")),
        ("Reference baselines (full Mersenne)",
         ("prime95", "ntt_4060", "ntt_4070ti")),
    )
    subtitle = (
        "mersenne-avx-ecm · full Mersenne, 2 runs / width, pinned Zen 5 P-cores (CPU 0 / 0,2,4,6)"
        "\nPrime95 · 4 GHz single-core native Stage1, 3 runs   |   ECM-ELF NTT 0.76.9 · 2 runs"
    )
    for scale in ("log", "linear"):
        plot(
            points,
            args.output / f"stage1-ed-mersenne-avx-ecm-20k-{scale}.png",
            scale == "log",
            "ed",
            "Ryzen AI 9 HX 370",
            None,
            "",
            max_bits=args.max_bits,
            style_overrides=STYLES,
            legend_groups=legend_groups,
            subtitle=subtitle,
        )

    with (args.output / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "series", "version", "mersenne_exponent", "arithmetic_bits",
            "median_s_per_curve_at_1e6", "min_s_per_curve_at_1e6", "max_s_per_curve_at_1e6",
        ))
        versions = {
            "avx512_1p": "a2237a0",
            "avx2_1p": "a2237a0",
            "avx512_4p": "a2237a0",
            "avx2_4p": "a2237a0",
            "prime95": "",
            "ntt_4060": "0.76.9",
            "ntt_4070ti": "0.76.9",
        }
        for (role, _), series in points.items():
            writer.writerows((role, versions[role], *row) for row in series)


if __name__ == "__main__":
    main()
