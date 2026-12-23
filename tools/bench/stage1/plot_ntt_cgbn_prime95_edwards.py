#!/usr/bin/env python3
"""Plot the Edwards dual-GPU production matrix against historical Stage1 data."""

import argparse
import csv
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stage1.plot_ntt_cgbn_prime95 import ntt_points, ntt_version, plot
from stage1.plot_ntt_tune import reference_points

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / "data/stage1"
PRODUCTION = ARCHIVE / "ntt_rtx4070ti-rtx4060laptop_0.76.9"
HISTORICAL = ARCHIVE / "ntt_rtx4070ti_0.73.13/full-matrix/summary.json"
BASELINE = ROOT / "data/figures/stage1_prime95_mont_wide_20261117/ed/comparison.csv"
CPU_SIMD_IBDWT = ROOT / "data/experiments/stage1_cpu_simd_ibdwt_20k_core7/summary.json"
OUTPUT = ROOT / "data/figures/stage1_dual_production_20261128"


def load_cpu_simd_ibdwt(path: Path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    ver = data.get("exe_version", "").split()[-1] if data.get("exe_version") else ""
    out = {}
    for mode, role in (("simd_ibdwt_avx512", "cpu_ibdwt_avx512"), ("simd_ibdwt_avx2", "cpu_ibdwt_avx2")):
        records = data.get("modes", {}).get(mode)
        if not records:
            continue
        out[role, ver] = sorted(
            (
                int(r["p"]),
                int(r["p"]),
                float(r["median_s_per_curve_1e6"]),
                float(r["min_s_per_curve_1e6"]),
                float(r["max_s_per_curve_1e6"]),
            )
            for r in records
        )
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtx4070ti", type=Path, default=PRODUCTION / "gpu0/final-summary.json")
    parser.add_argument("--rtx4060laptop", type=Path, default=PRODUCTION / "gpu1/summary.json")
    parser.add_argument("--historical-rtx4070ti", type=Path, default=HISTORICAL)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--cpu-simd-ibdwt", type=Path, default=CPU_SIMD_IBDWT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    historic, desktop, laptop = (
        json.loads(path.read_text(encoding="utf-8-sig"))
        for path in (args.historical_rtx4070ti, args.rtx4070ti, args.rtx4060laptop)
    )
    if not desktop["exponents"] == laptop["exponents"] == historic["exponents"]:
        parser.error("the three Edwards reports must contain the same exponent matrix")
    if desktop["version"] != laptop["version"]:
        parser.error("the two production reports must use the same version")

    points = {
        key: series for key, series in reference_points(args.baseline).items()
        if key[0] != "ntt_previous" or key[1] not in {"0.60.0", "0.61.3"}
    }
    points["ntt_overlay_previous", ntt_version(historic)] = sorted(ntt_points(historic, 1_000_000))
    for role, report in (("ntt_overlay", desktop), ("ntt", laptop)):
        for key in [key for key in points if key[0] == role]:
            points[key[0] + "_previous", key[1]] = points.pop(key)
        points[role, ntt_version(report)] = sorted(ntt_points(report, 1_000_000))

    for role in ("ntt_previous", "ntt_overlay_previous"):
        descending = sorted((key for key in points if key[0] == role),
                            key=lambda key: tuple(map(int, key[1].split("."))), reverse=True)
        for key in descending:
            points[key] = points.pop(key)

    if args.cpu_simd_ibdwt and args.cpu_simd_ibdwt.exists():
        points.update(load_cpu_simd_ibdwt(args.cpu_simd_ibdwt))

    args.output.mkdir(parents=True, exist_ok=True)
    for scale in ("log", "linear"):
        plot(points, args.output / f"stage1-ed-4070ti-measured-{scale}.png", scale == "log", "ed",
             "RTX 4060 Laptop", "RTX 4070 Ti", f"{desktop['rounds']} current runs / width",
             ("0.62.3",), True)

    with (args.output / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("series", "version", "mersenne_exponent", "arithmetic_bits",
                         "median_s_per_curve_at_1e6", "min_s_per_curve_at_1e6", "max_s_per_curve_at_1e6"))
        for (role, version), series in points.items():
            writer.writerows((role, version, *point) for point in series)


if __name__ == "__main__":
    main()
