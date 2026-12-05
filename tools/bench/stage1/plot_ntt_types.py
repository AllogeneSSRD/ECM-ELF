#!/usr/bin/env python3
"""Plot current RTX 4070 Ti Edwards NTT types and the archived CGBN baseline."""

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
BASELINE = ROOT / "data/figures/stage1_dual_production_20261128/comparison.csv"
OUTPUT = ROOT / "data/figures/stage1_4070ti_ntt_types"
STYLES = {
    ("type0", ""): ("type0", "#14804a", "D", False),
    ("type1", ""): ("type1", "#b73339", "o", False),
    ("type13", ""): ("type13", "#784788", "v", False),
    ("type20", ""): ("type20", "#a41b74", "*", False),
    ("cgbn_overlay", ""): ("CGBN · historical", "#2866a2", "P", False),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True, help="Directory of type{0,1,13,20}/summary.json")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    points = {}
    versions = {"cgbn_overlay": "0.63.7"}
    identity = None
    identity_fields = ("version", "gpu_model", "gpu_uuid", "driver", "executable_sha256", "cuda_sha256",
                       "tune_sha256", "target_main_seconds", "rounds")
    for kind in (0, 1, 13, 20):
        report = json.loads((args.matrix / f"type{kind}/summary.json").read_text(encoding="utf-8"))
        current = {key: report[key] for key in identity_fields}
        if (report["ntt_type"] != kind or report["curve"] != "ed" or "4070 Ti" not in report["gpu_model"]
                or (identity is not None and identity != current)):
            parser.error(f"type{kind} report does not match the current RTX 4070 Ti Edwards matrix")
        if any(len(group["projected_seconds_per_curve_1e6"]) != report["rounds"] for group in report["groups"]):
            parser.error(f"type{kind} report is missing samples")
        identity = current
        points[f"type{kind}", ""] = sorted(ntt_points(report, 1_000_000))
        versions[f"type{kind}"] = ntt_version(report)
    points["cgbn_overlay", ""] = sorted(reference_points(args.baseline)["cgbn_overlay", versions["cgbn_overlay"]])

    args.output.mkdir(parents=True, exist_ok=True)
    for scale in ("log", "linear"):
        plot(points, args.output / f"stage1-ed-4070ti-ntt-types-{scale}.png", scale == "log", "ed",
             "RTX 4070 Ti", None, "", style_overrides=STYLES,
             legend_groups=(("RTX 4070 Ti", tuple(backend for backend, _ in STYLES)),),
             subtitle=f"NTT · full Mersenne, {identity['rounds']} runs / width   |   CGBN · historical cofactor, 2 blocks/SM")

    with (args.output / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("series", "version", "mersenne_exponent", "arithmetic_bits",
                         "median_s_per_curve_at_1e6", "min_s_per_curve_at_1e6", "max_s_per_curve_at_1e6"))
        for (role, _), series in points.items():
            writer.writerows((role, versions[role], *point) for point in series)


if __name__ == "__main__":
    main()
