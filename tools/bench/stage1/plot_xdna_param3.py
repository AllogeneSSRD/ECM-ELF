#!/usr/bin/env python3
"""Plot absolute and per-tile-normalized XDNA PARAM3 main-loop throughput."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def load(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    start = rows[0]
    if start["event"] != "start" or start["timing"] != "stage1_main_loop":
        raise ValueError(f"{path}: expected a main-loop benchmark")
    cases = {(t, c) for t, c in start["cases"]}
    result = {(row["tiles"], row["curves_per_tile"]): row for row in rows if row["event"] == "result"}
    if rows[-1]["event"] != "finished" or set(result) != cases:
        raise ValueError(f"{path}: incomplete benchmark")
    for key, row in result.items():
        times = row["times_ns"]
        if len(times) != start["samples"] or any(t <= 0 for t in times) or row["batch"] != key[0] * key[1]:
            raise ValueError(f"{path}: invalid samples or workload for {key}")
        row["iter_per_second"] = row["batch"] * row["ladder_bits"] * len(times) * 1e9 / sum(times)
        row["p50_ms"] = median(times) / 1e6
    return start, result


def selections(result):
    by_tiles = []
    for tiles in sorted({tiles for tiles, _ in result}):
        batch_rows = sorted((row for (t, _), row in result.items() if t == tiles), key=lambda r: r["batch"])
        peak = max(batch_rows, key=lambda row: row["iter_per_second"])
        near = next(row for row in batch_rows if row["iter_per_second"] >= 0.95 * peak["iter_per_second"])
        by_tiles.append((peak, near))
    peak = max(result.values(), key=lambda row: row["iter_per_second"])
    near = min((row for row in result.values() if row["iter_per_second"] >= 0.95 * peak["iter_per_second"]),
               key=lambda row: (row["batch"], row["p50_ms"], row["tiles"]))
    return by_tiles, peak, near


def plot(path, start, result, by_tiles):
    tiles = sorted({t for t, _ in result})
    curves = sorted({c for _, c in result})
    peaks = {row["tiles"]: row["iter_per_second"] for row, _ in by_tiles}
    absolute = np.array([[result[t, c]["iter_per_second"] / 1e6 if (t, c) in result else np.nan
                          for t in tiles] for c in curves])
    relative = absolute * 1e6 / np.array([peaks[t] for t in tiles])
    with plt.style.context("seaborn-v0_8-whitegrid"):
        fig = plt.figure(figsize=(13.5, 7.4), layout="constrained")
        grid = fig.add_gridspec(3, 2, height_ratios=(1.1, 2.3, 2.3), width_ratios=(34, 0.85))
        top = fig.add_subplot(grid[0, 0])
        normalized = fig.add_subplot(grid[1, 0], sharex=top)
        heat = fig.add_subplot(grid[2, 0], sharex=top)
        fig.suptitle("Stage1 PARAM3 batch tuning  |  Ryzen AI 9 HX 370 · XDNA 2", fontsize=16, fontweight="bold")
        points = np.arange(len(tiles))
        top.plot(points, [peaks[t] / 1e6 for t in tiles], color="#14804a", marker="o", markersize=3.5)
        top.set(ylabel="Peak rate\n(Miter/s)", title=f"512-bit PARAM3 · B1 = {start['b1']} · complete main loop")
        top.yaxis.set_major_locator(MaxNLocator(4))
        top.tick_params(labelbottom=False)
        styles = ((normalized, relative, 1, "Fraction of tile-count peak"),
                  (heat, absolute, float(np.nanmax(absolute)), "Total throughput (Miter/s)"))
        palette = matplotlib.colormaps["viridis"].with_extremes(bad="white")
        for index, (axis, values, vmax, label) in enumerate(styles, 1):
            image = axis.imshow(values, origin="lower", aspect="auto", interpolation="nearest",
                                cmap=palette, vmin=0, vmax=vmax)
            fig.colorbar(image, cax=fig.add_subplot(grid[index, 1]), label=label)
            axis.set(ylabel="Curves per tile", yticks=range(len(curves)), yticklabels=curves)
            axis.grid(False)
            for col in range(1, len(tiles)):
                if (tiles[col] - 1) // 4 != (tiles[col - 1] - 1) // 4:
                    axis.axvline(col - 0.5, color="white", linewidth=0.7, alpha=0.65)
            axis.scatter(points, [curves.index(peak["curves_per_tile"]) for peak, _ in by_tiles],
                         marker="x", color="black", s=25, linewidths=1.35, label="Measured peak")
            axis.scatter(points, [curves.index(near["curves_per_tile"]) for _, near in by_tiles],
                         marker="o", facecolors="none", edgecolors="#d11938", s=43, linewidths=1.25,
                         label="Smallest batch at ≥95% of peak")
        top.legend(*normalized.get_legend_handles_labels(), loc="upper left", fontsize=8.5)
        normalized.tick_params(labelbottom=False)
        heat.set(xlabel="Active compute tiles · grouped four per column", xticks=points, xticklabels=tiles)
        fig.savefig(path, dpi=170)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/figures/xdna2_param3_multicol"))
    parser.add_argument("--summary", type=Path, default=Path("data/benchmarks/xdna2_param3_multicol"))
    args = parser.parse_args()
    start, matrix = load(args.input)
    by_tiles, peak, near = selections(matrix)
    args.output.mkdir(parents=True, exist_ok=True)
    args.summary.mkdir(parents=True, exist_ok=True)
    with (args.summary / "throughput.csv").open("w", encoding="utf-8", newline="") as output:
        fields = ["tiles", "columns", "curves_per_tile", "batch", "padded_batch", "ladder_bits", "iter_per_second",
                  "p50_ms", "checked_coordinates", "checked_final_gcds", "factors", "gcd_modulus", "times_ns"]
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(row for _, row in sorted(matrix.items()))
    summary = dict(peak=peak, near95=near, by_tiles=[dict(peak=p, near95=n) for p, n in by_tiles])
    (args.summary / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot(args.output / "xdna2-param3-stage1-throughput.png", start, matrix, by_tiles)
    print(json.dumps({"peak": peak, "near95": near}))


if __name__ == "__main__":
    main()
