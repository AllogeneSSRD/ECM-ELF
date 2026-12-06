"""Plot paired CPU Stage 2 curves and export the measured width/B2 matrix."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage2/eds-gw"
BACKENDS = {"eds-gw": ("EDS-GW", "#2166ac", "o"), "gwpoly": ("GWNUM", "#b2182b", "s")}


def load_matrix(manifest):
    settings = json.loads(manifest.read_bytes())
    columns = sorted(settings["inputs"], key=lambda item: item["bits"])
    inputs = {item["sha256"]: item for item in columns}
    if len(inputs) != len(columns) or len({item["bits"] for item in columns}) != len(columns):
        raise ValueError("The matrix requires one distinct input per bit width")
    samples = defaultdict(list)
    failures = defaultdict(list)
    samples_dir = manifest.parent / settings.get("samples_dir", ".")
    for file in sorted(samples_dir.glob("*.meta.json")):
        sample = json.loads(file.read_bytes())
        if sample["input_sha256"] not in inputs:
            continue
        item = inputs[sample["input_sha256"]]
        cmd = sample["cmd"]

        def option(key):
            return cmd[cmd.index(key) + 1]

        backend = option("--backend")
        b2 = int(option("--b2"))
        if backend not in BACKENDS or b2 not in item["b2"]:
            continue
        if (int(option("--threads")), int(option("--memory-mib")), option("--b2-round-chain"),
            option("--tune-runtime")) != (
            settings["threads"], settings["memory_mib"], "0", "0"
        ):
            raise ValueError(f"Run options differ from the manifest: {file}")
        key = item["bits"], b2, backend
        report = sample["row"]
        if sample["state"] != 0 or report is None:
            failures[key].append(str(sample["state"]))
            continue
        stats = report["stage2-engine"]
        actual = (report["exponent"], report["b1"], report["b2"], report["Edwards"]["sigma"], stats["backend"])
        if actual != (item["exponent"], item["b1"], b2, item["sigma"], backend):
            raise ValueError(f"Result identity differs from the manifest: {file}")
        seconds = stats["seconds"]
        if not math.isfinite(seconds) or seconds <= 0 or report["status"] not in ("F", "NF"):
            raise ValueError(f"Invalid Stage 2 result: {file}")
        outcome = (report["status"], tuple(sorted(report.get("factors", []))))
        fft_length = stats.get("fft-length", report.get("fft-length", 0))
        samples[key].append((seconds, outcome, report["d"], fft_length))

    matrix = {}
    for item in columns:
        bits = item["bits"]
        for b2 in item["b2"]:
            row = {"bits": bits, "exponent": item["exponent"], "b1": item["b1"], "b2": b2,
                   "sigma": item["sigma"], "threads": settings["threads"],
                   "memory_mib": settings["memory_mib"], "ratio_gwnum_over_eds": None}
            outcomes = []
            for backend, column in (("eds-gw", "eds"), ("gwpoly", "gwnum")):
                key = bits, b2, backend
                values = samples[key]
                row[f"{column}_samples"] = len(values)
                row[f"{column}_seconds"] = median(v[0] for v in values) if values else None
                row[f"{column}_d"] = ";".join(str(x) for x in sorted({v[2] for v in values}))
                row[f"{column}_fft_length"] = ";".join(str(x) for x in sorted({v[3] for v in values}))
                row[f"{column}_failed_runs"] = ";".join(failures[key])
                observed = {v[1] for v in values}
                row[f"{column}_outcome"] = ";".join(
                    ":".join((status, ",".join(factors))) if factors else status
                    for status, factors in sorted(observed)
                )
                outcomes.append(observed)
            if all(len(group) == 1 for group in outcomes) and outcomes[0] == outcomes[1]:
                row["comparison"] = "factor" if next(iter(outcomes[0]))[0] == "F" else "complete"
                row["ratio_gwnum_over_eds"] = row["gwnum_seconds"] / row["eds_seconds"]
            elif all(outcomes):
                row["comparison"] = "different_results"
            elif row["eds_failed_runs"] or row["gwnum_failed_runs"]:
                row["comparison"] = "failed"
            else:
                row["comparison"] = "pending"
            matrix[bits, b2] = row
    return settings, columns, matrix


def bound_label(bound):
    exponent = len(str(bound)) - 1
    return rf"$10^{{{exponent}}}$" if bound == 10**exponent else f"{bound:,}"


def annotation(settings):
    return f'{settings["cpu"]}  |  {settings["threads"]} CPU threads  |  {settings["memory_mib"]} MiB budget'


def draw_heatmap(settings, columns, matrix):
    widths = [item["bits"] for item in columns]
    bounds = sorted({b2 for _, b2 in matrix})
    values = np.full((len(bounds), len(widths)), np.nan)
    for iy, b2 in enumerate(bounds):
        for ix, bits in enumerate(widths):
            row = matrix.get((bits, b2))
            if row and row["ratio_gwnum_over_eds"] is not None:
                values[iy, ix] = math.log2(row["ratio_gwnum_over_eds"])
    finite = values[np.isfinite(values)]
    limit = max(1, math.ceil(max((abs(x) for x in finite), default=0)))
    fig, ax = plt.subplots(figsize=(11.5, 5.0), layout="constrained")
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#e6e6e6")
    image = ax.imshow(np.ma.masked_invalid(values), origin="lower", interpolation="nearest",
                      aspect="auto", cmap=cmap, vmin=-limit, vmax=limit)
    ax.set_title("CPU Stage 2 speed ratio  |  " + annotation(settings), loc="left")
    labels = []
    for item in columns:
        bits, exponent = item["bits"], item["exponent"]
        cofactor = f"{bits:,} bits" if bits != exponent else ""
        labels.append(f"M{exponent}\n{cofactor}")
    ax.set_xticks(range(len(widths)), labels)
    ax.set_yticks(range(len(bounds)), [bound_label(b) for b in bounds])
    ax.set_xlabel("Mersenne carrier and cofactor width")
    ax.set_ylabel(r"Requested $B_2$")
    ax.set_xticks(np.arange(len(widths)) - .5, minor=True)
    ax.set_yticks(np.arange(len(bounds)) - .5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.3)
    ax.tick_params(which="minor", bottom=False, left=False)
    markers = {"pending": "…", "failed": "Error", "different_results": "Different\nresult"}
    for iy, b2 in enumerate(bounds):
        for ix, bits in enumerate(widths):
            row = matrix.get((bits, b2))
            if not row:
                continue
            ratio = row["ratio_gwnum_over_eds"]
            if ratio is None:
                ax.add_patch(Rectangle((ix - .5, iy - .5), 1, 1, facecolor="#fafafa",
                                       edgecolor="#a8a8a8", hatch="///", linewidth=0))
                ax.text(ix, iy, markers[row["comparison"]], ha="center", va="center",
                        color="#333333", fontsize=8,
                        bbox={"facecolor": "#fafafa", "edgecolor": "none", "pad": 1})
                continue
            text = f"{ratio:.2f}×" + ("†" if row["comparison"] == "factor" else "")
            ax.text(ix, iy, text, ha="center", va="center", fontsize=10,
                    color="white" if abs(values[iy, ix]) > limit * .62 else "#202020")
    bar = fig.colorbar(image, ax=ax, fraction=.04, pad=.025, ticks=np.linspace(-limit, limit, 5))
    bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda exponent, _: f"{2**exponent:g}×"))
    bar.set_label("GWNUM seconds / EDS-GW seconds (blue: EDS-GW faster)")
    return fig


def draw_times(settings, columns, matrix):
    bounds = sorted({b2 for _, b2 in matrix})
    all_widths = [item["bits"] for item in columns]
    nrows = math.ceil(len(bounds) / 3)
    fig, axes = plt.subplots(nrows, 3, sharex=True, squeeze=False,
                             figsize=(11.5, 3.1 * nrows + 1), layout="constrained")
    for ax, b2 in zip(axes.flat, bounds):
        widths = [bits for bits in all_widths if (bits, b2) in matrix]
        for backend, (label, color, marker) in BACKENDS.items():
            key = "eds_seconds" if backend == "eds-gw" else "gwnum_seconds"
            times = []
            for bits in widths:
                row = matrix[bits, b2]
                value = row[key] if row["ratio_gwnum_over_eds"] is not None else np.nan
                times.append(value)
                if row["comparison"] == "factor":
                    ax.annotate("†", (bits, value), xytext=(4, 3), textcoords="offset points",
                                color=color, fontsize=9)
            ax.plot(widths, times, color=color, marker=marker, label=label,
                    linewidth=1.8, markersize=4)
        ax.set_xscale("log")
        ax.set_ylim(bottom=0)
        ax.set_xlim(all_widths[0] / 1.2, all_widths[-1] * 1.2)
        ax.xaxis.set_major_locator(LogLocator(base=10))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda bits, _: f"{bits:,.0f}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="x", labelbottom=True)
        ax.grid(which="major", color="#dddddd", linewidth=.8)
        ax.set_title(r"$B_2=$ " + bound_label(b2), loc="left")
    for ax in list(axes.flat)[len(bounds):]:
        ax.set_visible(False)
    axes[0, 0].legend(loc="upper left")
    fig.supxlabel("Target modulus width (bits)")
    fig.supylabel("Stage 2 wall time (seconds)")
    fig.suptitle("CPU Stage 2 measured wall time  |  " + annotation(settings), x=.04, ha="left")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path, default=DATA / "matrix.json",
                        help="input matrix manifest with raw *.meta.json samples")
    parser.add_argument("--out-dir", type=Path, default=DATA / "figures")
    parser.add_argument("--csv-out", type=Path, default=DATA / "matrix.csv")
    args = parser.parse_args()
    settings, columns, matrix = load_matrix(args.manifest)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(matrix.values())
    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for name, draw in (("stage2-eds-gw-width-b2-ratio", draw_heatmap),
                       ("stage2-eds-gw-width-b2-time", draw_times)):
        fig = draw(settings, columns, matrix)
        fig.savefig(args.out_dir / f"{name}.png", dpi=160)
        fig.savefig(args.out_dir / f"{name}.svg")
        plt.close(fig)


if __name__ == "__main__":
    main()
