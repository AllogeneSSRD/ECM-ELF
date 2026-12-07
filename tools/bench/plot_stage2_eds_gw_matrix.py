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
PRIME95_DATA = ROOT / "data/stage2/prime95-eds-500k"
BACKENDS = {"eds-gw": ("EDS-GW", "#2166ac", "o"), "gwpoly": ("GWNUM", "#b2182b", "s")}
PRIME95_BACKENDS = {"eds-gw": ("Prime95 EDS", "#2166ac", "o"),
                    "gwpoly": ("Prime95 product tree", "#b2182b", "s")}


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


def load_prime95_matrix(manifest):
    settings = json.loads(manifest.read_bytes())
    columns = {}
    matrix = {}
    for file in sorted(manifest.parent.glob("M*-B*/pair.json")):
        pair = json.loads(file.read_bytes())
        bits, b2 = pair["bits"], pair["request"]
        tree, eds = pair["prime95_tree"], pair["prime95_eds"]
        if ((bits, b2) in matrix or tree["save_sha256"] != eds["save_sha256"]
                or not b2 <= tree["actual"] <= eds["actual"]
                or eds["requested"] != tree["actual"]
                or not all(math.isfinite(x["seconds"]) and x["seconds"] > 0 for x in (tree, eds))):
            raise ValueError(f"Invalid Prime95 timing pair: {file}")
        columns[bits] = {"bits": bits, "exponent": pair["exponent"]}
        matrix[bits, b2] = {
            "bits": bits, "exponent": pair["exponent"], "b1": pair["b1"], "sigma": pair["sigma"],
            "b2": b2, "threads": settings["threads"], "memory_mib": settings["memory_mib"],
            "gwnum_seconds": tree["seconds"], "eds_seconds": eds["seconds"],
            "prime95_tree_actual_b2": tree["actual"], "prime95_eds_actual_b2": eds["actual"],
            "prime95_tree_d": tree["d"], "prime95_eds_d": eds["d"],
            "prime95_tree_fft": tree["fft"], "prime95_eds_fft": eds["fft"],
            "prime95_tree_peak_rss_mib": tree["peak_rss_mib"], "prime95_eds_peak_rss_mib": eds["peak_rss_mib"],
            "ratio_gwnum_over_eds": tree["seconds"] / eds["seconds"], "comparison": "complete",
        }
    if not matrix:
        raise ValueError(f"No Prime95 pairs in {manifest.parent}")
    return settings, [columns[bits] for bits in sorted(columns)], dict(sorted(matrix.items()))


def bound_label(bound):
    exponent = len(str(bound)) - 1
    return rf"$10^{{{exponent}}}$" if bound == 10**exponent else f"{bound:,}"


def annotation(settings):
    return f'{settings["cpu"]}  |  {settings["threads"]} CPU threads  |  {settings["memory_mib"]} MiB budget'


def draw_heatmap(settings, columns, matrix, backends=BACKENDS):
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
    title = "Prime95" if backends is PRIME95_BACKENDS else "CPU"
    ax.set_title(f"{title} Stage 2 speed ratio  |  " + annotation(settings), loc="left")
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
    if backends is PRIME95_BACKENDS:
        bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda exponent, _: f"{2**exponent:.3g}×"))
        bar.set_label("Tree time / EDS time\nBlue: EDS faster")
    else:
        bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda exponent, _: f"{2**exponent:g}×"))
        eds, tree = backends["eds-gw"][0], backends["gwpoly"][0]
        bar.set_label(f"{tree} seconds / {eds} seconds (blue: {eds} faster)")
    return fig


def draw_times(settings, columns, matrix, backends=BACKENDS):
    bounds = sorted({b2 for _, b2 in matrix})
    all_widths = [item["bits"] for item in columns]
    ncols = min(3, len(bounds)) if backends is PRIME95_BACKENDS else 3
    nrows = math.ceil(len(bounds) / ncols)
    fig, axes = plt.subplots(nrows, ncols, sharex=True, squeeze=False,
                             figsize=(11.5, 3.1 * nrows + 1), layout="constrained")
    for ax, b2 in zip(axes.flat, bounds):
        widths = [bits for bits in all_widths if (bits, b2) in matrix]
        for backend, (label, color, marker) in backends.items():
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
        if backends is PRIME95_BACKENDS:
            ax.set_xticks(all_widths, [f"{bits / 1000:.0f}K" for bits in all_widths],
                          rotation=30, ha="right")
        else:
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
    title = "Prime95" if backends is PRIME95_BACKENDS else "CPU"
    fig.suptitle(f"{title} Stage 2 measured wall time  |  " + annotation(settings), x=.04, ha="left")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path, help="input matrix or Prime95 settings.json")
    parser.add_argument("--prime95-eds", action="store_true", help="plot Prime95 product tree and EDS pairs")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--csv-out", type=Path)
    args = parser.parse_args()
    data = PRIME95_DATA if args.prime95_eds else DATA
    manifest = args.manifest or data / ("settings.json" if args.prime95_eds else "matrix.json")
    out_dir = args.out_dir or data / "figures"
    csv_out = args.csv_out or data / "matrix.csv"
    load = load_prime95_matrix if args.prime95_eds else load_matrix
    backends = PRIME95_BACKENDS if args.prime95_eds else BACKENDS
    settings, columns, matrix = load(manifest)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(matrix.values())
    if args.prime95_eds:
        renamed = {"gwnum_seconds": "prime95_tree_seconds", "eds_seconds": "prime95_eds_seconds",
                   "ratio_gwnum_over_eds": "ratio_prime95_tree_over_eds"}
        rows = [{renamed.get(key, key): value for key, value in row.items()} for row in rows]
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    prefix = "stage2-prime95-eds-width-b2" if args.prime95_eds else "stage2-eds-gw-width-b2"
    for chart, draw in (("ratio", draw_heatmap), ("time", draw_times)):
        fig = draw(settings, columns, matrix, backends)
        fig.savefig(out_dir / f"{prefix}-{chart}.png", dpi=160)
        fig.savefig(out_dir / f"{prefix}-{chart}.svg")
        plt.close(fig)


if __name__ == "__main__":
    main()
