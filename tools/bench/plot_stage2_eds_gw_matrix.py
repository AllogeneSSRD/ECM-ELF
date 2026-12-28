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
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator


ROOT = Path(__file__).resolve().parents[2]
RETEST = ROOT / "data/stage2/0854"
WIDTH_EXTENSION = ROOT / "data/stage2/width-1939-b2-1e11"
DATA = WIDTH_EXTENSION / "eds-gw"
FULL_WIDTH_DATA = RETEST / "full-width-historical-b2"
FOUR_WAY_DATA = WIDTH_EXTENSION / "four-way"
PRIME95_DATA = ROOT / "data/stage2/prime95-eds-500k"
PRIME95_RSS_DATA = WIDTH_EXTENSION / "rss-budget"
EDS_RETESTS = WIDTH_EXTENSION / "eds-retests.json"
LANE_TUNED = ROOT / "data/stage2/eds-lane-tuned-0857"
LANE_TUNED_READY = LANE_TUNED / "published.json"
GW_COMPACT = ROOT / "data/stage2/gw-compact-auto-0859"
CPU_REPLAY = ROOT / "data/benchmarks/stage2_cpu_0933"
BACKENDS = {"eds-gw": ("EDS-GW", "#2166ac", "o"), "gwpoly": ("GWNUM", "#b2182b", "s")}
PRIME95_BACKENDS = {"eds-gw": ("Prime95 EDS", "#2166ac", "o"),
                    "gwpoly": ("Prime95 product tree", "#b2182b", "s")}
PRIME95_COMPARISON_VERSION = "Prime95 31.7 b02"
SOFTWARE_RATIO_TICKS = (0.5, 0.75, 1, 1.5, 2, 3, 4)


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
        samples[key].append((seconds, outcome, report["d"], fft_length,
                             stats.get("eds-lanes"), stats.get("eds-cache"), stats.get("polymult-length")))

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
                if backend == "eds-gw" and settings.get("backend_versions"):
                    for field, index in (("eds_lanes", 4), ("eds_cache", 5), ("eds_length", 6)):
                        row[field] = ";".join(str(x) for x in sorted({v[index] for v in values if v[index] is not None}))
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


def load_four_way(summary, *, allow_elf_failures=False):
    settings = json.loads(summary.with_name("settings.json").read_bytes())
    rows = json.loads(summary.read_bytes())
    matrix = {}
    columns = {}
    for row in rows:
        key = row["bits"], row["requested_b2"]
        tree = row["prime95_tree"]
        eds = row["prime95_eds"]
        observations = [tree, eds]
        for engine in ("tree", "eds"):
            elf = row[f"elf_{engine}"]
            if allow_elf_failures and elf["status"] in ("no-plan", "error"):
                continue
            if elf["b2"] != row[f"prime95_{engine}"]["b2"]:
                raise ValueError(f"ELF endpoint does not match Prime95 at {key} ({engine})")
            observations.append(elf)
        if (key in matrix or tree["save_sha256"] != eds["save_sha256"]
                or not row["requested_b2"] <= tree["b2"] <= eds["b2"]
                or any(x["status"] != "NF" or not math.isfinite(x["seconds"]) or x["seconds"] <= 0
                       for x in observations)):
            raise ValueError(f"Invalid four-way timing pair at {key}")
        columns[row["bits"]] = {"bits": row["bits"], "exponent": row["exponent"]}
        matrix[key] = row
    if not matrix:
        raise ValueError("No four-way timing pairs")
    return settings, [columns[bits] for bits in sorted(columns)], dict(sorted(matrix.items()))


def apply_eds_retests(matrix, manifest, mode):
    defaults = {"fixed": DATA / "matrix.json", "shared": FOUR_WAY_DATA / "summary.json",
                "rss": PRIME95_RSS_DATA / "summary.json"}
    if manifest.resolve() != defaults[mode].resolve() or not EDS_RETESTS.is_file():
        return
    retests = json.loads(EDS_RETESTS.read_bytes())
    for record in retests[mode]:
        row = matrix[record["bits"], record["bound"]]
        if mode == "fixed":
            result = record["elf_eds"]
            if result["b2"] != row["b2"] or row["comparison"] != "complete":
                raise ValueError("Invalid fixed endpoint for EDS retest")
            row.update(eds_seconds=result["seconds"], eds_samples=result["samples"], eds_d=result["d"],
                       eds_fft_length=result["fft"], ratio_gwnum_over_eds=row["gwnum_seconds"]/result["seconds"])
        else:
            keys = ("elf_eds_4096", "elf_eds") if mode == "rss" else ("elf_eds",)
            for key in keys:
                result = record[key]
                if (result["b2"] != row["prime95_eds"]["b2"] or result["status"] != "NF"
                        or result["budget_mib"] != row[key]["budget_mib"]):
                    raise ValueError("Invalid endpoint or memory budget for EDS retest")
                row[key] = result
        row["eds_retest"] = result["archive"]


def merge_columns(*groups):
    by_width = {}
    for group in groups:
        for item in group:
            previous = by_width.setdefault(item["bits"], item)
            if previous["exponent"] != item["exponent"]:
                raise ValueError(f"Mersenne carrier differs at {item['bits']} bits")
    return [by_width[bits] for bits in sorted(by_width)]


def comparison_view(matrix, numerator, denominator, shared=False):
    rows = {}
    for (bits, bound), row in matrix.items():
        top, bottom = row[numerator]["seconds"], row[denominator]["seconds"]
        rows[bits, bound] = dict(bits=bits, b2=bound, gwnum_seconds=top, eds_seconds=bottom,
                                 ratio_gwnum_over_eds=top/bottom, comparison="complete", shared=shared)
    return rows


def bound_label(bound):
    exponent = len(str(bound)) - 1
    return rf"$10^{{{exponent}}}$" if bound == 10**exponent else f"{bound:,}"


def annotation(settings, reference_version="", *, show_budget=True, show_version=True):
    fields = [settings["cpu"], f'{settings["threads"]} CPU threads']
    if show_budget:
        fields.append(f'{settings["memory_mib"]} MiB budget')
    if show_version:
        fields[:0] = [version_label(settings), reference_version]
    return "  |  ".join(filter(None, fields))


def version_label(settings):
    if versions := settings.get("backend_versions"):
        return f'ELF GWNUM {versions["gwpoly"]}  |  ELF EDS-GW {versions["eds-gw"]}'
    version = settings.get("version", "").partition("\n")[0]
    if version.startswith("ECM-ELF"):
        return " ".join(version.split()[:2])
    return version if version.startswith("Prime95") else ""


def draw_heatmap(settings, columns, matrix, backends=BACKENDS, *, ax=None, title=None,
                 ratio_label=None, ratio_ticks=None, bounds=None, percent_saved=False,
                 cap_upper_color=False):
    widths = [item["bits"] for item in columns]
    if bounds is None:
        bounds = sorted({b2 for _, b2 in matrix})
    values = np.full((len(bounds), len(widths)), np.nan)
    for iy, b2 in enumerate(bounds):
        for ix, bits in enumerate(widths):
            row = matrix.get((bits, b2))
            if row and row["ratio_gwnum_over_eds"] is not None:
                values[iy, ix] = math.log2(row["ratio_gwnum_over_eds"])
    finite = values[np.isfinite(values)]
    if ratio_ticks is None:
        limit = max(1, math.ceil(max((abs(x) for x in finite), default=0)))
        ticks = range(-limit, limit + 1) if limit <= 4 else np.linspace(-limit, limit, 5)
    else:
        ticks = [math.log2(ratio) for ratio in ratio_ticks]
    norm = TwoSlopeNorm(vmin=ticks[0], vcenter=0, vmax=ticks[-1])
    lower = np.any(finite < norm.vmin)
    upper = not cap_upper_color and np.any(finite > norm.vmax)
    if cap_upper_color:
        values = np.minimum(values, norm.vmax)
    extend = "both" if lower and upper else "min" if lower else "max" if upper else "neither"
    if ax is None:
        fig, ax = plt.subplots(figsize=(max(12.5, 1.02 * len(widths)), 5.3), layout="constrained")
    else:
        fig = ax.get_figure()
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#e6e6e6")
    image = ax.imshow(np.ma.masked_invalid(values), origin="lower", interpolation="nearest",
                      aspect="auto", cmap=cmap, norm=norm)
    if title is None:
        suite = "Prime95" if backends is PRIME95_BACKENDS else "ECM-ELF"
        title = f"{suite} Stage 2 speed ratio\n" + annotation(settings)
        if any(row.get("shared") for row in matrix.values()):
            title += "\nOutlined cells use the shared Prime95 / ELF benchmark"
            if settings.get("shared_version"):
                title += f' ({settings["shared_version"]})'
    ax.set_title(title, loc="left")
    labels = []
    for item in columns:
        bits, exponent = item["bits"], item["exponent"]
        cofactor = f"{bits:,}" if bits != exponent else ""
        labels.append(f"M{exponent}\n{cofactor}")
    ax.set_xticks(range(len(widths)), labels)
    ax.set_yticks(range(len(bounds)), [bound_label(b) for b in bounds])
    ax.set_xlabel("Mersenne carrier and cofactor width (bits)")
    ax.set_ylabel(r"Requested $B_2$")
    ax.set_xticks(np.arange(len(widths)) - .5, minor=True)
    ax.set_yticks(np.arange(len(bounds)) - .5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.3)
    ax.tick_params(which="minor", bottom=False, left=False)
    markers = {"pending": "…", "failed": "Error", "error": "Error", "no-plan": "No plan",
               "different_results": "Different\nresult"}

    def percent(ratio, digits=0):
        saved = round((1 - 1 / ratio) * 100, digits)
        return f"{saved:+.{digits}f}%" if saved else "0%"

    for iy, b2 in enumerate(bounds):
        for ix, bits in enumerate(widths):
            row = matrix.get((bits, b2))
            if not row:
                continue
            if row.get("shared"):
                ax.add_patch(Rectangle((ix-.46, iy-.46), .92, .92, fill=False,
                                       edgecolor="#374151", linewidth=1.1, linestyle="--"))
            ratio = row["ratio_gwnum_over_eds"]
            if ratio is None:
                ax.add_patch(Rectangle((ix - .5, iy - .5), 1, 1, facecolor="#fafafa",
                                       edgecolor="#a8a8a8", hatch="///", linewidth=0))
                ax.text(ix, iy, markers[row["comparison"]], ha="center", va="center",
                        color="#333333", fontsize=8,
                        bbox={"facecolor": "#fafafa", "edgecolor": "none", "pad": 1})
                continue
            text = percent(ratio, 1) if percent_saved else f"{ratio:.2f}×"
            if row["comparison"] == "factor":
                text += "†"
            color_position = norm(values[iy, ix])
            ax.text(ix, iy, text, ha="center", va="center", fontsize=10,
                    color="white" if color_position < .19 or color_position > .78 else "#202020")
    bar = fig.colorbar(image, ax=ax, fraction=.04, pad=.025, ticks=ticks, extend=extend)
    bar.ax.yaxis.set_major_formatter(FuncFormatter(
        lambda exponent, _: percent(2.0**exponent) if percent_saved else f"{2.0**exponent:g}×"))
    if ratio_label:
        bar.set_label(ratio_label)
    elif backends is PRIME95_BACKENDS:
        bar.set_label("Tree time / EDS time\nBlue: EDS faster")
    else:
        eds, tree = backends["eds-gw"][0], backends["gwpoly"][0]
        bar.set_label(f"{tree} seconds / {eds} seconds (blue: {eds} faster)")
    return fig


def time_legend_labels(settings, backends):
    versions = settings.get("backend_versions", {})
    common_version = "" if versions else version_label(settings).removeprefix("ECM-ELF ").removeprefix("Prime95 ")
    labels = {}
    for backend, (label, _, _) in backends.items():
        version = versions.get(backend, common_version)
        labels[backend] = f"{label} {version}" if version else label
    return labels


def draw_times(settings, columns, matrix, backends=BACKENDS):
    bounds = sorted({b2 for _, b2 in matrix})
    all_widths = [item["bits"] for item in columns]
    labels = time_legend_labels(settings, backends)
    ncols = min(2, len(bounds)) if backends is PRIME95_BACKENDS else 3
    nrows = math.ceil(len(bounds) / ncols)
    fig, axes = plt.subplots(nrows, ncols, sharex=True, squeeze=False,
                             figsize=(11.5, 3.1 * nrows + 1), layout="constrained")
    for ax, b2 in zip(axes.flat, bounds):
        widths = [bits for bits in all_widths if (bits, b2) in matrix]
        for backend, (_, color, marker) in backends.items():
            key = "eds_seconds" if backend == "eds-gw" else "gwnum_seconds"
            times = []
            for bits in widths:
                row = matrix[bits, b2]
                value = row[key] if row["ratio_gwnum_over_eds"] is not None else np.nan
                times.append(value)
                if row["comparison"] == "factor":
                    ax.annotate("†", (bits, value), xytext=(4, 3), textcoords="offset points",
                                color=color, fontsize=9)
            ax.plot(widths, times, color=color, marker=marker, label=labels[backend],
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
    title = "Prime95" if backends is PRIME95_BACKENDS else "CPU"
    fig.suptitle(f"{title} Stage 2 measured wall time\n" + annotation(settings, show_version=False), x=.04, ha="left")
    return fig


def draw_full_width(settings, columns, matrix, logarithmic):
    by_width = {bits: row for (bits, _), row in matrix.items()}
    if len(by_width) != len(matrix) or any(item["bits"] not in by_width for item in columns):
        raise ValueError("The full-width plot requires one B2 per width")
    bounds = sorted({bound for _, bound in matrix})
    widths = [item["bits"] for item in columns]
    focused = widths[:7]
    labels = time_legend_labels(settings, BACKENDS)
    fig, axes = plt.subplots(1, 2, layout="constrained", figsize=(11.5, 4.7),
                             width_ratios=(1, 1.65))
    for ax, selected, title in zip(axes, (focused, widths), ("Lower widths", "All widths")):
        for (backend, (_, color, marker)), field in zip(BACKENDS.items(), ("eds_seconds", "gwnum_seconds")):
            values = [by_width[bits][field] if by_width[bits]["comparison"] == "complete" else np.nan
                      for bits in selected]
            ax.plot(selected, values, color=color, marker=marker, label=labels[backend],
                    linewidth=1.8, markersize=4)
        if logarithmic:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda seconds, _: f"{seconds:g}"))
            ax.yaxis.set_minor_locator(NullLocator())
        else:
            ax.set_ylim(bottom=0)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda bits, _: f"{bits:,.0f}"))
        ax.set_title(title, loc="left")
        ax.grid(color="#dddddd", linewidth=.8)
        ax.set_xlabel("Target modulus width (bits)")
    axes[0].set_ylabel("Stage 2 wall time (seconds)")
    axes[1].legend(loc="upper left")
    bound_title = " or ".join(bound_label(bound) for bound in bounds)
    fig.suptitle(r"Edwards CPU Stage 2  |  Actual $B_2=$ " + bound_title + "\n"
                 + annotation(settings, show_version=False),
                 x=.04, ha="left")
    return fig


def save_chart(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=160)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def publish_four_way(summary, out_dir, csv_out, width_manifest):
    settings, columns, matrix = load_four_way(summary)
    apply_eds_retests(matrix, summary, "shared")
    bounds = {b2 for _, b2 in matrix}
    if width_manifest:
        fixed_columns = json.loads(width_manifest.read_bytes())["inputs"]
        columns = merge_columns(fixed_columns, columns)
        bounds.update(b2 for item in fixed_columns for b2 in item["b2"])
    bounds = sorted(bounds)
    prime = dict(settings["prime95"], version=PRIME95_COMPARISON_VERSION)
    prime_view = comparison_view(matrix, "prime95_tree", "prime95_eds")
    name = out_dir / "stage2-prime95-eds-width-b2"
    save_chart(draw_heatmap(prime, columns, prime_view, PRIME95_BACKENDS, bounds=bounds),
               name.with_name(name.name + "-ratio"))
    save_chart(draw_times(prime, columns, prime_view, PRIME95_BACKENDS),
               name.with_name(name.name + "-time"))

    comparisons = [
        ("Product tree  |  ELF GWNUM and Prime95", comparison_view(matrix, "prime95_tree", "elf_tree")),
        ("EDS  |  ELF EDS-GW and Prime95", comparison_view(matrix, "prime95_eds", "elf_eds")),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(max(12.5, 1.02 * len(columns)), 8.8), layout="constrained")
    for ax, (label, rows) in zip(axes, comparisons):
        draw_heatmap(settings["elf"], columns, rows, ax=ax, title=label, bounds=bounds,
                     ratio_label="Prime95 time / ELF time\nBlue means ELF is faster",
                     ratio_ticks=SOFTWARE_RATIO_TICKS, cap_upper_color=True)
    fig.suptitle("Matched Stage 2 backends  |  ECM-ELF on Windows / Prime95 on WSL2\n"
                 + annotation(settings["elf"], PRIME95_COMPARISON_VERSION), x=.045, ha="left")
    save_chart(fig, out_dir / "stage2-elf-prime95-matched-backends-ratio")

    rows = []
    for row in matrix.values():
        item = {key: row[key] for key in ("bits", "exponent", "b1", "sigma", "requested_b2", "archive", "sha256")}
        for engine in ("elf_tree", "elf_eds", "prime95_tree", "prime95_eds"):
            for key in ("b2", "seconds"):
                item[f"{engine}_{key}"] = row[engine][key]
        if settings["elf"].get("backend_versions"):
            for key in ("d", "polynomial", "fft", "lanes", "cache", "samples", "candidates", "archive"):
                item[f"elf_eds_{key}"] = row["elf_eds"].get(key)
        item["elf_tree_over_eds"] = row["elf_tree"]["seconds"]/row["elf_eds"]["seconds"]
        item["prime95_tree_over_eds"] = row["prime95_tree"]["seconds"]/row["prime95_eds"]["seconds"]
        item["prime95_over_elf_tree"] = row["prime95_tree"]["seconds"]/row["elf_tree"]["seconds"]
        item["prime95_over_elf_eds"] = row["prime95_eds"]["seconds"]/row["elf_eds"]["seconds"]
        item["eds_retest"] = row.get("eds_retest")
        rows.append(item)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def publish_prime95_rss(summary, out_dir, csv_out, width_manifest):
    settings, columns, matrix = load_four_way(summary, allow_elf_failures=True)
    apply_eds_retests(matrix, summary, "rss")
    bounds = {b2 for _, b2 in matrix}
    if width_manifest:
        fixed_columns = json.loads(width_manifest.read_bytes())["inputs"]
        columns = merge_columns(fixed_columns, columns)
        bounds.update(b2 for item in fixed_columns for b2 in item["b2"])
    bounds = sorted(bounds)
    elf = settings["elf"]
    subtitle = annotation(elf, PRIME95_COMPARISON_VERSION, show_budget=False)
    labels = {"tree": "Product tree  |  ELF GWNUM and Prime95", "eds": "EDS  |  ELF EDS-GW and Prime95"}
    software, savings = {name: {} for name in labels}, {name: {} for name in labels}
    exported = []
    for key, row in matrix.items():
        item = {name: row[name] for name in ("bits", "exponent", "b1", "sigma", "requested_b2", "archive", "sha256")}
        item["eds_retest"] = row.get("eds_retest")
        for engine in labels:
            prime = row[f"prime95_{engine}"]
            control = row[f"elf_{engine}_4096"]
            tuned = row[f"elf_{engine}"]
            control_budget = elf["control_memory_mib"]
            target_budget = max(control_budget, math.ceil(prime["peak_rss_mib"]))
            if (control["status"] != "NF" or control["b2"] != prime["b2"]
                    or control["budget_mib"] != control_budget
                    or not math.isfinite(control["seconds"]) or control["seconds"] <= 0
                    or tuned["budget_mib"] != target_budget):
                raise ValueError(f"Invalid memory budget comparison at {key} ({engine})")
            if target_budget == control_budget and (tuned["status"] != "NF"
                    or tuned["seconds"] != control["seconds"] or tuned["archive"] != control["archive"]):
                raise ValueError(f"Identical memory budgets must share one observation at {key} ({engine})")
            seconds = tuned.get("seconds")
            status = "complete" if tuned["status"] == "NF" else tuned["status"]
            software_ratio = prime["seconds"] / seconds if seconds else None
            budget_ratio = control["seconds"] / seconds if seconds else None
            software[engine][key] = dict(ratio_gwnum_over_eds=software_ratio, comparison=status)
            savings[engine][key] = dict(ratio_gwnum_over_eds=budget_ratio, comparison=status)
            item.update({
                f"{engine}_actual_b2": prime["b2"],
                f"{engine}_prime95_seconds": prime["seconds"],
                f"{engine}_prime95_peak_rss_mib": prime["peak_rss_mib"],
                f"{engine}_elf_budget_mib": tuned["budget_mib"],
                f"{engine}_elf_status": tuned["status"],
                f"{engine}_elf_reason": tuned.get("reason"),
                f"{engine}_prime95_over_elf": software_ratio,
                f"{engine}_elf_4096_over_matched": budget_ratio,
                f"{engine}_seconds_saved": control["seconds"] - seconds if seconds else None,
                f"{engine}_percent_saved": 100 * (1 - seconds / control["seconds"]) if seconds else None,
            })
            for mode, observation in (("4096", control), ("matched", tuned)):
                fields = ("seconds", "d", "fft", "polynomial", "planned_mib", "peak_working_set_mib",
                          "peak_commit_mib", "archive", "reused")
                if engine == "eds" and elf.get("backend_versions"):
                    fields += ("lanes", "cache", "samples", "candidates")
                for metric in fields:
                    item[f"{engine}_elf_{mode}_{metric}"] = observation.get(metric)
        exported.append(item)

    for name, views, heading, color_label, ticks, percent in (
        ("stage2-elf-prime95-rss-budget-ratio", software,
         "Matched Stage 2 backends  |  ELF budget is the larger of 4096 MiB and Prime95 peak RSS",
         "Prime95 time / ELF time\nBlue: ELF is faster", SOFTWARE_RATIO_TICKS, False),
        ("stage2-elf-prime95-rss-budget-savings", savings,
         "ELF Stage 2 time saved  |  Larger of 4096 MiB and Prime95 peak RSS vs 4096 MiB",
         "ELF time saved vs 4096 MiB\nBlue: expanded budget is faster",
         (1/1.2, 1/1.1, 1/1.05, 1, 1/.95, 1/.9, 1/.8), True),
    ):
        fig, axes = plt.subplots(2, 1, figsize=(max(12.5, 1.02 * len(columns)), 8.8), layout="constrained")
        for ax, (engine, label) in zip(axes, labels.items()):
            if percent:
                label = {"tree": "ELF GWNUM", "eds": "ELF EDS-GW"}[engine]
            draw_heatmap(elf, columns, views[engine], ax=ax, title=label, bounds=bounds,
                         ratio_label=color_label, ratio_ticks=ticks, percent_saved=percent,
                         cap_upper_color=not percent)
        fig.suptitle(heading + "\n" + subtitle, x=.045, ha="left")
        save_chart(fig, out_dir / name)

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=exported[0].keys())
        writer.writeheader()
        writer.writerows(exported)


def publish_batch_concurrency(csv_path, out_dir):
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty batch concurrency CSV: {csv_path}")
    summary_path = csv_path.with_name("summary.json")
    summary = json.loads(summary_path.read_bytes()) if summary_path.is_file() else {}
    version = summary.get("short_version", "")
    cpu = summary.get("cpu", "AMD Ryzen AI 9 HX 370")
    threads = int(rows[0]["threads"])
    memory_mib = int(rows[0]["memory_mib"])
    curves = int(rows[0]["curves"])
    subtitle = "  |  ".join(filter(None, [
        f"ELF EDS-GW {version}".strip(),
        cpu,
        f"{threads} CPU threads",
        f"{memory_mib} MiB budget",
        f"{curves}-curve batch",
    ]))

    bounds = sorted({int(r["b2"]) for r in rows})
    widths = sorted({int(r["bits"]) for r in rows})
    by_key = {(int(r["bits"]), int(r["b2"])): r for r in rows}
    exp_by_bits = {int(r["bits"]): int(r["exponent"]) for r in rows}
    xlabels = [f"M{exp_by_bits[w]}\n{w:,}" if w != exp_by_bits[w] else f"M{exp_by_bits[w]}\n"
               for w in widths]
    ylabels = [bound_label(b) for b in bounds]

    # 1) Faceted curves: top = effective s/curve (log), bottom = speedup vs 1x4T
    fig, axes = plt.subplots(2, len(bounds), figsize=(3.5 * len(bounds), 6.4),
                             layout="constrained", sharex="col")
    series = (
        ("cw1_wall_per_curve", None, "1×4T (4096 MiB/slot)", "#2b2b2b", "o", "-"),
        ("cw2_wall_per_curve", "cw2_speedup", "2×2T (2048 MiB/slot)", "#d06026", "s", "-"),
        ("cw4_wall_per_curve", "cw4_speedup", "4×1T (1024 MiB/slot)", "#2166ac", "^", "-"),
        ("auto_wall_per_curve", "auto_speedup", "auto", "#19814b", "D", "--"),
    )
    for col_idx, b2 in enumerate(bounds):
        ax_t = axes[0, col_idx]
        ax_s = axes[1, col_idx]
        xs = [w for w in widths if (w, b2) in by_key]
        for y_col, sp_col, label, color, marker, ls in series:
            ys = [float(by_key[(w, b2)][y_col]) for w in xs]
            ax_t.plot(xs, ys, ls=ls, marker=marker, color=color, lw=1.8 if ls == "-" else 1.5,
                      ms=4, label=label)
            if sp_col:
                sps = [float(by_key[(w, b2)][sp_col]) for w in xs]
                ax_s.plot(xs, sps, ls=ls, marker=marker, color=color, lw=1.8 if ls == "-" else 1.5,
                          ms=4, label=label)
        ax_t.set_xscale("log")
        ax_t.set_yscale("log")
        ax_t.set_title(r"$B_2=$ " + bound_label(b2), loc="left")
        ax_t.grid(which="major", color="#dddddd", linewidth=.8)
        ax_s.axhline(1.0, color="#666666", ls=":", lw=1.0)
        ax_s.set_xscale("log")
        ax_s.set_xlabel("Cofactor width (bits)")
        ax_s.xaxis.set_major_locator(LogLocator(base=10))
        ax_s.xaxis.set_major_formatter(FuncFormatter(lambda bits, _: f"{bits:,.0f}"))
        ax_s.xaxis.set_minor_locator(NullLocator())
        ax_s.grid(which="major", color="#dddddd", linewidth=.8)
        ax_s.set_ylim(0.45, 1.75)
    axes[0, 0].set_ylabel("Effective seconds / curve (batch wall / 4)")
    axes[1, 0].set_ylabel("Speedup vs 1×4T")
    axes[0, 0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("CPU Stage 2 batch concurrency\n" + subtitle, x=.03, ha="left")
    save_chart(fig, out_dir / "stage2-cpu-batch-concurrency-curves")

    # 2) Three-panel heatmap matching draw_heatmap style (normal weight, white grid, origin='lower')
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(max(11.5, 1.15 * len(widths)), 10.2), layout="constrained"
    )
    cmap_div = plt.get_cmap("RdBu").copy()
    cmap_div.set_bad("#e6e6e6")
    cmap_seq = plt.get_cmap("YlGnBu").copy()
    cmap_seq.set_bad("#e6e6e6")

    def style_grid(ax, title):
        ax.set_title(title, loc="left")
        ax.set_xticks(range(len(widths)), xlabels)
        ax.set_yticks(range(len(bounds)), ylabels)
        ax.set_ylabel(r"Requested $B_2$")
        ax.set_xticks(np.arange(len(widths)) - .5, minor=True)
        ax.set_yticks(np.arange(len(bounds)) - .5, minor=True)
        ax.grid(which="minor", color="white", linewidth=1.3)
        ax.tick_params(which="minor", bottom=False, left=False)

    # Panel 1: Best topology & speedup
    best_vals = np.full((len(bounds), len(widths)), np.nan)
    for iy, b2 in enumerate(bounds):
        for ix, w in enumerate(widths):
            r = by_key.get((w, b2))
            if r:
                best_vals[iy, ix] = float(r["best_speedup"])
    vmax_best = max(1.6, float(np.nanmax(best_vals)))
    im1 = ax1.imshow(np.ma.masked_invalid(best_vals), origin="lower", interpolation="nearest",
                     aspect="auto", cmap=cmap_seq, vmin=1.0, vmax=vmax_best)
    style_grid(ax1, "Best topology and speedup vs 1×4T  (* = auto within 3% of best)")
    for iy, b2 in enumerate(bounds):
        for ix, w in enumerate(widths):
            r = by_key.get((w, b2))
            if not r:
                continue
            sp = float(r["best_speedup"])
            auto_sp = float(r["auto_speedup"])
            mark = "*" if auto_sp >= sp * 0.97 else ""
            sec = float(r["best_wall_per_curve"])
            txt = f'{r["best_mode"]}{mark}\n{sp:.2f}×  ({sec:.2f}s)'
            ax1.text(ix, iy, txt, ha="center", va="center", fontsize=8.5,
                     color="white" if sp >= 1.32 else "#202020")
    bar1 = fig.colorbar(im1, ax=ax1, fraction=.04, pad=.025)
    bar1.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    bar1.set_label("Best speedup vs 1×4T")

    # Panel 2 & 3: 2x2T and 4x1T log2 speedup vs 1x4T
    ticks = [math.log2(r) for r in (0.5, 0.75, 1.0, 1.25, 1.5)]
    norm = TwoSlopeNorm(vmin=ticks[0], vcenter=0.0, vmax=ticks[-1])
    for ax, col, cache_col, title, bar_label in (
        (ax2, "cw2_speedup", "cw2_cache", "2×2T (2048 MiB/slot) vs 1×4T", "2×2T speedup\nBlue: faster"),
        (ax3, "cw4_speedup", "cw4_cache", "4×1T (1024 MiB/slot) vs 1×4T", "4×1T speedup\nBlue: faster"),
    ):
        vals = np.full((len(bounds), len(widths)), np.nan)
        for iy, b2 in enumerate(bounds):
            for ix, w in enumerate(widths):
                r = by_key.get((w, b2))
                if r:
                    vals[iy, ix] = math.log2(float(r[col]))
        im = ax.imshow(np.ma.masked_invalid(vals), origin="lower", interpolation="nearest",
                       aspect="auto", cmap=cmap_div, norm=norm)
        style_grid(ax, title)
        for iy, b2 in enumerate(bounds):
            for ix, w in enumerate(widths):
                r = by_key.get((w, b2))
                if not r:
                    continue
                sp = float(r[col])
                cflag = "" if int(r[cache_col]) == int(r["cw1_cache"]) else "\nno-cache"
                pos = norm(vals[iy, ix])
                ax.text(ix, iy, f"{sp:.2f}×{cflag}", ha="center", va="center", fontsize=9,
                        color="white" if pos < .19 or pos > .78 else "#202020")
        bar = fig.colorbar(im, ax=ax, fraction=.04, pad=.025, ticks=ticks)
        bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda e, _: f"{2.0**e:g}×"))
        bar.set_label(bar_label)
    ax3.set_xlabel("Mersenne carrier and cofactor width (bits)")
    fig.suptitle("CPU Stage 2 batch concurrency ratio\n" + subtitle, x=.03, ha="left")
    save_chart(fig, out_dir / "stage2-cpu-batch-concurrency-heatmap")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path, help="input matrix or Prime95 settings.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prime95-eds", action="store_true", help="plot Prime95 product tree and EDS pairs")
    mode.add_argument("--full-width", action="store_true", help="plot the paired CPU comparison at all widths")
    mode.add_argument("--four-way", action="store_true", help="plot shared Prime95 and same-backend comparisons")
    mode.add_argument("--prime95-rss-budget", action="store_true",
                      help="compare 4096 MiB with an ELF budget raised to the Prime95 peak RSS when larger")
    mode.add_argument("--batch-concurrency", type=Path,
                      help="plot 1/2/4 batch concurrency matrix CSV in the same matrix style")
    parser.add_argument("--shared-summary", type=Path, help="overlay shared four-way cases on the ELF heatmap")
    parser.add_argument("--width-manifest", type=Path, help="align comparison heatmaps to this ELF width/B2 matrix")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--csv-out", type=Path)
    args = parser.parse_args()
    if args.width_manifest and not (args.four_way or args.prime95_rss_budget):
        parser.error("--width-manifest requires --four-way or --prime95-rss-budget")
    tuned_available = LANE_TUNED_READY.is_file()
    compact_available = (GW_COMPACT / "published.json").is_file()
    measured = GW_COMPACT if compact_available else LANE_TUNED if tuned_available else None
    if (CPU_REPLAY / "published.json").is_file():
        measured = CPU_REPLAY
    fixed_data = measured / "eds-gw" if measured else DATA
    four_way_data = measured / "four-way" if measured else FOUR_WAY_DATA
    rss_data = measured / "rss-budget" if measured else PRIME95_RSS_DATA
    full_width_data = LANE_TUNED / "full-width-historical-b2" if tuned_available else FULL_WIDTH_DATA
    if measured == CPU_REPLAY:
        full_width_data = CPU_REPLAY / "full-width-historical-b2"
    if args.batch_concurrency:
        out_dir = args.out_dir or args.batch_concurrency.parent / "figures"
        out_dir.mkdir(parents=True, exist_ok=True)
        publish_batch_concurrency(args.batch_concurrency, out_dir)
        return
    if args.prime95_rss_budget:
        data, filename = rss_data, "summary.json"
    elif args.four_way:
        data, filename = four_way_data, "summary.json"
    elif args.prime95_eds:
        data, filename = PRIME95_DATA, "settings.json"
    else:
        data = full_width_data if args.full_width else fixed_data
        filename = "matrix.json"
    manifest = args.manifest or data / filename
    out_dir = args.out_dir or manifest.parent / "figures"
    csv_out = args.csv_out or manifest.parent / "matrix.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.batch_concurrency:
        out_dir = args.out_dir or args.batch_concurrency.parent / "figures"
        out_dir.mkdir(parents=True, exist_ok=True)
        publish_batch_concurrency(args.batch_concurrency, out_dir)
        return
    if args.prime95_rss_budget:
        width_manifest = args.width_manifest
        if width_manifest is None and (fixed_data / "matrix.json").is_file():
            width_manifest = fixed_data / "matrix.json"
        publish_prime95_rss(manifest, out_dir, csv_out, width_manifest)
        return
    if args.four_way:
        width_manifest = args.width_manifest
        default_layout = fixed_data / "matrix.json"
        if (width_manifest is None and default_layout.is_file()
                and manifest.resolve() == (four_way_data / "summary.json").resolve()):
            width_manifest = default_layout
        publish_four_way(manifest, out_dir, csv_out, width_manifest)
        return
    load = load_prime95_matrix if args.prime95_eds else load_matrix
    backends = PRIME95_BACKENDS if args.prime95_eds else BACKENDS
    settings, columns, matrix = load(manifest)
    if not args.prime95_eds and not args.full_width:
        apply_eds_retests(matrix, manifest, "fixed")
    rows = list(matrix.values())
    if any(row.get("eds_retest") for row in rows):
        rows = [dict(row, eds_retest=row.get("eds_retest")) for row in rows]
    if args.prime95_eds:
        renamed = {"gwnum_seconds": "prime95_tree_seconds", "eds_seconds": "prime95_eds_seconds",
                   "ratio_gwnum_over_eds": "ratio_prime95_tree_over_eds"}
        rows = [{renamed.get(key, key): value for key, value in row.items()} for row in rows]
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if args.full_width:
        for scale in ("log", "linear"):
            fig = draw_full_width(settings, columns, matrix, logarithmic=scale == "log")
            name = out_dir / f"stage2-edwards-cpu-4t-full-{scale}"
            save_chart(fig, name)
        return
    prefix = "stage2-prime95-eds-width-b2" if args.prime95_eds else "stage2-eds-gw-width-b2"
    save_chart(draw_times(settings, columns, matrix, backends), out_dir / f"{prefix}-time")
    shared = args.shared_summary
    if shared is None and not args.prime95_eds:
        default_shared = {fixed_data / "matrix.json": four_way_data / "summary.json",
                          GW_COMPACT / "eds-gw/matrix.json": GW_COMPACT / "four-way/summary.json",
                          LANE_TUNED / "eds-gw/matrix.json": LANE_TUNED / "four-way/summary.json",
                          DATA / "matrix.json": FOUR_WAY_DATA / "summary.json"}.get(manifest.resolve())
        if default_shared is not None and default_shared.exists():
            shared = default_shared
    if shared:
        shared_settings, shared_columns, shared_matrix = load_four_way(shared)
        apply_eds_retests(shared_matrix, shared, "shared")
        settings = dict(settings, shared_version=version_label(shared_settings["elf"]))
        columns = merge_columns(columns, shared_columns)
        matrix = {**matrix, **comparison_view(shared_matrix, "elf_tree", "elf_eds", shared=True)}
    save_chart(draw_heatmap(settings, columns, matrix, backends), out_dir / f"{prefix}-ratio")


if __name__ == "__main__":
    main()
