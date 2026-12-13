"""Render the GWNUM and Prime95 Stage 2 comparison at matched actual B2."""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage2/0854/prime95"
GW_COMPACT = ROOT / "data/stage2/gw-compact-auto-0859"
ENGINES = {"gwnum": ("GWNUM", "#2166ac", "o"), "prime95": ("Prime95", "#b2182b", "s")}


def load_pairs(summary):
    settings = json.loads(summary.with_name("settings.json").read_bytes())
    rows = sorted(json.loads(summary.read_bytes()), key=lambda row: row["bits"])
    if not rows or len({row["bits"] for row in rows}) != len(rows):
        raise ValueError("Expected one pair per measured bit width")
    for row in rows:
        prime, gw = row["prime95"], row["gwnum"]
        if (prime["b2"] != row["b2"] or gw["b2"] != row["b2"] or row["b2"] < row["request"]
                or prime["status"] != "NF" or gw["status"] != "NF"
                or any(not math.isfinite(x["seconds"]) or x["seconds"] <= 0 for x in (prime, gw))):
            raise ValueError(f"Invalid timing pair at {row['bits']} bits")
        if not math.isclose(prime["seconds"], sum(prime["parts"]), rel_tol=1e-12):
            raise ValueError(f"Prime95 phase timers disagree at {row['bits']} bits")
        row["ratio"] = prime["seconds"] / gw["seconds"]
    return settings, rows


def write_csv(path, settings, rows):
    result = []
    for row in rows:
        item = {key: row[key] for key in ("bits", "exponent", "b1", "sigma")}
        item.update(requested_b2=row["request"], actual_b2=row["b2"],
                    b2_increase_pct=100 * (row["b2"] / row["request"] - 1),
                    threads=settings["threads"], memory_mib=settings["memory_mib"],
                    ratio_prime95_over_gwnum=row["ratio"], stage1_point_matches=row["stage1_point_matches"])
        for engine in ENGINES:
            for key in ("seconds", "d", "fft_length", "peak_working_set_mib", "peak_private_commit_mib"):
                item[f"{engine}_{key}"] = row[engine][key]
        for phase, seconds in zip(("init", "main", "gcd"), row["prime95"]["parts"]):
            item[f"prime95_{phase}_seconds"] = seconds
        result.append(item)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=result[0].keys())
        writer.writeheader()
        writer.writerows(result)


def bound_label(b2):
    exponent = len(str(b2)) - 1
    return rf"$10^{{{exponent}}}$" if b2 == 10**exponent else f"{b2:,}"


def gwnum_version(settings):
    version = settings.get("gwnum_version", "").partition("\n")[0]
    return " ".join(version.split()[:2]) if version.startswith("ECM-ELF") else ""


def subtitle(settings, *, show_version=True):
    label = f'{settings["cpu"]}  |  {settings["threads"]} CPU threads  |  {settings["memory_mib"]} MiB budget'
    if show_version and (version := gwnum_version(settings)):
        label = version + "  |  " + label
    return label + "  |  Prime95 tray off" if settings.get("prime95_tray_icon") == 0 else label


def width_label(row):
    bits, exponent = row["bits"], row["exponent"]
    return f"M{exponent}\n{bits:,} bits" if bits != exponent else f"M{exponent}"


def draw_time(settings, rows):
    bounds = sorted({row["request"] for row in rows}, reverse=True)
    versions = {"gwnum": gwnum_version(settings).removeprefix("ECM-ELF ")}
    prime_programs = (row["prime95"].get("program", {}) for row in rows)
    prime_builds = {(program.get("version"), program.get("build"))
                    for program in prime_programs}
    if len(prime_builds) == 1:
        (version, build), = prime_builds
        if version:
            versions["prime95"] = f"{version} b{build:02d}" if isinstance(build, int) else version
    fig, axes = plt.subplots(1, len(bounds), sharey=True, squeeze=False,
                             figsize=(11.5, 4.4), layout="constrained")
    for ax, b2 in zip(axes[0], bounds):
        entries = [row for row in rows if row["request"] == b2]
        positions = list(range(len(entries)))
        for engine, (name, color, marker) in ENGINES.items():
            version = versions.get(engine)
            ax.plot(positions, [row[engine]["seconds"] for row in entries],
                    color=color, marker=marker, label=f"{name} {version}" if version else name, linewidth=1.8)
        ax.set_xticks(positions, [width_label(row) for row in entries])
        ax.margins(x=.12)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda seconds, _: f"{seconds:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", color="#dddddd", linewidth=.8)
        ax.set_title(r"Requested $B_2=$ " + bound_label(b2), loc="left")
    axes[0, 0].set_ylabel("Stage 2 wall time (seconds)")
    axes[0, -1].legend(loc="upper right")
    fig.supxlabel("Mersenne carrier and cofactor width")
    fig.suptitle("Matched Stage 2 wall time\n" + subtitle(settings, show_version=False), x=.03, ha="left")
    return fig


def draw_ratio(settings, rows):
    widths = [row["bits"] for row in rows]
    bounds = sorted({row["request"] for row in rows})
    values = np.full((len(bounds), len(widths)), np.nan)
    for x, row in enumerate(rows):
        values[bounds.index(row["request"]), x] = math.log2(row["ratio"])
    fig, ax = plt.subplots(figsize=(11.5, 3.8), layout="constrained")
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#e6e6e6")
    picture = ax.imshow(np.ma.masked_invalid(values), origin="lower", interpolation="nearest",
                        aspect="auto", cmap=cmap, vmin=-2, vmax=2)
    ax.set_title("Matched Stage 2 speed ratio\n" + subtitle(settings), loc="left")
    ax.set_xticks(range(len(widths)), [width_label(row) for row in rows])
    ax.set_yticks(range(len(bounds)), [bound_label(bound) for bound in bounds])
    ax.set_xlabel("Mersenne carrier and cofactor width")
    ax.set_ylabel(r"Requested $B_2$")
    ax.set_xticks(np.arange(len(widths)) - .5, minor=True)
    ax.set_yticks(np.arange(len(bounds)) - .5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.3)
    ax.tick_params(which="minor", bottom=False, left=False)
    for x, row in enumerate(rows):
        y = bounds.index(row["request"])
        ax.text(x, y, f'{row["ratio"]:.2f}×', ha="center", va="center", fontsize=10,
                color="white" if abs(values[y, x]) > 1.25 else "#202020")
    bar = fig.colorbar(picture, ax=ax, fraction=.04, pad=.025,
                       ticks=[-2, -1, 0, 1, 2], extend="both")
    bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda exponent, _: f"{2.0**exponent:g}×"))
    bar.set_label("Prime95 seconds / GWNUM seconds")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = GW_COMPACT / "prime95" if (GW_COMPACT / "published.json").is_file() else DATA
    replay = ROOT / "data/benchmarks/stage2_cpu_0933"
    if (replay / "published.json").is_file():
        data = replay / "prime95"
    parser.add_argument("summary", nargs="?", type=Path, default=data / "summary.json",
                        help="summary.json alongside settings.json")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--csv-out", type=Path)
    args = parser.parse_args()
    settings, rows = load_pairs(args.summary)
    write_csv(args.csv_out or args.summary.parent / "matrix.csv", settings, rows)
    out_dir = args.out_dir or args.summary.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for chart, draw in (("time", draw_time), ("ratio", draw_ratio)):
        figure = draw(settings, rows)
        name = out_dir / f"stage2-gwnum-prime95-middle-{chart}"
        figure.savefig(name.with_suffix(".png"), dpi=160)
        figure.savefig(name.with_suffix(".svg"))
        plt.close(figure)


if __name__ == "__main__":
    main()
