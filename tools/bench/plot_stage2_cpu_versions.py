"""Compare two ELF CPU Stage 2 captures, keeping each backend's actual B2 fixed."""

import argparse
import csv
from pathlib import Path

from plot_stage2_eds_gw_matrix import bound_label, load_four_way, load_matrix, plt, np, save_chart


ENGINES = (("eds", "EDS-GW"), ("tree", "GWNUM product tree"))


def capture(path, matched):
    if matched:
        settings, columns, cells = load_four_way(path)
        settings = settings["elf"]
        hashes = {key: row["sha256"] for key, row in cells.items()}
    else:
        settings, columns, cells = load_matrix(path)
        hashes = {(col["bits"], b2): col["sha256"] for col in columns for b2 in col["b2"]}
    samples = {}
    for key, row in cells.items():
        for engine, _ in ENGINES:
            if matched:
                result = row[f"elf_{engine}"]
                actual, seconds, budget = result["b2"], result["seconds"], result["budget_mib"]
            else:
                if row["comparison"] != "complete":
                    raise ValueError(f"Expected a complete NF pair at {key} in {path}")
                actual, budget = row["b2"], row["memory_mib"]
                seconds = row["eds_seconds" if engine == "eds" else "gwnum_seconds"]
            samples[(*key, engine)] = (
                (row["exponent"], row["b1"], row["sigma"], hashes[key], actual, budget), seconds
            )
    return settings, columns, samples


def compare(before, after, matched):
    old, _, baseline = capture(before, matched)
    new, columns, current = capture(after, matched)
    for name in ("threads", "affinity", "cpu"):
        if old[name] != new[name]:
            raise ValueError(f"CPU conditions changed: {name}")
    if baseline.keys() != current.keys():
        raise ValueError(f"Grid mismatch: {baseline.keys() ^ current.keys()}")
    rows = []
    for key, (identity, seconds) in sorted(current.items()):
        old_id, previous = baseline[key]
        if old_id != identity:
            raise ValueError(f"Point, endpoint or memory mismatch at {key}")
        bits, requested, engine = key
        exponent, b1, sigma, sha, actual, budget = identity
        rows.append(dict(bits=bits, exponent=exponent, b1=b1, sigma=sigma, sha256=sha,
                         requested_b2=requested, actual_b2=actual, memory_mib=budget,
                         threads=new["threads"], backend=engine, old_seconds=previous,
                         new_seconds=seconds, speed_change_pct=100 * (previous / seconds - 1)))
    return old, new, columns, rows


def duration(value):
    return f"{value:.{3 if value < 1 else 2 if value < 10 else 1}f}"


def draw(old, new, columns, rows, matched):
    widths = [c["bits"] for c in columns]
    bounds = sorted({r["requested_b2"] for r in rows}, reverse=True)
    fig, axes = plt.subplots(2, 1, figsize=(max(15, 1.22 * len(widths)), 2.8 + len(bounds) * 1.45))
    fig.subplots_adjust(top=.815, bottom=.127, left=.055, right=.98, hspace=.52)
    mode = "Matched Prime95 endpoints" if matched else "Exact endpoints"
    budgets = {r["memory_mib"] for r in rows}
    budget = f"{min(budgets):,} MiB" if len(budgets) == 1 else "Matched RSS budgets"
    fig.text(.055, .942, f"CPU Stage 2    /    {mode}", weight="bold", fontsize=19, color="#152f44")
    fig.text(.055, .900, f'{new["cpu"]}    ·    {new["threads"]} threads    ·    {budget}    ·    '
             "Throughput change above, seconds per curve below (old → new)", fontsize=11, color="#3a5266")
    for ax, (engine, name) in zip(axes, ENGINES):
        field = "eds-gw" if engine == "eds" else "gwpoly"
        selected = [r for r in rows if r["backend"] == engine]
        gains = np.full((len(bounds), len(widths)), np.nan)
        for row in selected:
            x, y = widths.index(row["bits"]), bounds.index(row["requested_b2"])
            gain = gains[y, x] = row["speed_change_pct"]
            ink = "white" if abs(gain) >= 26 else "#13273b"
            ax.text(x, y-.132, f"{gain:+.1f}%", ha="center", va="center", fontsize=10, weight="bold", color=ink)
            ax.text(x, y+.205, f'{duration(row["old_seconds"])} → {duration(row["new_seconds"])}',
                    ha="center", va="center", fontsize=8.2, color=ink)
        ax.set_facecolor("#e9eef2")
        image = ax.imshow(gains, cmap="RdBu", vmin=-40, vmax=40, aspect="auto", interpolation="nearest")
        ax.set_xticks(range(len(columns)), [f'M{c["exponent"]}\n{c["bits"]:,} bits' for c in columns], fontsize=9)
        ax.set_yticks(range(len(bounds)), [bound_label(b) for b in bounds])
        ax.set_ylabel(r"Requested $B_2$" if matched else r"Exact $B_2$")
        ax.set_xticks(np.arange(len(columns))-.5, minor=True)
        ax.set_yticks(np.arange(len(bounds))-.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=1.8)
        ax.tick_params(which="both", length=0, pad=6)
        ax.spines[:].set_visible(False)
        wins = sum(r["speed_change_pct"] > 0 for r in selected)
        ax.set_title(f'{name}     {old["backend_versions"][field]}  →  {new["backend_versions"][field]}',
                     loc="left", fontsize=13, weight="bold", color="#152f44", pad=10)
        ax.set_title(f"{wins} of {len(selected)} faster", loc="right", fontsize=11, color="#3a5266", pad=10)
    bar = fig.colorbar(image, cax=fig.add_axes([.32, .036, .4, .014]), orientation="horizontal",
                       ticks=[-40, -20, 0, 20, 40], format="%d%%", extend="both")
    bar.outline.set_visible(False)
    fig.text(.295, .038, "Slower", ha="right", color="#9c2b28")
    fig.text(.745, .038, "Faster", color="#175686")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="Baseline matrix.json or four-way summary.json")
    parser.add_argument("after", type=Path, help="Current matrix.json or four-way summary.json")
    parser.add_argument("--matched", action="store_true", help="Use each backend's own Prime95 endpoint")
    parser.add_argument("--output", type=Path, required=True, help="Base filename for PNG, SVG and CSV")
    args = parser.parse_args()
    old, new, columns, rows = compare(args.before, args.after, args.matched)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_chart(draw(old, new, columns, rows, args.matched), args.output)


if __name__ == "__main__":
    main()
