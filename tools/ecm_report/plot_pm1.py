#!/usr/bin/env python3
"""Plot P-1 effort distributions and their changes by Mersenne bit length."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter
from matplotlib.colors import LogNorm, SymLogNorm
from matplotlib.ticker import MaxNLocator

from pm1_report import DEFAULT_DB, DEFAULT_FIGURE_DIR, KINDS, monthly_dates, report_end


@dataclass(frozen=True)
class Grid:
    lo: int
    hi: int
    efforts: tuple[float, ...]
    edge_note: bool


def load_snapshot(
    conn: sqlite3.Connection, day: str, lo: int, hi: int
) -> tuple[Grid, list[np.ndarray]]:
    grids = []
    panels = []
    for kind in KINDS:
        rows = conn.execute(
            """
            SELECT width_m, effort_ghz_days, exponent_count
            FROM pm1_counts
            WHERE report_date = ? AND kind = ? AND width_m BETWEEN ? AND ?
            ORDER BY width_m, effort_ghz_days
            """,
            (day, kind, lo, hi),
        ).fetchall()
        if not rows:
            raise ValueError(f"{day}: no {KINDS[kind].lower()} data for that bit-length range")
        (edge_note,) = conn.execute(
            "SELECT edge_note FROM pm1_reports WHERE report_date = ? AND kind = ?", (day, kind)
        ).fetchone()
        efforts = tuple(effort for width, effort, _ in rows if width == rows[0][0])
        grids.append(Grid(rows[0][0], rows[-1][0], efforts, bool(edge_note)))
        counts = np.fromiter((count for _, _, count in rows), dtype=np.int64, count=len(rows))
        panels.append(counts.reshape(-1, len(efforts)).T)
    if grids[0] != grids[1]:
        raise ValueError(f"{day}: factored and unfactored reports have different bins")
    return grids[0], panels


def draw_panels(grid: Grid, panels: list[np.ndarray], norm, *, change: bool):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 8), layout="constrained")
    cmap = plt.get_cmap("RdBu" if change else "YlOrRd").copy()
    cmap.set_bad("#e6e6e6")
    extent = (grid.lo, grid.hi + 1, -0.5, len(grid.efforts) - 0.5)
    labels = ["no-PM1", *(f"{effort:g}" for effort in grid.efforts[1:])]
    if grid.edge_note:
        labels[-1] = f"≥{labels[-1]}"
    images = []
    for ax, category, values in zip(axes, KINDS.values(), panels):
        image = ax.imshow(
            np.ma.masked_equal(values, 0), extent=extent, origin="lower",
            interpolation="nearest", aspect="auto", cmap=cmap, norm=norm,
        )
        images.append(image)
        ax.set_title(category, loc="left")
        ax.set_yticks(range(len(labels)), labels=labels, fontsize=8)
        ax.set_ylabel("P-1 effort (GHz-days)")
    axes[-1].xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    axes[-1].set_xlabel("Mersenne bit length (million bits)")
    fig.colorbar(
        images[0], ax=axes, fraction=0.03, pad=0.02,
        label="Change in exponent count" if change else "Exponent count",
    )
    return fig, images


def change_norm(frames: list[list[np.ndarray]]) -> SymLogNorm:
    limit = max(1, max(int(np.abs(values).max()) for panels in frames for values in panels))
    return SymLogNorm(linthresh=1, vmin=-limit, vmax=limit)


def count_norm(frames: list[list[np.ndarray]]) -> LogNorm:
    limit = max(2, max(int(values.max()) for panels in frames for values in panels))
    return LogNorm(vmin=1, vmax=limit)


def save_png(fig, path: Path) -> None:
    try:
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)
    print(f"Saved {path}")


def save_timeline(
    grid: Grid, labels: list[str], frames: list[list[np.ndarray]], path: Path, *, change: bool
) -> None:
    norm = change_norm(frames) if change else count_norm(frames)
    fig, images = draw_panels(grid, frames[0], norm, change=change)
    heading = "P-1 effort distribution change" if change else "P-1 effort distribution"
    title = fig.suptitle("")
    writer = PillowWriter(fps=1)
    try:
        with writer.saving(fig, str(path), dpi=120):
            for label, panels in zip(labels, frames):
                title.set_text(f"{heading}  |  {label}")
                for image, values in zip(images, panels):
                    image.set_data(np.ma.masked_equal(values, 0))
                writer.grab_frame()
    finally:
        plt.close(fig)
    print(f"Saved {path}")


def monthly_pairs(days: list[date], gap: int) -> list[tuple[str, str]]:
    by_month = {day.year * 12 + day.month: day.isoformat() for day in days}
    return [
        (first, by_month[month + gap])
        for month, first in by_month.items()
        if month + gap in by_month
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    parser.add_argument(
        "--plot", choices=("heatmap", "snapshots", "status-timeline", "change", "timeline", "all"),
        default="all",
    )
    parser.add_argument("--from", dest="start", type=date.fromisoformat, help="starting date (YYYY-MM-DD)")
    parser.add_argument("--to", dest="end", type=report_end, help="ending date (YYYY-MM-DD or last)")
    parser.add_argument("--monthly", action="store_true", help="use first-of-month reports only")
    parser.add_argument("--cumulative", action="store_true", help="compare each monthly GIF frame with the first complete month")
    parser.add_argument("--change-months", type=int, help="calendar gap for each monthly change PNG (default: 2)")
    parser.add_argument("--lo", type=int, default=0, help="first bit-length bucket in millions")
    parser.add_argument("--hi", type=int, help="last bit-length bucket in millions (inclusive)")
    args = parser.parse_args()
    if args.lo < 0 or (args.hi is not None and args.hi < args.lo):
        parser.error("bit-length bounds must satisfy 0 <= --lo <= --hi")
    if args.change_months is not None and (not args.monthly or args.change_months < 1):
        parser.error("--change-months must be positive and requires --monthly")
    if args.cumulative and (not args.monthly or args.plot not in ("timeline", "all")):
        parser.error("--cumulative requires --monthly and --plot timeline or all")
    if args.plot in ("snapshots", "status-timeline") and not args.monthly:
        parser.error(f"--plot {args.plot} requires --monthly")

    try:
        with closing(sqlite3.connect(f"{args.db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
            conn.execute("BEGIN")
            days = [
                day for (day,) in conn.execute(
                    "SELECT report_date FROM pm1_reports GROUP BY report_date "
                    "HAVING COUNT(*) = 2 ORDER BY report_date"
                )
            ]
            if not days:
                raise ValueError("no complete report dates in the database")
            until = args.end if isinstance(args.end, date) else date.fromisoformat(days[-1])
            if args.start and args.start > until:
                raise ValueError("--from must be on or before --to")

            snapshot_days = []
            if args.monthly:
                report_days = set(days)
                months = monthly_dates(args.start or until.replace(month=1, day=1), until)
                available_months = [day for day in months if day.isoformat() in report_days]
                missing = [day.isoformat() for day in months if day.isoformat() not in report_days]
                if missing:
                    print(f"Missing complete monthly reports: {', '.join(missing)}", file=sys.stderr)
                if not available_months:
                    raise ValueError("no complete first-of-month reports in the date range")
                end = available_months[-1].isoformat()
                if args.plot in ("snapshots", "status-timeline"):
                    snapshot_days = [day.isoformat() for day in available_months]
                change_pairs = monthly_pairs(available_months, args.change_months or 2)
                if args.cumulative:
                    baseline = available_months[0].isoformat()
                    timeline_pairs = [(baseline, day.isoformat()) for day in available_months[1:]]
                else:
                    timeline_pairs = monthly_pairs(available_months, 1)
            else:
                end = until.isoformat()
                start = args.start.isoformat() if args.start else None
                if end not in days or (start and start not in days):
                    raise ValueError("--from and --to must be dates with both types of report")
                available = [day for day in days if (start is None or day >= start) and day <= end]
                timeline_days = available if start else available[-14:]
                change_pairs = [(start or available[-2], end)] if len(available) >= 2 else []
                timeline_pairs = (
                    [(timeline_days[0], day) for day in timeline_days] if len(timeline_days) >= 2 else []
                )

            if args.plot in ("all", "change") and not change_pairs:
                message = "No report pairs available for the requested change interval."
                if args.plot == "change":
                    raise ValueError(message)
                print(message, file=sys.stderr)
            if args.plot in ("all", "timeline") and not timeline_pairs:
                message = "No report pairs available for the requested timeline."
                if args.plot == "timeline":
                    raise ValueError(message)
                print(message, file=sys.stderr)
            if args.plot not in ("all", "change"):
                change_pairs = []
            if args.plot not in ("all", "timeline"):
                timeline_pairs = []

            selected = {day for pair in change_pairs + timeline_pairs for day in pair}
            selected.update(snapshot_days)
            if args.plot in ("all", "heatmap"):
                selected.add(end)
            hi = args.hi if args.hi is not None else (1 << 63) - 1
            snapshots = {day: load_snapshot(conn, day, args.lo, hi) for day in sorted(selected)}

        grid, _ = next(iter(snapshots.values()))
        if any(other_grid != grid for other_grid, _ in snapshots.values()):
            raise ValueError("selected reports use different bins. Choose dates with the same report layout.")

        args.out_dir.mkdir(parents=True, exist_ok=True)
        suffix = f"{grid.lo}-{grid.hi}M"
        if args.plot in ("all", "heatmap", "snapshots"):
            plot_days = snapshot_days if args.plot == "snapshots" else [end]
            norm = count_norm([snapshots[day][1] for day in plot_days])
            for day in plot_days:
                fig, _ = draw_panels(grid, snapshots[day][1], norm, change=False)
                fig.suptitle(f"P-1 effort distribution  |  {day}")
                name = (
                    f"pm1_heatmap_{grid.lo}-{grid.hi + 1}M_last.png"
                    if args.end == "last" and not args.monthly
                    else f"pm1_heatmap_{day}_{suffix}.png"
                )
                save_png(fig, args.out_dir / name)
        if args.plot == "status-timeline":
            first, last = snapshot_days[0], snapshot_days[-1]
            save_timeline(
                grid, snapshot_days, [snapshots[day][1] for day in snapshot_days],
                args.out_dir / f"pm1_timeline_monthly_status_{first}_{last}_{suffix}.gif",
                change=False,
            )
        if change_pairs:
            frames = [
                [new - old for new, old in zip(snapshots[last][1], snapshots[first][1])]
                for first, last in change_pairs
            ]
            norm = change_norm(frames)
            for (first, last), changes in zip(change_pairs, frames):
                fig, _ = draw_panels(grid, changes, norm, change=True)
                fig.suptitle(f"P-1 effort distribution change  |  {first} → {last}")
                save_png(fig, args.out_dir / f"pm1_change_{first}_{last}_{suffix}.png")
        if timeline_pairs:
            frames = [
                [new - old for new, old in zip(snapshots[last][1], snapshots[first][1])]
                for first, last in timeline_pairs
            ]
            first, last = timeline_pairs[0][0], timeline_pairs[-1][1]
            mode = "_monthly" if args.monthly else ""
            if args.cumulative:
                mode += "_cumulative"
            save_timeline(
                grid, [f"{start} → {end}" for start, end in timeline_pairs], frames,
                args.out_dir / f"pm1_timeline{mode}_{first}_{last}_{suffix}.gif",
                change=True,
            )
    except (OSError, ValueError, OverflowError, sqlite3.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
