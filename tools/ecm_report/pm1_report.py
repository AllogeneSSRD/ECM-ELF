"""Paths and text format shared by the Mersenne.ca P-1 report tools."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parents[1] / "data"
DEFAULT_REPORT_DIR = SCRIPT_DIR / "pm1_reports"
DEFAULT_DB = DATA_DIR / "experiments" / "pm1_report" / "pm1_progress.db"
LOCAL_DB = SCRIPT_DIR / "pm1_progress.db"
if not DEFAULT_DB.exists() and LOCAL_DB.is_file():
    DEFAULT_DB = LOCAL_DB
DEFAULT_FIGURE_DIR = SCRIPT_DIR / "img"
KINDS = {"f": "Factored", "n": "Unfactored"}
FILENAME_RE = re.compile(r"report_factored_pm1([fn])_(\d{4}-\d{2}-\d{2})\.txt")
EDGE_NOTE = "*** First and last columns contain those-and-smaller/larger counts respectively ***"


def report_end(value: str) -> date | str:
    return value if value == "last" else date.fromisoformat(value)


def month_start(day: date, offset: int) -> date:
    year, month = divmod(day.year * 12 + day.month - 1 + offset, 12)
    return date(year, month + 1, 1)


def monthly_dates(start: date, end: date) -> list[date]:
    day = start.replace(day=1)
    days = []
    while day <= end:
        if day >= start:
            days.append(day)
        if (day.year, day.month) == (end.year, end.month):
            break
        day = month_start(day, 1)
    return days


def utc_today() -> date:
    return datetime.now(timezone.utc).date()


@dataclass(frozen=True)
class Report:
    day: str
    kind: str
    efforts: tuple[float, ...]
    counts: list[tuple[int, ...]]
    edge_note: bool


def parse_report(filename: str, raw: bytes) -> Report:
    match = FILENAME_RE.fullmatch(filename)
    if not match:
        raise ValueError(f"Invalid report filename: {filename}")
    kind, day = match.groups()
    date.fromisoformat(day)
    lines = iter(
        (number, line.strip())
        for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), start=1)
        if line.strip()
    )
    _, title = next(lines, (1, ""))
    expected = f"*** {day} Report of P-1 effort (GHz-days) for {KINDS[kind].upper()} exponents ***"
    if title != expected:
        raise ValueError(f"{filename}: date or report category does not match the title")

    header_line, header = next(lines, (2, ""))
    edge_note = header == EDGE_NOTE
    if edge_note:
        header_line, header = next(lines, (header_line + 1, ""))
    columns = header.split()
    try:
        numeric_efforts = tuple(map(float, columns[2:]))
        if (
            columns[:2] != ["GHz-d", "no-PM1"]
            or not numeric_efforts
            or any(not math.isfinite(effort) or effort <= 0 for effort in numeric_efforts)
            or tuple(sorted(set(numeric_efforts))) != numeric_efforts
        ):
            raise ValueError
    except ValueError:
        raise ValueError(f"{filename}:{header_line}: invalid GHz-days header") from None
    efforts = (0.0, *numeric_efforts)

    counts = []
    for line_number, line in lines:
        width, *values = line.split()
        if width != f"{len(counts)}M" or len(values) != len(efforts):
            raise ValueError(f"{filename}:{line_number}: invalid width bucket or column count")
        if any(not value.isascii() or not value.isdecimal() for value in values):
            raise ValueError(f"{filename}:{line_number}: counts must be nonnegative integers")
        counts.append(tuple(map(int, values)))
    if not counts:
        raise ValueError(f"{filename}: no width buckets")
    return Report(day, kind, efforts, counts, edge_note)
