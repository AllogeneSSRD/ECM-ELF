#!/usr/bin/env python3
"""Import a folder of Mersenne.ca P-1 text reports into SQLite."""

from __future__ import annotations

import argparse
import hashlib
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from pm1_report import DEFAULT_DB, DEFAULT_REPORT_DIR, parse_report

SCHEMA = """
CREATE TABLE IF NOT EXISTS pm1_reports (
    report_date TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('f', 'n')),
    source_file TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    edge_note INTEGER NOT NULL,
    PRIMARY KEY (report_date, kind)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS pm1_counts (
    report_date TEXT NOT NULL,
    kind TEXT NOT NULL,
    width_m INTEGER NOT NULL CHECK (width_m >= 0),
    effort_ghz_days REAL NOT NULL CHECK (effort_ghz_days >= 0),
    exponent_count INTEGER NOT NULL CHECK (exponent_count >= 0),
    PRIMARY KEY (report_date, kind, width_m, effort_ghz_days),
    FOREIGN KEY (report_date, kind) REFERENCES pm1_reports ON DELETE CASCADE
) WITHOUT ROWID;
"""


def import_file(conn: sqlite3.Connection, path: Path) -> int | None:
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        existing = conn.execute(
            "SELECT sha256 FROM pm1_reports WHERE source_file = ?", (path.name,)
        ).fetchone()
        if existing == (digest,):
            return None

        report = parse_report(path.name, raw)
        key = (report.day, report.kind)
        conn.execute("DELETE FROM pm1_reports WHERE report_date = ? AND kind = ?", key)
        conn.execute(
            "INSERT INTO pm1_reports VALUES (?, ?, ?, ?, ?)",
            (*key, path.name, digest, report.edge_note),
        )
        conn.executemany(
            "INSERT INTO pm1_counts VALUES (?, ?, ?, ?, ?)",
            (
                (*key, width, effort, count)
                for width, counts in enumerate(report.counts)
                for effort, count in zip(report.efforts, counts)
            ),
        )
    return len(report.counts) * len(report.efforts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = parser.parse_args()
    paths = sorted(args.in_dir.glob("report_factored_pm1[fn]_*.txt"))
    if not paths:
        parser.error(f"no P-1 text reports in {args.in_dir}")

    failed = 0
    try:
        args.db.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(args.db, timeout=30)) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.executescript(SCHEMA)
            for path in paths:
                try:
                    rows = import_file(conn, path)
                    status = "unchanged" if rows is None else f"{rows:,} cells imported"
                    print(f"{path.name}: {status}")
                except (OSError, ValueError, OverflowError, sqlite3.Error) as exc:
                    print(f"{path.name}: {exc}", file=sys.stderr)
                    failed += 1
    except (OSError, sqlite3.Error) as exc:
        print(f"{args.db}: {exc}", file=sys.stderr)
        return 1
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
