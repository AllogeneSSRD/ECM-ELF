#!/usr/bin/env python3
"""
import_ecm.py  –  Import a PrimeNet ECM Progress HTML report into SQLite.

Usage:
    python import_ecm.py <report.html or directory> [--db <path>] [--force]

Environment:
    ECM_DB  –  override default DB path (same as --db)

Default DB: tools/ecm_report/ecm_progress.db  (relative to this script)
"""

import argparse
import os
import re
import sqlite3
import sys
from contextlib import closing
from html.parser import HTMLParser
from pathlib import Path

DEFAULT_DB = Path(__file__).parent / "ecm_progress.db"

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

DDL = """
CREATE TABLE IF NOT EXISTS exponents (
    exponent          INTEGER PRIMARY KEY,
    factored          INTEGER NOT NULL DEFAULT 0,
    factored_date     TEXT,                       -- YYYYMMDD, only when no→known transition observed
    last_report_date  TEXT NOT NULL,              -- YYYYMMDD from Current time
    last_current_time TEXT NOT NULL,              -- full "2026-07-29 17:20 UTC"
    t_level           INTEGER,                    -- latest progress_history.t_level
    curves            INTEGER                     -- latest progress_history.curves (NULL if all Done)
);

CREATE TABLE IF NOT EXISTS progress_history (
    exponent     INTEGER NOT NULL,
    report_date  TEXT    NOT NULL,               -- YYYYMMDD
    t_level      INTEGER NOT NULL,
    curves       INTEGER,                        -- NULL when all Done
    PRIMARY KEY (exponent, report_date),
    FOREIGN KEY (exponent) REFERENCES exponents(exponent)
);

CREATE TABLE IF NOT EXISTS ecm_report_imports (
    report_date   TEXT PRIMARY KEY,
    current_time  TEXT NOT NULL,
    report_format TEXT NOT NULL CHECK (report_format IN ('text', 'table'))
);
"""


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(DDL)
    _migrate_exponents_latest_progress(conn)
    conn.commit()


def _migrate_exponents_latest_progress(conn: sqlite3.Connection) -> None:
    """Add t_level/curves to existing DBs and backfill from progress_history."""
    cols = {row[1] for row in conn.execute("PRAGMA table_info(exponents)")}
    if {"t_level", "curves"} <= cols:
        return
    if "t_level" not in cols:
        conn.execute("ALTER TABLE exponents ADD COLUMN t_level INTEGER")
    if "curves" not in cols:
        conn.execute("ALTER TABLE exponents ADD COLUMN curves INTEGER")

    conn.execute(
        """
        UPDATE exponents
        SET
            t_level = (
                SELECT ph.t_level FROM progress_history ph
                WHERE ph.exponent = exponents.exponent
                ORDER BY ph.report_date DESC LIMIT 1
            ),
            curves = (
                SELECT ph.curves FROM progress_history ph
                WHERE ph.exponent = exponents.exponent
                ORDER BY ph.report_date DESC LIMIT 1
            ),
            last_report_date = (
                SELECT ph.report_date FROM progress_history ph
                WHERE ph.exponent = exponents.exponent
                ORDER BY ph.report_date DESC LIMIT 1
            )
        WHERE EXISTS (
            SELECT 1 FROM progress_history ph WHERE ph.exponent = exponents.exponent
        )
        """
    )


# ---------------------------------------------------------------------------
# HTML parser
# ---------------------------------------------------------------------------

class ECMHTMLParser(HTMLParser):
    """
    Extracts from the PrimeNet ECM Progress page:
      - current_time  : str  e.g. "2026-07-29 17:20 UTC"
      - report_date   : str  YYYYMMDD derived from current_time
      - ranges        : dict  { 'no': (lo, hi), 'known': (lo, hi) }
      - sections      : dict  { 'no': [(exp, t_level, curves), ...],
                                'known': [(exp, t_level, curves), ...] }
    """

    _PRE_IDS = {
        "mersenne_numbers_with_no_known_factors": "no",
        "mersenne_numbers_with_known_factors":    "known",
    }
    _TABLE_CONTAINERS = {"ecmnof": "no", "ecm": "known"}
    _RANGE_NAMES = {
        "ecmnof_lo": ("no",    "lo"),
        "ecmnof_hi": ("no",    "hi"),
        "ecm_lo":    ("known", "lo"),
        "ecm_hi":    ("known", "hi"),
    }

    def __init__(self):
        super().__init__()
        self.current_time: str | None = None
        self.report_date:  str | None = None
        self.ranges  = {"no": {}, "known": {}}
        self.sections = {"no": [], "known": []}
        self.table_sections: set[str] = set()

        self._in_pre: str | None = None   # 'no' | 'known' | None
        self._pre_buf: list[str] = []
        self._capture_time = False
        self._div_depth = 0
        self._table_container: tuple[int, str] | None = None
        self._table_section: str | None = None
        self._table_digits: list[int] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    # -- tag handlers --------------------------------------------------------

    def handle_starttag(self, tag, attrs):
        attrs_d = dict(attrs)

        if tag == "pre":
            pid = attrs_d.get("id", "")
            if pid in self._PRE_IDS:
                self._in_pre = self._PRE_IDS[pid]
                self._pre_buf = []

        if tag == "input":
            name = attrs_d.get("name", "")
            val  = attrs_d.get("value", "")
            if name in self._RANGE_NAMES:
                section, key = self._RANGE_NAMES[name]
                try:
                    self.ranges[section][key] = int(val)
                except ValueError:
                    pass

        if tag == "div":
            self._div_depth += 1
            section = self._TABLE_CONTAINERS.get(attrs_d.get("id"))
            if section:
                self._table_container = (self._div_depth, section)
            style = attrs_d.get("style", "")
            if "float: right" in style and "font-size: 9pt" in style:
                self._capture_time = True

        if tag == "table" and self._table_container:
            self._table_section = self._table_container[1]
            self._table_digits = []
        if self._table_section is not None:
            if tag == "tr":
                # PrimeNet table data rows can omit their closing </tr>.
                self._finish_table_row()
                self._row = []
            elif tag in ("td", "th") and self._row is not None:
                self._finish_table_cell()
                self._cell = []

    def handle_endtag(self, tag):
        if tag == "pre" and self._in_pre is not None:
            self._finish_pre(self._in_pre, self._pre_buf)
            self._in_pre = None
            self._pre_buf = []
        if self._table_section is not None:
            if tag in ("td", "th"):
                self._finish_table_cell()
            elif tag in ("tr", "table"):
                self._finish_table_row()
                if tag == "table":
                    if self._table_digits:
                        self.table_sections.add(self._table_section)
                    self._table_section = None
        if tag == "div":
            if self._table_container and self._table_container[0] == self._div_depth:
                self._table_container = None
            self._div_depth -= 1
            self._capture_time = False

    def handle_data(self, data):
        if self._in_pre is not None:
            self._pre_buf.append(data)
            return
        if self._cell is not None:
            self._cell.append(data)
        if self._capture_time and "Current time:" in data:
            m = re.search(r"Current time:\s*(\d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC)", data)
            if m:
                self.current_time = m.group(1)
                date_part = self.current_time[:10].replace("-", "")
                self.report_date = date_part
            self._capture_time = False

    def _finish_table_cell(self) -> None:
        if self._cell is not None:
            self._row.append("".join(self._cell).strip())
            self._cell = None

    def _finish_table_row(self) -> None:
        self._finish_table_cell()
        row, self._row = self._row, None
        if not row:
            return
        first = row[0]
        if first == "Digits in factor":
            self._table_digits = [int(value) for value in row[1:]]
            if not self._table_digits:
                raise ValueError("missing ECM level columns in table header")
            return
        if not self._table_digits or first in ("Bound #1", "Curves to test"):
            return

        exponent = int("".join(first.replace(",", "").split()))
        values = [value.replace(",", "") for value in row[1:1 + len(self._table_digits)]]
        while values and not values[-1]:
            values.pop()
        if not values or any(value.lower() != "done" and not value.isdecimal() for value in values):
            raise ValueError(f"invalid ECM table progress for exponent {exponent}")
        level, curves = self._compute_t_curves(self._table_digits, values)
        self.sections[self._table_section].append((exponent, level, curves))

    # -- pre block processor -------------------------------------------------

    def _finish_pre(self, section: str, buf: list[str]) -> None:
        text = "".join(buf)
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            return

        # first line: "Digits in factor  25  30  35 ..."
        header = lines[0]
        if not header.startswith("Digits in factor"):
            raise ValueError(f"Unexpected header in {section!r} section: {header!r}")
        digits = [int(x) for x in header.split()[3:]]  # skip "Digits", "in", "factor"

        for line in lines[1:]:
            parts = line.split("\t")
            # skip metadata rows
            if parts[0] in ("Bound #1", "Curves to test"):
                continue
            try:
                exp = int(parts[0])
            except ValueError:
                continue

            values = parts[1:]  # may be shorter than digits if trailing columns absent
            t_level, curves = self._compute_t_curves(digits, values)
            self.sections[section].append((exp, t_level, curves))

    @staticmethod
    def _compute_t_curves(digits: list[int], values: list[str]) -> tuple[int, int | None]:
        """
        Return (t_level, curves).
        t_level = digit of first non-Done column; if all Done, t_level = highest digit.
        curves  = integer at that column; NULL (None) if all Done and no trailing number.
        """
        for i, val in enumerate(values):
            v = val.strip()
            if v.lower() != "done":
                try:
                    curves = int(v)
                except ValueError:
                    curves = None
                return digits[i], curves

        # all supplied values are "Done"
        t_level = digits[len(values) - 1] if values else digits[-1]
        return t_level, None


def parse_html(path: Path) -> ECMHTMLParser:
    parser = ECMHTMLParser()
    parser.feed(path.read_text(encoding="utf-8", errors="replace"))
    parser.close()
    return parser


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def validate_parsed(p: ECMHTMLParser) -> None:
    if not p.current_time:
        sys.exit("ERROR: Could not find 'Current time:' in the HTML. Aborting.")
    if p.table_sections and p.table_sections != {"no", "known"}:
        sys.exit("ERROR: Incomplete Mersenne ECM tables in the HTML report.")
    for name, rows in p.sections.items():
        if len({exp for exp, *_ in rows}) != len(rows):
            sys.exit(f"ERROR: Duplicate exponent found in the {name} section.")
        if p.table_sections:
            lo, hi = (p.ranges[name].get(bound) for bound in ("lo", "hi"))
            if lo is None or hi is None or lo > hi or any(not lo <= exp <= hi for exp, *_ in rows):
                sys.exit(f"ERROR: Mersenne rows outside the declared {name} range.")

    # check for exponents appearing in both sections
    no_set    = {exp for exp, *_ in p.sections["no"]}
    known_set = {exp for exp, *_ in p.sections["known"]}
    overlap   = no_set & known_set
    if overlap:
        sample = sorted(overlap)[:5]
        sys.exit(
            f"ERROR: {len(overlap)} exponent(s) appear in BOTH sections "
            f"(e.g. {sample}). This indicates a malformed report. Aborting."
        )


# ---------------------------------------------------------------------------
# Conflict detection
# ---------------------------------------------------------------------------

def existing_report_dates(conn: sqlite3.Connection) -> set[str]:
    return {day for (day,) in conn.execute(
        """
        SELECT report_date FROM ecm_report_imports
        UNION SELECT report_date FROM progress_history
        UNION SELECT last_report_date FROM exponents
        """
    )}


def check_date_conflicts(report_date: str, force: bool) -> None:
    msg = (
        f"WARNING: An ECM report for {report_date} already exists. "
        "Same-day text re-import can overwrite that day's snapshot."
    )

    if force:
        print(msg + "\n--force set, overwriting.", file=sys.stderr)
        return

    # isatty() can be true in IDE/agent shells that still cannot provide input.
    if sys.stdin.isatty():
        print(msg, file=sys.stderr)
        try:
            answer = input("Overwrite existing data? [y/N] ").strip().lower()
        except EOFError:
            sys.exit(
                "Non-interactive session: re-run with --force to overwrite."
            )
        if answer != "y":
            sys.exit("Aborted by user.")
        return

    sys.exit(
        msg + "\nNon-interactive session: re-run with --force to overwrite."
    )


# ---------------------------------------------------------------------------
# Progress history (sparse: only store when t_level/curves change)
# ---------------------------------------------------------------------------

def _same_progress(
    t0: int, c0: int | None, t1: int, c1: int | None
) -> bool:
    return t0 == t1 and c0 == c1


def compact_progress_history(conn: sqlite3.Connection) -> int:
    """
    Remove consecutive duplicate snapshots per exponent (same t_level/curves).
    Returns number of deleted rows. Safe to run repeatedly.
    """
    rows = conn.execute(
        """
        SELECT exponent, report_date, t_level, curves
        FROM progress_history
        ORDER BY exponent, report_date
        """
    ).fetchall()
    to_delete: list[tuple[int, str]] = []
    prev_exp = prev_t = prev_c = None
    for exp, date, t, c in rows:
        if prev_exp == exp and _same_progress(prev_t, prev_c, t, c):
            to_delete.append((exp, date))
        else:
            prev_exp, prev_t, prev_c = exp, t, c
    if to_delete:
        conn.executemany(
            "DELETE FROM progress_history WHERE exponent = ? AND report_date = ?",
            to_delete,
        )
    return len(to_delete)


def _load_prev_progress(
    conn: sqlite3.Connection, report_date: str, lo: int, hi: int,
) -> dict[int, tuple[int, int | None]]:
    """Latest (t_level, curves) for each exponent with report_date < given date."""
    rows = conn.execute(
        """
        SELECT ph.exponent, ph.t_level, ph.curves
        FROM progress_history ph
        INNER JOIN (
            SELECT exponent, MAX(report_date) AS md
            FROM progress_history
            WHERE report_date < ? AND exponent BETWEEN ? AND ?
            GROUP BY exponent
        ) latest
          ON ph.exponent = latest.exponent AND ph.report_date = latest.md
        """,
        (report_date, lo, hi),
    ).fetchall()
    return {int(e): (int(t), c) for e, t, c in rows}


def _load_same_day_exponents(conn: sqlite3.Connection, report_date: str) -> set[int]:
    rows = conn.execute(
        "SELECT exponent FROM progress_history WHERE report_date = ?",
        (report_date,),
    ).fetchall()
    return {int(r[0]) for r in rows}

def import_report(conn: sqlite3.Connection, p: ECMHTMLParser, report_date: str) -> None:
    cursor = conn.cursor()

    all_rows: list[tuple[int, int, int | None, int]] = []  # (exp, t, curves, factored)
    for exp, t, curves in p.sections["no"]:
        all_rows.append((exp, t, curves, 0))
    for exp, t, curves in p.sections["known"]:
        all_rows.append((exp, t, curves, 1))

    # determine intersection range for migration detection
    no_lo    = p.ranges["no"].get("lo")
    no_hi    = p.ranges["no"].get("hi")
    known_lo = p.ranges["known"].get("lo")
    known_hi = p.ranges["known"].get("hi")

    def in_intersection(exp: int) -> bool:
        if None in (no_lo, no_hi, known_lo, known_hi):
            return False
        lo = max(no_lo, known_lo)
        hi = min(no_hi, known_hi)
        return lo <= exp <= hi

    inserted = skipped = removed = updated_factored = 0
    exponents = [exp for exp, *_ in all_rows]
    prev_map = _load_prev_progress(conn, report_date, min(exponents), max(exponents))
    same_day = _load_same_day_exponents(conn, report_date)

    for exp, t_level, curves, factored_now in all_rows:
        # --- exponents upsert ---
        existing = cursor.execute(
            "SELECT factored, factored_date, last_report_date FROM exponents WHERE exponent = ?",
            (exp,),
        ).fetchone()

        if existing is None:
            cursor.execute(
                """INSERT INTO exponents
                   (exponent, factored, factored_date, last_report_date, last_current_time,
                    t_level, curves)
                   VALUES (?, ?, NULL, ?, ?, ?, ?)""",
                (exp, factored_now, report_date, p.current_time, t_level, curves),
            )
        elif not p.table_sections or report_date >= existing[2]:
            prev_factored, prev_fdate, prev_report_date = existing
            new_factored = prev_factored  # only goes 0→1
            new_fdate    = prev_fdate

            if factored_now == 1 and prev_factored == 0 and in_intersection(exp):
                # genuine no→known migration observed
                new_factored = 1
                new_fdate    = report_date
                updated_factored += 1
                print(f"  [MIGRATION] Exponent {exp} moved to known factors on {report_date}")
            elif factored_now == 1 and prev_factored == 0:
                # seen in known but outside intersection – just mark factored, no date
                new_factored = 1

            if factored_now == 0 and prev_factored == 1:
                print(
                    f"  [WARNING] Exponent {exp} was factored but now appears in "
                    f"no_known_factors section. Keeping factored status.",
                    file=sys.stderr,
                )

            # Main-table t_level/curves track the latest report date only.
            is_latest = report_date >= prev_report_date
            if is_latest:
                cursor.execute(
                    """UPDATE exponents
                       SET factored = ?, factored_date = ?,
                           last_report_date = ?, last_current_time = ?,
                           t_level = ?, curves = ?
                       WHERE exponent = ?""",
                    (
                        new_factored, new_fdate,
                        report_date, p.current_time,
                        t_level, curves, exp,
                    ),
                )
            else:
                cursor.execute(
                    """UPDATE exponents
                       SET factored = ?, factored_date = ?
                       WHERE exponent = ?""",
                    (new_factored, new_fdate, exp),
                )

        # --- progress_history: sparse (only when changed vs prior snapshot) ---
        prev = prev_map.get(exp)
        unchanged = prev is not None and _same_progress(
            prev[0], prev[1], t_level, curves
        )
        if unchanged:
            if exp in same_day:
                cursor.execute(
                    "DELETE FROM progress_history WHERE exponent = ? AND report_date = ?",
                    (exp, report_date),
                )
                removed += 1
            skipped += 1
        else:
            cursor.execute(
                """INSERT INTO progress_history (exponent, report_date, t_level, curves)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(exponent, report_date) DO UPDATE SET
                       t_level = excluded.t_level,
                       curves  = excluded.curves""",
                (exp, report_date, t_level, curves),
            )
            inserted += 1

    print(
        f"Done. history written={inserted}, skipped(unchanged)={skipped}, "
        f"removed(same-day redundant)={removed}; "
        f"{updated_factored} exponent(s) newly marked as factored."
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import a PrimeNet ECM Progress HTML report into SQLite."
    )
    parser.add_argument("html", type=Path, help="HTML report file or directory of .html reports")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(os.environ.get("ECM_DB", DEFAULT_DB)),
        help="SQLite database path (default: ecm_progress.db next to this script)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing dates when importing text-format reports",
    )
    args = parser.parse_args()

    paths = sorted(args.html.glob("*.html")) if args.html.is_dir() else [args.html]
    if not paths:
        parser.error(f"no .html reports in {args.html}")
    reports = []
    try:
        for path in paths:
            print(f"Parsing {path} …")
            p = parse_html(path)
            validate_parsed(p)
            if not any(p.sections.values()):
                parser.exit(1, f"ERROR: No exponent rows found in {path}.\n")
            reports.append(p)
        reports.sort(key=lambda p: (p.report_date, bool(p.table_sections)))

        args.db.parent.mkdir(parents=True, exist_ok=True)
        imported = skipped = 0
        with closing(sqlite3.connect(args.db, timeout=30)) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
            init_db(conn)
            with conn:
                conn.execute("BEGIN IMMEDIATE")
                existing = existing_report_dates(conn)
                if any(not p.table_sections for p in reports):
                    deleted = compact_progress_history(conn)
                    if deleted:
                        print(f"Compacted progress_history: removed {deleted} redundant row(s).")
                for p in reports:
                    day = p.report_date
                    report_format = "table" if p.table_sections else "text"
                    if day in existing:
                        if report_format == "table":
                            print(f"Skip {day}: existing report takes precedence.")
                            skipped += 1
                            continue
                        check_date_conflicts(day, args.force)
                    print(
                        f"Importing {day} ({p.current_time}, {report_format}) into {args.db}: "
                        f"{len(p.sections['no'])} no_known, {len(p.sections['known'])} known."
                    )
                    import_report(conn, p, day)
                    conn.execute(
                        """
                        INSERT INTO ecm_report_imports (report_date, current_time, report_format)
                        VALUES (?, ?, ?)
                        ON CONFLICT(report_date) DO UPDATE SET
                            current_time = excluded.current_time, report_format = excluded.report_format
                        """,
                        (day, p.current_time, report_format),
                    )
                    existing.add(day)
                    imported += 1
        print(f"Reports imported={imported}, skipped={skipped}.")
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
