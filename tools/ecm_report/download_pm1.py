#!/usr/bin/env python3
"""Download the two daily Mersenne.ca P-1 reports in their original text format."""

from __future__ import annotations

import argparse
import http.client
import math
import sys
import time
import urllib.request
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

from pm1_report import DEFAULT_REPORT_DIR, KINDS, monthly_dates, parse_report, report_end, utc_today

BASE_URL = "https://www.mersenne.ca/factored_counts_report_pm1/"
USER_AGENT = "ECM-ELF-ecm_report/1.0 (P-1 report downloader)"


def download_reports(day: date, out_dir: Path, timeout: float) -> None:
    reports = {}
    for kind in KINDS:
        filename = f"report_factored_pm1{kind}_{day.isoformat()}.txt"
        url = f"{BASE_URL}{day.year}/{filename}"
        print(f"GET {url}", flush=True)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
        parse_report(filename, raw)
        reports[filename] = raw

    out_dir.mkdir(parents=True, exist_ok=True)
    for filename, raw in reports.items():
        destination = out_dir / filename
        temporary = None
        try:
            with NamedTemporaryFile(dir=out_dir, suffix=".part", delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(raw)
            temporary.replace(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        print(f"Saved {destination} ({len(raw):,} bytes)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="download once and exit")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--date", type=date.fromisoformat, help="archive date (YYYY-MM-DD, with --once)")
    mode.add_argument("--monthly", action="store_true", help="download the first day of every month in the range")
    parser.add_argument("--from", dest="start", type=date.fromisoformat, help="range start (default: January 1 of the ending year)")
    parser.add_argument("--to", dest="end", type=report_end, help="range end (YYYY-MM-DD or last, default: today UTC)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--interval", type=float, default=24, help="hours between downloads (default: 24)")
    parser.add_argument("--timeout", type=float, default=120, help="HTTP timeout in seconds (default: 120)")
    args = parser.parse_args()
    if args.date and not args.once:
        parser.error("--date requires --once")
    if not args.monthly and (args.start or args.end):
        parser.error("--from and --to require --monthly")
    if any(not math.isfinite(value) or value <= 0 for value in (args.interval, args.timeout)):
        parser.error("--interval and --timeout must be finite and positive")

    try:
        if args.monthly:
            end = args.end if isinstance(args.end, date) else utc_today()
            days = monthly_dates(args.start or end.replace(month=1, day=1), end)
            if not days:
                parser.error("the date range contains no first-of-month dates")
            failed = 0
            for day in days:
                try:
                    download_reports(day, args.out_dir, args.timeout)
                except (OSError, ValueError, http.client.HTTPException) as exc:
                    print(f"{day}: download failed: {exc}", file=sys.stderr, flush=True)
                    failed += 1
            print(f"Downloaded {len(days) - failed}/{len(days)} monthly report pairs.")
            return int(failed > 0)

        while True:
            started = time.monotonic()
            day = args.date or utc_today()
            delay = args.interval * 3600
            try:
                download_reports(day, args.out_dir, args.timeout)
                if args.once:
                    return 0
            except (OSError, ValueError, http.client.HTTPException) as exc:
                print(f"{day}: download failed: {exc}", file=sys.stderr, flush=True)
                if args.once:
                    return 1
                delay = min(args.interval * 3600, 3600)
            time.sleep(max(0, delay - (time.monotonic() - started)))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
