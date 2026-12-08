#!/usr/bin/env python3
"""Keep the latest seven days of Mersenne.ca P-1 reports in their original text format."""

from __future__ import annotations

import argparse
import http.client
import math
import sys
import time
import urllib.request
from collections.abc import Iterable
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from pm1_report import DEFAULT_REPORT_DIR, KINDS, monthly_dates, parse_report, report_end, utc_today

BASE_URL = "https://www.mersenne.ca/factored_counts_report_pm1/"
USER_AGENT = "ECM-ELF-ecm_report/1.0 (P-1 report downloader)"
FILE_INTERVAL_SECONDS = 5
KEEP_DAYS = 7
DOWNLOAD_ERRORS = (OSError, ValueError, http.client.HTTPException)


def report_filename(day: date, kind: str) -> str:
    return f"report_factored_pm1{kind}_{day.isoformat()}.txt"


class Downloader:
    def __init__(self, out_dir: Path, timeout: float):
        self.out_dir = out_dir
        self.timeout = timeout
        self.next_request = 0.0

    def fetch(self, day: date, filename: str) -> bytes:
        delay = self.next_request - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        url = f"{BASE_URL}{day.year}/{filename}"
        print(f"GET {url}", flush=True)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read()
        finally:
            self.next_request = time.monotonic() + FILE_INTERVAL_SECONDS
        parse_report(filename, raw)
        return raw

    def download(self, day: date, kinds: Iterable[str] = tuple(KINDS)) -> None:
        filenames = [report_filename(day, kind) for kind in kinds]
        reports = {filename: self.fetch(day, filename) for filename in filenames}
        for filename, raw in reports.items():
            destination = self.out_dir / filename
            temporary = None
            try:
                with NamedTemporaryFile(dir=self.out_dir, suffix=".part", delete=False) as handle:
                    temporary = Path(handle.name)
                    handle.write(raw)
                temporary.replace(destination)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            print(f"Saved {destination} ({len(raw):,} bytes)", flush=True)


def fill_recent_reports(downloader: Downloader, today: date) -> int:
    present = downloaded = failed = 0
    for offset in range(KEEP_DAYS):
        day = today - timedelta(days=offset)
        for kind in KINDS:
            filename = report_filename(day, kind)
            path = downloader.out_dir / filename
            try:
                if path.is_file() and path.stat().st_size > 0:
                    present += 1
                    continue
                downloader.download(day, (kind,))
                downloaded += 1
            except DOWNLOAD_ERRORS as exc:
                print(f"{filename}: download failed: {exc}", file=sys.stderr, flush=True)
                failed += 1
    first = today - timedelta(days=KEEP_DAYS - 1)
    print(f"{first} to {today} UTC: {present} present, {downloaded} downloaded, {failed} missing.", flush=True)
    return int(failed > 0)


def next_daily_check(now: datetime) -> datetime:
    scheduled = now.replace(hour=1, minute=0, second=0, microsecond=0)
    return scheduled + timedelta(days=1) if scheduled <= now else scheduled


def wait_until(target: datetime) -> None:
    remaining = (target - datetime.now(timezone.utc)).total_seconds()
    while remaining > 0:
        time.sleep(min(remaining, 60))
        remaining = (target - datetime.now(timezone.utc)).total_seconds()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="run once and exit (download today's pair unless --keep is set)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--keep", action="store_true", help="fill missing reports for seven UTC dates (the continuous-mode default)")
    mode.add_argument("--date", type=date.fromisoformat, help="archive date (YYYY-MM-DD, with --once)")
    mode.add_argument("--monthly", action="store_true", help="download the first day of every month in the range")
    parser.add_argument("--from", dest="start", type=date.fromisoformat, help="range start (default: January 1 of the ending year)")
    parser.add_argument("--to", dest="end", type=report_end, help="range end (YYYY-MM-DD or last, default: today UTC)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--interval", type=float, help="hours between checks instead of the daily 01:00 UTC check")
    parser.add_argument("--timeout", type=float, default=120, help="HTTP timeout in seconds (default: 120)")
    args = parser.parse_args()
    if args.date and not args.once:
        parser.error("--date requires --once")
    if not args.monthly and (args.start or args.end):
        parser.error("--from and --to require --monthly")
    if any(not math.isfinite(value) or value <= 0 for value in (args.interval, args.timeout) if value is not None):
        parser.error("--interval and --timeout must be finite and positive")

    try:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        downloader = Downloader(args.out_dir, args.timeout)
        if args.monthly:
            end = args.end if isinstance(args.end, date) else utc_today()
            days = monthly_dates(args.start or end.replace(month=1, day=1), end)
            if not days:
                parser.error("the date range contains no first-of-month dates")
            failed = 0
            for day in days:
                try:
                    downloader.download(day)
                except DOWNLOAD_ERRORS as exc:
                    print(f"{day}: download failed: {exc}", file=sys.stderr, flush=True)
                    failed += 1
            print(f"Downloaded {len(days) - failed}/{len(days)} monthly report pairs.")
            return int(failed > 0)

        if args.once and not args.keep:
            day = args.date or utc_today()
            try:
                downloader.download(day)
            except DOWNLOAD_ERRORS as exc:
                print(f"{day}: download failed: {exc}", file=sys.stderr, flush=True)
                return 1
            return 0

        while True:
            started = datetime.now(timezone.utc)
            status = fill_recent_reports(downloader, started.date())
            if args.once:
                return status
            if args.interval is None:
                target = next_daily_check(datetime.now(timezone.utc))
            else:
                target = started + timedelta(hours=args.interval)
            print(f"Next check: {target:%Y-%m-%d %H:%M:%S} UTC", flush=True)
            wait_until(target)
    except (OSError, OverflowError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
