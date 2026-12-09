"""Check PrimeNet table imports against existing text snapshots."""

import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT_TOOLS = ROOT / "tools" / "ecm_report"
sys.path.insert(0, str(REPORT_TOOLS))
from import_ecm import parse_html, validate_parsed  # noqa: E402


def report_time(day: str) -> str:
    return f'<div style="float: right; font-size: 9pt">Current time: {day} 12:34 UTC</div>'


def table_report(day: str) -> str:
    header = "<tr><th>Digits in factor</th><th>70</th><th>75</th></tr>"
    return report_time(day) + f"""
        <div id="ecmnof">
          <input name="ecmnof_lo" value="1"><input name="ecmnof_hi" value="5000">
          <table>{header}
            <tr><td><a href="/M1277"><span>1</span><span>277</span></a></td>
              <td>Done</td><td>146,434</td>
            <tr><td>1619</td><td>Done</td><td>&nbsp;</td>
          </table>
        </div>
        <div id="ecm">
          <input name="ecm_lo" value="1"><input name="ecm_hi" value="5000">
          <table>{header}<tr><td>1213</td><td>12,345</td><td></td></tr></table>
        </div>
        <div id="fermat"><table>{header}<tr><td>65536</td><td>999</td></tr></table></div>
    """


def text_report(day: str) -> str:
    return report_time(day) + """
      <pre id="mersenne_numbers_with_no_known_factors">Digits in factor 70 75
1213	Done	888
</pre>
      <pre id="mersenne_numbers_with_known_factors">Digits in factor 70 75
1277	Done	999
20011	123
</pre>
    """


class ECMReportImportTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / "data" / "experiments"
        scratch.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = self.root / "reports.db"

    def import_path(self, path: Path) -> str:
        result = subprocess.run(
            [sys.executable, "-X", "utf8", str(REPORT_TOOLS / "import_ecm.py"), str(path), "--db", str(self.db)],
            capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_table_cells_trailing_blanks_and_implied_row_end(self):
        page = self.root / "table.html"
        page.write_text(table_report("2026-01-01"), encoding="utf-8")
        parsed = parse_html(page)
        validate_parsed(parsed)
        self.assertEqual(parsed.table_sections, {"no", "known"})
        self.assertEqual(parsed.sections, {
            "no": [(1277, 75, 146434), (1619, 70, None)],
            "known": [(1213, 70, 12345)],
        })

    def test_backfill_skips_full_dates_even_when_no_progress_row_exists(self):
        for day in ("2026-08-01", "2026-08-02", "2026-08-03"):
            path = self.root / f"{day}.html"
            path.write_text(text_report(day), encoding="utf-8")
            self.import_path(path)
        archive = self.root / "archive"
        archive.mkdir()
        for day in ("2026-01-01", "2026-01-02", "2026-08-01", "2026-08-02"):
            (archive / f"{day}.html").write_text(table_report(day), encoding="utf-8")

        self.assertIn("Reports imported=2, skipped=2", self.import_path(archive))
        self.assertIn("Reports imported=0, skipped=4", self.import_path(archive))
        with closing(sqlite3.connect(self.db)) as conn:
            self.assertEqual(conn.execute(
                "SELECT report_date FROM ecm_report_imports WHERE report_format='table' ORDER BY report_date"
            ).fetchall(), [("20260101",), ("20260102",)])
            self.assertEqual(conn.execute(
                "SELECT COUNT(*) FROM progress_history WHERE report_date IN ('20260102', '20260802')"
            ).fetchone(), (0,))
            self.assertEqual(conn.execute(
                "SELECT factored, last_report_date, t_level, curves FROM exponents WHERE exponent=1213"
            ).fetchone(), (0, "20260803", 75, 888))
            self.assertEqual(conn.execute(
                "SELECT curves FROM progress_history WHERE exponent=20011 AND report_date='20260801'"
            ).fetchone(), (123,))


if __name__ == "__main__":
    unittest.main()
