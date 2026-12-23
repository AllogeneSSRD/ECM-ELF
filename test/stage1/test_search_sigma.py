"""Known-factor search regressions. GP integration tests run when GP is installed."""
from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/ecm_dataset"))
import search_sigma as search
from sigma_inputs import parse


class SearchTests(unittest.TestCase):
    def test_mixed_factor_batch_sizes(self):
        cases = [dict(prime=p, first=6, last=10005) for p in (39752927, 2**521-1)]
        args = SimpleNamespace(random=None, batch_size=None, sieve=None)
        self.assertEqual(search.plan_batches(cases, args), 20000)
        self.assertEqual([c["batch_size"] for c in cases], [256, 1])

    def test_sampling(self):
        self.assertEqual(list(search.stream(6, 8, None, 0)), [6, 7, 8])
        self.assertEqual(sorted(search.stream(9, 101, 93, 7)), list(range(9, 102)))
        args = (1, 2**64-1, 500, 32)
        values = list(search.stream(*args))
        self.assertEqual(list(search.stream(*args)), values)
        self.assertEqual(len(set(values)), len(values))
        self.assertGreater(max(values), 2**63)

    def test_point_bound_and_pruning(self):
        def pairs(p, mult, rows):
            part = search.reduce_rows(p, mult, rows)
            return [(r["sigma"], r["b1"], r["b2"]) for r in part["frontier"]]
        self.assertEqual(pairs(47, 48, [[5, 48, 48, [[2, 4], [3, 1]]]]), [(5, 2, 0)])
        self.assertEqual(pairs(113, 1, [[5, 121, 121, [[11, 2]]]]), [(5, 121, 0)])
        rows = [[s, 105, 105, [[3, 1], [5, 1], [7, 1]]] for s in (9, 7)]
        self.assertEqual(pairs(101, 1, rows), [(7, 5, 7), (7, 7, 0)])
        rows.append([13, 105, 15, [[3, 1], [5, 1], [7, 1]]])
        self.assertEqual(pairs(101, 1, rows), [(13, 3, 5), (13, 5, 0)])
        self.assertFalse(search.dominates(dict(b1=2, b2=59), dict(b1=19, b2=31)))
        self.assertTrue(search.dominates(dict(b1=11, b2=19), dict(b1=19, b2=31)))

    def test_results(self):
        for fields in (dict(exponent=11), dict(N_hex="7ff"), dict(k=1, b=2, n=11, c=-1),
                       {"N": "23" + "0"*5000, "known-factors": ["7"]}):
            row = dict(fields, status="F", factors=["23"], sigma=6)
            self.assertEqual(list(parse(row))[0][:3], (23, "param0", 6))
        row = {"N": 2047, "factors": [23], "GMP-ECM-param3": {"sigma": "3"}}
        self.assertEqual(list(parse(row)), [(23, "param3", 3, 0)])
        self.assertEqual(list(parse(dict(row, status="NF"))), [])
        self.assertEqual(list(parse(dict(row, worktype="P-1"))), [])
        with self.assertRaises(ValueError):
            list(parse(dict(row, param=2)))
        with self.assertRaises(ValueError):
            list(parse(dict(row, sigma=9)))

    def test_result_cofactor(self):
        row = {"exponent": 12, "known-factors": [3], "factors": ["5"], "param": 1, "sigma": 4}
        self.assertEqual(list(parse(row)), [(5, "param1", 4, 12)])
        for bad in ({"known-factors": [5]}, {"factors": [1365]}, {"factors": [11]}):
            with self.assertRaises(ValueError):
                list(parse({**row, **bad}))

    def test_result_directory_and_invalid_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"result"
            row = {"status": "F", "exponent": 11, "factors": [23], "param": 2, "sigma": 7}
            path.write_text(json.dumps(row)+"\n", encoding="utf-8")
            args = SimpleNamespace(factor=[], results=[path.parent, path])
            self.assertEqual(search.inputs(args), {(23, "param2", 7, 11)})
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(row, factors=[29])))
            with self.assertRaisesRegex(ValueError, "result:2:"):
                search.inputs(args)


@unittest.skipUnless(shutil.which("gp.exe") or shutil.which("gp"), "needs PARI/GP")
class SearchIntegration(unittest.TestCase):
    def test_sieve_against_individual_point_orders(self):
        args = SimpleNamespace(gp=search.gp_path(), stack="64M", timeout=30)
        with closing(search.GP(args)) as gp:
            for model, (f, lo, _) in search.MODELS.items():
                sigmas = list(range(lo, lo+100))
                p = 1009
                full = gp.call(f"apply(s->ss_order({p},{f},s),{sigmas})")
                for m in ([48] if model == "am" else [1, 12]):
                    for b1, b2 in [(2, 3), (8, 0), (7, 5), (9, 31), (13, 101)]:
                        with self.subTest(model=model, m=m, b1=b1, b2=b2):
                            expected = search.reduce_rows(p, m, full, (b1, b2))
                            actual = gp.scan(p, model, sigmas, m, sieve=(b1, b2))
                            self.assertEqual(actual["frontier"], expected["frontier"])
                            self.assertEqual(actual["degenerate"], expected["degenerate"])
                            # Also check every qualifying sigma, including dominated ones.
                            eligible = [r[0] for r in full
                                        if search.reduce_rows(p, m, [r], (b1, b2))["frontier"]]
                            if eligible:
                                self.assertEqual(gp.scan(p, model, eligible, m, sieve=(b1, b2))["screened"], 0)

    def test_cpp_reference(self):
        # Independent group_order_probe --stream ANALYZE, p=39752927, sigma=26.
        expected = {"am": (39748416, 6624736), "param0": (39758712, 4969839),
                    "param1": (39754184, 19877092), "param2": (39759648, 39759648),
                    "param3": (39752692, 5678956)}
        args = SimpleNamespace(gp=search.gp_path(), stack="64M", timeout=30)
        with closing(search.GP(args)) as gp:
            self.assertEqual(gp.factor(10403), [101, 103])
            self.assertEqual(gp.scan(5, "am", [1, 2], 48)["degenerate"], 2)
            for model, pair in expected.items():
                with self.subTest(model=model):
                    row = gp.scan(39752927, model, [26], 48 if model == "am" else 1, True)["frontier"][0]
                    self.assertEqual((row["group_order"], row["point_order"]), pair)

    def test_parallel_resume_and_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = dict(exponent=12277, status="F", factors=["39752927"], Edwards={"sigma": 20261053})
            for name in ("results.json.txt", "stage1_results.jsonl"):
                (root/name).write_text(json.dumps(row)+'\n{"status":"NF"}\n', encoding="utf-8-sig")
            def run(folder, *args, fail=False):
                cmd = [sys.executable, "-B", search.__file__, "--results", root, "--random", "32",
                       "--batch-size", "5", "--output", root/folder, *args]
                result = subprocess.run(cmd, capture_output=True, timeout=60)
                if fail:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(b"checkpoint inputs", result.stderr)
                    return
                self.assertEqual(result.returncode, 0, result.stderr)
                return json.loads((root/folder/"summary.json").read_text(encoding="utf-8"))
            single = run("single", "--workers", "1", "--seed", "123")
            multi = run("multi", "--workers", "3", "--seed", "123")
            self.assertEqual(single["cases"], multi["cases"])
            self.assertEqual((root/"single/frontier.csv").read_bytes(), (root/"multi/frontier.csv").read_bytes())
            case, = multi["cases"]
            self.assertEqual(case["baseline"]["count"], 1)
            self.assertEqual(case["search"]["count"], 32)
            with closing(sqlite3.connect(root/"multi/checkpoint.sqlite")) as db:
                db.execute("DELETE FROM batches WHERE id='0/search/0'")
                db.commit()
            resumed = run("multi", "--resume")
            self.assertEqual(resumed["new_search_curves"], 5)
            self.assertEqual(resumed["cases"], single["cases"])
            reranked = run("multi", "--resume", "--max-b2", "0")
            self.assertEqual(reranked["new_search_curves"], 0)
            self.assertEqual(reranked["cases"][0]["search"]["best"]["b2"], "0")
            limited, = run("multi", "--resume", "--max-b1", "2")["cases"]
            self.assertIsNone(limited["baseline"]["best"])
            self.assertEqual(limited["comparison_baseline"]["sigma"], "20261053")
            self.assertFalse(limited["comparison_baseline"]["eligible"])
            run("multi", "--resume", "--seed", "124", fail=True)
            caps = ["--max-b1", "100", "--max-b2", "3000"]
            fast = run("sieved", "--seed", "123", "--sieve", *caps)
            fast_case, = fast["cases"]
            self.assertGreater(fast_case["search"]["screened"], 0)
            self.assertEqual(fast_case["baseline"]["screened"], 0)
            self.assertEqual(fast_case["search"]["frontier"],
                             [r for r in case["search"]["frontier"] if int(r["b1"]) <= 100 and int(r["b2"]) <= 3000])
            cached = run("sieved", "--sieve", *caps, "--resume", "--workers", "1")
            self.assertEqual(cached["cases"], fast["cases"])
            run("sieved", "--sieve", "--resume", "--max-b1", "101", "--max-b2", "3000", fail=True)
            run("sieved", "--resume", fail=True)


if __name__ == "__main__":
    unittest.main()
