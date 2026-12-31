"""Offline cases for the native reference runner. Never launch Prime95 or mprime."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.prime95 import run as runner
from tools.prime95.evidence import measurement, parse_task, pm1_save_name


LINE = "ECM=1,2,127,-1,1000,1000,1,26"
HEADER = "ECM on M127: Edwards curve #1 with s=26, B1=1000, B2="
STAGE1 = (HEADER + "1000\nStage 1 complete. 1 transforms. Total time: 1.125 sec.\n"
          "Stage 1 GCD complete. Time: 0.123 sec.\n")
RECORD = dict(status="NF", exponent=127, worktype="ECM", b1=1000, b2=0,
              curves=1, Edwards={}, program={"name": "Prime95"})
PM1_LINE = "Pminus1=1,2,127,-1,1000,5000"
PM1_HEADER = "P-1 on M127 with B1=1000"
PM1_S1 = ("M127 stage 1 complete. 100 transforms. Total time: 0.15 sec.\n"
          "Stage 1 GCD complete. Time: 0.02 sec.\n")
PM1_S2 = ("Inversion of stage 1 result complete. Time: 0.04 sec.\n"
          "Stage 2 init complete. Time: 0.125 sec.\n"
          "M127 stage 2 complete. Total time: 0.5 sec.\n"
          "Stage 2 GCD complete. Time: 0.0 sec.\n")


def pm1_done(p=127, b1=1000, done=1000):
    data = bytearray(84)
    struct.pack_into("<IIdIIi", data, 0, 0x317A394B, 8, 1.0, 2, p, -1)
    struct.pack_into("<IIQQIII", data, 48, 5 + b1 + done + 1 + 2 + 9, 5, b1, done, 1, 1, 9)
    return bytes(data)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "isolated case"

    def invoke(self, *args):
        return runner.run(runner.arguments(list(map(str, args))))

    def logs(self, text, **fields):
        (self.root / "screen.log").write_text(text, encoding="ascii")
        (self.root / "results.json.txt").write_text(json.dumps(RECORD | fields) + "\n", encoding="ascii")

    def test_prepare_is_offline_does_not_reuse_directory_or_change_input(self):
        source = self.root / "worktodo.txt"
        original = ("[Worker #1]\n" + LINE + "\n").encode()
        source.write_bytes(original)
        args = ("stage1", "--prepare-only", "--worktodo", source, "--output", self.out)
        with patch.object(runner.subprocess, "Popen") as launch:
            with self.assertRaises(ValueError):
                self.invoke(*args)
            self.assertFalse(self.out.exists())
            row = self.invoke(*args, "--line", 2)
            self.assertEqual(row["state"], "prepared")
            self.assertIn("UsePrimenet=0\n", (self.out / "prime.txt").read_text())
            self.assertEqual((self.out / "requested.worktodo.txt").read_text(), LINE + "\n")
            with self.assertRaises(FileExistsError):
                self.invoke(*args, "--line", 2)
            launch.assert_not_called()
        self.assertEqual(source.read_bytes(), original)

    def test_reject_invalid_inputs_before_creating_output(self):
        for flags in [("--timeout", "nan"), ("--cpus", "1,1"), ("--cpus", "-1"),
                      ("--method", "eds"), ("--line", 1), ("--variant", "formula")]:
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                self.invoke("stage1", "--task", LINE, "--prepare-only", "--output", self.out, *flags)
        for task in (LINE + "\n" + LINE, LINE + ",extra", LINE.replace("1000,1,", "0,1,")):
            with self.subTest(task=task), self.assertRaises(ValueError):
                parse_task(task, "stage1")
        self.assertFalse(self.out.exists())

    def test_stage1_completion_and_early_exit(self):
        for status in ("F", "NF"):
            self.logs(STAGE1, status=status)
            self.assertEqual(self.invoke("stage1", "--inspect", self.root)["seconds"], 1.125)
        self.logs(HEADER + "1000\nM127 has a factor: 3\n", status="F")
        row = measurement(self.root, "stage1")
        self.assertTrue(row["early"])
        self.assertNotIn("seconds", row)
        self.assertFalse((self.root / "run.json").exists())
        with self.assertRaises(ValueError):
            self.invoke("stage1", "--inspect", self.root, "--exe", sys.executable)

    def test_stage2_timing_and_identity(self):
        task = parse_task('ECM2=1,2,127,-1,1000,5000,1,26,"3,5"', "stage2")
        log = (HEADER + "5000\nActual B2 will be 5050.\n"
               "Stage 2 init complete. Time: 2.0 sec.\nStage 2 complete. Total time: 5.0 sec.\n"
               "Stage 2 GCD complete. Time: 0.5 sec.\n")
        for marker, seconds in [("degree-12 polynomials.", 7.5), ("EDS stage 2.", 5.5)]:
            self.logs(log + marker, b2=5050, **{"known-factors": ["3", "5"]})
            self.assertEqual(measurement(self.root, "stage2", task)["seconds"], seconds)
        for change in ({"exponent": 131}, {"b2": 5000}, {"known-factors": ["5"]}):
            self.logs(log, **({"b2": 5050, "known-factors": ["3", "5"]} | change))
            with self.subTest(change=change), self.assertRaises(ValueError):
                measurement(self.root, "stage2", task)

    def test_point_and_plan(self):
        self.logs(HEADER + "1000\n")
        (self.root / "results.txt").write_text("N=0x7f; QX=0x20; SIGMA=26\n")
        save = self.root / "sample.save"
        save.write_text("N=0x7f; X=0x20; SIGMA=26; B1=1000;")
        self.assertTrue(self.invoke("point", "--inspect", self.root, "--save", save)["stage1_point_matches"])
        save.write_text("N=0x7f; X=0x21; SIGMA=26; B1=1000;")
        with self.assertRaises(ValueError):
            measurement(self.root, "point", save=save)
        header = "Starting worker.\n" + HEADER + "TBD\n"
        resumed = header + "Execution halted.\n" + header + "Actual B2 will be 5000.\nUsing 128MB of memory.\n"
        self.logs(resumed)
        self.assertIsNone(measurement(self.root, "plan"))
        self.logs(resumed + "D: 42, pair%=51.2\n")
        plan = measurement(self.root, "plan")
        self.assertEqual((plan["prime_actual"], plan["method"]), ("5000", "pairing"))

    def test_incomplete_or_ambiguous_evidence(self):
        self.logs(STAGE1)
        (self.root / "results.json.txt").write_text('{"status":')
        self.assertIsNone(measurement(self.root, "stage1"))
        with self.assertRaises(ValueError):
            self.invoke("stage1", "--inspect", self.root)
        self.logs(STAGE1 + STAGE1)
        with self.assertRaises(ValueError):
            measurement(self.root, "stage1")

    def test_pm1_stage1_preserves_source_and_only_runs_stage1(self):
        task = 'Pminus1=N/A,1,2,127,-1,1000,5000,64.5,2000,"3,5"'
        original = self.root / "worktodo.txt"
        original.write_text(task + "\n")
        row = self.invoke("stage1", "--worktodo", original, "--prepare-only", "--output", self.out)
        self.assertEqual(row["b2"], 1000)
        self.assertEqual((self.out / "input.worktodo.txt").read_text(), original.read_text())
        self.assertEqual((self.out / "worktodo.txt").read_text(),
                         'Pminus1=N/A,1,2,127,-1,1000,1000,64.5,"3,5"\n')
        config = (self.out / "prime.txt").read_text()
        self.assertIn("KeepPminus1SaveFiles=1", config)
        self.assertNotIn("MontgStage1", config)
        self.logs(PM1_HEADER + "\n" + PM1_S1, worktype="P-1")
        self.assertEqual(self.invoke("stage1", "--inspect", self.root)["seconds"], .15)
        self.logs(PM1_HEADER + "\n" + PM1_S1 + PM1_S2, worktype="P-1")
        with self.assertRaisesRegex(ValueError, "entered Stage2"):
            self.invoke("stage1", "--inspect", self.root)

    def test_pm1_resume_validates_and_copies_one_snapshot(self):
        src = self.root / "m0000127"
        args = ("stage2", "--task", PM1_LINE, "--prepare-only", "--p1-method", "pairing")
        for data in (b"", pm1_done(p=131), pm1_done(b1=999), pm1_done(done=5000),
                     pm1_done()[:-1], pm1_done()[:-1] + b"\x01"):
            src.write_bytes(data)
            with self.subTest(size=len(data)), self.assertRaises(ValueError):
                self.invoke(*args, "--resume-save", src, "--output", self.out)
            self.assertFalse(self.out.exists())
        src.write_bytes(pm1_done())
        for index, source in enumerate((src, self.root)):
            out = self.out / str(index)
            metadata = self.invoke(*args, "--resume-save", source, "--output", out)
            self.assertEqual(metadata["resume_save_name"], src.name)
            self.assertEqual(metadata["resume_c_done"], 1000)
            self.assertIn("ForceP1Stage2Type=0", (out / "prime.txt").read_text())
            copy = out / src.name
            self.assertEqual(copy.read_bytes(), pm1_done())
            copy.write_bytes(b"updated")
            self.assertEqual(src.read_bytes(), pm1_done())
        self.assertEqual(pm1_save_name(20_000_003), "mK000003")

    def test_pm1_stage2_resume_and_fresh_run_are_distinct(self):
        header = PM1_HEADER + ", B2=5000\n"
        task = parse_task(PM1_LINE, "stage2")
        for method, marker in (("pairing", "pair%=90"), ("polymult", "polynomial multiplication")):
            self.logs(header + marker + "\n" + PM1_S2, worktype="P-1", b2=5020, status="F")
            row = measurement(self.root, "stage2", task, resume=True)
            self.assertEqual((row["method"], row["actual"], row["seconds"]), (method, 5020, .625))
            self.assertFalse(row["stage1_ran"])
            self.assertEqual(row["inversion"], .04)
        self.logs(header + PM1_S1 + PM1_S2, worktype="P-1", b2=5000)
        self.assertTrue(measurement(self.root, "stage2", task)["stage1_ran"])
        with self.assertRaisesRegex(ValueError, "restarted Stage1"):
            measurement(self.root, "stage2", task, resume=True)
        self.logs(header + PM1_S2, worktype="P-1", b2=4000)
        with self.assertRaisesRegex(ValueError, "before the requested"):
            measurement(self.root, "stage2", task)

    def test_pm1_invalid_mode_and_arguments(self):
        for mode, line, extra in (("stage1", PM1_LINE, ("--resume-save", self.root)),
                                  ("stage2", PM1_LINE, ("--method", "eds")),
                                  ("stage2", PM1_LINE + ",12..2", ()),
                                  ("stage2", PM1_LINE + ",80111", ()),
                                  ("point", PM1_LINE, ()), ("plan", PM1_LINE, ()),
                                  ("stage1", LINE, ("--p1-method", "pairing"))):
            with self.subTest(mode=mode, line=line), self.assertRaises(ValueError):
                self.invoke(mode, "--task", line, "--output", self.out, "--prepare-only", *extra)
        with self.assertRaises(ValueError):
            self.invoke("stage2", "--inspect", self.root, "--resume-save", self.root)
        self.assertFalse(self.out.exists())

    def test_child_process_is_reaped_on_completion_failure_and_timeout(self):
        # Substitute only the command. Exercise real cwd, pipes, polling, termination and wait.
        popen = subprocess.Popen
        children = []
        for kind in ("done", "exit", "timeout"):
            with self.subTest(kind=kind):
                folder = self.root / kind
                script = "import time; time.sleep(30)"
                if kind == "done":
                    script = (f"from pathlib import Path; Path('screen.log').write_text({STAGE1!r}); "
                              f"Path('results.json.txt').write_text({json.dumps(RECORD) + chr(10)!r}); " + script)
                if kind == "exit":
                    script = "raise SystemExit(9)"

                def fake(command, **kwargs):
                    self.assertEqual(command[-1], f"-W{folder.resolve()}")
                    child = popen([sys.executable, "-B", "-c", script], **kwargs)
                    children.append(child)
                    return child

                with patch.object(runner.subprocess, "Popen", fake), patch.object(runner, "windows_affinity"):
                    args = ("stage1", "--task", LINE, "--output", folder, "--exe", sys.executable,
                            "--timeout", "0.2" if kind == "timeout" else "6")
                    if kind == "done":
                        self.assertEqual(self.invoke(*args)["seconds"], 1.125)
                    else:
                        with self.assertRaises(TimeoutError if kind == "timeout" else RuntimeError):
                            self.invoke(*args)
                self.assertIsNotNone(children[-1].poll())
                self.assertEqual((folder / "measurement.json").exists(), kind == "done")
                state = json.loads((folder / "run.json").read_text())["state"]
                self.assertEqual(state, "complete" if kind == "done" else "failed")


if __name__ == "__main__":
    unittest.main()
