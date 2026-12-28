"""End-to-end PrimeNet simulator checks. No network, live accounts or worker processes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import tomllib
import unittest
import zlib
from urllib.parse import parse_qs

ROOT = Path(__file__).resolve().parents[2]
EXE = ROOT / "build_local/bin/ecm.exe"
AID = "a" * 32
OTHER = "b" * 32
BASE = """config_version = 4
[shared]
user = "Fixture"
computer = "Mock"
"""
FROM = "2000-01-01T00:00:00Z"
TO = "2099-12-31T23:59:59Z"


def task(aid=AID, n=127, b1=50000, curves=4):
    return f"ECM2={aid},1,2,{n},-1,{b1},5000000,{curves}"


def result(n=127, when=TO, **extras):
    row = {"exponent": n, "timestamp": when, "program": {"name": "Fixture", "version": "1"}}
    if extras.get("worktype") == "PRP-3":
        row.update(status="P")
    else:
        row.update(status="NF", worktype="ECM", b1=50000, b2=5000000, curves=4)
    row.update(extras)
    return row


class Simulation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="primenet-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.conf = self.base / "测试 workflow.toml"
        self.data = Path(str(self.conf) + ".primenet-sim")
        self.data.mkdir()
        self.queue = self.base / "worktodo.txt"
        self.results = self.base / "results.json.txt"
        self.configure("auto_fetch=false")

    def configure(self, options="", prefix=""):
        self.conf.write_text(BASE + prefix + "\n[primenet]\nenabled=true\n" + options + "\n", encoding="utf8")

    def mock(self, **data):
        (self.data / "mock.json").write_text(json.dumps(data), encoding="utf8")

    def execute(self, *args, stdin="", fail=False):
        proc = subprocess.run([EXE, "primenet", *args, "--config", self.conf],
                              cwd=self.base, input=stdin, capture_output=True, encoding="utf8", timeout=20)
        self.assertEqual(proc.returncode, int(fail), proc.stdout + proc.stderr)
        return json.loads(proc.stdout)

    def trace(self, kind):
        rows = (self.data / "requests.jsonl").read_text(encoding="utf8").splitlines()
        return [obj for obj in map(json.loads, rows) if obj["t"] == kind]

    def add(self, *rows):
        with self.results.open("a", encoding="utf8") as stream:
            for row in rows:
                stream.write((row if isinstance(row, str) else json.dumps(row)) + "\n")

    def test_communication_log_records_sanitized_outcomes(self):
        self.configure()
        self.mock(assignments=[task()])
        self.execute("sync")
        log = self.data / "primenet.log"
        before = log.read_bytes()
        self.execute("status")
        self.execute("history", "--from", FROM, "--to", TO)
        self.assertEqual(log.read_bytes(), before, "reading the client must not generate log traffic")
        text = before.decode("utf8")
        for line in text.splitlines():
            self.assertRegex(line, r"^\[\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ\] simulation "
                                   r"(OK|WARN|ERROR) [a-z_]+(?: (?:worker|exponent|code|requests|contacted)=\d+)*"
                                   r" \| [A-Za-z ]+$")
        self.assertIn("OK uc |", text)
        self.assertIn("OK po worker=1 |", text)
        self.assertIn("OK ga worker=1 exponent=127 |", text)
        self.assertIn("OK ap worker=1 exponent=127 |", text)
        self.assertIn("OK sync contacted=1 requests=", text)
        for secret in ("Fixture", "Mock", AID, self.trace("uc")[0]["g"]):
            self.assertNotIn(secret, text)

    def test_communication_log_rotation_and_unwritable_log(self):
        log = self.data / "primenet.log"
        backup = self.data / "primenet.log.1"
        for prefix in (b"a", b"b"):
            previous = prefix * 2_000_000
            log.write_bytes(previous)
            self.execute("sync")
            self.assertEqual(backup.read_bytes(), previous)
            self.assertLess(log.stat().st_size, 2_000_000)
            self.assertIn("OK sync", log.read_text())
        log.rename(self.data / "saved.log")
        log.mkdir()
        self.add(result())
        self.assertEqual(self.execute("sync")["outbox"], {"accepted": 1})
        self.assertEqual(self.execute("sync")["outbox"], {"accepted": 1})
        self.assertEqual(len(self.trace("ar")), 1)

    def test_profile_refresh_once_per_computer_and_custom_interval(self):
        self.configure("auto_fetch=false\ncomputer_update_hours=48", "worker_count=3\n")
        self.execute("sync")
        journal = self.data / "state.json"
        saved = json.loads(journal.read_text())
        original = saved["guid"]
        self.assertEqual(len(self.trace("po")), 3)
        for age, expected in ((25, 1), (49, 2)):
            saved = json.loads(journal.read_text())
            saved["activity"]["last_computer_update_utc"] = time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - age*3600))
            journal.write_text(json.dumps(saved))
            self.execute("sync")
            self.execute("sync")
            self.assertEqual(len(self.trace("uc")), expected)
            self.assertEqual(len(self.trace("po")), 3)
            self.assertEqual(json.loads(journal.read_text())["guid"], original)

    def test_communication_policy_validation(self):
        for value in ('communication_mode="invalid"', 'computer_update_hours=0',
                      'computer_update_hours=169'):
            self.configure(value)
            self.execute("sync", fail=True)
        self.assertFalse((self.data / "requests.jsonl").exists())

    def test_manual_mode_collects_offline_and_survives_restart(self):
        self.configure('communication_mode="manual"\nauto_fetch=false')
        self.mock(offline=True)
        def local():
            return self.execute("setup", "--user", "Fixture", "--computer", "Mock")
        self.add(result(89))
        self.assertEqual(local()["registered"], 0)
        self.add(result(127))
        self.assertEqual(local()["outbox"], {"ready": 1})
        self.assertFalse((self.data / "requests.jsonl").exists())
        self.mock()
        state = self.execute("sync")
        self.assertEqual(state["outbox"], {"accepted": 1})
        self.assertEqual(len(self.trace("ar")), 1)
        self.assertTrue(state["activity"]["last_result_utc"].endswith("Z"))
        self.add(result(131))
        self.assertEqual(local()["outbox"]["ready"], 1)
        self.assertEqual(len(self.trace("ar")), 1)

    def test_background_manual_mode_never_contacts_server(self):
        self.configure('communication_mode="manual"')
        proc = subprocess.Popen([EXE, "primenet", "run", "--config", self.conf, "--interval", "1"],
                                cwd=self.base)
        try:
            for _ in range(100):
                if (self.data / "status.json").exists():
                    break
                time.sleep(.05)
            self.assertEqual(self.execute("status")["communication_mode"], "manual")
            self.add(result(127))
            for _ in range(100):
                if self.execute("status")["outbox"].get("ready") == 1:
                    break
                time.sleep(.05)
            self.assertEqual(self.execute("status")["outbox"], {"ready": 1})
            self.assertFalse((self.data / "requests.jsonl").exists())
            self.assertFalse((self.data / "primenet.log").exists())
            self.configure("auto_fetch=false")
            for _ in range(100):
                if self.execute("status")["outbox"].get("accepted") == 1:
                    break
                time.sleep(.05)
            self.assertEqual(len(self.trace("ar")), 1)
        finally:
            proc.terminate()
            proc.wait(timeout=10)
        if os.name == "nt":
            self.assertFalse((self.data / "runner.owner.lock").exists())

    def test_setup_and_mapping(self):
        self.conf.unlink()
        self.execute("setup", "--user", "fixture", "--computer", "mock")
        cfg = tomllib.loads(self.conf.read_text(encoding="utf8"))
        self.assertTrue(cfg["primenet"]["last_sync_utc"].endswith("Z"))
        self.assertEqual(cfg["shared"], {"user": "fixture", "computer": "mock"})
        saved = self.conf.read_bytes()
        self.execute("setup", "--user", "different", "--computer", "mock", fail=True)
        self.assertEqual(saved, self.conf.read_bytes())
        lines = [task(b1=n) for n in (49999, 50000, 150000, 7199999999, 7200000001)]
        plans = self.execute("preview", stdin="\n".join(lines))
        self.assertEqual([p["b1"] for p in plans], [49999, 50000, 250000, 7200000000, 7200000001])
        self.assertFalse(self.queue.exists())

    def test_preview_mixed_worktodo_is_local_and_keeps_source_rows(self):
        self.configure('auto_fetch=false\n[worker.2]\necm_b1_map="off"', 'worker_count=2\n')
        rows = ['# batch', '[Worker #1]', task(b1=150000),
                'ECMSTAGE1=1,2,127,-1,"a.save",0,2,12',
                'ECMSTAGE2=1,2,131,-1,"b.save",1000000,3,7',
                'ECMSTAGE2PART=1,2,131,-1,"b.save",0,0,3',
                'ECMSTAGE2N="b.save",0,0,2',
                '[Worker #2]', task(OTHER, b1=150000),
                'Pminus1=N/A,FFT2=192K,1,2,127,-1,50000,0,72,"7,23"',
                'Pfactor=1,2,131,-1,70,1.5', 'Pminus1=bad', 'PRPDC=1,2,137,-1',
                'Pminus1=3,2,137,1,1000,2000']
        text = "\n".join(rows) + "\n"
        self.queue.write_text(text)
        original = self.queue.read_bytes()
        plans = self.execute("preview", stdin=text)
        self.assertEqual([r["row"] for r in plans], [3,4,5,6,7,9,10,11,12,13,14])
        self.assertEqual([r.get("kind") for r in plans], ["ECM2","ECMSTAGE1","ECMSTAGE2","ECMSTAGE2PART",
                          "ECMSTAGE2N","ECM2","Pminus1","Pfactor",None,"PRPDC","Pminus1"])
        self.assertEqual((plans[0]["b1"], plans[5]["b1"]), (250000, 150000))
        self.assertEqual((plans[1]["save"], plans[1]["skip"], plans[1]["curves"]), ("a.save",2,12))
        self.assertEqual(plans[6]["line"], rows[9])
        self.assertEqual(plans[7]["tests_saved"], "1.5")
        self.assertIn("error", plans[8])
        self.assertEqual(plans[-1]["target"], "3*2^137+1")
        self.assertEqual(self.execute("preview", "--worker", "2", "--source", "worktodo"), plans[5:])
        self.assertIn("error", self.execute("preview", stdin="[Worker #3]\n"+task())[0])
        self.assertFalse((self.data / "requests.jsonl").exists())
        self.assertEqual(self.queue.read_bytes(), original)

    def test_large_archive_preserves_order_and_rejects_duplicate_keys(self):
        self.execute("sync")
        path = self.data / "state.json"
        state = json.loads(path.read_text())
        keys = [f"{n:032X}" for n in range(160)]
        state["jobs"] = {key: {"phase": "accepted", "worker": 1} for key in keys}
        state["outbox"] = {str(n): {"kind": "NF", "state": "accepted", "aid": key,
                                   "identities": [str(n)]} for n, key in enumerate(keys)}
        path.write_text(json.dumps(state))
        status = self.execute("sync")
        self.assertEqual(status["jobs"], [])
        self.assertEqual(status["outbox"], {"accepted": len(keys)})
        self.assertEqual(list(json.loads(path.read_text())["jobs"]), keys)
        for duplicate in (keys[0], keys[100], keys[-1], keys[15].lower()):
            with self.subTest(duplicate=duplicate):
                broken = json.dumps(state).replace('"jobs": {', '"jobs": {"' + duplicate + '": {}, ')
                path.write_text(broken)
                self.assertIn("error", self.execute("sync", fail=True))
                self.assertEqual(path.read_text(), broken)

    def test_shared_and_private_queues_only_count_their_configured_sections(self):
        self.configure('auto_fetch=false\n[worker.2]\nworktodo_file="second.txt"', 'worker_count=3\n')
        self.queue.write_text(task() + "\n[Worker #2]\n" + task() + "\n[Worker #3]\n" + task() +
                              "\n[Worker #99]\n" + task() + "\n")
        (self.base / "second.txt").write_text(task() + "\n[Worker #2]\n" + (task() + "\n") * 2 +
                                               "[Worker #3]\n" + task() + "\n")
        rows = self.execute("sync")["workers"]
        self.assertEqual([row["worktodo_tasks"] for row in rows], [1, 2, 1])

    def test_ecm_duration_from_interleaved_worker_log(self):
        self.configure('auto_fetch=false\n[worker.2]\nwork_preference=161',
                       'worker_count=4\nlog_file="ecm.log"\n[stage1]\nhandoff_mode="ecm-elf"\nhandoff_workers="3"\n')
        self.queue.write_text('[Worker #1]\nECMSTAGE1=1,2,127,-1,"m.save",0,0,8\n'
                              '[Worker #2]\n' + task(curves=16) +
                              '\n[Worker #3]\nECMSTAGE2=1,2,127,-1,"s2.save",0,0,24\n')
        timestamp = time.strftime("[%Y-%m-%d %H:%M:%S]")
        (self.base / "ecm.log").write_text(
            f"[Worker #2] {timestamp} stage1_ntt_batch: offset=0 total=16 curves=8 capacity=8 resumed=0\n"
            f"[Worker #1] {timestamp} GPU: [=>   ] 10.0%  200, +20 columns (~0.25 s/curve)  elapsed 2.0s  remaining 18.0s\n"
            f"[Worker #2] {timestamp} stage1_ntt_progress: columns=750/1000 (75.0%) elapsed=2 iter_per_s=25 eta=10\n"
            f"[Worker #3] {timestamp} curve_done: 3/8 record=3 sigma=1 completed=3 wall=9 s active=8 queue_s_per_curve=1.25\n"
            "[Worker #1] GPU: [=>   ] 10.0% (~nan s/curve)\n"
            "[Worker #2] stage1_ntt_progress: columns=1/0 iter_per_s=1\n"
            "[Worker #3] curve_done: 4/8 record=4 sigma=2 completed=4 wall=999")
        rows = self.execute("sync")["workers"]
        self.assertEqual([r["seconds"] for r in rows], [2, 80, 30, 0])
        self.assertEqual([r["duration_state"] for r in rows], ["estimated"] * 3 + ["empty"])
        self.assertEqual((rows[2]["worktodo_tasks"], rows[2]["stage2_incoming"]), (1, 24))
        self.assertEqual(rows[2]["status"], "paused")

    def test_partial_duration_and_stale_samples(self):
        self.configure("auto_fetch=false", 'log_file="ecm.log"\n[stage1]\nhandoff_mode="ecm-elf"\nhandoff_workers="1"\n')
        self.queue.write_text(task() + '\nECMSTAGE2=1,2,127,-1,"other.save",0,0,4\n')
        log = self.base / "ecm.log"
        log.write_text("[Worker #1] stage1_ntt_progress: bits=50/100 iter_per_s=5 curves=4\n"
                       "[Worker #1] [2000-01-01 00:00:00] curve_done: 1/4 record=1 sigma=1 completed=1 wall=10 active=10\n")
        row = self.execute("sync")["workers"][0]
        self.assertEqual((row["seconds"], row["duration_state"], row["timing_wait"]), (20, "partial", "stage2_rate"))
        log.write_text("[Worker #1] curve_done: 1/4 record=1 sigma=1 completed=1 wall=1.125 active=1.125\n")
        row = self.execute("sync")["workers"][0]
        self.assertEqual((row["seconds"], row["duration_state"], row["timing_wait"]), (5, "partial", "stage1_rate"))
        os.utime(log, (1, 1))
        row = self.execute("sync")["workers"][0]
        self.assertEqual((row["seconds"], row["duration_state"]), (0, "unknown"))

    def test_ecm_load_preserves_refill_guard_and_mock_override(self):
        self.configure('work_cache_hours=1\nstage2_backlog_guard="normal"\nstage2_backlog_hours=1',
                       'log_file="ecm.log"\n[stage1]\nhandoff_mode="ecm-elf"\nhandoff_workers="1"\n')
        self.queue.write_text(task() + '\nECMSTAGE2=1,2,127,-1,"other.save",0,0,4\n')
        log = self.base / "ecm.log"
        progress = "[Worker #1] stage1: [==> ] 50.0%  2.0/4 (~0.50 s/curve)  elapsed 1.0s  remaining 1.0s\n"
        log.write_text(progress + "[Worker #1] stage1_ntt_progress: bits=1/5 iter_per_s=1 curves=99999\n")
        row = self.execute("sync")["workers"][0]
        self.assertEqual((row["seconds"], row["status"]), (2, "stage2_sampling"))
        log.write_text(progress + "[Worker #1] curve_done: 1/4 record=1 sigma=1 completed=1 wall=900 active=900\n")
        row = self.execute("sync")["workers"][0]
        self.assertEqual((row["seconds"], row["status"]), (3602, "stage2_backlog"))
        self.mock(timings={"1": {"stage1_seconds": 10, "stage2_seconds": 0}})
        row = self.execute("sync")["workers"][0]
        self.assertEqual((row["seconds"], row["status"]), (40, "stage2_sampling"))
        self.assertFalse(self.trace("ga"))

    def test_curve_duration_smooths_outliers_but_resets_between_tasks(self):
        self.configure("auto_fetch=false", 'log_file="ecm.log"\n')
        self.queue.write_text('ECMSTAGE2=1,2,127,-1,"sample.save",0,0,4\n')
        log = self.base / "ecm.log"
        rows = "".join(f"[Worker #1] curve_done: {i}/10 record={i} sigma=1 completed={i} wall={s} active={s}\n"
                       for i, s in enumerate([2, 5, 4, 7, 6, 150], 1))
        log.write_text(rows)
        self.assertEqual(self.execute("sync")["workers"][0]["seconds"], 24)
        log.write_text(rows + "[Worker #1] START: ECMSTAGE2=...\n"
                       "[Worker #1] curve_done: 1/4 record=1 sigma=1 completed=1 wall=25 active=25\n")
        self.assertEqual(self.execute("sync")["workers"][0]["seconds"], 100)

    def test_policy(self):
        self.configure("""ecm_bounds_multiplier=1.25
ecm_min_curves=10
ecm_max_curves=20
[worker.2]
ecm_b1_levels=[
  50000, # custom
  55000000,
  9000000000,
]
ecm_b1_min_ratio=0.8
ecm_b1_max_ratio=1.25
min_exponent=100
max_exponent=200
[worker.3]
ecm_b1_map="off"
""", "worker_count=3\n")
        plan = self.execute("preview", stdin=task(b1=50000000))[0]
        self.assertEqual((plan["scaled"], plan["b1"], plan["curves"], plan["b2"]), (62500000, 44000000, 10, 0))
        inputs = [task(n=n, b1=b1, curves=55) for n, b1 in
                  [(100, 40000000), (200, 200000000), (127, 8200000), (201, 50000), (99, 50000)]]
        items = self.execute("preview", "--worker", "2", stdin="\n".join(inputs))
        self.assertEqual([x["source"] for x in items[:3]], ["custom", "builtin", "builtin"])
        self.assertEqual([x["b1"] for x in items[:3]], [55000000, 260000000, 11000000])
        self.assertEqual(items[0]["curves"], 20)
        self.assertTrue(all("error" in x for x in items[-2:]))
        self.assertEqual(self.execute("preview", "--worker", "3", stdin=task(b1=50001))[0]["b1"], 62502)
        self.assertEqual(self.execute("preview", "--worker", "2", stdin=task(b1=6000000))[0]["source"], "keep")
        for invalid in ("ecm_b1_levels=[50000,50000]", "ecm_b1_levels=[1.1]", "ecm_b1_levels=[-4]",
                        "ecm_b1_min_ratio=0", "ecm_min_curves=10\necm_max_curves=9",
                        "min_exponent=100\nmax_exponent=100", 'upload_types=["PRP-P"]'):
            with self.subTest(invalid=invalid):
                self.configure(invalid)
                self.assertIn("error", self.execute("sync", fail=True))
        self.assertFalse((self.data / "requests.jsonl").exists())

    def test_native_checksum_and_identity(self):
        self.execute("sync")
        row = result(program={"name": "ECM-ELF", "version": "0.98.0"},
                     os={"os": "Windows", "architecture": "x86_64"}, user="x + y & z",
                     errors={"invariant": 0}, Edwards={}, **{"fft-length": 4096})
        slots = ["127", "ECM", "", "", "50000", "5000000", "E", "4096", "invariant:0",
                 "ECM-ELF", "0.98.0", "", "", "Windows", "x86_64", TO]
        checksum = zlib.crc32(";".join(slots).encode())
        row["checksum"] = {"version": 1, "checksum": f"{checksum:08X}"}
        self.add(row, {**row, "b1": 60000}, {**row, "aid": ""})
        status = self.execute("sync")
        self.assertEqual(status["invalid"], 2)
        sent = self.trace("ar")
        self.assertEqual(len(sent), 1)
        self.assertEqual(json.loads(parse_qs(sent[0]["query"])["m"][0]), row)

    def test_mismatching_factor_blocks_whole_batch(self):
        self.configure()
        self.mock(assignments=[task()])
        self.execute("sync")
        self.queue.write_text("")
        (self.base / "worktodo.finished.txt").write_text(
            f'ECMSTAGE2={AID},1,2,127,-1,"group.save",0,0,4\n')
        self.add(result(n=131, aid=AID, status="F", stage=2, curves=1, factors=["7"]), result(aid=AID))
        status = self.execute("sync")
        self.assertEqual(status["outbox"], {"review": 1, "ready": 1})
        self.execute("sync")
        self.assertFalse(self.trace("ar"))

    def test_conflicting_aid_does_not_replace_or_append(self):
        self.configure()
        existing = task(b1=250000) + "\n"
        self.queue.write_text(existing)
        self.mock(assignments=[task()], timings={"1": {"stage1_seconds": 1, "stage2_seconds": 2}})
        state = self.execute("sync")
        self.assertEqual(state["jobs"][0]["phase"], "blocked")
        self.assertEqual(self.queue.read_text(), existing)
        self.assertFalse(self.trace("ap"))

    def test_activation_json_and_manual_history(self):
        self.add(result(17, FROM), result(19))
        baseline = self.execute("sync")
        self.assertEqual(self.trace("ar"), [])
        when = baseline["last_sync_utc"]
        prp = result(31, when, worktype="PRP-3", status="C", res64="0000000000000011",
                     **{"residue-type": 5, "known-factors": ["233"], "res2048": "0" * 510 + "11"})
        f = result(29, when, status="F", aid=OTHER, stage=2, factors=["233"])
        self.add(result(23, when), result(23, when), f, prp, result(37, when, worktype="PRP-3"),
                 result(41, when, b2=50000), result(43, when, status="F", stage=1, factors=["7"]),
                 "legacy factor text", result(45, when, **{"stage1-engine": {}}))
        status = self.execute("sync")
        self.assertEqual((status["invalid"], status["excluded"]), (2, 1))
        sent = self.trace("ar")
        self.assertEqual(sorted(int(x["r"]) for x in sent), [3, 3, 6, 150, 151])
        for x in sent:
            body = json.loads(x["m"])
            self.assertEqual(parse_qs(x["query"])["m"][0], x["m"])
            self.assertEqual(x["k"], body.get("aid", "0"))
            if x["r"] == "3":
                self.assertEqual((x["k"], x["d"]), ("0", "0"))
                self.assertNotIn("aid", body)
                self.assertEqual(x["stage"], str(body["stage"]))
            if x["r"] == "150":
                self.assertEqual(body, prp)
                self.assertEqual(x["base"], "3")
        self.execute("sync")
        args = ("history", "--from", FROM, "--to", TO)
        selected = self.execute(*args)
        self.assertEqual(selected["count"], 2)
        self.assertEqual(len(self.trace("ar")), 5)
        self.add(result(61, FROM))
        self.execute(*args, "--confirm", selected["token"], fail=True)
        self.assertEqual(len(self.trace("ar")), 5)
        new = self.execute(*args)
        self.execute(*args, "--confirm", new["token"])
        log = (self.data / "primenet.log").read_text()
        self.assertEqual(log.count(" OK history "), 1)
        self.assertEqual(log.count(" OK ar "), 8)
        for secret in (OTHER, new["token"], selected["token"], "0000000000000011"):
            self.assertNotIn(secret, log)
        self.assertEqual(len(self.trace("ar")), 8)
        self.assertEqual(self.execute(*args)["count"], 0)
        self.execute("sync")
        self.assertEqual(len(self.trace("ar")), 8)
        self.configure('auto_fetch=false\nupload_types=["S1-NF"]')
        self.execute("sync")
        self.assertEqual([r["d"] for r in self.trace("ar")[8:]], ["0"])

    def test_incomplete_line_offline_and_unknown(self):
        self.execute("sync")
        self.results.write_text(json.dumps(result()), encoding="utf8")
        self.execute("sync")
        self.assertFalse(self.trace("ar"))
        self.add("")
        self.mock(offline=True)
        before = self.execute("status")["last_sync_utc"]
        self.execute("sync", fail=True)
        self.assertEqual(self.execute("status")["last_sync_utc"], before)
        self.assertEqual(self.execute("status")["outbox"], {"ready": 1})
        self.results.rename(self.base / "rotated")
        self.mock(drop_after="ar")
        self.execute("sync", fail=True)
        self.mock()
        self.assertEqual(self.execute("sync")["outbox"], {"unknown": 1})
        self.assertEqual(len(self.trace("ar")), 1)

        self.assertEqual(self.execute("recover")["outbox"], {"accepted": 1})
        self.assertEqual(len(self.trace("ar")), 1)
        text = (self.data / "primenet.log").read_text()
        self.assertIn("ERROR sync contacted=0 requests=0", text)
        self.assertIn("ERROR ar exponent=127 | Response not confirmed", text)
        self.assertNotIn("OK ar ", text)
        self.assertIn("OK recover ", text)

    def test_offline_baseline_and_explicit_paths(self):
        self.configure("auto_fetch=false", """worker_count=2
[stage1]
stage1_submission_file="combined.txt"
[stage2]
stage2_submission_file="combined.txt"
[worker.2]
user="Other"
computer="Ignored"
""")
        self.results = self.base / "combined.txt"
        self.add(result(13))
        self.mock(offline=True)
        self.execute("sync", fail=True)
        self.assertNotIn("last_sync_utc", self.conf.read_text(encoding="utf8"))
        self.add(result(19))
        self.mock()
        self.assertEqual(self.execute("sync")["outbox"], {"accepted": 1})
        self.assertEqual(self.trace("ar")[0]["n"], "19")
        self.assertEqual(self.trace("uc")[0]["u"], "Fixture")
        self.assertEqual(self.trace("uc")[0]["cn"], "Mock")

    def test_mixed_b2_uses_published_bounds(self):
        self.configure()
        self.mock(assignments=[task(curves=2)])
        self.execute("sync")
        self.queue.write_text("")
        (self.base / "worktodo.finished.txt").write_text(
            f'ECMSTAGE2={AID},1,2,127,-1,"range.save",0,0,2\n')
        report = json.dumps(json.dumps({"status": "NF", "aid": AID}))
        (self.base / "range.save.stage2.ckpt").write_text(
            'ECMSTAGE2SHARED1 0 1 0\n"target" 2\n'
            f'1 123 50000 2000000 {report}\n2 456 50000 5000000 {report}\n')
        self.add(result(aid=AID, curves=2))
        state = self.execute("sync")
        self.assertEqual(state["outbox"], {"accepted": 1})
        self.assertFalse(state["issues"])
        self.execute("sync")
        self.assertEqual([(r["k"], r["B2"], r["d"]) for r in self.trace("ar")], [(AID, "5000000", "1")])

    def first_hit(self, after):
        self.configure("", f"""worker_count=2
[stage1]
handoff_workers="2"
[worker.1]
stage2_after_factored={after}
[worker.2]
queue_skip="stage1"
""")
        self.mock(assignments=[task()])
        self.assertEqual(self.execute("preview", stdin=task())[0]["stage2_after_factored"], after)
        self.execute("sync")
        initial = self.queue.read_text()
        self.assertIn(AID, initial)
        early = result(aid=AID, status="F", stage=1, curves=1, factors=["233"], Edwards={"sigma": 42})
        del early["b2"]
        self.add(early)
        status = self.execute("sync")
        self.assertEqual(status["jobs"][0]["phase"], "queued")
        self.assertEqual(self.queue.read_text(), initial)
        sent, = self.trace("ar")
        self.assertEqual((sent["r"], sent["k"], sent["d"], sent["stage"], sent["f"]), ("3", "0", "0", "1", "233"))
        self.assertNotIn("B2", sent)
        self.assertEqual(json.loads(sent["m"]), {k: v for k, v in early.items() if k != "aid"})
        # A retry, a second worker and a later batch can publish the same discovery.
        self.add(dict(early, timestamp="2099-12-31T23:59:58Z", Edwards={"sigma": 43}),
                 result(status="F", stage=2, curves=1, factors=["233"]))
        self.execute("sync")
        self.assertEqual(len(self.trace("ar")), 1)
        self.queue.write_text("")
        done = self.base / "worktodo.finished.txt"
        done.write_text(initial)
        return done

    def test_after_factored_off_keeps_aid(self):
        self.first_hit(0)
        status = self.execute("sync")
        self.assertEqual(status["jobs"][0]["phase"], "factored")
        self.assertEqual(status["workers"][0]["open"], 0)
        self.assertEqual(status["workers"][1]["stage2"], 0)
        self.execute("recover")
        self.assertNotIn("closed", json.loads((self.data / "server.json").read_text())["issued"][AID])
        self.assertFalse(self.trace("au"))
        self.assertEqual(len(self.trace("ar")), 1)
        self.assertNotIn(AID, self.queue.read_text())

    def test_after_factored_on_parked_cofactor_and_nf(self):
        done = self.first_hit(1)
        line = f'ECMSTAGE2={AID},1,2,127,-1,"proj.save",0,0,3,project=cofactor,"233"'
        pending = self.base / "worktodo.txt.stage2_pending_worker1"
        pending.write_text('"worktodo.txt" "worktodo.finished.txt" 2 ' + json.dumps(line) + "\n")
        self.assertEqual(self.execute("sync")["jobs"][0]["phase"], "queued")
        self.queue.write_text("[Worker #2]\n" + line + "\n")
        pending.write_text("")
        self.add(result(aid=AID, status="F", stage=2, curves=1, factors=["1103"], **{"known-factors": ["233"]}),
                 result(aid=AID, curves=2, **{"known-factors": ["233"]}))
        active = self.execute("sync")
        self.assertEqual(active["workers"][1]["stage2"], 3)
        self.assertEqual(active["outbox"], {"accepted": 2, "ready": 1})
        self.assertEqual([(x["k"], x["d"], x["f"]) for x in self.trace("ar")],
                         [("0", "0", "233"), ("0", "0", "1103")])
        self.queue.write_text("")
        done.write_text(done.read_text() + line + "\n")
        self.assertFalse(self.execute("sync")["jobs"])
        self.execute("recover")
        self.assertEqual([(x["k"], x["d"]) for x in self.trace("ar")],
                         [("0", "0"), ("0", "0"), (AID, "1")])
        self.assertFalse(self.trace("au"))

    def test_after_factored_zero_prefix_is_not_stage2_work(self):
        done = self.first_hit(0)
        closure = f'ECMSTAGE2={AID},1,2,127,-1,"first.save",0,0,0,group={OTHER}'
        self.queue.write_text("[Worker #2]\n" + closure + "\n")
        running = self.execute("sync")
        self.assertEqual(running["jobs"][0]["phase"], "queued")
        self.assertEqual(running["workers"][1]["stage2"], 0)
        self.queue.write_text("")
        done.write_text(done.read_text() + closure + "\n")
        job, = self.execute("sync")["jobs"]
        self.assertEqual((job["phase"], job["stage2"]), ("factored", 0))
        self.assertEqual(len(self.trace("ar")), 1)

    def test_after_factored_full_range_closure_without_group(self):
        done = self.first_hit(0)
        closure = f'ECMSTAGE2={AID},1,2,127,-1,"first.save",0,0,2'
        (self.base / "first.save.stage2.ckpt").write_text(
            f'ECMSTAGE2SHARED1 1 0 0\n{OTHER} 2 "target" 2 0 2 0 0 0 0\n')
        self.queue.write_text("[Worker #2]\n" + closure + "\n")
        self.assertEqual(self.execute("sync")["workers"][1]["stage2"], 0)
        self.queue.write_text("")
        done.write_text(done.read_text() + closure + "\n")
        job, = self.execute("sync")["jobs"]
        self.assertEqual((job["phase"], job["stage2"]), ("factored", 0))

    def test_after_factored_cancelled_partial_is_not_a_completed_curve(self):
        done = self.first_hit(1)
        final = f'ECMSTAGE2={AID},1,2,127,-1,"part.save",0,0,1,group={OTHER}'
        part = final.replace("ECMSTAGE2=", "ECMSTAGE2PART=")
        cofactor = f'ECMSTAGE2={AID},1,2,127,-1,"part.save",0,0,2,project=cofactor,"233"'
        (self.base / "part.save.stage2.ckpt").write_text(
            f'ECMSTAGE2SHARED1 1 1 0\n{OTHER} 2 "target" 4 0 4 1 0 0 1\n'
            '"target" 1\n1 44 10 90 "{}"\n')
        done.write_text(done.read_text() + part + "\n" + final + "\n")
        self.queue.write_text("[Worker #2]\n" + cofactor + "\n")
        state = self.execute("sync")
        self.assertEqual(state["jobs"][0]["stage2"], 0)
        self.assertEqual(state["workers"][1]["stage2"], 2)
        self.queue.write_text("")
        done.write_text(done.read_text() + cofactor + "\n")
        self.add(result(aid=AID, curves=2, **{"known-factors": ["233"]}))
        self.assertFalse(self.execute("sync")["jobs"])
        self.assertEqual([(r["k"], r["d"]) for r in self.trace("ar")], [("0", "0"), (AID, "1")])

    def test_after_factored_on_no_usable_endpoints(self):
        self.first_hit(1)
        self.assertEqual(self.execute("sync")["jobs"][0]["phase"], "factored")
        self.assertEqual(len(self.trace("ar")), 1)
        self.assertFalse(self.trace("au"))

    def test_stage2_only_factor_and_lost_receipt(self):
        self.configure()
        self.mock(assignments=[task()])
        self.execute("sync")
        self.queue.write_text("")
        (self.base / "worktodo.finished.txt").write_text(
            f'ECMSTAGE2={AID},1,2,127,-1,"full.save",0,0,4\n')
        self.add(result(aid=AID, status="F", stage=2, factors=["7", "233"]))
        self.mock(drop_after="ar")
        self.execute("sync", fail=True)
        self.mock()
        self.results.rename(self.base / "rotated")
        self.add(result(status="F", stage=1, factors=["233", "7"]))
        self.assertEqual(self.execute("sync")["outbox"], {"unknown": 1})
        recovered = self.execute("recover")
        self.assertEqual(recovered["outbox"], {"accepted": 1})
        self.assertEqual(recovered["jobs"][0]["phase"], "factored")
        self.assertEqual(self.execute("history", "--from", FROM, "--to", TO)["count"], 0)
        self.assertEqual(len(self.trace("ar")), 1)
        self.assertFalse(self.trace("au"))

    def test_native_factor_checksum_and_detached_receipt(self):
        self.execute("sync")

        def native(factors):
            row = result(29, status="F", stage=1, factors=factors, curves=1, aid=AID,
                         program={"name": "ECM-ELF", "version": "0.98.0"},
                         os={"os": "Windows", "architecture": "x86_64"}, Edwards={"sigma": 42},
                         errors={"invariant": 0}, **{"fft-length": 4096})
            del row["b2"]
            values = ["29", "ECM", ",".join(factors), "", "50000", "", "E42", "4096", "invariant:0",
                      "ECM-ELF", "0.98.0", "", "", "Windows", "x86_64", TO]
            checksum = zlib.crc32(";".join(values).encode())
            row["checksum"] = {"version": 1, "checksum": f"{checksum:08X}"}
            return row

        self.add(native(["233"]), native(["233", "1103"]))
        original = self.results.read_bytes()
        self.execute("sync")
        self.execute("sync")
        self.assertEqual(self.results.read_bytes(), original)
        requests = self.trace("ar")
        self.assertEqual([r["f"] for r in requests], ["233", "1103"])
        for r in requests:
            expected = native([r["f"]])
            del expected["aid"]
            self.assertEqual(json.loads(r["m"]), expected)
            self.assertEqual((r["d"], r["k"]), ("0", "0"))

    def test_factor_precedes_failed_progress(self):
        self.configure()
        self.mock(assignments=[task()])
        self.execute("sync")
        path = self.data / "state.json"
        state = json.loads(path.read_text())
        state["jobs"][AID]["checked"] = 0
        path.write_text(json.dumps(state))
        self.add(result(aid=AID, stage=1, status="F", factors=["233"]))
        self.mock(errors={"ap": 30})
        self.execute("sync", fail=True)
        self.assertEqual(self.execute("status")["outbox"], {"accepted": 1})
        self.mock()
        self.execute("recover")
        self.assertEqual(len(self.trace("ar")), 1)
        self.assertEqual(self.trace("ar")[0]["k"], "0")

    def test_overlapping_factor_sets_and_baseline(self):
        self.add(result(status="F", stage=1, factors=["7"]))
        self.execute("sync")
        self.add(result(status="F", stage=1, aid=AID, factors=["7", "233", "233"]))
        self.execute("sync")
        self.results.rename(self.base / "older")
        self.add(result(status="F", stage=2, aid=OTHER, factors=["233", "1103"]),
                 result(status="F", stage=2, factors=["1103"]))
        self.execute("sync")
        self.execute("recover")
        sent = self.trace("ar")
        self.assertEqual([r["f"] for r in sent], ["233", "1103"])
        self.assertEqual([json.loads(r["m"])["factors"] for r in sent], [["233"], ["1103"]])
        self.assertEqual(self.execute("history", "--from", FROM, "--to", TO)["count"], 0)

    def test_migrate_only_coverage_review(self):
        self.execute("sync")
        self.mock(offline=True)
        self.add(result(19), result(23))
        self.execute("sync", fail=True)
        path = self.data / "state.json"
        previous = json.loads(path.read_text())
        for item, reason in zip(previous["outbox"].values(),
                                ("B2 exceeds per-curve coverage", "assignment/result mismatch")):
            item.pop("identities")
            item.update(state="review", error=reason)
        path.write_text(json.dumps(previous))
        self.mock()
        state = self.execute("sync")
        self.assertEqual(state["outbox"], {"accepted": 1, "review": 1})
        self.assertEqual(state["issues"][0]["error"], "assignment/result mismatch")
        self.assertEqual([r["n"] for r in self.trace("ar")], ["19"])

    def test_same_factor_two_assignments(self):
        self.configure("max_assignments=1")
        self.mock(assignments=[task(), task(OTHER)])
        self.execute("sync")
        finished = self.base / "worktodo.finished.txt"
        for aid in (AID, OTHER):
            initial = self.queue.read_text()
            self.assertIn(aid, initial)
            self.queue.write_text("")
            with finished.open("a") as stream:
                stream.write(initial)
            self.add(result(aid=aid, status="F", stage=1, factors=["233"]))
            self.execute("sync")
        state = self.execute("recover")
        self.assertEqual([job["phase"] for job in state["jobs"]], ["factored", "factored"])
        self.assertEqual(len(self.trace("ar")), 1)
        self.assertFalse(self.trace("au"))

    def test_proof_simulation_recovers_after_lost_result_ack(self):
        self.configure("auto_fetch=false", '[stage1]\nprp_cf_output="test-output"\n')
        self.execute("sync")
        path = self.base/"test-output"/"M29-3"/"M29.proof"
        path.parent.mkdir(parents=True)
        data = b"PRP PROOF\nVERSION=2\nHASHSIZE=64\nPOWER=2\nNUMBER=M29/233\n" + bytes(12)
        path.write_bytes(data)
        self.mock(drop_after="ar")
        self.add(result(29, worktype="PRP-3", status="C", res64="0000000000000011",
                        **{"residue-type": 5, "known-factors": ["233"]},
                        proof={"power": 2, "hashsize": 64, "version": 2, "md5": hashlib.md5(data).hexdigest()}))
        self.execute("sync", fail=True)
        self.assertFalse(self.execute("status")["proofs"])
        self.mock()
        recovered = self.execute("recover")
        self.assertEqual(recovered["outbox"], {"accepted": 1})
        self.assertEqual(recovered["proofs"][0]["state"], "uploaded")
        self.assertEqual(recovered["proofs"][0]["received"], len(data))
        self.execute("proofs")
        self.assertEqual(len(self.trace("ar")), 1)
        self.assertEqual(path.read_bytes(), data)

    def test_ecm_move_then_remove_workers(self):
        self.configure("max_assignments=2", "worker_count=5\n")
        self.mock(assignments=[task(), task(OTHER, 131)])
        self.execute("fetch", "--worker", "4")
        self.execute("fetch", "--worker", "5")
        row = next(line for line in self.queue.read_text().splitlines() if AID in line)
        resumed = f'ECMSTAGE1={OTHER},1,2,131,-1,"e_m131_50000.save",0,0,4'
        part = f'ECMSTAGE2PART={OTHER},1,2,131,-1,"e_m131_50000.save",0,0,2'
        moved = f"[Worker #1]\n{part}\n\n[Worker #2]\n{row}\n\n[Worker #3]\n{resumed}\n"
        self.queue.write_text(moved)
        self.configure("auto_fetch=false", "worker_count=3\n")
        state = self.execute("sync")
        self.assertEqual(state["summary"]["moved"], 2)
        self.assertEqual([j["worker"] for j in state["jobs"]], [2, 3])
        self.assertEqual([w["stage1"] for w in state["workers"]], [0, 4, 2])
        self.assertEqual([w["stage2"] for w in state["workers"]], [2, 0, 0])
        self.assertEqual([r["c"] for r in self.trace("ap")], ["3", "4", "1", "2"])
        self.assertEqual([r["nw"] for r in self.trace("po")[-3:]], ["3"] * 3)
        self.execute("recover")
        self.execute("sync")
        self.assertEqual(len(self.trace("ap")), 4)
        self.assertEqual(self.queue.read_text(), moved)

    def test_ecm_move_conflicts_do_not_transfer_or_duplicate(self):
        self.configure("max_assignments=1", "worker_count=3\n")
        self.mock(assignments=[task()])
        self.execute("fetch", "--worker", "3")
        row = next(line for line in self.queue.read_text().splitlines() if AID in line)
        self.configure("auto_fetch=false", "worker_count=2\n")
        for invalid in (row + "\n[Worker #2]\n" + row, row + "\n[Worker #3]\n" + row,
                        row.replace(",127,", ",131,"), row + ',"233"',
                        f'ECMSTAGE1={AID},1,2,127,-1,"e_m127_100000.save",0,0,4'):
            with self.subTest(invalid=invalid):
                before = f"[Worker #1]\n{invalid}\n"
                self.queue.write_text(before)
                state = self.execute("sync")
                self.assertEqual(state["jobs"][0]["reason"], "queue_conflict")
                self.assertEqual(state["jobs"][0]["worker"], 3)
                self.assertEqual(self.queue.read_text(), before)
                self.assertEqual(len(self.trace("ap")), 1)
        self.queue.write_text(f"[Worker #1]\n{row}\n")
        self.assertEqual(self.execute("sync")["summary"]["moved"], 1)

    def test_removed_worker_without_source_keeps_stage2_and_other_sync(self):
        self.configure("max_assignments=2", "worker_count=3\n")
        self.mock(assignments=[task(), task(OTHER, 131)])
        self.execute("fetch", "--worker", "3")
        self.execute("fetch", "--worker", "1")
        row = next(line for line in self.queue.read_text().splitlines() if OTHER in line)
        part = f'ECMSTAGE2PART={AID},1,2,127,-1,"e_m127_50000.save",0,0,2'
        self.configure("auto_fetch=false", "worker_count=2\n")
        for downstream in ("", part):
            self.queue.write_text(f"[Worker #1]\n{row}\n[Worker #2]\n{downstream}\n")
            state = self.execute("communicate", "--actions", "progress")
            self.assertEqual(state["summary"]["skipped"], 1)
            self.assertEqual(state["summary"]["progress"], 1)
            self.assertEqual(state["jobs"][0]["worker"], 3)
            self.assertEqual(state["workers"][1]["stage2"], 2 if downstream else 0)
        self.assertEqual([r["c"] for r in self.trace("ap")], ["2", "0", "0", "0"])
        self.assertNotIn("ECM2=" + AID, self.queue.read_text())
        self.queue.write_text(f"[Worker #1]\n{row}\n")
        (self.base / "worktodo.finished.txt").write_text(
            f'[Worker #3]\nECMSTAGE2={AID},1,2,127,-1,"e_m127_50000.save",0,0,4\n')
        self.add(result(aid=AID))
        self.assertEqual(self.execute("sync")["outbox"], {"accepted": 1})
        self.execute("sync")
        self.assertEqual([(r["k"], r["d"]) for r in self.trace("ar")], [(AID, "1")])

    def test_ecm_queue_renamed_with_active_stage2_part(self):
        self.configure("max_assignments=1", "worker_count=2\n")
        self.mock(assignments=[task()])
        self.execute("fetch", "--worker", "1")
        self.configure("auto_fetch=false", 'worker_count=2\nworktodo_file="current.txt"\n')
        self.queue.unlink()
        queue = self.base / "current.txt"
        part = f'ECMSTAGE2PART={AID},1,2,127,-1,"e_m127_50000.save",0,0,2'
        queue.write_text(f"[Worker #2]\n{part}\n")
        state = self.execute("communicate", "--actions", "progress")
        self.assertEqual(state["jobs"][0]["worker"], 1)
        self.assertEqual(self.trace("ap")[-1]["c"], "0")
        self.assertEqual(len(self.trace("ap")), 2)
        self.assertEqual(Path(json.loads((self.data / "state.json").read_text())["jobs"][AID]["queue"]), queue)
        self.assertFalse(self.queue.exists())
        self.assertEqual(queue.read_text(), f"[Worker #2]\n{part}\n")

    def test_prpcf_move_from_deleted_worker_to_different_file(self):
        self.configure("work_preference=160\nmax_assignments=1",
                       'worker_count=2\n[stage1]\nhandoff_mode="off"\n')
        row = f'PRP={AID.upper()},1,2,29,-1,99,0,3,5,"233"'
        self.mock(assignments=[row])
        self.execute("fetch", "--worker", "2")
        self.configure("auto_fetch=false\nwork_preference=161",
                       'worker_count=1\nworktodo_file="current.txt"\n[stage1]\nhandoff_mode="off"\n')
        queue = self.base / "current.txt"
        self.queue.unlink()
        queue.write_text(row + "\n")
        state = self.execute("communicate", "--actions", "reconcile")
        self.assertEqual(state["summary"]["moved"], 1)
        self.assertEqual(state["jobs"][0]["worker"], 1)
        self.assertEqual(state["jobs"][0]["prp"], "PRPCF")
        self.execute("sync")
        self.assertEqual([r["c"] for r in self.trace("ap")], ["1", "0"])
        self.assertEqual(queue.read_text(), row + "\n")
        self.assertFalse(self.queue.exists())

    def test_prpcf_duplicate_then_two_moves(self):
        self.configure("work_preference=160\nmax_assignments=3\n[worker.2]\nwork_preference=161",
                       'worker_count=2\n[stage1]\nhandoff_mode="off"\n')
        first = f'PRP={AID.upper()},1,2,29,-1,99,0,3,5,"233"'
        second = f'PRP={OTHER.upper()},1,2,37,-1,99,0,3,5,"223"'
        self.mock(assignments=[first, second])
        for _ in range(2):
            self.execute("fetch", "--worker", "1")
        pair = first + "\n" + second + "\n"
        self.queue.write_text("[Worker #1]\n" + pair + "[Worker #2]\n" + pair)
        state = self.execute("communicate", "--actions", "progress")
        self.assertEqual(state["summary"]["skipped"], 2)
        self.assertEqual(len(self.trace("ap")), 2)
        self.assertTrue(all("Duplicate" in j["error"] for j in state["jobs"]))
        self.queue.write_text("[Worker #1]\n[Worker #2]\n" + pair)
        state = self.execute("communicate", "--actions", "progress")
        self.assertEqual(state["summary"]["moved"], 2)
        self.assertEqual([i["worker"] for i in state["jobs"]], [2, 2])
        self.assertEqual([r["c"] for r in self.trace("ap")], ["0", "0", "1", "1"])
        self.execute("recover")
        self.assertEqual(self.queue.read_text().count("PRP="), 2)
        self.assertEqual(len(self.trace("ap")), 4)

    def test_guard_off_ecm_fallback_needs_a_stage2_route(self):
        options = "work_preference=150\nmax_assignments=1"
        self.configure(options, '[stage1]\nhandoff_mode="off"\n')
        self.mock(assignments=[task()])
        status = self.execute("sync")
        self.assertEqual(status["jobs"][0]["reason"], "missing_route")
        self.assertFalse(self.queue.exists())
        self.assertFalse(self.trace("ap"))
        self.execute("communicate", "--actions", "reconcile")
        self.assertFalse(self.trace("ap"))
        self.configure(options)
        status = self.execute("communicate", "--actions", "reconcile")
        self.assertEqual(status["jobs"][0]["phase"], "queued")
        self.assertEqual(self.queue.read_text().lower().count(AID), 1)
        self.assertEqual(len(self.trace("ap")), 1)
        self.assertEqual(len(self.trace("po")), 1)

    def test_guard_rejects_invalid_modes_and_does_not_reclassify_prp(self):
        self.configure('stage2_backlog_guard="other"')
        self.assertIn("stage2_backlog_guard", self.execute("sync", fail=True)["error"])
        self.configure('assignment_guard="other"')
        self.assertIn("assignment_guard", self.execute("sync", fail=True)["error"])
        self.configure('work_preference=160\nassignment_guard="normal"\nmax_assignments=1')
        actual = f'PRPDC={AID.upper()},1,2,29,-1,99,0,3,1'
        self.mock(assignments=[actual])
        status = self.execute("sync")
        self.assertEqual(status["jobs"][0]["prp"], "PRPDC")
        self.assertIn(actual, self.queue.read_text())
        self.assertEqual(status["jobs"][0]["factor_bits"], 0)
        self.assertEqual(self.trace("po")[0]["w"], "160")
        self.assertEqual(len(self.trace("ap")), 1)

    def test_prpcf_and_dc(self):
        self.configure("work_preference=160\n[worker.2]\nwork_preference=161",
                       'worker_count=2\n[stage1]\nhandoff_mode="off"\n')
        first = f'PRP={AID.upper()},1,2,29,-1,99,0,3,5,"233,1103"'
        second = f'PRPDC={OTHER.upper()},1,2,37,-1,78.5,0,3,5,"223"'
        plans = self.execute("preview", stdin=first + "\n" + second)
        self.assertEqual([plan["prp"] for plan in plans], ["PRPCF", "PRPCF-DC"])
        self.assertTrue(all("b1" not in plan and "curves" not in plan for plan in plans))
        self.mock(assignments=[second, first])
        state = self.execute("sync")
        self.assertEqual([j["prp"] for j in state["jobs"]], ["PRPCF", "PRPCF-DC"])
        self.assertEqual([(r["c"], r["nw"], r["w"]) for r in self.trace("po")],
                         [("0", "2", "160"), ("1", "2", "161")])
        self.assertEqual([w["stage2"] for w in state["workers"]], [0, 0])
        self.assertEqual([w["worktodo_tasks"] for w in state["workers"]], [1, 1])
        queued = self.queue.read_text()
        self.assertIn(first, queued)
        self.assertIn(second, queued)
        self.execute("recover")
        self.assertEqual(self.queue.read_text(), queued)
        self.queue.write_text("")
        (self.base / "worktodo.finished.txt").write_text(first + " # PRP C\n" + second + " # PRP P\n")
        composite = result(29, aid=AID.upper(), worktype="PRP-3", status="C", res64="0000000000000011",
                           **{"residue-type": 5, "known-factors": ["1103", "233"]})
        probable = result(37, aid=OTHER.upper(), worktype="PRP-3", status="P",
                          proof={"power": 2, "md5": "1" * 32}, **{"known-factors": ["223"]})
        self.add(composite, probable)
        self.assertFalse(self.execute("sync")["jobs"])
        self.execute("recover")
        sent = self.trace("ar")
        self.assertEqual([(r["k"], r["r"], r["d"]) for r in sent],
                         [(AID.upper(), "150", "1"), (OTHER.upper(), "151", "1")])
        self.assertEqual([json.loads(r["m"]) for r in sent], [composite, probable])
        self.assertEqual(sent[1]["ph"], "1" * 32)

    def test_daemon_single_owner(self):
        args = [EXE, "primenet", "run", "--config", self.conf, "--interval", "60"]
        with subprocess.Popen(args, cwd=self.base, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            try:
                limit = time.monotonic() + 8
                while time.monotonic() < limit and not (self.data / "status.json").exists():
                    self.assertIsNone(process.poll())
                    time.sleep(0.05)
                self.assertTrue((self.data / "status.json").exists())
                self.execute("run", "--interval", "1", fail=True)
                self.add(result(89, status="F", stage=1, factors=["7"]))
                while time.monotonic() < limit and self.execute("status").get("outbox") != {"accepted": 1}:
                    time.sleep(0.05)
                self.assertEqual(self.execute("status")["outbox"], {"accepted": 1})
                self.assertEqual(len(self.trace("ar")), 1)
                self.conf.write_text(BASE + "[primenet]\nenabled=false\n", encoding="utf8")
                self.assertEqual(process.wait(timeout=6), 0)
                if os.name == "nt":
                    self.assertFalse((self.data / "runner.owner.lock").exists())
            finally:
                if process.poll() is None:
                    process.terminate()

    def test_recover_lost_fetch_then_confirm(self):
        self.configure("min_exponent=120\nmax_exponent=128\necm_max_curves=3")
        self.mock(assignments=[task(OTHER, 131), task()], drop_after="ga")
        self.execute("sync", fail=True)
        self.assertFalse(self.queue.exists())
        self.mock(errors={"ap": 30})
        self.execute("sync", fail=True)
        self.assertFalse(self.queue.exists())
        self.mock()
        self.execute("sync")
        self.assertEqual(self.queue.read_text().strip(), task(curves=3).replace(",5000000,", ",0,"))
        self.configure("auto_fetch=false\necm_min_curves=9")
        self.execute("recover")
        self.assertEqual(self.queue.read_text().count(AID), 1)
        self.assertEqual(self.trace("ap")[0]["p"], "0.000000")
        self.assertEqual(len([x for x in self.trace("ga") if "a" not in x]), 1)
        self.assertEqual(self.trace("ga")[0]["min"], "120")

    def test_worktodo_rows_exclude_projected_stage2_and_finished_tasks(self):
        self.configure("auto_fetch=false", 'worker_count=5\n[stage1]\nhandoff_workers="2-5"\n')
        self.queue.write_text("# comment\n" + task(curves=4352) + "\n\n[Worker #2]\n; comment\n"
                              + task(OTHER, 131, curves=7680) + "\n[Worker #4]\n# no tasks\n")
        (self.base / "worktodo.finished.txt").write_text("[Worker #3]\n" + task() + "\n")
        workers = self.execute("sync")["workers"]
        self.assertEqual([w["worktodo_tasks"] for w in workers], [1, 1, 0, 0, 0])
        self.assertEqual([w["stage1"] for w in workers], [4352, 7680, 0, 0, 0])
        self.assertEqual([w["stage2"] for w in workers], [0] * 5)
        self.assertEqual([w["stage2_incoming"] for w in workers], [0, 0, 4352, 7680, 0])
        self.queue.write_text("[Worker #3]\nPminus1=1,2,127,-1,50000,5000000\n")
        # Status is the last snapshot. The next scan reflects changes on disk.
        self.assertEqual([w["worktodo_tasks"] for w in self.execute("status")["workers"]], [1, 1, 0, 0, 0])
        self.assertEqual([w["worktodo_tasks"] for w in self.execute("sync")["workers"]], [0, 0, 1, 0, 0])

    def test_backlog_default_off_ignores_downstream_but_checks_route(self):
        self.configure('auto_fetch=false\n[worker.1]\nauto_fetch=true\nmax_exponent=20000',
                       'worker_count=5\n[stage1]\nhandoff_workers="2[:4096],3-4[4096:100000],5[100000:]"\n')
        self.queue.write_text('[Worker #1]\nECMSTAGE1=1,2,6359,-1,"a.save",0,0,512\n'
                              '[Worker #2]\nECMSTAGE1=1,2,17863,-1,"b.save",0,0,3840\n'
                              '[Worker #3]\nECMSTAGE2=1,2,5563,-1,"c.save",0,0,847\n')
        self.mock(timings={"1": {"stage1_seconds": 20}, "2": {"stage1_seconds": 74},
                           "3": {"stage2_seconds": 200}})
        rows = self.execute("sync")["workers"]
        self.assertEqual(rows[0]["stage2_backlog_guard"], "off")
        self.assertEqual([r["stage2"] for r in rows], [0, 0, 847, 0, 0])
        self.assertEqual([r["stage2_incoming"] for r in rows], [0, 0, 3840, 512, 0])
        self.assertEqual([r["seconds"] for r in rows], [10240, 284160, 169400, 0, 0])
        self.assertEqual([r["c"] for r in self.trace("ga")], ["0"])
        self.configure('max_exponent=20000', 'worker_count=1\n[stage1]\nhandoff_workers="1[100000:]"\n')
        self.queue.write_text("")
        self.assertEqual(self.execute("sync")["workers"][0]["status"], "route")
        self.assertEqual(len(self.trace("ga")), 1)

    def test_normal_backlog_hysteresis_and_worker_override(self):
        self.configure('auto_fetch=false\n[worker.1]\nauto_fetch=true\nstage2_backlog_guard="normal"\n'
                       '[worker.2]\nstage2_backlog_hours=2',
                       'worker_count=2\n[stage1]\nhandoff_workers="2"\n')
        self.mock(timings={"2": {"stage2_seconds": 1800}})
        for curves in [4, 3, 2]:
            self.queue.write_text(f'[Worker #2]\nECMSTAGE2=1,2,127,-1,"m.save",0,0,{curves}\n')
            row = self.execute("sync")["workers"][0]
            if curves > 2:
                self.assertEqual(row["status"], "stage2_backlog")
                detail = row["backlog_receivers"][0]
                self.assertEqual((detail["worker"], detail["queued"], detail["limit"], detail["resume"]),
                                 (2, curves * 1800, 7200, 3600))
                self.assertFalse(self.trace("ga"))
        self.assertEqual(len(self.trace("ga")), 1)

    def test_normal_ignores_future_work_and_accepts_idle_alternative(self):
        self.configure('stage2_backlog_guard="normal"\nauto_fetch=false\n[worker.1]\nauto_fetch=true',
                       'worker_count=3\n[stage1]\nhandoff_workers="2-3"\n')
        self.queue.write_text(task() + '\n[Worker #2]\nECMSTAGE2=1,2,127,-1,"c.save",0,0,8\n')
        self.mock(timings={"1": {"stage1_seconds": 10}})
        rows = self.execute("sync")["workers"]
        self.assertEqual(rows[2]["stage2_incoming"], 4)
        self.assertEqual(rows[2]["duration_state"], "empty")
        self.assertEqual(len(self.trace("ga")), 1)

    def test_strict_drains_between_handoffs_and_filters_slices(self):
        self.configure('auto_fetch=false\nstage2_backlog_guard="strict"\nstage2_backlog_hours=1\n'
                       '[worker.1]\nauto_fetch=true\nmax_exponent=127',
                       'worker_count=3\n[stage1]\nhandoff_workers="2[:128],3[128:]"\n')
        self.queue.write_text(task(n=131, curves=2) + ',"263"\n' + task(OTHER, curves=2) + '\n')
        # Each batch adds 2000 seconds. Only 200 seconds drain between arrivals.
        self.mock(timings={"1": {"stage1_seconds": 100}, "2": {"stage2_seconds": 1000}})
        rows = self.execute("sync")["workers"]
        self.assertEqual(rows[1]["stage2_incoming"], 4)
        self.assertEqual(rows[0]["status"], "stage2_forecast")
        self.assertEqual(rows[0]["backlog_receivers"][0]["peak"], 3800)
        self.assertFalse(self.trace("ga"))
        self.mock(timings={"1": {"stage1_seconds": 1000}, "2": {"stage2_seconds": 800}})
        self.execute("sync")
        self.assertEqual(len(self.trace("ga")), 1)

    def test_same_worker_cannot_drain_while_producing_and_off_clears_block(self):
        self.configure('stage2_backlog_guard="strict"\nstage2_backlog_hours=1',
                       '[stage1]\nhandoff_workers="1"\n')
        self.queue.write_text(task(curves=2) + '\nECMSTAGE2=1,2,131,-1,"q.save",0,0,2\n')
        self.mock(timings={"1": {"stage1_seconds": 1000, "stage2_seconds": 1000}})
        row = self.execute("sync")["workers"][0]
        self.assertEqual(row["status"], "stage2_forecast")
        self.assertEqual(row["backlog_receivers"][0]["peak"], 4000)
        self.assertFalse(self.trace("ga"))
        self.configure('stage2_backlog_guard="off"\nstage2_backlog_hours=1',
                       '[stage1]\nhandoff_workers="1"\n')
        self.mock(timings={"1": {"stage1_seconds": 1000}})
        self.execute("sync")
        self.assertEqual(len(self.trace("ga")), 1)

    def test_backlog_mode_switch_and_projected_cold_receiver(self):
        prefix = 'worker_count=2\n[stage1]\nhandoff_workers="2"\n'
        self.configure('stage2_backlog_guard="strict"\n[worker.2]\nauto_fetch=false', prefix)
        self.queue.write_text(task() + "\n")
        self.mock(timings={"1": {"stage1_seconds": 1}})
        row = self.execute("sync")["workers"][0]
        self.assertEqual(row["status"], "stage2_sampling")
        self.assertNotIn("incoming", row["backlog_receivers"][0])
        self.assertFalse(self.trace("ga"))
        self.configure('stage2_backlog_guard="normal"\n[worker.2]\nauto_fetch=false', prefix)
        self.execute("sync")
        self.assertEqual(len(self.trace("ga")), 1)

    def test_shared_receiver_progress_and_closure(self):
        self.configure('stage2_backlog_guard="strict"\nstage2_backlog_hours=1', """worker_count=3
[stage1]
handoff_workers="3"
[worker.3]
queue_skip="stage1"
""")
        timing = {"1": {"stage1_seconds": 45}, "2": {"stage1_seconds": 45}, "3": {"stage2_seconds": 1000}}
        self.mock(assignments=[task(), task(OTHER, 131)], timings=timing)
        first = self.execute("sync")
        self.assertEqual([w["open"] for w in first["workers"]], [1, 0, 0])
        self.assertEqual(first["workers"][1]["status"], "stage2_forecast")
        self.assertEqual(first["workers"][2]["stage2"], 0)
        self.assertEqual(first["workers"][2]["stage2_incoming"], 4)
        self.assertEqual(first["workers"][2]["status"], "stage2_only")
        self.assertEqual(self.trace("ap")[0]["c"], "0")
        part = f'ECMSTAGE2PART={AID},1,2,127,-1,"test.save",0,0,2'
        final = f'ECMSTAGE2={AID},1,2,127,-1,"test.save",0,0,4'
        self.queue.write_text(f"[Worker #3]\n{part}\n{final}\n", encoding="utf8")
        (self.base / "test.save.stage2.ckpt").write_text('ECMSTAGE2SHARED1 0 1 0\n"target" 1\n1 123 50000 5000000 "{}"\n')
        statefile = self.data / "state.json"
        state = json.loads(statefile.read_text())
        state["jobs"][AID]["checked"] = 0
        statefile.write_text(json.dumps(state))
        s = self.execute("sync")
        self.assertEqual(s["workers"][2]["stage2"], 3)
        self.assertEqual(s["workers"][2]["worktodo_tasks"], 2)
        self.assertEqual(s["jobs"][0]["stage1"], 4)
        self.assertEqual(s["jobs"][0]["stage2"], 1)
        self.assertEqual(self.trace("ap")[-1]["c"], "0")
        self.assertGreater(float(self.trace("ap")[-1]["p"]), 0)
        self.add(result(aid=AID, b2=50000), result(aid=AID, status="F", stage=2, curves=1, factors=["7"]))
        self.execute("sync")
        self.assertEqual([(r["stage"], r["d"], r["k"]) for r in self.trace("ar")], [("2", "0", "0")])
        self.queue.write_text("[Worker #3]\n")
        (self.base / "worktodo.finished.txt").write_text(final + "\n")
        self.add(result(aid=AID, curves=3))
        s = self.execute("sync")
        self.assertEqual([r["d"] for r in self.trace("ar")], ["0", "1"])
        self.assertEqual(s["jobs"][0]["aid"], OTHER)
        self.assertEqual(s["jobs"][0]["worker"], 2)
        self.execute("sync")
        self.assertEqual(len(self.trace("ar")), 2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--exe", type=Path, default=EXE)
    args, remaining = cli.parse_known_args()
    EXE = args.exe.resolve(strict=True)
    unittest.main(argv=[__file__, *remaining])
