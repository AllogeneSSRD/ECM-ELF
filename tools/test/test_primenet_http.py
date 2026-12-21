"""PrimeNet HTTPS protocol tests. Requires the link-time fixture, never the production CLI."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from urllib.parse import parse_qs, urlsplit

from test_primenet import AID, OTHER, BASE, FROM, TO, result

FIXTURE = None
WORKER_EXE = None
GUID = "0123456789ABCDEF" * 2


def reply(transaction, code=0, **fields):
    lines = [f"pnErrorResult={code}", "pnErrorDetail=SUCCESS" if not code else "pnErrorDetail=ERROR"]
    lines.extend(f"{k}={v}" for k, v in fields.items())
    return {"t": transaction, "status": 200, "body": "\r\n".join(lines + ["==END==", ""])}


def register():
    return [reply("uc", g=GUID, u="Fixture", cn="Mock", od=1, un="Public name"),
            reply("po"), reply("po")]


def assignment(**values):
    data = dict(w=5, k=AID, A=1, b=2, n=127, c=-1, B1=50000, B2=5000000, CR=4)
    data.update(values)
    return reply("ga", **data)


class WireTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if FIXTURE is None:
            raise unittest.SkipTest("build ecm_primenet_fixture and pass --fixture")
        # No https configuration is ever created for a production executable.
        if FIXTURE.stem != "ecm_primenet_fixture":
            raise RuntimeError("refusing to run this suite against a production executable")
        check = subprocess.run([FIXTURE, "--fixture-id"], capture_output=True, text=True, timeout=5)
        if check.returncode or check.stdout.strip() != "ECM-ELF PrimeNet no-network fixture v1":
            raise RuntimeError("not the link-time network fixture")

    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="primenet-wire-")
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.config = self.root / "offline.toml"
        self.data = self.root / "offline.toml.primenet"
        self.queue = self.root / "worktodo.txt"
        self.results = self.root / "results.json.txt"
        self.configure()

    def configure(self, flags="auto_fetch=false", mode="https"):
        self.config.write_text(BASE + f'\n[primenet]\nenabled=true\ntransport="{mode}"\n{flags}\n', encoding="utf8")

    def run_cli(self, responses, *args, failed=False):
        script = self.root / "replies.json"
        script.write_text(json.dumps(responses), encoding="utf8")
        p = subprocess.run([FIXTURE, "primenet", *(args or ["sync"]), "--config", self.config],
                           capture_output=True, cwd=self.root, encoding="utf8", timeout=12)
        failure = self.root / "fixture-error.txt"
        if failure.exists():
            self.fail(failure.read_text())
        self.assertEqual(p.returncode, int(failed), p.stdout + p.stderr)
        self.assertEqual(json.loads(script.read_text()), [], p.stdout + p.stderr)
        self.assertNotIn("unscripted", p.stdout)
        self.assertNotIn("wrong request sequence", p.stdout)
        return json.loads(p.stdout)

    def calls(self, kind=None):
        parsed = []
        for line in (self.root / "captured.txt").read_text().splitlines():
            self.assertTrue(line.startswith("/v5server/?px=GIMPS&v=0.95&t="), line)
            self.assertTrue(line.endswith("&ss=19191919&sh=" + "ABCD" * 8), line)
            query = parse_qs(urlsplit(line).query, keep_blank_values=True, strict_parsing=True)
            self.assertTrue(all(len(v) == 1 for v in query.values()))
            if not kind or query["t"] == [kind]:
                parsed.append({k: v[0] for k, v in query.items()})
        return parsed

    def add(self, **fields):
        with self.results.open("a", encoding="utf8") as out:
            print(json.dumps(result(**fields), ensure_ascii=False), file=out)

    def test_connect_fetch_ack_progress_and_detached_factor(self):
        self.configure("min_exponent=120\nmax_exponent=140\nmax_assignments=1")
        self.add(n=89)
        state = self.run_cli(register() + [assignment(), reply("ap")])
        self.assertEqual(state["mode"], "https")
        self.assertIn(AID, self.queue.read_text())
        uc, nw, po, ga, ap = self.calls()
        self.assertTrue(uc["a"].split(",")[1] == "ECM-ELF")
        self.assertEqual((uc["u"], uc["cn"]), ("Fixture", "Mock"))
        for name in ("g", "hg"):
            self.assertRegex(uc[name], "^[a-fA-F0-9]{32}$")
        for name in ("np", "hp", "s", "m", "L1", "L2", "r", "h"):
            self.assertTrue(uc[name].isdigit())
        self.assertEqual((nw["nw"], po["c"], po["w"]), ("1", "0", "8"))
        self.assertEqual((ga["g"], ga["min"], ga["max"]), (GUID, "120", "140"))
        self.assertEqual((ap["k"], ap["c"], float(ap["p"])), (AID, "0", 0))
        self.add(status="F", stage=1, curves=1, factors=["233"], aid=AID, user="测试 + 100% & x=y")
        self.run_cli([reply("ar")])
        self.run_cli([])
        ar, = self.calls("ar")
        self.assertEqual((ar["r"], ar["d"], ar["k"], ar["g"]), ("3", "0", "0", GUID))
        self.assertNotIn("aid", json.loads(ar["m"]))
        self.assertEqual(json.loads(ar["m"])["user"], "测试 + 100% & x=y")
        self.assertFalse((self.data / "requests.jsonl").exists())
        self.assertFalse((self.data / "server.json").exists())
        self.queue.write_text("")
        (self.root / "worktodo.finished.txt").write_text(f'ECMSTAGE2={AID},1,2,127,-1,"s.save",0,0,4\n')
        self.add(aid=AID, curves=3)
        self.run_cli([reply("ar"), reply("ga", 40)])
        self.assertEqual([(x["k"], x["d"]) for x in self.calls("ar")], [("0", "0"), (AID, "1")])

    def make_proof(self, exponent=29, root="prpcf", **fields):
        folder = self.root / root / f"M{exponent}-3"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"M{exponent}.proof"
        header = f"PRP PROOF\nVERSION=2\nHASHSIZE=64\nPOWER=2\nNUMBER=M{exponent}/233\n"
        data = header.encode() + bytes((3, 0, 255)) * ((exponent + 7) // 8)
        path.write_bytes(data)
        self.add(n=exponent, worktype="PRP-3", proof={"version": 2, "hashsize": 64, "power": 2,
                 "md5": hashlib.md5(data).hexdigest()}, **{"known-factors": ["233"]}, **fields)
        return path, data

    @staticmethod
    def proof_reply(transaction="proof_init", status=200, **body):
        return {"t": transaction, "status": status, "body": json.dumps(body)}

    def need(self, spans, target="http://proofs.mersenne.org/send?ticket=test-ticket"):
        return self.proof_reply(URLToUse=target, need=spans)

    def proof_calls(self):
        return [json.loads(line) for line in (self.root / "proof-http.jsonl").read_text().splitlines()]

    def test_native_worker_proof_round_trip(self):
        if WORKER_EXE is None:
            self.skipTest("pass --worker-exe for an offline CPU worker round trip")
        base = BASE + ('log_file="ecm.log"\n[stage1]\nhardware="cpu"\nprp_cf_cache="cache"\n'
                       'prp_cf_output="output"\nprp_cf_power=2\nprp_cf_cert=true\n')
        # The worker receives an independent, disabled, simulation-only config.
        # The HTTPS config is exclusively for the link-time fixture in run_cli.
        local = self.root / "compute.toml"
        local.write_text(base + '[primenet]\nenabled=false\ntransport="simulation"\n')
        self.config.write_text(base + '[primenet]\nenabled=true\ntransport="https"\nwork_preference=160\n')
        self.run_cli(register(), "register")
        job = reply("ga", k=AID, w=150, A=1, b=2, n=29, c=-1, kf="233")
        self.run_cli([job, reply("ap")], "fetch", "--worker", "1")
        worker = subprocess.run([WORKER_EXE, "--config", local, "--worker", "1"], cwd=self.root,
                                capture_output=True, encoding="utf8", errors="replace", timeout=45)
        self.assertEqual(worker.returncode, 0, worker.stdout + worker.stderr)
        path = self.root/"output"/"M29-3"/"M29.proof"
        cache = self.root/"cache"/"M29-3"
        self.assertEqual(list(cache.glob("X-*.bin")), [cache/"X-29.bin"])
        self.assertTrue((cache/"fold-2").is_file())
        content = path.read_bytes()
        state = self.run_cli([reply("ar"), reply("ga", 40), self.need({"0": len(content)-1}),
                              self.proof_reply("proof_chunk", FileUploaded=1)])
        self.assertEqual(state["outbox"], {"accepted": 1})
        self.assertFalse(state["jobs"])
        self.assertEqual(state["proofs"][0]["state"], "uploaded")
        self.assertEqual((self.root/"last-chunk.bin").read_bytes(), content)
        self.assertEqual(path.read_bytes(), content)
        self.assertTrue(path.with_suffix(".cert").is_file())
        self.run_cli([])
        self.assertEqual(len(self.proof_calls()), 2)
        self.assertEqual([q["r"] for q in self.calls("ar")], ["150"])
        self.assertEqual(self.calls("ar")[0]["gbz"], "1")
        self.assertEqual(self.calls("ar")[0]["fftlen"], "0")

    def test_proof_resume_and_confirmed_result_are_independent(self):
        self.configure('auto_fetch=false\nuser_id="Fixture"')
        self.config.write_text(self.config.read_text().replace('user = "Fixture"', 'user = "Displayed"'))
        self.run_cli(register(), "register")
        path, data = self.make_proof()
        state = self.run_cli([reply("ar"), self.need({"0": len(data)-1}), {"t": "proof_chunk", "after": True}])
        self.assertEqual(state["outbox"], {"accepted": 1})
        self.assertEqual(state["proofs"][0]["state"], "retry")
        self.assertGreater(state["proofs"][0]["retry_at"], 0)
        self.run_cli([])
        self.assertEqual(len(self.proof_calls()), 2)
        state = self.run_cli([self.need({"13": len(data)-1}), self.proof_reply("proof_chunk", FileUploaded=1)], "proofs")
        self.assertEqual(state["proofs"][0]["state"], "uploaded")
        self.assertEqual(state["proofs"][0]["received"], len(data))
        self.assertEqual(path.read_bytes(), data)
        self.run_cli([], "proofs")
        self.run_cli([])
        self.assertEqual(len(self.calls("ar")), 1)
        self.assertNotIn("test-ticket", (self.data / "state.json").read_text())
        init, first, second, end = self.proof_calls()
        self.assertEqual(init, second)
        self.assertEqual(init["host"], "www.mersenne.org")
        self.assertEqual(parse_qs(urlsplit(init["path"]).query), {
            "UserID": ["Fixture"], "Exponent": ["29"], "FileSize": [str(len(data))],
            "FileMD5": [hashlib.md5(data).hexdigest()]})
        self.assertEqual(first["bytes"], len(data))
        self.assertEqual(end["host"], "proofs.mersenne.org")
        self.assertTrue(end["type"].startswith("multipart/form-data; boundary="))
        self.assertEqual(parse_qs(urlsplit(end["path"]).query), {
            "ticket": ["test-ticket"], "DataOffset": ["13"], "DataSize": [str(len(data)-13)],
            "DataMD5": [hashlib.md5(data[13:]).hexdigest()], "FileMD5": [hashlib.md5(data).hexdigest()]})
        self.assertEqual((self.root / "last-chunk.bin").read_bytes(), data[13:])

    def test_proof_size_cap_and_inclusive_single_byte(self):
        self.configure("auto_fetch=false\nproof_chunk_mib=1")
        self.run_cli(register())
        path, data = self.make_proof(3000001)
        script = [reply("ar"), self.need({"0": len(data)-1}),
                  self.proof_reply("proof_chunk", need={str(2**20): len(data)-2}),
                  self.proof_reply("proof_chunk", need={str(len(data)-1): len(data)-1}),
                  self.proof_reply("proof_chunk", FileUploaded=True)]
        self.assertEqual(self.run_cli(script)["proofs"][0]["state"], "uploaded")
        self.assertEqual([i["bytes"] for i in self.proof_calls()[1:]], [2**20, len(data)-2**20-1, 1])
        self.assertEqual((self.root / "last-chunk.bin").read_bytes(), data[-1:])
        self.assertTrue(path.exists())

    def test_invalid_proof_replies_do_not_authorize_upload_or_replay(self):
        self.run_cli(register())
        _, data = self.make_proof()
        bad = [self.need({"0": len(data)}), self.need({"5": 1}), self.need({"0": 3, "3": 9}),
               self.need({"0": 4}, "https://mersenne.org.example.com/upload"),
               self.need({"0": 4}, "https://bad@mersenne.org/upload"),
               self.proof_reply(status=409), self.proof_reply(FileUploaded=False)]
        for i, response in enumerate(bad):
            state = self.run_cli([response], "proofs") if i else self.run_cli([reply("ar"), response])
            self.assertEqual(state["proofs"][0]["state"], "retry")
        self.assertFalse((self.root / "last-chunk.bin").exists())
        state = self.run_cli([self.need({"2": 12}), self.proof_reply("proof_chunk", need={"2": 12})], "proofs")
        self.assertEqual(state["proofs"][0]["state"], "retry")
        state = self.run_cli([self.proof_reply(status=409, error_status=409)], "proofs")
        self.assertEqual(state["proofs"][0]["state"], "uploaded")
        self.assertEqual(len(self.calls("ar")), 1)

    def test_proof_output_and_file_checks(self):
        self.config.write_text(self.config.read_text().replace("[primenet]",
            '[worker.1]\nprp_cf_output="proofs"\nprp_cf_cache="cache"\n[primenet]'))
        self.run_cli(register())
        path, data = self.make_proof(root="proofs")
        path.unlink()
        self.assertEqual(self.run_cli([reply("ar")])["proofs"][0]["state"], "missing")
        for damaged in [data[:-1], data.replace(b"M29", b"M31"), data[:-1]+b"x"]:
            path.write_bytes(damaged)
            self.assertEqual(self.run_cli([], "proofs")["proofs"][0]["state"], "review")
        self.assertFalse((self.root / "proof-http.jsonl").exists())
        path.write_bytes(data)
        state = self.run_cli([self.proof_reply(error_status=409)], "proofs")
        self.assertEqual(state["proofs"][0]["state"], "uploaded")
        self.assertEqual(len(self.calls("ar")), 1)

    def test_proof_history_disabled_and_uncertain_receipts(self):
        self.make_proof()
        self.run_cli(register())
        self.make_proof(37)
        self.run_cli([{"t": "ar", "after": True}], failed=True)
        self.assertEqual(self.run_cli([])["proofs"], [])
        self.configure("auto_fetch=false\nauto_upload_proofs=false")
        self.make_proof(43)
        self.assertEqual(self.run_cli([reply("ar")])["proofs"], [])
        self.run_cli([], "proofs", failed=True)
        self.configure()
        self.assertEqual(self.run_cli([])["proofs"], [])
        self.assertFalse((self.root / "proof-http.jsonl").exists())
        self.assertEqual(len(self.calls("ar")), 2)

    def test_proof_stops_between_chunks_when_disabled(self):
        self.run_cli(register())
        _, data = self.make_proof()
        change = self.proof_reply("proof_chunk", need={"10": len(data)-1})
        change["disable"] = True
        self.run_cli([reply("ar"), self.need({"0": 9}), change], failed=True)
        self.assertEqual(len(self.proof_calls()), 2)
        self.configure()
        state = self.run_cli([self.proof_reply(error_status=409)])
        self.assertEqual(state["proofs"][0]["state"], "uploaded")
        self.assertEqual(len(self.calls("ar")), 1)

    def test_stage2_and_prp_json_requests(self):
        self.run_cli(register())
        self.add(n=29, stage=2, status="F", aid=AID, factors=["233"])
        self.add(n=29, status="C", worktype="PRP-3", res64="0000000000000011",
                 **{"residue-type": 5, "known-factors": ["233"]})
        self.add(n=37, status="P", worktype="PRP-3", aid=OTHER.upper(),
                 proof={"power": 2, "md5": "1" * 32}, **{"known-factors": ["223"]})
        self.run_cli([reply("ar") for _ in range(3)])
        self.add(n=29, stage=1, status="F", aid=OTHER, factors=["233"])
        self.assertEqual(self.run_cli([])["outbox"], {"accepted": 3})
        hit, composite, probable = self.calls("ar")
        self.assertEqual((hit["k"], hit["d"], hit["stage"], hit["f"]), ("0", "0", "2", "233"))
        self.assertNotIn("aid", json.loads(hit["m"]))
        self.assertEqual((composite["r"], composite["k"], composite["d"]), ("150", "0", "1"))
        self.assertEqual((composite["base"], composite["rt"], composite["nkf"]), ("3", "5", "1"))
        self.assertEqual(composite["rd"], "0000000000000011")
        self.assertEqual((probable["r"], probable["k"], probable["d"]), ("151", OTHER.upper(), "1"))
        self.assertEqual((probable["pp"], probable["ph"]), ("2", "1" * 32))
        self.assertEqual([json.loads(row["m"])["status"] for row in (hit, composite, probable)], ["F", "C", "P"])

    def test_progress_uses_original_worker_and_is_rate_limited(self):
        self.configure("max_assignments=1")
        self.run_cli(register() + [assignment(), reply("ap")])
        self.run_cli([])
        journal = self.data / "state.json"
        state = json.loads(journal.read_text())
        state["jobs"][AID]["checked"] = 1
        journal.write_text(json.dumps(state))
        self.run_cli([reply("ap", g=GUID)])
        self.run_cli([])
        first, second = self.calls("ap")
        self.assertEqual((second["k"], second["c"], second["d"]), (AID, first["c"], "3600"))
        self.assertGreater(int(second["e"]), 0)
        self.assertLess(float(second["p"]), 100)

    def test_mode_isolation_and_preview(self):
        self.configure(mode="simulation")
        self.run_cli([])
        simulated = self.root / "offline.toml.primenet-sim"
        old = (simulated / "state.json").read_bytes()
        self.add(n=19)
        self.configure()
        self.run_cli([], "preview", "--input", self.results)
        self.assertFalse(self.data.exists())
        self.run_cli([], "sync", "--transport", "simulation", failed=True)
        self.data.mkdir()
        (self.data / "mock.json").write_text("not valid JSON")
        (self.data / "server.json").write_text("not valid JSON")
        state = self.run_cli(register())
        self.assertFalse(state["outbox"])
        self.assertEqual(old, (simulated / "state.json").read_bytes())
        self.assertFalse(self.calls("ar"))

    def test_setup_and_manual_confirmation(self):
        self.configure(mode="simulation")
        self.add(n=23, when=FROM)
        self.run_cli(register(), "setup", "--transport", "https", "--user", "Fixture", "--computer", "Mock")
        args = ("history", "--from", FROM, "--to", TO)
        selection = self.run_cli([], *args)
        self.assertEqual(selection["count"], 1)
        self.run_cli([], *args, "--confirm", "invalid", failed=True)
        self.run_cli([reply("ar")], *args, "--confirm", selection["token"])
        self.assertEqual(len(self.calls("ar")), 1)

    def test_login_is_separate_from_the_result_name(self):
        self.configure("auto_fetch=false")
        registered = reply("uc", g=GUID, u="sample-login", un="Fixture", cn="Mock", od=1)
        self.run_cli([registered, reply("po"), reply("po")], "setup", "--transport", "https",
                     "--user", "Fixture", "--computer", "Mock", "--user-id", "Sample-Login")
        self.assertEqual(self.calls("uc")[0]["u"], "Sample-Login")
        config = self.config.read_text()
        self.assertIn('user_id = "Sample-Login"', config)
        self.assertNotIn("sample-login", (self.data / "state.json").read_text().lower())
        self.assertNotIn("sample-login", (self.data / "status.json").read_text().lower())
        self.add(n=73, user="Fixture")
        self.run_cli([reply("ar")])
        self.assertEqual(json.loads(self.calls("ar")[0]["m"])["user"], "Fixture")
        self.assertNotIn("sample-login", self.calls("ar")[0]["m"].lower())
        self.config.write_text(config.replace("Fixture", "New public name"))
        self.run_cli([], "register")
        self.config.write_text(config.replace("Sample-Login", "OtherLogin"))
        self.assertIn("identity changed", self.run_cli([], "register", failed=True)["error"])
        self.assertEqual(len(self.calls("uc")), 1)

    def test_correct_login_after_anonymous_registration(self):
        self.add(n=73, user="Fixture")
        self.run_cli([reply("uc", g=GUID, u="ANONYMOUS", un="ANONYMOUS", cn="Mock", od=0)],
                     "register", failed=True)
        before = json.loads((self.data / "state.json").read_text())
        self.configure('user_id="Member"\nauto_fetch=false')
        self.config.write_text(self.config.read_text().replace("Mock", "Updated"))
        registered = reply("uc", g=before["guid"], u="Member", un="Fixture", cn="Updated", od=1)
        self.run_cli([registered, reply("po"), reply("po")], "register")
        first, second = self.calls("uc")
        self.assertEqual([first["u"], second["u"]], ["Fixture", "Member"])
        self.assertEqual([first["cn"], second["cn"]], ["Mock", "Updated"])
        for key in ("g", "hg", "wg"):
            self.assertEqual(first.get(key), second.get(key))
        after = json.loads((self.data / "state.json").read_text())
        self.assertEqual(before["baseline"], after["baseline"])
        self.assertEqual(before["guid"], after["guid"])
        self.assertEqual(after["computer"], "Updated")
        self.assertIn(f'computer_guid = "{after["guid"]}"', self.config.read_text())
        self.run_cli([], "sync")
        self.assertFalse(self.calls("ar"))
        self.config.write_text(self.config.read_text().replace("Updated", "Third"))
        self.assertIn("identity changed", self.run_cli([], "register", failed=True)["error"])

    def test_old_confirmed_journal_cannot_switch_accounts(self):
        self.run_cli(register(), "register")
        state_path = self.data / "state.json"
        legacy = json.loads(state_path.read_text())
        del legacy["account_fingerprint"]
        state_path.write_text(json.dumps(legacy))
        config = self.config.read_text()
        self.config.write_text(config + 'user_id="Different"\n')
        self.assertIn("identity changed", self.run_cli([], "register", failed=True)["error"])
        self.config.write_text(config + 'user_id="Fixture"\n')
        self.run_cli([], "register")

    def test_registration_lost_and_account_mismatch(self):
        self.run_cli([{"t": "uc", "after": True}], failed=True)
        error = self.run_cli([reply("uc", g=GUID, u="other", cn="Mock", od=1)], failed=True)
        self.assertIn("account mismatch", error["error"])
        self.assertNotIn("other", error["error"])
        self.assertNotIn("computer_guid", self.config.read_text())
        self.run_cli(register())
        requests = self.calls("uc")
        self.assertEqual(len({(r["g"], r["hg"]) for r in requests}), 1)
        self.assertEqual(len(self.calls("po")), 2)

    def test_anonymous_uc_stops_before_preferences_and_existing_assignments(self):
        self.configure("work_preference=160")
        self.queue.write_text(f'PRP={AID},1,2,127,-1,0,0,3,5,"233"\n')
        self.add(n=73)
        owner = reply("uc", g=GUID, u="ANONYMOUS", un="ANONYMOUS", cn="Mock", od=0)
        status = self.run_cli([owner], "run", "--interval", "1", failed=True)
        self.assertIn("anonymous owner", status["error"])
        self.assertEqual([q["t"] for q in self.calls()], ["uc"])
        self.assertNotIn("computer_guid", self.config.read_text())
        journal = json.loads((self.data / "state.json").read_text())
        self.assertFalse(journal.get("registered"))
        self.assertEqual(journal["jobs"], {})
        self.assertEqual(journal["outbox"], {})
        self.assertFalse(journal.get("last_sync_utc"))
        # A later account confirmation must reuse the installation and the
        # original history cutoff. Registration itself never sends results.
        confirmed = reply("uc", g=journal["guid"], u="fixture", cn="Mock", od=1)
        self.run_cli([confirmed, reply("po"), reply("po")], "register")
        self.assertIn(f'computer_guid = "{journal["guid"]}"', self.config.read_text())
        self.assertEqual({q["g"] for q in self.calls("uc")}, {journal["guid"]})
        self.assertEqual(json.loads((self.data / "state.json").read_text())["baseline"], journal["baseline"])
        self.assertFalse(self.calls("ar"))
        self.assertFalse(self.calls("ap"))
        self.assertFalse(self.calls("ga"))

    def test_incomplete_registration_preserves_provisional_id(self):
        for changes, reason in [({"g": "bad"}, "GUID"), ({"u": ""}, "account ID"),
                                ({"cn": ""}, "computer name"), ({"u": "other", "un": "Fixture"}, "public name"),
                                ({"u": "admin_user_anon"}, "anonymous")]:
            fields = dict(g=GUID, u="Fixture", cn="Mock", od=1)
            fields.update(changes)
            error = self.run_cli([reply("uc", **fields)], "register", failed=True)["error"]
            self.assertIn(reason, error)
            self.assertNotIn("Fixture", error)
            self.assertNotIn("computer_guid", self.config.read_text())
        self.assertEqual(len({r["g"] for r in self.calls("uc")}), 1)
        self.assertFalse(self.calls("po"))

    def test_assignment_recovery_before_refill(self):
        self.configure("work_preference=161")
        job = reply("ga", k=OTHER, w=150, A=1, b=2, n=29, c=-1, kf="233", dc=1)
        self.run_cli(register() + [{"t": "ga", "after": True}], failed=True)
        state = self.run_cli([reply("ga", a=1), job, reply("ap")])
        self.assertEqual(state["jobs"][0]["prp"], "PRPCF-DC")
        self.assertEqual([p.get("a") for p in self.calls("ga")], [None, "0", "1"])
        self.assertIn("PRPDC=" + OTHER.upper(), self.queue.read_text())
        self.run_cli([reply("ga", a=1), job], "recover")
        self.assertEqual(self.queue.read_text().count(OTHER.upper()), 1)

    def test_untrusted_assignment_never_enters_queue(self):
        self.configure("")
        state = self.run_cli(register() + [assignment(kf='233",0,"7')])
        self.assertEqual(state["jobs"][0]["phase"], "blocked")
        self.assertFalse(self.queue.exists())
        self.run_cli([])
        self.assertFalse(self.calls("ap"))

    def test_disabled_mid_cycle_keeps_first_receipt_and_stops(self):
        self.run_cli(register())
        self.add(n=61)
        self.add(n=71)
        first = reply("ar", g=GUID.lower())
        first["disable"] = True
        failed = self.run_cli([first], failed=True)
        self.assertIn("settings changed", failed["error"])
        self.assertEqual(self.run_cli([], "status")["outbox"], {"accepted": 1, "ready": 1})
        self.run_cli([], failed=True)
        self.assertEqual(len(self.calls("ar")), 1)
        self.configure()
        self.assertEqual(self.run_cli([reply("ar")])["outbox"], {"accepted": 2})
        self.assertEqual({p["n"] for p in self.calls("ar")}, {"61", "71"})

    def test_mismatched_computer_cannot_acknowledge_result(self):
        self.run_cli(register())
        self.add(n=61)
        self.run_cli([reply("ar", g="f" * 32)], failed=True)
        self.assertEqual(self.run_cli([])["outbox"], {"unknown": 1})
        self.assertEqual(len(self.calls("ar")), 1)

    def test_registration_journals_only_server_confirmed_guid(self):
        self.configure("")
        self.run_cli([{"t": "uc", "after": True}], "register", failed=True)
        self.assertNotIn("computer_guid", self.config.read_text())
        self.run_cli([register()[0], reply("po", 3)], "register", failed=True)
        self.assertIn(f'computer_guid = "{GUID}"', self.config.read_text())
        self.assertEqual(json.loads((self.data / "state.json").read_text())["guid"], GUID)
        self.run_cli([reply("po"), reply("po")], "register")
        self.run_cli([], "register")
        self.assertFalse(self.calls("ga"))
        self.config.write_text(self.config.read_text().replace(GUID, "D" * 32))
        self.assertIn("computer_guid", self.run_cli([], "sync", failed=True)["error"])

    def checkpoint(self, p, step, name="resume", damaged=False, payload=None):
        folder = self.root / "prpcf" / f"M{p}-3"
        folder.mkdir(parents=True, exist_ok=True)
        body = f"ECM-PRPCF/1 M{p} base=3 {name}\n".encode()
        if name in ("resume", "backup"):
            body += struct.pack("<II", step, 0)
        body += payload if payload is not None else (3).to_bytes((p + 7) // 8, "little")
        crc = 0xffffffff
        for ch in body:
            crc ^= ch
            for _ in range(8):
                crc = (crc >> 1) ^ (0x82f63b78 if crc & 1 else 0)
        (folder / name).write_bytes(body + struct.pack("<I", crc ^ 0xffffffff ^ int(damaged)))

    def age_reports(self, seconds):
        journal = self.data / "state.json"
        data = json.loads(journal.read_text())
        for job in data["jobs"].values():
            job["checked"] -= seconds
        journal.write_text(json.dumps(data))

    def write_log(self, rows):
        (self.root / "ecm.log").write_text("".join(
            f"[Worker #{w}] [12:00:00] prp_progress: iter=14/66 iter_per_s={speed:.3f} "
            f"elapsed={elapsed:.3f} ETA=25.000 batch={width} p={p} lane_iter={pos}\n"
            for w, speed, elapsed, width, p, pos in rows))

    def test_prp_sampling_refills_then_uses_worker_speed(self):
        self.configure("work_preference=160\nmax_assignments=2\nprp_checkin_minutes=10")
        first = reply("ga", k=AID, w=150, A=1, b=2, n=29, c=-1, kf="233")
        second = reply("ga", k=OTHER, w=150, A=1, b=2, n=37, c=-1, kf="223")
        state = self.run_cli(register()+[first, reply("ap")])
        self.assertEqual(state["workers"][0]["status"], "prp_sampling")
        self.assertEqual(self.calls("ap")[-1]["e"], str(7*86400))
        self.run_cli([])
        self.checkpoint(29, 9)
        self.write_log([(1, 1, 10, 1, 29, 9), (2, 500, 20, 1, 29, 18)])
        self.age_reports(310)
        state = self.run_cli([reply("ap"), second, reply("ap")])
        self.assertEqual(state["workers"][0]["status"], "assignment_limit")
        a, b = state["jobs"]
        self.assertEqual((a["iterations"], a["rate_source"], a["eta"]), (9, "batch_log", 20))
        self.assertEqual(b["rate_source"], "worker")
        self.assertGreater(b["eta"], a["eta"])
        self.assertEqual(b["eta"], b["remaining"] + a["eta"])
        self.assertEqual(self.calls("ap")[-2]["d"], "600")
        self.assertEqual(self.calls("ap")[-2]["e"], "20")
        self.assertEqual(self.calls("ap")[-1]["e"], str(b["eta"]))
        self.assertEqual(len(self.calls("ga")), 2)
        (self.root / "ecm.log").unlink()
        state = self.run_cli([])
        self.assertEqual(state["jobs"][0]["rate_source"], "worker")
        self.age_reports(610)
        state = self.run_cli([reply("ap"), reply("ap")])
        self.assertEqual(self.calls("ap")[-2]["d"], "3600")
        self.assertEqual(state["jobs"][0]["reported_iterations"], 9)
        self.checkpoint(29, 11)
        self.age_reports(610)
        self.run_cli([reply("ap")])
        self.assertEqual(self.calls("ap")[-1]["d"], "600")

    def test_prp_parallel_eta_uses_validated_progress_and_lane_slope(self):
        self.configure("work_preference=160\nmax_assignments=4")
        self.queue.write_text(f'PRP={AID},1,2,29,-1,99,0,"233"\nPRP={OTHER},1,2,37,-1,99,0,"223"\n')
        self.checkpoint(29, 7)
        self.checkpoint(37, 9)
        self.write_log([(1, 100, 10, 2, 29, 5), (1, 100, 10, 2, 37, 7),
                        (1, 100, 20, 2, 29, 15), (1, 100, 20, 2, 37, 27)])
        args = ("progress", "--worker", "1", "--include-existing", "prpcf")
        state = self.run_cli(register()+[reply("ap"), reply("ap")], *args)
        a, b = state["jobs"]
        self.assertEqual((a["rate_source"], a["iter_per_s"], a["iterations"], a["eta"]), ("lane_log", 1, 7, 22))
        self.assertEqual((b["iter_per_s"], b["iterations"], b["eta"]), (2, 9, 14))
        self.assertEqual(state["workers"][0]["prp_seconds"], 22)
        self.assertEqual(state["workers"][0]["status"], "ready")
        self.assertAlmostEqual(float(self.calls("ap")[0]["p"]), 100*7/29, places=5)
        self.assertEqual([r["e"] for r in self.calls("ap")], ["22", "14"])
        self.run_cli([reply("ga", 40)])

    def test_prp_individual_rates_are_not_divided_by_width(self):
        self.configure("work_preference=160\nauto_fetch=false\n[stage1]\nntt_max_batch_pm1=2")
        self.queue.write_text(f'PRP={AID},1,2,29,-1,99,0,"233"\nPRP={OTHER},1,2,37,-1,99,0,"223"\n')
        self.checkpoint(29, 7)
        self.checkpoint(37, 9)
        (self.root / "ecm.log").write_text(
            "[Worker #1] prp_progress: iter=7/29 iter_per_s=1 elapsed=10 ETA=22 batch=2 p=29 lane=1 throughput=3\n"
            "[Worker #1] prp_progress: iter=9/37 iter_per_s=2 elapsed=10 ETA=14 batch=2 p=37 lane=2 throughput=3\n"
            "[Worker #1] prp_progress: iter=16/66 iter_per_s=3 elapsed=11 ETA=22 batch=2 p=29 lane=1 throughput=3\n")
        state = self.run_cli(register()+[reply("ap"), reply("ap")], "progress", "--worker", "1",
                             "--include-existing", "prpcf")
        self.assertEqual([(j["iter_per_s"], j["eta"]) for j in state["jobs"]], [(1, 22), (2, 14)])
        self.assertEqual(state["workers"][0]["prp_seconds"], 22)

    def test_prepare_scales_test_only_and_uses_live_bit_progress(self):
        self.configure("work_preference=160\nauto_fetch=false\n[stage1]\nprp_cf_power=2")
        self.queue.write_text(f'PRP={AID},1,2,29,-1,99,0,"233,1103"\n')
        self.checkpoint(29, 29)
        stamp = int(time.time())
        log = self.root / "ecm.log"
        # Same modulus, old factor list. Keep setup at 3s, scale the 7s test
        # by the 17 remaining bits, and do not reuse the old "complete" state.
        log.write_text("[Worker #1] prp_proof: phase=complete done=8/8 p=29 power=2 batch=1 elapsed=5 "
                       f"ETA=0 backend=cpu prep=10 fold=20 at={stamp-15} factor_bits=8 test=7\n")
        state = self.run_cli(register()+[reply("ap")], "progress", "--worker", "1", "--include-existing", "prpcf")
        j = state["jobs"][0]
        self.assertEqual(j["factor_bits"], (233 * 1103 - 1).bit_length())
        self.assertEqual((j["prepare_ms"], j["proof_seconds"], j["eta"]), (20000, 45, 45))
        with log.open("a") as out:
            out.write("[Worker #1] prp_proof: phase=prepare done=12/18 p=29 power=2 batch=1 elapsed=13 "
                      f"ETA=-1 backend=cpu prep=0 fold=0 at={stamp} factor_bits=18 test=0 prep_eta=4\n")
        j = self.run_cli([])["jobs"][0]
        self.assertEqual((j["proof_phase"], j["proof_done"], j["proof_total"]), ("prepare", 12, 18))
        self.assertEqual((j["prepare_ms"], j["proof_seconds"], j["eta"]), (4000, 29, 29))

    def test_prepare_prefers_matching_batch_and_chain_history(self):
        self.configure("work_preference=160\nauto_fetch=false\n[stage1]\nprp_cf_power=2\nntt_max_batch_pm1=2")
        self.queue.write_text(f'PRP={AID},1,2,29,-1,99,0,"233"\n')
        self.checkpoint(29,9)
        self.write_log([(1,2,10,2,29,9)])
        stamp = int(time.time())
        with (self.root/"ecm.log").open("a") as log:
            for age, batch, chain, prep in [(50,2,1,3), (40,1,1,8), (30,2,0,15)]:
                log.write(f"[Worker #1] prp_proof: phase=complete done=8/8 p=29 power=2 batch={batch} elapsed=5 "
                          f"ETA=0 backend=cpu prep={prep} fold=20 at={stamp-age} factor_bits=8 test=1 prep_eta=-1 chain={chain}\n")
        state = self.run_cli(register()+[reply("ap")], "progress", "--worker", "1", "--include-existing","prpcf")
        self.assertEqual((state["jobs"][0]["prepare_ms"],state["jobs"][0]["proof_seconds"]), (3000,28))
        self.checkpoint(29,29)
        with (self.root/"ecm.log").open("a") as log:
            log.write("[Worker #1] prp_proof: phase=prepare done=0/8 p=29 power=2 batch=2 elapsed=0 "
                      f"ETA=-1 backend=pending prep=0 fold=0 at={stamp} factor_bits=8 test=0 prep_eta=-1 chain=0\n")
        j = self.run_cli([])["jobs"][0]
        self.assertEqual((j["prepare_ms"],j["proof_seconds"]), (15000,40))

    def proof_progress(self, phase, done, total, eta, *, p=29, power=2, age=0, worker=1, elapsed=10, fold=0, batch=1):
        with (self.root / "ecm.log").open("a") as log:
            log.write(f"[Worker #{worker}] prp_proof: phase={phase} done={done}/{total} p={p} power={power} "
                      f"batch={batch} elapsed={elapsed} ETA={eta} backend=cpu prep=2 fold={fold} at={int(time.time())-age}\n")

    def test_resumed_proof_uses_live_suffix_and_full_verification(self):
        self.configure("work_preference=160\nauto_fetch=false\n[stage1]\nprp_cf_power=2")
        self.queue.write_text(f'PRP={AID},1,2,29,-1,99,0,"233"\n')
        self.checkpoint(29, 29)
        now = int(time.time())
        (self.root / "ecm.log").write_text(
            "[Worker #1] prp_proof: phase=complete done=8/8 p=29 power=2 batch=1 elapsed=12 "
            f"ETA=0 backend=cpu prep=2 fold=150 at={now-2} factor_bits=8 test=1 prep_eta=-1 chain=0\n"
            "[Worker #1] prp_proof: phase=complete done=8/8 p=29 power=2 batch=1 elapsed=4 "
            f"ETA=0 backend=cpu prep=2 fold=1 at={now-1} factor_bits=8 test=1 prep_eta=-1 chain=0 "
            "resumed=2 level=0/2 level_done=0/0 fold_eta=-1\n"
            "[Worker #1] prp_proof: phase=fold done=3/5 p=29 power=2 batch=1 elapsed=4 "
            f"ETA=-1 backend=cpu prep=2 fold=0 at={now} factor_bits=8 test=1 prep_eta=-1 chain=0 "
            "resumed=1 level=2/2 level_done=1/3 fold_eta=8\n")
        job = self.run_cli(register()+[reply("ap")], "progress", "--worker", "1",
                           "--include-existing", "prpcf")["jobs"][0]
        self.assertEqual((job["proof_level"],job["proof_power"],job["resumed_levels"]), (2,2,1))
        self.assertEqual((job["level_done"],job["level_total"],job["proof_seconds"]), (1,3,20))
        self.assertEqual(self.calls("ap")[-1]["e"], "20")

    def test_proof_progress_controls_refill_and_checkin(self):
        self.configure("work_preference=160\nmax_assignments=2\nwork_cache_hours=1\nprp_checkin_minutes=5\n"
                       "[stage1]\nprp_cf_power=2")
        self.queue.write_text(f'PRP={AID},1,2,29,-1,99,0,"233"\n')
        self.checkpoint(29, 29)
        self.write_log([(1, 1, 29, 1, 29, 29)])
        self.proof_progress("fold", 1, 5, 4120)
        self.proof_progress("fold", 2, 5, 42, worker=2)
        self.proof_progress("fold", 2, 5, 42, power=3)
        self.proof_progress("verify", 2, 8, 42, age=9000)
        args = ("progress", "--worker", "1", "--include-existing", "prpcf")
        state = self.run_cli(register()+[reply("ap")], *args)
        job = state["jobs"][0]
        self.assertEqual(job["eta"], 4120)
        self.assertEqual((job["proof_phase"], job["proof_done"], job["proof_total"]), ("fold", 1, 5))
        self.assertEqual(state["workers"][0]["status"], "cache")
        self.assertEqual(float(self.calls("ap")[-1]["p"]), 99.9999)
        self.proof_progress("fold", 2, 5, 2500)
        self.age_reports(310)
        state = self.run_cli([reply("ap")])
        self.assertEqual(self.calls("ap")[-1]["e"], "2500")
        self.assertEqual(self.calls("ap")[-1]["d"], "300")
        self.assertEqual(state["workers"][0]["status"], "cache")
        self.assertFalse(self.calls("ga"))
        self.proof_progress("verify", 3, 8, 30, fold=50)
        self.age_reports(310)
        state = self.run_cli([reply("ap"), reply("ga", k=OTHER, w=150, A=1, b=2, n=37, c=-1, kf="223"), reply("ap")])
        self.assertEqual(self.calls("ap")[-2]["e"], "30")
        self.assertEqual(state["workers"][0]["status"], "assignment_limit")
        self.assertEqual(len(self.calls("ga")), 1)
        self.assertEqual(state["jobs"][1]["eta"], state["jobs"][1]["remaining"] + 30)

    def test_parallel_proofs_have_separate_progress_and_shared_finish_time(self):
        self.configure("work_preference=160\nauto_fetch=false\n[stage1]\nprp_cf_power=2\nntt_max_batch_pm1=2")
        self.queue.write_text(f'PRP={AID},1,2,29,-1,99,0,"233"\nPRP={OTHER},1,2,37,-1,99,0,"223"\n')
        self.checkpoint(29, 29)
        self.checkpoint(37, 37)
        self.proof_progress("fold", 2, 5, 400, batch=2)
        self.proof_progress("verify", 7, 10, 20, p=37, batch=2)
        state = self.run_cli(register()+[reply("ap"), reply("ap")], "progress", "--worker", "1",
                             "--include-existing", "prpcf")
        self.assertEqual([(j["proof_phase"], j["eta"]) for j in state["jobs"]], [("fold", 400), ("verify", 20)])
        self.assertEqual(state["workers"][0]["prp_seconds"], 400)
        self.assertEqual([x["e"] for x in self.calls("ap")], ["400", "20"])

    def test_proof_history_survives_log_rotation_and_rejects_incompatible_power(self):
        self.configure("work_preference=160\nauto_fetch=false\n[stage1]\nprp_cf_power=2")
        self.queue.write_text(f'PRP={AID},1,2,29,-1,99,0,"233"\n')
        self.checkpoint(29, 9)
        self.write_log([(1, 1, 10, 1, 29, 9)])
        self.proof_progress("complete", 8, 8, 0, elapsed=12, fold=150)
        args = ("progress", "--worker", "1", "--include-existing", "prpcf")
        state = self.run_cli(register()+[reply("ap")], *args)
        self.assertEqual(state["jobs"][0]["proof_seconds"], 164)
        self.assertEqual(state["jobs"][0]["remaining"], 184)
        self.assertNotIn("proof_phase", state["jobs"][0])
        (self.root / "ecm.log").unlink()
        self.assertEqual(self.run_cli([])["workers"][0]["prp_seconds"], 184)
        self.config.write_text(self.config.read_text().replace("prp_cf_power=2", "prp_cf_power=3"))
        self.assertEqual(self.run_cli([])["jobs"][0]["remaining"], 20)

    def test_proof_cold_and_stale_do_not_invent_one_minute(self):
        self.configure("work_preference=160\nmax_assignments=3\n[stage1]\nprp_cf_power=2")
        self.queue.write_text(f'PRP={AID},1,2,29,-1,99,0,"233"\n')
        self.checkpoint(29, 29)
        self.proof_progress("fold", 4, 5, 12, age=3601)
        self.proof_progress("fold", 8, 5, 12)
        self.proof_progress("fold", 1, 5, "nan")
        args = ("progress", "--worker", "1", "--include-existing", "prpcf")
        state = self.run_cli(register()+[reply("ap")], *args)
        self.assertEqual(state["jobs"][0]["eta"], 0)
        self.assertEqual(state["workers"][0]["status"], "prp_sampling")
        self.assertEqual(self.calls("ap")[0]["e"], str(7 * 86400))
        self.assertFalse(self.calls("ga"))

    def test_prp_frontier_fallback_and_monotone_reports(self):
        self.configure("work_preference=160\nmax_assignments=3")
        self.queue.write_text(f'PRP={AID},1,2,29,-1,99,0,"233"\n')
        self.checkpoint(29, 3)
        folder = self.root / "prpcf" / "M29-3"
        t = int(time.time())
        os.utime(folder / "resume", (t - 4000, t - 4000))
        for i in [4, 8, 12, 19]:
            name = f"X-{i}.bin"
            self.checkpoint(29, i, name, damaged=i == 12)
            stamp = t - 32 + i
            os.utime(folder / name, (stamp, stamp))
        args = ("progress", "--worker", "1", "--include-existing", "prpcf")
        state = self.run_cli(register()+[reply("ap")], *args)
        job = state["jobs"][0]
        self.assertEqual((job["rate_source"], job["iterations"], job["eta"]), ("checkpoint", 8, 21))
        self.age_reports(4000)
        (folder/"X-8.bin").unlink()
        state = self.run_cli([])
        self.assertIn("regressed", state["jobs"][0]["error"])
        self.assertEqual(state["jobs"][0]["iterations"], 8)
        self.assertEqual(state["workers"][0]["status"], "review")
        self.assertEqual(len(self.calls("ap")), 1)
        self.checkpoint(29, 12, "X-12.bin")
        self.checkpoint(29, 8, "X-8.bin")
        self.assertEqual(self.run_cli([reply("ap")], *args)["jobs"][0]["iterations"], 12)

    def test_prp_compact_cache_requires_matching_verified_fold(self):
        self.configure("work_preference=160\nauto_fetch=false\n[stage1]\nprp_cf_power=2")
        self.queue.write_text(f'PRP={AID},1,2,29,-1,99,0,"233"\n')
        args = ("progress", "--worker", "1", "--include-existing", "prpcf")
        self.checkpoint(29, 29, "X-29.bin")
        self.assertEqual(self.run_cli(register()+[reply("ap")], *args)["jobs"][0]["iterations"], 0)
        for residue, damaged, expected in [(3, True, 0), (4, False, 0), (3, False, 29)]:
            self.checkpoint(29, 29, "fold-2", damaged, residue.to_bytes(4, "little") * 5)
            self.age_reports(4000)
            self.assertEqual(self.run_cli([reply("ap")], *args)["jobs"][0]["iterations"], expected)

    def test_prp_count_only_and_stale_timing(self):
        self.configure("work_preference=160\nmax_assignments=2\nwork_cache_hours=0")
        self.queue.write_text(f'PRP={AID},1,2,29,-1,99,0,"233"\n')
        self.write_log([(1, 2, 10, 1, 29, 10)])
        stale = int(time.time()) - 8*86400
        for step, name in [(10, "resume"), (6, "backup")]:
            self.checkpoint(29, step, name)
            os.utime(self.root/"prpcf"/"M29-3"/name, (stale + step, stale + step))
        os.utime(self.root/"ecm.log", (stale, stale))
        state = self.run_cli(register()+[reply("ga", k=OTHER, w=150, A=1, b=2, n=37, c=-1, kf="223"), reply("ap")])
        self.assertEqual(state["workers"][0]["status"], "assignment_limit")
        self.assertEqual(state["jobs"][0]["eta"], 0)
        self.assertEqual(len(self.calls("ga")), 1)
        self.run_cli([])

    def test_unknown_duration_explains_other_work_without_refilling(self):
        self.configure("work_preference=160\nmax_assignments=3")
        self.queue.write_text("ECM2=1,2,127,-1,50000,5000000,4\n")
        worker = self.run_cli(register())["workers"][0]
        self.assertEqual((worker["status"], worker["timing_wait"]), ("unknown_duration", "stage1_rate"))
        self.queue.write_text("unsupported task\n")
        self.assertEqual(self.run_cli([])["workers"][0]["timing_wait"], "other_work")
        self.assertFalse(self.calls("ga"))

    def test_prp_cache_pauses_at_hours_then_restarts_below_half(self):
        self.configure("work_preference=160\nwork_cache_hours=1\nmax_assignments=3")
        self.queue.write_text(f'PRP={AID},1,2,29,-1,99,0,"233"\n')
        self.checkpoint(29, 5)
        self.write_log([(1, 0.005, 10, 1, 29, 8)])
        self.assertEqual(self.run_cli(register())["workers"][0]["status"], "cache")
        self.checkpoint(29, 16)
        self.assertEqual(self.run_cli([])["workers"][0]["status"], "cache")
        self.checkpoint(29, 25)
        self.assertEqual(self.run_cli([reply("ga", 40)])["workers"][0]["status"], "no_work")

    def test_manual_fetch_and_progress_never_submit(self):
        self.configure("work_preference=160\nmin_exponent=20\nmax_exponent=40\nmax_assignments=2")
        old = f'PRP={AID.upper()},1,2,29,-1,99,0,"233"'
        self.queue.write_text(old + "\n")
        self.checkpoint(29, 17, damaged=True)
        self.checkpoint(29, 12, name="backup")
        self.run_cli(register(), "register")
        self.add(n=29, status="F", stage=1, factors=["233"])
        self.run_cli([], "progress", "--worker", "1")
        self.assertFalse(self.calls("ap"))
        new = reply("ga", k=OTHER, w=150, A=1, b=2, n=37, c=-1, kf="223")
        self.run_cli([new, reply("ap")], "fetch", "--worker", "1")
        self.assertEqual(self.queue.read_text().count(old), 1)
        self.run_cli([], "fetch", "--worker", "1", failed=True)
        args = ("progress", "--worker", "1", "--include-existing", "prpcf")
        self.run_cli([reply("ap", 40)], *args, failed=True)
        self.assertEqual(len(self.run_cli([], "status")["jobs"]), 1)
        state = self.run_cli([reply("ap")], *args)
        self.assertEqual(len(state["jobs"]), 2)
        self.assertEqual(self.calls("ap")[-1]["k"], AID.upper())
        self.assertAlmostEqual(float(self.calls("ap")[-1]["p"]), 100 * 12 / 29, places=5)
        self.run_cli([], *args)
        prior = reply("ga", k=AID, w=150, A=1, b=2, n=29, c=-1, kf="233", sf=99)
        remote = self.run_cli([reply("ga", a=2), prior, new], "assignments", "--worker", "1")
        self.assertTrue(all(job["tracked"] for job in remote["remote"]))
        self.assertEqual([call.get("a") for call in self.calls("ga")], [None, "0", "1", "2"])
        self.assertFalse(self.calls("ar"))
        self.assertEqual(self.queue.read_text().count(old), 1)

    def test_corrupt_checkpoint_never_reports_zero(self):
        self.configure("work_preference=160")
        self.queue.write_text(f'PRP={AID},1,2,29,-1,99,0,"233"\n')
        self.checkpoint(29, 12, damaged=True)
        self.run_cli(register(), "register")
        error = self.run_cli([], "progress", "--worker", "1", "--include-existing", "prpcf", failed=True)
        self.assertIn("checkpoint", error["error"])
        self.assertFalse(self.calls("ap"))

    def test_invalid_parameter_diagnostic_hides_identity(self):
        bad = reply("uc", 7)
        bad["body"] = bad["body"].replace("ERROR", "Invalid field u for Fixture, Mock")
        error = self.run_cli([bad], "run", "--interval", "1", failed=True)["error"]
        self.assertIn("Invalid field u", error)
        self.assertNotIn("Fixture", error)
        self.assertNotIn("Mock", error)
        self.assertNotIn("computer_guid", self.config.read_text())

    def test_access_denied_stops_runner(self):
        denied = reply("uc", 9)
        denied["body"] = denied["body"].replace("=ERROR", "=Client not enabled for Fixture")
        status = self.run_cli([denied], "run", "--interval", "1", failed=True)
        self.assertIn("access denied", status["error"])
        self.assertIn("Client not enabled", status["error"])
        self.assertNotIn("Fixture", status["error"])
        self.assertNotIn("computer_guid", self.config.read_text())
        self.assertEqual(len(self.calls()), 1)

    def test_known_unsent_and_explicit_busy_are_retryable(self):
        self.run_cli(register())
        self.add(n=61)
        for response in [{"t": "ar", "before": True}, {"t": "ar", "tls": True}, reply("ar", 3)]:
            self.run_cli([response], failed=True)
            self.assertEqual(self.run_cli([], "status")["outbox"], {"ready": 1})
        self.run_cli([reply("ar")])
        self.run_cli([])
        self.assertEqual(len(self.calls("ar")), 4)
        self.assertEqual(len({item["m"] for item in self.calls("ar")}), 1)

    def test_stale_registration_refreshes_same_guid(self):
        self.run_cli(register())
        self.add(n=71)
        self.run_cli([reply("ar", 32)], failed=True)
        state = self.run_cli(register() + [reply("ar")])
        self.assertEqual(self.calls("uc")[-1]["g"], GUID)
        self.assertEqual(state["outbox"], {"accepted": 1})

    def test_retry_denied_prpcf_rechecks_live_assignment_and_only_sends_one(self):
        self.configure("work_preference=160\nmax_assignments=2")
        first = reply("ga", k=AID, w=150, A=1, b=2, n=29, c=-1, kf="233")
        state = self.run_cli(register()+[first, reply("ap")])
        self.assertEqual(state["jobs"][0]["in_queue"], 1)
        (self.root / "worktodo.finished.txt").write_text(self.queue.read_text())
        self.queue.write_text("")
        _, content = self.make_proof(aid=AID.upper(), program={"name": "ECM-ELF", "version": "0.98.0"})
        denied = reply("ar", 7)
        denied["body"] = denied["body"].replace("=ERROR", "=Invalid parameter gbz for " + AID.upper())
        problem = self.run_cli([denied], failed=True)
        self.assertIn("gbz", problem["error"])
        self.assertNotIn(AID.upper(), problem["error"])
        state = self.run_cli([])
        self.assertEqual(state["workers"][0]["status"], "review")
        self.assertEqual(state["jobs"][0]["in_queue"], 0)
        # Simulate a journal created before proof upload was introduced.
        journal = self.data / "state.json"
        data = json.loads(journal.read_text())
        record, = data["outbox"].values()
        del record["proof"]
        journal.write_text(json.dumps(data))
        args = ("retry-prp", "--worker", "1", "--exponent", "29")
        self.run_cli([], *args[:-1], "37", failed=True)
        self.run_cli([reply("ga", a=0)], *args, failed=True)
        wrong = reply("ga", k=AID, w=150, A=1, b=2, n=37, c=-1, kf="223")
        self.run_cli([reply("ga", a=1), wrong], *args, failed=True)
        self.assertEqual(len(self.calls("ar")), 1)
        self.add(n=61)
        state = self.run_cli([reply("ga", a=1), first, reply("ar")], *args, "--fft-length", "393216")
        self.assertFalse(state["jobs"])
        self.assertEqual(state["outbox"], {"accepted": 1})
        self.assertEqual(state["proofs"][0]["state"], "queued")
        self.assertEqual([q["gbz"] for q in self.calls("ar")], ["1", "1"])
        old, repaired = self.calls("ar")
        self.assertNotIn("fftlen", old)
        self.assertEqual(repaired["fftlen"], "393216")
        self.assertEqual(json.loads(repaired["m"]), {**json.loads(old["m"]), "fft-length": 393216})
        self.assertNotIn("fft-length", json.loads(next(iter(json.loads(journal.read_text())["outbox"].values()))["payload"]))
        self.run_cli([], *args, failed=True)
        self.run_cli([self.need({"0": len(content)-1}), self.proof_reply("proof_chunk", FileUploaded=1)], "proofs")
        self.assertEqual(len(self.calls("ar")), 2)
        self.assertEqual((self.root/"last-chunk.bin").read_bytes(), content)

    def test_rejected_result_is_not_replayed(self):
        self.run_cli(register())
        self.add(n=73)
        self.run_cli([reply("ar", 47)], failed=True)
        self.assertEqual(self.run_cli([])["outbox"], {"denied": 1})
        self.assertEqual(len(self.calls("ar")), 1)

    def test_http_faults_never_imply_a_receipt(self):
        self.run_cli(register())
        bad = [
            {"t": "ar", "after": True},
            {"t": "ar", "send_timeout": True},
            {**reply("ar"), "read_error": True},
            {"t": "ar", "status": 302, "body": reply("ar")["body"]},
            {"t": "ar", "status": 503},
            {"t": "ar", "status": 200, "body": "<html>failure</html>"},
            {"t": "ar", "status": 200, "body": "pnErrorResult=0\npnErrorDetail=SUCCESS\n"},
            {"t": "ar", "status": 200, "body": "pnErrorResult=0\n" + reply("ar")["body"]},
            {"t": "ar", "status": 200, "body": reply("ar")["body"] + "pnErrorResult=9\n"},
            {"t": "ar", "status": 200, "body": "x" * 65537},
        ]
        for i, response in enumerate(bad):
            self.add(n=101 + i)
            failed = self.run_cli([response], failed=True)
            self.assertNotIn("v5server", failed["error"])
            self.assertNotIn("Fixture", failed["error"])
        self.run_cli([])
        state = self.run_cli([reply("ga", a=0)], "recover")
        self.assertEqual(state["outbox"], {"unknown": len(bad)})
        self.assertEqual(len(self.calls("ar")), len(bad))

    def test_legacy_end_marker_and_multiline_notice(self):
        script = register()
        script[0]["body"] = script[0]["body"].replace("SUCCESS", "SUCCESS\rnotice").replace("==END==", "=END=")
        self.assertEqual(self.run_cli(script)["mode"], "https")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--worker-exe", type=Path, help="CPU worker for the offline native proof test")
    args, remaining = parser.parse_known_args()
    WORKER_EXE = args.worker_exe.resolve(strict=True) if args.worker_exe else None
    FIXTURE = args.fixture.resolve(strict=True)
    unittest.main(argv=[__file__, *remaining])
