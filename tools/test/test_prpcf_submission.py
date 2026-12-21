"""Offline PRP submission tests. Never import AutoPrimeNet or execute its networking code."""
import argparse
import ast
from collections import deque
import hashlib
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
AID = "AB" * 16


def upstream(source):
    # Compile only definitions, stopping before notifications and before transport.
    # Fail closed if the upstream boundaries move. No registration, I/O or live GUID.
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    defs = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    parse = defs["parse_result"]
    report = defs["report_result"]
    stop = next(i for i, n in enumerate(parse.body) if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "no_report" for t in n.targets))
    parse.body = parse.body[:stop] + [ast.parse("return ar, message, assignment, result_type").body[0]]
    stop = next(i for i, n in enumerate(report.body) if isinstance(n, ast.Assign)
                and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                and n.value.func.id == "send_request")
    report.body = report.body[:stop] + [ast.parse("return params").body[0]]
    selected = [defs[key] for key in ("PRIMENET_AR", "PRIMENET_WORK_TYPE", "Assignment",
                                      "exponent_to_str", "assignment_to_str", "parse_result", "report_result")]
    module = ast.Module(body=selected, type_ignores=[])
    blocked = {"send_request", "requests", "socket", "send_msg", "open", "threading", "subprocess"}
    for node in ast.walk(module):
        if isinstance(node, (ast.Import, ast.ImportFrom)) or isinstance(node, ast.Name) and node.id in blocked:
            raise ValueError("AutoPrimeNet offline test boundary changed")
    scope = dict(json=json, JSONDecodeError=json.JSONDecodeError, deque=deque, SCRIPT={},
                 SEC=SimpleNamespace(Internals="Internals"), get_guid=lambda _: "offline",
                 PRIMENET_V5_BASE_PARAMS={})
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), scope)
    config = SimpleNamespace(set=lambda *args: None)
    args = SimpleNamespace(user_id="", computer_id="", debug=False)
    log = logging.getLogger("offline")
    log.propagate = False
    log.addHandler(logging.NullHandler())

    def decode(line):
        parsed = scope["parse_result"](config, args, log, "", 0, "offline.jsonl", line)
        if parsed is None:
            return None
        return scope["report_result"](config, args, log, *parsed, [])
    return decode


def verify(line, decode, artifact):
    assert line.startswith("{") and "\n" not in line
    row = json.loads(line)
    p = row["exponent"]
    assert row["worktype"] == "PRP-3" and row["status"] in {"P", "C"}
    assert row["program"]["name"] == "ECM-ELF" and row["program"]["version"]
    assert re.fullmatch(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d", row["timestamp"])
    assert not {"cert", "cache-hit", "cofactor-bits", "squarings", "imported"} & row.keys()
    known = row.get("known-factors", [])
    assert all(isinstance(f, str) and f.isdecimal() for f in known)
    params = decode(line)
    assert params["fftlen"] == row["fft-length"] >= 0
    assert params["r"] == (150 if row["status"] == "C" else 151)
    assert params["k"] == row.get("aid", 0) and params["n"] == p
    assert (params["A"], params["b"], params["c"], params["base"]) == (1, 2, -1, "3")
    assert params.get("nkf", 0) == len(known)
    if row["status"] == "C":
        assert params["rt"] == (5 if known else 1)
        assert params["rd"] == row["res64"] == row["res2048"][-16:]
        assert re.fullmatch("[0-9A-F]{512}", row["res2048"])
    else:
        assert "rd" not in params and "rt" not in params
    if "proof" in row:
        proof = row["proof"]
        assert set(proof) == {"version", "hashsize", "md5", "power"}
        assert (proof["version"], proof["hashsize"]) == (2, 64)
        assert params["pp"] == proof["power"] > 0
        data = artifact.read_bytes()
        assert params["ph"] == proof["md5"] == hashlib.md5(data).hexdigest()
        target = "/".join([f"M{p}", *known])
        assert data.startswith(f"PRP PROOF\nVERSION=2\nHASHSIZE=64\nPOWER={proof['power']}\nNUMBER={target}\n".encode())
    else:
        assert "pp" not in params and "ph" not in params
    return row


def exercise(exe, root, decode, reference, cache):
    def run(work, ok=True):
        proc = subprocess.run([exe, "stage1", "--config", work / "ecm.toml", "--worker", "2"],
                              cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        with (work / "stage1.log").open("ab") as log:
            log.write(proc.stdout)
        assert (proc.returncode == 0) == ok, proc.stdout[-1200:]
        return proc.stdout

    def setup(name, line, power=2, proof=True):
        work = root / name
        work.mkdir()
        (work / "worktodo.txt").write_text("[Worker #2]\n" + line + "\n")
        (work / "ecm.toml").write_text(f'''config_version=4
[shared]
worktodo_file="worktodo.txt"
finished_file="finish/finished.txt"
user="offline"
computer="test"
log_file=""
[stage1]
prp_cf_auto=false
prp_cf_output="./prpcf"
hardware="cpu"
stage1_submission_file="published/results.json.txt"
prp_cf_power={power}
prp_cf_proof={str(proof).lower()}
prp_cf_cert=true
[worker.2]
prp_cf_auto=true
computer="worker-2"
''')
        return work

    dest = "published/results.json.txt"
    work = setup("composite", f'PRP={AID},1,2,29,-1,99,0,"233"')
    queue = work / "worktodo.txt"
    before = queue.read_bytes()
    # Force a failure before publication, then one after publication and before retirement.
    for name in ("published", "finish"):
        (work / name).write_text("blocked")
    run(work, False)
    assert queue.read_bytes() == before and (work / "worktodo.txt.stage1_completed_worker2").is_file()
    (work / "published").rename(work / "published.blocked")
    run(work, False)
    assert queue.read_bytes() == before
    frozen = (work / dest).read_bytes()
    (work / "finish").rename(work / "finish.blocked")
    run(work)
    assert (work / dest).read_bytes() == frozen and "PRP=" not in queue.read_text()
    line, = frozen.decode().splitlines()
    artifact, = work.glob("prpcf/*/M29.proof")
    result = verify(line, decode, artifact)
    assert result["aid"] == AID and result["known-factors"] == ["233"] and result["status"] == "C"
    assert result["user"] == "offline" and result["computer"] == "worker-2"
    assert artifact.with_suffix(".cert").is_file()
    for key in ("res64", "residue-type"):
        damaged = dict(result)
        del damaged[key]
        assert decode(json.dumps(damaged)) is None
    del result["proof"]["md5"]
    assert decode(json.dumps(result)) is None

    work = setup("prime", 'PRPDC=N/A,1,2,29,-1,99,0,3,5,"233,1103"')
    run(work)
    line, = (work / dest).read_text().splitlines()
    artifact, = work.glob("prpcf/*/M29.proof")
    result = verify(line, decode, artifact)
    assert "aid" not in result and result["status"] == "P" and result["known-factors"] == ["233", "1103"]
    work = setup("plain", "PRP=1,2,29,-1", proof=False)
    run(work)
    line, = (work / dest).read_text().splitlines()
    result = verify(line, decode, None)
    assert "proof" not in result and "known-factors" not in result and result["residue-type"] == 1
    print("Offline PRP-3 C/P, PRPDC, Type 1/5, identity, proof, rejection and retry checks passed")

    if reference:
        work = setup("reference", f'PRP={AID},1,2,1310723,-1,99,0,"2621447"', power=5)
        target = work / "prpcf/M1310723-3"
        target.mkdir(parents=True)
        for filename in ("X-1310723.bin", "fold-5"):
            shutil.copyfile(cache / filename, target / filename)
        run(work)
        line, = (work / dest).read_text().splitlines()
        artifact, = work.glob("prpcf/*/M1310723.proof")
        row = verify(line, decode, artifact)
        ref, = [r for r in map(json.loads, (reference / "results.json.txt").read_text().splitlines())
                if r["exponent"] == 1310723 and r["worktype"] == "PRP-3"]
        for key in ("exponent", "worktype", "status", "res64", "res2048", "residue-type", "known-factors", "proof"):
            assert row[key] == ref[key], key
        assert artifact.read_bytes() == (reference / "p1310723.proof").read_bytes()
        print("M1310723 submission fields and proof bytes matched Prime95")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT / ".refactor/AutoPrimeNet/autoprimenet.py")
    parser.add_argument("--reference", type=Path, help="Prime95 M1310723 reference directory")
    parser.add_argument("--cache", type=Path, help="Verified M1310723-3 cache, power 5")
    parser.add_argument("--output", type=Path, help="Fresh offline test directory")
    args = parser.parse_args()
    if bool(args.reference) != bool(args.cache):
        parser.error("--reference and --cache must be supplied together")
    with tempfile.TemporaryDirectory() as tmp:
        out = args.output.resolve() if args.output else Path(tmp)
        if args.output:
            out.mkdir(parents=True)
        exercise(args.exe.resolve(strict=True), out, upstream(args.source), args.reference, args.cache)
