"""Offline PRP worktodo integration. Uses only new temporary queues."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import tempfile

from test_prpcf import check_proof

AID = "AB" * 16


def exercise(exe, root):
    def parse(line, ok=True, power=None):
        flags = [] if power is None else ["--power", power]
        result = subprocess.run([exe, "prpcf", "--check", *flags], input=line + "\n", cwd=root, text=True,
                                capture_output=True, timeout=15)
        assert (result.returncode == 0) == ok, (line, result.stderr)
        return result.stdout

    for p, factors in [(19600003, "3265870099879,27873281866319"),
                       (19600013, "3370990583398519865599")]:
        row = f'PRP={AID},1,2,{p},-1,99,0,"{factors}"'
        caption = parse(row + "\\" if "," in factors else row)
        assert f"PRP-CF M{p}" in caption and AID not in caption and factors not in caption
        assert f"type=5 factors={factors.count(',')+1} depth=99 saved=0" in caption
        assert " power=8" in caption
        assert " power=9" in parse(row, power="+1")
        assert " power=7" in parse(row, power="-1")
        remaining = (1 << p) - 1
        for factor in factors.split(","):
            remaining, rem = divmod(remaining, int(factor))
            assert not rem
        assert remaining > 1
    for p, selected in [(400381, 5), (1310723, 6), (2976221, 7), (6972593, 8)]:
        assert f" power={selected}" in parse(f"PRP=1,2,{p},-1")
    assert " power=10" in parse("PRP=1,2,7331,-1", power="+9")
    assert " power=1" in parse("PRP=1,2,7331,-1", power="-9")
    assert "PRP-CF DC M29" in parse('B1=100,B2=200;prpdc=N/A,1,2,29,-1,.5,0.,3,5,"233"')
    assert "type=1" in parse("PRP=0,1,2,31,-1")
    for malformed in ['PRP=1,2,29,-1,99,0,3,1,"233"', 'PRP=1,2,29,-1,99,0,5,5,"233"',
                'PRP=1,2,29,-1,"233,,1103"', 'PRP=1,2,29,-1,99,0,233',
                'PRP=1,2,29,-1,"233', 'PRP=1,3,29,-1', 'PRP=1,2,29,-1,1..5,0',
                'PRP=1,2,29,-1,99,0,3,5', 'PRP=1,2,4294967297,-1']:
        parse(malformed, False)

    row = f'PRP={AID},1,2,19600013,-1,99,0,"3370990583398519865599"'
    sample = root / "sample worktodo.txt"
    sample.write_text(f'[Worker #1]\n# PRP=ignored\n{row}\nECM=ignored\n', encoding="utf-8-sig")
    before = sample.read_bytes()
    dry = subprocess.run([exe, "prpcf", "--check", sample], cwd=root, text=True,
                         capture_output=True, check=True, timeout=15)
    assert "M19600013" in dry.stdout and AID not in dry.stdout and sample.read_bytes() == before
    assert not (root / "cache").exists() and not (root / "prpcf").exists()
    for invalid in ('PRP=1,2,21,-1', 'PRP=1,2,29,-1,"233,233"',
                    'PRP=1,2,29,-1,"233,1103,2089"', 'PRP=1,2,29,-1,"3"'):
        parse(invalid, False)

    def run(work, worker=1, proof=True, ok=True):
        cfg = work / "ecm.toml"
        cfg.write_text('config_version=4\n[shared]\nlog_file=""\nworktodo_file="worktodo.txt"\n'
                       'finished_file="finished.txt"\n[stage1]\nprp_cf_auto=false\nhardware="cpu"\n'
                       'prp_cf_cache="../cache"\nprp_cf_output="out"\nprp_cf_power=2\nprp_cf_cert=true\n'
                       f'[worker.{worker}]\nprp_cf_proof={str(proof).lower()}\n', encoding="utf-8")
        result = subprocess.run([exe, "--config", cfg, "--worker", str(worker)], cwd=work,
                                capture_output=True, encoding="utf-8", errors="replace", timeout=40)
        assert (result.returncode == 0) == ok, result.stdout + result.stderr
        return result.stdout + result.stderr

    misplaced = root / "wrong-section"
    misplaced.mkdir()
    cfg = misplaced / "ecm.toml"
    cfg.write_text('config_version=4\n[shared]\nprp_cf_auto=true\nworktodo_file="worktodo.txt"\n')
    invalid_queue = misplaced / "worktodo.txt"
    invalid_queue.write_text('PRP=1,2,29,-1,"233"\n')
    original = invalid_queue.read_bytes()
    bad = subprocess.run([exe, "stage1", "--config", cfg], cwd=misplaced, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=30)
    (misplaced / "stage1.log").write_bytes(bad.stdout)
    assert bad.returncode and b"option belongs in [stage1]" in bad.stdout, bad.stdout[-800:]
    assert original == invalid_queue.read_bytes() and not (misplaced / "results.json.txt").exists()

    work = root / "manual"
    work.mkdir()
    ticket = f'PRP={AID},1,2,29,-1,99,0,"233"\\'
    queue = work / "worktodo.txt"
    queue.write_text("[Worker #1]\n"+ticket+"\n[Worker #2]\nPRP=1,2,31,-1\n", encoding="utf-8-sig")
    assert "prp_progress:" in run(work)
    assert "PRP=1,2,31,-1" in queue.read_text() and ticket not in queue.read_text()
    assert ticket+" # PRP C" in (work / "finished.txt").read_text()
    path = work / "out/M29-3/M29.json"
    first = json.loads(path.read_text())
    assert first["status"] == "C" and first["aid"] == AID and first["squarings"] == 29
    body = check_proof(path.parent, first)
    cache = root / "cache/M29-3"
    assert {p.name for p in cache.glob("X-*.bin")} == {"X-29.bin"}
    assert (cache / "fold-2").is_file() and (cache / "fft-length").is_file()
    run(work, 2, False)
    plain, = work.glob("out/*/M31.json")
    assert json.loads(plain.read_text())["residue-type"] == 1 and not plain.with_suffix(".proof").exists()

    # Reuse a full chain with an updated cofactor in a different worker directory.
    auto = root / "updated"
    auto.mkdir()
    (auto / "worktodo.txt").write_text('[Worker #2]\nPRP=N/A,1,2,29,-1,99,0,3,5,"233,1103"\n')
    run(auto, 2)
    path, = auto.glob("out/*/M29.json")
    second = json.loads(path.read_text())
    assert "aid" not in second and second["status"] == "P" and second["squarings"] == 0
    assert second["cache-hit"] and second["proof"]["cache-hit"] and check_proof(path.parent, second) == body

    saved_cert = (work / "out/M29-3/M29.cert").read_bytes()
    queue.write_text('PRPDC=1,2,29,-1,99,0,3,5,"233,1103"\n')
    run(work, proof=False)
    plain = work / "out/M29-3/M29.json"
    data = json.loads(plain.read_text())
    assert data["cache-hit"] and "proof" not in data and "cert" not in data
    assert plain.with_suffix(".cert").read_bytes() == saved_cert
    for bad in ('PRP=1,2,29,-1,99,0,3,5,"233,233"', 'PRP=1,2,29,-1,99,0,7,5,"233"'):
        queue.write_text(bad + "\n")
        before = queue.read_bytes()
        run(work, ok=False)
        assert queue.read_bytes() == before and bad not in (work / "finished.txt").read_text()
    # Omit both switches and check that TOML signed integers retain their sign.
    for name, setting, selected in [("default", "", 5), ("plus", "+1", 6), ("minus", '"-1"', 4),
                                    ("negative", "-1", 4), ("positive", '"+1"', 6),
                                    ("fixed", "1", 1), ("auto", '"auto"', 5)]:
        case = root / name
        case.mkdir()
        cfg = case / "ecm.toml"
        cfg.write_text('config_version=4\n[shared]\nworktodo_file="worktodo.txt"\n'
                       'finished_file="finished.txt"\n[stage1]\nhardware="cpu"\n'
                       'prp_cf_cache="../shared-cache"\nprp_cf_output="./prpcf"\n[worker.2]\n' +
                       (f"prp_cf_power={setting}\n" if setting else ""))
        (case / "worktodo.txt").write_text('[Worker #2]\nPRP=1,2,7331,-1,"458072843161"\n')
        r = subprocess.run([exe, "--config", cfg, "--worker", "2"], cwd=case,
                           capture_output=True, timeout=40)
        assert not r.returncode, (name, r.stderr, r.stdout)
        path = case / "prpcf/M7331-3/M7331.json"
        data = json.loads(path.read_bytes())
        assert data["proof"]["power"] == selected and path.with_suffix(".proof").is_file()
        assert "cert" not in data and not path.with_suffix(".cert").exists()
    print("PRP assignment, progress events, worker isolation, updated factors, proof, cache and retention checks passed")


def history(exe, root):
    """Keep a real completed queue, then maintain it using separate cache/output roots."""
    work = root / "old queue"
    work.mkdir()
    cfg = work / "ecm.toml"
    cfg.write_text('config_version=4\n[shared]\nworktodo_file="worktodo.txt"\nfinished_file="finished.txt"\n'
                   '[stage1]\nhardware="cpu"\nprp_cf_power=2\nprp_cf_cache="cache"\nprp_cf_output="out"\n'
                   'prp_cf_cert=true\n[worker.2]\nprp_cf_keep_points=true\n')
    (work / "worktodo.txt").write_text('[Worker #2]\nPRP=1,2,29,-1,"233"\n')
    subprocess.run([exe, "--config", cfg, "--worker", "2"], cwd=work, capture_output=True, check=True, timeout=40)
    cache = work / "cache/M29-3"
    out = work / "out/M29-3"
    result, proof = out / "M29.json", out / "M29.proof"
    points = set(cache.glob("X-*.bin")) - {cache / "X-29.bin"}
    assert len(points) == 3 and result.is_file() and proof.is_file()
    assert not list(work.rglob('*.result.lock'))
    if os.name == "nt":
        assert not list(cache.glob("*.owner.lock")) and not list(out.glob("*.owner.lock"))
    old = result.stat().st_mtime - 60
    total = sum(p.stat().st_size for p in points)
    command = [exe, "prpcf", "--cleanup", "--cache", cache.parent, "--out", out.parent]

    def cleanup(*args, code=0):
        r = subprocess.run([*command, *args], cwd=work, capture_output=True, text=True, timeout=30)
        assert r.returncode == code, (r.stdout, r.stderr)
        return r.stdout

    def snapshot():
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in work.rglob("*") if p.is_file()}

    def skipped():
        before = snapshot()
        assert "Removed files=0 bytes=0" in cleanup("--apply")
        assert snapshot() == before

    cleanup("--apply", "--apply", code=1)
    cleanup("--apply", "--unknown", code=1)
    for bad in [[], ["0"], ["029"], ["29x"], ["29", "--exponent", "29"]]:
        cleanup("--apply", "--exponent", *bad, code=1)
    assert "Removed files=0 bytes=0 errors=0" in cleanup("--exponent", "31", "--apply")
    if os.name != 'nt':
        other = work / 'other-cache/M29-3'
        other.mkdir(parents=True)
        (other / 'chain.owner.lock').touch()
    for owner in (cache, out):
        before = snapshot()
        marker = owner / "chain.owner.lock"
        existed = marker.exists()
        with marker.open("a+b") as lock:
            lock.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB, 1)
            assert "Removed files=0 bytes=0 errors=1" in cleanup("--apply", code=1)
            # A different cache root and a trailing separator must still
            # contend for the same result owner, before any output changes.
            cache_root = cache.parent if owner == cache else work / 'other-cache'
            writer = subprocess.run([exe, 'prpcf', '29', '233', '--power', '0',
                                     '--cache', cache_root, '--out', str(out) + os.sep],
                                    cwd=work, capture_output=True, timeout=15)
            assert writer.returncode != 0 and b'already owned' in writer.stderr + writer.stdout, writer
            assert not (out / 'M29.result.lock').exists()
        if not existed:
            marker.unlink()
        assert snapshot() == before
    for path in [result, proof, cache / "fold-2", cache / "X-29.bin"]:
        data = path.read_bytes()
        if path == result:
            path.write_text('{"status":"P"}')
        else:
            path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        os.utime(path, (old, old))
        skipped()
        path.write_bytes(data)
        if path != result:
            os.utime(path, (old, old))
    pending = cache / "fold-3.level-1"
    pending.write_bytes(b"still folding")
    skipped()
    pending.unlink()
    fresh = next(iter(points))
    newer = result.stat().st_mtime + 60
    os.utime(fresh, (newer, newer))
    skipped()
    os.utime(fresh, (old, old))
    # An unrelated file and even a CRC-valid point renamed to a foreign index survive.
    (cache / "notes.txt").write_text("keep")
    unrelated = cache / "X-99.bin"
    unrelated.write_bytes(fresh.read_bytes())
    os.utime(unrelated, (old, old))
    original = fresh.read_bytes()
    fresh.write_bytes(b"?" * len(original))
    os.utime(fresh, (old, old))
    assert "Preview files=2 " in cleanup()
    fresh.write_bytes(original)
    os.utime(fresh, (old, old))
    before = snapshot()
    assert f"Preview files=3 bytes={total} errors=0" in cleanup()
    assert snapshot() == before
    assert f"Removed files=3 bytes={total} errors=0" in cleanup("--exponent", "31", "--exponent", "29", "--apply")
    assert snapshot() == {p: v for p, v in before.items() if p not in points}
    skipped()
    check_proof(out, json.loads(result.read_bytes()))
    print("Worker retention, read-only preview, safe cleanup, split roots and repeat cleanup passed")


def parallel(exe, root):
    """Only distinct exponents in the selected worker may share a batch."""
    a = f'PRP={AID},1,2,29,-1,99,0,"233"'
    b = 'PRPDC=1,2,31,-1'
    c = 'PRP=1,2,29,-1,"233,1103"'
    bad = 'PRP=1,2,37,-1,"5"'
    for name, limit, rows in [("parallel", 2, [a, b, c]), ("serial", 1, [a, b]), ("inherit", 0, [a, b]),
                              ("recover", 2, [a, b]),
                              ("same", 2, [a, c]), ("failure", 2, [bad, a])]:
        work = root / name
        work.mkdir()
        config = work / "ecm.toml"
        config.write_text(f'''config_version=4
[shared]
log_file=""
worktodo_file="worktodo.txt"
finished_file="finished.txt"
[stage1]
hardware="cpu"
ntt_max_batch=2
ntt_max_batch_pm1=1
prp_cf_output="./prpcf"
prp_cf_power=2
stage1_submission_file="submission.txt"
[worker.1]
ntt_max_batch_pm1={limit}
''')
        queue = work / "worktodo.txt"
        queue.write_text("[Worker #1]\n" + "\n# next\n".join(rows) + "\n[Worker #2]\nPRP=1,2,17,-1\n")
        if name == "recover":
            config.write_text(config.read_text().replace('"submission.txt"', '"publish/submission.txt"'))
            # Block publication at the output file, after writer identity checks.
            (work / "publish/submission.txt").mkdir(parents=True)
            failed = subprocess.run([exe, "--config", config, "--worker", "1"], cwd=work,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=50)
            (work / "before_retry.log").write_bytes(failed.stdout)
            assert failed.returncode and a in queue.read_text() and b in queue.read_text()
            assert len(list(work.glob("*.stage1_completed_worker1.prp-*"))) == 2
            for p in (29, 31):
                assert len(list((work / f"prpcf/M{p}-3").glob("X-*.bin"))) == 4
            (work / "publish").rename(work / "publish.blocked")
        result = subprocess.run([exe, "--config", config, "--worker", "1"], cwd=work,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=50)
        (work / "stage1.log").write_bytes(result.stdout)
        assert bool(result.returncode) == (bad in rows), result.stdout[-1100:]
        assert (b"prp_batch: batch=2" in result.stdout) == (name in ("parallel", "failure", "inherit"))
        if name == "parallel":
            samples = re.findall(rb"prp_progress: iter=(\d+)/(\d+) iter_per_s=([\d.]+) elapsed=[\d.]+ "
                                 rb"ETA=([-\d.]+) batch=2 p=(\d+) lane=(\d+) throughput=([\d.]+) s_per_curve=([\d.]+)",
                                 result.stdout)
            assert {int(p) for *_, p, lane, rate, seconds in samples} == {29, 31}
            for step, total, speed, eta, p, lane, rate, seconds in samples:
                assert total == p and int(step) <= int(p) and int(lane) == (1 if p == b"29" else 2)
                if float(rate):
                    assert abs(float(seconds) - int(total) / float(rate)) < 0.00001
                if step == total:
                    assert float(eta) == 0
            assert b"lane_iter=" not in result.stdout and b"iter=60/60" not in result.stdout
        assert "PRP=1,2,17,-1" in queue.read_text()
        assert not (work / "cache/prpcf").exists()
        assert all((r in queue.read_text()) == (r == bad) for r in rows)
        assert not list(work.glob("*.stage1_completed_worker1.prp-*"))
        dest = work / ("publish/submission.txt" if name == "recover" else "submission.txt")
        published = [json.loads(s) for s in dest.read_text().splitlines()]
        assert len(published) == len(rows) - int(bad in rows)
        assert sum(r.get("aid") == AID for r in published) == 1
        subdir = work / "prpcf/M29-3"
        assert (subdir / "X-29.bin").exists() and (subdir / "M29.proof").exists()
        assert len(list(subdir.glob("X-*.bin"))) == 1
        if b in rows:
            assert len(list((work / "prpcf/M31-3").glob("X-*.bin"))) == 1
        assert not any(AID in d.name for d in subdir.parent.iterdir())
        if c in rows:
            row = json.loads((subdir / "M29.json").read_text())
            assert row["squarings"] == 0 and row["status"] == "P"
    print("PRP batch limits, worker isolation, shared residue directory and independent failures passed")


def stage1_replay(exe, root):
    """Exercise the existing CUDA M37 and M16319 regression cases in both modes."""
    for label, ticket, extra, factors, expected in [
        ("pm1", f"Pminus1={AID},1,2,37,-1,3,0", "", ["223"], "P"),
        ("ecm", 'ECM2=1,2,16319,-1,32,32,2,36,"2074340729"',
         'ntt_convolution="20"\nntt_length=768\nntt_curve_init="gmp"\nedwards_naf_window_bits=10',
         ["2074340729", "130553"], "C"),
    ]:
        for mode in ("false", "true"):
            work = root / f"{label}-{mode}"
            work.mkdir()
            queue = work / "worktodo.txt"
            queue.write_text(f"[Worker #2]\n{ticket}\n")
            cfg = work / "ecm.toml"
            # PM1 reads the global switch. ECM uses the opposite global value
            # so the worker override must win for both the on and off cases.
            global_auto = mode if label == "pm1" else ("true" if mode == "false" else "false")
            override = f"prp_cf_auto={mode}" if label == "ecm" else ""
            cfg.write_text(f"""config_version=4
[shared]
log_file=""
worktodo_file="worktodo.txt"
finished_file="finished.txt"
[stage2]
b2_ratio=2
tune_runtime_enabled=false
[stage1]
prp_cf_auto={global_auto}
prp_cf_output="./prpcf"
target="gpu"
stage1_gpu_backend="cuda"
gpu_algorithm=2
param="e"
stage1_save_dir="."
stage1_submission_file="results.json.txt"
stage1_results_file="stage1_results.jsonl"
exponent_cache_dir="off"
handoff_mode="off"
handoff_mode_pm1="off"
prp_cf_proof=false
{extra}
[worker.2]
{override}
""")
            result = subprocess.run([exe, "stage1", "--config", cfg, "--worker", "2", "--ntt-diagnostics"],
                                    cwd=work, env=dict(os.environ, ECM_EDWARDS_NTT_DICTIONARY="gpu"),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            (work / "stage1.log").write_bytes(result.stdout)
            assert not result.returncode, result.stdout[-1800:]
            finished = (work / "finished.txt").read_text(encoding="utf-8")
            assert ticket not in queue.read_text() and "PRP=" not in queue.read_text()
            assert ("Pminus1=" if label == "pm1" else "ECMSTAGE1=") in finished
            published = work / "results.json.txt"
            submissions = [json.loads(s) for s in published.read_text().splitlines() if s.strip()] if published.exists() else []
            reports = [s for s in submissions if s["worktype"] == "PRP-3"]
            if mode == "false":
                assert not reports
                assert "PRP=" not in finished and not (work / "prpcf").exists()
                continue
            report, = reports
            assert report["known-factors"] == factors and report["status"] == expected
            assert "aid" not in report and "proof" not in report
            assert finished.count("PRP=N/A,") == 1 and f" # PRP {expected} " in finished
            row, = work.glob("prpcf/*/*.json")
            data = json.loads(row.read_bytes())
            assert data["known-factors"] == factors and data["status"] == expected
            assert "aid" not in data and "proof" not in data
    print("CUDA Stage1 ECM and P-1 handoff with auto on and off passed")


def stage2_replay(exe, source, root):
    """Replay the repository's frozen wide_auto_b2 case, including Stage2 -> Stage1."""
    snapshot = source.read_bytes()
    assert hashlib.sha256(snapshot).hexdigest() == "d9f48936e8f9bd8f9bf93fd0a8a85935e18751d82605d82fe27fc28e3b7a1074"
    work = root / "stage2"
    work.mkdir()
    (work / "point.save").write_bytes(snapshot)
    ticket = 'ECMSTAGE2=1,2,65521,-1,"point.save",0,0,1'
    queue = work / "worktodo.txt"
    queue.write_text("[Worker #2]\n" + ticket + "\n")
    cfg = work / "ecm.toml"
    cfg.write_text("""config_version = 4
[shared]
worktodo_file = "worktodo.txt"
finished_file = "finished.txt"
log_file = ""
[stage1]
prp_cf_auto = true
prp_cf_output = "./prpcf"
hardware = "cpu"
stage1_save_dir = "."
prp_cf_proof = false
[stage2]
stage2_save_dir = "."
stage2_results_file = "results.jsonl"
stage2_submission_file = "submission.txt"
cpu_backend = "eds-gw"
cpu_memory_mib = 512
tune_runtime_enabled = false
b2_round_chain = false
auto_min_b2 = 100000000
auto_max_b2 = 100000000
""")

    def run(stage, *args):
        result = subprocess.run([exe, stage, "--config", cfg, "--worker", "2", *args],
                                cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        (work / f"{stage}.log").write_bytes(result.stdout)
        assert not result.returncode, result.stdout[-1800:]

    run("stage2", "--target", "cpu", "--threads", "4", "--once", "--gui-events")
    generated = 'PRP=N/A,1,2,65521,-1,99,0,3,5,"790298445919"'
    active = queue.read_text()
    assert active.count(generated) == 1 and ticket not in active, active
    run("stage1")
    assert generated not in queue.read_text()
    output, = work.glob("prpcf/*/M65521.json")
    row = json.loads(output.read_bytes())
    assert row["known-factors"] == ["790298445919"] and "aid" not in row
    assert row["squarings"] == 65521 and "proof" not in row
    assert generated + " # PRP " in (work / "finished.txt").read_text()
    publication = json.loads((work / "results.json_2.txt").read_text())
    assert publication["known-factors"] == row["known-factors"] and publication["status"] == row["status"]
    assert "aid" not in publication and "proof" not in publication
    print("Stage2 known-hit handoff to PRP-CF passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("exe", type=Path)
    parser.add_argument("--cuda-stage1", action="store_true", help="Replay CUDA M37 and M16319 cases")
    parser.add_argument("--stage2-snapshot", type=Path, help="Frozen wide_auto_b2/point.save")
    parser.add_argument("--output", type=Path, help="New directory for keeping offline test evidence")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = args.output.resolve() if args.output else Path(tmp)
        if args.output:
            root.mkdir(parents=True)
        exercise(args.exe.resolve(), root)
        history(args.exe.resolve(), root)
        parallel(args.exe.resolve(), root)
        if args.cuda_stage1:
            stage1_replay(args.exe.resolve(), root)
        if args.stage2_snapshot:
            stage2_replay(args.exe.resolve(), args.stage2_snapshot, root)
