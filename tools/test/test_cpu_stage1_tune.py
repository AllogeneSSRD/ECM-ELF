"""Real CPU Stage1 loop timing, matrix ownership and production plan reuse."""
import argparse
import hashlib
from pathlib import Path
import json
import math
import os
import re
import subprocess
import tomllib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    exe, root = args.exe.resolve(strict=True), args.output.resolve()
    root.mkdir(parents=True)
    profile = root / "tune.toml"
    foreign = b'# foreign table\n[other]\nx = 42\n'
    profile.write_bytes(foreign)
    cfg = root / "ecm.toml"
    cfg.write_text('config_version=4\n[shared]\ntune_file="tune.toml"\ncpu_affinity="auto"\n')
    task = root / "worktodo.txt"
    task.write_text("untouched\n")

    def run(folder, name, spec=None, success=True, limit=None, extra=()):
        cmd = [exe, "stage1", "--config", folder / "ecm.toml"]
        if spec:
            cmd.extend(["-tune", spec])
        env = os.environ.copy()
        if limit:
            env["ECM_EDWARDS_CPU_MEMORY_LIMIT_MIB"] = str(limit)
        proc = subprocess.run([*cmd, *extra], env=env, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        (folder / (name + ".log")).write_bytes(proc.stdout)
        log = proc.stdout.decode(errors="replace")
        assert (proc.returncode == 0) == success, log[-2200:]
        return log

    def rows():
        data = tomllib.loads(profile.read_text())
        assert data["other"]["x"] == 42 and data["cpu_stage1"]["format"] == 4
        matrix = data["cpu_stage1"]["matrix"]
        return [dict(zip(matrix[0], row, strict=True)) for row in matrix[1:]]

    spec = "cpu_stage1,curve=e:m0,exp=12511,b1=50000,naf=6:7,threads=1:2,iter=1024,warmup=128,repeat=3"
    log = run(root, "grid", spec)
    assert log.count("cpu_stage1_sample:") == 18, log
    order = re.findall(r"cpu_stage1_sample: curve=e .*?threads=1 naf_window=(\d+)", log)
    assert order == ["6", "7", "7", "6", "7", "6"], order
    assert task.read_text() == "untouched\n" and not list(root.glob("*.save")) and not list(root.glob("*.ckpt"))
    assert len(rows()) == 6
    for row in rows():
        assert row["length"] > 0 and row["iterations"] == 1024 and row["warmup"] == 128
        assert row["total_iters"] > 70000 and 0 < row["nonzero"] < 1024
        assert row["p_threads"] + row["e_threads"] == row["threads"]
        assert len(row["loop_build"]) == 16 and 0 < row["worker_us_per_iter"] <= row["us_per_iter"]
        assert row["repeats"] == 3 and 0 <= row["max_roundoff"] <= 0.4
        assert math.isclose(row["seconds"] * row["iter_per_s"], 1024 * row["threads"], rel_tol=1e-6)
        assert math.isclose(row["seconds"] * 1e6, row["us_per_iter"] * 1024, rel_tol=1e-6)
    run(root, "replace", "cpu_stage1,exp=12511,b1=50000,naf=6,iter=1024,warmup=128,repeat=3")
    assert len(rows()) == 6
    run(root, "fft", "gwnum,length=4K,threads=1,time=0.01,repeat=1")
    assert len(rows()) == 6
    run(root, "after_fft", "cpu_stage1,exp=12511,b1=50000,naf=6:7,iter=1024,warmup=128,repeat=3")
    assert "cpu_gwnum_fft" in tomllib.loads(profile.read_text()) and profile.read_bytes().startswith(foreign)
    assert len(rows()) == 6
    separate = root / "budget.toml"
    limited = run(root, "memory", "cpu_stage1,exp=12511,naf=6:11,threads=1,iter=256,repeat=1",
                  limit=12, extra=["--tune-file", separate, "--affinity", rows()[0]["logical_cpus"]])
    assert "cpu_stage1_skip:" in limited and "naf_window=11 estimate_bytes=" in limited
    assert len(tomllib.loads(separate.read_text())["cpu_stage1"]["matrix"]) == 2
    long_log = run(root, "long", "cpu_stage1,exp=12511,b1=1000000,naf=8,iter=1024,repeat=1",
                   extra=["--tune-file", separate])
    assert "cache off" in long_log and not (root / "off").exists()
    before = profile.read_bytes()
    for index, bad in enumerate(("naf=13", "warmup=99999999", "threads=0", "exp=0",
                                 "curve=m0,naf=6", "repeat=1,repeat=2", "bad=1")):
        run(root, "invalid" + str(index), "cpu_stage1," + bad, False)
        assert profile.read_bytes() == before
    print("PASS matrix, timing, validation, no queue side effects and FFT coexistence", flush=True)
    candidates = [r for r in rows() if r["curve"] == "e" and r["threads"] == 1]
    winner = max(candidates, key=lambda r: r["iter_per_s"] / r["total_iters"])

    def production(name, b1=50000, window=0, model="e", exponent=12511):
        folder = root / name
        folder.mkdir()
        (folder / "ecm.toml").write_text(f"""config_version=4
[shared]
worktodo_file="worktodo.txt"
finished_file="finished.txt"
tune_file="{profile.as_posix()}"
cpu_affinity="{winner['logical_cpus']}"
log_file=""
[stage1]
param="{model}"
target="cpu"
stage1_cpu_threads=1
cpu_implementation="gwnum"
edwards_naf_window_bits={window}
stage1_save_dir="{folder.as_posix()}"
handoff_mode="off"
exponent_cache_dir="off"
""")
        (folder / "worktodo.txt").write_text(f"ECM=1,2,{exponent},-1,{b1},{b1},1,20260922\n")
        text = run(folder, "run")
        match = re.search(r"cpu_stage1_loop: .*?naf_window=(\d+) threads=1 iterations=(\d+) "
                          r"worker_seconds=(\S+) us_per_iter=(\S+)", text)
        assert match and float(match[3]) > 0 and float(match[4]) > 0, text[-2000:]
        assert not (folder / "worktodo.txt").read_text().strip()
        return "cpu_stage1_tune: matched" in text, int(match[1]), int(match[2])

    assert production("auto") == (True, winner["naf_window"], winner["total_iters"])
    assert production("manual", window=8)[:2] == (False, 8)
    assert production("miss", b1=50001)[:2] == (False, 10)
    assert production("ladder", model="m0") == (False, 0, next(r["total_iters"] for r in rows() if r["curve"] == "m0"))
    fingerprint = winner["loop_build"].encode()
    profile.write_bytes(before.replace(fingerprint, b"other-arithmetic"))
    assert production("stale_build")[:2] == (False, 10)
    profile.write_bytes(before.replace(b"[cpu_stage1]\nformat = 4", b"[cpu_stage1]\nformat = 9"))
    invalid = profile.read_bytes()
    assert invalid != before
    run(root, "unsupported", spec, False)
    assert production("fallback")[:2] == (False, 10) and profile.read_bytes() == invalid
    profile.write_bytes(before)
    print("PASS production match, override, fallback and iteration counts", flush=True)

    # Independent scalar GMP result. Some AVX-512 builds exceed 0.40 on
    # the native 1024-point plan. Other machines may finish without retry.
    _, _, columns = production("edge", window=10, exponent=22441)
    edge = root / "edge"
    expected = "4667b5dc1df193e934ab4294a26aa47e7081bdac7d3710e7aef23fec74abbe5c"
    assert hashlib.sha256(next(edge.glob("*.save")).read_bytes().strip()).hexdigest() == expected
    log = (edge / "run.log").read_text(errors="replace")
    if "GWNUM Edwards retry:" in log:
        retry = re.search(r"retry: .*FFT length (\d+).*length=(\d+) cursor=(\d+)", log)
        assert retry and int(retry[2]) > int(retry[1]) and int(retry[3]) < columns
        # Reproduce the constrained case only for the known plan and byte layout.
        if retry.group(1, 2) == ("1024", "1152") and "estimate=24807964 bytes" in log:
            limited = root / "edge_budget"
            limited.mkdir()
            config = (edge / "ecm.toml").read_text().replace(edge.as_posix(), limited.as_posix())
            (limited / "ecm.toml").write_text(config + "naf_memory_mb=25\n")
            work = limited / "worktodo.txt"
            work.write_text("ECM=1,2,22441,-1,50000,50000,1,20260922\n")
            stop = run(limited, "blocked", success=False)
            assert "roundoff=" in stop and "stage-1 incomplete" in stop
            assert work.read_text().strip() and list(limited.glob("*.ckpt"))
            assert not any(p.stat().st_size for p in limited.glob("*.save"))
            (limited / "ecm.toml").write_text(config)
            assert "Stage1 batch resume:" in run(limited, "resume")
            assert not work.read_text().strip()
            assert hashlib.sha256(next(limited.glob("*.save")).read_bytes().strip()).hexdigest() == expected
            print("PASS retry budget rejection and resume", flush=True)
    print("PASS M22441 full Edwards endpoint against scalar GMP", flush=True)

    # Migrate V1 without attributing any new observations to an old worker.
    legacy = root / "legacy.toml"
    header, first, *_ = tomllib.loads(profile.read_text())["cpu_stage1"]["matrix"]
    first[0] = "0.90.0"
    legacy.write_text("[cpu_stage1]\nformat = 1\nmatrix = [\n" +
                      json.dumps(header[:26]) + ",\n" + json.dumps(first[:26]) + ",\n]\n")
    run(root, "migrate", "cpu_stage1,naf=8,iter=256,repeat=1", extra=["--tune-file", legacy])
    migrated = tomllib.loads(legacy.read_text())["cpu_stage1"]
    assert migrated["format"] == 4 and len(migrated["matrix"]) == 3
    assert any(row[0] == "0.90.0" and row[26] == "sync" for row in migrated["matrix"])

    # V2 predates segmented sampling. Keep it as a separate contiguous observation.
    sampled = root / "segments.toml"
    sampled.write_text("[cpu_stage1]\nformat = 2\nmatrix = [\n" +
                       json.dumps(header[:42]) + ",\n" + json.dumps(first[:42]) + ",\n]\n")
    for segments in (1, 5):
        run(root, "sample_" + str(segments),
            f"cpu_stage1,exp=12511,curve=e:m0,b1=2000,naf=8,warmup=73,iter=1027,segments={segments},repeat=1",
            extra=["--tune-file", sampled])
    table = tomllib.loads(sampled.read_text())["cpu_stage1"]
    assert table["format"] == 4 and len(table["matrix"]) == 6
    samples = [dict(zip(table["matrix"][0], r, strict=True)) for r in table["matrix"][1:]]
    assert next(r for r in samples if r["version"] == "0.90.0")["segments"] == 1
    # Independently construct the MSB-first schedules and the uneven segment boundaries.
    k = math.lcm(*range(1, 2001))
    naf = []
    s = k * 48
    while s:
        digit = ((s + 128) % 256 - 128) if s & 1 else 0
        naf.append(int(digit != 0))
        s = (s - digit) // 2
    for r in samples:
        if r["b1"] != 2000:
            continue
        digits = naf[::-1] if r["curve"] == "e" else list(map(int, bin(k)[3:]))
        assert r["total_iters"] == len(digits) and r["iterations"] == 1027
        n = r["segments"]
        tail = digits[73:]
        weight = 0
        for j in range(n):
            gap = j * (len(tail) - 1027) // max(1, n - 1)
            start = math.ceil(j * 1027 / n)
            end = math.ceil((j + 1) * 1027 / n)
            weight += sum(tail[start + gap:end + gap])
        assert weight == r["nonzero"], r
    print("PASS V2 migration, disjoint Edwards and ladder spans and digit counts", flush=True)

    v3 = root / "v3.toml"
    v3.write_text("[cpu_stage1]\nformat = 3\nmatrix = [\n" + json.dumps(header[:43]) + ",\n" +
                  json.dumps(first[:43]) + ",\n]\n")
    run(root, "migrate3", "cpu_stage1,exp=12511,iter=256,naf=8,repeat=1", extra=["--tune-file", v3])
    h, *data = tomllib.loads(v3.read_text())["cpu_stage1"]["matrix"]
    assert len(data) == 2
    assert next(dict(zip(h, r)) for r in data if r[0] == "0.90.0")["formula"] == "unknown"

    # Short scalars force each timed stream to cross at least one boundary.
    extra = ["--tune-file", root / "refine.toml"]
    text = run(root, "steady", "cpu_stage1,mode=steady,time=0.04:0.08,repeat=2:3,keep=2,"
               "curve=e:m0,threads=2,exp=12511,b1=512,warmup=64,naf=6:7:8", extra=extra)
    assert "phase=fine mode=steady" in text
    text = run(root, "layouts", "cpu_stage1,curve=e:m0,exp=32749,b1=50000,naf=10,iter=512:1024,"
               "repeat=2:3,fft=nearby,fft_ms=10", extra=extra)
    assert "cpu_stage1_fft:" in text and "phase=fine" in text
    matrix = tomllib.loads(extra[1].read_text())["cpu_stage1"]["matrix"]
    refined = [dict(zip(matrix[0], row, strict=True)) for row in matrix[1:]]
    timed = [r for r in refined if r["mode"] == "steady"]
    assert {r["time_ms"] for r in timed} == {40, 80}
    coarse = sorted((r for r in timed if r["phase"] == "scan" and r["curve"] == "e"),
                    key=lambda r: -r["iter_per_s"] / r["total_iters"])
    assert {r["naf_window"] for r in coarse} == {6, 7, 8}
    assert {r["naf_window"] for r in timed if r["phase"] == "fine" and r["curve"] == "e"} == (
        {6} | {r["naf_window"] for r in coarse[:2]})
    assert sum(r["curve"] == "m0" for r in timed) == 2
    for r in refined:
        assert math.isclose(r["sum_iters"], r["seconds"] * r["iter_per_s"], rel_tol=1e-6)
        assert r["min_iters"] * r["threads"] <= r["sum_iters"] <= r["max_iters"] * r["threads"]
        assert r["mad_pct"] >= 0 and r["repeats"] == (3 if r["phase"] == "fine" else 2)
        if r["mode"] == "steady":
            assert r["iterations"] == 0 and r["seconds"] >= r["time_ms"] / 1000
        assert r["worker_bytes"] > 0 and r["extra_bits"] >= 0 and r["formula"] != "unknown"
        if r["fft_impl"]:
            assert r["fft_per_s"] > 0 and r["pass1"] > 0 and r["fft_ms"] == 10
    assert {r["curve"] for r in refined if r["fft_impl"]} == {"e", "m0"}
    for j, bad in enumerate(("mode=steady,iter=100", "time=1", "iter=2048:128", "fft=bad",
                             "keep=1", "mode=steady,time=0", "fft_ms=10", "segments=0", "segments=65",
                             "mode=steady,segments=2", "iter=3,segments=4",
                             "fft=nearby,exp=9999", "fft=nearby,exp=65537")):
        run(root, "bad_sweep" + str(j), "cpu_stage1," + bad, False)
        assert profile.read_bytes() == before
    print("PASS V1 migration, interleaving, steady streams, refinement and FFT layouts", flush=True)

    # Keep real machine/layout identities. Inject scores in an isolated file so
    # the test exercises selection and fallback independently of clock noise.
    for model in ("e", "m0"):
        options = [r for r in refined if r["curve"] == model and r["phase"] == "scan" and r["mode"] == "sync"]
        def layout(r):
            return r["length"], r["fft_impl"]

        fine = {layout(r) for r in refined if r["curve"] == model and r["phase"] == "fine"
                and r["mode"] == "sync"}
        control = next(r for r in options if not r["fft_impl"])
        assert {layout(control), layout(max(options, key=lambda r: r["fft_per_s"]))} <= fine
        lengths = {r["length"] for r in options if r["fft_impl"] == 1}
        assert 2 <= len(lengths) <= 3 and min(lengths) == control["length"]
        assert max(lengths) <= 1.5 * min(lengths)
        native = next(r for r in options if r["fft_impl"] == 1 and r["length"] == min(lengths))
        longer = next(r for r in options if r["fft_impl"] == 1 and r["length"] == max(lengths))
        assert longer["extra_bits"] > control["extra_bits"]
        if model == "e":
            assert longer["worker_bytes"] > native["worker_bytes"]
            # A native w10 candidate fits here even though the old generic estimate did not.
            cap = math.ceil((native["worker_bytes"] + 200000) / 2**20)
            budget = root / "nearby_budget.toml"
            log = run(root, "nearby_budget", "cpu_stage1,exp=32749,b1=50000,naf=10,iter=256,"
                      "fft=nearby,fft_ms=10,repeat=1", limit=cap, extra=["--tune-file", budget])
            assert "cpu_stage1_skip:" in log and cap < 54
            names, *records = tomllib.loads(budget.read_text())["cpu_stage1"]["matrix"]
            assert {r[names.index("length")] for r in records} == {control["length"]}
        assert control["logical_cpus"] == winner["logical_cpus"]
        saves = []
        for case, speed, noise in (("noise", 1.06, 4), ("force", 1.10, 0), ("nearby", 1.10, 0),
                                   ("unavailable", 1.10, 0), ("invalid_length", 1.10, 0)):
            forced = native if case == "force" else longer
            cells = [matrix[0]]
            for r, rate in ((control, 50000), (forced, 50000 * speed)):
                row = dict(r, repeats=5, iterations=1024, sum_iters=1024, min_iters=1024, max_iters=1024,
                           seconds=1024 / rate, iter_per_s=rate, us_per_iter=1e6 / rate,
                           worker_us_per_iter=1e6 / rate, mad_pct=noise)
                if case == "unavailable" and r["fft_impl"]:
                    row["pass1"] += 1
                if case == "invalid_length" and r["fft_impl"]:
                    row["length"] = control["length"] + 1
                cells.append([row[k] for k in matrix[0]])
            fixture = root / (model + "_" + case + ".toml")
            fixture.write_text("[cpu_stage1]\nformat = 4\nmatrix = [\n" +
                               "".join(json.dumps(row) + ",\n" for row in cells) + "]\n")
            name = model + "_" + case
            profile = fixture
            hit, window, count = production(name, model=model, exponent=32749)
            assert hit == (case != "noise") and window == control["naf_window"] and count == control["total_iters"]
            log = (root / name / "run.log").read_text(errors="replace")
            assert ("reverting to default" in log) == (case in ("unavailable", "invalid_length"))
            if case == "nearby":
                assert f"fft_impl=1 length={longer['length']}" in log
            saves.append(next((root / name).glob("*.save")).read_text().split(" TIME=")[0])
        assert len(set(saves)) == 1
    print("PASS production FFT selection, noise rejection, fallback and saved results")


if __name__ == "__main__":
    main()
