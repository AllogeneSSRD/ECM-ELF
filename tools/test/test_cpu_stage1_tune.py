"""Real CPU Stage1 loop timing, matrix ownership and production plan reuse."""
import argparse
from pathlib import Path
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
        assert data["other"]["x"] == 42 and data["cpu_stage1"]["format"] == 1
        matrix = data["cpu_stage1"]["matrix"]
        return [dict(zip(matrix[0], row, strict=True)) for row in matrix[1:]]

    spec = "cpu_stage1,curve=e:m0,exp=12511,b1=50000,naf=6:7,threads=1:2,iter=1024,warmup=128,repeat=3"
    log = run(root, "grid", spec)
    assert log.count("cpu_stage1_sample:") == 18, log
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
    run(root, "after_fft", "cpu_stage1,exp=12511,b1=50000,naf=7,iter=1024,warmup=128,repeat=3")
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

    def production(name, b1=50000, window=0, model="e"):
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
        (folder / "worktodo.txt").write_text(f"ECM=1,2,12511,-1,{b1},{b1},1,20260922\n")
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
    profile.write_bytes(before.replace(b"[cpu_stage1]\nformat = 1", b"[cpu_stage1]\nformat = 9"))
    invalid = profile.read_bytes()
    assert invalid != before
    run(root, "unsupported", spec, False)
    assert production("fallback")[:2] == (False, 10) and profile.read_bytes() == invalid
    profile.write_bytes(before)
    print("PASS production match, override, fallback and iteration counts")


if __name__ == "__main__":
    main()
