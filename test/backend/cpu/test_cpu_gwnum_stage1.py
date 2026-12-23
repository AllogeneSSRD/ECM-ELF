"""Run the CPU GWNUM worker through the work queue and verify its Stage2 save."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'test/stage1'))

import argparse
import json
import math
import os
import time
import subprocess

from stage1_checkpoint_decode import batch, progressed
from test_stage1_ntt_task_batches import pausable_process
from test_edwards_gpu_pipeline import checksum, mont, stage1


def queue(exe, work, model, p, known, b1, sigma, curves=1, window=6, resume=False, options=""):
    work.mkdir(parents=True)
    (work / "ecm.toml").write_text(
        'config_version = 4\n[shared]\nworktodo_file = "worktodo.txt"\n'
        'finished_file = "finished.txt"\nlog_file = ""\ntune_file = ""\n'
        f'[stage1]\nparam = "{model}"\ntarget = "cpu"\ncpu_implementation = "gwnum"\n'
        f'stage1_save_dir = "{work.as_posix()}"\nhandoff_mode = "ecm-elf"\n'
        f'edwards_naf_window_bits = {window}\nexponent_cache_dir = "off"\n{options}',
        encoding="utf-8")
    suffix = f',"{known}"' if known else ''
    (work / "worktodo.txt").write_text(
        f'ECM2=1,2,{p},-1,{b1},{b1*10},{curves},{sigma}{suffix}\n', encoding="ascii")
    config = work / "ecm.toml"
    command = [exe, "stage1", "--config", config]
    if resume:
        original = config.read_text(encoding="utf-8")
        config.write_text(original + "checkpoint_interval_seconds = 0.01\n", encoding="utf-8")
        with pausable_process(command, work, os.environ.copy(), work / "pause.log") as (proc, stop):
            deadline = time.monotonic() + 30
            while proc.poll() is None and time.monotonic() < deadline:
                checkpoint = next(work.glob("*.ckpt"), None)
                try:
                    if checkpoint and progressed(batch(checkpoint)[1]):
                        stop()
                        assert proc.wait(timeout=30) != 0
                        break
                except (PermissionError, FileNotFoundError):
                    pass
                time.sleep(0.002)
            else:
                raise AssertionError((work / "pause.log").read_text()[-1500:])
        assert progressed(batch(checkpoint)[1])
        (work / "frozen.bin").write_bytes(checkpoint.read_bytes())
        config.write_text(original, encoding="utf-8")
    run = subprocess.run(command, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    (work / "run.log").write_bytes(run.stdout)
    log = run.stdout.decode(errors="replace")
    assert run.returncode == 0, log[-2000:]
    bits = (((1 << p) - 1) // (known or 1)).bit_length()
    assert f"GWNUM Stage1: target_bits={bits} mersenne={p}" in log, log[-1600:]
    if resume:
        assert ("1 in flight" if model == "m0" else "resume STAGE1 checkpoint @ bitnum=") in log, log[-1800:]
        assert not checkpoint.exists()
    return log


def rows(work):
    for line in next(work.glob("*.save")).read_text().splitlines():
        yield dict(v.strip().split("=", 1) for v in line.split(";") if "=" in v)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    exe, root = args.exe.resolve(strict=True), args.output.resolve()
    p, known = 12511, 30515054639
    n = ((1 << p) - 1) // known
    work = root / "m0"
    log = queue(exe, work, "m0", p, known, 64, 26)
    row, = rows(work)
    assert row["N"] == f"(1*2^{p}-1)/({known})"
    assert int(row["X"], 0) == mont.stage1(26, 64, n, 12 if "torsion=12" in log else 1)["x"]
    assert "ECMSTAGE2=" in (work / "worktodo.txt").read_text()
    print("PASS Montgomery cofactor")
    work = root / "e"
    log = queue(exe, work, "e", p, known, 64, 26, curves=2)
    assert "cpu_impl=gwnum chain=naf" in log
    points = list(rows(work))
    assert [int(row["SIGMA"]) for row in points] == [26, 27]
    for row in points:
        sigma, x = int(row["SIGMA"]), int(row["X"], 0)
        assert int(row["N"], 0) == n and 0 <= x < n
        assert int(row["CHECKSUM"]) == checksum(n, x, sigma, 64, row["STATUS"])
        _, rx, rz = stage1(n, sigma, 64)
        assert math.gcd(rz, n) == 1 and x * rz % n == rx
    assert "ECMSTAGE2=" in (work / "worktodo.txt").read_text()
    print("PASS Edwards cofactor")
    for model in ("m0", "e"):
        work = root / f"hit-{model}"
        queue(exe, work, model, 10271, 1568045550713, 3000, 26)
        result = json.loads((work / "results.json.txt").read_text())
        assert result["known-factors"] == ["1568045550713"]
        assert result["factors"] == ["20543"], result
        print("PASS", model, "known factor excluded, remaining factor 20543 found")

    # Supplying N alone must never infer a parent modulus from its width.
    for model in ("m0", "e"):
        work = root / f"general-{model}"
        work.mkdir()
        config = work / "ecm.toml"
        config.write_text('config_version = 4\n[shared]\nlog_file = ""\n[stage1]\n'
                          'handoff_mode = "off"\nexponent_cache_dir = "off"\n', encoding="utf-8")
        save = work / "input.save"
        run = subprocess.run([exe, "stage1", "--config", config, "--target", "cpu", "--impl", "gwnum",
                              "--param", model, "-sigma", "26", "-gpucurves", "1", "-save", save, "64", "64"],
                             cwd=work, input=str(n).encode(), stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, timeout=120)
        (work / "run.log").write_bytes(run.stdout)
        assert run.returncode == 0 and b"mersenne=0" in run.stdout, run.stdout[-1500:]
        ref, actual = next(rows(root / model)), next(rows(work))
        assert actual["SIGMA"] == ref["SIGMA"] == "26"
        assert actual["X"] == ref["X"]
        print("PASS", model, "general modulus matches projected cofactor")

    for model in ("m0", "e"):
        points = []
        for resume in (False, True):
            work = root / f"{model}-resume-{resume}"
            queue(exe, work, model, p, known, 30000, 26, resume=resume)
            row, = rows(work)
            points.append((row["SIGMA"], row["X"], row["CHECKSUM"]))
        assert points[0] == points[1]
        print("PASS", model, "resumed cofactor endpoint")

    # Fresh plans amortize larger tables as B1 increases. Check the first
    # transition on both sides and the remaining bands with a cofactor.
    for b1, expected in [(4999, 6), (5000, 7), (10000, 8), (20000, 9), (50000, 10)]:
        work = root / f"e-auto-{b1}"
        log = queue(exe, work, "e", p, known, b1, 26, window=0)
        assert f"window={expected}->{expected}" in log, log[-2000:]
    print("PASS Edwards automatic window bands")

    # A 3K low-headroom plan crosses many mixed additions and block ends.
    # Resume with the same window and compare the complete Stage2 record.
    saved = []
    for resume in (False, True):
        work = root / f"e-3k-{resume}"
        queue(exe, work, "e", 65521, 0, 10000, 26, window=0, resume=resume)
        row, = rows(work)
        saved.append(row)
    assert saved[0] == saved[1]
    print("PASS Edwards 3K resume")

    # On the long-chain Mersenne path, the automatic window should amortize
    # a larger precomputed table. Compare against the original small window.
    auto = root / "e-auto"
    log = queue(exe, auto, "e", p, known, 100000, 26, window=0)
    assert "window=10->10" in log, log[-2000:]
    fixed = root / "e-fixed"
    queue(exe, fixed, "e", p, known, 100000, 26, window=6)
    auto_row, = rows(auto)
    fixed_row, = rows(fixed)
    assert auto_row == fixed_row

    # The native budget includes simultaneous GMP replay. The former 34 MB
    # ceiling now fits two w10 plans. A smaller cap must still shrink to w9.
    room = root / "e-budget-native"
    log = queue(exe, room, "e", p, known, 100000, 26, curves=2, window=0,
                options="stage1_cpu_threads=2\nnaf_memory_mb=34\n")
    assert "workers=2->2 window=10->10" in log, log[-2000:]
    limited = root / "e-budget"
    log = queue(exe, limited, "e", p, known, 100000, 26, curves=2, window=0,
                options="stage1_cpu_threads=2\nnaf_memory_mb=25\n")
    assert list(rows(room)) == list(rows(limited))
    assert "workers=2->2 window=10->9" in log, log[-2000:]
    first, second = rows(limited)
    assert first == fixed_row and second["SIGMA"] == "27"

    # The product of odd-multiple denominators is noninvertible before
    # the main loop. Preserve host GCD replay, including on a large window.
    work = root / "e-dictionary-factor"
    queue(exe, work, "e", 16319, 0, 100, 20260924, window=12)
    assert json.loads((work / "results.json.txt").read_text())["factors"] == ["130553"]
    print("PASS Edwards automatic window and dictionary factor")

    for p, window in [(16319, 3), (32749, 9), (33013, 7), (65521, 6)]:
        work = root / f"full-{p}"
        queue(exe, work, "e", p, 0, 32, 26, window=window)
        n = (1 << p) - 1
        row, = rows(work)
        _, rx, rz = stage1(n, 26, 32)
        assert math.gcd(rz, n) == 1 and int(row["X"], 0) * rz % n == rx
        print("PASS Edwards", p, "window", window)


if __name__ == "__main__":
    main()
