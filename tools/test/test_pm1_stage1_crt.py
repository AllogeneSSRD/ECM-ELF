"""Verify CUDA P-1 type 12, its checkpoint, and its Prime95 handoff."""
import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from test_pm1_stage1_extend import prime_file
from test_pm1_stage1_queue import prime95_name, saved_residue
from test_stage1_ntt_task_batches import pausable_process


def setup(root, name, device, p, b1, backend, length=0, graph=4, interval=600):
    case = root / name
    case.mkdir()
    receiver = case / "prime95"
    receiver.mkdir()
    line = f"Pminus1=1,2,{p},-1,{b1},{2*b1}"
    (case / "worktodo.txt").write_text(line + "\n")
    (case / "ecm.toml").write_text(
        'config_version=4\n[shared]\nlog_file=""\ntune_file=""\n'
        'worktodo_file="worktodo.txt"\nfinished_file="finished.txt"\n[stage1]\n'
        f'target="gpu"\nstage1_gpu_device={device}\nntt_type_pm1={backend}\n'
        f'ntt_length={length}\nntt_window_bits={graph}\ncheckpoint_interval_seconds={interval}\n'
        f'prime95_save_dir={json.dumps(receiver.as_posix())}\n'
        f'prime95_worktodo_file={json.dumps((receiver / "worktodo.txt").as_posix())}\n'
        '[stage2]\nstage2_after_factored=1\n')
    return case, line


def run(exe, case, name="worker.log", errors=0):
    command = [exe, "--config", case / "ecm.toml"]
    with (case / name).open("wb") as output:
        status = subprocess.run(command, cwd=case, stdin=subprocess.DEVNULL,
                                stdout=output, stderr=subprocess.STDOUT, timeout=180)
    log = (case / name).read_text(errors="replace")
    assert not status.returncode, log
    assert re.search(rf"P-1 verified k=(\d+)/\1 errors={errors}\b", log), log
    assert re.search(r"pm1_stage1_progress: iter=(\d+)/\1 100\.00%", log), log
    return log


def endpoint(case, p, b1, line):
    archive = case / "pm1" / f"M{p}-B1-{b1}"
    name = prime95_name(p)
    residue = saved_residue(archive, p, b1)
    encoded = (archive / name).read_bytes()
    assert (case / "prime95" / name).read_bytes() == encoded
    assert (case / "prime95/worktodo.add").read_text().strip() == line
    assert (case / "finished.txt").read_text().startswith(line + " # P-1 Stage1 ")
    assert not (case / "worktodo.txt").read_text().strip()
    return residue, hashlib.sha256(encoded).hexdigest()


def stop_at_verified(exe, case):
    command = [exe, "--config", case / "ecm.toml"]
    output = case / "paused.log"
    with pausable_process(command, case, None, output) as (worker, stop):
        until = time.monotonic() + 90
        while b"P-1 verified k=" not in output.read_bytes():
            assert worker.poll() is None and time.monotonic() < until, output.read_bytes()
            time.sleep(.02)
        stop()
        assert worker.wait(timeout=90) != 0
    saved = re.findall(r"P-1 verified k=(\d+)/(\d+) errors=0", output.read_text(errors="replace"))
    k, total = map(int, saved[-1])
    assert 1 < k < total
    return k, total


def check(exe, root, device, p, b1, prpll_save):
    case, line = setup(root, "goldilocks", device, p, b1, 1)
    assert "shape=1:" in run(exe, case)
    expected, digest = endpoint(case, p, b1, line)
    print(f"M{p} B1={b1} type 1 endpoint sha256={digest}", flush=True)

    case, line = setup(root, "crt", device, p, b1, 12)
    log = run(exe, case)
    assert "length=393216" in log and "shape=12:" in log, log
    assert endpoint(case, p, b1, line) == (expected, digest)
    print(f"M{p} B1={b1} type 12 agrees with type 1", flush=True)

    if prpll_save:
        assert saved_residue(prpll_save, p, b1) == expected
        print(f"M{p} B1={b1} PRPLL Prime95 payload agrees", flush=True)
        checkpoints = sorted((prpll_save.parent / f"p1-{p}").glob("*.p1"))
        assert len(checkpoints) >= 3
        checkpoint = checkpoints[len(checkpoints)//2]
        with checkpoint.open("rb") as source:
            k, bits = map(int, re.search(rb" k=(\d+) bits=(\d+) err=0", source.readline()).groups())
        assert 1 < k < bits
        case, line = setup(root, "crt-from-prpll", device, p, b1, 12)
        owl = case / "pm1" / f"M{p}-B1-{b1}" / f"p1-{p}"
        owl.mkdir(parents=True)
        shutil.copyfile(checkpoint, owl / checkpoint.name)
        assert f"k={k}/{bits}" in run(exe, case)
        assert endpoint(case, p, b1, line) == (expected, digest)
        print(f"M{p} resumed the PRPLL checkpoint {k}/{bits}", flush=True)

    case, line = setup(root, "crt-resume", device, p, b1, 12, interval=.001)
    k, total = stop_at_verified(exe, case)
    log = run(exe, case, "resumed.log")
    assert f"k={k}/{total}" in log and "shape=12:" in log, log
    assert endpoint(case, p, b1, line) == (expected, digest)
    print(f"M{p} resumed at {k}/{total} with the same endpoint", flush=True)

    # A full-width canonical seed exercises both distinct-operand convolution
    # and Gerbicz. The power-of-two and radix-3 axes use different phase math.
    for length in (393216, 524288):
        case, line = setup(root, f"crt-extend-{length}", device, p, 9, 12, length, graph=0)
        modulus = (1 << p) - 1
        base = modulus - ((1 << (p-31)) + (1 << (p//2)) + 17)
        name = prime95_name(p) if length == 393216 else f"m{p}"
        (case / "prime95" / name).write_bytes(prime_file(p, 7, base))
        log = run(exe, case)
        assert f"length={length}" in log and "B1=7 -> 9 K_bits=3" in log, log
        exponent = math.lcm(*range(1, 10)) // math.lcm(*range(1, 8))
        # Expand the sparse seed and fold each term using 2**p == 1 mod M.
        expected = 0
        for high in range(exponent + 1):
            for mid in range(exponent - high + 1):
                coefficient = (math.comb(exponent, high) * math.comb(exponent - high, mid)
                               * 17**(exponent - high - mid))
                expected += coefficient << ((high * (p-31) + mid * (p//2)) % p)
        assert endpoint(case, p, 9, line)[0] == expected % modulus
        print(f"M{p} NTT {length}, B1=7 -> 9 matches independent modular power", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", type=int, required=True)
    ap.add_argument("--p", type=int, default=20000003)
    ap.add_argument("--b1", type=int, default=8192)
    ap.add_argument("--prpll-save", type=Path)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=f"regression-gpu{args.device}-", dir=args.output)).resolve()
    print(root, flush=True)
    check(args.exe.resolve(strict=True), root, args.device, args.p, args.b1, args.prpll_save)
