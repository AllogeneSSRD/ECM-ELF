"""Exercise CUDA P-1 types 71 and 74, including cross-backend resume."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import tempfile

from test_pm1_stage1_crt import endpoint, prime_file, run, setup, stop_at_verified
from test_pm1_stage1_queue import prime95_name


def check(exe, root, device, p, b1):
    case, line = setup(root, "goldilocks", device, p, b1, 1)
    assert "shape=1:" in run(exe, case)
    expected = endpoint(case, p, b1, line)
    print(f"M{p} B1={b1} type 1 Prime95 SHA-256 {expected[1]}", flush=True)

    for backend, other in ((71, 74), (74, 71)):
        case, line = setup(root, f"type-{backend}", device, p, b1, backend, interval=.001)
        k, total = stop_at_verified(exe, case)
        assert f"shape={backend}:" in (case / "paused.log").read_text(errors="replace")
        config = case / "ecm.toml"
        config.write_text(config.read_text().replace(f"ntt_type_pm1={backend}", f"ntt_type_pm1={other}"))
        log = run(exe, case, "resumed.log")
        assert f"k={k}/{total}" in log and f"shape={other}:" in log, log
        assert endpoint(case, p, b1, line) == expected
        print(f"M{p} {backend} -> {other} resumed {k}/{total}, same Prime95 save", flush=True)

    # B1 7 -> 9 raises an arbitrary dense residue to LCM(1..9) / LCM(1..7) = 6.
    # Expand the sparse negative representation independently, folding each term.
    modulus = (1 << p) - 1
    base = modulus - ((1 << (p - 31)) + (1 << (p // 2)) + 17)
    exponent = 6
    expected_extension = 0
    for high in range(exponent + 1):
        for mid in range(exponent - high + 1):
            coefficient = (math.comb(exponent, high) * math.comb(exponent - high, mid)
                           * 17**(exponent - high - mid))
            expected_extension += coefficient << ((high * (p - 31) + mid * (p // 2)) % p)
    for backend in (71, 74):
        case, line = setup(root, f"extend-{backend}", device, p, 9, backend, graph=0)
        (case / "prime95" / prime95_name(p)).write_bytes(prime_file(p, 7, base))
        log = run(exe, case)
        assert f"shape={backend}:" in log and "graph=0" in log and "B1=7 -> 9 K_bits=3" in log, log
        assert endpoint(case, p, 9, line)[0] == expected_extension % modulus
        print(f"M{p} type {backend} B1=7 -> 9 agrees with independent modular power", flush=True)

    case, line = setup(root, "unsafe-plan", device, p, b1, 71)
    plans = case / "plans"
    plan = plans / str(device) / "71" / str(p) / "plan.txt"
    plan.parent.mkdir(parents=True)
    # At M20000003, 512K would require 102 coefficient bits.
    unsafe_length = 524288 if p == 20000003 else (p + 49) // 50
    plan.write_text(f"ECM_PRPLL_PLAN_V2\n71 {p} {unsafe_length} 89\n0 0 0 0 0 0 0\n")
    result = subprocess.run([exe, "--config", case / "ecm.toml"], cwd=case,
                            env={**os.environ, "ECM_PRPLL_PLAN_DIR": str(plans)},
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
    (case / "worker.log").write_bytes(result.stdout)
    assert b"plan exceeds the centered CRT bound" in result.stdout, result.stdout
    assert (case / "worktodo.txt").read_text().strip() == line
    finished = case / "finished.txt"
    assert not finished.exists() or not finished.read_text().strip()
    assert not (case / "prime95" / "worktodo.add").exists()
    print(f"M{p} unsafe {unsafe_length}-point plan rejected without completing or publishing work", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--plans", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", required=True, type=int)
    parser.add_argument("--p", type=int, default=20000003)
    parser.add_argument("--b1", type=int, default=4096)
    args = parser.parse_args()
    os.environ["ECM_PRPLL_PLAN_DIR"] = str(args.plans.resolve(strict=True))
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=f"prpll-gpu{args.device}-", dir=args.output)).resolve()
    print(root, flush=True)
    check(args.exe.resolve(strict=True), root, args.device, args.p, args.b1)
