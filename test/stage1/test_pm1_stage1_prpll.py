"""Exercise CUDA P-1 types 71 and 74, including cross-backend resume."""
import argparse
import math
import os
from pathlib import Path
import subprocess
import tempfile

from test_pm1_stage1_crt import endpoint, prime_file, run, setup, stop_at_verified
from test_pm1_stage1_queue import prime95_name


def correlated_residue(p, length):
    packed = bytearray()
    bucket = used = previous = 0
    for i in range(1, length + 1):
        boundary = (i * p + length - 1) // length
        width = boundary - previous
        previous = boundary
        bucket |= ((1 << (width - 1)) - 1) << used
        used += width
        count = used // 8
        packed.extend((bucket & ((1 << (8 * count)) - 1)).to_bytes(count, "little"))
        bucket >>= 8 * count
        used %= 8
    if used:
        packed.append(bucket)
    return int.from_bytes(packed, "little")


def check_guarded(exe, root, device, p, b1, expect_fallback=False):
    length = 393216
    expected = None
    for backend in (1, 74):
        case, line = setup(root, f"normal-{backend}", device, p, b1, backend,
                           length if backend == 74 else 0)
        log = run(exe, case, errors=int(backend == 74 and expect_fallback))
        if backend == 1:
            expected = endpoint(case, p, b1, line)
        else:
            assert "length=393216" in log and "pipeline=prpll-fft323161-guarded" in log, log
            assert ("switching from guarded FFT323161" in log) == expect_fallback, log
            assert endpoint(case, p, b1, line) == expected
    # Width 1 exercises single-bit entry and exit. Width 3 also leaves a
    # partial window for common Gerbicz chunk lengths.
    if not expect_fallback:
        for graph in (1, 3):
            case, line = setup(root, f"guarded-graph-{graph}", device, p, b1, 74, length, graph)
            log = run(exe, case)
            assert f"graph={graph} " in log and "switching from guarded FFT323161" not in log, log
            assert endpoint(case, p, b1, line) == expected
    print(f"M{p} guarded 384K agrees with the exact P-1 backend", flush=True)

    # All positive balanced digits maximize the wrapped coefficient and stress
    # the approximate quotient. The fallback must start from the old residue.
    base = correlated_residue(p, length)
    case, line = setup(root, "guard-fallback", device, p, 9, 74, length)
    (case / "prime95" / prime95_name(p)).write_bytes(prime_file(p, 7, base))
    log = run(exe, case, errors=1)
    assert "switching from guarded FFT323161 to Goldilocks at verified k=1" in log, log
    assert "FP32 quotient or roundoff exceeded" in log and "shape=1:" in log, log
    case_exact, exact_line = setup(root, "extension-reference", device, p, 9, 1)
    (case_exact / "prime95" / prime95_name(p)).write_bytes(prime_file(p, 7, base))
    run(exe, case_exact)
    assert endpoint(case, p, 9, line) == endpoint(case_exact, p, 9, exact_line)
    print(f"M{p} rejects an unsafe quotient and completes the exact extension", flush=True)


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

    unsafe_length = 131072 if p > 5_000_000 else 1048576
    case, line = setup(root, "unsafe-length", device, p, b1, 71, unsafe_length)
    result = subprocess.run([exe, "--config", case / "ecm.toml"], cwd=case,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
    (case / "worker.log").write_bytes(result.stdout)
    assert b"no legal short-carry PRPLL shape" in result.stdout, result.stdout
    assert (case / "worktodo.txt").read_text().strip() == line
    finished = case / "finished.txt"
    assert not finished.exists() or not finished.read_text().strip()
    assert not (case / "prime95" / "worktodo.add").exists()
    print(f"M{p} unsafe {unsafe_length}-point plan rejected without completing or publishing work", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", required=True, type=int)
    parser.add_argument("--p", type=int, default=20000003)
    parser.add_argument("--b1", type=int, default=4096)
    parser.add_argument("--guarded", action="store_true", help="check guarded type 74 and the exact fallback")
    parser.add_argument("--expect-guard-fallback", action="store_true",
                        help="expect the ordinary assignment to trigger the guard as well")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=f"prpll-gpu{args.device}-", dir=args.output)).resolve()
    print(root, flush=True)
    os.environ["ECM_PRPLL_KERNEL_CACHE_DIR"] = str(root / "cache")
    exe = args.exe.resolve(strict=True)
    if args.guarded:
        check_guarded(exe, root, args.device, args.p, args.b1, args.expect_guard_fallback)
    else:
        check(exe, root, args.device, args.p, args.b1)
