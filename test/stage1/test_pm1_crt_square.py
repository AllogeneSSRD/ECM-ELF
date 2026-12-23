"""Check the full CUDA CRT square against independently computed residues."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def check(exe, directory, device, p, length, scale, *, initial=3, fixture="default"):
    result = directory / f"M{p}-{length}-{scale}-{fixture}.bin"
    width = (p + 7) // 8
    command = [exe, str(device), str(p), str(length), "3", str(scale), result]
    if fixture != "default":
        seed = directory / f"input-{fixture}.bin"
        seed.write_bytes(initial.to_bytes(width, "little"))
        command.append(seed)
    probe = subprocess.run(
        command, cwd=directory, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=120,
    )
    assert probe.returncode == 0, probe.stdout + probe.stderr
    modulus = (1 << p) - 1
    expected = initial
    for _ in range(3):
        expected = expected * expected * scale % modulus
    assert result.read_bytes() == expected.to_bytes(width, "little")


def check_wide(exe, directory, device, exact=False):
    rejected = directory / "unsafe.bin"
    result = subprocess.run(
        [exe, str(device), "20000003", "262144", "1", "3", rejected],
        cwd=directory, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
    )
    reason = "unsupported exact probe length" if exact else "coefficient bound"
    assert result.returncode != 0 and reason in result.stderr
    assert not rejected.exists()
    for steps, scale, fixture in ((9, 3, "--verify"), (2, 1, "--verify-near")):
        outputs = []
        for length in (524288, 589824 if exact else 393216):
            result = directory / f"20m-{length}-{scale}.bin"
            command = [exe, str(device), "20000003", str(length), str(steps), str(scale), result, fixture]
            if scale == 3:
                command.append("--graph4")
            probe = subprocess.run(
                command,
                cwd=directory, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=180,
            )
            assert probe.returncode == 0 and "verified=GMP" in probe.stdout, probe.stdout + probe.stderr
            assert f"graph={4 if scale == 3 else 0}" in probe.stdout, probe.stdout
            print(probe.stdout.strip(), flush=True)
            outputs.append(result.read_bytes())
        assert outputs[0] == outputs[1]


def check_exact_limits(exe, directory, device):
    # The odd number of carry segments leaves one unpaired segment.
    for p, length in ((24 * 589824, 589824), (24 * 524288, 524288),
                      (20004913, 589824), (20004913, 524288),
                      (20643840, 589824), (20971520, 524288)):
        destination = directory / f"limit-{p}-{length}.bin"
        run = subprocess.run(
            [exe, str(device), str(p), str(length), "5", "3", destination, "--verify-near", "--graph4"],
            cwd=directory, text=True, capture_output=True, timeout=120,
        )
        assert run.returncode == 0 and "verified=GMP" in run.stdout, run.stdout + run.stderr
    destination = directory / "pfa9-outside-bound.bin"
    run = subprocess.run(
        [exe, str(device), "20643841", "589824", "1", "1", destination],
        cwd=directory, text=True, capture_output=True, timeout=30,
    )
    assert run.returncode != 0 and "coefficient bound" in run.stderr
    assert not destination.exists()


def check_carry_scan_boundary(exe, directory, device):
    # 1024 and 1025 carry segments exercise a full scan tile and the next pass.
    for p in (8388608, 8388621):
        destination = directory / f"carry-scan-{p}.bin"
        run = subprocess.run(
            [exe, str(device), str(p), "524288", "9", "3", destination, "--verify", "--graph4"],
            cwd=directory, text=True, capture_output=True, timeout=120,
        )
        assert run.returncode == 0 and "verified=GMP" in run.stdout, run.stdout + run.stderr


def check_correlated(exe, directory, device, lengths=(589824, 524288), *, env=None):
    p, words = 20000003, 524288
    source = directory / "correlated.bin"
    packed = bytearray()
    pending = bits = previous = 0
    for i in range(1, words + 1):
        boundary = (i * p + words - 1) // words
        width = boundary - previous
        previous = boundary
        pending |= ((1 << (width - 1)) - 1) << bits
        bits += width
        whole = bits // 8
        packed.extend((pending & ((1 << (8 * whole)) - 1)).to_bytes(whole, "little"))
        pending >>= 8 * whole
        bits %= 8
    if bits:
        packed.append(pending)
    source.write_bytes(packed)
    for length in lengths:
        destination = directory / f"correlated-{length}.bin"
        run = subprocess.run(
            [exe, str(device), str(p), str(length), "5", "1", destination, source, "--verify-input", "--graph4"],
            cwd=directory, text=True, capture_output=True, timeout=120, env=env,
        )
        assert run.returncode == 0 and "verified=GMP" in run.stdout, run.stdout + run.stderr


def check_type13(exe, directory, device):
    env = {**os.environ, "ECM_PM1_EXACT_TYPE": "13"}
    for p, length, scale, fixture in (
        (19398656, 524288, 3, "--verify"),
        (20000003, 1048576, 3, "--verify"),
        (20971520, 1048576, 1, "--verify-near"),
    ):
        for fusion in ("carry", "terminal"):
            output = directory / f"type13-{p}-{fusion}.bin"
            command = [exe, str(device), str(p), str(length), "5", str(scale), output, fixture, "--graph4"]
            run = subprocess.run(command, cwd=directory, text=True, capture_output=True, timeout=120,
                                 env={**env, "ECM_PM1_EXACT_FUSION": fusion})
            assert run.returncode == 0 and "verified=GMP" in run.stdout, run.stdout + run.stderr
    rejected = directory / "type13-unsafe.bin"
    for p in (19398657, 20000003):
        run = subprocess.run([exe, str(device), str(p), "524288", "1", "1", rejected], cwd=directory,
                             env=env, text=True, capture_output=True, timeout=30)
        assert run.returncode != 0 and "coefficient bound" in run.stderr, run.stdout + run.stderr
        assert not rejected.exists()


def check_outer_slab(exe, directory, device):
    length = 589824
    common = {**os.environ, 'ECM_PM1_EXACT_HEIGHT_THREADS': '64',
              'ECM_PM1_EXACT_PACK_LAYERS': '3', 'ECM_PM1_EXACT_FUSION': 'joint'}
    for layers, height, mode, p, scale, fixture in (
        (6, 6, 'split-shuttle', 20000003, 3, '--verify'),
        (7, 5, 'split-shuttle', 20004913, 1, '--verify-near'),
        (8, 6, 'rows', 20000003, 3, '--verify'),
        (9, 6, 'rows', 20643840, 1, '--verify-near'),
        (9, 6, 'rows-direct', 20643840, 3, '--verify'),
    ):
        env = {**common, 'ECM_PM1_EXACT_OUTER_MAX': str(layers),
               'ECM_PM1_EXACT_HEIGHT': str(height), 'ECM_PM1_EXACT_CARRY_FUSED': mode}
        output = directory / f'slab-{layers}-{mode}.bin'
        run = subprocess.run([exe, str(device), str(p), str(length), '5', str(scale), output, fixture, '--graph4'],
                             cwd=directory, text=True, capture_output=True, timeout=120, env=env)
        assert run.returncode == 0 and 'verified=GMP' in run.stdout, run.stdout + run.stderr
    check_correlated(exe, directory, device, lengths=(length,), env={**common, 'ECM_PM1_EXACT_OUTER_MAX': '9',
                     'ECM_PM1_EXACT_HEIGHT': '6', 'ECM_PM1_EXACT_CARRY_FUSED': 'rows'})


def check_split_radix9(exe, directory, device):
    length = 589824
    env = {**os.environ, 'ECM_PM1_EXACT_HEIGHT_RADIX9': 'split', 'ECM_PM1_EXACT_HEIGHT_THREADS': '128',
           'ECM_PM1_EXACT_PACK_LAYERS': '3', 'ECM_PM1_EXACT_OUTER_MAX': '9',
           'ECM_PM1_EXACT_FUSION': 'joint', 'ECM_PM1_EXACT_CARRY_FUSED': 'split-shuttle'}
    for p, height, scale, fixture, graph in (
        (20000003, 5, 3, '--verify', True),
        (20643840, 6, 1, '--verify-near', True),
        (20004913, 7, 3, '--verify', False),
    ):
        output = directory / f'height-radix9-{height}.bin'
        command = [exe, str(device), str(p), str(length), '5', str(scale), output, fixture]
        if graph:
            command.append('--graph4')
        run = subprocess.run(command, cwd=directory, text=True, capture_output=True, timeout=120,
                             env={**env, 'ECM_PM1_EXACT_HEIGHT': str(height)})
        assert run.returncode == 0 and 'verified=GMP' in run.stdout, run.stdout + run.stderr
    check_correlated(exe, directory, device, lengths=(length,), env={**env, 'ECM_PM1_EXACT_HEIGHT': '6'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--wide", action="store_true", help="include both 20M shapes against GMP")
    parser.add_argument("--exact-ntt", action="store_true", help="check the two fixed exact-field GPU prototypes")
    parser.add_argument("--type13", action="store_true", help="check the exact M31 and Goldilocks probe")
    parser.add_argument("--outer-slab", action="store_true", help="check PFA9 block-local outer passes")
    parser.add_argument("--split-radix9", action="store_true", help="check distributed PFA9 height products")
    args = parser.parse_args()
    exe = args.exe.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="pm1-crt-square-") as path:
        directory = Path(path).resolve()
        if args.split_radix9:
            check_split_radix9(exe, directory, args.device)
            print("PASS CUDA split radix-9 height and correlated input")
            return
        if args.outer_slab:
            check_outer_slab(exe, directory, args.device)
            print("PASS CUDA PFA9 outer slabs and correlated input")
            return
        if args.type13:
            check_type13(exe, directory, args.device)
            print("PASS CUDA type 13 M31/Goldilocks squares and coefficient bounds")
            return
        if args.exact_ntt:
            check_wide(exe, directory, args.device, exact=True)
            check_exact_limits(exe, directory, args.device)
            check_carry_scan_boundary(exe, directory, args.device)
            check_correlated(exe, directory, args.device)
            print("PASS CUDA PFA9 dual-field and 512K triple-field squares")
            return
        check(exe, directory, args.device, 257, 32, 3)
        check(exe, directory, args.device, 257, 32, 3,
              initial=(1 << 257) - 11, fixture="carry-ring")
        check(exe, directory, args.device, 1249, 32, 1,
              initial=(1 << 1249) - 59, fixture="wide-crt-coefficients")
        check(exe, directory, args.device, 1543, 768, 3,
              initial=(1 << 1543) - 11, fixture="three-planes")
        if args.wide:
            check_wide(exe, directory, args.device)
    print("PASS CUDA Goldilocks/M61 full square and multiply by 3")


if __name__ == "__main__":
    main()
