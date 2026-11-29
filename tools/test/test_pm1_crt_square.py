"""Check the full CUDA CRT square against independently computed residues."""
import argparse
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


def check_wide(exe, directory, device):
    rejected = directory / "unsafe.bin"
    result = subprocess.run(
        [exe, str(device), "20000003", "262144", "1", "3", rejected],
        cwd=directory, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
    )
    assert result.returncode != 0 and "coefficient bound" in result.stderr
    assert not rejected.exists()
    for steps, scale, fixture in ((9, 3, "--verify"), (2, 1, "--verify-near")):
        outputs = []
        for length in (524288, 393216):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--wide", action="store_true", help="include both 20M shapes against GMP")
    args = parser.parse_args()
    exe = args.exe.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="pm1-crt-square-") as path:
        directory = Path(path).resolve()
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
