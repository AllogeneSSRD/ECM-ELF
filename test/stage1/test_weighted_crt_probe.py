"""Exercise the CUDA weighted CRT probe and its GMP oracle."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--linear", action="store_true")
    parser.add_argument("--follow-up", action="store_true", help="also check single prime, packed M61 and NAF")
    args = parser.parse_args()
    exe = str(args.exe.resolve())
    shapes = (
        (5000, 256), (9689, 384), (11213, 512), (19937, 1024),
        (32003, 1536), (44497, 2048), (49999, 2048), (50000, 2048), (50000, 4096),
    )
    checks = 0

    def probe(bits, length, batch, mode, op, seed, reject=None):
        command = [exe, str(args.device), str(bits), str(length), str(batch), mode, op, "2", str(seed)]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if reject:
            if result.returncode == 0 or reject not in result.stderr:
                raise RuntimeError(f"expected {reject!r} for {command}\n{result.stdout}{result.stderr}")
            return 0
        if op == "double":
            phases = ("xyz_forward", "efgh_inverse", "efgh_forward", "xyz_inverse", "double")
            threads = 128 if length == 512 and batch >= 128 else 256
            prefix = f"length={length} threads={threads} phase="
            if result.returncode or not all(f"{prefix}{phase} columns=32 us_per_column=" in result.stdout
                                            for phase in phases):
                raise RuntimeError(f"failed {command}\n{result.stdout}{result.stderr}")
            return 7 * batch  # Four factors and three final coordinates checked before timing.
        expected = batch * {"edwards": 4, "naf": 2, "mul": 1, "linear": 1}[op]
        if result.returncode or f"gmp_outputs={expected} " not in result.stdout:
            raise RuntimeError(f"failed {command}\n{result.stdout}{result.stderr}")
        return expected

    for bits, length in shapes:
        modes = ["crt", "crt-warp", "crt-radix4"]
        if length % 3:
            modes += ["gold", "gold-radix2"]
        for mode in modes:
            for op in ("mul", "edwards"):
                checks += probe(bits, length, 5, mode, op, 28)
    for mode in ("gold", "gold-radix2", "crt", "crt-warp", "crt-radix4"):
        checks += probe(5000, 256, 1, mode, "mul", 2**32 - 1)
    checks += probe(19937, 768, 5, "crt-radix4", "mul", 29)
    probe(19937, 768, 5, "crt-radix4", "edwards", 29, reject="coefficient bound exceeds")
    probe(49999, 1536, 5, "crt-radix4", "mul", 28, reject="unsupported probe geometry")
    # Exercise each carry width, exact multiples of 32, and the fused ceiling.
    for bits in (5000, 8192, 8193, 16384, 16385, 19937, 24576, 24577, 25524):
        checks += probe(bits, 1024, 7, "type20", "double", 29)
    ceilings = {512: 13018, 768: 19290, 1024: 25524, 1536: 37812, 2048: 50025}
    for length, cap in ceilings.items():
        checks += probe(cap, length, 7, "type20", "double", 30)
        probe(cap + 1, length, 7, "type20", "double", 30, reject="requires type20")
    for batch in (127, 128):
        checks += probe(12511, 512, batch, "type20", "double", 31)
    probe(9689, 384, 7, "type20", "double", 29, reject="requires type20")
    rejects = 3 + len(ceilings)
    if args.linear:
        for bits in (5000, 26000, 50000):
            for mode in ("gold", "baby-koala", "koala-teddy"):
                checks += probe(bits, 0, 5, mode, "linear", 28)
        probe(26000, 2048, 5, "baby-koala", "linear", 29, reject="padding exceed")
        rejects += 1
    if args.follow_up:
        for bits in (5000, 26000, 50000):
            checks += probe(bits, 0, 5, "baby", "linear", 28)
        checks += probe(44497, 6144, 5, "q1", "edwards", 28)
        checks += probe(49999, 6144, 5, "q1", "mul", 28)
        checks += probe(49999, 12288, 5, "q1", "edwards", 28)
        checks += probe(44497, 2048, 5, "m61", "edwards", 28)
        checks += probe(49999, 2048, 5, "m61", "mul", 28)
        probe(49999, 2048, 5, "q1", "mul", 28, reject="coefficient bound exceeds")
        probe(49999, 2048, 5, "m61", "edwards", 28, reject="coefficient bound exceeds")
        rejects += 2
        for bits, gold_length, crt_length in ((5003, 256, 192), (9689, 512, 384), (19937, 1024, 1024),
                                                (44497, 2048, 2048)):
            checks += probe(bits, gold_length, 2, "gold", "naf", 26)
            checks += probe(bits, crt_length, 2, "crt-radix4", "naf", 26)
    print(f"CUDA device {args.device}: {checks} GMP-checked outputs, {rejects} rejected shapes")


if __name__ == "__main__":
    main()
