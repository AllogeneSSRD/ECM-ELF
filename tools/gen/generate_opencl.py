"""Reproduce production PARAM3 sources or stage the large benchmark kernels."""
import argparse
from pathlib import Path
import tempfile


def production(root):
    import gen_mont_fips
    import gen_mont_unroll
    import gen_mp_addsub_bits_stage1
    import gen_special_mult_unroll

    gen_mont_unroll.generate(root / "mont_mul")
    gen_mont_fips.generate(root / "mont_mul")
    gen_mp_addsub_bits_stage1.generate(root)
    gen_special_mult_unroll.generate(root / "special_mult")


def benchmark(root):
    import gen_mp_add_mod_unroll
    import gen_mp_sub_mod_unroll

    for module in (gen_mp_add_mod_unroll, gen_mp_sub_mod_unroll):
        module.generate(root / "bench/mp_addsub/generated" / module.NAME)


def managed(root, bench):
    # Only these families belong to this generator. Preserve unrelated resources.
    if bench:
        patterns = ("bench/mp_addsub/generated/*_fused_unroll_manual.cl",)
    else:
        patterns = ("add_mod/add_mod_asm_*", "add_mod/add_mod_unroll_*",
                    "sub_mod/sub_mod_asm_*", "sub_mod/sub_mod_unroll_*", "common/asm_common.h.cl",
                    "mont_mul/mont_mul_unroll_*b*.cl", "mont_mul/mont_mul_fips_*b.cl",
                    "special_mult/special_mult_unroll_*.cl")
    manual = {"mont_mul/mont_mul_unroll_4096b.cl", "mont_mul/mont_mul_fips_4096b.cl"}
    return {path.relative_to(root).as_posix() for pat in patterns for path in root.glob(pat)} - manual


def check(root, bench):
    with tempfile.TemporaryDirectory() as folder:
        expected = Path(folder)
        (benchmark if bench else production)(expected)
        files = {p.relative_to(expected).as_posix() for p in expected.rglob("*") if p.is_file()}
        actual = managed(root, bench)
        differences = [f"missing {p}" for p in sorted(files - actual)]
        differences += [f"extra {p}" for p in sorted(actual - files)]
        for name in sorted(files & actual):
            # Git text checkouts can have CRLF or LF. Preserve every other byte.
            if (root / name).read_bytes().replace(b"\r\n", b"\n") != (expected / name).read_bytes().replace(b"\r\n", b"\n"):
                differences.append(f"changed {name}")
        if differences:
            raise SystemExit("\n".join(differences))
        print(f"PASS {len(files)} generated OpenCL files under {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true", help="emit the two large benchmark sources only")
    parser.add_argument("--output", type=Path, help="logical OpenCL resource root")
    parser.add_argument("--check", action="store_true", help="regenerate in isolation and compare")
    args = parser.parse_args()
    if args.bench and not args.output:
        parser.error("--bench requires --output")
    root = args.output or Path(__file__).resolve().parents[2] / "src/opencl/resources"
    if args.check:
        check(root, args.bench)
    else:
        (benchmark if args.bench else production)(root)


if __name__ == "__main__":
    main()
