"""Check PARAM3 reproducibility, benchmark staging and optional Android package contents."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "tools/gen/generate_opencl.py"


def generate(*args, errors=()):
    result = subprocess.run([sys.executable, "-B", GENERATOR, *args],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if errors:
        assert result.returncode and all(item in result.stdout for item in errors), result.stdout
    elif result.returncode:
        raise RuntimeError(result.stdout)
    elif result.stdout:
        print(result.stdout.strip())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tree(folder):
    return {p.relative_to(folder).as_posix(): digest(p.read_bytes())
            for p in folder.rglob("*") if p.is_file()}


def assets(path):
    prefix = "assets/kernels/opencl/"
    with zipfile.ZipFile(path) as apk:
        names = [n for n in apk.namelist() if n.startswith(prefix) and not n.endswith("/")]
        assert names and len(names) == len(set(names)), "missing or duplicate APK resources"
        return {n[len(prefix):]: digest(apk.read(n)) for n in names}


def compare(actual, expected):
    differences = [n for n in sorted(actual.keys() | expected.keys()) if actual.get(n) != expected.get(n)]
    assert not differences, differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, help="desktop build containing opencl_resources")
    parser.add_argument("--apk", type=Path)
    parser.add_argument("--baseline-apk", type=Path)
    args = parser.parse_args()
    if args.baseline_apk and not args.apk:
        parser.error("--baseline-apk requires --apk")

    generate("--check")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        generate("--output", root)
        generate("--output", root, "--check")
        add = root / "add_mod/add_mod_unroll_256b.cl"
        add.rename(add.with_name("add_mod_unroll_extra.cl"))
        (root / "common/asm_common.h.cl").write_bytes(b"changed")
        generate("--output", root, "--check", errors=("missing add_mod/add_mod_unroll_256b.cl",
                 "extra add_mod/add_mod_unroll_extra.cl", "changed common/asm_common.h.cl"))
        print("PASS missing, extra and changed production resources rejected")
        bench = root / "generated"
        generate("--bench", "--output", bench)
        generated = tree(bench)
        assert len(generated) == 2
        production = tree(ROOT / "src/opencl/resources")
        resources = {}
        for layer in (production, {"bench/" + k: v for k, v in tree(ROOT / "kernels/opencl/bench").items()},
                      generated, tree(ROOT / "Android/ECM/app/src/main/assets/kernels/opencl")):
            duplicates = layer.keys() & resources.keys()
            assert not duplicates, duplicates
            resources.update(layer)
        if args.build:
            payload = args.build / "opencl_resources"
            generate("--bench", "--output", payload, "--check")
            for name, sha in {**production, **generated}.items():
                assert digest((payload / name).read_bytes()) == sha, name
        if args.apk:
            actual = assets(args.apk)
            compare(actual, resources)
            if args.baseline_apk:
                compare(actual, assets(args.baseline_apk))
        print(f"PASS {len(resources)} unique logical paths" + (" and APK SHA-256" if args.apk else ""))


if __name__ == "__main__":
    main()
