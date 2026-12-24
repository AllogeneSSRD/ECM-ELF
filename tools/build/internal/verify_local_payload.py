"""Validate staged native local payloads and verify the installed bytes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(128 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect(dumpbin, switch, path):
    result = subprocess.run([dumpbin, "/nologo", switch, path], check=True, capture_output=True)
    return result.stdout.lower()


def inspect_images(dumpbin, root, files):
    dependencies = inspect(dumpbin, "/dependents", root / "ecm.exe")
    imports = re.findall(rb"(?mi)^\s+([a-z0-9_+.-]+\.dll)\s*$", dependencies)
    if any(name.startswith((b"ecm_cuda", b"ecm_opencl", b"opencl", b"nvcuda", b"cudart", b"nvrtc", b"gwnum"))
           for name in imports):
        raise ValueError("The unified host must dynamically load optional backends")
    host_exports = inspect(dumpbin, "/exports", root / "ecm.exe")
    if any(name not in host_exports for name in (b"ecm_stage_cli_worker", b"ecm_combined_stage2_worker")):
        raise ValueError("The host is missing its unified stage entry markers")
    for name in ("ecm_cuda.dll", "ecm_opencl.dll"):
        if name in files:
            exports = inspect(dumpbin, "/exports", root / name)
            if b"ecm_stage1_query" not in exports or b"ecm_stage2_query" not in exports:
                raise ValueError(f"{name} lacks one of its Stage1/Stage2 entry points")
    if "ecm_cuda.dll" in files:
        for pattern in (r"nvrtc64_\w+\.dll", r"nvrtc-builtins64_\w+\.dll"):
            if sum(re.fullmatch(pattern, name) is not None for name in files) != 1:
                raise ValueError(f"CUDA Stage1 FFT3161 requires exactly one runtime matching {pattern}")
    exports = inspect(dumpbin, "/exports", root / "gwnum.dll")
    if b"ecm_gwnum_get_api" not in exports or b"ecm_gw_stage2_get_api" not in exports:
        raise ValueError("gwnum.dll lacks one of its Stage1/Stage2 APIs")


def check_payload(root, files, jobs, interval, expected=None, install_from=None, quiet=False):
    root = root.resolve(strict=True)
    if len(set(files)) != len(files):
        raise ValueError("Duplicate payload path")
    if expected is not None and set(expected) != set(files):
        raise ValueError("The installed payload set differs from the manifest")

    def checked_path(name):
        path = (root / name).resolve()
        if not path.is_relative_to(root) or path != root / name or Path(name).anchor:
            raise ValueError(f"Payload path escapes {root}: {name}")
        return path

    if install_from:
        install_from = install_from.resolve(strict=True)
        # On Windows resolve() can see a partially created parent during a fresh install.
        for parent in {Path(name).parent for name in files}:
            checked_path(parent).mkdir(parents=True, exist_ok=True)

    def check(name):
        path = checked_path(name)
        digest = sha256(path) if path.is_file() else None
        if install_from and digest != expected[name]:
            source = (install_from / name).resolve(strict=True)
            if not source.is_relative_to(install_from):
                raise ValueError(f"Staged path escapes {install_from}: {name}")
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
            try:
                shutil.copyfile(source, temporary)
                if sha256(temporary) != expected[name]:
                    raise ValueError(f"Staged payload changed: {name}")
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
            digest = sha256(path)
        if digest is None or (expected is not None and expected[name] != digest):
            raise ValueError(f"Installed payload hash mismatch: {name}")
        return name, digest

    if not quiet:
        print(f"== Verify {len(files)} local files with {jobs} workers ==", flush=True)
    hashes = {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for index, (name, digest) in enumerate(pool.map(check, files), 1):
            hashes[name] = digest
            if not quiet and (index == 1 or index % interval == 0 or index == len(files)):
                print(f"   Checked {index}/{len(files)}", flush=True)
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "plan", "hashes"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--dumpbin", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--install-from", type=Path)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or args.interval < 1:
        parser.error("jobs and interval must be positive")
    root = args.root.resolve(strict=True)
    files = json.loads(args.plan.read_text(encoding="utf-8"))["files"]
    expected = json.loads(args.hashes.read_text(encoding="utf-8")) if args.verify else None
    if args.install_from and not args.verify:
        parser.error("--install-from requires --verify")
    if args.dumpbin:
        inspect_images(args.dumpbin, root, files)

    hashes = check_payload(root, files, args.jobs, args.interval, expected, args.install_from, args.quiet)
    if not args.verify:
        args.hashes.write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
