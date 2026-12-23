"""Windows Stage1 DLL load, dependency and Edwards save equivalence checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "plugin", "baseline", "dumpbin", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cuda", type=Path, help="CUDA module build directory")
    parser.add_argument("--cuda-baseline", type=Path, help="static ecm_cuda.exe")
    parser.add_argument("--cuda-device", type=int, default=0)
    args = parser.parse_args()
    if bool(args.cuda) != bool(args.cuda_baseline):
        parser.error("--cuda and --cuda-baseline must be supplied together")
    cpu, plugin, out = (path.resolve() for path in (args.cpu, args.plugin, args.output))
    baseline = args.baseline.resolve()
    image = plugin / "ecm_opencl.dll"
    resources = image.parent / "resource/opencl"
    out.mkdir(parents=True)
    env = {key: value for key, value in os.environ.items() if not key.startswith(("ECM_", "NTT_"))}
    checks = []

    def run(folder, name, command, *, stdin=None, failure=None):
        proc = subprocess.run(command, cwd=folder, env=env, input=stdin,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        (folder / f"{name}.log").write_bytes(proc.stdout)
        if failure:
            assert proc.returncode != 0 and failure.encode() in proc.stdout, (name, proc.returncode, proc.stdout)
        else:
            assert proc.returncode == 0, (name, proc.returncode, proc.stdout)
        checks.append(name)
        return proc.stdout

    def deps(path):
        log = run(out, "imports-" + path.name, [args.dumpbin.resolve(), "/dependents", path])
        return set(re.findall(rb"(?mi)^\s+([a-z0-9_+.-]+\.dll)\s*$", log.lower()))

    imports = {name: deps(cpu / name) for name in ("ecm.exe", "gmp-10.dll")}
    host_dependencies = set().union(*imports.values())
    assert not any(dependency.startswith((b"opencl", b"nvcuda", b"cudart", b"nvrtc", b"ecm_opencl", b"ecm_cuda"))
                   for dependency in host_dependencies), host_dependencies
    assert b"opencl.dll" in deps(image)
    cache = (cpu / "CMakeCache.txt").read_text(encoding="utf-8")
    for value in ("ECM_ENABLE_CUDA:UNINITIALIZED=OFF", "CMAKE_DISABLE_FIND_PACKAGE_OpenCL:UNINITIALIZED=TRUE"):
        key, expected = value.split(":")[0], value.split("=")[1]
        assert re.search(rf"(?m)^{key}:[^=]+={expected}$", cache), key

    def package(name, dll=None, kernels=False, legacy=False):
        folder = out / name
        folder.mkdir()
        shutil.copy2(cpu / "ecm.exe", folder)
        shutil.copy2(cpu / "gmp-10.dll", folder)
        if dll is not None:
            backend = folder / "backends" if legacy else folder
            backend.mkdir(exist_ok=True)
            (backend / "ecm_opencl.dll").write_bytes(dll)
            if kernels:
                shutil.copytree(resources, backend / "opencl_resources" if legacy else folder / "resource/opencl")
        return folder / "ecm.exe"

    actual = image.read_bytes()
    module_digest = hashlib.sha256(actual).hexdigest()
    # Change only the imported DLL name in the disposable test copy.
    missing_import, count = re.subn(rb"(?i)(?<!ecm_)OpenCL\.dll\x00", b"ecmXxZ.dll\x00", actual)
    assert count == 1, count
    valid = package("installed bundle", actual, kernels=True)
    legacy = package("legacy bundle", actual, kernels=True, legacy=True)
    missing = package("without module")
    wrong_abi = (plugin / "ecm_stage1_dll_wrong_abi.dll").read_bytes()
    wrong = package("wrong ABI", wrong_abi)
    (valid.parent / "backends").mkdir()
    (valid.parent / "backends/ecm_opencl.dll").write_bytes(wrong_abi)
    broken = package("missing dependency", missing_import)
    no_kernels = package("missing resources", actual)
    cwd = out / "other working directory"
    cwd.mkdir()
    shutil.copy2(image, cwd)
    shutil.copytree(resources, cwd / "src/opencl/resources")
    probe = ["stage1", "--gpu-info", "--target", "gpu", "--gpu-backend", "opencl", "--param", "e"]
    for exe, name, error in (
        (missing, "missing-module", "module not installed"),
        (wrong, "wrong-abi", "ABI incompatible"),
        (broken, "missing-dependency", "Win32 126"),
    ):
        run(cwd, name, [exe, *probe, "-d", str(args.device)], failure=error)
    run(cwd, "valid-device", [valid, *probe, "-d", str(args.device)])
    run(cwd, "legacy-device", [legacy, *probe, "-d", str(args.device)])
    run(cwd, "version-with-broken-module", [broken, "--version"])

    cuda_digest = ""
    cuda_dependencies = set()

    def batch(exe, name, target, modulus, b1, failure=None, backend="opencl", algorithm=None,
              curves=1, param="e", expected_backend=None):
        folder = out / name
        folder.mkdir()
        config = folder / "case.toml"
        config.write_text('config_version = 4\n[shared]\nlog_file = ""\n[stage1]\n'
                          'handoff_mode = "off"\nexponent_cache_dir = "off"\ncheckpoint_interval_seconds = 0\n'
                          'stage1_results_file = "internal.jsonl"\nstage1_submission_file = "submit.txt"\n',
                          encoding="utf-8")
        save = folder / "curve output.save"
        cmd = [exe, "stage1", "--config", config, "--tmp-dir", folder, "--target", target, "--param", param,
               "-sigma", "17", "-gpucurves", str(curves), "-save", save, "--no-kernel-cache"]
        if target == "gpu":
            cmd.extend(["--gpu-backend", backend, "-d",
                        str(args.cuda_device if backend == "cuda" else args.device)])
        if algorithm:
            cmd.extend(["--gpu-algorithm", algorithm])
        log = run(cwd, name, [*cmd, str(b1), str(b1)], stdin=str(modulus).encode(), failure=failure)
        if failure:
            assert not save.exists() and not (folder / "internal.jsonl").exists()
            return b""
        if target == "gpu" and exe in (valid, cuda_entry, cuda_only):
            results = (folder / "internal.jsonl").read_text(encoding="utf-8").splitlines()
            identity = f"cuda-dll.{cuda_digest}" if backend == "cuda" else f"ocl-dll.{module_digest}"
            assert results and all(json.loads(record)["source-build"] == identity for record in results)
        if expected_backend:
            curve = "ed" if param == "e" else "mont"
            assert f"Stage1 execution: curve={curve} param={param} backend={expected_backend}".encode() in log, log
        # Montgomery saves include a local timestamp. Compare the curve record and checksum.
        return re.sub(rb" (?:WHO|TIME)=[^;]*;", b"", save.read_bytes())

    cuda_entry = cuda_only = None
    prime = (1 << 127) - 1
    cpu_save = batch(missing, "cpu-no-module", "cpu", prime, 1000)
    assert cpu_save == batch(broken, "cpu-broken-module", "cpu", prime, 1000)
    assert cpu_save == batch(valid, "dll-point", "gpu", prime, 1000)
    assert cpu_save == batch(legacy, "legacy-dll-point", "gpu", prime, 1000)
    assert cpu_save == batch(baseline, "linked-point", "gpu", prime, 1000)
    batch(no_kernels, "missing-kernels-with-cwd-decoy", "gpu", prime, 1000,
          failure="missing OpenCL kernel resource")
    factor_target = 1009 * prime
    factor = batch(valid, "dll-factor", "gpu", factor_target, 1000)
    expected_factor = b"X=0x3f1; STATUS=FACTOR;"
    assert expected_factor in factor and factor == batch(baseline, "linked-factor", "gpu", factor_target, 1000)
    assert expected_factor in batch(missing, "cpu-factor", "cpu", factor_target, 1000)
    wide = (1 << 1279) - 1
    assert batch(valid, "opencl-dll-m3-1279", "gpu", wide, 20, param="m3", expected_backend="opencl") == batch(
        baseline, "opencl-linked-m3-1279", "gpu", wide, 20, param="m3", expected_backend="opencl")
    if args.cuda:
        cuda_path = args.cuda.resolve() / "ecm_cuda.dll"
        cuda_data = cuda_path.read_bytes()
        cuda_digest = hashlib.sha256(cuda_data).hexdigest()
        cuda_dependencies = deps(cuda_path)
        assert not any(dependency.startswith((b"opencl", b"cudart")) for dependency in cuda_dependencies)
        cuda_entry = package("both modules", actual, kernels=True)
        (cuda_entry.parent / "ecm_cuda.dll").write_bytes(cuda_data)
        shutil.copy2(cuda_path, cwd)
        cuda_probe = ["stage1", "--gpu-info", "--target", "gpu", "--param", "e"]
        device = ["-d", str(args.cuda_device)]
        for backend in ("cuda", "auto"):
            log = run(cwd, f"probe-{backend}", [cuda_entry, *cuda_probe, "--gpu-backend", backend, *device])
            assert b"backend=CUDA/CGBN" in log
        cuda_only = package("cuda only")
        (cuda_only.parent / "ecm_cuda.dll").write_bytes(cuda_data)
        log = run(cwd, "cuda-without-opencl", [cuda_only, *cuda_probe, "--gpu-backend", "cuda", *device])
        assert b"backend=CUDA/CGBN" in log
        log = run(cwd, "probe-opencl-with-cuda-present",
                  [cuda_entry, *probe, "-d", str(args.device)])
        assert b"backend=OpenCL" in log
        log = run(cwd, "auto-without-cuda", [valid, *cuda_probe, "--gpu-backend", "auto",
                                           "-d", str(args.device)])
        assert b"backend=OpenCL" in log
        cuda_config = cwd / "cuda worker.toml"
        cuda_config.write_text('config_version = 4\n[stage1]\nstage1_gpu_backend = "cuda"\n'
                               'gpu_algorithm = "thread"\n', encoding="utf-8")
        log = run(cwd, "probe-cuda-from-config",
                  [cuda_entry, *cuda_probe, "--config", cuda_config, *device])
        assert b"backend=CUDA/CGBN" in log
        run(cwd, "missing-cuda-module", [valid, *cuda_probe, "--gpu-backend", "cuda", *device],
            failure="CUDA Stage1 module not installed")
        run(cwd, "no-cuda-device",
            [cuda_entry, *cuda_probe, "--gpu-backend", "cuda", "-d", "100000"],
            failure="out of range")
        run(cwd, "unsupported-opencl-algorithm",
            [cuda_entry, *probe, "--gpu-algorithm", "thread", *device],
            failure="requires CUDA")
        swapped = package("wrong CUDA backend", actual)
        (swapped.parent / "ecm_cuda.dll").write_bytes(actual)
        run(cwd, "wrong-cuda-backend", [swapped, *cuda_probe, "--gpu-backend", "cuda", *device],
            failure="CUDA Stage1 module ABI incompatible")
        broken_cuda = package("CUDA dependency missing", actual)
        broken_image, count = re.subn(rb"(?i)gmp-10\.dll\x00", b"ecmXxZ.dll\x00", cuda_data)
        assert count == 1, count
        (broken_cuda.parent / "ecm_cuda.dll").write_bytes(broken_image)
        run(cwd, "missing-cuda-dependency",
            [broken_cuda, *cuda_probe, "--gpu-backend", "cuda", *device], failure="Win32 126")
        assert cpu_save == batch(broken_cuda, "cpu-broken-cuda", "cpu", prime, 1000)
        log = run(cwd, "opencl-with-broken-cuda", [broken_cuda, *probe, "-d", str(args.device)])
        assert b"backend=OpenCL" in log
        assert cpu_save == batch(cuda_only, "cuda-only-point", "gpu", prime, 1000, backend="cuda", algorithm="thread")
        static_cuda = args.cuda_baseline.resolve()
        for label, modulus, expected in (("point", prime, cpu_save), ("factor", factor_target, factor)):
            assert expected == batch(cuda_entry, "cuda-dll-" + label, "gpu", modulus, 1000,
                                     backend="cuda", algorithm="thread", expected_backend="cuda-thread")
            assert expected == batch(static_cuda, "cuda-linked-" + label, "gpu", modulus, 1000,
                                     backend="cuda", algorithm="thread")
        for label, modulus in (("medium", (1 << 384) - (1 << 128) - (1 << 96) + (1 << 32) - 1),
                              ("wide", (1 << 521) - 1)):
            expected = batch(missing, "cpu-" + label, "cpu", modulus, 20, curves=2)
            assert expected == batch(cuda_entry, "cuda-dll-" + label, "gpu", modulus, 20,
                                     backend="cuda", algorithm="thread", curves=2)
            assert expected == batch(static_cuda, "cuda-linked-" + label, "gpu", modulus, 20,
                                     backend="cuda", algorithm="thread", curves=2)
        tier_pattern = rb"(?m)^tier bits=(\d+) tpb=(\d+) tpi=(\d+)"
        for param in ("e", "m0", "m2", "m3"):
            options = ["stage1", "--gpu-info", "--target", "gpu", "--gpu-backend", "cuda", "--param", param, *device]
            linked = re.findall(tier_pattern, run(cwd, f"tiers-linked-{param}", [static_cuda, *options]))
            loaded = re.findall(tier_pattern, run(cwd, f"tiers-dll-{param}", [cuda_entry, *options]))
            assert linked == loaded and loaded[-1][0] == (b"17408" if param == "e" else b"16384"), (param, loaded)
            kwargs = dict(backend="cuda", algorithm="cgbn", param=param, expected_backend="cgbn")
            assert batch(cuda_entry, f"cuda-dll-{param}-1279", "gpu", wide, 20, **kwargs) == batch(
                static_cuda, f"cuda-linked-{param}-1279", "gpu", wide, 20, **kwargs)
        for algorithm, param, bits, modulus in (("cgbn", "e", 17407, "2^17407-159"),
                                                ("cgbn", "m0", 16377, "2^16377-159"),
                                                ("ntt", "e", 19937, "2^19937-1"),
                                                ("ntt", "m0", 19937, "2^19937-1")):
            label = f"{algorithm}-{param}-{bits}"
            kwargs = dict(backend="cuda", algorithm=algorithm, param=param, expected_backend=algorithm)
            assert batch(cuda_entry, "cuda-dll-" + label, "gpu", modulus, 20, **kwargs) == batch(
                static_cuda, "cuda-linked-" + label, "gpu", modulus, 20, **kwargs)
    (out / "summary.json").write_text(json.dumps({
        "complete": True, "checks": checks, "device": args.device,
        "host_imports": {name: sorted(value.decode() for value in values) for name, values in imports.items()},
        "host_sha256": hashlib.sha256(valid.read_bytes()).hexdigest(),
        "module_sha256": module_digest,
        "baseline_sha256": hashlib.sha256(baseline.read_bytes()).hexdigest(),
        "cuda_module_sha256": cuda_digest or None,
        "cuda_device": args.cuda_device if args.cuda else None,
        "cuda_module_imports": sorted(value.decode() for value in cuda_dependencies),
        "cuda_baseline_sha256": hashlib.sha256(static_cuda.read_bytes()).hexdigest() if args.cuda else None,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"PASS Windows Stage1 DLL ({len(checks)} checks)")


if __name__ == "__main__":
    main()
