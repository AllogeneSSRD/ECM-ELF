"""Verify in-process CPU Stage2 and one DLL per GPU backend across both stages."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/backend/cpu'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/backend/opencl'))

import argparse
import hashlib
import json
import os
import shutil
import subprocess

from check_opencl_stage2_worker import stop_after_first_start
from test_cpu_stage2_queue import POINTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "dumpbin", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("cuda", "opencl"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--cuda-device", type=int, default=1)
    parser.add_argument("--opencl-device", type=int, default=1)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True)
    host = args.host.resolve()
    modules = {name: path.resolve() for name, path in (("cuda", args.cuda), ("opencl", args.opencl)) if path}
    devices = {"cuda": args.cuda_device, "opencl": args.opencl_device}
    engines = {"cuda": "cuda-ntt", "opencl": "opencl-ntt"}
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ECM_", "NTT_"))}
    checks = []
    identity = {}

    def run(folder, label, argv, stdin=None, fail=None):
        result = subprocess.run(argv, cwd=folder, env=env, input=stdin,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=240)
        log = result.stdout.decode("utf-8", errors="replace")
        (folder / f"{label}.log").write_text(log, encoding="utf-8")
        ok = result.returncode != 0 and fail in log if fail else result.returncode == 0
        if not ok:
            raise AssertionError(f"{folder}/{label}: exit {result.returncode}\n{log[-5000:]}")
        checks.append(label)
        return log

    def bundle(name, backends=()):
        folder = out / name
        folder.mkdir()
        for name in ("ecm.exe", "gmp-10.dll", "gwnum.dll"):
            shutil.copy2(host / name, folder)
        for backend in backends:
            name = f"ecm_{backend}.dll"
            dll = folder / name
            shutil.copy2(modules[backend] / name, dll)
            if backend == "opencl":
                shutil.copytree(modules[backend] / "resource/opencl", folder / "resource/opencl")
            identity[backend] = hashlib.sha256(dll.read_bytes()).hexdigest()
        assert sorted(path.name for path in folder.glob("*.exe")) == ["ecm.exe"]
        return folder / "ecm.exe"

    def case(name, stage2=""):
        folder = out / name
        folder.mkdir()
        cfg = folder / "config with spaces.toml"
        cfg.write_text(
            'config_version = 4\n[shared]\nworktodo_file = "worktodo.txt"\n'
            'finished_file = "finished.txt"\nlog_file = ""\ntune_file = ""\n'
            '[stage1]\nparam = "e"\nexponent_cache_dir = "off"\nhandoff_mode = "off"\n'
            'stage1_results_file = "internal-stage1.jsonl"\nstage1_submission_file = "stage1.txt"\n'
            '[stage2]\nstage2_save_dir = "."\ncheckpoint_dir = "."\n'
            'cpu_backend = "gwpoly"\nstage2_cpu_threads = 2\ncurve_concurrency = "serial"\n'
            'tune_runtime_enabled = false\nauto_carrier = false\nb2_round_chain = false\n'
            'stage2_results_file = "results.jsonl"\nstage2_submission_file = "submission.txt"\n'
            + stage2, encoding="utf-8")
        return folder, cfg

    def stage1(exe, folder, cfg, backend, n, mont=False, impl="scalar"):
        curve = "m0" if mont else "e"
        save = folder / "input with spaces.save"
        if backend == "cpu":
            target = ["--target", "cpu", "--impl", "gwnum" if mont else impl]
        else:
            target = ["--target", "gpu", "--gpu-backend", backend, "-d", str(devices[backend])]
        log = run(folder, f"stage1-{backend}-{curve}", [exe, "stage1", "--config", cfg, *target,
                  "--param", curve, "-sigma", "17", "-gpucurves", "1", "-save", save, "20", "20"],
                  stdin=str(n).encode())
        if mont or impl == "gwnum":
            assert "impl=gwnum" in log or "backend=cpu-gwnum" in log, log
        elif backend != "cpu":
            internal = json.loads((folder / "internal-stage1.jsonl").read_text().splitlines()[0])
            tag = "cuda-dll." if backend == "cuda" else "ocl-dll."
            assert internal["source-build"] == tag + identity[backend]
        return save

    def stage2(exe, folder, cfg, save, backend):
        if backend == "cpu":
            target = ["--target", "cpu", "--backend", "gwpoly"]
        else:
            config_path = cfg.read_text()
            cfg.write_text(config_path + f'device = "gpu"\nstage2_gpu_backend = "{backend}"\n'
                           f'stage2_gpu_device = {devices[backend]}\n', encoding="utf-8")
            target = ["--target", "gpu", "--gpu-backend", backend, "--d", "210"]
        log = run(folder, f"stage2-{backend}", [exe, "stage2", "--config", cfg, "--save", save,
                  "--b2", "40000", "--results", folder / "results.jsonl", *target])
        result, = map(json.loads, (folder / "submission.txt").read_text().splitlines())
        assert (result["stage"], result["factors"], result["Edwards"]["sigma"], result["b2"]) == (
            2, ["10007"], 17, 40000), result
        internal, = map(json.loads, (folder / "results.jsonl").read_text().splitlines())
        if backend == "cpu":
            assert "CPU Edwards Stage2 backend=gwpoly" in log, log
        else:
            assert "curve_start:" in log, log
            assert internal["stage2-engine"]["name"] == engines[backend], internal
            assert internal["source-build"] == identity[backend], internal
        return result

    snapshot = bundle("cpu only")
    info, _ = case("imports")
    imports = run(info, "pe-host-deps", [args.dumpbin.resolve(), "/dependents", snapshot]).lower()
    for forbidden in ("ecm_cuda.dll", "ecm_opencl.dll", "nvcuda.dll", "cudart", "opencl.dll"):
        assert forbidden not in imports, imports
    n = 10007 * ((1 << 127) - 1)
    folder, cfg = case("cpu edwards")
    ref = stage1(snapshot, folder, cfg, "cpu", n)
    expected = ref.read_bytes()
    assert b"STATUS=POINT" in expected
    stage2(snapshot, folder, cfg, ref, "cpu")
    folder, cfg = case("cpu edwards gwnum")
    fft_save = stage1(snapshot, folder, cfg, "cpu", n, impl="gwnum")
    assert fft_save.read_bytes() == expected
    stage2(snapshot, folder, cfg, fft_save, "cpu")
    folder, cfg = case("cpu montgomery gwnum")
    stage1(snapshot, folder, cfg, "cpu", (1 << 127) - 1, mont=True)
    if not modules:
        print("PASS CPU Stage1 Edwards/Montgomery and Stage2 GWNUM in ecm.exe")
        return

    installed = bundle("installed modules", modules)
    for backend in modules:
        exe = bundle(f"{backend} only", (backend,))
        dll = exe.parent / f"ecm_{backend}.dll"
        exports = run(info, f"{backend}-two-exports", [args.dumpbin.resolve(), "/exports", dll])
        assert "ecm_stage1_query" in exports and "ecm_stage2_query" in exports, exports
        folder, cfg = case(f"{backend} stages")
        save = stage1(exe, folder, cfg, backend, n)
        assert save.read_bytes() == expected
        stage2(exe, folder, cfg, save, backend)
        run(folder, f"stage2-missing-{backend}", [snapshot, "stage2", "--config", cfg, "--save", save,
            "--gpu-backend", backend, "--b2", "40000", "--d", "210"], fail="module not installed")

    if len(modules) == 2:
        wrong = bundle("wrong backend")
        shutil.copy2(modules["opencl"] / "ecm_opencl.dll", wrong.parent / "ecm_cuda.dll")
        run(info, "stage2-wrong-backend", [wrong, "stage2", "--gpu-backend", "cuda", "--help"],
            fail="CUDA Stage2 module ABI incompatible or unavailable")

    queued_backend = "opencl" if "opencl" in modules else "cuda"
    folder, cfg = case("mixed queue", f'device = "auto"\nstage2_algorithm = "{queued_backend}[128:], cpu-plain[]"\n'
                                    f'stage2_gpu_device = {devices[queued_backend]}\n')
    (folder / "hit.save").write_bytes(expected)
    (folder / "points.save").write_text(POINTS, encoding="utf-8")
    task = 'ECMSTAGE2N="hit.save",40000,0,1'
    fallback = 'ECMSTAGE2N="points.save",2000,0,1'
    queue = folder / "worktodo.txt"
    queue.write_text(task + "\n" + fallback + "\n", encoding="utf-8")
    log = run(folder, "select-both", [installed, "stage2", "--config", cfg, "--results",
              folder / "results.jsonl", "--gui-events"])
    assert f"selected={queued_backend}" in log and "selected=cpu-plain" in log, log
    assert task in (folder / "finished.txt").read_text() and fallback in (folder / "finished.txt").read_text()
    results = list(map(json.loads, (folder / "results.jsonl").read_text().splitlines()))
    assert len(results) == 2

    for backend in modules:
        folder, cfg = case(f"{backend} queue resume", f'device = "gpu"\nstage2_gpu_backend = "{backend}"\n'
                           f'stage2_gpu_device = {devices[backend]}\nd = 210\n')
        shutil.copy2(cfg, folder / "ecm.toml")
        (folder / "points.save").write_text(POINTS, encoding="utf-8")
        task = 'ECMSTAGE2N="points.save",40000,0,2'
        queue = folder / "worktodo.txt"
        queue.write_text(task + "\n", encoding="utf-8")
        stop_after_first_start(installed, folder, ("--gui-events",), stage_prefix=("stage2",))
        assert task in queue.read_text() and not (folder / "finished.txt").exists()
        log = run(folder, f"resume-{backend}", [installed, "stage2", "--config", cfg, "--gui-events"])
        assert "completed=1 remaining=1" in log and "curve_start: 2/2 record=2 sigma=18" in log, log
        assert task not in queue.read_text() and (folder / "finished.txt").read_text().count(task) == 1
        first, second = map(json.loads, (folder / "results.jsonl").read_text().splitlines())
        assert [first["Edwards"]["sigma"], second["Edwards"]["sigma"]] == [17, 18]
        assert first["source-build"] == second["source-build"] == identity[backend]
        assert len((folder / "submission.txt").read_text().splitlines()) == 1

    (out / "summary.json").write_text(json.dumps(dict(complete=True, devices=devices, checks=checks,
        stage2_factor="10007", stage1_save_sha256=hashlib.sha256(expected).hexdigest(),
        module_sha256=identity), indent=2) + "\n", encoding="utf-8")
    print(f"PASS single-executable CPU/GWNUM and {', '.join(modules)} Stage1/Stage2, mixed queue and stop/resume")


if __name__ == "__main__":
    main()
