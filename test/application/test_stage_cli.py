"""Exercise both stage commands in an installed ECM bundle."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess


def check_stage1_tune_lengths(run, work, entry):
    for i, length in enumerate(("393216", "384k", "384K", "384k-768K", "1024-1k")):
        spec = f"pm1,length={length},type=74,time=5,repeat=1:3"
        code, _, error = run(work, f"tune-length-{i}",
                             [entry, "-tune", spec, "--worker", "1", "--bits", "19561309"])
        assert code != 0 and error.strip() == b"tune conflict: --bits and exp/length", (length, error)
    invalid = (
        ("384kb", b"invalid tune length"), ("k", b"invalid tune length"),
        ("0k", b"out of range: length"), ("1025k", b"out of range: length"),
        ("18446744073709551616k", b"out of range: length"), ("385k-393216", b"reversed tune range: length"),
    )
    for i, (length, reason) in enumerate(invalid):
        code, _, error = run(work, f"tune-invalid-length-{i}", [entry, "-tune", f"pm1,length={length},type=74"])
        lines = error.splitlines()
        assert code != 0 and len(lines) == 3, (length, error)
        assert lines[0].startswith(b"INPUT[cli] argv[1] key=-tune value=") and length.encode() in lines[0], error
        assert lines[1].startswith(b"  reason: " + reason) and lines[2].startswith(b"  expected: "), error
        if reason == b"invalid tune length":
            assert b"393216" in lines[1] and b"384K" in lines[1], error
    code, _, error = run(work, "cli-missing-config", [entry, "--config"])
    assert code != 0 and error.splitlines() == [
        b"INPUT[cli] argv[1] key=--config value='<missing>'",
        b"  reason: invalid value",
        b"  expected: one value after --config",
    ], error
    code, _, error = run(work, "cli-newline", [entry, "-tune", "pm1,length=384k\nb,type=74"])
    assert code != 0 and len(error.splitlines()) == 3, error
    print("PASS tune length units, bounds, and three-line CLI errors", flush=True)


def check_gpu_stage2_cli(run, bundle, work, host, backend):
    # Query the real module in isolation. No queue, device enumeration or work.
    shutil.copy2(bundle / f"ecm_{backend}.dll", work)
    if backend == "cuda":
        for runtime in bundle.glob("nvrtc*64_*.dll"):
            shutil.copy2(runtime, work)
    command = [host, "stage2", "--hardware", "gpu", "--gpu-backend", backend, "--help"]
    config = work / "ecm.toml"
    for label, settings, options, expected in (
        ("no-config", None, [], None),
        ("empty-config", "", [], b"missing config_version"),
        ("bad-config", "config_version = 4\n[shared]\ncpu_isa = 'unknown'\n", [], b"cpu_isa"),
        ("mixed", "config_version = 4\n[shared]\ncpu_isa = 'auto'\n",
         ["--cpu-isa", "avx2,-avx512", "--record-index", "2", "--worker", "1",
          "--once", "--queue-cpu-isa", "avx512=off"], None),
        ("bad-isa", None, ["--cpu-isa", "invalid"], b"unknown CPU ISA"),
        ("bad-worker-isa", None, ["--queue-cpu-isa", "avx2=invalid"], b"invalid cpu_isa state"),
        ("missing-isa", None, ["--cpu-isa"], b"missing value for --cpu-isa"),
        ("missing-index", None, ["--record-index"], b"missing value for --record-index"),
        ("missing-last", None, ["--projection-target"], b"missing value for --projection-target"),
        ("unknown", None, ["--bad-option"], b"unknown option: --bad-option"),
    ):
        if settings is not None:
            config.write_text(settings, encoding="utf-8")
        code, output, error = run(work, f"{backend}-{label}", command + options, b"")
        if expected is None:
            assert code == 0 and b"GPU worker:" in output and b"--cpu-isa" in output, (label, code, error)
        else:
            assert code != 0 and expected in error, (label, code, error)
        print("PASS", backend, label, flush=True)
        if settings is not None:
            config.unlink()


def check_default_workflow(run, work, host):
    # Only use a disposable workflow next to the isolated host.
    config = Path(__file__).resolve().parents[2] / "config/ecm.cpu.default"
    shutil.copy2(config, work / "ecm.toml")
    queue = work / "worktodo.txt"
    queue.write_bytes(b"[Worker #1]\nECM=1,2,127,-1,20,40000,1\n")
    code, output, error = run(work, "default-queue", [host], b"")
    assert code == 0 and b"1 task(s) processed" in output, (code, output, error)
    pending = queue.read_bytes()
    assert b"ECMSTAGE2=1,2,127,-1," in pending, pending
    print("PASS default queue and Stage2 handoff", flush=True)

    code, output, error = run(work, "default-stdin", [host, "20"], b"2^127-1\n")
    assert code == 0 and b"gpucurves=1," in output, (code, output, error)
    assert queue.read_bytes() == pending, "direct run changed the queue"
    assert (work / "ecm.toml").read_bytes() == config.read_bytes()
    print("PASS direct input with B1 only", flush=True)

    code, _, error = run(work, "invalid-count", [host, "-gpucurves", "0", "20"], b"2^127-1\n")
    assert code != 0 and b"-gpucurves" in error, (code, error)
    code, output, error = run(work, "explicit-count", [host, "-gpucurves", "2", "20"], b"2^127-1\n")
    assert code == 0 and b"gpucurves=2," in output, (code, output, error)
    assert queue.read_bytes() == pending, "curve count checks changed the queue"
    print("PASS explicit count and rejected zero", flush=True)

    code, output, error = run(work, "default-stage2", [host, "stage2"], b"")
    assert code == 0 and b"ECMSTAGE2=" not in queue.read_bytes(), (code, output, error)
    print("PASS Stage2 queue with no flags", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True,
                        help="directory containing ecm and the canonical CPU-capable ecm_stage2")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true",
                        help="Check the isolated host and a tiny local CPU workflow without GPU computation.")
    parser.add_argument("--gpu-backend", choices=("opencl", "cuda"),
                        help="Also check the selected Windows Stage2 DLL with --smoke")
    parser.add_argument("--cuda-device", type=int, help="also exercise the CUDA Stage2 curve process")
    args = parser.parse_args()
    if args.gpu_backend and (not args.smoke or os.name != "nt"):
        parser.error("--gpu-backend requires --smoke on Windows")
    bundle, out = args.bundle.resolve(), args.output.resolve()
    out.mkdir(parents=True)
    suffix = ".exe" if os.name == "nt" else ""
    entry, worker = (str(bundle / (name + suffix)) for name in ("ecm", "ecm_stage2"))
    env = {key: value for key, value in os.environ.items() if not key.startswith(("ECM_", "NTT_"))}

    def run(folder, label, command, data=None):
        result = subprocess.run(command, cwd=folder, input=data, capture_output=True,
                                timeout=120, env=env)
        log = result.stdout + result.stderr
        (folder / f"{label}.log").write_bytes(log)
        return result.returncode, result.stdout, result.stderr

    work = out / "working directory with spaces"
    work.mkdir()
    if args.smoke:
        # A real install can contain adjacent configuration and live queues.
        host = work / Path(entry).name
        shutil.copy2(entry, host)
        if os.name == 'nt':
            for name in ('gmp-10.dll', 'gwnum.dll'):
                shutil.copy2(bundle / name, work / name)
        for stage, options in (('host', []), ('stage1', ['stage1']),
                               ('stage2', ['stage2', '--target', 'cpu'])):
            for flag in ('--version', '--help', '--gui-queue-protocol'):
                label = f'{stage}-{flag[2:]}'
                code, output, error = run(work, label, [host, *options, flag], b'')
                assert code == 0 and output.strip(), (label, code, error)
                if flag == '--version':
                    assert b'ECM-ELF ' in output, (label, output)
                if flag == '--gui-queue-protocol':
                    assert output.strip() == b'ECM_QUEUE_OWNER=1', (label, output)
                print('PASS', label, flush=True)
        if args.gpu_backend:
            check_gpu_stage2_cli(run, bundle, work, host, args.gpu_backend)
        check_default_workflow(run, work, host)
        return
    check_stage1_tune_lengths(run, work, entry)
    (work / Path(worker).name).write_text("working-directory decoy", encoding="ascii")
    for stage, executable in (("stage1", entry), ("stage2", worker)):
        for flag, check in (("--version", "version"), ("--help", "help"),
                            ("--gui-queue-protocol", "gui-queue-protocol"),
                            ("--config", "missing-config-value")):
            label = f"{stage}-{check}"
            legacy = run(work, f"{label}-legacy", [executable, flag])
            unified = run(work, label, [entry, stage, flag])
            if flag == "--config":
                assert legacy[0] != 0, legacy
            else:
                assert legacy[0] == 0, legacy
            assert unified == legacy, (label, unified, legacy)
    print("PASS help, version, protocol, error exit, and sibling lookup", flush=True)

    config_text = """config_version = 4
[shared]
worktodo_file = "worktodo with spaces.txt"
finished_file = "finished.txt"
log_file = ""
[stage1]
param = "e"
target = "cpu"
cpu_implementation = "scalar"
sigma = 17
exponent_cache_dir = "off"
handoff_mode = "ecm-elf"
stage1_save_dir = "."
stage1_results_file = "stage1.jsonl"
stage1_submission_file = "stage1.txt"
[stage2]
device = "cpu"
cpu_backend = "plain"
stage2_save_dir = "."
checkpoint_dir = "progress"
stage2_results_file = "stage2.jsonl"
stage2_submission_file = "submission with spaces.txt"
"""
    config_name = "config with spaces.toml"
    save_name = "stage1 point.save"
    save_data = str(10007 * ((1 << 127) - 1)).encode("ascii")
    for folder_name, prefix in (("legacy", [entry]), ("unified", [entry, "stage1"])):
        folder = work / folder_name
        folder.mkdir()
        config = folder / config_name
        config.write_text(config_text, encoding="utf-8")
        stage1 = [*prefix, "--config", str(config), "--tmp-dir", str(folder / "scratch"),
                  "-gpucurves", "1", "-save", str(folder / save_name), "20", "20"]
        result = run(folder, "save", stage1, save_data)
        assert result[0] == 0, result
    save = (work / "unified" / save_name).read_bytes()
    assert save == (work / "legacy" / save_name).read_bytes() and b"STATUS=POINT" in save

    def direct_stage2(label, prefix, extra):
        folder = work / label
        folder.mkdir()
        (folder / config_name).write_text(config_text, encoding="utf-8")
        (folder / save_name).write_bytes(save)
        result = run(folder, "factor", [*prefix, "--config", config_name, "--save", save_name,
                                       "--b2", "40000", *extra])
        assert result[0] == 0, result
        row, = map(json.loads, (folder / "submission with spaces.txt").read_bytes().splitlines())
        assert (row["stage"], row["factors"], row["Edwards"]["sigma"]) == (2, ["10007"], 17), row
        return result[1]

    direct_stage2("legacy cpu", [worker], ["--backend", "plain"])
    direct_stage2("unified cpu", [entry, "stage2"], ["--backend", "plain"])
    if args.cuda_device is not None:
        log = direct_stage2("unified cuda", [entry, "stage2"], [
            "--target", "gpu", "--gpu-backend", "cuda", "--device", str(args.cuda_device),
            "--d", "210", "--short-calibration", "0", "--tune-runtime", "0",
            "--b2-round-chain", "0",
        ])
        assert b"curve_start:" in log, log
    print("PASS stdin, Stage1 save parity, and Stage2 factor 10007", flush=True)

    queue_dir = work / "handoff"
    queue_dir.mkdir()
    config = queue_dir / config_name
    config.write_text(config_text, encoding="utf-8")
    queue = queue_dir / "worktodo with spaces.txt"
    queue_save = queue_dir / "e_m127_1000.save"
    task = f'ECMSTAGE1=1,2,127,-1,"{queue_save.as_posix()}",40000,0,1'
    queue.write_text(f"[Worker #1]\n{task}\n", encoding="ascii")
    result = run(queue_dir, "stage1", [entry, "stage1", "--config", str(config), "--worker", "1"])
    assert result[0] == 0, result
    pending = queue.read_text(encoding="utf-8")
    handoff, = [line for line in pending.splitlines() if line.startswith("ECMSTAGE2=")]
    assert task not in pending and queue_save.is_file()
    stage2 = [entry, "stage2", "--config", config_name, "--worker", "1", "--once"]
    finished = queue_dir / "finished.txt"
    stage1_finished = finished.rename(queue_dir / "stage1-finished.txt")
    finished.mkdir()
    interrupted = run(queue_dir, "stage2-before-ack", stage2)
    assert interrupted[0] != 0 and queue.read_text(encoding="utf-8") == pending, interrupted
    submission = queue_dir / "submission with spaces.txt"
    published = submission.read_bytes()
    row, = map(json.loads, published.splitlines())
    assert row["status"] == "NF" and row["curves"] == 1, row
    finished.rmdir()
    stage1_finished.rename(finished)
    result = run(queue_dir, "stage2-resume", stage2)
    assert result[0] == 0 and b"curve_start:" not in result[1], result
    assert submission.read_bytes() == published and handoff not in queue.read_text(encoding="utf-8")
    assert finished.read_text(encoding="utf-8").count(handoff) == 1
    print("PASS same-worker queue handoff, recovery, and publication deduplication", flush=True)


if __name__ == "__main__":
    main()
