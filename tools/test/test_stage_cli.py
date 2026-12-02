"""Exercise both stage commands in an installed ECM bundle."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True,
                        help="directory containing ecm and the canonical CPU-capable ecm_stage2")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cuda-device", type=int, help="also exercise the CUDA Stage2 curve process")
    args = parser.parse_args()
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
