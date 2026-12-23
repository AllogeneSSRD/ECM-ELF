#!/usr/bin/env python3
"""CUDA Edwards adjacent lengths and paired production decisions."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tomllib


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    exe, root = args.exe.resolve(strict=True), args.output.resolve()
    root.mkdir(parents=True)
    database = root / "tune.toml"
    batch, p = 8, 129529

    def run(name, runtime=False, b1=128, length=0):
        directory = root / name
        directory.mkdir()
        shape = 'ntt_convolution = "auto"'
        if length:
            tile = {5120: 10, 6144: 11}[length]
            shape = f'ntt_convolution = "weighted"\nntt_length = {length}\nntt_tile = {tile}'
        config = directory / "ecm.toml"
        config.write_text(f"""config_version = 4
[shared]
log_file = ""
tune_file = "{database.as_posix()}"
[stage1]
target = "gpu"
param = "e"
stage1_gpu_backend = "cuda"
stage1_gpu_device = {args.device}
gpu_algorithm = "ntt"
{shape}
ntt_outer_radix_limit = 4
ntt_window_bits = 16
edwards_naf_window_bits = 6
handoff_mode = "off"
checkpoint_interval_seconds = 0
exponent_cache_dir = "off"
[stage2]
tune_runtime_enabled = {str(runtime).lower()}
""", encoding="utf-8")
        save = directory / "out.save"
        flags = (["-tune", f"ntt,length={length},naf=6,batch={batch},time=0.1,repeat=1:2", str(b1)]
                 if length else ["-sigma", "26", "-gpucurves", str(batch), "-save", str(save), str(b1), str(b1)])
        process = subprocess.run([exe, "--config", config, "--ntt-diagnostics", *flags], cwd=directory,
                                 input=None if length else f"2^{p}-1\n", text=True, encoding="utf-8",
                                 errors="replace", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        log = process.stdout
        (directory / "run.log").write_text(log, encoding="utf-8")
        assert process.returncode == 0 and "tune read:" not in log and "paired write:" not in log, log[-1500:]
        if length:
            return
        [decision] = re.findall(r"stage1_ntt_selection: source=(\w+).*? length=(\d+)", log)
        assert ("stage1_ntt_paired:" in log) == (decision[0] == "paired"), log
        assert save.stat().st_size
        return decision, save.read_bytes()

    # 5120 only supports ordinary products. 6144 is eligible for 4U even
    # though the previous radix-5 length still fits.
    for length in (5120, 6144):
        run(str(length), length=length)
    raw = database.read_text(encoding="utf-8")
    columns, *rows = tomllib.loads(raw)["ntt"]["matrix"]
    samples = [dict(zip(columns, row)) for row in rows]
    samples = [row for row in samples if row["max_exp"] in (129536, 148480)]
    assert len(samples) == 2

    def fixture(rate_a, rate_b, missing=False):
        # Synthetic rates exercise the guards on any GPU. The four groups
        # and all production curves still run on real hardware.
        for row in samples:
            rate = rate_a if row["max_exp"] == 129536 else rate_b
            ms = 1000 * batch * row["timed_steps"] / rate
            row.update(iter_per_s=rate, median_ms=ms, total_device_ms=ms * row["repeats"])
        selected = [row for row in samples if not missing or row["max_exp"] == 129536]
        # Simulate a 0.90.5 short-period 2U row beyond the continuous cap.
        old = next(row for row in samples if row["max_exp"] == 129536)
        selected.append(dict(old, max_exp=127040, reference_bits=127040, program_version="0.90.5"))
        table = [columns] + [[row[key] for key in columns] for row in selected]
        body = ",\n".join(json.dumps(row) for row in table)
        database.write_text(raw.split("matrix =")[0] + "matrix = [\n" + body + "\n]\n", encoding="utf-8")

    fixture(40, 60)
    selected, gold = run("adjacent", True)
    assert selected == ("tune", "6144"), selected
    fixture(40000, 39000)
    selected, result = run("short", True)
    assert selected == ("tune", "5120") and result == gold, selected
    fixture(60, 59)
    assert run("disabled") == (("tune", "5120"), gold)
    selected, result = run("cold", True)
    assert selected[0] == "paired" and result == gold, selected
    assert database.read_text(encoding="utf-8").count("paired-v1/") == 1
    for name, enabled in [("hot", True), ("read_only", False)]:
        assert run(name, enabled) == (("paired_cache", selected[1]), gold)
    assert run("different_b1", b1=129)[0] == ("tune", "5120")
    fixture(60, 59, missing=True)
    selected, result = run("missing", True)
    assert selected[1] == "6144" and result == gold, selected
    columns, *rows = tomllib.loads(database.read_text(encoding="utf-8"))["ntt"]["matrix"]
    caps = [row[columns.index("max_exp")] for row in rows]
    assert caps.count(148480) == 1 and 127040 not in caps, caps
    print("PASS adjacent lengths, missing tier, legacy row, gap, short batch, ABBA, cache and endpoints")


if __name__ == "__main__":
    main()
