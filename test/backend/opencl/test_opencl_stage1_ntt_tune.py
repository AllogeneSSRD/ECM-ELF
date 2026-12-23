"""Verify OpenCL Stage1 tune reuse, fused Edwards CRT and P-1 endpoints."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'test/stage1'))

import argparse
import math
import subprocess
import tomllib

from test_pm1_stage1_queue import saved_residue
from test_stage1_ntt_production import saved_points, saved_points_expected, stage1 as suyama_stage1


def check(executable, root, device):
    root.mkdir(parents=True)
    config = root / "ecm.toml"
    config.write_text(
        'config_version = 4\n[shared]\nlog_file = ""\ntune_file = "tune.toml"\n'
        'worktodo_file = "worktodo.txt"\nfinished_file = "finished.txt"\n'
        '[stage1]\ntarget = "gpu"\nstage1_gpu_backend = "opencl"\n'
        f'stage1_gpu_device = {device}\ngpu_algorithm = "ntt"\nparam = "e"\n'
        'ntt_convolution = "weighted"\nntt_type_pm1 = 1\nntt_max_batch = 2\n'
        'handoff_mode = "off"\n[stage2]\ntune_runtime_enabled = false\nb2_ratio = 0\n',
        encoding="utf-8")
    profile = root / "tune.toml"
    prior = (
        '[profile]\nformat = 21\nunit = "full_stage2"\n\n[condition.0]\n'
        '\n[ntt]\nmatrix = [\n'
        '    ["condition", "length", "iter_per_s", "batch", "ntt_type", "repeats", "stddev_seconds"],\n'
        '    [0, "1K", 100, 1, "stage2_convolution", 1, 0],\n]\n'
    )
    profile.write_text(prior, encoding="utf-8")

    def run(label, args=(), stdin=None, settings=config):
        command = [str(executable), "--config", str(settings), "--ntt-diagnostics"]
        process = subprocess.run(command + list(args), input=stdin, cwd=root, capture_output=True,
                                 text=True, encoding="utf-8", errors="replace", timeout=180)
        log = process.stdout + process.stderr
        (root / f"{label}.log").write_text(log, encoding="utf-8")
        assert process.returncode == 0, log
        return log

    p, b1, sigma = 521, 16, 26
    spec = f"ntt,type=1,exp={p},naf=6,batch=2,time=0.01,repeat=1:1"
    run("ecm_tune", ("-tune", spec, str(b1)))
    database = tomllib.loads(profile.read_text(encoding="utf-8"))
    original = tomllib.loads(prior)
    assert database["profile"] == original["profile"] and database["condition"] == original["condition"]
    assert database["ntt"]["matrix"] == original["ntt"]["matrix"]
    opencl = database["ntt"]["opencl"]
    assert opencl["format"] == 1
    header, *samples = opencl["matrix"]
    rows = [dict(zip(header, row, strict=True)) for row in samples]
    assert rows and all(
        (row["reference_bits"], row["b1"], row["chain"], row["naf_window"], row["batch"], row["ntt_type"]) ==
        (p, b1, "edwards_naf_2xy", 6, 2, 1) and row["ntt_memory_bytes"] > 0 and row["iter_per_s"] > 0
        for row in rows
    )
    save = root / "point.save"
    log = run("ecm_reuse", ("--naf-w", "6", "-sigma", str(sigma), "-gpucurves", "2",
                          "-save", str(save), str(b1), "0"), f"2^{p}-1\n")
    assert "source=cache" in log, log
    assert saved_points(save, p, b1, True) == saved_points_expected(p, b1, sigma, 2)

    mont_config = root / "montgomery.toml"
    mont_config.write_text(config.read_text(encoding="utf-8").replace('param = "e"', 'param = "m0"').replace(
        'ntt_convolution = "weighted"\n', 'ntt_convolution = "weighted"\nntt_length = 32\n'), encoding="utf-8")
    mont_save = root / "montgomery.save"
    log = run("montgomery_resident", ("-sigma", str(sigma), "-gpucurves", "2", "-save", str(mont_save),
              str(b1), "0"), f"2^{p}-1\n", settings=mont_config)
    assert "ntt_length=32" in log and "ntt_point_tile=1" in log, log
    expected = {seed: suyama_stage1(seed, b1, (1 << p) - 1)["x"] for seed in range(sigma, sigma + 2)}
    assert saved_points(mont_save, p, b1) == expected

    # The signed 2XY frequency layer adds a positive Mersenne bias. Its linear
    # CRT inverse can occupy bits above 2*p even with every field input reduced.
    p, crt_sigma = 127, 20260922
    crt_config = root / "crt13.toml"
    crt_config.write_text(config.read_text(encoding="utf-8").replace(
        'ntt_convolution = "weighted"\n', 'ntt_convolution = "13"\nntt_length = 512\nedwards_doubling = 1\n'),
        encoding="utf-8")
    crt_save = root / "crt13.save"
    log = run("crt13_biased_2xy", ("--naf-w", "6", "-sigma", str(crt_sigma), "-gpucurves", "2",
              "-save", str(crt_save), str(b1), "0"), f"2^{p}-1\n", settings=crt_config)
    assert "ntt_type=13 ntt_length=512" in log, log
    assert saved_points(crt_save, p, b1, True) == saved_points_expected(p, b1, crt_sigma, 2)

    queue = root / "worktodo.txt"
    p = 127
    log = run("pm1_tune", ("-tune", f"pm1,exp={p},batch=1-2,time=0.01,repeat=1:1", str(b1)))
    assert any("batch=1 " in line and "timing=device" in line for line in log.splitlines()), log
    header, *samples = tomllib.loads(profile.read_text(encoding="utf-8"))["ntt"]["opencl"]["matrix"]
    rows = [dict(zip(header, row, strict=True)) for row in samples]
    assert any(row["chain"] == "pm1" and row["naf_window"] == 0 for row in rows)
    assert any(row["chain"] == "edwards_naf_2xy" for row in rows)
    for bound in (b1, b1 + 1):
        queue.write_text(f"Pminus1=1,2,{p},-1,{bound},0\n", encoding="utf-8")
        log = run(f"pm1_{bound}")
        assert "backend=opencl" in log and "P-1 verified" in log, log
        if bound != b1:
            assert "P-1 Stage1 extend" in log, log
        endpoint = root / "pm1" / f"M{p}-B1-{bound}"
        assert saved_residue(endpoint, p, bound) == pow(3, 2*p*math.lcm(*range(1, bound+1)), 2**p-1)

    for p, length in ((4093, 128), (5003, 768), (524287, 16384)):
        crt_pm1 = root / f"pm1-crt-{length}.toml"
        crt_pm1.write_text(config.read_text(encoding="utf-8").replace(
            "ntt_type_pm1 = 1\n", f"ntt_type_pm1 = 12\nntt_length = {length}\n"), encoding="utf-8")
        queue.write_text(f"Pminus1=1,2,{p},-1,{b1},0\n", encoding="utf-8")
        log = run(f"pm1_crt_{length}", settings=crt_pm1)
        assert f"backend=opencl type=12 length={length} " in log and "P-1 verified" in log, log
        endpoint = root / "pm1" / f"M{p}-B1-{b1}"
        assert saved_residue(endpoint, p, b1) == pow(3, 2*p*math.lcm(*range(1, b1+1)), 2**p-1)
    print(f"PASS OpenCL ECM tune reuse, resident Montgomery, fused Edwards CRT13 and P-1 (including CRT12) on device {device}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--exe", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", type=int, default=0)
    args = cli.parse_args()
    check(args.exe.resolve(strict=True), args.output.resolve(), args.device)
