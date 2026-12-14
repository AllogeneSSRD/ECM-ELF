"""Exercise the same tune and production policy contract on CUDA and OpenCL."""
import argparse
import math
from pathlib import Path
import re
import subprocess
import tomllib

from test_stage1_ntt_production import saved_points, saved_points_expected


def check(exe, root, backend, device):
    root.mkdir(parents=True)
    config = root / "ecm.toml"
    profile = root / "tune.toml"
    p, b1, sigma = 521, 32, 26

    def run(label, settings, args, stdin="", success=True, tune_file="tune.toml"):
        config.write_text(
            f'config_version=4\n[shared]\nlog_file=""\ntune_file="{tune_file}"\n'
            f'[stage1]\nhardware="gpu"\nstage1_gpu_backend="{backend}"\nstage1_gpu_device={device}\n'
            'gpu_algorithm="ntt"\nparam="e"\nntt_max_batch=4\nntt_length=32\nntt_convolution="weighted"\n'
            'edwards_naf_window_bits=6\nhandoff_mode="off"\nexponent_cache_dir="off"\n'
            f'{settings}\n[stage2]\ntune_runtime_enabled=false\n', encoding="utf-8")
        result = subprocess.run([exe, "--config", config, *args], input=stdin, cwd=root, timeout=240,
                                text=True, encoding="utf-8", errors="replace",
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (root / f"{label}.log").write_text(result.stdout, encoding="utf-8")
        assert (result.returncode == 0) == success, (label, result.stdout[-1800:])
        return result.stdout

    spec = "ntt,type=1,naf=6,batch=1-4,time=0.02,repeat=1:1,penalty=0.15,latency=1.5"
    log = run("tune", "", ["-tune", spec, "--bits", str(p), "--tune-exact-width", str(b1)])
    assert "policy=balanced" in log and "penalty=0.15" in log and "max_latency_factor=1.5" in log, log[-1500:]
    assert "groups=1 confidence=single" in log, log[-1200:]
    before = profile.read_bytes()
    ntt = tomllib.loads(before.decode())["ntt"]
    header, *samples = (ntt["opencl"] if backend == "opencl" else ntt)["matrix"]
    rates = {}
    for row in samples:
        sample = dict(zip(header, row, strict=True))
        batch = sample["batch"]
        rate = sample["iter_per_s"]
        rates[batch] = max(rates.get(batch, 0), rate)
    assert set(rates) == {1, 2, 3, 4}, rates
    print(backend, rates, flush=True)
    for i, (policy, penalty, limit) in enumerate([
            ("throughput", 0, 0), ("balanced", 0.15, 0), ("latency", 1, 0),
            ("balanced", 0.15, 1.5), ("throughput", 0, 1), ("target", 0, 0)]):
        eligible = [b for b, r in rates.items() if not limit or b * rates[1] / r <= limit]
        if policy == "target":
            allowed = [b for b in eligible if rates[b] >= 0.95 * max(rates.values())]
            expected = 4 if backend == "opencl" and 4 in allowed else min(allowed)
        else:
            expected = max(eligible, key=lambda b: (rates[b] / b**penalty, rates[b], -b))
        settings = (f'ntt_batch_policy="{policy}"\nntt_batch_penalty={penalty}\n'
                    f'ntt_batch_max_latency_factor={limit}')
        save = root / f"points{i}.save"
        args = ["-sigma", str(sigma), "-gpucurves", "5", "-save", str(save), str(b1), "0"]
        log = run(f"run{i}", settings, args, f"2^{p}-1\n")
        choice = next(line for line in log.splitlines() if "stage1_ntt_batch_selection:" in line)
        fields = dict(re.findall(r"(\w+)=([^ ]+)", choice))
        assert fields["policy"] == policy and int(fields["batch"]) == expected, (rates, choice, expected)
        assert math.isclose(float(fields["latency_factor"]), expected*rates[1]/rates[expected], rel_tol=1e-5)
        assert math.isclose(float(fields["effective_lanes"]), rates[expected]/rates[1], rel_tol=1e-5)
        assert saved_points(save, p, b1, True) == saved_points_expected(p, b1, sigma, 5)
        assert before == profile.read_bytes()
        print(choice, flush=True)
    if backend == "cuda":
        # A loose cap still preserves target's preference for a qualifying full request.
        full = root / "full.save"
        log = run("full", 'ntt_batch_policy="target"\nntt_batch_target_percent=1\nntt_batch_max_latency_factor=100',
                  ["-gpucurves", "4", "-sigma", str(sigma), "-save", str(full), str(b1), "0"], f"2^{p}-1\n")
        assert "policy=target reason=full" in log, log
        assert re.findall(r"stage1_ntt_batch: .*?curves=(\d+)", log) == ["4"]
        assert saved_points(full, p, b1, True) == saved_points_expected(p, b1, sigma, 4)
        assert before == profile.read_bytes()
    # An unrelated or empty file must not supply a fictitious single-lane rate.
    empty_save = root / "missing.save"
    log = run("missing", 'ntt_batch_policy="balanced"\nntt_batch_max_latency_factor=1.5',
              ["-gpucurves", "2", "-sigma", str(sigma),
               "-save", str(empty_save), str(b1), "0"], f"2^{p}-1\n", tune_file="missing.toml")
    assert "policy=balanced reason=missing_single" in log, log
    assert re.findall(r"stage1_ntt_batch: .*?curves=(\d+)", log) == ["1", "1"]
    assert saved_points(empty_save, p, b1, True) == saved_points_expected(p, b1, sigma, 2)
    for i, invalid in enumerate(['ntt_batch_policy="fast"', 'ntt_batch_penalty=1.01',
                                 'ntt_batch_max_latency_factor=0.1', 'ntt_batch_penalty=-0.01']):
        log = run(f"invalid{i}", invalid, ["-tune", spec], success=False)
        assert invalid.split("=")[0] in log, log
    # Use a fresh, sparse sweep to exercise baseline verification and a hot policy change.
    sample_file = "adaptive.toml"
    policy = 'ntt_batch_policy="balanced"\nntt_batch_penalty=0.2\nntt_batch_max_latency_factor=1.5'
    def adaptive(label, cap):
        spec = f"ntt,type=1,naf=6,time=0.05,repeat=1:3,penalty=0.2,latency={cap}"
        log = run(label, policy, ["-tune", spec, "--bits", str(p), "--tune-exact-width", str(b1)],
                  tune_file=sample_file)
        line = next(line for line in log.splitlines() if "selected_batch=" in line and "policy=balanced" in line)
        assert " groups=3 confidence=" in line, line
        if "selected_batch=1 " not in line:
            assert " single_groups=3 single_confidence=" in line, line
        probes = re.findall(r"ntt_adaptive: .*?batch=(\d+)", log)
        assert len(probes) == len(set(probes)) <= 12, probes
        if label == "adaptive":
            assert re.search(r"ntt_stability: batch=1 .*?extra_runs=2 run_spread_pct=", log), log[-1500:]
            assert "run_spread_pct=" in line, line
        return int(re.search(r"selected_batch=(\d+)", line)[1]), float(re.search(r"single_iter_per_s=([\d.eE+-]+)", line)[1])

    adaptive("adaptive", 0)
    pick, single = adaptive("adaptive_warm", 1.5)
    adaptive_save = root / "adaptive.save"
    original = (root / sample_file).read_bytes()
    log = run("adaptive_prod", policy, ["-gpucurves", "4", "-sigma", str(sigma),
              "-save", str(adaptive_save), str(b1), "0"], f"2^{p}-1\n", tune_file=sample_file)
    choice = next(line for line in log.splitlines() if "stage1_ntt_batch_selection:" in line)
    assert f" batch={pick} " in choice, choice
    assert math.isclose(float(re.search(r"single_iter_per_s=([\d.eE+-]+)", choice)[1]), single, rel_tol=1e-5), choice
    assert (root / sample_file).read_bytes() == original
    assert saved_points(adaptive_save, p, b1, True) == saved_points_expected(p, b1, sigma, 4)
    print("PASS", backend, "batch policies, adaptive search, profile reuse, endpoints and validation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", choices=("opencl", "cuda"), required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    check(args.exe.resolve(strict=True), args.output.resolve(), args.backend, args.device)
