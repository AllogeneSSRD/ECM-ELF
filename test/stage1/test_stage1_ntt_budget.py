"""Exercise budget changes, native dispatch reuse and exhaustive search on one CUDA device."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/stage2'))

import argparse
import re
import subprocess
import tomllib

from stage2_tune_tables import ntt_matrix_lengths
from test_stage1_ntt_production import saved_points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    args = parser.parse_args()
    exe, out = args.exe.resolve(strict=True), args.output.resolve()
    out.mkdir(parents=True)
    database = out / "tune.toml"

    def run(name, limit, flags, expression=None, extra=""):
        work = out / name
        work.mkdir()
        cfg = work / "ecm.toml"
        cfg.write_text(f'config_version = 4\n[shared]\ntune_file = "{database.as_posix()}"\nlog_file = ""\n'
                       f'[stage1]\ntarget = "gpu"\nparam = "e"\ngpu_algorithm = "ntt"\nstage1_gpu_device = {args.device}\n'
                       f'edwards_naf_window_bits = 6\nnaf_memory_mb = {limit}\nntt_memory_mib = 256\n'
                       'handoff_mode = "off"\nexponent_cache_dir = "off"\n' + extra, encoding="utf-8")
        result = subprocess.run([str(exe), "--config", str(cfg), *flags], input=expression, cwd=work,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8",
                                errors="replace", timeout=300)
        (work / "run.log").write_text(result.stdout, encoding="utf-8")
        assert result.returncode == 0, (work, result.stdout[-2000:])
        return result.stdout

    def tune(name, p, limit, exhaustive=False):
        flags = ["--tune", "ntt,batch=1-128", "--bits", str(p), "--naf-w", "6", "32"]
        if exhaustive:
            flags.insert(2, "--tune-exhaustive")
        log = run(name, limit, flags)
        measured, reused = map(int, re.search(r"measured=(\d+) reused=(\d+)", log).groups())
        print(name, measured, reused, flush=True)
        return measured, reused

    def rows():
        columns, *values = ntt_matrix_lengths(tomllib.loads(database.read_text(encoding="utf-8"))["ntt"]["matrix"])
        return [dict(zip(columns, row)) for row in values]

    p = 63487
    assert tune("cold", p, 6)[0] > 0
    cold = rows()
    assert all(row["naf_window"] == 6 and row["b1"] == 32 for row in cold)
    assert {row["length"] for row in cold} == {2048, 2560, 3072, 4096}
    mixed = [row for row in cold if row["length"] == 2560]
    assert mixed and len(mixed) == len({row["batch"] for row in mixed})
    assert {"0", "1", "2"} <= set(re.findall(r" 2560 +\d+ +1:\S+:([0-3]) +\d+c ", (out/"cold/run.log").read_text()))
    for row in cold:
        assert row["sample_target_ms"] == 100 and row["repeats"] == 2
        rate = 1000 * row["batch"] * row["timed_steps"] * row["repeats"] / row["total_device_ms"]
        assert abs(row["iter_per_s"] / rate - 1) < 1e-7
    snapshot = database.read_bytes()
    measured, reused = tune("hot", p, 6)
    assert measured == 1 and reused > 0
    assert ("status=updated" in (out/"hot/run.log").read_text()) == (snapshot != database.read_bytes())
    measured, reused = tune("grow", p, 12)
    assert measured and reused
    assert tune("shrink", p, 4)[1] > 0
    snapshot = database.read_bytes()
    assert tune("compatible", 63485, 6)[0] == 1
    assert ("status=updated" in (out/"compatible/run.log").read_text()) == (snapshot != database.read_bytes())
    measured, reused = tune("same_length_grid", 63493, 6)
    assert measured == 1 and reused > 0
    # The first length reuses its calibration. The 2560-point candidate
    # crosses the 4U limit at 63488 and needs a new add-only measurement.
    shifted = (out/"same_length_grid/run.log").read_text(encoding="utf-8")
    assert "length=2560 max_exp=64768 p=63493" in shifted
    assert re.search(r"stage1_ntt_tune: p=63493 measured=[1-9]\d* reused=0 ", shifted)
    assert {63488, 64768} <= {r["max_exp"] for r in rows() if r["length"] == 2560}
    tune("exhaustive", p, 6, True)
    log = (out / "exhaustive/run.log").read_text(encoding="utf-8")
    caps = {int(n): int(b) for n,b in re.findall(r"length=(\d+) bpw=\d+ naf=6 capacity=(\d+)", log)}
    for length, cap in caps.items():
        covered = {r["batch"] for r in rows() if r["length"] == length and
                   (r["sample_phase"] == 2 or "2/" in r.get("tested_groups", ""))}
        assert set(range(1,cap+1)) <= covered
    flags = ["--ntt-diagnostics","-sigma","26","-gpucurves","1","-save","out.save","32","32"]
    expression = f"2^{p}-1\n"
    log = run("production", 6, flags, expression)
    assert "source=tune" in log
    actual = dict(re.findall(r"(\w+)=([^ ]+)", re.search(r"stage1_ntt_plan: (.*)", log)[1]))
    layout = (("length","length"), ("tile_layers","tile"), ("graph_bits","graph_bits"),
              ("outer_max_layers","max_radix_bits"), ("warp_tail","warp_tail"))
    assert any(r["max_exp"] >= p and r["b1"] == 32 and r["batch"] == 1 and
               r["ntt_type"] == f"stage1_{actual['convolution']}" and
               all(int(actual[key]) == r[column] for key, column in layout) for r in rows())
    run("linear", 6, flags, expression, 'ntt_convolution = "linear"\n')
    assert saved_points(out/"production/out.save",p,32,True) == saved_points(out/"linear/out.save",p,32,True)
    stronger = ["--tune","ntt,batch=1-128,time=2","--bits",str(p),"--naf-w","6"]
    limited = run("wall_budget", 6, [*stronger,"--tune-seconds","1","64"])
    assert "status=time_limit" in limited
    partial = list(out.glob("tune.toml.*.partial"))
    assert partial
    continued = run("continue_budget", 6, [*stronger,"64"])
    found = re.search(r"measured=(\d+) reused=(\d+)", continued)
    assert found and all(int(value) > 0 for value in found.groups())
    assert all(not checkpoint.exists() for checkpoint in partial)
    print("PASS native NAF, budget, mixed layouts, compact replay and production endpoint", flush=True)


if __name__ == "__main__":
    main()
