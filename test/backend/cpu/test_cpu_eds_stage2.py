"""Validate CPU EDS on completed Edwards points with a prime-by-prime oracle."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'test/stage1'))


import argparse
import ctypes
import json
import math
import os
import re
import subprocess
import threading
import time
import tomllib

from test_edwards_gpu_pipeline import checksum, stage1, mont


def save_point(path, n, b1, sigma=17):
    a24, x, z = stage1(n, sigma, b1)
    u = x * pow(z, -1, n) % n
    check = checksum(n, u, sigma, b1, "POINT")
    path.write_text(f"METHOD=ECM-EDWARDS-AM; VERSION=1; SCALAR=48LCM; SIGMA={sigma}; B1={b1}; "
                    f"N={n:#x}; X={u:#x}; STATUS=POINT; CHECKSUM={check};\n", encoding="ascii")
    return a24, u


def prime_product(n, u, a24, lower, upper):
    product = 1
    for q in range(lower, upper + 1):
        if any(q % d == 0 for d in range(2, math.isqrt(q) + 1)):
            continue
        _, z = mont.ladder(q, u, 1, a24, n)
        product = product * z % n
    return math.gcd(product, n)


def check_queue_auto_b2(entry, root, n):
    b1 = 1000
    task = 'ECMSTAGE2N="point.save",0,0,1'
    for backend in ("auto", "eds-gw", "plain"):
        case = root / f"queue_auto_b2_{backend}"
        case.mkdir()
        save_point(case / "point.save", n, b1)
        config = case / "ecm.toml"
        config.write_text(
            'config_version = 4\n[shared]\nworktodo_file = "worktodo.txt"\n'
            'finished_file = "finished.txt"\nlog_file = "ecm.log"\n[stage2]\nstage2_save_dir = "."\n'
            'b2_round_chain = false\ntune_runtime_enabled = false\n'
            'stage2_results_file = "results.jsonl"\n'
            f'[worker.3]\ndevice = "cpu"\ncpu_backend = "{backend}"\n'
            'cpu_memory_mib = 96\nauto_max_b2 = 500000\n'
            '[worker.4]\nb2_ratio = 5000\n', encoding="ascii")
        queue = case / "worktodo.txt"
        queue.write_text(f"[Worker #3]\n{task}\n", encoding="ascii")
        proc = subprocess.run([*entry, "--config", config, "--worker", "3", "--once", "--gui-events"],
                              cwd=case, capture_output=True, timeout=60)
        log = proc.stdout + proc.stderr
        (case / "worker.log.txt").write_bytes(log)
        assert proc.returncode == 0 and b"B2_source=auto" in log, (backend, log)
        result = json.loads((case / "results.jsonl").read_bytes())
        assert result["status"] == "NF" and 100 * b1 <= result["b2"] <= 500000, result
        if backend == "auto":
            choice = re.search(rb"cpu-auto-b2: backend=(gwpoly|eds-gw) B2=(\d+) .*"
                               rb"gwpoly_ET_seconds=([0-9.e+-]+) eds-gw_ET_seconds=([0-9.e+-]+)", log)
            assert choice, log
            chosen, b2, tree_et, eds_et = choice.groups()
            expected = "gwpoly" if float(tree_et) <= float(eds_et) else "eds-gw"
            assert chosen.decode() == expected == result["stage2-engine"]["backend"], (log, result)
            assert result["b2"] == int(b2), (log, result)
            assert b"stage2_source=component-probe" in log, log
            prices = re.search(rb"gwpoly_stage2_seconds=([0-9.e+-]+) eds-gw_stage2_seconds=([0-9.e+-]+) "
                               rb"component_probe_seconds=([0-9.e+-]+) component_probe_layouts=(\d+)", log)
            assert prices and all(float(value) > 0 for value in prices.groups()[:3]), log
            assert int(prices[4]) == 1, log  # Both plans use the same coefficient FFT layout.
        else:
            assert result["stage2-engine"]["backend"] == backend, result
        if backend != "plain":
            persisted = (case / "ecm.log").read_bytes()
            assert persisted.count(b"cpu-auto-b2:") == 1, persisted
            geometry = re.search(rb"cpu-auto-b2: backend=(?:gwpoly|eds-gw) B2=\d+ D=([1-9]\d*) ([LP]=\d+)", persisted)
            assert geometry and int(geometry[1]) == result["d"], persisted
            assert re.search(rb"stage2_plan: .* D=" + geometry[1] + rb" device=", persisted), persisted
            assert re.search(rb"stage2_execution_plan: .* D=" + geometry[1] + rb" " + geometry[2] + rb" ", persisted), persisted
        assert task not in queue.read_text(encoding="utf-8")
        assert task in (case / "finished.txt").read_text(encoding="utf-8")
    print("PASS queue_auto_b2", flush=True)


def check_time_adjustment(entry, root, n):
    for enabled in (0, 1):
        case = root / f"adjustment_{enabled}"
        case.mkdir()
        save = case / "point.save"
        save_point(save, n, 1000)
        save.write_bytes(save.read_bytes() * 5)
        config = case / "ecm.toml"
        config.write_text(
            'config_version = 4\n[shared]\nworktodo_file = "worktodo.txt"\n'
            'finished_file = "finished.txt"\n[stage2]\nstage2_save_dir = "."\n'
            'stage2_results_file = "results.jsonl"\nb2_round_chain = false\n'
            'tune_runtime_enabled = false\ntune_error_limit = 1.0\n'
            f'ecm_stage2_adjust = {enabled}\necm_stage2_adjust_ratio = 10.0\n'
            '[worker.3]\nstage2_hardware = "cpu"\ncpu_backend = "eds-gw"\n'
            'stage2_cpu_memory_mib = 96\nauto_max_b2 = 500000\n'
            'ecm_stage2_adjust_ratio = 10.0 # keep worker comment\n'
            '[worker.4]\necm_stage2_adjust_ratio = 1.25\n', encoding="ascii")
        original = config.read_bytes()
        queue = case / "worktodo.txt"
        cmd = [*entry, "--config", config, "--worker", "3", "--once", "--gui-events"]
        queue.write_text('[Worker #3]\nECMSTAGE2N="point.save",0,0,4\n', encoding="ascii")
        proc = subprocess.run(cmd, cwd=case, capture_output=True, timeout=60)
        log = proc.stdout + proc.stderr
        (case / "worker.log.txt").write_bytes(log)
        assert proc.returncode == 0 and log.count(b"curve_done:") == 4, log
        estimates = re.findall(rb"stage2_execution_estimate: stage1_s_per_curve=\S+ stage2_s_per_curve=\S+ adjustment_ratio=(\S+)", log)
        assert len(estimates) == 4 and float(estimates[0]) == 10, log
        if enabled:
            assert b"stage2_time_adjust:" in log and log.count(b"cpu-auto-b2:") == 1, log
            assert 1 / 3 - 1e-6 <= float(estimates[-1]) <= 3, estimates
            saved = config.read_text(encoding="ascii")
            parsed = tomllib.loads(saved)
            ratio = parsed["worker"]["3"]["ecm_stage2_adjust_ratio"]
            assert b"stage2_time_adjust_saved: worker=3" in log and 1 / 3 <= ratio <= 3, (log, saved)
            assert parsed["stage2"]["ecm_stage2_adjust_ratio"] == 10
            assert parsed["worker"]["4"]["ecm_stage2_adjust_ratio"] == 1.25
            assert "# keep worker comment" in saved
            queue.write_text('[Worker #3]\nECMSTAGE2N="point.save",0,4,1\n', encoding="ascii")
            restarted = subprocess.run(cmd, cwd=case, capture_output=True, timeout=60)
            restart_log = restarted.stdout + restarted.stderr
            (case / "restart.log").write_bytes(restart_log)
            found = re.search(rb"cpu-auto-b2:.*? adjustment_ratio=(\S+)", restart_log)
            assert restarted.returncode == 0 and found and math.isclose(float(found[1]), ratio, rel_tol=1e-5), restart_log
        else:
            assert b"stage2_time_adjust:" not in log and all(float(ratio) == 10 for ratio in estimates), log
            assert config.read_bytes() == original
    print("PASS runtime_time_adjustment", flush=True)


def check_component_reuse(entry, root, n):
    folder = root / "component_cache"
    folder.mkdir()
    profile = folder / "prices.toml"

    def launch(label, writable, extra=""):
        case = folder / label
        case.mkdir()
        save_point(case / "point.save", n, 1000)
        config = case / "ecm.toml"
        config.write_text(
            'config_version = 4\n[shared]\nworktodo_file = "worktodo.txt"\nfinished_file = "finished.txt"\n'
            '[stage2]\ncpu_backend = "eds-gw"\nstage2_save_dir = "."\nstage2_results_file = "results.jsonl"\n'
            'auto_min_b2 = 1000000\nauto_max_b2 = 1000000\ncpu_tune_repeat_min = 5\n'
            'b2_round_chain = false\n[worker.3]\ndevice = "cpu"\nstage2_cpu_threads = 1\n'
            f'tune_file = "{profile.as_posix()}"\ncpu_memory_mib = 96\n{extra}', encoding="utf-8")
        (case / "worktodo.txt").write_text('[Worker #3]\nECMSTAGE2N="point.save",0,0,1\n', encoding="ascii")
        return subprocess.Popen([*entry, "--config", config, "--worker", "3", "--once", "--gui-events",
                                 "--tune-runtime", str(writable)], cwd=case,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def finish(worker):
        log = worker.communicate(timeout=60)[0]
        assert worker.returncode == 0 and b"stage2_source=component-probe" in log, log
        line = next(line for line in log.splitlines() if b"cpu-auto-b2:" in line)
        return dict(re.findall(rb"([\w-]+)=([^ ]+)", line))

    first, second = launch("a", 1), launch("b", 1)
    a, b = finish(first), finish(second)
    assert sorted([a[b"component_cache_hits"], b[b"component_cache_hits"]]) == [b"0", b"1"], (a,b)
    assert a[b"stage2_seconds"] == b[b"stage2_seconds"]
    half = finish(launch("half", 0, "ecm_stage2_adjust = 0\necm_stage2_adjust_ratio = 0.5\n"))
    assert half[b"component_cache_hits"] == b"1" and float(half[b"cost_weight"]) == 1
    assert math.isclose(2 * float(half[b"stage2_seconds"]), float(a[b"stage2_seconds"]), rel_tol=1e-5)
    cache, = (folder / "cache/tune").glob("prices.cpu-components.*.cache")
    cache.write_bytes(b"truncated")
    before = profile.read_bytes()
    assert finish(launch("readonly", 0))[b"component_cache_hits"] == b"0"
    assert cache.read_bytes() == b"truncated" and profile.read_bytes() == before
    assert finish(launch("repair", 1))[b"component_cache_hits"] == b"0"
    assert finish(launch("reuse", 0))[b"component_cache_hits"] == b"1"
    print("PASS concurrent component reuse and corrupt cache recovery", flush=True)


def check_neighboring_eds_timing(entry, root, n):
    case = root / "neighboring_eds_timing"
    case.mkdir()
    save_point(case / "point.save", n, 1000)
    config = case / "ecm.toml"
    settings = (
        'config_version = 4\n[shared]\nworktodo_file = "worktodo.txt"\n'
        'finished_file = "finished.txt"\n[stage2]\nstage2_save_dir = "."\n'
        'b2_round_chain = false\ncpu_backend = "eds-gw"\n'
        'tune_error_limit = 1.0\n'
        '[worker.3]\ndevice = "cpu"\ntune_file = "cpu.toml"\ncpu_memory_mib = 96\n')
    queue = case / "worktodo.txt"
    command = [*entry, "--config", config, "--worker", "3", "--once", "--gui-events",
               "--cpu-tune-candidates", "1"]
    for label, upper, count in (("train", 1000000, 3), ("predict", 1020000, 1)):
        save = f"{label}.save"
        (case / save).write_bytes((case / "point.save").read_bytes() * count)
        config.write_text(settings+f"auto_min_b2 = {upper}\nauto_max_b2 = {upper}\n", encoding="ascii")
        queue.write_text(f'[Worker #3]\nECMSTAGE2N="{save}",0,0,{count}\n', encoding="ascii")
        proc = subprocess.run(command+["--tune-runtime","1" if label=="train" else "0"],
                              cwd=case,capture_output=True,timeout=60)
        log = proc.stdout+proc.stderr
        (case / f"{label}.log").write_bytes(log)
        assert proc.returncode == 0, log
    assert b"B2=1020000" in log and b"stage2_source=tune-nearby" in log, log
    nearby = float(re.search(rb"stage2_seconds=(\S+)", log)[1])
    # Preserve raw timings when workspace shrinks. Only manual calibration
    # scales empirical forecasts, independently of the CPU ranking weight.
    table = tomllib.loads((case / "cpu.toml").read_text(encoding="utf-8"))["cpu_stage2"]
    columns, *rows = table["matrix"]
    for row in rows:
        row[columns.index("planned_mib")] = 120
    write_cpu_timing_matrix(case / "cpu.toml", table, [columns, *rows])
    before = (case / "cpu.toml").read_bytes()
    best = min(r[columns.index("mean_seconds")] for r in rows)
    for label, upper, enabled, weight in (("fixed", 1000000, 0, 0), ("explicit", 1000000, 0, 0.25),
                                          ("auto", 1000000, 1, 0), ("neighbor", 1020000, 0, 0)):
        extra = f"cpu_stage2_cost_weight = {weight}\n" if weight else ""
        config.write_text(settings + f"auto_min_b2 = {upper}\nauto_max_b2 = {upper}\n"
                          f"ecm_stage2_adjust = {enabled}\necm_stage2_adjust_ratio = 0.5\n" + extra, encoding="ascii")
        save = f"{label}.save"
        (case / save).write_bytes((case / "point.save").read_bytes())
        queue.write_text(f'[Worker #3]\nECMSTAGE2N="{save}",0,0,1\n', encoding="ascii")
        proc = subprocess.run(command+["--tune-runtime","0"], cwd=case, capture_output=True, timeout=60)
        log = proc.stdout + proc.stderr
        (case / f"{label}.log").write_bytes(log)
        assert proc.returncode == 0, log
        line = next(line for line in log.splitlines() if b"cpu-auto-b2:" in line)
        values = dict(re.findall(rb"([\w-]+)=([^ ]+)", line))
        anchored = upper == 1020000
        assert values[b"stage2_source"] == (b"tune-nearby" if anchored else b"measured"), line
        ratio = 1 if enabled else 0.5
        expected = (nearby if anchored else best) * ratio
        assert float(values[b"cost_weight"]) == (weight or 1) and float(values[b"adjustment_ratio"]) == ratio, line
        assert int(values[b"component_probe_layouts"]) == 0
        assert math.isclose(float(values[b"stage2_seconds"]), expected, rel_tol=1e-5), line
        gui = re.search(rb"stage2_execution_estimate: .*?stage2_s_per_curve=(\S+) adjustment_ratio=(\S+)", log)
        assert gui and math.isclose(float(gui[1]), expected, rel_tol=1e-5) and float(gui[2]) == ratio, log
        assert (case / "cpu.toml").read_bytes() == before
    print("PASS neighboring_eds_timing", flush=True)


def write_cpu_timing_matrix(profile, table, rows):
    staging = profile.with_suffix(".new")
    staging.write_text(
        f'[cpu_stage2]\nformat = {table["format"]}\ncpu = ' + json.dumps(table["cpu"], ensure_ascii=False) +
        '\nsupported = ' + json.dumps(table["supported"]) + '\nmatrix = [\n' +
        ''.join(json.dumps(row) + ',\n' for row in rows) + ']\n', encoding="utf-8")
    # Match ecm_replace_file when a Windows reader still holds the old snapshot.
    deadline = time.monotonic() + 0.5
    while True:
        try:
            staging.replace(profile)
            return
        except OSError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33) or time.monotonic() >= deadline:
                raise
            time.sleep(.005)


def check_shared_auto_b2_feedback(entry, root, n):
    case = root / "shared_auto_b2_feedback"
    case.mkdir()
    save = case / "point.save"
    save_point(save, n, 1000)
    initial, other = 1133371, 1000000
    profile = case / "shared.toml"
    config = case / "ecm.toml"
    config.write_text(
        'config_version = 4\n[shared]\nworktodo_file = "worktodo.txt"\n'
        'tune_file = "shared.toml"\n[stage2]\nstage2_save_dir = "."\n'
        'stage2_results_file = "results.jsonl"\ncpu_backend = "gwpoly"\nb2_round_chain = false\n'
        'auto_min_b2 = 900000\nauto_max_b2 = 1133371\n'
        'cpu_tune_repeat_min = 1\ncpu_tune_time_gap = 0\n'
        'ecm_stage2_adjust = 0\necm_stage2_adjust_ratio = 0.75\n'
        '[worker.3]\nstage2_hardware = "cpu"\nstage2_cpu_threads = 1\nstage2_cpu_memory_mib = 96\n', encoding="ascii")
    original_config = config.read_bytes()
    base = [*entry, "--config", config, "--worker", "3", "--gui-events", "--cpu-tune-candidates", "1"]
    seed = case / "seed.save"
    seed.write_bytes(save.read_bytes() * 2)
    for b2 in (initial, other):
        train = subprocess.run([*base, "--save", seed, "--b2", str(b2), "--tune-runtime", "1"],
                               cwd=case, capture_output=True, timeout=60)
        assert train.returncode == 0, train.stdout + train.stderr

    table = tomllib.loads(profile.read_text(encoding="utf-8-sig"))["cpu_stage2"]
    columns, *samples = table["matrix"]
    b2, best, mean, deviation, repeats = map(columns.index,
        ("b2", "best_seconds", "mean_seconds", "stddev_seconds", "repeats"))
    assert {row[b2] for row in samples} == {initial, other}, samples

    def publish(first, second, first_mean=.002, second_mean=.010):
        visible = []
        for row in samples:
            candidate, average = (first, first_mean) if row[b2] == initial else (second, second_mean)
            if candidate is None:
                continue
            row[best], row[mean], row[deviation], row[repeats] = candidate, average, .005, 1
            visible.append(row)
        write_cpu_timing_matrix(profile, table, (columns, *visible))

    publish(.00015, None)
    # Simulate atomic writes from another worker at a curve boundary. The
    # minima can only improve. A single fast sample may overturn a ranking.
    updates = [(.00015, .000149), (.00015, .00005), (.00015, .00005, .002, .09),
               (.000051, .00005), (.000012, .00005), (.000012, .000049)]
    count = len(updates) + 1
    save.write_bytes(save.read_bytes() * count)
    worktodo = case / "worktodo.txt"
    worktodo.write_text(f'[Worker #3]\nECMSTAGE2N="point.save",0,0,{count}\n', encoding="ascii")
    results = case / "results.jsonl"
    results.unlink(missing_ok=True)
    log = []
    with subprocess.Popen([*base, "--once", "--tune-runtime", "0"], cwd=case,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as worker:
        timeout = threading.Timer(60, worker.kill)
        timeout.start()
        try:
            for line in worker.stdout:
                log.append(line)
                start = re.search(rb"curve_start: (\d+)/", line)
                if start and int(start[1]) <= len(updates):
                    publish(*updates[int(start[1]) - 1])
            assert worker.wait() == 0, log
        finally:
            timeout.cancel()
            if worker.poll() is None:
                worker.kill()
    log = b"".join(log)
    (case / "worker.log").write_bytes(log)
    bounds = [json.loads(line)["b2"] for line in results.read_bytes().splitlines()]
    assert bounds == [initial, initial, other, other, other, initial, initial], bounds
    estimates = re.findall(rb"stage2_execution_estimate: .*?stage2_s_per_curve=(\S+) adjustment_ratio=(\S+)", log)
    raw = [.00015] * 2 + [.00005] * 3 + [.000012] * 2
    assert len(estimates) == len(raw) and all(
        float(scale) == .75 and math.isclose(float(seconds), .75 * timing, rel_tol=1e-5)
        for (seconds, scale), timing in zip(estimates, raw)), estimates
    assert len(re.findall(rb"cpu-auto-b2-feedback:.* decision=switch", log)) == 2, log
    assert len(re.findall(rb"cpu-auto-b2-feedback:.* decision=keep", log)) == 1, log
    assert config.read_bytes() == original_config
    print("PASS shared_auto_b2_feedback", flush=True)


def check_auto_b2_sampling(entry, root, n):
    case = root / "auto_b2_sampling"
    case.mkdir()
    save = case / "point.save"
    save_point(save, n, 1000)
    initial, other = 1133371, 1000000
    profile = case / "cpu.toml"
    config = case / "ecm.toml"
    config.write_text(
        'config_version = 4\n[shared]\nworktodo_file = "worktodo.txt"\ntune_file = "cpu.toml"\n'
        '[stage2]\nstage2_save_dir = "."\nstage2_results_file = "results.jsonl"\n'
        'cpu_backend = "gwpoly"\nb2_round_chain = false\n'
        'auto_min_b2 = 900000\nauto_max_b2 = 1133371\necm_stage2_adjust = 0\n'
        'cpu_tune_repeat_max = 5\ncpu_tune_time_gap = 0.25\n'
        '[worker.3]\ndevice = "cpu"\nstage2_cpu_threads = 1\ncpu_memory_mib = 96\n', encoding="ascii")
    base = [*entry, "--config", config, "--worker", "3", "--gui-events", "--cpu-tune-candidates", "1"]
    for bound in (initial, other):
        train = subprocess.run([*base, "--save", save, "--b2", str(bound)], cwd=case,
                               capture_output=True, timeout=60)
        assert train.returncode == 0, train.stdout + train.stderr

    table = tomllib.loads(profile.read_text(encoding="utf-8-sig"))["cpu_stage2"]
    columns, *samples = table["matrix"]
    b2, best, mean, repeats = map(columns.index, ("b2", "best_seconds", "mean_seconds", "repeats"))
    for row in samples:
        incumbent = row[b2] == initial
        row[best], row[mean], row[repeats] = (.00015 if incumbent else .00014), (.065 if incumbent else .054), (3 if incumbent else 2)
    write_cpu_timing_matrix(profile, table, (columns, *samples))

    save.write_bytes(save.read_bytes() * 7)
    (case / "worktodo.txt").write_text('[Worker #3]\nECMSTAGE2N="point.save",0,0,7\n', encoding="ascii")
    results = case / "results.jsonl"
    results.unlink(missing_ok=True)
    proc = subprocess.run([*base, "--once"], cwd=case, capture_output=True, timeout=60)
    log = proc.stdout + proc.stderr
    (case / "worker.log").write_bytes(log)
    assert proc.returncode == 0, log
    assert re.findall(rb"cpu-auto-b2-sample: .* reason=(\w+)", log) == [b"minimum", b"close", b"close"], log
    assert len(re.findall(rb"cpu-auto-b2-feedback: .* decision=switch", log)) == 1, log
    bounds = [json.loads(line)["b2"] for line in results.read_bytes().splitlines()]
    assert bounds == [other, initial, other, initial, other, other, other], bounds
    _, *samples = tomllib.loads(profile.read_text(encoding="utf-8-sig"))["cpu_stage2"]["matrix"]
    assert {row[repeats] for row in samples} == {5}
    print("PASS Auto B2 minimum and close trials with a single settled switch", flush=True)


def check_wide_auto_b2(entry, root):
    # A provisional per-residue estimate used to veto the exact automatic
    # winner on M65521 even though the actual GWNUM layout fit in 512 MiB.
    case = root / "wide_auto_b2"
    case.mkdir()
    save_point(case / "point.save", (1 << 65521) - 1, 100, 26)
    (case / "worktodo.txt").write_text('ECMSTAGE2N="point.save",0,0,1\n', encoding="ascii")
    config = case / "ecm.toml"
    config.write_text("""config_version = 4
[shared]
worktodo_file = "worktodo.txt"
finished_file = "finished.txt"
log_file = ""
[stage2]
stage2_save_dir = "."
stage2_results_file = "results.jsonl"
cpu_backend = "eds-gw"
cpu_memory_mib = 512
tune_runtime_enabled = false
b2_round_chain = false
auto_min_b2 = 100000000
auto_max_b2 = 100000000
""", encoding="ascii")
    proc = subprocess.run([*entry, "--config", config, "--threads", "4", "--once", "--gui-events"],
                          cwd=case, capture_output=True, timeout=120)
    log = proc.stdout + proc.stderr
    (case / "run.log").write_bytes(log)
    assert proc.returncode == 0, log
    choice = re.search(rb"cpu-auto-b2: backend=eds-gw B2=100000000 D=(\d+) L=(\d+)", log)
    row = json.loads((case / "results.jsonl").read_bytes())
    engine = row["stage2-engine"]
    assert row["b2"] == 100000000 and row["factors"] == ["790298445919"], row
    assert choice and (int(choice[1]), int(choice[2])) == (row["d"], engine["polymult-length"]), log
    assert 0 < engine["planned-bytes"] <= 512 * 2**20, row
    print("PASS wide_auto_b2", flush=True)


def check_parallel_curve_workers(entry, root, n, target):
    case = root / "parallel_curve_workers"
    case.mkdir()
    # 1) Queue mode: 4 curves with 4 threads should auto-split into 4x1T with curve= tags.
    qsave = case / "batch4.save"
    with qsave.open("wb") as out:
        for sigma in (26, 27, 28, 29):
            tmp = case / f"s{sigma}.save"
            save_point(tmp, n, 20, sigma)
            out.write(tmp.read_bytes())
    (case / "worktodo.txt").write_text('ECMSTAGE2N="batch4.save",1000000,0,4\n', encoding="ascii")
    qcfg = case / "queue.toml"
    qcfg.write_text("""config_version = 4
[shared]
worktodo_file = "worktodo.txt"
finished_file = "finished.txt"
log_file = ""
[stage2]
stage2_save_dir = "."
stage2_results_file = "results.jsonl"
cpu_backend = "eds-gw"
stage2_cpu_threads = 4
cpu_memory_mib = 512
b2_round_chain = false
tune_runtime_enabled = false
""", encoding="ascii")
    proc = subprocess.run([*entry, "--config", qcfg, "--once", "--gui-events"],
                          cwd=case, capture_output=True, timeout=120)
    log = proc.stdout + proc.stderr
    (case / "queue.log").write_bytes(log)
    assert proc.returncode == 0, log
    assert b"stage2_queue: workers=4 threads_per_curve=1 " in log, log
    assert b"[curve 1] " in log and b"[curve 4] " in log, log
    assert b"queue_s_per_curve=" in log, log
    qrows = [json.loads(line) for line in (case / "results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(qrows) == 4 and sorted(r["Edwards"]["sigma"] for r in qrows) == [26, 27, 28, 29], qrows

    # 2) Direct comparison: mixed factor + NF batch must match serial (--curve-workers 1) in order.
    fsave = case / "factor4.save"
    with fsave.open("wb") as out:
        for sigma, mod in ((26, target), (27, target), (28, target), (29, target)):
            tmp = case / f"f{sigma}.save"
            save_point(tmp, mod, 20, sigma)
            out.write(tmp.read_bytes())
    dcfg = case / "direct.toml"
    dcfg.write_text("config_version = 4\n[shared]\nlog_file = \"\"\n[stage2]\nb2_round_chain = false\ntune_runtime_enabled = false\n", encoding="ascii")
    for tag, cw in (("serial", "1"), ("auto", "auto")):
        res = case / f"fac_{tag}.jsonl"
        sub = case / f"fac_{tag}.sub"
        p = subprocess.run([*entry, "--config", dcfg, "--backend", "eds-gw", "--save", fsave,
                            "--b2", "200000", "--threads", "4", "--memory-mib", "512",
                            "--curve-workers", cw, "--results", res, "--submission", sub],
                           cwd=case, capture_output=True, timeout=120)
        assert p.returncode == 0, p.stdout + p.stderr
        if cw == "1":
            assert b"curve_workers=" not in p.stdout, p.stdout
        else:
            assert b"curve_workers=4 threads_per_curve=1 " in p.stdout, p.stdout
    s_rows = [json.loads(l) for l in (case / "fac_serial.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    a_rows = [json.loads(l) for l in (case / "fac_auto.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(s_rows) == len(a_rows) == 4
    for a, b in zip(s_rows, a_rows):
        assert a["Edwards"]["sigma"] == b["Edwards"]["sigma"]
        assert a["status"] == b["status"] == "F"
        assert a.get("factors") == b.get("factors") == ["10007"]

    # 3) TOML stage2_cpu_curve_workers & stage2_cpu_memory_mib precedence (CLI --curve-workers overrides TOML).
    tcfg = case / "toml_cw.toml"
    tcfg.write_text("""config_version = 4
[shared]
log_file = ""
[stage2]
stage2_cpu_memory_mib = 512
stage2_cpu_curve_workers = 2
b2_round_chain = false
tune_runtime_enabled = false
""", encoding="ascii")
    p_toml = subprocess.run([*entry, "--config", tcfg, "--backend", "eds-gw", "--save", fsave,
                             "--b2", "200000", "--threads", "4",
                             "--results", case / "toml_cw.jsonl", "--submission", case / "toml_cw.sub"],
                            cwd=case, capture_output=True, timeout=120)
    assert p_toml.returncode == 0 and b"curve_workers=2 threads_per_curve=2 " in p_toml.stdout, p_toml.stdout + p_toml.stderr
    p_cli = subprocess.run([*entry, "--config", tcfg, "--backend", "eds-gw", "--save", fsave,
                            "--b2", "200000", "--threads", "4", "--curve-workers", "1",
                            "--results", case / "toml_cw_cli.jsonl", "--submission", case / "toml_cw_cli.sub"],
                           cwd=case, capture_output=True, timeout=120)
    assert p_cli.returncode == 0 and b"curve_workers=" not in p_cli.stdout, p_cli.stdout + p_cli.stderr
    print("PASS parallel_curve_workers", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--combined", action="store_true", help="Invoke the unified ecm.exe host")
    parser.add_argument("--backend", choices=("eds", "eds-gw"), default="eds")
    parser.add_argument("--wide-auto-b2", action="store_true", help="Also test EDS-GW M65521 at 512 MiB")
    parser.add_argument("--large-polymult", action="store_true",
                        help="Exercise EDS-GW home tiling and a production-sized convolution (1 GiB budget)")
    args = parser.parse_args()
    if args.large_polymult and args.backend != "eds-gw":
        parser.error("--large-polymult requires --backend eds-gw")
    if args.wide_auto_b2 and args.backend != "eds-gw":
        parser.error("--wide-auto-b2 requires --backend eds-gw")
    root, exe = args.output.resolve(), args.exe.resolve(strict=True)
    root.mkdir(parents=True)
    config = root / "ecm.toml"
    config.write_text("config_version = 4\n[stage2]\nb2_round_chain = false\n", encoding="ascii")
    clean = root / "clean.save"
    factor = root / "factor.save"
    n = (1 << 127) - 1
    save_point(clean, n, 20)
    target = 10007 * n
    a24, u = save_point(factor, target, 20)
    assert prime_product(target, u, a24, 100, 134) == 10007
    assert prime_product(target, u, a24, 20, 100) == 1
    rows = []
    entry = [exe, "stage2", "--target", "cpu"] if args.combined else [exe]
    if args.backend == "eds-gw":
        if args.wide_auto_b2:
            check_wide_auto_b2(entry, root)
        check_queue_auto_b2(entry, root, n)
        check_time_adjustment(entry, root, n)
        check_neighboring_eds_timing(entry, root, n)
        check_component_reuse(entry, root, n)
        check_shared_auto_b2_feedback(entry, root, n)
        check_auto_b2_sampling(entry, root, n)
        check_parallel_curve_workers(entry, root, n, target)

    def run(name, save, b2, *extra, status="NF", expected=0, factor_value=None, event=None,
            stop_after=None):
        output = root / f"{name}.jsonl"
        submission = root / f"{name}.submission"
        cmd = [*entry, "--config", config, "--backend", args.backend, "--save", save,
               "--b2", str(b2), "--results", output, "--submission", submission,
               *(str(v) for v in extra)]
        if event:
            cmd += ["--stop-handle", str(event)]
        if stop_after:
            with subprocess.Popen(cmd, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  close_fds=False) as proc:
                prefix = bytearray()
                for line in proc.stdout:
                    prefix.extend(line)
                    if line.startswith(stop_after):
                        assert ctypes.windll.kernel32.SetEvent(ctypes.c_void_p(event))
                        break
                output_bytes = bytes(prefix) + proc.communicate(timeout=120)[0]
                assert stop_after in prefix, output_bytes
        else:
            proc = subprocess.run(cmd, cwd=root, capture_output=True, timeout=120,
                                  close_fds=not event)
            output_bytes = proc.stdout + proc.stderr
        (root / f"{name}.log").write_bytes(output_bytes)
        assert proc.returncode == expected, (name, proc.returncode, output_bytes)
        assert not submission.exists(), name
        if expected:
            assert not output.exists(), name
        else:
            results = [json.loads(line) for line in output.read_bytes().splitlines()]
            assert results and all(row["status"] == status for row in results), (name, results)
            for row in results:
                details = row["stage2-engine"]
                assert details["backend"] == args.backend and details["coverage"] == "eds-padded-wheel"
                if args.backend == "eds-gw":
                    assert details["ntt-length"] == 0 and details["rns-primes"] == 0
                if factor_value:
                    assert row["stage"] == 2 and row["factors"] == [str(factor_value)], row
            rows.append((name, results))
        print("PASS", name, flush=True)
        return output_bytes

    progress = run("serial", clean, 10**6, "--d", 210, "--log-level", "batches")
    backend = args.backend.encode()
    if args.backend == "eds-gw":
        original = rows[-1][1][0]["stage2-engine"]
        rounded_log = run("rounded_middle_product", clean, 10**6, "--d", 210,
                          "--b2-round-chain", 1, "--log-level", "curve")
        rounded = rows[-1][1][0]
        engine = rounded["stage2-engine"]
        first = max(engine["giant-first"], engine["phi-D"] // 2 + 1)
        block = engine["polymult-length"] - engine["phi-D"] + 1
        count = engine["giant-last"] - first + 1
        assert engine["polymult-length"] == original["polymult-length"], (original, engine)
        assert 0 <= engine["giant-last"] - original["giant-last"] < block, (original, engine)
        assert count > 0 and count % block == 0, engine
        assert engine["requested-B2"] == 10**6 < engine["actual-B2"] == rounded["b2"], rounded
        assert rounded["b2"] == engine["giant-last"] * 210 + 105 - engine["wheel-max-offset"], rounded
        assert f'B2={rounded["b2"]} requested_B2=1000000 D=210'.encode() in rounded_log, rounded_log

        fixed_config = config.read_text(encoding="ascii")
        config.write_text(fixed_config + "auto_b2 = true\nauto_max_b2 = 1000000\n", encoding="ascii")
        try:
            run("rounded_cap", clean, 10**6, "--d", 210, "--b2-round-chain", 1)
            capped = rows[-1][1][0]["stage2-engine"]
            assert capped["requested-B2"] == capped["actual-B2"] == 10**6, capped
        finally:
            config.write_text(fixed_config, encoding="ascii")
    assert b"stage2_execution_plan: backend=" + backend in progress, progress
    assert b"stage2_phase: Build EDS home window" in progress, progress
    assert b"stage2_phase: EDS giant steps" in progress, progress
    assert b"stage2_phase: EDS final GCD" in progress, progress
    batches = re.findall(rb"batched_progress: batch=(\d+)/(\d+)[^\r\n]+ backend=" + backend, progress)
    assert batches and all(0 < int(batch) <= int(total) for batch, total in batches), progress
    assert batches[-1][0] == batches[-1][1], progress
    run("threaded", clean, 10**6, "--d", 210, "--threads", 4)
    run("interval", factor, "100-134", "--d", 30, status="F", factor_value=10007)
    run("final_shift_factor", factor, "100-134", "--d", 6, status="F", factor_value=10007)
    assert rows[-1][1][0]["stage2-engine"]["ntt-length"] == 0
    wide_factor = root / "wide-factor.save"
    save_point(wide_factor, 10007 * ((1 << 19937) - 1), 20)
    run("wide_ntt_factor", wide_factor, "100-4000", "--d", 6, status="F", factor_value=10007)
    details = rows[-1][1][0]["stage2-engine"]
    if args.backend == "eds":
        assert details["rns-primes"] > 0
    else:
        assert details["polymult-length"] > 0 and details["fft-length"] > 0
    # D = 2 * 11 * 23 has a five-element summand after the eleven-element
    # summand. The two positive shifts from that home window share a spectrum.
    reused = run("shared_home_spectrum", factor, "100-134", "--d", 506,
                 status="F", factor_value=10007)
    if args.backend == "eds":
        assert b", 1 home spectrum reuses" in reused, reused
    else:
        # Keep several full chunks even when the planner can select mixed
        # radix lengths and fit a short interval in a single convolution.
        single = run("shared_gw_spectrum", clean, 10**7, "--d", 210, "--gw-check", "--memory-mib", 8)
        details = rows[-1][1][0]["stage2-engine"]
        assert details["checked-values"] > 0 and details["spectrum-reuses"] > 0, details
        multiple = run("parallel_gw_spectrum", clean, 10**7, "--d", 210, "--gw-check",
                       "--memory-mib", 8, "--threads", 4)
        parallel = rows[-1][1][0]["stage2-engine"]
        assert parallel["polymult-length"] == details["polymult-length"]
        assert parallel["checked-values"] == details["checked-values"]
        assert re.search(rb"EDS GWNUM helpers: [1-9][0-9]* chain groups", multiple), multiple
        fingerprint = re.compile(rb"EDS GWNUM accumulator ([0-9a-f]{16})")
        assert fingerprint.search(single)[1] == fingerprint.search(multiple)[1], (single, multiple)
        # Frozen pre-alias accumulators (0.90.13). Exercise full blocks,
        # a short final transform and retained kernel overlap in both modes.
        m4423 = root / "m4423.save"
        save_point(m4423, (1 << 4423) - 1, 20)
        for point, digest in ((clean, b"b82ea79270f8aa7d"), (m4423, b"00078fdd53698dd1")):
            for mode in (0, 1):
                log = run(f"kernel_prefix_{point.stem}_{mode}", point, 12345678, "--d", 2310,
                          "--threads", 4, "--gw-check", "--eds-interleave", mode,
                          "--tune-runtime", 0, "--memory-mib", 64)
                engine = rows[-1][1][0]["stage2-engine"]
                first = max(engine["giant-first"], engine["phi-D"] // 2 + 1)
                block = engine["polymult-length"] - engine["phi-D"] + 1
                count = engine["giant-last"] - first + 1
                assert count > block and count % block, engine
                assert engine["checked-values"] > 0 and engine["planned-bytes"] <= 64 * 2**20, engine
                assert bool(engine["eds-lanes"]) == bool(mode), engine
                assert fingerprint.search(log)[1] == digest, log
        if args.large_polymult:
            # Frozen 0.92.0 accumulator. The production carrier admits
            # 256 lanes, full waves, block boundaries and a partial tail.
            point = root / "m17807.save"
            factors = (42681080757353, 16604805228353603082215113)
            save_point(point, ((1 << 17807) - 1) // math.prod(factors), 20)
            log = run("streamed_inverse", point, 3100000000, "--d", 30030, "--memory-mib", 640,
                      "--threads", 4, "--exponent", 17807, "--known-factor", factors[0],
                      "--known-factor", factors[1], "--gw-check", "--eds-interleave", 1, "--tune-runtime", 0)
            engine = rows[-1][1][0]["stage2-engine"]
            assert engine["checked-values"] > 0 and engine["planned-bytes"] <= 640 * 2**20, engine
            assert fingerprint.search(log)[1] == b"9d0dceceaed2ae44", log
            seed = re.search(rb"table seed: skipped=(\d+) rows=(\d+) saved=([01])", log)
            assert seed and int(seed[1]) + int(seed[2]) == engine["phi-D"] - 1, log
            assert int(seed[2]) == 4 * engine["eds-lanes"], log
            if engine["eds-lanes"] >= 32:
                assert re.search(rb"[1-9][0-9]* streamed final inversion batches", log), log
                if engine["eds-cache"]:
                    assert re.search(rb"reduction: fused_terms=[1-9][0-9]* product_ms=", log), log
                if engine["polymult-length"] == 18432 and engine["eds-cache"]:
                    assert seed[3] == b"1" and b"saved=1 copied=0" in log, log

            # 17 divides 17867. Modulo 2^17-1 the Stage1 point has order
            # 8167, so a final-shift inverse fails after several good waves.
            # Compare both the recovered factor and the continued product.
            nonunit = root / "m17867.save"
            save_point(nonunit, (1 << 17867) - 1, 20, 26)
            log = run("streamed_replay", nonunit, 78254229, "--d", 4830, "--memory-mib", 640,
                      "--threads", 4, "--exponent", 17867, "--gw-check", "--eds-interleave", 1,
                      "--tune-runtime", 0, status="F", factor_value=468644753713)
            assert b"131071 revealed by an inversion (final interleaved progression)" in log, log
            assert re.search(rb", [1-9][0-9]* serial replays", log), log
            assert fingerprint.search(log)[1] == b"c87bac6bdb6863b1", log
            engine = rows[-1][1][0]["stage2-engine"]
            if engine["eds-lanes"] >= 32:
                assert b"streamed final inversion batches" in log, log

            # With a larger wheel the same nonunit is found during home.
            # Exercise production reduction without prechecking either edge.
            production = run("fused_factor", nonunit, 600000000, "--d", 30030,
                             "--eds-length", 10240, "--threads", 4, "--exponent", 17867,
                             "--memory-mib", 640, "--eds-interleave", 1, "--tune-runtime", 0,
                             status="F", factor_value=468644753713)
            engine = rows[-1][1][0]["stage2-engine"]
            assert not engine["checked-values"] and b"table seed:" not in production, production
            if engine["eds-cache"]:
                assert b"reduction: fused_terms=17103 " in production, production

            # A nonunit during construction disables the table seed, but
            # the deferred prefix must still be completed before scaling.
            split = run("table_nonunit", nonunit, 200000000, "--d", 30030, "--memory-mib", 640,
                        "--eds-length", 8192, "--eds-interleave", 1, "--threads", 4,
                        "--exponent", 17867, "--gw-check", "--tune-runtime", 0,
                        status="F", factor_value=468644753713)
            assert b"131071 revealed by an inversion" in split and b"table seed:" not in split, split
            assert fingerprint.search(split)[1] == b"c8ef58df0e6409fe", split

            flags = ("--exponent", 4423, "--threads", 4, "--gw-check", "--tune-runtime", 0)
            # A negative first giant and a partial window. No final shift
            # follows this reduction. Fingerprint from 0.93.2.
            home = run("home_product", m4423, 70000000, "--d", 30030, "--memory-mib", 160, *flags)
            assert b"home product: terms=2339 " in home and b"EDS GWNUM blocks:" not in home, home
            assert fingerprint.search(home)[1] == b"4c4c280353379309", home
            # Same wheel and length, two different first giant steps.
            # The first run has no spare table. The second starts too
            # late for a complete seed. Accumulators come from 0.93.1.
            geometry = ("--d", 30030, "--memory-mib", 160, "--eds-length", 8192,
                        "--eds-interleave", 1, *flags)
            recovered = run("table_recover", m4423, 200000000, *geometry)
            engine = rows[-1][1][0]["stage2-engine"]
            assert not engine["eds-cache"], engine
            copied = engine["phi-D"] // 2 - 4 * engine["eds-lanes"]
            seed = re.search(rb"table seed: skipped=\d+ rows=\d+ saved=0 copied=(\d+)", recovered)
            assert seed and int(seed[1]) == copied > 0, recovered
            assert b"home product: terms=2885 " in recovered, recovered
            assert b"reduction: fused_terms=0 " in recovered, recovered
            assert fingerprint.search(recovered)[1] == b"27e1e21c6c585f66", recovered
            serial = run("table_serial", m4423, 200000000, "--d", 30030, "--memory-mib", 160,
                         "--eds-length", 8192, "--eds-interleave", 1, "--threads", 1,
                         "--exponent", 4423, "--gw-check", "--tune-runtime", 0)
            assert b"saved=0 copied=2624" in serial, serial
            assert fingerprint.search(serial)[1] == fingerprint.search(recovered)[1], serial
            late = run("table_late", m4423, "150000000-210000000", *geometry)
            assert b"table seed:" not in late, late
            assert fingerprint.search(late)[1] == b"c9ef948a66e966b5", late

            # Compare with frozen accumulators from 0.91.2. The compact
            # plan admits a wheel which previously needed a larger budget.
            log = run("home_ratio_kernel", m4423, 3100000000, "--d", 30030, "--memory-mib", 160, *flags)
            assert fingerprint.search(log)[1] == b"860eee43ac68ecfc", log
            layout = rows[-1][1][0]["stage2-engine"]
            if layout["fft-description"] == "AVX-512 FFT length 256":
                tiled = run("home_ratio_tiled", m4423, 3100000000, "--d", 30030, "--memory-mib", 78, *flags)
                engine = rows[-1][1][0]["stage2-engine"]
                assert engine["planned-bytes"] <= 78 * 2**20 and engine["checked-values"], engine
                assert b"last home shift in two tiles" in tiled, tiled
                assert fingerprint.search(tiled)[1] == fingerprint.search(log)[1], tiled
            log = run("large_polymult", m4423, 10**11, "--d", 163590, "--memory-mib", 1024, *flags)
            engine = rows[-1][1][0]["stage2-engine"]
            assert engine["polymult-length"] > 49152 and engine["checked-values"] > 0, engine
            assert engine["planned-bytes"] <= 1024 * 2**20, engine
            assert fingerprint.search(log)[1] == b"aaf2a0f586562b7a", log
            fixed = run("fixed_spectrum", m4423, 10**11, "--d", 163590, "--memory-mib", 1024,
                        "--eds-length", 73728, "--eds-interleave", 1, *flags)
            engine = rows[-1][1][0]["stage2-engine"]
            assert engine["polymult-length"] == 73728 and engine["checked-values"], engine
            assert fingerprint.search(fixed)[1] == fingerprint.search(log)[1], fixed
            assert b"steady_count=14 " in fixed and b"tail_ms=" in fixed, fixed
            if engine["eds-cache"]:
                assert b"fixed spectrum: rows_reused=0 " in fixed, fixed
            run("bad_length", m4423, 10**11, "--d", 163590, "--eds-length", 102401,
                *flags, expected=1)
            run("length_without_wheel", m4423, 10**11, "--eds-length", 102400, *flags, expected=1)
            run("length_with_rounding", m4423, 10**11, "--d", 163590, "--eds-length", 102400,
                "--b2-round-chain", 1, *flags, expected=1)
            if engine["fft-description"] == "AVX-512 FFT length 256":
                # At this cap the model selects a larger raw transform.
                # Its second whole-curve trial must compare a shorter
                # spectrum with the same lanes and actual endpoint.
                pair = root / "joint.save"
                pair.write_bytes(m4423.read_bytes() * 2)
                profile = root / "joint.toml"
                joint = run("joint", pair, 10**11, "--d", 163590, "--memory-mib", 440,
                            "--threads", 4, "--exponent", 4423, "--tune-profile", profile,
                            "--tune-min-repeats", 1, "--cpu-tune-candidates", 2, "--tune-runtime", 1)
                raw, cached = (row["stage2-engine"] for row in rows[-1][1])
                assert not raw["eds-cache"] and cached["eds-cache"], joint
                assert raw["eds-lanes"] == cached["eds-lanes"] and cached["spectrum-reuses"], joint
                assert raw["polymult-length"] > cached["polymult-length"], joint
                assert max(raw["planned-bytes"], cached["planned-bytes"]) <= 440 * 2**20, joint
                assert b"fixed spectrum: rows_reused=34560 " in joint, joint
                assert len(tomllib.loads(profile.read_text(encoding="utf-8-sig"))["cpu_stage2"]["matrix"]) == 3
                before = profile.read_bytes()
                pinned = run("joint_pinned", m4423, 10**11, "--d", 163590, "--memory-mib", 440,
                             "--threads", 4, "--exponent", 4423, "--tune-profile", profile,
                             "--eds-length", cached["polymult-length"], "--tune-runtime", 1)
                assert b"fixed spectrum: rows_reused=34560 " in pinned and profile.read_bytes() == before
        override = root / "memory.toml"
        override.write_text("config_version = 4\n[stage2]\ncpu_memory_mib = 96\n", encoding="ascii")
        for cfg, extra, expected in ((config, [], 4096), (override, [], 96),
                                     (override, ["--memory-mib", "128"], 128)):
            cmd = [*entry, "--backend", args.backend, "--save", clean, "--b2", "10000",
                   "--dry-run", "--config", cfg, *extra]
            proc = subprocess.run(cmd, cwd=root, capture_output=True, timeout=60)
            assert proc.returncode == 0 and f"memory_mib={expected} ".encode() in proc.stdout, proc
        print("PASS gw_budget_precedence", flush=True)

        # Verify automatic curve-worker scheduling preserves eds_cache=1 instead of
        # falling back to 1x4T due to single-candidate probing, and emits diagnostics.
        if args.backend == "eds-gw":
            sched_dir = root / "auto_curve_schedule"
            sched_dir.mkdir()
            batch_save = sched_dir / "batch.save"
            batch_save.write_bytes(m4423.read_bytes() * 4)
            sched_cfg = sched_dir / "ecm.toml"
            sched_cfg.write_text(
                'config_version = 4\n'
                '[shared]\nworktodo_file = "worktodo.txt"\nfinished_file = "finished.txt"\n'
                '[stage2]\nstage2_save_dir = "."\nstage2_results_file = "results.jsonl"\n'
                'b2_round_chain = false\ntune_runtime_enabled = false\n'
                '[worker.3]\nstage2_hardware = "cpu"\ncpu_backend = "eds-gw"\n'
                'stage2_cpu_threads = 4\nstage2_cpu_memory_mib = 1024\n'
                'stage2_cpu_curve_workers = "auto"\n',
                encoding="ascii",
            )
            (sched_dir / "worktodo.txt").write_text(
                '[Worker #3]\nECMSTAGE2N="batch.save",200000000,0,4\n',
                encoding="ascii",
            )
            proc = subprocess.run(
                [*entry, "--config", sched_cfg, "--worker", "3", "--once", "--gui-events"],
                cwd=sched_dir, capture_output=True, timeout=120,
            )
            sched_log = proc.stdout + proc.stderr
            (sched_dir / "worker.log").write_bytes(sched_log)
            assert proc.returncode == 0, sched_log
            assert re.search(rb"stage2_curve_schedule: backend=eds-gw mode=[24]x[12]T ", sched_log), sched_log
            assert b"curve_workers=4 " in sched_log or b"curve_workers=2 " in sched_log, sched_log
            sched_rows = [json.loads(line) for line in (sched_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
            assert len(sched_rows) == 4, sched_rows
            print("PASS auto_curve_schedule_eds_gw", flush=True)

            # Verify multi-topology runtime tuning writes format = 5 with curve_workers
            # and slot_seconds, explores multiple topologies, and updates continuously.
            topo_dir = root / "auto_topo_tune"
            topo_dir.mkdir()
            topo_save = topo_dir / "batch10.save"
            topo_save.write_bytes(m4423.read_bytes() * 10)
            topo_cfg = topo_dir / "ecm.toml"
            topo_cfg.write_text(
                'config_version = 4\n'
                '[shared]\nworktodo_file = "worktodo.txt"\nfinished_file = "finished.txt"\n'
                'tune_file = "tune.toml"\n'
                '[stage2]\nstage2_save_dir = "."\nstage2_results_file = "results.jsonl"\n'
                'b2_round_chain = false\ntune_runtime_enabled = true\n'
                'cpu_tune_repeat_min = 2\ncpu_tune_repeat_max = 6\n'
                '[worker.3]\nstage2_hardware = "cpu"\ncpu_backend = "eds-gw"\n'
                'stage2_cpu_threads = 4\nstage2_cpu_memory_mib = 1024\n'
                'stage2_cpu_curve_workers = "auto"\n',
                encoding="ascii",
            )
            (topo_dir / "worktodo.txt").write_text(
                '[Worker #3]\nECMSTAGE2N="batch10.save",200000000,0,10\n',
                encoding="ascii",
            )
            proc = subprocess.run(
                [*entry, "--config", topo_cfg, "--worker", "3", "--once", "--gui-events"],
                cwd=topo_dir, capture_output=True, timeout=180,
            )
            topo_log = proc.stdout + proc.stderr
            (topo_dir / "worker.log").write_bytes(topo_log)
            assert proc.returncode == 0, topo_log
            assert b"reason=auto_tune_explore" in topo_log, topo_log
            tune_doc = tomllib.loads((topo_dir / "tune.toml").read_text(encoding="utf-8-sig"))
            cpu_tbl = tune_doc["cpu_stage2"]
            assert cpu_tbl["format"] == 5, cpu_tbl
            header, *data_rows = cpu_tbl["matrix"]
            assert "curve_workers" in header and "slot_seconds" in header, header
            best_col = header.index("best_seconds")
            cw_col = header.index("curve_workers")
            slot_col = header.index("slot_seconds")
            assert cw_col == best_col + 1 and slot_col == best_col + 2, header
            seen_cws = {row[cw_col] for row in data_rows}
            assert len(seen_cws) >= 2 and 1 in seen_cws, (seen_cws, data_rows)

            # Raising memory after tuning under a tighter budget must re-explore
            # newly unlocked per-slot plans instead of staying locked to older rows.
            mem_dir = root / "auto_topo_mem_raise"
            mem_dir.mkdir()
            mem_save = mem_dir / "batch8.save"
            mem_save.write_bytes(m4423.read_bytes() * 8)
            mem_cfg = mem_dir / "ecm.toml"
            def write_mem_cfg(mem_mib: int) -> None:
                mem_cfg.write_text(
                    'config_version = 4\n'
                    '[shared]\nworktodo_file = "worktodo.txt"\nfinished_file = "finished.txt"\n'
                    'tune_file = "tune.toml"\n'
                    '[stage2]\nstage2_save_dir = "."\nstage2_results_file = "results.jsonl"\n'
                    'b2_round_chain = false\ntune_runtime_enabled = true\n'
                    'cpu_tune_repeat_min = 2\ncpu_tune_repeat_max = 4\n'
                    '[worker.3]\nstage2_hardware = "cpu"\ncpu_backend = "eds-gw"\n'
                    f'stage2_cpu_threads = 2\nstage2_cpu_memory_mib = {mem_mib}\n'
                    'stage2_cpu_curve_workers = "auto"\n',
                    encoding="ascii",
                )
            write_mem_cfg(16)
            (mem_dir / "worktodo.txt").write_text(
                '[Worker #3]\nECMSTAGE2N="batch8.save",400000000,0,8\n',
                encoding="ascii",
            )
            p_low = subprocess.run(
                [*entry, "--config", mem_cfg, "--worker", "3", "--once", "--gui-events"],
                cwd=mem_dir, capture_output=True, timeout=180,
            )
            low_log = p_low.stdout + p_low.stderr
            (mem_dir / "low.log").write_bytes(low_log)
            assert p_low.returncode == 0, low_log
            low_tbl = tomllib.loads((mem_dir / "tune.toml").read_text(encoding="utf-8-sig"))["cpu_stage2"]
            low_rows = low_tbl["matrix"][1:]
            write_mem_cfg(512)
            (mem_dir / "finished.txt").unlink(missing_ok=True)
            for ckpt in mem_dir.glob("*.stage2.ckpt*"):
                ckpt.unlink(missing_ok=True)
            (mem_dir / "worktodo.txt").write_text(
                '[Worker #3]\nECMSTAGE2N="batch8.save",400000000,0,8\n',
                encoding="ascii",
            )
            p_high = subprocess.run(
                [*entry, "--config", mem_cfg, "--worker", "3", "--once", "--gui-events"],
                cwd=mem_dir, capture_output=True, timeout=180,
            )
            high_log = p_high.stdout + p_high.stderr
            (mem_dir / "high.log").write_bytes(high_log)
            assert p_high.returncode == 0, high_log
            assert b"reason=auto_tune_explore" in high_log, high_log
            high_tbl = tomllib.loads((mem_dir / "tune.toml").read_text(encoding="utf-8-sig"))["cpu_stage2"]
            high_rows = high_tbl["matrix"][1:]
            assert len(high_rows) > len(low_rows), (low_rows, high_rows)
            print("PASS auto_multi_topology_runtime_tune_v5", flush=True)
    recovered = run("grouped_chain_nonunit", factor, "26670-34440", "--d", 210,
                    status="F", factor_value=10007)
    assert b"10007 revealed by an inversion (progression (chains))" in recovered, recovered
    if args.backend == "eds-gw":
        recovered = run("parallel_chain_nonunit_replay", factor, "26670-120000", "--d", 210,
                        "--threads", 4, status="F", factor_value=10007)
        assert re.search(rb", [1-9][0-9]* serial replays", recovered), recovered
        stream_factor = root / "stream-factor.save"
        save_point(stream_factor, 10007 * ((1 << 65537) - 1), 20)
        streamed = run("wide_stream_factor", stream_factor, "26670-250000", "--d", 210,
                       "--gw-check", "--threads", 4, "--memory-mib", 256, status="F", factor_value=10007)
        assert b"interleaved lanes" in streamed, streamed
        stream = rows[-1][1][0]["stage2-engine"]
        assert stream["checked-values"] >= 4, stream
    run("padding", factor, 100, "--d", 30, status="F", factor_value=10007)
    run("wheel_prime", factor, "100-134", "--d", 254, status="F", factor_value=10007)
    run("past_factor", factor, "320-370", "--d", 30)
    square_factor = root / "square-factor.save"
    save_point(square_factor, 10007 * target, 20)
    run("repeated_factor", square_factor, "1000-1300", "--d", 254, status="F", factor_value=10007)
    saturated = root / "saturated.save"
    save_point(saturated, 10007, 20)
    run("saturated", saturated, "100-134", "--d", 6, expected=1)
    run("large_giant_index", clean, "70000000000-70000000600", "--d", 30)
    assert rows[-1][1][0]["stage2-engine"]["giant-first"] > 2**31
    run("large_giant_index_ntt", clean, "70000000000-70000030000", "--d", 30)
    late_ntt = rows[-1][1][0]["stage2-engine"]
    assert late_ntt["giant-first"] > 2**31
    assert late_ntt["ntt-length" if args.backend == "eds" else "polymult-length"] > 0
    run("bad_d", clean, 10**6, "--d", 18, expected=1)
    run("oversized_prime_wheel", clean, 10**6, "--d", 2_000_000_014, expected=1)
    run("forced_over_budget", clean, 10**8, "--d", 930930, "--memory-mib", 1, expected=1)
    repeated = root / "repeated.save"
    repeated.write_bytes(clean.read_bytes() * 2)
    run("batch", repeated, 10**4, "--curves", 2)
    assert len(rows[-1][1]) == 2
    run("repeat_same_request", repeated, 10**4, "--curves", 2)
    assert len(rows[-1][1]) == 2
    if sys.platform == "win32":
        kernel = ctypes.windll.kernel32
        kernel.CreateEventW.restype = ctypes.c_void_p
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        event = kernel.CreateEventW(None, True, True, None)
        assert event
        try:
            os.set_handle_inheritable(event, True)
            run("stop", clean, 10**8, expected=130, event=event)
            assert kernel.ResetEvent(ctypes.c_void_p(event))
            run("stop_in_stage2", clean, 10**10, expected=130, event=event, stop_after=b"EDS stage 2:")
            if args.backend == "eds-gw":
                assert kernel.ResetEvent(ctypes.c_void_p(event))
                run("stop_after_parallel_build", clean, 10**8, "--d", 2310, "--threads", 4,
                    expected=130, event=event, stop_after=b"EDS: building Theta_Z")
        finally:
            kernel.CloseHandle(event)
    assert not list(root.glob(".ecm_ckpt_stage2_direct_*"))
    (root / "summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
