"""Exercise CPU Stage2 runtime tuning with real save and worktodo curves."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'test/io'))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'test/stage1'))

import argparse
from collections import Counter
import json
import math
import re
import subprocess
import tomllib

from test_cpu_stage2_queue import HIT, POINTS
from test_cpu_eds_stage2 import save_point
from test_edwards_gpu_pipeline import checksum
from test_result_output_consistency import crc_valid


GPU_TOML = """[profile]
format = 13
unit = "full_stage2"

[condition.0]
uuid_hex = "fixture"

[ntt.0]
matrix = [
    ["length", "batch", "mean_seconds", "stddev_seconds", "repeats", "verified", "measurement_ids"],
    [1024, 1, 0.01, 0, 1, 1, "4:test"],
]
"""
B1, B2, MEMORY_MIB = 1000, 40000, 512


def read_tune(path):
    return tomllib.loads(path.read_text(encoding="utf-8-sig"))


CPU_COLUMNS = [
    "threads", "fft_length", "max_exponent", "backend",
    "b1", "b2", "d", "p", "eds_length", "eds_lanes", "planned_mib", "best_seconds", "version",
    "fft_impl", "eds_cache", "updated_at", "f_tree_splits", "gw_version", "modulus_mode", "polymult_isa",
    "tested_min", "tested_max",
    "mean_seconds", "repeats", "stddev_seconds",
]


def matrix_rows(table):
    assert table["format"] == 4
    records = []
    for host in [table, *table.get("host", {}).values()]:
        columns, *rows = host["matrix"]
        assert columns in (CPU_COLUMNS, CPU_COLUMNS + ["smt_extra"])
        records.extend(dict(zip(columns, row, strict=True), cpu=host["cpu"], supported=host["supported"])
                       for row in rows)
    return records


def assert_aligned_cpu_matrices(path):
    cpu = False
    edges = []
    decoder = json.JSONDecoder()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("["):
            cpu = line.startswith(("[cpu_stage2]", "[cpu_stage2.host."))
            edges = []
        elif cpu and line.startswith("    ["):
            at = 5
            current = []
            while True:
                while line[at] == " ":
                    at += 1
                _, at = decoder.raw_decode(line, at)
                current.append(at)
                if line[at] == "]":
                    break
                assert line[at] == ","
                at += 1
            assert not edges or current == edges, line
            edges = current


def read_results(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def verify_tune(row, memory=MEMORY_MIB):
    assert row["cpu"] and " supported:" not in row["cpu"] and row["supported"]
    assert row["gw_version"] and row["polymult_isa"]
    assert row["version"] and row["updated_at"].endswith("UTC")
    assert (row["tested_min"], row["tested_max"], row["b1"], row["b2"],
            row["threads"], row["modulus_mode"]) == (127, 127, B1, B2, [1, 0], "mersenne")
    assert row["max_exponent"] >= row["tested_max"]
    assert "smt_extra" not in row
    assert row["d"] >= 6 and row["d"] % 2 == 0
    assert row["p"] == sum(math.gcd(j, row["d"]) == 1 for j in range(1, row["d"] // 2 + 1))
    assert 0 <= row["f_tree_splits"] < 64 and row["fft_length"] > 0
    assert 0 < row["planned_mib"] <= memory
    assert math.isfinite(row["best_seconds"]) and 0 < row["best_seconds"] <= row["mean_seconds"]
    assert math.isfinite(row["stddev_seconds"]) and row["stddev_seconds"] >= 0


class Fixture:
    def __init__(self, executable, output):
        self.command = [executable]
        if executable.name.lower() == "ecm.exe":
            self.command.append("stage2")
        self.version = subprocess.check_output([*self.command, "--version"], text=True, timeout=30)
        if "CPU Stage2" not in self.version:
            self.command += ["--hardware", "cpu"]
            self.version = subprocess.check_output([*self.command, "--version"], text=True, timeout=30)
        self.output = output
        self.workflow = output / "workflow"
        self.workflow.mkdir()
        self.config = self.workflow / "ecm.toml"
        self.tune = self.workflow / "shared-profile.toml"
        self.tune.write_text(GPU_TOML, encoding="utf-8")
        self.config.write_text(
            'config_version = 4\n[shared]\ntune_file = "shared-profile.toml"\n'
            '[stage2]\nb2_round_chain = false\nstage2_cpu_threads = 1\ncpu_backend = "gwpoly"\ncpu_memory_mib = 512\n'
            'cpu_tune_candidates = 3\ncpu_tune_dense_d = false\n'
            'cpu_tune_repeat_min = 1\ncpu_tune_time_gap = 0\n'
            'tune_runtime_enabled = true\ncpu_tune_repeat_max = 2\n',
            encoding="utf-8",
        )
        self.save = self.workflow / "points.save"
        self.save.write_text(POINTS * 3, encoding="utf-8")
        self.hit = self.workflow / "hit.save"
        self.hit.write_text(HIT, encoding="utf-8")

    def start(self, name, *flags, config=None, folder=None):
        if folder is None:
            folder = self.output / name
            folder.mkdir()
        args = [*self.command, "--config", config or self.config,
                "--results", folder / "local.jsonl", "--submission", folder / "public.json.txt",
                *flags]
        args = list(map(str, args))
        (folder / "command.json").write_text(json.dumps(args, indent=2) + "\n", encoding="utf-8")
        log_path = folder / "run.log"
        with log_path.open("wb") as log:
            proc = subprocess.Popen(args, cwd=folder, stdout=log, stderr=subprocess.STDOUT)
        return proc, log_path, folder / "local.jsonl"

    def finish(self, started, expected=0):
        proc, log, results = started
        try:
            rc = proc.wait(timeout=180)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
        assert rc == expected, (rc, log, log.read_text(encoding="utf-8", errors="replace")[-2000:])
        return read_results(results)

    def save_flags(self, curves):
        return ("--save", self.save, "--exponent", 127, "--b2", B2, "--curves", curves)

    def save_run(self, name, *flags, curves=1):
        return self.finish(self.start(name, *self.save_flags(curves), *flags))


def check_backend_tune(f):
    mixed = f.workflow / "mixed-backends.toml"
    mixed.write_text(GPU_TOML, encoding="utf-8")
    both = ("--backend", "auto", "--tune-profile", mixed, "--tune-min-repeats", 1,
            "--cpu-tune-candidates", 1)
    sampled = f.save_run("mixed_explore", *both, curves=2)
    assert [row["stage2-engine"]["backend"] for row in sampled] == ["gwpoly", "eds-gw"], sampled
    assert all(row["status"] == "NF" and row["b2"] == B2 for row in sampled)
    table = read_tune(mixed)
    original = matrix_rows(table.pop("cpu_stage2"))
    assert table == tomllib.loads(GPU_TOML)
    assert [row["backend"] for row in original].count("eds-gw") == 1
    assert [row["backend"] for row in original].count("gwpoly") == 1
    eds, = [row for row in original if row["backend"] == "eds-gw"]
    assert eds["eds_length"] == sampled[-1]["stage2-engine"]["polymult-length"]
    assert eds["p"] == sampled[-1]["stage2-engine"]["phi-D"]
    assert eds["f_tree_splits"] == 0
    head = read_tune(mixed)["cpu_stage2"]
    columns, *rows = head["matrix"]
    for fastest in ("gwpoly", "eds-gw"):
        adjusted = [list(row) for row in rows]
        for row in adjusted:
            matches = row[columns.index("backend")] == fastest
            row[columns.index("best_seconds")] = 0.01 if matches else 1.0
            row[columns.index("mean_seconds")] = 20.0 if matches else 2.0
            row[columns.index("stddev_seconds")] = 25.0
            row[columns.index("repeats")] = 1 if matches else 10
        text = (GPU_TOML + "\n[cpu_stage2]\nformat = 4\ncpu = " + json.dumps(head["cpu"], ensure_ascii=False) +
                "\nsupported = " + json.dumps(head["supported"]) + "\nmatrix = [\n" +
                "".join("    " + json.dumps(row) + ",\n" for row in [columns, *adjusted]) + "]\n")
        mixed.write_text(text, encoding="utf-8")
        chosen, = f.save_run("mixed_read_" + fastest, *both, "--tune-runtime", 0)
        assert chosen["stage2-engine"]["backend"] == fastest, chosen
        forced = "gwpoly" if fastest == "eds-gw" else "eds-gw"
        forced_row, = f.save_run("mixed_force_" + forced, *both, "--tune-runtime", 0, "--backend", forced)
        assert forced_row["stage2-engine"]["backend"] == forced, forced_row
        assert mixed.read_text(encoding="utf-8") == text
    queue = f.output / "mixed_queue"
    queue.mkdir()
    queue_config = queue / "ecm.toml"
    queue_config.write_text('config_version = 4\n[shared]\nworktodo_file = "worktodo.txt"\n'
                            'finished_file = "finished.txt"\n[stage2]\nb2_round_chain = false\n'
                            'stage2_save_dir = "."\nstage2_cpu_threads = 1\ncpu_memory_mib = 512\n'
                            'cpu_tune_repeat_min = 1\n')
    (queue / "points.save").write_text(POINTS, encoding="utf-8")
    task = f'ECMSTAGE2=1,2,127,-1,"points.save",{B2},0,2'
    (queue / "worktodo.txt").write_text("[Worker #3]\n" + task + "\n", encoding="utf-8")
    queue_rows = f.finish(f.start("mixed_queue", *both[2:], "--tune-runtime", 0,
                                  "--worker", 3, "--once", config=queue_config, folder=queue))
    assert [row["stage2-engine"]["backend"] for row in queue_rows] == ["eds-gw", "eds-gw"]
    assert task not in (queue / "worktodo.txt").read_text(encoding="utf-8-sig")
    assert task in (queue / "finished.txt").read_text(encoding="utf-8-sig")
    submitted, = read_results(queue / "public.json.txt")
    assert submitted["curves"] == 2 and submitted["b2"] == B2 and "poly-size" not in submitted
    rounded = f.workflow / "mixed-rounded.toml"
    rounded_rows = f.save_run("mixed_rounded", *both, "--tune-profile", rounded,
                              "--b2-round-chain", 1, curves=2)
    assert [row["stage2-engine"]["backend"] for row in rounded_rows] == ["gwpoly", "eds-gw"], rounded_rows
    assert rounded_rows[0]["b2"] == rounded_rows[1]["b2"] >= B2, rounded_rows
    assert {row["b2"] for row in matrix_rows(read_tune(rounded)["cpu_stage2"])} == {rounded_rows[0]["b2"]}
    eds_profile = f.workflow / "eds-plans.toml"
    eds_runs = f.save_run("eds_plans", "--backend", "eds-gw", "--tune-profile", eds_profile,
                          "--tune-min-repeats", 1, "--cpu-tune-candidates", 3, curves=3)
    eds_rows = matrix_rows(read_tune(eds_profile)["cpu_stage2"])
    assert len(eds_rows) == 3 and all(row["backend"] == "eds-gw" for row in eds_rows)
    assert {(row["d"], row["eds_length"], row["eds_lanes"], row["eds_cache"]) for row in eds_rows} == {
        (row["d"], row["stage2-engine"]["polymult-length"], row["stage2-engine"]["eds-lanes"],
         row["stage2-engine"]["eds-cache"]) for row in eds_runs}
    assert len({row["eds_lanes"] for row in eds_rows}) >= 2
    assert all(0 < row["planned_mib"] <= MEMORY_MIB for row in eds_rows)
    print("PASS backend isolation, auto exploration and selection at the same B2", flush=True)


def check_refresh(f):
    profile = f.workflow / "refresh.toml"
    f.save_run("refresh_measure", "--backend", "auto", "--tune-profile", profile,
               "--cpu-tune-candidates", 1, curves=2)
    head = read_tune(profile)["cpu_stage2"]
    columns, *rows = head["matrix"]
    gw, eds = sorted((dict(zip(columns, row, strict=True)) for row in rows),
                     key=lambda row: row["backend"], reverse=True)
    generic = dict(gw, modulus_mode="general", max_exponent=4567)
    other_host = dict(gw, max_exponent=5678)
    stats = dict(mean_seconds=2, repeats=3, stddev_seconds=0.2, updated_at="2026-01-02")

    def host(name, records):
        cells = [columns, *([record[column] for column in columns] for record in records)]
        return ('cpu = ' + json.dumps(name, ensure_ascii=False) + '\nsupported = ' +
                json.dumps(head["supported"]) + '\nmatrix = [\n' +
                ''.join(json.dumps(row) + ',\n' for row in cells) + ']\n')

    trailer = '\n[cpu_gwnum_fft]\n# Preserved FFT samples\nformat = 1\n'
    profile.write_text(GPU_TOML + '\n[cpu_stage2]\nformat = 4\n' + host(head["cpu"], [
        dict(gw, max_exponent=1000000, planned_mib=1024), dict(eds, best_seconds=0.125, max_exponent=0, planned_mib=1024),
        generic, dict(eds, best_seconds=0.25, max_exponent=127, tested_min=107, tested_max=107, **stats)]) + trailer +
        '\n[cpu_stage2.host.1]\n' + host("Other CPU", [other_host]), encoding="utf-8", newline="\n")
    args = ("--tune-profile", profile)
    started = f.start("refresh_scan", "-tune", "refresh", *args)
    f.finish(started)
    assert "Scanned 5 rows, merged 1 duplicates, verified 3 plans, updated 3 ceilings (budget 512 MiB)" in \
        started[1].read_text(encoding="utf-8")
    assert "Updated 2 CPU workspace estimates" in started[1].read_text(encoding="utf-8")
    refreshed = profile.read_bytes()
    assert refreshed.startswith(GPU_TOML.encode()) and trailer.encode() in refreshed
    refreshed_rows = matrix_rows(read_tune(profile)["cpu_stage2"])
    actual = {(row.pop("cpu"), row["backend"], row["modulus_mode"]): row for row in refreshed_rows}
    expected = {(head["cpu"], "gwpoly", "mersenne"): gw,
                (head["cpu"], "eds-gw", "mersenne"): dict(eds, best_seconds=0.125, tested_min=107, **stats),
                (head["cpu"], "gwpoly", "general"): generic,
                ("Other CPU", "gwpoly", "mersenne"): other_host}
    assert actual == {key: dict(row, supported=head["supported"]) for key, row in expected.items()}, actual

    # Repeat from the top-level CLI when the test is running a combined executable.
    entry = f.command[:1] if "stage2" in f.command else f.command
    repeated = subprocess.run([*map(str, entry), "--tune", "refresh", "--config", str(f.config),
                               "--tune-profile", str(profile)], capture_output=True, text=True, timeout=60, check=True)
    assert "merged 0 duplicates, verified 2 plans, updated 0 ceilings" in repeated.stdout, repeated.stdout
    assert profile.read_bytes() == refreshed

    malformed = refreshed.replace(b'"eds-gw"', b'"bad-backend"', 1)
    assert malformed != refreshed
    profile.write_bytes(malformed)
    f.finish(f.start("refresh_malformed", "-tune", "refresh", *args), expected=1)
    assert profile.read_bytes() == malformed
    print("PASS CPU Stage2 tune refresh, duplicate observations, confirmed ceilings and safe rewrite", flush=True)


def check_tested_range_metadata(f):
    profile = f.workflow / "range-metadata.toml"
    measured_b2 = 134321
    command = ("--tune-profile", profile, "--cpu-tune-candidates", 1)
    flags = ("--save", f.save, "--exponent", 127, "--b2", measured_b2)
    f.finish(f.start("range_measure", *flags, *command, "--backend", "auto", "--curves", 2))
    head = read_tune(profile)["cpu_stage2"]
    columns = head["matrix"][0]
    plans = {row["backend"]: row for row in matrix_rows(head)}
    assert set(plans) == {"gwpoly", "eds-gw"}, plans

    def write(row, **changes):
        row = dict(row, best_seconds=0.000001, **changes)
        profile.write_text('[cpu_stage2]\nformat = 4\n' +
                           f'cpu = {json.dumps(head["cpu"])}\nsupported = {json.dumps(head["supported"])}\n' +
                           'matrix = [\n' + ''.join(json.dumps(cells) + ',\n' for cells in
                                                   (columns, [row[column] for column in columns])) + ']\n',
                           encoding="utf-8")

    for backend, plan in plans.items():
        for label, changes, reuse in (
            ("other_width", dict(tested_min=128, tested_max=128), True),
            ("out_of_order", dict(tested_min=2000, tested_max=0), True),
            ("above_ceiling", dict(tested_max=plan["max_exponent"] + 1), True),
            ("unknown_width", dict(tested_min="unknown", tested_max=0), True),
            ("ceiling", dict(max_exponent=126), False),
            ("smaller_workspace", dict(planned_mib=1024), True),
            ("larger_workspace", dict(planned_mib=plan["planned_mib"] * .5), False),
        ):
            write(plan, **changes)
            before = profile.read_bytes()
            started = f.start(f"range_{backend}_{label}", *flags, *command, "--backend", backend,
                              "--curves", 1, "--tune-runtime", 0, "--log-level", "curve")
            row, = f.finish(started)
            assert row["stage2-engine"]["backend"] == backend
            log = started[1].read_text(encoding="utf-8")
            assert bool(re.search(rf"^{backend}-tune: .*read-only", log, re.M)) == reuse, log
            assert profile.read_bytes() == before
        write(plan, tested_min=128, tested_max=128, planned_mib=1024)
        f.finish(f.start(f"range_observe_{backend}", *flags, *command, "--backend", backend,
                         "--curves", 1, "--tune-runtime-samples", 1))
        recorded, = matrix_rows(read_tune(profile)["cpu_stage2"])
        assert recorded["planned_mib"] == plan["planned_mib"]
        assert (recorded["tested_min"], recorded["tested_max"], recorded["best_seconds"], recorded["repeats"]) == (
            127, 128, 0.000001, 1), recorded

    def auto(name, backend, minimum, maximum):
        folder = f.output / name
        folder.mkdir()
        (folder / "points.save").write_text(POINTS, encoding="ascii")
        (folder / "worktodo.txt").write_text(
            '[Worker #1]\nECMSTAGE2=1,2,127,-1,"points.save",0,0,1\n', encoding="ascii")
        config = folder / "ecm.toml"
        config.write_text(f.config.read_text(encoding="utf-8") +
                          'stage2_save_dir = "."\necm_stage2_adjust = false\n' +
                          f'auto_min_b2 = {minimum}\nauto_max_b2 = {maximum}\n', encoding="utf-8")
        started = f.start(name, *command, "--backend", backend, "--once", "--tune-runtime", 0,
                          "--log-level", "curve", config=config, folder=folder)
        row, = f.finish(started)
        return row["b2"], started[1].read_text(encoding="utf-8")

    for backend, plan in plans.items():
        window = (100000, 200000) if backend == "gwpoly" else (measured_b2, measured_b2)
        write(plan, tested_min=128, tested_max=128, planned_mib=1024)
        bound, log = auto(f"range_auto_{backend}", backend, *window)
        assert bound == measured_b2 and "stage2_source=measured" in log, log
        assert "component_probe_layouts=0" in log, log
        write(plan, tested_min=128, tested_max=128, max_exponent=126)
        _, log = auto(f"range_auto_no_ceiling_{backend}", backend, *window)
        assert "stage2_source=measured" not in log and "stage2_source=tune-nearby" not in log, log

    plan = plans["eds-gw"]
    write(plan, tested_min=128, tested_max=128)
    _, log = auto("range_auto_anchor", "eds-gw", 140000, 140000)
    assert "stage2_source=tune-nearby" in log, log
    write(plan, tested_min=127, tested_max=127, planned_mib=1024)
    _, log = auto("range_auto_smaller_anchor", "eds-gw", 140000, 140000)
    assert "stage2_source=tune-nearby" in log, log
    write(plan, tested_min=127, tested_max=127, planned_mib=plan["planned_mib"] * .5)
    _, log = auto("range_auto_bad_anchor", "eds-gw", 140000, 140000)
    assert "stage2_source=tune-nearby" not in log, log
    # A closer sample that fails preflight must not mask the next valid anchor.
    invalid = dict(plan, b2=139999, planned_mib=plan["planned_mib"] * .5)
    extra = [invalid[k] for k in columns]
    write(plan, planned_mib=1024)
    text = profile.read_text(encoding="utf-8")
    profile.write_text(text[:text.rindex("]")] + json.dumps(extra) + ",\n]\n", encoding="utf-8")
    _, log = auto("range_auto_second_anchor", "eds-gw", 140000, 140000)
    assert "stage2_source=tune-nearby" in log, log
    print("PASS tested ranges are metadata, with ceiling and preflight guards for tune and Auto B2", flush=True)


def check_eds_lane_policy(f):
    config = f.workflow / "eds-interleave.toml"
    config.write_text(f.config.read_text(encoding="utf-8") +
                      'cpu_eds_interleave = 0\n[worker.3]\ncpu_eds_interleave = 1\n', encoding="utf-8")
    fixed = ("--backend", "eds-gw", "--d", 210)
    for name, extra, interleaved in (
        ("config_off", (), False),
        ("worker_on", ("--worker", 3), True),
        ("cli_off", ("--worker", 3, "--eds-interleave", 0), False),
    ):
        row, = f.finish(f.start("eds_" + name, *f.save_flags(1), *fixed, *extra, "--tune-runtime", 0,
                                "--tune-profile", "", config=config))
        assert (row["stage2-engine"]["eds-lanes"] > 0) == interleaved
    profile = f.workflow / "eds-lane-plans.toml"
    flags = (*fixed, "--eds-interleave", "auto", "--tune-profile", profile, "--tune-min-repeats", 1,
             "--cpu-tune-candidates", 4)
    observed = f.save_run("eds_lane_trials", *flags, curves=4)
    table = read_tune(profile)["cpu_stage2"]
    rows = matrix_rows(table)
    assert len(rows) == len(observed) == 4
    assert all(row["max_exponent"] > row["tested_max"] == 127 for row in rows), rows
    plain = next(row for row in rows if row["eds_lanes"] == 0)
    winner = next(row for row in rows if row["eds_lanes"] > 0 and row["eds_length"] == plain["eds_length"])
    assert {row["stage2-engine"]["eds-lanes"] for row in observed} == {row["eds_lanes"] for row in rows}
    columns, *samples = table["matrix"]
    lane_column, length_column, best_column = (columns.index(name) for name in
        ("eds_lanes", "eds_length", "best_seconds"))
    ceiling_column = columns.index("max_exponent")
    for row in samples:
        is_winner = (row[lane_column], row[length_column]) == (winner["eds_lanes"], winner["eds_length"])
        row[best_column] = 0.000001 if is_winner else 0.001
        if is_winner:
            row[ceiling_column] = winner["tested_max"]  # Legacy EDS profile.
    profile.write_text('[cpu_stage2]\nformat = 4\ncpu = ' + json.dumps(table['cpu'], ensure_ascii=False) +
                       '\nsupported = ' + json.dumps(table['supported']) + '\nmatrix = [\n' +
                       ''.join(json.dumps(row) + ',\n' for row in (columns, *samples)) + ']\n', encoding='utf-8')
    original = profile.read_bytes()
    replayed, = f.save_run("eds_lane_replay", *flags, "--tune-runtime", 0)
    actual = replayed["stage2-engine"]
    assert (actual["eds-lanes"], actual["eds-cache"], actual["polymult-length"]) == (
        winner["eds_lanes"], winner["eds_cache"], winner["eds_length"])
    assert profile.read_bytes() == original
    f.save_run("eds_ceiling_refresh_at_cap", *flags, "--tune-runtime", 1, "--tune-runtime-samples", 1)
    updated = matrix_rows(read_tune(profile)["cpu_stage2"])
    refreshed = next(row for row in updated if (row["eds_lanes"], row["eds_length"]) ==
                     (winner["eds_lanes"], winner["eds_length"]))
    assert refreshed["max_exponent"] == winner["max_exponent"], refreshed
    assert refreshed == dict(winner, best_seconds=0.000001), refreshed
    checked, = f.save_run("eds_lane_checked", *fixed, "--eds-interleave", 1, "--gw-check")
    assert checked["stage2-engine"]["eds-lanes"] > 0 and checked["stage2-engine"]["checked-values"] > 0
    queue = f.output / "eds_lane_autob2"
    queue.mkdir()
    (queue / "points.save").write_bytes(f.save.read_bytes())
    (queue / "worktodo.txt").write_text('[Worker #3]\nECMSTAGE2N="points.save",0,0,4\n', encoding="ascii")
    queue_config = queue / "ecm.toml"
    queue_config.write_text('config_version = 4\n[shared]\nworktodo_file = "worktodo.txt"\n'
                            'finished_file = "finished.txt"\ntune_file = "lanes.toml"\n[stage2]\n'
                            'stage2_save_dir = "."\ncpu_backend = "eds-gw"\n'
                            'b2_round_chain = true\necm_stage2_adjust = false\nauto_max_b2 = 500000\n'
                            'cpu_memory_mib = 512\nstage2_cpu_threads = 1\ncpu_tune_candidates = 4\n'
                            'cpu_tune_repeat_min = 1\n', encoding="ascii")
    rows = f.finish(f.start("eds_lane_autob2", "--worker", 3, "--once", config=queue_config, folder=queue))
    assert len(rows) == 4 and len({row["b2"] for row in rows}) == 1
    assert {row["stage2-engine"]["eds-lanes"] for row in rows} == {row["eds_lanes"] for row in
        matrix_rows(read_tune(queue / "lanes.toml")["cpu_stage2"])}
    assert len({row["stage2-engine"]["eds-lanes"] for row in rows}) > 1
    print("PASS EDS lane config precedence, same-shape trials and verified read-only replay", flush=True)


def check_compact_gw_tree(f):
    exponent = 86243
    save = f.workflow / "compact-gw.save"
    save_point(save, (1 << exponent) - 1, 20, sigma=26)
    started = f.start("compact_gw_check", "--save", save, "--exponent", exponent, "--b2", 7_000_000,
                      "--curves", 1, "--d", 2310, "--f-tree-splits", "compact-full", "--gw-check",
                      "--log-level", "curve")
    row, = f.finish(started)
    assert row["status"] == "NF" and row["d"] == 2310
    assert row["stage2-engine"]["checked-values"] > 0
    log = started[1].read_text(encoding="utf-8")
    assert "gwpoly-plan: ftree=compact" in log, log
    print("PASS compact F checkpoints with a short coefficient FFT and GMP verification", flush=True)


def check_best_at_cap(f):
    path = f.workflow / "legacy-format3-best.toml"
    args = ("--backend", "eds-gw", "--tune-profile", path, "--cpu-tune-candidates", 1,
            "--tune-runtime-samples", 1)
    f.save_run("best_first", *args)
    table = read_tune(path)["cpu_stage2"]
    row, = matrix_rows(table)
    assert row["best_seconds"] == row["mean_seconds"] and row["repeats"] == 1
    legacy_columns = [
        "threads", "gw_version", "modulus_mode", "polymult_isa", "fft_length", "max_exponent", "b1", "b2",
        "d", "p", "f_tree_splits", "planned_mib", "repeats", "mean_seconds", "stddev_seconds", "tested_min",
        "tested_max", "version", "updated_at", "fft_impl", "backend", "eds_length", "eds_lanes", "eds_cache",
        "eds_lane_plan",
    ]
    legacy = {**row, "eds_lane_plan": 1, "mean_seconds": 1000.0}
    path.write_text('[cpu_stage2]\nformat = 3\n' +
                    f'cpu = {json.dumps(table["cpu"])}\nsupported = {json.dumps(table["supported"])}\n' +
                    'matrix = [\n' + json.dumps(legacy_columns) + ',\n' +
                    json.dumps([legacy[key] for key in legacy_columns]) + ',\n]\n', encoding="utf-8")
    old_bytes = path.read_bytes()
    readonly = f.start("legacy_best_readonly", *f.save_flags(1), *args, "--tune-runtime", 0)
    reused, = f.finish(readonly)
    assert reused["stage2-engine"]["eds-lanes"] == row["eds_lanes"] and path.read_bytes() == old_bytes

    f.save_run("improve_best_at_cap", *args)
    table = read_tune(path)["cpu_stage2"]
    converted, = matrix_rows(table)
    assert 0 < converted["best_seconds"] < 1000.0
    assert (converted["mean_seconds"], converted["repeats"], converted["stddev_seconds"]) == (1000.0, 1, 0.0)
    columns, sample = table["matrix"]
    sample[columns.index("best_seconds")] = 1e-9
    path.write_text('[cpu_stage2]\nformat = 4\n' +
                    f'cpu = {json.dumps(table["cpu"])}\nsupported = {json.dumps(table["supported"])}\n' +
                    'matrix = [\n' + json.dumps(columns) + ',\n' + json.dumps(sample) + ',\n]\n', encoding="utf-8")
    before = path.read_bytes()
    f.save_run("retain_best_at_cap", *args)
    assert path.read_bytes() == before
    print("PASS format-3 EDS migration, one-sample reuse and best update beyond the statistics cap", flush=True)


def check_sampling_policy(f):
    path = f.workflow / "sampling-policy.toml"
    common = ("--backend", "auto", "--tune-profile", path, "--cpu-tune-candidates", 1)
    f.save_run("seed_sampling_policy", *common, curves=2)
    table = read_tune(path)["cpu_stage2"]
    columns, *rows = table["matrix"]
    backend, best, mean, deviation, repeats = map(columns.index,
        ("backend", "best_seconds", "mean_seconds", "stddev_seconds", "repeats"))
    for row in rows:
        is_tree = row[backend] == "gwpoly"
        row[best], row[mean], row[deviation], row[repeats] = (1e-6 if is_tree else 1.05e-6), .1, .2, (3 if is_tree else 2)
    path.write_text('[cpu_stage2]\nformat = 4\n' +
                    f'cpu = {json.dumps(table["cpu"])}\nsupported = {json.dumps(table["supported"])}\n' +
                    'matrix = [\n' + ''.join(json.dumps(row) + ',\n' for row in [columns, *rows]) + ']\n',
                    encoding="utf-8")
    initial = path.read_bytes()
    policy = f.workflow / "sampling.toml"
    policy.write_text(f.config.read_text(encoding="utf-8").replace(
        "cpu_tune_repeat_min = 1\ncpu_tune_time_gap = 0\n", "cpu_tune_time_gap = 0.10\n").replace(
        "cpu_tune_repeat_max = 2\n", "cpu_tune_repeat_max = 5\n"), encoding="utf-8")
    # Even when the faster historical sample belongs to EDS, read-only
    # selection may only use plans that reached the configured minimum.
    for row in rows:
        if row[backend] == "eds-gw":
            row[best] = 1e-9
    text = initial.decode("utf-8")
    start, _ = text.split("matrix = [", 1)
    path.write_text(start + 'matrix = [\n' + ''.join(json.dumps(row) + ',\n' for row in [columns, *rows]) + ']\n',
                    encoding="utf-8")
    read_only, = f.finish(f.start("sampling_min_read_only", *f.save_flags(1), *common, "--tune-runtime", 0,
                                  config=policy))
    assert read_only["stage2-engine"]["backend"] == "gwpoly", read_only
    path.write_bytes(initial)
    override = f.workflow / "sampling-worker.toml"
    override.write_text(policy.read_text(encoding="utf-8") +
                        '[worker.3]\ncpu_tune_time_gap = 0\n', encoding="utf-8")
    min_only = f.finish(f.start("sampling_worker_override", *f.save_flags(3), *common, "--worker", 3,
                                 config=override))
    assert [item["stage2-engine"]["backend"] for item in min_only] == ["eds-gw", "gwpoly", "gwpoly"]
    path.write_bytes(initial)
    sampled = f.finish(f.start("sampling_close", *f.save_flags(6), *common, config=policy))
    assert [item["stage2-engine"]["backend"] for item in sampled] == [
        "eds-gw", "gwpoly", "eds-gw", "gwpoly", "eds-gw", "gwpoly"]
    final = matrix_rows(read_tune(path)["cpu_stage2"])
    assert {row["repeats"] for row in final} == {5} and min(row["best_seconds"] for row in final) == 1e-6
    print("PASS CPU minimum samples, close-call trials, configured cap and read-only fallback", flush=True)


def check_wide_eds_tune(f):
    exponent = 110503
    save = f.workflow / "wide-eds.save"
    profile = f.workflow / "wide-eds.toml"
    save_point(save, (1 << exponent) - 1, 20, sigma=26)
    flags = ("--backend", "eds-gw", "--save", save, "--exponent", exponent, "--b2", 10_751_251_510,
             "--threads", 4, "--memory-mib", 4096, "--curves", 1,
             "--tune-profile", profile, "--tune-min-repeats", 1, "--cpu-tune-candidates", 1)
    train = f.start("wide_eds_train", *flags, "--tune-runtime", 1)
    observed, = f.finish(train)
    train_log = train[1].read_text(encoding="utf-8")
    assert "512 interleaved lanes" in train_log
    assert profile.exists(), train_log
    saved, = matrix_rows(read_tune(profile)["cpu_stage2"])
    assert (saved["backend"], saved["eds_lanes"], saved["d"]) == ("eds-gw", 512, observed["d"])
    original = profile.read_bytes()
    read_only = f.start("wide_eds_read_only", *flags, "--tune-runtime", 0)
    reused, = f.finish(read_only)
    assert observed["status"] == reused["status"] == "NF"
    assert reused["d"] == saved["d"]
    assert reused["stage2-engine"]["polymult-length"] == saved["eds_length"]
    log = read_only[1].read_text(encoding="utf-8")
    assert re.search(r"^eds-gw-tune: .* read-only", log, re.M), log
    assert profile.read_bytes() == original
    print("PASS 512-lane EDS tuning records are written and reused", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--portable-fixture", type=Path,
                        help="Compiled stage2_portable_fixture for GPU reader round-trip checks")
    parser.add_argument("--stage1", type=Path, help="Stage1 executable for cross-exponent reuse checks")
    parser.add_argument("--wide-eds-only", action="store_true",
                        help="Check the 512-lane EDS tuning round trip with four cores and 4096 MiB")
    parser.add_argument("--eds-lanes-only", action="store_true", help="Check EDS recurrence configuration and replay")
    parser.add_argument("--refresh-only", action="store_true", help="Check offline CPU Stage2 tune refresh")
    parser.add_argument("--range-metadata-only", action="store_true", help="Check tested ranges in CPU Stage2 tune")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    f = Fixture(args.cpu.resolve(strict=True), out)
    if args.wide_eds_only:
        check_wide_eds_tune(f)
        return
    if args.eds_lanes_only:
        check_eds_lane_policy(f)
        return
    if args.refresh_only:
        check_refresh(f)
        return
    if args.range_metadata_only:
        check_tested_range_metadata(f)
        return
    check_backend_tune(f)
    check_refresh(f)
    check_tested_range_metadata(f)
    check_eds_lane_policy(f)
    check_best_at_cap(f)
    check_sampling_policy(f)
    check_compact_gw_tree(f)
    original = f.tune.read_bytes()
    cold = f.start("cold_read_only", *f.save_flags(1), "--tune-runtime", 0)
    assert len(f.finish(cold)) == 1
    assert "gwpoly-tune: D=" not in cold[1].read_text(encoding="utf-8")
    assert f.tune.read_bytes() == original
    assert f.save_run("dry", "--dry-run") == []
    assert f.tune.read_bytes() == original
    checked, = f.save_run("check", "--gw-check")
    assert checked["stage2-engine"]["checked-values"] == 3
    assert f.tune.read_bytes() == original
    hit, = f.finish(f.start("factor", "--save", f.hit, "--b2", B2))
    assert (hit["status"], hit["stage"], hit["factors"]) == ("F", 2, ["10007"])
    assert f.tune.read_bytes() == original
    print("PASS dry-run, checked work and factor work produce no tune observations", flush=True)

    results = f.save_run("train", curves=6)
    assert len(results) == 6 and all(row["status"] == "NF" for row in results)
    assert [row["stage2-engine"]["save-line"] for row in results] == list(range(1, 7))
    assert all(row["b2"] == B2 for row in results)
    splits = map(int, re.findall(r"retained_splits=(\d+)", (out / "train" / "run.log").read_text(encoding="utf-8")))
    observed = Counter((row["d"], row["poly-size"], row["fft-length"], split)
                       for row, split in zip(results, splits, strict=True))
    assert 2 <= len(observed) <= 3, observed
    document = read_tune(f.tune)
    tuned = matrix_rows(document.pop("cpu_stage2"))
    assert document == tomllib.loads(GPU_TOML)
    assert_aligned_cpu_matrices(f.tune)
    assert {(row["d"], row["p"], row["fft_length"], row["f_tree_splits"]) for row in tuned} == set(observed)
    for row in tuned:
        verify_tune(row)
        shape = (row["d"], row["p"], row["fft_length"], row["f_tree_splits"])
        assert row["repeats"] == min(2, observed[shape])
    print("PASS fixed workload, candidate cycling, phase schema and preserved GPU profile", flush=True)

    state = f.tune.read_bytes()
    winner, = f.save_run("read_only", "--tune-runtime", 0)
    best = min(row["best_seconds"] for row in tuned)
    assert winner["d"] in {row["d"] for row in tuned if row["best_seconds"] == best}
    assert f.tune.read_bytes() == state
    forced, = f.save_run("forced", "--d", 210)
    assert forced["d"] == 210
    assert f.tune.read_bytes() == state
    rebudgeted, = f.save_run("other_budget", "--memory-mib", 256, "--tune-runtime", 0)
    assert rebudgeted["d"] == winner["d"] and f.tune.read_bytes() == state
    assert "gwpoly-tune: D=" in (out / "other_budget" / "run.log").read_text(encoding="utf-8")
    print("PASS read-only fastest reuse, explicit D and identical layouts across memory budgets", flush=True)

    old_budget = out / "old-budget.toml"
    table = read_tune(f.tune)["cpu_stage2"]
    columns, *rows = table["matrix"]
    budget_index = columns.index("planned_mib")
    version_index = columns.index("version")
    old_rows = []
    for row in rows:
        old = row.copy()
        old[budget_index] *= 1.5
        old[version_index] = "0.80.2"
        old_rows.append(old)
    other_width = old_rows[0].copy()
    for column in ("tested_min", "tested_max"):
        other_width[columns.index(column)] = 126
    old_budget.write_text(GPU_TOML + '\n[cpu_stage2]\nformat = 4\n' +
                          f'cpu = {json.dumps(table["cpu"])}\nsupported = {json.dumps(table["supported"])}\n' +
                          'matrix = [\n' + ''.join(f'    {json.dumps(row)},\n'
                                                  for row in [columns, *old_rows, other_width]) + ']\n',
                          encoding="utf-8")
    before = old_budget.read_bytes()
    stale = f.start("old_budget_read_only", *f.save_flags(1), "--tune-profile", old_budget, "--tune-runtime", 0)
    assert len(f.finish(stale)) == 1
    assert "gwpoly-tune: D=" in stale[1].read_text(encoding="utf-8")
    assert old_budget.read_bytes() == before
    observed_rows = f.save_run("refresh_old_budgets", "--tune-profile", old_budget, curves=len(rows))
    assert len(observed_rows) == len(rows)
    log = (out / "refresh_old_budgets" / "run.log").read_text(encoding="utf-8")
    splits = map(int, re.findall(r"retained_splits=(\d+)", log))
    sampled = {(r["d"], split) for r, split in zip(observed_rows, splits, strict=True)}
    current_memory = {(r["d"], r["f_tree_splits"]): r["planned_mib"] for r in tuned}
    for row in matrix_rows(read_tune(old_budget)["cpu_stage2"]):
        key = row["d"], row["f_tree_splits"]
        expected = current_memory[key] * (1 if key in sampled else 1.5)
        assert math.isclose(row["planned_mib"], expected, rel_tol=1e-11)
    # Offline refresh revalidates unselected candidates too.
    f.finish(f.start("refresh_unselected", "-tune", "refresh", "--tune-profile", old_budget))
    refreshed = read_tune(old_budget)
    refreshed_rows = matrix_rows(refreshed.pop("cpu_stage2"))
    current = {(row["d"], row["f_tree_splits"]): row for row in tuned}
    assert len(refreshed_rows) == len(current)
    for row in refreshed_rows:
        original = current[row["d"], row["f_tree_splits"]]
        assert row["planned_mib"] == original["planned_mib"]
        assert row["best_seconds"] <= original["best_seconds"]
        assert row["repeats"] >= original["repeats"]
    assert min(row["tested_min"] for row in refreshed_rows) == 126
    assert refreshed == tomllib.loads(GPU_TOML)
    print("PASS eligible historical timings reused and smaller verified workspace written back", flush=True)

    if "ABI=1/2/3/4/5" in f.version or "static gwpoly" in f.version:
        for mode, splits in [(0, 0), (2, 2)]:
            explicit = f.start(f"fixed_tree_{mode}", *f.save_flags(1), "--d", 210,
                               "--f-tree-splits", mode, "--gw-check")
            row, = f.finish(explicit)
            assert row["status"] == "NF" and row["stage2-engine"]["checked-values"] == 3
            assert f"retained_splits={splits}" in explicit[1].read_text(encoding="utf-8")

        joint = out / "joint.toml"
        flags = ("--save", f.save, "--exponent", 127, "--b2", 40_000_000,
                 "--tune-profile", joint, "--tune-min-repeats", 1, "--cpu-tune-candidates", 2)
        assert len(f.finish(f.start("train_same_d", *flags, "--curves", 2))) == 2
        table = read_tune(joint)["cpu_stage2"]
        cols, *rows = table["matrix"]
        d_column, split_column, mean_column = map(cols.index, ("d", "f_tree_splits", "best_seconds"))
        assert len(rows) == 2 and rows[0][d_column] == rows[1][d_column]
        assert rows[0][split_column] == 0 and rows[1][split_column] > 0
        rows[0][mean_column], rows[1][mean_column] = 2.0, 1.0
        joint.write_text('[cpu_stage2]\nformat = 4\n' +
                         f'cpu = {json.dumps(table["cpu"])}\nsupported = {json.dumps(table["supported"])}\n' +
                         'matrix = [\n' + ''.join(f'    {json.dumps(row)},\n' for row in [cols, *rows]) + ']\n',
                         encoding="utf-8")
        reuse = f.start("reuse_segmented_same_d", *flags, "--tune-runtime", 0, "--curves", 1)
        assert len(f.finish(reuse)) == 1
        log = reuse[1].read_text(encoding="utf-8")
        assert f'retained_splits={rows[1][split_column]}' in log
        assert f' f_tree_splits={rows[1][split_column]}' in log
        expanded = out / "expanded.toml"
        assert len(f.finish(f.start("train_expanded", *flags, "--tune-profile", expanded,
                                    "--cpu-tune-candidates", 6, "--cpu-tune-dense-d", 1, "--curves", 6))) == 6
        assert len(matrix_rows(read_tune(expanded)["cpu_stage2"])) == 6
        print("PASS ABI 5 fixed layouts, separate same-D samples, read-only reuse and six candidates", flush=True)

    migration = out / "format2.toml"
    columns = ["cpu", "threads", "gw_version", "modulus_mode", "fft_length", "fft_layout", "polymult_isa",
               "max_exponent", "b1", "b2", "d", "p", "f_tree_splits", "planned_mib", "repeats", "mean_seconds",
               "stddev_seconds", "tested_min", "tested_max", "version", "updated_at"]
    other = {**tuned[0], "cpu": "Fixture secondary processor"}
    rows = []
    for row in [*tuned, other]:
        old = {**row, "cpu": f'{row["cpu"]} supported: {row["supported"]}',
               "fft_layout": f'{row["polymult_isa"]} FFT length {row["fft_length"]}'}
        rows.append([old[column] for column in columns])
    migration.write_text(GPU_TOML + "\n[cpu_stage2]\nformat = 2\nmatrix = [\n" +
                         "".join(f"    {json.dumps(row)},\n" for row in [columns, *rows]) + "]\n",
                         encoding="utf-8")
    original_v2 = migration.read_bytes()
    from_v2, = f.save_run("format2_read_only", "--tune-profile", migration, "--tune-runtime", 0)
    legacy_winner = min(tuned, key=lambda row: row["mean_seconds"])
    assert from_v2["d"] == legacy_winner["d"] and migration.read_bytes() == original_v2
    f.save_run("format2_migrate_at_cap", "--tune-profile", migration, "--tune-runtime-samples", 1)
    migrated = read_tune(migration)
    def order(row):
        return row["cpu"], row["d"], row["f_tree_splits"]

    converted = sorted(matrix_rows(migrated.pop("cpu_stage2")), key=order)
    for row, old in zip(converted, sorted([*tuned, other], key=order), strict=True):
        assert row["best_seconds"] <= old["mean_seconds"]
        assert {k: v for k, v in row.items() if k not in {"best_seconds", "version", "updated_at"}} == {
            k: v for k, v in old.items() if k not in {"best_seconds", "version", "updated_at"}}
        if row["cpu"] == other["cpu"]:
            assert row["best_seconds"] == old["mean_seconds"]
    assert migrated == tomllib.loads(GPU_TOML)
    assert_aligned_cpu_matrices(migration)
    print("PASS format-2 reuse, capped migration, separate CPUs and aligned new matrices", flush=True)

    save_bytes = f.save.read_bytes()
    assert f.finish(f.start("save_alias", *f.save_flags(1), "--tune-profile", f.save), expected=1) == []
    assert f.save.read_bytes() == save_bytes
    config_bytes = f.config.read_bytes()
    assert f.finish(f.start("config_alias", *f.save_flags(1), "--tune-profile", f.config), expected=1) == []
    assert f.config.read_bytes() == config_bytes
    folder = out / "checkpoint_alias"
    folder.mkdir()
    checkpoint = f.save.with_name(f.save.name + ".stage2.ckpt")
    previous = checkpoint.stat().st_size if checkpoint.exists() else 0
    assert len(f.finish(f.start("seed_checkpoint", *f.save_flags(1), folder=folder))) == 1
    assert checkpoint.stat().st_size > previous
    checkpoint_bytes = checkpoint.read_bytes()
    original = (folder / "local.jsonl").read_bytes()
    f.finish(f.start("checkpoint_alias", *f.save_flags(1), "--tune-profile", checkpoint,
                     folder=folder), expected=1)
    assert checkpoint.read_bytes() == checkpoint_bytes
    assert (folder / "local.jsonl").read_bytes() == original
    print("PASS tune path aliases cannot overwrite input files", flush=True)

    state = f.tune.read_bytes()
    shared = out / "concurrent.toml"
    shared.write_text(GPU_TOML + '\n[[cpu_stage2]]\nlegacy = true\n', encoding="utf-8")
    pair = [f.start(f"writer_{i}", *f.save_flags(1), "--skip", i,
                    "--tune-profile", shared, "--tune-min-repeats", 1)
            for i in range(2)]
    assert all(len(f.finish(run)) == 1 for run in pair)
    concurrent = read_tune(shared)
    assert sum(row["repeats"] for row in matrix_rows(concurrent.pop("cpu_stage2"))) == 2
    assert concurrent == tomllib.loads(GPU_TOML)
    assert f.tune.read_bytes() == state
    print("PASS CLI overrides, legacy CPU replacement and concurrent tune writers", flush=True)

    queue = out / "queue"
    queue.mkdir()
    queue_config = queue / "ecm.toml"
    queue_config.write_text(
        'config_version = 4\n[shared]\nworktodo_file = "worktodo.txt"\n'
        'finished_file = "finished.txt"\nlog_file = "worker.log"\n'
        '[stage2]\nb2_round_chain = false\nstage2_save_dir = "."\ncpu_backend = "gwpoly"\nstage2_cpu_threads = 1\n'
        '[worker.3]\ntune_file = "tune-cpu.toml"\n',
        encoding="utf-8",
    )
    (queue / "points.save").write_text(POINTS, encoding="utf-8")
    task = f'ECMSTAGE2=1,2,127,-1,"points.save",{B2},0,2'
    worktodo = queue / "worktodo.txt"
    worktodo.write_text("[Worker #3]\n" + task + "\n", encoding="utf-8")
    results = f.finish(f.start("queue", "--worker", 3, "--once", "--gui-events",
                               "--log-level", "batches", config=queue_config, folder=queue))
    assert [row["Edwards"]["sigma"] for row in results] == [17, 18]
    assert task not in worktodo.read_text(encoding="utf-8-sig")
    assert (queue / "finished.txt").read_text(encoding="utf-8-sig").count(task) == 1
    queue_tune = queue / "tune-cpu.toml"
    queue_rows = matrix_rows(read_tune(queue_tune)["cpu_stage2"])
    assert not (queue / "tune.toml").exists()
    for row in queue_rows:
        verify_tune(row)
    assert sum(row["repeats"] for row in queue_rows) == 2
    for path in (queue / "run.log", queue / "worker.log"):
        events = path.read_text(encoding="utf-8")
        for name in ("Plan Stage2", "Generate and normalize", "Build baby-point",
                     "Prepare polynomial inverse", "Giant points", "Normalize fold", "Accumulate leaf"):
            assert f"stage2_phase: {name}" in events, (path, name)
        assert "stage2_real: B1=1000 B2=40000 D=" in events, path
        assert "batched_progress: batch=" in events and "left=" in events, path
    print("PASS worker tune override, live GWNUM phases and batches, and exact queue completion", flush=True)

    def lazy_record(sigma, x, status):
        n = 101 * 103
        return (f"METHOD=ECM-EDWARDS-AM; VERSION=1; SCALAR=48LCM; SIGMA={sigma}; B1=20; "
                f"N=0x{n:x}; X=0x{x:x}; STATUS={status}; CHECKSUM={checksum(n, x, sigma, 20, status)};\n")

    construction_factor = lazy_record(2, 1, "POINT")
    saved_factor = lazy_record(91, 103, "FACTOR")
    degenerate = lazy_record(91, 1, "POINT")
    lazy_task = 'ECMSTAGE2N="points.save",40000,0,3'

    def lazy_case(name, tail):
        folder = out / name
        folder.mkdir()
        config = folder / "ecm.toml"
        config.write_text(queue_config.read_text(encoding="utf-8"), encoding="utf-8")
        (folder / "points.save").write_text(construction_factor + saved_factor + tail, encoding="utf-8")
        (folder / "worktodo.txt").write_text(f"[Worker #3]\n{lazy_task}\n", encoding="utf-8")
        return config, folder

    def lazy_run(name, config, folder, *flags, expected=0):
        started = f.start(name, "--worker", 3, "--once", "--gui-events", *flags, config=config, folder=folder)
        return f.finish(started, expected=expected), started[1].read_text(encoding="utf-8")

    bad_checksum = degenerate.rsplit("CHECKSUM=", 1)[0] + "CHECKSUM=0;\n"
    bad_config, bad = lazy_case("checksum_tail", bad_checksum)
    rows, log = lazy_run("checksum_tail", bad_config, bad, expected=1)
    assert not rows and "save record 3: Edwards save CHECKSUM mismatch" in log and "curve_start:" not in log

    lazy_config, lazy = lazy_case("lazy_construction", degenerate)
    rows, log = lazy_run("lazy_dry_run", lazy_config, lazy, "--dry-run")
    assert not rows and "available=2 completed=0 remaining=2" in log
    rows, log = lazy_run("lazy_first_run", lazy_config, lazy, expected=1)
    assert [(row["stage"], row["factors"]) for row in rows] == [(1, ["101"])]
    assert "b2" not in rows[0] and "b2-min" not in rows[0]
    assert "curve_start: 1/2 record=1" in log and "curve_start: 2/2 record=3" in log
    assert "record=2 sigma=" not in log
    assert "degenerate Edwards curve in save record 3" in log
    assert lazy_task in (lazy / "worktodo.txt").read_text(encoding="utf-8")
    published = (lazy / "public.json.txt").read_bytes()
    rows_after_restart, log = lazy_run("lazy_resume", lazy_config, lazy, expected=1)
    assert rows_after_restart == rows and "completed=1 remaining=1" in log
    assert "curve_start: 2/2 record=3" in log and "curve_start: 1/2" not in log
    assert (lazy / "public.json.txt").read_bytes() == published
    print("PASS upfront checksums, deferred curve construction and checkpoint resume", flush=True)

    rounded_profile = out / "rounded.toml"
    rounded = f.save_run("round_train", "--b2-round-chain", 1, "--tune-profile", rounded_profile, curves=6)
    stored = matrix_rows(read_tune(rounded_profile)["cpu_stage2"])
    assert {(r["d"], r["b2"]) for r in rounded} == {(r["d"], r["b2"]) for r in stored}
    assert len({r["b2"] for r in rounded}) > 1 and all(r["b2"] >= B2 for r in rounded)
    assert all(r["stage2-engine"]["requested-B2"] == B2 and
               r["stage2-engine"]["actual-B2"] == r["b2"] for r in rounded)
    fastest = min(stored, key=lambda row: row["best_seconds"])
    reused, = f.save_run("round_read_only", "--b2-round-chain", 1, "--tune-profile", rounded_profile, "--tune-runtime", 0)
    assert (reused["d"], reused["b2"]) == (fastest["d"], fastest["b2"])

    round_queue = out / "round_queue"
    round_queue.mkdir()
    round_config = round_queue / "ecm.toml"
    round_config.write_text(queue_config.read_text().replace("b2_round_chain = false\n", ""))
    (round_queue / "points.save").write_text(POINTS)
    (round_queue / "worktodo.txt").write_text("[Worker #3]\n" + task + "\n")
    rows = f.finish(f.start("round_queue", "--worker", 3, "--once", "--d", 210,
                            config=round_config, folder=round_queue))
    public, = read_results(round_queue / "public.json.txt")
    assert [row["Edwards"]["sigma"] for row in rows] == [17, 18]
    assert public["curves"] == 2 and all(row["b2"] == public["b2"] > B2 for row in rows)
    assert (round_queue / "finished.txt").read_text(encoding="utf-8-sig").count(task) == 1
    override, = f.finish(f.start("round_override", *f.save_flags(1), "--d", 210,
                                 "--b2-round-chain", 0, config=round_config))
    assert override["b2"] == B2 and "actual-B2" not in override["stage2-engine"]
    capped = round_queue / "capped.toml"
    capped.write_text(round_config.read_text().replace("[stage2]", f"[stage2]\nauto_b2 = true\nauto_max_b2 = {B2}"))
    rejected = f.start("round_capped", *f.save_flags(1), "--d", 210, config=capped)
    assert f.finish(rejected, expected=1) == [] and "whole G block endpoint" in rejected[1].read_text()
    capped.write_text(capped.read_text().replace(f"auto_max_b2 = {B2}", "auto_max_b2 = 41000"))
    clamped, = f.finish(f.start("round_inside_last_cell", *f.save_flags(1), "--d", 210, config=capped))
    assert clamped["b2"] == 41000
    print("PASS rounded per-D tune identities, queue publication, CLI override and B2 cap", flush=True)

    for name, first, second, expected in (
        ("increasing_bounds", "40000", "60000", (None, 60000)),
        ("decreasing_bounds", "60000", "40000", (None, 40000)),
        ("explicit_intervals", "2000-40000", "3000-60000", (3000, 40000)),
    ):
        mixed = out / name
        mixed.mkdir()
        mixed_config = mixed / "ecm.toml"
        mixed_config.write_text(queue_config.read_text(encoding="utf-8"), encoding="utf-8")
        (mixed / "points.save").write_text(POINTS, encoding="utf-8")
        mixed_queue = mixed / "worktodo.txt"
        mixed_queue.write_text(f'ECMSTAGE2PART=1,2,127,-1,"points.save",{first},0,1\n'
                               f'ECMSTAGE2PART=1,2,127,-1,"points.save",{second},1,1\n', encoding="utf-8")
        for bounds in (first, second):
            rows = f.finish(f.start(name, "--once", "--tune-runtime", 0, config=mixed_config, folder=mixed))
            assert rows[-1]["b2"] == int(bounds.split("-")[-1])
            assert not (mixed / "public.json.txt").exists()
        for _ in range(2):
            mixed_queue.write_text('ECMSTAGE2=1,2,127,-1,"points.save",60000,0,2\n', encoding="utf-8")
            f.finish(f.start(name, "--once", "--tune-runtime", 0, config=mixed_config, folder=mixed))
            row, = read_results(mixed / "public.json.txt")
            assert (row.get("b2-min"), row["b2"]) == expected and row["curves"] == 2 and crc_valid(row)
            assert not mixed_queue.read_text(encoding="utf-8-sig").strip()
    print("PASS last-curve scalar B2, explicit interval intersection and duplicate-free publication retry", flush=True)

    unbound = out / "no_cpu_affinity"
    unbound.mkdir()
    unbound_config = unbound / "ecm.toml"
    unbound_config.write_text(
        queue_config.read_text(encoding="utf-8")
        .replace("[shared]", '[shared]\ncpu_affinity = "none"')
        .replace("[stage2]", "[stage2]\nauto_min_b2 = 100000\nauto_max_b2 = 200000"),
        encoding="utf-8",
    )
    (unbound / "points.save").write_text(POINTS, encoding="utf-8")
    (unbound / "worktodo.txt").write_text(
        '[Worker #3]\nECMSTAGE2=1,2,127,-1,"points.save",0,0,2\n', encoding="utf-8")
    unbound_run = f.start("unbound_auto_b2", "--worker", 3, "--once", "--gui-events",
                          config=unbound_config, folder=unbound)
    rows = f.finish(unbound_run)
    assert len(rows) == 2 and all(row["status"] == "NF" and 100000 <= row["b2"] <= 200000 for row in rows)
    assert "cpu-auto-b2: backend=gwpoly" in unbound_run[1].read_text(encoding="utf-8")
    assert not (unbound / "tune-cpu.toml").exists()
    eds_rounded = f.start("unbound_eds_rounded", *f.save_flags(1), "--worker", 3,
                          "--backend", "eds-gw", "--b2-round-chain", 1, config=unbound_config)
    row, = f.finish(eds_rounded)
    assert row["status"] == "NF" and row["b2"] >= B2 and row["stage2-engine"]["backend"] == "eds-gw"
    assert not (unbound / "tune-cpu.toml").exists()
    print("PASS GWNUM Auto B2 and rounded EDS-GW without CPU affinity or tune samples", flush=True)

    if args.portable_fixture:
        executable = args.portable_fixture.resolve(strict=True)
        assert subprocess.check_output([executable, "--cpu-thread-layout"], timeout=60).strip() == b"true"
        for path in (queue_tune, shared, migration):
            serialized = subprocess.check_output([executable, "--roundtrip", path], timeout=60,
                                                 encoding="utf-8")
            restored = tomllib.loads(serialized)
            current = read_tune(path)
            assert restored["cpu_stage2"] == current["cpu_stage2"]
            if "ntt" in current:
                assert "ntt" in restored
            if path == shared:
                path.write_text(serialized, encoding="utf-8", newline="\n")
                f.save_run("after_gpu_serialization", "--tune-profile", path, "--tune-runtime-samples", 3)
                after = read_tune(path)
                assert sum(row["repeats"] for row in matrix_rows(after.pop("cpu_stage2"))) == 3
                restored.pop("cpu_stage2")
                assert after == restored
        print("PASS CPU-only and mixed profiles survive the CUDA profile serializer", flush=True)

    if args.stage1:
        stage1 = args.stage1.resolve(strict=True)
        for exponent in (107, 2203):
            save = out / f"m{exponent}.save"
            command = [stage1, "--curve", "ed", "--target", "cpu", "--impl", "scalar",
                       "-d", "1", "-sigma", "17", "-gpucurves", "1", "-save", save,
                       str(B1), str(B1)]
            result = subprocess.run(command, input=str((1 << exponent) - 1).encode(), capture_output=True,
                                    cwd=out, timeout=60)
            (out / f"m{exponent}.log").write_bytes(result.stdout + result.stderr)
            assert result.returncode == 0 and save.exists()
            case = f.start(f"width_{exponent}", "--save", save, "--exponent", exponent,
                           "--b2", B2, "--curves", 1, "--tune-runtime", 0)
            row, = f.finish(case)
            assert row["status"] == "NF"
            reused = "gwpoly-tune: D=" in case[1].read_text(encoding="utf-8")
            assert reused == (exponent == 107), (exponent, row)
        added, = f.finish(f.start("width_observation", "--save", out / "m107.save", "--exponent", 107,
                                  "--b2", B2, "--curves", 1, "--tune-runtime-samples", 3))
        updated = matrix_rows(read_tune(f.tune)["cpu_stage2"])
        assert len(updated) == len(tuned)
        merged, = [row for row in updated if row["d"] == added["d"] and row["repeats"] == 3]
        assert (merged["repeats"], merged["tested_min"], merged["tested_max"]) == (3, 107, 127)
        print("PASS FFT-tier reuse across exponents and rejection at a different FFT tier", flush=True)

    (out / "summary.json").write_text(json.dumps(
        {"curves": sum(observed.values()), "sample_count": sum(row["repeats"] for row in tuned),
         "candidate_d": sorted(row["d"] for row in tuned), "reused_d": winner["d"],
         "queue_completed": len(results)}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
