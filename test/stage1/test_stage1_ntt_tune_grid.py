"""Check the Stage1 tune grid, timed groups and read-only/runtime production selection."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/stage2'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools/bench'))

import argparse
import json
import os
import re
import subprocess
import time
import tomllib

from stage2_tune_tables import ntt_matrix_lengths
from stage2_tune_matrix import NTT_COLUMN_ORDER
from test_stage1_ntt_production import edwards_stage1, ntt_executions, saved_points
from stage1_worker import pausable_process, read_log
from stage1_checkpoint_decode import checkpoint_cursor


TABLE_HEADER = (r" *(length) +(max_exp) +(ntt_shape) +(batch) +(iter/s) +(graph_steps) +"
                r"(GPU ms) +(steps) +(steps/block)(?: dataflow)? (pipeline)")
POINTS = r"\d+(?:x\d+)*"
TABLE_ROW = (rf" *(\d+) +(\d+) +([01]:(?:{POINTS}|3x\({POINTS}\)):[0-3]) +(\d+c) +(\d+\.\d{{3}}) +(\d+) +"
             r'(\d+\.\d{3}) +(\d+) +(\d+)(?: dataflow=\d+(?: uses="[^"]*")?)? (\S+)')


def check_find_probe_budget(log, first):
    start = re.search(r"stage1_ntt_find: .*best_batch=(\d+) graph=\d+", log)
    assert start, log
    search = log[start.end():].split("Single ", 1)[0]
    probes = re.findall(r" (\d+)c +\d+\.\d{3} +\d+ |stage1_ntt_reuse: .*batch=(\d+) ", search)
    last = int(start[1])
    assert all(first <= int(measured or reused) < last for measured, reused in probes), probes
    assert len(probes) <= (last - first).bit_length(), (first, last, len(probes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    exe = args.exe.resolve(strict=True)
    out = args.output.resolve()
    out.mkdir(parents=True)
    database = out / "tune.toml"

    def run(name, flags, *, stdin=None, runtime=False, settings="", convolution="linear", success=True):
        directory = out / name
        directory.mkdir()
        if "ntt_memory_mib" not in settings:
            settings += "\nntt_memory_mib = 2048\n"
        cfg = directory / "ecm.toml"
        cfg.write_text(f'config_version = 4\n[shared]\nlog_file = ""\ntune_file = "{database.as_posix()}"\n'
                       f'[stage1]\ntarget = "gpu"\ngpu_algorithm = "ntt"\nstage1_gpu_device = {args.device}\n'
                       f'ntt_convolution = "{convolution}"\nexponent_cache_dir = "off"\nhandoff_mode = "off"\n{settings}\n'
                       f'[stage2]\ntune_runtime_enabled = {str(runtime).lower()}\n', encoding="utf-8")
        result = subprocess.run([str(exe), "--config", str(cfg), *flags], input=stdin, cwd=directory,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace", timeout=240)
        (directory / "run.log").write_text(result.stdout, encoding="utf-8")
        assert (result.returncode == 0) == success, (name, result.stdout[-2500:])
        lines = result.stdout.splitlines()
        prefix = "" if "--no-log-timestamp" in flags else r"\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\] "
        first_measurement = True
        header = None
        for i, line in enumerate(lines):
            if "stage1_ntt_tune:" in line:
                assert re.fullmatch(prefix + r"=+", lines[i+1]), name
            if "stage1_ntt_round:" in line or "stage1_ntt_pfa_scan:" in line or "stage1_ntt_graph_scan:" in line or "stage1_ntt_find:" in line:
                first_measurement = True
            if match := re.fullmatch(prefix + TABLE_HEADER, line):
                header = match
                assert re.fullmatch(prefix + TABLE_ROW, lines[i+1]), name
            if row := re.fullmatch(prefix + TABLE_ROW, line):
                assert bool(re.fullmatch(prefix + TABLE_HEADER, lines[i-1])) == first_measurement, name
                assert header is not None, name
                for column in range(1, 10):
                    edge = 0 if column == 3 else 1
                    assert row.span(column)[edge] == header.span(column)[edge], (header[0], line)
                if " dataflow pipeline" not in header[0]:
                    assert row.start(10) == header.start(10), (header[0], line)
                first_measurement = False
        return result.stdout

    def measurements():
        local = database.parent / "cache/tune" / (database.stem + ".history.toml")
        return local if local.exists() else database

    def read_ntt_rows(path):
        fields, *values = ntt_matrix_lengths(tomllib.loads(path.read_text(encoding="utf-8"))["ntt"]["matrix"])
        return [dict(zip(fields, row)) for row in values]

    def rows():
        raw = measurements()
        result = read_ntt_rows(raw)
        if raw != database:
            result.extend(r for r in read_ntt_rows(database) if not r.get("quality"))
        return result

    def coverage(row):
        tested = {(row["sample_phase"], row["repeats"]): row["sample_target_ms"]}
        for pair in filter(None, row.get("tested_groups", "").split(",")):
            phase, groups, ms = map(int, re.split("[/:]", pair))
            tested[phase, groups] = max(tested.get((phase, groups), 0), ms)
        return tested

    def write_matrix(header, fields, values):
        matrix = "".join(json.dumps(row) + ",\n" for row in [fields, *values])
        measurements().write_text(header.split("matrix = [", 1)[0] + "matrix = [\n" + matrix + "]\n", encoding="utf-8")

    for index, spec in enumerate(("force=2", "force,force=0", "exp=61,length=8", "naf=12-6", "batch=0", "batch=513",
                                  "exp=31", "time=0", "ntt,naf=6,naf=7", "typo=1",
                                  "repeat=2", "repeat=1:0", "repeat=:2", "repeat=21:1",
                                  "find", "find=", "find=0", "find=100", "find95", "find=1,find=99", "repeat=1:2:3", "repeat=2:2,repeat=1:1")):
        log = run(f"bad{index}", ["-tune", spec], success=False)
        assert "INPUT[cli]" in log
        if spec == "exp=61,length=8":
            assert "conflict" in log and "length" in log and "exp" in log
    assert not database.exists()

    for i, value in enumerate(("-1", "5242882", '"invalid"')):
        log = run(f"bad_dictionary_threshold_{i}", ["-tune", "ntt,length=64"],
                  settings=f"ntt_naf_gpu_min_bits = {value}", success=False)
        assert "ntt_naf_gpu_min_bits" in log

    # Set a valid but deliberately slow/fast device time so both record paths
    # are deterministic even with normal fluctuations in GPU clocks.
    for mode, batch in (("compact", ""), ("explicit", ",batch=1")):
        database = out / f"recheck_{mode}.toml"
        flags = ["-tune", f"exp=127,naf=6,time=0.04{batch}", "32"]
        settings = "ntt_max_batch = 1\nntt_profile = 1"
        run(f"recheck_{mode}_seed", flags, settings=settings)
        for scale, status in ((1e-5, "updated"), (1e5, "kept")):
            text = measurements().read_text(encoding="utf-8")
            fields, *values = ntt_matrix_lengths(tomllib.loads(text)["ntt"]["matrix"])
            fine, = values
            assert coverage(dict(zip(fields, fine))) == {(1, 2): 4, (2, 2): 4}
            fine[fields.index("iter_per_s")] *= scale
            for key in ("total_device_ms", "median_ms", "stddev_seconds"):
                fine[fields.index(key)] /= scale
            write_matrix(text, fields, values)
            previous = measurements().read_bytes()
            shorter = [flag.replace("time=0.04", "time=0.01") for flag in flags]
            if mode == "explicit" and status == "kept":
                shorter.insert(0, "--no-log-timestamp")
            log = run(f"recheck_{mode}_{status}", shorter, settings=settings)
            assert "measured=1 " in log and log.count("stage1_ntt_recheck:") == 1
            assert f"status={status}" in log and (previous != measurements().read_bytes()) == (status == "updated")
            comparison = re.search(r"stage1_ntt_recheck: p=\d+ naf=6 length=\d+ batch=1 graph=\d+\n"
                                   r"(?:\[[^\n]+?\] )?(\S+) vs (\S+) \(old\)  ([+-][\d.]+)%, status="
                                   + status + r"$", log, re.M)
            assert comparison, log
            measured, historical, percent = map(float, comparison.groups())
            assert abs(historical / fine[fields.index("iter_per_s")] - 1) < 1e-8
            assert abs(percent - 100 * (measured / historical - 1)) <= 0.0051 + abs(percent) * 1e-8
            assert (comparison[3][0] == "+") == (status == "updated")
            comparison95 = re.search(
                r"stage1_ntt_95_compare: p=\d+ naf=6 length=\d+ batch=1 graph=\d+\n"
                r"(?:\[[^\n]+?\] )?1c, (\S+) vs 1c, (\S+) \(old\)  ([+-]?[\d.]+)%, status=" + status +
                r"\n(?:\[[^\n]+?\] )?Single ", log)
            assert comparison95, log
            published, old95, delta95 = map(float, comparison95.groups())
            assert old95 == historical and published == measured
            assert abs(delta95 - 100 * (published/old95-1)) <= 0.0051 + abs(delta95)*1e-8
            updated = rows()
            assert len(updated) == 1
            if status == "updated":
                sample, = (r for r in updated if r["sample_phase"] == 2)
                assert sample["sample_target_ms"] == 4
                assert sample["iter_per_s"] > fine[fields.index("iter_per_s")]
                assert re.search(rf'Best +\d+ +\d+ +\S+ +1c +{sample["iter_per_s"]:.0f} iter/s', log)

    # Import duplicate old decisions in either order. The winning provenance
    # stays with the original rate even if the slower record is newer.
    source = tomllib.loads(measurements().read_text(encoding="utf-8"))
    modern, best = ntt_matrix_lengths(source["ntt"]["matrix"])
    baseline = dict(zip(modern, best))
    for key in ("min_exp", "max_exp", "explicit_batch", "tested_groups", "budget_limit_bytes", "naf_memory_mb"):
        baseline.pop(key, None)
    baseline["owned_bytes"] = baseline.pop("ntt_memory_bytes")
    baseline.pop("naf_memory_bytes", None)
    baseline["log2_length"] = baseline["length"].bit_length()-1
    baseline.update(program_version="0.71.6", b1=32)
    baseline.update(budget_limit_bytes=6 * 1048576, naf_memory_mb=3)
    slow = dict(baseline, budget_limit_bytes=8 * 1048576, naf_memory_mb=5, b1=64, program_version="0.71.9", updated_at="2026-11-20T23:59:59.000000000Z")
    slow["carry_bits"] = 1 if slow["carry_bits"] != 1 else 2
    slow["iter_per_s"] /= 2
    for key in ("median_ms", "total_device_ms", "stddev_seconds"):
        slow[key] *= 2
    for name, duplicates in (("first", [baseline, slow]), ("last", [slow, baseline])):
        database = out / f"legacy_{name}.toml"
        header = text.split("matrix = [",1)[0].replace("format = 29","format = 16")
        write_matrix(header,list(baseline),[list(r.values()) for r in duplicates])
        run("migrate_"+name, ["-tune","length=8,naf=6,batch=1,time=0.01","32"])
        converted = tomllib.loads(measurements().read_text(encoding="utf-8"))
        cols = converted["ntt"]["matrix"][0]
        assert converted["profile"]["format"] == 29
        assert set(cols[:7]) == {"condition","min_exp","max_exp","length","iter_per_s","batch","ntt_type"}
        assert cols == [field for field in NTT_COLUMN_ORDER if field in cols]
        assert "log2_length" not in cols and all(any(r.get(k)!="" for r in rows()) for k in cols)
        assert cols[cols.index("program_version")+1] == "updated_at" and cols.index("b1") > cols.index("updated_at")
        winner, = (r for r in rows() if r["length"] == baseline["length"])
        assert "budget_limit_bytes" not in cols and "naf_memory_mb" not in cols
        assert winner["ntt_memory_bytes"] == baseline["owned_bytes"]
        assert not winner.get("naf_memory_bytes")
        assert winner["carry_bits"] == baseline["carry_bits"]
        assert cols.index("segments") > cols.index("dataflow")
        assert winner["b1"] == 32 and winner["program_version"] == "0.71.6"
        assert winner["iter_per_s"] == baseline["iter_per_s"] and winner["updated_at"] == baseline["updated_at"]

    # The dictionary footprint is part of the total GPU budget. Use controlled
    # measurements so the winners do not depend on the GPU's clock frequency.
    mib = 1024**2
    timed = dict(zip(modern, best))
    runtime = {k: v for k, v in timed.items() if k not in
               ("min_exp", "sample_target_ms", "sample_phase", "batch_scope", "batch_roles", "batch_search",
                "tested_groups", "explicit_batch", "sample_pool_steps", "naf_columns", "sample_nonzero",
                "median_ms", "timed_steps", "block_steps", "total_device_ms", "reference_bits")}
    runtime.update(benchmark_kind="stage1_runtime", arithmetic_bits=127, target_bits=127,
                   lcm_multiplier=48, valid_curves=1, curves_per_s=1)
    def footprint(record, ntt, naf, rate):
        return dict(record, ntt_memory_bytes=64*ntt*mib, naf_memory_bytes=naf*1_000_000,
                    iter_per_s=rate, budget_bytes=512*mib, peak_bytes=64*ntt*mib)
    middle = footprint(timed, 4, 3, 300)
    for k in ("median_ms", "total_device_ms", "stddev_seconds"):
        middle[k] *= timed["iter_per_s"] / 300
    scoped = footprint(middle, 7, 1, 300)
    scoped.update(batch_scope="frontier", batch_search="full", batch_roles=15)
    unknown = footprint(runtime, 6, 1, 10)
    del unknown["naf_memory_bytes"]
    frontier = [footprint(runtime, 2, 1, 100), middle, footprint(runtime, 7, 1, 500), scoped, unknown,
                footprint(runtime, 5, 4, 300), footprint(runtime, 4, 3, 299),
                footprint(dict(runtime, naf_window=8), 2, 1, 250)]
    for label, records in (("forward", frontier), ("reverse", frontier[::-1])):
        database = out / f"frontier_{label}.toml"
        fields = list(dict.fromkeys(k for r in records for k in r))
        write_matrix(text, fields, [[r.get(k, "") for k in fields] for r in records])
        run("frontier_import_"+label, ["-tune", "length=8,naf=6,batch=1,time=0.01", "32"])
        stored = [r for r in rows() if r["length"] == timed["length"] and r["naf_window"] == 6]
        assert sorted(r["iter_per_s"] for r in stored) == [10, 100, 299, 300, 300, 500]
        assert not next(r for r in stored if r["iter_per_s"] == 10).get("naf_memory_bytes")
        assert all(r["reference_bits"] == 127 and not r.get("bpw")
                   for r in stored if r["benchmark_kind"] == "stage1_runtime")
        assert all(k not in stored[0] for k in ("arithmetic_bits", "target_bits", "lcm_multiplier", "valid_curves"))
        assert list(stored[0]).index("benchmark_kind") > list(stored[0]).index("naf_memory_bytes")
        assert {r["benchmark_kind"] for r in stored if r["iter_per_s"] == 300} == {
            timed["benchmark_kind"], "stage1_runtime"}
    for ntt, naf, expected in ((3, 3, 8), (4, 3, 6), (4, 2, 6), (8, 2, 6)):
        log = run(f"frontier_select_{ntt}_{naf}", ["--param", "e", "-gpucurves", "1", "-sigma", "26", "32", "32"],
                  stdin="2^127-1\n", settings=f"ntt_profile = 1\nntt_memory_mib = {64*ntt}\nnaf_memory_mb = {naf}")
        assert f"p=127 naf={expected} source=tune" in log, log

    def sampled(record, ntt, naf, rate):
        row = footprint(record, ntt, naf, rate)
        for key in ("median_ms", "total_device_ms", "stddev_seconds"):
            row[key] *= record["iter_per_s"] / rate
        return row

    # A known newer allocation supersedes the same decision even with a higher
    # footprint and lower rate. Numeric versions sort independently of row order.
    earlier = sampled(dict(timed, program_version="0.73.9"), 2, 1, 500)
    latest = sampled(dict(timed, program_version="0.73.10"), 4, 3, 300)
    latest_fast = sampled(latest, 5, 4, 400)
    change = [earlier, latest, latest_fast]
    for label, records in (("forward", change), ("reverse", change[::-1])):
        database = out / f"release_footprint_{label}.toml"
        fields = list(dict.fromkeys(k for r in records for k in r))
        write_matrix(text, fields, [[r.get(k, "") for k in fields] for r in records])
        run(f"release_footprint_{label}", ["-tune", "length=32,naf=6,batch=1,time=0.01", "32"],
            settings="ntt_profile = 1")
        stored = [r for r in rows() if r["length"] == timed["length"]]
        # The new release supplies both a throughput winner and a smaller fallback.
        assert len(stored) == 2 and {r["program_version"] for r in stored} == {"0.73.10"}
        assert {r["iter_per_s"] for r in stored} == {300, 400}
        published = tomllib.loads(database.read_text(encoding="utf-8"))["ntt"]["matrix"]
        assert {r[published[0].index("iter_per_s")] for r in published[1:]
                if r[published[0].index("length")] == timed["length"]} == {300, 400}

    # A finished search keeps its best launch plan and merges batch roles.
    # A separately imposed Graph setting keeps its own search result.
    database = out / "graph_compaction.toml"
    auto = dict(timed, batch_scope=f'edwards/6/0/0/0/-1/-1:0/{timed["length"]}/0',
                batch_search="0/1/final-graph/repeat=2:2", batch_roles=0, sample_phase=2)
    auto.pop("tested_groups", None)
    auto.pop("explicit_batch", None)
    winner = sampled(dict(auto, graph_bits=16, batch_roles=15), 4, 3, 300)
    slower = sampled(dict(auto, graph_bits=8), 5, 3, 250)
    lower_memory = sampled(dict(auto, graph_bits=32), 3, 2, 200)
    coarse_anchor = sampled(dict(auto, graph_bits=4, sample_phase=1), 5, 4, 100)
    pinned = sampled(dict(auto, graph_bits=64, explicit_batch=1), 5, 4, 100)
    fixed = sampled(dict(auto, graph_bits=2, batch_scope=auto["batch_scope"].replace("/0/-1/", "/0/2/")), 5, 4, 100)
    records = [slower, winner, lower_memory, coarse_anchor, pinned, fixed]
    fields = list(dict.fromkeys(k for r in records for k in r))
    write_matrix(text, fields, [[r.get(k, "") for k in fields] for r in records])
    run("graph_compaction", ["-tune", "length=32,naf=6,batch=1,time=0.01", "32"], settings="ntt_profile = 1")
    stored = [r for r in rows() if r["length"] == timed["length"]]
    assert {r["graph_bits"] for r in stored} == {2, 4, 16, 32, 64}
    [auto_winner] = [r for r in stored if r["graph_bits"] == 16]
    assert auto_winner["batch_roles"] == 15
    assert next(r for r in stored if r["graph_bits"] == 64)["explicit_batch"] == 1
    cols, *decisions = tomllib.loads(database.read_text(encoding="utf-8"))["ntt"]["matrix"]
    assert {r[cols.index("graph_bits")] for r in decisions if r[cols.index("length")] == timed["length"]} == {2, 16, 32}

    # The 1M release capped these three families, including forced 131072-point
    # weighted transforms. Loading a wide search must preserve their old scope.
    wide_rows = []
    for n, kind in ((65536, "stage1_weighted"), (131072, "stage1_linear"), (131072, "stage1_weighted")):
        row = dict(zip(modern, best))
        layers = [4, 12] if n == 65536 else [1, 4, 12]
        row.update(length=n, ntt_type=kind, max_exp=1048576, reference_bits=1048576,
                   tile=12, max_radix_bits=4, passes_forward=len(layers),
                   forward="+".join(map(str, layers)), inverse="+".join(map(str, reversed(layers))),
                   segments=128, bpw=24 if kind == "stage1_linear" else 1048576 // n,
                   uniform_digits=int(kind == "stage1_weighted"), program_version="0.71.14")
        wide_rows.append(row)
    for version in (16, 17):
        database = out / f"legacy_1m_v{version}.toml"
        columns = [k for k in modern if k != "min_exp" and (version == 17 or k != "max_exp")]
        write_matrix(re.sub(r"(?m)^format = \d+$", f"format = {version}", text, count=1), columns,
                     [[r[k] for k in columns] for r in wide_rows])
        run(f"legacy_1m_load_{version}", ["-tune", "length=8,naf=6,batch=1,time=0.01", "32"])
        preserved = [r for r in rows() if r["length"] >= 65536]
        assert len(preserved) == 3 and all(r["max_exp"] == r["reference_bits"] == 1048576 and
            r["program_version"] == "0.71.14" and r["iter_per_s"] == best[modern.index("iter_per_s")]
            for r in preserved)
    for tag, changes in (("wrong_limit", {"max_exp": 1048577}),
                         ("wrong_family", {"length": 81920}),
                         ("outside_old_range", {"reference_bits": 1048577, "segments": 129})):
        database = out / f"bad_1m_{tag}.toml"
        damaged = dict(wide_rows[0], **changes)
        columns = [k for k in modern if k != "min_exp"]
        write_matrix(text, columns, [[damaged[k] for k in columns]])
        assert "invalid Stage1 NTT max_exp" in run("reject_1m_" + tag,
            ["-tune", "ntt,exp=3000000,time=1"], success=False)

    database = out / "pfa_force.toml"
    flags = ["-tune", "length=2560,naf=6,time=0.01,find=95", "32"]
    settings = "ntt_max_batch = 2"
    def mixed_run(name, args):
        return run(name, args, settings=settings, convolution="weighted")

    def check_scan(log):
        phases = ["phase=coarse", "phase=fine", "stage1_ntt_pfa_scan:", "stage1_ntt_graph_scan:", "stage1_ntt_find:"]
        offsets = [log.index(phase) for phase in phases]
        assert offsets == sorted(offsets)
        before = log[:offsets[2]]
        assert set(re.findall(r" 2560 +\d+ +1:\S+:([0-3]) +\d+c ", before)) == {"2"}
        scan = log[offsets[2]:offsets[3]]
        batch = re.search(r"batch=(\d+)", scan)[1]
        measured = re.findall(r" 2560 +\d+ +1:\S+:([0-3]) +(\d+)c +\d+\.\d{3} +\d+ +"
                              r"\d+\.\d{3} +\d+ +\d+ (\S+)$", scan, re.M)
        assert {layout for layout, _, _ in measured} >= {"0", "1"}
        assert {b for _, b, _ in measured} == {batch}
        assert sum("inverse+deweight" in pipeline.split(",") for _, _, pipeline in measured) == 1, scan
        assert f"batch={batch} " in log[offsets[3]:offsets[4]]
        assert re.search(r"measured=[1-9]\d* reused=0 ", log)

    check_scan(mixed_run("pfa_cold", flags))
    text_before = measurements().read_text(encoding="utf-8")
    fields, *values = ntt_matrix_lengths(tomllib.loads(text_before)["ntt"]["matrix"])
    for row in values:
        scale = 10000 if row[fields.index("batch_roles")] & 4 else 0.00001
        row[fields.index("iter_per_s")] *= scale
        for key in ("median_ms", "stddev_seconds", "total_device_ms"):
            row[fields.index(key)] /= scale
    write_matrix(text_before, fields, values)
    def layout_key(row):
        return tuple(row[k] for k in ("max_exp","batch","tile","max_radix_bits","graph_bits","warp_tail","dataflow"))
    old_rates = {layout_key(r): r["iter_per_s"] for r in rows()}
    old_peak = max(old_rates.values())
    check_scan(mixed_run("pfa_force", [flags[0], flags[1] + ",force", flags[2]]))
    assert any(r["iter_per_s"] == old_peak and r.get("batch_roles",0) & 4 for r in rows())
    assert any(layout_key(r) in old_rates and r["iter_per_s"] > old_rates[layout_key(r)] for r in rows())
    # Explicit find and the default 95% role have different search keys.
    hot = mixed_run("pfa_hot", [flags[0], flags[1]+",force=0", flags[2]])
    assert "stage1_ntt_pfa_scan:" not in hot and "stage1_ntt_find:" in hot
    default_pfa = [flags[0], flags[1].replace(",find=95", ",force=0"), flags[2]]
    mixed_run("pfa_default", default_pfa)
    hot = mixed_run("pfa_default_hot", default_pfa)
    assert "stage1_ntt_pfa_scan:" not in hot and hot.count("stage1_ntt_recheck:") == 3

    database = out / "recheck_roles.toml"
    flags = ["-tune", "exp=127,naf=6,time=0.02", "32"]
    limits = "ntt_max_batch = 2\nntt_profile = 1"
    run("roles_seed", flags, settings=limits)
    text = measurements().read_text(encoding="utf-8")
    fields, *values = ntt_matrix_lengths(tomllib.loads(text)["ntt"]["matrix"])
    for row in values:
        if (2, 2) in coverage(dict(zip(fields, row))):
            b = row[fields.index("batch")]
            rate = 98 + b
            scale = row[fields.index("iter_per_s")] / rate
            for key in ("total_device_ms", "median_ms", "stddev_seconds"):
                row[fields.index(key)] *= scale
            row[fields.index("iter_per_s")] = rate
            row[fields.index("batch_roles")] = (1 | 8) if b == 1 else (2 | 4)
    write_matrix(text, fields, values)
    log = run("roles_raised", flags, settings=limits)
    assert log.count("stage1_ntt_recheck:") == 1 and "status=updated" in log
    assert re.search(r"95% +\d+ +\d+ +\S+ +2c ", log)
    assert re.search(r"2c, [\d.e+]+ vs 1c, 99 \(old\)  \+[\d.]+%, status=updated", log)
    assert {r["batch"]: r["batch_roles"] for r in rows() if (2, 2) in coverage(r)} == {1: 1, 2: 14}

    # Seed an unattainable historical peak to check both fresh anchor measurements.
    for row in values:
        row[fields.index("iter_per_s")] *= 10000
        for key in ("total_device_ms", "median_ms", "stddev_seconds"):
            row[fields.index(key)] /= 10000
    write_matrix(text, fields, values)
    log = run("roles_kept_cached95", [flags[0], flags[1] + ",find=95", flags[2]], settings=limits)
    def anchor_rates(log):
        section = log.split("phase=find_anchors", 1)[1].split("stage1_ntt_find:", 1)[0]
        rates = [(int(batch), float(rate)) for batch, rate in re.findall(r" (\d+)c +(\d+\.\d{3}) +\d+ ", section)]
        assert len(rates) == len({batch for batch, _ in rates}), log
        return dict(rates)

    def anchors(log):
        return list(anchor_rates(log))

    def check_capacity_anchor(log):
        batch, rate = map(int, re.search(r"Max +\d+ +\d+ +\S+ +(\d+)c +(\d+) iter/s", log).groups())
        peak = int(re.search(r"Best +\d+ +\d+ +\S+ +\d+c +(\d+) iter/s", log)[1])
        assert abs(anchor_rates(log)[batch] - rate) <= 0.5 and rate <= peak, log
        return peak

    assert anchors(log) == [1, 2]
    current_peak = check_capacity_anchor(log)
    assert current_peak < 990000 and max(r["iter_per_s"] for r in rows()) == 1000000

    # Give the cache a distinct Best and Max. Both must be measured even when Best
    # is the single-curve anchor and the capacity plan is outside its search interval.
    saved_database = database
    database = out / "find95_separate_capacity.toml"
    separate = [row.copy() for row in values]
    for row in separate:
        if (2, 2) in coverage(dict(zip(fields, row))):
            single = row[fields.index("batch")] == 1
            row[fields.index("batch_roles")] = (1 | 4 | 8) if single else 2
            if single:
                row[fields.index("iter_per_s")] *= 2
                for key in ("total_device_ms", "median_ms", "stddev_seconds"):
                    row[fields.index(key)] /= 2
    write_matrix(text, fields, separate)
    log = run("find95_separate_capacity", [flags[0], flags[1] + ",find=95", flags[2]], settings=limits)
    assert anchors(log) == [1, 2]
    check_capacity_anchor(log)
    database = saved_database

    # A request larger than max_batch exercises the production scheduler.
    for percent, expected in ((1,1),(99,1),(100,2)):
        log = run(f"batch_target_{percent}", ["--param","e","-gpucurves","3","-sigma","26","32","32"],
                  stdin="2^127-1\n", runtime=True, settings=limits + f"\nedwards_naf_window_bits = 6\nntt_batch_target_percent = {percent}")
        assert re.search(rf"stage1_ntt_batch_selection: source=tune .*remaining=3 batch={expected} ", log), log
    for percent in (0,101):
        log = run(f"invalid_target_{percent}", ["-tune","length=16"],
                  settings=f"ntt_batch_target_percent = {percent}", success=False)
        assert "ntt_batch_target_percent" in log

    for cap in (0, 513):
        log = run(f"invalid_cap_{cap}", ["-tune", "exp=127,batch=1"], settings=f"ntt_max_batch = {cap}", success=False)
        assert "ntt_max_batch" in log
    log = run("above_cap", ["-tune", "exp=127,batch=129"], settings="ntt_max_batch = 128", success=False)
    assert "exceeds [stage1] ntt_max_batch" in log

    database = out / "wide.toml"
    wide = ["-tune", "exp=127,naf=6,batch=128-129,time=0.02", "--tune-exhaustive", "32"]
    run("capped_range", wide, settings="ntt_max_batch = 128\nntt_profile = 1")
    assert {r["batch"] for r in rows()} == {128}
    # With only batch 128 in the table the scheduler runs four reference batches.
    flags = ["--param", "e", "-gpucurves", "512", "-sigma", "20260922", "-save", "out.save", "32", "32"]
    for name, settings, expected in (("wide_full", "", [512]), ("wide_split", "ntt_max_batch = 128", [128]*4)):
        log = run(name, flags, stdin="2^127-1\n", settings="edwards_naf_window_bits = 6\n" + settings)
        assert [int(row["ntt_batch"]) for row in ntt_executions(log)] == expected
    points = saved_points(out / "wide_full/out.save", 127, 32, edwards=True)
    assert list(points) == list(range(20260922, 20260922 + 512))
    modulus = (1 << 127) - 1
    for sigma, point in points.items():
        _, x, z = edwards_stage1(modulus, sigma, 32)
        assert point == x * pow(z, -1, modulus) % modulus, sigma
    assert points == saved_points(out / "wide_split/out.save", 127, 32, edwards=True)
    log = run("wide_memory", flags, stdin="2^127-1\n", settings="edwards_naf_window_bits = 6\nnaf_memory_mb = 1")
    batches = [int(row["ntt_batch"]) for row in ntt_executions(log)]
    assert sum(batches) == 512 and max(batches) < 128, batches
    assert points == saved_points(out / "wide_memory/out.save", 127, 32, edwards=True)

    # This weighted radix-5 length needs the native Edwards coefficient bound.
    database = out / "native_only.toml"
    native = "ntt_length = 2560\nntt_profile = 1"
    run("native_only_tune", ["-tune", "exp=65521,naf=6,batch=2,time=0.02", "20"],
        convolution="weighted", settings=native)
    log = run("native_only_direct", ["--param", "e", "-gpucurves", "2", "-sigma", "26",
              "-save", "out.save", "20", "20"], stdin="2^65521-1\n", convolution="weighted", settings=native)
    record, = ntt_executions(log)
    assert (record["naf"], record["ntt_length"], record["ntt_batch"]) == ("6", "2560", "2")

    database = out / "compact.toml"
    settings = "ntt_profile = 1\nnaf_memory_mb = 3"
    automatic = ["-tune", "ntt,length=512,naf=6,batch=,time=0.05", "--tune-exhaustive", "16"]
    cold = run("compact", automatic, settings=settings)
    assert "stage1_ntt_graph_scan:" not in cold
    compact = rows()
    def aligned_report(log):
        assert "dataflow=" not in log
        pattern = r"(Single|Max|Best|95%) +(\d+) +(\d+) +(\S+) +(\d+)c +(\d+) iter/s graph_steps=\d+ pipeline=\S+"
        matches = list(re.finditer(pattern, log))
        assert [m[1] for m in matches] == ["Single", "Max", "Best", "95%"]
        columns = {(m.end(2)-m.start(), m.end(3)-m.start(), m.start(4)-m.start(),
                    m.end(5)-m.start(), m.end(6)-m.start()) for m in matches}
        assert len(columns) == 1, matches
        return {m[1]: int(m[5]) for m in matches}

    reports = aligned_report(cold)
    assert set(reports) == {"Single", "Max", "Best", "95%"}
    assert reports["Single"] == 1 and reports["Max"] == int(re.search(r"capacity=(\d+)", cold)[1]) > 4
    assert {r["batch"] for r in compact} == set(reports.values())
    for role, bit in (("Single", 1), ("Max", 2), ("Best", 4), ("95%", 8)):
        assert [r["batch"] for r in compact if r["batch_roles"] & bit] == [reports[role]]
    snapshot = database.read_bytes()
    hot = run("compact_hot", automatic, settings=settings)
    aligned_report(hot)
    assert "measured=1 " in hot and hot.count("stage1_ntt_recheck:") == 1
    assert ("status=updated" in hot) == (database.read_bytes() != snapshot)
    compatible = [arg.replace("length=512", "exp=5000-5100") for arg in automatic[:-1]] + ["500"]
    reused = run("compact_other_p_b1", compatible, settings=settings)
    assert "measured=1 " in reused and reused.count("stage1_ntt_naf_sample:") == 1

    explicit = ["-tune", "ntt,length=512,naf=6,batch=1-128,time=0.05", "--tune-exhaustive", "16"]
    run("compact_explicit", explicit, settings=settings)
    manual = [r for r in rows() if r.get("explicit_batch")]
    assert {r["batch"] for r in manual if (2, 2) in coverage(r)} == set(range(1,reports["Max"]+1))
    run("compact_grow", automatic, settings=settings.replace("mb = 3", "mb = 5"))
    assert all("budget_limit_bytes" not in r and "naf_memory_mb" not in r for r in rows())
    assert all(0 < r["naf_memory_bytes"] <= r["ntt_memory_bytes"] for r in rows())
    by_batch = {r["batch"]: r["iter_per_s"] for r in rows() if r.get("explicit_batch")}
    assert all(by_batch[r["batch"]] >= r["iter_per_s"] for r in manual)

    database = out / "interrupted.toml"
    timed = ["-tune", "ntt,length=512,naf=6,time=1", "--tune-exhaustive"]
    stopped = run("compact_stop", [*timed, "--tune-seconds", "2", "16"], settings=settings)
    assert "status=time_limit" in stopped and not database.exists()
    checkpoints = list((out / "cache/tune").glob("interrupted.toml.*.partial"))
    assert len(checkpoints) == 1
    partial = tomllib.loads(checkpoints[0].read_text(encoding="utf-8"))
    assert partial["condition"]["0"]["uuid_hex"] and "budget_bytes" in partial["ntt"]["matrix"][0]
    resumed = run("compact_resume", [*timed, "16"], settings=settings)
    counts = re.search(r"measured=(\d+) reused=(\d+)", resumed)
    assert counts and all(int(n) > 0 for n in counts.groups())
    assert len({r["batch"] for r in rows()}) <= 4 and not checkpoints[0].exists()

    database = out / "find95_first_run.toml"
    log = run("find95_first_run", ["-tune", "length=16,naf=6,time=0.01,find=95", "16"],
              settings="ntt_max_batch = 8")
    assert log.index("stage1_ntt_graph_scan:") < log.index("stage1_ntt_find:") < log.index("Single ")
    check_find_probe_budget(log, 1)
    check_capacity_anchor(log)
    best, = (r for r in rows() if r["batch_roles"] & 4)
    economical, = (r for r in rows() if r["batch_roles"] & 8)
    assert economical["iter_per_s"] >= 0.95 * best["iter_per_s"]

    # A complete default search can seed the optional post-Graph search.
    for label, batch_arg in (("compact", ""), ("explicit", ",batch=2-8")):
        database = out / f"find95_{label}.toml"
        settings = "ntt_max_batch = 8"
        spec = "ntt,length=16,naf=6,time=0.01" + batch_arg
        def search(tag, extra):
            return run(f"find95_{label}_{tag}", ["-tune", spec + extra, "16"], settings=settings)
        def best_batch(log):
            return int(re.search(r"Best +\d+ +\d+ +\S+ +(\d+)c ", log)[1])
        cold = search("cold", "")
        assert "stage1_ntt_find:" not in cold
        for tag, percent in (("enabled", 1), ("repeat", 99)):
            extra = f",find={percent}"
            log = search(tag, extra)
            start = re.search(r"stage1_ntt_find: .*best_batch=(\d+) graph=(\d+)", log)
            batches = anchors(log)
            assert start and batches[0] == 1 and {int(start[1]), 8} <= set(batches)
            assert len(batches) <= 3
            check_capacity_anchor(log)
            check_find_probe_budget(log, 2 if batch_arg else 1)
            assert log.find("stage1_ntt_graph_scan:") < start.start()
            b = best_batch(log)
            report = re.search(rf"{percent}% +\d+ +\d+ +\S+ +(\d+)c ", log)
            assert (2 if batch_arg else 1) <= int(report[1]) <= b <= 8
            saved = rows()
            if not batch_arg:
                assert int(report[1]) in {r["batch"] for r in saved}
            if percent == 1:
                assert int(report[1]) == (2 if batch_arg else 1)
            cold = log

    database = out / "find_single.toml"
    log = run("find_single", ["-tune", "length=16,naf=6,batch=1,time=0.01,find=99", "16"])
    assert anchors(log) == [1] and re.search(r"99% +\d+ +\d+ +\S+ +1c ", log)

    database = out / "range.toml"
    crossing = ["-tune", "ntt,exp=3554-3560,naf=6,batch=1,time=0.01", "16"]
    for name in ("crossing_cold", "crossing_hot"):
        log = run(name, crossing, settings="ntt_profile = 1")
        assert re.findall(r"stage1_ntt_plan: p=(\d+) length=(\d+)", log) == [
            ("3556", "256"), ("7140", "512")], log
        summaries = re.findall(r"stage1_ntt_tune: p=\d+ measured=(\d+) reused=(\d+)", log)
        assert len(summaries) == 2
        assert log.count("stage1_ntt_naf_sample:") == 1
        assert len(re.findall(TABLE_HEADER, log)) == (4 if name == "crossing_cold" else 2)
        assert re.findall(r"stage1_ntt_length_done: p=\d+ naf=6 length=(\d+) phase=fine", log) == ["256", "512"]
        assert "\x1b[" not in log
        if name == "crossing_cold":
            assert all(int(measured) and int(reused) == 0 for measured, reused in summaries)
        else:
            assert all(int(measured) == 1 and int(reused) for measured, reused in summaries)

    def planned(log):
        return [(int(p), int(length), int(w)) for p, length, w in re.findall(
            r"stage1_ntt_plan: p=(\d+) length=(\d+) bpw=\d+ naf=(\d+)", log)]

    # The expanded range is ordered by continuous capacity, with independent families.
    isolated = run("isolated", ["-tune", "exp=66049-66051,naf=6,batch=1,time=0.01", "16"],
                   convolution="auto", settings="ntt_profile = 1")
    assert planned(isolated) == [(53222, 4096, 6), (53247, 2048, 6), (66047, 2560, 6),
                                 (66049, 3072, 6), (66051, 4096, 6)]

    # Exact scaled thresholds are strict. 0.8*66560 = 53248 and 1.2*5950 = 7140.
    for tag, exp, mode, expected in (
        ("strict_lower", 66560, "auto", [(66047, 2560, 6), (66560, 3072, 6), (66560, 4096, 6)]),
        ("strict_upper", 5950, "linear", [(7140, 512, 6), (13797, 1024, 6)]),
    ):
        log = run(tag, ["-tune", f"exp={exp},naf=6,batch=1,time=0.01", "16"],
                  convolution=mode, settings="ntt_profile = 1")
        assert planned(log) == expected

    # Exercise the entire reported range. An infeasible batch exposes the full
    # production admission plan without benchmarking a hundred matrices.
    broad = run("broad", ["-tune", "ntt,exp=2000-1000000,batch=128"],
                convolution="auto", settings="ntt_memory_mib = 1", success=False)
    # Linear families keep one sample. Weighted lengths spanning all
    # three tiers add two more, plus the separate 4096 carry reference.
    full = [2**i for i in range(7, 16)] + [768, 1536, 2560, 3072, 5120, 6144, 10240, 12288, 20480, 24576, 40960]
    expected = sorted([2**i for i in range(7, 17)] + full * 3 + [64, 4096, 49152, 65536])
    for window in (6, 8, 10, 12):
        assert sorted(n for p, n, w in planned(broad) if w == window) == expected
    assert "stage1_ntt_reuse" not in broad and "fits the requested grid" in broad

    upper = run("upper_bound", ["-tune", "ntt,exp=5242880,naf=4,batch=128"],
                convolution="auto", settings="ntt_memory_mib = 1", success=False)
    assert "length=196608 max_exp=4456449 p=4456447" in upper
    assert sorted(planned(upper)) == [(4456447, 196608, 4), (5242880, 262144, 4),
                                     (5242880, 393216, 4), (5242880, 524288, 4)]

    database = out / "tune.toml"
    spec = "ntt,exp=61-62,naf=6-7,batch=1-2"
    grid_log = run("grid", ["-tune", spec, "16"])
    assert grid_log.count("stage1_ntt_naf_sample:") == 2
    data = [r for r in rows() if r.get("batch_roles")]
    cols, *published = tomllib.loads(database.read_text(encoding="utf-8"))["ntt"]["matrix"]
    assert len(published) == 4 and "batch_scope" not in cols
    assert {r["naf_window"] for r in data} == {6, 7}
    assert {r["batch"] for r in data} == {1, 2}
    assert len(data) == 4 and all((2, 2) in coverage(r) for r in data)
    scans = {int(w): int(b) for w, b in re.findall(r"stage1_ntt_graph_scan: p=\d+ naf=(\d+) batch=(\d+)", grid_log)}
    assert set(scans) == {6, 7}
    for w, batch in scans.items():
        for b in (1, 2):
            fine = {r["graph_bits"] for r in data if r["naf_window"] == w and r["batch"] == b and (2, 2) in coverage(r)}
            assert len(fine) == 1
            assert fine <= ({0, 4, 8, 16, 32, 64} if b == batch else {16})
    assert {r["graph_bits"] for r in data if (1, 2) in coverage(r)} == {16}
    for row in data:
        assert row["sample_target_ms"] == 100 and row["reference_bits"] == row["max_exp"] == 93
        assert row["benchmark_kind"] == "stage1_naf_stratified"
        assert 0 < row["block_steps"] <= row["sample_pool_steps"] == row["naf_columns"] <= 64
        rate = 1000 * row["batch"] * row["repeats"] * row["timed_steps"] / row["total_device_ms"]
        assert abs(row["iter_per_s"] / rate - 1) < 1e-8
    snapshot = database.read_bytes()
    hot = run("hot", ["--tune", spec, "16"])
    assert hot.count("measured=1 ") == 2 and hot.count("stage1_ntt_recheck:") == 2
    assert ("status=updated" in hot) == (database.read_bytes() != snapshot)
    run("stronger", ["-tune", "exp=61,naf=6,batch=1,time=2", "16"])
    stronger = [r for r in rows() if 200 in coverage(r).values()]
    assert any(coverage(r).get((2, 2)) == 200 for r in stronger)
    assert all(r["batch"] == 1 and r["naf_window"] == 6 for r in stronger)

    production = ["--param", "e", "-sigma", "26", "-gpucurves", "1", "-save", "result.save"]
    snapshot = database.read_bytes()
    cached = run("production", production + ["16"], stdin="2^93-1\n")
    best = max((r for r in rows() if r["batch"] == 1 and (2, 2) in coverage(r)), key=lambda r: r["iter_per_s"])
    assert f'naf={best["naf_window"]} source=tune' in cached
    assert database.read_bytes() == snapshot and "stage1_ntt_runtime_tune:" not in cached
    cached = run("production_cross_b1", production + ["20"], stdin="2^93-1\n", runtime=True)
    assert f'naf={best["naf_window"]} source=tune' in cached and "stage1_ntt_runtime_tune:" not in cached
    assert database.read_bytes() == snapshot

    # B1 is measurement provenance, including for archived middle-slice samples.
    header = measurements().read_text(encoding="utf-8").split("matrix = [", 1)[0]
    old = rows()
    for row in old:
        row.pop("tested_groups", None)
        row.pop("min_exp", None)
        row["repeats"] = 3 if row.pop("sample_phase") == 1 else 5
        for column in ("naf_columns", "sample_nonzero", "total_device_ms", "sample_pool_steps"):
            del row[column]
        row["benchmark_kind"] = "stage1_graph_replay"
        row["program_version"] = "0.71.1"
        row["iter_per_s"] = 1000 * row["batch"] * row["timed_steps"] / row["median_ms"]
    database = out / "legacy.toml"
    write_matrix(header, list(old[0]), [list(row.values()) for row in old])
    assert "source=tune" in run("legacy_same", production + ["16"], stdin="2^93-1\n")
    assert "source=tune" in run("legacy_other", production + ["20"], stdin="2^93-1\n")

    database = out / "runtime.toml"
    cold = run("read_only", production + ["20"], stdin="2^93-1\n")
    assert "naf=0 source=default" in cold and not database.exists()
    learned = run("runtime", production + ["20"], stdin="2^93-1\n", runtime=True,
                  settings="ntt_profile = 1")
    assert "stage1_ntt_runtime_tune:" in learned
    assert {r["naf_window"] for r in rows() if r["b1"] == 20} == {6, 8, 10, 12}
    assert saved_points(out/"read_only/result.save", 93, 20, True) == saved_points(
        out/"runtime/result.save", 93, 20, True)
    snapshot = database.read_bytes()
    replay = run("runtime_hit", production + ["20"], stdin="2^93-1\n", runtime=True,
                 settings="ntt_profile = 1")
    assert "stage1_ntt_runtime_tune:" not in replay and database.read_bytes() == snapshot
    log = run("length", ["-tune", ",length=8-9,naf=6,batch=2", "16"], settings="ntt_profile = 1")
    assert set(re.findall(r"stage1_ntt_plan: p=\d+ length=(\d+)", log)) == {"8"}
    run("mont", ["--param", "m0", "-tune", "ntt,exp=127,naf=,batch=1,time=0.25,repeat=3:1", "16"])
    mont = [r for r in rows() if r["curve"] == "mont0"]
    assert all((2, 1) in coverage(r) for r in mont)
    assert all(r["sample_target_ms"] == 25 for r in mont)
    assert {r["graph_bits"] for r in mont} <= {0, 4, 8, 16, 32, 64}
    assert len(mont) == len({(r["length"], r["bpw"], r["batch"]) for r in mont})

    # At this cost even a single full block misses a 1 ms budget. A 64-step
    # Graph window must still run NAF zero runs and short binary tail Graphs.
    previous_db = database
    database = out / "short_blocks.toml"
    for curve, spec, pool in (("e", ",naf=6", 186), ("m0", "", 64)):
        log = run(f"short_blocks_{curve}", ["--param", curve, "-tune",
            "ntt,length=4096,batch=32,time=0.01" + spec, "128"],
            settings="ntt_profile = 1\nntt_window_bits = 64")
        samples = re.findall(r" +64 +(\d+\.\d{3}) +(\d+) +(\d+) \S+$", log, re.M)
        assert len(samples) == 2
        for actual, steps, block in samples:
            assert float(actual) > 0 and 0 < int(block) < 64 and int(steps) % int(block) == 0
        tested = [r for r in rows() if r["curve"] == ("edwards" if curve == "e" else "mont0")]
        assert {phase for r in tested for phase, _ in coverage(r)} == {1, 2}
        for r in tested:
            assert r["graph_bits"] == 64 and r["sample_pool_steps"] == pool
            assert 0 < r["block_steps"] < 64 and r["timed_steps"] % r["block_steps"] == 0
            if curve == "e":
                assert abs(r["sample_nonzero"] - r["block_steps"]*26/186) <= 1 and r["sample_nonzero"] > 0
    database = previous_db
    database = out / "default_windows.toml"
    run("default_windows", ["-tune", "exp=61,batch=1,time=0.01", "32"],
        settings="edwards_naf_window_bits = 3\nntt_profile = 1")
    assert {r["naf_window"] for r in rows() if r["b1"] == 32} == {6, 8, 10, 12}
    assert len({r["naf_window"] for r in rows() if (2, 2) in coverage(r)}) == 1
    database = out / "tiered.toml"
    limits = "ntt_max_batch = 12\nnaf_memory_mb = 20"
    tiers = ["-tune", "ntt,length=256,time=0.02,repeat=1:2", "32"]
    log = run("tiered", tiers, settings=limits)
    counters = re.findall(r"stage1_ntt_naf_screen: p=3556 naf=(\d+) capacity=(\d+) iter_per_s=\S+ refine=(\d+)", log)
    caps = {int(w): int(cap) for w, cap, _ in counters}
    winners = {int(w) for w, _, advance in counters if advance == "1"}
    assert set(caps) == {6, 8, 10, 12} and caps[6] == caps[8] > caps[10] > caps[12] > 0, caps
    assert sorted(caps[w] for w in winners) == sorted(set(caps.values())), counters
    samples = rows()
    scans = re.findall(r"stage1_ntt_graph_scan: p=3556 naf=(\d+) batch=(\d+)(.*?)(?=stage1_ntt_length_done:)",
                       log, re.S)
    assert len(scans) == len(winners) and {int(w) for w, _, _ in scans} == winners
    for _, batch, section in scans:
        measured_graphs = re.findall(r" (\d+)c +\d+\.\d{3} +(\d+) +\S+ ", section)
        graphs = {graph for b, graph in measured_graphs if b == batch}
        assert {"0", "8", "32"} <= graphs <= {"0", "4", "8", "32", "64"}
        assert len(graphs & {"4", "64"}) <= 1
    for w, cap in caps.items():
        candidate = [r for r in samples if r["naf_window"] == w]
        measured = {r["batch"] for r in candidate}
        assert 1 in measured and max(measured) == cap and len(measured) <= 4
        phases = {pair for r in candidate for pair in coverage(r)}
        assert phases == ({(1, 1), (2, 2)} if w in winners else {(1, 1)})
        scanned = {r["batch"] for r in candidate if r["graph_bits"] != 16}
        assert scanned <= {int(b) for window, b, _ in scans if int(window) == w}
    endpoints = {int(w): float(rate) for w, rate in re.findall(
        r"stage1_ntt_naf_screen: p=3556 naf=(\d+) capacity=\d+ iter_per_s=(\S+)", log)}
    assert max((6, 8), key=endpoints.get) in winners
    snapshot = database.read_bytes()
    hot = run("tiered_hot", tiers, settings=limits)
    assert hot.count("measured=0 ") == 1 and hot.count("measured=1 ") == len(winners)
    assert hot.count("stage1_ntt_recheck:") == len(winners)
    assert ("status=updated" in hot) == (database.read_bytes() != snapshot)
    loser, = set(caps) - winners
    run("tiered_promote", [tiers[0], tiers[1] + f",naf={loser}", tiers[2]], settings=limits)
    assert any(r["naf_window"] == loser and (2, 2) in coverage(r) for r in rows())
    new_repeat = run("tiered_repeat", [tiers[0], tiers[1].replace("1:2", "1:3") + f",naf={loser}", tiers[2]],
                     settings=limits)
    assert "stage1_ntt_reuse:" in new_repeat
    updated = [r for r in rows() if r["naf_window"] == loser]
    assert {(1, 1), (2, 3)} <= {pair for r in updated for pair in coverage(r)}
    wide = run("wide", ["-tune", "exp=900001,naf=6,batch=1,time=0.25", "16"],
               convolution="auto", settings="ntt_memory_mib = 128")
    layouts = set(re.findall(r" 40960 +\d+ +1:\S+:([0-3]) +\d+c ", wide))
    assert {"0", "1", "2"} <= layouts <= {"0", "1", "2", "3"}
    assert "Best " in wide
    candidates = [r for r in read_ntt_rows(database) if r["reference_bits"] >= 720001]
    assert {r["length"] for r in candidates} == {32768, 40960, 49152, 65536}
    mixed = sorted((r for r in candidates if r["length"] == 40960), key=lambda r: r["ntt_memory_bytes"])
    assert mixed and len({r["ntt_memory_bytes"] for r in mixed}) == len(mixed)
    assert all(a["iter_per_s"] < b["iter_per_s"] for a, b in zip(mixed, mixed[1:]))
    database = out / "forward_outer.toml"
    log = run("forward_outer", ["-tune", "ntt,length=5120,naf=6,batch=3,time=0.25", "128"],
              convolution="weighted", settings="ntt_tile = 9\nntt_outer_radix_limit = 3\nntt_window_bits = 16")
    assert re.search(r" 5120 +\d+ +1:\S+:3 +3c ", log)
    assert sorted({r["max_exp"] for r in read_ntt_rows(database) if r["length"] == 5120}) == [124416, 126976, 129536]
    bare = run("bare", ["-tune", "--tune-seconds", "1"], settings="ntt_profile = 1")
    assert "stage1_ntt_plan: p=93" in bare and "status=time_limit" in bare

    database = out / "tail_shape.toml"
    seed = "ntt_max_batch = 3\nntt_profile = 1"
    run("tail_seed_mixed", ["-tune", "length=2560,naf=6,batch=3,time=0.01", "32"],
        settings=seed, convolution="weighted")
    run("tail_seed_binary", ["-tune", "length=4096,naf=6,batch=2,time=0.01", "32"],
        settings=seed, convolution="weighted")
    tail_text = database.read_text(encoding="utf-8")
    columns, *samples = ntt_matrix_lengths(tomllib.loads(tail_text)["ntt"]["matrix"])
    for row in samples:
        scale = 100 if row[columns.index("batch")] == 3 else 1
        row[columns.index("iter_per_s")] *= scale
    database.write_text(tail_text.split("matrix = [",1)[0] + "matrix = [\n" +
                        "".join(f"    {json.dumps(r)},\n" for r in (columns, *samples)) + "]\n", encoding="utf-8")
    tail = run("tail_shape", ["--param", "e", "-sigma", "26", "-gpucurves", "5", "-save", "out.save", "32", "32"],
               stdin="2^57097-1\n", settings=seed + "\nntt_pad_batch = 0\nedwards_naf_window_bits = 6", convolution="auto")
    assert [(row["ntt_length"], row["ntt_batch"]) for row in ntt_executions(tail)] == [("2560", "3"), ("2560", "2")]
    assert re.findall(r"stage1_ntt_plan_timing: .* reused=(\d)", tail) == ["0", "1"]
    assert "stage1_ntt_prefetch: reused curves=2" in tail
    assert list(saved_points(out / "tail_shape/out.save", 57097, 32, edwards=True)) == list(range(26, 31))

    resume = out / "resume_probe"
    resume.mkdir()
    config = (out / "tail_shape/ecm.toml").read_text(encoding="utf-8").replace(
        '[stage1]\n', '[stage1]\nparam = "e"\ncheckpoint_interval_seconds = 0.1\n')
    config = config.replace('[shared]\n', '[shared]\nworktodo_file = "worktodo.txt"\n')
    todo = "ECM=1,2,57097,-1,8192,8192,5,26\n"
    checkpoint = ".e_s1_m57097_8192.ckpt"
    (resume / "ecm.toml").write_text(config.replace('[stage1]\n', f'[stage1]\nstage1_save_dir = "{resume.as_posix()}"\n'),
                                    encoding="utf-8")
    (resume / "worktodo.txt").write_text(todo, encoding="utf-8")
    stop_log = resume / "stop.log"
    with pausable_process([str(exe), "--config", str(resume / "ecm.toml")], resume, os.environ.copy(), stop_log) as (proc, stop):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and proc.poll() is None:
            log = read_log(stop_log)
            if "stage1_ntt_batch: offset=3 total=5 curves=2" in log and checkpoint_cursor(resume / checkpoint):
                stop()
                assert proc.wait(timeout=30) != 0, log
                break
            time.sleep(0.01)
        else:
            raise AssertionError(f"could not pause inside the short tail: {log[-2000:]}")
    cursor = checkpoint_cursor(resume / checkpoint)
    assert cursor > 0
    snapshot = (resume / checkpoint).read_bytes()
    for name in ("probe", "cached"):
        work = resume / name
        work.mkdir()
        (work / checkpoint).write_bytes(snapshot)
        (work / "worktodo.txt").write_text(todo, encoding="utf-8")
        active_config = config.replace('[stage1]\n', f'[stage1]\nstage1_save_dir = "{work.as_posix()}"\n')
        (work / "ecm.toml").write_text(active_config.replace("tune_runtime_enabled = false", "tune_runtime_enabled = true"),
                                      encoding="utf-8")
        result = subprocess.run([str(exe), "--config", str(work / "ecm.toml")], cwd=work,
                                text=True, encoding="utf-8", errors="replace",
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60)
        log = result.stdout
        (work / "run.log").write_text(log, encoding="utf-8")
        assert result.returncode == 0, log
        restored, = ntt_executions(log)
        assert (restored["naf"], restored["ntt_batch"], restored["ntt_resume"]) == ("6", "2", str(cursor))
        if name == "probe":
            assert "stage1_ntt_resume_probe: p=57097 naf=6 batch=2 target_ms=100" in log and "source=resume_probe" in log, log
            measured = [r for r in rows() if r["batch"] == 2 and r["reference_bits"] == 57097 and
                        r.get("sample_target_ms") == 100 and r["naf_window"] == 6]
            assert {r["length"] for r in measured} == {2560, 4096}, measured
            assert len({(r["block_steps"], r["sample_nonzero"], r["repeats"]) for r in measured}) == 1, measured
            winner = str(max(measured, key=lambda r: r["iter_per_s"])["length"])
            assert restored["ntt_length"] == winner
            points = saved_points(work / "e_m57097_8192.save", 57097, 8192, edwards=True)
        else:
            assert "stage1_ntt_resume_probe:" not in log and "source=tune" in log, log
            assert restored["ntt_length"] == winner
            assert saved_points(work / "e_m57097_8192.save", 57097, 8192, edwards=True) == points
    print(f"PASS GPU {args.device}: CLI, bounds, Graph grid, timing, cache, runtime and endpoints")


if __name__ == "__main__":
    main()
