#!/usr/bin/env python3
"""Verify Goldilocks USE scans, portable winners and production dispatch."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/stage2'))

import argparse
import json
import re
import subprocess
import tomllib

from test_stage1_ntt_production import saved_points
from stage2_tune_tables import ntt_matrix_lengths


def settings(text):
    return dict(item.strip().split("=") for item in text.split(",") if item.strip())


def check_use_scan(log, ref, length):
    [(rate, initial, scan, best_rate, winner)] = re.findall(
        rf'stage1_ntt_use_scan: p={ref}\b[^\n]* baseline_iter_per_s=([\d.]+) uses="([^"]*)"\n(.*?)'
        r'stage1_ntt_use_best: [^\n]* iter_per_s=([\d.]+) uses="([^"]*)"', log, re.S)
    carry, scratch = "BLOCK_WEIGHTED_CARRY", "CARRY_SCRATCH_REUSE"
    inverse, shared = "INVERSE_TILE_THREADS", "EDWARDS_2XY_SHARED_INVERSE"
    expected_axes = ["EDWARDS_MIXED_3", carry]
    combined = settings(winner)[carry] == "2"
    if length in (512, 1024) and not combined:
        expected_axes.append(shared)
    if length in (768, 1024, 1536, 2048, 4096) and not combined:
        expected_axes.append(inverse)
    if length != 512 and settings(winner)[carry] == "1":
        expected_axes.append(scratch)

    axes = re.findall(
        r'stage1_ntt_use_axis: key=(\w+) fixed="([^"]*)" baseline_iter_per_s=([\d.]+) use="([^"]*)"\n(.*?)'
        r'stage1_ntt_use_axis_best: option=(\S+) iter_per_s=([\d.]+) uses="([^"]*)"', scan, re.S)
    assert [axis[0] for axis in axes] == expected_axes, scan
    assert "length max_exp" not in scan and "stage1_ntt_use_candidate:" not in scan, scan
    baseline, fixed = settings(initial), {}
    for key, locked, baseline_rate, uses, table, best_option, axis_rate, axis_uses in axes:
        assert settings(locked) == fixed and settings(uses) == baseline and baseline_rate == rate, scan
        assert re.search(r"Option\s+iter/s\s+vs Base\s+GPU ms\s+Status\s+Uses",table), table
        candidates = {option: (float(rate), float(ms), status, settings(recipe), delta)
                      for option, rate, delta, ms, status, recipe in re.findall(
                          rf"(?:^|\n)[^\n]*?\b({key}=\d+)\s+([\d.]+)\s+([+-]?\d+\.\d{{2}})%\s+"
                          r"([\d.]+)\s+(measured|reused) ([^\n]+)", table)}
        choices = (128, 256) if length in (768, 1536) else (256, 512)
        if key != inverse:
            choices = (1,) if key == scratch and length == 4096 else (0, 1)
        if key == carry and length in (512, 1024, 2048):
            choices = (0, 1, 2)
        assert set(candidates) == {f"{key}={value}" for value in choices}, table
        current = candidates[f"{key}={baseline[key]}"]
        assert current[0] == float(rate) and current[2] == "reused" and current[4] == "0.00", table
        for option, (throughput, ms, _, recipe, delta) in candidates.items():
            value = option.split("=")[1]
            expected = dict(baseline, **{key: value})
            if key == carry:
                if value == "2":
                    for field in (scratch, inverse, shared):
                        expected.pop(field, None)
                elif baseline[carry] == "2":
                    if length in (512, 1024):
                        expected[shared] = "0"
                    if length != 512:
                        expected[inverse] = "512"
                        if value == "1":
                            expected[scratch] = "1"
                elif value == "0":
                    expected.pop(scratch, None)
            assert throughput > 0 and ms > 0 and recipe == expected, table
            assert abs(float(delta) - 100 * (throughput / float(baseline_rate) - 1)) <= 0.006, table
        best = candidates[best_option]
        assert best[0] == float(axis_rate) == max(row[0] for row in candidates.values()), table
        assert best[3] == settings(axis_uses), table
        baseline, rate = best[3], axis_rate
        fixed[key] = baseline[key]

    assert rate == best_rate and baseline == settings(winner), scan
    return winner, best[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=1)
    args = parser.parse_args()
    exe, root = args.exe.resolve(strict=True), args.output.resolve()
    root.mkdir(parents=True)
    batch, b1, naf = 8, 128, 6

    def run(work, label, database, length, tile, flags, p=None, max_batch=512, task=None):
        directory = work / label
        directory.mkdir()
        config = directory / "ecm.toml"
        config.write_text(f'''config_version = 4
[shared]
worktodo_file = "{directory.as_posix()}/worktodo.txt"
log_file = ""
tune_file = "{database.as_posix() if database else ''}"
[stage1]
stage1_save_dir = "{directory.as_posix()}"
target = "gpu"
param = "e"
stage1_gpu_backend = "cuda"
stage1_gpu_device = {args.device}
gpu_algorithm = "ntt"
ntt_convolution = "weighted"
ntt_length = {length}
ntt_tile = {tile}
ntt_max_batch = {max_batch}
ntt_window_bits = 16
edwards_naf_window_bits = {naf}
handoff_mode = "off"
checkpoint_interval_seconds = 0
exponent_cache_dir = "off"
[stage2]
tune_runtime_enabled = false
''', encoding="utf-8")
        if task:
            (directory / "worktodo.txt").write_text(task, encoding="utf-8")
        process = subprocess.run([str(exe), "--config", str(config), "--ntt-diagnostics", *flags],
                                 cwd=directory, input=f"2^{p}-1\n" if p else None,
                                 text=True, encoding="utf-8", errors="replace", stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, timeout=90)
        (directory / "run.log").write_text(process.stdout, encoding="utf-8")
        assert process.returncode == 0, (directory, process.stdout[-2200:])
        return process.stdout

    def direct(work, label, database, length, tile, p, curves=batch):
        save = work / label / "out.save"
        log = run(work, label, database, length, tile,
                  ["-gpucurves",str(curves),"-sigma","20260922","-save",str(save),str(b1),str(b1)], p)
        [plan] = re.findall(r"stage1_ntt_plan: device=.*", log)
        [uses] = re.findall(r'\buses="([^"]*)"', plan)
        return saved_points(save,p,b1,True), settings(uses), plan

    def write_profile(path, profile, columns, row):
        header = '[profile]\nformat = ' + str(profile['profile']['format']) + '\nunit = "full_stage2"\n'
        if profile['profile']['format'] == 30:
            header += 'device = ' + json.dumps(profile['profile']['device']) + '\nsm = ' + str(profile['profile']['sm']) + '\n'
        else:
            uid = profile['condition'][str(row['condition'])]['uuid_hex']
            header += f'\n[condition.{row["condition"]}]\nuuid_hex = {json.dumps(uid)}\n'
        path.write_text(header + '\n[ntt]\nmatrix = [\n' + json.dumps(columns) + ',\n' +
                        json.dumps([row[col] for col in columns]) + '\n]\n', encoding="utf-8")

    for length, tile, p, ref, override in (
        (512, 9, 11213, 13311, {"EDWARDS_2XY_SHARED_INVERSE":"1", "BLOCK_WEIGHTED_CARRY":"0"}),
        (768, 8, 19937, 20095, {"BLOCK_WEIGHTED_CARRY":"0", "INVERSE_TILE_THREADS":"256"}),
        (1024, 10, 19937, 26111, {"EDWARDS_2XY_SHARED_INVERSE":"1", "BLOCK_WEIGHTED_CARRY":"1",
                                     "INVERSE_TILE_THREADS":"256", "CARRY_SCRATCH_REUSE":"0"}),
        (1536, 9, 32003, 38653, {"BLOCK_WEIGHTED_CARRY":"1", "INVERSE_TILE_THREADS":"256", "CARRY_SCRATCH_REUSE":"1"}),
        (2048, 11, 44497, 51199, {"BLOCK_WEIGHTED_CARRY":"1", "INVERSE_TILE_THREADS":"256", "CARRY_SCRATCH_REUSE":"0"}),
        (3072, 10, 70001, 75775, {"BLOCK_WEIGHTED_CARRY":"0"}),
        (4096, 12, 70001, 81888, {"BLOCK_WEIGHTED_CARRY":"0", "INVERSE_TILE_THREADS":"256"}),
    ):
        work = root / str(length)
        work.mkdir()
        database = work / "tune.toml"
        tune = ["-tune",f"ntt,length={length},naf={naf},batch={batch},time=0.1,repeat=1:2",str(b1)]
        log = run(work,"cold",database,length,tile,tune)
        winner, winner_ms = check_use_scan(log,ref,length)
        profile = tomllib.loads(database.read_text(encoding="utf-8"))
        columns, *samples = ntt_matrix_lengths(profile["ntt"]["matrix"])
        [row] = [dict(zip(columns,sample)) for sample in samples if sample[columns.index("reference_bits")] == ref]
        assert settings(row["uses"]) == settings(winner) and row["quality"] == "fine", row
        assert "batch_search" not in columns and "total_device_ms" not in columns
        history = work / "cache/tune/tune.history.toml"
        raw, *measurements = ntt_matrix_lengths(tomllib.loads(history.read_text(encoding="utf-8"))["ntt"]["matrix"])
        [result] = [dict(zip(raw, r)) for r in measurements if r[raw.index("reference_bits")] == ref
                    and r[raw.index("batch_roles")] and r[raw.index("batch_roles")] & 4]
        assert result["sample_phase"] == 2 and settings(result["uses"]) == settings(winner)
        assert abs(winner_ms - result["total_device_ms"] / result["repeats"]) <= 0.0005, result

        winner_profile = work / "winner.toml"
        write_profile(winner_profile,profile,columns,row)
        points, actual, _ = direct(work,"winner",winner_profile,length,tile,p)
        assert actual == settings(winner), (actual, winner)
        assert "EDWARDS_MIXED_3" in actual
        caps = {
            512: (13312, 13568, 13824), 768: (19713, 20097, 20481), 1024: (26112, 26624, 27136),
            1536: (38656, 39424, 40192), 2048: (51200, 52224, 53248),
            3072: (75777, 77313, 78849), 4096: (100352, 102400, 104448),
        }[length]
        tiers = [dict(zip(columns, sample)) for sample in samples]
        assert {r["max_exp"] for r in tiers} == set(caps), tiers
        for r in tiers:
            assert r["reference_bits"] <= r["max_exp"]
            assert bool(r["dataflow"] & (1 << 15)) == (r["max_exp"] == caps[0]), r
            assert ("EDWARDS_MIXED_3=" in r["uses"]) == (r["max_exp"] != caps[2]), r
        if length == 1024:
            assert {r["reference_bits"] for r in tiers} == {26111, 26623, 27135}
            # The add-only sample also covers the uniform-digit endpoint.
            for bits, cap in [(19937, 26112), (26597, 26624), (26999, 27136)]:
                [r] = [r for r in tiers if r["max_exp"] == cap]
                _, selected, _ = direct(work, f"tier_{bits}", database, length, tile, bits)
                assert selected == settings(r["uses"]), (bits, selected, r)
            [two] = [r for r in tiers if r["max_exp"] == 26624]
            isolated = work / "isolated.toml"
            write_profile(isolated, profile, columns, {**two, "uses": "EDWARDS_MIXED_3=0"})
            # Strip known small factors so curve setup reaches the GPU.
            for bits, divisor in [(26624, 1463024407874300402892286823573596149615),
                                  (26623, 48900713)]:
                assert ((1 << bits) - 1) % divisor == 0
                task = f'ECM2=1,2,{bits},-1,128,128,8,20260922,"{divisor}"\n'
                trace = run(work, f"boundary_{bits}", isolated, length, tile, [], task=task)
                [plan] = re.findall(r"stage1_ntt_plan: device=.*", trace)
                [recipe] = re.findall(r'\buses="([^"]*)"', plan)
                assert settings(recipe)["EDWARDS_MIXED_3"] == "0", plan
                assert "EDWARDS_2XY_SHARED_INVERSE" not in recipe, plan

        override["EDWARDS_MIXED_3"] = "0"
        explicit = work / "explicit.toml"
        row["uses"] = ", ".join(f"{key}={val}" for key,val in reversed(list(override.items())))
        write_profile(explicit,profile,columns,row)
        controlled, actual, plan = direct(work,"override",explicit,length,tile,p)
        assert actual == override and controlled == points, (actual,override)
        if override.get("INVERSE_TILE_THREADS") == "256":
            assert "inverse_tile_threads=256 " in plan, plan
        if override.get("EDWARDS_2XY_SHARED_INVERSE") == "1":
            assert "2xy+shared-inverse" in plan, plan

        mixed = work / "mixed.toml"
        write_profile(mixed, profile, columns, {**row, "uses": row["uses"].replace(
            "EDWARDS_MIXED_3=0", "EDWARDS_MIXED_3=1")})
        fused, actual, _ = direct(work, "mixed", mixed, length, tile, p)
        assert actual == {**override, "EDWARDS_MIXED_3": "1"} and fused == controlled, actual

        legacy = work / "legacy.toml"
        write_profile(legacy,profile,[col for col in columns if col!="uses"],row)
        original, actual, _ = direct(work,"legacy",legacy,length,tile,p)
        assert original == points and actual != override, (length,actual)
        combined = length in (512, 1024, 2048)
        expected_carry = "2" if combined else "1"
        assert actual["BLOCK_WEIGHTED_CARRY"] == expected_carry, (length,actual)
        untuned, defaults, plan = direct(work,"untuned",None,length,tile,p,curves=1)
        assert len(untuned) == 1 and defaults["BLOCK_WEIGHTED_CARRY"] == expected_carry, (length,defaults)
        if combined:
            assert defaults == {"BLOCK_WEIGHTED_CARRY": "2", "EDWARDS_MIXED_3": "1"}, defaults
            assert "inverse_tile_threads=256 " in plan, plan
            # Hold the dictionary recipe constant while varying only reduction.
            for mode in (1, 2):
                probe = work / f"carry{mode}.toml"
                write_profile(probe, profile, columns, {**row, "uses":
                    f"EDWARDS_MIXED_3=1, BLOCK_WEIGHTED_CARRY={mode}"})
                result, recipe, _ = direct(work,f"carry{mode}",probe,length,tile,p)
                assert result == points and recipe["BLOCK_WEIGHTED_CARRY"] == str(mode), recipe
            def owned(mode):
                log = (work / f"carry{mode}/run.log").read_text(encoding="utf-8")
                return int(re.search(r"stage1_ntt_memory: owned_bytes=(\d+)", log)[1])
            assert owned(1) - owned(2) == 4 * length * batch * 8, length
        if length in (768,1536):
            assert defaults["INVERSE_TILE_THREADS"] == "128" and defaults["CARRY_SCRATCH_REUSE"] == "0", defaults
        if length == 4096:
            assert defaults["INVERSE_TILE_THREADS"] == "512" and defaults["CARRY_SCRATCH_REUSE"] == "1", defaults
        if length == 512:
            outside_points, outside, plan = direct(work,"outside_bound",mixed,length,tile,13781)
            reference, _, _ = direct(work,"outside_reference",None,length,tile,13781)
            assert outside_points == reference
            assert "EDWARDS_MIXED_3" not in outside, plan
            assert "2xy+shared-inverse" not in plan and "EDWARDS_2XY_SHARED_INVERSE" not in outside, plan
        if length == 4096:
            _, segmented, plan = direct(work,"segmented",None,length,tile,85009,curves=32)
            assert "BLOCK_WEIGHTED_CARRY" not in segmented and "CARRY_SCRATCH_REUSE" not in segmented, plan

        hot = run(work,"hot",database,length,tile,tune)
        assert "stage1_ntt_recheck:" in hot and "stage1_ntt_use_scan:" not in hot, hot
        if length == 512:
            previous_search = work / "previous-search.toml"
            previous_search.write_text(history.read_text(encoding="utf-8").replace("/uses-v7","/uses-v6"),
                                       encoding="utf-8")
            migrated = run(work,"migrated",previous_search,length,tile,tune)
            check_use_scan(migrated,ref,length)
        print(f"PASS {length}: sequential use scans, stored winner, fixed dispatch, legacy defaults and hot reuse",flush=True)

    for percent in (None, 60):
        label = f"find{percent}" if percent else "default95"
        database = root / f"{label}.toml"
        spec = f"ntt,length=768,naf={naf},time=0.1,repeat=1:2"
        if percent:
            spec += f",find={percent}"
        log = run(root,label,database,768,8,["--tune-exhaustive","-tune",spec,str(b1)],max_batch=12)
        def by_reference(trace):
            parts = re.split(r"stage1_ntt_entry: type=1 length=768 max_exp=\d+ p=(\d+)", trace)
            return {int(ref): part for ref, part in zip(parts[1::2], parts[2::2])}
        history = root / "cache/tune" / f"{label}.history.toml"
        columns, *all_rows = ntt_matrix_lengths(tomllib.loads(history.read_text(encoding="utf-8"))["ntt"]["matrix"])
        if percent is None:
            hot_by_ref = by_reference(run(root,"hot95",database,768,8,["--tune-exhaustive","-tune",spec,str(b1)],max_batch=12))
        scans_by_ref = by_reference(log)
        assert set(scans_by_ref) == {19711, 20095, 20479}
        for ref, log in scans_by_ref.items():
            if percent:
                assert log.index("stage1_ntt_find:") < log.index("stage1_ntt_use_scan:"), log
            first_scan = log.index("stage1_ntt_use_scan:")
            sample = r"^(?:\[[^\n]*\] +)? *768 +\d+ +1:\S+ +(\d+)c +\d+\.\d{3} +\d+ "
            measured = re.findall(sample,log[:first_scan],re.M)
            assert len(set(measured)) > 3, log
            assert not re.search(sample,log[first_scan:],re.M), log
            report_rows = r"^(?:\[[^\n]*\] +)?(Single|Max|Best|\d+%)\s+768\s+\d+\s+\S+\s+(\d+)c\b"
            reports = {role: int(n) for role, n in re.findall(
                report_rows,log,re.M)}
            percentage = f"{percent or 95}%"
            selected = {reports[role] for role in ("Single","Best",percentage)}
            scans = [int(n) for n in re.findall(r"stage1_ntt_use_scan: .*? batch=(\d+) ",log)]
            assert set(scans) == selected and len(scans) == len(selected), (scans,reports)
            rows = [row for row in all_rows if row[columns.index("reference_bits")] == ref]
            roles = [(row[columns.index("batch_roles")],row[columns.index("batch")]) for row in rows]
            for flag, role in ((1,"Single"),(2,"Max"),(4,"Best"),(8,percentage)):
                assert [n for mask,n in roles if mask and mask & flag] == [reports[role]], (roles,reports)
            if percent is None:
                hot = hot_by_ref[ref]
                assert "stage1_ntt_use_scan:" not in hot and "stage1_ntt_recheck:" in hot, hot
                assert {role:int(n) for role,n in re.findall(report_rows,hot,re.M)} == reports, hot
            print(f"PASS {label} p={ref}: USE scans limited to the published batch targets {sorted(selected)}", flush=True)


if __name__ == "__main__":
    main()
