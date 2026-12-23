#!/usr/bin/env python3
"""Exercise the production CUDA Stage1 NTT route, result files and resumable batch."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/stage2'))

import argparse
import ctypes
from ctypes import wintypes
import json
import math
import os
import re
import struct
import subprocess
import time
import tomllib

from stage2_tune_tables import ntt_matrix_lengths
from stage1_checkpoint_decode import ntt_inflight
from test_edwards_gpu_pipeline import checksum as edwards_checksum, stage1 as edwards_stage1

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/stat"))
from suyama_mont_ref import stage1

DEFERRED_PACK = 1 << 6
EDWARDS_2XY_FREQUENCY = 1 << 15
EDWARDS_2XY_INVERSE_INPUT = 1 << 16
TIGHT_CARRY_SPANS = 1 << 17
FIXED_WIDE_INVERSE = 1 << 18
FIXED_WIDE_FORWARD = 1 << 19
SEGMENTED_CARRY = 1 << 5
CACHED_FUSED_WEIGHTED_CARRY = 1 << 14
WARP_WEIGHTED_CARRY = 1 << 20
PACKED_WEIGHTED_OUTER = 1 << 21
FIXED_CARRY_OFFSETS = 1 << 22
DICTIONARY_PRODUCT_TILE = 1 << 23
BLOCK_WEIGHTED_CARRY = 1 << 26
EDWARDS_2XY_SHARED_INVERSE = 1 << 31


def ntt_executions(log):
    marker = "Stage1 execution: "
    records = []
    for line in log.splitlines():
        if marker in line:
            fields = dict(token.split("=", 1) for token in line.split(marker, 1)[1].split())
            if fields["backend"] == "ntt":
                records.append(fields)
    return records


def wait_for_ntt_snapshot(process, checkpoint, magic, cursor_offset):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and process.poll() is None:
        try:
            _, payload = ntt_inflight(checkpoint)
            if (payload.startswith(magic) and len(payload) >= cursor_offset + 4
                    and struct.unpack_from("<I", payload, cursor_offset)[0]):
                return
        except (OSError, AssertionError, ValueError, struct.error):
            pass
        time.sleep(0.01)
    raise AssertionError("did not get an in-flight NTT snapshot")


def saved_points(path, p, b1, edwards=False):
    n = (1 << p) - 1
    points = {}
    for row in path.read_text(encoding="utf-8").splitlines():
        fields = dict(v.strip().split("=", 1) for v in row.split(";") if "=" in v)
        sigma, x = int(fields["SIGMA"]), int(fields["X"], 0)
        assert int(fields["B1"]) == b1 and 0 <= x < n
        if edwards:
            assert fields["METHOD"] == "ECM-EDWARDS-AM" and "PARAM" not in fields
            assert fields["SCALAR"] == "48LCM" and fields["VERSION"] == "1"
            assert int(fields["CHECKSUM"]) == edwards_checksum(n, x, sigma, b1, fields["STATUS"])
        else:
            assert fields["METHOD"] == "ECM" and int(fields.get("PARAM", 0)) == 0
            assert int(fields["CHECKSUM"]) == (b1 * sigma * n * x) % 4294967291
        assert sigma not in points
        points[sigma] = x
    return points


def saved_points_expected(p, b1, sigma, curves):
    n = (1 << p) - 1
    points = {}
    for seed in range(sigma, sigma + curves):
        _, x, z = edwards_stage1(n, seed, b1)
        factor = math.gcd(z, n)
        points[seed] = x * pow(z, -1, n) % n if factor == 1 else 0 if factor == n else factor
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--edwards-naf-only", action="store_true")
    parser.add_argument("--edwards-layout-only", action="store_true")
    parser.add_argument("--edwards-crt-only", action="store_true")
    parser.add_argument("--edwards-crt-tune-only", action="store_true")
    parser.add_argument("--ntt-bpw-only", action="store_true")
    parser.add_argument("--ntt-b1-only", action="store_true")
    parser.add_argument("--ntt-range-only", action="store_true")
    parser.add_argument("--edwards-crt-dictionary-only", action="store_true")
    parser.add_argument("--edwards-dictionary", choices=("host", "gpu"))
    args = parser.parse_args()
    exe, out = args.exe.resolve(strict=True), args.output.resolve()
    out.mkdir(parents=True)
    env = dict(os.environ)
    if args.edwards_dictionary:
        env["ECM_EDWARDS_NTT_DICTIONARY"] = args.edwards_dictionary

    def fixture(name, algorithm="2", extra="", model="mont", runtime_tune=False):
        work = out / name
        work.mkdir()
        config = work / "ecm.toml"
        if "ntt_convolution" not in extra:
            extra += 'ntt_convolution = "linear"\n'
        handoff = '' if 'handoff_mode' in extra else 'handoff_mode = "off"\n'
        param = 'e' if model == 'ed' else 'm0'
        # Fixed-shape tests compare a prescribed Graph and chain. A cold
        # runtime tune can select a different Graph or Edwards NAF window.
        tuning = f'[stage2]\ntune_runtime_enabled = {str(runtime_tune).lower()}\n'
        config.write_text(f'config_version = 4\n[shared]\nworktodo_file = "{(work / "worktodo.txt").as_posix()}"\n'
                          f'log_file = "{(work / "screen.log").as_posix()}"\n'
                          f'finished_file = "{(work / "finished.txt").as_posix()}"\n'
                          f'{tuning}[stage1]\ntarget = "gpu"\nparam = "{param}"\n'
                          f'gpu_algorithm = {algorithm}\nstage1_gpu_device = {args.device}\n'
                          f'stage1_save_dir = "{work.as_posix()}"\n'
                          'exponent_cache_dir = "off"\ncheckpoint_interval_seconds = 0.01\n'
                          + handoff + extra, encoding="utf-8")
        return work, [str(exe), "--config", str(config), "--ntt-diagnostics"]

    def run(work, cmd, label="run", text=None, ok=True, env_override=None):
        process = subprocess.run(cmd, input=text, text=True, encoding="utf-8", errors="replace",
                                 cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 env=env if env_override is None else env_override,
                                 timeout=120)
        (work / (label + ".log")).write_text(process.stdout, encoding="utf-8")
        assert (process.returncode == 0) == ok, (work, label, process.stdout[-2000:])
        return process.stdout

    def direct(work, cmd, p, b1, sigma, curves, *flags):
        return cmd + ["--ckpt", "0", "-save", str(work / "out.save"), "-sigma", str(sigma),
                      "-gpucurves", str(curves), *flags, str(b1), str(b1)], f"2^{p}-1\n"

    if args.ntt_bpw_only:
        p, b1, sigma, curves = 5003, 128, 26, 2
        settings = 'ntt_convolution = "20"\nntt_length = 256\nedwards_naf_window_bits = 6\n'
        cold, command = fixture("bpw_seed", model="ed", runtime_tune=True, extra=settings)
        call, data = direct(cold, command, p, b1, sigma, curves)
        run(cold, call, text=data)
        expected = saved_points_expected(p, b1, sigma, curves)
        assert saved_points(cold / "out.save", p, b1, True) == expected
        profile = (cold / "tune.toml").read_text(encoding="utf-8")
        for name, value in (("recorded", 20), ("different", 25), ("zero", 0),
                            ("absent", None), ("legacy_text", "legacy")):
            work, command = fixture("bpw_" + name, model="ed", extra=settings)
            columns, *rows = tomllib.loads(profile)["ntt"]["matrix"]
            index = columns.index("bpw")
            assert all(row[index] == 20 for row in rows)
            if value is None:
                del columns[index]
                for row in rows:
                    del row[index]
            else:
                for row in rows:
                    row[index] = value
            matrix = "".join(f"    {json.dumps(row)},\n" for row in (columns, *rows))
            (work / "tune.toml").write_text(profile.split("[ntt]", 1)[0] +
                                            "[ntt]\nmatrix = [\n" + matrix + "]\n", encoding="utf-8")
            call, data = direct(work, command, p, b1, sigma, curves)
            log = run(work, call, text=data)
            assert "stage1_ntt_selection: source=tune " in log, (name, log)
            assert [row["ntt_bpw"] for row in ntt_executions(log)] == ["20"], log
            assert saved_points(work / "out.save", p, b1, True) == expected
        print("PASS Stage1 NTT tuning with informational bpw metadata", flush=True)
        return

    if args.ntt_b1_only:
        p, source_b1, b1, sigma, curves, window = 6637, 128, 256, 26, 3, 8
        settings = 'ntt_convolution = "20"\nntt_length = 256\nntt_window_bits = 64\n'
        seed, command = fixture("b1_seed", model="ed", extra=settings)
        tune = f"ntt,type=20,exp={p},naf={window},batch={curves},time=0.05,repeat=1:1"
        run(seed, command + ["-tune", tune, str(source_b1)])
        profile = (seed / "tune.toml").read_text(encoding="utf-8")
        columns, faster = ntt_matrix_lengths(tomllib.loads(profile)["ntt"]["matrix"])
        recipe = "CRT_DUAL_STREAM=1, CRT_DUAL_STREAM_ASYNC=1"
        assert faster[columns.index("b1")] == source_b1
        if "uses" not in columns:
            columns.append("uses")
            faster.append("")
        faster[columns.index("uses")] = recipe
        # Production decisions retain the measured rate, not the sample timings.
        slower = faster.copy()
        slower[columns.index("b1")] = b1
        slower[columns.index("uses")] = ""
        slower[columns.index("iter_per_s")] /= 2
        assert "median_ms" not in columns
        expected = saved_points_expected(p, b1, sigma, curves)
        for name, rows in (("cross_b1_only", [faster]), ("cross_b1_faster", [faster, slower])):
            work, command = fixture(name, model="ed", extra=settings)
            matrix = "".join(f"    {json.dumps(row)},\n" for row in (columns, *rows))
            (work / "tune.toml").write_text(profile.split("[ntt]", 1)[0] +
                                            "[ntt]\nmatrix = [\n" + matrix + "]\n", encoding="utf-8")
            call, data = direct(work, command, p, b1, sigma, curves)
            log = run(work, call, text=data)
            assert f"stage1_ntt_naf_selection: p={p} naf={window} source=tune" in log, log
            assert "stage1_ntt_selection: source=tune " in log and f'uses="EDWARDS_MIXED_3=0, {recipe}"' in log, log
            assert saved_points(work / "out.save", p, b1, True) == expected
        print("PASS Stage1 NTT automatic window and CRT recipe selection across B1", flush=True)
        return

    if args.ntt_range_only:
        source, b1, sigma, curves, window = 19290, 128, 26, 3, 8
        settings = 'ntt_convolution = "20"\nntt_length = 768\nntt_window_bits = 64\n'
        seed, command = fixture("range_seed", model="ed", extra=settings)
        tune = f"ntt,type=20,exp={source},naf={window},batch={curves},time=0.05,repeat=1:1"
        run(seed, command + ["-tune", tune, str(b1)])
        profile = (seed / "tune.toml").read_text(encoding="utf-8")
        columns, values = ntt_matrix_lengths(tomllib.loads(profile)["ntt"]["matrix"])
        row = dict(zip(columns, values))
        assert (row["reference_bits"], row["bpw"]) == (source, 26)
        # Recreate a legacy profile with two overlapping probes, a pinned
        # Graph and three complementary automatic plans. No GPU timing
        # differences can change the expected coverage or the winners.
        assert row["min_exp"] == 768 and row["origin"] == "fixed"
        history = seed / "cache/tune/tune.history.toml"
        raw = tomllib.loads(history.read_text(encoding="utf-8"))["ntt"]["matrix"]
        [winner] = [dict(zip(raw[0], r)) for r in raw[1:] if r[raw[0].index("batch_search")]]
        for field in ("history_candidate", "min_exp", "batch_scope", "batch_search", "batch_roles",
                      "capacity_iter_per_s", "tested_groups"):
            winner.pop(field, None)

        def measurement(bits, cap, divisor, fused=False, uses="EDWARDS_MIXED_3=1", fixed=False):
            graph = 8 if fixed else (16 if bits == 17669 else 64)
            result = dict(winner, reference_bits=bits, max_exp=cap, graph_bits=graph,
                          b1=44000000 if bits == 17669 else 128, uses=uses,
                          bpw=(bits + 767) // 768, dataflow=EDWARDS_2XY_FREQUENCY if fused else 0,
                          iter_per_s=winner["iter_per_s"] / divisor,
                          median_ms=winner["median_ms"] * divisor,
                          total_device_ms=winner["total_device_ms"] * divisor)
            if fixed or bits != 17669:
                result.update(batch_scope=f"crt/20/{bits}/128/8/768/0/{8 if fixed else -1}/1/3/3",
                              batch_search="fixture", batch_roles=14)
            return result

        legacy = [measurement(17669, 19290, 5, True), measurement(17669, 19674, 6),
                  measurement(19290, 19290, 1, True), measurement(19290, 19290, 7, True, fixed=True),
                  measurement(19674, 19674, 2, uses="EDWARDS_MIXED_3=1, CRT_DOUBLE_SHARED=1"),
                  measurement(20058, 20058, 3, uses="")]
        names = list(dict.fromkeys(k for r in legacy for k in r))
        matrix = [names] + [[r.get(key, "") for key in names] for r in legacy]
        head = history.read_text(encoding="utf-8").split("[ntt]", 1)[0].replace("format = 28", "format = 26")
        work, command = fixture("crt_publish", model="ed", extra=settings)
        production = work / "tune.toml"
        production.write_text(head + "[ntt]\nmatrix = [\n" +
                              "".join(f"    {json.dumps(r)},\n" for r in matrix) + "]\n", encoding="utf-8")
        before = production.read_bytes()
        reselect = command + ["-tune", "ntt,reselect"]
        log = run(work, reselect, "migrate")
        assert "edwards_rows=6->4" in log and "stage1_ntt_naf_sample:" not in log, log
        cache = work / "cache/tune"
        assert (cache / "tune.toml.legacy").read_bytes() == before
        local = cache / "tune.history.toml"
        assert len(tomllib.loads(local.read_text(encoding="utf-8"))["ntt"]["matrix"]) == 7
        published = production.read_bytes()
        doc = tomllib.loads(published.decode())
        assert doc["profile"]["format"] == 30 and doc["profile"]["device"]
        # Skip commas inside quoted uses. Check every separator to the right of uses too.
        raw_rows = published.decode().split("[ntt]\n", 1)[1].split("\n]")[0].splitlines()[1:]
        offsets = {tuple(m.start() for m in re.finditer(r'"(?:[^"\\]|\\.)*"|,', line) if m[0] == ',')
                   for line in raw_rows}
        assert len(offsets) == 1 and len(raw_rows) == 5
        assert "condition" not in doc and "condition" not in doc["ntt"]["matrix"][0]
        cols, *plans = doc["ntt"]["matrix"]
        assert not {"batch_scope", "sample_phase", "tested_groups", "median_ms"}.intersection(cols)
        assert {tuple(r[cols.index(k)] for k in ("min_exp", "max_exp", "graph_bits")) for r in plans} == {
            (768, 19290, 64), (768, 19290, 8), (19291, 19674, 64), (768, 20058, 64)}
        for label in ("repeat", "rebuild"):
            if label == "rebuild":
                production.rename(work / "saved.toml")
            run(work, reselect, label)
            assert production.read_bytes() == published
        local.write_bytes(b"[profile]\nformat=28\n[ntt]\nmatrix = [\n")
        failure = run(work, reselect, "corrupt", ok=False)
        assert "tune.history.toml" in failure and production.read_bytes() == published, failure
        print("PASS legacy CRT migration, interval union, pinned Graph, offline rebuild and damaged history", flush=True)

        # Force a role change independently of GPU timing. A full search
        # never scans signed-column replay on the separate baseline here.
        prior = next(r for r in raw[1:] if r[raw[0].index("batch_search")])
        for key, value in {"dataflow": 0, "max_exp": 19674, "uses": "EDWARDS_MIXED_3=1, CRT_SIGNED_GRAPH=2",
                           "iter_per_s": winner["iter_per_s"] / 1000, "median_ms": winner["median_ms"] * 1000,
                           "total_device_ms": winner["total_device_ms"] * 1000}.items():
            prior[raw[0].index(key)] = value
        header = history.read_text(encoding="utf-8").split("[ntt]", 1)[0]
        history.write_text(header + "[ntt]\nmatrix = [\n" +
                           "".join(f"    {json.dumps(r)},\n" for r in raw) + "]\n", encoding="utf-8")
        seed_command = [str(exe), "--config", str(seed / "ecm.toml"), "--ntt-diagnostics"]
        run(seed, seed_command + ["-tune", tune + ",force", str(b1)], "force")
        after = tomllib.loads(history.read_text(encoding="utf-8"))["ntt"]["matrix"]
        records = [dict(zip(after[0], r)) for r in after[1:]]
        assert sum(bool(r.get("batch_search")) for r in records) == 1, records
        assert any(r.get("history_candidate") and not r.get("batch_roles") and r["dataflow"] == 0
                   and "CRT_SIGNED_GRAPH=2" in r["uses"] for r in records), records
        warm = run(seed, seed_command + ["-tune", tune, str(b1)], "reuse")
        assert "stage1_ntt_reuse:" in warm and "stage1_ntt_naf_sample:" not in warm, warm
        print("PASS force retires the prior CRT role and reuses the new result", flush=True)
        recipe = "EDWARDS_MIXED_3=0, CRT_DUAL_STREAM=1, CRT_DUAL_STREAM_ASYNC=1"
        # Pin the fused dual-stream recipe regardless of which benchmark won.
        row.update(uses=recipe, dataflow=EDWARDS_2XY_FREQUENCY, max_exp=source)
        for name, p, target_b1, extra, measured_naf_bytes, reused in (
            ("below_cap", 18451, 256, "", None, True),
            ("above_cap", 19301, 128, "", None, False),
            ("fits_current_budget", 18451, 256, "naf_memory_mb = 7\n", 8_000_000, True),
            ("over_current_budget", 18451, 256, "naf_memory_mb = 4\n", 1, False),
        ):
            work, command = fixture(name, model="ed", extra=settings + extra)
            # The recorded allocation is provenance. Admission uses the live plan.
            record = row.copy()
            if measured_naf_bytes is not None:
                record["naf_memory_bytes"] = measured_naf_bytes
                record["ntt_memory_bytes"] = max(record["ntt_memory_bytes"], measured_naf_bytes)
                record["peak_bytes"] = max(record["peak_bytes"], record["ntt_memory_bytes"])
            records = (list(record), list(record.values()))
            matrix = "".join(f"    {json.dumps(record)},\n" for record in records)
            (work / "tune.toml").write_text(profile.split("[ntt]", 1)[0] +
                                            "[ntt]\nmatrix = [\n" + matrix + "]\n", encoding="utf-8")
            call, data = direct(work, command, p, target_b1, sigma, curves)
            log = run(work, call, text=data)
            assert "tune read:" not in log, log
            assert (f"stage1_ntt_naf_selection: p={p} naf={window} source=tune" in log) == reused, log
            assert ("stage1_ntt_selection: source=tune " in log) == reused, log
            assert (f'uses="{recipe}"' in log) == reused, log
            if reused:
                execution, = ntt_executions(log)
                assert (execution["ntt_bits"], execution["ntt_bpw"], execution["ntt_plan_max_exp"]) == (str(p), "25", str(source)), log
            assert saved_points(work / "out.save", p, target_b1, True) == saved_points_expected(p, target_b1, sigma, curves)
        print("PASS Stage1 NTT cross-exponent reuse, max_exp and live NAF budget", flush=True)

        # With no checkpoints and the whole run inside the averaging window,
        # the rate must include polls that saw no newly completed GPU marker.
        work, command = fixture("crt_async_progress", model="ed",
                                extra=settings + "progress_average_seconds = 60\n")
        (work / "tune.toml").write_bytes((out / "below_cap" / "tune.toml").read_bytes())
        call, data = direct(work, command, 18451, 8192, sigma, curves)
        log = run(work, call, text=data)
        assert f'uses="{recipe}"' in log, log
        samples = re.findall(r"stage1_ntt_progress: columns=(\d+)/(\d+) .*?elapsed=([\d.]+) iter_per_s=([\d.]+)", log)
        assert samples and samples[0][0] == "0" and samples[-1][0] == samples[-1][1], log
        for done, _, elapsed, rate in samples[1:]:
            elapsed, rate = float(elapsed), float(rate)
            assert 0 < elapsed < 60 and rate > 0, log
            # Both logged quantities are rounded to three decimal places.
            assert abs(rate * elapsed - int(done)) <= (rate + elapsed) * 0.0005 + 1e-6, log
        print("PASS async CRT progress includes time between GPU completions", flush=True)

        # Two measurements share the same ceiling and batch. The faster
        # four-spectrum plan can be excluded by a Graph pin or a live budget.
        slow = dict(row, reference_bits=18451, bpw=25, b1=256, graph_bits=16,
                    uses="EDWARDS_MIXED_3=1", iter_per_s=row["iter_per_s"] / 2)
        records = (list(row), list(slow.values()), list(row.values()))
        matrix = "".join(f"    {json.dumps(r)},\n" for r in records)
        combined = profile.split("[ntt]", 1)[0] + "[ntt]\nmatrix = [\n" + matrix + "]\n"
        for name, constraints, graph, checked in (
            ("ranked", "", 64, 1),
            ("fallback", "naf_memory_mb = 4\n", 16, 2),
            ("pinned", "ntt_window_bits = 16\n", 16, None),
        ):
            work, command = fixture(f"crt_cache_{name}", model="ed",
                                    extra='ntt_convolution = "20"\nntt_length = 768\n' + constraints)
            cache = work / "tune.toml"
            cache.write_text(combined, encoding="utf-8")
            call, data = direct(work, command, 18451, 256, sigma, curves)
            log = run(work, call, text=data)
            assert "stage1_ntt_selection: source=tune " in log, log
            execution, = ntt_executions(log)
            assert execution["ntt_graph_bits"] == str(graph), log
            if checked:
                assert f"candidates=2 checked={checked} length=768 max_exp=19290 graph={graph} " in log, log
            assert cache.read_text(encoding="utf-8") == combined
            assert saved_points(work / "out.save", 18451, 256, True) == saved_points_expected(18451, 256, sigma, curves)
        print("PASS CRT cache ranks compatible measurements and retains constrained fallbacks", flush=True)

        p = 18451
        total = 2 * curves
        cached = (out / "below_cap" / "tune.toml").read_bytes()
        work, command = fixture("crt_auto_window_queue", model="ed",
                                extra=settings + 'handoff_mode = "ecm-elf"\nntt_pad_batch = 0\n')
        (work / "tune.toml").write_bytes(cached)
        (work / "worktodo.txt").write_text(f"ECM=1,2,{p},-1,{b1},1024,{total},{sigma}\n", encoding="ascii")
        log = run(work, command)
        assert f"stage1_ntt_naf_selection: p={p} naf={window} source=tune" in log, log
        assert f"stage1_ntt_batch_selection: source=tune p={p} remaining={total} batch={curves}" in log, log
        assert re.findall(r"stage1_ntt_batch: offset=(\d+) total=\d+ curves=(\d+)", log) == [
            ("0", str(curves)), (str(curves), str(curves))], log
        assert sum(f'uses="{recipe}"' in line for line in log.splitlines() if "Stage1 execution:" in line) == 2, log
        split_points = saved_points(work / f"e_m{p}_{b1}.save", p, b1, True)
        assert len(split_points) == total

        work, command = fixture("crt_auto_window_fixed_batch", model="ed", extra=settings)
        (work / "tune.toml").write_bytes(cached)
        call, data = direct(work, command, p, b1, sigma, total)
        log = run(work, call, text=data)
        assert f"stage1_ntt_naf_selection: p={p} naf=6 source=default" in log, log
        assert [execution["ntt_batch"] for execution in ntt_executions(log)] == [str(total)], log
        assert saved_points(work / "out.save", p, b1, True) == split_points
        print("PASS CRT automatic NAF window considers a tuned queue sub-batch and honors a fixed batch", flush=True)
        return

    if args.edwards_crt_dictionary_only:
        for kind, p, length, window in ((20,18959,768,10), (13,9689,1024,8)):
            points = {}
            for backend in ("gpu", "host"):
                work, cmd = fixture(f"crt_{kind}_dictionary_{backend}",model="ed",
                                    extra=f'ntt_convolution = "{kind}"\nntt_length = {length}\n'
                                          f'edwards_naf_window_bits = {window}\nntt_curve_init = "gmp"\n')
                call, data = direct(work,cmd,p,32,26,8)
                log = run(work,call,text=data,env_override=dict(env,ECM_EDWARDS_NTT_DICTIONARY=backend))
                assert f"backend={backend} root_inverse_ms=" in log, log
                points[backend] = saved_points(work / "out.save",p,32,True)
                if backend == "gpu":
                    [host_bytes] = re.findall(r"host_dictionary_bytes=(\d+)",log)
                    assert int(host_bytes) == 3 * 8 * ((p+31)//32) * 4, log
                else:
                    upload = (3 if kind == 20 else 4) * 16 * 8 * ((p+31)//32) * 4
                    assert f"dictionary_workspace_bytes={upload}" in log, log
            assert points["gpu"] == points["host"] and len(points["gpu"]) == 8
            print(f"PASS Edwards CRT {kind} device-resident dictionary and host reference",flush=True)

            if kind == 20:
                # At 68 MiB the GPU producer borrows the destination CRT table.
                work, cmd = fixture("crt_20_dictionary_budget", model="ed",
                                    extra='ntt_convolution = "20"\nntt_length = 768\nntt_curve_init = "gmp"\n'
                                          'edwards_naf_window_bits = 10\nntt_memory_mib = 68\n')
                call, data = direct(work, cmd, p, 32, 26, 8)
                auto_env = {key: value for key, value in env.items() if key != "ECM_EDWARDS_NTT_DICTIONARY"}
                log = run(work, call, text=data, env_override=auto_env)
                assert "backend=gpu root_inverse_ms=" in log and "building on the host" not in log, log
                assert "dictionary_spectra_bytes=37748736 dictionary_workspace_bytes=393216" in log
                assert saved_points(work / "out.save", p, 32, True) == points["gpu"]

                # A small table fits 1 MiB together with the host upload buffer,
                # but the independent Goldilocks producer still needs more.
                work, cmd = fixture("crt_20_dictionary_fallback", model="ed",
                                    extra='ntt_convolution = "20"\nntt_length = 768\nntt_curve_init = "gmp"\n'
                                          'edwards_naf_window_bits = 3\nntt_naf_gpu_min_bits = 1\nntt_memory_mib = 1\n')
                call, data = direct(work, cmd, p, 32, 26, 7)
                log = run(work, call, text=data, env_override=auto_env)
                assert "building on the host (threads=" in log and "backend=host root_inverse_ms=" in log, log
                assert saved_points(work / "out.save", p, 32, True) == {s: points["gpu"][s] for s in range(26, 33)}

        # Sigma 36 finds 130553 in the NAF10 dictionary of M16319. Removing
        # 2074340729 keeps it in the target; removing their product excludes it.
        for removed in (2074340729, 270811405193137):
            work, cmd = fixture(f"crt_cofactor_{removed}", model="ed",
                                extra='ntt_convolution = "20"\nntt_length = 768\nntt_curve_init = "gmp"\n'
                                      'edwards_naf_window_bits = 10\n')
            (work / "worktodo.txt").write_text(f'ECM2=1,2,16319,-1,32,32,2,36,"{removed}"\n', encoding="utf-8")
            log = run(work, cmd, env_override=dict(env, ECM_EDWARDS_NTT_DICTIONARY="gpu"))
            assert "carrier_exponent=16319" in log and "backend=gpu root_inverse_ms=" in log, log
            assert ("factor[0]=130553" in log) == (removed == 2074340729), log

        # On the prime target 65537 an odd multiple on sigma 33 has Z=0.
        # The root is noninvertible and no leaf can provide a proper factor.
        work, cmd = fixture("crt_dictionary_degenerate", model="ed",
                            extra='ntt_convolution = "20"\nntt_length = 192\nntt_curve_init = "gmp"\n'
                                  'edwards_naf_window_bits = 10\n')
        removed = ((1 << 192) - 1) // 65537
        (work / "worktodo.txt").write_text(f'ECM2=1,2,192,-1,32,32,2,33,"{removed}"\n', encoding="utf-8")
        log = run(work, cmd, env_override=dict(env, ECM_EDWARDS_NTT_DICTIONARY="gpu"))
        assert "backend=gpu root_inverse_ms=" in log and "x-only replay sigma=33" in log, log
        print("PASS Edwards CRT dictionary reuse, cofactor checks and x-only replay",flush=True)
        return

    if args.edwards_crt_tune_only:
        p, b1, sigma, curves = 5003, 256, 26, 16
        work, cmd = fixture("crt_tune", model="ed", runtime_tune=True,
                            extra='ntt_convolution = "auto"\nedwards_naf_window_bits = 6\n')
        profile = work / "tune.toml"

        def tune_rows(path=profile):
            columns, *values = ntt_matrix_lengths(tomllib.loads(path.read_text(encoding="utf-8"))["ntt"]["matrix"])
            return [dict(zip(columns, row)) for row in values]

        for cap, expected in ((1, {6: 1, 8: 1, 10: 1, 12: 1}), (4, {6: 4, 8: 4, 10: 4, 12: 2})):
            screen, screen_cmd = fixture(f"crt_naf_screen_{cap}", model="ed",
                                         extra='ntt_length = 512\nnaf_memory_mb = 40\nntt_window_bits = 16\n')
            tune = screen_cmd + ["-tune", f"ntt,type=13:20,exp=5003,batch=1-{cap},time=0.05,repeat=1:2", "128"]
            log = run(screen, tune)
            winners = {batch: w for w, batch in expected.items()}
            for section in log.split("stage1_ntt_entry: type=")[1:]:
                screened = re.findall(r"stage1_ntt_naf_screen: .*?naf=(\d+) capacity=(\d+).*?refine=(\d+)", section)
                capacities = expected.copy()
                if section.startswith("20 ") and cap == 4:
                    capacities[12] = 3  # Three 512-point spectra per entry under 40 MiB.
                assert {int(w): int(batch) for w, batch, _ in screened} == capacities, section
                assert {int(w) for w, _, refine in screened if refine == "1"} == set(winners.values()), section
                assert {int(w) for w in re.findall(r"stage1_ntt_round: .*?naf=(\d+) phase=fine", section)} == set(winners.values()), section
            rows = tune_rows(screen / "tune.toml")
            assert {row["naf_window"] for row in rows if row["quality"] == "fine"} == set(winners.values()), rows
            warm = run(screen, tune, "warm")
            assert warm.count("stage1_ntt_reuse: type=") == 2 * len(winners) and "phase=coarse" in warm, warm
            assert "stage1_ntt_naf_sample:" not in warm, warm

        fixed, fixed_cmd = fixture("crt_naf_explicit", model="ed", extra='ntt_length = 512\nntt_window_bits = 16\n')
        tune = fixed_cmd + ["-tune", "ntt,type=20,exp=5003,naf=6-8,batch=1,time=0.05,repeat=1:1", "128"]
        # The CUDA reader parses a locked snapshot. Report the actual source and leave bad files intact.
        cache = fixed / "tune.toml"
        header = ('[profile]\nformat=26\nunit="full_stage2"\n[condition.0]\nuuid_hex="fixture"\n'
                  '[ntt]\nmatrix = [\n["condition", "ntt_type", "length", "batch"],\n')
        cache.write_bytes(header.encode())
        failure = run(fixed, tune, "truncated", ok=False)
        assert "tune.toml:7 [ntt]" in failure and "missing closing" in failure, failure
        assert cache.read_bytes() == header.encode()
        cache.write_text(header + "]\n", encoding="utf-8")
        log = run(fixed, tune)
        assert tune_rows(cache)
        assert "stage1_ntt_naf_screen:" not in log, log
        assert set(re.findall(r"stage1_ntt_round: .*?naf=(\d+) phase=fine",log)) == {"6","7","8"}, log

        for limit, fused, separate in ((0, 19290, 19674), (25, 19200, 19200), (26, 19290, 19674)):
            extra = 'ntt_convolution = "20"\nntt_length = 768\nedwards_naf_window_bits = 6\n'
            if limit:
                extra += f'ntt_bits_per_word = {limit}\n'
            width_work, width_cmd = fixture(f"crt_runtime_cap_{limit}", model="ed", runtime_tune=True,
                                            extra=extra)
            call, data = direct(width_work, width_cmd, 18959, 128, 26, 2)
            log = run(width_work, call, text=data)
            assert "stage1_ntt_selection: source=short_tune " in log, log
            rows = tune_rows(width_work / "tune.toml")
            assert len(rows) == 2 and all(row["reference_bits"] == 18959 and row["bpw"] == 25 for row in rows), rows
            assert {row["dataflow"]: row["max_exp"] for row in rows} == {0: separate, EDWARDS_2XY_FREQUENCY: fused}, rows
            (width_work / "out.save").unlink()
            log = run(width_work, call, "warm", data)
            assert "stage1_ntt_selection: source=tune " in log, log
            cap = fused if re.search(r"stage1_ntt_plan:.*dataflow=32768", log) else separate
            assert f"ntt_plan_max_exp={cap}" in log, log
            if not limit:
                width_profile = width_work / "tune.toml"
                seed = width_profile.read_text(encoding="utf-8")
                [separate_row] = [row for row in rows if not row["dataflow"]]
                records = (list(separate_row), list(separate_row.values()))
                matrix = "".join(f"    {json.dumps(row)},\n" for row in records)
                width_profile.write_text(seed.split("[ntt]", 1)[0] + "[ntt]\nmatrix = [\n" + matrix + "]\n",
                                         encoding="utf-8")
                reference = saved_points(width_work / "out.save", 18959, 128, True)
                (width_work / "out.save").unlink()
                repaired = run(width_work, call, "separate_cache", data)
                assert re.search(r"^.*\b2c\s+[\d.]+.*dataflow=32768 uses=\"EDWARDS_MIXED_3=1\" crt32,2xy\+inverse$", repaired, re.M), repaired
                restored = tune_rows(width_profile)
                assert {row["dataflow"] for row in restored} == {0, EDWARDS_2XY_FREQUENCY}, restored
                winner = int(max(restored, key=lambda row: row["iter_per_s"])["dataflow"] != 0)
                assert re.search(rf"stage1_ntt_selection:.*fusion={winner}\b", repaired), repaired
                assert saved_points(width_work / "out.save", 18959, 128, True) == reference
                (width_work / "out.save").unlink()
                warm = run(width_work, call, "repaired_cache", data)
                assert re.search(rf"stage1_ntt_selection: source=tune .*fusion={winner}\b", warm), warm
                assert "stage1_ntt_naf_sample:" not in warm, warm
                assert saved_points(width_work / "out.save", 18959, 128, True) == reference

        for kind in (13, 20):
            tune = cmd + ["-tune", f"ntt,type={kind},exp={p},naf=6,batch={curves},time=0.10,repeat=3:2", str(b1)]
            log = run(work, tune, f"command_{kind}")
            assert "stage1_ntt_length_done" in log and "stage1_ntt_crt_fusion_scan:" in log, log
            assert "stage1_ntt_graph_scan:" in log and re.search(r"\bMin\s+\d+\s+\d+.*iter/s", log), log
            suffix = ' uses="EDWARDS_MIXED_3=1"' if kind == 20 else ""
            assert f"dataflow=32768{suffix} crt32,2xy+inverse" in log and f"dataflow=0{suffix} crt32" in log, log
            rows = [row for row in tune_rows() if row["ntt_type"] == f"stage1_crt{kind}"]
            assert rows and len(rows) == len({row["length"] for row in rows}), rows
            assert all(row["reference_bits"] == p and row["batch"] == curves for row in rows)
            assert all(row["quality"] == "fine" and "batch_scope" not in row and
                       "sample_phase" not in row and row["min_exp"] <= p <= row["max_exp"] for row in rows)
            history = tune_rows(work / "cache/tune/tune.history.toml")
            assert any(row.get("history_candidate") for row in history), history
            rows = [row for row in history if row["ntt_type"] == f"stage1_crt{kind}" and row.get("batch_search")]
            assert rows and all(row["sample_phase"] == 2 and row["repeats"] == 2 and
                       not row.get("tested_groups") for row in rows), rows
            reused = run(work, tune, f"command_reuse_{kind}")
            assert "stage1_ntt_reuse:" in reused and "stage1_ntt_naf_sample:" not in reused, reused

        sweep, sweep_cmd = fixture("crt_tune_batch_roles", model="ed", extra='ntt_length = 1024\n')
        tune = sweep_cmd + ["-tune", "ntt,type=13,exp=12800,naf=8,batch=1-8,time=0.10,repeat=3:2,find=95", "128"]
        log = run(sweep, tune)
        initial, scan = log.split("stage1_ntt_crt_fusion_scan:", 1)
        assert "stage1_ntt_graph_scan:" in initial and "stage1_ntt_find:" in initial, log
        measures = r"\s+(\d+)c\s+([\d.]+)\s+(\d+).*?dataflow=(\d+) crt32"
        before = re.findall(measures, initial.split("stage1_ntt_graph_scan:", 1)[0])
        assert len(before) == 8 and all(int(flow) == EDWARDS_2XY_FREQUENCY for _, _, _, flow in before), log
        [roles] = re.findall(r"min=(\d+) max=(\d+) best=(\d+) find=(\d+)", scan)
        extra = re.findall(measures, scan)
        assert {int(batch) for batch, _, _, _ in extra} == {int(batch) for batch in roles}, log
        assert all(flow == "0" for _, _, _, flow in extra), log
        winners = {}
        for batch, rate, graph, flow in re.findall(measures, log):
            if float(rate) > winners.get(int(batch),(0,0,0))[0]:
                winners[int(batch)] = (float(rate), int(graph), int(flow))
        rows = tune_rows(sweep / "tune.toml")
        assert 2 <= len(rows) <= 4 and len(rows) == len({row["batch"] for row in rows}), rows
        assert {row["batch"] for row in rows} <= {int(batch) for batch in roles}, rows
        assert all((row["graph_bits"],row["dataflow"]) == winners[row["batch"]][1:] for row in rows), rows
        assert all(re.search(rf"\b{label}\s+1024\s+\d+.*iter/s",log) for label in ("Single","Max","Best","95%")), log
        reused = run(sweep, tune, "reuse")
        assert "stage1_ntt_reuse:" in reused and "stage1_ntt_crt_fusion_scan:" not in reused, reused

        find_work, find_cmd = fixture("crt_tune_find", model="ed",
                                      extra='ntt_length = 192\nntt_max_batch = 8\nntt_window_bits = 16\n')
        log = run(find_work, find_cmd + ["-tune", "ntt,type=20,exp=5003,naf=6,time=0.10,repeat=1:2,find=70", "256"])
        assert "stage1_ntt_graph_scan:" not in log, log
        _, search = log.split("stage1_ntt_find:",1)
        find_samples = re.findall(measures,search.split("stage1_ntt_crt_fusion_scan:",1)[0].replace(
            ' uses="EDWARDS_MIXED_3=1"', ''))
        assert any(int(batch) not in (1,2,4,8) for batch, _, _, _ in find_samples), log
        assert re.search(r"70%\s+192\s+\d+.*iter/s",log), log

        ordered, ordered_cmd = fixture("crt_tune_order", model="ed",
                                       extra='ntt_convolution = "auto"\nntt_length = 1024\n')
        log = run(ordered, ordered_cmd + ["-tune", "ntt,exp=12800,naf=6,batch=1,time=0.05,repeat=1:1", "128"])
        entries = [(int(kind), int(limit)) for kind, limit in re.findall(
            r"stage1_ntt_entry: type=(\d+) length=1024 max_exp=(\d+)", log)]
        assert {kind for kind, _ in entries} == {0, 1, 13, 20}, log
        assert entries == sorted(entries, key=lambda entry: entry[1]), entries

        selected, selected_cmd = fixture("ntt_tune_types", model="ed", extra='ntt_length = 1024\n')
        for selector, expected_types in (("20:0", {0, 20}), ("1", {1}), ("13:20:71", {13, 20})):
            log = run(selected, selected_cmd + ["-tune",
                      f"ntt,type={selector},exp=12800,naf=6,batch=1,time=0.05,repeat=1:1", "128"],
                      "types_" + selector.replace(":", "_"))
            entries = [(int(kind), int(limit)) for kind, limit in re.findall(
                r"stage1_ntt_entry: type=(\d+) length=1024 max_exp=(\d+)", log)]
            assert {kind for kind, _ in entries} == expected_types, log
            assert entries == sorted(entries, key=lambda entry: entry[1]), entries
        for index, invalid in enumerate(("13:", "13:13", "13:12")):
            run(selected, selected_cmd + ["-tune", f"ntt,type={invalid},exp=12800", "128"], f"invalid_type_{index}", ok=False)
        prpll = run(selected, selected_cmd + ["-tune", "ntt,type=71,exp=12800", "128"], "type_71_out_of_range", ok=False)
        assert "below the short-carry limit" in prpll, prpll

        expected = saved_points_expected(p, b1, sigma, curves)
        call, data = direct(work, cmd, p, b1, sigma, curves)
        for mode in ("cold_gold", "warm", "cold_all", "warm_after_cold"):
            if mode == "cold_all":
                profile.rename(work / "tune.command-and-runtime.toml")
                backup = profile.with_suffix(".toml.bak")
                if backup.exists():
                    backup.rename(work / "tune.previous-backup.toml")
            log = run(work, call, mode, data)
            [record] = ntt_executions(log)
            assert record["chain"] == "naf" and record["naf"] == "6", log
            if mode.startswith("warm"):
                assert "stage1_ntt_selection: source=tune " in log, log
            elif mode == "cold_all":
                assert "stage1_ntt_selection: source=short_tune " in log, log
            else:
                assert {"stage1_linear", "stage1_weighted"} <= {row["ntt_type"] for row in tune_rows()}
            assert saved_points(work / "out.save", p, b1, True) == expected
            (work / "out.save").unlink()
        assert {"stage1_crt13", "stage1_crt20"} <= {row["ntt_type"] for row in tune_rows()}
        print("PASS Edwards CRT command, cold runtime tune, warm reuse and integer reference", flush=True)

        p, b1, curves = 6653, 128, 2
        settings = 'ntt_convolution = "auto"\nedwards_naf_window_bits = 6\nntt_window_bits = 16\n'
        pair, pair_cmd = fixture("crt21_command", model="ed", extra=settings)
        request = f"ntt,type=21,exp={p},naf=6,batch={curves},time=0.05,repeat=1:1"
        log = run(pair, pair_cmd + ["-tune", request, str(b1)])
        entries = [(int(kind), int(length), int(limit), int(exp)) for kind, length, limit, exp in re.findall(
            r"stage1_ntt_entry: type=(\d+) length=(\d+) max_exp=(\d+) p=(\d+)", log)]
        assert entries == [(21, 256, 6676, p), (20, 256, 6766, p), (20, 384, 9838, p)], log
        assert "stage1_ntt_crt_fusion_scan: type=21" not in log, log
        assert f"stage1_ntt_crt21_compare: source=command p={p} " in log, log
        rows = tune_rows(pair / "tune.toml")
        [candidate] = [row for row in rows if row["ntt_type"] == "stage1_crt21"]
        assert (candidate["reference_bits"], candidate["max_exp"], candidate["dataflow"]) == (p, 6676, EDWARDS_2XY_FREQUENCY)
        warm = run(pair, pair_cmd + ["-tune", request, str(b1)], "warm")
        assert warm.count("stage1_ntt_reuse: type=") == 3 and "stage1_ntt_naf_sample:" not in warm, warm

        profile_text = (pair / "tune.toml").read_text(encoding="utf-8")
        edge = run(pair, pair_cmd + ["-tune", request.replace(f"exp={p}", "exp=6638-6677"), str(b1)], "edge")
        assert "type=21 length=256 max_exp=6676 p=6676" in edge, edge
        assert {row["reference_bits"] for row in tune_rows(pair / "cache/tune/tune.history.toml")
                if row["ntt_type"] == "stage1_crt21"} == {p, 6676}, edge
        [chosen] = [row for row in tune_rows(pair / "tune.toml") if row["ntt_type"] == "stage1_crt21"]
        assert (chosen["min_exp"], chosen["max_exp"]) == (6639, 6676), chosen
        length_only = run(pair, pair_cmd + ["-tune", request.replace(f"exp={p}", "length=256"), str(b1)], "length_only")
        assert "type=21 length=256 max_exp=6676 p=6676" in length_only and "type=20 length=384" in length_only, length_only
        for outside in (6638, 6677):
            log = run(pair, pair_cmd + ["-tune", request.replace(f"exp={p}", f"exp={outside}"), str(b1)],
                      f"outside_{outside}", ok=False)
            assert "no type 21 four-way fusion window" in log, log
        limited, limited_cmd = fixture("crt21_bpw_limit", model="ed", extra=settings + "ntt_bits_per_word = 25\n")
        log = run(limited, limited_cmd + ["-tune", request, str(b1)], ok=False)
        assert "no type 21 four-way fusion window" in log, log

        auto, auto_cmd = fixture("crt21_runtime", model="ed", runtime_tune=True, extra=settings)
        auto_config = auto / "ecm.toml"
        unrestricted = auto_config.read_text(encoding="utf-8")
        auto_config.write_text(unrestricted + "ntt_length = 256\n", encoding="utf-8")
        log = run(auto, auto_cmd + ["-tune", request.replace("type=21", "type=20"), str(b1)], "seed_type20")
        assert {(r["ntt_type"], r["length"]) for r in tune_rows(auto / "tune.toml")} == {("stage1_crt20", 256)}, log
        auto_config.write_text(unrestricted, encoding="utf-8")
        call, data = direct(auto, auto_cmd, p, b1, sigma, curves)
        expected = saved_points_expected(p, b1, sigma, curves)
        for mode in ("partial_cache", "warm"):
            log = run(auto, call, mode, data)
            assert f"stage1_ntt_crt21_compare: source=runtime p={p} batch={curves}" in log, log
            assert ("stage1_ntt_naf_sample:" in log) == (mode == "partial_cache"), log
            assert saved_points(auto / "out.save", p, b1, True) == expected
            (auto / "out.save").unlink()
        rows = tune_rows(auto / "tune.toml")
        assert {r["length"] for r in rows if r["ntt_type"] == "stage1_crt20"} == {256, 384}, rows
        assert [(r["length"], r["max_exp"], r["dataflow"]) for r in rows if r["ntt_type"] == "stage1_crt21"] == [
            (256, 6676, EDWARDS_2XY_FREQUENCY)], rows

        # A valid four-way row from the overlap must stay ineligible even with a high cached rate.
        outside = 6637
        stale, stale_cmd = fixture("crt21_outside_cache", model="ed", runtime_tune=True, extra=settings + "ntt_length = 256\n")
        columns, *values = ntt_matrix_lengths(tomllib.loads(profile_text)["ntt"]["matrix"])
        [row] = [row for row in values if row[columns.index("ntt_type")] == "stage1_crt21"
                 and row[columns.index("reference_bits")] == p]
        assert row[columns.index("min_exp")] > outside
        row[columns.index("iter_per_s")] *= 10
        matrix = "matrix = [\n" + "".join(f"    {json.dumps(record)},\n" for record in (columns, row)) + "]\n"
        (stale / "tune.toml").write_text(profile_text.split("[ntt]", 1)[0] +
                                        "[ntt]\n" + matrix, encoding="utf-8")
        call, data = direct(stale, stale_cmd, outside, b1, sigma, curves)
        log = run(stale, call, text=data)
        [record] = ntt_executions(log)
        assert "tune read:" not in log and "stage1_ntt_crt21_compare:" not in log and record["ntt_type"] != "21", log
        assert saved_points(stale / "out.save", outside, b1, True) == saved_points_expected(outside, b1, sigma, curves)
        print("PASS type 21 fusion windows, type 20 references, command reuse and runtime admission", flush=True)

        settings = ('ntt_convolution = "20"\nntt_length = 256\nedwards_naf_window_bits = 6\n'
                    'ntt_window_bits = 64\nntt_curve_init = "gmp"\n')
        tiers, tier_cmd = fixture("crt20_tiers", model="ed", extra=settings)
        grid = "ntt,type=20,length=256,naf=6,batch=1,time=0.05,repeat=1:1"
        log = run(tiers, tier_cmd + ["-tune", grid, str(b1)])
        assert re.findall(r"stage1_ntt_entry: type=20 length=256 max_exp=(\d+) p=(\d+)", log) == [
            (str(cap), str(cap)) for cap in (6638, 6766, 6894)], log

        shared, shared_cmd = fixture("crt20_double_shared", model="ed", extra=settings)
        request = "ntt,type=20,exp=6653,naf=6,batch=1-6,find=95,time=0.04,repeat=1:1"
        log = run(shared, shared_cmd + ["-tune", request, str(b1)])
        scans = re.findall(r"stage1_ntt_use_scan: p=6653 naf=6 batch=(\d+) length=256 graph=64", log)
        [roles] = re.findall(r"stage1_ntt_crt_find: type=20 p=6653 .*?batch=(\d+) peak_batch=(\d+)", log)
        assert len(scans) == len(set(scans)) and set(scans) == {"1", "6", *roles}, log
        chosen = dict(re.findall(r'stage1_ntt_use_best: batch=(\d+) length=256 .*?uses="([^"]*)"', log))
        database = shared / "tune.toml"
        rows = tune_rows(database)
        assert len(rows) == len(scans) and {str(row["batch"]): row.get("uses") or "" for row in rows} == chosen, log
        assert all(row["max_exp"] == (6766 if "EDWARDS_MIXED_3=1" in row["uses"] else 6894)
                   and row["dataflow"] == 0 for row in rows), log
        assert "mixed_choices=2 double_choices=2 stream_choices=3" in log, log
        assert "stage1_ntt_use_scan:" not in run(shared, shared_cmd + ["-tune", request, str(b1)], "warm")
        profile_text = database.read_text(encoding="utf-8")
        inside = run(shared, shared_cmd + ["-tune", request.replace("6653", "6637"), str(b1)], "four_way")
        assert "mixed_choices=2 double_choices=1 stream_choices=3" in inside, inside
        assert "stage1_ntt_crt_fusion_scan:" in inside, inside

        # Pin only the recipe for dispatch verification, independent of which timing won.
        columns, *values = ntt_matrix_lengths(tomllib.loads(profile_text)["ntt"]["matrix"])
        [row] = [r for r in values if r[columns.index("reference_bits")] == p and r[columns.index("batch")] == 1]
        if "uses" not in columns:
            columns.append("uses")
            row.append("")
        row[columns.index("uses")] = "CRT_DOUBLE_SHARED=1"
        row[columns.index("min_exp")] = 6639
        row[columns.index("max_exp")] = 6894

        def write_recipe(path):
            matrix = "matrix = [\n" + "".join(f"    {json.dumps(r)},\n" for r in (columns, row)) + "]\n"
            path.write_text(profile_text.split("[ntt]", 1)[0] + "[ntt]\n" + matrix, encoding="utf-8")

        forced, forced_cmd = fixture("crt20_double_shared_reuse", model="ed", extra=settings)
        write_recipe(forced / "tune.toml")
        call, data = direct(forced, forced_cmd, p, b1, sigma, 1)
        log = run(forced, call, text=data)
        assert 'uses="EDWARDS_MIXED_3=0, CRT_DOUBLE_SHARED=1"' in log and "pipeline=crt32,double-shared" in log, log
        assert saved_points(forced / "out.save", p, b1, True) == saved_points_expected(p, b1, sigma, 1)

        (forced / "out.save").unlink()
        call, data = direct(forced, forced_cmd, outside, b1, sigma, 1)
        log = run(forced, call, "reject_current_shape", data)
        assert "tune read:" not in log and "stage1_ntt_selection: source=tune " not in log, log
        assert [record["ntt_type"] for record in ntt_executions(log)] == ["20"], log
        assert "pipeline=crt32,double-shared" not in log, log
        assert saved_points(forced / "out.save", outside, b1, True) == saved_points_expected(outside, b1, sigma, 1)

        row[columns.index("reference_bits")] = outside
        write_recipe(forced / "tune.toml")
        (forced / "out.save").unlink()
        log = run(forced, call, "reject_invalid_record", data)
        assert "invalid Edwards CRT Stage1 NTT packing" in log and "pipeline=crt32,double-shared" not in log, log
        assert saved_points(forced / "out.save", outside, b1, True) == saved_points_expected(outside, b1, sigma, 1)
        row[columns.index("reference_bits")] = p
        row[columns.index("uses")] = "EDWARDS_MIXED_3=1, CRT_DOUBLE_SHARED=1"
        for cap in (6894, 6766):
            row[columns.index("max_exp")] = cap
            write_recipe(forced / "tune.toml")
            (forced / "out.save").unlink()
            call, data = direct(forced, forced_cmd, p, b1, sigma, 1)
            log = run(forced, call, f"mixed_cap_{cap}", data)
            assert ("invalid Edwards CRT Stage1 NTT max_exp" in log) == (cap == 6894), log
            assert ('uses="EDWARDS_MIXED_3=1, CRT_DOUBLE_SHARED=1"' in log) == (cap == 6766), log
            assert saved_points(forced / "out.save", p, b1, True) == saved_points_expected(p, b1, sigma, 1)
        print("PASS Type20 double sharing use roles, winner publication, warm reuse and capacity admission", flush=True)

        def check_graph_table(log, mode, published):
            kind = "signed" if mode == 1 else "parts"
            direct, graph = log.split(f"stage1_ntt_crt_graph: mode={kind} ")
            header = r"Option\s+iter/s\s+vs Base\s+GPU ms\s+Status\s+Uses"
            title = re.match(r"base=(\S+) baseline_iter_per_s=([\d.]+)\n[^\n]*" + header, graph)
            assert re.search(header, direct) and title, log
            rows = dict(re.findall(r"([34]spec\+(?:shared\+)?\w+)\s+([\d.]+)", direct))
            base, rate = title.groups()
            direct_rate = max(map(float, rows.values()))
            assert rows[base] == rate and float(rate) == direct_rate, log
            for streams in ("single", "dual", "async"):
                assert re.search(rf"[34]spec\+(?:shared\+)?{kind}\+{streams}\s+", graph), log
            graph_rate = max(map(float, re.findall(rf"{kind}\+\w+\s+([\d.]+)", graph)))
            # The table rounds rates to three decimals.
            if abs(graph_rate - direct_rate * 1.02) > 0.002:
                assert (f"CRT_SIGNED_GRAPH={mode}" in published) == (graph_rate > direct_rate * 1.02), log

        # An odd split must preserve the original order across every CRT slot.
        work, cmd = fixture("crt20_dual_stream_odd", model="ed", extra=settings)
        tune_request = f"ntt,type=20,exp={outside},naf=6,batch=3,time=0.05,repeat=1:1"
        log = run(work, cmd + ["-tune", tune_request, str(b1)], "tune")
        assert "mixed_choices=2 double_choices=1 stream_choices=3" in log, log
        for streams in ("single", "dual", "async"):
            for fields in (3, 4):
                assert f"{fields}spec+{streams}" in log, log
        profile = work / "tune.toml"
        prefix = profile.read_text(encoding="utf-8").split("[ntt]", 1)[0]
        [record] = tune_rows(profile)
        [published] = re.findall(r'stage1_ntt_use_best: batch=3 .*?uses="([^"]*)"', log)
        assert published == record["uses"], log
        check_graph_table(log, 1, published)
        call, data = direct(work, cmd, outside, b1, sigma, 3)
        expected = saved_points_expected(outside, b1, sigma, 3)
        record.update(dataflow=EDWARDS_2XY_FREQUENCY, max_exp=6638)
        for recipe, valid in (("EDWARDS_MIXED_3=1, CRT_DUAL_STREAM=1", True),
                              ("EDWARDS_MIXED_3=1, CRT_DUAL_STREAM=1, CRT_DUAL_STREAM_ASYNC=1", True),
                              ("CRT_DUAL_STREAM=1", True),
                              ("CRT_DUAL_STREAM=1, CRT_DUAL_STREAM_ASYNC=1", True),
                              ("CRT_SIGNED_GRAPH=1", True),
                              ("CRT_SIGNED_GRAPH=2", True),
                              ("EDWARDS_MIXED_3=1, CRT_DUAL_STREAM=1, CRT_SIGNED_GRAPH=1", True),
                              ("CRT_DUAL_STREAM=1, CRT_DUAL_STREAM_ASYNC=1, CRT_SIGNED_GRAPH=1", True),
                              ("EDWARDS_MIXED_3=1, CRT_DUAL_STREAM=1, CRT_DUAL_STREAM_ASYNC=1, CRT_SIGNED_GRAPH=1", True),
                              ("CRT_DUAL_STREAM_ASYNC=1", False)):
            record["uses"] = recipe
            matrix = [list(record), list(record.values())]
            profile.write_text(prefix + "[ntt]\nmatrix = [\n" +
                               "".join(f"    {json.dumps(row)},\n" for row in matrix) + "]\n", encoding="utf-8")
            log = run(work, call, f"forced_{recipe}", data)
            if valid:
                three = recipe.startswith("EDWARDS_MIXED_3=1")
                actual = recipe if three else "EDWARDS_MIXED_3=0, " + recipe
                assert f'uses="{actual}"' in log, log
                size = (3 if three else 4) * 16 * 256 * 3 * 8
                assert f"dictionary_spectra_bytes={size} " in log, log
            else:
                assert "invalid Type20 Stage1 NTT uses or batch" in log and 'uses="CRT_DUAL_STREAM_ASYNC=1"' not in log, log
            assert saved_points(work / "out.save", outside, b1, True) == expected
            (work / "out.save").unlink()
        # A forced signed-column graph must not bypass either cache limit.
        for graph_mode, field, value in ((1, "graph_bits", 0), (1, "naf_window", 7), (2, "graph_bits", 0)):
            invalid = {**record, "uses": f"CRT_SIGNED_GRAPH={graph_mode}", field: value}
            matrix = (list(invalid), list(invalid.values()))
            profile.write_text(prefix + "[ntt]\nmatrix = [\n" +
                               "".join(f"    {json.dumps(row)},\n" for row in matrix) + "]\n", encoding="utf-8")
            log = run(work, call, f"reject_signed_{graph_mode}_{field}", data)
            assert "invalid Type20 Stage1 NTT uses or batch" in log, log
            assert saved_points(work / "out.save", outside, b1, True) == expected
            (work / "out.save").unlink()
        print("PASS Type20 signed graphs, stream tuning, plan admission and odd batch against Python", flush=True)

        # One live bit in the last limb. M13249 permits direct parity
        # recovery of F. M19937 needs the separate G-2C step at L=768.
        for exponent, length, cap, mixed_cap in ((13249, 512, 13530, 13274), (19937, 768, 20058, 0)):
            wide = settings.replace("length = 256", f"length = {length}").replace("window_bits = 6\n", "window_bits = 8\n")
            work, cmd = fixture(f"crt20_parts_{length}", model="ed", extra=wide)
            request = f"ntt,type=20,exp={exponent},naf=8,batch=3,time=0.05,repeat=1:1"
            log = run(work, cmd + ["-tune", request, str(b1)], "tune")
            profile = work / "tune.toml"
            prefix = profile.read_text(encoding="utf-8").split("[ntt]", 1)[0]
            [record] = tune_rows(profile)
            [published] = re.findall(r'stage1_ntt_use_best: batch=3 .*?uses="([^"]*)"', log)
            assert published == record.get("uses", "") and "CRT_SIGNED_GRAPH=1" not in published, log
            check_graph_table(log, 2, published)
            expected = saved_points_expected(exponent, b1, sigma, 3)
            call, data = direct(work, cmd, exponent, b1, sigma, 3)
            for three in range(1 + bool(mixed_cap)):
                for shared in (0, 1):
                    uses = [f"EDWARDS_MIXED_3={three}"] if mixed_cap else []
                    if shared:
                        uses.append("CRT_DOUBLE_SHARED=1")
                    uses.extend(("CRT_DUAL_STREAM=1", "CRT_DUAL_STREAM_ASYNC=1", "CRT_SIGNED_GRAPH=2"))
                    lower = {512: 13019, 768: 19291}[length] if shared else length
                    record.update(uses=", ".join(uses), min_exp=lower, max_exp=mixed_cap if three else cap)
                    matrix = (list(record), list(record.values()))
                    profile.write_text(prefix + "[ntt]\nmatrix = [\n" +
                                       "".join(f"    {json.dumps(row)},\n" for row in matrix) + "]\n", encoding="utf-8")
                    log = run(work, call, f"parts_{three}_{shared}", data)
                    assert f'uses="{record["uses"]}"' in log, log
                    # Window 8 uses 64 entries, with 16 staged on upload.
                    # The fixed parity table is shared by the whole batch.
                    limbs = ((exponent + 31) // 32) * 4
                    dictionary = (4 - three) * (64 * length * 8 + 16 * limbs)
                    per_curve = dictionary + 4 * length * 8 + (5 + (5 if three else 4)) * limbs
                    assert f"ntt_memory_per_curve_bytes={per_curve} " in log, log
                    assert saved_points(work / "out.save", exponent, b1, True) == expected
                    (work / "out.save").unlink()
        print("PASS Type20 split replay, separate and shared doubling across the parity boundary", flush=True)
        return

    if args.edwards_crt_only:
        for kind, p, length, fused, window in (
            (13, 521, 512, True, 6), (20, 4253, 192, True, 6),
            (20, 5003, 192, True, 6), (20, 9689, 384, True, 8),
            (20, 12511, 512, True, 6), (20, 18959, 768, True, 6),
            (20, 32749, 1536, True, 6), (20, 49999, 2048, True, 6),
            (20, 19937, 768, False, 6),
            (20, 19937, 1024, True, 6), (20, 25523, 1024, True, 8),
            (20, 26003, 1024, False, 6), (20, 39343, 1536, False, 8),
            (13, 9689, 1024, True, 6), (13, 26003, 2048, False, 6),
            (13, 49999, 4096, False, 6), (13, 51199, 4096, False, 6),
            (20, 50023, 2048, True, 6), (20, 52069, 2048, False, 6),
            (21, 4253, 192, True, 6), (20, 6653, 256, False, 6),
            (21, 6653, 256, True, 6), (21, 6679, 256, False, 6),
            (21, 9887, 384, True, 6), (21, 50333, 2048, True, 6),
            (21, 52387, 2048, False, 6),
        ):
            graph = 0 if (kind, p) in ((13, 26003), (20, 25523)) else 16
            extra = (f'ntt_convolution = "{kind}"\nntt_length = {length}\n'
                     f'edwards_naf_window_bits = {window}\nntt_window_bits = {graph}\nntt_curve_init = "gmp"\n')
            manual = kind == 21 and p == 6679
            work, cmd = fixture(f"crt{kind}_{p}_{length}", extra=extra, model="ed", runtime_tune=manual)
            sigma, b1, curves = 26, (20 if p > 50000 else 64), 2
            call, data = direct(work, cmd, p, b1, sigma, curves)
            log = run(work, call, text=data)
            [record] = ntt_executions(log)
            assert (record["ntt_type"], record["ntt_length"], record["chain"]) == (str(kind), str(length), "naf"), log
            points = f"3x{length // 3}" if length % 3 == 0 else str(length)
            assert record["ntt_shape"] == f"{kind}:{points}:0", log
            assert record["ntt_graph_bits"] == str(graph), log
            assert ("pipeline=crt32,2xy+inverse" in log) == fused, log
            if kind == 20:
                cap = {192: 5112, 256: 6766, 384: 10030, 512: 13274,
                       768: 19674, 1024: 26036, 1536: 38580, 2048: 51049}[length]
                assert int(record["ntt_mixed_max_exp"]) == cap, log
                assert ("EDWARDS_MIXED_3=1" in log) == (p <= cap), log
            if length == 4096 and kind == 13:
                assert (record["ntt_max_exp"], record["ntt_fused_max_exp"]) == ("51200", "49152"), log
            if length == 2048 and kind == 20:
                assert (record["ntt_max_exp"], record["ntt_fused_max_exp"]) == ("52073", "50025"), log
            if length == 2048 and kind == 21:
                assert (record["ntt_max_exp"], record["ntt_fused_max_exp"]) == ("52388", "50340"), log
            if manual:
                assert (record["ntt_max_exp"], record["ntt_fused_max_exp"]) == ("6932", "6676"), log
                assert "source=short_tune" not in log and not (work / "tune.toml").exists(), log
            expected = saved_points_expected(p, b1, sigma, curves)
            assert saved_points(work / "out.save", p, b1, True) == expected
            print(f"PASS Edwards CRT {kind} M{p}, length {length}", flush=True)

        # At 52,224, the uniform 2048-point digits satisfy the prime-product
        # bound again, above the end of the supported continuous interval.
        for kind, p, length, limit in ((13,51201,4096,51200), (20,52074,2048,52073), (20,52224,2048,52073),
                                      (21,52389,2048,52388)):
            extra = f'ntt_convolution = "{kind}"\nntt_length = {length}\n'
            work, cmd = fixture(f"crt_reject_{kind}_{p}", extra=extra, model="ed")
            call, data = direct(work, cmd, p, 20, 26, 1)
            log = run(work, call, text=data, ok=False)
            assert f"max_exp={limit}" in log, log
            assert not (work / "out.save").exists()
            print(f"PASS Edwards CRT {kind} rejects M{p}, max_exp={limit}", flush=True)

        class Security(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("descriptor", wintypes.LPVOID), ("inherit", wintypes.BOOL)]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateEventW.argtypes = [ctypes.POINTER(Security), wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        kernel.CreateEventW.restype = wintypes.HANDLE
        kernel.SetEvent.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]

        p, b1, sigma = 9689, 4096, 26
        n = (1 << p) - 1
        _, x, z = edwards_stage1(n, sigma, b1)
        expected = {sigma: x * pow(z, -1, n) % n}
        for old, new in ((20, 13), (13, 20), (20, 21), (21, 20)):
            extra = (f'ntt_convolution = "{old}"\nsigma = {sigma}\nntt_window_bits = 16\n'
                     'edwards_naf_window_bits = 6\nhandoff_mode = "ecm-elf"\nntt_curve_init = "gmp"\n')
            work, cmd = fixture(f"crt_resume_{old}_to_{new}", extra=extra, model="ed")
            config = work / "ecm.toml"
            save = work / f"e_m{p}_{b1}.save"
            todo = work / "worktodo.txt"
            checkpoint = work / f".e_s1_m{p}_{b1}.ckpt"
            row = f'ECMSTAGE1=1,2,{p},-1,"{save.as_posix()}",{10*b1},0,1\n'
            todo.write_text(row, encoding="ascii")
            attributes = Security(ctypes.sizeof(Security), None, True)
            event = kernel.CreateEventW(ctypes.byref(attributes), True, False, None)
            assert event
            with (work / "stop.log").open("wb") as log:
                process = subprocess.Popen(cmd + ["--stage1-stop-handle", str(event)], cwd=work,
                                           stdout=log, stderr=log, close_fds=False, env=env,
                                           creationflags=subprocess.CREATE_NO_WINDOW)
                try:
                    wait_for_ntt_snapshot(process, checkpoint, b"ECMNTTE1", 16)
                    assert kernel.SetEvent(event) and process.wait(timeout=30) != 0
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
                    kernel.CloseHandle(event)
            assert todo.read_text() == row and (not save.exists() or not save.stat().st_size)
            sigmas, payload = ntt_inflight(checkpoint)
            count, saved_window, cursor = struct.unpack_from("<III", payload, 8)
            assert sigmas == [sigma] and saved_window == 6 and 0 < cursor < count
            config.write_text(config.read_text().replace(f'ntt_convolution = "{old}"', f'ntt_convolution = "{new}"')
                              .replace("edwards_naf_window_bits = 6", "edwards_naf_window_bits = 8"), encoding="utf-8")
            [record] = ntt_executions(run(work, cmd, "resume"))
            assert (record["ntt_type"], record["ntt_resume"], record["naf"]) == (str(new), str(cursor), "6")
            assert todo.read_text().lstrip().startswith("ECMSTAGE2=") and not checkpoint.exists()
            assert saved_points(save, p, b1, True) == expected
            print(f"PASS Edwards CRT checkpoint {old} -> {new} at {cursor}/{count} and Stage2 handoff", flush=True)
        return

    if args.edwards_naf_only:
        work, cmd = fixture("auxiliary_nonunit_z", model="ed",
                            extra='edwards_naf_window_bits = 10\nntt_convolution = "weighted"\nntt_length = 65536\n')
        call, data = direct(work, cmd, 1048576, 8, 1048576, 1)
        log = run(work, call, text=data)
        assert "nonunit_z=1 replay=cpu" in log
        assert saved_points(work / "out.save", 1048576, 8, True) == {1048576: 9615}
        for p, b1, sigma, curves, mode, length, window, naf in (
            (127, 20, 26, 2, "linear", 0, 0, 2),
            (127, 128, 26, 3, "linear", 0, 0, 6),
            (521, 128, 26, 5, "weighted", 32, 16, 6),
            (607, 20, 26, 2, "weighted", 128, 4, 6),
            (1279, 20, 26, 2, "weighted", 64, 4, 6),
            (4253, 64, 4294967311, 4, "weighted", 0, 4, 6),
            (11213, 8, 20260922, 216, "weighted", 512, 16, 6),
            (19937, 20, 26, 32, "weighted", 1024, 16, 6),
            (16381, 32, 26, 2, "weighted", 768, 0, 6),
            (19937, 32, 26, 2, "weighted", 768, 16, 6),
            (32003, 20, 27, 2, "weighted", 1536, 16, 6),
            (44497, 20, 26, 2, "weighted", 2048, 16, 6),
            (53281, 32, 26, 2, "weighted", 2560, 8, 8),
            (65521, 20, 26, 2, "weighted", 2560, 8, 6),
            (70001, 20, 26, 2, "weighted", 3072, 16, 6),
            (70001, 32, 26, 2, "weighted", 4096, 16, 6),
            (131071, 20, 26, 2, "weighted", 6144, 16, 6),
            (148021, 20, 26, 2, "weighted", 6144, 16, 6),
            (262139, 20, 26, 1, "weighted", 0, 4, 6),
            (65, 8, 9, 1, "linear", 0, 0, 6),
            (35, 128, 16, 1, "weighted", 0, 4, 6),
        ):
            expected = None
            for kind in (0, naf):
                required_length = 4096 if p == 65521 and not kind else length
                extra = f'ntt_convolution = "{mode}"\nntt_length = {required_length}\nntt_window_bits = {window}\nedwards_naf_window_bits = {kind}\n'
                work, cmd = fixture(f"ed_{p}_{b1}_{kind}", extra=extra, model="ed")
                call, data = direct(work, cmd, p, b1, sigma, curves)
                log = run(work, call, text=data)
                if p in (521, 607, 1279):
                    flow = int(re.search(r"\bdataflow=(\d+)", log)[1])
                    assert bool(flow & WARP_WEIGHTED_CARRY) == (p == 521), log
                if (length in (768, 1536, 3072) or p == 131071) and kind:
                    [flow] = re.findall(r"stage1_ntt_plan:.*\bdataflow=(\d+)", log)
                    assert bool(int(flow) & EDWARDS_2XY_FREQUENCY) == (p != 19937), log
                if length in (512, 1024, 2048, 4096):
                    [flow] = re.findall(r"stage1_ntt_plan:.*\bdataflow=(\d+)", log)
                    assert bool(int(flow) & BLOCK_WEIGHTED_CARRY) == bool(kind), log
                    assert not (int(flow) & EDWARDS_2XY_SHARED_INVERSE), log
                    assert ("BLOCK_WEIGHTED_CARRY=2" in log) == (length <= 2048 and bool(kind)), log
                if kind and p > 65:
                    assert "stage1_ntt_edwards_naf: window=" in log
                    assert any(record["ntt_bits"] == str(p) and record["ntt_type"] == mode
                               and (not required_length or record["ntt_length"] == str(required_length))
                               and record["naf"] == str(kind) for record in ntt_executions(log)), log
                points = saved_points(work / "out.save", p, b1, True)
                if kind:
                    assert points == expected, (p, points, expected)
                else:
                    expected = points
                if p == 65:
                    assert points == {9: 31} and "factor[0]=31" in log
                elif p == 35:
                    assert points == {16: 0} and "; STATUS=IDENTITY;" in (work / "out.save").read_text()
                    assert "Edwards identity: sigma=16" in log
                    if kind:
                        main, replay = ntt_executions(log)
                        assert main["chain"] == "naf" and main["naf"] == str(kind)
                        assert replay["chain"] == "x-only" and replay["naf"] == "0", log
                        assert log.index("x-only replay sigma=16") < log.rindex("Stage1 execution:")
            if p > 65:
                n = (1 << p) - 1
                oracle = {}
                for seed in range(sigma, sigma + curves):
                    _, x, z = edwards_stage1(n, seed, b1)
                    oracle[seed] = x * pow(z, -1, n) % n
                assert expected == oracle
            print(f"PASS Edwards NTT w{naf} {mode} p={p}, {curves} curves", flush=True)
        work, cmd = fixture("edwards_xonly_reject_short", model="ed",
                            extra='edwards_naf_window_bits = 0\nntt_convolution = "weighted"\nntt_length = 2560\n')
        call, data = direct(work, cmd, 65521, 20, 26, 1)
        assert "unsafe weighted NTT length" in run(work, call, text=data, ok=False)
        assert not (work / "out.save").exists()
        # M63487 and M63493 straddle the 4U < q fusion gate at the same NTT length.
        for p, bpw, length, fused in ((65521, 26, 2560, False), (65521, 25, 4096, True),
                                     (66067, 0, 4096, True), (63487, 0, 2560, True),
                                     (63493, 0, 2560, False)):
            extra = f'edwards_naf_window_bits = 6\nntt_convolution = "weighted"\nntt_bits_per_word = {bpw}\n'
            work, cmd = fixture(f"edwards_weighted_auto_{p}_{bpw}", extra=extra, model="ed")
            call, data = direct(work, cmd, p, 20, 26, 1)
            log = run(work, call, text=data)
            [plan] = ntt_executions(log)
            assert plan["ntt_length"] == str(length) and plan["ntt_bpw"] == str((p + length - 1) // length)
            [dataflow] = re.findall(r"stage1_ntt_plan:.*\bdataflow=(\d+)", log)
            assert bool(int(dataflow) & EDWARDS_2XY_FREQUENCY) == fused, log
            assert bool(int(dataflow) & TIGHT_CARRY_SPANS) == (int(plan["ntt_u"]).bit_length() < 64), log
            [sigma] = saved_points(work / "out.save", p, 20, True)
            assert sigma == 26
        work, cmd = fixture("edwards_force_unsafe_weighted", model="ed",
                            extra='edwards_naf_window_bits = 6\nntt_convolution = "weighted"\nntt_length = 2560\n')
        call, data = direct(work, cmd, 66067, 20, 26, 1)
        assert "unsafe weighted NTT length" in run(work, call, text=data, ok=False)
        assert not (work / "out.save").exists()
        print("PASS Edwards weighted auto length, bpw cap, 2XY fusion bound, and forced unsafe length rejection",
              flush=True)

        points_by_mode = {}
        p, b1, sigma, curves = 8191, 32, 26, 30
        # A full tile goes straight from the three input spectra through
        # the inverse and carry. Splitting 1024 into two tiles must fall back.
        for length, graph_bits, tile in ((1024, 16, 9), (1024, 16, 10), (2048, 16, 11),
                                         (512, 16, 9), (512, 0, 9)):
            expects_direct = 1 << tile == length
            work, cmd = fixture(f"edwards_inverse_input_{length}_{graph_bits}_{tile}", model="ed",
                                extra='edwards_naf_window_bits = 8\nntt_convolution = "weighted"\n'
                                      f'ntt_length = {length}\nntt_window_bits = {graph_bits}\nntt_tile = {tile}\n')
            call, data = direct(work, cmd, p, b1, sigma, curves)
            log = run(work, call, text=data)
            [execution] = ntt_executions(log)
            assert int(execution["ntt_graph_bits"]) == graph_bits, log
            [dataflow] = re.findall(r"stage1_ntt_plan:.*\bdataflow=(\d+)", log)
            assert int(dataflow) & EDWARDS_2XY_FREQUENCY, log
            assert bool(int(dataflow) & EDWARDS_2XY_INVERSE_INPUT) == expects_direct, log
            points = saved_points(work / "out.save", p, b1, True)
            assert set(points) == set(range(sigma, sigma + curves))
            assert ("BLOCK_WEIGHTED_CARRY=2" in log) == expects_direct, log
            points_by_mode[length, graph_bits, tile] = points
        graph_points = points_by_mode[512, 16, 9]
        assert all(value == graph_points for value in points_by_mode.values())
        n = (1 << p) - 1
        _, x, z = edwards_stage1(n, sigma, b1)
        assert graph_points[sigma] == x * pow(z, -1, n) % n
        print("PASS Edwards 2XY inverse input dispatch, Graph/direct and integer endpoint", flush=True)

        b1, sigma = 16, 26
        segmented = SEGMENTED_CARRY | CACHED_FUSED_WEIGHTED_CARRY
        for length, p, short_batch, long_batch in (
            (512, 9689, BLOCK_WEIGHTED_CARRY, BLOCK_WEIGHTED_CARRY),
            (4096, 81919, BLOCK_WEIGHTED_CARRY, segmented),
            (8192, 104729, 0, segmented),
        ):
            by_batch = {}
            for batch in (31, 32):
                work, cmd = fixture(f"edwards_{length}_carry_{batch}", model="ed",
                                    extra=f'edwards_naf_window_bits = 6\nntt_convolution = "weighted"\nntt_length = {length}\n')
                call, data = direct(work, cmd, p, b1, sigma, batch)
                log = run(work, call, text=data)
                [flow] = re.findall(r"stage1_ntt_plan:.*\bdataflow=(\d+)", log)
                assert int(flow) & (segmented | BLOCK_WEIGHTED_CARRY) == (long_batch if batch == 32 else short_batch), log
                if length == 512 and "ECM_EDWARDS_NTT_DICTIONARY" not in env:
                    [builder] = re.findall(r"stage1_ntt_edwards_dictionary: .*\bbackend=(\w+)", log)
                    assert builder == ("gpu" if batch == 32 else "host"), log
                by_batch[batch] = saved_points(work / "out.save", p, b1, True)
                assert set(by_batch[batch]) == set(range(sigma, sigma + batch))
            assert all(by_batch[32][seed] == x for seed, x in by_batch[31].items())
            n = (1 << p) - 1
            for seed in (sigma, sigma + 31):
                _, x, z = edwards_stage1(n, seed, b1)
                assert by_batch[32][seed] == x * pow(z, -1, n) % n
        print("PASS 512/4096/8192-point Edwards carry dispatch, common lanes and integer endpoints", flush=True)

        for p, expects_direct in ((3433, True), (3457, False)):
            work, cmd = fixture(f"edwards_inverse_input_128_{p}", model="ed",
                                extra='edwards_naf_window_bits = 8\nntt_convolution = "weighted"\nntt_length = 128\n')
            call, data = direct(work, cmd, p, 20, 26, 1)
            log = run(work, call, text=data)
            [execution] = ntt_executions(log)
            assert execution["ntt_length"] == "128", log
            [dataflow] = re.findall(r"stage1_ntt_plan:.*\bdataflow=(\d+)", log)
            frequency_flags = EDWARDS_2XY_FREQUENCY | EDWARDS_2XY_INVERSE_INPUT
            assert int(dataflow) & frequency_flags == (frequency_flags if expects_direct else 0), log
            points = saved_points(work / "out.save", p, 20, True)
            n = (1 << p) - 1
            _, x, z = edwards_stage1(n, 26, 20)
            assert points == {26: x * pow(z, -1, n) % n}, (p, points.keys())
        print("PASS Edwards 128-point inverse input and exact-bound fallback", flush=True)

        p, b1, sigma = 19937, 20, 26
        batch_points = {}
        for length, tile, dataflow_bit in ((8192, 12, FIXED_WIDE_INVERSE), (5120, 10, FIXED_WIDE_FORWARD)):
            for curves, graph_bits in ((23, 16), (24, 16), (24, 0)):
                work, cmd = fixture(f"edwards_wide_tile_{tile}_{curves}_{graph_bits}", model="ed",
                                    extra='edwards_naf_window_bits = 2\nntt_convolution = "weighted"\n'
                                          f'ntt_length = {length}\nntt_tile = {tile}\nntt_window_bits = {graph_bits}\n')
                call, data = direct(work, cmd, p, b1, sigma, curves)
                log = run(work, call, text=data)
                [execution] = ntt_executions(log)
                assert (int(execution["ntt_length"]), int(execution["ntt_tile_bits"]),
                        int(execution["ntt_graph_bits"])) == (length, tile, graph_bits), log
                [dataflow] = re.findall(r"stage1_ntt_plan:.*\bdataflow=(\d+)", log)
                assert bool(int(dataflow) & dataflow_bit) == (curves == 24), log
                points = saved_points(work / "out.save", p, b1, True)
                assert set(points) == set(range(sigma, sigma + curves))
                expected = batch_points.setdefault((curves, graph_bits), points)
                assert points == expected
        assert batch_points[24, 16] == batch_points[24, 0]
        assert batch_points[23, 16] == {s: batch_points[24, 16][s] for s in range(sigma, sigma + 23)}
        n = (1 << p) - 1
        last_sigma = sigma + 23
        _, x, z = edwards_stage1(n, last_sigma, b1)
        assert batch_points[24, 16][last_sigma] == x * pow(z, -1, n) % n
        print("PASS Edwards fixed wide forward/inverse, 23/24-curve dispatch and Graph/direct", flush=True)

    if args.edwards_naf_only or args.edwards_layout_only:
        b1, sigma = 20, 26
        # All layouts evaluate the same points. The full tile and a split
        # outer plan independently exercise the unfused path.
        p = 65521
        n = (1 << p) - 1
        reference = None
        for length, tile, outer, graph, batch, fused in (
            (4096, 12, 4, 16, 8, False), (4096, 11, 4, 16, 8, True),
            (8192, 11, 4, 0, 8, True), (8192, 10, 4, 16, 8, True),
            (8192, 10, 1, 16, 8, False),
            (32768, 12, 4, 16, 8, True), (32768, 12, 4, 16, 7, True), (32768, 12, 1, 16, 8, False),
        ):
            work, cmd = fixture(f"packed_outer_{length}_{tile}_{outer}_{batch}", model="ed",
                                extra=f'edwards_naf_window_bits = 6\nntt_convolution = "weighted"\n'
                                      f'ntt_length = {length}\nntt_tile = {tile}\n'
                                      f'ntt_outer_radix_limit = {outer}\nntt_window_bits = {graph}\n')
            call, data = direct(work, cmd, p, b1, sigma, batch)
            log = run(work, call, text=data)
            [flow] = re.findall(r"stage1_ntt_plan:.*\bdataflow=(\d+)", log)
            assert bool(int(flow) & PACKED_WEIGHTED_OUTER) == fused, log
            assert bool(int(flow) & DICTIONARY_PRODUCT_TILE) == (fused and length == 32768 and batch >= 8), log
            points = saved_points(work / "out.save", p, b1, True)
            assert set(points) == set(range(sigma, sigma + batch))
            if reference is None:
                reference = points
            assert points == {seed: reference[seed] for seed in points}
        _, x, z = edwards_stage1(n, sigma, b1)
        assert reference[sigma] == x * pow(z, -1, n) % n
        print("PASS weighted pack with one, two and three outer layers", flush=True)

        offset_points = {}
        for batch in (7, 8):
            work, cmd = fixture(f"weighted_offsets_5120_{batch}", model="ed",
                                extra='edwards_naf_window_bits = 6\nntt_convolution = "weighted"\nntt_length = 5120\n')
            call, data = direct(work, cmd, 106531, 16, 26, batch)
            log = run(work, call, text=data)
            [flow] = re.findall(r"stage1_ntt_plan:.*\bdataflow=(\d+)", log)
            assert bool(int(flow) & FIXED_CARRY_OFFSETS) == (batch == 8), log
            offset_points[batch] = saved_points(work / "out.save", 106531, 16, True)
            assert set(offset_points[batch]) == set(range(26, 26 + batch))
        assert all(offset_points[8][seed] == point for seed, point in offset_points[7].items())
        modulus = (1 << 106531) - 1
        _, x, z = edwards_stage1(modulus, 33, 16)
        assert offset_points[8][33] == x * pow(z, -1, modulus) % modulus

        default_points = None
        for mode, flags, length, upper in (
            ("default", "", 2560, 13695445919225353215),
            ("disabled", 'ntt_convolution = "weighted"\nntt_tight_weighted_bound = false\n',
             4096, 2 * 4096 * (2**16 - 1)**2),
        ):
            work = out / f"edwards_tight_bound_{mode}"
            work.mkdir()
            cfg = work / "ecm.toml"
            cfg.write_text('config_version = 4\n[shared]\nlog_file = "screen.log"\n'
                           '[stage1]\nparam = "e"\ntarget = "gpu"\ngpu_algorithm = "ntt"\n'
                           f'stage1_gpu_device = {args.device}\nedwards_naf_window_bits = 6\nhandoff_mode = "off"\n' +
                           flags, encoding="utf-8")
            call, data = direct(work, [str(exe), "--config", str(cfg)], 65521, 20, 26, 1)
            log = run(work, call, text=data)
            [plan] = ntt_executions(log)
            assert plan == ntt_executions((work / "screen.log").read_text(encoding="utf-8"))[0]
            assert "stage1_ntt_runtime_tune: p=65521 batch=1-1" in log
            columns, *values = ntt_matrix_lengths(tomllib.loads((work / "tune.toml").read_text(encoding="utf-8"))["ntt"]["matrix"])
            rows = [dict(zip(columns,row)) for row in values]
            fine = [r for r in rows if (r.get("quality") == "fine" or r.get("sample_phase") == 2) and r["naf_window"] == 6 and r["batch"] == 1]
            if mode == "default":
                assert "stage1_ntt_selection: source=tune" in log
                assert any(r["length"] == 2560 and r["naf_window"] == 6 for r in rows)
                winner = max(fine, key=lambda r: r["iter_per_s"])
                assert int(plan["ntt_length"]) == winner["length"]
                assert int(plan["ntt_bpw"]) == winner["bpw"]
                assert plan["ntt_type"] == winner["ntt_type"].removeprefix("stage1_")
                if winner["length"] == length:
                    assert int(plan["ntt_u"]) == upper
            else:
                assert plan["ntt_type"] == "weighted" and int(plan["ntt_length"]) == length
                assert int(plan["ntt_u"]) == upper
                assert {r["length"] for r in fine} == {length}
            digits = int(plan["ntt_digits"])
            assert plan["ntt_bpw_avg"] == f"{65521 / digits:.6f}"
            assert plan["ntt_bpw"] == plan["ntt_bpw_max"] == str((65521 + digits - 1) // digits)
            assert int(plan["ntt_q"]) == 2**64 - 2**32 + 1
            points = saved_points(work / "out.save", 65521, 20, True)
            if default_points is None:
                default_points = points
            else:
                assert points == default_points
        print("PASS default native auto bound, opt-out, save equality, and mirrored bpw/U/q logging", flush=True)

        work, cmd = fixture("edwards_dictionary_factor", extra="edwards_naf_window_bits = 6\n", model="ed")
        call, data = direct(work, cmd, 55, 64, 5, 1)
        log = run(work, call, text=data)
        assert saved_points(work / "out.save", 55, 64, True) == {5: 881}
        assert "factor[0]=881" in log
        if args.edwards_dictionary == "gpu":
            assert "backend=gpu" in log
        work, cmd = fixture("edwards_dictionary_budget", extra="edwards_naf_window_bits = 12\nnaf_memory_mb = 1\n", model="ed")
        call, data = direct(work, cmd, 4253, 40, 26, 2)
        assert "dictionary exceeds" in run(work, call, text=data, ok=False)
        budget_save = work / "out.save"
        assert not budget_save.exists() or budget_save.stat().st_size == 0

        # With the same 2560-point layout, 2U fits only for the first
        # exponent. The three-field table is the only one that fits 2 MB.
        for exponent, fields in ((64553, 3), (65521, 4)):
            for builder in ("host", "gpu"):
                extra = ('edwards_naf_window_bits = 6\nntt_convolution = "weighted"\n'
                         'ntt_length = 2560\nnaf_memory_mb = 2\n')
                work, cmd = fixture(f"mixed_{exponent}_{builder}", model="ed", extra=extra)
                call, data = direct(work, cmd, exponent, 64, 26, 2)
                log = run(work, call, text=data, env_override=dict(env, ECM_EDWARDS_NTT_DICTIONARY=builder))
                if fields == 4:
                    assert "EDWARDS_MIXED_3=1" not in log and log.count("ntt_batch=1 ") == 2, log
                    assert log.count("dictionary_spectra_bytes=1310720 dictionary_workspace_bytes=0") == 2
                else:
                    assert "EDWARDS_MIXED_3=1" in log and log.count("ntt_batch=2 ") == 1, log
                    assert "dictionary_spectra_bytes=1966080 dictionary_workspace_bytes=0" in log
                result = saved_points(work / "out.save", exponent, 64, True)
                if builder == "host":
                    mixed_reference = result
                    modulus = (1 << exponent) - 1
                    _, x, z = edwards_stage1(modulus, 26, 64)
                    assert result[26] == x * pow(z, -1, modulus) % modulus
                assert result == mixed_reference and set(result) == {26,27}
        print("PASS mixed addition 2U admission, tight budget and signed endpoint", flush=True)

        # The projective triples fit in the final 4-field table at w6.
        # Keep a second case with a small table that still needs separate scratch.
        automatic = {key: val for key, val in env.items() if key != "ECM_EDWARDS_NTT_DICTIONARY"}
        reference = None
        for threshold, backend in (("auto", "host"), (8192, "host"), (8191, "gpu"), (1, "gpu")):
            value = '"auto"' if threshold == "auto" else threshold
            work, cmd = fixture(f"naf_threshold_{threshold}", model="ed",
                                extra=f"edwards_naf_window_bits = 6\nntt_naf_gpu_min_bits = {value}\n")
            call, data = direct(work, cmd, 8191, 20, 26, 1)
            log = run(work, call, text=data, env_override=automatic)
            assert f"backend={backend} root_inverse_ms=" in log
            points = saved_points(work / "out.save", 8191, 20, True)
            assert set(points) == {26} and (reference is None or reference == points)
            reference = points
        dictionary_config = 'edwards_naf_window_bits = 6\nntt_convolution = "weighted"\nntt_length = 2560\n'
        for limit in (0, 3):
            work, cmd = fixture(f"overlay_{limit}mb", model="ed",
                                extra=dictionary_config + f"naf_memory_mb = {limit}\n")
            call, data = direct(work, cmd, 65521, 20, 26, 2)
            log = run(work, call, text=data, env_override=dict(automatic, ECM_EDWARDS_NTT_DICTIONARY="gpu"))
            assert "backend=gpu root_inverse_ms=" in log
            assert "dictionary_spectra_bytes=2621440 dictionary_workspace_bytes=0" in log
            overlay_points = saved_points(work / "out.save", 65521, 20, True)
            assert set(overlay_points) == {26,27} and overlay_points[26] == default_points[26]
            if not limit:
                unlimited = overlay_points
            assert unlimited == overlay_points

        dictionary_config = dictionary_config.replace("bits = 6", "bits = 3")
        expected = None
        for limit, builder, workspace in ((0, "gpu", 393216), (1, "host", 0)):
            work, cmd = fixture(f"edwards_auto_dictionary_{limit}mb", model="ed",
                                extra=dictionary_config + f"naf_memory_mb = {limit}\n")
            call, data = direct(work, cmd, 65521, 20, 26, 6)
            log = run(work, call, text=data, env_override=automatic)
            assert re.findall(r"stage1_ntt_edwards_dictionary: [^\r\n]*\bbackend=(\w+)", log) == [builder]
            assert f"dictionary_spectra_bytes=983040 dictionary_workspace_bytes={workspace}" in log
            assert ("GPU dictionary workspace exceeds the VRAM budget, building on the host" in log) == bool(limit)
            points = saved_points(work / "out.save", 65521, 20, True)
            assert set(points) == set(range(26,32))
            if expected is None:
                expected = points
            else:
                assert points == expected
        # At w4 the three-field table fits 2 MB but needs separate scratch.
        # Eight GPU seeds fit 1 MiB of host memory. The fallback table does not.
        limited = dict(automatic, ECM_EDWARDS_NTT_HOST_LIMIT_MIB="1")
        for limit in (0, 2):
            work, cmd = fixture(f"naf_host_limit_{limit}", model="ed",
                                extra=dictionary_config.replace("bits = 3", "bits = 4") + f"naf_memory_mb = {limit}\n")
            call, data = direct(work, cmd, 64553, 20, 26, 8)
            log = run(work, call, text=data, ok=not limit, env_override=limited)
            if limit:
                assert "host fallback exceeds available host memory" in log
                assert not (work / "out.save").exists() or not (work / "out.save").stat().st_size
            else:
                assert "dictionary_spectra_bytes=1966080 dictionary_workspace_bytes=1033216" in log
                assert set(saved_points(work / "out.save", 64553, 20, True)) == set(range(26, 34))
        work, cmd = fixture("edwards_forced_gpu_dictionary_1mb", model="ed",
                            extra=dictionary_config + "naf_memory_mb = 1\n")
        call, data = direct(work, cmd, 65521, 20, 26, 6)
        log = run(work, call, text=data, ok=False,
                  env_override=dict(automatic, ECM_EDWARDS_NTT_DICTIONARY="gpu"))
        assert "dictionary exceeds its VRAM budget" in log
        budget_save = work / "out.save"
        assert not budget_save.exists() or budget_save.stat().st_size == 0
        print("PASS Edwards NTT table reuse and independent small-window fallback", flush=True)

        class Security(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("descriptor", wintypes.LPVOID),
                        ("inherit", wintypes.BOOL)]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateEventW.argtypes = [ctypes.POINTER(Security), wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        kernel.CreateEventW.restype = wintypes.HANDLE
        kernel.SetEvent.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]

        p, b1, sigma, curves = 63487, 4096, 26, 1
        ref, ref_cmd = fixture("edwards_naf_resume_reference", model="ed")
        call, data = direct(ref, ref_cmd, p, b1, sigma, curves)
        run(ref, call, text=data)
        reference = saved_points(ref / "out.save", p, b1, True)

        for old, new in ((6, 8), (6, 0), (0, 6)):
            extra = (f"edwards_naf_window_bits = {old}\nsigma = {sigma}\nntt_window_bits = 4\n"
                     'handoff_mode = "ecm-elf"\n')
            work, cmd = fixture(f"edwards_naf_resume_{old}_to_{new}", extra=extra, model="ed")
            config = work / "ecm.toml"
            save = work / f"e_m{p}_{b1}.save"
            todo = work / "worktodo.txt"
            row = f'ECMSTAGE1=1,2,{p},-1,"{save.as_posix()}",{10*b1},0,{curves}\n'
            todo.write_text(row, encoding="ascii")
            checkpoint = work / f".e_s1_m{p}_{b1}.ckpt"
            magic, cursor_offset = (b"ECMNTTE1", 16) if old else (b"ECMNTTS1", 12)
            attributes = Security(ctypes.sizeof(Security), None, True)
            event = kernel.CreateEventW(ctypes.byref(attributes), True, False, None)
            assert event
            with (work / "stop.log").open("wb") as log:
                process = subprocess.Popen(cmd + ["--stage1-stop-handle", str(event)], cwd=work,
                                           stdout=log, stderr=log, close_fds=False, env=env,
                                           creationflags=subprocess.CREATE_NO_WINDOW)
                try:
                    wait_for_ntt_snapshot(process, checkpoint, magic, cursor_offset)
                    assert kernel.SetEvent(event) and process.wait(timeout=30) != 0
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
                    kernel.CloseHandle(event)
            assert todo.read_text() == row and (not save.exists() or not save.stat().st_size)
            saved_sigmas, payload = ntt_inflight(checkpoint)
            assert saved_sigmas == [sigma] and payload.startswith(magic)
            count, = struct.unpack_from("<I", payload, 8)
            cursor, active = struct.unpack_from("<II", payload, cursor_offset)
            assert 0 < cursor < count and active == (1 << curves) - 1
            if old:
                assert struct.unpack_from("<I", payload, 12)[0] == old

            revised = config.read_text().replace(f"edwards_naf_window_bits = {old}", f"edwards_naf_window_bits = {new}")
            if new == 8:
                # Resume with deferred pack and frequency fusion just below 4U=q.
                revised = revised.replace('ntt_convolution = "linear"', 'ntt_convolution = "weighted"') + "ntt_length = 2560\n"
            config.write_text(revised)
            resumed = run(work, cmd, "resume")
            [record] = ntt_executions(resumed)
            assert record["ntt_resume"] == str(cursor) and record["naf"] == str(old), resumed
            assert record["chain"] == ("naf" if old else "x-only"), resumed
            assert f"stage1_ntt_naf_resume: saved_window={old} configured_window={new} cursor={cursor}" in resumed
            if new == 8:
                assert record["ntt_type"] == "weighted" and record["ntt_length"] == "2560", resumed
                [dataflow] = re.findall(r"stage1_ntt_plan:.*\bdataflow=(\d+)", resumed)
                expected_dataflow = DEFERRED_PACK | EDWARDS_2XY_FREQUENCY
                assert int(dataflow) & expected_dataflow == expected_dataflow, resumed
            assert todo.read_text().lstrip().startswith("ECMSTAGE2=") and not checkpoint.exists()
            assert saved_points(save, p, b1, True) == reference
            print(f"PASS Edwards NTT resume {old} -> {new} at {cursor}/{count} with matching save", flush=True)
        return

    work, cmd = fixture("graph", '"NtT"', "ntt_tile = 8\nntt_outer_radix_limit = 2\n")
    call, data = direct(work, cmd, 4003, 128, 4294967311, 4, "--lcm", "12")
    log = run(work, call, text=data)
    mirror = (work / "screen.log").read_text(encoding="utf-8")
    assert "length=512" in log and "forward_layers=1+8" in log and "inverse_layers=8+1" in log
    assert "convolution=linear curve=mont0 dataflow=517" in log
    assert "inverse_tile_threads=128 inverse_tile_smem_bytes=2048" in log
    assert "stage1_ntt_plan:" in mirror and "stage1_ntt_timing:" in mirror
    [execution] = ntt_executions(log)
    assert execution == ntt_executions(mirror)[0] and log.index("Stage1 execution:") < log.index("stage1_ntt_plan:")
    assert execution["ntt_bits"] == "4003" and execution["ntt_type"] == "linear"
    assert execution["ntt_length"] == "512" and execution["naf"] == "0"
    assert execution["ntt_forward_pass_bits"] == "1+8" and execution["ntt_inverse_pass_bits"] == "8+1"
    assert execution["ntt_shape"] == "0:2x256:0" and execution["chain"] == "ladder"
    assert execution["ntt_graph_bits"] == "16" and "ntt_max_radix_bits" not in execution
    n = (1 << 4003) - 1
    assert saved_points(work / "out.save", 4003, 128) == {
        s: stage1(s, 128, n, torsion=12)["x"] for s in range(4294967311, 4294967315)}
    print("PASS mixed-case algorithm, explicit plan, Graph, log mirror and 64-bit sigma", flush=True)

    work, cmd = fixture("direct", "1", "ntt_window_bits = 0\nntt_bits_per_word = 27\nntt_length = 1024\n")
    cmd.remove("--ntt-diagnostics")
    call, data = direct(work, cmd, 4003, 32, 26, 2, "--gpu-algorithm", "2")
    log = run(work, call, text=data)
    assert "length=1024 bpw=27" in log and "graph_bits=0" in log
    assert re.search(r"stage1_ntt_plan:[^\r\n]+pipeline=\S+", log) and "dataflow=" not in log
    expected = {s: stage1(s, 32, n)["x"] for s in (26, 27)}
    assert saved_points(work / "out.save", 4003, 32) == expected
    cgbn, cgbn_cmd = fixture("cgbn", '"CgBn"')
    call, data = direct(cgbn, cgbn_cmd, 4003, 32, 26, 2)
    assert "stage1_ntt_plan:" not in run(cgbn, call, text=data)
    assert saved_points(cgbn / "out.save", 4003, 32) == expected
    print("PASS numeric CLI override, direct launch, custom packing, CGBN comparison", flush=True)

    for name, rule, use_ntt in (
        ("policy_upper_bound", '"ntt[:4003], cgbn[]"', False),
        ("policy_lower_bound", '"NTT[ 4003 : ], cgbn[]"', True),
    ):
        work, cmd = fixture(name, rule)
        call, data = direct(work, cmd, 4003, 32, 26, 2)
        assert bool(ntt_executions(run(work, call, text=data))) == use_ntt
        assert saved_points(work / "out.save", 4003, 32) == expected
    work, cmd = fixture("policy_no_eligible_route", '"ntt[:4003]"')
    call, data = direct(work, cmd, 4003, 32, 26, 2)
    assert "gpu_algorithm policy has no eligible backend for 4003 bits" in run(work, call, text=data, ok=False)
    assert not (work / "out.save").exists()
    work, cmd = fixture("policy_ineligible_ntt", '"ntt[], cgbn[]"')
    call, _ = direct(work, cmd, 127, 32, 26, 2)
    cofactor = (1 << 127) - 3
    assert not ntt_executions(run(work, call, text=str(cofactor) + "\n"))
    assert (work / "out.save").exists()
    print("PASS GPU policy bounds, strict exhaustion and full-Mersenne admission", flush=True)

    work, cmd = fixture("weighted_direct", extra='ntt_convolution = "WeIgHtEd"\nntt_window_bits = 0\n')
    call, data = direct(work, cmd, 4003, 32, 26, 2)
    log = run(work, call, text=data)
    assert "length=256 bpw=16" in log and "convolution=weighted" in log and "graph_bits=0" in log
    [execution] = ntt_executions(log)
    assert execution["ntt_type"] == "weighted" and execution["ntt_length"] == "256" and execution["ntt_bpw"] == "16"
    assert "convolution=weighted curve=mont0 dataflow=543" in log  # One tile, with cached carry.
    assert saved_points(work / "out.save", 4003, 32) == expected
    print("PASS weighted direct launch against independent Python", flush=True)

    for p, length, mode, curves, threads, shared in (
        (127, 8, "weighted", 24, 32, 64),
        (521, 64, "linear", 16, 512, 512),
        (521, 64, "linear", 24, 32, 0),
    ):
        work, cmd = fixture(f"forward_tile_{p}_{curves}", extra=f'ntt_convolution = "{mode}"\nntt_length = {length}\n')
        call, data = direct(work, cmd, p, 20, 26, curves)
        log = run(work, call, text=data)
        assert re.search(rf"\btile_threads={threads} tile_smem_bytes={shared}\b", log)
        modulus = (1 << p) - 1
        assert saved_points(work / "out.save", p, 20) == {
            seed: stage1(seed, 20, modulus)["x"] for seed in range(26, 26 + curves)}
    print("PASS packed forward fusion and block sizing against independent Python", flush=True)

    p, b1, sigma = 131071, 20, 26
    wide_n = (1 << p) - 1
    for model, curves, dataflow in (("mont", 2, 1575 | PACKED_WEIGHTED_OUTER), ("ed", 1, 1639)):
        work, cmd = fixture(f"wide_segments_{model}", extra='ntt_convolution = "weighted"\n'
                            'ntt_length = 8192\nntt_tile = 12\n', model=model)
        call, data = direct(work, cmd, p, b1, sigma, curves)
        log = run(work, call, text=data)
        curve = "edwards" if model == "ed" else "mont0"
        assert f"curve={curve} dataflow={dataflow}" in log
        if model == "ed":
            _, x, z = edwards_stage1(wide_n, sigma, b1)
            wide_expected = {sigma: x * pow(z, -1, wide_n) % wide_n}
        else:
            wide_expected = {seed: stage1(seed, b1, wide_n)["x"] for seed in range(sigma, sigma + curves)}
        assert saved_points(work / "out.save", p, b1, edwards=model == "ed") == wide_expected
    print("PASS wide segmented carry and deferred pack against independent Python", flush=True)

    for extended_p, linear_length, weighted_lengths in (
        (900001, 131072, (40960, 65536)),
        (1048573, 131072, (65536,)),
        (5000011, 524288, (262144,)),
    ):
        lengths = (linear_length, *weighted_lengths)
        extended_points = None
        for length in lengths:
            mode, naf = ("linear", 0) if length == linear_length else ("weighted", 6)
            extra = (f'ntt_convolution = "{mode}"\nntt_length = {length}\n'
                     f'edwards_naf_window_bits = {naf}\n')
            work, cmd = fixture(f"edwards_wide_{extended_p}_{length}", extra=extra, model="ed")
            call, data = direct(work, cmd, extended_p, 7, sigma, 1)
            [plan] = ntt_executions(run(work, call, text=data))
            assert (plan["ntt_bits"], plan["ntt_length"], plan["naf"]) == (str(extended_p), str(length), str(naf))
            points = saved_points(work / "out.save", extended_p, 7, edwards=True)
            assert set(points) == {sigma}
            if extended_points is None:
                extended_points = points
            else:
                assert points == extended_points
        print(f"PASS wide Edwards x-only and NAF save p={extended_p}, lengths={lengths}", flush=True)

    for mode, length in (("linear", 8), ("weighted", 4)):
        work, cmd = fixture(f"factors_{mode}", extra=f'ntt_convolution = "{mode}"\n')
        call, data = direct(work, cmd, 65, 40, 30, 2)
        log = run(work, call, text=data)
        assert f"p=65 curves=1 length={length}" in log and f"convolution={mode}" in log
        assert re.findall(r"factor\[\d+\]=(\d+) curve=\d+ sigma=(\d+)", log) == [
            ("253921", "30"), ("31", "31")]
        assert saved_points(work / "out.save", 65, 40) == {30: 253921, 31: 31}
        submission = [json.loads(row) for row in (work / "results.json.txt").read_text().splitlines()]
        assert len(submission) == 2 and all(row["status"] == "F" and row["curves"] == 1 and
                                            "checksum" in row for row in submission)
    print("PASS endpoint and construction factors, submission records", flush=True)

    for name, extra, data, curves, reason in (
        ("cofactor", "", "2^65-3\n", 1, "full 2^p-1"),
        ("undersized_transform", "ntt_length = 8\n", "2^4003-1\n", 1, "covering 2*digits+1"),
        ("unsafe_digits", "ntt_bits_per_word = 31\n", "2^4003-1\n", 1, "coefficient bound"),
        ("unsafe_weighted", 'ntt_convolution = "weighted"\nntt_length = 2\n',
         "2^4003-1\n", 1, "unsafe weighted NTT length"),
        ("unsafe_radix5", 'ntt_convolution = "weighted"\nntt_length = 2560\n',
         "2^64001-1\n", 1, "unsafe weighted NTT length"),
        ("pm1_only_radix5", 'ntt_convolution = "weighted"\nntt_length = 327680\n',
         "2^4003-1\n", 1, "unsafe weighted NTT length"),
        ("exponent_over_limit", "", "2^5242881-1\n", 1, "5242880"),
        ("linear_radix5", 'ntt_length = 2560\n', "2^4003-1\n", 1, "power of two"),
        ("too_many_passes", "ntt_length = 65536\nntt_tile = 1\nntt_outer_radix_limit = 1\n",
         "2^4003-1\n", 1, "more than eight outer passes"),
    ):
        work, cmd = fixture(name, extra=extra)
        call, _ = direct(work, cmd, 65, 20, 26, curves)
        assert reason in run(work, call, text=data, ok=False)
        assert not (work / "out.save").exists()
    print("PASS unsupported route and unsafe-plan rejection", flush=True)

    for length in (5, 10, 20, 40, 80, 160, 320, 640, 1280):
        work, cmd = fixture(f"retired_radix5_{length}", extra=f'ntt_convolution = "weighted"\nntt_length = {length}\n')
        call, data = direct(work, cmd, 4003, 20, 26, 1)
        assert "outside the supported domain" in run(work, call, text=data, ok=False)

    work, cmd = fixture("mont_radix5", extra='ntt_convolution = "weighted"\nntt_length = 2560\n')
    call, data = direct(work, cmd, 4003, 32, 26, 2)
    log = run(work, call, text=data)
    assert "length=2560" in log and "forward_layers=r5+9 inverse_layers=9+r5" in log
    assert "convolution=weighted curve=mont0 dataflow=1943" in log  # PFA with fused forward and inverse tiles.
    assert saved_points(work / "out.save", 4003, 32) == expected

    for p, length, curves, flow in ((58631, 2560, 1, 6119), (106501, 5120, 1, 6119), (106501, 5120, 4, 2023)):
        work, cmd = fixture(f"mixed_segments_{p}_{curves}", extra=f'ntt_convolution = "weighted"\nntt_length = {length}\n')
        call, data = direct(work, cmd, p, 20, 26, curves)
        log = run(work, call, text=data)
        assert f"convolution=weighted curve=mont0 dataflow={flow}" in log
        modulus = (1 << p) - 1
        assert saved_points(work / "out.save", p, 20) == {
            seed: stage1(seed, 20, modulus)["x"] for seed in range(26, 26 + curves)}
    print("PASS mixed fused and early segmented carry against independent Python", flush=True)

    for mode, p, length, threads in (
        ("linear", 61, 8, 8),
        ("weighted", 61, 2, 2),
        ("weighted", 521, 32, 32),
    ):
        curves, b1, sigma = 65, 20, 26
        work, cmd = fixture(f"short_inverse_{mode}_{p}",
                            extra=f'ntt_convolution = "{mode}"\nntt_length = {length}\n', model="ed")
        call, data = direct(work, cmd, p, b1, sigma, curves)
        log = run(work, call, text=data)
        assert f"inverse_tile_threads={threads} inverse_tile_smem_bytes=0" in log
        assert int(re.search(r"\bdataflow=(\d+)", log)[1]) & 8192
        n = (1 << p) - 1
        expected = {}
        for seed in range(sigma, sigma + curves):
            _, x, z = edwards_stage1(n, seed, b1)
            expected[seed] = x * pow(z, -1, n) % n
        assert saved_points(work / "out.save", p, b1, edwards=True) == expected
    print("PASS short inverse tiles with a partial batch at the end of the grid", flush=True)

    p, b1, sigma, curves = 4423, 32, 26, 128
    n = (1 << p) - 1
    expected = {}
    for seed in range(sigma, sigma + curves):
        _, x, z = edwards_stage1(n, seed, b1)
        expected[seed] = x * pow(z, -1, n) % n
    for mode in ("linear", "weighted", "radix5", "auto", "cgbn"):
        if mode == "radix5":
            extra = 'ntt_convolution = "weighted"\nntt_length = 2560\n'
        else:
            extra = f'ntt_convolution = "{mode}"\n' if mode != "cgbn" else ""
        work, cmd = fixture(f"edwards_{mode}", "1" if mode == "cgbn" else "2",
                            extra=extra, model="ed", runtime_tune=(mode == "auto"))
        call, data = direct(work, cmd, p, b1, sigma, curves)
        log = run(work, call, text=data)
        if mode == "auto":
            assert "stage1_ntt_selection:" in log and "curve=edwards" in log
        elif mode == "radix5":
            assert "length=2560" in log and "forward_layers=r5+9 inverse_layers=9+r5" in log
        elif mode != "cgbn":
            assert f"convolution={mode} curve=edwards" in log
        assert saved_points(work / "out.save", p, b1, edwards=True) == expected
    print("PASS Edwards linear, weighted, radix-5, auto and CGBN agree with independent 48LCM reference", flush=True)

    work, cmd = fixture("edwards_factor", model="ed")
    call, data = direct(work, cmd, 65, 8, 9, 1)
    log = run(work, call, text=data)
    assert "factor[0]=31" in log and saved_points(work / "out.save", 65, 8, edwards=True) == {9: 31}
    submission = [json.loads(row) for row in (work / "results.json.txt").read_text().splitlines()]
    assert any(row["status"] == "F" and row["curves"] == 1 and "Edwards" in row for row in submission)

    work, cmd = fixture("edwards_identity", model="ed")
    call, data = direct(work, cmd, 35, 128, 16, 1)
    assert "Edwards identity: sigma=16" in run(work, call, text=data)
    assert saved_points(work / "out.save", 35, 128, edwards=True) == {16: 0}
    assert "; STATUS=IDENTITY;" in (work / "out.save").read_text()
    print("PASS Edwards factor publication and identity without a Stage2 point", flush=True)

    p, b1, sigma = 4423, 32, 26
    n = (1 << p) - 1
    expected = {seed: stage1(seed, b1, n)["x"] for seed in range(sigma, sigma + 128)}
    for curves in (16, 32, 128):
        for mode in ("linear", "weighted"):
            work, cmd = fixture(f"batch_{curves}_{mode}", extra=f'ntt_convolution = "{mode}"\n')
            call, data = direct(work, cmd, p, b1, sigma, curves)
            log = run(work, call, text=data)
            assert f"curves={curves}" in log and f"convolution={mode}" in log
            owned, observed, budget = map(int, re.search(
                r"stage1_ntt_memory: owned_bytes=(\d+) observed_bytes=(\d+) budget_bytes=(\d+)", log).groups())
            assert 0 < owned <= budget and 0 <= observed <= budget
            assert saved_points(work / "out.save", p, b1) == {
                seed: expected[seed] for seed in range(sigma, sigma + curves)}
            print(f"PASS {mode} {curves} curves against Python, owned={owned}, observed={observed}", flush=True)

    for model, curves in (("mont", 16), ("mont", 32), ("ed", 16), ("mont", 65), ("ed", 128)):
        work, cmd = fixture(f"resume_{model}_{curves}", extra="handoff_mode = \"ecm-elf\"\nntt_tile = 8\n", model=model)
        p, b1, sigma = 9689, 4096, 26
        prefix = "e" if model == "ed" else "m0"
        save = work / f"{prefix}_m{p}_{b1}.save"
        row = f'ECMSTAGE1=1,2,{p},-1,"{save.as_posix()}",{10*b1},0,{curves}\n'
        todo = work / "worktodo.txt"
        todo.write_text(row, encoding="ascii")
        config = work / "ecm.toml"
        config.write_text(config.read_text() + f"sigma = {sigma}\n", encoding="utf-8")
        checkpoint = work / f".{prefix}_s1_m{p}_{b1}.ckpt"

        class Security(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("descriptor", wintypes.LPVOID),
                        ("inherit", wintypes.BOOL)]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateEventW.argtypes = [ctypes.POINTER(Security), wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        kernel.CreateEventW.restype = wintypes.HANDLE
        kernel.SetEvent.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        sa = Security(ctypes.sizeof(Security), None, True)
        event = kernel.CreateEventW(ctypes.byref(sa), True, False, None)
        assert event
        with (work / "stop.log").open("wb") as log:
            process = subprocess.Popen(cmd + ["--stage1-stop-handle", str(event)], cwd=work,
                                       stdout=log, stderr=log, close_fds=False,
                                       creationflags=subprocess.CREATE_NO_WINDOW)
            try:
                wait_for_ntt_snapshot(process, checkpoint, b"ECMNTTS", 12)
                assert kernel.SetEvent(event) and process.wait(timeout=30) != 0
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                kernel.CloseHandle(event)
        assert todo.read_text() == row and (not save.exists() or not save.stat().st_size)
        saved_sigmas, payload = ntt_inflight(checkpoint)
        width = len(saved_sigmas)
        assert 0 < width <= curves and saved_sigmas == list(range(sigma, sigma + width))
        magic, count, cursor = struct.unpack_from("<8sII", payload)
        mask = int.from_bytes(payload[16:16 + 4 * ((width + 31) // 32)], "little")
        assert magic == (b"ECMNTTS1" if width <= 32 else b"ECMNTTS2")
        assert 0 < cursor < count and mask == (1 << width) - 1
        config.write_text(config.read_text().replace("ntt_tile = 8", "ntt_tile = 9")
                          .replace('ntt_convolution = "linear"', 'ntt_convolution = "weighted"')
                          + "ntt_window_bits = 32\n" + ("ntt_length = 2560\n" if model == "ed" else ""), encoding="utf-8")
        log = run(work, cmd, "resume")
        assert f"resume={cursor}" in log and "graph_bits=32" in log and "convolution=weighted" in log
        if model == "ed":
            assert "length=2560" in log and "forward_layers=r5+9" in log
        assert "ECMSTAGE2=" in todo.read_text() and not checkpoint.exists()
        ref, ref_cmd = fixture(f"uninterrupted_{model}_{curves}", model=model)
        call, data = direct(ref, ref_cmd, p, b1, sigma, curves)
        run(ref, call, text=data)
        assert saved_points(save, p, b1, model == "ed") == saved_points(ref / "out.save", p, b1, model == "ed")
        print(f"PASS real stop and resume with {curves} curves at bit {cursor}/{count}, linear to weighted, Stage2 handoff", flush=True)


if __name__ == "__main__":
    main()
