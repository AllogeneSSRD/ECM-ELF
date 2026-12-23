"""Exercise Edwards FFT3161 tune, cache-only replay and recipe regeneration."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'test/stage2'))

import argparse
import json
import os
import subprocess
import tempfile
import tomllib

from test_pm1_unified_tune import check_prpll_use_scan
from test_stage1_edwards_prpll import configure, run
from test_stage1_ntt_production import ntt_executions, saved_points
from stage2_tune_tables import normalize_ntt_matrix as ntt_matrix_lengths


def verify_prpll_merge(exe, work, source):
    work.mkdir()
    config = work / "ecm.toml"
    config.write_text("config_version = 4\n", encoding="utf-8")
    empty = work / "empty.toml"
    empty.write_text('[profile]\nformat = 14\nunit = "full_stage2"\n[condition.0]\n', encoding="utf-8")

    def recipes(path):
        profile = tomllib.loads(path.read_text(encoding="utf-8-sig"))
        if "ntt" not in profile:
            return []
        columns, *values = ntt_matrix_lengths(profile["ntt"]["matrix"])
        rows = [dict(zip(columns, row, strict=True)) for row in values]
        result = []
        for row in rows:
            if row["ntt_type"] in (71, 74):
                assert "condition" not in profile and "condition" not in row
                identity = profile["profile"]
                assert identity["format"] == 30
                result.append(((identity["device"], identity["sm"]), {key: value for key, value in row.items()
                                                       if key != "condition" and value != ""}))
        return result

    expected = recipes(source)
    assert expected
    for name, flags in (
        ("merge", ["--tune-merge", source]),
        ("components", ["--tune-merge", empty, "--tune-ntt-profile", source]),
    ):
        target = work / f"{name}.toml"
        log = run([exe, "stage2", "--config", config, "--tune", "ecm", *flags, "--tune-file", target], work, name)
        assert "ecm_tune_merge_complete" in log, log
        assert recipes(target) == expected, log
    print("PASS Stage2 tune merge keeps Edwards PRPLL recipes and their device conditions", flush=True)


def verify_naf_batches(exe, root, device, source, p, b1):
    root.mkdir()
    profile = root / "tune.toml"
    profile.write_bytes(source.read_bytes())

    def setup(name, backend, window):
        case = root / name
        config = configure(case, device, backend, window=window)
        config.write_text(config.read_text().replace('tune_file=""', f'tune_file="{profile.as_posix()}"')
                          + "ntt_max_batch=2\nntt_batch_target_percent=1\n")
        return case, config

    def rows():
        headers, *values = tomllib.loads(profile.read_text())["ntt"]["matrix"]
        decoded = (dict(zip(headers, row, strict=True)) for row in values)
        return {(row["naf_window"], row["batch"]): row for row in decoded
                if row["ntt_type"] == 71 and row["reference_bits"] == p}

    case, config = setup("scan", "prpll-3161", 6)
    log = run([exe, "--config", config, "-tune", f"ntt,exp={p},batch=1-2,repeat=1:1", str(b1)], case)
    assert "stage1_ntt_prpll_recheck:" in log and "stage1_ntt_prpll_naf_batch_scan:" in log
    assert "prpll_use_scan:" not in log, log
    samples = rows()
    assert set(samples) == {(w, batch) for w in (6, 7, 8) for batch in (1, 2)}, samples
    assert len({(row["fft"], row["prpll_uses"], row["prpll_build_kernel"]) for row in samples.values()}) == 1
    for row in samples.values():
        assert abs(row["iter_per_s"] * row["median_ms"] / (1000 * row["timed_steps"]) - 1) < 1e-8
    log = run([exe, "--config", config, "-tune", f"ntt,exp={p},naf=8,batch=2,repeat=1:1", str(b1)],
              case, "explicit")
    assert "stage1_ntt_prpll_recheck:" in log and "naf=8" in log
    assert rows()[8, 1] == samples[8, 1] and set(rows()) == set(samples)

    def execute(name, backend):
        case, config = setup(name, backend, 8)
        log = run([exe, "--config", config, "-gpucurves", "2", "-save", "out.save", str(b1), str(b1)],
                  case, expression=f"2^{p}-1\n")
        if backend == "prpll-3161":
            record, = ntt_executions(log)
            assert record["ntt_type"] == "71" and record["ntt_batch"] == "2", record
        return saved_points(case / "out.save", p, b1, edwards=True)

    reference = execute("gold", "weighted")
    assert len(reference) == 2 and execute("prpll", "prpll-3161") == reference
    print("w6-w8 batches 1-2 share the tuned PRPLL recipe and match both Goldilocks save points", flush=True)


def verify_guarded_batches(exe, root, device, source, p, b1):
    root.mkdir()
    profile = root / "tune.toml"
    profile.write_bytes(source.read_bytes())

    def setup(name, backend):
        case = root / name
        config = configure(case, device, backend, window=6)
        config.write_text(config.read_text().replace('tune_file=""', f'tune_file="{profile.as_posix()}"')
                          + "ntt_max_batch=2\nntt_batch_target_percent=1\n")
        return case, config

    case, config = setup("tune", "auto")
    log = run([exe, "--config", config, "-tune", f"ntt,type=71:74,exp={p},naf=6,batch=1-2,repeat=1:1", str(b1)],
              case, timeout=1200)
    assert "type=74" in log and "stage1_ntt_prpll_best:" in log
    document = tomllib.loads(profile.read_text())
    assert document["profile"]["format"] == 30
    columns, *values = ntt_matrix_lengths(document["ntt"]["matrix"])
    rows = {(row["ntt_type"], row["batch"]): row for row in (dict(zip(columns, r, strict=True)) for r in values)
            if row["ntt_type"] in (71, 74) and row["reference_bits"] == p and row["naf_window"] == 6}
    assert set(rows) == {(71, 1), (71, 2), (74, 1), (74, 2)}, rows
    for (kind, batch), row in rows.items():
        assert row["fft"].startswith("1:" if kind == 71 else "4:")
        assert abs(row["iter_per_s"] * row["median_ms"] / (1000 * row["timed_steps"]) - 1) < 1e-8
        if batch == 2:
            assert row["ntt_memory_bytes"] < 2 * rows[kind, 1]["ntt_memory_bytes"]

    reference = None
    for backend in ("weighted", "prpll-3161", "prpll-323161"):
        case, config = setup(backend, backend)
        log = run([exe, "--config", config, "-gpucurves", "2", "-save", "out.save", str(b1), str(b1)],
                  case, expression=f"2^{p}-1\n")
        points = saved_points(case / "out.save", p, b1, edwards=True)
        if backend == "weighted":
            reference = points
        else:
            kind = 71 if backend == "prpll-3161" else 74
            record, = ntt_executions(log)
            assert (record["ntt_type"], record["ntt_batch"]) == (str(kind), "2")
            assert f"plan={rows[kind, 2]['prpll_build_kernel']}" in log
            assert len(points) == 2 and points == reference
    verify_prpll_merge(exe, root / "merge", profile)
    print("Types 71 and 74 coexist as numeric rows and both replay a two-curve batch", flush=True)


def verify_runtime_batches(exe, root, device, p, b1):
    root.mkdir()
    profile = root / "tune.toml"
    reference = None
    for backend in ("weighted", "prpll-3161", "prpll-323161"):
        kind = {"weighted": 1, "prpll-3161": 71, "prpll-323161": 74}[backend]
        for phase in ("cold", "warm") if kind != 1 else ("reference",):
            case = root / f"{backend}-{phase}"
            config = configure(case, device, backend)
            if kind != 1:
                config.write_text(config.read_text().replace('tune_file=""', f'tune_file="{profile.as_posix()}"')
                                  + "ntt_max_batch=2\nntt_batch_target_percent=1\n")
            save = case / f"e_m{p}_{b1}.save"
            (case / "worktodo.txt").write_text(f'ECMSTAGE1=1,2,{p},-1,"{save.as_posix()}",{b1},0,2\n')
            log = run([exe, "--config", config], case)
            points = saved_points(save, p, b1, edwards=True)
            if kind == 1:
                reference = points
                continue
            assert (f"stage1_ntt_runtime_tune: p={p} naf=6 type={kind}" in log) == (phase == "cold"), log
            record, = ntt_executions(log)
            assert record["ntt_type"] == str(kind) and record["ntt_batch"] == "2", record
            assert len(points) == 2 and points == reference
    columns, *values = tomllib.loads(profile.read_text())["ntt"]["matrix"]
    assert {row[columns.index("ntt_type")] for row in values} == {71, 74}
    print("Cold and warm queues use distinct PRPLL type records and preserve both reference points", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--exp", type=int, default=1310723)
    args = parser.parse_args()
    exe = args.exe.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="prpll-tune-", dir=args.output)).resolve()
    print(root, flush=True)
    os.environ["ECM_PRPLL_KERNEL_CACHE_DIR"] = str(root / "cache")
    profile = root / "tune.toml"
    p, b1 = args.exp, 256

    def shared_case(name, backend):
        case = root / name
        config = configure(case, args.device, backend)
        config.write_text(config.read_text().replace('tune_file=""', f'tune_file="{profile.as_posix()}"'))
        return case, config

    case, config = shared_case("tune", "auto")
    tune = [exe, "--config", config, "-tune", f"ntt,type=71,exp={p},naf=6,batch=1,repeat=1:1", str(b1)]
    log = run(tune, case, timeout=1200)
    assert "stage1_ntt_prpll_length:" in log and "stage1_ntt_prpll_best:" in log and "target_ms=100" in log
    document = tomllib.loads(profile.read_text())
    columns, row = document["ntt"]["matrix"]
    winner = dict(zip(columns, row, strict=True))
    assert winner["benchmark_kind"] == "prpll-native-use-v3"
    check_prpll_use_scan(log, winner["prpll_uses"])
    assert document["profile"]["format"] == 30 and winner["ntt_type"] == 71
    assert winner["reference_bits"] == p and winner["naf_window"] == 6 and winner["batch"] == 1
    assert winner["fft"].startswith("1:") and winner["length"].endswith("K")
    assert winner["prpll_uses"] and len(winner["prpll_build_kernel"]) == 16

    # Reconstruct the UUID-based format 22, including the old type label.
    uuid = subprocess.check_output(["nvidia-smi", "-i", str(args.device), "--query-gpu=uuid",
                                    "--format=csv,noheader"], text=True).strip().removeprefix("GPU-").replace("-", "")
    cells = list(row)
    cells[columns.index("ntt_type")] = "stage1_prpll"
    header = ["condition", *columns]
    profile.write_text(f'[profile]\nformat = 22\nunit = "full_stage2"\n[condition.0]\nuuid_hex = "{uuid}"\n'
                       f'[ntt]\nmatrix = [\n    {json.dumps(header)},\n    {json.dumps([0, *cells])},\n]\n')
    log = run(tune, case, "recheck")
    assert "stage1_ntt_prpll_recheck:" in log and "prpll_use_scan:" not in log
    assert f"Graph {winner['graph_bits']} L2 0" in log
    if winner["graph_bits"]:
        assert f"Graph {winner['graph_bits']} L2 1" in log
    columns, row = tomllib.loads(profile.read_text())["ntt"]["matrix"]
    rechecked = dict(zip(columns, row, strict=True))
    assert rechecked["prpll_build_kernel"] == winner["prpll_build_kernel"]
    assert rechecked["prpll_uses"] == winner["prpll_uses"]
    assert f"graph={rechecked['graph_bits']} l2={rechecked['l2_persist']} " in log

    # A profile produced before the expanded use search needs the new scan.
    profile.write_text(profile.read_text().replace('"prpll-native-use-v3"', '"prpll-native-use-v2"'))
    log = run(tune, case, "upgrade", timeout=1200)
    assert "stage1_ntt_prpll_recheck:" not in log and "prpll_use_scan: axis=load " in log

    forced = [*tune[:-2], tune[-2] + ",force", tune[-1]]
    log = run(forced, case, "force", timeout=1200)
    assert "stage1_ntt_prpll_length:" in log and "stage1_ntt_prpll_best:" in log
    columns, row = tomllib.loads(profile.read_text())["ntt"]["matrix"]
    winner = dict(zip(columns, row, strict=True))
    check_prpll_use_scan(log, winner["prpll_uses"])

    def execute(name, backend, exponent=p):
        case, config = shared_case(name, backend)
        command = [exe, "--config", config, "-gpucurves", "1", "-save", "out.save", str(b1), str(b1)]
        log = run(command, case, expression=f"2^{exponent}-1\n")
        record, = ntt_executions(log)
        if backend == "prpll-3161":
            assert record["ntt_type"] == "71"
            assert f"fft={winner['fft']}" in log
            assert (f"plan={winner['prpll_build_kernel']}" in log) == (exponent == p)
            assert "backend=gpu root_inverse_ms=" in log
        return saved_points(case / "out.save", exponent, b1, edwards=True)

    reference = execute("gold", "weighted")
    assert reference and execute("cache-only", "prpll-3161") == reference
    columns, *rows = tomllib.loads(profile.read_text())["ntt"]["matrix"]
    mixed = {row[columns.index("ntt_type")]: dict(zip(columns, row, strict=True)) for row in rows}
    assert 1 in mixed and mixed[71]["prpll_build_kernel"] == winner["prpll_build_kernel"]
    verify_prpll_merge(exe, root / "merge", profile)
    verify_naf_batches(exe, root / "naf-batches", args.device, profile, p, b1)
    verify_guarded_batches(exe, root / "guarded-batches", args.device, profile, p, b1)
    verify_runtime_batches(exe, root / "runtime-batches", args.device, p, b1)
    os.environ["ECM_PRPLL_KERNEL_CACHE_DIR"] = str(root / "regenerated")
    assert execute("regenerate", "prpll-3161") == reference
    regenerated = root / "regenerated/prpll-plans" / winner["prpll_build_kernel"]
    assert (regenerated / "plan.txt").read_text().startswith("ECM_PRPLL_PLAN_V4\n")
    assert (regenerated / "recipe.dat").read_bytes().startswith(b"ECM PRPLL native Edwards replay v2\n")
    assert (regenerated / "uses.txt").read_text().strip() == winner["prpll_uses"]
    neighboring = execute("neighbor-gold", "weighted", p + 8)
    assert neighboring and execute("neighbor-prpll", "prpll-3161", p + 8) == neighboring
    print(f"M{p}: tuned recipe rechecked, reused from cache, and rebuilt natively with its tuned -use values", flush=True)


if __name__ == "__main__":
    main()
