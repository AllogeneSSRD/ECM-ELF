"""Verify the shared P-1 coarse shortlist and PRPLL production dispatch."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tomllib

from test_pm1_stage1_crt import endpoint, run, setup
from test_pm1_stage1_queue import prime95_name

sys.path.append(str(Path(__file__).resolve().parents[2] / "tools/bench"))
from run_prpll_m31m61_probe import parse_uses, use_text


def tune(exe, case, p, default_time=False, log_name="tune.log", backend=None):
    grid = f"pm1,exp={p},batch=1,repeat=1:2"
    if backend is not None:
        grid += f",type={backend}"
    if not default_time:
        grid += ",time=0.1"
    result = subprocess.run([exe, "--config", case / "ecm.toml", "-tune",
                             grid, "4096"],
                            cwd=case, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=1200)
    (case / log_name).write_bytes(result.stdout)
    log = result.stdout.decode(errors="replace")
    assert not result.returncode, log
    return log


def configured(root, name, device, p, b1, backend):
    case, line = setup(root, name, device, p, b1, backend)
    cfg = case / "ecm.toml"
    profile = case / "tune.toml"
    cfg.write_text(cfg.read_text().replace('tune_file=""', f'tune_file={json.dumps(profile.as_posix())}'))
    return case, line, profile


def check_prpll_batches(exe, root, device):
    b1 = 64
    uuid = subprocess.check_output(["nvidia-smi", "-i", str(device), "--query-gpu=uuid",
                                    "--format=csv,noheader"], text=True).strip().removeprefix("GPU-").replace("-", "")
    for backend in (71, 74):
        length = 131072 if backend == 71 else 262144
        size = f"{length // 1024}K"
        p = 22 * length - 1
        # The forced 256K measurement can use 128K at the reference width. The production tasks need 256K.
        exponents = (1310723, 1310741, 1310759) if backend == 71 else (8650027, 8650039, 8650051)
        case, _, profile = configured(root, f"batch-{backend}", device, p, b1, backend)
        config = case / "ecm.toml"
        config.write_text(config.read_text().replace("ntt_length=0", f"ntt_length={length}")
                          + "\n[worker.1]\nntt_max_batch_pm1=3\n")
        # Start with a format-26 recipe to exercise upgrading a single-task profile.
        row = dict(condition=0, ntt_type=backend, pm1_type=backend, length=size,
                   reference_bits=p, max_exp=4456448 if backend==71 else 13398180,
                   batch=1, b1=b1, prpll_build_kernel="fixture", graph_bits=4, l2_persist=0,
                   iter_per_s=1, peak_bytes=64*1024*1024, prpll_uses="INPLACE=1",
                   fft=f"{1 if backend==71 else 4}:256:{length // 131072}:256:202", benchmark_kind="prpll-native-use-v3")

        def write_profile(version, matrix):
            cells = "".join(f"    {json.dumps(values)},\n" for values in matrix)
            profile.write_text(f'[profile]\nformat = {version}\nunit = "full_stage2"\n'
                               f'[condition.0]\nuuid_hex = "{uuid}"\n[pm1.stage1]\n'
                               f'matrix = [\n{cells}]\n', encoding="utf-8")

        write_profile(26, [list(row), list(row.values())])
        for grid in ("1-3", "2-3", "3"):
            if grid == "2-3":
                # Missing batch 2 ties on distance. Batch 3 has a distinct
                # compiled recipe which must survive the multi-batch recheck.
                by_batch = {cells[columns.index("batch")]: cells for cells in rows}
                by_batch[3][columns.index("prpll_uses")] = "INPLACE=1, LOADS=1"
                write_profile(27, [["condition", *columns], [0, *by_batch[1]], [0, *by_batch[3]]])
            result = subprocess.run([exe, "--config", config, "-tune",
                f"pm1,type={backend},length={size},batch={grid},time=0.05,repeat=1:1", str(b1)],
                cwd=case, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
            log = result.stdout.decode(errors="replace")
            (case / f"tune-{grid}.log").write_text(log, encoding="utf-8")
            assert result.returncode == 0 and "pm1_stage1_prpll_recheck:" in log, log
            doc = tomllib.loads(profile.read_text())
            assert doc["profile"]["format"] == 30
            columns, *rows = doc["pm1"]["stage1"]["matrix"]
            assert {r[columns.index("batch")] for r in rows} == {1, 2, 3}, rows
            assert {r[columns.index("reference_bits")] for r in rows} == {p}, rows
            if grid == "2-3":
                assert "pm1_stage1_recipe: batch=2 source_batch=1" in log, log
                assert "pm1_stage1_recipe: batch=3 source_batch=3" in log, log
            if grid != "1-3":
                recipes = {r[columns.index("batch")]: r[columns.index("prpll_uses")] for r in rows}
                assert recipes[1] == recipes[2] and "LOADS=1" in recipes[3] and recipes[3] != recipes[2], recipes

        # Preserve plans and use fixed rates for a deterministic 95% decision.
        for cells in rows:
            record = dict(zip(columns, cells, strict=True))
            batch = record["batch"]
            assert record["ntt_type"] == record["pm1_type"] == backend
            assert math.isclose(record["iter_per_s"], 1000*batch*record["timed_steps"]/record["median_ms"])
            cells[columns.index("iter_per_s")] = 100*batch
            cells[columns.index("median_ms")] = 10*record["timed_steps"]
        assert "condition" not in columns and "condition" not in doc
        write_profile(27, [["condition", *columns], *([0, *cells] for cells in rows)])
        config.write_text(config.read_text().replace(f"ntt_type_pm1={backend}\n", "")
                          .replace(f"ntt_length={length}\n", ""))
        lines = [f"Pminus1=1,2,{q},-1,{b1},{2*b1}" for q in exponents]
        (case / "worktodo.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        log = run(exe, case)
        assert "batch=3 available=3" in log, log
        assert re.search(rf"pm1_stage1_ntt: length={length} .*shape={backend}:", log), log
        verified = re.findall(rf"P-1 verified k=(\d+)/\1 errors=0 M(\d+) B1={b1} lane=[1-3]", log)
        assert {int(q) for _, q in verified} == set(exponents), log
        assert not (case / "worktodo.txt").read_text().strip()
        assert set((case / "prime95/worktodo.add").read_text().splitlines()) == set(lines)
        for q, line in zip(exponents, lines, strict=True):
            ref, ref_line = setup(root, f"exact-{backend}-{q}", device, q, b1, 1)
            ref_config = ref / "ecm.toml"
            ref_config.write_text(ref_config.read_text().replace('tune_file=""', f'tune_file={json.dumps(profile.as_posix())}'))
            ref_log = run(exe, ref)
            assert "shape=1:" in ref_log and "pm1_stage1_prpll_selection" not in ref_log, ref_log
            name = prime95_name(q)
            saved = (case / "prime95" / name).read_bytes()
            assert saved == (case / "pm1" / f"M{q}-B1-{b1}" / name).read_bytes()
            assert hashlib.sha256(saved).hexdigest() == endpoint(ref, q, b1, ref_line)[1], line
        print(f"Type {backend}: format 30 preserves all batches and three distinct exponents match Goldilocks", flush=True)


def check(exe, root, device, screen_exp, prpll_exp):
    case, _, profile = configured(root, "four-types", device, screen_exp, 4096, 1)
    log = tune(exe, case, screen_exp)
    defaults = re.findall(r"pm1_stage1_screen: .*type=(\d+) .*phase=default", log)
    alternatives = re.findall(r"pm1_stage1_screen: .*type=(\d+) .*phase=fft", log)
    assert set(defaults) == {"0", "1", "71", "74"} and {"71", "74"} <= set(alternatives), log
    eligible, admitted = map(int, re.search(r"pm1_stage1_screen_done: .*eligible=(\d+) admitted=(\d+)", log).groups())
    assert admitted == (eligible + 4) // 5, log
    assert profile.is_file()
    # The large linear plan uses a different reduction from the weighted
    # fused square. Check the complete exponent, including Gerbicz products.
    linear, linear_line = setup(root, "wide-linear", device, screen_exp, 4096, 0)
    weighted, weighted_line = setup(root, "wide-weighted", device, screen_exp, 4096, 1)
    assert "shape=0:" in run(exe, linear)
    run(exe, weighted)
    assert endpoint(linear, screen_exp, 4096, linear_line) == endpoint(weighted, screen_exp, 4096, weighted_line)

    case, line, profile = configured(root, "prpll-winner", device, prpll_exp, 4096, 74)
    log = tune(exe, case, prpll_exp)
    assert "phase=fft" in log and "option=REGCF323161=" in log, log
    doc = tomllib.loads(profile.read_text())
    assert doc["profile"]["format"] == 30
    columns, row = doc["pm1"]["stage1"]["matrix"]
    winner = dict(zip(columns, row, strict=True))
    assert winner["pm1_type"] == 74 and winner["reference_bits"] == prpll_exp and winner["batch"] == 1
    _, width, middle, height, _ = map(int, winner["fft"].split(":"))
    assert winner["length"] == f"{2 * width * middle * height // 1024}K"
    log = run(exe, case)
    assert re.search(rf"pm1_stage1_prpll_selection: .*plan={re.escape(winner['prpll_build_kernel'])} "
                     rf"graph={winner['graph_bits']} l2={winner['l2_persist']}", log), log
    reference, reference_line = setup(root, "weighted-reference", device, prpll_exp, 4096, 1)
    run(exe, reference)
    assert endpoint(case, prpll_exp, 4096, line) == endpoint(reference, prpll_exp, 4096, reference_line)

    p, b1 = 127, 31
    case, line = setup(root, "linear-exact", device, p, b1, 0)
    assert "shape=0:" in run(exe, case)
    assert endpoint(case, p, b1, line)[0] == pow(3, 2*p*math.lcm(*range(1, b1+1)), (1 << p)-1)
    print("Four backends screened, FFT alternatives ranked, and tuned PRPLL and linear residues verified", flush=True)


def check_lengths(exe, root, device, cases):
    b1 = 256
    for length, p in cases:
        reference, line = setup(root, f"{length}-reference", device, p, b1, 1)
        run(exe, reference)
        expected = endpoint(reference, p, b1, line)
        for backend in (71, 74):
            case, line = setup(root, f"{length}-type-{backend}", device, p, b1, backend, length)
            log = run(exe, case)
            assert re.search(rf"pm1_stage1_ntt: length={length} .*shape={backend}:", log), log
            assert endpoint(case, p, b1, line) == expected

        case, line, profile = configured(root, f"{length}-tune", device, p, b1, 1)
        config = case / "ecm.toml"
        config.write_text(config.read_text().replace("ntt_length=0", f"ntt_length={length}"))
        log = tune(exe, case, p)
        for backend in (71, 74):
            assert f"p={p} type={backend} length={length} phase=default" in log, log

        # This length is specific to PRPLL and must save a selectable PRPLL row.
        if length == 917504:
            columns, row = tomllib.loads(profile.read_text())["pm1"]["stage1"]["matrix"]
            winner = dict(zip(columns, row, strict=True))
            config.write_text(config.read_text().replace("ntt_type_pm1=1", f"ntt_type_pm1={winner['pm1_type']}"))
            log = run(exe, case)
            assert f"length={length} plan={winner['prpll_build_kernel']}" in log, log
            assert endpoint(case, p, b1, line) == expected
        print(f"{length} words M{p}: types 71 and 74 replay and tune, Prime95 saves agree", flush=True)


def length_case(text):
    try:
        length, p = map(int, text.split(":"))
        if length > 0 and p > length:
            return length, p
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected LENGTH:EXP with positive LENGTH below EXP")


def check_prpll_use_scan(log, winner_uses):
    scans = re.findall(
        r'prpll_use_scan: axis=(\S+) key=(\S+) graph=(\d+) l2=(\d+) baseline_iter_per_s=([\d.]+) use="([^"]*)"\r?\n'
        r'(.*?)prpll_use_best: axis=\1 option=\S+ iter_per_s=([\d.]+) use="([^"]*)"', log, re.S)
    assert len(scans) == log.count("prpll_use_scan:") == log.count("prpll_use_best:"), log
    axes = {scan[0] for scan in scans}
    assert {"load", "store", "TABMUL_CHAIN31", "MODM31", "FAST_BARRIER", "L1CUDA", "INPLACE",
            "TILE32", "TILE64", "TAIL_KERNELS", "REGMI31", "REGTS31", "REGMO31"} <= axes, log
    assert len({(scan[2], scan[3]) for scan in scans}) == 1, log
    places = {"load": 1, "store": 1, "trig_frequent_load": 100, "trig_reuse_load": 1000,
              "trig_once_load": 10000, "cmul61_tab": 1, "cmul61_mid": 10, "cmul61_mid2": 100}
    previous, total = scans[0][5], 0
    for axis, key, _, _, baseline, before, body, best, after in scans:
        assert before == previous, log
        rows = re.findall(r' +(\S+) +([\d.]+|-) +([\d.]+|-) +(measured|reused|skipped) +([A-Z0-9_]+)=(-?\d+)'
                          r'(?: +([A-Z0-9_]+)=(-?\d+))?', body)
        assert rows and all(row[4] == key for row in rows), log
        if axis in ("load", "store"):
            count = 6 if axis == "load" else 4
            assert [row[0] for row in rows] == [f"{axis}{i}" for i in range(count)], log
        before_flags, after_flags = parse_uses(before), parse_uses(after)
        old = int(before_flags.pop(key, 0))
        after_flags.pop(key, None)
        if axis == "carry_load_store":
            old_store = int(before_flags.pop("STORES", 0))
            after_flags.pop("STORES", None)
            assert [row[0] for row in rows] == [f"{axis}{load}/{store}" for load, store in ((0, 0), (1, 1), (4, 2))], log
            assert all(int(row[5]) == old + (load - old // 10 % 10) * 10 and row[6] == "STORES"
                       and int(row[7]) == old_store + (store - old_store // 10 % 10) * 10
                       for row, (load, store) in zip(rows, ((0, 0), (1, 1), (4, 2)), strict=True)), log
        assert before_flags == after_flags, log
        if axis in places:
            place = places[axis]
            assert all(int(row[5]) == old + (int(row[0][len(axis):]) - old // place % 10) * place
                       for row in rows), log
        rates = [float(row[1]) for row in rows if row[3] != "skipped"]
        assert abs(float(best) - max([float(baseline), *rates])) <= .001, log
        total += sum(row[3] == "measured" for row in rows)
        previous = after
    assert total > 0 and previous == winner_uses, log
    return total


def check_compile_options(exe, root, device, length, p, backend):
    case, line, profile = configured(root, "compile-options", device, p, 256, backend)
    introductory_note = "# User note before any tune data"
    profile.write_text(introductory_note + "\n")
    config = case / "ecm.toml"
    config.write_text(config.read_text().replace("ntt_length=0", f"ntt_length={length}"))
    log = tune(exe, case, p, default_time=True, backend=backend)
    screens = [entry for entry in log.splitlines() if "pm1_stage1_screen:" in entry]
    assert screens and all("target_ms=100" in entry for entry in screens), log
    assert log.index("pm1_stage1_prpll_graph_scan:") < log.index("prpll_use_scan:") < log.rindex("phase=final use=")

    current = profile.read_text()
    assert current.startswith(introductory_note + "\n")
    document = tomllib.loads(current)
    stored_length = f"{length // 1024}K"
    assert document["profile"]["format"] == 30
    columns, row = document["pm1"]["stage1"]["matrix"]
    winner = dict(zip(columns, row, strict=True))
    options = check_prpll_use_scan(log, winner["prpll_uses"])
    assert "axis=carry_load_store " in log and "axis=WMUL " in log, log
    if backend == 74:
        assert all(f"axis={key} " in log for key in ("TABMUL_CHAIN32", "REGMI32", "REGMO32", "REGCF323161")), log
    assert winner["length"] == stored_length
    assert "prpll_plan" not in columns
    plan = root / "cache/prpll-plans" / winner["prpll_build_kernel"]
    flags = parse_uses((plan / "uses.txt").read_text())
    uses = use_text(flags)
    assert winner["pm1_type"] == backend and winner["prpll_uses"] == uses

    reordered = ",  ".join(f"{key} = {flags[key]}" for key in sorted(flags, reverse=True))
    inside_note, trailing_note = "    # User note inside the matrix", "# User note after the matrix"
    retired = row.copy()
    retired[columns.index("fft")] = ""
    retired[columns.index("prpll_uses")] = ""
    retired[columns.index("prpll_build_kernel")] = "retired-plan"
    retired[columns.index("iter_per_s")] *= 10
    profile.write_text(current.replace(json.dumps(uses), json.dumps(reordered))
                       .replace("matrix = [\n", "matrix = [\n" + inside_note + "\n")
                       .replace("\n]\n", f"\n    {json.dumps(retired)},\n]\n", 1) + trailing_note + "\n")
    os.environ["ECM_PRPLL_KERNEL_CACHE_DIR"] = str(root / "regenerated")
    assert f"length={length} plan={winner['prpll_build_kernel']}" in run(exe, case)
    regenerated = root / "regenerated/prpll-plans" / winner["prpll_build_kernel"]
    assert (regenerated / "plan.txt").read_text().startswith("ECM_PRPLL_PLAN_V4\n")
    assert (regenerated / "uses.txt").read_text().strip() == uses

    exact, exact_line = setup(root, "weighted-reference", device, p, 256, 1)
    run(exe, exact)
    assert endpoint(case, p, 256, line) == endpoint(exact, p, 256, exact_line)

    # Tuning a different exponent rewrites the profile without replacing the old PRPLL result.
    config.write_text(config.read_text().replace(f"ntt_length={length}", "ntt_length=0")
                      .replace(f"ntt_type_pm1={backend}", "ntt_type_pm1=1"))
    tune(exe, case, 127, log_name="compatibility.log")
    rewritten = profile.read_text()
    assert "retired-plan" not in rewritten
    for note in (introductory_note, inside_note, trailing_note):
        assert rewritten.splitlines().count(note) == 1, rewritten
    assert "matrix = [\n" + inside_note in rewritten
    columns, *rows = tomllib.loads(rewritten)["pm1"]["stage1"]["matrix"]
    assert "prpll_plan" not in columns
    old = next(record for row in rows if (record := dict(zip(columns, row, strict=True)))["pm1_type"] == backend)
    assert old["prpll_build_kernel"] == winner["prpll_build_kernel"] and old["prpll_uses"] == uses
    assert old["length"] == stored_length
    print(f"type {backend}: {options} measured variants, each winning recipe carried forward, winning save agrees",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--screen-exp", type=int, default=4000037)
    parser.add_argument("--prpll-exp", type=int, default=19561309)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--length-case", type=length_case, action="append", metavar="LENGTH:EXP",
                      help="check these lengths instead of the four-backend fixture")
    mode.add_argument("--compile-case", type=length_case, metavar="LENGTH:EXP",
                      help="test fine-only compile plans for a specified PRPLL length and exponent")
    mode.add_argument("--batch-only", action="store_true", help="check batch tuning and the PRPLL production task pool")
    parser.add_argument("--compile-type", type=int, choices=(71, 74), default=74)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    case = Path(tempfile.mkdtemp(prefix="unified-", dir=args.output)).resolve()
    print(case, flush=True)
    os.environ["ECM_PRPLL_KERNEL_CACHE_DIR"] = str(case / "cache")
    exe = args.exe.resolve(strict=True)
    if args.batch_only:
        check_prpll_batches(exe, case, args.device)
    elif args.length_case:
        check_lengths(exe, case, args.device, args.length_case)
    elif args.compile_case:
        check_compile_options(exe, case, args.device, *args.compile_case, args.compile_type)
    else:
        check(exe, case, args.device, args.screen_exp, args.prpll_exp)
