"""Verify the shared P-1 coarse shortlist and PRPLL production dispatch."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import tomllib

from test_pm1_stage1_crt import endpoint, run, setup


def tune(exe, case, p, length=0):
    span = f"length={length}" if length else f"exp={p}"
    grid = f"pm1,{span},batch=1,time=0.1,repeat=1:2"
    result = subprocess.run([exe, "--config", case / "ecm.toml", "-tune",
                             grid, "4096"],
                            cwd=case, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=150)
    (case / "tune.log").write_bytes(result.stdout)
    log = result.stdout.decode(errors="replace")
    assert not result.returncode, log
    return log


def configured(root, name, device, p, b1, backend):
    case, line = setup(root, name, device, p, b1, backend)
    cfg = case / "ecm.toml"
    profile = case / "tune.toml"
    cfg.write_text(cfg.read_text().replace('tune_file=""', f'tune_file={json.dumps(profile.as_posix())}'))
    return case, line, profile


def check(exe, root, device, screen_exp, prpll_exp):
    case, _, profile = configured(root, "four-types", device, screen_exp, 4096, 1)
    log = tune(exe, case, screen_exp)
    defaults = re.findall(r"pm1_stage1_screen: .*type=(\d+) .*phase=default", log)
    alternatives = re.findall(r"pm1_stage1_screen: .*type=(\d+) .*phase=fft", log)
    assert sorted(defaults) == ["0", "1", "71", "74"], log
    assert sorted(alternatives) == ["71", "74"], log
    assert "eligible=4 admitted=1" in log and log.count("pm1_stage1_length_done:") == 1, log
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
    assert "eligible=2 admitted=1" in log and "phase=fft" in log, log
    doc = tomllib.loads(profile.read_text())
    assert doc["profile"]["format"] == 20
    columns, row = doc["pm1"]["stage1"]["matrix"]
    winner = dict(zip(columns, row, strict=True))
    assert winner["pm1_type"] == 74 and winner["reference_bits"] == prpll_exp and winner["batch"] == 1
    log = run(exe, case)
    assert re.search(rf"pm1_stage1_prpll_selection: .*plan={re.escape(winner['prpll_plan'])} "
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
        log = tune(exe, case, p, length)
        for backend in (71, 74):
            assert f"p={p} type={backend} length={length} phase=default" in log, log

        # This length is specific to PRPLL and must save a selectable PRPLL row.
        if length == 917504:
            columns, row = tomllib.loads(profile.read_text())["pm1"]["stage1"]["matrix"]
            winner = dict(zip(columns, row, strict=True))
            config = case / "ecm.toml"
            config.write_text(config.read_text().replace("ntt_length=0", f"ntt_length={length}")
                              .replace("ntt_type_pm1=1", f"ntt_type_pm1={winner['pm1_type']}"))
            log = run(exe, case)
            assert f"length={length} plan={winner['prpll_plan']}" in log, log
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--screen-exp", type=int, default=4000037)
    parser.add_argument("--prpll-exp", type=int, default=19561309)
    parser.add_argument("--length-case", type=length_case, action="append", metavar="LENGTH:EXP",
                        help="check these lengths instead of the four-backend fixture")
    args = parser.parse_args()
    os.environ["ECM_PRPLL_PLAN_DIR"] = str(args.plans.resolve(strict=True))
    args.output.mkdir(parents=True, exist_ok=True)
    case = Path(tempfile.mkdtemp(prefix="unified-", dir=args.output)).resolve()
    print(case, flush=True)
    exe = args.exe.resolve(strict=True)
    if args.length_case:
        check_lengths(exe, case, args.device, args.length_case)
    else:
        check(exe, case, args.device, args.screen_exp, args.prpll_exp)
