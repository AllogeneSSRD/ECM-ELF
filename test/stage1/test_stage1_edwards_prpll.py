"""Verify Edwards PRPLL 71/74, interoperable checkpoints and a wide GMP reference."""
import argparse
import filecmp
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from test_stage1_ntt_production import edwards_checksum, ntt_executions, saved_points
from stage1_worker import pausable_process, read_log
from stage1_checkpoint_decode import checkpoint_cursor


SIGMA = 26
PRPLL_TYPES = {"prpll-3161": "71", "prpll-323161": "74"}
NEAR_LIMIT_EXP = 260046847


def configure(case, device, convolution, graph=-1, window=6, cpu=False):
    case.mkdir()
    config = case / "ecm.toml"
    target = 'target="cpu"\ncpu_implementation="scalar"\n' if cpu else 'target="gpu"\ngpu_algorithm="ntt"\n'
    config.write_text(
        'config_version=4\n[shared]\nlog_file=""\ntune_file=""\n'
        'worktodo_file="worktodo.txt"\nfinished_file="finished.txt"\n'
        '[stage1]\nparam="e"\nhandoff_mode="off"\n'
        'exponent_cache_dir="off"\ncheckpoint_interval_seconds=1\n'
        f'stage1_save_dir="{case.as_posix()}"\n'
        f'{target}'
        f'stage1_gpu_device={device}\nntt_convolution="{convolution}"\n'
        f'ntt_window_bits={graph}\nedwards_naf_window_bits={window}\nsigma={SIGMA}\n',
        encoding="utf-8",
    )
    return config


def run(command, case, name="run", expression=None, timeout=300):
    output = case / f"{name}.log"
    with output.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=case, input=expression, text=True, encoding="utf-8",
                                stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    text = read_log(output)
    assert result.returncode == 0, text[-4000:]
    return text


def direct(exe, case, device, p, b1, backend, graph=-1, window=6, cpu=False, naf_budget=None):
    config = configure(case, device, backend, graph, window, cpu)
    if backend in PRPLL_TYPES:
        # The P-1 setting must never select the Edwards kernel.
        with config.open("a", encoding="utf-8") as f:
            f.write("ntt_type_pm1=74\n" if PRPLL_TYPES[backend] == "71" else "ntt_type_pm1=71\n")
    if naf_budget is not None:
        with config.open("a", encoding="utf-8") as f:
            f.write(f"naf_memory_mb={naf_budget}\n")
    command = [exe, "--config", config, "-gpucurves", "1", "-save", "out.save", str(b1), str(b1)]
    log = run(command, case, expression=f"2^{p}-1\n")
    if backend in PRPLL_TYPES:
        record, = ntt_executions(log)
        assert record["ntt_type"] == PRPLL_TYPES[backend] and record["chain"] == "naf" and record["ntt_batch"] == "1"
        assert int(record["ntt_graph_bits"]) == (graph != 0)
    return saved_points(case / "out.save", p, b1, edwards=True)


def pause(exe, case, device, p, b1, backend, curves=1):
    config = configure(case, device, backend)
    save = case / f"e_m{p}_{b1}.save"
    todo = case / "worktodo.txt"
    todo.write_text(f'ECMSTAGE1=1,2,{p},-1,"{save.as_posix()}",{b1},0,{curves}\n', encoding="utf-8")
    checkpoint = case / f".e_s1_m{p}_{b1}.ckpt"
    output = case / "paused.log"
    command = [exe, "--config", config]
    with pausable_process(command, case, None, output) as (worker, stop):
        until = time.monotonic() + 90
        while not checkpoint_cursor(checkpoint):
            assert worker.poll() is None and time.monotonic() < until, read_log(output)[-4000:]
            time.sleep(.01)
        stop()
        assert worker.wait(timeout=30) != 0
    cursor = checkpoint_cursor(checkpoint)
    assert cursor > 0 and (not save.exists() or not save.stat().st_size)
    return config, cursor


def resume(exe, source, case, p, b1, config, cursor, old, backend):
    shutil.copytree(source, case)
    copy = case / config.name
    copy.write_text(copy.read_text().replace(f'ntt_convolution="{old}"', f'ntt_convolution="{backend}"')
                    .replace(source.as_posix(), case.as_posix()))
    todo = case / "worktodo.txt"
    todo.write_text(todo.read_text().replace(source.as_posix(), case.as_posix()))
    log = run([exe, "--config", copy], case, name="resume")
    record, = ntt_executions(log)
    assert int(record["ntt_resume"]) == cursor, record
    assert record["ntt_type"] == PRPLL_TYPES.get(backend, "weighted")
    assert not todo.read_text().strip()
    return saved_points(case / f"e_m{p}_{b1}.save", p, b1, edwards=True)


def cofactor(exe, case, device, backend, prefetch=True, init_mode="auto", max_batch=2):
    config = configure(case, device, backend)
    with config.open("a", encoding="utf-8") as stream:
        stream.write(f'curve_prefetch={str(prefetch).lower()}\nntt_curve_init="{init_mode}"\nntt_max_batch={max_batch}\n')
    p, known, b1 = 1310723, 2621447, 64
    modulus = ((1 << p) - 1) // known
    (case / "worktodo.txt").write_text(f'ECM2=1,2,{p},-1,{b1},{b1},2,{SIGMA},"{known}"\n')
    log = run([exe, "--config", config], case)
    assert f"carrier_exponent={p}" in log
    if init_mode == "gpu":
        batches = [row["ntt_batch"] for row in ntt_executions(log)]
        assert sum(map(int, batches)) == 2
        assert re.findall(r"stage1_ntt_edwards_setup:.*\bgpu_curves=(\d+)", log) == batches
        assert len(re.findall(r"stage1_ntt_auxiliary:.*\bmap_projective_ms=.*\bmap_normalize_ms=", log)) == len(batches)
    if backend in PRPLL_TYPES:
        assert all(row["ntt_type"] == PRPLL_TYPES[backend] for row in ntt_executions(log))
        assert [int(row["ntt_batch"]) for row in ntt_executions(log)] == ([2] if max_batch == 2 else [1, 1])
        assert ("stage1_ntt_prefetch: reused curves=1" in log) == (prefetch and max_batch == 1)
        assert re.search(r"stage1_ntt_edwards_dictionary:.*root_inverse_ms=0\.000.*projective=1", log)
    points = {}
    for line in next(case.glob("*.save")).read_text().splitlines():
        row = dict(field.strip().split("=", 1) for field in line.split(";") if "=" in field)
        assert row["STATUS"] == "POINT" and int(row["N"], 0) == modulus
        x, sigma = int(row["X"], 0), int(row["SIGMA"])
        assert int(row["CHECKSUM"]) == edwards_checksum(modulus, x, sigma, b1, row["STATUS"])
        points[sigma] = x
    assert list(points) == [SIGMA, SIGMA + 1]
    return points


def removed_factor(exe, case, device, init_mode):
    # At sigma 26, the map denominator product is divisible by the removed 23.
    config = configure(case, device, "weighted")
    policy = "gwnum[64K:], gpu[:512K], gmp" if init_mode == "gpu" else init_mode
    with config.open("a", encoding="utf-8") as stream:
        stream.write(f'ntt_curve_init="{policy}"\n')
    save = case / "e_m77_7.save"
    (case / "worktodo.txt").write_text(f'ECMSTAGE1=1,2,77,-1,"{save.as_posix()}",7,0,1,"23"\n')
    log = run([exe, "--config", config], case)
    assert re.search(rf"stage1_ntt_edwards_setup:.*\bgpu_curves={int(init_mode == 'gpu')}\b", log)
    if init_mode == "gpu":
        assert re.search(r"stage1_ntt_auxiliary:.*\bmap_inverse_ms=0\.000\b.*\bmap_inverse_gpu_curves=1\b", log)
    assert re.findall(r"factor\[\d+\]=(\d+)", log) == ["11303"]
    return save.read_bytes()


def wide_curve(exe, case, device, backend, p, kind):
    # Use the same curve and scalar for GMP, exact and guarded runs.
    cpu = backend == "gmp"
    config = configure(case, device, kind, window=3 if cpu else 2, cpu=cpu)
    if not cpu:
        with config.open("a", encoding="utf-8") as f:
            f.write(f'stage1_gpu_backend="{backend}"\nntt_max_batch=1\nntt_curve_init="gmp"\n')
    cmd = [exe, "--config", config, "-gpucurves", "1", "-save", "out.save", "7", "7"]
    log = run(cmd, case, expression=f"2^{p}-1\n", timeout=600)
    output = case / "out.save"
    assert output.stat().st_size > 0, log[-1500:]
    if cpu:
        assert saved_points(output, p, 7, edwards=True)
    else:
        record, = ntt_executions(log)
        expected = "71" if kind == "auto" else kind
        assert record["ntt_type"] == expected and record["chain"] == "naf", record
        assert int(record["ntt_bits"]) == p and int(record["ntt_length"]) <= 8388608, record
        assert (record.get("platform") == "opencl") == (backend == "opencl"), record
        print(f'{backend} M{p} {kind} -> type {expected} length {record["ntt_length"]}', flush=True)
    return output


def check_near_limit(root, device):
    # Cross-check both GPU implementations. This does not replace --wide-all's GMP reference.
    reference = root / "cuda-auto" / "out.save"
    for backend in ("cuda", "opencl"):
        for kind in ("auto", "74"):
            case = root / f"{backend}-{kind}"
            log = read_log(case / "run.log")
            record, = ntt_executions(log)
            assert int(record["device"]) == device and record["chain"] == "naf", record
            assert (record.get("platform") == "opencl") == (backend == "opencl"), record
            assert int(record["ntt_bits"]) == NEAR_LIMIT_EXP and record["ntt_batch"] == "1", record
            assert record["ntt_type"] == ("71" if kind == "auto" else "74"), record
            if kind == "auto":
                assert int(record["ntt_length"]) == 8388608, record
            assert "1 saved curves" in log and filecmp.cmp(reference, case / "out.save", shallow=False), case
    assert set(saved_points(reference, NEAR_LIMIT_EXP, 7, edwards=True)) == {SIGMA}
    print(f"M{NEAR_LIMIT_EXP}: CUDA and OpenCL auto/74 saves match byte for byte, checksum verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--exp", type=int, default=1310723)
    parser.add_argument("--wide-exp", type=int)
    parser.add_argument("--wide-all", action="store_true", help="Check auto, 71 and 74 on CUDA and OpenCL against GMP above the Goldilocks range")
    parser.add_argument("--near-limit", action="store_true",
                        help="Cross-check CUDA/OpenCL auto and 74 at M260046847 without a CPU reference")
    parser.add_argument("--resume-b1", type=int, default=8192)
    args = parser.parse_args()
    if args.near_limit and (args.wide_all or args.wide_exp is not None):
        parser.error("--near-limit uses a fixed exponent and cannot be combined with --wide-all or --wide-exp")
    exe = args.exe.resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="edwards-prpll-", dir=args.output)).resolve()
    print(root, flush=True)
    os.environ["ECM_PRPLL_KERNEL_CACHE_DIR"] = str(root / "cache")
    device, p = args.device, args.exp
    backends = ("weighted", "prpll-3161")
    if args.near_limit:
        for backend in ("cuda", "opencl"):
            for kind in ("auto", "74"):
                wide_curve(exe, root / f"{backend}-{kind}", device, backend, NEAR_LIMIT_EXP, kind)
        check_near_limit(root, device)
        return
    if args.wide_all:
        p = args.wide_exp if args.wide_exp is not None else 57000011
        if not 20971520 < p <= 260046848:
            parser.error("--wide-all requires 20971520 < p <= 260046848")
        reference = wide_curve(exe, root / "gmp", device, "gmp", p, "auto")
        for backend in ("cuda", "opencl"):
            for kind in ("auto", "71", "74"):
                save = wide_curve(exe, root / f"{backend}-{kind}", device, backend, p, kind)
                assert filecmp.cmp(reference, save, shallow=False), save
        print(f"M{p}: both Edwards PRPLL backends match the GMP save byte for byte", flush=True)
        return
    if args.wide_exp:
        p, b1 = args.wide_exp, 7
        reference = direct(exe, root / "gmp", device, p, b1, "auto", cpu=True, window=3)
        tested = direct(exe, root / "prpll", device, p, b1, backends[1], window=2)
        assert reference and tested == reference
        assert (root / "gmp/out.save").read_bytes() == (root / "prpll/out.save").read_bytes()
        print(f"M{p}: type 71 matches CPU GMP Edwards and the canonical save", flush=True)
        return

    b1 = 256
    reference = direct(exe, root / "gold", device, p, b1, backends[0])
    assert reference
    for graph in (-1, 0):
        case = root / f"prpll-{graph}"
        assert direct(exe, case, device, p, b1, backends[1], graph) == reference
        assert direct(exe, root / f"guarded-{graph}", device, p, b1, "prpll-323161", graph) == reference
        if p == 1310723:
            log = read_log(case / "run.log")
            assert re.search(r"stage1_ntt_prpll_reuse: middle=1 dictionary_spectra_bytes=[1-9]\d*", log)
            assert re.search(rf"stage1_ntt_prpll_reuse: .* zero_group={8 if graph else 1}\b", log)
            assert re.search(rf"stage1_ntt_prpll_reuse: .* zero_carry_fused={int(graph != 0)}\b", log)
            assert re.search(r"stage1_ntt_prpll_reuse: .* inverse_sums=1\b", log)
            assert re.search(r"stage1_ntt_prpll_reuse: .* edwards_tail=quad late_z=0 mixed_carry=0\b", log)
    print(f"M{p}: direct and Graph FFT3161 saves match Goldilocks", flush=True)
    if p == 1310723:
        case = root / "prpll-word-dictionary"
        assert direct(exe, case, device, p, b1, backends[1], naf_budget=84) == reference
        log = read_log(case / "run.log")
        assert "stage1_ntt_prpll_reuse: middle=1 dictionary_spectra_bytes=0" in log
        assert re.search(r"stage1_ntt_prpll_reuse: .* zero_carry_fused=0\b", log)
        print(f"M{p}: the word dictionary fallback matches Goldilocks", flush=True)
    b1 = args.resume_b1
    reference = direct(exe, root / "resume-reference", device, p, b1, backends[0])
    expected_factors = re.findall(r"factor\[\d+\]=(\d+)", read_log(root / "resume-reference/run.log"))
    for old, backend in (backends, backends[::-1]):
        source = root / f"pause-{old}"
        config, cursor = pause(exe, source, device, p, b1, old)
        resumed = root / f"resume-{old}"
        assert resume(exe, source, resumed, p, b1, config, cursor, old, backend) == reference
        assert re.findall(r"factor\[\d+\]=(\d+)", read_log(resumed / "resume.log")) == expected_factors
        print(f"M{p}: {old} to {backend} resumed at column {cursor}, canonical save agrees", flush=True)

    if p == 1310723:
        reference = cofactor(exe, root / "cofactor-gold", device, backends[0], init_mode="gmp")
        assert cofactor(exe, root / "cofactor-prpll", device, backends[1]) == reference
        assert cofactor(exe, root / "cofactor-prpll-split", device, backends[1], max_batch=1) == reference
        assert cofactor(exe, root / "cofactor-guarded", device, "prpll-323161", init_mode="gpu") == reference
        for backend in backends:
            for prefetch in (False, True):
                case = root / f"cofactor-{backend}-device-init-{prefetch}"
                assert cofactor(exe, case, device, backend, prefetch, init_mode="gpu") == reference
        print(f"M{p}: GMP and GPU initialization agree on two cofactor curves with prefetch on and off", flush=True)
        reference = removed_factor(exe, root / "removed-factor-gmp", device, "gmp")
        assert removed_factor(exe, root / "removed-factor-gpu", device, "gpu") == reference
        print("M77: the map inverts modulo the cofactor and both paths save the same new factor", flush=True)


if __name__ == "__main__":
    main()
