"""Exercise the production OpenCL PARAM3 route against an independent CPU ladder."""
import argparse
import csv
import hashlib
import json
from math import lcm
from pathlib import Path
import re
import subprocess
import time
import struct

from stage1_checkpoint_decode import batch

from param3_reference import reference, saved


def check_queue(exe, folder, device):
    """Run two moduli of one width, switch container size and switch back."""
    folder.mkdir(parents=True)
    config = folder / "ecm.toml"
    config.write_text(
        'config_version = 4\n[shared]\nlog_file = ""\nworktodo_file = "worktodo.txt"\n'
        'finished_file = "finished.txt"\n[stage1]\nparam = "m3"\nsigma = 20261203\n'
        'hardware = "gpu"\nstage1_gpu_backend = "opencl"\ngpu_algorithm = "cgbn"\n'
        f'stage1_gpu_device = {device}\nhandoff_mode = "off"\n', encoding="ascii")
    cases = [(127, 16), (107, 32), (521, 32), (127, 64)]
    queue = folder / "worktodo.txt"
    files = [folder / f"m3_m{p}_{b1}.save" for p, b1 in cases]
    queue.write_text("".join(f'ECMSTAGE1=1,2,{p},-1,"{file.as_posix()}",2000,0,1\n'
                             for (p, _), file in zip(cases, files)), encoding="utf8")
    with (folder / "run.log").open("wb") as log:
        subprocess.run([exe, "stage1", "--config", config, "--tmp-dir", folder,
                        "--kernel-cache-verbose", "--compile-verbose"], cwd=folder,
                       stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=180)
    logs = (folder / "run.log").read_text(encoding="utf8", errors="replace")
    assert logs.count("OpenCL clBuildProgram:") + logs.count("OpenCL cache load+build:") == 6, logs[-1800:]
    assert "self-test failed" not in logs
    assert "ECMSTAGE" not in queue.read_text(encoding="utf8")
    finished = (folder / "finished.txt").read_text(encoding="utf8")
    for (p, b1), file in zip(cases, files):
        assert file.name in finished
        assert saved(file) == {20261203: reference((1 << p) - 1, 20261203, lcm(*range(1, b1 + 1)))}
    assert not list(folder.glob("*.ckpt"))
    print("PASS queue and program switches", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--baseline", action="store_true", help="omit new admission and layout checks")
    parser.add_argument("--resume", action="store_true", help="capture and replay a live intermediate checkpoint")
    parser.add_argument("--resume-source", type=Path, help="use a previous executable to create the live checkpoint")
    parser.add_argument("--resume-only", action="store_true", help="run only the live capture and replay tests")
    parser.add_argument("--fips-ptx", action="store_true", help="also require NVIDIA PTX FIPS")
    parser.add_argument("--queue", action="store_true", help="also run four worktodo items in one worker")
    parser.add_argument("--cache", action="store_true", help="require disk binary reuse across processes")
    args = parser.parse_args()
    exe = args.exe.resolve(strict=True)
    root = args.out.resolve()
    root.mkdir(parents=True)
    summary = dict(exe=hashlib.sha256(exe.read_bytes()).hexdigest(), device=args.device, checks=[])
    for dll in exe.parent.glob("ecm_opencl.dll"):
        summary[dll.name] = hashlib.sha256(dll.read_bytes()).hexdigest()

    if args.queue:
        check_queue(exe, root / "queue", args.device)

    def run(name, n, count, *options, b1=64, sigma=20261203, multiplier=1, reject=None,
            capture=False, restore=None, backup=False, binary=exe):
        folder = root / name
        folder.mkdir()
        config = folder / "ecm.toml"
        config.write_text(
            'config_version = 4\n[shared]\nlog_file = ""\n[stage1]\nparam = "m3"\n'
            'hardware = "gpu"\nstage1_gpu_backend = "opencl"\ngpu_algorithm = "cgbn"\n'
            f'stage1_gpu_device = {args.device}\nhandoff_mode = "off"\n', encoding="ascii")
        if capture:
            with config.open("a", encoding="ascii") as f:
                f.write("checkpoint_interval_seconds = 0.01\n")
        if restore:
            target = folder / restore.name
            if backup:
                target.write_bytes(b"truncated primary")
                target = target.with_suffix(".bak.ckpt")
            target.write_bytes(restore.read_bytes())
        output = folder / "point.save"
        command = [str(binary), "stage1", "--config", str(config), "--tmp-dir", str(folder),
                   "-sigma", f"3:{sigma}", "-gpucurves", str(count), "--lcm", str(multiplier),
                   "-save", str(output), *options, str(b1), "0"]
        with (folder / "run.log").open("wb") as log_file, (folder / "input.txt").open("w+") as stdin:
            stdin.write(f"{n}\n")
            stdin.seek(0)
            with subprocess.Popen(command, cwd=folder, stdin=stdin, stdout=log_file,
                                  stderr=subprocess.STDOUT) as result:
                try:
                    if capture:
                        deadline = time.monotonic() + 120
                        captured = False
                        while not captured and result.poll() is None and time.monotonic() < deadline:
                            for current in folder.glob("*.ckpt"):
                                if current.name.endswith(".bak.ckpt"):
                                    continue
                                try:
                                    snapshot = root / current.name
                                    snapshot.write_bytes(current.read_bytes())
                                    payload = batch(snapshot)[1][0][1]
                                    magic, version, cursor, size = struct.unpack_from("<IIQQ", payload)
                                    captured = magic == 0x45555047 and version == 4 and 1 < cursor < size
                                except (OSError, ValueError, AssertionError, struct.error, IndexError):
                                    continue
                                if captured:
                                    break
                            time.sleep(.005)
                        assert captured, "no valid partial checkpoint"
                    result.wait(timeout=180)
                finally:
                    if result.poll() is None:
                        result.kill()
                        result.wait()
        log = (folder / "run.log").read_text(encoding="utf8", errors="replace")
        if restore:
            assert "resume=1" in log and not list(folder.glob("*.ckpt")), log[-1500:]
            cursor, size = struct.unpack_from("<QQ", batch(restore)[1][0][1], 8)
            assert f"Resuming from checkpoint: s_partial={cursor}/{size}" in log, log[:2200]
            if backup:
                assert any("Stage1 batch resume: path=" in line and target.name in line
                           for line in log.splitlines()), log[:1500]
        if reject:
            assert result.returncode and reject in log and not (output.exists() and output.stat().st_size), log[-1800:]
        else:
            assert result.returncode == 0 and "GPU: stage1 operators:" in log, (name, log[-1800:])
            scalar = multiplier * lcm(*range(1, b1 + 1))
            hits = {}
            expected = {s: x for s in range(sigma, sigma + count)
                        if (x := reference(n, s, scalar, hits)) is not None}
            actual = saved(output)
            assert actual == expected, (name, expected, actual, log[-900:])
            factors = {}
            for factor, curve, seed in re.findall(r"factor\[\d+\]=(\d+) curve=(\d+) sigma=(\d+)", log):
                assert int(seed) == sigma + int(curve) and int(seed) not in factors
                factors[int(seed)] = int(factor)
            assert factors == hits, (name, factors, hits)
        summary["checks"].append(dict(name=name, n=str(n), curves=count, b1=b1, sigma=sigma,
                                      multiplier=multiplier, options=options, rejection=reject))
        (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
        print("PASS", name, flush=True)
        return log

    if args.resume or args.resume_only or args.resume_source:
        producer = args.resume_source.resolve(strict=True) if args.resume_source else exe
        summary["producer"] = hashlib.sha256(producer.read_bytes()).hexdigest()
        run("full", (1 << 127) - 1, 3, "--force-normalize", "1", b1=20000, capture=True, binary=producer)
        snapshot, = root.glob("*.ckpt")
        run("resume", (1 << 127) - 1, 3, "--sync-each-batch", b1=20000, restore=snapshot)
        run("backup", (1 << 127) - 1, 3, b1=20000, restore=snapshot, backup=True)
        assert saved(root / "full/point.save") == saved(root / "resume/point.save") == saved(root / "backup/point.save")
        if args.fips_ptx:
            for op in ("fios", "fips", "fips_ptx"):
                name = "resume-" + op
                log = run(name, (1 << 127) - 1, 3, "--mul", op, "--sqr", op,
                          b1=20000, restore=snapshot)
                assert f"mul={op}, sqr={op}," in log
                assert saved(root / name / "point.save") == saved(root / "full/point.save")
        if args.resume_only:
            return

    for bits, count in [(127, 1), (187, 2), (251, 3), (506, 17), (507, 7), (1018, 3)]:
        run(f"bits-{bits}", (1 << bits) - (1 if bits == 127 else 159), count)
    run("factor", 65537 * ((1 << 479) - 31), 32, b1=128)
    run("tail", (1 << 127) - 1, 17, "--wg", "16", "--sync-each-batch", multiplier=12)
    run("limit", (1 << 127) - 1, 2, sigma=(1 << 32) - 2)
    if not args.baseline:
        run("small", 35, 8, "--verify-gpu-strict", b1=16, sigma=3)
        dump = root / "dump.csv"
        mod = (1 << 378) - 417
        profile = run("dump", mod, 3, "--gpu-dump-file", str(dump),
                      "--profile-ops-file", str(root / "profile.csv"))
        assert "ECM_PROFILE_OPS: device_kernel_ms=" in profile
        states = {}
        with dump.open(encoding="ascii") as source:
            for row in csv.DictReader(source):
                lane = int(row["curve_index"])
                point = tuple(int(row[f"word{i}"], 16) for i in range(5))
                assert all(0 <= v < mod for v in point[1:]) and point[0] == mod
                if row["stage"] == "begin":
                    seed = 20261203 + lane
                    initial = (mod, 2, 1, 9, (8 + seed * pow(1 << 26, -1, mod)) % mod)
                    assert point == states.get(lane, initial)
                else:
                    assert row["stage"] == "end"
                    states[lane] = point
        assert len(states) == 3
        assert {20261203 + lane: x * pow(z, -1, mod) % mod
                for lane, (_, x, z, _, _) in states.items()} == saved(root / "dump/point.save")
        n = (1 << 224) - (1 << 96) + 1
        fios = run("fios", n, 17, "--mul", "fios", "--sqr", "fios", "--wg", "16",
                   "--profile-ops", "--profile-ops-file", str(root / "fios.csv"))
        assert "mul=fios, sqr=fios," in fios and "extra_normalize=0 wide_inputs=1" in fios
        assert "mont_normalize=0," in fios
        sym = run("fios-sym", n, 17, "--mul", "fios", "--sqr", "fios_sym", "--wg", "16")
        assert "mul=fios, sqr=fios_sym," in sym and "wide_inputs=1" in sym
        assert saved(root / "fios/point.save") == saved(root / "fios-sym/point.save")
        run("fios-sym-wide", (1 << 521) - 1, 3, "--mul", "fios", "--sqr", "fios_sym")
        forced = run("fios-forced", n, 17, "--mul", "fios", "--sqr", "fios", "--force-normalize", "1")
        assert "extra_normalize=1 wide_inputs=0" in forced
        assert saved(root / "fios/point.save") == saved(root / "fios-forced/point.save")
        run("fios-limit", (1 << 127) - 1, 2, "--mul", "fios", "--sqr", "fios", sigma=(1 << 32) - 2)
        for sqr in (("fips", "fips_ptx") if args.fips_ptx else ("fips",)):
            hybrid = run("fios-" + sqr, (1 << 378) - 417, 3, "--mul", "fios", "--sqr", sqr)
            assert f"mul=fios, sqr={sqr}," in hybrid and "extra_normalize=0 wide_inputs=1" in hybrid
        generic = run("generic", n, 3, "--mul", "priv_opt", "--sqr", "priv_opt",
            "--add", "fused", "--sub", "fused", "--special-mult", "generic")
        assert "mul=priv_opt, sqr=priv_opt, add=add_mod_fused, sub=sub_mod_fused, special_mult=special_mult_ui32_generic" in generic
        assert "extra_normalize=1 wide_inputs=0" in generic
        manual = run("manual", n, 3, "--mul", "unroll_manual_256b", "--sqr", "unroll_manual_256b")
        assert "mul=unroll_manual_256b, sqr=unroll_manual_256b" in manual
        portable = run("fips", n, 17, "--mul", "fips", "--sqr", "fips", "--wg", "16")
        assert "mul=fips, sqr=fips," in portable
        mixed = run("fips-square", n, 3, "--sqr", "fips")
        assert "mul=unroll_256b, sqr=fips," in mixed
        raw = run("fips-normalize-off", n, 17, "--mul", "fips", "--sqr", "fips",
                  "--force-normalize", "0", "--profile-ops", "--profile-ops-file", str(root / "raw.csv"))
        assert "mont_normalize=0," in raw and "mul=fips, sqr=fips," in raw
        assert "extra_normalize=0 wide_inputs=0" in raw
        assert saved(root / "fips-normalize-off/point.save") == saved(root / "fips/point.save")
        run("fips-factor", 65537 * ((1 << 199) - 31), 32, "--mul", "fips", "--sqr", "fips", b1=128)
        wide = run("fips-wide", (1 << 521) - 1, 3, "--mul", "fips", "--sqr", "fips")
        assert "mul=unroll_768b, sqr=unroll_768b," in wide
        run("fips-local", n, 1, "--local", "--mul", "fips", reject="local")
        if args.fips_ptx:
            for mul, sqr in (("fips_ptx", "fips_ptx"), ("fips_ptx", "fips"), ("fips", "fips_ptx")):
                log = run(f"{mul}-{sqr}", n, 3, "--mul", mul, "--sqr", sqr)
                assert f"mul={mul}, sqr={sqr}," in log
        local = run("local", n, 17, "--local", "--wg", "16")
        assert "kernel=local workgroup=16" in local and "8 limbs, 32 WI" in local
        assert "extra_normalize=1 wide_inputs=0" in local
        if args.cache:
            opts = ("--kernel-cache-dir", str(root / "cache"), "--kernel-cache-verbose")
            cold = run("cold", n, 1, *opts)
            warm = run("warm", n, 1, *opts)
            assert "OpenCL cache hit:" not in cold and warm.count("OpenCL cache hit:") == 2, warm[-1800:]
            binaries = list((root / "cache").glob("*.bin"))
            tags = ("kernel_double_add-256b", "cgbn_mont_mul-256b")
            assert len(binaries) == len(tags), binaries
            legacy = root / "legacy-cache"
            legacy.mkdir()
            for tag in tags:
                path, = (p for p in binaries if re.fullmatch(tag + r"-[0-9a-f]{16}\.bin", p.name))
                assert path.name in warm, warm[-1800:]
                (legacy / ("opencl_" + path.name.rsplit("-", 1)[1])).write_bytes(path.read_bytes())
            replay = run("legacy", n, 1, "--kernel-cache-dir", str(legacy), "--kernel-cache-verbose")
            assert replay.count("OpenCL cache hit:") == 2 and "OpenCL cache save:" not in replay
            assert not list(legacy.glob("*-*.bin"))
            disabled = run("disabled", n, 1, *opts, "--no-kernel-cache")
            assert "OpenCL cache hit:" not in disabled and "OpenCL cache save:" not in disabled
            for case in ("warm", "legacy", "disabled"):
                assert saved(root / "cold/point.save") == saved(root / case / "point.save")
        for flag in ("--sliced", "--sliced-t16"):
            run(flag[2:], n, 1, flag, reject="sliced")
        run("unknown", n, 1, "--special-mult", "invalid", reject="special-mult")
        run("unsupported-local", n, 1, "--local", "--mul", "priv_opt", reject="local")


if __name__ == "__main__":
    main()
