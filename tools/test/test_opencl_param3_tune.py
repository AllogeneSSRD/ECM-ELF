"""Exercise the native PARAM3 matrix, shared-file preservation and production selection."""
import argparse
from math import lcm
from pathlib import Path
import re
import subprocess
import tomllib

from param3_reference import reference, saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    root = a.out.resolve()
    root.mkdir(parents=True)
    exe = a.exe.resolve(strict=True)
    profile = root / "mixed.toml"
    other = '[ntt.opencl]\nformat = 1\nmatrix = [\n    ["device_key"],\n]\n[cpu_stage1]\n# preserve me\n'
    profile.write_text(other, encoding="ascii")
    config = root / "ecm.toml"
    config.write_text('config_version = 4\n[shared]\nlog_file = ""\ntune_file = "mixed.toml"\n'
                      '[stage1]\nhardware = "gpu"\nparam = "m3"\ngpu_algorithm = "param3"\n'
                      'stage1_gpu_backend = "opencl"\nhandoff_mode = "off"\n', encoding="ascii")
    base = [exe, "stage1", "--config", config, "-d", str(a.device), "--kernel-cache-dir", root/"cache"]
    spec = "param3,bits=127,batch=3,repeat=1"

    def run(name, *args, n=None, reject=False):
        result = subprocess.run([*base, *args], cwd=root, input=b"" if n is None else f"{n}\n".encode(),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
        (root / (name+".log")).write_bytes(result.stdout)
        log = result.stdout.decode("utf8", "replace")
        assert bool(result.returncode) == reject, (name, log[-1500:])
        print("PASS", name, flush=True)
        return log

    for i, bad in enumerate(("bits=1019", "batch=0", "repeat=2", "wg=1:1", "type=1", "bits=127,bits=224")):
        run(f"reject{i}", "-tune", "param3,"+bad, reject=True)
    run("conflict", "-tune", spec, "--param", "e", reject=True)
    run("manual-conflict", "-tune", spec, "--mul", "fios", reject=True)
    assert profile.read_text() == other
    for name, flags in (("edwards", ["--param", "e"]), ("param0", ["--param", "m0"]),
                        ("cuda", ["--gpu-backend", "cuda"])):
        run(name, *flags, "-gpucurves", "1", "64", "0", n=2**107-1, reject=True)
    run("wrong-algo", "--gpu-algorithm", "ntt", "-tune", spec, reject=True)
    measured = run("measure", "-tune", spec, "128")
    raw = profile.read_text()
    assert raw.startswith(other)
    matrix = tomllib.loads(raw)["param3"]["opencl"]["matrix"]
    rows = [dict(zip(matrix[0], r, strict=True)) for r in matrix[1:]]
    assert all(r["batch"] == 3 and r["container_bits"] == 192 and r["loop_ns"] > 0 for r in rows)
    assert {r["work_group"] for r in rows} == {0, 64}
    assert {r["wide_inputs"] for r in rows} == {0, 1}
    assert any(r["sqr"] == "fios_sym" for r in rows)
    assert f"measured=0 reused={len(rows)}" in run("cached", "-tune", spec, "128")
    assert "best=" in (root / "cached.log").read_text(errors="replace")
    assert raw == profile.read_text()
    assert tomllib.loads(raw)["param3"]["opencl"]["format"] == 2
    assert all(0 < r["active_ns"] <= r["loop_ns"] and r["scalar_multiplier"] == 1 for r in rows)
    best = min(rows, key=lambda r: r["active_ns"])
    steps = lcm(*range(1,129)).bit_length()-1
    for log in (measured, (root / "cached.log").read_text(errors="replace")):
        line = next(line for line in log.splitlines() if "PARAM3 tune complete:" in line)
        rate = float(re.search(r"iter_per_s=(\S+)", line)[1])
        assert abs(rate * best["active_ns"] / (steps * 3e9) - 1) < 1e-8

    def check(name, *args, batch=3, hit=False, multiplier=1):
        n = (1 << 107)-1
        out = root / (name+".save")
        log = run(name, "-sigma", "3:20261203", "-gpucurves", str(batch), "-save", out, *args, "--lcm", str(multiplier), "64", "0", n=n)
        assert ("PARAM3 tune hit:" in log) == hit, log[-1500:]
        if hit:
            assert f"loop_ns={best['loop_ns']}" in log
            assert f"mul={best['mul']}, sqr={best['sqr']}," in log
            assert f"extra_normalize=0 wide_inputs={best['wide_inputs']}" in log
        assert saved(out) == {s: reference(n,s,multiplier*lcm(*range(1,65))) for s in range(20261203,20261203+batch)}

    check("auto", hit=True)
    check("legacy", "--gpu-algorithm", "cgbn", hit=True)
    check("slice", "--gpu-algorithm", "ntt[], param3[:1019]", hit=True)
    check("numeric", "--gpu-algorithm", "4", "--gpu-backend", "auto", hit=True)
    check("no12", multiplier=12)
    check("manual", "--sqr", "fios_sym")
    check("force", "--force-normalize", "1")
    check("workgroup", "--wg", "16")
    check("batch", batch=4)
    for field in ("kernel_key", "driver_key", "device_key"):
        changed = raw
        for r in rows:
            changed = changed.replace('"'+r[field]+'"', '"stale"')
        profile.write_text(changed, encoding="ascii")
        check(field)
    broken = raw.rstrip()[:-1]
    profile.write_text(broken, encoding="ascii")
    check("broken")
    run("reject-broken", "-tune", spec, "128", reject=True)
    assert profile.read_text() == broken
    profile.write_text(raw, encoding="ascii")
    log = run("refresh", "-tune", spec+",force", "128")
    assert re.search(r"measured=[1-9]\d* reused=0", log)
    assert len(tomllib.loads(profile.read_text())["param3"]["opencl"]["matrix"]) == len(matrix)
    # Format 1 includes readback. Do not re-label it as active time.
    import json
    old = other + "[param3.opencl]\nformat = 1\nmatrix = [\n" + "".join(
        json.dumps(row[:-3]) + ",\n" for row in matrix) + "]\n"
    profile.write_text(old, encoding="ascii")
    check("old")
    assert "reused=0" in run("upgrade", "-tune", spec, "128")
    upgraded = profile.read_text()
    assert upgraded.startswith(other)
    assert "scalar_multiplier=12" in run("times12", "--lcm", "12", "-tune", spec, "128")
    matrix12 = tomllib.loads(profile.read_text())["param3"]["opencl"]["matrix"]
    twins = [dict(zip(matrix12[0], r, strict=True)) for r in matrix12[1:]]
    assert len(twins) == 2*len(rows)
    best = min((r for r in twins if r["scalar_multiplier"] == 12), key=lambda r: r["active_ns"])
    assert best["scalar_bits"] == (12*lcm(*range(1,129))).bit_length()
    check("auto12", hit=True, multiplier=12)
    assert not list(root.glob("*.ckpt"))


if __name__ == "__main__":
    main()
