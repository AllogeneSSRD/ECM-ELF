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

    for i, bad in enumerate(("bits=1019", "batch=0", "repeat=2", "wg=1:1", "type=1", "bits=127,bits=224",
                            "policy=other", "penalty=2", "latency=0.3", "policy=latency,penalty=0.2")):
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
    assert matrix[0][:4] == ["length", "max_exp", "iter/s", "batch"]
    assert all(r["batch"] == 3 and r["length"] == 192 and r["max_exp"] == 186 and r["loop_ns"] > 0 for r in rows)
    assert all(abs(r["iter/s"] - 3e9*(r["scalar_bits"]-1)/r["active_ns"]) < .00051 for r in rows)
    assert {r["work_group"] for r in rows} == {0, 64}
    assert {r["wide_inputs"] for r in rows} == {0, 1}
    assert any(r["sqr"] == "fios_sym" for r in rows)
    assert f"measured=0 reused={len(rows)}" in run("cached", "-tune", spec, "128")
    assert "best=" in (root / "cached.log").read_text(errors="replace")
    assert raw == profile.read_text()
    assert tomllib.loads(raw)["param3"]["opencl"]["format"] == 3
    assert all(0 < r["active_ns"] <= r["loop_ns"] and r["scalar_multiplier"] == 1 for r in rows)
    best = min(rows, key=lambda r: r["active_ns"])
    steps = lcm(*range(1,129)).bit_length()-1
    for log in (measured, (root / "cached.log").read_text(errors="replace")):
        line = next(line for line in log.splitlines() if "PARAM3 tune complete:" in line)
        rate = float(re.search(r"iter_per_s=(\S+)", line)[1])
        assert abs(rate * best["active_ns"] / (steps * 3e9) - 1) < 1e-8

    def check(name, *args, batch=3, hit=False, multiplier=1):
        n = (1 << 127)-1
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
    v2_keys = "device_key driver_key kernel_key length reference_bits batch b1 scalar_bits mul sqr work_group wide_inputs repeats loop_ns scalar_multiplier active_ns spread_ns".split()
    def previous(version, data):
        keys = v2_keys if version == 2 else v2_keys[:-3]
        table = [["container_bits" if k == "length" else k for k in keys]]
        table.extend([[row[k] for k in keys] for row in data])
        return other + f"[param3.opencl]\nformat = {version}\nmatrix = [\n" + "".join(
            json.dumps(row) + ",\n" for row in table) + "]\n"

    profile.write_text(previous(2, rows), encoding="ascii")
    check("v2", hit=True)
    assert "measured=0" in run("reuse-v2", "-tune", spec, "128")
    assert "format = 2" in profile.read_text()
    old = previous(1, rows)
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
    # Deterministic timing fixture using an actual, compatible kernel. 3 curves
    # are within 95% of peak. 5 win throughput but lose the joint score.
    fixture = [dict(rows[0], batch=b, active_ns=t, loop_ns=t+1000, spread_ns=0)
               for b,t in ((1,1000000),(3,1020000),(5,1660000))]
    profile.write_text(previous(2, fixture), encoding="ascii")
    original = config.read_text()
    for policy, limit, selected, batches in (("target",0,5,1), ("balanced",0,3,2),
                                             ("throughput",0,5,1), ("latency",0,1,5),
                                             ("throughput",1.1,3,3)):
        name = f"score-{policy}-{limit}"
        config.write_text(original + f'ntt_batch_policy = "{policy}"\nntt_batch_max_latency_factor = {limit}\n')
        out = root / (name+".save")
        log = run(name, "-sigma", "3:20261203", "-gpucurves", "5", "-save", out, "64", "0", n=2**127-1)
        assert f"remaining=5 batch={selected} policy={policy}" in log, log
        assert f"batches={batches} iterations={5*(lcm(*range(1,65)).bit_length()-1)}" in log
        assert saved(out) == {s: reference(2**127-1,s,lcm(*range(1,65))) for s in range(20261203,20261208)}
    profile.write_text(previous(2, fixture[1:]), encoding="ascii")
    log = run("missing-one", "-sigma", "3:20261203", "-gpucurves", "5", "64", "0", n=2**127-1)
    assert "batch=1 policy=throughput reason=missing_single" in log and "batches=5 " in log
    before_tail = profile.read_bytes()
    # A 3+1 tail can be covered by the measurement at 5. The estimated
    # four-lane run must never become a measured row or bypass a hard cap.
    def tail(name, count, expected, policy="balanced", limit=0, upper=1940000,
             noisy=None, change=False, extra=()):
        data = [dict(rows[0], batch=b, active_ns=t, loop_ns=t+1000, repeats=3, spread_ns=0)
                for b,t in ((1,1000000),(3,1100000),(5,upper))]
        if change:
            other_op = next(r for r in rows if r["mul"] != rows[0]["mul"])
            data[-1].update({k:other_op[k] for k in ("mul","sqr","work_group","wide_inputs","kernel_key")})
        if noisy is not None:
            data[noisy]["spread_ns"] = data[noisy]["active_ns"]//2
        profile.write_text(previous(2, data + list(extra)), encoding="ascii")
        digest = profile.read_bytes()
        config.write_text(original + f'ntt_batch_policy = "{policy}"\nntt_batch_max_latency_factor = {limit}\n')
        out = root / (name+".save")
        n = 2**127-1
        log = run(name, "-sigma", "3:20261203", "-gpucurves", str(count), "-save", out, "64", "0", n=n)
        picks = re.findall(r"stage1_param3_batch_selection: (.*)", log)
        assert [int(re.search(r" batch=(\d+)", p)[1]) for p in picks] == expected, picks
        assert ("reason=merge_tail" in log) == (4 in expected)
        if 4 in expected:
            assert "source=estimate" in picks[-1] and "base_batch=3 upper_batch=5" in picks[-1]
            assert "iter_per_s=" not in picks[-1]
        assert profile.read_bytes() == digest
        assert saved(out) == {s: reference(n,s,lcm(*range(1,65))) for s in range(20261203,20261203+count)}

    tail("join", 4, [4])
    tail("join-prefix", 10, [3,4], policy="throughput")
    tail("join-target", 7, [3,4], policy="target")
    tail("no-join-cap", 4, [3,1], limit=1.5)
    tail("no-join-latency", 4, [1], policy="latency")
    tail("no-join-slow", 4, [3,1], upper=2200000)
    tail("no-join-penalty", 4, [3,1], upper=2080000)
    tail("no-join-noisy", 4, [3,1], noisy=-1)
    tail("no-join-single-noisy", 4, [3,1], noisy=0)
    tail("no-join-recipe", 4, [3,1], change=True)
    tail("join-other-bound", 4, [4], extra=[dict(rows[0], b1=64, batch=8,
         scalar_bits=lcm(*range(1,65)).bit_length())])
    profile.write_bytes(before_tail)
    config.write_text(original)
    spec_auto = "param3,bits=127,wg=64,repeat=1,policy=balanced,penalty=0.1,latency=1.5"
    log = run("sweep", "-tune", spec_auto, "64")
    sweep = profile.read_text()
    grid = tomllib.loads(sweep)["param3"]["opencl"]["matrix"]
    rates = {}
    for row in grid[1:]:
        item = dict(zip(grid[0], row, strict=True))
        if item["b1"] == 64:
            b = item["batch"]
            rates[b] = max(rates.get(b, 0), b * (item["scalar_bits"]-1) * 1e9 / item["active_ns"])
    assert len(rates) == 18 and min(rates) == 1 and max(rates) == 65536
    allowed = [b for b,rate in rates.items() if b*rates[1]/rate <= 1.5]
    pick = max(allowed, key=lambda b: (rates[b]/b**.1, rates[b]))
    assert f"bits=127 batch={pick} policy=balanced" in log and "latency_factor=" in log
    assert run("sweep-cached", "-tune", spec_auto, "64").count("measured=0 reused=") == 18
    assert profile.read_text() == sweep
    for name, column in (("max-exp", "max_exp"), ("speed", "iter/s")):
        bad = grid[1].copy()
        bad[grid[0].index(column)] = 0
        profile.write_text("[param3.opencl]\nformat = 3\nmatrix = [\n" + json.dumps(grid[0]) +
                           ",\n" + json.dumps(bad) + ",\n]\n")
        assert "max_exp or iter/s" in run("corrupt-"+name, "-tune", spec_auto, "64", reject=True)
    profile.write_text(sweep)
    run("narrow-measure", "-tune", "param3,bits=122,batch=3,repeat=1,wg=64", "64")
    narrow = tomllib.loads(profile.read_text())["param3"]["opencl"]["matrix"]
    assert any(r[:2] == [128,122] for r in narrow[1:])
    out = root / "narrow.save"
    log = run("narrow", "-sigma", "3:20261203", "-gpucurves", "3", "-save", out, "64", "0", n=2**107-1)
    assert "PARAM3 tune hit: container=128 batch=3" in log
    assert saved(out) == {s:reference(2**107-1,s,lcm(*range(1,65))) for s in range(20261203,20261206)}
    assert not list(root.glob("*.ckpt"))


if __name__ == "__main__":
    main()
