"""Exercise the optional Windows GWNUM polymult matrix with the real DLL."""
import argparse
import json
import re
from pathlib import Path
import subprocess
import tomllib

from test_cpu_eds_stage2 import save_point


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    exe = args.cpu.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = out / "ecm.toml"
    config.write_text('config_version=4\n[shared]\ncpu_affinity="auto"\ntune_file="tune.toml"\n'
                      'log_file=""\n[stage2]\nb2_round_chain=false\n', encoding="utf-8")
    path = out / "tune.toml"
    prefix = '# preserved\n[ntt.opencl]\nformat = 1\n'
    suffix = '\n[cpu_gwnum_fft]\nformat = 1\n# preserve this comment\n'
    path.write_bytes(prefix.encode())

    def run(spec, name, *, stage2=False, fail=False):
        cmd = [exe]
        if stage2:
            cmd.extend(["stage2", "--target", "cpu"])
        cmd.extend(["--config", config, "-tune", "cpu_polymult,threads=1,bits=4093," + spec])
        result = subprocess.run(cmd, cwd=out, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        (out / (name + ".log")).write_bytes(result.stdout)
        assert (result.returncode == 0) != fail, result.stdout.decode(errors="replace")

    def rows():
        table = tomllib.loads(path.read_text(encoding="utf-8"))["cpu_polymult"]
        assert table["format"] == 1
        header, *values = table["matrix"]
        data = [dict(zip(header, cells, strict=True)) for cells in values]
        for row in data:
            assert 0 < row["min_seconds"] <= row["seconds"] <= row["max_seconds"]
            assert 0 <= row["max_roundoff"] <= .40
            assert (row["prepare"] > 0) == (row["operation"] == "prepared")
            assert row["threads"] == row["p_threads"] + row["e_threads"] == 1
        return data

    run("eds=4096x1536,tree=1024", "native")
    baseline = rows()
    assert {row["operation"] for row in baseline} == {"raw", "prepared", "low", "monic", "fold"}
    path.write_bytes(path.read_bytes() + suffix.encode())
    run("eds=4096x1536,repeat=5", "replace", stage2=True)
    assert len(rows()) == len(baseline)
    assert all(row["samples"] == (5 if row["source"] == 1536 else 3) for row in rows())
    run("eds=4096x1536,cache=0,tree=1024,modulus=general", "general")
    general = [row for row in rows() if row["modulus"] == "general"]
    assert {row["operation"] for row in general} == {"raw", "low", "monic", "fold"}
    before = path.read_bytes()
    assert before.startswith(prefix.encode()) and before.endswith(suffix.encode())
    for i, bad in enumerate(("tree=1024,memory_mib=1", "eds=4097x1024", "eds=4096x4097",
                             "tree=1024,repeat=2", "tree=1024,tree=2048", "modulus=unknown")):
        run(bad, f"reject-{i}", fail=True)
        assert path.read_bytes() == before
    for i, malformed in enumerate((before + b"\n[cpu_polymult]\n", before.split(b"matrix = [")[0],
                                   before.replace(b'"seconds"', b'"unknown"'))):
        path.write_bytes(malformed)
        run("tree=1024", f"corrupt-{i}", fail=True)
        assert path.read_bytes() == malformed
    path.write_bytes(before)
    auto = "b1=4000,b2=3100000000:3100000000:3100000001,d=30030,backend=eds-gw,memory_mib=256"
    run(auto + ",preview=1", "preview")
    preview = (out / "preview.log").read_text()
    assert path.read_bytes() == before
    assert preview.count("polymult_plan:") == 2 and "D=30030 phi=5760" in preview
    assert preview.count("polymult_job:") == 2 and "plans=2" in preview
    run(auto + ",time=0.001", "limited")
    assert "measured=1 reused=0 skipped=0 pending=1" in (out / "limited.log").read_text()
    run(auto, "continue", stage2=True)
    assert "measured=1 reused=1 skipped=0 pending=0" in (out / "continue.log").read_text()
    complete = path.read_bytes()
    run(auto, "reuse")
    assert "measured=0 reused=2" in (out / "reuse.log").read_text() and path.read_bytes() == complete
    run(auto + ",resume=0", "force", stage2=True)
    assert "measured=2 reused=0" in (out / "force.log").read_text()
    run("b1=4000,b2=3100000000-3200000000,backend=gwpoly,preview=1", "grid")
    grid = (out / "grid.log").read_text()
    assert grid.count("polymult_plan:") == 9 and "op=monic" in grid and "op=low" in grid
    run("b1=4000,b2=3100000000,backend=gwpoly,modulus=general,time=0.001", "auto_general")
    assert "measured=1" in (out / "auto_general.log").read_text()
    complete = path.read_bytes()
    for i, spec in enumerate(("b1=4000", "b2=3100000000", "b1=4000,b2=3999", "b1=1,b2=3100000000",
                              auto + ",tree=2048", auto + ",known=2", auto + ",time=0")):
        run(spec, f"bad-auto-{i}", fail=True)
        assert path.read_bytes() == complete
    check_replay(exe, out, config)
    print("CPU polymult matrix, both moduli, CLI paths, replacement, budgets and malformed profiles passed")


def check_replay(exe, out, config):
    # Start with an admitted shape, then vary only prices on a test copy.
    # The frozen accumulator is independent of FFT layout and cache choice.
    save_point(out / "point.save", (1 << 4423) - 1, 20)
    path = out / "replay.toml"

    def execute(label):
        cmd = [exe, "stage2", "--target", "cpu", "--config", config, "--threads", "1",
               "--backend", "eds-gw", "--save", "point.save", "--exponent", "4423",
               "--d", "30030", "--memory-mib", "256", "--b2", "3100000000", "--gw-check",
               "--tune-profile", path, "--tune-runtime", "0", "--results", label + ".jsonl"]
        result = subprocess.run(cmd, cwd=out, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        (out / (label + ".log")).write_bytes(result.stdout)
        assert result.returncode == 0 and b"EDS GWNUM accumulator 860eee43ac68ecfc" in result.stdout, result.stdout
        row = json.loads((out / (label + ".jsonl")).read_text(encoding="utf-8"))
        assert row["status"] == "NF"
        return row["stage2-engine"], result.stdout

    base, _ = execute("baseline")
    assert base["eds-cache"] and base["spectrum-reuses"] >= 1
    spec = f'cpu_polymult,bits=4423,threads=1,eds={base["polymult-length"]}x{base["phi-D"]}'
    subprocess.run([exe, "--config", config, "-tune", spec, "--tune-file", "measured.toml"],
                   cwd=out, check=True, timeout=120)
    matrix = tomllib.loads((out / "measured.toml").read_text(encoding="utf-8"))["cpu_polymult"]["matrix"]
    columns = matrix[0]
    for row in matrix[1:]:
        raw = row[columns.index("operation")] == "raw"
        alternate = row[columns.index("policy")] == "toggle_writes"
        for name in ("min_seconds", "seconds", "max_seconds"):
            row[columns.index(name)] = (0.01 if alternate else 0.02) if raw else 0.1

    # Exercise the tree kernels inside the component probe. They must
    # never be counted as EDS execution overrides on the same worker.
    # At 256 MiB the probe may halve its 2048 anchor to fit the
    # 32 MiB scratch limit. Cover both shapes with the same policy.
    for row in matrix[1:]:
        if row[columns.index("operation")] == "raw":
            for degree in (1024, 2048):
                trial = row.copy()
                trial[columns.index("operation")] = "monic"
                trial[columns.index("size")] = trial[columns.index("source")] = degree
                matrix.append(trial)

    def publish():
        path.write_text("[cpu_polymult]\nformat = 1\nmatrix = [\n" +
                        "".join(json.dumps(row) + ",\n" for row in matrix) + "]\n", encoding="utf-8")

    publish()
    tuned, log = execute("forced")
    assert not tuned["eds-cache"] and not tuned["spectrum-reuses"] and b"kernel_overrides=" in log
    assert tuned["planned-bytes"] <= base["planned-bytes"]
    # The fixed Auto B2 endpoint must use the same cache decision without
    # writing a whole-curve timing into a read-only profile.
    queue = out / "queue.toml"
    queue.write_text(
        'config_version=4\n[shared]\nworktodo_file="worktodo.txt"\nfinished_file="finished.txt"\n'
        'log_file=""\ncpu_affinity="auto"\ntune_file="replay.toml"\n[stage2]\n'
        'stage2_save_dir="."\nstage2_results_file="queue.jsonl"\ncpu_backend="eds-gw"\n'
        'cpu_memory_mib=256\nb2_round_chain=false\ntune_runtime_enabled=false\n'
        'auto_min_b2=3100000000\nauto_max_b2=3100000000\n', encoding="ascii")
    # The queue also enforces B2 <= 1,000,000 * B1.
    save_point(out / "queue.save", (1 << 4423) - 1, 4000)
    (out / "worktodo.txt").write_text('ECMSTAGE2PART=1,2,4423,-1,"queue.save",0,0,1\n', encoding="ascii")
    before = path.read_bytes()
    result = subprocess.run([exe, "stage2", "--target", "cpu", "--config", queue, "--threads", "1",
                             "--d", "30030", "--once", "--gui-events"], cwd=out,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    (out / "queue.log").write_bytes(result.stdout)
    assert result.returncode == 0 and b"polymult_hits=1 " in result.stdout, result.stdout
    curve = json.loads((out / "queue.jsonl").read_text(encoding="utf-8"))
    assert curve["b2"] == 3100000000 and not curve["stage2-engine"]["eds-cache"]
    assert re.search(rb"probe_overrides=[1-9][0-9]*\b", result.stdout), result.stdout
    count = re.compile(rb"cpu-polymult: kernel_overrides=(\d+)")
    assert count.search(log)[1] == count.search(result.stdout)[1], result.stdout
    assert path.read_bytes() == before
    for row in matrix[1:]:
        row[columns.index("library")] += "-stale"
    publish()
    stale, log = execute("stale")
    assert stale["eds-cache"] and b"kernel_overrides=" not in log


if __name__ == "__main__":
    main()
