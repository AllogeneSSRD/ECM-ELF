"""Check the production Windows XDNA route against a CPU PARAM3 ladder."""

import argparse
from math import gcd, lcm
from pathlib import Path
import re
import subprocess


def reference(n, sigma, scalar):
    a24 = sigma * pow(1 << 32, -1, n) % n
    if a24 in (0, 1) or (8 * a24 + 1) % n == 0:
        return None

    def double(x, z):
        u = pow(x + z, 2, n)
        v = pow(x - z, 2, n)
        return u * v % n, (u - v) * (v + a24 * (u - v)) % n

    a, b = (2, 1), double(2, 1)
    for bit in bin(scalar)[3:]:
        ax, az = a
        bx, bz = b
        plus = (ax + az) * (bx - bz)
        minus = (ax - az) * (bx + bz)
        total = pow(plus + minus, 2, n), 2 * pow(plus - minus, 2, n) % n
        a, b = (total, double(*b)) if bit == "1" else (double(*a), total)
    x, z = a
    d = gcd(z, n)
    if d == n:
        return 0
    return d if d > 1 else x * pow(z, -1, n) % n


def saved(path):
    rows = [dict(item.strip().split("=", 1) for item in line.strip(";\n").split(";") if "=" in item)
            for line in path.read_text(encoding="utf-8").splitlines()]
    assert all(row["PARAM"] == "3" for row in rows)
    result = {int(row["SIGMA"]): int(row["X"], 16) for row in rows}
    assert len(result) == len(rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    exe, root = args.exe.resolve(strict=True), args.out.resolve()
    root.mkdir(parents=True)

    def execute(name, command, n=None, good=True, queue=None):
        run = root / name
        run.mkdir()
        config = run / "ecm.toml"
        config.write_text('config_version = 4\n[shared]\nworktodo_file = "worktodo.txt"\n'
                          'finished_file = "finished.txt"\nlog_file = ""\n'
                          '[stage1]\ntarget = "npu"\nparam = "m3"\nsigma = 20261203\n', encoding="utf-8")
        if queue is not None:
            (run / "worktodo.txt").write_text(queue + "\n", encoding="utf-8")
        result = subprocess.run([str(exe), "stage1", "--config", str(config), "--tmp-dir", str(run), *command],
                                cwd=run, input=f"{n}\n".encode() if n is not None else b"",
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
        (run / "run.log").write_bytes(result.stdout)
        assert (result.returncode == 0) == good, (name, result.returncode, result.stdout[-3000:])
        return run, result.stdout.decode("utf-8", errors="replace")

    def fixture(bits):
        return 65537 * ((1 << (bits - 17)) - 31)
    cases = (("default-512", fixture(512), 128, 20261203, 1024, 1, False),
             ("wide-2048", fixture(2048), 32, 20261203, 7, 12, True),
             ("multiple-batches", fixture(512), 16, 20261203, 1031, 1, True),
             ("small-composite", 35, 16, 3, 8, 1, True))
    for name, n, b1, sigma, count, torsion, explicit in cases:
        output = root / name / "out.save"
        extra = ["-gpucurves", str(count)] if explicit else []
        _, log = execute(name, ["--target", "npu", "-sigma", f"3:{sigma}", "--lcm", str(torsion),
                                "-save", str(output), *extra, str(b1), "0"], n)
        scalar = torsion * lcm(*range(1, b1 + 1))
        expected = {s: x for s in range(sigma, sigma + count) if (x := reference(n, s, scalar)) is not None}
        assert saved(output) == expected, name
        for factor in re.findall(r"factor\[\d+\]=(\d+)", log):
            assert 1 < int(factor) < n and n % int(factor) == 0
        assert "execution_target=npu" in log or "XDNA Stage1: completed" in log
        print(f"{name}: {len(expected)}/{count} PARAM3 save records match CPU", flush=True)

    queue_save = root / "queue" / "m3_m127_16.save"
    task = f'ECMSTAGE1=1,2,127,-1,"{queue_save.as_posix()}",2000,0,1'
    run, log = execute("queue", [], queue=task)
    current_queue = (run / "worktodo.txt").read_text(encoding="utf-8")
    assert task not in current_queue and "ECMSTAGE2=" not in current_queue
    assert "retaining XDNA PARAM3 save" in log
    assert "m3_m127_16.save" in (run / "finished.txt").read_text(encoding="utf-8")
    assert saved(queue_save) == {20261203: reference((1 << 127) - 1, 20261203, lcm(*range(1, 17)))}
    print("queue: completed worktodo item and validated PARAM3 save", flush=True)

    _, log = execute("invalid-width", ["--target", "npu", "16", "0"], fixture(2049), good=False)
    assert "2048 bits" in log
    _, log = execute("invalid-param", ["--target", "npu", "--param", "m0", "16", "0"], 35, good=False)
    assert "requires Montgomery PARAM3" in log
    print("validation: rejects wide modulus and wrong parameterization", flush=True)


if __name__ == "__main__":
    main()
