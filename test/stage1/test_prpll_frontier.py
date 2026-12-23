"""Check wide Mersenne PRP segments and P-1 extensions on an isolated GPU worker."""
import argparse
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

from test_pm1_stage1_crt import endpoint, prime_file, prime95_name, setup
from test_pm1_stage1_prpll import correlated_residue


P = 150000083


def record(name, body):
    data = f"ECM-PRPCF/1 M{P} base=3 {name}\n".encode() + body
    table = []
    for value in range(256):
        for _ in range(8):
            value = (value >> 1) ^ (0x82f63b78 if value & 1 else 0)
        table.append(value)
    crc = 0xffffffff
    for byte in data:
        crc = (crc >> 8) ^ table[(crc ^ byte) & 255]
    return data + struct.pack("<I", crc ^ 0xffffffff)


def prp_segments(exe, root, backend, device):
    # Synthetic segment only. Stop at the first power-10 point, without
    # generating a result. 2^(p-1) + 3 represents 7/2 modulo M_p.
    end = (P + 1023) // 1024
    size = (P + 7) // 8
    seed = (1 << (P - 1)) + 3
    resume = record("resume", struct.pack("<II", end - 4, 0) + seed.to_bytes(size, "little"))
    name = f"X-{end}.bin"
    whole, fraction = divmod(7**16, 1 << 16)
    expected = record(name, (whole + (fraction << (P - 16))).to_bytes(size, "little"))
    for kind in (71, 74):
        case = root / f"prp-{kind}"
        cache = case / f"M{P}-3"
        cache.mkdir(parents=True)
        (cache / "resume").write_bytes(resume)
        cmd = [exe, "prpcf", str(P), str(2*P+1), "--gpu-backend", backend, "--device", str(device),
               "--type", str(kind), "--cache", case, "--out", case, "--stop-after", str(end)]
        job = subprocess.run(cmd, cwd=case, capture_output=True, text=True, timeout=240)
        assert job.returncode == 3 and f"starting at {end-4}/" in job.stderr, job.stderr
        assert f"type={kind} " in job.stderr and f"verified {end}/{P} errors=0" in job.stderr, job.stderr
        assert (cache / name).read_bytes() == expected
        assert not (case / f"M{P}.json").exists()
        print(f"{backend} M{P} PRP type {kind} verified synthetic segment at first proof point", flush=True)


def extension(exe, root, backend, device, p, kind, length=0, seed=None):
    case, line = setup(root, f"pm1-{p}-{kind}", device, p, 3, kind, length)
    config = case / "ecm.toml"
    settings = config.read_text().replace('target="gpu"', f'target="gpu"\nstage1_gpu_backend="{backend}"')
    if not kind:
        settings = settings.replace("ntt_type_pm1=0\n", "")
    config.write_text(settings)
    # B1=2 -> 3 cubes the supplied point. Check all bits and the Prime95 handoff.
    assert prime95_name(p) == f"m{p}"
    (case / "prime95" / prime95_name(p)).write_bytes(seed or prime_file(p, 2, (1 << p) - 3))
    job = subprocess.run([exe, "--config", config], cwd=case, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, errors="replace", timeout=240)
    log = job.stdout
    fallback = seed is not None and kind == 74
    assert job.returncode == 0 and f"P-1 verified k=2/2 errors={int(fallback)}" in log, log
    if fallback:
        assert "switching from guarded FFT323161 to FFT3161 at verified k=1" in log, log
    plan = next(line for line in log.splitlines() if "pm1_stage1_ntt:" in line)
    assert re.search(rf"(shape|type)={kind or 71}[: ]", plan), plan
    n = int(re.search(r"length=(\d+)", plan)[1])
    assert n > 1048576 and (not length or n == length), plan
    residue, digest = endpoint(case, p, 3, line)
    if seed is not None:
        return digest
    assert residue == (1 << p) - 9
    print(f"{backend} M{p} P-1 {n//1024}K verified extension and handoff", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--backend", choices=("cuda", "opencl"), required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    exe = args.exe.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="prpll-frontier-") as tmp:
        root = Path(tmp)
        os.environ.setdefault("ECM_PRPLL_KERNEL_CACHE_DIR", str(root / "kernel"))
        prp_segments(exe, root, args.backend, args.device)
        for p, kind, length in ((P, 0, 0), (P, 74, 0), (260046847, 71, 8388608)):
            extension(exe, root, args.backend, args.device, p, kind, length)
        if args.backend == "cuda":
            # Stress the approximate quotient with aligned positive digits.
            guard = root / "guard"
            guard.mkdir()
            seed = prime_file(P, 2, correlated_residue(P, 3145728))
            recovered = extension(exe, guard, "cuda", args.device, P, 74, 3145728, seed)
            exact = extension(exe, guard, "cuda", args.device, P, 71, seed=seed)
            assert recovered == exact
            print("CUDA guarded type 74 recovery matches exact type 71 handoff")
