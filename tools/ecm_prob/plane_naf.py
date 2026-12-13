"""GPU probe of the signed w=8 production prefix. Windows, CUDA 12.6, Python 3.14."""

import argparse
import csv
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
from io import StringIO
from math import prod
from statistics import median
from struct import pack
import subprocess

from plane_common import Table
from plane_cuda import BASE, BUILD, HERE, HEADER, build
from plane_isogeny import mod, models
from plane_ntt import Weighted
from plane_polar import BASIS, LAYOUTS, coefficients, encode, polar
from plane_panel import run

EXE = BUILD / "naf_probe.exe"


def prefix():
    powers = []
    B = 10**6
    sieve = bytearray(B + 1)
    for j in range(2, B + 1):
        if sieve[j]:
            continue
        if j * j <= B:
            sieve[j * j :: j] = b"\x01" * ((B - j * j) // j + 1)
        t = j
        while t * j <= B:
            t *= j
        powers.append(t)
    S = 48 * prod(powers)
    raw = S.to_bytes((S.bit_length() + 7) // 8, "little") + bytes(2)
    carry = 0
    digits = []
    for i in range(S.bit_length() + 1):
        j = i // 8
        lo = ((raw[j] + 256 * raw[j + 1]) >> (i % 8)) & 255
        v = lo + carry
        d = (v + 128) % 256 - 128 if v & 1 else 0
        carry = (carry + (lo & 1) - d) // 2
        digits.append(d)
    while not digits[-1]:
        digits.pop()
    assert not carry and len(digits) == 1442100 and sum(map(bool, digits)) == 160094
    return digits[::-1][:128]


def am_dictionary(n):
    _, d, x, y = [
        mod(Fraction(v), n)
        for v in run('print(strjoin(apply(v->Str(v),ecmf_model(2,1)[3][1..4]),","))')
        .strip()
        .split(",")
    ]

    def add(P, R):
        x, y = P
        a, b = R
        z = d * x * y * a * b % n
        return ((x * b + y * a) * pow(1 + z, -1, n) % n, (y * b - x * a) * pow(1 - z, -1, n) % n)

    step = add((x, y), (x, y))
    entries = {}
    for i in range(1, 128, 2):
        t = d * x * y % n
        assert (x * x + y * y - 1 - t * x * y) % n == 0
        entries[i] = (x, y, t)
        if i < 127:
            x, y = add((x, y), step)
    return entries


def reference(c, n, seq, seed, entries, am):
    pt = seed
    for d in seq:
        if am:
            x, y, z = pt
            a, b = x * x % n, y * y % n
            e, f, g, h = 2 * x * y % n, (a + b - 2 * z * z) % n, (a + b) % n, (a - b) % n
            pt = e * f % n, g * h % n, f * g % n
            if d:
                t = e * h % n
                x, y, z = pt
                u, v, w = entries[abs(d)]
                if d < 0:
                    u, w = -u, -w
                e, h = (x * v + y * u) % n, (y * v - x * u) % n
                f, g = (z - t * w) % n, (z + t * w) % n
                pt = e * f % n, g * h % n, f * g % n
        else:
            pt = c.double(pt, n)
            if d:
                r, s = entries[abs(d)]
                pt = polar(pt, r, s if d > 0 else -s, n)
    assert any(pt)
    return pt


def prepare(p, length, sequence):
    w = Weighted(p, length)
    n = w.n
    c = models()[-1]
    c.configure(c.k, BASIS)
    affine = c.dictionary(n, 8)
    ed = am_dictionary(n)
    h, i, j, l, u = c.physical
    v = mod(c.shift, n)
    seed = ((v * j - l) % n, 0, (h - u * v) % n)
    modes = ["am", "signed"] + ([] if p == 18899 else ["unsigned"])
    with (BUILD / "tables.bin").open("wb") as stream:

        def put(words):
            for value in words:
                stream.write(value.to_bytes(4 * ((p + 31) // 32), "little"))

        stream.write(pack("<5i", p, length, len(modes), len(sequence), 8))
        stream.write(pack(f"<{len(sequence)}i", *sequence))
        for name in modes:
            am = name == "am"
            put((0, 1, 1) if am else seed)
            put((0, 0, 0) if am else [mod(row[0], n) for row in LAYOUTS[3] if row[0]])
            if not am:
                tab = Table(w, affine, 3, name == "signed")
                if not tab.safe:
                    raise ValueError("unsafe polar dictionary")
            for idx in range(1, 128, 2):
                put(ed[idx] if am else encode(coefficients(*affine[idx], n), n, 3))
                for sign in (1, -1):
                    offsets = [0] * 5 if am else [o for o, _ in tab.checks[sign * idx]]
                    stream.write(pack("<5I", *offsets))
    return c, n, affine, ed, seed, modes


def bench(gpu, batch):
    seq = prefix()
    print("NAF", len(seq), [(i, d) for i, d in enumerate(seq) if d], flush=True)
    directory = BASE / ("naf_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    directory.mkdir()
    print(directory, flush=True)

    def smi():
        return subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(gpu),
                "--query-gpu=name,driver_version,power.limit,power.draw,temperature.gpu,clocks.sm,utilization.gpu",
                "--format=csv",
            ],
            text=True,
        )

    log = directory / "identity.txt"
    files = [
        EXE,
        HEADER,
        BUILD / "plane_probe.cuh",
        HERE / "plane_cuda.cu",
        HERE / "plane_naf.cuh",
        HERE / "plane_products.cuh",
        HERE / "plane_naf.py",
    ]
    log.write_text(
        smi()
        + "\n"
        + "\n".join(f"{f.name} {sha256(f.read_bytes()).hexdigest()}" for f in files)
        + "\n"
        + str(seq)
        + "\n"
    )
    for p, length in [(5231, 256), (15889, 768), (18313, 768), (18899, 768)]:
        c, n, affine, ed, seed, modes = prepare(p, length, seq)
        result = subprocess.run(
            [str(EXE), str(gpu), str(p), str(length), str(batch)],
            cwd=BUILD,
            text=True,
            capture_output=True,
        )
        if result.returncode:
            raise RuntimeError(result.stderr)
        data = "p,length,batch,path,round,mode,ms\n" + result.stdout
        (directory / f"{p}.csv").write_text(data)
        with log.open("a") as stream:
            stream.write(smi())
        samples = {}
        for row in csv.DictReader(StringIO(data)):
            samples.setdefault((int(row["path"]), row["mode"]), []).append(float(row["ms"]))
        size = 4 * ((p + 31) // 32)
        for path, digits in enumerate([seq, [d for d in seq if d]]):
            expected = {
                am: reference(c, n, digits, (0, 1, 1) if am else seed, ed if am else affine, am)
                for am in (True, False)
            }
            for name in modes:
                raw = (BUILD / f"{name}{path}").read_bytes()
                assert len(raw) == size * 3
                got = tuple(
                    int.from_bytes(raw[i : i + size], "little") % n
                    for i in range(0, len(raw), size)
                )
                assert got == expected[name == "am"], (p, path, name, "CPU mismatch")
                ts = samples[path, name]
                assert len(ts) == 24
                change = median(100 * (a / b - 1) for a, b in zip(ts, samples[path, "am"]))
                print(p, path, name, round(median(ts), 4), round(change, 3), flush=True)
        with log.open("a") as stream:
            stream.write(f"{p} verified both sequences\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    if not args.reuse:
        build(True)
    bench(args.gpu, args.batch)
