"""Check and time the Edwards NAF DLL kernels with deterministic synthetic residues.

Run on Windows x64. Column timings cover advance only. Dense signed digits exercise
extended doubling + mixed addition on every column. They are not a real wNAF.
"""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

U32 = ct.c_uint32
Ptr = ct.c_void_p
Buffer = ct.POINTER(U32)


class Api(ct.Structure):
    _fields_ = [
        ("size", U32),
        ("create", ct.CFUNCTYPE(Ptr, Buffer, U32, U32, U32, Ptr, U32)),
        ("reset", ct.CFUNCTYPE(ct.c_int, Ptr, Buffer, Buffer, Ptr, U32)),
        ("advance", ct.CFUNCTYPE(ct.c_int, Ptr, ct.POINTER(ct.c_int16), ct.c_size_t, Ptr, U32)),
        ("read", ct.CFUNCTYPE(ct.c_int, Ptr, Buffer, Ptr, U32)),
        ("destroy", ct.CFUNCTYPE(None, Ptr)),
    ]


class DictionaryApi(Api):
    _fields_ = [
        ("prepare", ct.CFUNCTYPE(ct.c_int, Ptr, Buffer, Buffer, Ptr, U32)),
        ("finish", ct.CFUNCTYPE(ct.c_int, Ptr, Buffer, Buffer, Ptr, U32)),
    ]


def reference(point, digit, table, n):
    x, y, z = point
    a, b = x*x % n, y*y % n
    e, g, h = 2*x*y % n, (a+b) % n, (a-b) % n
    f = (g-2*z*z) % n
    x, y, z = e*f % n, h*g % n, f*g % n
    if not digit:
        return x, y, z
    u, v, dxy, _ = table[abs(digit)//2]
    if digit < 0:
        u, dxy = -u, -dxy
    c = (e*h % n)*dxy % n
    return ((x*v+y*u) % n*(z-c) % n, (y*v-x*u) % n*(z+c) % n, (z-c)*(z+c) % n)


def measure(api, p, count, repeat, window):
    words = (p+31)//32
    n = (1 << p)-1
    rng = random.Random(p)
    entries = 1 << (window-2)
    point = tuple(rng.randrange(n) for _ in range(3))
    table = []
    for _ in range(entries):
        x, y, dxy = (rng.randrange(n) for _ in range(3))
        table.append((x, y, dxy, (x+y) % n))

    def pack(values):
        raw = b"".join(x.to_bytes(4*words, "little") for x in values)
        return (U32*(len(raw)//4)).from_buffer_copy(raw)

    error = ct.create_string_buffer(256)
    err = (error, len(error))
    modulus = pack([n])
    start = time.perf_counter_ns()
    ctx = api.create(modulus, words, p, entries, *err)
    create_ms = (time.perf_counter_ns() - start) / 1e6
    if not ctx:
        raise RuntimeError(error.value)

    def check(status):
        if status:
            raise RuntimeError(error.value)

    try:
        xyz = pack(point)
        values = pack(v for row in table for v in row)
        out = (U32*(3*words))()
        check(api.reset(ctx, xyz, values, *err))
        expected = point
        for part in ([0, 0, 1], [-3, 0], [1-2*entries, 2*entries-1, 0]):
            check(api.advance(ctx, (ct.c_int16*len(part))(*part), len(part), *err))
            for digit in part:
                expected = reference(expected, digit, table, n)
            check(api.read(ctx, out, *err))
            if bytes(out) != bytes(pack(expected)):
                raise ValueError(f"M{p} coordinate mismatch after {part}")
        signed = [rng.choice((-1, 1))*(2*rng.randrange(entries)+1) for _ in range(count)]
        columns = {
            "double": (ct.c_int16*count)(),
            "dense": (ct.c_int16*count)(*signed),
            "sparse": (ct.c_int16*count)(*(s if i % (window+1) == 0 else 0
                                          for i, s in enumerate(signed))),
        }
        # Splitting a run across calls must preserve even the projective
        # representative. Single-column calls always use ordinary doubling.
        for tail in (0, -3):
            run = (ct.c_int16*257)(*list(columns["sparse"])[:256])
            run[-1] = tail
            check(api.reset(ctx, xyz, values, *err))
            check(api.advance(ctx, run, len(run), *err))
            check(api.read(ctx, out, *err))
            endpoint = bytes(out)
            check(api.reset(ctx, xyz, values, *err))
            for digit in run:
                check(api.advance(ctx, (ct.c_int16*1)(digit), 1, *err))
            check(api.read(ctx, out, *err))
            if bytes(out) != endpoint:
                raise ValueError(f"M{p} chunk-dependent projective coordinates, tail={tail}")
        samples = {k: [] for k in columns}
        hashes = {}
        for i in range(repeat):
            for key in list(columns)[::1 if i % 2 == 0 else -1]:
                check(api.reset(ctx, xyz, values, *err))
                start = time.perf_counter_ns()
                check(api.advance(ctx, columns[key], count, *err))
                samples[key].append((time.perf_counter_ns()-start)/count/1000)
                check(api.read(ctx, out, *err))
                digest = hashlib.sha256(bytes(out)).hexdigest()
                if hashes.setdefault(key, digest) != digest:
                    raise ValueError(f"M{p} nondeterministic endpoint")
        # Measure the two DLL calls alone, excluding Python's batch inverse.
        # Use a nontrivial affine seed with d chosen to satisfy Edwards.
        build = []
        result = dict(p=p, window=window, columns=count, create_ms=create_ms, us=samples, dictionary_ms=build,
                      median_us={k: statistics.median(v) for k, v in samples.items()}, sha256=hashes)
        if p >= 10000 and api.size >= ct.sizeof(DictionaryApi):
            ext = ct.cast(ct.pointer(api), ct.POINTER(DictionaryApi)).contents
            product = (U32*words)()
            d = 19 * pow(64, -1, n) % n
            seed = pack([2, 4, d])
            for i in range(repeat):
                start = time.perf_counter_ns()
                check(ext.prepare(ctx, seed, product, *err))
                elapsed = time.perf_counter_ns() - start
                if not i:
                    total = int.from_bytes(bytes(product), "little")
                    try:
                        inv = pack([pow(total, -1, n)])
                    except ValueError:
                        # A non-unit product is a legitimate outcome for a
                        # composite Mersenne number. No affine timings exist.
                        result["dictionary_nonunit"] = True
                        return result
                elif int.from_bytes(bytes(product), "little") != total:
                    raise ValueError(f"M{p} nondeterministic dictionary product")
                start = time.perf_counter_ns()
                check(ext.finish(ctx, xyz, inv, *err))
                build.append((elapsed + time.perf_counter_ns() - start)/1e6)
            # Verify the indexing/sign and final affine normalization of 3P.
            u, v, w = reference((2, 4, 1), 1, [(2, 4, 8*d % n, 6)], n)
            iw = pow(w, -1, n)
            u, v = u*iw % n, v*iw % n
            triple = [None, (u, v, d*u*v % n, (u+v) % n)]
            check(api.advance(ctx, (ct.c_int16*1)(-3), 1, *err))
            check(api.read(ctx, out, *err))
            if bytes(out) != bytes(pack(reference(point, -3, triple, n))):
                raise ValueError(f"M{p} prepared dictionary mismatch")
        return result
    finally:
        api.destroy(ctx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path)
    parser.add_argument("--bits", type=int, nargs="+", default=[12511, 16319, 32749, 65521])
    parser.add_argument("--window", type=int, choices=range(3, 13), default=6)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--columns", type=int, default=2048)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if min(args.columns, args.repeat) < 1 or min(args.bits) < 3:
        parser.error("require positive columns and repeat, and bits >= 3")
    if args.cpu is not None:
        if not 0 <= args.cpu < 64 or not ct.WinDLL("kernel32").SetProcessAffinityMask(
                Ptr(-1), ct.c_size_t(1 << args.cpu)):
            parser.error("cannot pin logical CPU")
    dll = ct.CDLL(str(args.dll.resolve()))
    getter = dll.ecm_gwnum_naf_get_api
    getter.argtypes = [U32]
    getter.restype = ct.POINTER(Api)
    api = getter(1)
    if not api or api.contents.size < ct.sizeof(Api):
        raise RuntimeError("missing NAF v1")
    digest = hashlib.sha256(args.dll.read_bytes()).hexdigest()
    for p in args.bits:
        result = measure(api.contents, p, args.columns, args.repeat, args.window)
        print(json.dumps(dict(dll=digest, cpu=args.cpu, **result)), flush=True)


if __name__ == "__main__":
    main()
