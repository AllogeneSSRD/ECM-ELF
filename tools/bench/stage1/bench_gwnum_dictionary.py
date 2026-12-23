"""Explore fractional signed-digit windows using the Edwards NAF DLL.

Times cover native table preparation and multiplication separately. No queue,
checkpoint or automatic window changes. Inputs must admit affine normalization.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'test/stage1'))

import argparse
import ctypes as ct
import hashlib
from itertools import accumulate
import json
import math
import random
import time

from bench_gwnum_naf import DictionaryApi, Ptr, U32

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "test"))
from test_edwards_gpu_pipeline import edwards_coordinates


def exponent(b1):
    """48*lcm(1..B1), assembled by a product tree of maximal prime powers."""
    sieve = bytearray([1]) * (b1 + 1)
    for i in range(2, math.isqrt(b1) + 1):
        if sieve[i]:
            sieve[i*i::i] = bytes((b1-i*i)//i + 1)
    parts = [48]
    for p in range(2, b1+1):
        if sieve[p]:
            power = p
            while power*p <= b1:
                power *= p
            parts.append(power)
    while len(parts) > 1:
        parts = [math.prod(parts[i:i+16]) for i in range(0, len(parts), 16)]
    return parts[0]


def encode(k, entries):
    """Return MSB-first odd signed digits. Consume one extra bit if both signs fit."""
    if not 2 <= entries <= 1024 or k < 1:
        raise ValueError("need positive scalar and 2..1024 entries")
    limit = 2*entries-1
    width = limit.bit_length()
    radix = 1 << width
    digits = [0]*(k.bit_length()+1)
    # A window needs at most 12 bits plus the byte offset.
    raw = k.to_bytes((k.bit_length()+7)//8+3, "little")
    carry = pos = last = 0
    while pos < len(digits):
        offset = pos >> 3
        value = (int.from_bytes(raw[offset:offset+3], "little") >> (pos & 7)) + carry
        if not value & 1:
            # An even low bit leaves the incoming carry unchanged.
            pos += 1
            continue
        digit = value & (radix-1)
        if digit > limit or (radix-digit <= limit and value & radix):
            digit -= radix
        digits[pos] = digit
        last = pos
        carry = int(digit < 0)
        pos += width
    return digits[last::-1]


def minimum_adds(k, entries):
    """Exact minimum Hamming weight for this odd alphabet, O(entries * bits).

    For a suffix with low bit b and carry c, the next carry is (b+c-d)/2.
    Even b+c forces d=0. Odd b+c admits 2*entries consecutive carries,
    always including 0. Two running minima cover all those ranges.
    """
    limit = 2*entries-1
    # At the top, any nonzero residual carry fits in one shifted digit.
    cost = [1]*limit + [0] + [1]*limit
    for bit in bin(k)[2:]:
        left = list(accumulate(cost[limit::-1], min))
        right = accumulate(cost[limit:], min)
        odd = [1+min(lo, hi) for lo, hi in zip(reversed(left), right)]
        nxt = [0]*len(cost)
        if bit == "0":
            nxt[::2] = odd
            nxt[1::2] = cost[entries:3*entries-1]
        else:
            nxt[::2] = cost[entries:3*entries]
            nxt[1::2] = odd[1:]
        cost = nxt
    return cost[limit]


def verify(k, digits, entries):
    # Reconstruct from signed limbs in small blocks.
    acc = 0
    for i in range(0, len(digits), 512):
        block = digits[i:i+512]
        limb = 0
        for digit in block:
            if digit and (not digit & 1 or abs(digit) >= 2*entries):
                raise ValueError("invalid digit")
            limb = 2*limb + digit
        acc = (acc << len(block)) + limb
    if acc != k:
        raise ValueError("invalid scalar expansion")


class Plan:
    def __init__(self, api, p, entries):
        self.api = api
        self.n = (1 << p)-1
        self.words = (p+31)//32
        self.err = (ct.create_string_buffer(256), 256)
        self.ctx = api.create(self.pack(self.n), self.words, p, entries, *self.err)
        if not self.ctx:
            raise RuntimeError(self.err[0].value)
        self.xyz = self.pack(0, 1, 1)
        self.product = self.pack(0)
        self.out = self.pack(0, 0, 0)

    def pack(self, *values):
        raw = b"".join(x.to_bytes(4*self.words, "little") for x in values)
        return (U32*(len(raw)//4)).from_buffer_copy(raw)

    def check(self, status):
        if status:
            raise RuntimeError(self.err[0].value)

    def prepare(self, seed):
        start = time.perf_counter()
        self.check(self.api.prepare(self.ctx, seed, self.product, *self.err))
        return time.perf_counter()-start

    def finish(self, inverse):
        buf = self.pack(inverse)
        start = time.perf_counter()
        self.check(self.api.finish(self.ctx, self.xyz, buf, *self.err))
        return time.perf_counter()-start

    def advance(self, digits):
        self.check(self.api.advance(self.ctx, digits, len(digits), *self.err))

    def read(self):
        self.check(self.api.read(self.ctx, self.out, *self.err))
        buf = bytes(self.out)
        step = self.words*4
        return tuple(int.from_bytes(buf[i:i+step], "little") for i in range(0, len(buf), step))

    def close(self):
        self.api.destroy(self.ctx)


def get_api(dll):
    getter = dll.ecm_gwnum_naf_get_api
    getter.argtypes = [U32]
    getter.restype = ct.POINTER(DictionaryApi)
    ptr = getter(1)
    if not ptr or ptr.contents.size < ct.sizeof(DictionaryApi) or not ptr.contents.prepare or not ptr.contents.finish:
        raise RuntimeError("need GWNUM native dictionary API")
    return ptr.contents


def measure(args, dll):
    api = get_api(dll)
    n = (1 << args.bits)-1
    k = exponent(args.b1)
    d, x, y = edwards_coordinates(n, args.sigma)
    ref = None
    rng = random.Random(47)
    for i in range(args.repeat):
        for entries in rng.sample(args.entries, len(args.entries)):
            digits = encode(k, entries)
            verify(k, digits, entries)
            code = (ct.c_int16*len(digits))(*digits)
            plan = Plan(api, args.bits, entries)
            try:
                prep = plan.prepare(plan.pack(x, y, d))
                # Python inversion is outside the timed sections.
                reciprocal = pow(int.from_bytes(bytes(plan.product), "little"), -1, n)
                prep += plan.finish(reciprocal)
                start = time.perf_counter()
                plan.advance(code)
                loop = time.perf_counter()-start
                u, v, z = plan.read()
                if ref is None:
                    ref = u, v, z
                a, b, c = ref
                if not z or (u*c-a*z) % n or (v*c-b*z) % n or math.gcd(z, n) != 1:
                    raise ValueError(f"invalid or mismatched endpoint for {entries}")
                yield dict(trial=i, entries=entries, columns=len(code), adds=sum(map(bool, digits)),
                           prepare=prep, advance=loop, combined=prep+loop)
            finally:
                plan.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dll", type=Path, nargs="?")
    parser.add_argument("--counts", action="store_true", help="compare with exact minimum weight without loading a DLL")
    parser.add_argument("--bits", type=int, default=32749)
    parser.add_argument("--sigma", type=int, default=26)
    parser.add_argument("--b1", type=int, default=10000)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--entries", type=int, nargs="+", default=[32, 48, 64, 96, 128])
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if min(args.b1, args.sigma, args.repeat) < 1 or (not args.counts and args.bits < 10000):
        parser.error("need Mersenne exponent >= 10000 and positive arguments")
    if any(not 2 <= m <= 1024 for m in args.entries):
        parser.error("need 2..1024 entries")
    if args.counts:
        k = exponent(args.b1)
        for m in args.entries:
            digits = encode(k, m)
            verify(k, digits, m)
            print(json.dumps(dict(b1=args.b1, entries=m, columns=len(digits),
                                  adds=sum(map(bool, digits)), minimum=minimum_adds(k, m))), flush=True)
        return
    if not args.dll:
        parser.error("provide a DLL or use --counts")
    if args.cpu is not None:
        if not 0 <= args.cpu < 64 or not ct.WinDLL("kernel32").SetProcessAffinityMask(
                Ptr(-1), ct.c_size_t(1 << args.cpu)):
            parser.error("cannot pin CPU")
    dll = ct.CDLL(str(args.dll.resolve()))
    sha = hashlib.sha256(args.dll.read_bytes()).hexdigest()
    for row in measure(args, dll):
        print(json.dumps(dict(sha256=sha, bits=args.bits, b1=args.b1, sigma=args.sigma,
                              cpu=args.cpu, **row)), flush=True)


if __name__ == "__main__":
    main()
