"""Common-coordinate 7/25 double and chord addition, with optional balanced digits."""

from math import gcd, lcm
from random import Random
from plane_isogeny import LENGTHS, Q, apply, limit, mod, models, naf
from plane_ntt import MODULI, Weighted
from plane_polar import (
    BASIS,
    LAYOUTS,
    balanced_digits,
    certify_entry,
    coefficients,
    convolution_extremes,
    digits,
    encode,
    full_convolution,
    polar,
    spectral_add,
)
from plane_panel import run


def certify_balanced(w):
    # |digit| <= step/(2*step-2) times the all-ones digit.
    step = 1 << (w.n.bit_length() // w.length)
    if step < 64:
        raise ValueError("too few bits per digit")
    times_full, full = full_convolution(w)

    def certify(rows):
        majorant = times_full([sum(abs(t) for t in col) for col in zip(*rows)])
        radius = [(a * step) // (2 * step - 2) for a in majorant]
        beta = max((a + b - 1) // b for a, b in zip(radius, full))
        return beta, max(a + beta * b for a, b in zip(radius, full))

    return certify


def common_double(w, point, balanced):
    cap = 8 if balanced else 15
    if cap * w.bound >= Q or (balanced and w.n.bit_length() // w.length < 6):
        raise ValueError("unsafe double")
    w.count = [0, 0]

    def layer(j, q, second):
        out = [[], [], []]
        for x, y, z, k in zip(X[j], Y[j], Z[j], w.bias[j]):
            c = y * y
            if not second:
                a = x * (x - 3 * z)
                b = z * (3 * z - 2 * x)
                values = (a - 3 * b - 2 * c, y * (9 * x + 6 * z), 2 * a - b + 6 * c)
                offsets = (11, 0, 7)
            else:
                a = x * (3 * z - 5 * x)
                b = (2 * x + 3 * z) * (x - 3 * z)
                v = a - 2 * c
                values = (v + b, y * (3 * z - 6 * x), v)
                offsets = (14, 6, 7)
            for dst, val, bias in zip(out, values, offsets):
                dst.append((val + (4 if balanced else bias) * k) % q)
        return out

    for second in (False, True):
        if balanced:
            X, Y, Z = (w.forward_digits(balanced_digits(w, x)) for x in point)
        else:
            X, Y, Z = map(w.forward, point)
        spectra = zip(*(layer(j, q, second) for j, q in enumerate(MODULI)))
        point = tuple(w.inverse(row, cap) for row in spectra)
    assert w.count == [6, 6]
    return point


class Table:
    def __init__(self, w, affine, size, balanced):
        self.w, self.size, self.balanced = w, size, balanced
        self.rows = {}
        self.checks = {}
        self.cache = {}
        self.cert = certify_balanced(w) if balanced else convolution_extremes(w)
        split = balanced_digits if balanced else digits
        self.constants = [split(w, mod(row[0], w.n)) for row in LAYOUTS[size]]
        self.cs = [w.forward_digits(v) if any(v) else [[0] * w.length] * 2 for v in self.constants]
        for index, (r, s) in affine.items():
            coeff = coefficients(r, s, w.n)
            words = encode(coeff, w.n, size)
            arrays = [split(w, x) for x in words]
            for v, x in zip(arrays, words):
                assert sum(d << b for d, b in zip(v, w.bits)) % w.n == x
            self.rows[index] = arrays
            for sign in (-1, 1):
                self.checks[sign * index] = certify_entry(
                    w, arrays, self.constants, size, sign, self.cert
                )
        self.max_first = max(h for rows in self.checks.values() for _, h in rows)
        self.safe = max(self.max_first, (8 if balanced else 15) * w.bound) < Q

    def add(self, point, d):
        if not self.safe:
            raise ValueError("unsafe table")
        index = abs(d)
        if index not in self.cache:
            self.cache[index] = [self.w.forward_digits(row) for row in self.rows[index]]
        return spectral_add(
            self.w,
            point,
            self.cache[index],
            self.cs,
            self.size,
            1 if d > 0 else -1,
            self.checks[d],
            balanced=self.balanced,
        )


def replay(c, table, affine, b, multiplier, expected):
    w = table.w
    n = w.n
    h, i, j, l, u = c.physical
    v = mod(c.shift, n)
    point = ((v * j - l) % n, 0, (h - u * v) % n)
    ds = naf(48 * lcm(*range(1, b + 1)) * multiplier, 8)
    cost = 0
    for d in ds:
        new = common_double(w, point, table.balanced)
        cost += sum(w.count)
        assert new == c.double(point, n)
        point = new
        if d:
            r, s = affine[abs(d)]
            new = table.add(point, d)
            cost += sum(w.count)
            assert new == polar(point, r, s if d > 0 else -s, n)
            point = new
    X, Y, Z = point
    assert gcd(gcd(X, Y), gcd(Z, n)) == 1
    x, z = (h * X + l * Z) % n, (u * X + j * Z) % n
    assert gcd(gcd(x, z), n) == 1
    factor = gcd(x - v * z, n)
    assert factor == expected and gcd(v * x - z, factor) == 1
    nz = sum(bool(d) for d in ds)
    assert cost == 12 * len(ds) + 16 * nz
    print("full NTT", n.bit_length(), b, multiplier, len(ds), nz, cost, factor, flush=True)


def compare_boundaries():
    primes = list(map(int, run("forprime(p=5000,20000,print(p))").split()))

    def plans(cap):
        bounds = [limit(l, cap) for l in LENGTHS]
        return [next(i for i, b in enumerate(bounds) if p <= b) for p in primes]

    base = plans(4)
    for cap in (15, 8):
        print(
            "cap",
            cap,
            [limit(l, cap) for l in LENGTHS[:6]],
            "same length",
            sum(i == j for i, j in zip(base, plans(cap))),
            flush=True,
        )


def check():
    c = models()[-1]
    c.configure(c.k, BASIS)
    rng = Random(72625)
    compare_boundaries()
    for p, L, case in [
        (5231, 256, (17, 1, 10463)),
        (15889, 768, (89, 1, 970976791)),
        (18313, 768, (25, 601, 30765841)),
        (4889, 192, None),
        (6491, 256, None),
        (9631, 384, None),
        (12743, 512, None),
        (18899, 768, None),
    ]:
        w = Weighted(p, L)
        n = w.n
        affine = c.dictionary(n, 8)
        for signed in (False, True):
            if not signed and 15 * w.bound >= Q:
                continue
            for pt in (
                (0, n, n - 1),
                tuple(rng.randrange(n) for _ in range(3)),
                tuple(
                    sum(rng.choice([1 << (b - 1), (1 << (b - 1)) - 1]) for b in w.bits[1:])
                    for _ in range(3)
                ),
            ):
                assert common_double(w, pt, signed) == c.double(pt, n)
            for size in [3, 4] if signed else [3]:
                table = Table(w, affine, size, signed)
                print(
                    p,
                    L,
                    "balanced" if signed else "unsigned",
                    size,
                    "first/Q",
                    round(table.max_first / Q, 6),
                    "safe",
                    table.safe,
                    flush=True,
                )
                if signed and size == 4:
                    assert table.safe
                if not table.safe:
                    continue
                for d in (-127, 1):
                    r, s = affine[abs(d)]
                    got = table.add(pt, d)
                    assert got == polar(pt, r, s if d > 0 else -s, n)
                if case and signed and size == 3:
                    replay(c, table, affine, *case)


if __name__ == "__main__":
    check()
