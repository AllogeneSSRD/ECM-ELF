"""Chord addition on the 7/25 twist. Compare an independent type20 NTT with integer formulas."""

from fractions import Fraction as F
from math import gcd, lcm
from random import Random

from plane_isogeny import models, mod, apply, mixed, prep, limit, LENGTHS, Q
from plane_ntt import Weighted, MODULI
from plane_panel import run

BASIS = ((12, 35, 6, 36, -33), (10, 20, 33, 15, -26))
SPARSE = ((48, 35, 4, 24, -62), (15, 20, 22, 10, -15))


def point_in_basis(r, s, n):
    h, i, j, l, u = BASIS[0]
    # In these coordinates 22*x-4*z = 1.
    assert 22 * j + 4 * u == 0
    scale = pow(-22 * l - 4 * h, -1, n)
    return ((j * r - l) * scale % n, s * (h * j - l * u) // i * scale % n, (h - u * r) * scale % n)


def coefficients(r, s, n):
    x, y, z = point_in_basis(r, s, n)
    assert (22 * x - 4 * z) % n == 1
    inv2 = (n + 1) // 2
    return (
        x,
        z,
        (3 * x - 4 * z) * inv2 % n,
        (-4 * x - 15 * z) * inv2 % n,
        (-15 * x + 54 * z) * inv2 % n,
        y,
    )


def polar(point, r, s, n):
    X, Y, Z = point
    x, z, a, b, c, y = coefficients(r, s, n)
    U, V, W, H, J = (
        v % n
        for v in (
            Y * z - Z * y,
            X * y - Y * x,
            Z * x - X * z,
            a * X + b * Z + 11 * y * Y,
            b * X + c * Z - 2 * y * Y,
        )
    )
    G = (Y + 2 * U + 11 * V) % n
    return ((W * J - V * G) % n, (U * J - V * H) % n, (U * G - W * H) % n)


# Each row reconstructs x,z,A,B,C from an affine combination of stored words.
# Its first entry is a fixed curve constant shared across all digits.
LAYOUTS = {
    4: ((F(1, 4), -3, 0, -5), (0, 0, 0, 1), (0, 1, 0, 0), (0, 0, 1, 0), (F(-1, 4), -4, -2, 3)),
    3: ((F(7, 72), -5, 1), (F(-5, 36), 12, -2), (0, 8, -2), (0, -1, -2), (F(-2, 3), 6, 6)),
    2: ((0, 4), (F(-1, 4), 22), (F(1, 2), -38), (F(15, 8), -173), (F(-27, 4), 564)),
}


def encode(coeff, n, size):
    x, z, a, b, c, y = coeff
    if size == 4:
        return a, b, z, y
    if size == 3:
        d = (a - b) * pow(9, -1, n) % n
        return d, (-(b + d) * pow(2, -1, n)) % n, y
    if size == 2:
        return x * pow(4, -1, n) % n, y
    raise ValueError(size)


def digits(w, x):
    return [(x >> a) % (1 << (b - a)) for a, b in zip(w.bits, w.bits[1:])]


def balanced_digits(w, x):
    raw = digits(w, x)
    widths = [b - a for a, b in zip(w.bits, w.bits[1:])]
    high = [d >> (width - 1) for d, width in zip(raw, widths)]
    return [d - (high[i] << width) + high[i - 1] for i, (d, width) in enumerate(zip(raw, widths))]


def full_convolution(w):
    """Return a linear-time product envelope for one fixed, possibly signed coefficient vector."""
    L = w.length
    p = w.n.bit_length()
    step = 1 << (p // L)
    rem = p % L
    order = [(-p * j) % L for j in range(L)]

    def times_full(values):
        sums = [0] * (L + 1)
        for k, value in zip(order, values):
            sums[k + 1] += value
        for j in range(L):
            sums[j + 1] += sums[j]
        # For output slack k and RHS slack t, the LHS slack is (k-t) mod L.
        # Wrap doubles the product. A wide LHS digit has slack below rem.
        out = []
        for k in order:
            total = 2 * sums[L] - sums[k + 1]
            wide = sums[k + 1] - sums[max(0, k - rem + 1)]
            if k < rem:
                wide += 2 * (sums[L] - sums[L + k - rem + 1])
            out.append((step - 1) * total + step * wide)
        return out

    full = times_full(digits(w, w.n))
    assert max(full) == w.bound
    return times_full, full


def convolution_extremes(w):
    times_full, full = full_convolution(w)

    def certify(rows):
        # All inputs share the same digit widths. Min and max are reached
        # independently for each output digit, before adding a multiple of K.
        neg = times_full([sum(max(0, -v) for v in col) for col in zip(*rows)])
        pos = times_full([sum(max(0, v) for v in col) for col in zip(*rows)])
        bias = max((a + b - 1) // b for a, b in zip(neg, full))
        return bias, max(a + bias * b for a, b in zip(pos, full))

    return certify


def linear(values, factors):
    return [sum(x * y for x, y in zip(col, factors)) for col in zip(*values)]


def reconstruct(words, constants, size, sign):
    x, z, a, b, c = (
        linear([offset, *words[:-1]], (1, *row[1:]))
        for row, offset in zip(LAYOUTS[size], constants)
    )
    y = [sign * v for v in words[-1]]
    return x, z, a, b, c, y


def certify_entry(w, words, constants, size, sign, certify):
    x, z, a, b, c, y = reconstruct(words, constants, size, sign)
    neg = lambda v: [-t for t in v]
    return [
        certify(row)
        for row in (
            (z, neg(y)),
            (y, neg(x)),
            (x, neg(z)),
            (a, b, [11 * t for t in y]),
            (b, c, [-2 * t for t in y]),
        )
    ]


def spectral_add(w, point, entry, constants, size, sign, checks, sparse=False, balanced=False):
    if balanced and (sparse or w.n.bit_length() // w.length < 6):
        raise ValueError("balanced addition requires common basis and at least 6 bits per digit")
    if max(upper for _, upper in checks) >= Q or (8 if balanced else 15) * w.bound >= Q:
        raise ValueError("unsafe CRT length")
    w.count = [0, 0]
    if balanced:
        X, Y, Z = (w.forward_digits(balanced_digits(w, v)) for v in point)
    else:
        X, Y, Z = map(w.forward, point)

    def stage1(q, j):
        x, z, a, b, c, y = reconstruct([v[j] for v in entry], [v[j] for v in constants], size, sign)
        out = [[] for _ in range(5)]
        for A, B, C, t, u, v, d, e, f, k in zip(X[j], Y[j], Z[j], x, z, a, b, c, y, w.bias[j]):
            sy = f * B
            values = (
                B * u - C * f,
                A * f - B * t,
                C * t - A * u,
                A * v + C * d + 11 * sy,
                A * d + C * e - 2 * sy,
            )
            for dst, val, (bias, _) in zip(out, values, checks):
                dst.append((val + bias * k) % q)
        return out

    spectra = zip(*(stage1(q, j) for j, q in enumerate(MODULI)))

    def retransform(row, upper):
        value = w.inverse(row, F(upper, w.bound))
        return w.forward_digits(balanced_digits(w, value)) if balanced else w.forward(value)

    U, V, W, H, J = (retransform(row, upper) for row, (_, upper) in zip(spectra, checks))
    direct = sparse and 60 * w.bound < Q

    def stage2(q, j):
        out = [[], [], []]
        for u, v, t, h, d, y, k in zip(U[j], V[j], W[j], H[j], J[j], Y[j], w.bias[j]):
            g = y + 2 * u + 11 * v
            x = t * d - v * g
            z = u * g - t * h
            if balanced:
                out[0].append((x + 4 * k) % q)
                out[1].append((u * d - v * h + 4 * k) % q)
                out[2].append((z + 4 * k) % q)
                continue
            out[0].append((x + 14 * k) % q)
            out[1].append(((2 if sparse else 1) * (u * d - v * h + k)) % q)
            out[2].append(((3 * z - x + 4 * k) if direct else (z + k)) % q)
        return out

    rows = zip(*(stage2(q, j) for j, q in enumerate(MODULI)))
    result = tuple(
        w.inverse(row, cap)
        for row, cap in zip(
            rows, (8, 8, 8) if balanced else (15, 4 if sparse else 2, 60 if direct else 15)
        )
    )
    assert w.count == [8, 8]
    if sparse and not direct:
        x, y, z = result
        return x, y, (3 * z - x) % w.n
    return result


def check_dictionary(curve, p, length, size):
    w = Weighted(p, length)
    n = w.n
    cert = convolution_extremes(w)
    fixed = [mod(row[0], n) for row in LAYOUTS[size]]
    constants = [digits(w, v) for v in fixed]
    cs = [w.forward(v) for v in fixed]
    table = curve.dictionary(n, 8)
    worst = 0
    rng = Random(20261214 + p)
    for index, (r, s) in table.items():
        coeff = coefficients(r, s, n)
        entry = encode(coeff, n, size)
        arrays = [digits(w, t) for t in entry]
        for row, target in zip(LAYOUTS[size], coeff):
            assert (mod(row[0], n) + sum(v * t for v, t in zip(row[1:], entry))) % n == target
        for sign in (-1, 1):
            checks = certify_entry(w, arrays, constants, size, sign, cert)
            high = max(upper for _, upper in checks)
            worst = max(worst, high)
            if index in (1, 127) and high < Q:
                point = (n, n, n) if index == 1 else tuple(rng.randrange(n) for _ in range(3))
                sparse = index == 127
                result = spectral_add(
                    w, point, [w.forward(t) for t in entry], cs, size, sign, checks, sparse
                )
                want = polar_sparse if sparse else polar
                assert result == want(point, r, sign * s, n)
                if index == 127 and size == 3:
                    # A full nonzero column, starting from a genuine curve point.
                    h, i, j, l, u = SPARSE[0]
                    P = ((j * r - l) * i % n, s * (h * j - l * u) % n, (h - u * r) * i % n)
                    maps = schedule(curve)
                    assert spectral_double(w, P, False) == curve.double(P, n)
                    mid = spectral_double(w, P, True)
                    assert mid == apply(maps[1], apply(maps[0], P, n), n)
                    entry_spec = [w.forward(t) for t in entry]
                    result = spectral_add(w, mid, entry_spec, cs, size, sign, checks, True)
                    assert result == polar_sparse(mid, r, sign * s, n)
                    curve.configure(curve.k, BASIS)
    print(
        "dictionary",
        p,
        length,
        size,
        "first layer max/Q",
        round(worst / Q, 6),
        "safe",
        worst < Q,
        flush=True,
    )
    return worst


def spectral_double(w, point, nonzero):
    # The raw products below are evaluated only in the two prime fields.
    # Bias and CRT bounds refer to the fully expanded integer polynomials.
    w.count = [0, 0]

    def layer(j, q, second):
        out = [[], [], []]
        for x, y, z, k in zip(X[j], Y[j], Z[j], w.bias[j]):
            c = y * y
            if not second:
                a = (x + z) * (x - z)
                b = x * z
                values = (2 * a - c - 2 * b + 5 * k, y * (11 * x + 2 * z), 5 * (c - b + k))
            else:
                a = x * (2 * x - z)
                b = z * (2 * z + 3 * x)
                t = y * (2 * z - 5 * x) + 5 * k
                if nonzero:
                    values = (-2 * (a + b + c) + 14 * k, t, -2 * (a + c) + 6 * k)
                else:
                    values = (-(a + b + c) + 7 * k, t, -2 * (a + c) + b + 6 * k)
            for dst, v in zip(out, values):
                dst.append(v % q)
        return out

    for second in (False, True):
        X, Y, Z = map(w.forward, point)
        spectra = zip(*(layer(j, q, second) for j, q in enumerate(MODULI)))
        caps = ((14, 7, 8) if nonzero else (7, 7, 13)) if second else (7, 13, 10)
        point = tuple(w.inverse(row, cap) for row, cap in zip(spectra, caps))
    assert w.count == [6, 6]
    return point


def polar_sparse(point, r, s, n):
    x, y, z = polar(point, r, s, n)
    return x, 2 * y % n, (3 * z - x) % n


def schedule(c):
    # Nonzero columns finish their doubling in the original basis.
    c.configure(c.k, (BASIS[0], SPARSE[1]))
    end = c.maps[1]
    c.configure(c.k, SPARSE)
    assert c.bound == 13
    return c.maps[0], end


def check_group(c):
    n = 1000003
    maps = schedule(c)
    for line in run("pi_check()").splitlines()[-4:]:
        j, k, x, y = map(int, line.split(","))
        assert j == 5
        X, Y, Z = c.scalar(k, n, 4, polar_sparse, maps)
        assert Z and (X - x * Z) % n == (Y - y * Z * Z) % n == 0

    c.configure(c.k, BASIS)
    table = c.dictionary(n, 8)
    rng = Random(70025)
    a, b = mod(c.a, n), mod(c.b, n)
    point = (1, 2, 3)
    # For arbitrary triples the polar homogeneous polynomials agree with
    # the reduced chord law up to an overall scalar.
    for r, s in table.values():
        for sign in (-1, 1):
            rows = prep(mixed(a, b, r, sign * s), BASIS[0], BASIS[0])
            for _ in range(5):
                point = tuple(rng.randrange(n) for _ in range(3))
                left = apply(rows, point, n)
                right = polar(point, r, sign * s, n)
                assert any(right) and any(left)
                assert all(
                    (left[i] * right[j] - left[j] * right[i]) % n == 0
                    for i, j in ((0, 1), (1, 2), (2, 0))
                )
            P = point_in_basis(r, sign * s, n)
            assert polar(P, r, sign * s, n) == (0, 0, 0)
            X, Y, Z = polar(P, r, -sign * s, n)
            assert X == Z == 0 and Y
    print("640 polynomial comparisons, 128 equal/opposite pairs, 4 PARI scalars passed", flush=True)
    for p, b1, m, expected in [
        (5231, 17, 1, 10463),
        (15889, 89, 1, 970976791),
        (18313, 25, 601, 30765841),
    ]:
        maps = schedule(c)
        modulus = 2**p - 1
        for t in sorted({1, m}):
            x, y, z = c.scalar(48 * lcm(*range(1, b1 + 1)) * t, modulus, 8, polar_sparse, maps)
            found = gcd(z, modulus)
            assert found == (expected if t == m else 1) and gcd(x, found) == 1
            print("scalar", p, b1, t, found, flush=True)


def check_bounds():
    # Cross-check the per-digit envelope against direct cyclic convolution.
    rng = Random(900)
    for p, L in [(5231, 256), (18313, 768), (18555, 768), (5000, 256)]:
        w = Weighted(p, L)
        rows = [[rng.randrange(-1000, 1000) for _ in range(L)] for _ in range(3)]
        full = digits(w, w.n)

        def product(vec):
            out = [0] * L
            for i, x in enumerate(full):
                for j, y in enumerate(vec):
                    t = (i + j) % L
                    shift = w.bits[i] + w.bits[j] - w.bits[t] - (p if i + j >= L else 0)
                    out[t] += (x * y) << shift
            return out

        K = product(full)
        lo = product([sum(max(0, -x) for x in col) for col in zip(*rows)])
        hi = product([sum(max(0, x) for x in col) for col in zip(*rows)])
        bias = max((x + k - 1) // k for x, k in zip(lo, K))
        assert convolution_extremes(w)(rows) == (bias, max(x + bias * k for x, k in zip(hi, K)))
    primes = list(map(int, run("forprime(p=5000,20000,print(p))").split()))

    def plans(cap):
        bounds = [limit(L, cap) for L in LENGTHS]
        return [next(i for i, bound in enumerate(bounds) if p <= bound) for p in primes]

    base = plans(4)
    for cap in [13, 15, 24, 60, 741]:
        print("cap", cap, "same length", sum(i == j for i, j in zip(plans(cap), base)), flush=True)


def check():
    c = models()[-1]
    assert c.k == F(7, 25)
    check_group(c)
    check_bounds()
    c.configure(c.k, BASIS)
    for p, L in [(5231, 256), (15889, 768), (18313, 768), (18553, 768)]:
        for size in [4, 3, 2]:
            high = check_dictionary(c, p, L, size)
            if size == 4:
                assert high < Q


if __name__ == "__main__":
    check()
