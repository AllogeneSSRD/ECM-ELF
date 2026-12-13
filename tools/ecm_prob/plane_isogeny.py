"""Experimental translated isogeny doubling. No production dispatch or GPU timing."""

from fractions import Fraction as F
from itertools import product
from math import gcd, lcm
from plane_panel import run

Q = 2143469569 * 3984986113
LENGTHS = (192, 256, 384, 512, 768, 1024, 1536, 2048)


def integral(rows):
    d = lcm(*(F(v).denominator for row in rows for v in row))
    g = gcd(*(int(d * v) for row in rows for v in row))
    return tuple(tuple(int(v * d) // g for v in row) for row in rows)


def forms(a, b, k, last=False):
    # X^2, Y^2, Z^2, XY, XZ, YZ. Clear all three rows together.
    t = (2 if last else 4) * k
    return integral(
        ((-(a + 1) * k, b * k, k, 0, -2 * k, 0), (0, 0, 0, t, 0, -t), (3 - a, b, 1, 0, 2, 0))
    )


def mixed(a, b, r, s):
    return (
        (a * r + 1, r * b, -r * r, -2 * b * s, -r * (2 * a * r + r * r + 1), 2 * b * s * r),
        (
            s * (a + 3 * r),
            b * s,
            r * s,
            -(3 * r * r + 2 * a * r + 1),
            2 * s * (a * r + 1),
            r**3 - r - 2 * b * s * s,
        ),
        (-a - 3 * r, b, -(r**3), 0, 3 * r * r - 1, 0),
    )


def apply(rows, point, n):
    x, y, z = point
    products = tuple(t % n for t in (x * x, y * y, z * z, x * y, x * z, y * z))
    return tuple(sum(c * p for c, p in zip(row, products)) % n for row in rows)


def mod(t, n):
    return t.numerator * pow(t.denominator, -1, n) % n


def naf(k, w):
    digits = []
    while k:
        d = (k + (1 << (w - 1))) % (1 << w) - (1 << (w - 1)) if k & 1 else 0
        digits.append(d)
        k = (k - d) // 2
    return digits[::-1]


IDENTITY = ((1, 1, 1, 0, 0),) * 2


def measure(maps):
    a, b = (max(sum(map(abs, row)) for row in rows) for rows in maps)
    return max(a, b), a + b


# Matrix (h,i,j,l,u) acts by (hX+lZ, iY, uX+jZ).
# Substitute the input basis, then multiply by the adjugate of the output basis.
def prep(rows, s, t):
    h, i, j, l, u = s

    def adjust(row):
        a, b, c, d, e, f = row
        return (
            a * h * h + c * u * u + e * h * u,
            b * i * i,
            c * j * j + e * l * j + a * l * l,
            d * h * i + f * u * i,
            e * (h * j + l * u) + 2 * (a * h * l + c * u * j),
            f * i * j + d * l * i,
        )

    X, Y, Z = [adjust(r) for r in rows]
    h, i, j, l, u = t
    m = (
        tuple((j * x - l * z) * i for x, z in zip(X, Z)),
        tuple((h * j - l * u) * y for y in Y),
        tuple((h * z - u * x) * i for x, z in zip(X, Z)),
    )
    g = gcd(*(v for row in m for v in row))
    return tuple(tuple(v // g for v in row) for row in m)


def move(p, q):
    h, i, j, l, u = p
    a, b, c, d, e = q
    arr = h * a + l * e, i * b, j * c + u * d, h * d + l * c, u * a + j * e
    return tuple(v // gcd(*arr) for v in arr)


def attempt(maps, pair, ps, loops=4, compact=False):
    best = measure(maps)
    for iteration in range(loops):
        prev = best
        for p in ps:
            choices = [(1, 1, 1, 0, 0)]
            if p == 1:
                choices.extend((1, 1, 1, j, 0) for j in range(-2, 3) if j)
            else:
                for i in (1, p):
                    for j in range(-p // 2, p // 2 + 1):
                        choices.append((p, i, 1, j, 0))
                    choices.extend([(1, i, 1, 0, 0), (p, i, p, 0, 0)])
            if compact and p != 1:
                choices = [c for c in choices if c[3] >= -(p // 2) and c[3] < (p + 1) // 2]
                choices.extend((1, i, p, 0, 0) for i in (1, p))
            else:
                choices += [(j, i, h, u, l) for h, i, j, l, u in choices]
            choices = list(dict.fromkeys(choices))
            update = None
            for s, t in product(choices, repeat=2):
                m = prep(maps[0], s, t), prep(maps[1], t, s)
                cost = measure(m)
                if cost < best:
                    best = cost
                    update = (m, s, t)
            if update:
                maps, s, t = update
                pair = (move(pair[0], s), move(pair[1], t))
        if best == prev:
            break
    return best, pair, maps


class Plane:
    def __init__(self, k, b, bx, by, torsion):
        self.k, self.b, self.torsion = k, b, torsion
        self.a = a = 2 * (1 + k * k) / (1 - k * k)
        self.start = (bx / b, by / b**2)
        self.configure(k, IDENTITY)
        self.original = self.bound

    def configure(self, k, pair):
        sign = 1 if abs(k) < 1 else -1
        a, b = sign * self.a, sign * self.b
        v, u = 4 * k / (1 - k * k), -(1 + k) / (1 - k)
        s, t = pair
        self.maps = prep(forms(a, b, k), s, t), prep(forms(-2 * a / v, b / v, u, True), t, s)
        self.pair = pair
        self.shift = sign / u
        x, y, z, l, u = pair[0]
        self.physical = sign * x, y, z, sign * l, u
        self.bound = measure(self.maps)[0]

    def search(self):
        choices = []
        for k in (self.k, -self.k, 1 / self.k, -1 / self.k):
            self.configure(k, IDENTITY)
            ps = [1, 2, 3, 5, 7] + {161: [17, 23], 41: [29, 41]}.get(self.k.numerator, [])
            cost, pair, _ = attempt(self.maps, IDENTITY, ps, 3, True)
            choices.append((cost, k, pair))
            if self.k == F(7, 25):
                cost, pair, _ = attempt(self.maps, IDENTITY, [2, 2, 3, 3, 5, 7, 1])
                choices.append((cost, k, pair))
        _, k, pair = min(choices)
        self.configure(k, pair)
        print(self.k, "optimized", k, pair, self.original, "->", self.bound)

    def double(self, point, n):
        for rows in self.maps:
            point = apply(rows, point, n)
        return point

    def dictionary(self, n, w):
        # Affine table made independently using the tangent/chord law.
        a, b = (mod(t, n) for t in (self.a, self.b))
        x, y = (mod(t, n) for t in self.start)
        assert gcd(6 * b * (a * a - 4) * x * y, n) == 1
        assert (b * y * y - x * (x * x + a * x + 1)) % n == 0
        m = (3 * x * x + 2 * a * x + 1) * pow(2 * b * y, -1, n) % n
        x2 = (b * m * m - a - 2 * x) % n
        t = (m * (x - x2) - y) % n
        table = {}
        for h, i, jz, l, u in self.pair:
            assert gcd((h * jz - l * u) * i, n) == 1
        r, s = x, y
        for j in range(1, 1 << (w - 1), 2):
            table[j] = r, s
            if j + 2 < 1 << (w - 1):
                m = (s - t) * pow(r - x2, -1, n) % n
                prev, r = r, (b * m * m - a - r - x2) % n
                s = (m * (prev - r) - s) % n
        return table

    def scalar(self, scalar, n, w=4, addition=None, nonzero_maps=None):
        a, b, v = (mod(t, n) for t in (self.a, self.b, self.shift))
        h, i, jz, l, u = self.physical
        table = self.dictionary(n, w)
        if addition is None:

            def addition(point, r, s, n):
                rows = prep(mixed(a, b, r, s), self.physical, self.physical)
                return apply(tuple(tuple(c % n for c in row) for row in rows), point, n)

        point = ((v * jz - l) % n, 0, (h - u * v) % n)
        for d in naf(scalar, w):
            if d and nonzero_maps is not None:
                for rows in nonzero_maps:
                    point = apply(rows, point, n)
            else:
                point = self.double(point, n)
            if d:
                r, s = table[abs(d)]
                point = addition(point, r, s if d > 0 else -s, n)
        X, Y, Z = point
        X, Y, Z = (h * X + l * Z) % n, (i * Y) % n, (u * X + jz * Z) % n
        assert (b * Y * Y * Z - X * (X * X + a * X * Z + Z * Z)) % n == 0
        assert gcd(gcd(gcd(X, Y), Z), n) == 1, "exceptional point, replay required"
        # Undo V. If R=O the affine translation formula needs a separate branch.
        if Z == 0 and X == 0:
            return v, 0, 1
        assert gcd(gcd(X, Z), n) == 1, "partial infinity, split required"
        d = (X - v * Z) % n
        return (v * X - Z) % n, (1 - v * v) * Y * Z % n, d


def envelope(p, length):
    # Mirror weighted_coefficient_envelope for type20.
    g = gcd(p, length)
    period = length // g
    wide = (p % length) // g
    step = 1 << (p // length)
    return g * (
        (2 * period - 1) * (step - 1) ** 2
        + (2 * wide - bool(wide)) * 2 * (step - 1) * step
        + (bool(wide) + max(0, 2 * (2 * wide - period - 1))) * step**2
    )


def limit(length, c):
    return next(p - 1 for p in range(length, 32 * length + 1) if c * envelope(p, length) >= Q)


def models():
    return [
        Plane(*map(F, line.split(",")))
        for line in run(
            'for(i=1,#pi_models,print(strjoin(apply(t->Str(t),pi_models[i]),",")))'
        ).splitlines()
    ]


def check():
    curves = models()
    for curve in curves:
        curve.search()
    for line in run("pi_check()").splitlines():
        j, k, x, y = map(int, line.split(","))
        n = 1000003
        X, Y, Z = curves[j - 1].scalar(k, n)
        assert Z and (X - x * Z) % n == (Y - y * Z * Z) % n == 0, (j, k, X, Y, Z)
    print("PARI signed scalar checks passed")
    baseline = [limit(length, 4) for length in LENGTHS]
    print("AM", baseline)
    assert baseline[:6] == [5016, 6638, 9838, 13018, 19290, 25524]
    primes = list(map(int, run("forprime(p=5000,20000,print(p))").split()))
    assert len(primes) == 1593

    def minimum(p, bounds):
        return next(length for length, bound in zip(LENGTHS, bounds) if p <= bound)

    for curve in curves:
        limits = [limit(length, max(6, curve.bound)) for length in LENGTHS]
        eligible = sum(minimum(p, limits) == minimum(p, baseline) for p in primes)
        print(curve.k, curve.bound, limits, "same length", eligible)
        print(curve.maps)
    for j, p, b, f, expected in [
        (0, 5231, 19, 1, 10463),
        (0, 15889, 113, 19181, 970976791),
        (2, 18313, 5, 26699, 30765841),
        (4, 5231, 17, 1, 10463),
        (4, 15889, 89, 1, 970976791),
        (4, 18313, 25, 601, 30765841),
    ]:
        curve = curves[j]
        n = 2**p - 1
        scalar = 48 * lcm(*range(1, b + 1))
        for multiplier in sorted({1, f}):
            X, Y, Z = curve.scalar(scalar * multiplier, n, 8)
            found = gcd(Z, n)
            print(curve.k, p, b, multiplier, found)
            assert found == (expected if multiplier == f else 1) and gcd(X, found) == 1


if __name__ == "__main__":
    check()
