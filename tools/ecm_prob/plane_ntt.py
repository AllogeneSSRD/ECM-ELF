"""Python oracle for type20 frequency fusion. No CUDA or performance measurement."""

from random import Random
from plane_isogeny import Q, F, apply, models, envelope, mod, mixed, prep

MODULI = (2143469569, 3984986113)
ROOTS = (387423399, 256742910)


def transform(a, roots, q, stride=1):
    size = len(a)
    if size <= 3:
        return [
            sum(x * roots[(i * j % size) * stride] for j, x in enumerate(a)) % q
            for i in range(size)
        ]
    even = transform(a[::2], roots, q, 2 * stride)
    odd = transform(a[1::2], roots, q, 2 * stride)
    half = size // 2
    return [(even[i % half] + roots[i * stride] * odd[i % half]) % q for i in range(size)]


class Weighted:
    def __init__(self, p, length):
        self.n = 2**p - 1
        self.length = length
        self.bound = envelope(p, length)
        self.bits = [(p * i + length - 1) // length for i in range(length + 1)]
        self.tables = []
        for q, r in zip(MODULI, ROOTS):
            omega = pow(7, (q - 1) // length, q)
            roots = [pow(omega, i, q) for i in range(length)]
            assert len(set(roots)) == length
            base = pow(r, 12288 // length * p, q)
            assert pow(base, length, q) == pow(2, p, q)
            weight = [pow(2, self.bits[i], q) * pow(base, -i, q) % q for i in range(length)]
            self.tables.append(
                (
                    roots,
                    [roots[-i] for i in range(length)],
                    weight,
                    [pow(length * w, -1, q) for w in weight],
                )
            )
        self.full = self.forward(self.n)
        self.bias = tuple([t * t % q for t in s] for s, q in zip(self.full, MODULI))
        self.count = [0, 0]
        assert self.inverse(self.bias, 1) == 0

    def forward(self, x):
        digits = [(x >> a) % (1 << (b - a)) for a, b in zip(self.bits, self.bits[1:])]
        return self.forward_digits(digits)

    def forward_digits(self, digits):
        if hasattr(self, "count"):
            self.count[0] += 1
        return tuple(
            transform([d * w % q for d, w in zip(digits, weight)], roots, q)
            for q, (roots, _, weight, _) in zip(MODULI, self.tables)
        )

    def inverse(self, spectrum, c):
        self.count[1] += 1
        assert c * self.bound < Q
        values = [
            [x * w % q for x, w in zip(transform(s, roots, q), weight)]
            for q, s, (_, roots, _, weight) in zip(MODULI, spectrum, self.tables)
        ]
        p, q = MODULI
        inv = pow(p, -1, q)
        coeff = [x + p * ((y - x) * inv % q) for x, y in zip(*values)]
        assert max(coeff) <= c * self.bound
        return sum(v << b for v, b in zip(coeff, self.bits)) % self.n

    def layer(self, point, rows=None):
        a, b, c = map(self.forward, point)
        products = [
            tuple([x * y % q for x, y in zip(u, v)] for u, v, q in zip(left, right, MODULI))
            for left, right in ((a, a), (b, b), (c, c), (a, b), (a, c), (b, c))
        ]
        if rows is None:
            return tuple(self.inverse(s, 1) for s in products)
        result = []
        for row in rows:
            bias = sum(-v for v in row if v < 0)
            spectrum = tuple(
                [
                    (bias * z + sum(x * y for x, y in zip(row, values))) % q
                    for z, *values in zip(self.bias[j], *(s[j] for s in products))
                ]
                for j, q in enumerate(MODULI)
            )
            result.append(self.inverse(spectrum, sum(map(abs, row))))
        return tuple(result)

    def add(self, point, rows):
        table = [[self.forward(v % self.n) for v in row] for row in rows]
        self.count = [0, 0]
        inputs = list(map(self.forward, self.layer(point)))
        result = []
        for row in table:
            spectrum = tuple(
                [
                    sum(x * y for x, y in zip(a, b)) % q
                    for a, b in zip(zip(*(s[j] for s in inputs)), zip(*(s[j] for s in row)))
                ]
                for j, q in enumerate(MODULI)
            )
            result.append(self.inverse(spectrum, 6))
        assert self.count == [9, 9]
        return tuple(result)


def check():
    curve = models()[-1]
    assert curve.k == F(7, 25)
    curve.configure(curve.k, ((12, 35, 6, 36, -33), (10, 20, 33, 15, -26)))
    assert curve.bound == 15
    rng = Random(20261213)
    for p, length in [(5231, 256), (15889, 768), (18313, 768), (18555, 768)]:
        w = Weighted(p, length)
        n = w.n
        a, b, r, s = (mod(t, n) for t in (curve.a, curve.b, *curve.start))
        rows = prep(mixed(a, b, r, s), curve.physical, curve.physical)
        for point in [(n, n, n), (0, n - 1, 1), tuple(rng.randrange(n) for _ in range(3))]:
            w.count = [0, 0]
            for layer in curve.maps:
                actual = w.layer(point, layer)
                assert actual == apply(layer, point, n)
                point = actual
            assert w.count == [6, 6]
            assert w.add(point, rows) == apply(rows, point, n)
        print(p, length, "3 input triples passed, [6+6,9+9]", 15 * w.bound / Q)


if __name__ == "__main__":
    check()
