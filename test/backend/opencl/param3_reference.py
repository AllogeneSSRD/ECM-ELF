"""Independent integer PARAM3 ladder and canonical ECM save reader."""

from math import gcd


def reference(n, sigma, scalar, factors=None):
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
    if d > 1:
        if factors is not None:
            factors[sigma] = d
        return d
    return x * pow(z, -1, n) % n


def saved(path):
    rows = [dict(item.strip().split("=", 1) for item in line.strip(";\n").split(";") if "=" in item)
            for line in path.read_text(encoding="utf-8", errors="surrogateescape").splitlines()]
    assert all(row["PARAM"] == "3" for row in rows)
    result = {int(row["SIGMA"]): int(row["X"], 16) for row in rows}
    assert len(result) == len(rows)
    return result
