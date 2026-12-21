"""Stage 1 prefix coverage on known orders, plus an actual transient GCD.

Requires NumPy and the same two input panels as brent_panel.py.
"""
from math import gcd

import numpy as np

from brent_panel import B1, read_orders
from ecmath import batch_s, mont_ladd, montgomery_mul


def transient():
    n = 101*103
    d = 8*pow(2**32, -1, n) % n
    a = (4*d-2) % n
    for p, order in ((101, 13), (103, 112)):
        assert next(m for m in range(1, order+1)
                    if montgomery_mul(m, 2, a, p)[1] == 0) == order
    R, T = (2, 1), (9, (8+64*d) % n)
    m = 1
    for bit in bin(batch_s(7))[3:]:
        m = 2*m+int(bit)
        if bit == "0":
            T, R = mont_ladd(*R, *T, 2, 1, d, n)
        else:
            R, T = mont_ladd(*T, *R, 2, 1, d, n)
        assert gcd(R[1], n) == (101 if m % 13 == 0 else 1)
        print(m, R, gcd(R[1], n))


def digits(k, w):
    out = []
    while k:
        v = k % 2
        if w and v:
            half = 1 << (w-1)
            v = (k+half) % (2*half)-half
        out.append(v)
        k = (k-v)//2
    return out[::-1]


def scan(rows, name, multiplier, window):
    orders = np.array([r[1] for r in rows], dtype=np.int64)
    assert 128 < orders.min() and orders.max() < 2**60
    k = multiplier*batch_s(B1)
    ds = digits(k, window)
    m = 0
    rem = np.zeros_like(orders)
    prior = np.zeros(len(rows), dtype=bool)
    adjacent = prior.copy()
    doubled = prior.copy()
    for i, digit in enumerate(ds):
        if m and window and digit:
            doubled |= (2*rem) % orders == 0
        m = 2*m + digit
        rem = (2*rem+digit) % orders
        if i+1 < len(ds):
            prior |= rem == 0
            if not window:
                adjacent |= rem == orders-1
    end = rem == 0
    assert m == k and np.array_equal(end, [k % r[1] == 0 for r in rows])
    if multiplier == 48:
        assert np.array_equal(end, [r[3] == 2 for r in rows])
    print(name, multiplier, "columns", len(ds), "last", end.sum(), "prior", prior.sum(),
          "prior only", (prior & ~end).sum(), "adjacent only", (adjacent & ~end).sum(),
          "before signed add only", (doubled & ~end).sum())


if __name__ == "__main__":
    transient()
    cases = read_orders()
    for name, k, w in (("param3", 1, 0), ("param3", 48, 0), ("AM", 48, 8), ("7/25", 48, 8)):
        scan(cases[name], name, k, w)
