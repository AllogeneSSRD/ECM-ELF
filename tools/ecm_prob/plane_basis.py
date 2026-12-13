"""Reproduce the bounded search for the 7/25 doubling basis."""

from itertools import product
from math import gcd
from plane_isogeny import models, move, prep, measure
from plane_polar import BASIS, SPARSE


def search():
    curve = models()[-1]
    curve.configure(curve.k, BASIS)
    values = (1, 2, 3, 4, 6)
    choices = [
        (h, i, j, 0, u)
        for h, i, j in product(values, repeat=3)
        for u in range(-3, 4)
        if gcd(h, i, j, u) == 1
    ]
    best = []
    for s, t in product(choices, repeat=2):
        first = prep(curve.maps[0], s, t)
        if max(sum(map(abs, r)) for r in first) > 24:
            continue
        maps = first, prep(curve.maps[1], t, s)
        score = measure(maps)
        if score[0] <= 24:
            terms = sum(c != 0 for rows in maps for row in rows for c in row)
            best.append((score, terms, s, t))
    print("pairs", len(choices) ** 2, "cap <=24", len(best))
    score, terms, s, t = min(best)
    pair = move(BASIS[0], s), move(BASIS[1], t)
    print("lowest bound", score, terms, s, t, pair)
    print(
        "fewest nonzero coefficients at cap <=15",
        min((n, v, s, t) for v, n, s, t in best if v[0] <= 15),
    )
    assert pair == SPARSE
    curve.configure(curve.k, pair)
    print(curve.maps)
    assert measure(curve.maps) == score


if __name__ == "__main__":
    search()
