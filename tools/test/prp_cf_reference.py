"""Offline base-3 Type 5 reference for small Mersenne cofactors (Python 3.8+)."""

import argparse
import json
from math import prod


def evaluate(p, factors):
    """Return full integers for arithmetic checks. Odd composite p is useful in tests."""
    if p < 3 or p % 2 == 0:
        raise ValueError("base-3 Mersenne squaring requires an odd exponent >= 3")
    factors = tuple(factors)
    if not factors or any(q <= 1 for q in factors):
        raise ValueError("supply one or more known factors greater than 1")
    m = (1 << p) - 1
    f = prod(factors)
    c, remainder = divmod(m, f)
    if remainder or c <= 1:
        raise ValueError("the factor product must divide M_p exactly and leave C > 1")

    x = 3
    for _ in range(p):
        x = x * x % m
    v = x * pow(9, -1, m) % m
    left = v % c
    right = pow(3, f - 1, c)
    passed = left == right

    # Independently check the full residue and the effective Fermat base.
    if v != pow(3, m - 1, m) or passed != (pow(pow(3, f, c), c - 1, c) == 1):
        raise ArithmeticError("Type 5 cross-check failed")
    return c, x, v, left, right


def self_test():
    if evaluate(11, [23]) != (89, 929, 1013, 34, 34):
        raise AssertionError("M11")
    if evaluate(29, [233]) != (2304167, 49618850, 65165529, 648853, 2293433):
        raise AssertionError("M29 composite")
    if evaluate(29, [233, 1103]) != (2089, 49618850, 65165529, 1263, 1263):
        raise AssertionError("M29 multiple factors")
    # Published example in Mlucas, src/Mlucas.c, Suyama_CF_PRP.
    c, _, v, left, right = evaluate(109, [745988807])
    if c != 870035986098720987332873 or v != 91603550890398533251179409971537 or left != right:
        raise AssertionError("M109")
    # A composite passes Type 5 but fails an ordinary base-3 Fermat test.
    c, _, _, left, right = evaluate(147, [((1 << 147) - 1) // 49])
    if c != 49 or left != right or pow(3, c - 1, c) == 1:
        raise AssertionError("M147 pseudoprime")
    for p, factors in [(10, [11]), (11, []), (11, [1]), (11, [7]), (11, [23, 23]), (11, [23, 89])]:
        try:
            evaluate(p, factors)
        except ValueError:
            continue
        raise AssertionError((p, factors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("p", type=int, nargs="?")
    parser.add_argument("factors", type=int, nargs="*")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        if args.p is not None:
            parser.error("--self-test takes no input")
        self_test()
        print("PRP-CF reference checks passed")
        return
    if args.p is None:
        parser.error("supply p and the known factors, or use --self-test")
    try:
        c, x, v, left, right = evaluate(args.p, args.factors)
    except ValueError as error:
        parser.error(str(error))
    result = {
        "p": args.p, "known_factors": [str(q) for q in args.factors],
        "base": 3, "residue_type": 5, "cofactor_bits": c.bit_length(),
        "res64": f"{v % (1 << 64):016X}",
        "verdict": "PRP" if left == right else "COMPOSITE",
    }
    if args.p <= 256:
        result.update(C=str(c), X=str(x), V=str(v), left=str(left), right=str(right))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
