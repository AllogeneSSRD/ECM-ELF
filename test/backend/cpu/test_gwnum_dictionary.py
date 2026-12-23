"""Check fractional signed digits and native Edwards table boundaries."""
import argparse
import ctypes as ct
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools/bench" / "stage1"))
from bench_gwnum_dictionary import Plan, encode, exponent, get_api, minimum_adds, verify
from bench_gwnum_naf import reference


def check_digits():
    assert exponent(100) == 48*math.lcm(*range(1, 101))
    for entries in range(2, 10):
        # Exhaust all representations up to 10 columns independently of carry DP.
        costs = {0: 0}
        for _ in range(10):
            nxt = {}
            for v, cost in costs.items():
                for d in [0, *range(1-2*entries, 2*entries, 2)]:
                    x = 2*v + d
                    nxt[x] = min(nxt.get(x, 11), cost + int(d != 0))
            costs = nxt
        for k in range(1, 257):
            assert minimum_adds(k, entries) == costs[k], (k, entries)
    for entries in [2, 3, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 97, 697, 1024]:
        for k in range(1, 4097):
            verify(k, encode(k, entries), entries)
        k = exponent(3000)
        verify(k, encode(k, entries), entries)


def check_native(dll):
    api = get_api(ct.CDLL(str(dll.resolve())))
    for entries in (2, 3, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 97, 697, 1024):
        plan = Plan(api, 12511, entries)
        try:
            n = plan.n
            d = 19*pow(64, -1, n) % n
            seed = plan.pack(2, 4, d)
            for sign in (1, -1):
                plan.prepare(seed)
                plan.finish(pow(int.from_bytes(bytes(plan.product), "little"), -1, n))
                # Touch every block boundary and the final partial block.
                indices = sorted({0, entries-1, *range(15, entries, 16), *range(16, entries, 16)})
                digits = [sign*(2*i+1) for i in indices]
                plan.advance((ct.c_int16*len(digits))(*digits))
                x, y, z = plan.read()
                # Compute the same scalar using only the base point.
                k = 0
                for digit in digits:
                    k = k*2 + abs(digit)
                q = (0, 1, 1)
                for bit in bin(k)[2:]:
                    q = reference(q, sign*int(bit), [(2, 4, 8*d % n, 6)], n)
                u, v, w = q
                assert math.gcd(z*w, n) == 1
                assert (x*w-u*z) % n == (y*w-v*z) % n == 0, (entries, sign)
            bad = (ct.c_int16*1)(2*entries+1)
            assert api.advance(plan.ctx, bad, 1, *plan.err) != 0
        finally:
            plan.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", type=Path)
    args = parser.parse_args()
    check_digits()
    print("signed-digit reconstruction and minimum weights OK")
    if args.dll:
        check_native(args.dll)
        print("GWNUM dictionary boundaries and signed endpoints OK")
