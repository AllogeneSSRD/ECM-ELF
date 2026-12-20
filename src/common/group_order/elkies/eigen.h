#pragma once
#include "isogeny.h"

namespace ecm_group_order::elkies {
// Work with the generic nonzero point (X,Y) in the kernel. Normalize each
// even division polynomial by 2Y, so the calculation uses only Fp[X]/g.
class Division : public Quotient {
    Poly four_f, sixteen_f2;
    std::vector<Poly> values;
    std::vector<bool> known;
    Poly cube(const Poly &v) const { return mul(v, sq(v)); }
    const Poly &psi(int k) {
        if (!known[k]) {
            int m = k / 2;
            if (k % 2) {
                auto u = mul(psi(m + 2), cube(psi(m)));
                auto v = mul(psi(m - 1), cube(psi(m + 1)));
                if (m % 2)
                    v = mul(v, sixteen_f2);
                else
                    u = mul(u, sixteen_f2);
                values[k] = sub(std::move(u), v);
            } else {
                auto u = mul(psi(m + 2), sq(psi(m - 1)));
                auto v = mul(psi(m - 2), sq(psi(m + 1)));
                values[k] = mul(psi(m), sub(std::move(u), v));
            }
            known[k] = true;
        }
        return values[k];
    }

  public:
    Division(const Isogeny &k, const Poly &g, int l)
        : Quotient(k, g), values(std::max(5, l + 1)), known(values.size(), false) {
        const auto &a = k.a, &b = k.b;
        four_f = scale(reduce({b, a, z(0), z(1)}), z(4));
        sixteen_f2 = sq(four_f);
        values[1] = values[2] = {z(1)};
        values[3] = reduce({mod(a * a * (-1)), mod(b * 12), mod(a * 6), z(0), z(3)});
        values[4] = scale(reduce({mod((b * b * 8 + a * a * a) * (-1)), mod(a * b * (-4)), mod(a * a * (-5)),
                                  mod(b * 20), mod(a * 5), z(0), z(1)}),
                          z(2));
        for (int i = 0; i <= 4; ++i)
            known[i] = true;
    }
    int eigenvalue(int l) {
        if (!psi(l).empty())
            return 0;
        auto delta = sub(reduce(X()), frobenius());
        auto adjusted = mul(delta, four_f);
        for (int k = 1; k <= l / 2; ++k) {
            auto den = sq(psi(k));
            auto rhs = mul(psi(k - 1), psi(k + 1));
            if (k % 2)
                rhs = mul(rhs, four_f);
            auto lhs = mul(den, k % 2 ? delta : adjusted);
            if (!sub(lhs, rhs).empty())
                continue;
            // [k]Y/Y = psi_(2k) / (2Y psi_k^4). Check the sign explicitly.
            auto cubic = scale(four_f, inv(z(4)));
            auto denominator = sq(den);
            if (k % 2 == 0)
                denominator = mul(denominator, sixteen_f2);
            if (l % 4 == 3) {
                // Odd kernel degree: the norm distinguishes + and -.
                // The x test already forces the ratio to be ±1 at each
                // root. Its product over an odd number of roots must occur
                // at some root, which suffices for a genuine eigenvalue.
                const Z fn = norm(cubic);
                const Z expected = mod(norm(denominator) * mpz_legendre(fn.v, p.v));
                if (zero(expected))
                    return 0;
                const Z actual = norm(psi(2 * k));
                if (actual == expected)
                    return k;
                if (actual == p - expected)
                    return l - k;
                return 0;
            }
            auto y = mul(power(cubic, half_exp()), denominator);
            if (y.empty())
                return 0;
            if (sub(y, psi(2 * k)).empty())
                return k;
            if (sub(y, scale(psi(2 * k), z(-1))).empty())
                return l - k;
        }
        return 0;
    }
};

inline int find_eigenvalue(const Isogeny &k, const Equation &m, const std::vector<Z> &xs) {
    const int l = m.ell;
    for (const auto &x : xs) {
        Z v = x;
        if (m.canonical) {
            if (zero(x))
                continue;
            Z constant;
            mpz_ui_pow_ui(constant.v, l, 12 / std::gcd(l - 1, 12));
            v = k.mod(constant * k.inv(x));
        }
        auto eq = m.other_axis(k, v);
        for (const auto &other : roots(k, std::move(eq))) {
            if (other == k.j || zero(other) || other == z(1728))
                continue;
            try {
                const auto g = k.kernel(l, k.normalized(m, x, v, other));
                const int lambda = Division(k, g, l).eigenvalue(l);
                if (lambda)
                    return lambda;
            } catch (const std::domain_error &) {
                // A nonsmooth branch does not certify any eigenvalue.
            }
        }
    }
    return 0;
}
} // namespace ecm_group_order::elkies
