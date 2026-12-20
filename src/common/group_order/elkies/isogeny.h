#pragma once
#include "polynomial.h"
#include <numeric>

namespace ecm_group_order::elkies {
struct Equation {
    int ell;
    bool canonical;
    std::vector<Poly> coeff; // coefficient of x^i as a polynomial in j
    Poly specialize(const Field &k, const Z &j) const {
        Poly m;
        for (const auto &row : coeff)
            m.push_back(k.eval(row, j));
        trim(m);
        return m;
    }
    Poly other_axis(const Field &k, const Z &x) const {
        Poly a;
        for (auto it = coeff.rbegin(); it != coeff.rend(); ++it) {
            if (a.size() < it->size())
                a.resize(it->size());
            for (size_t i = 0; i < a.size(); ++i) {
                mpz_mul(a[i].v, a[i].v, x.v);
                if (i < it->size())
                    mpz_add(a[i].v, a[i].v, (*it)[i].v);
                mpz_mod(a[i].v, a[i].v, k.p.v);
            }
        }
        trim(a);
        return a;
    }
};

inline void split_roots(const Field &k, const Poly &f, std::vector<Z> &out) {
    if (degree(f) < 1)
        return;
    if (degree(f) == 1) {
        out.push_back(k.mod(f[0] * k.inv(f[1]) * (-1)));
        return;
    }
    Quotient ring(k, f);
    for (int i = 0; i < 24; ++i) {
        Poly test = ring.power({z(i), z(1)}, k.half_exp());
        auto a = k.gcd(f, k.sub(test, {z(1)}));
        if (degree(a) > 0 && degree(a) < degree(f)) {
            split_roots(k, a, out);
            // The complementary factor also includes a possible root -i.
            Poly b = f;
            Poly q(degree(f) - degree(a) + 1);
            for (int j = degree(q); j >= 0; --j) {
                q[j] = b[j + degree(a)];
                for (int t = 0; t < degree(a); ++t)
                    b[t + j] = k.mod(b[t + j] - q[j] * a[t]);
            }
            split_roots(k, q, out);
            return;
        }
    }
    // A missed split only costs an auxiliary prime. Never infer a trace from it.
}
template <class AfterPower>
inline std::vector<Z> roots(const Field &k, Poly f, AfterPower after_power) {
    if (degree(f) < 1)
        return {};
    if (degree(f) > 1) {
        Quotient ring(k, f);
        auto xp = ring.frobenius();
        after_power();
        f = k.gcd(f, k.sub(std::move(xp), X()));
    }
    std::vector<Z> result;
    if (degree(f) <= 32)
        split_roots(k, f, result);
    return result;
}
inline std::vector<Z> roots(const Field &k, Poly f) {
    return roots(k, std::move(f), [] {});
}

// Partial derivatives of Phi(x,j) specialized at a smooth point. Nested
// Horner evaluations keep all intermediates in the base field.
struct Partials {
    Z x, y, xx, xy, yy;
    Partials(const Field &k, const Equation &m, const Z &u, const Z &j) {
        Z value;
        for (auto i = m.coeff.rbegin(); i != m.coeff.rend(); ++i) {
            Z a, b, c;
            for (auto t = i->rbegin(); t != i->rend(); ++t) {
                c = k.mod(c * j + b * 2);
                b = k.mod(b * j + a);
                a = k.mod(a * j + *t);
            }
            xx = k.mod(xx * u + x * 2);
            xy = k.mod(xy * u + y);
            yy = k.mod(yy * u + c);
            x = k.mod(x * u + value);
            y = k.mod(y * u + b);
            value = k.mod(value * u + a);
        }
        if (!zero(value))
            throw std::domain_error("not on modular equation");
    }
    Z second(const Z &du, const Z &dj) const { return xx * du * du + xy * du * dj * 2 + yy * dj * dj; }
};

struct Target {
    Z a, b, sigma;
}; // sigma here is the sum over nonzero kernel x's
struct Isogeny : Field {
    const Z &a, &b;
    Z j;
    explicit Isogeny(const Curve &c, const std::atomic_bool *flag) : Field{c.prime, flag}, a(c.a), b(c.b) {
        j = mod(a * a * a * 6912 * inv(a * a * a * 4 + b * b * 27));
    }
    Z log_term(const Z &x) const { return mod(inv(x * 3) * 2 + inv((x - z(1728)) * 2)); }
    Target normalized(const Equation &m, const Z &u, const Z &v, const Z &other) const {
        const int l = m.ell;
        // Differentiate Phi(u,j)=Phi(v,j')=0 twice with respect to j.
        const Partials left(*this, m, u, j), right(*this, m, v, other);
        Z du = mod(left.y * inv(left.x) * (-1));
        Z ddu = mod(left.second(du, z(1)) * inv(left.x) * (-1));
        Z dv = du, ddv = ddu;
        if (m.canonical) {
            const Z scale = mod(v * inv(u));
            dv = mod(scale * du * (-1));
            ddv = mod(scale * (du * du * 2 * inv(u) - ddu));
        }
        Z slope = mod(right.x * dv * inv(right.y) * (-1));
        Z curvature = mod((right.second(dv, slope) + right.x * ddv) * inv(right.y) * (-1));
        Z dj = mod(b * 18 * j * inv(a));
        Z ratio = mod(slope * dj * l * inv(other * 18));
        Z A = mod(ratio * ratio * 27 * other * inv((z(1728) - other) * 4));
        Z sum = mod(dj * l * (slope * log_term(other) - log_term(j) - curvature * inv(slope)) * inv(z(2)));
        return {A, mod(A * ratio), sum};
    }
    // Elkies' Laurent recurrence and Newton sums for the square-free
    // denominator. Bostan et al., equations (16)-(17), odd prime degree.
    Poly kernel(int l, const Target &t) const {
        const int n = (l - 1) / 2;
        std::vector<Z> h(n + 1), s(n + 1);
        s[0] = z(l - 1);
        s[1] = t.sigma;
        for (int i = 1; i < n; ++i) {
            if (i == 1)
                h[i] = mod((a - t.a) * inv(z(5)));
            else if (i == 2)
                h[i] = mod((b - t.b) * inv(z(7)));
            else {
                Z sum;
                for (int t1 = 1; t1 <= i - 2; ++t1)
                    mpz_addmul(sum.v, h[t1].v, h[i - 1 - t1].v);
                h[i] =
                    mod((sum * 3 * inv(z(i - 2)) - a * h[i - 2] * (2 * i - 3) - b * h[i - 3] * (2 * i - 6)) *
                        inv(z(2 * i + 3)));
            }
            Z val = h[i] - a * s[i - 1] * (2 * i - 1);
            if (i >= 2)
                val = val - b * s[i - 2] * (2 * i - 2);
            s[i + 1] = mod(val * inv(z(2 * i + 1)));
        }
        Poly g(n + 1);
        g[n] = z(1);
        for (int i = 1; i <= n; ++i) {
            Z sum;
            for (int t1 = 1; t1 <= i; ++t1)
                mpz_submul(sum.v, g[n - i + t1].v, s[t1].v);
            g[n - i] = mod(sum * inv(z(2 * i)));
        }
        return g;
    }
};
} // namespace ecm_group_order::elkies
