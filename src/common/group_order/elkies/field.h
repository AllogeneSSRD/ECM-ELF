#pragma once
#include "../group_order.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ecm_group_order::elkies {
using Z = Integer;
using Poly = std::vector<Z>; // ascending powers, empty represents zero
inline Z z(long n) {
    Z a;
    mpz_set_si(a.v, n);
    return a;
}
inline Z operator+(const Z &a, const Z &b) {
    Z c;
    mpz_add(c.v, a.v, b.v);
    return c;
}
inline Z operator-(const Z &a, const Z &b) {
    Z c;
    mpz_sub(c.v, a.v, b.v);
    return c;
}
inline Z operator*(const Z &a, const Z &b) {
    Z c;
    mpz_mul(c.v, a.v, b.v);
    return c;
}
inline Z operator*(const Z &a, long b) {
    Z c;
    mpz_mul_si(c.v, a.v, b);
    return c;
}
inline bool operator==(const Z &a, const Z &b) {
    return mpz_cmp(a.v, b.v) == 0;
}
inline bool zero(const Z &a) {
    return !mpz_sgn(a.v);
}
inline void trim(Poly &a) {
    while (!a.empty() && zero(a.back()))
        a.pop_back();
}
inline int degree(const Poly &a) {
    return int(a.size()) - 1;
}
inline Poly X() {
    return {z(0), z(1)};
}

struct Field {
    const Z &p;
    const std::atomic_bool *stop = nullptr;
    struct Cancelled {};
    void checkpoint() const {
        if (stop && stop->load(std::memory_order_relaxed))
            throw Cancelled{};
    }
    Z mod(Z x) const {
        mpz_mod(x.v, x.v, p.v);
        return x;
    }
    Z inv(const Z &x) const {
        Z r;
        if (!mpz_invert(r.v, x.v, p.v))
            throw std::domain_error("nonunit in Fp");
        return r;
    }
    Z half_exp() const {
        Z h;
        mpz_fdiv_q_2exp(h.v, p.v, 1);
        return h;
    }
    Z eval(const Poly &a, const Z &x) const {
        Z r;
        for (auto it = a.rbegin(); it != a.rend(); ++it)
            r = mod(r * x + *it);
        return r;
    }
    Poly scale(Poly a, const Z &c) const {
        for (auto &v : a)
            v = mod(v * c);
        trim(a);
        return a;
    }
    Poly monic(Poly a) const {
        if (a.empty())
            throw std::domain_error("zero modulus");
        Z k = inv(a.back());
        return scale(std::move(a), k);
    }
    Poly sub(Poly a, const Poly &b) const {
        if (a.size() < b.size())
            a.resize(b.size());
        for (size_t i = 0; i < b.size(); ++i) {
            mpz_sub(a[i].v, a[i].v, b[i].v);
            if (mpz_sgn(a[i].v) < 0)
                mpz_add(a[i].v, a[i].v, p.v);
        }
        trim(a);
        return a;
    }
    Poly rem(Poly a, const Poly &b) const {
        if (b.empty())
            throw std::domain_error("zero divisor");
        if (a.size() < b.size())
            return a;
        const Z t = inv(b.back());
        while (a.size() >= b.size()) {
            const Z k = mod(a.back() * t);
            size_t i = a.size() - b.size();
            for (size_t j = 0; j + 1 < b.size(); ++j) {
                Z &v = a[i + j];
                mpz_submul(v.v, k.v, b[j].v);
                mpz_mod(v.v, v.v, p.v);
            }
            a.pop_back();
            trim(a);
        }
        return a;
    }
    Poly gcd(Poly a, Poly b) const {
        while (!b.empty()) {
            a = rem(std::move(a), b);
            a.swap(b);
        }
        return monic(std::move(a));
    }
    // Norm of b in Fp[X]/a for monic a = resultant(a,b).
    Z norm(Poly a, Poly b) const {
        Z r = z(1);
        while (degree(b) > 0) {
            int m = degree(a), n = degree(b);
            a = rem(std::move(a), b);
            if (a.empty())
                return {};
            Z power;
            mpz_powm_ui(power.v, b.back().v, m - degree(a), p.v);
            r = mod(r * power * ((m * n) % 2 ? -1 : 1));
            a.swap(b);
        }
        if (b.empty())
            return {};
        Z power;
        mpz_powm_ui(power.v, b[0].v, degree(a), p.v);
        return mod(r * power);
    }
};
} // namespace ecm_group_order::elkies
