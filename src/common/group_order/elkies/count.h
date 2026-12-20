#pragma once
#include "eigen.h"
#include <chrono>
#include <unordered_map>

namespace ecm_group_order::elkies {
// Ordinary j=0 or 1728. Cornacchia gives p=x^2+d*y^2. Multiplying by
// the units in the CM ring enumerates all possible traces, including twists.
inline Z cm_order(const Curve &c) {
    const auto &p = c.prime;
    int d = zero(c.a) ? 3 : 1;
    Field k{p};
    auto roots_d = roots(k, {z(d), z(0), z(1)});
    if (roots_d.empty())
        return {};
    Z u = p, x = roots_d.front();
    if (mpz_cmp((x * 2).v, p.v) > 0)
        x = p - x;
    while (mpz_cmp((x * x).v, p.v) > 0) {
        Z rem;
        mpz_mod(rem.v, u.v, x.v);
        u = std::move(x);
        x = std::move(rem);
    }
    Z y = p - x * x;
    mpz_fdiv_q_ui(y.v, y.v, d);
    mpz_sqrt(y.v, y.v);
    if (!(x * x + y * y * d == p))
        return {};
    std::vector<Z> traces{x * 2};
    if (d == 1)
        traces.push_back(y * 2);
    else {
        traces.push_back(x + y * 3);
        traces.push_back(x - y * 3);
    }
    Z hit;
    for (const auto &t : traces)
        for (int sign : {-1, 1}) {
            auto n = p + z(1) + t * sign;
            if (mpz_fdiv_ui(n.v, 4) || !multiply(c, c.point, n).infinity)
                continue;
            if (!zero(hit) && !(hit == n))
                return {};
            hit = std::move(n);
        }
    return hit;
}

struct Residue {
    int ell = 0, roots = 0, lambda = 0, trace = 0;
};

// Non-overlapping stages. A profile belongs to a single, sequential counter.
struct Profile {
    using Clock = std::chrono::steady_clock;
    double specialize_ms = 0, frobenius_ms = 0, gcd_split_ms = 0, eigen_ms = 0;
    Clock::time_point last;
    void mark(double &bucket) {
        const auto now = Clock::now();
        bucket += std::chrono::duration<double, std::milli>(now - last).count();
        last = now;
    }
};

inline Residue compute(const Curve &c, const Equation &m, const std::atomic_bool &stop, Profile *timing = nullptr) {
    if (timing)
        timing->last = Profile::Clock::now();
    Isogeny k(c, &stop);
    const int l = m.ell;
    if (mpz_cmp_ui(c.prime.v, 2 * l + 3) <= 0)
        return {l};
    auto f = m.specialize(k, k.j);
    if (timing)
        timing->mark(timing->specialize_ms);
    auto xs = roots(k, std::move(f), [timing] {
        if (timing)
            timing->mark(timing->frobenius_ms);
    });
    if (timing)
        timing->mark(timing->gcd_split_ms);
    const int eigen = find_eigenvalue(k, m, xs);
    if (timing)
        timing->mark(timing->eigen_ms);
    Residue r{l, int(xs.size()), eigen};
    if (eigen) {
        int det = int(mpz_fdiv_ui(c.prime.v, l));
        int dual = 1;
        while (dual < l && (eigen * dual) % l != det)
            ++dual;
        if (dual == l)
            throw std::logic_error("no dual eigenvalue");
        r.trace = (eigen + dual) % l;
    }
    return r;
}

// Every input model here has a nonsingular Montgomery representation.
// If its quadratic factor splits, E[2] is rational. Otherwise one of
// (A+2)/B and (A-2)/B is square, giving a rational point of order four.
class Candidates : public Field {
    const Curve &c;
    Z lower, upper;
    Z residue = z(0), modulus = z(4); // #E = residue mod modulus
    Point add(const Point &u, const Point &v) const {
        if (u.infinity)
            return v;
        if (v.infinity)
            return u;
        Z s;
        if (u.x == v.x) {
            if (!(u.y == v.y) || zero(u.y))
                return {};
            s = mod((u.x * u.x * 3 + c.a) * inv(u.y * 2));
        } else
            s = mod((u.y - v.y) * inv(u.x - v.x));
        Z x = mod(s * s - u.x - v.x);
        return {x, mod(s * (u.x - x) - u.y), false};
    }
    static std::string key(const Point &u) {
        if (u.infinity)
            return {};
        // Retain the full x coordinate and y parity, including for y=0.
        std::string s(1 + mpz_size(u.x.v) * sizeof(mp_limb_t), char(mpz_odd_p(u.y.v)));
        if (s.size() > 1)
            std::memcpy(s.data() + 1, mpz_limbs_read(u.x.v), s.size() - 1);
        return s;
    }

  public:
    explicit Candidates(const Curve &curve) : Field{curve.prime}, c(curve) {
        Z h = curve.prime * 4;
        mpz_sqrt(h.v, h.v);
        lower = p + z(1) - h;
        upper = p + z(1) + h;
    }
    void append(const Residue &r) {
        if (!r.lambda)
            return;
        const int l = r.ell;
        int n = int(mpz_fdiv_ui(p.v, l)) + 1 - r.trace - int(mpz_fdiv_ui(residue.v, l));
        n = (n + 2 * l) % l;
        int a = int(mpz_fdiv_ui(modulus.v, l)), k = 0;
        while (k < l && a * k % l != n)
            ++k;
        if (!a || k == l)
            throw std::logic_error("invalid CRT modulus");
        residue = residue + modulus * k;
        modulus = modulus * l;
    }
    int bits() const { return int(mpz_sizeinbase(modulus.v, 2)); }
    // Enumerate every possible collision, never accept an arbitrary multiple.
    // Repeated baby points indicate ambiguity; collect another prime instead.
    Z finish(int max_baby, int &used) const {
        if (max_baby < 0 || max_baby > 32768)
            throw std::invalid_argument("invalid baby-step budget");
        Z first = lower + Field{modulus}.mod(residue - lower);
        Z span = upper - first;
        if (mpz_sgn(span.v) < 0)
            throw std::logic_error("empty Hasse intersection");
        Z last;
        mpz_fdiv_q(last.v, span.v, modulus.v);
        if (zero(last)) {
            if (!multiply(c, c.point, first).infinity)
                throw std::logic_error("order check failed");
            used = 0;
            return first;
        }
        if (mpz_cmp_ui(last.v, static_cast<unsigned long>(max_baby * max_baby)) >= 0 || c.point.infinity)
            return {};
        int count = int(mpz_get_ui(last.v)) + 1, m = 1;
        // Center each block on a giant step. Both signs of j*step cover
        // 2m-1 consecutive indices without storing the negative points.
        while (m * (2 * m - 1) < count)
            ++m;
        Point step = multiply(c, c.point, modulus), baby;
        std::unordered_map<std::string, int> table;
        table.reserve(m);
        for (int i = 0; i < m; ++i) {
            if (!table.emplace(key(baby), i).second)
                return {};
            if (i + 1 < m)
                baby = add(baby, step);
        }
        Point giant = multiply(c, c.point, first + modulus * (m - 1));
        baby = add(add(baby, baby), step);
        if (!giant.infinity)
            giant.y = mod(z(0) - giant.y);
        if (!baby.infinity)
            baby.y = mod(z(0) - baby.y);
        int hit = -1;
        for (int i = m - 1; i - (m - 1) < count; i += 2 * m - 1) {
            auto lookup = key(giant);
            for (int sign : {1, -1}) {
                auto it = table.find(lookup);
                if (it != table.end() && i + sign * it->second < count) {
                    if (hit >= 0)
                        return {};
                    hit = i + sign * it->second;
                }
                if (giant.infinity)
                    break; // j=0, only one index
                if (!zero(giant.y))
                    lookup[0] ^= 1; // for y=0 both indices really do match
            }
            if (i + m < count)
                giant = add(giant, baby);
        }
        if (hit < 0)
            throw std::logic_error("no possible annihilator");
        Z order = first + modulus * hit;
        if (!multiply(c, c.point, order).infinity)
            throw std::logic_error("invalid annihilator");
        used = m;
        return order;
    }
};
} // namespace ecm_group_order::elkies
