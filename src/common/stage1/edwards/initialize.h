#pragma once

#include "../../curve/edwards.h"
#include "ecm/stage1/gwnum_abi.h"

#include <vector>

namespace ecm_edwards {

bool gwnum_initialization_available();

class GwnumInitialization {
public:
    GwnumInitialization(mpz_srcptr modulus, unsigned carrier_exponent, bool enabled = true);
    ~GwnumInitialization();
    GwnumInitialization(const GwnumInitialization&) = delete;
    GwnumInitialization& operator=(const GwnumInitialization&) = delete;

    bool auxiliary_point(uint64_t sigma, MersenneConstruction::Jacobian& point);
    bool multiply(mpz_ptr out, mpz_srcptr left, mpz_srcptr right);
    bool multiply_residues(mpz_ptr out, mpz_srcptr left, mpz_srcptr right);

private:
    mpz_srcptr modulus;
    const ecm_gwnum_edwards_api* api = nullptr;
    void* plan = nullptr;
    std::vector<uint32_t> coordinates;
};

// Keep the Atkin–Morain map projective until d, the Edwards base, and the
// optional Montgomery base can share one inversion modulo the target.
inline bool map_auxiliary(mpz_ptr d, mpz_ptr x, mpz_ptr y, mpz_ptr a24, mpz_ptr montgomery_x,
                          const MersenneConstruction::Jacobian& point, mpz_srcptr n,
                          MersenneConstruction* scratch, GwnumInitialization* gwnum = nullptr) {
    Integer s, t, z2, z3, z6, alpha_num, alpha_den, beta_den, h, h2, bd2;
    Integer d_num, d_den, a_den, x_num, x_den, y_num, y_den, chart_den, chart_num, u, v, check, inv;
    const auto exact_multiply = [&](mpz_ptr out, mpz_srcptr a, mpz_srcptr b) {
        mpz_mul(out, a, b);
        if (scratch) scratch->reduce(out);
        else mpz_mod(out, out, n);
    };
    const auto mul = [&](mpz_ptr out, mpz_srcptr a, mpz_srcptr b) {
        if (!gwnum || !gwnum->multiply(out, a, b)) exact_multiply(out, a, b);
    };
    const auto sqr = [&](mpz_ptr out, mpz_srcptr a) { mul(out, a, a); };
    // Represent s and t with the shared denominator z^3.
    sqr(z2.v, point.z.v);
    mul(z3.v, z2.v, point.z.v);
    sqr(z6.v, z3.v);
    mul(s.v, point.x.v, point.z.v);
    mpz_set(t.v, point.y.v);
    mpz_set(alpha_num.v, s.v);
    mpz_submul_ui(alpha_num.v, z3.v, 9);
    mpz_add(alpha_den.v, t.v, s.v);
    mpz_addmul_ui(alpha_den.v, z3.v, 16);
    sqr(beta_den.v, alpha_num.v);
    mpz_mul_2exp(beta_den.v, beta_den.v, 3);
    sqr(u.v, alpha_den.v);
    mpz_sub(beta_den.v, beta_den.v, u.v);
    mpz_set(u.v, alpha_den.v);
    mpz_addmul_ui(u.v, alpha_num.v, 4);
    mul(h.v, alpha_num.v, u.v);
    mpz_mul_2exp(h.v, h.v, 2);
    mpz_sub(h.v, h.v, beta_den.v);

    // h/beta_den = 2 beta - 1. Use d = (2 h^2/beta_den^2 - 1)/(h^4/beta_den^4).
    sqr(h2.v, h.v);
    sqr(bd2.v, beta_den.v);
    mpz_mul_2exp(u.v, h2.v, 1);
    mpz_sub(u.v, u.v, bd2.v);
    mul(d_num.v, u.v, bd2.v);
    sqr(d_den.v, h2.v);
    mpz_sub(a_den.v, d_den.v, d_num.v);
    mpz_mul_2exp(u.v, h.v, 1);
    mpz_sub(u.v, u.v, beta_den.v);
    mul(x_num.v, h.v, u.v);
    mpz_mul_ui(u.v, h.v, 3);
    mpz_submul_ui(u.v, beta_den.v, 2);
    mul(x_den.v, beta_den.v, u.v);

    // Homogenize the numerator of y/(2 beta - 1) to degree three.
    sqr(u.v, t.v);
    mul(y_num.v, u.v, z3.v);
    mul(u.v, t.v, z6.v);
    mpz_addmul_ui(y_num.v, u.v, 50);
    sqr(v.v, s.v);
    mul(u.v, v.v, s.v);
    mpz_submul_ui(y_num.v, u.v, 2);
    mul(u.v, v.v, z3.v);
    mpz_addmul_ui(y_num.v, u.v, 27);
    mul(u.v, z6.v, z3.v);
    mpz_submul_ui(y_num.v, u.v, 104);
    mul(y_num.v, y_num.v, h.v);
    mpz_set(u.v, t.v);
    mpz_addmul_ui(u.v, s.v, 3);
    mpz_submul_ui(u.v, z3.v, 2);
    mul(y_den.v, u.v, alpha_den.v);
    mul(y_den.v, y_den.v, z3.v);
    mul(y_den.v, y_den.v, beta_den.v);
    if (montgomery_x) {
        mpz_sub(chart_den.v, y_den.v, y_num.v);
        mpz_add(chart_num.v, y_den.v, y_num.v);
    }

    const std::array<mpz_srcptr, 5> divisors{d_den.v, a_den.v, x_den.v, y_den.v, chart_den.v};
    const size_t count = montgomery_x ? divisors.size() : divisors.size() - 1;
    std::array<Integer, divisors.size()> products;
    // Require d and the auxiliary projective denominator to be units too.
    mul(check.v, d_num.v, point.z.v);
    mul(products[0].v, check.v, divisors[0]);
    for (size_t i = 1; i < count; ++i)
        mul(products[i].v, products[i - 1].v, divisors[i]);
    if (!mpz_invert(inv.v, products[count - 1].v, n)) return false;
    for (size_t i = count - 1; i != 0; --i) {
        mul(products[i].v, inv.v, products[i - 1].v);
        mul(inv.v, inv.v, divisors[i]);
    }
    mul(inv.v, inv.v, check.v);
    mul(d, d_num.v, inv.v);
    mul(a24, d_den.v, products[1].v);
    mul(x, x_num.v, products[2].v);
    mul(y, y_num.v, products[3].v);
    if (montgomery_x) mul(montgomery_x, chart_num.v, products[4].v);

    exact_multiply(u.v, x, x);
    exact_multiply(v.v, y, y);
    mpz_add(check.v, u.v, v.v);
    mpz_sub_ui(check.v, check.v, 1);
    exact_multiply(u.v, u.v, v.v);
    exact_multiply(u.v, u.v, d);
    mpz_sub(check.v, check.v, u.v);
    return mpz_divisible_p(check.v, n);
}

// An exceptional accelerated point is replayed in construction order modulo
// the real target so that a failed denominator reports the original factor.
inline Setup initialize(mpz_ptr d, mpz_ptr x, mpz_ptr y, mpz_ptr a24, mpz_ptr factor,
                        uint64_t sigma, mpz_srcptr modulus, MersenneConstruction* scratch,
                        GwnumInitialization& gwnum, const MersenneConstruction::Jacobian* device = nullptr,
                        mpz_ptr montgomery_x = nullptr, bool* used_gwnum = nullptr,
                        bool* replayed_device = nullptr) {
    if (replayed_device) *replayed_device = false;
    MersenneConstruction::Jacobian point;
    const bool host_fft = gwnum.auxiliary_point(sigma, point);
    const auto* auxiliary = host_fft ? &point : device;
    if (auxiliary && map_auxiliary(d, x, y, a24, montgomery_x, *auxiliary, modulus, scratch,
                                   host_fft ? &gwnum : nullptr)) {
        mpz_set_ui(factor, 0);
        if (used_gwnum) *used_gwnum = host_fft;
        return Setup::Ready;
    }
    if (replayed_device) *replayed_device = device && !host_fft;
    if (used_gwnum) *used_gwnum = false;
    return construct(d, x, y, a24, factor, sigma, modulus, scratch, nullptr, montgomery_x);
}

inline unsigned mersenne_exponent(mpz_srcptr n) {
    const auto bits = mpz_sizeinbase(n, 2);
    return bits <= UINT32_MAX && mpz_scan0(n, 0) == bits ? unsigned(bits) : 0;
}

struct CurveSeed {
    Integer d, x, y, a24, factor;
    Setup status = Setup::Degenerate;

    void prepare(mpz_srcptr n, uint64_t sigma, GwnumInitialization& gwnum) {
        status = initialize(d.v, x.v, y.v, a24.v, factor.v, sigma, n, nullptr, gwnum);
    }
};

} // namespace ecm_edwards
