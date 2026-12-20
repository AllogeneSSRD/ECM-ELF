#pragma once
#include "packed_power.h"

namespace ecm_group_order::elkies {
// Kronecker substitution. Each digit holds the sum of at most 2d products
// of residues < p. The two constant operands stay packed across powers.
class Quotient : public Field {
    using Buffer = std::vector<mp_limb_t>;
    int d;
    size_t stride;
    Poly f, rev{z(1)};
    Buffer modulus, reciprocal;
#if defined(_MSC_VER) && defined(_M_X64) && GMP_NUMB_BITS == 64
    static constexpr size_t max_packed_limbs = 8;
    template <class Op> Poly packed(Op run) const {
        switch (mpz_size(p.v)) {
        case 1: return run(PackedPower<1>(*this, f, rev, stride));
        case 2: return run(PackedPower<2>(*this, f, rev, stride));
        case 3: return run(PackedPower<3>(*this, f, rev, stride));
        case 4: return run(PackedPower<4>(*this, f, rev, stride));
        case 5: return run(PackedPower<5>(*this, f, rev, stride));
        case 6: return run(PackedPower<6>(*this, f, rev, stride));
        case 7: return run(PackedPower<7>(*this, f, rev, stride));
        case 8: return run(PackedPower<8>(*this, f, rev, stride));
        default: throw std::logic_error("unsupported field size");
        }
    }
#endif
    Buffer pack(const Poly &a) const {
        Buffer t(stride * d);
        for (size_t i = 0; i < a.size(); ++i) {
            const size_t size = mpz_size(a[i].v);
            if (size)
                std::memcpy(t.data() + i * stride, mpz_limbs_read(a[i].v), size * sizeof(mp_limb_t));
        }
        return t;
    }
    void unpack(Z &z, const Buffer &t, int i) const {
        const auto ptr = t.data() + size_t(i) * stride;
        size_t n = stride;
        while (n && !ptr[n - 1])
            --n;
        mpz_t digit;
        mpz_roinit_n(digit, ptr, static_cast<mp_size_t>(n));
        mpz_mod(z.v, digit, p.v);
    }

  public:
    Quotient(const Field &field, Poly m) : Field(field), d(degree(m)), f(monic(std::move(m))) {
        if (d < 1 || d > 1024)
            throw std::domain_error("unsupported polynomial degree");
        size_t guard = 0;
        while ((1 << guard) < 2 * d)
            ++guard;
        stride = (2 * mpz_sizeinbase(p.v, 2) + guard + GMP_NUMB_BITS - 1) / GMP_NUMB_BITS;
        // 1/(x^d f(1/x)) mod x^d, computed once per quotient ring.
        for (int i = 1; i < d; ++i) {
            Z s;
            for (int j = 1; j <= i; ++j)
                mpz_submul(s.v, f[d - j].v, rev[i - j].v);
            rev.push_back(mod(std::move(s)));
        }
        reciprocal = pack(rev);
        modulus = pack(scale(Poly(f.begin(), f.end() - 1), z(-1)));
    }
    Poly reduce(Poly a) const { return rem(std::move(a), f); }
    Poly mul(const Poly &a, const Poly &b) const {
        checkpoint();
        if (a.empty() || b.empty())
            return {};
        if (degree(a) >= d || degree(b) >= d)
            throw std::logic_error("unreduced product");
        const Buffer u = pack(a);
        const mp_size_t n = static_cast<mp_size_t>(u.size());
        Buffer t(2 * u.size());
        if (&a == &b)
            mpn_sqr(t.data(), u.data(), n);
        else
            mpn_mul_n(t.data(), u.data(), pack(b).data(), n);
        if (degree(a) + degree(b) >= d) {
            // Keep the low half in packed form. Add q*(-f) before reducing
            // digits, saving one reduction per output coefficient.
            Buffer low(t.begin(), t.begin() + n);
            Poly q(d - 1);
            for (int i = 0; i < d - 1; ++i)
                unpack(q[i], t, 2 * d - 2 - i);
            low_product(t.data(), pack(q).data(), reciprocal.data(), n);
            for (int i = 0; i < d - 1; ++i)
                unpack(q[i], t, d - 2 - i);
            low_product(t.data(), pack(q).data(), modulus.data(), n);
            mpn_add_n(t.data(), t.data(), low.data(), n);
        }
        Poly result(d);
        for (int i = 0; i < d; ++i)
            unpack(result[i], t, i);
        trim(result);
        return result;
    }
    Poly sq(const Poly &a) const { return mul(a, a); }
    Z norm(const Poly &v) const { return Field::norm(f, v); }
    Poly power(const Poly &base, const Z &exponent) const {
#if defined(_MSC_VER) && defined(_M_X64) && GMP_NUMB_BITS == 64
        if (mpz_size(p.v) <= max_packed_limbs && degree(base) < d && mpz_sizeinbase(exponent.v, 2) >= 24)
            return packed([&](auto &&ring) { return ring.power(base, exponent); });
#endif
        return generic_power(base, exponent);
    }
    Poly generic_power(const Poly &base, const Z &exponent) const {
        Poly a{z(1)};
        for (size_t i = mpz_sizeinbase(exponent.v, 2); i-- > 0;) {
            a = sq(a);
            if (mpz_tstbit(exponent.v, static_cast<mp_bitcnt_t>(i)))
                a = mul(a, base);
        }
        return a;
    }
    Poly frobenius() const {
#if defined(_MSC_VER) && defined(_M_X64) && GMP_NUMB_BITS == 64
        if (mpz_size(p.v) <= max_packed_limbs && d > 1)
            return packed([](auto &&ring) { return ring.frobenius(); });
#endif
        return generic_frobenius();
    }
    Poly generic_frobenius() const {
        Poly a{z(1)};
        for (size_t i = mpz_sizeinbase(p.v, 2); i-- > 0;) {
            a = sq(a);
            if (mpz_tstbit(p.v, static_cast<mp_bitcnt_t>(i))) {
                a.insert(a.begin(), Z{});
                if (degree(a) == d) {
                    const auto lead = std::move(a.back());
                    a.pop_back();
                    for (int j = 0; j < d; ++j) {
                        mpz_submul(a[j].v, lead.v, f[j].v);
                        mpz_mod(a[j].v, a[j].v, p.v);
                    }
                }
                trim(a);
            }
        }
        return a;
    }
};
} // namespace ecm_group_order::elkies
