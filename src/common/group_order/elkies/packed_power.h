#pragma once
#include "field.h"
#if defined(_MSC_VER) && defined(_M_X64) && GMP_NUMB_BITS == 64
#include <intrin.h>
#endif

namespace ecm_group_order::elkies {
#if defined(ECM_GMP_MULLO)
// Private ABI of the bundled GMP build, guarded by its DLL identity.
extern "C" void __gmpn_mullo_n(mp_ptr, mp_srcptr, mp_srcptr, mp_size_t);
#endif
inline void low_product(mp_ptr out, mp_srcptr a, mp_srcptr b, mp_size_t n) {
#if defined(ECM_GMP_MULLO)
    __gmpn_mullo_n(out, a, b, n);
#else
    mpn_mul_n(out, a, b, n);
#endif
}
#if defined(_MSC_VER) && defined(_M_X64) && GMP_NUMB_BITS == 64
// A polynomial stays in packed Montgomery form for the entire exponentiation.
// N is the size of p, not the padded width of a Kronecker digit.
template <int N> class PackedPower : public Field {
    using Limb = mp_limb_t;
    using Buffer = std::vector<Limb>;
    const int d;
    const size_t stride;
    const mp_size_t n;
    Limb prime[N], neg_inv = 1;
    Buffer reciprocal, modulus, product, scratch, q;

    // Cancel t[0] and return the carry above the N input limbs. Separating
    // low and high products keeps both carry chains fixed in length.
    __forceinline Limb cancel(Limb *t) const {
        const Limb m = t[0] * neg_inv;
        Limb hi[N], lo[N];
        for (int j = 0; j < N; ++j)
            lo[j] = _umul128(m, prime[j], &hi[j]);
        unsigned char c = 0;
        for (int j = 0; j < N; ++j)
            c = _addcarry_u64(c, t[j], lo[j], &t[j]);
        hi[N - 1] += c;
        c = 0;
        for (int j = 1; j < N; ++j)
            c = _addcarry_u64(c, t[j], hi[j - 1], &t[j]);
        return hi[N - 1] + c;
    }
    // R = 2^(64*(N+1)). Each convolution digit T < 2*d*p^2 < p*R.
    // Hence REDC(T) < 2*p and at most one final subtraction is needed.
    __forceinline void redc(Limb *out, const Limb *in) const {
        Limb t[2 * N + 1]{};
        // With N limbs and 1..11 guard bits each digit spans 2N-1, 2N
        // or 2N+1 limbs. Keep each copy constant-sized and never overread
        // the last digit. The constructor checks this range.
        if (stride == 2 * N + 1)
            std::memcpy(t, in, (2 * N + 1) * sizeof(Limb));
        else if (stride == 2 * N)
            std::memcpy(t, in, 2 * N * sizeof(Limb));
        else
            std::memcpy(t, in, (2 * N - 1) * sizeof(Limb));
        // A carry at i+N cannot affect the first N cancellation factors.
        // Accumulate those carries together, then cancel the extra limb.
        for (int i = 0; i < N; ++i)
            t[i] = cancel(t + i);
        unsigned char c = 0;
        for (int i = 0; i < N; ++i)
            c = _addcarry_u64(c, t[N + i], t[i], &t[N + i]);
        t[2 * N] += c;
        const Limb top = cancel(t + N);
        c = _addcarry_u64(0, t[2 * N], top, &t[2 * N]);
        const Limb *v = t + N + 1;
        unsigned char borrow = 0;
        for (int j = 0; j < N; ++j)
            borrow = _subborrow_u64(borrow, v[j], prime[j], &out[j]);
        if (borrow && !c)
            std::memcpy(out, v, N * sizeof(Limb));
    }
    Buffer encode(const Poly &a, bool negate = false) const {
        Buffer buf(n);
        Z tmp;
        for (size_t i = 0; i < a.size() && i < size_t(d); ++i) {
            mpz_mul_2exp(tmp.v, a[i].v, 64 * (N + 1));
            if (negate)
                mpz_neg(tmp.v, tmp.v);
            mpz_mod(tmp.v, tmp.v, p.v);
            if (!zero(tmp))
                std::memcpy(buf.data() + i * stride, mpz_limbs_read(tmp.v), mpz_size(tmp.v) * sizeof(Limb));
        }
        return buf;
    }
    Poly decode(const Buffer &a) const {
        Poly r(d);
        for (int i = 0; i < d; ++i) {
            Limb *v = mpz_limbs_write(r[i].v, N);
            redc(v, a.data() + i * stride);
            mpz_limbs_finish(r[i].v, N);
        }
        trim(r);
        return r;
    }
    // Compute a*b*X^shift in place. A Frobenius bit can shift the square
    // before division: degree <= 2d-1, so the same d-term reciprocal suffices.
    void multiply(Buffer &a, const Buffer &b, bool shift = false) {
        checkpoint();
        Limb *t = product.data();
        if (shift)
            std::fill_n(t, stride, Limb(0));
        if (&a == &b)
            mpn_sqr(t + (shift ? stride : 0), a.data(), n);
        else
            mpn_mul_n(t, a.data(), b.data(), n);
        for (int i = 0; i < d; ++i)
            redc(q.data() + i * stride, t + (2 * d - 1 - i) * stride);
        low_product(scratch.data(), q.data(), reciprocal.data(), n);
        for (int i = 0; i < d; ++i)
            redc(q.data() + i * stride, scratch.data() + (d - 1 - i) * stride);
        low_product(scratch.data(), q.data(), modulus.data(), n);
        mpn_add_n(t, t, scratch.data(), n);
        for (int i = 0; i < d; ++i)
            redc(a.data() + i * stride, t + i * stride);
    }

  public:
    PackedPower(const Field &k, const Poly &f, const Poly &rev, size_t width)
        : Field(k), d(degree(f)), stride(width), n(static_cast<mp_size_t>(width * d)),
          product(2 * n + stride), scratch(2 * n), q(n) {
        if (mpz_size(p.v) != N || stride < 2 * N - 1 || stride > 2 * N + 1 || !mpz_odd_p(p.v))
            throw std::logic_error("invalid Montgomery parameters");
        reciprocal = encode(rev);
        modulus = encode(f, true);
        std::memcpy(prime, mpz_limbs_read(p.v), sizeof(prime));
        for (int i = 0; i < 6; ++i)
            neg_inv *= 2 + prime[0] * neg_inv;
    }
    Poly frobenius() {
        // Read the longest prefix whose monomial is already reduced.
        int i = int(mpz_sizeinbase(p.v, 2)), degree_x = 0;
        while (i > 0) {
            const int next = 2 * degree_x + mpz_tstbit(p.v, i - 1);
            if (next >= d)
                break;
            degree_x = next;
            --i;
        }
        Poly start(degree_x + 1);
        start.back() = z(1);
        auto a = encode(start);
        while (i-- > 0)
            multiply(a, a, mpz_tstbit(p.v, i) != 0);
        return decode(a);
    }
    Poly power(const Poly &base, const Z &exponent) {
        // Sliding window, odd powers 1,3,...,15.
        Buffer odd[8];
        odd[0] = encode(base);
        auto square = odd[0];
        multiply(square, square);
        for (int j = 1; j < 8; ++j) {
            odd[j] = odd[j - 1];
            multiply(odd[j], square);
        }
        auto a = encode({z(1)});
        auto bit = [&](int i) { return mpz_tstbit(exponent.v, i); };
        for (int i = int(mpz_sizeinbase(exponent.v, 2)) - 1; i >= 0;) {
            if (!bit(i)) {
                multiply(a, a);
                --i;
                continue;
            }
            int end = std::max(0, i - 3), value = 0;
            while (!bit(end))
                ++end;
            for (; i >= end; --i) {
                multiply(a, a);
                value = 2 * value + bit(i);
            }
            multiply(a, odd[value / 2]);
        }
        return decode(a);
    }
};
#endif
} // namespace ecm_group_order::elkies
