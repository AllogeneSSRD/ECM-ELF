#pragma once

// Included ONLY inside ibdwt_avx2.cpp and ibdwt_avx512.cpp after ibdwt_simd_traits.h.

#include "ibdwt_dispatch.h"
#include "ibdwt_plan.h"
#include "ibdwt_simd_traits.h"
#include "../../stage1/edwards/ecm_edwards_cpu.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace ecm_cpu::ibdwt::detail {

constexpr double kC1_16 = 0.9238795325112867; // cos(pi/8)
constexpr double kS1_16 = 0.3826834323650898; // sin(pi/8)
constexpr double kSqrt1_2 = 0.70710678118654752440;
constexpr double kSqrt3_2 = 0.86602540378443864676; // sqrt(3)/2

// Memory storage slot: plain aligned double arrays so MSVC never emits aggregate
// struct-copy stack round-trips or split YMM+vextractf64x4 stores on ZMM vectors.
template <class Traits>
struct alignas(Traits::kAlign) ComplexSlot {
    double re[Traits::kLanes];
    double im[Traits::kLanes];
};

// Register-only complex SIMD pair.
template <class Traits>
struct ComplexV {
    using Vec = typename Traits::Vec;
    Vec re;
    Vec im;

    static IBDWT_FORCEINLINE ComplexV zero() noexcept {
        return {Traits::zero(), Traits::zero()};
    }

    IBDWT_FORCEINLINE ComplexV add(const ComplexV& b) const noexcept {
        return {Traits::add(re, b.re), Traits::add(im, b.im)};
    }

    IBDWT_FORCEINLINE ComplexV sub(const ComplexV& b) const noexcept {
        return {Traits::sub(re, b.re), Traits::sub(im, b.im)};
    }

    IBDWT_FORCEINLINE ComplexV mul(const ComplexV& b) const noexcept {
        const Vec ii = Traits::mul(im, b.im);
        const Vec ir = Traits::mul(im, b.re);
        return {Traits::fmsub(re, b.re, ii), Traits::fmadd(re, b.im, ir)};
    }

    IBDWT_FORCEINLINE ComplexV fmadd(const ComplexV& b, const ComplexV& c) const noexcept {
        const Vec r = Traits::fmadd(re, b.re, c.re);
        const Vec i = Traits::fmadd(re, b.im, c.im);
        return {Traits::fnmadd(im, b.im, r), Traits::fmadd(im, b.re, i)};
    }

    IBDWT_FORCEINLINE ComplexV fnmadd(const ComplexV& b, const ComplexV& c) const noexcept {
        const Vec r = Traits::fnmadd(re, b.re, c.re);
        const Vec i = Traits::fnmadd(re, b.im, c.im);
        return {Traits::fmadd(im, b.im, r), Traits::fnmadd(im, b.re, i)};
    }

    IBDWT_FORCEINLINE ComplexV square() const noexcept {
        return {Traits::fmsub(re, re, Traits::mul(im, im)),
                Traits::mul(Traits::add(re, re), im)};
    }

    IBDWT_FORCEINLINE ComplexV scale(Vec s) const noexcept {
        return {Traits::mul(re, s), Traits::mul(im, s)};
    }

    template <bool Inverse>
    IBDWT_FORCEINLINE ComplexV mul_tw(DoublePair tw) const noexcept {
        const Vec wr = Traits::splat(tw.first);
        const Vec wi = Traits::splat(tw.second);
        if constexpr (Inverse) {
            return {Traits::fmadd(re, wr, Traits::mul(im, wi)),
                    Traits::fmsub(im, wr, Traits::mul(re, wi))};
        } else {
            return {Traits::fmsub(re, wr, Traits::mul(im, wi)),
                    Traits::fmadd(re, wi, Traits::mul(im, wr))};
        }
    }

    IBDWT_FORCEINLINE ComplexV fmadd_scalar(double tw_re, double tw_im, const ComplexV& c) const noexcept {
        const Vec wr = Traits::splat(tw_re);
        const Vec wi = Traits::splat(tw_im);
        const Vec r = Traits::fmadd(re, wr, c.re);
        const Vec i = Traits::fmadd(re, wi, c.im);
        return {Traits::fnmadd(im, wi, r), Traits::fmadd(im, wr, i)};
    }
};

template <class Traits>
IBDWT_FORCEINLINE ComplexV<Traits> load_cv(const ComplexSlot<Traits>* p) noexcept {
    return {Traits::load(p->re), Traits::load(p->im)};
}

template <class Traits>
IBDWT_FORCEINLINE void store_cv(ComplexSlot<Traits>* p, const ComplexV<Traits>& v) noexcept {
    Traits::store(p->re, v.re);
    Traits::store(p->im, v.im);
}

template <class Traits>
IBDWT_FORCEINLINE void store_cv(ComplexSlot<Traits>* p,
                                typename Traits::Vec r, typename Traits::Vec i) noexcept {
    Traits::store(p->re, r);
    Traits::store(p->im, i);
}

template <class Traits>
IBDWT_FORCEINLINE ComplexV<Traits> load_off(const ComplexSlot<Traits>* base,
                                            size_t byte_off) noexcept {
    const auto* p = reinterpret_cast<const ComplexSlot<Traits>*>(
        reinterpret_cast<const uint8_t*>(base) + byte_off);
    return {Traits::load(p->re), Traits::load(p->im)};
}

template <class Traits>
IBDWT_FORCEINLINE void store_off(ComplexSlot<Traits>* base, size_t byte_off,
                                 const ComplexV<Traits>& val) noexcept {
    auto* p = reinterpret_cast<ComplexSlot<Traits>*>(
        reinterpret_cast<uint8_t*>(base) + byte_off);
    Traits::store(p->re, val.re);
    Traits::store(p->im, val.im);
}

struct alignas(64) ColTap3 {
    uint32_t offs[3];
    uint32_t pad;
    DoublePair w[3];
};

template <class Traits>
struct DevicePlan {
    using Vec = typename Traits::Vec;
    const DwtScalarPlan* scalar = nullptr;
    SimdDwtShape shape{};
    Vec inv_bases[2];
    Vec neg_bases[2];
    std::vector<uint32_t> col_input_off; // byte offsets for ODD_M == 3
    std::vector<ColTap3> col_taps3;
    std::vector<std::array<uint32_t, 2>> bin_offs; // byte offsets
    std::array<std::pair<uint8_t, uint8_t>, 4> bnd_wide_flag{};

    explicit DevicePlan(const DwtScalarPlan& s) : scalar(&s), shape(s.shape) {
        constexpr size_t cv_bytes = sizeof(ComplexSlot<Traits>);
        inv_bases[0] = Traits::splat(1.0 / s.b0);
        inv_bases[1] = Traits::splat(1.0 / s.b1);
        neg_bases[0] = Traits::splat(-s.b0);
        neg_bases[1] = Traits::splat(-s.b1);
        bnd_wide_flag = s.bnd_wide_flag;

        if (shape.odd_m == 3) {
            col_input_off.resize(shape.half);
            for (size_t i = 0; i < shape.half; ++i) {
                col_input_off[i] = static_cast<uint32_t>(s.col_input_idx[i] * cv_bytes);
            }
            col_taps3.resize(shape.pow2_m);
            for (size_t col = 0; col < shape.pow2_m; ++col) {
                const size_t base = col * 3;
                col_taps3[col].offs[0] = col_input_off[base];
                col_taps3[col].offs[1] = col_input_off[base + 1];
                col_taps3[col].offs[2] = col_input_off[base + 2];
                col_taps3[col].pad = 0;
                col_taps3[col].w[0] = s.weights_col[base];
                col_taps3[col].w[1] = s.weights_col[base + 1];
                col_taps3[col].w[2] = s.weights_col[base + 2];
            }
        }

        bin_offs.resize(s.bin_idx.size());
        for (size_t i = 0; i < s.bin_idx.size(); ++i) {
            bin_offs[i] = {
                static_cast<uint32_t>(s.bin_idx[i].first * cv_bytes),
                static_cast<uint32_t>(s.bin_idx[i].second * cv_bytes),
            };
        }
    }

    void import_into(const mpz_t* values, mpz_srcptr ring_mod, ComplexSlot<Traits>* dst) const {
        constexpr size_t L = Traits::kLanes;
        const size_t n = shape.n;
        const size_t half = shape.half;
        std::vector<int64_t> digits(L * n);
        for (size_t lane = 0; lane < L; ++lane) {
            import_balanced_digits(*scalar, values[lane], ring_mod, digits.data() + lane * n);
        }
        for (size_t pair = 0; pair < half; ++pair) {
            for (size_t lane = 0; lane < L; ++lane) {
                dst[pair].re[lane] = static_cast<double>(digits[lane * n + 2 * pair]);
                dst[pair].im[lane] = static_cast<double>(digits[lane * n + 2 * pair + 1]);
            }
        }
    }

    void export_from(const ComplexSlot<Traits>* src, mpz_srcptr ring_mod, mpz_t* out) const {
        constexpr size_t L = Traits::kLanes;
        const size_t n = shape.n;
        const size_t half = shape.half;
        std::vector<int64_t> digits(L * n);
        for (size_t pair = 0; pair < half; ++pair) {
            for (size_t lane = 0; lane < L; ++lane) {
                digits[lane * n + 2 * pair] = static_cast<int64_t>(std::llround(src[pair].re[lane]));
                digits[lane * n + 2 * pair + 1] = static_cast<int64_t>(std::llround(src[pair].im[lane]));
            }
        }
        for (size_t lane = 0; lane < L; ++lane) {
            export_balanced_digits(*scalar, digits.data() + lane * n, ring_mod, out[lane]);
        }
    }
};

template <class Traits>
struct TableArena {
    AlignedBuffer<ComplexSlot<Traits>> data;
    size_t entry_stride = 0;

    bool init(size_t npts, size_t half) {
        entry_stride = 3 * half;
        return data.allocate(npts * entry_stride);
    }

    void write_entry(size_t idx, size_t half, const ComplexSlot<Traits>* sx,
                     const ComplexSlot<Traits>* sy, const ComplexSlot<Traits>* sc) noexcept {
        const size_t pair_count = half / 2 - 1;
        ComplexSlot<Traits>* dst = data.data() + idx * entry_stride;
        store_cv(dst + 0, load_cv(sx + 0));
        store_cv(dst + 1, load_cv(sy + 0));
        store_cv(dst + 2, load_cv(sx + 1));
        store_cv(dst + 3, load_cv(sy + 1));
        for (size_t slot = 0; slot < pair_count; ++slot) {
            const size_t s_off = 2 + 2 * slot;
            const size_t d_off = 4 + 4 * slot;
            store_cv(dst + d_off, load_cv(sx + s_off));
            store_cv(dst + d_off + 1, load_cv(sx + s_off + 1));
            store_cv(dst + d_off + 2, load_cv(sy + s_off));
            store_cv(dst + d_off + 3, load_cv(sy + s_off + 1));
        }
        std::memcpy(dst + 2 * half, sc, half * sizeof(ComplexSlot<Traits>));
    }

    IBDWT_FORCEINLINE const ComplexSlot<Traits>* entry(size_t idx) const noexcept {
        return data.data() + idx * entry_stride;
    }
};

template <class Traits>
struct ExecState {
    static constexpr size_t RX = 0;
    static constexpr size_t RY = 1;
    static constexpr size_t RZ = 2;
    static constexpr size_t RT = 3;
    static constexpr size_t SPEC0 = 4;
    static constexpr size_t SPEC1 = 5;
    static constexpr size_t SPEC2 = 6;
    static constexpr size_t SPEC3 = 7;
    static constexpr size_t TMP = 8;

    AlignedBuffer<ComplexSlot<Traits>> arena;
    size_t half = 0;
    size_t stride = 0;
    typename Traits::Vec max_roundoff;

    bool init(size_t h) {
        half = h;
        const size_t byte_len = half * sizeof(ComplexSlot<Traits>);
        stride = (byte_len >= 1024 && (byte_len % 1024) == 0) ? (half + 1) : half;
        max_roundoff = Traits::zero();
        return arena.allocate(9 * stride);
    }

    IBDWT_FORCEINLINE ComplexSlot<Traits>* slot(size_t idx) noexcept {
        return arena.data() + idx * stride;
    }
    IBDWT_FORCEINLINE const ComplexSlot<Traits>* slot(size_t idx) const noexcept {
        return arena.data() + idx * stride;
    }
};

// ============================================================================
// Core SIMD butterflies & FFT passes (zero aggregate returns)
// ============================================================================

template <class Traits>
IBDWT_FORCEINLINE ComplexV<Traits> real_product(const ComplexV<Traits>& x,
                                                const ComplexV<Traits>& y,
                                                typename Traits::Vec four) noexcept {
    return {
        Traits::mul(Traits::fmadd(x.re, y.re, Traits::mul(x.im, y.im)), four),
        Traits::mul(Traits::fmadd(x.re, y.im, Traits::mul(x.im, y.re)), four),
    };
}

template <class Traits>
IBDWT_FORCEINLINE void emit_folded(const ComplexV<Traits>& f, const ComplexV<Traits>& h,
                                   ComplexV<Traits>& lo, ComplexV<Traits>& hi) noexcept {
    lo = {Traits::add(f.re, h.re), Traits::add(f.im, h.im)};
    hi = {Traits::sub(f.re, h.re), Traits::sub(h.im, f.im)};
}

template <class Traits, bool Inverse>
IBDWT_FORCEINLINE void radix3(const ComplexV<Traits>& x0, const ComplexV<Traits>& x1,
                              const ComplexV<Traits>& x2,
                              typename Traits::Vec neg_half, typename Traits::Vec s3_2,
                              ComplexV<Traits>& y0, ComplexV<Traits>& y1,
                              ComplexV<Traits>& y2) noexcept {
    const auto sum = x1.add(x2);
    const auto diff = x1.sub(x2).scale(s3_2);
    const ComplexV<Traits> mid{
        Traits::fmadd(sum.re, neg_half, x0.re),
        Traits::fmadd(sum.im, neg_half, x0.im),
    };
    y0 = x0.add(sum);
    if constexpr (Inverse) {
        y1 = {Traits::sub(mid.re, diff.im), Traits::add(mid.im, diff.re)};
        y2 = {Traits::add(mid.re, diff.im), Traits::sub(mid.im, diff.re)};
    } else {
        y1 = {Traits::add(mid.re, diff.im), Traits::sub(mid.im, diff.re)};
        y2 = {Traits::sub(mid.re, diff.im), Traits::add(mid.im, diff.re)};
    }
}

template <class Traits, bool Inverse>
IBDWT_FORCEINLINE void radix4(const ComplexV<Traits>& x0, const ComplexV<Traits>& x1,
                              const ComplexV<Traits>& x2, const ComplexV<Traits>& x3,
                              ComplexV<Traits>& y0, ComplexV<Traits>& y1,
                              ComplexV<Traits>& y2, ComplexV<Traits>& y3) noexcept {
    const auto e_sum = x0.add(x2);
    const auto e_diff = x0.sub(x2);
    const auto o_sum = x1.add(x3);
    const auto o_diff = x1.sub(x3);
    y0 = e_sum.add(o_sum);
    y2 = e_sum.sub(o_sum);
    if constexpr (Inverse) {
        y1 = {Traits::sub(e_diff.re, o_diff.im), Traits::add(e_diff.im, o_diff.re)};
        y3 = {Traits::add(e_diff.re, o_diff.im), Traits::sub(e_diff.im, o_diff.re)};
    } else {
        y1 = {Traits::add(e_diff.re, o_diff.im), Traits::sub(e_diff.im, o_diff.re)};
        y3 = {Traits::sub(e_diff.re, o_diff.im), Traits::add(e_diff.im, o_diff.re)};
    }
}

template <class Traits, bool Inverse>
IBDWT_FORCEINLINE void radix4_neg3(const ComplexV<Traits>& x0, const ComplexV<Traits>& x1,
                                   const ComplexV<Traits>& x2, const ComplexV<Traits>& neg_x3,
                                   ComplexV<Traits>& y0, ComplexV<Traits>& y1,
                                   ComplexV<Traits>& y2, ComplexV<Traits>& y3) noexcept {
    const auto e_sum = x0.add(x2);
    const auto e_diff = x0.sub(x2);
    const auto o_sum = x1.sub(neg_x3);
    const auto o_diff = x1.add(neg_x3);
    y0 = e_sum.add(o_sum);
    y2 = e_sum.sub(o_sum);
    if constexpr (Inverse) {
        y1 = {Traits::sub(e_diff.re, o_diff.im), Traits::add(e_diff.im, o_diff.re)};
        y3 = {Traits::add(e_diff.re, o_diff.im), Traits::sub(e_diff.im, o_diff.re)};
    } else {
        y1 = {Traits::add(e_diff.re, o_diff.im), Traits::sub(e_diff.im, o_diff.re)};
        y3 = {Traits::sub(e_diff.re, o_diff.im), Traits::add(e_diff.im, o_diff.re)};
    }
}

template <class Traits, bool Inverse>
IBDWT_FORCEINLINE ComplexV<Traits> rot1(const ComplexV<Traits>& v,
                                        typename Traits::Vec c1,
                                        typename Traits::Vec s1) noexcept {
    if constexpr (Inverse) {
        return {Traits::fmsub(v.re, c1, Traits::mul(v.im, s1)),
                Traits::fmadd(v.im, c1, Traits::mul(v.re, s1))};
    } else {
        return {Traits::fmadd(v.re, c1, Traits::mul(v.im, s1)),
                Traits::fmsub(v.im, c1, Traits::mul(v.re, s1))};
    }
}

template <class Traits, bool Inverse>
IBDWT_FORCEINLINE ComplexV<Traits> rot2(const ComplexV<Traits>& v,
                                        typename Traits::Vec s2) noexcept {
    if constexpr (Inverse) {
        return {Traits::mul(Traits::sub(v.re, v.im), s2),
                Traits::mul(Traits::add(v.re, v.im), s2)};
    } else {
        return {Traits::mul(Traits::add(v.re, v.im), s2),
                Traits::mul(Traits::sub(v.im, v.re), s2)};
    }
}

template <class Traits, bool Inverse>
IBDWT_FORCEINLINE ComplexV<Traits> rot3(const ComplexV<Traits>& v,
                                        typename Traits::Vec c1,
                                        typename Traits::Vec s1) noexcept {
    if constexpr (Inverse) {
        return {Traits::fmsub(v.re, s1, Traits::mul(v.im, c1)),
                Traits::fmadd(v.im, s1, Traits::mul(v.re, c1))};
    } else {
        return {Traits::fmadd(v.re, s1, Traits::mul(v.im, c1)),
                Traits::fmsub(v.im, s1, Traits::mul(v.re, c1))};
    }
}

template <class Traits, bool Inverse>
IBDWT_FORCEINLINE ComplexV<Traits> rot6(const ComplexV<Traits>& v,
                                        typename Traits::Vec s2,
                                        typename Traits::Vec neg_s2) noexcept {
    if constexpr (Inverse) {
        return {Traits::mul(Traits::add(v.re, v.im), neg_s2),
                Traits::mul(Traits::sub(v.re, v.im), s2)};
    } else {
        return {Traits::mul(Traits::sub(v.re, v.im), neg_s2),
                Traits::mul(Traits::add(v.re, v.im), neg_s2)};
    }
}

template <class Traits, bool Inverse>
IBDWT_FORCEINLINE void fft4(ComplexSlot<Traits>* IBDWT_RESTRICT row) noexcept {
    ComplexV<Traits> y0, y1, y2, y3;
    radix4<Traits, Inverse>(load_cv(row + 0), load_cv(row + 1), load_cv(row + 2), load_cv(row + 3),
                            y0, y1, y2, y3);
    store_cv(row + 0, y0);
    store_cv(row + 1, y1);
    store_cv(row + 2, y2);
    store_cv(row + 3, y3);
}

template <class Traits, bool Inverse>
IBDWT_FORCEINLINE void fft8(ComplexSlot<Traits>* IBDWT_RESTRICT row) noexcept {
    const auto s2 = Traits::splat(kSqrt1_2);
    const auto neg_s2 = Traits::splat(-kSqrt1_2);
    ComplexV<Traits> e0, e1, e2, e3, o0, o1r, o2, o3r;
    radix4<Traits, Inverse>(load_cv(row + 0), load_cv(row + 2), load_cv(row + 4), load_cv(row + 6),
                            e0, e1, e2, e3);
    radix4<Traits, Inverse>(load_cv(row + 1), load_cv(row + 3), load_cv(row + 5), load_cv(row + 7),
                            o0, o1r, o2, o3r);
    const auto o1 = rot2<Traits, Inverse>(o1r, s2);
    const auto o3 = rot6<Traits, Inverse>(o3r, s2, neg_s2);
    store_cv(row + 0, e0.add(o0));
    store_cv(row + 4, e0.sub(o0));
    store_cv(row + 1, e1.add(o1));
    store_cv(row + 5, e1.sub(o1));
    if constexpr (Inverse) {
        store_cv(row + 2, Traits::sub(e2.re, o2.im), Traits::add(e2.im, o2.re));
        store_cv(row + 6, Traits::add(e2.re, o2.im), Traits::sub(e2.im, o2.re));
    } else {
        store_cv(row + 2, Traits::add(e2.re, o2.im), Traits::sub(e2.im, o2.re));
        store_cv(row + 6, Traits::sub(e2.re, o2.im), Traits::add(e2.im, o2.re));
    }
    store_cv(row + 3, e3.add(o3));
    store_cv(row + 7, e3.sub(o3));
}

template <class Traits, bool Inverse>
IBDWT_NOINLINE void fft16(ComplexSlot<Traits>* IBDWT_RESTRICT row) noexcept {
    ComplexV<Traits> t00, t01, t02, t03;
    ComplexV<Traits> t10, t11, t12, t13;
    ComplexV<Traits> t20, t21, t22, t23;
    ComplexV<Traits> t30, t31, t32, t33;
    radix4<Traits, Inverse>(load_cv(row + 0), load_cv(row + 4),
                            load_cv(row + 8), load_cv(row + 12),
                            t00, t10, t20, t30);
    radix4<Traits, Inverse>(load_cv(row + 1), load_cv(row + 5),
                            load_cv(row + 9), load_cv(row + 13),
                            t01, t11, t21, t31);
    radix4<Traits, Inverse>(load_cv(row + 2), load_cv(row + 6),
                            load_cv(row + 10), load_cv(row + 14),
                            t02, t12, t22, t32);
    radix4<Traits, Inverse>(load_cv(row + 3), load_cv(row + 7),
                            load_cv(row + 11), load_cv(row + 15),
                            t03, t13, t23, t33);

    const auto c1 = Traits::splat(kC1_16);
    const auto s1 = Traits::splat(kS1_16);
    const auto s2 = Traits::splat(kSqrt1_2);
    const auto neg_s2 = Traits::splat(-kSqrt1_2);

    {
        ComplexV<Traits> y0, y1, y2, y3;
        radix4<Traits, Inverse>(t00, t01, t02, t03, y0, y1, y2, y3);
        store_cv(row + 0, y0);
        store_cv(row + 4, y1);
        store_cv(row + 8, y2);
        store_cv(row + 12, y3);
    }
    {
        const auto b = rot1<Traits, Inverse>(t11, c1, s1);
        const auto c = rot2<Traits, Inverse>(t12, s2);
        const auto d = rot3<Traits, Inverse>(t13, c1, s1);
        ComplexV<Traits> y0, y1, y2, y3;
        radix4<Traits, Inverse>(t10, b, c, d, y0, y1, y2, y3);
        store_cv(row + 1, y0);
        store_cv(row + 5, y1);
        store_cv(row + 9, y2);
        store_cv(row + 13, y3);
    }
    {
        const auto a = t20;
        const auto b = rot2<Traits, Inverse>(t21, s2);
        const auto c_raw = t22;
        const auto d = rot6<Traits, Inverse>(t23, s2, neg_s2);
        ComplexV<Traits> e_sum, e_diff;
        if constexpr (Inverse) {
            e_sum = {Traits::sub(a.re, c_raw.im), Traits::add(a.im, c_raw.re)};
            e_diff = {Traits::add(a.re, c_raw.im), Traits::sub(a.im, c_raw.re)};
        } else {
            e_sum = {Traits::add(a.re, c_raw.im), Traits::sub(a.im, c_raw.re)};
            e_diff = {Traits::sub(a.re, c_raw.im), Traits::add(a.im, c_raw.re)};
        }
        const auto o_sum = b.add(d);
        const auto o_diff = b.sub(d);
        store_cv(row + 2, e_sum.add(o_sum));
        store_cv(row + 10, e_sum.sub(o_sum));
        if constexpr (Inverse) {
            store_cv(row + 6, Traits::sub(e_diff.re, o_diff.im), Traits::add(e_diff.im, o_diff.re));
            store_cv(row + 14, Traits::add(e_diff.re, o_diff.im), Traits::sub(e_diff.im, o_diff.re));
        } else {
            store_cv(row + 6, Traits::add(e_diff.re, o_diff.im), Traits::sub(e_diff.im, o_diff.re));
            store_cv(row + 14, Traits::sub(e_diff.re, o_diff.im), Traits::add(e_diff.im, o_diff.re));
        }
    }
    {
        const auto b = rot3<Traits, Inverse>(t31, c1, s1);
        const auto c = rot6<Traits, Inverse>(t32, s2, neg_s2);
        const auto d = rot1<Traits, Inverse>(t33, c1, s1);
        ComplexV<Traits> y0, y1, y2, y3;
        radix4_neg3<Traits, Inverse>(t30, b, c, d, y0, y1, y2, y3);
        store_cv(row + 3, y0);
        store_cv(row + 7, y1);
        store_cv(row + 11, y2);
        store_cv(row + 15, y3);
    }
}

template <class Traits, bool Inverse>
IBDWT_NOINLINE void fft32(ComplexSlot<Traits>* IBDWT_RESTRICT row,
                          const Radix4Twiddle* IBDWT_RESTRICT tw32) noexcept {
    if constexpr (Inverse) {
        fft8<Traits, true>(row);
        fft8<Traits, true>(row + 8);
        fft8<Traits, true>(row + 16);
        fft8<Traits, true>(row + 24);
        {
            ComplexV<Traits> y0, y1, y2, y3;
            radix4<Traits, true>(load_cv(row + 0), load_cv(row + 8),
                                 load_cv(row + 16), load_cv(row + 24),
                                 y0, y1, y2, y3);
            store_cv(row + 0, y0);
            store_cv(row + 8, y1);
            store_cv(row + 16, y2);
            store_cv(row + 24, y3);
        }
        for (size_t j = 1; j < 8; ++j) {
            const auto& tw = tw32[j];
            const auto a0 = load_cv(row + j);
            const auto a1 = load_cv(row + j + 8).template mul_tw<true>(tw[0]);
            const auto a2 = load_cv(row + j + 16).template mul_tw<true>(tw[1]);
            const auto a3 = load_cv(row + j + 24).template mul_tw<true>(tw[2]);
            ComplexV<Traits> y0, y1, y2, y3;
            radix4<Traits, true>(a0, a1, a2, a3, y0, y1, y2, y3);
            store_cv(row + j, y0);
            store_cv(row + j + 8, y1);
            store_cv(row + j + 16, y2);
            store_cv(row + j + 24, y3);
        }
    } else {
        {
            ComplexV<Traits> y0, y1, y2, y3;
            radix4<Traits, false>(load_cv(row + 0), load_cv(row + 8),
                                  load_cv(row + 16), load_cv(row + 24),
                                  y0, y1, y2, y3);
            store_cv(row + 0, y0);
            store_cv(row + 8, y1);
            store_cv(row + 16, y2);
            store_cv(row + 24, y3);
        }
        for (size_t j = 1; j < 8; ++j) {
            const auto& tw = tw32[j];
            ComplexV<Traits> y0, y1, y2, y3;
            radix4<Traits, false>(load_cv(row + j), load_cv(row + j + 8),
                                  load_cv(row + j + 16), load_cv(row + j + 24),
                                  y0, y1, y2, y3);
            store_cv(row + j, y0);
            store_cv(row + j + 8, y1.template mul_tw<false>(tw[0]));
            store_cv(row + j + 16, y2.template mul_tw<false>(tw[1]));
            store_cv(row + j + 24, y3.template mul_tw<false>(tw[2]));
        }
        fft8<Traits, false>(row);
        fft8<Traits, false>(row + 8);
        fft8<Traits, false>(row + 16);
        fft8<Traits, false>(row + 24);
    }
}

template <class Traits, bool Inverse>
IBDWT_FORCEINLINE void radix4_stage_inline(ComplexSlot<Traits>* IBDWT_RESTRICT row,
                                           const Radix4Twiddle* IBDWT_RESTRICT twp,
                                           size_t q) noexcept {
    ComplexSlot<Traits>* IBDWT_RESTRICT r1 = row + q;
    ComplexSlot<Traits>* IBDWT_RESTRICT r2 = row + 2 * q;
    ComplexSlot<Traits>* IBDWT_RESTRICT r3 = row + 3 * q;
    if constexpr (Inverse) {
        for (size_t j = 0; j < q; ++j) {
            const auto& tw = twp[j];
            const auto a0 = load_cv(row + j);
            const auto a1 = load_cv(r1 + j).template mul_tw<true>(tw[0]);
            const auto a2 = load_cv(r2 + j).template mul_tw<true>(tw[1]);
            const auto a3 = load_cv(r3 + j).template mul_tw<true>(tw[2]);
            ComplexV<Traits> y0, y1, y2, y3;
            radix4<Traits, true>(a0, a1, a2, a3, y0, y1, y2, y3);
            store_cv(row + j, y0);
            store_cv(r1 + j, y1);
            store_cv(r2 + j, y2);
            store_cv(r3 + j, y3);
        }
    } else {
        for (size_t j = 0; j < q; ++j) {
            const auto& tw = twp[j];
            ComplexV<Traits> y0, y1, y2, y3;
            radix4<Traits, false>(load_cv(row + j), load_cv(r1 + j),
                                  load_cv(r2 + j), load_cv(r3 + j),
                                  y0, y1, y2, y3);
            store_cv(row + j, y0);
            store_cv(r1 + j, y1.template mul_tw<false>(tw[0]));
            store_cv(r2 + j, y2.template mul_tw<false>(tw[1]));
            store_cv(r3 + j, y3.template mul_tw<false>(tw[2]));
        }
    }
}

template <class Traits, bool Inverse>
IBDWT_NOINLINE void fft_pow2_rec(ComplexSlot<Traits>* IBDWT_RESTRICT row, size_t len,
                                 size_t stage_idx, const DwtScalarPlan& s) noexcept {
    switch (len) {
    case 4:
        fft4<Traits, Inverse>(row);
        return;
    case 8:
        fft8<Traits, Inverse>(row);
        return;
    case 16:
        fft16<Traits, Inverse>(row);
        return;
    case 32:
        fft32<Traits, Inverse>(row, s.tw_r4_32.data());
        return;
    case 64: {
        const auto& tw = s.tw_r4_stages[stage_idx];
        if constexpr (!Inverse) radix4_stage_inline<Traits, false>(row, tw.data(), tw.size());
        for (size_t i = 0; i < 64; i += 16) fft16<Traits, Inverse>(row + i);
        if constexpr (Inverse) radix4_stage_inline<Traits, true>(row, tw.data(), tw.size());
        return;
    }
    case 128: {
        const auto& tw = s.tw_r4_stages[stage_idx];
        if constexpr (!Inverse) radix4_stage_inline<Traits, false>(row, tw.data(), tw.size());
        for (size_t i = 0; i < 128; i += 32) fft32<Traits, Inverse>(row + i, s.tw_r4_32.data());
        if constexpr (Inverse) radix4_stage_inline<Traits, true>(row, tw.data(), tw.size());
        return;
    }
    default: {
        const size_t q = len >> 2;
        const auto& tw = s.tw_r4_stages[stage_idx];
        if constexpr (!Inverse) radix4_stage_inline<Traits, false>(row, tw.data(), tw.size());
        for (size_t i = 0; i < len; i += q) {
            fft_pow2_rec<Traits, Inverse>(row + i, q, stage_idx + 1, s);
        }
        if constexpr (Inverse) radix4_stage_inline<Traits, true>(row, tw.data(), tw.size());
        return;
    }
    }
}

template <class Traits>
IBDWT_FORCEINLINE void weighted_radix4_forward(const ComplexSlot<Traits>* IBDWT_RESTRICT input,
                                               const DoublePair* IBDWT_RESTRICT weights,
                                               const Radix4Twiddle* IBDWT_RESTRICT twp, size_t q,
                                               ComplexSlot<Traits>* IBDWT_RESTRICT sp) noexcept {
    const ComplexSlot<Traits>* IBDWT_RESTRICT in1 = input + q;
    const ComplexSlot<Traits>* IBDWT_RESTRICT in2 = input + 2 * q;
    const ComplexSlot<Traits>* IBDWT_RESTRICT in3 = input + 3 * q;
    ComplexSlot<Traits>* IBDWT_RESTRICT sp1 = sp + q;
    ComplexSlot<Traits>* IBDWT_RESTRICT sp2 = sp + 2 * q;
    ComplexSlot<Traits>* IBDWT_RESTRICT sp3 = sp + 3 * q;
    const DoublePair* IBDWT_RESTRICT w1p = weights + q;
    const DoublePair* IBDWT_RESTRICT w2p = weights + 2 * q;
    const DoublePair* IBDWT_RESTRICT w3p = weights + 3 * q;
    for (size_t j = 0; j < q; ++j) {
        const auto& tw = twp[j];
        const auto d0 = load_cv(input + j);
        const auto w0 = weights[j];
        const ComplexV<Traits> x0{Traits::mul(d0.re, Traits::splat(w0.first)),
                                  Traits::mul(d0.im, Traits::splat(w0.second))};
        const auto d1 = load_cv(in1 + j);
        const auto w1 = w1p[j];
        const ComplexV<Traits> x1{Traits::mul(d1.re, Traits::splat(w1.first)),
                                  Traits::mul(d1.im, Traits::splat(w1.second))};
        const auto d2 = load_cv(in2 + j);
        const auto w2 = w2p[j];
        const ComplexV<Traits> x2{Traits::mul(d2.re, Traits::splat(w2.first)),
                                  Traits::mul(d2.im, Traits::splat(w2.second))};
        const auto d3 = load_cv(in3 + j);
        const auto w3 = w3p[j];
        const ComplexV<Traits> x3{Traits::mul(d3.re, Traits::splat(w3.first)),
                                  Traits::mul(d3.im, Traits::splat(w3.second))};
        ComplexV<Traits> y0, y1, y2, y3;
        radix4<Traits, false>(x0, x1, x2, x3, y0, y1, y2, y3);
        store_cv(sp + j, y0);
        store_cv(sp1 + j, y1.template mul_tw<false>(tw[0]));
        store_cv(sp2 + j, y2.template mul_tw<false>(tw[1]));
        store_cv(sp3 + j, y3.template mul_tw<false>(tw[2]));
    }
}

template <class Traits, size_t OddM>
IBDWT_FORCEINLINE void forward_inline(const DevicePlan<Traits>& plan,
                                      const ComplexSlot<Traits>* IBDWT_RESTRICT in_ptr,
                                      ComplexSlot<Traits>* IBDWT_RESTRICT sp) noexcept {
    const auto& s = *plan.scalar;
    const size_t pow2_m = plan.shape.pow2_m;
    if constexpr (OddM == 1) {
        const DoublePair* IBDWT_RESTRICT wcol = s.weights_col.data();
        switch (pow2_m) {
        case 4: {
            const auto d0 = load_cv(in_ptr + 0);
            const auto d1 = load_cv(in_ptr + 1);
            const auto d2 = load_cv(in_ptr + 2);
            const auto d3 = load_cv(in_ptr + 3);
            const ComplexV<Traits> x0{Traits::mul(d0.re, Traits::splat(wcol[0].first)),
                                      Traits::mul(d0.im, Traits::splat(wcol[0].second))};
            const ComplexV<Traits> x1{Traits::mul(d1.re, Traits::splat(wcol[1].first)),
                                      Traits::mul(d1.im, Traits::splat(wcol[1].second))};
            const ComplexV<Traits> x2{Traits::mul(d2.re, Traits::splat(wcol[2].first)),
                                      Traits::mul(d2.im, Traits::splat(wcol[2].second))};
            const ComplexV<Traits> x3{Traits::mul(d3.re, Traits::splat(wcol[3].first)),
                                      Traits::mul(d3.im, Traits::splat(wcol[3].second))};
            ComplexV<Traits> y0, y1, y2, y3;
            radix4<Traits, false>(x0, x1, x2, x3, y0, y1, y2, y3);
            store_cv(sp + 0, y0);
            store_cv(sp + 1, y1);
            store_cv(sp + 2, y2);
            store_cv(sp + 3, y3);
            return;
        }
        case 8:
            for (size_t i = 0; i < 8; ++i) {
                const auto d = load_cv(in_ptr + i);
                store_cv(sp + i, Traits::mul(d.re, Traits::splat(wcol[i].first)),
                         Traits::mul(d.im, Traits::splat(wcol[i].second)));
            }
            fft8<Traits, false>(sp);
            return;
        case 16:
            for (size_t i = 0; i < 16; ++i) {
                const auto d = load_cv(in_ptr + i);
                store_cv(sp + i, Traits::mul(d.re, Traits::splat(wcol[i].first)),
                         Traits::mul(d.im, Traits::splat(wcol[i].second)));
            }
            fft16<Traits, false>(sp);
            return;
        case 32:
            weighted_radix4_forward(in_ptr, wcol, s.tw_r4_32.data(), 8, sp);
            fft8<Traits, false>(sp);
            fft8<Traits, false>(sp + 8);
            fft8<Traits, false>(sp + 16);
            fft8<Traits, false>(sp + 24);
            return;
        case 64:
            weighted_radix4_forward(in_ptr, wcol, s.tw_r4_stages[0].data(), 16, sp);
            fft16<Traits, false>(sp);
            fft16<Traits, false>(sp + 16);
            fft16<Traits, false>(sp + 32);
            fft16<Traits, false>(sp + 48);
            return;
        case 128:
            weighted_radix4_forward(in_ptr, wcol, s.tw_r4_stages[0].data(), 32, sp);
            fft32<Traits, false>(sp, s.tw_r4_32.data());
            fft32<Traits, false>(sp + 32, s.tw_r4_32.data());
            fft32<Traits, false>(sp + 64, s.tw_r4_32.data());
            fft32<Traits, false>(sp + 96, s.tw_r4_32.data());
            return;
        default: {
            const size_t q = pow2_m >> 2;
            weighted_radix4_forward(in_ptr, wcol, s.tw_r4_stages[0].data(), q, sp);
            fft_pow2_rec<Traits, false>(sp, q, 1, s);
            fft_pow2_rec<Traits, false>(sp + q, q, 1, s);
            fft_pow2_rec<Traits, false>(sp + 2 * q, q, 1, s);
            fft_pow2_rec<Traits, false>(sp + 3 * q, q, 1, s);
            return;
        }
        }
    } else {
        static_assert(OddM == 3, "Only OddM in {1, 3} is instantiated");
        const auto neg_half = Traits::splat(-0.5);
        const auto s3_2 = Traits::splat(kSqrt3_2);
        ComplexSlot<Traits>* IBDWT_RESTRICT r0 = sp;
        ComplexSlot<Traits>* IBDWT_RESTRICT r1 = sp + pow2_m;
        ComplexSlot<Traits>* IBDWT_RESTRICT r2 = sp + 2 * pow2_m;
        const ColTap3* IBDWT_RESTRICT taps = plan.col_taps3.data();
        for (size_t col = 0; col < pow2_m; ++col) {
            const auto& tap = taps[col];
            const auto d0 = load_off(in_ptr, tap.offs[0]);
            const auto d1 = load_off(in_ptr, tap.offs[1]);
            const auto d2 = load_off(in_ptr, tap.offs[2]);
            const ComplexV<Traits> x0{Traits::mul(d0.re, Traits::splat(tap.w[0].first)),
                                      Traits::mul(d0.im, Traits::splat(tap.w[0].second))};
            const ComplexV<Traits> x1{Traits::mul(d1.re, Traits::splat(tap.w[1].first)),
                                      Traits::mul(d1.im, Traits::splat(tap.w[1].second))};
            const ComplexV<Traits> x2{Traits::mul(d2.re, Traits::splat(tap.w[2].first)),
                                      Traits::mul(d2.im, Traits::splat(tap.w[2].second))};
            ComplexV<Traits> y0, y1, y2;
            radix3<Traits, false>(x0, x1, x2, neg_half, s3_2, y0, y1, y2);
            store_cv(r0 + col, y0);
            store_cv(r1 + col, y1);
            store_cv(r2 + col, y2);
        }
        if (pow2_m == 16) {
            for (size_t r = 0; r < 3; ++r) fft16<Traits, false>(sp + r * 16);
        } else if (pow2_m == 32) {
            for (size_t r = 0; r < 3; ++r) fft32<Traits, false>(sp + r * 32, s.tw_r4_32.data());
        } else if (pow2_m == 64) {
            const auto& tw = s.tw_r4_stages[0];
            for (size_t r = 0; r < 3; ++r) {
                ComplexSlot<Traits>* row = sp + r * 64;
                radix4_stage_inline<Traits, false>(row, tw.data(), 16);
                fft16<Traits, false>(row);
                fft16<Traits, false>(row + 16);
                fft16<Traits, false>(row + 32);
                fft16<Traits, false>(row + 48);
            }
        } else {
            for (size_t r = 0; r < 3; ++r) fft_pow2_rec<Traits, false>(sp + r * pow2_m, pow2_m, 0, s);
        }
    }
}

template <class Traits, size_t OddM>
IBDWT_NOINLINE void forward(const DevicePlan<Traits>& plan,
                            const ComplexSlot<Traits>* IBDWT_RESTRICT input,
                            ComplexSlot<Traits>* IBDWT_RESTRICT spectrum) noexcept {
    forward_inline<Traits, OddM>(plan, input, spectrum);
}

template <class Traits, size_t OddM>
IBDWT_NOINLINE void prepare_into(const DevicePlan<Traits>& plan,
                                 const ComplexSlot<Traits>* IBDWT_RESTRICT input,
                                 ComplexSlot<Traits>* IBDWT_RESTRICT sp,
                                 ComplexSlot<Traits>* IBDWT_RESTRICT prepared) noexcept {
    forward_inline<Traits, OddM>(plan, input, sp);
    store_cv(prepared + 0, load_cv(sp + 0));
    store_cv(prepared + 1, load_cv(sp + plan.scalar->mid_idx));
    ComplexSlot<Traits>* IBDWT_RESTRICT dst = prepared + 2;
    const size_t pair_count = plan.bin_offs.size();
    const auto* IBDWT_RESTRICT offs = plan.bin_offs.data();
    for (size_t slot = 0; slot < pair_count; ++slot) {
        const auto left = load_off(sp, offs[slot][0]);
        const auto right = load_off(sp, offs[slot][1]);
        store_cv(dst + 0, Traits::add(left.re, right.re), Traits::sub(left.im, right.im));
        store_cv(dst + 1, Traits::sub(left.re, right.re), Traits::add(left.im, right.im));
        dst += 2;
    }
}

template <class Traits>
IBDWT_NOINLINE bool repair_bands_slow(const DevicePlan<Traits>& plan,
                                      ComplexSlot<Traits>* IBDWT_RESTRICT buf,
                                      typename Traits::Vec r0, typename Traits::Vec r1,
                                      typename Traits::Vec r2, typename Traits::Vec r3,
                                      double* err_out) noexcept {
    const size_t half = plan.shape.half;
    const size_t pairs = half / 4;
    const auto zero = Traits::zero();
    const uint8_t* wflags = plan.scalar->widths_flag.data();
    typename Traits::Vec carries[4] = {r0, r1, r2, r3};
    for (size_t band = 0; band < 4; ++band) {
        auto carry = carries[band];
        size_t i = ((band + 1) * pairs + 1) % half;
        for (size_t step = 0; step <= half; ++step) {
            if (Traits::all_eq(carry, zero)) break;
            const auto old = load_cv(buf + i);
            const size_t w0 = wflags[2 * i];
            const auto v0 = Traits::add(old.re, carry);
            const auto c0 = Traits::round_nearest(Traits::mul(v0, plan.inv_bases[w0]));
            const auto re = Traits::fmadd(c0, plan.neg_bases[w0], v0);

            const size_t w1 = wflags[2 * i + 1];
            const auto v1 = Traits::add(old.im, c0);
            const auto c1 = Traits::round_nearest(Traits::mul(v1, plan.inv_bases[w1]));
            const auto im = Traits::fmadd(c1, plan.neg_bases[w1], v1);

            store_cv(buf + i, re, im);
            carry = c1;
            i = (i + 1) % half;
        }
        if (!Traits::all_eq(carry, zero)) {
            *err_out = std::numeric_limits<double>::infinity();
            return false;
        }
    }
    return true;
}

template <class Traits>
IBDWT_NOINLINE double extract_roundoff_error(typename Traits::Vec err_vec,
                                             typename Traits::Vec carry_sum) noexcept {
    double cs[Traits::kLanes];
    double ev[Traits::kLanes];
    Traits::storeu(cs, carry_sum);
    Traits::storeu(ev, err_vec);
    for (size_t l = 0; l < Traits::kLanes; ++l) {
        if (!std::isfinite(cs[l])) return std::numeric_limits<double>::infinity();
    }
    double peak = 0.0;
    for (size_t l = 0; l < Traits::kLanes; ++l) {
        if (std::isnan(ev[l])) return ev[l];
        if (ev[l] > peak) peak = ev[l];
    }
    return peak;
}

template <class Traits, bool CheckErr>
IBDWT_FORCEINLINE void norm_val_inline(const ComplexV<Traits>& r,
                                       const double* IBDWT_RESTRICT sc,
                                       const DoublePair* IBDWT_RESTRICT inv_neg,
                                       typename Traits::Vec& carry,
                                       typename Traits::Vec& err_re,
                                       typename Traits::Vec& err_im,
                                       ComplexSlot<Traits>* IBDWT_RESTRICT dst) noexcept {
    const auto x = Traits::mul(r.re, Traits::splat(sc[0]));
    const auto y = Traits::mul(r.im, Traits::splat(sc[1]));
    const auto rx = Traits::round_nearest(x);
    const auto ry = Traits::round_nearest(y);
    if constexpr (CheckErr) {
        err_re = Traits::vmax(err_re, Traits::abs(Traits::sub(x, rx)));
        err_im = Traits::vmax(err_im, Traits::abs(Traits::sub(y, ry)));
    }
    const auto in0 = inv_neg[0];
    const auto v0 = Traits::add(rx, carry);
    const auto mid_c = Traits::round_nearest(Traits::mul(v0, Traits::splat(in0.first)));
    const auto d_re = Traits::fmadd(mid_c, Traits::splat(in0.second), v0);

    const auto in1 = inv_neg[1];
    const auto v1 = Traits::add(ry, mid_c);
    const auto next_c = Traits::round_nearest(Traits::mul(v1, Traits::splat(in1.first)));
    const auto d_im = Traits::fmadd(next_c, Traits::splat(in1.second), v1);

    carry = next_c;
    store_cv(dst, d_re, d_im);
}

template <class Traits>
IBDWT_FORCEINLINE typename Traits::Vec bnd_step_inline(const DevicePlan<Traits>& plan,
                                                       size_t band, typename Traits::Vec carry,
                                                       ComplexSlot<Traits>* dst) noexcept {
    const auto old = load_cv(dst);
    const uint8_t w0 = plan.bnd_wide_flag[band].first;
    const uint8_t w1 = plan.bnd_wide_flag[band].second;
    const auto v0 = Traits::add(old.re, carry);
    const auto m = Traits::round_nearest(Traits::mul(v0, plan.inv_bases[w0]));
    const auto d_re = Traits::fmadd(m, plan.neg_bases[w0], v0);
    const auto v1 = Traits::add(old.im, m);
    const auto next = Traits::round_nearest(Traits::mul(v1, plan.inv_bases[w1]));
    const auto d_im = Traits::fmadd(next, plan.neg_bases[w1], v1);
    store_cv(dst, d_re, d_im);
    return next;
}

template <class Traits, size_t OddM, bool CheckErr>
IBDWT_NOINLINE bool inverse_and_normalize(const DevicePlan<Traits>& plan,
                                          const double* IBDWT_RESTRICT scales,
                                          ComplexSlot<Traits>* IBDWT_RESTRICT sp,
                                          ComplexSlot<Traits>* IBDWT_RESTRICT out_ptr,
                                          typename Traits::Vec& max_roundoff,
                                          double* err_out) noexcept {
    const auto& s = *plan.scalar;
    const size_t pow2_m = plan.shape.pow2_m;
    const size_t half = plan.shape.half;
    const size_t pairs = half / 4;
    const DoublePair* IBDWT_RESTRICT inv_neg = s.norm_inv_neg.data();

    ComplexSlot<Traits>* IBDWT_RESTRICT out0 = out_ptr;
    ComplexSlot<Traits>* IBDWT_RESTRICT out1 = out_ptr + pairs;
    ComplexSlot<Traits>* IBDWT_RESTRICT out2 = out_ptr + 2 * pairs;
    ComplexSlot<Traits>* IBDWT_RESTRICT out3 = out_ptr + 3 * pairs;

    typename Traits::Vec c0, c1, c2, c3, err_re, err_im;

    if constexpr (OddM == 1) {
        if (pow2_m >= 32) {
            const size_t q = pow2_m >> 2;
            const Radix4Twiddle* IBDWT_RESTRICT twp = nullptr;
            switch (pow2_m) {
            case 32:
                fft8<Traits, true>(sp);
                fft8<Traits, true>(sp + 8);
                fft8<Traits, true>(sp + 16);
                fft8<Traits, true>(sp + 24);
                twp = s.tw_r4_32.data();
                break;
            case 64:
                fft16<Traits, true>(sp);
                fft16<Traits, true>(sp + 16);
                fft16<Traits, true>(sp + 32);
                fft16<Traits, true>(sp + 48);
                twp = s.tw_r4_stages[0].data();
                break;
            case 128:
                fft32<Traits, true>(sp, s.tw_r4_32.data());
                fft32<Traits, true>(sp + 32, s.tw_r4_32.data());
                fft32<Traits, true>(sp + 64, s.tw_r4_32.data());
                fft32<Traits, true>(sp + 96, s.tw_r4_32.data());
                twp = s.tw_r4_stages[0].data();
                break;
            default:
                fft_pow2_rec<Traits, true>(sp, q, 1, s);
                fft_pow2_rec<Traits, true>(sp + q, q, 1, s);
                fft_pow2_rec<Traits, true>(sp + 2 * q, q, 1, s);
                fft_pow2_rec<Traits, true>(sp + 3 * q, q, 1, s);
                twp = s.tw_r4_stages[0].data();
                break;
            }
            const auto zero_v = Traits::zero();
            c0 = zero_v; c1 = zero_v; c2 = zero_v; c3 = zero_v;
            err_re = zero_v; err_im = zero_v;
            const ComplexSlot<Traits>* IBDWT_RESTRICT sp1 = sp + q;
            const ComplexSlot<Traits>* IBDWT_RESTRICT sp2 = sp + 2 * q;
            const ComplexSlot<Traits>* IBDWT_RESTRICT sp3 = sp + 3 * q;
            for (size_t pair = 0; pair < q; ++pair) {
                const auto& tw = twp[pair];
                const auto a0 = load_cv(sp + pair);
                const auto a1 = load_cv(sp1 + pair).template mul_tw<true>(tw[0]);
                const auto a2 = load_cv(sp2 + pair).template mul_tw<true>(tw[1]);
                const auto a3 = load_cv(sp3 + pair).template mul_tw<true>(tw[2]);
                ComplexV<Traits> y0, y1, y2, y3;
                radix4<Traits, true>(a0, a1, a2, a3, y0, y1, y2, y3);
                const size_t base_off = pair * 8;
                norm_val_inline<Traits, CheckErr>(y0, scales + base_off, inv_neg + base_off,
                                                  c0, err_re, err_im, out0 + pair);
                norm_val_inline<Traits, CheckErr>(y1, scales + base_off + 2, inv_neg + base_off + 2,
                                                  c1, err_re, err_im, out1 + pair);
                norm_val_inline<Traits, CheckErr>(y2, scales + base_off + 4, inv_neg + base_off + 4,
                                                  c2, err_re, err_im, out2 + pair);
                norm_val_inline<Traits, CheckErr>(y3, scales + base_off + 6, inv_neg + base_off + 6,
                                                  c3, err_re, err_im, out3 + pair);
            }
        } else {
            fft_pow2_rec<Traits, true>(sp, pow2_m, 0, s);
            const auto zero_v = Traits::zero();
            c0 = zero_v; c1 = zero_v; c2 = zero_v; c3 = zero_v;
            err_re = zero_v; err_im = zero_v;
            const ComplexSlot<Traits>* IBDWT_RESTRICT sp1 = sp + pairs;
            const ComplexSlot<Traits>* IBDWT_RESTRICT sp2 = sp + 2 * pairs;
            const ComplexSlot<Traits>* IBDWT_RESTRICT sp3 = sp + 3 * pairs;
            for (size_t pair = 0; pair < pairs; ++pair) {
                const size_t base_off = pair * 8;
                norm_val_inline<Traits, CheckErr>(load_cv(sp + pair), scales + base_off,
                                                  inv_neg + base_off, c0, err_re, err_im, out0 + pair);
                norm_val_inline<Traits, CheckErr>(load_cv(sp1 + pair), scales + base_off + 2,
                                                  inv_neg + base_off + 2, c1, err_re, err_im, out1 + pair);
                norm_val_inline<Traits, CheckErr>(load_cv(sp2 + pair), scales + base_off + 4,
                                                  inv_neg + base_off + 4, c2, err_re, err_im, out2 + pair);
                norm_val_inline<Traits, CheckErr>(load_cv(sp3 + pair), scales + base_off + 6,
                                                  inv_neg + base_off + 6, c3, err_re, err_im, out3 + pair);
            }
        }
    } else {
        static_assert(OddM == 3, "Only OddM in {1, 3} is instantiated");
        if (pow2_m == 16) {
            for (size_t r = 0; r < 3; ++r) fft16<Traits, true>(sp + r * 16);
        } else if (pow2_m == 32) {
            for (size_t r = 0; r < 3; ++r) fft32<Traits, true>(sp + r * 32, s.tw_r4_32.data());
        } else if (pow2_m == 64) {
            const auto& tw = s.tw_r4_stages[0];
            for (size_t r = 0; r < 3; ++r) {
                ComplexSlot<Traits>* row = sp + r * 64;
                fft16<Traits, true>(row);
                fft16<Traits, true>(row + 16);
                fft16<Traits, true>(row + 32);
                fft16<Traits, true>(row + 48);
                radix4_stage_inline<Traits, true>(row, tw.data(), 16);
            }
        } else {
            for (size_t r = 0; r < 3; ++r) fft_pow2_rec<Traits, true>(sp + r * pow2_m, pow2_m, 0, s);
        }
        const auto zero_v = Traits::zero();
        c0 = zero_v; c1 = zero_v; c2 = zero_v; c3 = zero_v;
        err_re = zero_v; err_im = zero_v;
        const auto neg_half = Traits::splat(-0.5);
        const auto s3_2 = Traits::splat(kSqrt3_2);
        const uint32_t* IBDWT_RESTRICT offs = plan.col_input_off.data();
        const ComplexSlot<Traits>* IBDWT_RESTRICT r1 = sp + pow2_m;
        const ComplexSlot<Traits>* IBDWT_RESTRICT r2 = sp + 2 * pow2_m;
        for (size_t col = 0; col < pow2_m; ++col) {
            ComplexV<Traits> y0, y1, y2;
            radix3<Traits, true>(load_cv(sp + col), load_cv(r1 + col), load_cv(r2 + col),
                                 neg_half, s3_2, y0, y1, y2);
            const size_t base = col * 3;
            store_off(out_ptr, offs[base], y0);
            store_off(out_ptr, offs[base + 1], y1);
            store_off(out_ptr, offs[base + 2], y2);
        }
        for (size_t pair = 0; pair < pairs; ++pair) {
            const size_t base_off = pair * 8;
            norm_val_inline<Traits, CheckErr>(load_cv(out0 + pair), scales + base_off,
                                              inv_neg + base_off, c0, err_re, err_im, out0 + pair);
            norm_val_inline<Traits, CheckErr>(load_cv(out1 + pair), scales + base_off + 2,
                                              inv_neg + base_off + 2, c1, err_re, err_im, out1 + pair);
            norm_val_inline<Traits, CheckErr>(load_cv(out2 + pair), scales + base_off + 4,
                                              inv_neg + base_off + 4, c2, err_re, err_im, out2 + pair);
            norm_val_inline<Traits, CheckErr>(load_cv(out3 + pair), scales + base_off + 6,
                                              inv_neg + base_off + 6, c3, err_re, err_im, out3 + pair);
        }
    }

    const auto zero = Traits::zero();
    const auto carry_sum = Traits::add(Traits::add(c0, c1), Traits::add(c2, c3));
    if constexpr (CheckErr) {
        const auto err_vec = Traits::vmax(err_re, err_im);
        const auto limit = Traits::splat(0.25);
        if (!Traits::all_lt_and_finite(err_vec, limit, carry_sum)) {
            *err_out = extract_roundoff_error<Traits>(err_vec, carry_sum);
            return false;
        }
        max_roundoff = Traits::vmax(max_roundoff, err_vec);
    } else {
        if (!Traits::all_finite(carry_sum)) {
            *err_out = std::numeric_limits<double>::infinity();
            return false;
        }
    }

    const auto r0 = bnd_step_inline(plan, 0, c0, out1);
    const auto r1 = bnd_step_inline(plan, 1, c1, out2);
    const auto r2 = bnd_step_inline(plan, 2, c2, out3);
    const auto r3 = bnd_step_inline(plan, 3, c3, out0);
    const auto rem_abs = Traits::add(Traits::add(Traits::abs(r0), Traits::abs(r1)),
                                     Traits::add(Traits::abs(r2), Traits::abs(r3)));
    if (!Traits::all_eq(rem_abs, zero)) {
        return repair_bands_slow<Traits>(plan, out_ptr, r0, r1, r2, r3, err_out);
    }
    return true;
}

// ============================================================================
// Spectral domain pointwise multiplication & Edwards combinations
// ============================================================================

template <class Traits>
IBDWT_NOINLINE void spectral_square(const DevicePlan<Traits>& plan,
                                    ComplexSlot<Traits>* IBDWT_RESTRICT ap) noexcept {
    const auto four = Traits::splat(4.0);
    const auto a0 = load_cv(ap + 0);
    store_cv(ap + 0, real_product(a0, a0, four));
    const size_t pair_count = plan.bin_offs.size();
    const auto* IBDWT_RESTRICT offs = plan.bin_offs.data();
    const auto* IBDWT_RESTRICT tws = plan.scalar->bin_tws.data();
    for (size_t slot = 0; slot < pair_count; ++slot) {
        const size_t lo_off = offs[slot][0];
        const size_t hi_off = offs[slot][1];
        const auto left = load_off(ap, lo_off);
        const auto right = load_off(ap, hi_off);
        const ComplexV<Traits> s{Traits::add(left.re, right.re), Traits::sub(left.im, right.im)};
        const ComplexV<Traits> d{Traits::sub(left.re, right.re), Traits::add(left.im, right.im)};
        const auto f = d.square().fmadd_scalar(tws[slot].first, tws[slot].second, s.square());
        const ComplexV<Traits> s_x2{Traits::add(s.re, s.re), Traits::add(s.im, s.im)};
        const auto h = s_x2.mul(d);
        ComplexV<Traits> lo, hi;
        emit_folded(f, h, lo, hi);
        store_off(ap, lo_off, lo);
        store_off(ap, hi_off, hi);
    }
    const size_t mid = plan.scalar->mid_idx;
    store_cv(ap + mid, load_cv(ap + mid).square().scale(four));
}

template <class Traits>
IBDWT_NOINLINE void spectral_mul_prepared(const DevicePlan<Traits>& plan,
                                          ComplexSlot<Traits>* IBDWT_RESTRICT ap,
                                          const ComplexSlot<Traits>* IBDWT_RESTRICT b) noexcept {
    const auto four = Traits::splat(4.0);
    store_cv(ap + 0, real_product(load_cv(ap + 0), load_cv(b + 0), four));
    const size_t pair_count = plan.bin_offs.size();
    const auto* IBDWT_RESTRICT offs = plan.bin_offs.data();
    const auto* IBDWT_RESTRICT tws = plan.scalar->bin_tws.data();
    const ComplexSlot<Traits>* IBDWT_RESTRICT bp = b + 2;
    for (size_t slot = 0; slot < pair_count; ++slot) {
        const size_t lo_off = offs[slot][0];
        const size_t hi_off = offs[slot][1];
        const auto left = load_off(ap, lo_off);
        const auto right = load_off(ap, hi_off);
        const ComplexV<Traits> s{Traits::add(left.re, right.re), Traits::sub(left.im, right.im)};
        const ComplexV<Traits> d{Traits::sub(left.re, right.re), Traits::add(left.im, right.im)};
        const auto b0 = load_cv(bp + 0);
        const auto b1 = load_cv(bp + 1);
        bp += 2;
        const auto f = d.mul(b1).fmadd_scalar(tws[slot].first, tws[slot].second, s.mul(b0));
        const auto h = s.fmadd(b1, d.mul(b0));
        ComplexV<Traits> lo, hi;
        emit_folded(f, h, lo, hi);
        store_off(ap, lo_off, lo);
        store_off(ap, hi_off, hi);
    }
    const size_t mid = plan.scalar->mid_idx;
    store_cv(ap + mid, load_cv(ap + mid).mul(load_cv(b + 1)).scale(four));
}

template <class Traits>
IBDWT_NOINLINE void prepared_product_into(const DevicePlan<Traits>& plan,
                                          const ComplexSlot<Traits>* IBDWT_RESTRICT a,
                                          const ComplexSlot<Traits>* IBDWT_RESTRICT b,
                                          ComplexSlot<Traits>* IBDWT_RESTRICT dp) noexcept {
    const auto four = Traits::splat(4.0);
    store_cv(dp + 0, real_product(load_cv(a + 0), load_cv(b + 0), four));
    const size_t pair_count = plan.bin_offs.size();
    const auto* IBDWT_RESTRICT offs = plan.bin_offs.data();
    const auto* IBDWT_RESTRICT tws = plan.scalar->bin_tws.data();
    const ComplexSlot<Traits>* IBDWT_RESTRICT ap = a + 2;
    const ComplexSlot<Traits>* IBDWT_RESTRICT bp = b + 2;
    for (size_t slot = 0; slot < pair_count; ++slot) {
        const auto a0 = load_cv(ap + 0);
        const auto a1 = load_cv(ap + 1);
        const auto b0 = load_cv(bp + 0);
        const auto b1 = load_cv(bp + 1);
        ap += 2;
        bp += 2;
        const auto f = a1.mul(b1).fmadd_scalar(tws[slot].first, tws[slot].second, a0.mul(b0));
        const auto h = a0.fmadd(b1, a1.mul(b0));
        ComplexV<Traits> lo, hi;
        emit_folded(f, h, lo, hi);
        store_off(dp, offs[slot][0], lo);
        store_off(dp, offs[slot][1], hi);
    }
    store_cv(dp + plan.scalar->mid_idx, load_cv(a + 1).mul(load_cv(b + 1)).scale(four));
}

template <class Traits>
IBDWT_NOINLINE void combine_squares_and_xy(const DevicePlan<Traits>& plan,
                                           const ComplexSlot<Traits>* IBDWT_RESTRICT spec_x,
                                           const ComplexSlot<Traits>* IBDWT_RESTRICT spec_y,
                                           ComplexSlot<Traits>* IBDWT_RESTRICT sp,
                                           ComplexSlot<Traits>* IBDWT_RESTRICT dp,
                                           ComplexSlot<Traits>* IBDWT_RESTRICT xyp) noexcept {
    const auto four = Traits::splat(4.0);
    const auto x0 = load_cv(spec_x + 0);
    const auto y0 = load_cv(spec_y + 0);
    const auto x2_dc = real_product(x0, x0, four);
    const auto y2_dc = real_product(y0, y0, four);
    const auto xy_dc = real_product(x0, y0, four);
    store_cv(sp + 0, y2_dc.add(x2_dc));
    store_cv(dp + 0, y2_dc.sub(x2_dc));
    store_cv(xyp + 0, xy_dc);

    const size_t pair_count = plan.bin_offs.size();
    const auto* IBDWT_RESTRICT offs = plan.bin_offs.data();
    const auto* IBDWT_RESTRICT tws = plan.scalar->bin_tws.data();
    const ComplexSlot<Traits>* IBDWT_RESTRICT xp = spec_x + 2;
    const ComplexSlot<Traits>* IBDWT_RESTRICT yp = spec_y + 2;
    for (size_t slot = 0; slot < pair_count; ++slot) {
        const auto x_s = load_cv(xp + 0);
        const auto x_d = load_cv(xp + 1);
        xp += 2;
        const auto y_s = load_cv(yp + 0);
        const auto y_d = load_cv(yp + 1);
        yp += 2;
        const double tw_re = tws[slot].first;
        const double tw_im = tws[slot].second;

        const auto fx = x_d.square().fmadd_scalar(tw_re, tw_im, x_s.square());
        const ComplexV<Traits> xs2{Traits::add(x_s.re, x_s.re), Traits::add(x_s.im, x_s.im)};
        const auto hx = xs2.mul(x_d);

        const auto fy = y_d.square().fmadd_scalar(tw_re, tw_im, y_s.square());
        const ComplexV<Traits> ys2{Traits::add(y_s.re, y_s.re), Traits::add(y_s.im, y_s.im)};
        const auto hy = ys2.mul(y_d);

        const auto fxy = x_d.mul(y_d).fmadd_scalar(tw_re, tw_im, x_s.mul(y_s));
        const auto hxy = x_s.fmadd(y_d, x_d.mul(y_s));

        ComplexV<Traits> s_lo, s_hi, d_lo, d_hi, xy_lo, xy_hi;
        emit_folded(fy.add(fx), hy.add(hx), s_lo, s_hi);
        emit_folded(fy.sub(fx), hy.sub(hx), d_lo, d_hi);
        emit_folded(fxy, hxy, xy_lo, xy_hi);
        const size_t lo_off = offs[slot][0];
        const size_t hi_off = offs[slot][1];
        store_off(sp, lo_off, s_lo);
        store_off(sp, hi_off, s_hi);
        store_off(dp, lo_off, d_lo);
        store_off(dp, hi_off, d_hi);
        store_off(xyp, lo_off, xy_lo);
        store_off(xyp, hi_off, xy_hi);
    }

    const auto x_m = load_cv(spec_x + 1);
    const auto y_m = load_cv(spec_y + 1);
    const auto x2_mid = x_m.square().scale(four);
    const auto y2_mid = y_m.square().scale(four);
    const auto xy_mid = x_m.mul(y_m).scale(four);
    const size_t mid = plan.scalar->mid_idx;
    store_cv(sp + mid, y2_mid.add(x2_mid));
    store_cv(dp + mid, y2_mid.sub(x2_mid));
    store_cv(xyp + mid, xy_mid);
}

template <class Traits, bool IsNeg>
IBDWT_NOINLINE void combine_madd_eh(const DevicePlan<Traits>& plan,
                                    const ComplexSlot<Traits>* IBDWT_RESTRICT spec_x,
                                    const ComplexSlot<Traits>* IBDWT_RESTRICT spec_y,
                                    const ComplexSlot<Traits>* IBDWT_RESTRICT entry,
                                    ComplexSlot<Traits>* IBDWT_RESTRICT ep,
                                    ComplexSlot<Traits>* IBDWT_RESTRICT hp) noexcept {
    const auto four = Traits::splat(4.0);
    const auto sx_dc = load_cv(spec_x + 0);
    const auto sy_dc = load_cv(spec_y + 0);
    const auto ex_dc = load_cv(entry + 0);
    const auto ey_dc = load_cv(entry + 1);
    const auto p_xy = real_product(sx_dc, ey_dc, four);
    const auto p_yx = real_product(sy_dc, ex_dc, four);
    const auto p_yy = real_product(sy_dc, ey_dc, four);
    const auto p_xx = real_product(sx_dc, ex_dc, four);
    if constexpr (IsNeg) {
        store_cv(ep + 0, p_xy.sub(p_yx));
        store_cv(hp + 0, p_yy.add(p_xx));
    } else {
        store_cv(ep + 0, p_xy.add(p_yx));
        store_cv(hp + 0, p_yy.sub(p_xx));
    }

    const size_t pair_count = plan.bin_offs.size();
    const auto* IBDWT_RESTRICT offs = plan.bin_offs.data();
    const auto* IBDWT_RESTRICT tws = plan.scalar->bin_tws.data();
    const ComplexSlot<Traits>* IBDWT_RESTRICT xp = spec_x + 2;
    const ComplexSlot<Traits>* IBDWT_RESTRICT yp = spec_y + 2;
    const ComplexSlot<Traits>* IBDWT_RESTRICT qp = entry + 4;
    for (size_t slot = 0; slot < pair_count; ++slot) {
        const auto x0 = load_cv(xp + 0);
        const auto x1 = load_cv(xp + 1);
        const auto y0 = load_cv(yp + 0);
        const auto y1 = load_cv(yp + 1);
        const auto qx0 = load_cv(qp + 0);
        const auto qx1 = load_cv(qp + 1);
        const auto qy0 = load_cv(qp + 2);
        const auto qy1 = load_cv(qp + 3);
        xp += 2;
        yp += 2;
        qp += 4;
        const size_t lo_off = offs[slot][0];
        const size_t hi_off = offs[slot][1];
        const double tw_re = tws[slot].first;
        const double tw_im = tws[slot].second;

        {
            const auto fe_s0 = x0.mul(qy0);
            const auto fe_d0 = x1.mul(qy1);
            const auto he0 = x1.fmadd(qy0, x0.mul(qy1));
            ComplexV<Traits> fe_s, fe_d, he;
            if constexpr (IsNeg) {
                fe_s = y0.fnmadd(qx0, fe_s0);
                fe_d = y1.fnmadd(qx1, fe_d0);
                he = y1.fnmadd(qx0, y0.fnmadd(qx1, he0));
            } else {
                fe_s = y0.fmadd(qx0, fe_s0);
                fe_d = y1.fmadd(qx1, fe_d0);
                he = y1.fmadd(qx0, y0.fmadd(qx1, he0));
            }
            const auto fe = fe_d.fmadd_scalar(tw_re, tw_im, fe_s);
            ComplexV<Traits> e_lo, e_hi;
            emit_folded(fe, he, e_lo, e_hi);
            store_off(ep, lo_off, e_lo);
            store_off(ep, hi_off, e_hi);
        }
        {
            const auto fh_s0 = y0.mul(qy0);
            const auto fh_d0 = y1.mul(qy1);
            const auto hh0 = y1.fmadd(qy0, y0.mul(qy1));
            ComplexV<Traits> fh_s, fh_d, hh;
            if constexpr (IsNeg) {
                fh_s = x0.fmadd(qx0, fh_s0);
                fh_d = x1.fmadd(qx1, fh_d0);
                hh = x1.fmadd(qx0, x0.fmadd(qx1, hh0));
            } else {
                fh_s = x0.fnmadd(qx0, fh_s0);
                fh_d = x1.fnmadd(qx1, fh_d0);
                hh = x1.fnmadd(qx0, x0.fnmadd(qx1, hh0));
            }
            const auto fh = fh_d.fmadd_scalar(tw_re, tw_im, fh_s);
            ComplexV<Traits> h_lo, h_hi;
            emit_folded(fh, hh, h_lo, h_hi);
            store_off(hp, lo_off, h_lo);
            store_off(hp, hi_off, h_hi);
        }
    }

    const auto sx_m = load_cv(spec_x + 1);
    const auto sy_m = load_cv(spec_y + 1);
    const auto ex_m = load_cv(entry + 2);
    const auto ey_m = load_cv(entry + 3);
    const size_t mid = plan.scalar->mid_idx;
    if constexpr (IsNeg) {
        store_cv(ep + mid, sy_m.fnmadd(ex_m, sx_m.mul(ey_m)).scale(four));
        store_cv(hp + mid, sx_m.fmadd(ex_m, sy_m.mul(ey_m)).scale(four));
    } else {
        store_cv(ep + mid, sy_m.fmadd(ex_m, sx_m.mul(ey_m)).scale(four));
        store_cv(hp + mid, sx_m.fnmadd(ex_m, sy_m.mul(ey_m)).scale(four));
    }
}

template <class Traits>
IBDWT_FORCEINLINE void sub_spectrum_in_place(ComplexSlot<Traits>* IBDWT_RESTRICT dp,
                                             const ComplexSlot<Traits>* IBDWT_RESTRICT rp,
                                             size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        store_cv(dp + i, load_cv(dp + i).sub(load_cv(rp + i)));
    }
}

template <class Traits, bool IsNeg>
IBDWT_FORCEINLINE void butterfly_spectra(ComplexSlot<Traits>* IBDWT_RESTRICT ap,
                                         ComplexSlot<Traits>* IBDWT_RESTRICT bp,
                                         size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        const auto av = load_cv(ap + i);
        const auto bv = load_cv(bp + i);
        if constexpr (IsNeg) {
            store_cv(ap + i, av.add(bv));
            store_cv(bp + i, av.sub(bv));
        } else {
            store_cv(ap + i, av.sub(bv));
            store_cv(bp + i, av.add(bv));
        }
    }
}

template <class Traits>
void pack_xy_pair(size_t half, const ComplexSlot<Traits>* IBDWT_RESTRICT sx,
                  const ComplexSlot<Traits>* IBDWT_RESTRICT sy,
                  ComplexSlot<Traits>* IBDWT_RESTRICT dst) noexcept {
    const size_t pair_count = half / 2 - 1;
    store_cv(dst + 0, load_cv(sx + 0));
    store_cv(dst + 1, load_cv(sy + 0));
    store_cv(dst + 2, load_cv(sx + 1));
    store_cv(dst + 3, load_cv(sy + 1));
    for (size_t slot = 0; slot < pair_count; ++slot) {
        const size_t s_off = 2 + 2 * slot;
        const size_t d_off = 4 + 4 * slot;
        store_cv(dst + d_off, load_cv(sx + s_off));
        store_cv(dst + d_off + 1, load_cv(sx + s_off + 1));
        store_cv(dst + d_off + 2, load_cv(sy + s_off));
        store_cv(dst + d_off + 3, load_cv(sy + s_off + 1));
    }
}

// ============================================================================
// Curve-agnostic ring arithmetic (mul / sqr mod M_p)
// ============================================================================

template <class Traits, size_t OddM>
BatchStatus mul_mod_mersenne_odd(const DwtScalarPlan& scalar, mpz_srcptr ring_mod,
                                 const mpz_t* a, const mpz_t* b, mpz_t* out,
                                 double* max_roundoff) {
    DevicePlan<Traits> plan(scalar);
    ExecState<Traits> st;
    if (!st.init(plan.shape.half)) return BatchStatus::OutOfMemory;

    plan.import_into(a, ring_mod, st.slot(ExecState<Traits>::RX));
    plan.import_into(b, ring_mod, st.slot(ExecState<Traits>::RY));
    prepare_into<Traits, OddM>(plan, st.slot(ExecState<Traits>::RX),
                               st.slot(ExecState<Traits>::TMP), st.slot(ExecState<Traits>::SPEC0));
    prepare_into<Traits, OddM>(plan, st.slot(ExecState<Traits>::RY),
                               st.slot(ExecState<Traits>::TMP), st.slot(ExecState<Traits>::SPEC1));
    prepared_product_into(plan, st.slot(ExecState<Traits>::SPEC0),
                          st.slot(ExecState<Traits>::SPEC1), st.slot(ExecState<Traits>::TMP));
    double err = 0.0;
    if (!inverse_and_normalize<Traits, OddM, true>(plan, scalar.norm_scales.data(),
                                                   st.slot(ExecState<Traits>::TMP),
                                                   st.slot(ExecState<Traits>::RZ),
                                                   st.max_roundoff, &err)) {
        if (max_roundoff) *max_roundoff = err;
        return BatchStatus::Roundoff;
    }
    plan.export_from(st.slot(ExecState<Traits>::RZ), ring_mod, out);
    if (max_roundoff) {
        *max_roundoff = extract_roundoff_error<Traits>(st.max_roundoff, Traits::zero());
    }
    return BatchStatus::Ok;
}

template <class Traits, size_t OddM>
BatchStatus sqr_mod_mersenne_odd(const DwtScalarPlan& scalar, mpz_srcptr ring_mod,
                                 const mpz_t* a, mpz_t* out, double* max_roundoff) {
    DevicePlan<Traits> plan(scalar);
    ExecState<Traits> st;
    if (!st.init(plan.shape.half)) return BatchStatus::OutOfMemory;

    plan.import_into(a, ring_mod, st.slot(ExecState<Traits>::RX));
    forward<Traits, OddM>(plan, st.slot(ExecState<Traits>::RX), st.slot(ExecState<Traits>::TMP));
    spectral_square(plan, st.slot(ExecState<Traits>::TMP));
    double err = 0.0;
    if (!inverse_and_normalize<Traits, OddM, true>(plan, scalar.norm_scales.data(),
                                                   st.slot(ExecState<Traits>::TMP),
                                                   st.slot(ExecState<Traits>::RZ),
                                                   st.max_roundoff, &err)) {
        if (max_roundoff) *max_roundoff = err;
        return BatchStatus::Roundoff;
    }
    plan.export_from(st.slot(ExecState<Traits>::RZ), ring_mod, out);
    if (max_roundoff) {
        *max_roundoff = extract_roundoff_error<Traits>(st.max_roundoff, Traits::zero());
    }
    return BatchStatus::Ok;
}

template <class Traits>
BatchStatus mul_mod_mersenne_impl(const DwtScalarPlan& scalar, mpz_srcptr ring_mod,
                                  const mpz_t* a, const mpz_t* b, mpz_t* out,
                                  double* max_roundoff) {
    if (scalar.shape.odd_m == 1)
        return mul_mod_mersenne_odd<Traits, 1>(scalar, ring_mod, a, b, out, max_roundoff);
    if (scalar.shape.odd_m == 3)
        return mul_mod_mersenne_odd<Traits, 3>(scalar, ring_mod, a, b, out, max_roundoff);
    return BatchStatus::InvalidArgument;
}

template <class Traits>
BatchStatus sqr_mod_mersenne_impl(const DwtScalarPlan& scalar, mpz_srcptr ring_mod,
                                  const mpz_t* a, mpz_t* out, double* max_roundoff) {
    if (scalar.shape.odd_m == 1)
        return sqr_mod_mersenne_odd<Traits, 1>(scalar, ring_mod, a, out, max_roundoff);
    if (scalar.shape.odd_m == 3)
        return sqr_mod_mersenne_odd<Traits, 3>(scalar, ring_mod, a, out, max_roundoff);
    return BatchStatus::InvalidArgument;
}

// ============================================================================
// Untwisted Edwards (a = +1) point operations & Stage 1 w-NAF loop
// ============================================================================

template <class Traits, size_t OddM, bool NeedT, bool CheckErr>
IBDWT_NOINLINE bool ed_dbl(const DevicePlan<Traits>& plan, ExecState<Traits>& st,
                           double* err_out) noexcept {
    const double* sc1 = plan.scalar->norm_scales.data();
    const double* sc2 = plan.scalar->norm_scales_x2.data();
    const size_t half = st.half;
    auto* rx = st.slot(ExecState<Traits>::RX);
    auto* ry = st.slot(ExecState<Traits>::RY);
    auto* rz = st.slot(ExecState<Traits>::RZ);
    auto* rt = st.slot(ExecState<Traits>::RT);
    auto* s0 = st.slot(ExecState<Traits>::SPEC0);
    auto* s1 = st.slot(ExecState<Traits>::SPEC1);
    auto* s2 = st.slot(ExecState<Traits>::SPEC2);
    auto* s3 = st.slot(ExecState<Traits>::SPEC3);
    auto* tmp = st.slot(ExecState<Traits>::TMP);
    auto mr = st.max_roundoff;

    prepare_into<Traits, OddM>(plan, rx, tmp, s0);
    prepare_into<Traits, OddM>(plan, ry, tmp, s1);
    combine_squares_and_xy(plan, s0, s1, tmp, ry, rt);

    if (!inverse_and_normalize<Traits, OddM, CheckErr>(plan, sc1, tmp, rx, mr, err_out)) return false;
    prepare_into<Traits, OddM>(plan, rx, tmp, s2);

    if (!inverse_and_normalize<Traits, OddM, CheckErr>(plan, sc1, ry, rx, mr, err_out)) return false;
    prepare_into<Traits, OddM>(plan, rx, tmp, s3);

    if (!inverse_and_normalize<Traits, OddM, CheckErr>(plan, sc2, rt, rx, mr, err_out)) return false;
    prepare_into<Traits, OddM>(plan, rx, tmp, s0);

    forward<Traits, OddM>(plan, rz, tmp);
    spectral_square(plan, tmp);
    if (!inverse_and_normalize<Traits, OddM, CheckErr>(plan, sc2, tmp, rx, mr, err_out)) return false;
    prepare_into<Traits, OddM>(plan, rx, tmp, s1);
    sub_spectrum_in_place(s1, s2, half);

    prepared_product_into(plan, s2, s3, tmp);
    if (!inverse_and_normalize<Traits, OddM, CheckErr>(plan, sc1, tmp, ry, mr, err_out)) return false;

    prepared_product_into(plan, s2, s1, tmp);
    if (!inverse_and_normalize<Traits, OddM, CheckErr>(plan, sc1, tmp, rz, mr, err_out)) return false;

    prepared_product_into(plan, s0, s1, tmp);
    if (!inverse_and_normalize<Traits, OddM, CheckErr>(plan, sc1, tmp, rx, mr, err_out)) return false;

    if constexpr (NeedT) {
        prepared_product_into(plan, s0, s3, tmp);
        if (!inverse_and_normalize<Traits, OddM, CheckErr>(plan, sc1, tmp, rt, mr, err_out)) return false;
    }

    st.max_roundoff = mr;
    return true;
}

template <class Traits, size_t OddM, bool IsNeg>
IBDWT_NOINLINE bool ed_madd(const DevicePlan<Traits>& plan, ExecState<Traits>& st,
                            const ComplexSlot<Traits>* entry, double* err_out) noexcept {
    const double* sc1 = plan.scalar->norm_scales.data();
    const size_t half = st.half;
    const auto* entry_c = entry + 2 * half;
    auto* rx = st.slot(ExecState<Traits>::RX);
    auto* ry = st.slot(ExecState<Traits>::RY);
    auto* rz = st.slot(ExecState<Traits>::RZ);
    auto* rt = st.slot(ExecState<Traits>::RT);
    auto* s0 = st.slot(ExecState<Traits>::SPEC0);
    auto* s1 = st.slot(ExecState<Traits>::SPEC1);
    auto* s2 = st.slot(ExecState<Traits>::SPEC2);
    auto* s3 = st.slot(ExecState<Traits>::SPEC3);
    auto* tmp = st.slot(ExecState<Traits>::TMP);
    auto mr = st.max_roundoff;

    prepare_into<Traits, OddM>(plan, rx, tmp, s0);
    prepare_into<Traits, OddM>(plan, ry, tmp, s1);
    combine_madd_eh<Traits, IsNeg>(plan, s0, s1, entry, tmp, ry);

    if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, rx, mr, err_out)) return false;
    prepare_into<Traits, OddM>(plan, rx, tmp, s0);

    if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, ry, rx, mr, err_out)) return false;
    prepare_into<Traits, OddM>(plan, rx, tmp, s1);

    forward<Traits, OddM>(plan, rt, tmp);
    spectral_mul_prepared(plan, tmp, entry_c);
    if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, rx, mr, err_out)) return false;

    prepare_into<Traits, OddM>(plan, rz, tmp, s2);
    prepare_into<Traits, OddM>(plan, rx, tmp, s3);
    butterfly_spectra<Traits, IsNeg>(s2, s3, half);

    prepared_product_into(plan, s1, s3, tmp);
    if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, ry, mr, err_out)) return false;

    prepared_product_into(plan, s2, s3, tmp);
    if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, rz, mr, err_out)) return false;

    prepared_product_into(plan, s0, s2, tmp);
    if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, rx, mr, err_out)) return false;

    st.max_roundoff = mr;
    return true;
}

template <class Traits, size_t OddM, bool NeedT>
IBDWT_NOINLINE bool ed_add_fixed_proj(const DevicePlan<Traits>& plan, ExecState<Traits>& st,
                                      const ComplexSlot<Traits>* p2_xy,
                                      const ComplexSlot<Traits>* p2_z,
                                      const ComplexSlot<Traits>* p2_dt,
                                      double* err_out) noexcept {
    const double* sc1 = plan.scalar->norm_scales.data();
    const size_t half = st.half;
    auto* rx = st.slot(ExecState<Traits>::RX);
    auto* ry = st.slot(ExecState<Traits>::RY);
    auto* rz = st.slot(ExecState<Traits>::RZ);
    auto* rt = st.slot(ExecState<Traits>::RT);
    auto* s0 = st.slot(ExecState<Traits>::SPEC0);
    auto* s1 = st.slot(ExecState<Traits>::SPEC1);
    auto* s2 = st.slot(ExecState<Traits>::SPEC2);
    auto* s3 = st.slot(ExecState<Traits>::SPEC3);
    auto* tmp = st.slot(ExecState<Traits>::TMP);
    auto mr = st.max_roundoff;

    prepare_into<Traits, OddM>(plan, rx, tmp, s0);
    prepare_into<Traits, OddM>(plan, ry, tmp, s1);
    combine_madd_eh<Traits, false>(plan, s0, s1, p2_xy, tmp, ry);

    if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, rx, mr, err_out)) return false;
    prepare_into<Traits, OddM>(plan, rx, tmp, s0);

    if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, ry, rx, mr, err_out)) return false;
    prepare_into<Traits, OddM>(plan, rx, tmp, s1);

    forward<Traits, OddM>(plan, rt, tmp);
    spectral_mul_prepared(plan, tmp, p2_dt);
    if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, rx, mr, err_out)) return false;

    forward<Traits, OddM>(plan, rz, tmp);
    spectral_mul_prepared(plan, tmp, p2_z);
    if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, ry, mr, err_out)) return false;

    prepare_into<Traits, OddM>(plan, ry, tmp, s2);
    prepare_into<Traits, OddM>(plan, rx, tmp, s3);
    butterfly_spectra<Traits, false>(s2, s3, half);

    prepared_product_into(plan, s0, s2, tmp);
    if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, rx, mr, err_out)) return false;

    prepared_product_into(plan, s1, s3, tmp);
    if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, ry, mr, err_out)) return false;

    prepared_product_into(plan, s2, s3, tmp);
    if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, rz, mr, err_out)) return false;

    if constexpr (NeedT) {
        prepared_product_into(plan, s0, s1, tmp);
        if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, rt, mr, err_out)) return false;
    }

    st.max_roundoff = mr;
    return true;
}

// Build odd-multiple affine dictionary P, 3P, ..., (2*npts-1)P in SIMD, performing
// Montgomery batch inversion modulo target_n (NOT ring_mod) so cofactors N | M_p remain
// valid even when intermediate denominators share known factors of M_p / N.
template <class Traits, size_t OddM>
BatchStatus build_table_simd(const DevicePlan<Traits>& plan, ExecState<Traits>& st,
                             TableArena<Traits>& table, const EdwardsBatchRequest& req,
                             size_t npts, double* err_out) {
    constexpr size_t L = Traits::kLanes;
    const size_t half = st.half;
    const double* sc1 = plan.scalar->norm_scales.data();

    AlignedBuffer<ComplexSlot<Traits>> d_spec;
    if (!d_spec.allocate(half)) return BatchStatus::OutOfMemory;
    plan.import_into(req.d, req.ring_mod, st.slot(ExecState<Traits>::RX));
    prepare_into<Traits, OddM>(plan, st.slot(ExecState<Traits>::RX),
                               st.slot(ExecState<Traits>::TMP), d_spec.data());

    mpz_t ones[L];
    for (size_t l = 0; l < L; ++l) mpz_init_set_ui(ones[l], 1);
    plan.import_into(req.px, req.ring_mod, st.slot(ExecState<Traits>::RX));
    plan.import_into(req.py, req.ring_mod, st.slot(ExecState<Traits>::RY));
    plan.import_into(ones, req.ring_mod, st.slot(ExecState<Traits>::RZ));
    for (size_t l = 0; l < L; ++l) mpz_clear(ones[l]);

    // Entry 0: (prep(x1), prep(y1), prep(d * x1 * y1)), and RT = x1 * y1
    {
        auto mr = st.max_roundoff;
        auto* rx = st.slot(ExecState<Traits>::RX);
        auto* ry = st.slot(ExecState<Traits>::RY);
        auto* rt = st.slot(ExecState<Traits>::RT);
        auto* tmp = st.slot(ExecState<Traits>::TMP);
        auto* s0 = st.slot(ExecState<Traits>::SPEC0);
        auto* s1 = st.slot(ExecState<Traits>::SPEC1);
        auto* s2 = st.slot(ExecState<Traits>::SPEC2);
        auto* s3 = st.slot(ExecState<Traits>::SPEC3);

        prepare_into<Traits, OddM>(plan, rx, tmp, s0);
        prepare_into<Traits, OddM>(plan, ry, tmp, s1);
        prepared_product_into(plan, s0, s1, tmp);
        if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, rt, mr, err_out))
            return BatchStatus::Roundoff;
        prepare_into<Traits, OddM>(plan, rt, tmp, s3);
        prepared_product_into(plan, s3, d_spec.data(), tmp);
        if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, s2, mr, err_out))
            return BatchStatus::Roundoff;
        prepare_into<Traits, OddM>(plan, s2, tmp, s3);
        st.max_roundoff = mr;
        table.write_entry(0, half, s0, s1, s3);
    }

    if (npts <= 1) return BatchStatus::Ok;

    AlignedBuffer<ComplexSlot<Traits>> p1_x, p1_y, p1_z, p1_t;
    AlignedBuffer<ComplexSlot<Traits>> p2_xy, p2_z, p2_dt;
    if (!p1_x.allocate(half) || !p1_y.allocate(half) || !p1_z.allocate(half) || !p1_t.allocate(half) ||
        !p2_xy.allocate(2 * half) || !p2_z.allocate(half) || !p2_dt.allocate(half)) {
        return BatchStatus::OutOfMemory;
    }
    const size_t slot_bytes = half * sizeof(ComplexSlot<Traits>);
    std::memcpy(p1_x.data(), st.slot(ExecState<Traits>::RX), slot_bytes);
    std::memcpy(p1_y.data(), st.slot(ExecState<Traits>::RY), slot_bytes);
    std::memcpy(p1_z.data(), st.slot(ExecState<Traits>::RZ), slot_bytes);
    std::memcpy(p1_t.data(), st.slot(ExecState<Traits>::RT), slot_bytes);

    if (!ed_dbl<Traits, OddM, true, true>(plan, st, err_out)) return BatchStatus::Roundoff;

    {
        auto mr = st.max_roundoff;
        auto* rx = st.slot(ExecState<Traits>::RX);
        auto* ry = st.slot(ExecState<Traits>::RY);
        auto* rz = st.slot(ExecState<Traits>::RZ);
        auto* rt = st.slot(ExecState<Traits>::RT);
        auto* tmp = st.slot(ExecState<Traits>::TMP);
        auto* s0 = st.slot(ExecState<Traits>::SPEC0);
        auto* s1 = st.slot(ExecState<Traits>::SPEC1);
        prepare_into<Traits, OddM>(plan, rx, tmp, s0);
        prepare_into<Traits, OddM>(plan, ry, tmp, s1);
        prepare_into<Traits, OddM>(plan, rz, tmp, p2_z.data());
        prepare_into<Traits, OddM>(plan, rt, tmp, p2_dt.data());
        prepared_product_into(plan, p2_dt.data(), d_spec.data(), tmp);
        if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, rx, mr, err_out))
            return BatchStatus::Roundoff;
        prepare_into<Traits, OddM>(plan, rx, tmp, p2_dt.data());
        st.max_roundoff = mr;
        pack_xy_pair(half, s0, s1, p2_xy.data());
    }

    // Restore P1 and generate 3P, 5P, ..., (2*npts-1)P + Z prefix products.
    std::memcpy(st.slot(ExecState<Traits>::RX), p1_x.data(), slot_bytes);
    std::memcpy(st.slot(ExecState<Traits>::RY), p1_y.data(), slot_bytes);
    std::memcpy(st.slot(ExecState<Traits>::RZ), p1_z.data(), slot_bytes);
    std::memcpy(st.slot(ExecState<Traits>::RT), p1_t.data(), slot_bytes);

    const size_t m = npts - 1;
    AlignedBuffer<ComplexSlot<Traits>> proj_x, proj_y, proj_z, prefix_z;
    if (!proj_x.allocate(m * half) || !proj_y.allocate(m * half) ||
        !proj_z.allocate(m * half) || !prefix_z.allocate(m * half)) {
        return BatchStatus::OutOfMemory;
    }

    for (size_t k = 0; k < m; ++k) {
        const bool ok = (k + 1 < m)
            ? ed_add_fixed_proj<Traits, OddM, true>(plan, st, p2_xy.data(), p2_z.data(), p2_dt.data(), err_out)
            : ed_add_fixed_proj<Traits, OddM, false>(plan, st, p2_xy.data(), p2_z.data(), p2_dt.data(), err_out);
        if (!ok) return BatchStatus::Roundoff;

        const size_t off = k * half;
        std::memcpy(proj_x.data() + off, st.slot(ExecState<Traits>::RX), slot_bytes);
        std::memcpy(proj_y.data() + off, st.slot(ExecState<Traits>::RY), slot_bytes);
        std::memcpy(proj_z.data() + off, st.slot(ExecState<Traits>::RZ), slot_bytes);

        if (k == 0) {
            std::memcpy(prefix_z.data(), st.slot(ExecState<Traits>::RZ), slot_bytes);
        } else {
            auto mr = st.max_roundoff;
            auto* tmp = st.slot(ExecState<Traits>::TMP);
            auto* s0 = st.slot(ExecState<Traits>::SPEC0);
            auto* s1 = st.slot(ExecState<Traits>::SPEC1);
            prepare_into<Traits, OddM>(plan, prefix_z.data() + (k - 1) * half, tmp, s0);
            prepare_into<Traits, OddM>(plan, st.slot(ExecState<Traits>::RZ), tmp, s1);
            prepared_product_into(plan, s0, s1, tmp);
            if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp,
                                                           prefix_z.data() + off, mr, err_out))
                return BatchStatus::Roundoff;
            st.max_roundoff = mr;
        }
    }

    // Export final prefix product and invert modulo target_n (one inversion per lane).
    mpz_t acc_lanes[L], inv_lanes[L];
    for (size_t l = 0; l < L; ++l) {
        mpz_init(acc_lanes[l]);
        mpz_init(inv_lanes[l]);
    }
    plan.export_from(prefix_z.data() + (m - 1) * half, req.ring_mod, acc_lanes);
    bool all_inv = true;
    for (size_t l = 0; l < L; ++l) {
        mpz_mod(acc_lanes[l], acc_lanes[l], req.target_n);
        if (mpz_sgn(acc_lanes[l]) == 0 || mpz_invert(inv_lanes[l], acc_lanes[l], req.target_n) == 0) {
            all_inv = false;
            break;
        }
    }
    if (all_inv) {
        plan.import_into(inv_lanes, req.ring_mod, st.slot(ExecState<Traits>::RT));
    }
    for (size_t l = 0; l < L; ++l) {
        mpz_clear(acc_lanes[l]);
        mpz_clear(inv_lanes[l]);
    }
    if (!all_inv) return BatchStatus::SetupNonUnit;

    // Unwind Montgomery batch inversion in SIMD and write TableArena entries j = npts-1 .. 1.
    for (size_t j = npts - 1; j >= 1; --j) {
        const size_t k = j - 1;
        const size_t off = k * half;
        auto mr = st.max_roundoff;
        auto* rx = st.slot(ExecState<Traits>::RX);
        auto* ry = st.slot(ExecState<Traits>::RY);
        auto* rz = st.slot(ExecState<Traits>::RZ);
        auto* rt = st.slot(ExecState<Traits>::RT);
        auto* tmp = st.slot(ExecState<Traits>::TMP);
        auto* s0 = st.slot(ExecState<Traits>::SPEC0);
        auto* s1 = st.slot(ExecState<Traits>::SPEC1);
        auto* s2 = st.slot(ExecState<Traits>::SPEC2);
        auto* s3 = st.slot(ExecState<Traits>::SPEC3);

        if (j == 1) {
            std::memcpy(rz, rt, slot_bytes);
        } else {
            prepare_into<Traits, OddM>(plan, rt, tmp, s3); // prep(inv_acc)
            prepare_into<Traits, OddM>(plan, prefix_z.data() + (k - 1) * half, tmp, s0);
            prepared_product_into(plan, s3, s0, tmp);
            if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, rz, mr, err_out))
                return BatchStatus::Roundoff;
            prepare_into<Traits, OddM>(plan, proj_z.data() + off, tmp, s1);
            prepared_product_into(plan, s3, s1, tmp);
            if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, rt, mr, err_out))
                return BatchStatus::Roundoff;
        }

        // x_j = proj_x[k] * z_inv, y_j = proj_y[k] * z_inv, c_j = d * x_j * y_j
        prepare_into<Traits, OddM>(plan, rz, tmp, s3);
        prepare_into<Traits, OddM>(plan, proj_x.data() + off, tmp, s0);
        prepared_product_into(plan, s0, s3, tmp);
        if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, rx, mr, err_out))
            return BatchStatus::Roundoff;

        prepare_into<Traits, OddM>(plan, proj_y.data() + off, tmp, s1);
        prepared_product_into(plan, s1, s3, tmp);
        if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, ry, mr, err_out))
            return BatchStatus::Roundoff;

        prepare_into<Traits, OddM>(plan, rx, tmp, s0);
        prepare_into<Traits, OddM>(plan, ry, tmp, s1);
        prepared_product_into(plan, s0, s1, tmp);
        if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, s2, mr, err_out))
            return BatchStatus::Roundoff;
        prepare_into<Traits, OddM>(plan, s2, tmp, s3);
        prepared_product_into(plan, s3, d_spec.data(), tmp);
        if (!inverse_and_normalize<Traits, OddM, true>(plan, sc1, tmp, s2, mr, err_out))
            return BatchStatus::Roundoff;
        prepare_into<Traits, OddM>(plan, s2, tmp, s3);

        st.max_roundoff = mr;
        table.write_entry(j, half, s0, s1, s3);
    }

    return BatchStatus::Ok;
}

template <class Traits, size_t OddM>
BatchStatus edwards_stage1_odd(const EdwardsBatchRequest& req, EdwardsBatchMetrics& metrics) {
    constexpr size_t L = Traits::kLanes;
    if (!req.plan || !req.naf || req.lanes != L) return BatchStatus::InvalidArgument;
    const int w = req.naf->window();
    if (w < 2 || w > 14) return BatchStatus::InvalidArgument;
    const size_t npts = size_t{1} << (w - 2);

    DevicePlan<Traits> plan(*req.plan);
    ExecState<Traits> st;
    TableArena<Traits> table;
    if (!st.init(plan.shape.half) || !table.init(npts, plan.shape.half)) {
        return BatchStatus::OutOfMemory;
    }

    double err = 0.0;
    const BatchStatus table_st = build_table_simd<Traits, OddM>(plan, st, table, req, npts, &err);
    if (table_st != BatchStatus::Ok) {
        if (table_st == BatchStatus::Roundoff) metrics.failed_roundoff = err;
        return table_st;
    }

    // Initialize accumulator R: either resumed (Rx0, Ry0, Rz0, T0) or identity (0, 1, 1, 0).
    const size_t total = req.naf->size();
    const size_t start = (req.resume_digit > 0 && req.resume_digit < total &&
                          req.rx0 && req.ry0 && req.rz0)
                             ? req.resume_digit
                             : 0;
    if (start > 0) {
        mpz_t rt0[L], zinv;
        mpz_init(zinv);
        for (size_t l = 0; l < L; ++l) mpz_init(rt0[l]);
        bool ok = true;
        for (size_t l = 0; l < L; ++l) {
            if (mpz_invert(zinv, req.rz0[l], req.target_n) == 0) {
                ok = false;
                break;
            }
            mpz_mul(rt0[l], req.rx0[l], req.ry0[l]);
            mpz_mod(rt0[l], rt0[l], req.target_n);
            mpz_mul(rt0[l], rt0[l], zinv);
            mpz_mod(rt0[l], rt0[l], req.target_n);
        }
        mpz_clear(zinv);
        if (ok) {
            plan.import_into(req.rx0, req.ring_mod, st.slot(ExecState<Traits>::RX));
            plan.import_into(req.ry0, req.ring_mod, st.slot(ExecState<Traits>::RY));
            plan.import_into(req.rz0, req.ring_mod, st.slot(ExecState<Traits>::RZ));
            plan.import_into(rt0, req.ring_mod, st.slot(ExecState<Traits>::RT));
        }
        for (size_t l = 0; l < L; ++l) mpz_clear(rt0[l]);
        if (!ok) return BatchStatus::SetupNonUnit;
    } else {
        mpz_t zeros[L], ones[L];
        for (size_t l = 0; l < L; ++l) {
            mpz_init_set_ui(zeros[l], 0);
            mpz_init_set_ui(ones[l], 1);
        }
        plan.import_into(zeros, req.ring_mod, st.slot(ExecState<Traits>::RX));
        plan.import_into(ones, req.ring_mod, st.slot(ExecState<Traits>::RY));
        plan.import_into(ones, req.ring_mod, st.slot(ExecState<Traits>::RZ));
        plan.import_into(zeros, req.ring_mod, st.slot(ExecState<Traits>::RT));
        for (size_t l = 0; l < L; ++l) {
            mpz_clear(zeros[l]);
            mpz_clear(ones[l]);
        }
    }

    const EdwardsNafPlan& digits = *req.naf;
    const size_t stride = req.progress_stride > 0 ? req.progress_stride : 16384;
    uint64_t ffts = 0;

    mpz_t prog_x[L], prog_y[L], prog_z[L];
    if (req.progress) {
        for (size_t l = 0; l < L; ++l) {
            mpz_init(prog_x[l]);
            mpz_init(prog_y[l]);
            mpz_init(prog_z[l]);
        }
    }
    auto cleanup_prog = [&]() {
        if (req.progress) {
            for (size_t l = 0; l < L; ++l) {
                mpz_clear(prog_x[l]);
                mpz_clear(prog_y[l]);
                mpz_clear(prog_z[l]);
            }
        }
    };

    const char* timing = std::getenv("ECM_EDWARDS_NAF_TIMING");
    const bool measure_loop = timing && std::strcmp(timing, "1") == 0;
    using Clock = std::chrono::steady_clock;
    const auto loop_start = measure_loop ? Clock::now() : Clock::time_point{};

    for (size_t i = start; i < total; ++i) {
        if (req.progress && total > stride && (i % stride) == 0) {
            plan.export_from(st.slot(ExecState<Traits>::RX), req.ring_mod, prog_x);
            plan.export_from(st.slot(ExecState<Traits>::RY), req.ring_mod, prog_y);
            plan.export_from(st.slot(ExecState<Traits>::RZ), req.ring_mod, prog_z);
            for (size_t l = 0; l < L; ++l) {
                mpz_mod(prog_x[l], prog_x[l], req.target_n);
                mpz_mod(prog_y[l], prog_y[l], req.target_n);
                mpz_mod(prog_z[l], prog_z[l], req.target_n);
            }
            if (req.progress(req.progress_ctx, i, total, prog_x, prog_y, prog_z) != 0) {
                cleanup_prog();
                return BatchStatus::Stopped;
            }
        }

        const int dgt = digits[total - 1 - i];
        const bool need_t = (dgt != 0);
        const bool check_err = need_t || ((i & 255u) == 0) || (i < 64);
        bool ok = false;
        if (need_t) {
            ok = ed_dbl<Traits, OddM, true, true>(plan, st, &err);
            ffts += 15;
        } else if (check_err) {
            ok = ed_dbl<Traits, OddM, false, true>(plan, st, &err);
            ffts += 14;
        } else {
            ok = ed_dbl<Traits, OddM, false, false>(plan, st, &err);
            ffts += 14;
        }
        if (!ok) {
            metrics.failed_roundoff = err;
            cleanup_prog();
            return BatchStatus::Roundoff;
        }

        if (dgt != 0) {
            const size_t idx = static_cast<size_t>(dgt > 0 ? dgt : -dgt) - 1;
            const size_t j = idx >> 1;
            const auto* entry = table.entry(j);
            const bool add_ok = (dgt > 0)
                ? ed_madd<Traits, OddM, false>(plan, st, entry, &err)
                : ed_madd<Traits, OddM, true>(plan, st, entry, &err);
            ffts += 14;
            if (!add_ok) {
                metrics.failed_roundoff = err;
                cleanup_prog();
                return BatchStatus::Roundoff;
            }
        }
    }

    if (measure_loop) {
        const double seconds = std::chrono::duration<double>(Clock::now() - loop_start).count();
        std::fprintf(stderr, "[naf-window] cpu_loop_seconds=%.9f\n", seconds);
    }

    cleanup_prog();
    plan.export_from(st.slot(ExecState<Traits>::RX), req.ring_mod, req.out_rx);
    plan.export_from(st.slot(ExecState<Traits>::RY), req.ring_mod, req.out_ry);
    plan.export_from(st.slot(ExecState<Traits>::RZ), req.ring_mod, req.out_rz);
    metrics.max_roundoff = extract_roundoff_error<Traits>(st.max_roundoff, Traits::zero());
    metrics.ffts = ffts;
    return BatchStatus::Ok;
}

template <class Traits>
BatchStatus edwards_stage1_impl(const EdwardsBatchRequest& req, EdwardsBatchMetrics& metrics) {
    if (!req.plan) return BatchStatus::InvalidArgument;
    if (req.plan->shape.odd_m == 1) return edwards_stage1_odd<Traits, 1>(req, metrics);
    if (req.plan->shape.odd_m == 3) return edwards_stage1_odd<Traits, 3>(req, metrics);
    return BatchStatus::InvalidArgument;
}

} // namespace ecm_cpu::ibdwt::detail
