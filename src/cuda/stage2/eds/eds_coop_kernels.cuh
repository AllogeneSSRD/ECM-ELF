#pragma once

#include "eds_types.h"
#include "../device/point_coop_field.cuh"

namespace ecm_cuda_eds {

namespace coop {

__device__ __forceinline__ uint64_t ed_ix(const EdsOpd& o, uint64_t c, uint64_t i) {
    if (o.lc != 0) i = (i % o.lc) * o.ch + (i / o.lc);
    if (o.rl != 0) i = o.rl - 1 - i;
    return c * o.sc + i * o.se;
}

template <class Env>
__device__ __forceinline__ void ld(typename Env::cgbn_t& r, const unsigned long long* buf,
                                   uint64_t idx, int nw) {
    stage2_coop_load<Env>(r, buf + idx * static_cast<uint64_t>(nw), nw);
}

template <class Env>
__device__ __forceinline__ void st(unsigned long long* buf, const typename Env::cgbn_t& a,
                                   uint64_t idx, int nw) {
    stage2_coop_store<Env>(buf + idx * static_cast<uint64_t>(nw), a, nw);
}

template <class Env>
__device__ __forceinline__ void neg(const Stage2PaddedCoopField<Env>& f,
                                    typename Env::cgbn_t& r, const typename Env::cgbn_t& a) {
    if (cgbn_compare_ui32(f.e, a, 0) == 0) {
        cgbn_set_ui32(f.e, r, 0);
    } else {
        cgbn_sub(f.e, r, f.n, a);
    }
}

template <class Env>
__device__ __forceinline__ void muls(const Stage2PaddedCoopField<Env>& f,
                                     typename Env::cgbn_t& r, const typename Env::cgbn_t& a,
                                     uint32_t k) {
    typename Env::cgbn_t t;
    cgbn_set(f.e, t, a);
    const int top = 31 - __clz(k);
    for (int b = top - 1; b >= 0; --b) {
        f.add(t, t, t);
        if ((k >> b) & 1u) f.add(t, t, a);
    }
    cgbn_set(f.e, r, t);
}

template <class Env>
__device__ __noinline__ void sqr(const Stage2PaddedCoopField<Env>& f,
                                 typename Env::cgbn_t& r, const typename Env::cgbn_t& a) {
    const Stage2CoopField<Env> full{f.e, f.n, f.np0, f.mersenne_bits};
    if (f.mersenne_bits) {
        typename Env::cgbn_wide_t product;
        cgbn_sqr_wide(f.e, product, a);
        full.reduce_mersenne(r, product, f.radix_bits);
        return;
    }
    const int delta = Env::BITS - f.radix_bits;
    if (!delta) {
        full.square(r, a);
        return;
    }
    typename Env::cgbn_wide_t t;
    cgbn_sqr_wide(f.e, t, a);
    typename Env::cgbn_t high, v;
    cgbn_shift_right(f.e, v, t._low, Env::BITS - delta);
    cgbn_shift_left(f.e, high, t._high, delta);
    cgbn_bitwise_ior(f.e, t._high, high, v);
    cgbn_shift_left(f.e, t._low, t._low, delta);
    cgbn_mont_reduce_wide(f.e, r, t, f.n, f.np0);
    full.canonical(r);
}

template <int WORDS, int TPI>
__global__ void eds_coop_setup_kernel(EdsModulusDev m, uint64_t curves, unsigned long long* cv) {
    const uint64_t ci =
        (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / TPI;
    if (ci >= curves) return;
    using Ctx = cgbn_context_t<TPI>;
    using Env = cgbn_env_t<Ctx, 64 * WORDS>;
    using Bn = typename Env::cgbn_t;
    Ctx ctx(cgbn_no_checks);
    Env e(ctx);
    Bn bn;
    stage2_coop_load<Env>(bn, m.mod, m.nw);
    const Stage2PaddedCoopField<Env> f{e, bn, static_cast<uint32_t>(m.ninv), m.mersenne_bits, 64 * m.nw};

    const uint64_t o = ci * EC_COUNT;
    Bn x, y, a, b, x2, x3, x4, x6, t, u, p2, p3;
    ld<Env>(x, cv, o + EC_X, m.nw);
    ld<Env>(y, cv, o + EC_Y, m.nw);
    ld<Env>(a, cv, o + EC_A, m.nw);

    sqr<Env>(f, x2, x);
    f.mul(x3, x2, x);
    sqr<Env>(f, x4, x2);
    sqr<Env>(f, x6, x3);

    // b = y^2 - x^3 - a*x
    sqr<Env>(f, b, y);
    f.sub(b, b, x3);
    f.mul(t, a, x);
    f.sub(b, b, t);

    // psi_2 = 2y
    f.add(p2, y, y);

    // psi_3 = 3x^4 + 6ax^2 + 12bx - a^2
    muls<Env>(f, p3, x4, 3);
    f.mul(t, a, x2);
    muls<Env>(f, t, t, 6);
    f.add(p3, p3, t);
    f.mul(t, b, x);
    muls<Env>(f, t, t, 12);
    f.add(p3, p3, t);
    sqr<Env>(f, t, a);
    f.sub(p3, p3, t);

    // psi_4 = 4y (x^6 + 5ax^4 + 20bx^3 - 5a^2x^2 - 4abx - 8b^2 - a^3)
    cgbn_set(e, u, x6);
    f.mul(t, a, x4);
    muls<Env>(f, t, t, 5);
    f.add(u, u, t);
    f.mul(t, b, x3);
    muls<Env>(f, t, t, 20);
    f.add(u, u, t);
    sqr<Env>(f, t, a);
    f.mul(t, t, x2);
    muls<Env>(f, t, t, 5);
    f.sub(u, u, t);
    f.mul(t, a, b);
    f.mul(t, t, x);
    muls<Env>(f, t, t, 4);
    f.sub(u, u, t);
    sqr<Env>(f, t, b);
    muls<Env>(f, t, t, 8);
    f.sub(u, u, t);
    sqr<Env>(f, t, a);
    f.mul(t, t, a);
    f.sub(u, u, t);
    f.mul(u, u, y);
    muls<Env>(f, u, u, 4);

    st<Env>(cv, b, o + EC_B, m.nw);
    st<Env>(cv, p2, o + EC_P2, m.nw);
    st<Env>(cv, p3, o + EC_P3, m.nw);
    st<Env>(cv, u, o + EC_P4, m.nw);

    // psi_5 = psi_4 * psi_2^3 - psi_3^3
    sqr<Env>(f, t, p2);
    f.mul(t, t, p2);
    f.mul(t, t, u);
    sqr<Env>(f, x2, p3);
    f.mul(x2, x2, p3);
    f.sub(t, t, x2);
    st<Env>(cv, t, o + EC_P5, m.nw);
}

template <class Env>
__device__ __noinline__ void eds_coop_psi_step(const Stage2PaddedCoopField<Env>& f,
                                               typename Env::cgbn_t (&blk)[8],
                                               typename Env::cgbn_t (&nb)[8],
                                               const typename Env::cgbn_t& ip2, int bit) {
    using Bn = typename Env::cgbn_t;
    Bn sq[6], pr[6], t0, t1;
    for (int j = 0; j < 6; ++j) {
        sqr<Env>(f, sq[j], blk[j + 1]);
        f.mul(pr[j], blk[j], blk[j + 2]);
    }
    for (int j = 0; j < 8; ++j) {
        const int t = bit - 3 + j;
        const int i = (t - (t & 1)) / 2 + 3;
        const int k = i - 2 + (t & 1);
        f.mul(t0, pr[i], sq[k]);
        f.mul(t1, pr[k], sq[i]);
        f.sub(nb[j], t0, t1);
        if ((t & 1) == 0) f.mul(nb[j], nb[j], ip2);
    }
}

template <int WORDS, int TPI>
__global__ void eds_coop_psi_kernel(EdsModulusDev m, uint64_t curves, uint64_t nk,
                                    const int64_t* __restrict__ ks,
                                    const unsigned long long* __restrict__ cv, EdsOpd out) {
    const uint64_t idx =
        (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / TPI;
    if (idx >= curves * nk) return;
    using Ctx = cgbn_context_t<TPI>;
    using Env = cgbn_env_t<Ctx, 64 * WORDS>;
    using Bn = typename Env::cgbn_t;
    Ctx ctx(cgbn_no_checks);
    Env e(ctx);
    Bn bn;
    stage2_coop_load<Env>(bn, m.mod, m.nw);
    const Stage2PaddedCoopField<Env> f{e, bn, static_cast<uint32_t>(m.ninv), m.mersenne_bits, 64 * m.nw};

    const uint64_t j = idx / curves;
    const uint64_t ci = idx % curves;
    const uint64_t o = ci * EC_COUNT;
    const int64_t k = ks[j];
    Bn r;

    if (k == 0) {
        cgbn_set_ui32(e, r, 0);
    } else {
        const bool is_neg = k < 0;
        const uint64_t un = is_neg ? static_cast<uint64_t>(-k) : static_cast<uint64_t>(k);
        if (un == 1) {
            ld<Env>(r, m.one, 0, m.nw);
        } else if (un == 2) {
            ld<Env>(r, cv, o + EC_P2, m.nw);
        } else if (un == 3) {
            ld<Env>(r, cv, o + EC_P3, m.nw);
        } else if (un == 4) {
            ld<Env>(r, cv, o + EC_P4, m.nw);
        } else if (un == 5) {
            ld<Env>(r, cv, o + EC_P5, m.nw);
        } else {
            Bn blk[8], nb[8], ip2;
            ld<Env>(ip2, cv, o + EC_IP2, m.nw);
            ld<Env>(blk[3], m.one, 0, m.nw);
            ld<Env>(blk[4], cv, o + EC_P2, m.nw);
            ld<Env>(blk[5], cv, o + EC_P3, m.nw);
            ld<Env>(blk[6], cv, o + EC_P4, m.nw);
            ld<Env>(blk[7], cv, o + EC_P5, m.nw);
            cgbn_set_ui32(e, blk[2], 0);
            neg<Env>(f, blk[1], blk[3]);
            neg<Env>(f, blk[0], blk[4]);

            const int top = 63 - __clzll(un);
            for (int b = top - 1; b >= 0; --b) {
                const int bit = static_cast<int>((un >> b) & 1ull);
                eds_coop_psi_step<Env>(f, blk, nb, ip2, bit);
                for (int u = 0; u < 8; ++u) cgbn_set(e, blk[u], nb[u]);
            }
            cgbn_set(e, r, blk[3]);
        }
        if (is_neg) neg<Env>(f, r, r);
    }
    st<Env>(out.p, r, ed_ix(out, ci, j), m.nw);
}

template <int WORDS, int TPI>
__global__ void eds_coop_rec_kernel(EdsModulusDev m, uint64_t curves, uint64_t ch, uint64_t lc,
                                    uint64_t total_len,
                                    const unsigned long long* __restrict__ d_A,
                                    const unsigned long long* __restrict__ d_B,
                                    const unsigned long long* __restrict__ d_st, uint64_t st_sc,
                                    unsigned long long* __restrict__ d_num,
                                    unsigned long long* __restrict__ d_den,
                                    unsigned long long* __restrict__ d_q_out) {
    const uint64_t inst =
        (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / TPI;
    if (inst >= curves * ch) return;
    using Ctx = cgbn_context_t<TPI>;
    using Env = cgbn_env_t<Ctx, 64 * WORDS>;
    using Bn = typename Env::cgbn_t;
    Ctx ctx(cgbn_no_checks);
    Env e(ctx);
    Bn bn, one;
    stage2_coop_load<Env>(bn, m.mod, m.nw);
    stage2_coop_load<Env>(one, m.one, m.nw);
    const Stage2PaddedCoopField<Env> f{e, bn, static_cast<uint32_t>(m.ninv), m.mersenne_bits, 64 * m.nw};

    const uint64_t ci = inst / ch;
    const uint64_t h = inst % ch;
    const uint64_t lo = h * lc;
    const uint64_t lenc = (lo < total_len) ? ((total_len - lo < lc) ? (total_len - lo) : lc) : 0;
    const uint64_t base_out = ci * (ch * lc) + h;

    Bn x0, x1, x2, x3;
    const uint64_t init_terms = (lenc < 4) ? lenc : 4;
    if (init_terms > 0) {
        ld<Env>(x0, d_st, ci * st_sc + h * 4 + 0, m.nw);
        st<Env>(d_num, x0, base_out + 0 * ch, m.nw);
        st<Env>(d_den, one, base_out + 0 * ch, m.nw);
        if (d_q_out != nullptr) st<Env>(d_q_out, x0, base_out + 0 * ch, m.nw);
    }
    if (init_terms > 1) {
        ld<Env>(x1, d_st, ci * st_sc + h * 4 + 1, m.nw);
        st<Env>(d_num, x1, base_out + 1 * ch, m.nw);
        st<Env>(d_den, one, base_out + 1 * ch, m.nw);
        if (d_q_out != nullptr) st<Env>(d_q_out, x1, base_out + 1 * ch, m.nw);
    }
    if (init_terms > 2) {
        ld<Env>(x2, d_st, ci * st_sc + h * 4 + 2, m.nw);
        st<Env>(d_num, x2, base_out + 2 * ch, m.nw);
        st<Env>(d_den, one, base_out + 2 * ch, m.nw);
        if (d_q_out != nullptr) st<Env>(d_q_out, x2, base_out + 2 * ch, m.nw);
    }
    if (init_terms > 3) {
        ld<Env>(x3, d_st, ci * st_sc + h * 4 + 3, m.nw);
        st<Env>(d_num, x3, base_out + 3 * ch, m.nw);
        st<Env>(d_den, one, base_out + 3 * ch, m.nw);
        if (d_q_out != nullptr) st<Env>(d_q_out, x3, base_out + 3 * ch, m.nw);
    }
    for (uint64_t i = init_terms; i < (lc < 4 ? lc : 4); ++i) {
        st<Env>(d_num, one, base_out + i * ch, m.nw);
        st<Env>(d_den, one, base_out + i * ch, m.nw);
        if (d_q_out != nullptr) st<Env>(d_q_out, one, base_out + i * ch, m.nw);
    }
    if (lenc <= 4) {
        for (uint64_t i = 4; i < lc; ++i) {
            st<Env>(d_num, one, base_out + i * ch, m.nw);
            st<Env>(d_den, one, base_out + i * ch, m.nw);
            if (d_q_out != nullptr) st<Env>(d_q_out, one, base_out + i * ch, m.nw);
        }
        return;
    }

    Bn A, B, q, t0, t1, u;
    ld<Env>(A, d_A, ci, m.nw);
    ld<Env>(B, d_B, ci, m.nw);

    for (uint64_t i = 4; i < lc; ++i) {
        if (i < lenc) {
            f.mul(t0, x3, x1);
            sqr<Env>(f, t1, x2);
            f.mul(u, t0, A);
            f.mul(t1, t1, B);
            f.sub(u, u, t1);
            if (i == 4) {
                cgbn_set(e, q, x0);
            } else {
                f.mul(q, q, x0);
            }
            st<Env>(d_num, u, base_out + i * ch, m.nw);
            st<Env>(d_den, q, base_out + i * ch, m.nw);
            if (d_q_out != nullptr) {
                f.mul(t0, u, q);
                st<Env>(d_q_out, t0, base_out + i * ch, m.nw);
            }
            if (i + 1 < lenc) {
                f.mul(x1, x1, x0);
                f.mul(x2, x2, x0);
                f.mul(x3, x3, x0);
                cgbn_set(e, x0, x1);
                cgbn_set(e, x1, x2);
                cgbn_set(e, x2, x3);
                cgbn_set(e, x3, u);
            }
        } else {
            st<Env>(d_num, one, base_out + i * ch, m.nw);
            st<Env>(d_den, one, base_out + i * ch, m.nw);
            if (d_q_out != nullptr) st<Env>(d_q_out, one, base_out + i * ch, m.nw);
        }
    }
}

template <int WORDS, int TPI>
__global__ void eds_coop_vop_kernel(EdsModulusDev m, int mode, uint64_t curves, uint64_t len,
                                    EdsOpd r, EdsOpd a, EdsOpd b, int alt) {
    const uint64_t t =
        (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / TPI;
    if (t >= curves * len) return;
    using Ctx = cgbn_context_t<TPI>;
    using Env = cgbn_env_t<Ctx, 64 * WORDS>;
    using Bn = typename Env::cgbn_t;
    Ctx ctx(cgbn_no_checks);
    Env e(ctx);
    Bn bn, x, y;
    stage2_coop_load<Env>(bn, m.mod, m.nw);
    const Stage2PaddedCoopField<Env> f{e, bn, static_cast<uint32_t>(m.ninv), m.mersenne_bits, 64 * m.nw};

    const uint64_t ci = t / len;
    const uint64_t i = t % len;
    if (mode == VO_SET1) {
        ld<Env>(x, m.one, 0, m.nw);
    } else {
        ld<Env>(x, a.p, ed_ix(a, ci, i), m.nw);
    }
    if (mode == VO_MUL) {
        ld<Env>(y, b.p, ed_ix(b, ci, i), m.nw);
        f.mul(x, x, y);
    } else if (mode == VO_ADD) {
        ld<Env>(y, b.p, ed_ix(b, ci, i), m.nw);
        f.add(x, x, y);
    } else if (mode == VO_SQR) {
        sqr<Env>(f, x, x);
    } else if (mode == VO_NEG) {
        neg<Env>(f, x, x);
    }
    if (alt != 0 && static_cast<int>(i & 1u) == (alt == 1 ? 1 : 0)) {
        neg<Env>(f, x, x);
    }
    st<Env>(r.p, x, ed_ix(r, ci, i), m.nw);
}

template <int WORDS, int TPI>
__global__ void eds_coop_inv_split_kernel(EdsModulusDev m, uint64_t curves, uint64_t len,
                                          EdsOpd out, EdsOpd inv, EdsOpd num, EdsOpd den,
                                          EdsOpd q_inv) {
    const uint64_t t =
        (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / TPI;
    if (t >= curves * len) return;
    using Ctx = cgbn_context_t<TPI>;
    using Env = cgbn_env_t<Ctx, 64 * WORDS>;
    using Bn = typename Env::cgbn_t;
    Ctx ctx(cgbn_no_checks);
    Env e(ctx);
    Bn bn, n_v, d_v, qi, tmp;
    stage2_coop_load<Env>(bn, m.mod, m.nw);
    const Stage2PaddedCoopField<Env> f{e, bn, static_cast<uint32_t>(m.ninv), m.mersenne_bits, 64 * m.nw};

    const uint64_t ci = t / len;
    const uint64_t i = t % len;
    ld<Env>(n_v, num.p, ed_ix(num, ci, i), m.nw);
    ld<Env>(d_v, den.p, ed_ix(den, ci, i), m.nw);
    ld<Env>(qi, q_inv.p, ed_ix(q_inv, ci, i), m.nw);
    if (out.p != nullptr) {
        f.mul(tmp, n_v, qi);
        f.mul(tmp, tmp, n_v);
        st<Env>(out.p, tmp, ed_ix(out, ci, i), m.nw);
    }
    if (inv.p != nullptr) {
        f.mul(tmp, d_v, qi);
        f.mul(tmp, tmp, d_v);
        st<Env>(inv.p, tmp, ed_ix(inv, ci, i), m.nw);
    }
}

template <int WORDS, int TPI>
__global__ void eds_coop_tree_kernel(EdsModulusDev m, int mode, uint64_t count,
                                     const unsigned long long* __restrict__ a, uint64_t na,
                                     unsigned long long* __restrict__ b,
                                     unsigned long long* __restrict__ out) {
    const uint64_t i =
        (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / TPI;
    if (i >= count) return;
    using Ctx = cgbn_context_t<TPI>;
    using Env = cgbn_env_t<Ctx, 64 * WORDS>;
    using Bn = typename Env::cgbn_t;
    Ctx ctx(cgbn_no_checks);
    Env e(ctx);
    Bn bn, x, y;
    stage2_coop_load<Env>(bn, m.mod, m.nw);
    const Stage2PaddedCoopField<Env> f{e, bn, static_cast<uint32_t>(m.ninv), m.mersenne_bits, 64 * m.nw};

    if (mode == TR_UP) {
        ld<Env>(x, a, 2 * i, m.nw);
        if (2 * i + 1 < na) {
            ld<Env>(y, a, 2 * i + 1, m.nw);
            f.mul(x, x, y);
        }
        st<Env>(out, x, i, m.nw);
    } else {
        Bn p;
        ld<Env>(p, a, i, m.nw);
        ld<Env>(x, b, 2 * i, m.nw);
        if (2 * i + 1 < na) {
            ld<Env>(y, b, 2 * i + 1, m.nw);
            f.mul(y, p, y);
            f.mul(x, p, x);
            st<Env>(b, y, 2 * i, m.nw);
            st<Env>(b, x, 2 * i + 1, m.nw);
        } else {
            st<Env>(b, p, 2 * i, m.nw);
        }
    }
}

template <int WORDS, int TPI>
__global__ void eds_coop_scan_kernel(EdsModulusDev m, int mode, uint64_t curves,
                                     uint64_t ch, uint64_t lch, uint64_t len,
                                     EdsOpd v, unsigned long long* __restrict__ tot) {
    const uint64_t ii =
        (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / TPI;
    const uint64_t cnt = (mode == 0) ? (curves * ch) : (curves * len);
    if (ii >= cnt) return;
    using Ctx = cgbn_context_t<TPI>;
    using Env = cgbn_env_t<Ctx, 64 * WORDS>;
    using Bn = typename Env::cgbn_t;
    Ctx ctx(cgbn_no_checks);
    Env e(ctx);
    Bn bn, acc, x;
    stage2_coop_load<Env>(bn, m.mod, m.nw);
    const Stage2PaddedCoopField<Env> f{e, bn, static_cast<uint32_t>(m.ninv), m.mersenne_bits, 64 * m.nw};

    if (mode == 0) {
        const uint64_t ci = ii / ch;
        const uint64_t h = ii % ch;
        const uint64_t lo = h * lch;
        if (lo < len) {
            ld<Env>(acc, v.p, ed_ix(v, ci, lo), m.nw);
            for (uint64_t k = 1; k < lch && lo + k < len; ++k) {
                ld<Env>(x, v.p, ed_ix(v, ci, lo + k), m.nw);
                f.mul(acc, acc, x);
                st<Env>(v.p, acc, ed_ix(v, ci, lo + k), m.nw);
            }
        } else {
            ld<Env>(acc, m.one, 0, m.nw);
        }
        st<Env>(tot, acc, ii, m.nw);
    } else {
        const uint64_t ci = ii / len;
        const uint64_t i = ii % len;
        const uint64_t h = i / lch;
        if (h == 0) return;
        ld<Env>(x, v.p, ed_ix(v, ci, i), m.nw);
        ld<Env>(acc, tot, ci * ch + h - 1, m.nw);
        f.mul(x, x, acc);
        st<Env>(v.p, x, ed_ix(v, ci, i), m.nw);
    }
}

template <int WORDS, int TPI>
__global__ void eds_coop_schoolbook_mp_kernel(EdsModulusDev m, uint64_t curves,
                                              const unsigned long long* __restrict__ d_u,
                                              uint64_t u_sc, uint64_t n1,
                                              const unsigned long long* __restrict__ d_ker,
                                              uint64_t ker_sc,
                                              unsigned long long* __restrict__ d_out,
                                              uint64_t out_sc, uint64_t M) {
    const uint64_t idx =
        (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / TPI;
    if (idx >= curves * M) return;
    using Ctx = cgbn_context_t<TPI>;
    using Env = cgbn_env_t<Ctx, 64 * WORDS>;
    using Bn = typename Env::cgbn_t;
    Ctx ctx(cgbn_no_checks);
    Env e(ctx);
    Bn bn, acc, u_v, k_v, prod;
    stage2_coop_load<Env>(bn, m.mod, m.nw);
    const Stage2PaddedCoopField<Env> f{e, bn, static_cast<uint32_t>(m.ninv), m.mersenne_bits, 64 * m.nw};

    const uint64_t ci = idx / M;
    const uint64_t i = idx % M;
    cgbn_set_ui32(e, acc, 0);
    for (uint64_t k = 0; k < n1; ++k) {
        ld<Env>(u_v, d_u, ci * u_sc + k, m.nw);
        ld<Env>(k_v, d_ker, ci * ker_sc + i + n1 - 1 - k, m.nw);
        f.mul(prod, u_v, k_v);
        f.add(acc, acc, prod);
    }
    st<Env>(d_out, acc, ci * out_sc + i, m.nw);
}

template <int WORDS, int TPI>
__global__ void eds_coop_seg_inv_up_kernel(EdsModulusDev m, uint64_t count, uint64_t seg,
                                           const unsigned long long* __restrict__ d_vals,
                                           unsigned long long* __restrict__ d_pre,
                                           unsigned long long* __restrict__ d_seg_prod) {
    const uint64_t s =
        (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / TPI;
    const uint64_t lo = s * seg;
    if (lo >= count) return;
    const uint64_t hi = (lo + seg < count) ? (lo + seg) : count;

    using Ctx = cgbn_context_t<TPI>;
    using Env = cgbn_env_t<Ctx, 64 * WORDS>;
    using Bn = typename Env::cgbn_t;
    Ctx ctx(cgbn_no_checks);
    Env e(ctx);
    Bn bn, acc, v;
    stage2_coop_load<Env>(bn, m.mod, m.nw);
    const Stage2PaddedCoopField<Env> f{e, bn, static_cast<uint32_t>(m.ninv), m.mersenne_bits, 64 * m.nw};

    ld<Env>(acc, d_vals, lo, m.nw);
    st<Env>(d_pre, acc, lo, m.nw);
    for (uint64_t i = lo + 1; i < hi; ++i) {
        ld<Env>(v, d_vals, i, m.nw);
        f.mul(acc, acc, v);
        st<Env>(d_pre, acc, i, m.nw);
    }
    st<Env>(d_seg_prod, acc, s, m.nw);
}

template <int WORDS, int TPI>
__global__ void eds_coop_seg_inv_down_kernel(EdsModulusDev m, uint64_t count, uint64_t seg,
                                             unsigned long long* __restrict__ d_vals,
                                             const unsigned long long* __restrict__ d_pre,
                                             const unsigned long long* __restrict__ d_seg_inv) {
    const uint64_t s =
        (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / TPI;
    const uint64_t lo = s * seg;
    if (lo >= count) return;
    const uint64_t hi = (lo + seg < count) ? (lo + seg) : count;

    using Ctx = cgbn_context_t<TPI>;
    using Env = cgbn_env_t<Ctx, 64 * WORDS>;
    using Bn = typename Env::cgbn_t;
    Ctx ctx(cgbn_no_checks);
    Env e(ctx);
    Bn bn, cur_inv, v, pre_v, out_inv;
    stage2_coop_load<Env>(bn, m.mod, m.nw);
    const Stage2PaddedCoopField<Env> f{e, bn, static_cast<uint32_t>(m.ninv), m.mersenne_bits, 64 * m.nw};

    ld<Env>(cur_inv, d_seg_inv, s, m.nw);
    for (uint64_t i = hi - 1; i > lo; --i) {
        ld<Env>(v, d_vals, i, m.nw);
        ld<Env>(pre_v, d_pre, i - 1, m.nw);
        f.mul(out_inv, cur_inv, pre_v);
        st<Env>(d_vals, out_inv, i, m.nw);
        f.mul(cur_inv, cur_inv, v);
    }
    st<Env>(d_vals, cur_inv, lo, m.nw);
}

}  // namespace coop
}  // namespace ecm_cuda_eds
