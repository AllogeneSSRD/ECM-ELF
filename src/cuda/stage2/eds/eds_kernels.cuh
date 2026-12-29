#pragma once

#include "eds_types.h"
#include "../device/point_linear.cuh"

namespace ecm_cuda_eds {

__device__ __forceinline__ uint64_t ed_ix(const EdsOpd& o, uint64_t c, uint64_t i) {
    if (o.lc != 0) i = (i % o.lc) * o.ch + (i / o.lc);
    if (o.rl != 0) i = o.rl - 1 - i;
    return c * o.sc + i * o.se;
}

__device__ __forceinline__ void eds_mac(unsigned long long x, unsigned long long y,
                                        unsigned long long z, unsigned long long c,
                                        unsigned long long& lo, unsigned long long& hi) {
    const unsigned long long p0 = x * y;
    const unsigned long long p1 = __umul64hi(x, y);
    unsigned long long s = p0 + z;
    unsigned long long k = (s < p0) ? 1ull : 0ull;
    s += c;
    k += (s < c) ? 1ull : 0ull;
    lo = s;
    hi = p1 + k;
}

template <int NW>
__device__ __noinline__ void eds_mersenne_mont_reduce(unsigned long long* r,
                                                      const unsigned long long* t,
                                                      const unsigned long long* n,
                                                      int nw, int bits) {
    unsigned long long out[NW];
    const int word = bits / 64;
    const int shift = bits % 64;
    unsigned long long carry = 0;
    for (int i = 0; i < nw; ++i) {
        const unsigned long long low = (i == nw - 1 && shift) ? (t[i] & n[i]) : t[i];
        const unsigned long long high =
            shift ? ((t[i + word] >> shift) | (t[i + word + 1] << (64 - shift))) : t[i + word];
        const unsigned long long sum = low + high;
        const unsigned long long c1 = (sum < low) ? 1ull : 0ull;
        out[i] = sum + carry;
        carry = c1 + ((out[i] < carry) ? 1ull : 0ull);
    }
    if (carry || s2g_ge_n(out, n, nw)) s2g_sub_n(out, n, nw);
    const int d = (64 * nw - bits) % bits;
    if (!d) {
        for (int i = 0; i < nw; ++i) r[i] = out[i];
        return;
    }
    const int offset = bits - d;
    const int ow = offset / 64;
    const int os = offset % 64;
    const unsigned long long tail = out[0] & ((1ull << d) - 1ull);
    for (int i = 0; i < nw; ++i) {
        unsigned long long v = (i == nw - 1) ? (out[i] >> d) : ((out[i] >> d) | (out[i + 1] << (64 - d)));
        if (i == ow) v |= tail << os;
        if (os && i == ow + 1) v |= tail >> (64 - os);
        r[i] = v;
    }
}

template <int NW>
__device__ __noinline__ void eds_mont_reduce(unsigned long long* r, unsigned long long* t,
                                             const EdsModulusDev& m) {
    const int nw = m.nw;
    if (m.mersenne_bits > 0) {
        eds_mersenne_mont_reduce<NW>(r, t, m.mod, nw, m.mersenne_bits);
        return;
    }
    unsigned long long out[NW];
    for (int i = 0; i < nw; ++i) {
        const unsigned long long q = t[i] * m.ninv;
        unsigned long long c = 0;
        for (int j = 0; j < nw; ++j) {
            unsigned long long lo, hi;
            eds_mac(q, m.mod[j], t[i + j], c, lo, hi);
            t[i + j] = lo;
            c = hi;
        }
        int k = i + nw;
        while (c != 0) {
            const unsigned long long s = t[k] + c;
            c = (s < c) ? 1ull : 0ull;
            t[k] = s;
            ++k;
        }
    }
    for (int i = 0; i < nw; ++i) out[i] = t[nw + i];
    if (t[2 * nw] != 0 || s2g_ge_n(out, m.mod, nw)) s2g_sub_n(out, m.mod, nw);
    for (int i = 0; i < nw; ++i) r[i] = out[i];
}

template <int NW>
__device__ __noinline__ void eds_mul(unsigned long long* r, const unsigned long long* a,
                                     const unsigned long long* b, const EdsModulusDev& m) {
    const int nw = m.nw;
    unsigned long long t[2 * NW + 2];
    for (int i = 0; i < 2 * nw + 2; ++i) t[i] = 0;
    for (int i = 0; i < nw; ++i) {
        unsigned long long c = 0;
        const unsigned long long bi = b[i];
        for (int j = 0; j < nw; ++j) {
            unsigned long long lo, hi;
            eds_mac(a[j], bi, t[i + j], c, lo, hi);
            t[i + j] = lo;
            c = hi;
        }
        t[i + nw] = c;
    }
    eds_mont_reduce<NW>(r, t, m);
}

template <int NW>
__device__ __noinline__ void eds_sqr(unsigned long long* r, const unsigned long long* a,
                                     const EdsModulusDev& m) {
    const int nw = m.nw;
    unsigned long long t[2 * NW + 2];
    for (int i = 0; i < 2 * nw + 2; ++i) t[i] = 0;
    for (int i = 0; i < nw; ++i) {
        unsigned long long carry = 0;
        const unsigned long long ai = a[i];
        for (int j = i + 1; j < nw; ++j) {
            unsigned long long lo, hi;
            eds_mac(ai, a[j], t[i + j], carry, lo, hi);
            t[i + j] = lo;
            carry = hi;
        }
        t[i + nw] = carry;
    }
    unsigned long long carry = 0;
    for (int i = 0; i < 2 * nw; ++i) {
        const unsigned long long v = t[i];
        t[i] = (v << 1) | carry;
        carry = v >> 63;
    }
    t[2 * nw] = carry;
    carry = 0;
    for (int i = 0; i < nw; ++i) {
        const unsigned long long ai = a[i];
        const unsigned long long lo = ai * ai;
        const unsigned long long hi = __umul64hi(ai, ai);
        const unsigned long long x = t[2 * i] + lo;
        unsigned long long next = (x < t[2 * i]) ? 1ull : 0ull;
        const unsigned long long y = x + carry;
        next += (y < x) ? 1ull : 0ull;
        const unsigned long long z = t[2 * i + 1] + hi;
        carry = (z < t[2 * i + 1]) ? 1ull : 0ull;
        const unsigned long long v = z + next;
        carry += (v < z) ? 1ull : 0ull;
        t[2 * i] = y;
        t[2 * i + 1] = v;
    }
    t[2 * nw] += carry;
    eds_mont_reduce<NW>(r, t, m);
}

template <int NW>
__device__ __forceinline__ void eds_ld(unsigned long long* x, const unsigned long long* buf,
                                       uint64_t idx, int nw) {
    const unsigned long long* p = buf + idx * static_cast<uint64_t>(nw);
    for (int i = 0; i < nw; ++i) x[i] = p[i];
}

template <int NW>
__device__ __forceinline__ void eds_st(unsigned long long* buf, const unsigned long long* x,
                                       uint64_t idx, int nw) {
    unsigned long long* p = buf + idx * static_cast<uint64_t>(nw);
    for (int i = 0; i < nw; ++i) p[i] = x[i];
}

template <int NW>
__device__ __forceinline__ void eds_cp(unsigned long long* r, const unsigned long long* a, int nw) {
    for (int i = 0; i < nw; ++i) r[i] = a[i];
}

template <int NW>
__device__ __forceinline__ void eds_zero(unsigned long long* r, int nw) {
    for (int i = 0; i < nw; ++i) r[i] = 0;
}

template <int NW>
__device__ __forceinline__ void eds_neg(unsigned long long* r, const unsigned long long* a,
                                        const unsigned long long* n, int nw) {
    unsigned long long nz = 0;
    for (int i = 0; i < nw; ++i) nz |= a[i];
    if (nz == 0) {
        eds_zero<NW>(r, nw);
        return;
    }
    s2g_submod<NW>(r, n, a, n, nw);
}

template <int NW>
__device__ __forceinline__ void eds_muls(unsigned long long* r, const unsigned long long* a,
                                         uint32_t k, const unsigned long long* n, int nw) {
    unsigned long long t[NW];
    eds_cp<NW>(t, a, nw);
    const int top = 31 - __clz(k);
    for (int b = top - 1; b >= 0; --b) {
        s2g_addmod<NW>(t, t, t, n, nw);
        if ((k >> b) & 1u) s2g_addmod<NW>(t, t, a, n, nw);
    }
    eds_cp<NW>(r, t, nw);
}

// Compute b, psi_2..psi_5 for each curve from Weierstrass (x, y, a).
template <int NW>
__global__ void eds_setup_kernel(EdsModulusDev m, uint64_t curves, unsigned long long* cv) {
    const uint64_t ci = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ci >= curves) return;
    const int nw = m.nw;
    const uint64_t o = ci * EC_COUNT;
    unsigned long long x[NW], y[NW], a[NW], b[NW], x2[NW], x3[NW], x4[NW], x6[NW];
    unsigned long long t[NW], u[NW], p2[NW], p3[NW];
    eds_ld<NW>(x, cv, o + EC_X, nw);
    eds_ld<NW>(y, cv, o + EC_Y, nw);
    eds_ld<NW>(a, cv, o + EC_A, nw);

    eds_sqr<NW>(x2, x, m);
    eds_mul<NW>(x3, x2, x, m);
    eds_sqr<NW>(x4, x2, m);
    eds_sqr<NW>(x6, x3, m);

    // b = y^2 - x^3 - a*x
    eds_sqr<NW>(b, y, m);
    s2g_submod<NW>(b, b, x3, m.mod, nw);
    eds_mul<NW>(t, a, x, m);
    s2g_submod<NW>(b, b, t, m.mod, nw);

    // psi_2 = 2y
    s2g_addmod<NW>(p2, y, y, m.mod, nw);

    // psi_3 = 3x^4 + 6ax^2 + 12bx - a^2
    eds_muls<NW>(p3, x4, 3, m.mod, nw);
    eds_mul<NW>(t, a, x2, m);
    eds_muls<NW>(t, t, 6, m.mod, nw);
    s2g_addmod<NW>(p3, p3, t, m.mod, nw);
    eds_mul<NW>(t, b, x, m);
    eds_muls<NW>(t, t, 12, m.mod, nw);
    s2g_addmod<NW>(p3, p3, t, m.mod, nw);
    eds_sqr<NW>(t, a, m);
    s2g_submod<NW>(p3, p3, t, m.mod, nw);

    // psi_4 = 4y (x^6 + 5ax^4 + 20bx^3 - 5a^2x^2 - 4abx - 8b^2 - a^3)
    eds_cp<NW>(u, x6, nw);
    eds_mul<NW>(t, a, x4, m);
    eds_muls<NW>(t, t, 5, m.mod, nw);
    s2g_addmod<NW>(u, u, t, m.mod, nw);
    eds_mul<NW>(t, b, x3, m);
    eds_muls<NW>(t, t, 20, m.mod, nw);
    s2g_addmod<NW>(u, u, t, m.mod, nw);
    eds_sqr<NW>(t, a, m);
    eds_mul<NW>(t, t, x2, m);
    eds_muls<NW>(t, t, 5, m.mod, nw);
    s2g_submod<NW>(u, u, t, m.mod, nw);
    eds_mul<NW>(t, a, b, m);
    eds_mul<NW>(t, t, x, m);
    eds_muls<NW>(t, t, 4, m.mod, nw);
    s2g_submod<NW>(u, u, t, m.mod, nw);
    eds_sqr<NW>(t, b, m);
    eds_muls<NW>(t, t, 8, m.mod, nw);
    s2g_submod<NW>(u, u, t, m.mod, nw);
    eds_sqr<NW>(t, a, m);
    eds_mul<NW>(t, t, a, m);
    s2g_submod<NW>(u, u, t, m.mod, nw);
    eds_mul<NW>(u, u, y, m);
    eds_muls<NW>(u, u, 4, m.mod, nw);

    eds_st<NW>(cv, b, o + EC_B, nw);
    eds_st<NW>(cv, p2, o + EC_P2, nw);
    eds_st<NW>(cv, p3, o + EC_P3, nw);
    eds_st<NW>(cv, u, o + EC_P4, nw);

    // psi_5 = psi_4 * psi_2^3 - psi_3^3
    eds_sqr<NW>(t, p2, m);
    eds_mul<NW>(t, t, p2, m);
    eds_mul<NW>(t, t, u, m);
    eds_sqr<NW>(x2, p3, m);
    eds_mul<NW>(x2, x2, p3, m);
    s2g_submod<NW>(t, t, x2, m.mod, nw);
    eds_st<NW>(cv, t, o + EC_P5, nw);
}

// One doubling step of psi_single using the shared S_j = psi_{j+1}^2 and
// P_j = psi_j * psi_{j+2} identities (6 sqr + 26 mul per bit, matching eds.c).
template <int NW>
__device__ __noinline__ void eds_psi_step(const EdsModulusDev& m,
                                          unsigned long long (&blk)[8][NW],
                                          unsigned long long (&nb)[8][NW],
                                          const unsigned long long (&ip2)[NW], int bit) {
    const int nw = m.nw;
    unsigned long long sq[6][NW], pr[6][NW], t0[NW], t1[NW];
    for (int j = 0; j < 6; ++j) {
        eds_sqr<NW>(sq[j], blk[j + 1], m);
        eds_mul<NW>(pr[j], blk[j], blk[j + 2], m);
    }
    for (int j = 0; j < 8; ++j) {
        const int t = bit - 3 + j;
        const int i = (t - (t & 1)) / 2 + 3;
        const int k = i - 2 + (t & 1);
        eds_mul<NW>(t0, pr[i], sq[k], m);
        eds_mul<NW>(t1, pr[k], sq[i], m);
        s2g_submod<NW>(nb[j], t0, t1, m.mod, nw);
        if ((t & 1) == 0) eds_mul<NW>(nb[j], nb[j], ip2, m);
    }
}

// OUT(c, j) = psi_{ks[j]} for curve c < curves, j < nk.
template <int NW>
__global__ void eds_psi_kernel(EdsModulusDev m, uint64_t curves, uint64_t nk,
                               const int64_t* __restrict__ ks,
                               const unsigned long long* __restrict__ cv, EdsOpd out) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= curves * nk) return;
    const uint64_t j = idx / curves;
    const uint64_t ci = idx % curves;
    const int nw = m.nw;
    const uint64_t o = ci * EC_COUNT;
    const int64_t k = ks[j];
    unsigned long long r[NW];

    if (k == 0) {
        eds_zero<NW>(r, nw);
    } else {
        const bool neg = k < 0;
        const uint64_t un = neg ? static_cast<uint64_t>(-k) : static_cast<uint64_t>(k);
        if (un == 1) {
            eds_ld<NW>(r, m.one, 0, nw);
        } else if (un == 2) {
            eds_ld<NW>(r, cv, o + EC_P2, nw);
        } else if (un == 3) {
            eds_ld<NW>(r, cv, o + EC_P3, nw);
        } else if (un == 4) {
            eds_ld<NW>(r, cv, o + EC_P4, nw);
        } else if (un == 5) {
            eds_ld<NW>(r, cv, o + EC_P5, nw);
        } else {
            unsigned long long blk[8][NW], nb[8][NW], ip2[NW];
            eds_ld<NW>(ip2, cv, o + EC_IP2, nw);
            eds_ld<NW>(blk[3], m.one, 0, nw);
            eds_ld<NW>(blk[4], cv, o + EC_P2, nw);
            eds_ld<NW>(blk[5], cv, o + EC_P3, nw);
            eds_ld<NW>(blk[6], cv, o + EC_P4, nw);
            eds_ld<NW>(blk[7], cv, o + EC_P5, nw);
            eds_zero<NW>(blk[2], nw);
            eds_neg<NW>(blk[1], blk[3], m.mod, nw);
            eds_neg<NW>(blk[0], blk[4], m.mod, nw);

            const int top = 63 - __clzll(un);
            for (int b = top - 1; b >= 0; --b) {
                const int bit = static_cast<int>((un >> b) & 1ull);
                eds_psi_step<NW>(m, blk, nb, ip2, bit);
                for (int u = 0; u < 8; ++u) eds_cp<NW>(blk[u], nb[u], nw);
            }
            eds_cp<NW>(r, blk[3], nw);
        }
        if (neg) eds_neg<NW>(r, r, m.mod, nw);
    }
    eds_st<NW>(out.p, r, ed_ix(out, ci, j), nw);
}

// Common-denominator projective recurrence (7 mul + 1 sqr per term, matching eds.c prog_proj).
// Writes interleaved outputs: term i of chain h of curve c at (c * (ch * lc) + i * ch + h).
template <int NW>
__global__ void eds_rec_kernel(EdsModulusDev m, uint64_t curves, uint64_t ch, uint64_t lc,
                               uint64_t total_len,
                               const unsigned long long* __restrict__ d_A,
                               const unsigned long long* __restrict__ d_B,
                               const unsigned long long* __restrict__ d_st, uint64_t st_sc,
                               unsigned long long* __restrict__ d_num,
                               unsigned long long* __restrict__ d_den,
                               unsigned long long* __restrict__ d_q_out) {
    const uint64_t inst = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (inst >= curves * ch) return;
    const uint64_t ci = inst / ch;
    const uint64_t h = inst % ch;
    const int nw = m.nw;

    const uint64_t lo = h * lc;
    const uint64_t lenc = (lo < total_len) ? ((total_len - lo < lc) ? (total_len - lo) : lc) : 0;
    const uint64_t base_out = ci * (ch * lc) + h;

    unsigned long long one[NW];
    eds_ld<NW>(one, m.one, 0, nw);

    unsigned long long x[4][NW];
    const uint64_t init_terms = (lenc < 4) ? lenc : 4;
    for (uint64_t i = 0; i < init_terms; ++i) {
        eds_ld<NW>(x[i], d_st, ci * st_sc + h * 4 + i, nw);
        eds_st<NW>(d_num, x[i], base_out + i * ch, nw);
        eds_st<NW>(d_den, one, base_out + i * ch, nw);
        if (d_q_out != nullptr) eds_st<NW>(d_q_out, x[i], base_out + i * ch, nw);
    }
    for (uint64_t i = init_terms; i < (lc < 4 ? lc : 4); ++i) {
        eds_st<NW>(d_num, one, base_out + i * ch, nw);
        eds_st<NW>(d_den, one, base_out + i * ch, nw);
        if (d_q_out != nullptr) eds_st<NW>(d_q_out, one, base_out + i * ch, nw);
    }
    if (lenc <= 4) {
        for (uint64_t i = 4; i < lc; ++i) {
            eds_st<NW>(d_num, one, base_out + i * ch, nw);
            eds_st<NW>(d_den, one, base_out + i * ch, nw);
            if (d_q_out != nullptr) eds_st<NW>(d_q_out, one, base_out + i * ch, nw);
        }
        return;
    }

    unsigned long long A[NW], B[NW], q[NW], t0[NW], t1[NW], u[NW];
    eds_ld<NW>(A, d_A, ci, nw);
    eds_ld<NW>(B, d_B, ci, nw);

    for (uint64_t i = 4; i < lc; ++i) {
        if (i < lenc) {
            const uint64_t k = i & 3u;
            eds_mul<NW>(t0, x[(k + 3u) & 3u], x[(k + 1u) & 3u], m);
            eds_sqr<NW>(t1, x[(k + 2u) & 3u], m);
            eds_mul<NW>(u, t0, A, m);
            eds_mul<NW>(t1, t1, B, m);
            s2g_submod<NW>(u, u, t1, m.mod, nw);
            if (i == 4) {
                eds_cp<NW>(q, x[0], nw);
            } else {
                eds_mul<NW>(q, q, x[k], m);
            }
            eds_st<NW>(d_num, u, base_out + i * ch, nw);
            eds_st<NW>(d_den, q, base_out + i * ch, nw);
            if (d_q_out != nullptr) {
                eds_mul<NW>(t0, u, q, m);
                eds_st<NW>(d_q_out, t0, base_out + i * ch, nw);
            }
            if (i + 1 < lenc) {
                for (uint64_t j = 1; j < 4; ++j) {
                    const uint64_t idx = (k + j) & 3u;
                    eds_mul<NW>(x[idx], x[idx], x[k], m);
                }
                eds_cp<NW>(x[k], u, nw);
            }
        } else {
            eds_st<NW>(d_num, one, base_out + i * ch, nw);
            eds_st<NW>(d_den, one, base_out + i * ch, nw);
            if (d_q_out != nullptr) eds_st<NW>(d_q_out, one, base_out + i * ch, nw);
        }
    }
}

template <int NW>
__global__ void eds_vop_kernel(EdsModulusDev m, int mode, uint64_t curves, uint64_t len,
                               EdsOpd r, EdsOpd a, EdsOpd b, int alt) {
    const uint64_t t = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= curves * len) return;
    const uint64_t ci = t / len;
    const uint64_t i = t % len;
    const int nw = m.nw;
    unsigned long long x[NW], y[NW];
    if (mode == VO_SET1) {
        eds_ld<NW>(x, m.one, 0, nw);
    } else {
        eds_ld<NW>(x, a.p, ed_ix(a, ci, i), nw);
    }
    if (mode == VO_MUL) {
        eds_ld<NW>(y, b.p, ed_ix(b, ci, i), nw);
        eds_mul<NW>(x, x, y, m);
    } else if (mode == VO_SQR) {
        eds_sqr<NW>(x, x, m);
    } else if (mode == VO_NEG) {
        eds_neg<NW>(x, x, m.mod, nw);
    }
    if (alt != 0 && static_cast<int>(i & 1u) == (alt == 1 ? 1 : 0)) {
        eds_neg<NW>(x, x, m.mod, nw);
    }
    eds_st<NW>(r.p, x, ed_ix(r, ci, i), nw);
}

// Fused post-inversion split: out = (num * q_inv) * num, inv = (den * q_inv) * den.
template <int NW>
__global__ void eds_inv_split_kernel(EdsModulusDev m, uint64_t curves, uint64_t len,
                                     EdsOpd out, EdsOpd inv, EdsOpd num, EdsOpd den, EdsOpd q_inv) {
    const uint64_t t = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= curves * len) return;
    const uint64_t ci = t / len;
    const uint64_t i = t % len;
    const int nw = m.nw;
    unsigned long long n_v[NW], d_v[NW], qi[NW], tmp[NW];
    eds_ld<NW>(n_v, num.p, ed_ix(num, ci, i), nw);
    eds_ld<NW>(d_v, den.p, ed_ix(den, ci, i), nw);
    eds_ld<NW>(qi, q_inv.p, ed_ix(q_inv, ci, i), nw);
    if (out.p != nullptr) {
        eds_mul<NW>(tmp, n_v, qi, m);
        eds_mul<NW>(tmp, tmp, n_v, m);
        eds_st<NW>(out.p, tmp, ed_ix(out, ci, i), nw);
    }
    if (inv.p != nullptr) {
        eds_mul<NW>(tmp, d_v, qi, m);
        eds_mul<NW>(tmp, tmp, d_v, m);
        eds_st<NW>(inv.p, tmp, ed_ix(inv, ci, i), nw);
    }
}

template <int NW>
__global__ void eds_tree_kernel(EdsModulusDev m, int mode, uint64_t count,
                                const unsigned long long* __restrict__ a, uint64_t na,
                                unsigned long long* __restrict__ b,
                                unsigned long long* __restrict__ out) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int nw = m.nw;
    unsigned long long x[NW], y[NW];
    if (mode == TR_UP) {
        eds_ld<NW>(x, a, 2 * i, nw);
        if (2 * i + 1 < na) {
            eds_ld<NW>(y, a, 2 * i + 1, nw);
            eds_mul<NW>(x, x, y, m);
        }
        eds_st<NW>(out, x, i, nw);
    } else {
        unsigned long long p[NW];
        eds_ld<NW>(p, a, i, nw);
        eds_ld<NW>(x, b, 2 * i, nw);
        if (2 * i + 1 < na) {
            eds_ld<NW>(y, b, 2 * i + 1, nw);
            eds_mul<NW>(y, p, y, m);
            eds_mul<NW>(x, p, x, m);
            eds_st<NW>(b, y, 2 * i, nw);
            eds_st<NW>(b, x, 2 * i + 1, nw);
        } else {
            eds_st<NW>(b, p, 2 * i, nw);
        }
    }
}

template <int NW>
__global__ void eds_scan_kernel(EdsModulusDev m, int mode, uint64_t curves,
                                uint64_t ch, uint64_t lch, uint64_t len,
                                EdsOpd v, unsigned long long* __restrict__ tot) {
    const uint64_t ii = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t cnt = (mode == 0) ? (curves * ch) : (curves * len);
    if (ii >= cnt) return;
    const int nw = m.nw;
    unsigned long long acc[NW], x[NW];
    if (mode == 0) {
        const uint64_t ci = ii / ch;
        const uint64_t h = ii % ch;
        const uint64_t lo = h * lch;
        if (lo < len) {
            eds_ld<NW>(acc, v.p, ed_ix(v, ci, lo), nw);
            for (uint64_t k = 1; k < lch && lo + k < len; ++k) {
                eds_ld<NW>(x, v.p, ed_ix(v, ci, lo + k), nw);
                eds_mul<NW>(acc, acc, x, m);
                eds_st<NW>(v.p, acc, ed_ix(v, ci, lo + k), nw);
            }
        } else {
            eds_ld<NW>(acc, m.one, 0, nw);
        }
        eds_st<NW>(tot, acc, ii, nw);
    } else {
        const uint64_t ci = ii / len;
        const uint64_t i = ii % len;
        const uint64_t h = i / lch;
        if (h == 0) return;
        eds_ld<NW>(x, v.p, ed_ix(v, ci, i), nw);
        eds_ld<NW>(acc, tot, ci * ch + h - 1, nw);
        eds_mul<NW>(x, x, acc, m);
        eds_st<NW>(v.p, x, ed_ix(v, ci, i), nw);
    }
}

}  // namespace ecm_cuda_eds
