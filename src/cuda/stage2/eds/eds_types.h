#pragma once

#include <cstddef>
#include <cstdint>

namespace ecm_cuda_eds {

// Per-curve constant slots in d_cv (all in Montgomery domain mod M, R = 2^(64*nw)).
enum CurveSlot : unsigned {
    EC_X = 0,
    EC_Y = 1,
    EC_A = 2,
    EC_B = 3,
    EC_P2 = 4,
    EC_P3 = 5,
    EC_P4 = 6,
    EC_P5 = 7,
    EC_IP2 = 8,
    EC_COUNT = 9
};

enum VopMode : int {
    VO_COPY = 0,
    VO_MUL = 1,
    VO_SQR = 2,
    VO_SET1 = 3,
    VO_NEG = 4,
    VO_ADD = 5
};

enum TreeMode : int {
    TR_UP = 0,
    TR_DOWN = 1
};

// Device-side modulus parameters. Passed by value to kernels (no global constant
// symbol conflicts with production Stage 2 isolated/grouped layouts).
struct EdsModulusDev {
    const unsigned long long* mod;  // arithmetic modulus M (nw 64-bit limbs)
    const unsigned long long* one;  // R mod M (nw 64-bit limbs)
    unsigned long long ninv;        // -M^{-1} mod 2^64 (unused when mersenne_bits > 0)
    int nw;                         // actual 64-bit limb count
    int mersenne_bits;              // >0 iff M = 2^mersenne_bits - 1
};

// Curve-major strided operand descriptor.
// Element i of curve c is located at index ed_ix(opd, c, i) (in units of nw limbs).
struct EdsOpd {
    unsigned long long* p = nullptr;
    uint64_t sc = 0;  // stride between curves (in elements)
    uint64_t se = 1;  // stride between elements (in elements)
    uint64_t lc = 0;  // !=0: interleaved chain layout, i -> (i % lc) * ch + (i / lc)
    uint64_t ch = 0;  // number of interleaved chains when lc != 0
    uint64_t rl = 0;  // !=0: reversed index, i -> rl - 1 - i
};

inline EdsOpd make_opd(unsigned long long* p, uint64_t sc, uint64_t se = 1,
                       uint64_t lc = 0, uint64_t ch = 0, uint64_t rl = 0) {
    EdsOpd o;
    o.p = p;
    o.sc = sc;
    o.se = se;
    o.lc = lc;
    o.ch = ch;
    o.rl = rl;
    return o;
}

// Supported scalar 64-bit limb capacities for Phase M1 (up to 16,384 bits).
inline int select_scalar_capacity(int nw) {
    if (nw <= 4) return 4;
    if (nw <= 8) return 8;
    if (nw <= 16) return 16;
    if (nw <= 32) return 32;
    if (nw <= 64) return 64;
    if (nw <= 128) return 128;
    if (nw <= 256) return 256;
    return 0;
}

// Host launch dispatchers (implemented in eds_kernels.cu, explicit instantiation for NW=4..256).
void launch_eds_setup(int cap, EdsModulusDev mod, uint64_t curves, unsigned long long* d_cv,
                      void* stream = nullptr);

void launch_eds_psi(int cap, EdsModulusDev mod, uint64_t curves, uint64_t nk,
                    const int64_t* d_ks, const unsigned long long* d_cv, EdsOpd out,
                    void* stream = nullptr);

// Common-denominator projective recurrence: 7 mul + 1 sqr per term.
// Each chain h in [0, ch) starts from st[c * st_sc + h * 4 + 0..3] and writes
// interleaved outputs at b0 + i * ch (i = 0..lc-1). If q_out != nullptr,
// also fuses q_out = num * den for single-tree simultaneous s & 1/s inversion.
void launch_eds_rec(int cap, EdsModulusDev mod, uint64_t curves, uint64_t ch, uint64_t lc,
                    uint64_t total_len, const unsigned long long* d_A, const unsigned long long* d_B,
                    const unsigned long long* d_st, uint64_t st_sc,
                    unsigned long long* d_num, unsigned long long* d_den,
                    unsigned long long* d_q_out, void* stream = nullptr);

void launch_eds_vop(int cap, EdsModulusDev mod, int mode, uint64_t curves, uint64_t len,
                    EdsOpd r, EdsOpd a, EdsOpd b, int alt = 0, void* stream = nullptr);

// Fused post-inversion split for single-tree (num, den) -> s and 1/s:
// Given q_inv = 1 / (num * den), computes:
//   out = (num * q_inv) * num = num / den
//   inv = (den * q_inv) * den = den / num (if inv.p != nullptr)
void launch_eds_inv_split(int cap, EdsModulusDev mod, uint64_t curves, uint64_t len,
                          EdsOpd out, EdsOpd inv, EdsOpd num, EdsOpd den, EdsOpd q_inv,
                          void* stream = nullptr);

void launch_eds_tree(int cap, EdsModulusDev mod, int mode, uint64_t count,
                     const unsigned long long* d_a, uint64_t na,
                     unsigned long long* d_b, unsigned long long* d_out,
                     void* stream = nullptr);

// Bottom-of-tree segmented batch inversion (segment length `seg`, e.g. 16):
// Up:   for each segment s < nseg, writes running prefix products into d_pre[lo..hi-1]
//       and the segment total into d_seg_prod[s].
// Down: given d_seg_inv[s] = 1 / d_seg_prod[s], replaces d_vals[lo..hi-1] in-place
//       with their inverses using d_pre[lo..hi-1].
void launch_eds_seg_inv_up(int cap, EdsModulusDev mod, uint64_t count, uint64_t seg,
                           const unsigned long long* d_vals,
                           unsigned long long* d_pre, unsigned long long* d_seg_prod,
                           void* stream = nullptr);
void launch_eds_seg_inv_down(int cap, EdsModulusDev mod, uint64_t count, uint64_t seg,
                             unsigned long long* d_vals,
                             const unsigned long long* d_pre, const unsigned long long* d_seg_inv,
                             void* stream = nullptr);

// Two-pass parallel chunked prefix product along each curve:
// mode 0: prefix inside each chunk h of length lch, writing chunk total to d_tot[c * ch + h]
// mode 1: multiply element i in chunk h > 0 by d_tot[c * ch + h - 1]
void launch_eds_scan(int cap, EdsModulusDev mod, int mode, uint64_t curves,
                     uint64_t ch, uint64_t lch, uint64_t len,
                     EdsOpd v, unsigned long long* d_tot, void* stream = nullptr);

// Short schoolbook middle product in Montgomery domain (normalizes extra R factor automatically
// via Montgomery mul): out[i] = sum_{k=0..n1-1} u[k] * ker[i + n1 - 1 - k] (in Montgomery form).
// NOTE: when used as a drop-in for raw NTT middle product (which produces R^2), pass raw_r2=true
// or handle the R factor consistently in EdsMiddleProduct. Here we compute standard Montgomery
// inner product: sum mont_mul(u[k], ker[i+n1-1-k]), which is ALREADY in Montgomery form (1 factor of R)!
void launch_eds_schoolbook_mp(int cap, EdsModulusDev mod, uint64_t curves,
                              const unsigned long long* d_u, uint64_t u_sc, uint64_t n1,
                              const unsigned long long* d_ker, uint64_t ker_sc,
                              unsigned long long* d_out, uint64_t out_sc, uint64_t M,
                              void* stream = nullptr);

}  // namespace ecm_cuda_eds
