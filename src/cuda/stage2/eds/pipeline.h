#pragma once

#include "device_context.h"
#include "middle_product.h"

#include <gmp.h>
#include <cstddef>
#include <cstdint>

namespace ecm_cuda_eds {

struct GpuEdsStats {
    uint64_t D = 0;
    uint64_t phi = 0;
    int64_t m0 = 0;
    int64_t m1 = 0;
    uint64_t ntt_calls = 0;
    double setup_ms = 0.0;
    double if_ms = 0.0;
    double home_ms = 0.0;
    double final_ms = 0.0;
    double total_ms = 0.0;
    double psi_ms = 0.0;
    double rec_ms = 0.0;
    double inv_ms = 0.0;
};

struct GpuEdsHomeWindow {
    int64_t k0 = 0;
    size_t n = 0;
    unsigned long long* d_T = nullptr;  // curves * n elements in Montgomery form
};

// Exact GPU shift (I3): out[i] = Theta_S[w0 + i*D], i < M, from T[j] = Theta_S[v0 + j*D], j < n1.
// If `cached_source` is non-null and already prepared for this T, reuses it.
int gpu_eds_shift(GpuEdsContext& ctx, unsigned long long* d_out, uint64_t out_sc,
                  const unsigned long long* d_T, uint64_t T_sc, size_t n1,
                  const unsigned long long* d_IF, uint64_t IF_sc,
                  int64_t D, int64_t v0, int64_t w0, size_t M,
                  EdsMiddleProduct* cached_mp, size_t mem_limit_bytes,
                  mpz_ptr factor_out = nullptr);

// Build Theta_Z on the home window (I4) for wheel D.
int gpu_eds_build_home(GpuEdsContext& ctx, int64_t D,
                       const unsigned long long* d_IF, uint64_t IF_sc,
                       GpuEdsHomeWindow& home, size_t mem_limit_bytes,
                       uint64_t* ntt_calls_out = nullptr, mpz_ptr factor_out = nullptr);

// End-to-end GPU EDS-BGS Stage 2 for a single curve (or future multi-curve):
// Accepts Weierstrass (x, y, a) canonical mod N, target N, optional Mersenne carrier p,
// wheel D, giant-step range [m0, m1], and memory limit in bytes.
// Outputs representation-independent `out_product` (mod N) and checks gcd(out_product, N)
// for a factor. Returns:
//   0 = complete (no factor found)
//   1 = factor found (stored in `factor_out`)
//  -1 = error / unsupported parameters
int gpu_eds_stage2_weierstrass(mpz_ptr out_product, mpz_ptr factor_out,
                               mpz_srcptr target_n, unsigned carrier_exponent,
                               mpz_srcptr wx, mpz_srcptr wy, mpz_srcptr wa,
                               int64_t D, int64_t m0, int64_t m1,
                               size_t memory_limit_bytes, GpuEdsStats* stats = nullptr);

// Convenience entry accepting Montgomery (u, a24) — works uniformly for Edwards, PARAM0, PARAM3.
// If D == 0, selects an optimal squarefree wheel D automatically for (bits, B2min, B2, memory_limit).
// Computes giant-step range [m0, m1] from [B2min, B2] and wheel D identically to eds.c.
int gpu_eds_stage2_montgomery(mpz_ptr out_product, mpz_ptr factor_out,
                              mpz_srcptr target_n, unsigned carrier_exponent,
                              mpz_srcptr u, mpz_srcptr a24,
                              uint64_t B2min, uint64_t B2, int64_t D,
                              size_t memory_limit_bytes, GpuEdsStats* stats = nullptr);

// Automatic GPU EDS wheel selector (returns 2 * odd squarefree > 1, or 0 if none fits).
int64_t select_gpu_eds_wheel_D(size_t arith_bits, uint64_t B2min, uint64_t B2,
                               size_t memory_limit_bytes);

// Check whether D is a valid EDS wheel (2 * odd squarefree > 1).
bool is_valid_eds_wheel_D(int64_t D);

}  // namespace ecm_cuda_eds
