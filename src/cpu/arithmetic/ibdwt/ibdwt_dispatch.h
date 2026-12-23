#pragma once

#include "ibdwt_plan.h"
#include <cstddef>
#include <cstdint>
#include <gmp.h>

class EdwardsNafPlan;

namespace ecm_cpu::ibdwt {

// Runtime CPUID + OS XCR0 detection (safe on any x86-64 CPU).
SimdIsa detect_isa() noexcept;
bool has_avx2_fma() noexcept;
bool has_avx512_f_dq() noexcept;
uint32_t isa_lanes(SimdIsa isa) noexcept;
const char* isa_name(SimdIsa isa) noexcept;

enum class BatchStatus : int {
    Ok = 0,
    Stopped = 1,
    Roundoff = -1,
    SetupNonUnit = -2,
    OutOfMemory = -3,
    InvalidArgument = -4,
};

// Curve-agnostic ring multiplication / squaring modulo M_p = 2^p - 1.
// `lanes` must equal isa_lanes(isa) (4 for AVX2, 8 for AVX-512).
BatchStatus mul_mod_mersenne(SimdIsa isa, const DwtScalarPlan& plan, mpz_srcptr ring_mod,
                             const mpz_t* a, const mpz_t* b, mpz_t* out, double* max_roundoff);
BatchStatus sqr_mod_mersenne(SimdIsa isa, const DwtScalarPlan& plan, mpz_srcptr ring_mod,
                             const mpz_t* a, mpz_t* out, double* max_roundoff);

// Progress/checkpoint callback invoked inside Edwards Stage 1 loop with exported plain
// coordinates (mod target_n) for all lanes. Returning non-zero requests immediate stop.
using EdwardsProgressFn = int (*)(void* ctx, size_t bits_done, size_t bits_total,
                                  const mpz_t* rx, const mpz_t* ry, const mpz_t* rz);

struct EdwardsBatchRequest {
    const DwtScalarPlan* plan = nullptr;
    mpz_srcptr ring_mod = nullptr;   // M_p = 2^p - 1
    mpz_srcptr target_n = nullptr;   // Target modulus N (divides M_p)
    const EdwardsNafPlan* naf = nullptr;
    uint32_t lanes = 0;              // 4 (AVX2) or 8 (AVX-512)
    const mpz_t* d = nullptr;        // [lanes] curve parameter d mod N
    const mpz_t* px = nullptr;       // [lanes] base point Px mod N
    const mpz_t* py = nullptr;       // [lanes] base point Py mod N
    size_t resume_digit = 0;         // 0 = start from identity (0, 1, 1, 0)
    const mpz_t* rx0 = nullptr;      // [lanes] optional resume point (plain mod N)
    const mpz_t* ry0 = nullptr;
    const mpz_t* rz0 = nullptr;
    size_t progress_stride = 16384;
    EdwardsProgressFn progress = nullptr;
    void* progress_ctx = nullptr;
    // Output buffers (written only on BatchStatus::Ok): plain projective coordinates mod M_p.
    mpz_t* out_rx = nullptr;         // [lanes]
    mpz_t* out_ry = nullptr;         // [lanes]
    mpz_t* out_rz = nullptr;         // [lanes]
};

struct EdwardsBatchMetrics {
    double max_roundoff = 0.0;
    uint64_t ffts = 0;
    double failed_roundoff = 0.0;
};

// Direct ISA-specialized entry points (implemented in ibdwt_avx2.cpp / ibdwt_avx512.cpp).
// Callers must verify CPUID capability before dispatching.
BatchStatus mul_mod_mersenne_avx2(const DwtScalarPlan& plan, mpz_srcptr ring_mod,
                                  const mpz_t* a, const mpz_t* b, mpz_t* out, double* max_roundoff);
BatchStatus sqr_mod_mersenne_avx2(const DwtScalarPlan& plan, mpz_srcptr ring_mod,
                                  const mpz_t* a, mpz_t* out, double* max_roundoff);
BatchStatus edwards_stage1_avx2(const EdwardsBatchRequest& req, EdwardsBatchMetrics& metrics);

BatchStatus mul_mod_mersenne_avx512(const DwtScalarPlan& plan, mpz_srcptr ring_mod,
                                    const mpz_t* a, const mpz_t* b, mpz_t* out, double* max_roundoff);
BatchStatus sqr_mod_mersenne_avx512(const DwtScalarPlan& plan, mpz_srcptr ring_mod,
                                    const mpz_t* a, mpz_t* out, double* max_roundoff);
BatchStatus edwards_stage1_avx512(const EdwardsBatchRequest& req, EdwardsBatchMetrics& metrics);

} // namespace ecm_cpu::ibdwt
