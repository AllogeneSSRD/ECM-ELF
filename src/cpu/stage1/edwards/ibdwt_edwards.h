#pragma once

#include "../../arithmetic/ibdwt/ibdwt_dispatch.h"
#include "ecm/stage1/task.h"
#include <cstddef>
#include <cstdint>
#include <gmp.h>

class EdwardsNafPlan;
namespace ecm_edwards { struct CurveSeed; }

namespace ecm_cpu_stage1 {

constexpr uint32_t kIbdwtMaxLanes = 8;

bool ibdwt_edwards_available() noexcept;
ecm_cpu::ibdwt::SimdIsa ibdwt_edwards_isa() noexcept;
uint32_t ibdwt_edwards_lanes() noexcept;
const char* ibdwt_edwards_isa_name() noexcept;

// Returns the Mersenne exponent p if `target` is either a full Mersenne number M_p = 2^p - 1
// or a verified cofactor N | M_p eligible for SIMD IBDWT arithmetic; otherwise returns 0.
uint32_t ibdwt_edwards_mersenne_bits(mpz_srcptr target, const ecm_stage1::Stage1Identity& identity);

// Choose default w-NAF window for SIMD IBDWT given exponent p, B1, SIMD lane count,
// worker count, and optional per-curve / per-worker memory limits (MiB).
int ibdwt_edwards_auto_window(uint32_t exponent, double b1, uint32_t lanes,
                              uint32_t workers = 1, double curve_memory_mib = 0.0,
                              uint64_t worker_memory_mib = 0,
                              bool explicit_worker_limit = false) noexcept;

struct IbdwtEdwardsRunInfo {
    size_t fft_len = 0;
    size_t odd_m = 0;
    uint32_t lanes = 0;
    const char* isa = "none";
    double max_roundoff = 0.0;
    uint64_t ffts = 0;
    uint32_t retries = 0;
};

// Execute one full SIMD IBDWT Edwards Stage 1 batch (`lanes` curves in lockstep, 4 or 8).
//
// Return codes match `ed_soa_*` conventions used by `workflow.cpp`:
//   0  : completed; `Qx`, `Qz`, `factor` populated for [0, lanes) modulo `target_n`.
//   1  : stopped early by `progress` callback (no outputs written).
//  -1  : internal error or unrecoverable roundoff error.
//  -3  : out of memory (matches `edwards_worker_memory_error`).
//  -4  : non-unit denominator during dictionary setup or resume (caller falls back to scalar).
int ibdwt_edwards_run_batch(mpz_srcptr target_n, uint32_t exponent,
                            const ecm_edwards::CurveSeed* const* seeds, uint32_t lanes,
                            const EdwardsNafPlan& naf,
                            size_t resume_digit, const mpz_t* rx0, const mpz_t* ry0, const mpz_t* rz0,
                            size_t progress_stride, ecm_cpu::ibdwt::EdwardsProgressFn progress,
                            void* progress_ctx,
                            mpz_t* Qx, mpz_t* Qz, mpz_t* factor,
                            IbdwtEdwardsRunInfo* info_out = nullptr);

} // namespace ecm_cpu_stage1
