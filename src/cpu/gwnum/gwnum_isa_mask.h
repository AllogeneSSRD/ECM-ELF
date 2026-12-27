#pragma once

#include "ecm/platform/cpu_isa.h"
#include <mutex>
extern "C" {
#include <cpuid.h>
#include <gwnum.h>
}

namespace ecm_gwnum_isa {

// GWNUM 31.6 lazily initializes process-wide mutexes (shareable_lock, gwclone_lock)
// during gwsetup. Serialize gwinit/gwsetup/gwclone/gwdone across concurrent workers.
inline std::mutex& gw_setup_mutex() noexcept {
    static std::mutex mutex;
    return mutex;
}

inline void ensure_cpu_detected() noexcept {
    static const bool ready = [] {
        guessCpuType();
        return true;
    }();
    (void)ready;
}

// Intersect GWNUM's hardware CPU_FLAGS with the active process-wide cpu_isa policy.
inline int effective_cpu_flags(int host_flags) noexcept {
    const uint32_t allowed = ecm_platform::current_cpu_isa_allowed_mask();
    int flags = host_flags;
    if ((allowed & ecm_platform::kCpuIsaSse2) == 0u) flags &= ~CPU_SSE2;
    if ((allowed & ecm_platform::kCpuIsaAvx) == 0u) flags &= ~CPU_AVX;
    if ((allowed & ecm_platform::kCpuIsaFma) == 0u) {
        // GWNUM AVX-512 FFT kernels also rely on FMA instructions; disabling FMA
        // falls back to non-FMA AVX or SSE2.
        flags &= ~(CPU_FMA3 | CPU_AVX512F | CPU_AVX512PF | CPU_AVX512DQ | CPU_AVX512VL);
    }
    if ((allowed & ecm_platform::kCpuIsaAvx2) == 0u) flags &= ~CPU_AVX2;
    if ((allowed & ecm_platform::kCpuIsaAvx512F) == 0u)
        flags &= ~(CPU_AVX512F | CPU_AVX512PF | CPU_AVX512DQ | CPU_AVX512VL);
    if ((allowed & ecm_platform::kCpuIsaAvx512Dq) == 0u) flags &= ~CPU_AVX512DQ;
    if ((allowed & ecm_platform::kCpuIsaAvx512Vl) == 0u) flags &= ~CPU_AVX512VL;
    return flags;
}

inline bool sse2_allowed() noexcept {
    return ecm_platform::cpu_isa_allows(ecm_platform::kCpuIsaSse2);
}

inline constexpr const char* kSse2DisabledMessage =
    "GWNUM requires SSE2, which is disabled by cpu_isa";

} // namespace ecm_gwnum_isa
