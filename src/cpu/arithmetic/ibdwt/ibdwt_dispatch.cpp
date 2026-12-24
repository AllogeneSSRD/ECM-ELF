#include "ibdwt_dispatch.h"
#include "ecm/platform/cpu_isa.h"

#include <cstdlib>
#include <cstring>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#endif

namespace ecm_cpu::ibdwt {
namespace {

struct IsaCaps {
    bool avx2_fma = false;
    bool avx512_f_dq = false;
};

IsaCaps query_caps() noexcept {
    IsaCaps caps{};
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    const int max_leaf = info[0];
    if (max_leaf < 7) return caps;

    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    const bool fma = (info[2] & (1 << 12)) != 0;
    if (!osxsave || !avx) return caps;

    const unsigned long long xcr0 = _xgetbv(0);
    const bool os_ymm = (xcr0 & 0x6ull) == 0x6ull;
    const bool os_zmm = (xcr0 & 0xE6ull) == 0xE6ull;
    if (!os_ymm) return caps;

    __cpuidex(info, 7, 0);
    const bool avx2 = (info[1] & (1 << 5)) != 0;
    const bool avx512f = (info[1] & (1 << 16)) != 0;
    const bool avx512dq = (info[1] & (1 << 17)) != 0;
    caps.avx2_fma = avx2 && fma;
    caps.avx512_f_dq = os_zmm && avx2 && fma && avx512f && avx512dq;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7) return caps;
    __cpuid(1, eax, ebx, ecx, edx);
    const bool osxsave = (ecx & (1u << 27)) != 0;
    const bool avx = (ecx & (1u << 28)) != 0;
    const bool fma = (ecx & (1u << 12)) != 0;
    if (!osxsave || !avx) return caps;

    unsigned xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    const bool os_ymm = (xcr0_lo & 0x6u) == 0x6u;
    const bool os_zmm = (xcr0_lo & 0xE6u) == 0xE6u;
    if (!os_ymm) return caps;

    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    const bool avx2 = (ebx & (1u << 5)) != 0;
    const bool avx512f = (ebx & (1u << 16)) != 0;
    const bool avx512dq = (ebx & (1u << 17)) != 0;
    caps.avx2_fma = avx2 && fma;
    caps.avx512_f_dq = os_zmm && avx2 && fma && avx512f && avx512dq;
#endif
    return caps;
}

const IsaCaps& cached_caps() noexcept {
    static const IsaCaps caps = query_caps();
    return caps;
}

} // namespace

bool has_avx2_fma() noexcept {
    constexpr uint32_t kRequired =
        ecm_platform::kCpuIsaAvx | ecm_platform::kCpuIsaFma | ecm_platform::kCpuIsaAvx2;
    return cached_caps().avx2_fma && ecm_platform::cpu_isa_allows(kRequired);
}

bool has_avx512_f_dq() noexcept {
    constexpr uint32_t kRequired = ecm_platform::kCpuIsaAvx | ecm_platform::kCpuIsaFma |
                                   ecm_platform::kCpuIsaAvx2 | ecm_platform::kCpuIsaAvx512F |
                                   ecm_platform::kCpuIsaAvx512Dq;
    return cached_caps().avx512_f_dq && ecm_platform::cpu_isa_allows(kRequired);
}

SimdIsa detect_isa() noexcept {
    const bool allow_avx512 = has_avx512_f_dq();
    const bool allow_avx2 = has_avx2_fma();
    // Optional diagnostic/benchmark override: ECM_IBDWT_ISA=avx2|avx512
    if (const char* env = std::getenv("ECM_IBDWT_ISA")) {
        if (std::strcmp(env, "avx2") == 0 && allow_avx2) return SimdIsa::Avx2;
        if (std::strcmp(env, "avx512") == 0 && allow_avx512) return SimdIsa::Avx512;
    }
    if (allow_avx512) return SimdIsa::Avx512;
    if (allow_avx2) return SimdIsa::Avx2;
    return SimdIsa::None;
}

uint32_t isa_lanes(SimdIsa isa) noexcept {
    switch (isa) {
    case SimdIsa::Avx512: return 8u;
    case SimdIsa::Avx2:   return 4u;
    case SimdIsa::None:   return 0u;
    }
    return 0u;
}

const char* isa_name(SimdIsa isa) noexcept {
    switch (isa) {
    case SimdIsa::Avx512: return "AVX-512";
    case SimdIsa::Avx2:   return "AVX2+FMA";
    case SimdIsa::None:   return "none";
    }
    return "none";
}

BatchStatus mul_mod_mersenne(SimdIsa isa, const DwtScalarPlan& plan, mpz_srcptr ring_mod,
                             const mpz_t* a, const mpz_t* b, mpz_t* out, double* max_roundoff) {
    if (isa == SimdIsa::Avx512 && has_avx512_f_dq())
        return mul_mod_mersenne_avx512(plan, ring_mod, a, b, out, max_roundoff);
    if (isa == SimdIsa::Avx2 && has_avx2_fma())
        return mul_mod_mersenne_avx2(plan, ring_mod, a, b, out, max_roundoff);
    return BatchStatus::InvalidArgument;
}

BatchStatus sqr_mod_mersenne(SimdIsa isa, const DwtScalarPlan& plan, mpz_srcptr ring_mod,
                             const mpz_t* a, mpz_t* out, double* max_roundoff) {
    if (isa == SimdIsa::Avx512 && has_avx512_f_dq())
        return sqr_mod_mersenne_avx512(plan, ring_mod, a, out, max_roundoff);
    if (isa == SimdIsa::Avx2 && has_avx2_fma())
        return sqr_mod_mersenne_avx2(plan, ring_mod, a, out, max_roundoff);
    return BatchStatus::InvalidArgument;
}

} // namespace ecm_cpu::ibdwt
