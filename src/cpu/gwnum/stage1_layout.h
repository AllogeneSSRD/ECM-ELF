#pragma once
#include "ecm/gwnum_fft_abi.h"

// Optional extension. The existing ABI 1 plan owns and destroys the returned
// context. An exact-layout request must never silently time a fallback.
struct GwnumLoopLayouts {
    void* (*edwards)(const uint32_t*, uint32_t, uint32_t, uint32_t,
                     char*, uint32_t, const ecm_gw_fft_layout*);
    void* (*ladder)(const uint32_t*, uint32_t, uint32_t,
                    const uint32_t*, const uint32_t*, const uint32_t*, const uint32_t*,
                    const uint32_t*, const uint32_t*, char*, uint32_t, const ecm_gw_fft_layout*);
};
using GetLoopLayouts = const GwnumLoopLayouts* (*)(uint32_t);

// Optional planning query. A zeroed result means that the conservative
// legacy budget and native FFT selection must be used.
struct GwnumPlanInfo {
    uint32_t lengths[3]{}; // native and up to two larger cyclic plans
    uint32_t operand_bytes{}, setup_bytes{};
    double extra_bits{};
    const char* doubling{};
    const char* ladder{};
};
using GetStage1Plan = int (*)(uint32_t, const ecm_gw_fft_layout*, GwnumPlanInfo*);

inline bool gwnum_medium_exponent(uint32_t p) { return p >= 10000 && p <= 65536; }

// Optional read-only query on an already created loop. Older DLLs only report length.
struct GwnumLoopDescription {
    uint32_t length;
    char description[256];
};
using DescribeLoop = int (*)(void*, int, GwnumLoopDescription*);
using GetEdwardsRetry = int (*)(void*, uint32_t, ecm_gw_fft_layout*);
