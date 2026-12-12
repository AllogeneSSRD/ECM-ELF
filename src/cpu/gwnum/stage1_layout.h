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
