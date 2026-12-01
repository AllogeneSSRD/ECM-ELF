#pragma once

#include "ecm/gwnum_fft_abi.h"
extern "C" {
#include <cpuid.h>
#include <gwnum.h>
}

inline ecm_gw_fft_layout gw_fft_layout(const gwhandle& gw, uint32_t ordinal) {
    const unsigned lines = (gw.cpu_flags & CPU_AVX512F) ? 8 : (gw.cpu_flags & CPU_AVX) ? 4 : 2;
    const auto pass2 = static_cast<uint32_t>(gw.PASS2_SIZE);
    return {gw.FFTLEN, ordinal, static_cast<uint32_t>(gw.FFT_TYPE), static_cast<uint32_t>(gw.ARCH),
            pass2 ? static_cast<uint32_t>(gw.FFTLEN / pass2) : static_cast<uint32_t>(gw.FFTLEN),
            pass2, static_cast<uint32_t>(gw.PASS1_CACHE_LINES / lines)};
}

inline bool gw_same_fft_layout(const ecm_gw_fft_layout& a, const ecm_gw_fft_layout& b) {
    return a.length == b.length && a.ordinal == b.ordinal && a.type == b.type && a.arch == b.arch &&
           a.pass1 == b.pass1 && a.pass2 == b.pass2 && a.clm == b.clm;
}
