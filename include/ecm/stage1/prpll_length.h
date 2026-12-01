#pragma once
#include "ntt_length.h"

namespace ecm_stage1 {

inline constexpr unsigned prpll_min_length = 128 * 1024;
inline constexpr unsigned prpll_short_carry_min_exponent = 10 * prpll_min_length;

// PRPLL FFT3161 and FFT323161 report 2 * width * middle * height words.
// Through 1024K, their supported middle factors yield these length classes.
constexpr bool pm1_prpll_supported_length(unsigned n) {
    if (n < prpll_min_length || n > pm1_ntt_max_length || n % prpll_min_length) return false;
    const auto units = n / prpll_min_length;
    return stage1_ntt_power_of_two(units) || units == 3 || units == 6 || units == 7;
}

} // namespace ecm_stage1
