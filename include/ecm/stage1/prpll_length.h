#pragma once
#include "ntt_length.h"

namespace ecm_stage1 {

// PRPLL FFT3161 and FFT323161 report 2 * width * middle * height words.
// Through 1024K, their supported middle factors yield these length classes.
constexpr bool pm1_prpll_supported_length(unsigned n) {
    constexpr unsigned minimum = 128 * 1024;
    if (n < minimum || n > pm1_ntt_max_length || n % minimum) return false;
    const auto units = n / minimum;
    return stage1_ntt_power_of_two(units) || units == 3 || units == 6 || units == 7;
}

} // namespace ecm_stage1
