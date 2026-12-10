#pragma once
#include "ntt_length.h"
#include <algorithm>
#include <cmath>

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

struct PrpllExponentBounds {
    unsigned min = 0, max = 0;
    bool contains(unsigned p) const { return min && min <= p && p <= max; }
};

inline PrpllExponentBounds prpll_3161_bounds(unsigned length, unsigned bpw = 0) {
    if (!pm1_prpll_supported_length(length)) return {};
    const auto short_carry = std::max(10., .5 * std::log2(double(length)) + .5);
    const auto centered_words = (90 - stage1_ntt_length_log(length - 1) - 5) / 2;
    const auto maximum_words = bpw ? std::min(bpw, centered_words) : centered_words;
    return {unsigned(std::ceil(short_carry * length)),
            std::min(pm1_ntt_max_exponent, length * maximum_words)};
}

inline bool prpll_3161_width_supported(unsigned p, unsigned length, unsigned bpw) {
    if (length) return prpll_3161_bounds(length, bpw).contains(p);
    for (unsigned middle : {1, 2, 3, 4, 6, 7, 8})
        if (prpll_3161_bounds(prpll_min_length * middle, bpw).contains(p)) return true;
    return false;
}

// FFT323161 also checks each recipe's variant-specific numerical limit when
// building the plan. Admission here only rules out impossible word widths.
inline bool edwards_prpll_width_supported(unsigned type, unsigned p, unsigned length, unsigned bpw) {
    if (type == 71) return prpll_3161_width_supported(p, length, bpw);
    if (type != 74 || p > pm1_ntt_max_exponent) return false;
    const auto fits = [=](unsigned n) {
        const auto bounds = prpll_3161_bounds(n);
        return bounds.min && p >= bounds.min && p <= uint64_t(n) * (bpw ? std::min(bpw,54u) : 54u);
    };
    if (length) return fits(length);
    for (unsigned units : {1, 2, 3, 4, 6, 7, 8})
        if (fits(prpll_min_length * units)) return true;
    return false;
}

} // namespace ecm_stage1
