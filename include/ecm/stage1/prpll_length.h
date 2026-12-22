#pragma once
#include "ntt_length.h"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ecm_stage1 {

inline constexpr unsigned prpll_min_length = 128 * 1024;
inline constexpr unsigned prpll_short_carry_min_exponent = 10 * prpll_min_length;

inline constexpr unsigned prpll_3161 = 71, prpll_323161 = 74;
constexpr bool is_prpll_type(unsigned type) {
    return type == prpll_3161 || type == prpll_323161;
}

// Mersenne PRP, P-1 and Edwards share these limits. Keep a type 71 recovery
// path at the upper limit even for jobs starting with guarded type 74.
inline constexpr unsigned prpll_max_length = 8192 * 1024;
inline constexpr unsigned prpll_max_exponent = 31 * prpll_max_length;

// FFTConfig.cpp: 2 * width * middle * height, with both GF31 and GF61.
inline constexpr unsigned prpll_units[] = {
    1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 14, 16, 18, 22, 24, 28, 32, 36, 44, 48, 56, 64
};

constexpr bool prpll_supported_middle(unsigned m) {
    return m <= 16 && (stage1_ntt_power_of_two(m) || m == 3 || m == 6 || m == 7 ||
                       m == 9 || m == 11 || m == 12 || m == 14);
}

constexpr bool prpll_supported_length(unsigned n) {
    for (auto units : prpll_units)
        if (n == units * prpll_min_length) return true;
    return false;
}

template<class Add>
inline void for_each_prpll_shape(unsigned length, Add add) {
    for (auto units : prpll_units) {
        if (length && length != units * prpll_min_length) continue;
        if (units <= 8) {
            // Preserve the existing default and small-plan cache identities.
            add(256, units, 256, 202);
            if (units % 2 == 0) {
                add(512, units / 2, 256, 202);
                add(256, units / 2, 512, 202);
            } else if (units > 1) add(256, units, 256, 101);
            continue;
        }
        // PRPLL prefers width 1024 at equal length. Keep alternative
        // decompositions for devices with smaller work groups or less LDS.
        for (unsigned w : {4u, 1u, 2u, 8u, 16u}) {
            for (unsigned h : {1u, 2u, 4u, 8u}) {
                const unsigned m = units / (w * h);
                if (m < 2 || !prpll_supported_middle(m) || m * w * h != units) continue;
                add(w * 256, m, h * 256, 202);
            }
        }
    }
}

struct PrpllExponentBounds {
    unsigned min = 0, max = 0;
    bool contains(uint64_t p) const { return min && min <= p && p <= max; }
};

// A prefilter for both GPU backends. The vendor must additionally accept
// the exact variant at p. In particular 54 bits is only a storage ceiling.
inline PrpllExponentBounds prpll_bounds(unsigned type, unsigned n, unsigned bpw = 0) {
    if (!is_prpll_type(type) || !prpll_supported_length(n)) return {};
    const auto short_carry = std::max(10., .5 * std::log2(double(n)) + .5);
    const auto length_bits = stage1_ntt_length_log(n - 1) + 1;
    const auto bits = type == prpll_3161 ? (90 - length_bits - 5) / 2 : 54u;
    return {unsigned(std::ceil(short_carry * n)),
            std::min(prpll_max_exponent, n * (bpw ? std::min(bpw, bits) : bits))};
}

inline bool prpll_width_supported(unsigned type, uint64_t p, unsigned length, unsigned bpw) {
    if (length) return prpll_bounds(type, length, bpw).contains(p);
    for (auto units : prpll_units)
        if (prpll_bounds(type, units * prpll_min_length, bpw).contains(p)) return true;
    return false;
}

inline bool prpll_tune_range(unsigned type, uint64_t length, uint64_t bits, uint64_t cap) {
    if (length > prpll_max_length || bits > cap) return false;
    const auto bounds = prpll_bounds(type, unsigned(length));
    return bounds.contains(bits) && bounds.contains(cap);
}

// Use mixed-width words for length-only tuning, below the arithmetic ceiling.
constexpr unsigned prpll_sample(unsigned n) { return 22 * n - 1; }

inline std::string prpll_fft_spec(unsigned type, unsigned w, unsigned m, unsigned h, unsigned variant) {
    if (!is_prpll_type(type)) return {};
    return (type == prpll_3161 ? "1:" : "4:") + std::to_string(w) + ":" +
           std::to_string(m) + ":" + std::to_string(h) + ":" + std::to_string(variant);
}

} // namespace ecm_stage1
