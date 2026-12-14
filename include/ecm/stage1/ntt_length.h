#pragma once

#include <vector>
#include <string>

namespace ecm_stage1 {

inline constexpr unsigned stage1_ntt_max_curves = 512;
inline constexpr unsigned ntt_default_repeats = 2, ntt_max_repeats = 20;
inline constexpr unsigned naf_tune_span = 64, naf_tune_strata = 8;
inline constexpr unsigned stage1_ntt_min_exponent = 32;
inline constexpr unsigned stage1_ntt_max_exponent = 5242880;
inline constexpr unsigned stage1_ntt_max_length = 524288;
inline constexpr unsigned pm1_ntt_max_exponent = 20971520;
inline constexpr unsigned pm1_ntt_max_length = 1048576;
inline constexpr unsigned stage1_ntt_mixed_limit = 163840;
inline constexpr unsigned pm1_ntt_mixed_limit = 655360;
inline constexpr unsigned stage1_ntt_mixed_min = 2560;
inline constexpr unsigned stage1_ntt_cubic_min = 768;
inline constexpr unsigned stage1_ntt_cubic_block_limit = 3072;
inline constexpr unsigned stage1_ntt_cubic_max = 786432;

struct TuneRange {
    unsigned first = 0, last = 0;
    bool contains(unsigned n) const { return !first || (first <= n && n <= last); }
};

struct NttTuneGrid {
    TuneRange exp, length, naf;
    bool pm1 = false, exact_width = false;
    unsigned prpll_type = 0;
    std::vector<unsigned> types;
    TuneRange batch{1, stage1_ntt_max_curves};
    bool batch_explicit = false;
    unsigned find_percent = 0;
    std::string batch_policy;
    double penalty = -1, latency = -1; // Negative means inherit worker settings.
    bool force = false, reselect = false;
    unsigned group_ms = 100;
    unsigned coarse_repeats = ntt_default_repeats, fine_repeats = ntt_default_repeats;

    bool accepts_type(unsigned type) const {
        if (types.empty()) return true;
        for (unsigned selected : types)
            if (selected == type) return true;
        return false;
    }
};

constexpr bool stage1_ntt_power_of_two(unsigned n) {
    return n && !(n & (n - 1));
}

constexpr bool stage1_ntt_radix5(unsigned n) {
    return n >= 5 && n <= pm1_ntt_mixed_limit && n % 5 == 0 &&
           stage1_ntt_power_of_two(n / 5);
}

constexpr bool stage1_ntt_radix3(unsigned n) {
    return n >= stage1_ntt_cubic_min && n <= stage1_ntt_cubic_max && n % 3 == 0 &&
           stage1_ntt_power_of_two(n / 3);
}

constexpr unsigned stage1_ntt_cubic_twist(unsigned p, unsigned width) {
    // The inverse of the power-of-two width modulo 3 is its own residue.
    return (3 - (p % 3) * (width % 3) % 3) % 3;
}

// Older tune rows still use the full radix-5 shape definition.
constexpr bool stage1_ntt_supported_radix5(unsigned n) {
    return n >= stage1_ntt_mixed_min && stage1_ntt_radix5(n);
}

constexpr unsigned stage1_ntt_radix2_length(unsigned n) {
    return stage1_ntt_radix3(n) ? n / 3 :
           stage1_ntt_radix5(n) ? n / 5 : n;
}

constexpr unsigned stage1_ntt_length_log(unsigned n) {
    unsigned k = 0;
    for (; n > 1; n >>= 1) ++k;
    return k;
}

} // namespace ecm_stage1
