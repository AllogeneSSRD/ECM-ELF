#pragma once

#include <numeric>
#include <optional>

namespace ecm_stage1 {

// At output zero the exact weighted envelope is maximal. Each short/long
// digit pair has factor 1 or 2 after removal of the weight.
constexpr std::optional<unsigned long long> weighted_coefficient_envelope(
        unsigned p, unsigned length, unsigned long long modulus, unsigned period_count) {
    using U = unsigned long long;
    if (!length || !period_count || !modulus || p / length > 31) return std::nullopt;
    const unsigned period = length / period_count;
    const unsigned wide = (p % length) / period_count;
    const unsigned has_wide = wide != 0;
    const auto step = U{1} << (p / length);
    const auto narrow_max = step - 1;
    const unsigned wide_pairs = has_wide +
        (2 * wide > period + 1 ? 2 * (2 * wide - period - 1) : 0);

    // Each digit-pair term fits in one word. Check its multiplicity before multiplying.
    auto remaining = modulus - 1;
    const auto fits = [&](U count, U value) {
        if (count && value > remaining / count) return false;
        remaining -= count * value;
        return true;
    };
    if (!fits(U(period_count) * (2 * period - 1),narrow_max * narrow_max) ||
        !fits(U(period_count) * (2 * wide - has_wide),2 * narrow_max * step) ||
        !fits(U(period_count) * wide_pairs,step * step))
        return std::nullopt;
    return modulus - 1 - remaining;
}

constexpr std::optional<unsigned long long> weighted_coefficient_bound(unsigned p, unsigned length,
                                                                    unsigned long long modulus) {
    return weighted_coefficient_envelope(p,length,modulus,std::gcd(p,length));
}

} // namespace ecm_stage1
