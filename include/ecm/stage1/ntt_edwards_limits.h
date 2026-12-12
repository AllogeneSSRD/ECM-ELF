#pragma once

#include "ntt_coefficient_bound.h"
#include "ntt_sizes.h"
#include <algorithm>

namespace ecm_stage1 {

// Goldilocks weighted Edwards. A tier identifies arithmetic headroom,
// independently of the recipe that won the timing comparison.
inline constexpr unsigned long long goldilocks_order = 0xffffffff00000001ull;

struct EdwardsNttLimits {
    unsigned four, two, single;
};

// For p >= length the envelope with gcd=1 dominates every actual digit
// period and increases with p. It bounds the first failure from below.
// Check the remaining exponents exactly: the real envelope has isolated
// dips at short periods, so binary search on the real predicate is unsafe.
constexpr unsigned continuous_edwards_bits(unsigned length, unsigned cap, unsigned terms) {
    const auto modulus = (goldilocks_order - 1) / terms + 1;
    unsigned lo = length, hi = cap;
    while (lo < hi) {
        const auto mid = lo + (hi - lo + 1) / 2;
        if (weighted_coefficient_envelope(mid,length,modulus,1)) lo = mid;
        else hi = mid - 1;
    }
    while (lo < cap && weighted_coefficient_bound(lo+1,length,modulus)) ++lo;
    return lo;
}

constexpr EdwardsNttLimits edwards_ntt_limits(unsigned length) {
    const auto cap = ntt_max_exp(length,true,true);
    if (length < 64 || cap < length) return {0,0,cap};
    return {continuous_edwards_bits(length,cap,4),continuous_edwards_bits(length,cap,2),cap};
}

constexpr unsigned edwards_ntt_terms(unsigned p, unsigned length) {
    const auto bound = weighted_coefficient_bound(p,length,goldilocks_order);
    if (bound && *bound <= (goldilocks_order-1)/4) return 4;
    if (bound && *bound <= (goldilocks_order-1)/2) return 2;
    return 1;
}

// At an isolated exponent outside the continuous range the actual
// dispatch is legal only after an exact check. Keep that sample local.
constexpr unsigned edwards_tune_max_exp(unsigned p, unsigned length) {
    const auto limits = edwards_ntt_limits(length);
    if (!limits.two || p > limits.single) return limits.single;
    const auto terms = edwards_ntt_terms(p,length);
    if (terms == 4) return std::max(p,limits.four);
    if (terms == 2) return std::max(p,limits.two);
    return limits.single;
}

} // namespace ecm_stage1
