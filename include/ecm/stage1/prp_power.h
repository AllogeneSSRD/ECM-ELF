// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <stdexcept>
#include <string_view>

namespace ecm_prpcf {

// Prime95 commonb.c, best_power with HASHSIZE=64. Keep proof enabled
// below Prime95's 105000 cutoff, subject to distinct proof points.
constexpr unsigned default_power(unsigned p) {
    return p > 106500000 ? 10 : p > 26600000 ? 9 : p > 6700000 ? 8 :
           p > 1700000 ? 7 : p > 420000 ? 6 : 5;
}

inline void validate_power(std::string_view value) {
    if (value == "auto" || value == "10" ||
        (value.size() == 1 && value[0] >= '1' && value[0] <= '9') ||
        (value.size() == 2 && (value[0] == '+' || value[0] == '-') &&
         value[1] >= '0' && value[1] <= '9')) return;
    throw std::invalid_argument("PRP proof power must be auto, 1..10 or a signed offset (+0..+9, -0..-9)");
}

inline unsigned proof_power(unsigned p, std::string_view value, bool queue = false) {
    validate_power(value);
    const bool relative = value.front() == '+' || value.front() == '-';
    const bool fixed = value != "auto" && !relative;
    unsigned requested = default_power(p);
    if (relative) {
        const int adjusted = int(requested) + (value.front() == '-' ? -1 : 1) * (value[1] - '0');
        requested = adjusted < 1 ? 1u : adjusted > 10 ? 10u : unsigned(adjusted);
    } else if (fixed) {
        requested = value == "10" ? 10u : unsigned(value[0] - '0');
    }

    // The last midpoint is the sum of the successively halved spans.
    // Each added point must precede the endpoint even on tiny test inputs.
    unsigned span = p, last = 0;
    for (unsigned level = 0; level < requested; ++level) {
        span = span / 2 + span % 2;
        if (span >= p - last) {
            if (fixed && !queue) throw std::invalid_argument("proof points overlap");
            return level;
        }
        last += span;
    }
    return requested;
}
}
