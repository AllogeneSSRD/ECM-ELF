// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace ecm_prpcf {
inline std::vector<unsigned> points(unsigned p, unsigned power) {
    std::vector<unsigned> result{0};
    for (unsigned span = p, j = 0; j < power; ++j) {
        span = (span+1)/2;
        const std::size_t count = result.size();
        for (size_t i = 0; i < count; ++i) result.push_back(result[i] + span);
    }
    result.front() = p;
    std::sort(result.begin(), result.end());
    if (result.back() != p || std::adjacent_find(result.begin(), result.end()) != result.end())
        throw std::invalid_argument("proof points overlap");
    return result;
}
} // namespace ecm_prpcf
