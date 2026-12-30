#pragma once
#include "common/stage1/ntt/pm1.h"
#include <functional>

namespace ecm_mersenne_ntt {
struct Plan;
inline constexpr unsigned pm1_grouped_graph_min_length = 4096;
inline constexpr unsigned pm1_scaled_min_digit_bits = 11;
inline constexpr unsigned pm1_wide_cubic_min_length = 393216;

// The callback receives only verified endpoints. Return false to stop there.
Pm1Progress pm1_stage1(int device, unsigned p, const std::vector<uint32_t>& exponent, Pm1Progress start,
                       const ecm_stage1::Stage1NttOptions& options,
                       const std::function<bool(const Pm1Progress&)>& verified,
                       const std::vector<uint32_t>* extension_base = nullptr,
                       const std::function<void(const Plan&)>& ready = {});
} // namespace ecm_mersenne_ntt
