#pragma once
#include "ecm/stage1/task.h"
#include <functional>

namespace ecm_mersenne_ntt {
struct Plan;
inline constexpr unsigned pm1_max_graph_bits = 4;
inline constexpr unsigned pm1_grouped_graph_min_length = 16384;
inline constexpr unsigned pm1_scaled_min_digit_bits = 11;
inline constexpr unsigned pm1_wide_cubic_min_length = 393216;

// A chain may keep a transformed residue only between adjacent windows
// within a single call to advance_bits. Both ends must be ordinary residues.
struct Pm1Boundary {
    bool first = true;
    bool last = true;
};

// k includes the leading bit. Residues use ceil(p/32) little-endian words.
struct Pm1Progress {
    uint64_t k = 1;
    std::vector<uint32_t> residue;
    uint32_t errors = 0;
};

// The callback receives only verified endpoints. Return false to stop there.
Pm1Progress pm1_stage1(int device, unsigned p, const std::vector<uint32_t>& exponent,
                       Pm1Progress start, const ecm_stage1::Stage1NttOptions& options,
                       const std::function<bool(const Pm1Progress&)>& verified,
                       const std::vector<uint32_t>* extension_base = nullptr,
                       const std::function<void(const Plan&)>& ready = {});
}
