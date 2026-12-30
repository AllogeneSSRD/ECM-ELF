#pragma once

#include "ecm/stage1/task.h"
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ecm_mersenne_ntt {
inline constexpr unsigned pm1_max_graph_bits = 4;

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

struct Pm1BatchPlan {
    unsigned batch = 1;
    unsigned available = 1;
    ecm_stage1::Stage1NttOptions ntt;
    std::function<bool(unsigned)> accepts;
    std::string selection;
};
} // namespace ecm_mersenne_ntt
