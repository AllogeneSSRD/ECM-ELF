#pragma once

#include "../../../common/curve/edwards.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ecm_cuda_stage1::edwards {

struct Batch {
    uint32_t count, done = 0;
    unsigned window = 6;
    unsigned original_window = 0; // Explicit request before a memory downgrade.
    int doubling = 4;
    ecm_edwards::Array state, factors;
    std::vector<uint64_t> sigmas;
    std::vector<int> hit;

    explicit Batch(uint32_t curves)
        : count(curves), state(size_t(curves) * 9), factors(curves), sigmas(curves), hit(curves, 0) {}

    bool degenerate(uint32_t lane) {
        // A valid curve has unit d. Inactive lanes use d=0 and an identity point.
        return !hit[lane] && !mpz_sgn(state[size_t(lane) * 9]);
    }
};

using ConstructionSink = std::function<bool(uint32_t, mpz_srcptr)>;
bool initialize(Batch& batch, mpz_srcptr n, std::string& error, const ConstructionSink& publish = {},
                unsigned workers = 1);

} // namespace ecm_cuda_stage1::edwards
