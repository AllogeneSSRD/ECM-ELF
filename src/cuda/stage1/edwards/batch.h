#pragma once
#include "../../../common/curve/edwards.h"
#include <vector>
namespace ed_gpu_driver {
using namespace ecm_edwards;
struct Batch {
    uint32_t count,done=0;
    unsigned window=6;
    unsigned original_window=0; // Explicit request before a memory downgrade.
    int doubling=4;
    Array state,factors;
    std::vector<uint64_t> sigmas;
    std::vector<int> hit;
    explicit Batch(uint32_t c):count(c),state(size_t(c)*9),factors(c),sigmas(c),hit(c,0){}

    bool degenerate(uint32_t lane) {
        // A valid curve has unit d. Inactive lanes use d=0 and an identity point.
        return !hit[lane] && !mpz_sgn(state[size_t(lane) * 9]);
    }
};
}
