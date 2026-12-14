#pragma once

#include "plan.h"
#include <functional>
#include "../../../common/stage1/execution.h"

namespace ecm_opencl_stage1::param3 {

// Active time is the sum of enqueue-to-finish intervals, excluding readback,
// reporting and persistence. Each lane advances one ladder step per scalar bit.
inline double iterations_per_second(uint32_t curves, uint64_t steps, uint64_t active_ns) {
    return active_ns ? double(curves) * double(steps) * 1e9 / double(active_ns) : 0;
}

// Optional desktop policy. Portable/Android callers only need the ladder.
struct BatchRun {
    unsigned width = 0;
    unsigned repeats = 1; // Consecutive batches before consulting the selector again.
};
using BatchSelector = std::function<BatchRun(unsigned remaining, unsigned restored, Plan&)>;
struct Trial {
    std::vector<uint32_t> rows;
    uint64_t active_ns = 0;
    uint64_t wall_ns = 0;
};

// The task owns publication. Only completed runs expose classified endpoints.
int execute(ecm_stage1_checkpoint::Context& checkpoint, ecm_stage1::ComputationResult& result,
            mpz_srcptr modulus, mpz_srcptr scalar, uint32_t curves, uint32_t& sigma,
            unsigned long checkpoint_ms, float& elapsed_ms, int verbose, Operators operators,
            const Plan* selected = nullptr, Trial* trial = nullptr, const BatchSelector& select = {});

} // namespace ecm_opencl_stage1::param3
