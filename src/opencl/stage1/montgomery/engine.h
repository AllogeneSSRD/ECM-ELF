#pragma once

#include "plan.h"
#include "../../../common/stage1/execution.h"

namespace ecm_opencl_stage1::param3 {

// The task owns publication. Only completed runs expose classified endpoints.
int execute(ecm_stage1_checkpoint::Context& checkpoint, ecm_stage1::ComputationResult& result,
            mpz_srcptr modulus, mpz_srcptr scalar, uint32_t curves, uint32_t& sigma,
            unsigned long checkpoint_ms, float& elapsed_ms, int verbose, Operators operators);

} // namespace ecm_opencl_stage1::param3
