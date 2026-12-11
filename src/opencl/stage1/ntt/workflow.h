#pragma once

#include "common/stage1/execution.h"

namespace ecm_opencl_stage1 {
unsigned select_ntt_batch(ecm_opencl::ntt::Runtime&, const ecm_stage1::Stage1Request&, unsigned available);
ecm_stage1::ComputationResult run_ntt_stage1(const ecm_stage1::Stage1Request&,
    ecm_stage1::ExecutionOptions&, ecm_stage1_checkpoint::Context&);
}
