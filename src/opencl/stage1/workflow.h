#pragma once

#include "common/stage1/execution.h"

namespace ecm_opencl_stage1 {
inline constexpr unsigned edwards_max_bits = 1024;

// These backends own checkpoint safe points. The task publishes final files.
ecm_stage1::ComputationResult run_edwards_stage1(const ecm_stage1::Stage1Request&,
                                                 ecm_stage1::ExecutionOptions&,
                                                 ecm_stage1_checkpoint::Context&);
ecm_stage1::ComputationResult run_mont_stage1(const ecm_stage1::Stage1Request&,
                                              ecm_stage1::ExecutionOptions&,
                                              ecm_stage1_checkpoint::Context&);
} // namespace ecm_opencl_stage1
