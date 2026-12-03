#pragma once

#include "../../../common/stage1/execution.h"

namespace ecm_xdna_stage1 {
inline constexpr unsigned max_bits = 2048;
inline constexpr unsigned default_curves = 32 * 32;

ecm_stage1::ComputationResult run_param3(const ecm_stage1::Stage1Request&,
    ecm_stage1::ExecutionOptions&, ecm_stage1_checkpoint::Context&);
}
