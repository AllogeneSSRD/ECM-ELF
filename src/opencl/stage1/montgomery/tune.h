#pragma once
#include "plan.h"
#include "ecm/stage1/task.h"

namespace ecm_opencl_stage1::param3 {
int tune(const ecm_stage1::Stage1Options&, const std::string& spec, unsigned bits, double b1);
// Production is read-only. The same resolved plan is used for preflight and execution.
bool prepare(const ecm_stage1::Stage1Options&, size_t bits, unsigned batch, double b1, Operators, Plan&);
} // namespace ecm_opencl_stage1::param3
