#pragma once

#include "../../arithmetic/path_registry.h"

namespace ecm_opencl_stage1::param3 {

// Borrowed names are consumed synchronously. A resolved plan only refers to static descriptors.
struct Operators {
    const char *mul = nullptr, *sqr = nullptr, *add = nullptr, *sub = nullptr, *short_mul = nullptr;
};

struct Request {
    size_t modulus_bits;
    Operators operators;
    uint32_t os, vendor;
    uint32_t tpi = 8;
    bool local = false;
    int work_group = 0;
    int normalize = -1;
    int fused_unroll = 2;
};

struct Plan {
    EcmStage1KernelBuildPlan build{};
    double ns_per_step = 0; // Optional same-device estimate for the first dispatch only.
    const char* entry() const { return build.local ? "kernel_double_add_local" : "kernel_double_add"; }
    size_t global_size(uint32_t curves, size_t preferred_multiple = 1) const;
    size_t group_size() const;
};

// No OpenCL context or process configuration required. Used by preflight and execution.
bool resolve(const Request& request, Plan& plan, std::string& error);
bool valid_tpi(uint32_t limbs, uint32_t tpi);

} // namespace ecm_opencl_stage1::param3
