#pragma once
// Internal to native OpenCL operators. Do not expose these handles to task/planner APIs.
#ifndef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#endif
#include <CL/cl.h>
#include "runtime.h"
namespace ecm_opencl::ntt {
struct NativeAccess {
    static cl_context context(const Runtime &);
    static cl_command_queue queue(const Runtime &);
    static cl_device_id device(const Runtime &);
    static bool supports_warp32(const Runtime &);
    static cl_mem memory(const Buffer &);
    static bool same_owner(const Buffer &, const Buffer &);
    static void span(const Runtime &, const Buffer &, std::size_t words, std::size_t offset);
    static std::shared_ptr<void> reserve(const Runtime &, std::size_t bytes);
    static std::string resource_root(const Runtime &);
    // Returns a retained program. Each caller still creates private mutable
    // kernels; a cache hit must never share clSetKernelArg state between plans.
    static cl_program program(const Runtime &,const std::string &source,const std::string &options);
    // Enqueue on the plan's in-order queue. The caller retains workspace and
    // synchronizes at its operator boundary.
    static void forward(Plan &, const Buffer &, std::size_t batch, unsigned skipped_layers = 0);
    static void inverse(Plan &, const Buffer &, std::size_t batch,
                        const Buffer *product = nullptr);
    static void bind_roots(const Plan &, cl_kernel, cl_uint first_arg);
    static Word inverse_scale(const Plan &);
};
} // namespace ecm_opencl::ntt
