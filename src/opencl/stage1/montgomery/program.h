#pragma once
#include "plan.h"
#include "../../runtime/cgbn_opencl.h"

namespace ecm_opencl_stage1::param3 {

// One mutable kernel per worker. No kernel arguments are shared between threads.
class Program {
public:
    Program() = default;
    ~Program();
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;

    bool select(int index, size_t bits, Operators ops, Plan& plan);
    bool prepare(const Plan& plan, int verbose);
    cgbn::opencl::context_t& context() { return context_; }
    cl_kernel kernel() const { return kernel_; }
private:
    cgbn::opencl::context_t context_{};
    int index_ = -1;
    uint32_t vendor_ = 0;
    cl_kernel kernel_ = nullptr;
    EcmStage1KernelBuildPlan loaded_{};
    std::string root_;
    void release();
};
} // namespace ecm_opencl_stage1::param3
