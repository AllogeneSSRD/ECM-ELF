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
    uint32_t vendor() const { return vendor_; }
    bool prepare(const Plan& plan, int verbose);
    bool check_multiply(mpz_srcptr modulus, uint32_t np0);
    cgbn::opencl::context_t& context() { return context_; }
    size_t preferred_multiple() const { return preferred_multiple_; }
    cl_kernel kernel() const { return kernel_; }
private:
    cgbn::opencl::context_t context_{};
    int index_ = -1;
    bool profiling_ = false;
    uint32_t vendor_ = 0;
    size_t preferred_multiple_ = 1;
    cl_kernel kernel_ = nullptr;
    cl_kernel check_kernel_ = nullptr;
    EcmStage1KernelBuildPlan loaded_{};
    std::string root_;
    void release();
};
Program& worker_program();
} // namespace ecm_opencl_stage1::param3
