#pragma once

#include "cuda/stage1/ntt/pm1.h"
#include "opencl/ntt/mersenne.h"

namespace ecm_opencl_stage1 {

class NttPm1 {
public:
    NttPm1(ecm_opencl::ntt::Runtime&, const ecm_opencl::ntt::MersenneOptions&);
    const ecm_opencl::ntt::MersenneShape& shape() const;
    void begin_guard();
    void check_guard();
    unsigned reserve_fold(unsigned count);
    unsigned prepare_powers(unsigned window);
    unsigned prepare_odd_powers(unsigned requested_window);
    void step(unsigned pattern, unsigned width);
    void square_n(unsigned count);
    void multiply_odd_power(unsigned index);
    void copy(unsigned out, unsigned input);
    void multiply(unsigned out, unsigned a, unsigned b);
    std::vector<uint32_t> read(unsigned);
    void write(unsigned slot, const std::vector<uint32_t>&);

private:
    ecm_opencl::ntt::MersenneView view(unsigned) const;
    ecm_opencl::ntt::Runtime& runtime_;
    ecm_opencl::ntt::MersennePlan field_;
    ecm_opencl::ntt::Buffer storage_;
    std::vector<ecm_opencl::ntt::Buffer> fold_slots_;
    std::vector<ecm_opencl::ntt::MersennePrepared> powers_;
    std::vector<ecm_opencl::ntt::MersennePrepared> odd_powers_;
    std::vector<ecm_opencl::ntt::Buffer> odd_slots_;
};

ecm_mersenne_ntt::Pm1Progress run_pm1(const ecm_stage1::Stage1Options&, unsigned p, uint64_t b1,
    const std::vector<uint32_t>& exponent, ecm_mersenne_ntt::Pm1Progress,
    const std::function<bool(const ecm_mersenne_ntt::Pm1Progress&)>& verified,
    const std::vector<uint32_t>* extension_base, const std::function<void(const std::string&)>& ready);

struct Pm1BatchPlan {
    unsigned batch = 1;
    unsigned available = 1;
    ecm_stage1::Stage1NttOptions ntt;
    std::function<bool(unsigned)> accepts;
    std::string selection;
};
Pm1BatchPlan select_opencl_pm1_batch(const ecm_stage1::Stage1Options&,
    const std::vector<unsigned>& exponents, uint64_t b1, bool select_type);

} // namespace ecm_opencl_stage1
