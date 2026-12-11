#pragma once

#include "opencl/ntt/mersenne.h"

namespace ecm_opencl_stage1 {

class PointTile {
public:
    static bool supports(const ecm_opencl::ntt::MersenneShape&);
    static std::unique_ptr<PointTile> create(ecm_opencl::ntt::Runtime&,
        const ecm_opencl::ntt::MersennePlan&, const ecm_opencl::ntt::MersenneOptions&, bool montgomery = false);
    ~PointTile();

    bool uses_warp() const;
    void set_columns(const std::vector<int16_t>&);
    void set_bits(const std::vector<ecm_opencl::ntt::Word>&, unsigned bit_count);
    void submit(const ecm_opencl::ntt::Buffer& state, unsigned bank, unsigned first, unsigned count);

private:
    struct State;
    explicit PointTile(std::unique_ptr<State>);
    std::unique_ptr<State> state_;
};

} // namespace ecm_opencl_stage1
