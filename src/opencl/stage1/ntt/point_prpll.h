// SPDX-License-Identifier: GPL-3.0-only
#pragma once

#include "opencl/ntt/mersenne.h"
#include <vector>

namespace ecm_opencl_stage1 {

class PrpllEdwardsPoint {
public:
    static std::unique_ptr<PrpllEdwardsPoint> create(ecm_opencl::ntt::Runtime&, ecm_opencl::ntt::MersennePlan&,
        const ecm_opencl::ntt::Buffer& canonical, unsigned entries, const std::vector<int16_t>& columns,
        bool fuse_doubling);
    ~PrpllEdwardsPoint();

    void restore(const ecm_opencl::ntt::Buffer& canonical);
    void export_point(const ecm_opencl::ntt::Buffer& canonical);
    void submit(unsigned first, unsigned count);
    bool fuses_doubling() const;

private:
    struct State;
    explicit PrpllEdwardsPoint(std::unique_ptr<State>);
    std::unique_ptr<State> state_;
};

} // namespace ecm_opencl_stage1
