#pragma once

#include "ladder.h"

namespace ecm_mersenne_ntt {

struct BatchMemory;
BatchMemory edwards_crt_capacity(int device, unsigned p, unsigned window, unsigned naf_budget_mb,
                                 const ecm_stage1::Stage1NttOptions&);
Run edwards_crt_naf(int device, unsigned p, unsigned curves, const std::vector<uint32_t>& initial,
                    const EdwardsNaf&, const ecm_stage1::Stage1NttOptions&, const Control&, unsigned samples = 1);

} // namespace ecm_mersenne_ntt
