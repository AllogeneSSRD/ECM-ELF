#pragma once
#include "pm1.h"

namespace ecm_mersenne_ntt {
inline constexpr unsigned pm1_prpll_3161 = 71, pm1_prpll_323161 = 74;
inline constexpr bool is_pm1_prpll(unsigned type) { return type==pm1_prpll_3161 || type==pm1_prpll_323161; }

unsigned pm1_prpll_length(int device,unsigned p,const ecm_stage1::Stage1NttOptions& options);
Pm1Progress pm1_prpll_stage1(int device,unsigned p,const std::vector<uint32_t>& exponent,
                            Pm1Progress start,const ecm_stage1::Stage1NttOptions& options,
                            const std::function<bool(const Pm1Progress&)>& verified,
                            const std::vector<uint32_t>* extension_base,
                            const std::function<void(const Plan&)>& ready);
}
