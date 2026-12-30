#pragma once
#include "common/stage1/execution.h"
#include "common/stage1/ntt/pm1.h"

namespace ecm_cuda_stage1 {
ecm_stage1::ComputationResult run_ntt_stage1(const ecm_stage1::Stage1Request&, ecm_stage1::ExecutionOptions&,
                                             ecm_stage1_checkpoint::Context&);

ecm_mersenne_ntt::Pm1Progress run_pm1(const ecm_stage1::Stage1Options& options, unsigned p,
                                      const std::vector<uint32_t>& exponent, ecm_mersenne_ntt::Pm1Progress start,
                                      const std::function<bool(const ecm_mersenne_ntt::Pm1Progress&)>& verified,
                                      const std::vector<uint32_t>* extension_base,
                                      const std::function<void(const std::string&)>& ready);
} // namespace ecm_cuda_stage1
