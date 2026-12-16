#pragma once
#include "pm1.h"
#include "pm1_probe.h"
#include <filesystem>

namespace ecm_mersenne_ntt {
inline constexpr unsigned pm1_prpll_3161 = 71, pm1_prpll_323161 = 74;
inline constexpr bool is_pm1_prpll(unsigned type) { return type==pm1_prpll_3161 || type==pm1_prpll_323161; }

struct PrpllCandidate {
    unsigned p, type, length, bpw, max_exp;
    size_t buffer_bytes;
    size_t shared_bytes;
    std::string id, fft;
    std::string uses;
    std::filesystem::path directory;
};

std::filesystem::path edwards_prpll_plan(int device, unsigned p, const ecm_stage1::Stage1NttOptions&,
                                         PrpllCandidate&);
PrpllCandidate pm1_prpll_plan(int device, unsigned p, const ecm_stage1::Stage1NttOptions&);
Run pm1_prpll_probe(int device, unsigned p, const ecm_stage1::Stage1NttOptions&, Plan&, const Pm1Probe&, unsigned lane,
                    std::vector<uint32_t>* reference);

Pm1Progress pm1_prpll_stage1(int device,unsigned p,const std::vector<uint32_t>& exponent,
                            Pm1Progress start,const ecm_stage1::Stage1NttOptions& options,
                            const std::function<bool(const Pm1Progress&)>& verified,
                            const std::vector<uint32_t>* extension_base,
                            const std::function<void(const Plan&)>& ready);
}
