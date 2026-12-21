#pragma once

#include "ecm/stage1/task.h"
#include "opencl/ntt/mersenne.h"
#include <string>
#include <optional>

namespace ecm_opencl_stage1 {

enum class NttChain;

// Uses the production reader. Other tune.toml sections are left to their owners.
std::size_t count_ntt_tune_rows(const std::string& profile);

ecm_opencl::ntt::Options ntt_runtime_options(const ecm_stage1::Stage1Options&);
ecm_opencl::ntt::MersenneOptions select_ntt_plan(ecm_opencl::ntt::Runtime&,
    const ecm_stage1::Stage1Options&, unsigned exponent, unsigned curves, NttChain, unsigned entries,
    double b1, const std::vector<int16_t>& naf = {});
std::optional<ecm_opencl::ntt::MersenneOptions> cached_prp_plan(const ecm_opencl::ntt::Runtime&,
    const ecm_stage1::Stage1NttOptions&, unsigned exponent, unsigned type, unsigned limit = 1);
unsigned select_ntt_batch(ecm_opencl::ntt::Runtime&, const ecm_stage1::Stage1Options&,
    unsigned exponent, unsigned available, NttChain, unsigned entries, double b1, std::string* selection);
unsigned select_ntt_window(ecm_opencl::ntt::Runtime&, const ecm_stage1::Stage1Options&,
    unsigned exponent, unsigned available, double b1);
// A compact progress sink receives transient updates. Standard output keeps a short result per batch and search.
int tune_ntt(const ecm_stage1::Stage1Options&, double b1, const ecm_stage1::NttTuneGrid&,
    bool exhaustive, unsigned seconds, void (*compact_progress)(const std::string&) = nullptr);

} // namespace ecm_opencl_stage1
