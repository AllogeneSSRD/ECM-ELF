#pragma once

#include "ecm/stage1/task.h"
#include <functional>
#include <string>
#include <vector>

namespace ecm_mersenne_ntt {

struct Plan;
struct Run;
struct BatchMemory {
    size_t per_curve_bytes = 0;
    size_t device_budget_bytes = 0;
    unsigned configured_mib = 0;
    unsigned naf_budget_mb = 0;
    unsigned max_curves = 0;
};
std::string tune_shape_descriptor(const Plan& plan);
std::string ntt_pipeline(const Plan& plan);
std::string ntt_uses_suffix(const Plan& plan);
std::string ntt_dataflow_suffix(const Plan& plan, bool diagnostics);
struct Pm1BatchPlan {
    unsigned batch = 1;
    unsigned available = 1;
    ecm_stage1::Stage1NttOptions ntt;
    std::function<bool(unsigned)> accepts;
    std::string selection;
};
Pm1BatchPlan select_pm1_batch(int device, const std::vector<unsigned>& exponents,
                              const ecm_stage1::Stage1NttOptions&, bool select_tuned_type, bool report_selection = true);

int tune_command(const ecm_stage1::Stage1Options&, double b1, const ecm_stage1::NttTuneGrid&, bool exhaustive, unsigned seconds);
bool stage1_ntt_supports_edwards(unsigned p, const ecm_stage1::Stage1NttOptions&);
ecm_stage1::Stage1NttOptions select_tuned_plan(const ecm_stage1::Stage1Request&, unsigned p,
                                             unsigned curves, const ecm_stage1::Stage1NttOptions&,
                                             unsigned naf_window, bool require_capacity, BatchMemory&,
                                             unsigned preferred_batch = 0,
                                             const std::vector<int16_t>* resume_naf = nullptr);
bool reuse_tuned_plan(const ecm_stage1::Stage1Request&, unsigned p, unsigned batch, unsigned window,
                      const ecm_stage1::Stage1NttOptions&, BatchMemory&);
ecm_stage1::Stage1NttOptions select_edwards_prpll_plan(int device, unsigned p, unsigned window, unsigned batch,
                                                       const ecm_stage1::Stage1NttOptions&, size_t naf_budget = 0);
unsigned edwards_prpll_capacity(int device, unsigned p, unsigned window, size_t columns, size_t naf_budget,
                               size_t device_budget, const ecm_stage1::Stage1NttOptions&);
unsigned production_window(const ecm_stage1::Stage1Request&, unsigned p, bool fixed_batch);
bool production_batch_fits(const ecm_stage1::Stage1Request&, unsigned p, unsigned window);
unsigned select_production_batch(const ecm_stage1::Stage1Request&, unsigned remaining);
void record_production_sample(const ecm_stage1::Stage1Request&, const Plan&, const Run&,
                              unsigned valid, unsigned batch, double compute_seconds);

} // namespace ecm_mersenne_ntt
