#pragma once

#include <cstdint>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string>

namespace ecm_stage2 {

struct RunPlan {
    const char *backend = "", *curve = "", *memory_scope = "", *budget_label = "budget_mib";
    int device = -1;
    int eds_lanes = -1;
    unsigned threads = 0, carrier = 0;
    uint64_t sigma = 0, b1 = 0, b2_min = 0, requested_b2 = 0, b2 = 0;
    uint64_t d = 0, p = 0, eds_length = 0, giant_points = 0, arithmetic_bits = 0;
    uint64_t required_bytes = 0, budget_bytes = 0, free_bytes = 0;
    double stage1_seconds = 0, stage2_seconds = 0, stage2_guard = 0;
    double stage2_time_multiplier = 0;
    double ratio_min = 0, ratio_max = 0;
};

template<class Emit>
void report_run_plan(const RunPlan &plan,Emit emit) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "stage2_execution_plan: backend=" << plan.backend << " curve=" << plan.curve
        << " sigma=" << plan.sigma << " B1=" << plan.b1;
    if(plan.b2_min && plan.b2_min!=plan.b1)out << " B2min=" << plan.b2_min;
    if(plan.b2)out << " B2=" << plan.b2;
    if(plan.requested_b2 && plan.requested_b2!=plan.b2)out << " requested_B2=" << plan.requested_b2;
    if(plan.d)out << " D=" << plan.d;
    else out << " D=auto";
    if(plan.p)out << " P=" << plan.p;
    if(plan.eds_length)out << " L=" << plan.eds_length;
    if(plan.eds_lanes>=0)out << " lanes=" << plan.eds_lanes;
    if(plan.giant_points)out << " giant_points=" << plan.giant_points;
    if(plan.arithmetic_bits)out << " arithmetic_bits=" << plan.arithmetic_bits;
    if(plan.carrier)out << " carrier=" << plan.carrier;
    if(plan.device>=0)out << " device=" << plan.device;
    if(plan.threads)out << " threads=" << plan.threads;
    emit(out.str());

    if(plan.required_bytes || plan.budget_bytes || plan.free_bytes) {
        out.str("");
        out << "stage2_execution_memory: scope=" << plan.memory_scope << std::fixed << std::setprecision(2);
        constexpr double mib=1048576.;
        if(plan.required_bytes)out << " estimated_mib=" << plan.required_bytes/mib;
        if(plan.budget_bytes)out << ' ' << plan.budget_label << '=' << plan.budget_bytes/mib;
        if(plan.free_bytes)out << " free_mib=" << plan.free_bytes/mib;
        emit(out.str());
    }
    if(plan.stage1_seconds>0 || plan.stage2_seconds>0 || plan.stage2_time_multiplier>0) {
        out.str("");
        out << std::defaultfloat << std::setprecision(6) << "stage2_execution_estimate:";
        if(plan.stage1_seconds>0)out << " stage1_s_per_curve=" << plan.stage1_seconds;
        if(plan.stage2_seconds>0)out << " stage2_s_per_curve=" << plan.stage2_seconds;
        if(plan.stage2_time_multiplier>0)out << " adjustment_ratio=" << plan.stage2_time_multiplier;
        if(plan.stage1_seconds>0 && plan.stage2_seconds>0) {
            out << " runtime_ratio=" << plan.stage2_seconds/plan.stage1_seconds;
            if(plan.stage2_guard>0)out << " guarded_ratio=" << plan.stage2_guard/plan.stage1_seconds;
            if(plan.ratio_min>0)out << " ratio_min=" << plan.ratio_min;
            if(plan.ratio_max>0)out << " ratio_max=" << plan.ratio_max;
        }
        emit(out.str());
    }
}
} // namespace ecm_stage2
