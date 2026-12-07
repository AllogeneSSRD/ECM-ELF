#pragma once

#include "launch.h"
#include "../../common/stage2/planning/preplan.h"
#include <map>

namespace ecm_stage2::preplan {

struct TierBounds {
    uint64_t b1 = 0, b2 = 0;
    double factor_bits = 0;
};

struct CpuAutoBounds {
    uint64_t minimum = 0, maximum = 0;
};

struct CpuAutoForecast {
    uint64_t b2 = 0;
    double expected_total = 0;
};

struct GwForecast {
    uint64_t effective_b2 = 0;
    double memory_mib = 0, eds_memory_mib = 0, seconds = 0, gw_seconds = 0, eds_seconds = 0;
    bool measured = false, gw_measured = false, eds_measured = false;
    std::string unavailable;
    double stage1_seconds = 0;
    const char* stage1_source = "unavailable";
    const char* backend = "gwpoly";
    CpuAutoForecast gw_auto, eds_auto;
};

struct CpuForecast {
    uint64_t memory_mib = 0, threads = 0;
    std::vector<GwForecast> rows;
};

CpuForecast forecast_gw(const LaunchConfig&, mpz_srcptr,
    unsigned exponent, const std::vector<TierBounds>&, CpuAutoBounds, const std::map<uint64_t,double>& stage1,
    uint64_t memory_mib, uint64_t threads,
    const std::filesystem::path& tune_file);
double edwards_stage1_seconds(const LaunchConfig&, const std::filesystem::path&,
    unsigned exponent, uint64_t b1);
int run(int argc,char** argv,GpuEntry);

} // namespace ecm_stage2::preplan
