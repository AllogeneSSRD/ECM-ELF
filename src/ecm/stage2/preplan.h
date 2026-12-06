#pragma once

#include "launch.h"
#include "../../common/stage2/planning/preplan.h"

namespace ecm_stage2::preplan {

struct GwForecast {
    uint64_t effective_b2 = 0;
    double memory_mib = 0, seconds = 0;
    std::string unavailable;
};

std::vector<GwForecast> forecast_gw(const LaunchConfig&, mpz_srcptr, const std::string& hex,
    unsigned exponent, const std::vector<StandardBounds>&, uint64_t memory_mib, uint64_t threads,
    const std::filesystem::path& tune_file);
int run(int argc,char** argv,GpuEntry);

} // namespace ecm_stage2::preplan
