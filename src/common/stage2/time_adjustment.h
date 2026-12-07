#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace ecm_stage2 {

inline double stage2_time_multiplier(double configured, double learned, bool measured) {
    return learned > 0 ? (measured ? 1. : learned) : configured;
}

// Worker-local calibration against an unadjusted forecast. Only timings
// from the same admitted plan form a sample set.
class Stage2TimeAdjustment {
public:
    double multiplier() const { return learned; }

    bool observe(const std::string& plan, double actual, double forecast,
                 uint64_t min_repeats, double tolerance) {
        if (!(actual > 0 && forecast > 0) || !std::isfinite(actual) || !std::isfinite(forecast))
            return false;
        const double ratio = actual/forecast;
        if (!std::isfinite(ratio)) return false;
        if (plan != identity) {
            identity = plan;
            count = 0;
            mean = sum_squared_error = 0;
        }
        ++count;
        const double delta = ratio-mean;
        mean += delta/count;
        sum_squared_error += delta*(ratio-mean);
        if (count < std::max<uint64_t>(2,min_repeats) ||
            std::sqrt(std::max(0.,sum_squared_error)/(count-1)) > tolerance*mean)
            return false;
        const double next = std::clamp(mean,1./3.,3.);
        if (learned > 0 && std::abs(next-learned) <= tolerance*learned) return false;
        learned = next;
        return true;
    }

private:
    std::string identity;
    uint64_t count = 0;
    double mean = 0, sum_squared_error = 0, learned = 0;
};

} // namespace ecm_stage2
