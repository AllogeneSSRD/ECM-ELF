#pragma once

#include "ecm/platform/logging.h"
#include "ecm/stage1/bounds.h"
#include "io/exponent_cache.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

namespace ecm_stage1 {
// Keep the cache and its status reporting independent of queue and checkpoint execution.
inline bool prepare_cached_scalar(mpz_t s, double b1, unsigned torsion = 1, const std::string& cache_dir = {}) {
    if (b1 < 2.0) {
        mpz_set_ui(s, torsion);
        return true;
    }
    const uint64_t limit64 = static_cast<uint64_t>(std::floor(b1 + 0.0001));
    if (limit64 < 2 || limit64 > ecm_stage1::max_b1) {
        return false;
    }
    // Repeated tasks may reuse a validated exponent from the on-disk cache.
    std::string status;
    if (!ecm_build_lcm_exponent_cached(s, limit64, torsion, cache_dir, &status)) {
        return false;
    }
    ecm_ts_fprintf(stdout, "stage1 exponent built: %s (torsion=%u)\n", status.c_str(), torsion);
    return true;
}
} // namespace ecm_stage1
