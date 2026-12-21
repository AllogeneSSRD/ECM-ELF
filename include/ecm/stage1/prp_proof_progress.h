// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>

namespace ecm_prpcf {
// The GUI can display an immediate event. Only complete, timestamped samples
// are eligible to drive the scheduler across process restarts.
struct ProofSample {
    unsigned done = 0, total = 0, p = 0, power = 0, batch = 0;
    double elapsed = 0, eta = -1, prep = 0, fold = 0;
    uint64_t at = 0;
    std::string phase, backend;

    bool parse(const char* line) {
        char stage[16]{}, device[16]{};
        unsigned long long stamp = 0;
        const int fields = std::sscanf(line, "prp_proof: phase=%15s done=%u/%u p=%u power=%u batch=%u "
            "elapsed=%lf ETA=%lf backend=%15s prep=%lf fold=%lf at=%llu",
            stage, &done, &total, &p, &power, &batch, &elapsed, &eta, device, &prep, &fold, &stamp);
        if (fields < 8 || !total || done > total || p < 3 || p > INT32_MAX || !power || power > 10 ||
            !batch || batch > 512 || !std::isfinite(elapsed) || elapsed < 0 || !std::isfinite(eta) ||
            eta < -1 || eta > INT32_MAX || !std::isfinite(prep) || prep < 0 ||
            !std::isfinite(fold) || fold < 0) return false;
        phase = stage;
        backend = device;
        at = fields == 12 ? stamp : 0;
        return phase == "prepare" || phase == "fold" || phase == "verify" || phase == "complete";
    }
};
}
