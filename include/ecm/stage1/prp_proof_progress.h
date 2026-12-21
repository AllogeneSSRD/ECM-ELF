// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>

namespace ecm_prpcf {
// Reading X_p, exact division and opening the device are fixed costs for a
// given plan. The base-3 power consumes the bits following the leading one.
struct PreparationCost {
    double fixed = 0, power = 0;
    double seconds(unsigned bits, uint64_t sample_bits, double scale) const {
        if (bits<2 || sample_bits<2 || power<=0 || fixed<0) return (fixed+power)*scale;
        return fixed + power * scale * (bits-1)/(sample_bits-1);
    }
};

inline double prp_cost(double p) { return p * std::log2(p) * std::log2(std::log2(p)); }

// The GUI can display an immediate event. Only complete, timestamped samples
// are eligible to drive the scheduler across process restarts.
struct ProofSample {
    unsigned done = 0, total = 0, p = 0, power = 0, batch = 0, factor_bits = 0;
    double elapsed = 0, eta = -1, prep = 0, fold = 0, test = 0, prep_eta = -1;
    uint64_t at = 0;
    int ran_chain = -1; // Older logs do not distinguish a cached endpoint.
    std::string phase, backend;

    bool parse(const char* line) {
        char stage[16]{}, device[16]{};
        unsigned long long stamp = 0;
        const int fields = std::sscanf(line, "prp_proof: phase=%15s done=%u/%u p=%u power=%u batch=%u "
            "elapsed=%lf ETA=%lf backend=%15s prep=%lf fold=%lf at=%llu factor_bits=%u test=%lf prep_eta=%lf chain=%d",
            stage, &done, &total, &p, &power, &batch, &elapsed, &eta, device, &prep, &fold, &stamp,
            &factor_bits, &test, &prep_eta, &ran_chain);
        if (fields < 8 || !total || done > total || p < 3 || p > INT32_MAX || !power || power > 10 ||
            !batch || batch > 512 || !std::isfinite(elapsed) || elapsed < 0 || !std::isfinite(eta) ||
            eta < -1 || eta > INT32_MAX || !std::isfinite(prep) || prep < 0 ||
            !std::isfinite(fold) || fold < 0 || fields==13 || factor_bits>p ||
            !std::isfinite(test) || test<0 || test>prep ||
            !std::isfinite(prep_eta) || prep_eta < -1 || prep_eta > INT32_MAX ||
            ran_chain < -1 || ran_chain > 1) return false;
        phase = stage;
        backend = device;
        at = fields >= 12 ? stamp : 0;
        return phase == "prepare" || phase == "fold" || phase == "verify" || phase == "complete";
    }
};
}
