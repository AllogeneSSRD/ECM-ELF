#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace ecm_stage2::cpu_auto {

inline constexpr double kDefaultKneeTolerance = 0.02;
inline constexpr double kPrime95EdwardsStage1MulFactor = 10.975; // 21.95 FFTs / 2 FFTs per serial_mul

// Prime95-style memory-linked B2/B1 multiplier cap:
// Estimate how many gwnum temporaries fit in memory_mib, then cap at numvals * 100.
inline uint64_t memory_linked_b2_ratio_cap(uint64_t memory_mib, uint64_t modulus_bits,
                                           uint64_t hard_ratio_max) {
    if (!memory_mib || modulus_bits < 2) return hard_ratio_max;
    const uint64_t fft_doubles = std::max<uint64_t>(64, modulus_bits / 18 + 1);
    const uint64_t gwnum_bytes = std::max<uint64_t>(512, fft_doubles * 8 + 64);
    const uint64_t memory_bytes = memory_mib * 1048576ull;
    const uint64_t numvals = memory_bytes / gwnum_bytes;
    if (numvals >= hard_ratio_max / 100) return hard_ratio_max;
    return std::max<uint64_t>(100, numvals * 100);
}

// Conservative ranking multiplier for unmeasured cold-start extrapolation at very large B2/B1.
// Measured or tune-nearby-anchored candidates always return 1.0.
inline double cold_extrapolation_guard(uint64_t b1, uint64_t actual_b2, bool empirical) {
    if (empirical || b1 < 2 || actual_b2 <= b1) return 1.0;
    const double ratio = double(actual_b2) / double(b1);
    if (ratio <= 10000.0) return 1.0;
    const double decades = std::log10(ratio / 10000.0);
    return 1.0 + std::min(0.50, 0.15 * decades);
}

// Estimate CPU Edwards Stage 1 seconds per curve from a measured gwnum multiply cost
// (Prime95's 21.95 * B1 transforms = 10.975 * B1 serial_mul).
inline double gwnum_edwards_stage1_seconds(uint64_t b1, double serial_mul,
                                           double stream_mul, uint64_t threads) {
    if (b1 < 2 || !(serial_mul > 0) || !std::isfinite(serial_mul)) return 0.0;
    double mul = serial_mul;
    if (threads > 1) {
        if (stream_mul > 0 && std::isfinite(stream_mul))
            mul = std::min(serial_mul, stream_mul);
        else
            mul = serial_mul / double(threads);
    }
    const double seconds = kPrime95EdwardsStage1MulFactor * double(b1) * mul;
    return (seconds > 0 && std::isfinite(seconds)) ? seconds : 0.0;
}

// Select the smallest actual_b2 whose expected_total is within (1 + tolerance) of the minimum.
// Returns index into candidates, or candidates.size() if none have positive expected_total.
template <typename Candidate, typename ActualB2Fn, typename ExpectedTotalFn>
size_t select_knee_index(const std::vector<Candidate>& candidates,
                         ActualB2Fn actual_b2, ExpectedTotalFn expected_total,
                         double tolerance = kDefaultKneeTolerance) {
    double best_et = 0.0;
    size_t best_idx = candidates.size();
    for (size_t i = 0; i < candidates.size(); ++i) {
        const double et = expected_total(candidates[i]);
        if (!(et > 0) || !std::isfinite(et)) continue;
        if (best_idx == candidates.size() || et < best_et) {
            best_et = et;
            best_idx = i;
        }
    }
    if (best_idx == candidates.size() || !(tolerance > 0)) return best_idx;
    const double threshold = best_et * (1.0 + tolerance);
    size_t knee = best_idx;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const double et = expected_total(candidates[i]);
        if (!(et > 0) || !std::isfinite(et) || et > threshold) continue;
        const uint64_t b2_i = actual_b2(candidates[i]);
        const uint64_t b2_k = actual_b2(candidates[knee]);
        if (b2_i < b2_k || (b2_i == b2_k && et < expected_total(candidates[knee]))) {
            knee = i;
        }
    }
    return knee;
}

} // namespace ecm_stage2::cpu_auto
