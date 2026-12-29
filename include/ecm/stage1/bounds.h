#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace ecm_stage1 {
// Prime95 P-1 Stage1 internal B1 upper bound: 2^53 (exact IEEE-754 double integer).
inline constexpr uint64_t max_b1 = 1ULL << 53; // 9,007,199,254,740,992

// Recommended chunk span when the user explicitly enables [stage1] pm1_b1_chunk_span.
inline constexpr uint64_t default_pm1_chunk_span = 2000000000ULL;

// Approximate bit length of lcm(1..B1) / lcm(1..completed), ~B1 / ln(2).
inline uint64_t estimated_lcm_bits(uint64_t span) {
    if (!span) return 1;
    const double est = 1.4426950408889634 * double(span) + 64.0;
    if (est >= double(std::numeric_limits<uint64_t>::max() / 2))
        return std::numeric_limits<uint64_t>::max() / 2;
    return uint64_t(std::ceil(est));
}

inline uint64_t estimated_lcm_final_bytes(uint64_t span) {
    return (estimated_lcm_bits(span) + 7ull) / 8ull;
}

// Conservative peak host-memory estimate for building one LCM interval into mpz_t:
// final mpz_t + product tree slots + GMP FFT multiply scratch + sieve base primes.
inline uint64_t estimated_lcm_build_peak_bytes(uint64_t b1, uint64_t completed, unsigned threads = 1) {
    const uint64_t span = b1 > completed ? (b1 - completed) : 0;
    const uint64_t final_bytes = estimated_lcm_final_bytes(span);
    const uint64_t root_bytes = uint64_t(std::sqrt(double(b1))) + 1024ull;
    const uint64_t worker_overhead = uint64_t(std::max(1u, threads)) * (16ull * 1024ull * 1024ull);
    // Product tree + final FFT multiply transiently needs ~3.5x-4.2x the final integer size.
    const uint64_t multiplier = threads > 1 ? 42ull : 38ull;
    if (final_bytes > (std::numeric_limits<uint64_t>::max() / multiplier))
        return std::numeric_limits<uint64_t>::max();
    const uint64_t core = (final_bytes * multiplier) / 10ull;
    return core + root_bytes + worker_overhead + (32ull * 1024ull * 1024ull);
}
} // namespace ecm_stage1
