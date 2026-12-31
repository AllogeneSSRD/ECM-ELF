#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace ecm_pm1_stage2 {

struct PolyDEntry {
    int32_t d;
    int32_t numrels;
    int32_t first_missing_prime;
    int32_t second_missing_prime;
};

// Exact Prime95 poly_D_data table (ecm.cpp) so checkpoints written by ECM-ELF
// are 100% resumable by Prime95 and vice versa.
inline constexpr std::array<PolyDEntry, 88> kPolyDTable{{
    {2 * 3 * 5, 4, 7, 11},                                                                // 30, 4
    {2 * 3 * 7, 6, 5, 11},                                                                // 42, 6
    {2 * 3 * 9, 9, 5, 7},                                                                 // 54, 9
    {2 * 3 * 11, 10, 5, 7},                                                               // 66, 10
    {2 * 3 * 5 * 3, 12, 7, 11},                                                           // 90, 12
    {2 * 3 * 17, 16, 5, 7},                                                               // 102, 16
    {2 * 3 * 7 * 3, 18, 5, 11},                                                           // 126, 18
    {2 * 3 * 5 * 5, 20, 7, 11},                                                           // 150, 20
    {2 * 3 * 5 * 7, 24, 11, 13},                                                          // 210, 24
    {2 * 3 * 5 * 9, 36, 7, 11},                                                           // 270, 36
    {2 * 3 * 5 * 11, 40, 7, 13},                                                          // 330, 40
    {2 * 3 * 5 * 13, 48, 7, 11},                                                          // 390, 48
    {2 * 3 * 7 * 11, 60, 5, 13},                                                          // 462, 60
    {2 * 3 * 5 * 17, 64, 7, 11},                                                          // 510, 64
    {2 * 3 * 5 * 7 * 3, 72, 11, 13},                                                      // 630, 72
    {2 * 3 * 7 * 17, 96, 5, 11},                                                          // 714, 96
    {2 * 3 * 7 * 19, 108, 5, 11},                                                         // 798, 108
    {2 * 3 * 5 * 7 * 5, 120, 11, 13},                                                     // 1050, 120
    {2 * 3 * 5 * 7 * 7, 168, 11, 13},                                                     // 1470, 168
    {2 * 3 * 5 * 11 * 5, 200, 7, 13},                                                     // 1650, 200
    {2 * 3 * 5 * 7 * 9, 216, 11, 13},                                                     // 1890, 216
    {2 * 3 * 5 * 7 * 11, 240, 13, 17},                                                    // 2310, 240
    {2 * 3 * 5 * 7 * 13, 288, 11, 17},                                                    // 2730, 288
    {2 * 3 * 5 * 7 * 15, 360, 11, 13},                                                    // 3150, 360
    {2 * 3 * 5 * 7 * 17, 384, 11, 13},                                                    // 3570, 384
    {2 * 3 * 5 * 7 * 19, 432, 11, 13},                                                    // 3990, 432
    {2 * 3 * 5 * 11 * 13, 480, 7, 17},                                                    // 4290, 480
    {2 * 3 * 5 * 11 * 15, 600, 7, 13},                                                    // 4950, 600
    {2 * 3 * 5 * 11 * 17, 640, 7, 13},                                                    // 5610, 640
    {2 * 3 * 5 * 7 * 11 * 3, 720, 13, 17},                                                // 6930, 720
    {2 * 3 * 5 * 7 * 13 * 3, 864, 11, 17},                                                // 8190, 864
    {2 * 3 * 7 * 11 * 19, 1080, 5, 13},                                                   // 8778, 1080
    {2 * 3 * 5 * 7 * 11 * 5, 1200, 13, 17},                                               // 11550, 1200
    {2 * 3 * 5 * 7 * 13 * 5, 1440, 11, 17},                                               // 13650, 1440
    {2 * 3 * 5 * 7 * 11 * 7, 1680, 13, 17},                                               // 16170, 1680
    {2 * 3 * 5 * 7 * 13 * 7, 2016, 11, 17},                                               // 19110, 2016
    {2 * 3 * 5 * 7 * 11 * 9, 2160, 13, 17},                                               // 20790, 2160
    {2 * 3 * 5 * 11 * 13 * 5, 2400, 7, 17},                                               // 21450, 2400
    {2 * 3 * 5 * 7 * 13 * 9, 2592, 11, 17},                                               // 24570, 2592
    {2 * 3 * 5 * 7 * 11 * 11, 2640, 13, 17},                                              // 25410, 2640
    {2 * 3 * 5 * 7 * 11 * 13, 2880, 17, 19},                                              // 30030, 2880
    {2 * 3 * 5 * 7 * 11 * 15, 3600, 13, 17},                                              // 34650, 3600
    {2 * 3 * 5 * 7 * 13 * 13, 3744, 11, 17},                                              // 35490, 3744
    {2 * 3 * 5 * 7 * 11 * 19, 4320, 13, 17},                                              // 43890, 4320
    {2 * 3 * 5 * 7 * 13 * 19, 5184, 11, 17},                                              // 51870, 5184
    {2 * 3 * 5 * 11 * 13 * 13, 6240, 7, 17},                                              // 55770, 6240
    {2 * 3 * 5 * 11 * 13 * 15, 7200, 7, 17},                                              // 64350, 7200
    {2 * 3 * 5 * 7 * 11 * 13 * 3, 8640, 17, 19},                                          // 90090, 8640
    {2 * 3 * 5 * 7 * 11 * 13 * 5, 14400, 17, 19},                                         // 150150, 14400
    {2 * 3 * 5 * 7 * 11 * 13 * 7, 20160, 17, 19},                                         // 210210, 20160
    {2 * 3 * 5 * 7 * 11 * 13 * 9, 25920, 17, 19},                                         // 270270, 25920
    {2 * 3 * 5 * 7 * 11 * 13 * 11, 31680, 17, 19},                                        // 330330, 31680
    {2 * 3 * 5 * 7 * 11 * 13 * 13, 37440, 17, 19},                                        // 390390, 37440
    {2 * 3 * 5 * 7 * 11 * 13 * 15, 43200, 17, 19},                                        // 450450, 43200
    {2 * 3 * 5 * 7 * 11 * 13 * 17, 46080, 19, 23},                                        // 510510, 46080
    {2 * 3 * 5 * 7 * 11 * 13 * 19, 51840, 17, 23},                                        // 570570, 51840
    {2 * 3 * 5 * 7 * 11 * 13 * 21, 60480, 17, 19},                                        // 630630, 60480
    {2 * 3 * 5 * 7 * 11 * 13 * 23, 63360, 17, 19},                                        // 690690, 63360
    {2 * 3 * 5 * 7 * 11 * 13 * 25, 72000, 17, 19},                                        // 750750, 72000
    {2 * 3 * 5 * 7 * 11 * 13 * 27, 77760, 17, 19},                                        // 810810, 77760
    {2 * 3 * 5 * 7 * 11 * 13 * 29, 80640, 17, 19},                                        // 870870, 80640
    {2 * 3 * 5 * 7 * 11 * 13 * 31, 86400, 17, 19},                                        // 930930, 86400
    {2 * 3 * 5 * 7 * 11 * 13 * 37, 103680, 17, 19},                                       // 1111110, 103680
    {2 * 3 * 5 * 7 * 11 * 13 * 41, 115200, 17, 19},                                       // 1231230, 115200
    {2 * 3 * 5 * 7 * 11 * 13 * 43, 120960, 17, 19},                                       // 1291290, 120960
    {2 * 3 * 5 * 7 * 11 * 13 * 47, 132480, 17, 19},                                       // 1411410, 132480
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 3, 138240, 19, 23},                                   // 1531530, 138240
    {2 * 3 * 5 * 7 * 11 * 13 * 53, 149760, 17, 19},                                       // 1591590, 149760
    {2 * 3 * 5 * 7 * 11 * 13 * 59, 167040, 17, 19},                                       // 1771770, 167040
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 5, 230400, 19, 23},                                   // 2552550, 230400
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 7, 322560, 19, 23},                                   // 3573570, 322560
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 9, 414720, 19, 23},                                   // 4594590, 414720
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 11, 506880, 19, 23},                                  // 5615610, 506880
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 13, 599040, 19, 23},                                  // 6636630, 599040
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 15, 691200, 19, 23},                                  // 7657650, 691200
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 17, 783360, 19, 23},                                  // 8678670, 783360
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 19, 829440, 23, 29},                                  // 9699690, 829440
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 25, 1152000, 19, 23},                                 // 12762750, 1152000
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 35, 1612800, 19, 23},                                 // 17867850, 1612800
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 45, 2073600, 19, 23},                                 // 22972950, 2073600
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 3, 2488320, 23, 29},                             // 29099070, 2488320
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 5, 4147200, 23, 29},                             // 48498450, 4147200
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 7, 5806080, 23, 29},                             // 67897830, 5806080
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 9, 7464960, 23, 29},                             // 87297210, 7464960
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 11, 9123840, 23, 29},                            // 106696590, 9123840
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 13, 10782720, 23, 29},                           // 126095970, 10782720
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 15, 12441600, 23, 29},                           // 145495350, 12441600
    {2 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 17, 14100480, 23, 29},                           // 164894730, 14100480
}};

inline const PolyDEntry* find_poly_d(int32_t d) noexcept {
    for (const auto& entry : kPolyDTable)
        if (entry.d == d) return &entry;
    return nullptr;
}

inline int32_t first_missing_prime_for_d(int32_t d) noexcept {
    if (const auto* e = find_poly_d(d)) return e->first_missing_prime;
    static constexpr int32_t primes[] = {5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (int32_t p : primes)
        if (d % p != 0) return p;
    return 41;
}

inline uint64_t round_up_multiple(uint64_t v, uint64_t step) noexcept {
    return step ? ((v + step - 1) / step) * step : v;
}

inline uint64_t round_down_multiple(uint64_t v, uint64_t step) noexcept {
    return step ? (v / step) * step : v;
}

inline uint64_t div_ceil_u64(uint64_t a, uint64_t b) noexcept {
    return b ? (a + b - 1) / b : 0;
}

struct RelocatedRange {
    uint64_t b2_start = 0;
    uint64_t b2_end = 0;
    uint64_t num_d_sections = 0;
    uint64_t num_polyevals = 0;
};

// Aligns [c_start, c_end] to multiples of D and applies Prime95's small-prime
// relocation (moving primes below B2_end/first_missing_prime into the range).
// When gap_end > 0 (resuming/replanning mid-Stage2), relocation cannot skip
// past gap_end and B2_start is not iteratively raised on free B2 extensions.
inline RelocatedRange compute_relocated_range(uint64_t c_start, uint64_t c_end, uint64_t gap_end,
                                              int32_t d, int32_t first_missing_prime,
                                              uint64_t num_points) noexcept {
    RelocatedRange r{};
    if (d <= 0 || num_points == 0 || c_end <= c_start) return r;
    const uint64_t D = static_cast<uint64_t>(d);
    const uint64_t q = static_cast<uint64_t>(std::max<int32_t>(first_missing_prime, 2));
    uint64_t b2_end = round_up_multiple(c_end, D);
    uint64_t b2_start = b2_end / q;
    if (b2_start < c_start) b2_start = c_start;
    if (gap_end && b2_start < gap_end) b2_start = gap_end;
    b2_start = round_down_multiple(b2_start, D);
    if (b2_end <= b2_start) b2_end = b2_start + D;
    uint64_t sections = (b2_end - b2_start) / D;
    const uint64_t evals = std::max<uint64_t>(1, div_ceil_u64(sections, num_points));
    sections = evals * num_points;
    if (gap_end == 0) {
        for (;;) {
            const uint64_t eff_end = b2_start + sections * D;
            const uint64_t raised = round_down_multiple(eff_end / q, D);
            if (b2_start >= raised) break;
            b2_start = raised;
        }
    }
    r.b2_start = b2_start;
    r.num_d_sections = sections;
    r.b2_end = b2_start + sections * D;
    r.num_polyevals = evals;
    return r;
}

// Relative Stage2 polymult cost model in equivalent stage-1 transforms
// (mirrored from Prime95 ecm.cpp:pm1_stage2_cost + estimate_polymult_cost).
inline double estimate_pm1_polymult_cost(int32_t d, uint64_t poly1_size, uint64_t poly2_size,
                                         uint64_t b2_start, uint64_t num_d_sections,
                                         uint64_t num_polyevals, uint64_t fft_length,
                                         uint64_t base_fft_length, double mem_used_by_polymult,
                                         unsigned threads, double l2_cache_bytes) noexcept {
    if (d <= 0 || poly1_size == 0 || poly2_size <= 2 * poly1_size || !base_fft_length) return -1.0;
    const double n1 = static_cast<double>(poly1_size);
    const double n2 = static_cast<double>(poly2_size);
    double pm_cost = 2.145 + 0.58 * std::log2(std::max(1.0, n2 / 105.0));
    const double mem_per_thread = mem_used_by_polymult / static_cast<double>(std::max(1u, threads));
    if (l2_cache_bytes > 0.0) {
        if (mem_per_thread >= 8.0 * l2_cache_bytes)
            pm_cost *= 2.05;
        else if (mem_per_thread > l2_cache_bytes)
            pm_cost *= 1.0 + 1.05 * (mem_per_thread / l2_cache_bytes - 1.0) / 7.0;
    }

    double init_tr = 4.0 + 8.0; // V + V2..V6
    init_tr += (static_cast<double>(d) / 24.0) * 4.0;
    init_tr += n1 * 2.0;
    init_tr += std::log2(std::max(2.0, n1)) * n1 * 2.0;
    init_tr += std::log2(std::max(2.0, static_cast<double>(d) * 0.5)) * 6.0 + 4.0;
    init_tr += std::log2(std::max(2.0, n1 * n1 * 0.5)) * 3.0;
    init_tr += n1 * 7.0;
    init_tr += std::log2(std::max(2.0, static_cast<double>(b2_start) / (static_cast<double>(d) * 0.5))) * 3.0;
    init_tr += std::log2(std::max(2.0, n1 * 2.0)) * 3.0 + 2.0;

    const double init_pm = std::log2(std::max(2.0, n1)) * n1 * pm_cost;
    const double main_tr = static_cast<double>(num_d_sections) * 8.0; // poly2 diff (4) + unfft/gg (4)
    const double main_pm = static_cast<double>(num_polyevals) * (n1 + n2) * pm_cost;

    double cost = (init_tr + main_tr) * 1.502 + (init_pm + main_pm);
    cost *= static_cast<double>(fft_length) / static_cast<double>(base_fft_length);
    return cost;
}

} // namespace ecm_pm1_stage2
