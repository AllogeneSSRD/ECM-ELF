#pragma once
#include <algorithm>
#include <cstdint>
#include <numeric>

namespace ecm_gwpoly {
struct GiantRange {
    uint64_t original_first, first, last;
    uint64_t size() const { return first <= last ? last - first + 1 : 0; }
};

// Lift discarded witnesses by powers of the first odd m coprime to D.
// The upper grid is inclusive. Only relocate if it saves a whole G block.
inline GiantRange giant_range(uint64_t b1, uint64_t last, uint64_t d, uint64_t p, bool relocate=true) {
    const auto original = std::max<uint64_t>(1, b1 > d/2 ? (b1-d/2)/d : 1);
    GiantRange range{original, original, last};
    if (!relocate || last <= original) return range;
    uint64_t m = 3;
    while (std::gcd(m, d) != 1) m += 2;
    const auto suffix = (last + (m+1)/2) / m;
    if (suffix > original && (last-suffix)/p < (last-original)/p) range.first = suffix;
    return range;
}

// At a fixed wheel, fill only the last block already needed by the request.
// Moving the endpoint can move the relocated start as well. Each iteration
// advances by the remaining deficit and never crosses the target block count.
// Zero means that the first full block endpoint lies beyond the allowed bound.
inline uint64_t full_block_b2(uint64_t b1, uint64_t requested, uint64_t d, uint64_t p, uint64_t limit) {
    if (requested > limit) return 0;
    auto last = (requested + d/2) / d;
    auto tail = giant_range(b1,last,d,p).size() % p;
    if (!tail) return requested;
    const auto max_last = (limit + d/2) / d;
    do {
        if (p-tail > max_last-last) return 0;
        last += p-tail;
        tail = giant_range(b1,last,d,p).size() % p;
    } while (tail);
    // All integers through this endpoint still map to the same final centre.
    return std::min(limit, last*d + d/2 - 1);
}

struct EdsShiftRange {
    uint64_t first, last, zmax;
    uint64_t size() const { return last>=first ? last-first+1 : 0; }
};

// Match eds_total_cost and the final shift after its home window.
inline EdsShiftRange eds_shift_range(uint64_t lower, uint64_t upper, uint64_t d, uint64_t phi) {
    uint64_t odd = d/2, zmax = 0;
    const auto add_prime = [&](uint64_t p) {
        // The summand offsets for one prime telescope to D/p * (p-2).
        zmax += (d/p)*(p-2);
        odd /= p;
    };
    for (uint64_t p=3; p<=odd/p; p+=2)
        if (odd%p==0) add_prime(p);
    if (odd>1) add_prime(odd);

    const auto h = d/2;
    const auto first = std::max(phi/2+1, lower>zmax+h ? (lower-zmax-h)/d : 0);
    return {first,(upper+zmax+d-h-1)/d,zmax};
}

// Invert ceil((B2 + zmax - D/2) / D) at the last middle product.
inline uint64_t eds_full_block_b2(uint64_t lower, uint64_t requested, uint64_t d,
                                  uint64_t phi, uint64_t length, uint64_t limit) {
    if (requested > limit) return 0;
    const auto range = eds_shift_range(lower,requested,d,phi);
    if (!range.size()) return requested; // The home window already covers the request.
    const auto h = d/2, zmax = range.zmax;
    const auto block = length-phi+1, tail = range.size()%block;
    const auto end = range.last+(tail ? block-tail : 0);
    const auto max_last = (limit+zmax+d-h-1)/d;
    if (end>max_last) return requested;
    return std::min(limit,end*d+h-zmax);
}
} // namespace ecm_gwpoly
