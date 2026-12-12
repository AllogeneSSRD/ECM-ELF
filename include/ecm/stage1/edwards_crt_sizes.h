#pragma once

#include "ecm/stage1/ntt_coefficient_bound.h"
#include "ecm/stage1/ntt_length.h"
#include <algorithm>
#include <array>
#include <iterator>

namespace ecm_stage1 {

inline constexpr unsigned crt_weighted_q1 = 2143469569, crt_weighted_q2 = 3984986113;
inline constexpr unsigned crt_weighted_q21 = 2683625473;
inline constexpr unsigned crt_koala = 2130706433, crt_teddy = 3221225473;
inline constexpr unsigned crt_edwards_linear_lengths[] = {512,1024,2048,4096};
inline constexpr unsigned crt_edwards_weighted_lengths[] = {192,256,384,512,768,1024,1536,2048};

inline constexpr unsigned crt_edwards_threads = 256;
inline constexpr unsigned crt_edwards_fusion_dataflow = 1u << 15;
inline constexpr unsigned crt_edwards_linear_limbs = 13, crt_edwards_cyclic_limbs = 7;
inline constexpr unsigned crt_edwards_linear_carry_limit = (32 * crt_edwards_threads * crt_edwards_linear_limbs - 2) / 2;
inline constexpr unsigned crt_edwards_cyclic_carry_limit = 32 * crt_edwards_threads * crt_edwards_cyclic_limbs;

struct EdwardsCrtPacking {
    unsigned length, bpw, digits;
    unsigned long long bound;
    bool fused;
};

constexpr unsigned long long edwards_crt_modulus(unsigned type) {
    switch (type) {
        case 13: return 1ull * crt_koala * crt_teddy;
        case 20: return 1ull * crt_weighted_q1 * crt_weighted_q2;
        case 21: return 1ull * crt_weighted_q21 * crt_weighted_q2;
        default: return 0;
    }
}

constexpr bool is_edwards_weighted_crt(unsigned type) {
    return type == 20 || type == 21;
}

constexpr unsigned edwards_crt_min_exp(unsigned type, unsigned length) {
    return type == 13 ? stage1_ntt_min_exponent : length ? length : crt_edwards_weighted_lengths[0];
}

constexpr unsigned crt_linear_digit_capacity(unsigned length, unsigned bpw, unsigned terms) {
    const auto digit = (1ull << bpw) - 1;
    const auto by_modulus = (edwards_crt_modulus(13) - 1) / terms / (digit * digit);
    return unsigned(std::min(by_modulus, 1ull * ((length + 1) / 2)));
}

constexpr unsigned crt_weighted_continuous_exp(unsigned type, unsigned length, unsigned terms) {
    const auto limit = (edwards_crt_modulus(type) - 1) / terms;
    unsigned bits = 31;
    // Up to bits*length every term is at most twice the largest digit pair.
    for (; bits; --bits) {
        const auto digit = (1ull << bits) - 1;
        if (digit * digit <= limit / (2ull * length)) break;
    }
    const unsigned upper = std::min(crt_edwards_cyclic_carry_limit,31 * length);
    unsigned p = std::min(bits * length,upper);
    while (p < upper && weighted_coefficient_bound(p+1,length,limit+1)) ++p;
    return p;
}

struct EdwardsCrtWeightedSize {
    unsigned length, max_exp, fused_max_exp, mixed_max_exp;
};

template<unsigned Type>
inline const auto crt_edwards_weighted_sizes = [] {
    static_assert(is_edwards_weighted_crt(Type));
    std::array<EdwardsCrtWeightedSize,std::size(crt_edwards_weighted_lengths)> sizes{};
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        const auto length = crt_edwards_weighted_lengths[i];
        sizes[i] = {length,crt_weighted_continuous_exp(Type,length,1),crt_weighted_continuous_exp(Type,length,4),
                    Type == 20 ? crt_weighted_continuous_exp(Type,length,2) : 0};
    }
    return sizes;
}();

inline const auto& edwards_weighted_sizes(unsigned type) {
    return type == 21 ? crt_edwards_weighted_sizes<21> : crt_edwards_weighted_sizes<20>;
}

inline std::optional<EdwardsCrtPacking> edwards_crt_packing(unsigned type, unsigned p,
                                                           unsigned length = 0, unsigned bpw = 0) {
    const auto modulus = edwards_crt_modulus(type);
    if (type == 13) {
        if (p < stage1_ntt_min_exponent || p > crt_edwards_linear_carry_limit || bpw > 30)
            return std::nullopt;
        for (const auto n : crt_edwards_linear_lengths) {
            if (length && length != n) continue;
            std::optional<EdwardsCrtPacking> separate;
            for (unsigned bits = bpw ? bpw : 30; bits; --bits) {
                const unsigned digits = (p + bits - 1) / bits;
                if (digits <= crt_linear_digit_capacity(n,bits,1)) {
                    const auto digit = (1ull << bits) - 1;
                    const auto bound = digits * digit * digit;
                    const EdwardsCrtPacking plan{n,bits,digits,bound,bound <= (modulus - 1) / 4};
                    if (plan.fused) return plan;
                    if (!separate) separate = plan;
                }
                if (bpw) break;
            }
            if (separate) return separate;
        }
    } else if (is_edwards_weighted_crt(type)) {
        if (p < edwards_crt_min_exp(type,length) || p > crt_edwards_cyclic_carry_limit)
            return std::nullopt;
        std::optional<EdwardsCrtPacking> separate;
        for (const auto& size : edwards_weighted_sizes(type)) {
            const auto n = size.length;
            if ((length && length != n) || p < n || p > size.max_exp) continue;
            const unsigned bits = (p + n - 1) / n;
            if (bits > 31 || (bpw && bits > bpw)) continue;
            const auto bound = weighted_coefficient_bound(p,n,modulus);
            if (!bound) continue;
            const EdwardsCrtPacking plan{n,bits,n,*bound,p <= size.fused_max_exp};
            if (plan.fused) return plan;
            if (!separate) separate = plan;
        }
        return separate;
    }
    return std::nullopt;
}

inline unsigned edwards_crt_max_exp(unsigned type, unsigned length, unsigned bpw = 0, bool fused = false) {
    const unsigned terms = fused ? 4 : 1;
    unsigned best = 0;
    if (type == 13 && bpw <= 30) {
        for (const auto n : crt_edwards_linear_lengths) {
            if (length && length != n) continue;
            for (unsigned bits = bpw ? bpw : 1; bits <= (bpw ? bpw : 30); ++bits)
                best = std::max(best,std::min(crt_edwards_linear_carry_limit, bits * crt_linear_digit_capacity(n,bits,terms)));
        }
    } else if (is_edwards_weighted_crt(type)) {
        const unsigned cap = bpw ? std::min(bpw,31u) : 31;
        for (const auto& size : edwards_weighted_sizes(type)) {
            if (length && length != size.length) continue;
            const auto max_exp = fused ? size.fused_max_exp : size.max_exp;
            best = std::max(best,std::min(cap * size.length,max_exp));
        }
    }
    return best;
}

inline unsigned crt20_mixed_max_exp(unsigned length, unsigned bpw = 0) {
    for (const auto& size : crt_edwards_weighted_sizes<20>)
        if (size.length == length)
            return bpw ? std::min(std::min(bpw,31u)*length,size.mixed_max_exp) : size.mixed_max_exp;
    return 0;
}

inline bool edwards_crt21_tune_eligible(unsigned p, unsigned length, unsigned bpw = 0) {
    return length && p > edwards_crt_max_exp(20,length,bpw,true) &&
           p <= edwards_crt_max_exp(21,length,bpw,true);
}

inline bool edwards_crt_double_shared_eligible(unsigned p, unsigned length, unsigned bpw = 0) {
    return length && p > edwards_crt_max_exp(20,length,bpw,true) &&
           p <= edwards_crt_max_exp(20,length,bpw);
}

} // namespace ecm_stage1
