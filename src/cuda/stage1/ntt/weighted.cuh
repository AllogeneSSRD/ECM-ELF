#pragma once

#include "../../../cuda/arithmetic/goldilocks/goldilocks.cuh"
#include "ecm/stage1/ntt_length.h"
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ecm_mersenne_ntt {

using WeightedWord = unsigned long long;
struct WeightedDigit {
    WeightedWord weight;
    unsigned bit, width;
};
struct WeightedLimb {
    unsigned first, end;
};
static_assert(sizeof(WeightedLimb) == sizeof(WeightedWord));
struct WeightedWraps {
    // Each suffix ends at length. Scalar fields keep the launch parameters
    // directly addressable when the limb is selected by a device lane.
    unsigned once_first, once_second, twice_first, twice_second;

    __device__ unsigned once(unsigned limb) const { return limb == 0 ? once_first : once_second; }
    __device__ unsigned twice(unsigned limb) const { return limb == 0 ? twice_first : twice_second; }
};
struct WeightedTables {
    std::vector<WeightedDigit> digits;
    std::vector<WeightedWord> inverse;
    std::vector<WeightedLimb> limbs;
    WeightedWraps wraps{};
};

// For canonical p-bit inputs, digit widths are floor(p/L) or one bit larger.
// The exact weighted coefficient envelope is largest at output zero. There
// each short/long digit pair has factor 1 or 2 after removal of the weight.
inline std::optional<WeightedWord> weighted_unsigned_bound(unsigned p, unsigned length) {
    const unsigned period_count = std::gcd(p, length);
    const unsigned period = length / period_count;
    const unsigned wide = (p % length) / period_count;
    const unsigned has_wide = wide != 0;
    const auto step = WeightedWord{1} << (p / length);
    const auto narrow_max = step - 1;
    const unsigned wide_pairs = has_wide +
        (2 * wide > period + 1 ? 2 * (2 * wide - period - 1) : 0);

    // Expand (narrow_max + step * is_wide) for both digits. Each product
    // fits in one word (bpw <= 31); check multiplicities before multiplying.
    auto remaining = GL_P - 1;
    const auto fits = [&](WeightedWord count, WeightedWord value) {
        if (count && value > remaining / count) return false;
        remaining -= count * value;
        return true;
    };
    if (!fits(WeightedWord(period_count) * (2 * period - 1), narrow_max * narrow_max) ||
        !fits(WeightedWord(period_count) * (2 * wide - has_wide), 2 * narrow_max * step) ||
        !fits(WeightedWord(period_count) * wide_pairs, step * step))
        return std::nullopt;
    return GL_P - 1 - remaining;
}

inline WeightedTables weighted_geometry(unsigned p, unsigned length, unsigned coefficient_bits = 64) {
    using U = WeightedWord;
    if (!length || p < length || !coefficient_bits || coefficient_bits > 64)
        throw std::logic_error("invalid weighted carry table geometry");
    const auto at = [=](unsigned i) { return unsigned((U(p) * i + length - 1) / length); };
    WeightedTables out;
    out.digits.reserve(length);
    for (unsigned i = 0; i < length; ++i) {
        const unsigned bit = at(i);
        out.digits.push_back({1, bit, at(i + 1) - bit});
    }
    const auto lower = [&](unsigned bit) {
        if (bit == 0) return 0u;
        if (bit >= p) return length;
        // ceil(p*j/length) >= bit iff p*j > (bit-1)*length.
        return unsigned(U(bit - 1) * length / p) + 1;
    };
    const unsigned reach = coefficient_bits - 1;
    const auto start = [&](unsigned lo) { return lower(lo < reach ? 0 : lo - reach); };
    out.limbs.resize((p + 31) / 32);
    for (unsigned i = 0; i < out.limbs.size(); ++i) {
        const unsigned bit = i * 32, width = std::min(32u, p - bit);
        out.limbs[i] = {start(bit), lower(bit + width)};
    }
    out.wraps = {start(p), start(p + 32), start(2 * p), start(2 * p + 32)};
    return out;
}

inline WeightedTables weighted_tables(unsigned p, unsigned length, WeightedWord inverse_scale,
                                      unsigned coefficient_bits = 64) {
    using U = WeightedWord;
    auto out = weighted_geometry(p,length,coefficient_bits);
    // 2 has order 192 in Goldilocks. The generator of that subgroup is
    // 7^h, where h is divisible by every supported 2^k and 5*2^k length.
    constexpr U h = (GL_P - 1) / 192;
    const U generator = gl_pow_host(7, h);
    const bool cubic = ecm_stage1::stage1_ntt_radix3(length);
    const auto root_length = cubic ? length / 3 : length;
    const unsigned r3 = cubic ? ecm_stage1::stage1_ntt_cubic_twist(p, root_length) : 0;
    // X = lambda*T*Z with T^root_length = 1 and Z^3 = 2^r3. Then X^length = 2^-p.
    const unsigned target_power = cubic ? 192 - ((p + root_length * r3) / 3) % 192 : p;
    const U target = gl_pow_host(2, target_power);
    U r = 1, exponent = 0;
    for (; exponent < 192 && r != target; ++exponent)
        r = gl_mul_host(r, generator);
    if (exponent == 192 || h % root_length)
        throw std::logic_error("Goldilocks weight root unavailable");
    const U rho = gl_pow_host(7, (h / root_length) * exponent);
    const U rho_inv = gl_pow_host(rho, GL_P - 2);
    out.inverse.reserve(length);
    const unsigned small = p / length;
    const U forward_step = gl_mul_host(U(1) << small, cubic ? rho : rho_inv);
    const U inverse_step = gl_mul_host(gl_pow_host(2, GL_P - 1 - small), cubic ? rho_inv : rho);
    const U cubic_wrap = U(1) << r3, inverse_wrap = gl_pow_host(2, 192 - r3);
    const U forward_steps[] = {forward_step, gl_mul_host(forward_step, 2)};
    const U inverse_steps[] = {inverse_step, gl_mul_host(inverse_step, (GL_P + 1) / 2)};
    U w = 1, iw = inverse_scale;
    for (unsigned i = 0; i < length; ++i) {
        const unsigned width = out.digits[i].width;
        out.digits[i].weight = w;
        out.inverse.push_back(iw);
        // Moving to the next digit multiplies the weight by 2^width / rho.
        w = gl_mul_host(w, forward_steps[width - small]);
        iw = gl_mul_host(iw, inverse_steps[width - small]);
        if (cubic && i % 3 == 2) {
            w = gl_mul_host(w, cubic_wrap);
            iw = gl_mul_host(iw, inverse_wrap);
        }
    }

    return out;
}

constexpr unsigned weighted_limb_threads = 128;

__device__ __forceinline__ WeightedWord weighted_limb_fragment(WeightedWord coefficient,
    unsigned start, unsigned bit, WeightedWord mask) {
    return (start <= bit ? coefficient >> (bit - start) : coefficient << (start - bit)) & mask;
}

inline unsigned weighted_limb_smem(const WeightedTables& tables) {
    const auto& limbs = tables.limbs;
    unsigned capacity = 0;
    for (unsigned begin = 0; begin < limbs.size(); begin += weighted_limb_threads) {
        const auto& first = limbs[begin];
        const auto& last = limbs[std::min<size_t>(limbs.size(), begin + weighted_limb_threads) - 1];
        const unsigned wrapped = begin == 0 ? unsigned(tables.digits.size()) - tables.wraps.once_first : 0;
        const unsigned count = last.end - first.first + wrapped;
        capacity = std::max(capacity, count);
    }
    return capacity * sizeof(WeightedWord);
}

template<bool CubicLayout = false>
static __global__ __launch_bounds__(weighted_limb_threads)
void weighted_limb_sums(WeightedWord* out, const WeightedWord* coefficients,
    const WeightedWord* inverse_weights, const WeightedDigit* digits, const WeightedLimb* spans,
    WeightedWraps wraps, unsigned p, unsigned words, unsigned length) {
    const unsigned begin = blockIdx.x * weighted_limb_threads;
    const unsigned end = min(words, begin + weighted_limb_threads);
    const auto first = spans[begin];
    const auto last = spans[end - 1];
    const auto* input = coefficients + size_t(blockIdx.y) * length;
    extern __shared__ WeightedWord local[];
    const auto load = [&](unsigned j) {
        const unsigned width = length / 3;
        const unsigned index = CubicLayout ? (j % 3) * width + (j & (width - 1)) : j;
        return gl_mul(input[index], inverse_weights[j]);
    };
    for (unsigned j = first.first + threadIdx.x; j < last.end; j += weighted_limb_threads)
        local[j - first.first] = load(j);
    const unsigned wrap_start = wraps.once_first;
    const unsigned wrap_offset = last.end - first.first;
    if (begin == 0)
        for (unsigned j = wrap_start + threadIdx.x; j < length; j += weighted_limb_threads)
            local[wrap_offset + j - wrap_start] = load(j);
    __syncthreads();

    const unsigned i = begin + threadIdx.x;
    if (i >= end) return;
    const unsigned bit = i * 32, width = min(32u, p - bit);
    const auto mask = (WeightedWord(1) << width) - 1;
    const auto span = spans[i];
    WeightedWord sum = 0;
    for (unsigned j = span.first; j < span.end; ++j)
        sum += weighted_limb_fragment(local[j - first.first], digits[j].bit, bit, mask);
    if (i < 2) {
        for (unsigned j = wraps.once(i); j < length; ++j)
            sum += weighted_limb_fragment(local[wrap_offset + j - wrap_start], digits[j].bit, bit + p, mask);
        for (unsigned j = wraps.twice(i); j < length; ++j)
            sum += weighted_limb_fragment(local[wrap_offset + j - wrap_start], digits[j].bit, bit + 2 * p, mask);
    }
    out[size_t(blockIdx.y) * words + i] = sum;
}

// Transfer every multi-bit carry once. The only narrow limb is the last;
// any extra carry from it is fed into limb zero before the one-bit scan.
template<bool Scaled = false>
__device__ inline WeightedWord weighted_limb(const WeightedWord* sums,
    unsigned words, unsigned tail_bits, unsigned i, uint32_t mask, uint32_t scale = 1) {
    const unsigned last = words - 1;
    const auto sum = [&](unsigned at) { return Scaled ? sums[at] * scale : sums[at]; };
    const WeightedWord tail_mask = (WeightedWord(1) << tail_bits) - 1;
    const WeightedWord tail = (sum(last) & tail_mask) +
        (last ? sum(last - 1) >> 32 : sum(last) >> tail_bits);
    const WeightedWord value = i == last ? tail & tail_mask :
        (sum(i) & mask) + (i ? sum(i - 1) >> 32 : sum(last) >> tail_bits);
    return value + (i == 0 ? tail >> tail_bits : 0);
}

} // namespace ecm_mersenne_ntt
