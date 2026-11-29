#pragma once

#include "ecm/stage1/ntt_length.h"
#include "stage1_ntt_layout.cuh"
#include "stage1_ntt_radix5.cuh"
#include "../../src/ecm/stage1/cuda/ntt/weighted.cuh"

namespace ecm_mersenne_ntt::stage1_layout {

constexpr unsigned stage1_carry_segment = 256;
constexpr unsigned inline_carry_segments = 128;

__host__ __device__ constexpr unsigned stage1_segment_count(unsigned words)
{
    return (words + stage1_carry_segment - 1) / stage1_carry_segment;
}

// A carry transfer is kill (0), propagate (1) or generate (2).
__device__ __forceinline__ unsigned stage1_last_carry(unsigned stop, unsigned generate)
{
    return stop ? ((generate >> (31 - __clz(stop))) & 1u) * 2 : 1;
}

// Each lane owns one limb. Store the result for an incoming zero carry.
// A segment header stores its transfer and the number of low limbs affected
// by an incoming one, including the first non-propagating limb.
__device__ __forceinline__ uint32_t stage1_summarize_segment(
    unsigned long long raw, uint32_t mask, unsigned* headers)
{
    constexpr unsigned warps = stage1_carry_segment / 32;
    __shared__ unsigned stops[warps], generates[warps];
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned stop = __ballot_sync(0xffffffffu, raw != mask);
    const unsigned gen = __ballot_sync(0xffffffffu, raw > mask);
    if (!lane) {
        stops[warp] = stop;
        generates[warp] = gen;
    }
    __syncthreads();
    unsigned prefix = stage1_last_carry(stop & ((1u << lane) - 1), gen);
    for (int w = int(warp) - 1; prefix == 1 && w >= 0; --w)
        prefix = stage1_last_carry(stops[w], generates[w]);
    if (threadIdx.x == 0) {
        unsigned first = stage1_carry_segment, whole = 1;
#pragma unroll
        for (unsigned w = 0; w < warps; ++w) {
            if (stops[w]) {
                first = min(first, 32 * w + unsigned(__ffs(stops[w])));
                whole = stage1_last_carry(stops[w], generates[w]);
            }
        }
        headers[blockIdx.x] = (first << 2) | whole;
    }
    return (uint32_t(raw) + unsigned(prefix == 2)) & mask;
}

// Each warp scans 32 segments at a time. The P-1 wide path assigns
// multiple groups to each warp when a row exceeds one thread per segment.
template<unsigned Passes = 1>
__device__ __forceinline__ void stage1_segment_corrections(
    unsigned* limits, const unsigned* headers, unsigned segments)
{
    if (segments > 64) {
        constexpr unsigned max_groups = Passes * 32;
        __shared__ unsigned transfers[max_groups];
        const unsigned lane = threadIdx.x % 32;
        const unsigned groups = (segments + 31) / 32;
        unsigned saved[Passes], prefixes[Passes];
#pragma unroll
        for (unsigned pass = 0; pass < Passes; ++pass) {
            const unsigned index = threadIdx.x + pass * blockDim.x;
            const unsigned group = index / 32;
            const unsigned header = index < segments ? headers[index] : 1;
            const unsigned tag = header & 3;
            const unsigned stop = __ballot_sync(0xffffffffu, tag != 1);
            const unsigned gen = __ballot_sync(0xffffffffu, tag == 2);
            if (!lane && group < groups) transfers[group] = stage1_last_carry(stop, gen);
            saved[pass] = header;
            prefixes[pass] = stage1_last_carry(stop & ((1u << lane) - 1), gen);
        }
        __syncthreads();
#pragma unroll
        for (unsigned pass = 0; pass < Passes; ++pass) {
            const unsigned index = threadIdx.x + pass * blockDim.x;
            if (index < segments) {
                unsigned prefix = prefixes[pass], previous = index / 32;
                for (unsigned i = 0; prefix == 1 && i < groups; ++i) {
                    previous = previous ? previous - 1 : groups - 1;
                    prefix = transfers[previous];
                }
                // An all-propagate ring encodes M, canonicalized to zero.
                limits[index] = prefix != 0 ? saved[pass] >> 2 : 0;
            }
        }
        __syncthreads();
        return;
    }
    if (threadIdx.x < 32) {
        const unsigned lane = threadIdx.x;
        const unsigned header = lane < segments ? headers[lane] : 1;
        const unsigned tag = header & 3;
        const unsigned stop = __ballot_sync(0xffffffffu, tag != 1);
        const unsigned gen = __ballot_sync(0xffffffffu, tag == 2);
        const unsigned prefix = stage1_last_carry(stop & ((1u << lane) - 1), gen);
        unsigned whole = stage1_last_carry(stop, gen);
        if (segments > 32) {
            const unsigned upper = lane + 32 < segments ? headers[lane + 32] : 1;
            const unsigned upper_tag = upper & 3;
            const unsigned upper_stop = __ballot_sync(0xffffffffu, upper_tag != 1);
            const unsigned upper_gen = __ballot_sync(0xffffffffu, upper_tag == 2);
            unsigned upper_prefix = stage1_last_carry(upper_stop & ((1u << lane) - 1), upper_gen);
            if (upper_prefix == 1) upper_prefix = whole;
            if (upper_stop) whole = stage1_last_carry(upper_stop, upper_gen);
            const bool upper_carry = upper_prefix == 2 || (upper_prefix == 1 && whole != 0);
            limits[lane + 32] = upper_carry ? upper >> 2 : 0;
        }
        const bool carry = prefix == 2 || (prefix == 1 && whole != 0);
        limits[lane] = carry ? header >> 2 : 0;
    }
    __syncthreads();
}

__device__ __forceinline__ uint32_t stage1_segment_word(
    const uint32_t* row, const unsigned* limits, unsigned word, uint32_t mask)
{
    const unsigned limit = limits[word / stage1_carry_segment];
    return (row[word] + unsigned(word % stage1_carry_segment < limit)) & mask;
}

enum class SegmentInput { Add, Linear, LimbSums, ScaledLimbSums };

// Linear coefficients start at j*bpw and occupy at most 64 bits. Split each
// coefficient at limb boundaries before adding, folding the upper p bits
// into the lower p. This avoids normalizing long strings of base-2^bpw digits
// just to immediately unpack them into limbs. Each limb gathers at most
// 2*ceil(95/bpw) masked fragments; its sum fits comfortably in 64 bits.
__global__ void linear_limb_sums(WeightedWord* sums, const WeightedWord* coefficients, Shape s) {
    const unsigned word = blockIdx.x * blockDim.x + threadIdx.x;
    if (word >= s.words) return;
    coefficients += size_t(blockIdx.y) * s.length;
    const unsigned bit = 32 * word;
    const unsigned width = min(32u, s.p - bit);
    const WeightedWord mask = limb_mask(s,word);
    WeightedWord sum = 0;
    for (unsigned wrap = 0; wrap < 2; ++wrap) {
        const unsigned lo = bit + wrap * s.p;
        const unsigned first = lo < 64 ? 0 : (lo - 64) / s.bpw + 1;
        const unsigned end = min(2 * s.digits - 1, (lo + width + s.bpw - 1) / s.bpw);
        for (unsigned j = first; j < end; ++j)
            sum += weighted_limb_fragment(coefficients[j], j * s.bpw, lo, mask);
    }
    sums[size_t(blockIdx.y) * s.words + word] = sum;
}

template<SegmentInput Input, bool Select, bool Routed>
__global__ void segment_limb_sums(uint32_t* state, const unsigned long long* products, unsigned* headers,
                                 Shape s, Sums ops, Cursor cursor, uint32_t scale) {
    const unsigned op = blockIdx.y / s.curves, curve = blockIdx.y % s.curves;
    const unsigned slot = output_slot<Routed>(ops.out.x[op],cursor);
    const size_t row = size_t(slot) * s.curves + curve;
    const unsigned i = blockIdx.x * stage1_carry_segment + threadIdx.x;
    const uint32_t mask = i < s.words ? limb_mask(s,i) : 0;
    unsigned long long value = 0; // Inactive lanes propagate.
    if (i < s.words) {
        if constexpr (Input == SegmentInput::LimbSums || Input == SegmentInput::ScaledLimbSums) {
            const auto* sums = products + size_t(blockIdx.y) * s.words;
            value = weighted_limb<Input == SegmentInput::ScaledLimbSums>(
                sums,s.words,s.p - 32 * (s.words - 1),i,mask,scale);
        } else if constexpr (Input == SegmentInput::Linear) {
            value = linear_fold_limb(products + size_t(blockIdx.y) * s.length, s, i, mask);
        } else {
            const unsigned swap = Select ? 2 * scalar_bit(cursor) : 0;
            value = add_limb(state,s,ops.left.x[op] ^ swap,ops.right.x[op] ^ swap,
                             curve,i,mask,(ops.subtract >> op) & 1);
        }
    }
    const auto result = stage1_summarize_segment(value,mask,headers + row * gridDim.x);
    if (i < s.words) state[row * s.words + i] = result;
}

// Wide residues reuse the same correction in many packing and finish blocks.
// Resolve the ring once per output row. The scan reads every header before
// its first block barrier, so it can replace the headers in place.
constexpr unsigned max_carry_scan_threads = 1024;
constexpr unsigned pm1_carry_scan_passes =
    (stage1_segment_count((ecm_stage1::pm1_ntt_max_exponent + 31) / 32) +
     max_carry_scan_threads - 1) / max_carry_scan_threads;

template<bool Routed, unsigned Passes = 1>
__global__ void resolve_segment_headers(unsigned* headers, Shape s, Indices out, Cursor cursor) {
    const unsigned slot = output_slot<Routed>(out.x[blockIdx.x / s.curves], cursor);
    const size_t row = size_t(slot) * s.curves + blockIdx.x % s.curves;
    const unsigned segments = stage1_segment_count(s.words);
    auto* limits = headers + row * segments;
    stage1_segment_corrections<Passes>(limits, limits, segments);
}

template<bool Routed>
__global__ void finish_segment_carries(uint32_t* state, const unsigned* headers, Shape s,
                                      Indices out, Cursor cursor, unsigned deferred_mask) {
    const unsigned op = blockIdx.y / s.curves;
    if ((deferred_mask >> op) & 1) return;
    const unsigned slot = output_slot<Routed>(out.x[op],cursor);
    const size_t row = size_t(slot) * s.curves + blockIdx.y % s.curves;
    __shared__ unsigned local[inline_carry_segments];
    const unsigned* limits = headers + row * gridDim.x;
    if (gridDim.x <= inline_carry_segments) {
        stage1_segment_corrections(local,limits,gridDim.x);
        limits = local;
    }
    const unsigned i = blockIdx.x * stage1_carry_segment + threadIdx.x;
    if (i < s.words) {
        auto* limbs = state + row * s.words;
        limbs[i] = stage1_segment_word(limbs,limits,i,limb_mask(s,i));
    }
}

struct WeightedLimbSource {
    const WeightedWord *coefficients, *inverse_weights;
    const WeightedDigit* digits;
    const WeightedLimb* spans;
    WeightedWraps wraps;
};

template<unsigned FixedLength = 0, class Coefficient>
__device__ __forceinline__ WeightedWord gather_carry_limb(const WeightedLimbSource& source,
                                                        Shape s, unsigned word, Coefficient coefficient) {
    const unsigned bit = 32 * word;
    const auto mask = (WeightedWord(1) << min(32u, s.p - bit)) - 1;
    const auto span = source.spans[word];
    WeightedWord sum = 0;
    const auto gather = [&](unsigned first, unsigned end, unsigned lo) {
        for (unsigned j = first; j < end; ++j) {
            unsigned start;
            if constexpr (FixedLength) {
                // p <= 31 * length. The numerator fits even at the last digit.
                static_assert(31ull * FixedLength * FixedLength <= UINT32_MAX);
                start = (s.p * j + FixedLength - 1) / FixedLength;
            } else start = source.digits[j].bit;
            sum += weighted_limb_fragment(coefficient(j), start, lo, mask);
        }
    };
    gather(span.first, span.end, bit);
    // Only the first two limbs can receive fragments after wrapping by p.
    if (word < 2) {
        gather(source.wraps.once(word), s.length, bit + s.p);
        if (s.p < 64) gather(source.wraps.twice(word), s.length, bit + 2 * s.p);
    }
    return sum;
}

constexpr unsigned radix5_limb_columns = 128;
constexpr unsigned radix5_limb_threads = 5 * 32;
constexpr unsigned radix5_limb_halo = 8;
constexpr unsigned radix5_limb_stride = radix5_limb_columns + 32;

// The block owns the limbs whose last contributing digit belongs to one of
// its five column intervals. The cyclic left halo covers a limb crossing
// a column block, a plane boundary, or the residue's p-bit wrap.
template<bool Pfa>
__global__ __launch_bounds__(radix5_limb_threads)
void radix5_inverse_limb_sums(WeightedWord* sums, WeightedLimbSource source, Shape s,
                             unsigned log_width, const WeightedWord* twiddles,
                             Radix5Constants constants, unsigned rotation_step) {
    const unsigned width = 1u << log_width;
    const unsigned column_mask = width - 1;
    const unsigned begin = blockIdx.x * radix5_limb_columns;
    const unsigned lane = threadIdx.x;
    const auto* input = source.coefficients + size_t(blockIdx.y) * s.length;
    __shared__ WeightedWord local[5][radix5_limb_stride];
    const auto load = [&](unsigned column, unsigned offset) {
        WeightedWord x[5];
        radix5_inverse_column<Pfa>(x, input, width, column, twiddles, constants);
        const unsigned rotation = Pfa ? (column * rotation_step) % 5 : 0;
#pragma unroll
        for (unsigned i = 0; i < 5; ++i) {
            const unsigned plane = radix5_plane(i, rotation);
            local[plane][offset] = gl_mul(x[i], source.inverse_weights[plane * width + column]);
        }
    };
    if (lane < radix5_limb_columns)
        load(begin + lane, radix5_limb_halo + lane);
    if (lane < radix5_limb_halo)
        load((begin + lane - radix5_limb_halo) & column_mask, lane);
    __syncthreads();

    auto* output = sums + size_t(blockIdx.y) * s.words;
    const auto coefficient = [&](unsigned digit) {
        const unsigned offset = (digit - begin + radix5_limb_halo) & column_mask;
        return local[digit >> log_width][offset];
    };
    // Give each plane a warp so a partial plane interval only masks lanes
    // in the final iteration of the gather.
    const unsigned first_digit = (lane / 32) * width + begin;
    const unsigned end_digit = first_digit + radix5_limb_columns;
    const unsigned first_word = source.digits[first_digit].bit / 32;
    const unsigned end_word = end_digit == s.length ? s.words : source.digits[end_digit].bit / 32;
    for (unsigned word = first_word + lane % 32; word < end_word; word += 32)
        output[word] = gather_carry_limb(source, s, word, coefficient);
}

// One warp owns a complete short residue, including the carry back from bit p.
constexpr unsigned weighted_carry_warps = 4;
template<bool Routed>
__global__ void weighted_warp_reduce(uint32_t* state, WeightedLimbSource source,
                                     Shape s, Indices out, Cursor cursor) {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned curve = blockIdx.x * weighted_carry_warps + warp;
    if (curve >= s.curves) return;
    const size_t product = size_t(blockIdx.y) * s.curves + curve;
    extern __shared__ WeightedWord storage[];
    auto* coefficients = storage + warp * s.length;
    for (unsigned j = lane; j < s.length; j += 32)
        coefficients[j] = gl_mul(source.coefficients[product * s.length + j], source.inverse_weights[j]);
    __syncwarp();

    __shared__ WeightedWord sums[weighted_carry_warps][32];
    if (lane < s.words)
        sums[warp][lane] = gather_carry_limb(source, s, lane, [&](unsigned j) { return coefficients[j]; });
    __syncwarp();
    const auto mask = lane < s.words ? limb_mask(s, lane) : 0u;
    const auto raw = lane < s.words
        ? weighted_limb(sums[warp], s.words, s.p - 32 * (s.words - 1), lane, mask) : 0ull;
    // Padding lanes propagate. A ring made entirely of propagates represents M.
    const unsigned stops = __ballot_sync(0xffffffffu, raw != mask);
    const unsigned generates = __ballot_sync(0xffffffffu, raw > mask);
    const unsigned lower = stops & ((1u << lane) - 1);
    const unsigned incoming = stage1_last_carry(lower ? lower : stops, generates);
    if (lane < s.words) {
        const unsigned slot = output_slot<Routed>(out.x[blockIdx.y], cursor);
        state[limb(s, slot, curve, lane)] = (uint32_t(raw) + unsigned(incoming != 0)) & mask;
    }
}

inline unsigned weighted_segment_cache_bytes(const std::vector<WeightedLimb>& spans) {
    unsigned capacity = 0;
    for (size_t start = 0; start < spans.size(); start += stage1_carry_segment) {
        const auto& first = spans[start ? start - 1 : 0]; // Include the incoming carry's limb.
        const auto& last = spans[std::min(spans.size(), start + stage1_carry_segment) - 1];
        capacity = std::max(capacity, last.end - first.first);
    }
    return capacity * sizeof(WeightedWord);
}

template<bool Routed, bool Cached = false, unsigned FixedLength = 0, bool Scaled = false>
__global__ __launch_bounds__(stage1_carry_segment, 2)
void weighted_segment_limb_sums(uint32_t* state, WeightedLimbSource source, unsigned* headers,
                                Shape s, Indices out, Cursor cursor, uint32_t scale) {
    const auto* input = source.coefficients + size_t(blockIdx.y) * s.length;
    const unsigned start = blockIdx.x * stage1_carry_segment;
    const unsigned i = start + threadIdx.x;
    const unsigned lane = threadIdx.x % 32;
    const auto load = [&](unsigned digit) { return gl_mul(input[digit], source.inverse_weights[digit]); };
    extern __shared__ WeightedWord coefficients[];
    unsigned first = 0;
    if constexpr (Cached) {
        first = source.spans[start ? start - 1 : 0].first;
        const unsigned end = source.spans[min(start + stage1_carry_segment, s.words) - 1].end;
        for (unsigned j = first + threadIdx.x; j < end; j += blockDim.x)
            coefficients[j - first] = load(j);
        __syncthreads();
    }
    const auto gather_unscaled = [&](unsigned word) {
        if constexpr (Cached) {
            if (word >= 2)
                return gather_carry_limb<FixedLength>(source, s, word, [&](unsigned digit) { return coefficients[digit - first]; });
        }
        return gather_carry_limb(source, s, word, load);
    };
    const auto scaled = [=](WeightedWord sum) { return Scaled ? sum * scale : sum; };
    const auto gather = [&](unsigned word) { return scaled(gather_unscaled(word)); };
    const auto sum = i < s.words ? gather(i) : 0;
    auto previous = __shfl_up_sync(0xffffffffu, uint32_t(sum >> 32), 1);
    const uint32_t mask = i < s.words ? limb_mask(s,i) : 0;
    WeightedWord value = 0;
    if (i < s.words) {
        const unsigned last = s.words - 1;
        if (i == 0) {
            // This is the only limb that needs the opposite end of the residue.
            const unsigned tail_bits = s.p - 32 * last;
            const auto tail_mask = (WeightedWord(1) << tail_bits) - 1;
            const auto last_sum = last ? scaled(gather_carry_limb(source,s,last,load)) : sum;
            const auto tail = (last_sum & tail_mask) + (last ?
                scaled(gather_carry_limb(source,s,last - 1,load)) >> 32 : last_sum >> tail_bits);
            value = (last ? (sum & mask) + (last_sum >> tail_bits) : tail & tail_mask) + (tail >> tail_bits);
        } else {
            if (lane == 0) previous = uint32_t(gather(i - 1) >> 32);
            value = (sum & mask) + previous;
            if (i == last) value &= mask;
        }
    }
    const unsigned slot = output_slot<Routed>(out.x[blockIdx.y / s.curves],cursor);
    const size_t row = size_t(slot) * s.curves + blockIdx.y % s.curves;
    const auto result = stage1_summarize_segment(value,mask,headers + row * gridDim.x);
    if (i < s.words) state[row * s.words + i] = result;
}

} // namespace ecm_mersenne_ntt::stage1_layout
