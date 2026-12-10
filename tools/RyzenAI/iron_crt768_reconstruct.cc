#include <stdint.h>
#if defined(CRT_SEGMENT_TRACE) || defined(CRT_SEGMENT_VECTOR)
#include <aie_api/aie.hpp>
#endif

namespace {
constexpr unsigned length = 768;
constexpr unsigned exponent = CRT_EXPONENT;
constexpr unsigned lanes = CRT_LANES;
constexpr unsigned planes = CRT_PLANES;
constexpr unsigned words = (exponent + 31) / 32;
constexpr unsigned stride = (words + 4) & ~3u;  // Includes one status word.
constexpr uint32_t q0 = 1509359617;
constexpr uint32_t q1 = 1727594497;
constexpr int64_t product = int64_t{q0} * q1;
constexpr int64_t bound = CRT_BOUND;

constexpr unsigned gcd(unsigned a, unsigned b) {
    while (b) {
        const unsigned r = a % b;
        a = b;
        b = r;
    }
    return a;
}

constexpr unsigned period = length / gcd(length, exponent);

constexpr unsigned position(unsigned i) { return (i * exponent + length - 1) / length; }

template <uint32_t Q>
constexpr uint32_t power(uint32_t base, unsigned n) {
    uint32_t result = 1;
    while (n) {
        if (n & 1) result = uint64_t{result} * base % Q;
        base = uint64_t{base} * base % Q;
        n >>= 1;
    }
    return result;
}

template <uint32_t Q>
constexpr uint32_t radix = (uint64_t{1} << 32) % Q;

template <uint32_t Q, uint32_t Alpha>
struct InverseWeights {
    uint32_t values[period] = {};
    constexpr InverseWeights() {
        const uint32_t rho = power<Q>(Alpha, exponent);
        constexpr uint32_t inverse_two = (Q + 1) / 2;
        for (unsigned i = 0; i < period; ++i) {
            const uint32_t inverse = uint64_t{power<Q>(rho, i)} * power<Q>(inverse_two, position(i)) % Q;
            values[i] = uint64_t{inverse} * radix<Q> % Q;
#ifdef CRT_SEGMENT_UNNORMALIZED
            // The unscaled inverse DIT result carries L/R from the pointwise product.
            constexpr uint32_t scale = uint64_t{radix<Q>} * power<Q>(length, Q - 2) % Q;
            values[i] = uint64_t{values[i]} * scale % Q;
#endif
        }
    }
};

static_assert(power<q0>(1252887849, length) == 2 && power<q1>(1154132678, length) == 2);
static_assert(bound > 0 && bound < product && (planes != 4 || 4 * bound < product));
constexpr InverseWeights<q0, 1252887849> inverse0;
constexpr InverseWeights<q1, 1154132678> inverse1;
constexpr uint32_t crt_inverse = uint64_t{power<q1>(q0, q1 - 2)} * radix<q1> % q1;

template <uint32_t Q>
uint32_t montgomery(uint32_t a, uint32_t b) {
    const uint64_t t = uint64_t{a} * b;
    const uint32_t m = static_cast<uint32_t>(t) * (Q - 2);
    const uint32_t r = (t + uint64_t{m} * Q) >> 32;
    return r < Q ? r : r - Q;
}

unsigned coefficient_index(unsigned i) {
#ifdef CRT_GOOD_THOMAS
    const unsigned arm = i % 3;
    return ((i / 3 + 171 * arm) % 256 + 256 * arm) * lanes;
#else
    return i * lanes;
#endif
}

void finish(uint32_t* first, uint32_t* words_out, int64_t carry, uint32_t invalid) {
    // 2^exponent is 1 in the target ring, so propagate the signed carry at digit 0.
    while (carry) {
        for (unsigned i = 0; i < length && carry; ++i) {
            const unsigned width = position(i + 1) - position(i);
            const uint32_t mask = (1u << width) - 1;
            const unsigned index = coefficient_index(i);
            const int64_t value = first[index] + carry;
            first[index] = static_cast<uint32_t>(value) & mask;
            carry = value >> width;
        }
    }

    bool all_maximum = true;
#ifdef CRT_SEGMENT_VECTOR
    static_assert(exponent == 16384 && period == 3);
    for (unsigned i = 0, j = 0; i < length; i += 3, j += 2) {
        const uint32_t a = first[i * lanes];
        const uint32_t b = first[(i + 1) * lanes];
        const uint32_t c = first[(i + 2) * lanes];
        all_maximum &= (a == (1u << 22) - 1) && ((b & c) == (1u << 21) - 1);
        words_out[j] = a | (b << 22);
        words_out[j + 1] = (b >> 10) | (c << 11);
    }
#else
    uint64_t buffer = 0;
    unsigned occupied = 0;
    unsigned output_index = 0;
    for (unsigned i = 0; i < length; ++i) {
        const unsigned width = position(i + 1) - position(i);
        const uint32_t digit = first[coefficient_index(i)];
        all_maximum &= digit == (1u << width) - 1;
        buffer |= uint64_t{digit} << occupied;
        occupied += width;
        if (occupied >= 32) {
            words_out[output_index++] = static_cast<uint32_t>(buffer);
            buffer >>= 32;
            occupied -= 32;
        }
    }
    if (occupied) words_out[output_index] = static_cast<uint32_t>(buffer);
#endif
    if (all_maximum) {
        for (unsigned i = 0; i < words; ++i) words_out[i] = 0;
    }
    words_out[words] = invalid;
    for (unsigned i = words + 1; i < stride; ++i) words_out[i] = 0;
}

#ifndef CRT_SEGMENT_VECTOR
void reconstruct(uint32_t* first, const uint32_t* second, uint32_t* words_out, unsigned plane, bool fusion) {
    const bool centered = fusion && plane == 3;
    const int64_t limit = fusion && plane == 2 ? 2 * bound : bound;
    int64_t carry = 0;
    uint32_t invalid = 0;
    for (unsigned i = 0; i < length; ++i) {
        const unsigned index = coefficient_index(i);
        const uint32_t a = montgomery<q0>(first[index], inverse0.values[i % period]);
        const uint32_t b = montgomery<q1>(second[index], inverse1.values[i % period]);
        const uint32_t delta = b >= a ? b - a : b + q1 - a;
        int64_t coefficient = a + uint64_t{q0} * montgomery<q1>(delta, crt_inverse);
        if (centered && coefficient > product / 2) coefficient -= product;
        invalid |= coefficient > limit || coefficient < (centered ? -limit : 0);
        const unsigned width = position(i + 1) - position(i);
        const int64_t value = coefficient + carry;
        first[index] = static_cast<uint32_t>(value) & ((1u << width) - 1);
        carry = value >> width;
    }
    finish(first, words_out, carry, invalid);
}
#else
constexpr unsigned vector_width = 8;
using Vec = aie::vector<uint32_t, vector_width>;

template <uint32_t Q>
Vec montgomery(const Vec& a, const Vec& b) {
    const auto words = aie::vector_cast<uint32_t>(aie::mul<acc64>(a, b));
    const Vec low = aie::filter_even(words);
    const auto low16 = aie::pack(aie::bit_and(uint32_t{65535}, low));
    const auto k = aie::broadcast<uint16_t, vector_width>(uint16_t((Q - 1) >> 16));
    const Vec shifted = aie::mul<acc32>(low16, k).to_vector<uint32_t>();
    const Vec m = aie::sub(aie::upshift(shifted, 16), low);
    const auto correction = aie::vector_cast<uint32_t>(aie::mul<acc64>(m, aie::broadcast<uint32_t, vector_width>(Q)));
    const Vec carry = aie::select(aie::zeros<uint32_t, vector_width>(), aie::broadcast<uint32_t, vector_width>(1),
                                  aie::neq(low, uint32_t{0}));
    const Vec value = aie::add(aie::add(aie::filter_odd(words), aie::filter_odd(correction)), carry);
    return aie::select(aie::sub(value, Q), value, aie::lt(value, Q));
}

struct alignas(aie::vector_decl_align) PackedInverse {
    uint32_t values[period][vector_width]{};
    template <typename Table>
    constexpr PackedInverse(const Table& table) {
        for (unsigned start = 0; start < period; ++start) {
            for (unsigned i = 0; i < vector_width; ++i) {
                values[start][i] = table.values[(start + i / lanes) % period];
            }
        }
    }
};
constexpr PackedInverse packed0(inverse0), packed1(inverse1);

void reconstruct_plane(uint32_t* first, const uint32_t* second, uint32_t* output, unsigned plane, bool fusion) {
    const bool centered = fusion && plane == 3;
    const int64_t limit = fusion && plane == 2 ? 2 * bound : bound;
    int64_t carry[lanes]{};
    uint32_t invalid[lanes]{};
    constexpr unsigned block = vector_width / lanes;
    alignas(aie::vector_decl_align) uint32_t low_words[vector_width], high_words[vector_width];
    for (unsigned i = 0; i < length; i += block) {
#ifdef CRT_SEGMENT_TRACE_REGIONS
        event0();
#endif
        const unsigned start = i % period;
        const unsigned offset = i * lanes;
        const Vec a = montgomery<q0>(aie::load_v<vector_width>(first + offset),
                                      aie::load_v<vector_width>(packed0.values[start]));
        const Vec b = montgomery<q1>(aie::load_v<vector_width>(second + offset),
                                      aie::load_v<vector_width>(packed1.values[start]));
        const Vec diff = aie::sub(b, a);
        const Vec delta = aie::select(diff, aie::add(diff, q1), aie::lt(b, a));
        const Vec scaled = montgomery<q1>(delta, aie::broadcast<uint32_t, vector_width>(crt_inverse));
        const auto words = aie::vector_cast<uint32_t>(aie::mul<acc64>(scaled, aie::broadcast<uint32_t, vector_width>(q0)));
        const Vec low = aie::add(aie::filter_even(words), a);
        const Vec overflow = aie::select(aie::zeros<uint32_t, vector_width>(),
                                         aie::broadcast<uint32_t, vector_width>(1), aie::lt(low, a));
        aie::store_v(low_words, low);
        aie::store_v(high_words, aie::add(aie::filter_odd(words), overflow));
#ifdef CRT_SEGMENT_TRACE_REGIONS
        event1();
        event0();
#endif
        for (unsigned j = 0; j < vector_width; ++j) {
            const unsigned lane = j % lanes;
            const unsigned width = (i + j / lanes) % period == 0 ? 22 : 21;
            int64_t coefficient = (uint64_t{high_words[j]} << 32) | low_words[j];
            if (centered && coefficient > product / 2) coefficient -= product;
            invalid[lane] |= coefficient > limit || coefficient < (centered ? -limit : 0);
            const int64_t value = coefficient + carry[lane];
            first[offset + j] = static_cast<uint32_t>(value) & ((1u << width) - 1);
            carry[lane] = value >> width;
        }
#ifdef CRT_SEGMENT_TRACE_REGIONS
        event1();
#endif
    }
#ifdef CRT_SEGMENT_TRACE_REGIONS
    event0();
#endif
    for (unsigned lane = 0; lane < lanes; ++lane) {
        finish(first + lane, output + (lane * planes + plane) * stride, carry[lane], invalid[lane]);
    }
#ifdef CRT_SEGMENT_TRACE_REGIONS
    event1();
#endif
}
#endif
}  // namespace

#ifdef CRT_SEGMENT
extern "C" void crt768_segment_reconstruct(uint32_t* q0_values, const uint32_t* q1_values, uint32_t* output,
                                           int32_t phase) {
    const unsigned output_planes = phase == 0 ? 4 : phase == 1 ? 3 : 1;
    const bool fusion = phase == 0;
#if defined(CRT_SEGMENT_TRACE) && !defined(CRT_SEGMENT_TRACE_REGIONS)
    event0();
#endif
#else
extern "C" void crt768_reconstruct(uint32_t* q0_values, const uint32_t* q1_values, uint32_t* output) {
    constexpr unsigned output_planes = planes;
    constexpr bool fusion = planes == 4;
#endif
    for (unsigned plane = 0; plane < output_planes; ++plane) {
#ifdef CRT_SEGMENT_VECTOR
        const unsigned offset = plane * length * lanes;
        reconstruct_plane(q0_values + offset, q1_values + offset, output, plane, fusion);
#else
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const unsigned offset = plane * length * lanes + lane;
            reconstruct(q0_values + offset, q1_values + offset, output + (lane * planes + plane) * stride, plane, fusion);
        }
#endif
    }
#if defined(CRT_SEGMENT_TRACE) && !defined(CRT_SEGMENT_TRACE_REGIONS)
    event1();
#endif
}
