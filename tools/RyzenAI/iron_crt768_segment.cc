#include "iron_crt768_weights.h"
#ifdef SEGMENT_TRACE
#include <aie_api/aie.hpp>
#endif

namespace {
using namespace crt768;
constexpr unsigned stride = 516;
constexpr unsigned packet_words = 4 * stride;
constexpr unsigned slot_count = SEGMENT_SLOTS;

void copy_words(uint32_t* dst, const uint32_t* src, unsigned count = words) {
    for (unsigned i = 0; i < count; ++i) dst[i] = src[i];
}

void fold_carry(uint32_t* out, uint32_t carry) {
    while (carry) {
        for (unsigned i = 0; i < words && carry; ++i) {
            const uint32_t sum = out[i] + carry;
            carry = sum < out[i];
            out[i] = sum;
        }
    }
    uint32_t all = UINT32_MAX;
    for (unsigned i = 0; i < words; ++i) all &= out[i];
    if (all == UINT32_MAX) {
        for (unsigned i = 0; i < words; ++i) out[i] = 0;
    }
}

[[gnu::noinline]] void add(uint32_t* out, const uint32_t* a, const uint32_t* b) {
    uint32_t carry = 0;
    for (unsigned i = 0; i < words; ++i) {
        const uint32_t low = a[i], sum = low + b[i], result = sum + carry;
        carry = (sum < low) | (result < sum);
        out[i] = result;
    }
    fold_carry(out, carry);
}

[[gnu::noinline]] void subtract(uint32_t* out, const uint32_t* a, const uint32_t* b) {
    uint32_t borrow = 0;
    for (unsigned i = 0; i < words; ++i) {
        const uint32_t low = a[i], high = b[i], diff = low - high;
        out[i] = diff - borrow;
        borrow = (low < high) | (diff < borrow);
    }
    // Restore the Mersenne modulus: the wrapped base-2 result already includes 2^p.
    for (unsigned i = 0; i < words && borrow; ++i) {
        borrow = out[i]-- == 0;
    }
}

[[gnu::noinline]] void scale_delta(uint32_t* out, const uint32_t* delta, uint32_t sigma) {
    uint64_t carry = 0;
    for (unsigned i = 0; i < words; ++i) {
        const uint64_t value = uint64_t{delta[i]} * sigma + carry;
        out[(i + words - 1) % words] = static_cast<uint32_t>(value);
        carry = value >> 32;
    }
    // The extra product limb also lands at the top after division by 2^32.
    const uint32_t top = out[words - 1];
    out[words - 1] += static_cast<uint32_t>(carry);
    fold_carry(out, out[words - 1] < top);
}

[[gnu::noinline]] void emit(uint32_t* a, uint32_t* b, unsigned plane, const uint32_t* in) {
#ifdef SEGMENT_COMMON
    copy_words(a + plane * words, in);
#else
    a += plane * length;
    b += plane * length;
    constexpr uint32_t w00 = weight<q0, alpha0>(0, 0);
    constexpr uint32_t w01 = weight<q0, alpha0>(1, 22);
    constexpr uint32_t w02 = weight<q0, alpha0>(2, 43);
    constexpr uint32_t w10 = weight<q1, alpha1>(0, 0);
    constexpr uint32_t w11 = weight<q1, alpha1>(1, 22);
    constexpr uint32_t w12 = weight<q1, alpha1>(2, 43);
    // The digit positions in every pair of 32-bit limbs are 0, 22, 43.
    for (unsigned i = 0, j = 0; i < words; i += 2, j += 3) {
        const auto [x, y, z] = unpack(in[i], in[i + 1]);
        a[j] = montgomery<q0>(x, w00);
        a[j + 1] = montgomery<q0>(y, w01);
        a[j + 2] = montgomery<q0>(z, w02);
        b[j] = montgomery<q1>(x, w10);
        b[j + 1] = montgomery<q1>(y, w11);
        b[j + 2] = montgomery<q1>(z, w12);
    }
#endif
}

#ifdef SEGMENT_PREPARE
void prepare_curve(uint32_t* state, const uint32_t* previous, uint32_t* a, uint32_t* b, int32_t phase) {
    uint32_t* points = state + 4;
    uint32_t temporary[words];
    if (phase == 0) {
        const unsigned bit = state[1] & 1;
        state[1] >>= 1;
        state[3] = bit;
        for (unsigned pair = 0; pair < 2; ++pair) {
            const uint32_t* point = points + 2 * words * (pair ^ bit);
            add(temporary, point, point + words);
            emit(a, b, 2 * pair, temporary);
            subtract(temporary, point, point + words);
            emit(a, b, 2 * pair + 1, temporary);
        }
    } else if (phase == 1) {
        // Delay reducing the cross terms into squares until the previous CRT is complete.
        const uint32_t* aa = previous, *bb = previous + stride;
        copy_words(points, bb);
        subtract(points + words, aa, bb);
        emit(a, b, 0, previous + 2 * stride);
        emit(a, b, 1, previous + 3 * stride);
        emit(a, b, 2, aa);
        emit(a, b, 3, bb);
        for (unsigned i = 0; i < 4; ++i) state[2] |= previous[i * stride + words];
    } else {
        scale_delta(temporary, points + words, state[0]);
        add(temporary, points, temporary);
        emit(a, b, 0, points + words);
        emit(a, b, 1, temporary);
        copy_words(points, previous + 2 * stride);  // Xdouble.
        copy_words(points + 2 * words, previous);  // Xadd.
        add(points + 3 * words, previous + stride, previous + stride);
        for (unsigned i = 0; i < 3; ++i) state[2] |= previous[i * stride + words];
    }
}
#else
void finish_curve(uint32_t* state, const uint32_t* input) {
    uint32_t* points = state + 4;
    copy_words(points + words, input);
    state[2] |= input[words];
    if (state[3]) {
        for (unsigned i = 0; i < 2 * words; ++i) {
            const uint32_t t = points[i];
            points[i] = points[i + 2 * words];
            points[i + 2 * words] = t;
        }
    }
}
#endif
}  // namespace

#ifdef SEGMENT_PREPARE
extern "C" void crt768_segment_prepare(uint32_t* state, const uint32_t* previous, uint32_t* a, uint32_t* b,
                                       int32_t phase) {
#ifdef SEGMENT_TRACE
    event0();
#endif
#ifdef SEGMENT_COMMON
    for (unsigned lane = 0; lane < slot_count; ++lane) {
        prepare_curve(state + lane * packet_words, previous + lane * packet_words, a + lane * 4 * words, b, phase);
    }
#else
    static_assert(slot_count == 1);
    prepare_curve(state, previous, a, b, phase);
#endif
#ifdef SEGMENT_TRACE
    event1();
#endif
}

#else
extern "C" void crt768_segment_state(uint32_t* state, const uint32_t* input, int32_t finish_bit) {
#ifdef SEGMENT_TRACE
    event0();
#endif
    if (!finish_bit) {
        copy_words(state, input, packet_words * slot_count);
    } else {
        for (unsigned lane = 0; lane < slot_count; ++lane) {
            finish_curve(state + lane * packet_words, input + lane * packet_words);
        }
    }
#ifdef SEGMENT_TRACE
    event1();
#endif
}
#endif
