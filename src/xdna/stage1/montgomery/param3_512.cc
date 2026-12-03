#define NOCPP
#include "montgomery512.h"

namespace {
using namespace xdna::montgomery512;

constexpr unsigned header_words = 192;
constexpr unsigned state_words = 4 * words;

Limb subtract_words(const int16_t* a, const int16_t* b, int16_t* out, bool broadcast_b) {
    const Limb zero = aie::zeros<int16_t, lanes>();
    const Limb one = aie::broadcast<int16_t, lanes>(1);
    Limb borrow = zero;
    for (unsigned j = 0; j < limbs; ++j) {
        const Limb bj = broadcast_b ? aie::broadcast<int16_t, lanes>(b[j]) : aie::load_v<lanes>(b + j * lanes);
        const Limb delta = aie::sub(aie::sub(aie::load_v<lanes>(a + j * lanes), bj), borrow);
        borrow = aie::select(zero, one, aie::lt(delta, zero));
        aie::store_v(out + j * lanes, aie::bit_and(int16_t(mask), delta));
    }
    return borrow;
}

void add(const int16_t* a, const int16_t* b, const int16_t* modulus, int16_t* out) {
    Limb carry = aie::zeros<int16_t, lanes>();
    for (unsigned j = 0; j < words; j += lanes) {
        const Wide sum = aie::add(aie::add(aie::unpack(aie::load_v<lanes>(a + j)),
                                           aie::unpack(aie::load_v<lanes>(b + j))), aie::unpack(carry));
        aie::store_v(out + j, low_word(sum));
        carry = high_word(sum);
    }
    alignas(64) int16_t difference[words];
    const auto reduce = aie::ge(carry, subtract_words(out, modulus, difference, true));
    for (unsigned j = 0; j < words; j += lanes) {
        aie::store_v(out + j, aie::select(aie::load_v<lanes>(out + j),
                                          aie::load_v<lanes>(difference + j), reduce));
    }
}

void subtract(const int16_t* a, const int16_t* b, const int16_t* modulus, int16_t* out) {
    const Limb zero = aie::zeros<int16_t, lanes>();
    const auto restore = aie::neq(subtract_words(a, b, out, false), zero);
    Limb carry = zero;
    for (unsigned j = 0; j < limbs; ++j) {
        const Limb correction = aie::select(zero, aie::broadcast<int16_t, lanes>(modulus[j]), restore);
        const Wide sum = aie::add(aie::add(aie::unpack(aie::load_v<lanes>(out + j * lanes)),
                                           aie::unpack(correction)), aie::unpack(carry));
        aie::store_v(out + j * lanes, low_word(sum));
        carry = high_word(sum);
    }
}

struct Scratch {
    alignas(64) int16_t ap[words], am[words], bp[words], bm[words];
};

// Overwrite A with 2A and B with A+B, using the fixed differential point (2:1).
void step(int16_t* ax, int16_t* az, int16_t* bx, int16_t* bz, const int16_t* a24,
          const int16_t* modulus, int16_t inverse, Scratch& temp) {
    auto& [ap, am, bp, bm] = temp;
    add(ax, az, modulus, ap);
    subtract(ax, az, modulus, am);
    add(bx, bz, modulus, bp);
    subtract(bx, bz, modulus, bm);

    multiply(bm, ap, modulus, inverse, bm);
    multiply(bp, am, modulus, inverse, bp);
    add(bm, bp, modulus, bx);
    subtract(bm, bp, modulus, bz);
    multiply(bx, bx, modulus, inverse, bx);
    multiply(bz, bz, modulus, inverse, bz);
    add(bz, bz, modulus, bz);

    multiply(ap, ap, modulus, inverse, ap);
    multiply(am, am, modulus, inverse, am);
    multiply(ap, am, modulus, inverse, ax);
    subtract(ap, am, modulus, bp);
    multiply(a24, bp, modulus, inverse, bm);
    add(am, bm, modulus, bm);
    multiply(bp, bm, modulus, inverse, az);
}
}  // namespace

extern "C" void param3_ladder_512(const int16_t* input, int16_t* output) {
    const int16_t inverse = input[limbs];
    const unsigned steps = input[limbs + 1];
    const int16_t* bits = input + limbs + 2;
    const int16_t* a24 = input + header_words;
    const int16_t* state = a24 + words;
    for (unsigned j = 0; j < state_words; j += lanes) {
        aie::store_v(output + j, aie::load_v<lanes>(state + j));
    }

    Scratch temp;
    for (unsigned i = 0; i < steps; ++i) {
        const unsigned doubled = bits[i] ? 2 * words : 0;
        const unsigned added = 2 * words - doubled;
        step(output + doubled, output + doubled + words, output + added, output + added + words,
             a24, input, inverse, temp);
    }
}
