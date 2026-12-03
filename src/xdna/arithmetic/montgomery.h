#pragma once

#include <stdint.h>
#include <aie_api/aie.hpp>

#ifndef XDNA_MONT_LIMBS
#define XDNA_MONT_LIMBS 35
#endif
#ifndef XDNA_MONT_LANES
#define XDNA_MONT_LANES 32
#endif

namespace xdna::montgomery {
constexpr unsigned limbs = XDNA_MONT_LIMBS;
constexpr unsigned lanes = XDNA_MONT_LANES;
constexpr unsigned limb_bits = 15;
constexpr int32_t mask = (1 << limb_bits) - 1;
constexpr unsigned words = limbs * lanes;

using Limb = aie::vector<int16_t, lanes>;
using Wide = aie::vector<int32_t, lanes>;

inline Limb low_word(const Wide& value) {
    return aie::pack(aie::bit_and(mask, value));
}

inline Limb high_word(const Wide& value) {
    return aie::pack(aie::downshift(value, limb_bits));
}

inline Wide multiply_add(const Limb& a, const Limb& b, const Limb& word, const Limb& carry) {
    const Wide product = aie::mul<acc32>(a, b).to_vector<int32_t>();
    return aie::add(product, aie::add(aie::unpack(word), aie::unpack(carry)));
}

// Both inputs are canonical, limb-major Montgomery residues. The output may alias either input.
inline void multiply(const int16_t* a, const int16_t* b, const int16_t* modulus,
                     int16_t inverse, int16_t* out) {
    const Limb zero = aie::zeros<int16_t, lanes>();
    Limb t[limbs + 1];
    for (unsigned j = 0; j <= limbs; ++j) {
        t[j] = zero;
    }
    const Limb inverse_lanes = aie::broadcast<int16_t, lanes>(inverse);
    for (unsigned i = 0; i < limbs; ++i) {
        const Limb bi = aie::load_v<lanes>(b + i * lanes);
        Limb carry = zero;
        for (unsigned j = 0; j < limbs; ++j) {
            const Limb aj = aie::load_v<lanes>(a + j * lanes);
            const Wide sum = multiply_add(aj, bi, t[j], carry);
            t[j] = low_word(sum);
            carry = high_word(sum);
        }
        const Wide top = aie::add(aie::unpack(t[limbs]), aie::unpack(carry));

        const Limb correction = low_word(aie::mul<acc32>(t[0], inverse_lanes).to_vector<int32_t>());
        const Limb first = aie::broadcast<int16_t, lanes>(modulus[0]);
        carry = high_word(multiply_add(correction, first, t[0], zero));
        for (unsigned j = 1; j < limbs; ++j) {
            const Limb nj = aie::broadcast<int16_t, lanes>(modulus[j]);
            const Wide sum = multiply_add(correction, nj, t[j], carry);
            t[j - 1] = low_word(sum);
            carry = high_word(sum);
        }
        const Wide last = aie::add(aie::unpack(low_word(top)), aie::unpack(carry));
        t[limbs - 1] = low_word(last);
        t[limbs] = aie::add(high_word(top), high_word(last));
    }

    Limb borrow = zero;
    const Limb one = aie::broadcast<int16_t, lanes>(1);
    for (unsigned j = 0; j < limbs; ++j) {
        // The signed difference is in [-32768, 32767] before masking to a limb.
        const Limb nj = aie::broadcast<int16_t, lanes>(modulus[j]);
        const Limb delta = aie::sub(aie::sub(t[j], nj), borrow);
        aie::store_v(out + j * lanes, aie::bit_and(int16_t(mask), delta));
        borrow = aie::select(zero, one, aie::lt(delta, zero));
    }
    const auto reduce = aie::ge(t[limbs], borrow);
    for (unsigned j = 0; j < limbs; ++j) {
        aie::store_v(out + j * lanes, aie::select(t[j], aie::load_v<lanes>(out + j * lanes), reduce));
    }
}
}  // namespace xdna::montgomery
