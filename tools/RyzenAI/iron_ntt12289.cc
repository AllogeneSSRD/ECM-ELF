#define NOCPP
#include <stdint.h>
#include <aie_api/aie.hpp>

namespace {
constexpr unsigned log_length = NTT_LOG_LENGTH;
constexpr unsigned length = 1u << log_length;
constexpr unsigned lanes = 8;
constexpr int16_t modulus = 12289;
constexpr int32_t radix = 1 << 15;
static_assert((modulus - 1) % length == 0);

using Vec = aie::vector<int16_t, lanes>;
using Wide = aie::vector<int32_t, lanes>;

constexpr int32_t modular_power(int32_t base, unsigned exponent) {
    int32_t value = 1;
    while (exponent) {
        if (exponent & 1) {
            value = value * base % modulus;
        }
        base = base * base % modulus;
        exponent >>= 1;
    }
    return value;
}

struct Twiddles {
    int16_t values[length / 2] = {};

    constexpr explicit Twiddles(int32_t generator) {
        const int32_t root = modular_power(generator, (modulus - 1) / length);
        int32_t value = radix % modulus;
        for (auto& entry : values) {
            entry = int16_t(value);
            value = value * root % modulus;
        }
    }
};

constexpr Twiddles forward_roots(11);
constexpr Twiddles inverse_roots(modular_power(11, modulus - 2));

Vec canonical(const Vec& reduced) {
    const Vec difference = aie::sub(reduced, modulus);
    return aie::select(difference, reduced, aie::lt(difference, int16_t(0)));
}

Vec subtract_mod(const Vec& a, const Vec& b) {
    const Vec difference = aie::sub(a, b);
    return aie::select(difference, aie::add(difference, modulus), aie::lt(difference, int16_t(0)));
}

// q = 1 + 3*2^12 and -q^-1 = -1 + 3*2^12 mod 2^15.
// All intermediates below fit positive signed 32 bits after masking m.
Vec montgomery(const Vec& a, const Vec& b) {
    const Wide product = aie::mul<acc32>(a, b).to_vector<int32_t>();
    const Wide low = aie::bit_and(radix - 1, product);
    const Wide m = aie::bit_and(radix - 1, aie::sub(
        aie::add(aie::upshift(low, 12), aie::upshift(low, 13)), low));
    const Wide correction = aie::add(m, aie::add(aie::upshift(m, 12), aie::upshift(m, 13)));
    return canonical(aie::pack(aie::downshift(aie::add(product, correction), 15)));
}

void forward_dif(int16_t* data) {
    for (unsigned span = length; span >= 2; span >>= 1) {
        const unsigned half = span >> 1;
        const unsigned stride = length / span;
        for (unsigned start = 0; start < length; start += span) {
            for (unsigned j = 0; j < half; ++j) {
                int16_t* lo = data + (start + j) * lanes;
                int16_t* hi = lo + half * lanes;
                const Vec a = aie::load_v<lanes>(lo);
                const Vec b = aie::load_v<lanes>(hi);
                const Vec root = aie::broadcast<int16_t, lanes>(forward_roots.values[j * stride]);
                aie::store_v(lo, canonical(aie::add(a, b)));
                aie::store_v(hi, montgomery(subtract_mod(a, b), root));
            }
        }
    }
}

void inverse_dit(int16_t* data, int16_t scale) {
    for (unsigned span = 2; span <= length; span <<= 1) {
        const unsigned half = span >> 1;
        const unsigned stride = length / span;
        for (unsigned start = 0; start < length; start += span) {
            for (unsigned j = 0; j < half; ++j) {
                int16_t* lo = data + (start + j) * lanes;
                int16_t* hi = lo + half * lanes;
                const Vec a = aie::load_v<lanes>(lo);
                const Vec root = aie::broadcast<int16_t, lanes>(inverse_roots.values[j * stride]);
                const Vec b = montgomery(aie::load_v<lanes>(hi), root);
                aie::store_v(lo, canonical(aie::add(a, b)));
                aie::store_v(hi, subtract_mod(a, b));
            }
        }
    }
    const Vec factor = aie::broadcast<int16_t, lanes>(scale);
    for (unsigned i = 0; i < length * lanes; i += lanes) {
        aie::store_v(data + i, montgomery(aie::load_v<lanes>(data + i), factor));
    }
}

void copy_reversed(const int16_t* source, int16_t* target) {
    unsigned reverse = 0;
    for (unsigned i = 0; i < length; ++i) {
        aie::store_v(target + reverse * lanes, aie::load_v<lanes>(source + i * lanes));
        unsigned bit = length >> 1;
        while (bit && (reverse & bit)) {
            reverse ^= bit;
            bit >>= 1;
        }
        reverse ^= bit;
    }
}
}  // namespace

extern "C" void ntt_12289(int16_t* source, int16_t* target) {
    constexpr int32_t inverse_length = modular_power(length, modulus - 2);
    // The input is a tile-local FIFO object owned exclusively by this worker.
#if NTT_OPERATION == 0
    forward_dif(source);
    copy_reversed(source, target);
#elif NTT_OPERATION == 1
    copy_reversed(source, target);
    inverse_dit(target, inverse_length * (radix % modulus) % modulus);
#elif NTT_OPERATION == 2
    int16_t* other = source + length * lanes;
    forward_dif(source);
    forward_dif(other);
    for (unsigned i = 0; i < length * lanes; i += lanes) {
        aie::store_v(target + i, montgomery(aie::load_v<lanes>(source + i), aie::load_v<lanes>(other + i)));
    }
    // The pointwise Montgomery product introduced R^-1. Absorb R into the final scale.
    constexpr int32_t scale = inverse_length * (radix % modulus) % modulus * (radix % modulus) % modulus;
    inverse_dit(target, scale);
#else
#error Unsupported NTT_OPERATION
#endif
}
