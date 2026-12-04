#define NOCPP
#include <stdint.h>
#include <type_traits>
#include <aie_api/aie.hpp>

namespace {
constexpr unsigned length = 1u << NTT_LOG_LENGTH;
constexpr unsigned lanes = NTT_LANES;
constexpr uint32_t modulus = NTT_MODULUS;
constexpr bool wide_prime = modulus >= (1u << 16);
constexpr bool narrow_sum = modulus < (1u << 14);
constexpr unsigned radix_bits = wide_prime ? 32 : narrow_sum ? 15 : 16;
constexpr uint32_t radix_mod = (uint64_t{1} << radix_bits) % modulus;
using Coefficient = std::conditional_t<wide_prime, uint32_t,
                    std::conditional_t<modulus < (1u << 15), int16_t, uint16_t>>;
static_assert((modulus - 1) % length == 0);
static_assert((uint64_t{modulus - 1} * (modulus - 1)) % (uint64_t{1} << radix_bits) == 0);

#if NTT_MODULUS >= 65536
static_assert(modulus == 2013265921 && lanes == 1);
using Vec = Coefficient;

Vec load(const Coefficient* source) { return *source; }
void store(Coefficient* target, Vec value) { *target = value; }
Vec splat(Coefficient value) { return value; }

Vec add_mod(Vec a, Vec b) {
    const uint32_t sum = a + b;
    return sum < modulus ? sum : sum - modulus;
}

Vec subtract_mod(Vec a, Vec b) { return a >= b ? a - b : a + modulus - b; }

Vec montgomery(Vec a, Vec b) {
    const uint64_t product = uint64_t{a} * b;
    const uint32_t low = static_cast<uint32_t>(product);
    // q = 2^31 - 2^27 + 1 and -q^-1 = q - 2 mod 2^32.
    const uint32_t m = (low << 31) - (low << 27) - low;
    const uint64_t correction = (uint64_t{m} << 31) - (uint64_t{m} << 27) + m;
    const uint32_t reduced = static_cast<uint32_t>((product + correction) >> 32);
    return reduced < modulus ? reduced : reduced - modulus;
}
#else
constexpr unsigned vector_lanes = 8;
constexpr int32_t radix_mask = (1 << radix_bits) - 1;
static_assert(lanes == 1 || lanes == 2 || lanes == 4 || lanes == 8);

using Vec = aie::vector<Coefficient, vector_lanes>;
using Wide = aie::vector<int32_t, vector_lanes>;

Vec load(const Coefficient* source) {
    if constexpr (lanes == vector_lanes) {
        return aie::load_v<vector_lanes>(source);
    } else {
        Vec value = aie::zeros<Coefficient, vector_lanes>();
        #pragma clang loop unroll(full)
        for (unsigned i = 0; i < lanes; ++i) {
            value.set(source[i], i);
        }
        return value;
    }
}

void store(Coefficient* target, const Vec& value) {
    if constexpr (lanes == vector_lanes) {
        aie::store_v(target, value);
    } else {
        #pragma clang loop unroll(full)
        for (unsigned i = 0; i < lanes; ++i) {
            target[i] = value.get(i);
        }
    }
}

Vec splat(Coefficient value) { return aie::broadcast<Coefficient, vector_lanes>(value); }

template <typename V>
V canonical(const V& reduced) {
    using Word = typename V::value_type;
    const V difference = aie::sub(reduced, Word(modulus));
    return aie::select(difference, reduced, aie::lt(difference, Word(0)));
}

template <typename V>
V nonnegative(const V& difference) {
    using Word = typename V::value_type;
    return aie::select(difference, aie::add(difference, Word(modulus)), aie::lt(difference, Word(0)));
}

Wide widen(const Vec& value) { return aie::unpack(value).cast_to<int32_t>(); }

Vec narrow(const Wide& value) {
    return aie::pack(value.cast_to<std::conditional_t<std::is_signed_v<Coefficient>, int32_t, uint32_t>>());
}

Vec add_mod(const Vec& a, const Vec& b) {
    if constexpr (narrow_sum) {
        return canonical(aie::add(a, b));
    } else {
        return narrow(canonical(aie::add(widen(a), widen(b))));
    }
}

Vec subtract_mod(const Vec& a, const Vec& b) {
    if constexpr (modulus < (1u << 15)) {
        return nonnegative(aie::sub(a, b));
    } else {
        return narrow(nonnegative(aie::sub(widen(a), widen(b))));
    }
}

template <typename V>
V times_modulus_minus_one(const V& value) {
    if constexpr (modulus == 12289) {
        return aie::add(aie::upshift(value, 12), aie::upshift(value, 13));
    } else if constexpr (modulus == 15361) {
        return aie::sub(aie::upshift(value, 14), aie::upshift(value, 10));
    } else if constexpr (modulus == 13313) {
        return aie::add(aie::add(aie::upshift(value, 13), aie::upshift(value, 12)), aie::upshift(value, 10));
    } else if constexpr (modulus == 18433) {
        return aie::add(aie::upshift(value, 14), aie::upshift(value, 11));
    } else {
        static_assert(modulus == 12289 || modulus == 15361 || modulus == 13313 || modulus == 18433 || modulus == 40961);
        return aie::add(aie::upshift(value, 15), aie::upshift(value, 13));
    }
}

Vec montgomery(const Vec& a, const Vec& b) {
    const Wide product = aie::mul<acc32>(a, b).to_vector<int32_t>();
    const Wide low = aie::bit_and(radix_mask, product);
    // -q^-1 = q - 2 mod R; the shifted term only uses bits below R / 2^10.
    const Wide m = aie::bit_and(radix_mask,
                              aie::sub(times_modulus_minus_one(aie::bit_and(radix_mask >> 10, low)), low));
    if constexpr (modulus < (1u << 15)) {
        const Wide correction = aie::add(m, times_modulus_minus_one(m));
        const Wide reduced = aie::downshift(aie::add(product, correction), radix_bits);
        if constexpr (narrow_sum) {
            return canonical(narrow(reduced));
        } else {
            return narrow(canonical(reduced));
        }
    } else {
        const auto unsigned_m = m.cast_to<uint32_t>();
        const auto correction = aie::add(unsigned_m, times_modulus_minus_one(unsigned_m));
        // The sum of the two 32-bit terms can carry out. Shift the terms separately.
        const auto low_sum = aie::add(low.cast_to<uint32_t>(), aie::bit_and(uint32_t(radix_mask), correction));
        const auto carry = aie::logical_downshift(low_sum, radix_bits);
        const auto high = aie::add(aie::logical_downshift(product.cast_to<uint32_t>(), radix_bits),
                                   aie::logical_downshift(correction, radix_bits));
        return narrow(canonical(aie::add(high, carry).cast_to<int32_t>()));
    }
}
#endif

constexpr uint32_t modular_product(uint32_t a, uint32_t b) { return uint64_t{a} * b % modulus; }

constexpr uint32_t modular_power(uint32_t base, unsigned exponent) {
    uint32_t value = 1;
    while (exponent) {
        if (exponent & 1) {
            value = modular_product(value, base);
        }
        base = modular_product(base, base);
        exponent >>= 1;
    }
    return value;
}
static_assert(modular_power(NTT_GENERATOR, (modulus - 1) / 2) == modulus - 1);

struct Twiddles {
    Coefficient values[length / 2] = {};

    constexpr explicit Twiddles(uint32_t generator) {
        const uint32_t root = modular_power(generator, (modulus - 1) / length);
        uint32_t value = radix_mod;
        for (auto& entry : values) {
            entry = static_cast<Coefficient>(value);
            value = modular_product(value, root);
        }
    }
};

constexpr Twiddles forward_roots(NTT_GENERATOR);
constexpr Twiddles inverse_roots(modular_power(NTT_GENERATOR, modulus - 2));

Coefficient inverse_root(unsigned index) {
    if constexpr (length * sizeof(Coefficient) >= 16384) {
        // w^-j = -w^(N/2-j) for 0 < j < N/2. Keep one table in the largest layouts.
        return index ? static_cast<Coefficient>(modulus - forward_roots.values[length / 2 - index]) : forward_roots.values[0];
    } else {
        return inverse_roots.values[index];
    }
}

void forward_dif(Coefficient* data) {
    for (unsigned span = length; span >= 2; span >>= 1) {
        const unsigned half = span >> 1;
        const unsigned stride = length / span;
        for (unsigned start = 0; start < length; start += span) {
            for (unsigned j = 0; j < half; ++j) {
                Coefficient* lo = data + (start + j) * lanes;
                Coefficient* hi = lo + half * lanes;
                const Vec a = load(lo);
                const Vec b = load(hi);
                const Vec root = splat(forward_roots.values[j * stride]);
                store(lo, add_mod(a, b));
                store(hi, montgomery(subtract_mod(a, b), root));
            }
        }
    }
}

void inverse_dit(Coefficient* data, Coefficient scale) {
    for (unsigned span = 2; span <= length; span <<= 1) {
        const unsigned half = span >> 1;
        const unsigned stride = length / span;
        for (unsigned start = 0; start < length; start += span) {
            for (unsigned j = 0; j < half; ++j) {
                Coefficient* lo = data + (start + j) * lanes;
                Coefficient* hi = lo + half * lanes;
                const Vec a = load(lo);
                const Vec root = splat(inverse_root(j * stride));
                const Vec b = montgomery(load(hi), root);
                store(lo, add_mod(a, b));
                store(hi, subtract_mod(a, b));
            }
        }
    }
    const Vec factor = splat(scale);
    for (unsigned i = 0; i < length * lanes; i += lanes) {
        store(data + i, montgomery(load(data + i), factor));
    }
}

void copy_reversed(const Coefficient* source, Coefficient* target) {
    unsigned reverse = 0;
    for (unsigned i = 0; i < length; ++i) {
        store(target + reverse * lanes, load(source + i * lanes));
        unsigned bit = length >> 1;
        while (bit && (reverse & bit)) {
            reverse ^= bit;
            bit >>= 1;
        }
        reverse ^= bit;
    }
}
}  // namespace

extern "C" void ntt_prime(Coefficient* source, Coefficient* target) {
    constexpr uint32_t inverse_length = modular_power(length, modulus - 2);
    // The input is a tile-local FIFO object owned exclusively by this worker.
#if NTT_OPERATION == 0
    forward_dif(source);
    copy_reversed(source, target);
#elif NTT_OPERATION == 1
    copy_reversed(source, target);
    inverse_dit(target, modular_product(inverse_length, radix_mod));
#elif NTT_OPERATION == 2
    Coefficient* other = source + length * lanes;
    forward_dif(source);
    forward_dif(other);
    for (unsigned i = 0; i < length * lanes; i += lanes) {
        store(target + i, montgomery(load(source + i), load(other + i)));
    }
    // The pointwise Montgomery product introduced R^-1. Absorb R into the final scale.
    constexpr uint32_t scale = modular_product(modular_product(inverse_length, radix_mod), radix_mod);
    inverse_dit(target, scale);
#else
#error Unsupported NTT_OPERATION
#endif
}
