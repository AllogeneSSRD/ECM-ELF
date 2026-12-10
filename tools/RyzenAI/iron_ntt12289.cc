#define NOCPP
#include <stdint.h>
#include <type_traits>
#include <aie_api/aie.hpp>
#if NTT_OPERATION == 9
#include "iron_crt768_weights.h"
#endif

#ifndef NTT_ENTRY
#define NTT_ENTRY ntt_prime
#endif

namespace {
constexpr unsigned length = NTT_LENGTH;
constexpr unsigned radix = length % 3 == 0 ? 3 : 1;
constexpr unsigned plane = length / radix;
constexpr unsigned lanes = NTT_LANES;
constexpr unsigned vector_lanes = 8;
constexpr uint32_t modulus = NTT_MODULUS;
constexpr bool wide_prime = modulus >= (1u << 16);
constexpr bool narrow_sum = modulus < (1u << 14);
constexpr unsigned radix_bits = wide_prime ? 32 : narrow_sum ? 15 : 16;
constexpr uint32_t radix_mod = (uint64_t{1} << radix_bits) % modulus;
using Coefficient = std::conditional_t<wide_prime, uint32_t,
                    std::conditional_t<modulus < (1u << 15), int16_t, uint16_t>>;
static_assert((modulus - 1) % length == 0 && !(plane & (plane - 1)));
static_assert(modulus < (1u << 31));
static_assert(modulus == 536903681 ||
              (uint64_t{modulus - 1} * (modulus - 1)) % (uint64_t{1} << radix_bits) == 0);

#if NTT_MODULUS >= 65536 && NTT_LANES == 1 && NTT_OPERATION != 8 && NTT_OPERATION != 9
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
    const uint32_t m = modulus == 536903681 ? (low << 15) - (low << 29) - low : low * (modulus - 2);
    const uint64_t correction = uint64_t{m} * modulus;
    const uint32_t reduced = static_cast<uint32_t>((product + correction) >> 32);
    return reduced < modulus ? reduced : reduced - modulus;
}
#else
static_assert(lanes == 1 || lanes == 2 || lanes == 4 || lanes == 8);

using Vec = aie::vector<Coefficient, vector_lanes>;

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

#if NTT_MODULUS >= 65536

Vec canonical(const Vec& value) {
    return aie::select(aie::sub(value, modulus), value, aie::lt(value, modulus));
}

Vec add_mod(const Vec& a, const Vec& b) { return canonical(aie::add(a, b)); }

Vec subtract_mod(const Vec& a, const Vec& b) {
    const Vec difference = aie::sub(a, b);
    return aie::select(difference, aie::add(difference, modulus), aie::lt(a, b));
}

Vec montgomery(const Vec& a, const Vec& b) {
    if constexpr (modulus == 65537) {
        // R = 2^32 = 1 mod 65537. Multiply low 16-bit words and fold at bit 16.
        // Canonical 65536 represents -1 and must be handled before discarding that bit.
        const auto lo_a = aie::pack(aie::bit_and(uint32_t{65535}, a));
        const auto lo_b = aie::pack(aie::bit_and(uint32_t{65535}, b));
        const Vec product = aie::mul<acc32>(lo_a, lo_b).to_vector<uint32_t>();
        const Vec folded = subtract_mod(aie::bit_and(uint32_t{65535}, product), aie::logical_downshift(product, 16));
        const Vec with_b = aie::select(folded, subtract_mod(splat(0), a), aie::eq(b, modulus - 1));
        return aie::select(with_b, subtract_mod(splat(0), b), aie::eq(a, modulus - 1));
    }
    const auto words = aie::vector_cast<uint32_t>(aie::mul<acc64>(a, b));
    const Vec low = aie::filter_even(words);
    Vec m;
    if constexpr (modulus == 2013265921) {
        m = aie::sub(aie::sub(aie::upshift(low, 31), aie::upshift(low, 27)), low);
    } else if constexpr (modulus == 536903681) {
        m = aie::sub(aie::sub(aie::upshift(low, 15), aie::upshift(low, 29)), low);
    } else {
        // q = k*2^16 + 1 gives -q^-1 = k*2^16 - 1 mod 2^32.
        const auto low16 = aie::pack(aie::bit_and(uint32_t{65535}, low));
        const auto k = aie::broadcast<uint16_t, vector_lanes>(uint16_t((modulus - 1) >> 16));
        const Vec shifted = aie::mul<acc32>(low16, k).to_vector<uint32_t>();
        m = aie::sub(aie::upshift(shifted, 16), low);
    }
    const auto correction = aie::vector_cast<uint32_t>(aie::mul<acc64>(m, splat(modulus)));
    // The two low words cancel modulo 2^32. Their sum carries iff low is nonzero.
    const Vec carry = aie::select(splat(0), splat(1), aie::neq(low, uint32_t{0}));
    const Vec high = aie::add(aie::filter_odd(words), aie::filter_odd(correction));
    return canonical(aie::add(high, carry));
}
#else
constexpr int32_t radix_mask = (1 << radix_bits) - 1;
using Wide = aie::vector<int32_t, vector_lanes>;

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
    Coefficient values[radix == 3 ? 2 * plane : length / 2] = {};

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

#ifdef NTT_SHOUP_ROOTS
static_assert(wide_prime && modulus < (1u << 31));
constexpr uint32_t inverse_radix = modular_power(radix_mod, modulus - 2);
constexpr uint32_t shoup_reciprocal(uint32_t root) { return (uint64_t{root} << 32) / modulus; }

Vec shoup(const Vec& x, const Vec& root, const Vec& reciprocal) {
    const Vec quotient = aie::filter_odd(aie::vector_cast<uint32_t>(aie::mul<acc64>(x, reciprocal)));
    const auto residue = aie::msc(aie::mul<acc64>(x, root), quotient, splat(modulus));
    // The approximation underestimates by at most one, and 2*q fits in one word.
    return canonical(aie::filter_even(aie::vector_cast<uint32_t>(residue)));
}

Vec fixed_root_product(const Vec& x, uint32_t root) {
    return shoup(x, splat(root), splat(shoup_reciprocal(root)));
}
#endif

#ifdef NTT_DENSE_PLANES
constexpr unsigned plane_step = vector_lanes;
Vec load_plane(const Coefficient* addr) { return aie::load_v<vector_lanes>(addr); }
void store_plane(Coefficient* addr, const Vec& value) { aie::store_v(addr, value); }
#else
constexpr unsigned plane_step = lanes;
Vec load_plane(const Coefficient* addr) { return load(addr); }
void store_plane(Coefficient* addr, const Vec& value) { store(addr, value); }
#endif

void cubic(Coefficient* data, bool inverse) {
#ifdef NTT_SHOUP_ROOTS
    constexpr uint32_t gamma_forward = modular_product(forward_roots.values[plane], inverse_radix);
    constexpr uint32_t gamma_inverse = modular_product(inverse_roots.values[plane], inverse_radix);
    const Vec gamma = splat(inverse ? gamma_inverse : gamma_forward);
    const Vec reciprocal = splat(inverse ? shoup_reciprocal(gamma_inverse) : shoup_reciprocal(gamma_forward));
#else
    const Vec gamma = splat(inverse ? inverse_root(plane) : forward_roots.values[plane]);
#endif
    for (unsigned i = 0; i < plane * lanes; i += plane_step) {
        Coefficient* row = data + i;
        const Vec a = load_plane(row);
        Vec b = load_plane(row + plane * lanes);
        Vec c = load_plane(row + 2 * plane * lanes);
#ifndef NTT_GOOD_THOMAS
        if (inverse) {
            b = montgomery(b, splat(inverse_root(i / lanes)));
            c = montgomery(c, splat(inverse_root(2 * (i / lanes))));
        }
#endif
#ifdef NTT_SHOUP_ROOTS
        const Vec t = shoup(subtract_mod(b, c), gamma, reciprocal);
#else
        const Vec t = montgomery(subtract_mod(b, c), gamma);
#endif
        Vec y = add_mod(subtract_mod(a, c), t);
        Vec z = subtract_mod(subtract_mod(a, b), t);
#ifndef NTT_GOOD_THOMAS
        if (!inverse) {
            y = montgomery(y, splat(forward_roots.values[i / lanes]));
            z = montgomery(z, splat(forward_roots.values[2 * (i / lanes)]));
        }
#endif
        store_plane(row, add_mod(add_mod(a, b), c));
        store_plane(row + plane * lanes, y);
        store_plane(row + 2 * plane * lanes, z);
    }
}

#if NTT_DENSE && NTT_MODULUS >= 65536 && (NTT_OPERATION >= 8 || NTT_LANES == 2 || NTT_LANES == 4)
constexpr unsigned dense_butterflies = vector_lanes / lanes;

template <bool Inverse>
void dense_stage(Coefficient* data, unsigned span) {
    const unsigned half = span / 2;
    const unsigned stride = length / span;
    for (unsigned start = 0; start < length; start += span) {
        for (unsigned j = 0; j < half; j += dense_butterflies) {
            Coefficient* lo = data + (start + j) * lanes;
            Coefficient* hi = lo + half * lanes;
            const Vec a = aie::load_v<vector_lanes>(lo);
            Vec b = aie::load_v<vector_lanes>(hi);
            alignas(aie::vector_decl_align) Coefficient lane_roots[vector_lanes];
            #pragma clang loop unroll(full)
            for (unsigned k = 0; k < dense_butterflies; ++k) {
                const unsigned index = (j + k) * stride;
                const auto root = Inverse ? inverse_root(index) : forward_roots.values[index];
                #pragma clang loop unroll(full)
                for (unsigned lane = 0; lane < lanes; ++lane) {
                    lane_roots[k * lanes + lane] = root;
                }
            }
            const Vec roots = aie::load_v<vector_lanes>(lane_roots);
            if constexpr (Inverse) b = montgomery(b, roots);
            aie::store_v(lo, add_mod(a, b));
            Vec difference = subtract_mod(a, b);
            if constexpr (!Inverse) difference = montgomery(difference, roots);
            aie::store_v(hi, difference);
        }
    }
}
#endif

#ifdef NTT_RADIX4
static_assert(plane == 256 && (lanes == 1 || lanes == 2));

struct alignas(aie::vector_decl_align) Radix4Roots {
    Coefficient values[(plane - 1) * lanes] = {};
#ifdef NTT_SHOUP_ROOTS
    alignas(aie::vector_decl_align) Coefficient reciprocal[(plane - 1) * lanes] = {};
#endif

    constexpr explicit Radix4Roots(uint32_t generator) {
        const uint32_t root = modular_power(generator, (modulus - 1) / length);
        for (unsigned span = plane; span >= 4 * dense_butterflies; span /= 4) {
            const unsigned quarter = span / 4;
            const unsigned stride = length / span;
            for (unsigned j = 0; j < quarter; j += dense_butterflies) {
                const unsigned base = ((plane - span) / 3 + j) * 3 * lanes;
                for (unsigned t = 0; t < 3; ++t) {
                    for (unsigned k = 0; k < dense_butterflies; ++k) {
                        const uint32_t w = modular_power(root, (t + 1) * (j + k) * stride);
                        for (unsigned lane = 0; lane < lanes; ++lane) {
                            const unsigned index = base + t * vector_lanes + k * lanes + lane;
#ifdef NTT_SHOUP_ROOTS
                            values[index] = w;
                            reciprocal[index] = shoup_reciprocal(w);
#else
                            values[index] = modular_product(w, radix_mod);
#endif
                        }
                    }
                }
            }
        }
#ifdef NTT_SHOUP_ROOTS
        for (unsigned span = 4; span < 4 * dense_butterflies; span *= 4) {
            for (unsigned j = 0; j < span / 4; ++j) {
                for (unsigned t = 0; t < 3; ++t) {
                    const unsigned index = ((plane - span) / 3 + j) * 3 * lanes + t;
                    const auto w = modular_power(root, (t + 1) * j * (length / span));
                    values[index] = w;
                    reciprocal[index] = shoup_reciprocal(w);
                }
            }
        }
#endif
    }
};

constexpr Radix4Roots radix4_forward(NTT_GENERATOR);
constexpr Radix4Roots radix4_inverse(modular_power(NTT_GENERATOR, modulus - 2));

template <bool Dense>
Vec radix4_load(const Coefficient* source) {
    if constexpr (Dense) return aie::load_v<vector_lanes>(source);
    else return load(source);
}

template <bool Dense>
void radix4_store(Coefficient* dst, const Vec& value) {
    if constexpr (Dense) aie::store_v(dst, value);
    else store(dst, value);
}

template <bool Inverse, bool Dense>
Vec radix4_rotate(const Vec& x, unsigned span, unsigned j, unsigned power) {
    const auto& table = Inverse ? radix4_inverse : radix4_forward;
    const unsigned base = ((plane - span) / 3 + j) * 3 * lanes;
    if constexpr (Dense) {
        const unsigned offset = base + (power - 1) * vector_lanes;
        const Vec root = aie::load_v<vector_lanes>(table.values + offset);
#ifdef NTT_SHOUP_ROOTS
        return shoup(x, root, aie::load_v<vector_lanes>(table.reciprocal + offset));
#else
        return montgomery(x, root);
#endif
    } else {
#ifdef NTT_SHOUP_ROOTS
        const unsigned offset = base + power - 1;
        return shoup(x, splat(table.values[offset]), splat(table.reciprocal[offset]));
#else
        const unsigned i = j * (length / span) * power;
        return montgomery(x, splat(Inverse ? inverse_root(i) : forward_roots.values[i]));
#endif
    }
}

template <bool Inverse>
Vec radix4_quarter_turn(const Vec& x) {
    constexpr auto root = (Inverse ? inverse_roots : forward_roots).values[length / 4];
#ifdef NTT_SHOUP_ROOTS
    return fixed_root_product(x, modular_product(root, inverse_radix));
#else
    return montgomery(x, splat(root));
#endif
}

template <bool Inverse, bool Dense>
void radix4_stage(Coefficient* data, unsigned span) {
    const unsigned quarter = span / 4;
    const unsigned step = quarter * lanes;
    for (unsigned start = 0; start < length; start += span) {
        for (unsigned j = 0; j < quarter; j += Dense ? dense_butterflies : 1) {
            Coefficient* lo = data + (start + j) * lanes;
            const Vec a = radix4_load<Dense>(lo);
            Vec b = radix4_load<Dense>(lo + step);
            Vec c = radix4_load<Dense>(lo + 2 * step);
            Vec d = radix4_load<Dense>(lo + 3 * step);
            const bool twiddle = Dense || j != 0;
            // Preserve the bit-reversed frequency order of two radix-2 stages.
            if constexpr (Inverse) {
                if (twiddle) {
                    b = radix4_rotate<true, Dense>(b, span, j, 2);
                    c = radix4_rotate<true, Dense>(c, span, j, 1);
                    d = radix4_rotate<true, Dense>(d, span, j, 3);
                }
                const Vec x0 = add_mod(a, b), x1 = subtract_mod(a, b);
                const Vec x2 = add_mod(c, d), x3 = radix4_quarter_turn<true>(subtract_mod(c, d));
                radix4_store<Dense>(lo, add_mod(x0, x2));
                radix4_store<Dense>(lo + step, add_mod(x1, x3));
                radix4_store<Dense>(lo + 2 * step, subtract_mod(x0, x2));
                radix4_store<Dense>(lo + 3 * step, subtract_mod(x1, x3));
            } else {
                const Vec x0 = add_mod(a, c), x1 = add_mod(b, d);
                const Vec x2 = subtract_mod(a, c), x3 = radix4_quarter_turn<false>(subtract_mod(b, d));
                Vec y1 = subtract_mod(x0, x1), y2 = add_mod(x2, x3), y3 = subtract_mod(x2, x3);
                if (twiddle) {
                    y1 = radix4_rotate<false, Dense>(y1, span, j, 2);
                    y2 = radix4_rotate<false, Dense>(y2, span, j, 1);
                    y3 = radix4_rotate<false, Dense>(y3, span, j, 3);
                }
                radix4_store<Dense>(lo, add_mod(x0, x1));
                radix4_store<Dense>(lo + step, y1);
                radix4_store<Dense>(lo + 2 * step, y2);
                radix4_store<Dense>(lo + 3 * step, y3);
            }
        }
    }
}

template <bool Inverse>
void radix4_pass(Coefficient* data, unsigned span) {
    if (span / 4 >= dense_butterflies) radix4_stage<Inverse, true>(data, span);
    else radix4_stage<Inverse, false>(data, span);
}
#endif

void forward_dif(Coefficient* data) {
    if constexpr (radix == 3) cubic(data, false);
#ifdef NTT_RADIX4
    for (unsigned span = plane; span >= 4; span /= 4) radix4_pass<false>(data, span);
#else
    for (unsigned span = plane; span >= 2; span >>= 1) {
        const unsigned half = span >> 1;
#if NTT_DENSE && NTT_MODULUS >= 65536 && (NTT_OPERATION >= 8 || NTT_LANES == 2 || NTT_LANES == 4)
        if (half >= dense_butterflies) {
            dense_stage<false>(data, span);
            continue;
        }
#endif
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
#endif
}

template <bool Normalize = true>
void inverse_dit(Coefficient* data, Coefficient scale) {
#ifdef NTT_RADIX4
    for (unsigned span = 4; span <= plane; span *= 4) radix4_pass<true>(data, span);
#else
    for (unsigned span = 2; span <= plane; span <<= 1) {
        const unsigned half = span >> 1;
#if NTT_DENSE && NTT_MODULUS >= 65536 && (NTT_OPERATION >= 8 || NTT_LANES == 2 || NTT_LANES == 4)
        if (half >= dense_butterflies) {
            dense_stage<true>(data, span);
            continue;
        }
#endif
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
#endif
    if constexpr (radix == 3) cubic(data, true);
    if constexpr (Normalize) {
        const Vec factor = splat(scale);
        for (unsigned i = 0; i < length * lanes; i += lanes) {
            store(data + i, montgomery(load(data + i), factor));
        }
    }
}

#ifdef NTT_SEGMENT_NATURAL
[[gnu::noinline]] void good_thomas_to_natural(Coefficient* data) {
    alignas(aie::vector_decl_align) Coefficient natural[length * lanes];
    for (unsigned i = 0; i < 256; ++i) {
        #pragma clang loop unroll(full)
        for (unsigned lane = 0; lane < lanes; ++lane) {
            natural[3 * i * lanes + lane] = data[i * lanes + lane];
            natural[(3 * i + 1) * lanes + lane] = data[(256 + (i + 171) % 256) * lanes + lane];
            natural[(3 * i + 2) * lanes + lane] = data[(512 + (i + 86) % 256) * lanes + lane];
        }
    }
    for (unsigned i = 0; i < length * lanes; i += vector_lanes) {
        aie::store_v(data + i, aie::load_v<vector_lanes>(natural + i));
    }
}
#endif

#ifdef NTT_VECTOR_WEIGHT
static_assert(lanes == 1 || lanes == 2);

template <unsigned Arm>
Vec digit_plane(const Vec& low, const Vec& high) {
    if constexpr (Arm == 0) return aie::bit_and((1u << 22) - 1, low);
    else if constexpr (Arm == 1) {
        return aie::bit_and((1u << 21) - 1,
                            aie::bit_or(aie::logical_downshift(low, 22), aie::upshift(high, 10)));
    } else return aie::logical_downshift(high, 11);
}

template <unsigned Arm>
[[gnu::noinline]] void weight_plane(const Coefficient* source, Coefficient* target) {
    constexpr uint32_t alpha = modulus == crt768::q0 ? crt768::alpha0 : crt768::alpha1;
    constexpr unsigned position = Arm == 0 ? 0 : Arm == 1 ? 22 : 43;
    constexpr uint32_t weight = crt768::weight<modulus, alpha>(Arm, position);
    constexpr unsigned group = vector_lanes / lanes;
    const Vec weights = splat(weight);
    for (unsigned col = 0; col < plane; col += group) {
        const unsigned input_col = (col + 256 - (171 * Arm % 256)) % 256;
        Coefficient* out = target + (plane * Arm + col) * lanes;
        if (input_col + group > plane) {
            // One vector per rotated arm straddles the end of the input limb array.
            for (unsigned j = 0; j < group; ++j) {
                const unsigned i = 2 * ((input_col + j) % 256);
                for (unsigned lane = 0; lane < lanes; ++lane) {
                    const Coefficient* in = source + lane * 4 * crt768::words;
                    const auto [a, b, c] = crt768::unpack(in[i], in[i + 1]);
                    out[j * lanes + lane] = crt768::montgomery<modulus>(Arm == 0 ? a : Arm == 1 ? b : c, weight);
                }
            }
            continue;
        }
        const Coefficient* in = source + 2 * input_col;
        const Vec first = aie::load_unaligned_v<vector_lanes>(in, 2);
        if constexpr (lanes == 1) {
            const Vec second = aie::load_unaligned_v<vector_lanes>(in + vector_lanes, 2);
            const auto [low, high] = aie::interleave_unzip(first, second, 1);
            aie::store_v(out, montgomery(digit_plane<Arm>(low, high), weights));
        } else {
            const Vec second = aie::load_unaligned_v<vector_lanes>(in + 4 * crt768::words, 2);
            const auto [start, end] = aie::interleave_zip(first, second, 1);
            const auto [low, high] = aie::interleave_unzip(start, end, 2);
            aie::store_v(out, montgomery(digit_plane<Arm>(low, high), weights));
        }
    }
}
#endif

template <bool Forward>
void copy_reversed(const Coefficient* source, Coefficient* target) {
    unsigned reverse = 0;
    for (unsigned i = 0; i < plane; ++i) {
        for (unsigned arm = 0; arm < radix; ++arm) {
            const unsigned resident = (arm * plane + reverse) * lanes;
            const unsigned natural = (radix * i + arm) * lanes;
            if constexpr (Forward) store(target + natural, load(source + resident));
            else store(target + resident, load(source + natural));
        }
        unsigned bit = plane >> 1;
        while (bit && (reverse & bit)) {
            reverse ^= bit;
            bit >>= 1;
        }
        reverse ^= bit;
    }
}
}  // namespace

#if NTT_OPERATION == 8 || NTT_OPERATION == 9
extern "C" void NTT_ENTRY(Coefficient* source, Coefficient* target, int32_t phase) {
#if NTT_TRACE && !defined(NTT_TRACE_REGION)
    event0();
#endif
    constexpr unsigned block = length * lanes;
    constexpr uint32_t scale = modular_product(modular_product(modular_power(length, modulus - 2), radix_mod), radix_mod);
    const unsigned inputs = phase == 2 ? 2 : 4;
#if NTT_OPERATION == 9
#if defined(NTT_TRACE_REGION) && (NTT_TRACE_REGION == 1 || NTT_TRACE_REGION == 6)
    event0();
#endif
    static_assert(length == crt768::length && (modulus == crt768::q0 || modulus == crt768::q1));
#ifdef NTT_VECTOR_WEIGHT
    for (unsigned j = 0; j < inputs; ++j) {
        const Coefficient* in = source + j * crt768::words;
        Coefficient* out = target + j * block;
        weight_plane<0>(in, out);
        weight_plane<1>(in, out);
        weight_plane<2>(in, out);
    }
#else
    constexpr uint32_t alpha = modulus == crt768::q0 ? crt768::alpha0 : crt768::alpha1;
    constexpr uint32_t w0 = crt768::weight<modulus, alpha>(0, 0);
    constexpr uint32_t w1 = crt768::weight<modulus, alpha>(1, 22);
    constexpr uint32_t w2 = crt768::weight<modulus, alpha>(2, 43);
    // The broadcast input is immutable. Use the output planes as the transform workspace.
    for (unsigned j = 0; j < inputs; ++j) {
        Coefficient* plane_out = target + j * block;
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const Coefficient* plane_in = source + (lane * 4 + j) * crt768::words;
            for (unsigned k = 0, i = 0; k < crt768::words; k += 2, i += 3 * lanes) {
                const auto [a, b, c] = crt768::unpack(plane_in[k], plane_in[k + 1]);
#ifdef NTT_GOOD_THOMAS
                // n = 256*arm + 3*column (mod 768); pack directly in Good–Thomas input order.
                const unsigned column = k / 2;
                plane_out[column * lanes + lane] = crt768::montgomery<modulus>(a, w0);
                plane_out[(256 + (column + 171) % 256) * lanes + lane] = crt768::montgomery<modulus>(b, w1);
                plane_out[(512 + (column + 86) % 256) * lanes + lane] = crt768::montgomery<modulus>(c, w2);
#else
                plane_out[i + lane] = crt768::montgomery<modulus>(a, w0);
                plane_out[i + lane + lanes] = crt768::montgomery<modulus>(b, w1);
                plane_out[i + lane + 2 * lanes] = crt768::montgomery<modulus>(c, w2);
#endif
            }
        }
    }
#endif
#if defined(NTT_TRACE_REGION) && (NTT_TRACE_REGION == 1 || NTT_TRACE_REGION == 6)
    event1();
#endif
    Coefficient* spectra = target;
#else
    Coefficient* spectra = source;
#endif
#if defined(NTT_TRACE_REGION) && (NTT_TRACE_REGION == 2 || NTT_TRACE_REGION == 6)
    event0();
#endif
    for (unsigned j = 0; j < inputs; ++j) forward_dif(spectra + j * block);
#if defined(NTT_TRACE_REGION) && (NTT_TRACE_REGION == 2 || NTT_TRACE_REGION == 6)
    event1();
#endif
#if defined(NTT_TRACE_REGION) && (NTT_TRACE_REGION == 3 || NTT_TRACE_REGION == 6)
    event0();
#endif
    for (unsigned i = 0; i < block; i += plane_step) {
        const Vec a = load_plane(spectra + i), b = load_plane(spectra + block + i);
        if (phase == 2) {
            store_plane(target + i, montgomery(a, b));
            continue;
        }
        const Vec c = load_plane(spectra + 2 * block + i), d = load_plane(spectra + 3 * block + i);
        store_plane(target + i, montgomery(a, a));
        store_plane(target + block + i, montgomery(b, b));
        if (phase == 0) {
            const Vec u = montgomery(a, d), v = montgomery(b, c);
            store_plane(target + 2 * block + i, add_mod(u, v));
            store_plane(target + 3 * block + i, subtract_mod(u, v));
        } else {
            store_plane(target + 2 * block + i, montgomery(c, d));
        }
    }
#if defined(NTT_TRACE_REGION) && (NTT_TRACE_REGION == 3 || NTT_TRACE_REGION == 6)
    event1();
#endif
#if defined(NTT_TRACE_REGION) && (NTT_TRACE_REGION == 4 || NTT_TRACE_REGION == 6)
    event0();
#endif
    const unsigned outputs = phase == 0 ? 4 : phase == 1 ? 3 : 1;
    for (unsigned j = 0; j < outputs; ++j) {
        Coefficient* coefficients = target + j * block;
#ifdef NTT_SEGMENT_NATURAL
        inverse_dit<false>(coefficients, scale);
#else
        inverse_dit(coefficients, scale);
#endif
    }
#if defined(NTT_TRACE_REGION) && (NTT_TRACE_REGION == 4 || NTT_TRACE_REGION == 6)
    event1();
#endif
#ifdef NTT_SEGMENT_NATURAL
#if defined(NTT_TRACE_REGION) && (NTT_TRACE_REGION == 5 || NTT_TRACE_REGION == 6)
    event0();
#endif
    for (unsigned j = 0; j < outputs; ++j) good_thomas_to_natural(target + j * block);
#if defined(NTT_TRACE_REGION) && (NTT_TRACE_REGION == 5 || NTT_TRACE_REGION == 6)
    event1();
#endif
#endif
#if NTT_TRACE && !defined(NTT_TRACE_REGION)
    event1();
#endif
}
#else
extern "C" void NTT_ENTRY(Coefficient* source, Coefficient* target) {
    constexpr uint32_t inverse_length = modular_power(length, modulus - 2);
    // A pointwise Montgomery product introduces R^-1; absorb it into the inverse scale.
    [[maybe_unused]] constexpr uint32_t product_scale =
        modular_product(modular_product(inverse_length, radix_mod), radix_mod);
#if NTT_TRACE
    event0();
#endif
    // The input is a tile-local FIFO object owned exclusively by this worker.
#if NTT_OPERATION == 0
    forward_dif(source);
    copy_reversed<true>(source, target);
#elif NTT_OPERATION == 1
    copy_reversed<false>(source, target);
    inverse_dit(target, modular_product(inverse_length, radix_mod));
#elif NTT_OPERATION == 2 || NTT_OPERATION == 3 || NTT_OPERATION == 5
#if NTT_OPERATION == 2 || NTT_OPERATION == 5
    Coefficient* other = source + length * lanes;
#if NTT_OPERATION == 5
    // A complete SIMD group of equal input pairs can share its forward transform.
    unsigned matched = 0;
    while (matched < length * lanes && source[matched] == other[matched]) {
        ++matched;
    }
    if (matched == length * lanes) other = source;
#endif
    if (other != source) forward_dif(other);
#else
    const Coefficient* other = source;
#endif
    forward_dif(source);
    for (unsigned i = 0; i < length * lanes; i += lanes) {
        store(target + i, montgomery(load(source + i), load(other + i)));
    }
    inverse_dit(target, product_scale);
#elif NTT_OPERATION == 4
    constexpr unsigned block = length * lanes;
    // Source planes: A+, A-, B+, B-. Target: AA, BB, U+V, U-V.
    for (unsigned j = 0; j < 4; ++j) {
        forward_dif(source + j * block);
    }
    for (unsigned i = 0; i < block; i += lanes) {
        const Vec ap = load(source + i);
        const Vec am = load(source + block + i);
        const Vec bp = load(source + 2 * block + i);
        const Vec bm = load(source + 3 * block + i);
        const Vec u = montgomery(ap, bm);
        const Vec v = montgomery(am, bp);
        store(target + i, montgomery(ap, ap));
        store(target + block + i, montgomery(am, am));
        store(target + 2 * block + i, add_mod(u, v));
        store(target + 3 * block + i, subtract_mod(u, v));
    }
    for (unsigned j = 0; j < 4; ++j) {
        inverse_dit(target + j * block, product_scale);
    }
#elif NTT_OPERATION == 6
    constexpr unsigned width = 16;
    static_assert(wide_prime && (length * lanes) % width == 0);
    for (unsigned i = 0; i < length * lanes; i += width) {
        aie::store_v(target + i, aie::load_v<width>(source + i));
    }
#elif NTT_OPERATION == 7
    constexpr unsigned width = 16;
    constexpr unsigned block = length * lanes;
    static_assert(wide_prime && block % width == 0);
    for (unsigned i = 0; i < block; i += width) {
        const auto a = aie::load_v<width>(source + i);
        const auto b = aie::load_v<width>(source + block + i);
        const auto product = aie::vector_cast<uint32_t>(aie::mul<acc64>(a, b));
        // Observe both halves so codegen must compute the full 32-by-32 product.
        aie::store_v(target + i, aie::bit_xor(aie::filter_even(product), aie::filter_odd(product)));
    }
#else
#error Unsupported NTT_OPERATION
#endif
#if NTT_TRACE
    event1();
#endif
}
#endif
