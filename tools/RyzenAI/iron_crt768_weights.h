#pragma once

#include <stdint.h>

namespace crt768 {
constexpr unsigned words = 512;
constexpr unsigned length = 768;
constexpr uint32_t q0 = 1509359617, q1 = 1727594497;
constexpr uint32_t alpha0 = 1252887849, alpha1 = 1154132678;

template <uint32_t Q>
constexpr uint32_t power(uint32_t a, unsigned exp) {
    uint32_t result = 1;
    for (; exp; exp >>= 1) {
        if (exp & 1) result = uint64_t{result} * a % Q;
        a = uint64_t{a} * a % Q;
    }
    return result;
}

template <uint32_t Q, uint32_t Alpha>
constexpr uint32_t weight(unsigned i, unsigned position) {
    const uint32_t rho_inverse = power<Q>(power<Q>(Alpha, 16384), Q - 2);
    const uint32_t value = uint64_t{power<Q>(rho_inverse, i)} * power<Q>(2, position) % Q;
    return (uint64_t{value} << 32) % Q;
}

template <uint32_t Q>
uint32_t montgomery(uint32_t a, uint32_t b) {
    const uint64_t t = uint64_t{a} * b;
    const uint32_t m = static_cast<uint32_t>(t) * (Q - 2);
    const uint32_t result = (t + uint64_t{m} * Q) >> 32;
    return result < Q ? result : result - Q;
}

struct Digits {
    uint32_t x, y, z;
};

inline Digits unpack(uint32_t low, uint32_t high) {
    return {low & ((1u << 22) - 1), ((low >> 22) | (high << 10)) & ((1u << 21) - 1), high >> 11};
}
}  // namespace crt768
