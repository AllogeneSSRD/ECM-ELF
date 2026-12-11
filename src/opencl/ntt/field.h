#pragma once

#include "runtime.h"
#include "ecm/stage1/edwards_crt_sizes.h"
#include <stdexcept>

namespace ecm_opencl::ntt {

inline constexpr unsigned ntt_root_low_bits = 12;

inline Word product_high(Word a, Word b) {
    const Word a0 = std::uint32_t(a), a1 = a >> 32;
    const Word b0 = std::uint32_t(b), b1 = b >> 32;
    const Word p00 = a0*b0, p01 = a0*b1, p10 = a1*b0;
    const Word mid = (p00 >> 32) + std::uint32_t(p01) + Word(std::uint32_t(p10));
    return a1*b1 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

inline Word gold_product(Word a, Word b) {
    constexpr Word mask = 0xffffffffULL;
    const Word hi=product_high(a,b);
    const Word lo = a*b, minus = lo - (hi >> 32);
    const Word low = minus - (minus > lo ? mask : 0);
    const Word sum = low + ((hi & mask) << 32) - (hi & mask);
    const Word value = sum + (sum < low ? mask : 0);
    return value >= modulus ? value - modulus : value;
}

struct TransformField {
    unsigned p = 0, q = 0, gp = 7, gq = 0, ap = 0, aq = 0;
    explicit TransformField(unsigned type) {
        switch (type) {
        case 0:
        case 1: break;
        case 13:
            p = ecm_stage1::crt_koala; q = ecm_stage1::crt_teddy; gp = 3; gq = 5;
            break;
        case 20:
            p = ecm_stage1::crt_weighted_q1; q = ecm_stage1::crt_weighted_q2;
            gp = 7; gq = 7; ap = 387423399; aq = 256742910;
            break;
        case 21:
            p = ecm_stage1::crt_weighted_q21; q = ecm_stage1::crt_weighted_q2;
            gp = 15; gq = 7; ap = 580067563; aq = 256742910;
            break;
        default: throw std::invalid_argument("unsupported OpenCL NTT field");
        }
    }

    static Word pair(unsigned a, unsigned b) { return a | (Word(b) << 32); }
    static unsigned low(Word a) { return unsigned(a); }
    static unsigned high(Word a) { return unsigned(a >> 32); }
    static unsigned modular_power(Word a, Word e, unsigned prime) {
        Word r = 1;
        for (; e; e >>= 1, a = a*a % prime)
            if (e & 1) r = r*a % prime;
        return unsigned(r);
    }
    static unsigned modular_inverse32(unsigned prime) {
        unsigned x = 1;
        for (unsigned i = 0; i < 5; ++i) x *= 2 - prime*x;
        return x;
    }
    Word literal(Word a) const { return p ? pair(unsigned(a % p),unsigned(a % q)) : a % modulus; }
    Word times(Word a, Word b) const {
        if (!p) return gold_product(a,b);
        return pair(unsigned(Word(low(a))*low(b) % p),unsigned(Word(high(a))*high(b) % q));
    }
    Word power(Word a, Word e) const {
        Word r = literal(1);
        for (; e; e >>= 1, a = times(a,a))
            if (e & 1) r = times(r,a);
        return r;
    }
    Word inverse(Word a) const {
        if (!p) return power(a,modulus-2);
        return pair(modular_power(low(a),p-2,p),modular_power(high(a),q-2,q));
    }
    Word root(Word length) const {
        if (!p) {
            if ((modulus-1) % length) throw std::invalid_argument("Goldilocks NTT root unavailable");
            return power(7,(modulus-1)/length);
        }
        if ((p-1) % length || (q-1) % length)
            throw std::invalid_argument("CRT NTT root unavailable");
        return pair(modular_power(gp,(p-1)/length,p),modular_power(gq,(q-1)/length,q));
    }
    Word encode(Word a) const {
        return p ? pair(unsigned((Word(low(a)) << 32) % p),unsigned((Word(high(a)) << 32) % q)) : a;
    }
    std::string build_options(Word length) const {
        const std::string roots = length <= (Word(2) << ntt_root_low_bits) ? " -DECM_NTT_FULL_ROOTS=1" : "";
        if (!p) return roots;
        const auto quarter_turn = root(4);
        return roots + " -DECM_NTT_P=" + std::to_string(p) + "u -DECM_NTT_Q=" + std::to_string(q) +
            "u -DECM_NTT_PINV=" + std::to_string(modular_inverse32(p)) +
            "u -DECM_NTT_QINV=" + std::to_string(modular_inverse32(q)) +
            "u -DECM_NTT_QUARTER_TURN=" + std::to_string(encode(quarter_turn)) + "UL" +
            " -DECM_NTT_INVERSE_QUARTER_TURN=" + std::to_string(encode(inverse(quarter_turn))) + "UL" +
            " -DECM_NTT_CRT_INV=" +
            std::to_string((Word(modular_power(p,q-2,q)) << 32) % q) + "u";
    }
};

} // namespace ecm_opencl::ntt
