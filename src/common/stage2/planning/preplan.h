#pragma once

#include "ecm/stage2/probability.h"
#include <charconv>
#include <cstdint>
#include <gmp.h>
#include <limits>
#include <string>
#include <string_view>

namespace ecm_stage2::preplan {

inline constexpr int automatic_param = -2, edwards_param = -1;

inline int curve_param(std::string_view name) {
    if (name=="auto")return automatic_param;
    if (name=="e" || name=="edwards")return edwards_param;
    if (name.size()==2 && name.front()=='m' && name.back()>='0' && name.back()<='3')return name.back()-'0';
    if (name.size()==1 && name.front()>='0' && name.front()<='3')return name.front()-'0';
    throw std::invalid_argument("preplan --param requires auto, e or m0..m3");
}

inline double smoothness(int param) {
    // Edwards AM pooled effective divisor and GMP-ECM's PARAM1/3 adjustments.
    if(param==edwards_param)return std::log(32.);
    if(param==1)return probability::suyama_delta+std::log(.416384512396064);
    if(param==3)return probability::suyama_delta+std::log(.330484606500389);
    return probability::suyama_delta;
}

inline uint64_t integer(std::string_view text) {
    uint64_t value = 0;
    const auto end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("expected an unsigned integer: " + std::string(text));
    return value;
}

inline unsigned mersenne_exponent(uint64_t exponent) {
    if(exponent<4 || exponent>std::numeric_limits<unsigned>::max())
        throw std::invalid_argument("--mersenne requires a representable exponent of at least 4");
    return unsigned(exponent);
}

struct Target {
    unsigned mersenne = 0;
    std::string number;

    void load(mpz_ptr n) const {
        if (mersenne) {
            mersenne_exponent(mersenne);
            mpz_set_ui(n, 0);
            mpz_setbit(n, mersenne);
            mpz_sub_ui(n, n, 1);
        } else {
            const bool hex = number.rfind("0x", 0) == 0 || number.rfind("0X", 0) == 0;
            const auto digits = std::string_view(number).substr(hex ? 2 : 0);
            if (digits.empty() ||
                digits.find_first_not_of(hex ? "0123456789abcdefABCDEF" : "0123456789") != digits.npos ||
                mpz_set_str(n, digits.data(), hex ? 16 : 10))
                throw std::invalid_argument("--number requires an unsigned decimal or 0x hexadecimal modulus");
        }
        if (mpz_cmp_ui(n, 9) < 0 || mpz_even_p(n) || mpz_sizeinbase(n, 2)>std::numeric_limits<unsigned>::max())
            throw std::invalid_argument("preplan requires a representable odd modulus of at least 4 bits");
    }

    std::string label(unsigned bits) const {
        return mersenne ? "M" + std::to_string(mersenne) : "N (" + std::to_string(bits) + " bits)";
    }
};

struct Tier {
    unsigned size = 0;
    bool digits = false;

    double log2_factor() const { return (size - .5) * (digits ? std::log2(10.) : 1.); }
    double model_bits() const { return log2_factor() + .5; }
    double standard_digits() const { return digits ? size : log2_factor() / std::log2(10.) + .5; }
};

inline unsigned tier_size(std::string_view text, bool digits) {
    const auto value = integer(text);
    if (value < 2 || value > (digits ? 4932u : 16384u))
        throw std::invalid_argument(digits ? "factor digits must be 2..4932" : "factor bits must be 2..16384");
    return unsigned(value);
}

// B1 follows PrimeNet's Bound #1 in the ECM report captured on 2026-12-06.
inline uint64_t standard_b1(Tier tier) {
    constexpr uint64_t anchors[] = {
        50000, 250000, 1000000, 3000000, 11000000, 44000000,
        110000000, 260000000, 800000000, 2400000000ull, 7200000000ull,
    };
    const auto offset = (tier.standard_digits() - 25) / 5;
    if (offset < 0 || offset > sizeof anchors / sizeof anchors[0] - 1) return 0;
    const auto index = unsigned(offset);
    const auto fraction = offset - index;
    if (fraction == 0) return anchors[index];
    const auto a=double(anchors[index]),b=double(anchors[index+1]);
    return uint64_t(std::llround(a*std::pow(b/a,fraction)));
}

// Use powers of a thousand, truncating the discarded digits without changing the bound.
inline std::string bound_text(uint64_t value,size_t significant) {
    if(!value)return "-";
    auto digits=std::to_string(value);
    const auto exponent=(digits.size()-1)/3*3;
    const auto integral=digits.size()-exponent;
    digits.resize(significant,'0');
    if(integral>significant)digits.resize(integral,'0');
    if(integral<significant)digits.insert(integral,1,'.');
    if(exponent)digits+="e"+std::to_string(exponent);
    return digits;
}

} // namespace ecm_stage2::preplan
