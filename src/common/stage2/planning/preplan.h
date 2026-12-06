#pragma once

#include "ecm/stage2/probability.h"
#include <charconv>
#include <cstdint>
#include <gmp.h>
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

struct Target {
    unsigned mersenne = 0;
    std::string number;

    void load(mpz_ptr n) const {
        if (mersenne) {
            if (mersenne < 4 || mersenne > 65536) throw std::invalid_argument("--mersenne requires 4..65536");
            mpz_set_ui(n, 0);
            mpz_setbit(n, mersenne);
            mpz_sub_ui(n, n, 1);
        } else {
            const bool hex = number.rfind("0x", 0) == 0 || number.rfind("0X", 0) == 0;
            const auto digits = std::string_view(number).substr(hex ? 2 : 0);
            if (digits.empty() || digits.size() > (hex ? 16384 : 19729) ||
                digits.find_first_not_of(hex ? "0123456789abcdefABCDEF" : "0123456789") != digits.npos ||
                mpz_set_str(n, digits.data(), hex ? 16 : 10))
                throw std::invalid_argument("--number requires an unsigned decimal or 0x hexadecimal modulus");
        }
        if (mpz_cmp_ui(n, 9) < 0 || mpz_even_p(n) || mpz_sizeinbase(n, 2) > 65536)
            throw std::invalid_argument("preplan requires an odd modulus of 4..65536 bits");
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

struct StandardBounds { uint64_t b1 = 0, b2 = 0; };
// Reference search tiers, before any backend memory checks or B2 rounding.
inline StandardBounds standard_bounds(Tier tier) {
    constexpr StandardBounds anchors[] = {
        {1000000, 50000000000ull}, {3000000, 240000000000ull},
        {11000000, 2400000000000ull}, {43000000, 13000000000000ull},
        {110000000, 100000000000000ull}, {260000000, 500000000000000ull},
        {850000000, 1000000000000000ull}, {2900000000ull, 2000000000000000ull},
    };
    const auto offset = (tier.standard_digits() - 35) / 5;
    if (offset < 0 || offset > 7) return {};
    const auto index = unsigned(offset);
    const auto fraction = offset - index;
    if (fraction == 0) return anchors[index];
    const auto between = [fraction](uint64_t a, uint64_t b) {
        return uint64_t(std::llround(double(a) * std::pow(double(b) / double(a), fraction)));
    };
    return {between(anchors[index].b1, anchors[index + 1].b1),
            between(anchors[index].b2, anchors[index + 1].b2)};
}

} // namespace ecm_stage2::preplan
