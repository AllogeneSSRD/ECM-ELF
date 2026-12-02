#pragma once

#include "dictionary_roots.h"

namespace ecm_mersenne_ntt::device_edwards_map {

enum Slot : unsigned {
    X, Y, Z,
    S, Z2, Z3, Z6, AlphaNum, AlphaDen, BetaDen, H, H2, BetaDen2,
    DNum, DDen, ADen, XNum, XDen, YNum, YDen, ChartNum, ChartDen,
    U, V, Check, Inverse, One, ScaleBase, Alias,
    Product0, Product1, Product2, Product3, Product4,
    D, A24, EdwardsX, EdwardsY, MontgomeryX, DoubleX, DoubleZ, Slots
};

inline constexpr std::array<unsigned, 5> divisors{DDen, ADen, XDen, YDen, ChartDen};
inline constexpr std::array<unsigned, DeviceEdwardsSeeds::FieldCount> outputs{
    EdwardsX, EdwardsY, D, A24, MontgomeryX, DoubleX, DoubleZ
};

template<class Copy, class Sum, class Product>
struct Field {
    Copy copy;
    Sum sum;
    Product mul;
    void add(unsigned out, unsigned a, unsigned b) { sum(out, a, b, false); }
    void sub(unsigned out, unsigned a, unsigned b) { sum(out, a, b, true); }
    void square(unsigned out, unsigned in) { mul(out, in, in); }
};
template<class Copy, class Sum, class Product>
Field(Copy, Sum, Product) -> Field<Copy, Sum, Product>;

template<class Field>
void scale(Field& f, unsigned out, unsigned in, unsigned constant) {
    f.copy(ScaleBase, in);
    f.copy(out, in);
    unsigned bit = 1;
    while (bit <= constant / 2) bit <<= 1;
    while ((bit >>= 1)) {
        f.add(out, out, out);
        if (bit & constant) f.add(out, out, ScaleBase);
    }
}

template<class Field>
void projective(Field& f) {
    // Write the auxiliary affine coordinates as S/Z^3 and Y/Z^3.
    f.square(Z2, Z);
    f.mul(Z3, Z2, Z);
    f.square(Z6, Z3);
    f.mul(S, X, Z);
    scale(f, U, Z3, 9);
    f.sub(AlphaNum, S, U);
    scale(f, U, Z3, 16);
    f.add(AlphaDen, Y, S);
    f.add(AlphaDen, AlphaDen, U);
    f.square(BetaDen, AlphaNum);
    scale(f, BetaDen, BetaDen, 8);
    f.square(U, AlphaDen);
    f.sub(BetaDen, BetaDen, U);
    scale(f, U, AlphaNum, 4);
    f.add(U, U, AlphaDen);
    f.mul(H, AlphaNum, U);
    scale(f, H, H, 4);
    f.sub(H, H, BetaDen);

    // H / BetaDen = 2 beta - 1.
    f.square(H2, H);
    f.square(BetaDen2, BetaDen);
    f.add(U, H2, H2);
    f.sub(U, U, BetaDen2);
    f.mul(DNum, U, BetaDen2);
    f.square(DDen, H2);
    f.sub(ADen, DDen, DNum);
    f.add(U, H, H);
    f.sub(U, U, BetaDen);
    f.mul(XNum, H, U);
    f.add(U, U, H);
    f.sub(U, U, BetaDen);
    f.mul(XDen, BetaDen, U);

    // Homogenize t^2 + 50t - 2s^3 + 27s^2 - 104 to degree three.
    f.square(U, Y);
    f.mul(YNum, U, Z3);
    scale(f, U, Y, 50);
    f.mul(U, U, Z6);
    f.add(YNum, YNum, U);
    f.square(V, S);
    scale(f, U, Z3, 27);
    f.sub(U, U, S);
    f.sub(U, U, S);
    f.mul(U, U, V);
    f.add(YNum, YNum, U);
    scale(f, U, Z3, 104);
    f.mul(U, U, Z6);
    f.sub(YNum, YNum, U);
    f.mul(YNum, YNum, H);
    scale(f, U, S, 3);
    f.add(U, U, Y);
    f.sub(U, U, Z3);
    f.sub(U, U, Z3);
    f.mul(YDen, U, AlphaDen);
    f.mul(YDen, YDen, Z3);
    f.mul(YDen, YDen, BetaDen);
    f.add(ChartNum, YDen, YNum);
    f.sub(ChartDen, YDen, YNum);

    // Include Z, d and 1-d in the product so any nonunit goes to exact replay.
    f.mul(Check, DNum, Z);
    f.mul(Product0, Check, DDen);
    for (unsigned i = 1; i < divisors.size(); ++i)
        f.mul(Product0 + i, Product0 + i - 1, divisors[i]);
}

template<class Field>
void normalize(Field& f) {
    f.mul(One, Product4, Inverse);
    for (unsigned i = unsigned(divisors.size()) - 1; i != 0; --i) {
        f.mul(Product0 + i, Inverse, Product0 + i - 1);
        f.mul(Inverse, Inverse, divisors[i]);
    }
    f.mul(Inverse, Inverse, Check);
    f.mul(D, DNum, Inverse);
    f.mul(A24, DDen, Product1);
    f.mul(EdwardsX, XNum, Product2);
    f.mul(EdwardsY, YNum, Product3);
    f.mul(MontgomeryX, ChartNum, Product4);

    f.square(U, EdwardsX);
    f.square(V, EdwardsY);
    f.add(Check, U, V);
    f.sub(Check, Check, One);
    f.mul(U, U, V);
    f.mul(U, U, D);
    f.sub(Check, Check, U);

    // Prepare the two points needed by the shared x-only ladder too.
    f.add(U, MontgomeryX, One);
    f.sub(V, MontgomeryX, One);
    f.square(U, U);
    f.square(V, V);
    f.mul(DoubleX, U, V);
    f.sub(U, U, V);
    f.mul(DoubleZ, A24, U);
    f.add(DoubleZ, DoubleZ, V);
    f.mul(DoubleZ, DoubleZ, U);
}

template<class Read>
std::vector<uint32_t> invert(unsigned words, unsigned curves, mpz_srcptr n, Read read,
                             DeviceEdwardsSeeds& result, const std::vector<uint32_t>& verified = {}) {
    const auto roots = read(Product4);
    auto inverses = roots;
    std::fill(inverses.begin(), inverses.end(), 0);
    result.status.assign(curves, 0);
    const auto started = std::chrono::steady_clock::now();
    for_host_lanes(unsigned(mpz_sizeinbase(n, 2)), curves, [&](size_t i) {
        if (!verified.empty() && verified[i]) return;
        ecm_edwards::Integer value, inverse;
        mpz_import(value.v, words, -1, sizeof(uint32_t), 0, 0, roots.data() + i * words);
        if (mpz_invert(inverse.v, value.v, n))
            mpz_export(inverses.data() + i * words, nullptr, -1, sizeof(uint32_t), 0, 0, inverse.v);
        else result.status[i] = 1;
    });
    result.inverse_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
    if (std::any_of(result.status.begin(), result.status.end(), [](auto s) { return s != 0; })) {
        const auto zs = read(Z);
        for (unsigned i = 0; i < curves; ++i) {
            if (!result.status[i]) continue;
            ecm_edwards::Integer z, gcd;
            mpz_import(z.v, words, -1, sizeof(uint32_t), 0, 0, zs.data() + size_t(i) * words);
            mpz_gcd(gcd.v, z.v, n);
            if (mpz_cmp_ui(gcd.v, 1) != 0) result.status[i] = 2;
        }
    }
    return inverses;
}

template<class Read>
void finish(unsigned words, unsigned curves, mpz_srcptr n, Read read, DeviceEdwardsSeeds& result) {
    const size_t stride = size_t(words) * curves;
    const auto check = read(Check);
    ecm_edwards::Integer value;
    for (unsigned i = 0; i < curves; ++i) {
        if (result.status[i]) continue;
        mpz_import(value.v, words, -1, sizeof(uint32_t), 0, 0, check.data() + size_t(i) * words);
        if (!mpz_divisible_p(value.v, n)) result.status[i] = 1;
    }
    result.values.resize(outputs.size() * stride);
    for (size_t i = 0; i < outputs.size(); ++i) {
        auto limbs = read(outputs[i]);
        for (unsigned curve = 0; curve < curves; ++curve) {
            auto* out = result.values.data() + i * stride + size_t(curve) * words;
            if (result.status[curve]) continue;
            const auto* in = limbs.data() + size_t(curve) * words;
            mpz_import(value.v, words, -1, sizeof(uint32_t), 0, 0, in);
            if (mpz_cmp(value.v, n) >= 0) mpz_mod(value.v, value.v, n);
            mpz_export(out, nullptr, -1, sizeof(uint32_t), 0, 0, value.v);
        }
    }
}

} // namespace ecm_mersenne_ntt::device_edwards_map
