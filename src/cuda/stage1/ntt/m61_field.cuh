#pragma once

#include "../../arithmetic/goldilocks/goldilocks.cuh"
#include <stdexcept>

namespace ecm_mersenne_ntt::m61_field {

using U = unsigned long long;
constexpr U m61 = (1ull << 61) - 1;

__host__ __device__ inline U reduce61(U x) {
    const U y = (x & m61) + (x >> 61);
    return y >= m61 ? y - m61 : y;
}

__host__ __device__ inline U mul61(U a,U b) {
#ifdef __CUDA_ARCH__
    const U lo = a*b, hi = __umul64hi(a,b);
#else
    U lo,hi;
    mul_64x64_hi_lo(a,b,lo,hi);
#endif
    return reduce61((lo & m61) + (lo >> 61) + (hi << 3));
}

__host__ __device__ inline U add61(U a,U b) {
    // Both operands are canonical, so the sum fits below 2*M61.
    const U sum = a+b;
    return sum >= m61 ? sum-m61 : sum;
}
__host__ __device__ inline U sub61(U a,U b) { return a >= b ? a-b : a+m61-b; }
__host__ __device__ inline U half61(U a) { return (a + ((a & 1) ? m61 : 0)) >> 1; }

struct Pair { U x,y; };
__host__ __device__ inline Pair mul_pair(Pair a,Pair b) {
    const U ac = mul61(a.x,b.x), bd = mul61(a.y,b.y);
    const U cross = mul61(add61(a.x,a.y),add61(b.x,b.y));
    return {sub61(ac,bd),sub61(sub61(cross,ac),bd)};
}
__device__ inline Pair square_pair(Pair a) {
    return {mul61(add61(a.x,a.y),sub61(a.x,a.y)),mul61(add61(a.x,a.x),a.y)};
}
__device__ inline Pair add_pair(Pair a,Pair b) { return {add61(a.x,b.x),add61(a.y,b.y)}; }
__device__ inline Pair sub_pair(Pair a,Pair b) { return {sub61(a.x,b.x),sub61(a.y,b.y)}; }

template<class T, class Mul> T power(T base,U exponent,T one,Mul multiply) {
    for (; exponent; exponent >>= 1) {
        if (exponent & 1) one = multiply(one,base);
        base = multiply(base,base);
    }
    return one;
}
inline U pow61(U base,U exponent) { return power(base,exponent,1ull,mul61); }

inline std::vector<Pair> roots61(unsigned length) {
    Pair generator{};
    constexpr Pair one{1,0};
    // Conjugation in GF(M61^2) inverts each norm-one root.
    for (unsigned y = 1; y < 64; ++y) {
        generator = power(Pair{2,y},m61-1,one,mul_pair);
        if (power(generator,1ull<<60,one,mul_pair).x == m61-1) break;
        if (y==63) throw std::runtime_error("M61 norm-one root unavailable");
    }
    const auto root = power(generator,(1ull<<61)/length,one,mul_pair);
    std::vector<Pair> out(length);
    out[0] = one;
    for (unsigned k = 1; k < length; ++k) out[k] = mul_pair(out[k-1],root);
    return out;
}

__device__ inline U rotate61(U value,unsigned shift) {
    // Multiplying by 2^shift modulo 2^61-1 rotates the canonical 61-bit value.
    return ((value << shift) & m61) | (value >> (61-shift));
}

struct EvenOdd { Pair even,odd; };

__device__ inline EvenOdd unpack61(Pair a,Pair b) {
    return {{half61(add61(a.x,b.x)),half61(sub61(a.y,b.y))},
            {half61(add61(a.y,b.y)),half61(sub61(b.x,a.x))}};
}

struct FrequencyProduct61 { Pair even,odd; };

template<bool Square>
__device__ inline FrequencyProduct61 product_frequency61(Pair here,Pair opposite,Pair rhs,Pair rhs_opposite,Pair root) {
    const auto a = unpack61(here,opposite);
    Pair even, odd, cross;
    if constexpr (Square) {
        even = square_pair(a.even);
        odd = square_pair(a.odd);
        cross = mul_pair(a.even,a.odd);
        cross = add_pair(cross,cross);
    } else {
        const auto b = unpack61(rhs,rhs_opposite);
        even = mul_pair(a.even,b.even);
        odd = mul_pair(a.odd,b.odd);
        cross = add_pair(mul_pair(a.even,b.odd),mul_pair(a.odd,b.even));
    }
    return {add_pair(even,mul_pair(odd,root)),cross};
}

__device__ inline void store_frequency61(Pair* output,unsigned at,unsigned mirror,Pair even,Pair odd) {
    // The even and odd real spectra each obey conjugate symmetry.
    // Pack C+iD at k and conj(C)+i*conj(D) at -k for the same inverse NTT.
    output[at] = {sub61(even.x,odd.y),add61(even.y,odd.x)};
    if (at != mirror)
        output[mirror] = {add61(even.x,odd.y),sub61(odd.x,even.y)};
}

} // namespace ecm_mersenne_ntt::m61_field
