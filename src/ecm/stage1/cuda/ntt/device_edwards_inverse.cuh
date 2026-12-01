#pragma once

#include "ecm/cuda/cgbn.h"

namespace ecm_mersenne_ntt::device_edwards_inverse {

template<unsigned Bits, unsigned Threads>
__global__ void invert(const uint32_t* roots, const uint32_t* modulus, uint32_t* inverses,
                       uint32_t* verified, unsigned words, unsigned curves) {
    using Context = cgbn_context_t<Threads>;
    using Env = cgbn_env_t<Context, Bits>;
    const unsigned curve = (blockIdx.x * blockDim.x + threadIdx.x) / Threads;
    if (curve >= curves) return;
    const unsigned first = (threadIdx.x % Threads) * Env::LIMBS;
    const size_t offset = size_t(curve) * words;
    Context context;
    Env env(context);
    typename Env::cgbn_t root, n, reciprocal, remainder;
    for (unsigned i = 0; i < Env::LIMBS; ++i) {
        const unsigned word = first + i;
        root._limbs[i] = word < words ? roots[offset + word] : 0;
        n._limbs[i] = word < words ? modulus[word] : 0;
    }
    if (cgbn_compare(env, root, n) >= 0) cgbn_rem(env, root, root, n);
    bool ok = cgbn_modular_inverse(env, reciprocal, root, n);
    if (ok) {
        typename Env::cgbn_wide_t product;
        cgbn_mul_wide(env, product, root, reciprocal);
        cgbn_rem_wide(env, remainder, product, n);
        ok = cgbn_compare_ui32(env, remainder, 1) == 0;
    }
    if (first == 0) verified[curve] = ok;
    if (ok) {
        for (unsigned i = 0; i < Env::LIMBS && first + i < words; ++i)
            inverses[offset + first + i] = reciprocal._limbs[i];
    }
}

inline constexpr unsigned max_words = 256;

template<unsigned Bits, unsigned Threads>
void launch(cudaStream_t stream, const uint32_t* roots, const uint32_t* modulus, uint32_t* inverses,
            uint32_t* verified, unsigned words, unsigned curves) {
    constexpr unsigned block = 128;
    invert<Bits, Threads><<<(curves * Threads + block - 1) / block, block, 0, stream>>>(
        roots, modulus, inverses, verified, words, curves);
}

inline void launch(cudaStream_t stream, const uint32_t* roots, const uint32_t* modulus, uint32_t* inverses,
                   uint32_t* verified, unsigned words, unsigned curves) {
    if (words <= 4) launch<128, 4>(stream, roots, modulus, inverses, verified, words, curves);
    else if (words <= 16) launch<512, 16>(stream, roots, modulus, inverses, verified, words, curves);
    else if (words <= 32) launch<1024, 32>(stream, roots, modulus, inverses, verified, words, curves);
    else if (words <= 64) launch<2048, 32>(stream, roots, modulus, inverses, verified, words, curves);
    else if (words <= 128) launch<4096, 32>(stream, roots, modulus, inverses, verified, words, curves);
    else launch<8192, 32>(stream, roots, modulus, inverses, verified, words, curves);
}

} // namespace ecm_mersenne_ntt::device_edwards_inverse
