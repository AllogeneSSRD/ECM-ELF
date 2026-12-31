#pragma once

#include "ecm/stage1/edwards_crt_sizes.h"
#include "../../../../kernels/cuda/stage1_ntt_segments.cuh"
#include "../../ntt/device/tile_pass.cuh"
#include "m61_field.cuh"
#include <cub/block/block_scan.cuh>

namespace ecm_mersenne_ntt::crt32 {

using U = unsigned long long;
namespace stage1 = ecm_mersenne_ntt;
namespace layout = stage1::stage1_layout;
constexpr unsigned threads = ecm_stage1::crt_edwards_threads;
constexpr uint32_t q1 = ecm_stage1::crt_weighted_q1;
constexpr uint32_t q2 = ecm_stage1::crt_weighted_q2;

template<uint32_t Q>
struct Mont32 {
    __host__ __device__ static constexpr uint32_t inverse() {
        uint32_t x = 1;
        for (int i = 0; i < 5; ++i) x *= 2u - Q * x;
        return x;
    }
    static uint32_t encode(uint32_t a) { return uint32_t((U(a) << 32) % Q); }
    static constexpr uint32_t power(uint32_t a, U n) {
        U x = a, out = 1;
        for (; n; n >>= 1, x = x * x % Q)
            if (n & 1) out = out * x % Q;
        return uint32_t(out);
    }
    __device__ static uint32_t add(uint32_t a, uint32_t b) {
        const uint32_t s = a + b;
        if constexpr (Q < (1u << 31)) return s >= Q ? s - Q : s;
        return (s < a || s >= Q) ? s - Q : s;
    }
    __device__ static uint32_t sub(uint32_t a, uint32_t b) {
        return a - b + (a < b ? Q : 0u);
    }
    __device__ static uint32_t mul(uint32_t a, uint32_t b) {
        // Subtractive REDC avoids a 65-bit addition when Q exceeds 2^31.
        const U product = U(a) * b;
        const uint32_t top = uint32_t(product >> 32);
        const uint32_t correction = __umulhi(uint32_t(product) * inverse(), Q);
        return sub(top, correction);
    }
};

template<uint32_t P, uint32_t Q, uint32_t Gp, uint32_t Gq>
struct PrimePair {
    static_assert(P < Q);
    using value = uint2;
    using A = Mont32<P>;
    using B = Mont32<Q>;
    static constexpr U modulus = U(P) * Q;
    static value literal(U a) { return {uint32_t(a % P), uint32_t(a % Q)}; }
    static value powers(value a, U n) { return {A::power(a.x,n), B::power(a.y,n)}; }
    static value reciprocal(value a) { return {A::power(a.x,P-2), B::power(a.y,Q-2)}; }
    static value times(value a, value b) {
        return {uint32_t(U(a.x)*b.x%P), uint32_t(U(a.y)*b.y%Q)};
    }
    static value encode(value a) { return {A::encode(a.x), B::encode(a.y)}; }
    static value root(unsigned length) {
        return {A::power(Gp,(P-1)/length), B::power(Gq,(Q-1)/length)};
    }
    static __device__ value input(uint32_t a) { return {a,a}; }
    static __device__ value add(value a, value b) { return {A::add(a.x,b.x),B::add(a.y,b.y)}; }
    static __device__ value sub(value a, value b) { return {A::sub(a.x,b.x),B::sub(a.y,b.y)}; }
    static __device__ value mul(value a, value b) { return {A::mul(a.x,b.x),B::mul(a.y,b.y)}; }
    __host__ __device__ static constexpr uint32_t crt_constant() {
        U v = P, result = 1;
        for (uint32_t n = Q - 2; n; n >>= 1, v = v * v % Q)
            if (n & 1) result = result * v % Q;
        return uint32_t((result << 32) % Q);
    }
    static __device__ U coefficient(value a) {
        constexpr uint32_t inverse = crt_constant();
        return a.x + U(P) * B::mul(B::sub(a.y,a.x),inverse);
    }
};

template<uint32_t P, uint32_t Q, uint32_t Gp, uint32_t Gq, uint32_t Ap, uint32_t Aq>
struct WeightedPair : PrimePair<P,Q,Gp,Gq> {
    using Base = PrimePair<P,Q,Gp,Gq>;
    static constexpr unsigned weight_length = 12288;
    static_assert((P - 1) % weight_length == 0 && (Q - 1) % weight_length == 0);
    static_assert(Mont32<P>::power(Ap,weight_length) == 2 && Mont32<Q>::power(Aq,weight_length) == 2);
    static typename Base::value weight_base(unsigned p, unsigned length) {
        return Base::powers({Ap,Aq}, U(weight_length/length)*p);
    }
};

using Dual = WeightedPair<q1,q2,7,7,387423399u,256742910u>;
using Dual21 = WeightedPair<ecm_stage1::crt_weighted_q21,q2,15,7,580067563u,256742910u>;

template<class F>
inline constexpr bool is_weighted_pair = std::is_same_v<F,Dual> || std::is_same_v<F,Dual21>;

using BabyKoala = PrimePair<2013265921u,2130706433u,31,3>;
using KoalaTeddy = PrimePair<ecm_stage1::crt_koala,ecm_stage1::crt_teddy,3,5>;

template<uint32_t P, uint32_t Generator>
struct SinglePrime : Mont32<P> {
    using value = uint32_t;
    using M = Mont32<P>;
    static constexpr U modulus = P;
    static value literal(U a) { return uint32_t(a % P); }
    static value powers(value a, U n) { return M::power(a,n); }
    static value reciprocal(value a) { return powers(a,P-2); }
    static value times(value a, value b) { return uint32_t(U(a)*b%P); }
    static value root(unsigned length) { return powers(Generator,(P-1)/length); }
    static __device__ value input(uint32_t a) { return a; }
    static __device__ value coefficient(value a) { return a; }
};

struct SingleQ1 : SinglePrime<q1,7> {
    static value weight_base(unsigned p, unsigned length) {
        return powers(387423399u,U(12288/length)*p);
    }
};

using Baby = SinglePrime<2013265921u,31>;

namespace gf61 = stage1::m61_field;
struct Mersenne61 {
    using value = gf61::Pair;
    static constexpr U modulus = gf61::m61;
    static value literal(U a) { return {a,0}; }
    static value root(unsigned length) { return gf61::roots61(length)[1]; }
    static value reciprocal(value a) { return {a.x,gf61::sub61(0,a.y)}; }
    static value powers(value a, U n) { return gf61::power(a,n,literal(1),gf61::mul_pair); }
    static value times(value a, value b) { return gf61::mul_pair(a,b); }
    static value encode(value a) { return a; }
    static __device__ value add(value a, value b) { return gf61::add_pair(a,b); }
    static __device__ value sub(value a, value b) { return gf61::sub_pair(a,b); }
    static __device__ value mul(value a, value b) { return gf61::mul_pair(a,b); }
};

struct Gold {
    using value = U;
    static constexpr U modulus = GL_P;
    static value literal(U a) { return a; }
    static value powers(value a, U e) { return gl_pow_host(a,e); }
    static value reciprocal(value a) { return powers(a,GL_P-2); }
    static value times(value a, value b) { return gl_mul_host(a,b); }
    static value encode(value a) { return a; }
    static value root(unsigned length) { return powers(7,(GL_P-1)/length); }
    static __device__ value input(uint32_t a) { return a; }
    static __device__ value add(value a, value b) { return gl_add_dev(a,b); }
    static __device__ value sub(value a, value b) { return gl_sub_dev(a,b); }
    static __device__ value mul(value a, value b) { return gl_mul(a,b); }
    static __device__ U coefficient(value a) { return a; }
};

template<class F>
auto twiddle(unsigned width, bool inverse, bool radix4) {
    auto root = F::root(width);
    if (inverse) root = F::reciprocal(root);
    auto table = std::vector<typename F::value>(radix4 ? width * 2 : width,F::encode(F::literal(1)));
    for (unsigned half = 1; half < width; half *= 2) {
        const auto step = F::powers(root,width/(2*half));
        auto value = F::literal(1);
        for (unsigned j = 0; j < half; ++j, value = F::times(value,step))
            table[half - 1 + j] = F::encode(value);
    }
    if (radix4) for (unsigned quarter = 1; quarter <= width / 4; quarter *= 2) {
        const auto step = F::powers(root,3*(width/(4*quarter)));
        auto value = F::literal(1);
        for (unsigned j = 0; j < quarter; ++j, value = F::times(value,step))
            table[width + quarter - 1 + j] = F::encode(value);
    }
    return table;
}

template<class F>
auto cubic_table(unsigned width, bool cubic, bool inverse) {
    std::vector<typename F::value> out;
    if (!cubic) return out;
    auto root = F::root(3*width);
    if (inverse) root = F::reciprocal(root);
    const auto second = F::times(root,root);
    out.resize(2*width+1);
    auto a = F::literal(1), b = a;
    for (unsigned j = 0; j < width; ++j) {
        out[j] = F::encode(a);
        out[width+j] = F::encode(b);
        a = F::times(a,root);
        b = F::times(b,second);
    }
    out.back() = F::encode(a);
    return out;
}

template<class F>
void weighted_pair_weights(layout::Shape shape, const stage1::WeightedTables& geometry,
                           std::vector<typename F::value>& forward, std::vector<typename F::value>& inverse) {
    auto weight = F::literal(1);
    auto iw = F::reciprocal(F::literal(shape.length));
    const auto half = F::reciprocal(F::literal(2));
    const auto step = F::times(F::powers(F::literal(2),shape.p / shape.length),
                               F::reciprocal(F::weight_base(shape.p,shape.length)));
    const auto inverse_step = F::reciprocal(step);
    for (const auto& digit : geometry.digits) {
        forward.push_back(F::encode(F::encode(weight)));
        inverse.push_back(iw);
        weight = F::times(weight,step);
        iw = F::times(iw,inverse_step);
        if (digit.width > shape.p / shape.length) {
            weight = F::times(weight,F::literal(2));
            iw = F::times(iw,half);
        }
    }
}

inline stage1::WeightedTables linear_geometry(layout::Shape shape, unsigned output_words) {
    stage1::WeightedTables out;
    const unsigned coefficient_count = 2*shape.digits - 1;
    for (unsigned i = 0; i < coefficient_count; ++i) {
        const unsigned bit = i * shape.bpw;
        const unsigned width = bit < shape.p ? std::min(shape.bpw,shape.p-bit) : 0;
        out.digits.push_back({1,bit,width});
    }
    const auto lower = [&](unsigned bit) {
        return std::min(coefficient_count,(bit + shape.bpw - 1)/shape.bpw);
    };
    for (unsigned i = 0; i < output_words; ++i) {
        const unsigned bit = 32*i;
        out.limbs.push_back({lower(bit > 63 ? bit - 63 : 0),lower(bit + 32)});
    }
    out.wraps = {shape.length,shape.length,shape.length,shape.length};
    return out;
}

template<class Field>
struct Tables {
    using V = typename Field::value;
    const V *forward_weight, *inverse_weight, *forward_twiddle, *inverse_twiddle;
    const V *forward_cubic, *inverse_cubic;
    const stage1::WeightedDigit* digits;
    layout::WeightedLimbSource carry;
    unsigned width, log_width;
};

template<bool Inverse, class F, bool Warp>
__device__ void radix2(typename F::value* shared, unsigned width, unsigned log_width,
                       const typename F::value* twiddle, unsigned planes) {
    const auto warp_tail = [&] {
      if constexpr (Warp) {
        const unsigned lane = threadIdx.x % 32;
        for (unsigned i = threadIdx.x; i < planes * width; i += blockDim.x) {
            auto value = shared[i];
#pragma unroll
            for (unsigned stage = 0; stage < 5; ++stage) {
                const unsigned half = 1u << (Inverse ? stage : 4 - stage);
                const auto tw = twiddle[half - 1 + (lane & (half - 1))];
                const bool high = (lane & half) != 0;
                if constexpr (Inverse) if (high) value = F::mul(value,tw);
                const typename F::value other{
                    __shfl_xor_sync(0xffffffffu,value.x,half), __shfl_xor_sync(0xffffffffu,value.y,half)
                };
                if constexpr (Inverse) value = high ? F::sub(other,value) : F::add(value,other);
                else value = high ? F::mul(F::sub(other,value),tw) : F::add(value,other);
            }
            shared[i] = value;
        }
        __syncthreads();
      }
    };
    if constexpr (Warp && Inverse) warp_tail();
    const unsigned first = Warp ? 5 : 0;
    for (unsigned step = first; step < log_width; ++step) {
        const unsigned half = 1u << (Inverse ? step : log_width - 1 - (step - first));
        for (unsigned i = threadIdx.x; i < planes * width / 2; i += blockDim.x) {
            const unsigned j = i & (half - 1), lo = 2 * (i - j) + j;
            auto a = shared[lo], b = shared[lo + half];
            const auto w = twiddle[half - 1 + j];
            if constexpr (Inverse) b = F::mul(b,w);
            shared[lo] = F::add(a,b);
            const auto v = F::sub(a,b);
            shared[lo + half] = Inverse ? v : F::mul(v,w);
        }
        __syncthreads();
    }
    if constexpr (Warp && !Inverse) warp_tail();
}

// A radix-3 outer transform leaves three contiguous power-of-two planes.
// Even log widths end at quarters 16/4/1, odd widths at 32/8/2 plus a pair.
template<bool Odd>
__device__ __forceinline__ unsigned crt_tile_slot(unsigned j) {
    const unsigned column = (j >> 4) & 3;
    if constexpr (Odd) return j ^ (column << 1) ^ ((column & 2) << 2);
    return j ^ (column | (column << 2));
}

// The unpaired radix-2 operates on adjacent frequencies. Both lanes have
// their input in registers when loading products.
__device__ __forceinline__ uint2 crt_tile_pair(uint2 value) {
    const uint2 peer{__shfl_xor_sync(0xffffffffu,value.x,1),__shfl_xor_sync(0xffffffffu,value.y,1)};
    return threadIdx.x & 1 ? Dual::sub(peer,value) : Dual::add(value,peer);
}

template<class F, unsigned SwizzleQuarter = 0, bool Odd = false, class Load>
__device__ void radix4_forward_butterfly(typename F::value* shared, unsigned width, unsigned quarter,
                                        unsigned i, const typename F::value* twiddle, Load load) {
    const unsigned j = i & (quarter - 1), lo = 4 * (i - j) + j;
    const auto a = load(lo), b = load(lo+quarter);
    const auto c = load(lo+2*quarter), d = load(lo+3*quarter);
    const auto u = F::add(a,c), v = F::add(b,d);
    const auto x = F::sub(a,c), y = F::mul(F::sub(b,d),twiddle[2]);
    // At the boundary quarter (16 for even, 32 for odd) we change the layout
    // within each warp's group. All four operands must be read before any lane overwrites a peer.
    if constexpr (SwizzleQuarter == (Odd ? 32u : 16u)) __syncwarp();
    const auto slot = [=](unsigned pos) {
        if constexpr (SwizzleQuarter) return crt_tile_slot<Odd>(pos);
        else return pos;
    };
    shared[slot(lo)] = F::add(u,v);
    if constexpr (SwizzleQuarter == 1) {
        shared[slot(lo+1)] = F::sub(u,v);
        shared[slot(lo+2)] = F::add(x,y);
        shared[slot(lo+3)] = F::sub(x,y);
    } else {
        shared[slot(lo+quarter)] = F::mul(F::sub(u,v),twiddle[quarter - 1 + j]);
        shared[slot(lo+2*quarter)] = F::mul(F::add(x,y),twiddle[2*quarter - 1 + j]);
        shared[slot(lo+3*quarter)] = F::mul(F::sub(x,y),twiddle[width + quarter - 1 + j]);
    }
}

template<class F, bool SyncBeforeStore = false, class Store>
__device__ __forceinline__ void radix4_inverse_outputs(typename F::value a, typename F::value v,
                                                       typename F::value x, typename F::value y,
                                                       typename F::value root, unsigned quarter, Store store) {
    const auto a0 = F::add(a,v), b0 = F::sub(a,v);
    const auto c0 = F::add(x,y), d0 = F::mul(F::sub(x,y),root);
    if constexpr (SyncBeforeStore) __syncwarp();
    store(0,F::add(a0,c0));
    store(quarter,F::add(b0,d0));
    store(2*quarter,F::sub(a0,c0));
    store(3*quarter,F::sub(b0,d0));
}

template<class F, bool UnitTwiddles = false, class Load, class Store>
__device__ void radix4_inverse_butterfly(unsigned width, unsigned quarter, unsigned i,
                                        const typename F::value* twiddle, Load load, Store store) {
    const unsigned j = i & (quarter - 1), lo = 4 * (i - j) + j;
    const auto a = load(lo);
    auto v = load(lo+quarter), x = load(lo+2*quarter), y = load(lo+3*quarter);
    if constexpr (!UnitTwiddles) {
        v = F::mul(v,twiddle[quarter - 1 + j]);
        x = F::mul(x,twiddle[2*quarter - 1 + j]);
        y = F::mul(y,twiddle[width + quarter - 1 + j]);
    }
    radix4_inverse_outputs<F>(a,v,x,y,twiddle[2],quarter,[&](unsigned offset, typename F::value value) {
        store(lo+offset,value);
    });
}

template<unsigned Length, unsigned BlockThreads, class F = Dual>
struct CrtTile {
    static constexpr bool cubic = Length % 3 == 0;
    static constexpr unsigned width = cubic ? Length / 3 : Length;
    static constexpr bool odd = width == 512 || width == 2048;
    static constexpr unsigned boundary = odd ? 32 : 16;
    static_assert(Length == 512 || Length == 768 || Length == 1024 || Length == 1536 || Length == 2048 ||
                  Length == 3072 || Length == 4096 || Length == 6144);
    static_assert(BlockThreads % 32 == 0 && Length % 128 == 0);

    template<bool Inverse, unsigned Quarter>
    static __device__ __forceinline__ void stage(uint2* shared, const uint2* twiddle) {
        // Each warp owns whole groups of 4*boundary values through the
        // three low stages. A partial block still contains only full warps.
        for (unsigned first = 0; first < Length/4; first += BlockThreads) {
            const unsigned i = first+threadIdx.x;
            if (i >= Length/4) break;
            if constexpr (Inverse) {
                const unsigned j = i & (Quarter-1), lo = 4*(i-j)+j;
                // The permutation is XOR-linear. Fold each fixed butterfly
                // offset into the address separately, including quarter 8.
                const unsigned input = Quarter <= boundary ? crt_tile_slot<odd>(lo) : lo;
                const auto load = [=](unsigned offset) {
                    return shared[input ^ (Quarter <= boundary ? crt_tile_slot<odd>(offset) : offset)];
                };
                const auto a = load(0);
                auto v = load(Quarter), x = load(2*Quarter), y = load(3*Quarter);
                if constexpr (Quarter != 1) {
                    v = F::mul(v,twiddle[Quarter-1+j]);
                    x = F::mul(x,twiddle[2*Quarter-1+j]);
                    y = F::mul(y,twiddle[width+Quarter-1+j]);
                }
                radix4_inverse_outputs<F,Quarter == boundary>(a,v,x,y,twiddle[2],Quarter,
                    [&](unsigned offset, uint2 value) {
                        if constexpr (Quarter < boundary)
                            shared[input ^ crt_tile_slot<odd>(offset)] = value;
                        else
                            shared[lo+offset] = value;
                    });
            } else {
                const auto load = [=](unsigned index) {
                    return shared[Quarter < boundary ? crt_tile_slot<odd>(index) : index];
                };
                radix4_forward_butterfly<F,Quarter <= boundary ? Quarter : 0,odd>(
                    shared,width,Quarter,i,twiddle,load);
            }
        }
        if constexpr (Inverse ? Quarter < boundary : Quarter <= boundary && Quarter > 2)
            __syncwarp();
        else
            __syncthreads();
    }

    template<bool Inverse>
    static __device__ __forceinline__ void transform(uint2* shared, const uint2* twiddle) {
        // Single-plane pack and reconstruction already own the outer radix-4.
        constexpr unsigned outer = cubic ? width/4 : width/16;
        static_assert(outer == boundary || outer == 4*boundary || outer == 16*boundary);
        if constexpr (!Inverse && outer >= 16*boundary) stage<false,16*boundary>(shared,twiddle);
        if constexpr (!Inverse && outer >= 4*boundary) stage<false,4*boundary>(shared,twiddle);
        stage<Inverse,Inverse ? boundary/16 : boundary>(shared,twiddle);
        stage<Inverse,boundary/4>(shared,twiddle);
        stage<Inverse,Inverse ? boundary : boundary/16>(shared,twiddle);
        if constexpr (Inverse && outer >= 4*boundary) stage<true,4*boundary>(shared,twiddle);
        if constexpr (Inverse && outer >= 16*boundary) stage<true,16*boundary>(shared,twiddle);
    }
};

template<bool Inverse, class F>
__device__ __forceinline__ void radix4_stage(typename F::value* shared, unsigned width, unsigned quarter,
                                             const typename F::value* twiddle, unsigned butterflies) {
    for (unsigned i = threadIdx.x; i < butterflies; i += blockDim.x) {
        const auto load = [=](unsigned j) { return shared[j]; };
        if constexpr (Inverse) {
            radix4_inverse_butterfly<F>(width,quarter,i,twiddle,load,
                                       [=](unsigned j, typename F::value v) { shared[j] = v; });
        } else {
            radix4_forward_butterfly<F>(shared,width,quarter,i,twiddle,load);
        }
    }
    __syncthreads();
}

template<class F>
__device__ __forceinline__ void radix4_unpaired_stage(typename F::value* shared, unsigned butterflies) {
    for (unsigned i = threadIdx.x; i < butterflies; i += blockDim.x) {
        const auto a = shared[2*i], b = shared[2*i+1];
        shared[2*i] = F::add(a,b);
        shared[2*i+1] = F::sub(a,b);
    }
    __syncthreads();
}

template<bool Inverse, class F, bool SkipFirst, bool SkipLast, unsigned Planes, unsigned LogWidth>
__device__ __forceinline__ void radix4_fixed(typename F::value* shared, const typename F::value* twiddle) {
    constexpr unsigned width = 1u << LogWidth, extra = LogWidth & 1;
    if constexpr (Inverse && !SkipFirst && extra) radix4_unpaired_stage<F>(shared,Planes * width / 2);
    // Odd DIT consumes its extra radix-2 before the first radix-4 butterfly.
    constexpr unsigned first = extra + 2 * unsigned(SkipFirst && !(Inverse && extra));
#pragma unroll
    for (unsigned stage = first; stage < LogWidth - 2 * unsigned(SkipLast); stage += 2) {
        const unsigned quarter = 1u << (Inverse ? stage : LogWidth - 2 - (stage - extra));
        radix4_stage<Inverse,F>(shared,width,quarter,twiddle,Planes * width / 4);
    }
    if constexpr (!Inverse && extra) radix4_unpaired_stage<F>(shared,Planes * width / 2);
}

template<bool Inverse, class F, bool SkipFirst = false, bool SkipLast = false, unsigned Planes = 1, bool FixedSchedule = true>
__device__ void radix4(typename F::value* shared, unsigned width, unsigned log_width,
                       const typename F::value* twiddle) {
    static_assert(Inverse || !SkipLast);
    // Keep the runtime path for the standalone probes' other geometries.
    if constexpr (FixedSchedule && (std::is_same_v<F,KoalaTeddy> || is_weighted_pair<F>)) {
        if constexpr (Planes == 3) {
            switch (log_width) {
            case 6: return radix4_fixed<Inverse,F,SkipFirst,SkipLast,Planes,6>(shared,twiddle);
            case 7: return radix4_fixed<Inverse,F,SkipFirst,SkipLast,Planes,7>(shared,twiddle);
            case 8: return radix4_fixed<Inverse,F,SkipFirst,SkipLast,Planes,8>(shared,twiddle);
            case 9: return radix4_fixed<Inverse,F,SkipFirst,SkipLast,Planes,9>(shared,twiddle);
            }
        } else {
            switch (log_width) {
            case 8: return radix4_fixed<Inverse,F,SkipFirst,SkipLast,Planes,8>(shared,twiddle);
            case 9: return radix4_fixed<Inverse,F,SkipFirst,SkipLast,Planes,9>(shared,twiddle);
            case 10: return radix4_fixed<Inverse,F,SkipFirst,SkipLast,Planes,10>(shared,twiddle);
            case 11: return radix4_fixed<Inverse,F,SkipFirst,SkipLast,Planes,11>(shared,twiddle);
            case 12: return radix4_fixed<Inverse,F,SkipFirst,SkipLast,Planes,12>(shared,twiddle);
            }
        }
    }
    const bool extra = log_width & 1;
    // Put the unpaired radix-2 at the same end of the transform in both directions.
    if constexpr (Inverse && !SkipFirst) if (extra) radix4_unpaired_stage<F>(shared,Planes * width / 2);
    // An odd inverse already starts with radix-2, which does not advance the radix-4 loop.
    const unsigned first = extra + 2 * unsigned(SkipFirst && !(Inverse && extra));
    for (unsigned stage = first; stage < log_width - 2 * unsigned(SkipLast); stage += 2) {
        const unsigned quarter = 1u << (Inverse ? stage : log_width - 2 - (stage - extra));
        radix4_stage<Inverse,F>(shared,width,quarter,twiddle,Planes * width / 4);
    }
    if constexpr (!Inverse) if (extra) radix4_unpaired_stage<F>(shared,Planes * width / 2);
}

template<bool Inverse, class F, class Load, class Store>
__device__ void radix3(unsigned width, const typename F::value* table, Load load, Store store) {
    const auto omega = table[2 * width];
    for (unsigned j = threadIdx.x; j < width; j += blockDim.x) {
        const auto a = load(j);
        auto b = load(width + j), c = load(2 * width + j);
        if constexpr (Inverse) {
            b = F::mul(b,table[j]);
            c = F::mul(c,table[width + j]);
        }
        const auto t = F::mul(F::sub(b,c),omega);
        store(j,F::add(a,F::add(b,c)));
        auto u = F::add(F::sub(a,c),t);
        auto v = F::sub(F::sub(a,b),t);
        if constexpr (!Inverse) {
            u = F::mul(u,table[j]);
            v = F::mul(v,table[width + j]);
        }
        store(width + j,u);
        store(2 * width + j,v);
    }
    __syncthreads();
}

template<bool Inverse, class F>
__device__ void radix3(typename F::value* shared, unsigned width, const typename F::value* table) {
    radix3<Inverse,F>(width,table,[=](unsigned j) { return shared[j]; },
                     [=](unsigned j, typename F::value v) { shared[j] = v; });
}

static __device__ inline uint32_t read_digit(const uint32_t* row, stage1::WeightedDigit digit) {
    const unsigned word = digit.bit / 32, shift = digit.bit % 32;
    uint32_t v = row[word] >> shift;
    if (shift + digit.width > 32) v |= row[word + 1] << (32 - shift);
    return v & ((1u << digit.width) - 1);
}

template<class F, bool Warp, bool Cubic, bool Radix4 = false, bool Linear = false, bool Indexed = false,
         bool FixedRadix4 = true, bool Grouped = false, unsigned TileLength = 0,
         unsigned BlockThreads = threads>
__global__ void forward(typename F::value* spectrum, const uint32_t* input,
                        layout::Shape shape, Tables<F> tables, layout::Indices slots = {}) {
    using V = typename F::value;
    extern __shared__ U scratch[];
    auto* shared = reinterpret_cast<V*>(scratch);
    static_assert(!Grouped || Indexed);
    const size_t output = Grouped ? size_t(blockIdx.y)*shape.curves + blockIdx.x : blockIdx.x;
    auto* out = spectrum + output * shape.length;
    size_t source = blockIdx.x;
    if constexpr (Grouped)
        source = size_t(slots.x[blockIdx.y])*shape.curves + blockIdx.x;
    else if constexpr (Indexed)
        source = size_t(slots.x[blockIdx.x / shape.curves])*shape.curves + blockIdx.x%shape.curves;
    const uint32_t* row = input + source * shape.words;
    if constexpr (Linear && Radix4 && !Cubic && !Warp) {
        // A zero-padded linear product uses at most half of this power-of-two
        // tile. Pack the two live quarters directly into the first butterfly.
        const unsigned quarter = tables.width / 4;
        const auto* twiddle = tables.forward_twiddle;
        const auto weight = tables.forward_weight[0];
        const auto pack = [&](unsigned j) {
            return j < shape.digits ? F::mul(F::input(read_digit(row,tables.digits[j])),weight) : F::input(0);
        };
        for (unsigned j = threadIdx.x; j < quarter; j += blockDim.x) {
            const auto a = pack(j);
            auto sum = a, difference = a, even = a, odd = a;
            if (j + quarter < shape.digits) {
                const auto b = pack(j + quarter);
                const auto rotated = F::mul(b,twiddle[2]);
                sum = F::add(a,b);
                difference = F::sub(a,b);
                even = F::add(a,rotated);
                odd = F::sub(a,rotated);
            }
            shared[j] = sum;
            shared[j+quarter] = F::mul(difference,twiddle[quarter-1+j]);
            shared[j+2*quarter] = F::mul(even,twiddle[2*quarter-1+j]);
            shared[j+3*quarter] = F::mul(odd,twiddle[tables.width+quarter-1+j]);
        }
        __syncthreads();
        radix4<false,F,true,false,1,FixedRadix4>(shared,tables.width,tables.log_width,twiddle);
    } else if constexpr (!Linear && Radix4 && !Warp && is_weighted_pair<F>) {
        // Apply each digit's weight as its first butterfly consumes it.
        const auto pack = [&](unsigned j) {
            return F::mul(F::input(read_digit(row,tables.digits[j])),tables.forward_weight[j]);
        };
        const auto* twiddle = tables.forward_twiddle;
        if constexpr (TileLength) {
            using Tile = CrtTile<TileLength,BlockThreads>;
            static_assert(std::is_same_v<F,Dual> && Cubic == Tile::cubic && Indexed && !Tile::odd);
            if constexpr (Cubic) {
                radix3<false,F>(Tile::width,tables.forward_cubic,pack,[=](unsigned j, V v) { shared[j] = v; });
            } else {
                static_assert(TileLength == 1024 && BlockThreads == 256);
                radix4_forward_butterfly<F>(shared,TileLength,TileLength/4,threadIdx.x,twiddle,pack);
                __syncthreads();
            }
            Tile::template transform<false>(shared,twiddle);
        } else if constexpr (Cubic) {
            radix3<false,F>(tables.width,tables.forward_cubic,pack,
                            [=](unsigned j, V v) { shared[j] = v; });
            radix4<false,F,false,false,3,FixedRadix4>(shared,tables.width,tables.log_width,twiddle);
        } else {
            const unsigned quarter = tables.width / 4;
            for (unsigned j = threadIdx.x; j < quarter; j += blockDim.x)
                radix4_forward_butterfly<F>(shared,tables.width,quarter,j,twiddle,pack);
            __syncthreads();
            radix4<false,F,true,false,1,FixedRadix4>(shared,tables.width,tables.log_width,twiddle);
        }
    } else {
        for (unsigned j = threadIdx.x; j < shape.length; j += blockDim.x) {
            if constexpr (Linear) {
                if (j >= shape.digits) {
                    shared[j] = F::input(0);
                    continue;
                }
            }
            shared[j] = F::mul(F::input(read_digit(row,tables.digits[j])),tables.forward_weight[j]);
        }
        __syncthreads();
        if constexpr (!(Warp && std::is_same_v<F,Gold>)) {
            if constexpr (Cubic) radix3<false,F>(shared,tables.width,tables.forward_cubic);
            if constexpr (Radix4)
                radix4<false,F,false,false,Cubic ? 3 : 1,FixedRadix4>(shared,tables.width,tables.log_width,tables.forward_twiddle);
            else
                radix2<false,F,Warp>(shared,tables.width,tables.log_width,tables.forward_twiddle,Cubic ? 3 : 1);
        }
    }
    if constexpr (Warp && std::is_same_v<F,Gold>) {
        ntt_tile_pass<false,true>(out,shared,shape.length,tables.log_width,tables.forward_twiddle);
    } else if constexpr (TileLength) {
        constexpr bool odd = CrtTile<TileLength,BlockThreads>::odd;
        for (unsigned j = threadIdx.x; j < shape.length; j += blockDim.x)
            out[j] = shared[crt_tile_slot<odd>(j)];
    } else {
        for (unsigned j = threadIdx.x; j < shape.length; j += blockDim.x) out[j] = shared[j];
    }
}

struct JoinCarry {
    __device__ unsigned operator()(unsigned low, unsigned high) const { return high == 1 ? low : high; }
};

template<bool Linear, bool Direct = false, unsigned BlockThreads = threads, unsigned FixedLength = 0, class Raw>
__device__ void store_carry(uint32_t* result, layout::Shape shape, Raw load) {
    using Scan = cub::BlockScan<unsigned,BlockThreads>;
    __shared__ typename Scan::TempStorage scan;
    const unsigned stride = (shape.words + BlockThreads - 1) / BlockThreads;
    const unsigned begin = min(threadIdx.x * stride,shape.words);
    const unsigned end = min(begin + stride,shape.words);
    // Weighted digits have at most 31 bits, so words <= FixedLength.
    static_assert(!FixedLength || !Linear);
    constexpr unsigned limit = Linear ? ecm_stage1::crt_edwards_linear_limbs : ecm_stage1::crt_edwards_cyclic_limbs;
    constexpr unsigned at_length = (FixedLength + BlockThreads - 1) / BlockThreads;
    constexpr unsigned max_limbs = FixedLength && at_length < limit ? at_length : limit;
    uint32_t raw[max_limbs];
    unsigned tag = 1, generate = 0, propagate = 0;
#pragma unroll
    for (unsigned j = 0; j < max_limbs; ++j) {
        const unsigned i = begin + j;
        if (i < end) {
            const auto mask = layout::limb_mask(shape,i);
            const U v = load(i,mask);
            raw[j] = uint32_t(v);
            generate |= unsigned(v > mask) << j;
            propagate |= unsigned(v == mask) << j;
            tag = JoinCarry{}(tag,v > mask ? 2 : v == mask ? 1 : 0);
        }
    }
    unsigned prefix, ring;
    Scan(scan).ExclusiveScan(tag,prefix,1u,JoinCarry{},ring);
    unsigned carry = (Linear ? prefix : prefix == 1 ? ring : prefix) == 2;
    auto* out = result;
    if constexpr (!Direct) out += (size_t(blockIdx.y) * shape.curves + blockIdx.x) * shape.words;
#pragma unroll
    for (unsigned j = 0; j < max_limbs; ++j) {
        const unsigned i = begin + j;
        if (i < end) {
            out[i] = !Linear && ring == 1 ? 0u : (raw[j] + carry) & layout::limb_mask(shape,i);
            carry = ((generate | (propagate & (0u - carry))) >> j) & 1u;
        }
    }
}

template<bool Linear, bool ReduceLinear = false, unsigned BlockThreads = threads, unsigned FixedLength = 0, class Coefficient>
__device__ void finish_carry(uint32_t* result, const Coefficient* coefficients, U* sums,
                             layout::Shape shape, layout::WeightedLimbSource source, uint32_t* scratch = nullptr) {
    [[maybe_unused]] const auto output_shape = shape;
    if constexpr (Linear) {
        shape.p = 2 * shape.p + (ReduceLinear ? 2 : 0);
        shape.words = (shape.p + 31)/32;
    }
    for (unsigned i = threadIdx.x; i < shape.words; i += blockDim.x)
        sums[i] = layout::gather_carry_limb<FixedLength>(source,shape,i,[=](unsigned j) {
            return coefficients[j];
        });
    __syncthreads();
    const auto load = [=](unsigned i,uint32_t mask) {
        if constexpr (Linear) return (sums[i] & mask) + (i ? sums[i-1] >> 32 : 0);
        else return stage1::weighted_limb(sums,shape.words,shape.p - 32 * (shape.words - 1),i,mask);
    };
    if constexpr (ReduceLinear) {
        static_assert(Linear);
        store_carry<true,true,BlockThreads>(scratch,shape,load);
        __syncthreads();
        const unsigned offset = output_shape.p / 32;
        const unsigned shift = output_shape.p % 32;
        const auto folded = [=](unsigned i,uint32_t mask) {
            const unsigned high = offset + i;
            U pair = scratch[high];
            if (shift && high + 1 < shape.words) pair |= U(scratch[high+1]) << 32;
            return U(scratch[i] & mask) + (uint32_t(pair >> shift) & mask);
        };
        // A four-way combination can reach 4*M^2. Fold its two highest
        // bits separately so the first scan sees at most a one-bit carry.
        const unsigned twice = 2 * output_shape.p;
        const auto top = (scratch[twice / 32] >> (twice % 32)) & 3u;
        if (top) {
            auto* intermediate = reinterpret_cast<uint32_t*>(sums);
            store_carry<false,true,BlockThreads>(intermediate,output_shape,folded);
            __syncthreads();
            store_carry<false,false,BlockThreads>(result,output_shape,[=](unsigned i,uint32_t) {
                return U(intermediate[i]) + (i == 0 ? top : 0);
            });
        } else {
            store_carry<false,false,BlockThreads>(result,output_shape,folded);
        }
    } else {
        store_carry<Linear,false,BlockThreads,FixedLength>(result,shape,load);
    }

}

enum class DoubleMode { Original, Parity, Shared };

struct MixedInput {
    const uint2* zero;
    bool negative;
};

struct DoubleInput {
    uint32_t* state = nullptr;
    const uint2* square_bits = nullptr;
    DoubleMode mode = DoubleMode::Original;
};

// Each offset is one-based. Zero denotes a diagonal term with weight two,
// which vanishes modulo two just like every off-diagonal pair.
__device__ inline unsigned diagonal_bit(const uint32_t* words, unsigned offset) {
    return offset ? (words[(offset-1)/32] >> ((offset-1)%32)) & 1u : 0;
}

template<class F, bool Warp, bool Cubic, bool Fused, bool Radix4 = false, bool Linear = false,
         bool Indexed = false, bool ReduceLinear = false, unsigned BlockThreads = threads, bool FuseProducts = false,
         bool Lifted = false, unsigned TileLength = 0, bool FixedRadix4 = true, bool Mixed = false>
__global__ void inverse(uint32_t* result, const typename F::value* spectrum,
                        const typename F::value* bias, layout::Shape shape, Tables<F> tables,
                        layout::Indices left = {}, layout::Indices right = {},
                        std::conditional_t<Mixed,MixedInput,DoubleInput> input = {}) {
    using V = typename F::value;
    extern __shared__ U arena[];
    using Coefficient = decltype(F::coefficient(V{}));
    auto* shared = reinterpret_cast<V*>(arena);
    auto* coefficients = reinterpret_cast<Coefficient*>(arena);
    static_assert(sizeof(V) == sizeof(Coefficient));
    constexpr bool weighted_crt = !Linear && Radix4 && !Warp && is_weighted_pair<F>;
    static_assert(!Mixed || (std::is_same_v<F,Dual> && weighted_crt && !Fused && !Indexed));
    static_assert(!FuseProducts || (weighted_crt && !Fused));
    static_assert(!Lifted || (weighted_crt && Fused));
    static_assert(!TileLength || (std::is_same_v<F,Dual> && weighted_crt && !FuseProducts &&
                               Cubic == (TileLength % 3 == 0)));
    auto* x = spectrum + size_t(blockIdx.x) * shape.length;
    auto* y = x + size_t(shape.curves) * shape.length;
    if constexpr (Indexed) {
        static_assert(!Fused);
        x += size_t(left.x[blockIdx.y])*shape.curves*shape.length;
        y = bias + (size_t(right.x[blockIdx.y])*shape.curves + blockIdx.x)*shape.length;
    }
    const auto product = [&](unsigned j) -> V {
        if constexpr (Mixed) {
            // bias is the positive affine entry (x,y,dxy). The group offset
            // is already included in both bases. Plane pitch is the full batch.
            const auto pitch = size_t(shape.curves)*shape.length;
            const auto* affine = bias + size_t(blockIdx.x)*shape.length;
            if (blockIdx.y == 2) return F::mul(x[2*pitch+j],affine[2*pitch+j]);
            const bool h = blockIdx.y == 1;
            const auto a = F::mul(h ? y[j] : x[j],affine[pitch+j]);
            const auto b = F::mul(h ? x[j] : y[j],affine[j]);
            // K=(2^p-1)^2 dominates each product coefficient by coefficient.
            // Both a+b and a+K-b lie in [0,2U].
            return h != input.negative ? F::add(a,F::sub(input.zero[j],b)) : F::add(a,b);
        }
        const auto a = x[j], b = y[j];
        if constexpr (!Fused) {
            return F::mul(a,b);
        } else {
            switch (blockIdx.y) {
            case 0: {
                const auto value = F::mul(a,b);
                return F::add(value,value);
            }
            case 1: {
                const auto z = y[size_t(shape.curves) * shape.length + j];
                if constexpr (Lifted)
                    if (input.mode == DoubleMode::Shared) return F::mul(z,z);
                const auto d = F::sub(bias[j],F::mul(z,z));
                return F::add(F::add(F::mul(a,a),F::mul(b,b)),F::add(d,d));
            }
            case 2: return F::add(F::mul(a,a),F::mul(b,b));
            default: return F::add(F::mul(a,a),F::sub(bias[j],F::mul(b,b)));
            }
        }
    };
    const auto* twiddle = tables.inverse_twiddle;
    if constexpr (FuseProducts) {
        // Consume the spectral products in the first butterfly before writing shared memory.
        if (tables.log_width & 1) {
            for (unsigned i = threadIdx.x; i < shape.length / 2; i += blockDim.x) {
                const unsigned lo = 2*i;
                const auto a = product(lo), b = product(lo+1);
                shared[lo] = F::add(a,b);
                shared[lo+1] = F::sub(a,b);
            }
        } else {
            // The first radix-4 stage has quarter=1, so all three twiddles are unity.
            const auto store = [=](unsigned j, V v) { shared[j] = v; };
            for (unsigned j = threadIdx.x; j < shape.length / 4; j += blockDim.x)
                radix4_inverse_butterfly<F,true>(tables.width,1,j,twiddle,product,store);
        }
    } else if constexpr (TileLength) {
        if constexpr (TileLength == 512) {
            // Use both lanes for each pair even with a small block.
            for (unsigned j = threadIdx.x; j < TileLength; j += BlockThreads)
                shared[crt_tile_slot<true>(j)] = crt_tile_pair(product(j));
        } else if constexpr (CrtTile<TileLength,BlockThreads>::odd) {
            for (unsigned i = threadIdx.x; i < TileLength/2; i += BlockThreads) {
                const auto a = product(2*i), b = product(2*i+1);
                const unsigned lo = crt_tile_slot<true>(2*i);
                shared[lo] = F::add(a,b);
                shared[lo+1] = F::sub(a,b);
            }
        } else {
            for (unsigned j = threadIdx.x; j < TileLength; j += BlockThreads)
                shared[crt_tile_slot<false>(j)] = product(j);
        }
    } else {
        for (unsigned j = threadIdx.x; j < shape.length; j += blockDim.x) shared[j] = product(j);
    }
    __syncthreads();
    if constexpr (weighted_crt) {
        // The final butterfly owns the same slots as the reconstructed coefficients.
        const auto reconstruct = [=](unsigned j, V v) {
            auto coefficient = F::coefficient(F::mul(v,tables.inverse_weight[j]));
            if constexpr (Lifted) {
                static_assert(F::modulus <= UINT64_MAX / 2);
                const auto op = blockIdx.y;
                if (input.square_bits && (input.mode == DoubleMode::Shared ? op != 1 : op == 1)) {
                    unsigned parity = 0;
                    if (op && !(j & 1)) {
                        const auto offsets = input.square_bits[j/2];
                        const auto* a = input.state + size_t(blockIdx.x) * shape.words;
                        const auto* b = a + size_t(shape.curves) * shape.words;
                        parity = diagonal_bit(a,offsets.x) ^ diagonal_bit(a,offsets.y) ^
                                 diagonal_bit(b,offsets.x) ^ diagonal_bit(b,offsets.y);
                        if (op == 3) parity ^= (offsets.x != 0) ^ (offsets.y != 0);
                    }
                    if ((coefficient & 1) != parity) coefficient += F::modulus;
                }
            }
            coefficients[j] = coefficient;
        };
        const auto load = [=](unsigned j) { return shared[j]; };
        if constexpr (TileLength)
            CrtTile<TileLength,BlockThreads>::template transform<true>(shared,twiddle);
        else
            radix4<true,F,FuseProducts,!Cubic,Cubic ? 3 : 1,FixedRadix4>(
                shared,tables.width,tables.log_width,twiddle);
        if constexpr (Cubic) {
            radix3<true,F>(TileLength ? TileLength/3 : tables.width,tables.inverse_cubic,load,reconstruct);
        } else {
            const unsigned width = tables.width;
            const unsigned quarter = width / 4;
            for (unsigned j = threadIdx.x; j < quarter; j += blockDim.x)
                radix4_inverse_butterfly<F>(width,quarter,j,twiddle,load,reconstruct);
            __syncthreads();
        }
    } else {
        if constexpr (Warp && std::is_same_v<F,Gold>)
            ntt_tile_pass<true,true>(shared,shared,shape.length,tables.log_width,tables.inverse_twiddle);
        else {
            if constexpr (Radix4)
                radix4<true,F,false,false,Cubic ? 3 : 1,FixedRadix4>(shared,tables.width,tables.log_width,tables.inverse_twiddle);
            else
                radix2<true,F,Warp>(shared,tables.width,tables.log_width,tables.inverse_twiddle,Cubic ? 3 : 1);
            if constexpr (Cubic) radix3<true,F>(shared,tables.width,tables.inverse_cubic);
        }
        __syncthreads();
        // Linear limb spans only read the support of the zero-padded product.
        const unsigned count = Linear ? 2 * shape.digits - 1 : shape.length;
        for (unsigned j = threadIdx.x; j < count; j += blockDim.x)
            coefficients[j] = F::coefficient(F::mul(shared[j],tables.inverse_weight[Linear ? 0 : j]));
        __syncthreads();
    }

    if constexpr (Lifted) {
        // Block row 1 holds Z² for the shared path. The carry helper adds one row,
        // placing it in state slot 4, away from the X/Y inputs used for parity.
        if (input.mode == DoubleMode::Shared && blockIdx.y == 1)
            result = input.state + 3 * size_t(shape.curves) * shape.words;
    }
    finish_carry<Linear,ReduceLinear,BlockThreads,TileLength>(
        result,coefficients,arena + shape.length * sizeof(V) / sizeof(U),
        shape,tables.carry,reinterpret_cast<uint32_t*>(arena));
}

static __global__ void point_sums(uint32_t* output,const uint32_t* a,const uint32_t* b,
                                 layout::Shape shape,layout::Indices left,layout::Indices right,
                                 unsigned subtract) {
    const auto* x = a + layout::limb(shape,left.x[blockIdx.y],blockIdx.x,0);
    const auto* y = b + layout::limb(shape,right.x[blockIdx.y],blockIdx.x,0);
    const bool sub = (subtract >> blockIdx.y) & 1u;
    store_carry<false>(output,shape,[=](unsigned i,uint32_t mask) {
        return U(x[i]) + (y[i] ^ (sub ? mask : 0));
    });
}

static __global__ void naf_identity(uint32_t* state,layout::Shape shape) {
    const unsigned i = threadIdx.x + blockIdx.x*blockDim.x;
    const unsigned plane = shape.curves*shape.words;
    if (i < 4*plane)
        state[i] = (i >= plane && i < 3*plane && i%shape.words == 0) ? 1u : 0u;
}

static __global__ void mixed_factors(uint32_t* output,const uint32_t* current,const uint32_t* products,
                                     layout::Shape shape) {
    const auto row = [&](const uint32_t* base,unsigned slot) {
        return base + layout::limb(shape,slot,blockIdx.x,0);
    };
    const unsigned op = blockIdx.y;
    const auto* x = op == 3 ? row(products,1) : row(current,op == 0 ? 4 : 2);
    const auto* y = row(products,op == 0 ? 1 : op == 3 ? 0 : 2);
    store_carry<false>(output,shape,[=](unsigned i,uint32_t mask) {
        return U(x[i]) + (y[i] ^ (op != 2 ? mask : 0));
    });
}

static __global__ void forward61(gf61::Pair* spectrum,const uint32_t* input,
                                 layout::Shape shape,Tables<Mersenne61> tables) {
    extern __shared__ gf61::Pair shared61[];
    auto* out = spectrum + size_t(blockIdx.x)*tables.width;
    const auto* row = input + size_t(blockIdx.x)*shape.words;
    for (unsigned j = threadIdx.x; j < tables.width; j += blockDim.x) {
        const unsigned i = 2*j;
        const auto weights = tables.forward_weight[j];
        shared61[j] = {gf61::rotate61(read_digit(row,tables.digits[i]),unsigned(weights.x)),
                       gf61::rotate61(read_digit(row,tables.digits[i+1]),unsigned(weights.y))};
    }
    __syncthreads();
    radix4<false,Mersenne61>(shared61,tables.width,tables.log_width,tables.forward_twiddle);
    for (unsigned j = threadIdx.x; j < tables.width; j += blockDim.x) out[j] = shared61[j];
}

static __global__ void square_bias61(gf61::Pair* output,const gf61::Pair* input,
                                     const gf61::Pair* roots,unsigned width,unsigned log_width) {
    for (unsigned k = threadIdx.x; k <= width/2; k += blockDim.x) {
        const unsigned at = __brev(k) >> (32-log_width);
        const unsigned mirror = __brev(-k & (width-1)) >> (32-log_width);
        const auto square = gf61::product_frequency61<true>(input[at],input[mirror],{},{},roots[k]);
        gf61::store_frequency61(output,at,mirror,square.even,square.odd);
    }
}

template<bool Fused>
__global__ void inverse61(uint32_t* output,const gf61::Pair* spectrum,const gf61::Pair* bias,
                          layout::Shape shape,Tables<Mersenne61> tables) {
    extern __shared__ U arena61[];
    auto* tile = reinterpret_cast<gf61::Pair*>(arena61);
    const unsigned width = tables.width;
    const auto* x = spectrum + size_t(blockIdx.x)*width;
    const auto* y = x + size_t(shape.curves)*width;
    for (unsigned k = threadIdx.x; k <= width/2; k += blockDim.x) {
        const unsigned at = __brev(k) >> (32-tables.log_width);
        const unsigned mirror = __brev(-k & (width-1)) >> (32-tables.log_width);
        const auto root = tables.forward_cubic[k];
        gf61::Pair even,odd;
        if (!Fused || blockIdx.y == 0) {
            const auto xy = gf61::product_frequency61<false>(x[at],x[mirror],y[at],y[mirror],root);
            even = Fused ? gf61::add_pair(xy.even,xy.even) : xy.even;
            odd = Fused ? gf61::add_pair(xy.odd,xy.odd) : xy.odd;
        } else {
            const auto xx = gf61::product_frequency61<true>(x[at],x[mirror],{},{},root);
            const auto yy = gf61::product_frequency61<true>(y[at],y[mirror],{},{},root);
            if (blockIdx.y == 3) {
                const auto cc = gf61::unpack61(bias[at],bias[mirror]);
                even = gf61::add_pair(xx.even,gf61::sub_pair(cc.even,yy.even));
                odd = gf61::add_pair(xx.odd,gf61::sub_pair(cc.odd,yy.odd));
            } else {
                even = gf61::add_pair(xx.even,yy.even);
                odd = gf61::add_pair(xx.odd,yy.odd);
                if (blockIdx.y == 1) {
                    const auto cc = gf61::unpack61(bias[at],bias[mirror]);
                    const auto* z = y + size_t(shape.curves)*width;
                    const auto zz = gf61::product_frequency61<true>(z[at],z[mirror],{},{},root);
                    const auto e = gf61::sub_pair(cc.even,zz.even), o = gf61::sub_pair(cc.odd,zz.odd);
                    even = gf61::add_pair(even,gf61::add_pair(e,e));
                    odd = gf61::add_pair(odd,gf61::add_pair(o,o));
                }
            }
        }
        gf61::store_frequency61(tile,at,mirror,even,odd);
    }
    __syncthreads();
    radix4<true,Mersenne61>(tile,width,tables.log_width,tables.inverse_twiddle);
    for (unsigned j = threadIdx.x; j < width; j += blockDim.x) {
        const auto v = tile[j], iw = tables.inverse_weight[j];
        arena61[2*j] = gf61::mul61(v.x,iw.x);
        arena61[2*j+1] = gf61::mul61(v.y,iw.y);
    }
    __syncthreads();
    finish_carry<false>(output,arena61,arena61 + shape.length,shape,tables.carry);
}

template<class F>
__global__ void square_bias(typename F::value* bias, unsigned length) {
    for (unsigned j = threadIdx.x; j < length; j += blockDim.x) bias[j] = F::mul(bias[j],bias[j]);
}

} // namespace ecm_mersenne_ntt::crt32
