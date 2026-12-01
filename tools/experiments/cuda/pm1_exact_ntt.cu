#include "ecm/stage1/cuda/ntt/pm1_crt.h"
#include "ecm/cuda/ntt/runtime.h"
#include "ecm/stage1/cuda/ntt/weighted.cuh"
#include "../../../kernels/cuda/stage1_ntt_segments.cuh"
#include <cooperative_groups.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <type_traits>

namespace {
using namespace ecm_mersenne_ntt::stage1_layout;
using U = unsigned long long;
constexpr unsigned threads = 256;
constexpr unsigned pack_threads = 128;
constexpr unsigned pack_register_layers = 3;
constexpr unsigned pfa9_length = 9 * 65536;
constexpr unsigned triple_length = 524288;
constexpr unsigned gold_length = 1048576;
constexpr unsigned square_scale_bits = 2;

bool use_type13() {
    const auto* value = std::getenv("ECM_PM1_EXACT_TYPE");
    if (!value) return false;
    if (std::string_view(value)=="13") return true;
    throw std::invalid_argument("ECM_PM1_EXACT_TYPE must be 13 or unset");
}

template<class T> struct Buffer {
    explicit Buffer(size_t n = 0) { if (n) CK(cudaMalloc(&data,n*sizeof(T))); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    void upload(const std::vector<T>& source) const {
        CK(cudaMemcpy(data,source.data(),source.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    T* data = nullptr;
};

struct Stream {
    Stream() { CK(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
    cudaStream_t value{};
};

struct Graph {
    ~Graph() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
    }
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
};

struct Event {
    Event() { CK(cudaEventCreate(&value)); }
    ~Event() { cudaEventDestroy(value); }
    cudaEvent_t value{};
};

template<unsigned Bits>
struct Field {
    using V = std::conditional_t<(Bits>=61),U,uint32_t>;
    static constexpr V mod = Bits==64 ? V(GL_P) : V((1ull << (Bits & 63))-1);
    struct alignas(2*sizeof(V)) Pair { V x,y; };

    __host__ __device__ static V add(V a,V b) {
        if constexpr (Bits==64) return gl_add(a,b);
        const V sum = a+b;
        return sum >= mod ? sum-mod : sum;
    }
    __host__ __device__ static V sub(V a,V b) {
        if constexpr (Bits==64) return gl_sub(a,b);
        return a >= b ? a-b : a+mod-b;
    }
    __host__ __device__ static V half(V a) {
        if constexpr (Bits==64) return (a >> 1)+((a & 1) ? (GL_P+1)/2 : 0);
        return (a+((a & 1) ? mod : 0)) >> 1;
    }
    __host__ __device__ static V reduce(U x) {
        x = (x & mod)+(x >> Bits);
        if constexpr (Bits <= 31) x = (x & mod)+(x >> Bits);
        if constexpr (Bits == 19) x = (x & mod)+(x >> Bits);
        return V(x >= mod ? x-mod : x);
    }
    __host__ __device__ static V mul(V a,V b) {
        if constexpr (Bits==64) {
#ifdef __CUDA_ARCH__
            return gl_mul(a,b);
#else
            return gl_mul_host(a,b);
#endif
        } else if constexpr (Bits==61) {
#ifdef __CUDA_ARCH__
            const U lo = a*b, hi = __umul64hi(a,b);
#else
            U lo,hi;
            mul_64x64_hi_lo(a,b,lo,hi);
#endif
            return reduce((lo & mod)+(lo >> Bits)+(hi << (64-Bits)));
        } else {
            const U prod = U(a)*b;
            const V sum = V((prod & mod)+(prod >> Bits));
            return sum >= mod ? sum-mod : sum;
        }
    }
    __device__ static V from_digit(U x) {
        // The fixed plans use at most 40 bits in a canonical digit.
        if constexpr (Bits==61) {
            return x;
        } else {
            x = (x & mod)+(x >> Bits);
            if constexpr (Bits==19) x = (x & mod)+(x >> Bits);
            return V(x >= mod ? x-mod : x);
        }
    }
    __host__ __device__ static V rotate(V value,unsigned shift) {
        return ((value << shift) & mod) | (value >> (Bits-shift));
    }
    __host__ __device__ static Pair multiply(Pair a,Pair b) {
        if constexpr (Bits==64) return {mul(a.x,b.x),mul(a.y,b.y)};
        const V ac = mul(a.x,b.x), bd = mul(a.y,b.y);
        const V cross = mul(add(a.x,a.y),add(b.x,b.y));
        return {sub(ac,bd),sub(sub(cross,ac),bd)};
    }
    __device__ static Pair square(Pair a) {
        if constexpr (Bits==64) return {mul(a.x,a.x),mul(a.y,a.y)};
        return {mul(add(a.x,a.y),sub(a.x,a.y)),mul(add(a.x,a.x),a.y)};
    }
    __device__ static Pair plus(Pair a,Pair b) { return {add(a.x,b.x),add(a.y,b.y)}; }
    __device__ static Pair minus(Pair a,Pair b) { return {sub(a.x,b.x),sub(a.y,b.y)}; }
    __device__ static Pair scale(Pair a,V b) { return {mul(a.x,b),mul(a.y,b)}; }
    static constexpr U imaginary_unit = 1ull << 48;
    __device__ static U mul_i(U x) { return gl_reduce(x << 48,x >> 16); }
    __device__ static Pair times_i(Pair a) { return {mul_i(a.x),sub(0,mul_i(a.y))}; }
};
using F31 = Field<31>;
using F61 = Field<61>;
using F19 = Field<19>;
using F64 = Field<64>;

template<class T, class Mul>
T power(T base,U exponent,T result,Mul multiply) {
    for (; exponent; exponent >>= 1) {
        if (exponent & 1) result = multiply(result,base);
        base = multiply(base,base);
    }
    return result;
}

template<unsigned Bits>
std::vector<typename Field<Bits>::Pair> make_roots(unsigned length) {
    using F = Field<Bits>;
    using Pair = typename F::Pair;
    if constexpr (Bits==64) {
        // Evaluate x+iy at i=±2^48. A root is represented by (r,r^-1)
        // in these two evaluations, so conjugation still inverts it.
        const U root = gl_pow_host(7,(GL_P-1)/length);
        const U inverse = gl_pow_host(root,GL_P-2);
        std::vector<Pair> roots(length);
        U r = 1, ri = 1;
        for (auto& value : roots) {
            value = {r,ri};
            r = F::mul(r,root);
            ri = F::mul(ri,inverse);
        }
        return roots;
    } else {
        const Pair one{1,0};
        const U order = 1ull << Bits;
        for (unsigned y = 1; y < 64; ++y) {
            const auto norm_one = power(Pair{2,y},order-2,one,F::multiply);
            const auto generator = power(norm_one,order/length,one,F::multiply);
            if (power(generator,length/2,one,F::multiply).x != F::mod-1) continue;
            std::vector<Pair> roots(length);
            roots[0] = one;
            for (unsigned i = 1; i < length; ++i) roots[i] = F::multiply(roots[i-1],generator);
            return roots;
        }
        throw std::runtime_error("norm-one root unavailable");
    }
}

template<class V>
struct Radix9 {
    V root,root2,root4,delta;
};

template<class F>
Radix9<typename F::V> radix9_plan(typename F::V root) {
    const auto root2 = F::mul(root,root), root3 = F::mul(root2,root);
    return {root,root2,F::mul(root2,root2),F::half(F::sub(root3,F::mul(root3,root3)))};
}

template<unsigned Bits>
struct Axis {
    using F = Field<Bits>;
    using V = typename F::V;
    Buffer<typename F::Pair> values, product, roots;
    Radix9<V> forward9{}, inverse9{};
    V inverse_scale = 1;
    Axis(unsigned length,unsigned half,bool pfa9,bool out_of_place)
        : values(length/2),product(out_of_place ? length/2 : 0),roots(half) {
        roots.upload(make_roots<Bits>(half));
        if (!pfa9) return;
        if constexpr ((U(F::mod)-1)%9 == 0) {
            V root = 1;
            for (V a = 2; a < 64; ++a) {
                root = power(a,(U(F::mod)-1)/9,V(1),F::mul);
                if (power(root,3,V(1),F::mul) != 1) break;
            }
            if (power(root,3,V(1),F::mul)==1)
                throw std::runtime_error("radix-9 root unavailable");
            forward9 = radix9_plan<F>(root);
            inverse9 = radix9_plan<F>(power(root,8,V(1),F::mul));
            inverse_scale = power(V(9),U(F::mod)-2,V(1),F::mul);
        } else {
            throw std::invalid_argument("the field lacks a radix-9 base root");
        }
    }

    typename F::Pair* inverse_data() const { return product.data ? product.data : values.data; }
};

struct Digit {
    unsigned bit;
    uint8_t width, shift31, shift61, shift19;
};
struct Wide { U low, high; };

template<int Planes>
__device__ unsigned digit_index(unsigned plane,unsigned column,unsigned width) {
    if constexpr (Planes==1) return column;
    // 65536 is 7 modulo 9. Its inverse modulo 9 is 4.
    return column + width*((4*(plane+9-column%9))%9);
}

template<unsigned Bits>
__device__ unsigned weight_shift(Digit digit) {
    if constexpr (Bits==31) return digit.shift31;
    if constexpr (Bits==61) return digit.shift61;
    return digit.shift19;
}

template<bool Pending,bool Narrow,bool Shuttle = false>
__device__ U extract(const uint32_t* state,const unsigned* headers,Shape s,Digit d) {
    const auto read = [&](unsigned i) -> U {
        if constexpr (Pending) return stage1_segment_word(state,headers,i,limb_mask(s,i));
        return state[i];
    };
    const unsigned word = d.bit/32, shift = d.bit%32;
    U value = read(word);
    if (word+1 < s.words) value |= read(word+1) << 32;
    value >>= shift;
    // PFA9 reads scattered digits, so omit the third limb when the bit window
    // fits in the first two. The 512K layout benefits from the regular loads.
    const bool read_high = Narrow ? shift+d.width > 64 : shift!=0;
    if (read_high && word+2 < s.words) value |= read(word+2) << (64-shift);
    value &= (1ull << d.width)-1;
    if constexpr (Shuttle) {
        constexpr unsigned segment_bits = 32*stage1_carry_segment;
        const unsigned segment = (d.bit+segment_bits-1)/segment_bits;
        const unsigned offset = segment*segment_bits-d.bit;
        if (offset < d.width) {
            const unsigned previous = segment ? segment-1 : stage1_segment_count(s.words)-1;
            value += U((headers[previous] & 3)==2) << offset;
        }
    }
    return value;
}

template<class F,bool Inverse>
__device__ void butterfly(typename F::Pair& a,typename F::Pair& b,typename F::Pair root) {
    const auto left = a;
    const auto right = Inverse ? F::multiply(b,root) : b;
    a = F::plus(left,right);
    const auto diff = F::minus(left,right);
    b = Inverse ? diff : F::multiply(diff,root);
}

template<class F>
__device__ typename F::Pair rotate_quarter(typename F::Pair x,typename F::Pair root) {
    if constexpr (std::is_same_v<F,F64>) {
        const auto y = F::times_i(x);
        return root.x==F::imaginary_unit ? y : F::minus({0,0},y);
    }
    return root.y==1 ? typename F::Pair{F::sub(0,x.y),x.x} : typename F::Pair{x.y,F::sub(0,x.x)};
}

template<class F,bool Inverse>
__device__ void butterfly4(typename F::Pair& x0,typename F::Pair& x1,
                           typename F::Pair& x2,typename F::Pair& x3,
                           typename F::Pair r,typename F::Pair r2,typename F::Pair r3,
                           typename F::Pair quarter) {
    if constexpr (Inverse) {
        const auto t = F::multiply(x1,r2), u = F::multiply(x2,r), v = F::multiply(x3,r3);
        const auto a = F::plus(x0,t), b = F::minus(x0,t);
        const auto c = F::plus(u,v), d = rotate_quarter<F>(F::minus(u,v),quarter);
        x0 = F::plus(a,c); x1 = F::plus(b,d);
        x2 = F::minus(a,c); x3 = F::minus(b,d);
    } else {
        const auto a = F::plus(x0,x2), b = F::plus(x1,x3);
        const auto c = F::minus(x0,x2), d = rotate_quarter<F>(F::minus(x1,x3),quarter);
        x0 = F::plus(a,b); x1 = F::multiply(F::minus(a,b),r2);
        x2 = F::multiply(F::plus(c,d),r); x3 = F::multiply(F::minus(c,d),r3);
    }
}

template<class F,bool Inverse,unsigned Layers>
__device__ void butterflies(typename F::Pair (&values)[1u << Layers],
                            const typename F::Pair* roots,unsigned log_length,
                            unsigned low,unsigned column) {
    constexpr unsigned arms = 1u << Layers;
    const unsigned length = 1u << log_length, stride = 1u << low;
    [[maybe_unused]] const auto radix2 = [&](unsigned level) {
        const unsigned span = 1u << level;
#pragma unroll
        for (unsigned j = 0; j < span; ++j) {
            const unsigned exponent = (j*stride+column) << (log_length-low-level-1);
            const auto root = roots[Inverse ? (-exponent & (length-1)) : exponent];
#pragma unroll
            for (unsigned a = j; a < arms; a += 2*span)
                butterfly<F,Inverse>(values[a],values[a+span],root);
        }
    };
    constexpr unsigned paired = Layers & ~1u;
    if constexpr (!Inverse && Layers!=paired) radix2(paired);
#pragma unroll
    for (unsigned step = 0; step != paired; step += 2) {
        const unsigned level = Inverse ? step : paired-2-step;
        const unsigned span = 1u << level;
        const auto quarter = roots[Inverse ? length-length/4 : length/4];
#pragma unroll
        for (unsigned j = 0; j < span; ++j) {
            const unsigned forward = (j*stride+column) << (log_length-low-level-2);
            const unsigned e = Inverse ? -forward : forward;
            const auto r = roots[e & (length-1)], r2 = roots[(2*e) & (length-1)], r3 = roots[(3*e) & (length-1)];
#pragma unroll
            for (unsigned a = j; a < arms; a += 4*span)
                butterfly4<F,Inverse>(values[a],values[a+span],values[a+2*span],values[a+3*span],r,r2,r3,quarter);
        }
    }
    if constexpr (Inverse && Layers!=paired) radix2(paired);
}

template<unsigned Bits,unsigned Planes,bool Pending,unsigned Layers>
__global__ void pack_outer(const uint32_t* state,const unsigned* headers,const Digit* digits,
                           typename Field<Bits>::Pair* target,const typename Field<Bits>::Pair* roots,
                           Shape s,unsigned log_length,const U* weights) {
    using F = Field<Bits>;
    constexpr unsigned arms = 1u << Layers;
    const unsigned length = 1u << log_length, stride = length/arms;
    const unsigned column = blockIdx.x*blockDim.x+threadIdx.x;
    if (column >= stride) return;
    const unsigned plane = blockIdx.y, width = 2*length;
    typename F::Pair values[arms];
    const auto read = [&](unsigned index) {
        const unsigned j = digit_index<Planes>(plane,index,width);
        const auto d = digits[j];
        const auto value = extract<Pending,Planes==9>(state,headers,s,d);
        if constexpr (Bits==64) return F::mul(value,weights[j]);
        else return F::rotate(F::from_digit(value),weight_shift<Bits>(d));
    };
#pragma unroll
    for (unsigned arm = 0; arm < arms; ++arm) {
        const unsigned j = 2*(column+arm*stride);
        const auto a = read(j), b = read(j+1);
        if constexpr (Bits==64) {
            const auto ib = F::mul_i(b);
            values[arm] = {F::add(a,ib),F::sub(a,ib)};
        } else {
            values[arm] = {a,b};
        }
    }
    if constexpr (Layers)
        butterflies<F,false,Layers>(values,roots,log_length,log_length-Layers,column);
    auto* out = target+plane*length+column;
#pragma unroll
    for (unsigned arm = 0; arm < arms; ++arm) out[arm*stride] = values[arm];
}

struct PackPlan {
    F31::Pair* m31;
    F61::Pair* m61;
    F19::Pair* m19;
    const F31::Pair* roots31;
    const F61::Pair* roots61;
    const F19::Pair* roots19;
};

template<class F,unsigned Layers>
__device__ void store_pack(typename F::Pair (&values)[1u << Layers],
                            typename F::Pair* out,const typename F::Pair* roots,
                            unsigned log_length,unsigned plane,unsigned column) {
    constexpr unsigned arms = 1u << Layers;
    const unsigned stride = 1u << (log_length-Layers);
    if constexpr (Layers)
        butterflies<F,false,Layers>(values,roots,log_length,log_length-Layers,column);
    out += (plane << log_length)+column;
#pragma unroll
    for (unsigned arm = 0; arm < arms; ++arm) out[arm*stride] = values[arm];
}

template<unsigned Planes,bool Pending,bool Shuttle = false,unsigned Arms>
__device__ void read_joint_digits(const uint32_t* state,const unsigned* headers,const Digit* digits,
                                  Shape s,unsigned log_length,unsigned plane,unsigned column,
                                  F31::Pair (&a)[Arms],F61::Pair (&b)[Arms],F19::Pair (&c)[Arms]) {
    const unsigned length = 1u << log_length, stride = length/Arms, width = 2*length;
#pragma unroll
    for (unsigned arm = 0; arm < Arms; ++arm) {
        const unsigned j = 2*(column+arm*stride);
        const auto left = digits[digit_index<Planes>(plane,j,width)];
        const auto right = digits[digit_index<Planes>(plane,j+1,width)];
        const U x = extract<Pending,Planes==9,Shuttle>(state,headers,s,left);
        const U y = extract<Pending,Planes==9,Shuttle>(state,headers,s,right);
        a[arm] = {F31::rotate(F31::from_digit(x),left.shift31),
                  F31::rotate(F31::from_digit(y),right.shift31)};
        b[arm] = {F61::rotate(x,left.shift61),F61::rotate(y,right.shift61)};
        if constexpr (Planes==1)
            c[arm] = {F19::rotate(F19::from_digit(x),left.shift19),
                      F19::rotate(F19::from_digit(y),right.shift19)};
    }
}

template<unsigned Planes,bool Pending,unsigned Layers,bool Shuttle = false>
__device__ void pack_joint_thread(const uint32_t* state,const unsigned* headers,const Digit* digits,
                                  PackPlan plan,Shape s,unsigned log_length,unsigned plane,unsigned column) {
    constexpr unsigned arms = 1u << Layers;
    F31::Pair a[arms];
    F61::Pair b[arms];
    F19::Pair c[arms];
    read_joint_digits<Planes,Pending,Shuttle>(state,headers,digits,s,log_length,plane,column,a,b,c);
    store_pack<F31,Layers>(a,plan.m31,plan.roots31,log_length,plane,column);
    store_pack<F61,Layers>(b,plan.m61,plan.roots61,log_length,plane,column);
    if constexpr (Planes==1)
        store_pack<F19,Layers>(c,plan.m19,plan.roots19,log_length,plane,column);
}

template<unsigned Planes,bool Pending,unsigned Layers,bool Shuttle = false>
__global__ void pack_joint(const uint32_t* state,const unsigned* headers,const Digit* digits,
                           PackPlan plan,Shape s,unsigned log_length) {
    const unsigned column = blockIdx.x*blockDim.x+threadIdx.x;
    if (column < (1u << (log_length-Layers)))
        pack_joint_thread<Planes,Pending,Layers,Shuttle>(state,headers,digits,plan,s,log_length,blockIdx.y,column);
}

template<class F>
__device__ void store_outer_registers(typename F::Pair (&values)[1u << pack_register_layers],
                                      typename F::Pair* local,const typename F::Pair* roots,
                                      unsigned log_length,unsigned low,unsigned column) {
    butterflies<F,false,pack_register_layers>(values,roots,log_length,low,column);
#pragma unroll
    for (unsigned arm = 0; arm < (1u << pack_register_layers); ++arm)
        local[arm*pack_threads+threadIdx.x] = values[arm];
}

template<class F,unsigned Extra>
__device__ void finish_outer_forward(const typename F::Pair* local,typename F::Pair* out,
                                     const typename F::Pair* roots,unsigned log_length,unsigned low,unsigned base) {
    constexpr unsigned arms = 1u << Extra, columns = pack_threads/arms;
    constexpr unsigned register_arms = 1u << pack_register_layers;
    const unsigned stride = 1u << low;
    out += base;
    for (unsigned i = threadIdx.x; i < register_arms*columns; i += pack_threads) {
        const unsigned column = i & (columns-1), major = i/columns;
        typename F::Pair values[arms];
#pragma unroll
        for (unsigned arm = 0; arm < arms; ++arm)
            values[arm] = local[major*pack_threads+arm*columns+column];
        butterflies<F,false,Extra>(values,roots,log_length,low,base+column);
#pragma unroll
        for (unsigned arm = 0; arm < arms; ++arm)
            out[(major*arms+arm)*stride+column] = values[arm];
    }
}

template<unsigned Planes,bool Pending,unsigned Extra,bool Shuttle = false>
__global__ void pack_joint_cooperative(const uint32_t* state,const unsigned* headers,const Digit* digits,
                                       PackPlan plan,Shape s,unsigned log_length) {
    constexpr unsigned arms = 1u << pack_register_layers, columns = pack_threads >> Extra;
    constexpr unsigned entries = arms*pack_threads;
    extern __shared__ uint4 shared[];
    auto* local61 = reinterpret_cast<F61::Pair*>(shared);
    auto* local31 = reinterpret_cast<F31::Pair*>(local61+entries);
    auto* local19 = reinterpret_cast<F19::Pair*>(local31+entries);
    const unsigned first_low = log_length-pack_register_layers, low = first_low-Extra;
    const unsigned stride = 1u << low;
    const unsigned base = blockIdx.x*columns;
    const unsigned column = base+(threadIdx.x & (columns-1))+(threadIdx.x/columns)*stride;
    const unsigned plane = blockIdx.y;
    F31::Pair a[arms];
    F61::Pair b[arms];
    F19::Pair c[arms];
    read_joint_digits<Planes,Pending,Shuttle>(state,headers,digits,s,log_length,plane,column,a,b,c);
    store_outer_registers<F31>(a,local31,plan.roots31,log_length,first_low,column);
    store_outer_registers<F61>(b,local61,plan.roots61,log_length,first_low,column);
    if constexpr (Planes==1) store_outer_registers<F19>(c,local19,plan.roots19,log_length,first_low,column);
    __syncthreads();
    // The first register butterflies are now independent rows. Complete the
    // added levels in this CTA and write their final positions directly.
    const unsigned offset = plane << log_length;
    finish_outer_forward<F31,Extra>(local31,plan.m31+offset,plan.roots31,log_length,low,base);
    finish_outer_forward<F61,Extra>(local61,plan.m61+offset,plan.roots61,log_length,low,base);
    if constexpr (Planes==1) finish_outer_forward<F19,Extra>(local19,plan.m19+offset,plan.roots19,log_length,low,base);
}

template<unsigned Bits,bool Inverse,unsigned Layers>
__global__ void outer(typename Field<Bits>::Pair* data,const typename Field<Bits>::Pair* roots,
                      unsigned log_length,unsigned low) {
    using F = Field<Bits>;
    constexpr unsigned arms = 1u << Layers;
    const unsigned length = 1u << log_length, stride = 1u << low;
    const unsigned group = blockIdx.x*blockDim.x+threadIdx.x;
    if (group >= length/arms) return;
    const unsigned column = group & (stride-1);
    auto* row = data+blockIdx.y*length+(group-column)*arms+column;
    typename F::Pair values[arms];
#pragma unroll
    for (unsigned arm = 0; arm < arms; ++arm) values[arm] = row[arm*stride];
    butterflies<F,Inverse,Layers>(values,roots,log_length,low,column);
#pragma unroll
    for (unsigned arm = 0; arm < arms; ++arm) row[arm*stride] = values[arm];
}

constexpr unsigned outer_shared_layers = 2;
constexpr unsigned outer_cooperative_layers = pack_register_layers+outer_shared_layers;
constexpr unsigned outer_columns = pack_threads >> outer_shared_layers;

template<unsigned Bits,bool Inverse>
__global__ void outer_cooperative(typename Field<Bits>::Pair* data,const typename Field<Bits>::Pair* roots,
                                  unsigned log_length,unsigned low) {
    using F = Field<Bits>;
    using Pair = typename F::Pair;
    constexpr unsigned major_arms = 1u << pack_register_layers, minor_arms = 1u << outer_shared_layers;
    extern __shared__ uint4 shared[];
    auto* local = reinterpret_cast<Pair*>(shared);
    const unsigned stride = 1u << low, stride_tiles = stride/outer_columns;
    const unsigned row = blockIdx.x/stride_tiles;
    const unsigned base = (blockIdx.x%stride_tiles)*outer_columns;
    auto* values = data+(blockIdx.y << log_length)+(row << (low+outer_cooperative_layers));
    const unsigned column = threadIdx.x & (outer_columns-1), minor = threadIdx.x/outer_columns;
    const unsigned first = base+column+minor*stride, major_stride = minor_arms*stride;
    if constexpr (Inverse) {
        // Each thread first solves the low two levels for one major arm.
        for (unsigned major = minor; major < major_arms; major += minor_arms) {
            Pair v[minor_arms];
#pragma unroll
            for (unsigned arm = 0; arm < minor_arms; ++arm)
                v[arm] = values[major*major_stride+arm*stride+base+column];
            butterflies<F,true,outer_shared_layers>(v,roots,log_length,low,base+column);
#pragma unroll
            for (unsigned arm = 0; arm < minor_arms; ++arm)
                local[major*pack_threads+arm*outer_columns+column] = v[arm];
        }
        __syncthreads();
        Pair v[major_arms];
#pragma unroll
        for (unsigned arm = 0; arm < major_arms; ++arm) v[arm] = local[arm*pack_threads+threadIdx.x];
        butterflies<F,true,pack_register_layers>(v,roots,log_length,low+outer_shared_layers,first);
#pragma unroll
        for (unsigned arm = 0; arm < major_arms; ++arm) values[arm*major_stride+first] = v[arm];
    } else {
        Pair v[major_arms];
#pragma unroll
        for (unsigned arm = 0; arm < major_arms; ++arm) v[arm] = values[arm*major_stride+first];
        store_outer_registers<F>(v,local,roots,log_length,low+outer_shared_layers,first);
        __syncthreads();
        finish_outer_forward<F,outer_shared_layers>(local,values,roots,log_length,low,base);
    }
}

template<class F,bool Inverse,unsigned Tile,unsigned Layers,unsigned Offset,bool Load,bool Store>
__device__ void outer_slab_pass(typename F::Pair* data,typename F::Pair* local,const typename F::Pair* roots,
                               unsigned log_length,unsigned low,unsigned base,unsigned columns) {
    using Pair = typename F::Pair;
    constexpr unsigned arms = 1u << Layers;
    const unsigned stride = 1u << low, local_stride = columns << Offset;
    for (unsigned group = threadIdx.x; group < Tile/arms; group += blockDim.x) {
        const unsigned column = group & (local_stride-1);
        const unsigned at = (group-column)*arms+column;
        const unsigned physical = (at/columns)*stride+(at & (columns-1))+base;
        const unsigned root_column = (column/columns)*stride+(column & (columns-1))+base;
        Pair values[arms];
#pragma unroll
        for (unsigned arm = 0; arm < arms; ++arm) {
            if constexpr (Load) values[arm] = data[physical+arm*(stride << Offset)];
            else values[arm] = local[at+arm*local_stride];
        }
        butterflies<F,Inverse,Layers>(values,roots,log_length,low+Offset,root_column);
#pragma unroll
        for (unsigned arm = 0; arm < arms; ++arm) {
            if constexpr (Store) data[physical+arm*(stride << Offset)] = values[arm];
            else local[at+arm*local_stride] = values[arm];
        }
    }
}

template<unsigned Layers>
constexpr unsigned outer_slab_entries = Layers <= 7 ? 1024 : 2048;

template<unsigned Bits,bool Inverse,unsigned Layers>
__global__ void outer_slab(typename Field<Bits>::Pair* data,const typename Field<Bits>::Pair* roots,
                           unsigned log_length,unsigned low) {
    using F = Field<Bits>;
    constexpr unsigned entries = outer_slab_entries<Layers>, columns = entries >> Layers;
    constexpr unsigned bottom = 3, top = 3, middle = Layers-bottom-top;
    extern __shared__ uint4 shared[];
    auto* local = reinterpret_cast<typename F::Pair*>(shared);
    const unsigned stride_tiles = (1u << low)/columns;
    const unsigned row = blockIdx.x/stride_tiles, base = (blockIdx.x%stride_tiles)*columns;
    auto* slab = data+(blockIdx.y << log_length)+(row << (low+Layers));
    if constexpr (Inverse) {
        outer_slab_pass<F,true,entries,bottom,0,true,false>(slab,local,roots,log_length,low,base,columns);
        __syncthreads();
        if constexpr (middle) {
            outer_slab_pass<F,true,entries,middle,bottom,false,false>(slab,local,roots,log_length,low,base,columns);
            __syncthreads();
        }
        outer_slab_pass<F,true,entries,top,bottom+middle,false,true>(slab,local,roots,log_length,low,base,columns);
    } else {
        outer_slab_pass<F,false,entries,top,bottom+middle,true,false>(slab,local,roots,log_length,low,base,columns);
        __syncthreads();
        if constexpr (middle) {
            outer_slab_pass<F,false,entries,middle,bottom,false,false>(slab,local,roots,log_length,low,base,columns);
            __syncthreads();
        }
        outer_slab_pass<F,false,entries,bottom,0,false,true>(slab,local,roots,log_length,low,base,columns);
    }
}

template<class F,bool Inverse>
__device__ void shared_butterflies(typename F::Pair* local,const typename F::Pair* roots,
                                   unsigned log_length,unsigned layers,unsigned pairs,unsigned low = 0) {
    const unsigned length = 1u << log_length;
    for (unsigned step = 0; step < layers-low; ++step) {
        const unsigned level = Inverse ? low+step : layers-1-step;
        const unsigned span = 1u << level;
        for (unsigned i = threadIdx.x; i < pairs; i += blockDim.x) {
            const unsigned j = i & (span-1), a = 2*(i-j)+j;
            const unsigned exponent = j << (log_length-level-1);
            butterfly<F,Inverse>(local[a],local[a+span],roots[Inverse ? (-exponent & (length-1)) : exponent]);
        }
        __syncthreads();
    }
}

template<class F,bool Inverse>
__device__ void radix4_height_butterflies(typename F::Pair* local,const typename F::Pair* roots,
                                          unsigned log_length,unsigned layers,unsigned count) {
    using Pair = typename F::Pair;
    const unsigned length = 1u << log_length, paired = layers & ~1u;
    if constexpr (!Inverse) {
        if (layers!=paired) shared_butterflies<F,false>(local,roots,log_length,layers,count/2,paired);
    }
    for (unsigned step = 0; step < paired; step += 2) {
        const unsigned low = Inverse ? step : paired-2-step;
        const unsigned stride = 1u << low;
        for (unsigned i = threadIdx.x; i < count/4; i += blockDim.x) {
            const unsigned column = i & (stride-1), first = 4*(i-column)+column;
            Pair v[4];
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) v[j] = local[first+j*stride];
            if (low) {
                butterflies<F,Inverse,2>(v,roots,log_length,low,column);
            } else if constexpr (Inverse) {
                const auto a = F::plus(v[0],v[1]), b = F::minus(v[0],v[1]);
                const auto c = F::plus(v[2],v[3]), d = rotate_quarter<F>(F::minus(v[2],v[3]),roots[length-length/4]);
                v[0] = F::plus(a,c); v[1] = F::plus(b,d);
                v[2] = F::minus(a,c); v[3] = F::minus(b,d);
            } else {
                const auto a = F::plus(v[0],v[2]), b = F::plus(v[1],v[3]);
                const auto c = F::minus(v[0],v[2]), d = rotate_quarter<F>(F::minus(v[1],v[3]),roots[length/4]);
                v[0] = F::plus(a,b); v[1] = F::minus(a,b);
                v[2] = F::plus(c,d); v[3] = F::minus(c,d);
            }
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) local[first+j*stride] = v[j];
        }
        __syncthreads();
    }
    if constexpr (Inverse) {
        if (layers!=paired) shared_butterflies<F,true>(local,roots,log_length,layers,count/2,paired);
    }
}

template<unsigned Bits,bool Inverse>
__global__ void tile(typename Field<Bits>::Pair* data,const typename Field<Bits>::Pair* roots,
                     unsigned log_length,unsigned layers) {
    using F = Field<Bits>;
    extern __shared__ uint4 shared[];
    auto* local = reinterpret_cast<typename F::Pair*>(shared);
    const unsigned width = 1u << layers, length = 1u << log_length;
    auto* row = data+blockIdx.y*length+blockIdx.x*width;
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) local[i] = row[i];
    __syncthreads();
    shared_butterflies<F,Inverse>(local,roots,log_length,layers,width/2);
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) row[i] = local[i];
}

template<class F>
__device__ void dft3(typename F::Pair a,typename F::Pair b,typename F::Pair c,
                     typename F::V delta,typename F::Pair& x,typename F::Pair& y,typename F::Pair& z) {
    const auto sum = F::plus(b,c);
    const auto base = F::minus(a,{F::half(sum.x),F::half(sum.y)});
    const auto skew = F::scale(F::minus(b,c),delta);
    x=F::plus(a,sum);
    y=F::plus(base,skew);
    z=F::minus(base,skew);
}

template<class F>
__device__ void dft9(typename F::Pair (&a)[9],Radix9<typename F::V> plan) {
    typename F::Pair t[9];
#pragma unroll
    for (unsigned j = 0; j < 3; ++j)
        dft3<F>(a[j],a[j+3],a[j+6],plan.delta,t[j],t[j+3],t[j+6]);
    t[4] = F::scale(t[4],plan.root);
    t[5] = F::scale(t[5],plan.root2);
    t[7] = F::scale(t[7],plan.root2);
    t[8] = F::scale(t[8],plan.root4);
#pragma unroll
    for (unsigned k = 0; k < 3; ++k)
        dft3<F>(t[3*k],t[3*k+1],t[3*k+2],plan.delta,a[k],a[k+3],a[k+6]);
}

template<class F,bool Inverse,bool AcrossRows>
__device__ void radix9_height_pass(typename F::Pair* local,unsigned height,unsigned line_count,
                                   Radix9<typename F::V> plan) {
    const unsigned step = AcrossRows ? 3*height : height;
    for (unsigned work = threadIdx.x; work < line_count*3*height; work += blockDim.x) {
        const unsigned group = work/height%3;
        const unsigned line = work/(3*height);
        const unsigned at = line*9*height+group*(AcrossRows ? height : 3*height)+(work & (height-1));
        auto a = local[at], b = local[at+step], c = local[at+2*step];
        if constexpr (!Inverse && !AcrossRows) {
            if (group) {
                b = F::scale(b,group==1 ? plan.root : plan.root2);
                c = F::scale(c,group==1 ? plan.root2 : plan.root4);
            }
        }
        dft3<F>(a,b,c,plan.delta,a,b,c);
        if constexpr (Inverse && !AcrossRows) {
            if (group) {
                b = F::scale(b,group==1 ? plan.root : plan.root2);
                c = F::scale(c,group==1 ? plan.root2 : plan.root4);
            }
        }
        // Leave the odd frequency index transposed. The inverse runs the
        // same two in-place stages backwards and the square uses that order.
        local[at] = a;
        local[at+step] = b;
        local[at+2*step] = c;
    }
    __syncthreads();
}

template<class F>
__device__ void square_frequency(typename F::Pair a,typename F::Pair b,typename F::Pair root,
                                 typename F::Pair& even,typename F::Pair& odd) {
    using Pair = typename F::Pair;
    // Both terms are quadratic, so defer division by four to inverse scaling.
    Pair e,o;
    if constexpr (std::is_same_v<F,F64>) {
        const Pair mirror{b.y,b.x};
        e = F::plus(a,mirror);
        o = F::times_i(F::minus(mirror,a));
    } else {
        e = {F::add(a.x,b.x),F::sub(a.y,b.y)};
        o = {F::add(a.y,b.y),F::sub(b.x,a.x)};
    }
    even = F::plus(F::square(e),F::multiply(F::square(o),root));
    odd = F::multiply(e,o);
    odd = F::plus(odd,odd);
}

template<class F,unsigned Planes>
__device__ void square_pair(typename F::Pair (&here)[Planes],typename F::Pair (&opposite)[Planes],
                            typename F::Pair root,Radix9<typename F::V> forward9,Radix9<typename F::V> inverse9) {
    if constexpr (Planes==9) {
        dft9<F>(here,forward9);
        dft9<F>(opposite,forward9);
    }
#pragma unroll
    for (unsigned plane = 0; plane < Planes; ++plane)
        square_frequency<F>(here[plane],opposite[plane],root,here[plane],opposite[plane]);
    if constexpr (Planes==9) {
        dft9<F>(here,inverse9);
        dft9<F>(opposite,inverse9);
    }
#pragma unroll
    for (unsigned plane = 0; plane < Planes; ++plane) {
        const auto c = here[plane], d = opposite[plane];
        if constexpr (std::is_same_v<F,F64>) {
            const auto id = F::times_i(d);
            const auto mirror = F::minus(c,id);
            here[plane] = F::plus(c,id);
            opposite[plane] = {mirror.y,mirror.x};
        } else {
            here[plane] = {F::sub(c.x,d.y),F::add(c.y,d.x)};
            opposite[plane] = {F::add(c.x,d.y),F::sub(d.x,c.y)};
        }
    }
}

template<unsigned Bits,unsigned Planes>
__global__ void pointwise_square(const typename Field<Bits>::Pair* data,typename Field<Bits>::Pair* out,
                                 const typename Field<Bits>::Pair* roots,unsigned log_length,
                                 Radix9<typename Field<Bits>::V> forward9,
                                 Radix9<typename Field<Bits>::V> inverse9) {
    using F = Field<Bits>;
    using Pair = typename F::Pair;
    const unsigned length = 1u << log_length;
    const unsigned k = blockIdx.x*blockDim.x+threadIdx.x;
    if (k > length/2) return;
    const unsigned at = __brev(k) >> (32-log_length);
    const unsigned mirror = __brev(-k & (length-1)) >> (32-log_length);
    const auto root = roots[k];
    // Each thread owns a disjoint conjugate pair across every plane, so the
    // two complete loads precede writes to those same locations in-place.
    Pair here[Planes], opposite[Planes];
#pragma unroll
    for (unsigned plane = 0; plane < Planes; ++plane) {
        here[plane] = data[plane*length+at];
        opposite[plane] = data[plane*length+mirror];
    }
    square_pair<F>(here,opposite,root,forward9,inverse9);
#pragma unroll
    for (unsigned plane = 0; plane < Planes; ++plane) {
        out[plane*length+at] = here[plane];
        if (at != mirror) out[plane*length+mirror] = opposite[plane];
    }
}

template<unsigned Bits,unsigned Planes,bool SplitRadix9 = false>
__global__ void height_square(const typename Field<Bits>::Pair* data,typename Field<Bits>::Pair* out,
                              const typename Field<Bits>::Pair* roots,unsigned log_length,unsigned layers,
                              Radix9<typename Field<Bits>::V> forward9,Radix9<typename Field<Bits>::V> inverse9) {
    using F = Field<Bits>;
    using Pair = typename F::Pair;
    extern __shared__ uint4 shared[];
    auto* local = reinterpret_cast<Pair*>(shared);
    const unsigned length = 1u << log_length, height = 1u << layers;
    const unsigned line_bits = log_length-layers, lines = 1u << line_bits;
    const unsigned q = blockIdx.x, opposite_q = -q & (lines-1);
    const unsigned first_line = __brev(q) >> (32-line_bits);
    const unsigned other_line = __brev(opposite_q) >> (32-line_bits);
    const bool same_line = q==opposite_q;
    const unsigned count = (same_line ? Planes : 2*Planes)*height;
    const auto global_index = [&](unsigned i) {
        const unsigned line = i < Planes*height ? first_line : other_line;
        const unsigned plane = (i >> layers)%Planes;
        return plane*length+line*height+(i & (height-1));
    };
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) local[i] = data[global_index(i)];
    __syncthreads();

    radix4_height_butterflies<F,false>(local,roots,log_length,layers,count);
    if constexpr (SplitRadix9) {
        radix9_height_pass<F,false,true>(local,height,same_line ? 1 : 2,forward9);
        radix9_height_pass<F,false,false>(local,height,same_line ? 1 : 2,forward9);
    }
    // DIF stores the low frequency bits in the line number. A line and its
    // conjugate therefore form a closed square, including the two self lines.
    constexpr unsigned product_groups = SplitRadix9 ? Planes : 1;
    for (unsigned work = threadIdx.x; work < product_groups*height; work += blockDim.x) {
        const unsigned i = work & (height-1);
        const unsigned k = q+((__brev(i) >> (32-layers)) << line_bits);
        if (same_line && k > length/2) continue;
        const unsigned mirror = -k & (length-1);
        const unsigned j = (__brev(mirror >> line_bits) >> (32-layers))+(same_line ? 0 : Planes*height);
        const unsigned first = k <= length/2 ? i : j;
        const unsigned second = k <= length/2 ? j : i;
        constexpr unsigned planes_per_thread = Planes/product_groups;
        const unsigned plane_start = (work >> layers)*planes_per_thread*height;
        Pair here[planes_per_thread], opposite[planes_per_thread];
#pragma unroll
        for (unsigned plane = 0; plane < planes_per_thread; ++plane) {
            here[plane] = local[plane_start+plane*height+first];
            opposite[plane] = local[plane_start+plane*height+second];
        }
        square_pair<F>(here,opposite,roots[k <= length/2 ? k : mirror],forward9,inverse9);
#pragma unroll
        for (unsigned plane = 0; plane < planes_per_thread; ++plane) {
            local[plane_start+plane*height+first] = here[plane];
            if (first!=second) local[plane_start+plane*height+second] = opposite[plane];
        }
    }
    __syncthreads();
    if constexpr (SplitRadix9) {
        radix9_height_pass<F,true,false>(local,height,same_line ? 1 : 2,inverse9);
        radix9_height_pass<F,true,true>(local,height,same_line ? 1 : 2,inverse9);
    }
    radix4_height_butterflies<F,true>(local,roots,log_length,layers,count);
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) out[global_index(i)] = local[i];
}

template<unsigned Bits,unsigned Planes>
__device__ typename Field<Bits>::V unweight(typename Field<Bits>::V value,Digit digit,unsigned log_half,
                                            typename Field<Bits>::V inv9) {
    using F = Field<Bits>;
    const unsigned shift = (2*Bits-weight_shift<Bits>(digit)-log_half-square_scale_bits)%Bits;
    value = F::rotate(value,shift);
    if constexpr (Planes==9) return F::mul(value,inv9);
    return value;
}

template<unsigned Bits,int Planes,bool Terminal>
__device__ typename Field<Bits>::V coefficient(const typename Field<Bits>::Pair* data,
        const typename Field<Bits>::Pair* roots,unsigned digit,unsigned width,Digit d,unsigned log_half,
        typename Field<Bits>::V inv9,const U* gold_inverse = nullptr) {
    using F = Field<Bits>;
    const unsigned plane = Planes==9 ? digit%9 : 0;
    const unsigned column = digit & (width-1), half = width/2;
    data += plane*half;
    const unsigned pair = column/2;
    typename F::Pair x;
    if constexpr (Terminal) {
        const unsigned split = half/2, j = pair & (split-1);
        const auto a = data[j], b = F::multiply(data[j+split],roots[-j & (half-1)]);
        x = pair < split ? F::plus(a,b) : F::minus(a,b);
    } else {
        x = data[pair];
    }
    if constexpr (Bits==64) {
        const U doubled = column & 1 ? F::mul_i(F::sub(x.y,x.x)) : F::add(x.x,x.y);
        return F::mul(doubled,gold_inverse[digit]);
    } else {
        return unweight<Bits,Planes>(column & 1 ? x.y : x.x,d,log_half,inv9);
    }
}

__device__ Wide compose3161(U a,U t) {
    const U shifted = t << 31;
    const U low = shifted-t;
    const U combined = low+a;
    return {combined,(t >> 33)-(shifted<t)+(combined<low)};
}

__device__ Wide recover3164(uint32_t a,U g) {
    // Goldilocks is 3 modulo M31. Compose g + (2^64 - 2^32 + 1)*t.
    constexpr uint32_t inverse_three = (2u*F31::mod+1u)/3u;
    const U t = F31::mul(F31::sub(a,F31::reduce(g)),inverse_three);
    const U low = t-(t << 32);
    const U result = low+g;
    return {result,t-(t!=0)+(result<low)};
}

template<bool Correct>
__device__ Wide recover(uint32_t a,U b,uint32_t c,uint32_t correction_inverse) {
    // (2^31-1) * (2^31+1) == 1 modulo M61.
    const auto t = F61::sub(b,U(a));
    auto result = compose3161(a,F61::add(t,F61::rotate(t,31)));
    if constexpr (Correct) {
        const auto u = F19::add(F19::reduce(result.low),F19::rotate(F19::reduce(result.high),7));
        const U n = F19::mul(F19::sub(c,u),correction_inverse);
        constexpr U shifted = U(F61::mod) << 31;
        constexpr U p_low = shifted-F61::mod;
        constexpr U p_high = (U(F61::mod) >> 33)-(shifted<F61::mod);
        const U lo = p_low*n;
        const U combined = result.low+lo;
        result = {combined,result.high+p_high*n+__umul64hi(p_low,n)+(combined<result.low)};
    }
    return result;
}

__device__ U fragment(Wide value,int shift) {
    if (shift >= 0) return value.low << shift;
    const unsigned offset = unsigned(-shift);
    if (offset >= 64) return value.high >> (offset-64);
    return (value.low >> offset) | (value.high << (64-offset));
}

struct Spectra {
    const F31::Pair *m31,*roots31;
    const F61::Pair *m61,*roots61;
    const F19::Pair *m19,*roots19;
    uint32_t inv31, correction_inverse;
    U inv61;
};

template<class Load>
__device__ U carry_word(Shape s,unsigned i,uint32_t mask,const Digit* digits,const uint2* spans,
                        const unsigned* wraps,unsigned scale,Load load) {
    const auto gather = [&](unsigned word,bool cached) {
        const uint32_t mask = limb_mask(s,word);
        const int start = 32*word;
        const auto span = spans[word];
        U sum = 0;
        for (unsigned j = span.x; j < span.y; ++j) {
            const auto coefficient = load(j,cached);
            sum += fragment(coefficient,int(digits[j].bit)-start) & mask;
        }
        if (word < 4)
            for (unsigned j = wraps[word]; j < s.length; ++j)
                sum += fragment(load(j,false),int(digits[j].bit)-start-int(s.p)) & mask;
        return sum;
    };
    const bool active = i < s.words;
    const U sum = active ? gather(i,true)*scale : 0;
    U previous = __shfl_up_sync(0xffffffffu,uint32_t(sum >> 32),1);
    U value = 0;
    if (active && i) {
        if (threadIdx.x%32==0) previous = (gather(i-1,true)*scale) >> 32;
        value = (sum & mask)+previous;
        if (i+1==s.words) value &= mask;
    } else if (active) {
        const unsigned last = s.words-1, bits = s.p-32*last;
        const U last_sum = gather(last,false)*scale;
        const U tail = (last_sum & limb_mask(s,last))+((gather(last-1,false)*scale) >> 32);
        value = (sum & mask)+(last_sum >> bits)+(tail >> bits);
    }
    return value;
}

template<class Load>
__device__ void summarize_words(Shape s,unsigned begin,const Digit* digits,const uint2* spans,
                                const unsigned* wraps,uint32_t* state,unsigned* headers,
                                unsigned scale,Load load) {
    const unsigned i = begin+threadIdx.x;
    const uint32_t mask = i < s.words ? limb_mask(s,i) : 0;
    const U raw = carry_word(s,i,mask,digits,spans,wraps,scale,load);
    const auto word = stage1_summarize_segment(raw,mask,headers);
    if (i < s.words) state[i] = word;
}

template<unsigned Planes,bool Terminal>
__device__ Wide recover_coefficient(Spectra spectra,Digit d,unsigned j,unsigned width,unsigned log_half) {
    const auto a = coefficient<31,Planes,Terminal>(spectra.m31,spectra.roots31,j,width,d,log_half,spectra.inv31);
    const auto b = coefficient<61,Planes,Terminal>(spectra.m61,spectra.roots61,j,width,d,log_half,spectra.inv61);
    uint32_t c = 0;
    if constexpr (Planes==1)
        c = coefficient<19,Planes,Terminal>(spectra.m19,spectra.roots19,j,width,d,log_half,1);
    return recover<Planes==1>(a,b,c,spectra.correction_inverse);
}

template<class Load>
__device__ void carry_segment(const Digit* digits,const uint2* spans,const unsigned* wraps,
                              Shape s,uint32_t* state,unsigned* headers,unsigned scale,
                              unsigned segment,Wide* coefficients,Load load) {
    const unsigned begin = segment*blockDim.x;
    const unsigned first = spans[begin ? begin-1 : 0].x;
    const unsigned end = spans[min(s.words,begin+blockDim.x)-1].y;
    for (unsigned j = first+threadIdx.x; j < end; j += blockDim.x) coefficients[j-first] = load(j);
    __syncthreads();
    summarize_words(s,begin,digits,spans,wraps,state,headers+segment-blockIdx.x,scale,[&](unsigned j,bool cached) {
        return cached ? coefficients[j-first] : load(j);
    });
}

template<unsigned Planes,bool Terminal>
__device__ void crt_carry_segment(Spectra spectra,const Digit* digits,const uint2* spans,const unsigned* wraps,
                                  Shape s,unsigned width,unsigned log_half,uint32_t* state,unsigned* headers,
                                  unsigned scale,unsigned segment,Wide* coefficients) {
    carry_segment(digits,spans,wraps,s,state,headers,scale,segment,coefficients,[&](unsigned j) {
        return recover_coefficient<Planes,Terminal>(spectra,digits[j],j,width,log_half);
    });
}

template<bool Terminal>
__global__ void carry3164(const F31::Pair* m31,const F31::Pair* roots31,
                          const F64::Pair* gold,const F64::Pair* roots64,const U* inverse,
                          const Digit* digits,const uint2* spans,const unsigned* wraps,
                          Shape s,unsigned width,unsigned log_half,uint32_t* state,unsigned* headers,unsigned scale) {
    extern __shared__ Wide coefficients[];
    carry_segment(digits,spans,wraps,s,state,headers,scale,blockIdx.x,coefficients,[&](unsigned j) {
        const auto d = digits[j];
        const auto a = coefficient<31,1,Terminal>(m31,roots31,j,width,d,log_half,1);
        const auto g = coefficient<64,1,Terminal>(gold,roots64,j,width,d,log_half,1,inverse);
        return recover3164(a,g);
    });
}

template<unsigned Planes,bool Terminal>
__global__ void crt_carry(Spectra spectra,const Digit* digits,const uint2* spans,const unsigned* wraps,
                          Shape s,unsigned width,unsigned log_half,uint32_t* state,unsigned* headers,
                          unsigned scale) {
    extern __shared__ Wide coefficients[];
    crt_carry_segment<Planes,Terminal>(spectra,digits,spans,wraps,s,width,log_half,state,headers,
                                     scale,blockIdx.x,coefficients);
}

struct CarryPackPlan {
    Spectra spectra;
    PackPlan pack;
    const Digit* digits;
    const uint2* spans;
    const unsigned* wraps;
    uint32_t* state;
    unsigned* headers;
    Shape shape;
    unsigned width,log_half,scale;
    bool shuttle;
};

template<unsigned Planes>
__global__ __launch_bounds__(threads,2) void carry_fused(CarryPackPlan plan) {
    constexpr unsigned max_segments = stage1_segment_count((ecm_stage1::pm1_ntt_max_exponent+31)/32);
    constexpr unsigned scan_passes = (max_segments+threads-1)/threads;
    extern __shared__ Wide coefficients[];
    const auto grid = cooperative_groups::this_grid();
    const unsigned segments = stage1_segment_count(plan.shape.words);
    for (unsigned segment = blockIdx.x; segment < segments; segment += gridDim.x) {
        crt_carry_segment<Planes,true>(plan.spectra,plan.digits,plan.spans,plan.wraps,plan.shape,
                                     plan.width,plan.log_half,plan.state,plan.headers,plan.scale,segment,coefficients);
        __syncthreads();
    }
    // In-place spectra may only be overwritten once every CTA has finished
    // the terminal inverse. A cooperative launch guarantees grid residency.
    grid.sync();
    if (!plan.shuttle) {
        if (blockIdx.x==0) stage1_segment_corrections<scan_passes>(plan.headers,plan.headers,segments);
        grid.sync();
    }
    const unsigned columns = 1u << (plan.log_half-pack_register_layers);
    for (unsigned i = blockIdx.x*blockDim.x+threadIdx.x; i < Planes*columns; i += gridDim.x*blockDim.x) {
        const unsigned plane = i >> (plan.log_half-pack_register_layers), column = i & (columns-1);
        if (plan.shuttle) {
            // With an initial carry of zero, each segment's outgoing carry is
            // just its generate bit. Add it to the next digit at its bit offset.
            pack_joint_thread<Planes,false,pack_register_layers,true>(plan.state,plan.headers,plan.digits,
                plan.pack,plan.shape,plan.log_half,plane,column);
        } else {
            pack_joint_thread<Planes,true,pack_register_layers>(plan.state,plan.headers,plan.digits,
                plan.pack,plan.shape,plan.log_half,plane,column);
        }
    }
}

struct CoefficientPair { Wide lower,upper; };
struct PairSpan {
    int first,end;
    __host__ __device__ bool contains(int j) const { return j>=first && j<end; }
};

__host__ __device__ PairSpan segment_span(Shape s,const uint2* spans,unsigned start,int offset) {
    if (start>=s.words) return {};
    const auto end = start+threads < s.words ? start+threads : s.words;
    return {int(spans[start ? start-1 : 0].x)-offset,int(spans[end-1].y)-offset};
}

__host__ __device__ PairSpan pair_span(PairSpan a,PairSpan b) {
    if (b.first==b.end) return a;
    return {a.first < b.first ? a.first : b.first,a.end > b.end ? a.end : b.end};
}

template<unsigned Bits,unsigned Planes>
__device__ typename Field<Bits>::Pair terminal_pair(
    const typename Field<Bits>::Pair* data,const typename Field<Bits>::Pair* roots,
    unsigned digit,unsigned width,unsigned log_half,Digit a,Digit b,typename Field<Bits>::V inv9) {
    using F = Field<Bits>;
    const unsigned plane = Planes==9 ? digit%9 : 0;
    const unsigned column = digit & (width-1), half = width/2;
    const unsigned split = half/2, j = (column/2) & (split-1);
    const bool odd = (column & 1)!=0;
    const auto x = data[plane*half+j], y = data[plane*half+j+split];
    const auto root = roots[-j & (half-1)];
    // The two coefficients need the same component of one radix-2 butterfly.
    const auto first = F::mul(y.x,odd ? root.y : root.x);
    const auto second = F::mul(y.y,odd ? root.x : root.y);
    const auto twist = odd ? F::add(first,second) : F::sub(first,second);
    const auto value = odd ? x.y : x.x;
    const auto plus = F::add(value,twist), minus = F::sub(value,twist);
    const bool reversed = (column & half)!=0;
    return {unweight<Bits,Planes>(reversed ? minus : plus,a,log_half,inv9),
            unweight<Bits,Planes>(reversed ? plus : minus,b,log_half,inv9)};
}

template<unsigned Planes>
__device__ CoefficientPair recover_pair(Spectra spectra,const Digit* digits,unsigned j,
                                        unsigned width,unsigned log_half,unsigned middle) {
    const auto lower = digits[j], upper = digits[j+middle];
    const auto a = terminal_pair<31,Planes>(spectra.m31,spectra.roots31,j,width,log_half,lower,upper,spectra.inv31);
    const auto b = terminal_pair<61,Planes>(spectra.m61,spectra.roots61,j,width,log_half,lower,upper,spectra.inv61);
    F19::Pair c{};
    if constexpr (Planes==1)
        c = terminal_pair<19,Planes>(spectra.m19,spectra.roots19,j,width,log_half,lower,upper,1);
    return {recover<Planes==1>(a.x,b.x,c.x,spectra.correction_inverse),
            recover<Planes==1>(a.y,b.y,c.y,spectra.correction_inverse)};
}

// At 24 bits per digit, a 111-bit coefficient can touch at most four
// following digits. The extra predecessor supplies the incoming carry.
constexpr unsigned row_halo = 5;

template<unsigned Planes,unsigned Columns,unsigned Layers>
constexpr unsigned carry_row_scratch() {
    constexpr unsigned rows = Planes << Layers;
    return rows*((2*Columns+row_halo)*(sizeof(Wide)+sizeof(int))+2*Columns*sizeof(U));
}

template<unsigned Bits,unsigned Planes,unsigned Columns,unsigned Layers>
__device__ void pack_spectral_row_field(const U* normalized,typename Field<Bits>::Pair* temp,
                                        typename Field<Bits>::Pair* out,const typename Field<Bits>::Pair* roots,
                                        const Digit* digits,unsigned width,unsigned base,unsigned log_half) {
    using F = Field<Bits>;
    using Pair = typename F::Pair;
    constexpr unsigned extra = Layers-pack_register_layers, minor_arms = 1u << extra;
    constexpr unsigned major_arms = 1u << pack_register_layers, arms = 1u << Layers;
    constexpr unsigned stripe = 2*Columns, register_columns = Planes*minor_arms*Columns;
    const unsigned low = log_half-Layers, stride = 1u << low, arm_stride = 2*stride;
    for (unsigned i = threadIdx.x; i < register_columns; i += blockDim.x) {
        const unsigned plane = i/(minor_arms*Columns), minor = i/Columns & (minor_arms-1);
        const unsigned x = i & (Columns-1), column = base+x+minor*stride;
        Pair v[major_arms];
#pragma unroll
        for (unsigned major = 0; major < major_arms; ++major) {
            const unsigned arm = major*minor_arms+minor;
            const unsigned physical = 2*(base+x)+arm*arm_stride;
            const unsigned left = digit_index<Planes>(plane,physical,width);
            const unsigned right = digit_index<Planes>(plane,physical+1,width);
            const unsigned left_row = Planes==1 ? arm : ((left >> (log_half+1))*arms+arm);
            const unsigned right_row = Planes==1 ? arm : ((right >> (log_half+1))*arms+arm);
            const U a = normalized[left_row*stripe+2*x];
            const U b = normalized[right_row*stripe+2*x+1];
            v[major] = {F::rotate(F::from_digit(a),weight_shift<Bits>(digits[left])),
                        F::rotate(F::from_digit(b),weight_shift<Bits>(digits[right]))};
        }
        if constexpr (extra==0) {
            store_pack<F,pack_register_layers>(v,out,roots,log_half,plane,column);
        } else {
            butterflies<F,false,pack_register_layers>(v,roots,log_half,log_half-pack_register_layers,column);
#pragma unroll
            for (unsigned major = 0; major < major_arms; ++major) temp[major*register_columns+i] = v[major];
        }
    }
    if constexpr (extra) {
        __syncthreads();
        for (unsigned i = threadIdx.x; i < major_arms*Planes*Columns; i += blockDim.x) {
            const unsigned major = i/(Planes*Columns), plane = i/Columns%Planes, x = i & (Columns-1);
            Pair v[minor_arms];
#pragma unroll
            for (unsigned j = 0; j < minor_arms; ++j) v[j] = temp[i/Columns*minor_arms*Columns+j*Columns+x];
            butterflies<F,false,extra>(v,roots,log_half,low,base+x);
            auto* line = out+(plane << log_half)+base+x;
#pragma unroll
            for (unsigned j = 0; j < minor_arms; ++j) line[(major*minor_arms+j)*stride] = v[j];
        }
        __syncthreads();
    }
}

template<unsigned Planes,unsigned Columns,unsigned Layers,bool Terminal = true>
__global__ void carry_spectral_rows(Spectra spectra,PackPlan pack,const Digit* digits,Shape s,
                                    unsigned width,unsigned log_half,unsigned scale,unsigned halo) {
    constexpr unsigned arms = 1u << Layers, rows = Planes*arms;
    constexpr unsigned stripe = 2*Columns, pitch = stripe+row_halo;
    constexpr unsigned coeff_count = rows*pitch;
    extern __shared__ uint4 shared[];
    auto* coefficients = reinterpret_cast<Wide*>(shared);
    auto* normalized = reinterpret_cast<U*>(coefficients+coeff_count);
    auto* starts = reinterpret_cast<int*>(normalized+rows*stripe);
    const unsigned width_bits = log_half+1, stride_bits = width_bits-Layers;
    const unsigned base = blockIdx.x*Columns, arm_stride = 1u << stride_bits, middle = s.length/2;
    const auto row_start = [&](unsigned row) { return row/arms*width+(row & (arms-1))*arm_stride+2*base; };

    // Opposite outputs differ by half the cyclic digit count and both
    // belong to this block's stripes.
    for (unsigned i = threadIdx.x; i < rows*stripe; i += blockDim.x) {
        const unsigned row = i/stripe, at = i & (stripe-1);
        const unsigned digit = row_start(row)+at;
        if (digit >= middle) continue;
        const unsigned opposite = digit+middle;
        const unsigned opposite_row = (opposite >> width_bits)*arms+((opposite & (width-1)) >> stride_bits);
        CoefficientPair pair;
        if constexpr (Terminal) {
            pair = recover_pair<Planes>(spectra,digits,digit,width,log_half,middle);
        } else {
            pair = {recover_coefficient<Planes,false>(spectra,digits[digit],digit,width,log_half),
                    recover_coefficient<Planes,false>(spectra,digits[opposite],opposite,width,log_half)};
        }
        coefficients[row*pitch+at+row_halo] = pair.lower;
        coefficients[opposite_row*pitch+at+row_halo] = pair.upper;
        starts[row*pitch+at+row_halo] = int(digits[digit].bit);
        starts[opposite_row*pitch+at+row_halo] = int(digits[opposite].bit);
    }
    for (unsigned i = threadIdx.x; i < rows*row_halo; i += blockDim.x) {
        const unsigned row = i/row_halo, at = i%row_halo;
        if (at+halo < row_halo) continue;
        const int linear = int(row_start(row))+int(at)-int(row_halo);
        const unsigned digit = unsigned(linear < 0 ? linear+int(s.length) : linear);
        const auto descriptor = digits[digit];
        coefficients[row*pitch+at] = recover_coefficient<Planes,Terminal>(spectra,descriptor,digit,width,log_half);
        starts[row*pitch+at] = int(descriptor.bit)-(linear < 0 ? int(s.p) : 0);
    }
    __syncthreads();

    constexpr unsigned coefficient_bits = Planes==9 ? 92 : 111;
    const auto digit_sum = [&](unsigned slot,U mask) {
        U sum = coefficients[slot].low & mask;
        const int bit = starts[slot];
#pragma unroll
        for (unsigned k = 1; k < row_halo; ++k) {
            if (k>=halo) break;
            const int delta = bit-starts[slot-k];
            if (delta < int(coefficient_bits)) sum += fragment(coefficients[slot-k],-delta) & mask;
        }
        return sum*scale;
    };
    for (unsigned i = threadIdx.x; i < rows*stripe; i += blockDim.x) {
        const unsigned row = i/stripe, at = i & (stripe-1);
        const unsigned slot = row*pitch+row_halo+at;
        const unsigned bits = digits[row_start(row)+at].width;
        const U mask = (1ull << bits)-1;
        const U raw = digit_sum(slot,mask);
        // Each stripe is a power-of-two subdivision of a warp. Only its
        // first lane must recover the transfer from the overlapping region.
        unsigned previous = __shfl_up_sync(0xffffffffu,unsigned(raw >> bits),1);
        if (!at) {
            const unsigned prev_bits = unsigned(starts[slot]-starts[slot-1]);
            previous = unsigned(digit_sum(slot-1,(1ull << prev_bits)-1) >> prev_bits);
        }
        normalized[i] = (raw & mask)+previous;
    }
    __syncthreads();
    // The per-field packing scratch reuses the retired coefficient storage.
    pack_spectral_row_field<31,Planes,Columns,Layers>(normalized,reinterpret_cast<F31::Pair*>(coefficients),
        pack.m31,pack.roots31,digits,width,base,log_half);
    pack_spectral_row_field<61,Planes,Columns,Layers>(normalized,reinterpret_cast<F61::Pair*>(coefficients),
        pack.m61,pack.roots61,digits,width,base,log_half);
    if constexpr (Planes==1) pack_spectral_row_field<19,Planes,Columns,Layers>(normalized,reinterpret_cast<F19::Pair*>(coefficients),
        pack.m19,pack.roots19,digits,width,base,log_half);
}

// A wide block handles two standard segments concurrently. Each segment
// keeps its own carry transfer and prefix; the downstream scan is unchanged.
__device__ uint32_t summarize_pair_group(U raw,uint32_t mask,unsigned segment,unsigned segments,
                                        unsigned* headers) {
    constexpr unsigned warps = threads/32;
    __shared__ unsigned stops[2*warps], transfers[2*warps];
    const unsigned lane = threadIdx.x%32, warp = threadIdx.x/32;
    const unsigned first_warp = (warp/warps)*warps;
    const unsigned stop = __ballot_sync(0xffffffffu,raw!=mask);
    const unsigned gen = __ballot_sync(0xffffffffu,raw>mask);
    if (!lane) {
        stops[warp] = stop;
        transfers[warp] = stage1_last_carry(stop,gen);
    }
    __syncthreads();
    unsigned prefix = stage1_last_carry(stop & ((1u << lane)-1),gen);
    for (int w = int(warp)-1; prefix==1 && w>=int(first_warp); --w) prefix = transfers[w];
    if (threadIdx.x%threads==0 && segment<segments) {
        unsigned first = threads, whole = 1;
#pragma unroll
        for (unsigned w = 0; w < warps; ++w) {
            const auto bits = stops[first_warp+w];
            if (bits) {
                first = min(first,32*w+unsigned(__ffs(bits)));
                whole = transfers[first_warp+w];
            }
        }
        headers[segment] = (first << 2) | whole;
    }
    return (uint32_t(raw)+unsigned(prefix==2)) & mask;
}

template<unsigned Planes,bool Parallel,bool Sparse = false>
__global__ void paired_carry(Spectra spectra,const Digit* digits,const uint2* spans,const unsigned* wraps,
                             Shape s,unsigned width,unsigned log_half,uint32_t* state,unsigned* headers,
                             unsigned scale) {
    extern __shared__ CoefficientPair pairs[];
    const unsigned segments = stage1_segment_count(s.words), half_segments = (segments+1)/2;
    const unsigned begin = blockIdx.x*threads;
    const unsigned other = begin+half_segments*threads;
    const unsigned middle = s.length/2;
    const auto lower_span = segment_span(s,spans,begin,0);
    const auto upper_span = segment_span(s,spans,other,int(middle));
    const auto limits = pair_span(lower_span,upper_span);
    for (int j = limits.first+int(threadIdx.x); j < limits.end; j += int(blockDim.x)) {
        if constexpr (Sparse) {
            const bool lower = lower_span.contains(j), upper = upper_span.contains(j);
            if (!(lower && upper)) {
                if (lower || upper) {
                    const unsigned digit = unsigned(lower ? j : j+int(middle));
                    auto& pair = pairs[j-limits.first];
                    (digit<middle ? pair.lower : pair.upper) =
                        recover_coefficient<Planes,true>(spectra,digits[digit],digit,width,log_half);
                }
                continue;
            }
        }
        // At the midpoint a segment can straddle the mathematical half.
        const unsigned digit = unsigned(j < 0 ? j+int(middle) : j >= int(middle) ? j-int(middle) : j);
        pairs[j-limits.first] = recover_pair<Planes>(spectra,digits,digit,width,log_half,middle);
    }
    __syncthreads();

    const auto load = [&](unsigned j,bool cached,int offset) -> Wide {
        const bool upper = j>=middle;
        if constexpr (Sparse) {
            if (!cached) return recover_coefficient<Planes,true>(spectra,digits[j],j,width,log_half);
            const auto& pair = pairs[int(j)-offset-limits.first];
            return upper ? pair.upper : pair.lower;
        }
        const auto pair = cached ? pairs[int(j)-offset-limits.first]
            : recover_pair<Planes>(spectra,digits,upper ? j-middle : j,width,log_half,middle);
        return upper ? pair.upper : pair.lower;
    };
    if constexpr (Parallel) {
        const bool upper = threadIdx.x >= threads;
        const unsigned i = (upper ? other : begin)+threadIdx.x%threads;
        const unsigned segment = blockIdx.x+(upper ? half_segments : 0);
        const uint32_t mask = i < s.words ? limb_mask(s,i) : 0;
        const U raw = carry_word(s,i,mask,digits,spans,wraps,scale,
                                 [&](unsigned j,bool cached) { return load(j,cached,upper ? int(middle) : 0); });
        const auto word = summarize_pair_group(raw,mask,segment,segments,headers);
        if (i < s.words) state[i] = word;
    } else {
        summarize_words(s,begin,digits,spans,wraps,state,headers,scale,
                        [&](unsigned j,bool cached) { return load(j,cached,0); });
        if (other < s.words) {
            // The second segment uses the same reduction scratch as the first.
            __syncthreads();
            summarize_words(s,other,digits,spans,wraps,state,headers+half_segments,scale,
                            [&](unsigned j,bool cached) { return load(j,cached,int(middle)); });
        }
    }
}

unsigned blocks(unsigned count,unsigned block = threads) { return (count+block-1)/block; }

enum class CarryFusion { separate, exact, shuttle, split_shuttle, rows };

struct Options {
    unsigned tile = 8;
    unsigned height = 0;
    unsigned height_threads = threads;
    unsigned pack_layers = 0;
    unsigned outer_max = 4;
    unsigned carry_columns = 0;
    CarryFusion carry_fusion = CarryFusion::separate;
    bool pack = true;
    bool carry = true;
    bool terminal = false;
    bool paired = false;
    bool wide_pair = false;
    bool sparse_pair = false;
    bool joint = true;
    bool out_of_place = false;
    bool split_radix9 = false;
    bool fold_row_inverse = true;
    static Options parse() {
        Options result;
        if (const auto* env = std::getenv("ECM_PM1_EXACT_OUT_OF_PLACE"))
            result.out_of_place = std::string_view(env)=="1";
        if (const auto* env = std::getenv("ECM_PM1_EXACT_TILE")) {
            result.tile = unsigned(std::stoi(env));
            if (result.tile<7 || result.tile>11) throw std::invalid_argument("Mersenne tile requires 7-11 layers");
        }
        if (const auto* env = std::getenv("ECM_PM1_EXACT_HEIGHT")) {
            result.height = unsigned(std::stoi(env));
            if (result.height && (result.height<4 || result.height>11))
                throw std::invalid_argument("fused height requires 4-11 layers, or 0 to disable");
        }
        if (const auto* env = std::getenv("ECM_PM1_EXACT_HEIGHT_THREADS")) {
            result.height_threads = unsigned(std::stoi(env));
            if (result.height_threads!=64 && result.height_threads!=128 && result.height_threads!=256)
                throw std::invalid_argument("fused height requires 64, 128 or 256 threads");
        }
        if (const auto* env = std::getenv("ECM_PM1_EXACT_HEIGHT_RADIX9")) {
            const std::string_view mode(env);
            if (mode=="split") result.split_radix9 = true;
            else if (mode!="register") throw std::invalid_argument("height radix-9 requires split or register");
        }
        if (const auto* env = std::getenv("ECM_PM1_EXACT_PACK_LAYERS")) {
            result.pack_layers = unsigned(std::stoi(env));
            if (result.pack_layers && (result.pack_layers<3 || result.pack_layers>6))
                throw std::invalid_argument("joint packing requires 3-6 layers, or 0 for the default");
        }
        if (const auto* env = std::getenv("ECM_PM1_EXACT_OUTER_MAX")) {
            result.outer_max = unsigned(std::stoi(env));
            if (result.outer_max<4 || result.outer_max>9)
                throw std::invalid_argument("outer passes require 4-9 layers");
        }
        if (const auto* env = std::getenv("ECM_PM1_EXACT_CARRY_FUSED")) {
            const std::string_view mode(env);
            if (mode=="exact") result.carry_fusion = CarryFusion::exact;
            else if (mode=="shuttle") result.carry_fusion = CarryFusion::shuttle;
            else if (mode=="split-shuttle") result.carry_fusion = CarryFusion::split_shuttle;
            else if (mode=="rows" || mode=="rows-direct") {
                result.carry_fusion = CarryFusion::rows;
                result.fold_row_inverse = mode=="rows";
            } else if (mode!="0") {
                throw std::invalid_argument("carry fusion must be 0, exact, shuttle, split-shuttle, rows or rows-direct");
            }
        }
        if (const auto* env = std::getenv("ECM_PM1_EXACT_CARRY_COLUMNS")) {
            result.carry_columns = unsigned(std::stoi(env));
            if (result.carry_columns!=8 && result.carry_columns!=16)
                throw std::invalid_argument("row carry requires 8 or 16 columns per block");
        }
        if (const auto* env = std::getenv("ECM_PM1_EXACT_FUSION")) {
            const std::string_view mode(env);
            result.wide_pair = mode=="paired-wide";
            result.sparse_pair = mode=="paired-sparse";
            result.paired = mode=="paired" || result.wide_pair || result.sparse_pair;
            result.joint = mode=="joint" || mode=="joint-plain" || mode=="joint-terminal" || result.paired;
            if (mode=="plain") {
                result.pack = false;
                result.carry = false;
            } else if (mode=="terminal" || mode=="joint-terminal" || result.paired) {
                result.terminal = true;
            } else if (mode=="joint-plain") {
                result.pack = false;
            } else if (mode!="joint" && mode!="carry") {
                throw std::invalid_argument("fusion mode must be plain, carry, terminal, joint, joint-plain, joint-terminal, paired, paired-wide or paired-sparse");
            }
        }
        if (result.pack_layers && (!result.joint || !result.pack))
            throw std::invalid_argument("packing layer selection requires fused joint packing");
        if (result.carry_fusion!=CarryFusion::separate) {
            if (!result.pack || !result.joint || result.paired)
                throw std::invalid_argument("carry fusion requires joint packing and a single-segment carry");
            if (result.carry_fusion!=CarryFusion::split_shuttle && result.terminal)
                throw std::invalid_argument("single-kernel carry fusion uses the standard final carry");
            if ((result.carry_fusion==CarryFusion::exact || result.carry_fusion==CarryFusion::shuttle) &&
                result.pack_layers>pack_register_layers)
                throw std::invalid_argument("cooperative carry fusion requires three-layer joint packing");
        }
        return result;
    }
};

template<unsigned Planes,bool Gold = false>
class Lane {
    const Shape s;
    const unsigned width,half_length,log_half,segments;
    const Options options;
    Stream work;
    Buffer<uint32_t> state;
    Buffer<Digit> digits;
    Buffer<uint2> spans;
    Buffer<unsigned> wraps,headers;
    Axis<31> m31;
    Axis<Gold ? 64 : 61> second;
    Buffer<U> gold_weights,gold_inverse;
    // Allocate the third field only for the 524288-point plan.
    std::optional<Axis<19>> m19;
    unsigned gather_bytes = 0;
    unsigned pair_bytes = 0;
    unsigned fused_blocks = 0;
    unsigned row_bytes = 0;
    unsigned active_halo = 0;
    decltype(&carry_spectral_rows<1,8,3>) row_kernel = nullptr;
    bool shuttle = false;
    uint32_t correction_inverse = 0;

    template<unsigned Bits>
    unsigned height_bytes() const {
        return (2*Planes << options.height)*sizeof(typename Field<Bits>::Pair);
    }

    template<unsigned Bits>
    auto height_kernel() const {
        if constexpr (Planes==9) {
            if (options.split_radix9) return height_square<Bits,Planes,true>;
        }
        return height_square<Bits,Planes,false>;
    }

    template<unsigned Bits>
    void prepare_height(int ordinary,int opt_in) const {
        const auto bytes = height_bytes<Bits>();
        if (bytes > unsigned(opt_in)) throw std::invalid_argument("fused height exceeds block shared memory");
        if (bytes > unsigned(ordinary)) {
            CK(cudaFuncSetAttribute(height_kernel<Bits>(),cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
        }
    }

    template<unsigned Bits,bool Inverse>
    void launch_tile(const Axis<Bits>& axis) const {
        const unsigned size = 1u << options.tile;
        const dim3 grid{half_length/size,Planes};
        const unsigned scratch = size*sizeof(typename Field<Bits>::Pair);
        tile<Bits,Inverse><<<grid,threads,scratch,work.value>>>(
            Inverse ? axis.inverse_data() : axis.values.data,axis.roots.data,log_half,options.tile);
    }

    template<unsigned Bits,bool Inverse>
    void transform(const Axis<Bits>& axis,unsigned start,unsigned stop) const {
        const std::array passes{outer<Bits,Inverse,1>,outer<Bits,Inverse,2>,
                                outer<Bits,Inverse,3>,outer<Bits,Inverse,4>};
        const auto launch = [&](unsigned low,unsigned layers) {
            if constexpr (Planes==9) {
                if (layers>outer_cooperative_layers) {
                    constexpr std::array kernels{outer_slab<Bits,Inverse,6>,outer_slab<Bits,Inverse,7>,
                                                 outer_slab<Bits,Inverse,8>,outer_slab<Bits,Inverse,9>};
                    const unsigned entries = layers<=7 ? outer_slab_entries<6> : outer_slab_entries<8>;
                    kernels[layers-6]<<<dim3(half_length/entries,Planes),pack_threads,
                                        entries*sizeof(typename Field<Bits>::Pair),work.value>>>(
                        Inverse ? axis.inverse_data() : axis.values.data,axis.roots.data,log_half,low);
                    return;
                }
            }
            if (layers==outer_cooperative_layers) {
                constexpr unsigned scratch = (pack_threads << pack_register_layers)*sizeof(typename Field<Bits>::Pair);
                const dim3 grid{half_length/(outer_columns << outer_cooperative_layers),Planes};
                outer_cooperative<Bits,Inverse><<<grid,pack_threads,scratch,work.value>>>(
                    Inverse ? axis.inverse_data() : axis.values.data,axis.roots.data,log_half,low);
                return;
            }
            const dim3 grid{blocks(half_length >> layers),Planes};
            passes[layers-1]<<<grid,threads,0,work.value>>>(
                Inverse ? axis.inverse_data() : axis.values.data,axis.roots.data,log_half,low);
        };
        const auto fits = [&](unsigned low,unsigned layers) {
            if (layers<outer_cooperative_layers) return true;
            if (layers==outer_cooperative_layers) return (1u << low)>=outer_columns;
            const unsigned entries = layers<=7 ? outer_slab_entries<6> : outer_slab_entries<8>;
            return (1u << low)>=(entries >> layers);
        };
        if constexpr (Inverse) {
            for (unsigned low = start; low < stop;) {
                unsigned layers = std::min(stop-low,options.outer_max);
                while (!fits(low,layers)) --layers;
                launch(low,layers);
                low += layers;
            }
        } else {
            for (unsigned high = stop; high > start;) {
                unsigned layers = std::min(high-start,options.outer_max);
                while (!fits(high-layers,layers)) --layers;
                high -= layers;
                launch(high,layers);
            }
        }
    }

    unsigned packed_layers() const {
        if (!options.pack) return 0;
        if (!options.joint) return 4;
        return options.pack_layers ? options.pack_layers : pack_register_layers;
    }

    template<unsigned Bits>
    void pack(const Axis<Bits>& axis,bool pending,unsigned packed) const {
        const dim3 grid{blocks(half_length >> packed),Planes};
        const auto launch = [&](auto deferred) {
            constexpr bool P = decltype(deferred)::value;
            const auto kernel = packed ? pack_outer<Bits,Planes,P,4> : pack_outer<Bits,Planes,P,0>;
            kernel<<<grid,threads,0,work.value>>>(
                state.data,headers.data,digits.data,axis.values.data,axis.roots.data,s,log_half,gold_weights.data);
        };
        if (pending) launch(std::true_type{});
        else launch(std::false_type{});
    }

    PackPlan packing_plan() const {
        return {m31.values.data,second.values.data,m19 ? m19->values.data : nullptr,
                m31.roots.data,second.roots.data,m19 ? m19->roots.data : nullptr};
    }

    template<bool Pending,bool Shuttle = false>
    void joint_pack(unsigned packed) const {
        const auto plan = packing_plan();
        if (packed > pack_register_layers) {
            constexpr std::array kernels{pack_joint_cooperative<Planes,Pending,1,Shuttle>,
                                         pack_joint_cooperative<Planes,Pending,2,Shuttle>,
                                         pack_joint_cooperative<Planes,Pending,3,Shuttle>};
            constexpr unsigned entries = pack_threads << pack_register_layers;
            constexpr unsigned entry_bytes = sizeof(F31::Pair)+sizeof(F61::Pair)+(Planes==1 ? sizeof(F19::Pair) : 0);
            const auto kernel = kernels[packed-pack_register_layers-1];
            const dim3 grid{half_length/entries,Planes};
            kernel<<<grid,pack_threads,entries*entry_bytes,work.value>>>(state.data,headers.data,digits.data,plan,s,log_half);
        } else {
            const auto kernel = packed ? pack_joint<Planes,Pending,pack_register_layers,Shuttle> :
                                        pack_joint<Planes,Pending,0,Shuttle>;
            const dim3 grid{blocks(half_length >> packed,pack_threads),Planes};
            kernel<<<grid,pack_threads,0,work.value>>>(state.data,headers.data,digits.data,plan,s,log_half);
        }
    }

    template<unsigned Bits>
    void convolution(const Axis<Bits>& axis,bool pending,unsigned packed,bool terminal) const {
        if (!options.joint) pack(axis,pending,packed);
        const unsigned height = options.height ? options.height : options.tile;
        transform<Bits,false>(axis,height,log_half-packed);
        if (options.height) {
            const unsigned grid = (half_length >> (height+1))+1;
            const unsigned scratch = height_bytes<Bits>();
            const auto kernel = height_kernel<Bits>();
            kernel<<<grid,options.height_threads,scratch,work.value>>>(
                axis.values.data,axis.inverse_data(),axis.roots.data,log_half,height,axis.forward9,axis.inverse9);
        } else {
            launch_tile<Bits,false>(axis);
            constexpr unsigned product_threads = Planes==9 ? 128 : threads;
            const unsigned grid = blocks(half_length/2+1,product_threads);
            pointwise_square<Bits,Planes><<<grid,product_threads,0,work.value>>>(
                axis.values.data,axis.inverse_data(),axis.roots.data,log_half,axis.forward9,axis.inverse9);
            launch_tile<Bits,true>(axis);
        }
        transform<Bits,true>(axis,height,log_half-unsigned(terminal));
    }

    void prepare_carry_fusion() {
        if (options.carry_fusion==CarryFusion::separate) return;
        if (options.carry_fusion==CarryFusion::rows) {
            // A carried digit is at most 14 above its radix. At bpw >= 24
            // the weighted convolution bound is below 3*length*2^(2*bpw).
            const unsigned margin = ecm_stage1::stage1_ntt_length_log(3*s.length-1)+1;
            if (s.p/s.length < 24 || 2*s.bpw+margin > (Planes==9 ? 91u : 110u)) return;
            active_halo = (Planes==9 ? 91u : 110u)/(s.p/s.length)+1;
            if (carry_columns()==16) select_carry_depth<16>(packed_layers());
            else select_carry_depth<8>(packed_layers());
            int device = 0, ordinary = 0, opt_in = 0;
            CK(cudaGetDevice(&device));
            CK(cudaDeviceGetAttribute(&ordinary,cudaDevAttrMaxSharedMemoryPerBlock,device));
            CK(cudaDeviceGetAttribute(&opt_in,cudaDevAttrMaxSharedMemoryPerBlockOptin,device));
            if (row_bytes > unsigned(opt_in)) throw std::invalid_argument("row carry tile exceeds block shared memory");
            if (row_bytes > unsigned(ordinary))
                CK(cudaFuncSetAttribute(row_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,row_bytes));
            return;
        }
        const unsigned length_bits = ecm_stage1::stage1_ntt_length_log(s.length-1)+1;
        // One carried bit per digit can increase it to less than 1.5 times
        // its radix. Keep the CRT bound conservative for these wider inputs.
        shuttle = options.carry_fusion!=CarryFusion::exact &&
            2*s.bpw+3+length_bits <= (Planes==9 ? 91u : 110u);
        if (options.carry_fusion==CarryFusion::split_shuttle) return;
        int device = 0, supported = 0, sms = 0, resident = 0;
        CK(cudaGetDevice(&device));
        CK(cudaDeviceGetAttribute(&supported,cudaDevAttrCooperativeLaunch,device));
        if (!supported) throw std::invalid_argument("carry fusion requires CUDA cooperative launch support");
        CK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,carry_fused<Planes>,threads,gather_bytes));
        fused_blocks = std::min(segments,unsigned(sms*resident));
        if (!fused_blocks) throw std::invalid_argument("no resident CUDA blocks for carry fusion");

    }

    template<unsigned Columns,unsigned Layers>
    void select_carry_rows() {
        row_bytes = carry_row_scratch<Planes,Columns,Layers>();
        row_kernel = carry_spectral_rows<Planes,Columns,Layers>;
        if constexpr (Planes==9) {
            if (!options.fold_row_inverse) row_kernel = carry_spectral_rows<Planes,Columns,Layers,false>;
        }
    }

    template<unsigned Columns>
    void select_carry_depth(unsigned packed) {
        if (packed==3) select_carry_rows<Columns,3>();
        else if constexpr (Planes==1) {
            if (packed==4) select_carry_rows<Columns,4>();
            else if (packed==5) select_carry_rows<Columns,5>();
            else select_carry_rows<Columns,6>();
        } else {
            throw std::invalid_argument("PFA9 row carry requires three packing layers");
        }
    }

    unsigned carry_columns() const {
        return options.carry_columns ? options.carry_columns : (Planes==9 || packed_layers()>3 ? 8u : 16u);
    }

public:
    Lane(unsigned p,unsigned length,Options selected)
        : s{p,(p+31)/32,1,length,(p+length-1)/length,length},
          width(length/Planes),half_length(width/2),log_half(ecm_stage1::stage1_ntt_length_log(half_length)),
          segments(stage1_segment_count(s.words)),options(selected),state(s.words),digits(length),
          spans(s.words),wraps(4),headers(segments),
          m31(length,half_length,Planes==9,options.out_of_place || options.carry_fusion==CarryFusion::rows),
          second(length,half_length,Planes==9,options.out_of_place || options.carry_fusion==CarryFusion::rows),
          gold_weights(Gold ? length : 0),gold_inverse(Gold ? length : 0) {
        if (Planes!=9 && options.outer_max>outer_cooperative_layers)
            throw std::invalid_argument("outer passes of 6-9 layers require PFA9");
        if (options.split_radix9 && (Planes!=9 || !options.height))
            throw std::invalid_argument("split radix-9 requires PFA9 and fused height");
        if (Planes!=9 && !options.fold_row_inverse)
            throw std::invalid_argument("rows-direct requires PFA9");
        if ((options.height ? options.height : options.tile) > log_half-packed_layers())
            throw std::invalid_argument("local transform overlaps the packed forward layers");
        if (options.height) {
            int device = 0, ordinary = 0, opt_in = 0;
            CK(cudaGetDevice(&device));
            CK(cudaDeviceGetAttribute(&ordinary,cudaDevAttrMaxSharedMemoryPerBlock,device));
            CK(cudaDeviceGetAttribute(&opt_in,cudaDevAttrMaxSharedMemoryPerBlockOptin,device));
            prepare_height<31>(ordinary,opt_in);
            prepare_height<Gold ? 64 : 61>(ordinary,opt_in);
            if constexpr (Planes==1 && !Gold) prepare_height<19>(ordinary,opt_in);
        }
        if constexpr (Gold) {
            const U inverse = gl_pow_host((2ull << square_scale_bits)*half_length,GL_P-2);
            const auto tables = ecm_mersenne_ntt::weighted_tables(p,length,inverse);
            std::vector<U> weights;
            weights.reserve(length);
            for (const auto& d : tables.digits) weights.push_back(d.weight);
            gold_weights.upload(weights);
            gold_inverse.upload(tables.inverse);
        } else if constexpr (Planes==1) {
            m19.emplace(length,half_length,false,options.out_of_place || options.carry_fusion==CarryFusion::rows);
            const uint32_t product = F19::mul(F19::reduce(F31::mod),F19::reduce(F61::mod));
            correction_inverse = power(product,U(F19::mod)-2,uint32_t(1),F19::mul);
        }
        const auto base_shift = [&](unsigned order) {
            unsigned shift = 0;
            while ((U(length)*shift)%order != p%order) ++shift;
            return shift;
        };
        const auto shift31 = base_shift(31), shift61 = base_shift(61), shift19 = base_shift(19);
        const auto weight = [](unsigned bit,unsigned index,unsigned shift,unsigned order) {
            return uint8_t((bit%order+order-U(shift)*index%order)%order);
        };
        std::vector<Digit> table(length);
        for (unsigned j = 0; j < length; ++j) {
            const unsigned bit = unsigned((U(j)*p+length-1)/length);
            const unsigned end = unsigned((U(j+1)*p+length-1)/length);
            table[j] = {bit,uint8_t(end-bit),weight(bit,j,shift31,31),
                         weight(bit,j,shift61,61),weight(bit,j,shift19,19)};
        }
        constexpr unsigned bits = Gold ? 95 : (Planes==9 ? 92 : 111);
        const auto lower = [&](unsigned bit) { return bit ? unsigned(U(bit-1)*length/p+1) : 0; };
        const auto first = [&](unsigned bit) {
            return std::min(length,lower(bit < bits-1 ? 0 : bit-(bits-1)));
        };
        std::vector<uint2> limits(s.words);
        for (unsigned i = 0; i < s.words; ++i)
            limits[i] = make_uint2(first(i*32),std::min(length,lower((i+1)*32)));
        for (unsigned i = 0; i < s.words; i += threads) {
            const unsigned end = std::min(s.words,i+threads)-1;
            gather_bytes = std::max(gather_bytes,unsigned(sizeof(Wide))*(limits[end].y-limits[i ? i-1 : 0].x));
        }
        if constexpr (!Gold) prepare_carry_fusion();
        if (options.paired) {
            const unsigned half_segments = (segments+1)/2;
            for (unsigned group = 0; group < half_segments; ++group) {
                const auto a = segment_span(s,limits.data(),group*threads,0);
                const auto b = segment_span(s,limits.data(),(group+half_segments)*threads,int(s.length/2));
                const auto pair = pair_span(a,b);
                pair_bytes = std::max(pair_bytes,unsigned(pair.end-pair.first)*unsigned(sizeof(CoefficientPair)));
            }
            int device = 0, capacity = 0;
            CK(cudaGetDevice(&device));
            CK(cudaDeviceGetAttribute(&capacity,cudaDevAttrMaxSharedMemoryPerBlock,device));
            // Leave room for the carry scan's static arrays.
            const unsigned scratch = 2*(threads/32)*unsigned(sizeof(unsigned))*(options.wide_pair ? 2 : 1);
            if (pair_bytes + scratch > unsigned(capacity))
                throw std::invalid_argument("paired carry window exceeds block shared memory");
        }
        std::vector<unsigned> folds(4);
        for (unsigned i = 0; i < 4; ++i) folds[i] = first(p+i*32);
        digits.upload(table);
        spans.upload(limits);
        wraps.upload(folds);
        CK(cudaStreamSynchronize(nullptr));
    }

    cudaStream_t stream() const { return work.value; }
    bool fuses_carry() const { return fused_blocks!=0; }
    bool uses_carry_group() const { return fuses_carry() || row_bytes || shuttle; }
    bool defer_carry() const { return uses_carry_group() || (options.carry && segments > inline_carry_segments); }
    void upload(const std::vector<uint32_t>& residue) const {
        CK(cudaMemcpyAsync(state.data,residue.data(),size_t(s.words)*sizeof(uint32_t),
                           cudaMemcpyHostToDevice,work.value));
        CK(cudaStreamSynchronize(work.value));
    }
    std::vector<uint32_t> download() const {
        std::vector<uint32_t> residue(s.words);
        CK(cudaMemcpyAsync(residue.data(),state.data,size_t(s.words)*sizeof(uint32_t),
                           cudaMemcpyDeviceToHost,work.value));
        CK(cudaStreamSynchronize(work.value));
        return residue;
    }

    void square(unsigned scale,bool pending,bool defer) const {
        const unsigned packed = packed_layers();
        const bool rows = row_bytes && defer, fused = fuses_carry() && defer;
        const bool terminal = options.terminal || fused || (rows && options.fold_row_inverse);
        if constexpr (Gold) {
            convolution(m31,pending,packed,terminal);
            convolution(second,pending,packed,terminal);
            const auto carry = terminal ? carry3164<true> : carry3164<false>;
            carry<<<segments,threads,gather_bytes,work.value>>>(m31.inverse_data(),m31.roots.data,
                second.inverse_data(),second.roots.data,gold_inverse.data,digits.data,spans.data,wraps.data,
                s,width,log_half,state.data,headers.data,scale);
        } else {
            if (options.joint && !((fuses_carry() || row_bytes) && pending)) {
                if (pending && shuttle) joint_pack<false,true>(packed);
                else if (pending) joint_pack<true>(packed);
                else joint_pack<false>(packed);
            }
            convolution(m31,pending,packed,terminal);
            convolution(second,pending,packed,terminal);
            if constexpr (Planes==1) convolution(*m19,pending,packed,terminal);
            Spectra plan{m31.inverse_data(),m31.roots.data,second.inverse_data(),second.roots.data,
                         m19 ? m19->inverse_data() : nullptr,m19 ? m19->roots.data : nullptr,
                         m31.inverse_scale,correction_inverse,second.inverse_scale};
            if (rows) {
                const unsigned grid = (half_length >> packed)/carry_columns();
                row_kernel<<<grid,128,row_bytes,work.value>>>(plan,packing_plan(),digits.data,s,width,log_half,scale,active_halo);
                CK(cudaGetLastError());
                return;
            }
            if (fused) {
                CarryPackPlan args{plan,packing_plan(),digits.data,spans.data,wraps.data,state.data,headers.data,
                                   s,width,log_half,scale,shuttle};
                void* parameters[]{&args};
                CK(cudaLaunchCooperativeKernel(carry_fused<Planes>,fused_blocks,threads,parameters,gather_bytes,work.value));
                return;
            }
            if (options.paired) {
                auto carry = paired_carry<Planes,false>;
                if (options.wide_pair) carry = paired_carry<Planes,true>;
                if (options.sparse_pair) carry = paired_carry<Planes,false,true>;
                const unsigned grid = (segments+1)/2, block = threads*(options.wide_pair ? 2 : 1);
                carry<<<grid,block,pair_bytes,work.value>>>(
                    plan,digits.data,spans.data,wraps.data,s,width,log_half,state.data,headers.data,scale);
            } else {
                const auto carry = options.terminal ? crt_carry<Planes,true> : crt_carry<Planes,false>;
                carry<<<segments,threads,gather_bytes,work.value>>>(plan,digits.data,spans.data,wraps.data,
                                                                    s,width,log_half,state.data,headers.data,scale);
            }
        }
        if (segments > inline_carry_segments && !(defer && shuttle))
            resolve_segment_headers<false,pm1_carry_scan_passes><<<1,max_carry_scan_threads,0,work.value>>>(
                headers.data,s,{},{});
        if (!defer)
            finish_segment_carries<false><<<segments,stage1_carry_segment,0,work.value>>>(
                state.data,headers.data,s,{},{},0);
        CK(cudaGetLastError());
    }
};

template<unsigned Planes,bool Gold = false>
ecm_mersenne_ntt::Pm1CrtSquareProbe run(unsigned p,unsigned length,const std::vector<uint32_t>& initial,
                                       unsigned steps,unsigned scale,bool use_graph) {
    auto options = Options::parse();
    if constexpr (Gold) {
        if (options.pack_layers || options.paired || options.carry_fusion!=CarryFusion::separate)
            throw std::invalid_argument("type 13 supports standard carry and per-field packing");
        options.joint = false;
    }
    Lane<Planes,Gold> lane(p,length,options);
    const auto stream = lane.stream();
    const auto group = [&](unsigned width) {
        const bool deferred = lane.defer_carry();
        for (unsigned i = 0; i < width; ++i)
            lane.square(scale,deferred && i>0,deferred && i+1<width);
    };
    lane.upload(initial);
    group(4);
    lane.upload(initial);
    Graph graph;
    if (use_graph && steps >= 4) {
        CK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        group(4);
        CK(cudaStreamEndCapture(stream,&graph.graph));
        CK(cudaGraphInstantiateWithFlags(&graph.exec,graph.graph,0));
        CK(cudaGraphUpload(graph.exec,stream));
        CK(cudaStreamSynchronize(stream));
    }
    Event first,last;
    CK(cudaEventRecord(first.value,stream));
    unsigned done = 0;
    if (graph.exec)
        for (; done <= steps-4; done += 4) CK(cudaGraphLaunch(graph.exec,stream));
    else if (lane.uses_carry_group() && steps >= 4)
        for (; done <= steps-4; done += 4) group(4);
    for (; done < steps; ++done) group(1);
    CK(cudaEventRecord(last.value,stream));
    CK(cudaEventSynchronize(last.value));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms,first.value,last.value));
    return {lane.download(),ms};
}
} // namespace

// Alternative implementation of the standalone CRT probe protocol.
// This translation unit links into the experiment executable only.
namespace ecm_mersenne_ntt {
unsigned pm1_crt_length(unsigned p,const ecm_stage1::Stage1NttOptions& options) {
    const unsigned length = options.length;
    const bool gold = use_type13();
    if (length!=triple_length && length!=(gold ? gold_length : pfa9_length))
        throw std::invalid_argument("unsupported exact probe length");
    if (p < length || p > ecm_stage1::pm1_ntt_max_exponent)
        throw std::invalid_argument("unsupported exact probe exponent");
    const unsigned digit_bits = (p+length-1)/length;
    const unsigned length_bits = ecm_stage1::stage1_ntt_length_log(length-1)+1;
    // Bound the weighted coefficient by 2*length*(2^digit_bits-1)^2.
    const unsigned bound = 2*digit_bits+1+length_bits;
    if (bound > (gold ? 94 : (length==pfa9_length ? 91 : 110)))
        throw std::invalid_argument("weighted coefficient bound exceeds CRT product");
    return length;
}

Pm1CrtSquareProbe pm1_crt_square_probe(int device,unsigned p,unsigned length,
                                      const std::vector<uint32_t>& initial,
                                      unsigned steps,unsigned scale,bool graph) {
    CK(cudaSetDevice(device));
    if (use_type13()) return run<1,true>(p,length,initial,steps,scale,graph);
    if (length==pfa9_length) return run<9>(p,length,initial,steps,scale,graph);
    return run<1>(p,length,initial,steps,scale,graph);
}
} // namespace ecm_mersenne_ntt
