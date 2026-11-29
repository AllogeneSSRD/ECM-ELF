// Isolated P-1 square probe. The two fields share only canonical digits and CRT output.
#include "ecm/cuda/ntt/runtime.h"
#include "ecm/cuda/ntt/device/tile_pass.cuh"
#include "ecm/integer.h"
#include "../../kernels/cuda/stage1_ntt_segments.cuh"
#include <array>
#include <charconv>
#include <climits>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace ecm_mersenne_ntt;
using namespace stage1_layout;
using U = unsigned long long;
constexpr U m61 = (1ull << 61) - 1;
constexpr unsigned threads = 256;

template<class T> struct DeviceBuffer {
    explicit DeviceBuffer(size_t count) { if (count) CK(cudaMalloc(&data,count*sizeof(T))); }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    void upload(const std::vector<T>& v) const {
        CK(cudaMemcpy(data,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    T* data = nullptr;
};

struct Events {
    cudaEvent_t first{}, last{};
    Events() { CK(cudaEventCreate(&first)); CK(cudaEventCreate(&last)); }
    ~Events() { cudaEventDestroy(first); cudaEventDestroy(last); }
};

struct Stream {
    cudaStream_t value{};
    Stream() { CK(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
};

struct IterationGraph {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    ~IterationGraph() { if (exec) cudaGraphExecDestroy(exec); if (graph) cudaGraphDestroy(graph); }
};

__host__ __device__ U reduce61(U x) {
    const U y = (x & m61) + (x >> 61);
    return y >= m61 ? y - m61 : y;
}

__host__ __device__ U mul61(U a,U b) {
#ifdef __CUDA_ARCH__
    const U lo = a*b, hi = __umul64hi(a,b);
#else
    U lo,hi;
    mul_64x64_hi_lo(a,b,lo,hi);
#endif
    return reduce61((lo & m61) + (lo >> 61) + (hi << 3));
}

__host__ __device__ U add61(U a,U b) { return reduce61(a+b); }
__host__ __device__ U sub61(U a,U b) { return a >= b ? a-b : a+m61-b; }
__host__ __device__ U half61(U a) { return (a + ((a & 1) ? m61 : 0)) >> 1; }

struct Pair { U x,y; };
__host__ __device__ Pair mul_pair(Pair a,Pair b) {
    const U ac = mul61(a.x,b.x), bd = mul61(a.y,b.y);
    const U cross = mul61(add61(a.x,a.y),add61(b.x,b.y));
    return {sub61(ac,bd),sub61(sub61(cross,ac),bd)};
}
__device__ Pair square_pair(Pair a) {
    return {mul61(add61(a.x,a.y),sub61(a.x,a.y)),mul61(add61(a.x,a.x),a.y)};
}
__device__ Pair add_pair(Pair a,Pair b) { return {add61(a.x,b.x),add61(a.y,b.y)}; }
__device__ Pair sub_pair(Pair a,Pair b) { return {sub61(a.x,b.x),sub61(a.y,b.y)}; }

template<class T> struct Triple { T x,y,z; };

// The unnormalized length-three DFT uses a root in the M61 base field.
// Its linear combinations commute with pair conjugation and unpacking.
__device__ Triple<Pair> radix3_61(Triple<Pair> a,U delta) {
    const auto sum = add_pair(a.y,a.z), difference = sub_pair(a.y,a.z);
    const auto base = sub_pair(a.x,{half61(sum.x),half61(sum.y)});
    const Pair skew{mul61(difference.x,delta),mul61(difference.y,delta)};
    return {add_pair(a.x,sum),add_pair(base,skew),sub_pair(base,skew)};
}

template<class T, class Mul> T power(T base,U exponent,T one,Mul multiply) {
    for (; exponent; exponent >>= 1) {
        if (exponent & 1) one = multiply(one,base);
        base = multiply(base,base);
    }
    return one;
}
U pow61(U base,U exponent) { return power(base,exponent,1ull,mul61); }

U radix3_delta61() {
    for (U base = 2; base < 64; ++base) {
        const auto root = pow61(base,(m61-1)/3);
        if (root != 1) return half61(sub61(root,mul61(root,root)));
    }
    throw std::runtime_error("M61 radix-3 root unavailable");
}

std::vector<Pair> roots61(unsigned length) {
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

struct Digit {
    U gold_weight, m61_weight;
    unsigned bit, width;
};

__device__ U extract(const uint32_t* state,unsigned words,Digit d) {
    const unsigned word = d.bit >> 5, shift = d.bit & 31;
    U value = state[word];
    if (word+1 < words) value |= U(state[word+1]) << 32;
    value >>= shift;
    if (shift && word+2 < words) value |= U(state[word+2]) << (64-shift);
    return value & ((1ull << d.width)-1);
}

__device__ unsigned cubic_digit(unsigned plane,unsigned column,unsigned width) {
    // CRT order is (digit % 3, digit % width), as in Stage1's radix-3 pack.
    return column+width*((plane+3-column%3)*(width%3)%3);
}

template<bool Cubic>
__global__ void pack_both(const uint32_t* state,unsigned words,const Digit* digits,
                          U* gold,Pair* prime,unsigned half) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= half) return;
    const unsigned plane = blockIdx.y, width = 2*half;
    const auto a = digits[Cubic ? cubic_digit(plane,2*i,width) : 2*i];
    const auto b = digits[Cubic ? cubic_digit(plane,2*i+1,width) : 2*i+1];
    const U x = extract(state,words,a), y = extract(state,words,b);
    gold += plane*width;
    prime += plane*half;
    gold[2*i] = gl_mul(x,a.gold_weight);
    gold[2*i+1] = gl_mul(y,b.gold_weight);
    prime[i] = {mul61(x,a.m61_weight),mul61(y,b.m61_weight)};
}

template<bool Inverse>
__device__ void butterfly61(Pair& left,Pair& right,Pair root) {
    const Pair a = left, b = Inverse ? mul_pair(right,root) : right;
    left = {add61(a.x,b.x),add61(a.y,b.y)};
    const Pair sub{sub61(a.x,b.x),sub61(a.y,b.y)};
    right = Inverse ? sub : mul_pair(sub,root);
}

template<bool Inverse,unsigned Layers>
__global__ void outer61(Pair* values,const Pair* roots,unsigned log_length,unsigned low) {
    constexpr unsigned arms = 1u << Layers;
    const unsigned length = 1u << log_length, stride = 1u << low;
    const unsigned group = blockIdx.x*blockDim.x+threadIdx.x;
    if (group >= length/arms) return;
    const unsigned column = group & (stride-1);
    auto* row = values+blockIdx.y*length+(group-column)*arms+column;
    Pair x[arms];
#pragma unroll
    for (unsigned i = 0; i < arms; ++i) x[i] = row[i*stride];
#pragma unroll
    for (unsigned step = 0; step < Layers; ++step) {
        const unsigned level = Inverse ? step : Layers-1-step;
        const unsigned span = 1u << level;
#pragma unroll
        for (unsigned j = 0; j < span; ++j) {
            const unsigned exponent = (j*stride+column) << (log_length-low-level-1);
            const auto root = roots[Inverse ? (-exponent & (length-1)) : exponent];
#pragma unroll
            for (unsigned a = j; a < arms; a += 2*span) butterfly61<Inverse>(x[a],x[a+span],root);
        }
    }
#pragma unroll
    for (unsigned i = 0; i < arms; ++i) row[i*stride] = x[i];
}

template<bool Inverse>
__global__ void tile61(Pair* values,const Pair* roots,unsigned log_length,unsigned layers) {
    extern __shared__ Pair local[];
    const unsigned width = 1u << layers, length = 1u << log_length;
    auto* source = values+blockIdx.y*length+blockIdx.x*width;
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) local[i] = source[i];
    __syncthreads();
    for (unsigned step = 0; step < layers; ++step) {
        const unsigned level = Inverse ? step : layers-1-step;
        const unsigned span = 1u << level;
        for (unsigned i = threadIdx.x; i < width/2; i += blockDim.x) {
            const unsigned j = i & (span-1), a = 2*(i-j)+j;
            const unsigned exponent = j << (log_length-level-1);
            butterfly61<Inverse>(local[a],local[a+span],roots[Inverse ? (-exponent & (length-1)) : exponent]);
        }
        __syncthreads();
    }
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) source[i] = local[i];
}

struct EvenOdd { Pair even,odd; };

__device__ EvenOdd unpack61(Pair a,Pair b) {
    return {{half61(add61(a.x,b.x)),half61(sub61(a.y,b.y))},
            {half61(add61(a.y,b.y)),half61(sub61(b.x,a.x))}};
}

__device__ Pair square_result61(Pair even_square,Pair odd_square,Pair cross,Pair root) {
    const auto combined = add_pair(even_square,mul_pair(odd_square,root));
    const auto twice_cross = add_pair(cross,cross);
    return {sub61(combined.x,twice_cross.y),add61(combined.y,twice_cross.x)};
}

__device__ Pair square_frequency61(Pair here,Pair opposite,Pair root) {
    const auto a = unpack61(here,opposite);
    return square_result61(square_pair(a.even),square_pair(a.odd),mul_pair(a.even,a.odd),root);
}

template<bool Cubic>
__global__ void square61(const Pair* input,Pair* output,const Pair* roots,unsigned length,
                         unsigned log_length,U radix3_delta) {
    const unsigned k = blockIdx.x*blockDim.x+threadIdx.x;
    if (k >= length) return;
    // The DIF passes leave frequencies bit-reversed. Separate the even and
    // odd real transforms with conjugation at the opposite frequency.
    const unsigned at = __brev(k) >> (32-log_length);
    const unsigned mirror = __brev(-k & (length-1)) >> (32-log_length);
    const auto root = roots[k];
    if constexpr (Cubic) {
        const auto a = radix3_61({input[at],input[length+at],input[2*length+at]},radix3_delta);
        const auto b = radix3_61({input[mirror],input[length+mirror],input[2*length+mirror]},radix3_delta);
        const auto squared = radix3_61({square_frequency61(a.x,b.x,root),square_frequency61(a.y,b.y,root),
                                       square_frequency61(a.z,b.z,root)},m61-radix3_delta);
        output[at] = squared.x;
        output[length+at] = squared.y;
        output[2*length+at] = squared.z;
    } else {
        output[at] = square_frequency61(input[at],input[mirror],root);
    }
}

__global__ void square_gold_cubic(U* values,unsigned width,unsigned shift) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= width) return;
    const auto scale = [=](U x) {
        if (shift) x = gl_add_dev(x,x);
        if (shift==2) x = gl_add_dev(x,x);
        return x;
    };
    const U x = values[i], y = values[width+i], z = values[2*width+i];
    const U xx = gl_mul(x,x), zz = gl_mul(z,z);
    const U xy = gl_mul(x,gl_add_dev(y,y)), yz = gl_mul(z,gl_add_dev(y,y));
    const U d = gl_add_dev(gl_sub_dev(x,y),z);
    values[i] = gl_add_dev(xx,scale(yz));
    values[width+i] = gl_add_dev(xy,scale(zz));
    values[2*width+i] = gl_sub_dev(gl_add_dev(gl_add_dev(xy,yz),gl_mul(d,d)),gl_add_dev(xx,zz));
}

__global__ void inverse_gold_tile(U* values,unsigned width,int tile,const U* twiddles) {
    extern __shared__ U gold_tile[];
    const unsigned tile_width = 1u << tile;
    auto* dest = values + blockIdx.y*width + blockIdx.x*tile_width;
    for (unsigned i = threadIdx.x; i < tile_width; i += blockDim.x) gold_tile[i] = dest[i];
    __syncthreads();
    ntt_tile_pass<true,true>(dest,gold_tile,tile_width,tile,twiddles);
}

struct Wide { U low,high; };
template<bool Cubic>
__device__ Wide reconstruct(const U* gold,const Pair* prime,const U* gold_inverse,
                            const U* prime_inverse,unsigned digit,unsigned width,U inverse_gold_mod61) {
    const unsigned plane = Cubic ? digit%3 : 0;
    const unsigned j = digit & (width-1);
    const U g = gl_mul(gold[plane*width+j],gold_inverse[digit]);
    const auto pair = prime[plane*(width/2)+j/2];
    const U m = mul61(j & 1 ? pair.y : pair.x,prime_inverse[digit]);
    const U t = mul61(sub61(m,reduce61(g)),inverse_gold_mod61);
    const U lo = GL_P*t+g;
    return {lo,__umul64hi(GL_P,t)+(lo<g)};
}

__device__ U fragment(Wide value,int shift) {
    if (shift >= 0) return value.low << shift;
    const unsigned offset = unsigned(-shift);
    if (offset >= 64) return value.high >> (offset-64);
    return (value.low >> offset) | (value.high << (64-offset));
}

template<bool Cubic,bool Carry>
__global__ void gather_crt_limbs(const U* gold,const Pair* prime,const U* gold_inverse,
                                  const U* prime_inverse,const Digit* digits,const uint2* spans,
                                  const unsigned* wraps,U* sums,Shape s,unsigned width,U inverse_gold_mod61,
                                  uint32_t* state,unsigned* headers,unsigned scale) {
    extern __shared__ Wide coefficients[];
    const unsigned start_word = blockIdx.x*blockDim.x;
    const unsigned first_word = Carry && start_word ? start_word-1 : start_word;
    const unsigned first = spans[first_word].x, end = spans[min(s.words,start_word+blockDim.x)-1].y;
    const auto load = [&](unsigned digit) {
        return reconstruct<Cubic>(gold,prime,gold_inverse,prime_inverse,digit,width,inverse_gold_mod61);
    };
    for (unsigned j = first+threadIdx.x; j < end; j += blockDim.x) coefficients[j-first] = load(j);
    __syncthreads();
    const auto gather = [&](unsigned word,bool cached) {
        const uint32_t mask = limb_mask(s,word);
        const int start = 32*word;
        const auto span = spans[word];
        U sum = 0;
        for (unsigned j = span.x; j < span.y; ++j) {
            const auto coeff = cached ? coefficients[j-first] : load(j);
            sum += fragment(coeff,int(digits[j].bit)-start) & mask;
        }
        if (word < 4)
            for (unsigned j = wraps[word]; j < s.length; ++j)
                sum += fragment(load(j),int(digits[j].bit)-start-int(s.p)) & mask;
        return sum;
    };
    const unsigned i = start_word+threadIdx.x;
    if constexpr (Carry) {
        const bool active = i < s.words;
        const uint32_t mask = active ? limb_mask(s,i) : 0;
        const U sum = active ? gather(i,true)*scale : 0;
        U previous = __shfl_up_sync(0xffffffffu,uint32_t(sum >> 32),1);
        U value = 0;
        if (active && i) {
            if (threadIdx.x%32 == 0) previous = (gather(i-1,true)*scale) >> 32;
            value = (sum & mask) + previous;
            if (i+1 == s.words) value &= mask;
        } else if (active) {
            const unsigned last = s.words-1, tail_bits = s.p-32*last;
            const U last_sum = gather(last,false)*scale;
            const U tail = (last_sum & limb_mask(s,last)) + ((gather(last-1,false)*scale) >> 32);
            value = (sum & mask) + (last_sum >> tail_bits) + (tail >> tail_bits);
        }
        const auto word = stage1_summarize_segment(value,mask,headers);
        if (active) state[i] = word;
    } else if (i < s.words) {
        sums[i] = gather(i,true);
    }
}

class SquareProbe {
    static constexpr unsigned coefficient_bits = 128;
    Shape s;
    const bool cubic;
    const unsigned planes, width, log_width, half, segments, gather_threads;
    unsigned gather_bytes = 0;
    FuseCtx gold_plan{};
    Stream work;
    const U omega, omega_inverse, inverse_gold_mod61, radix3_delta;
    DeviceBuffer<uint32_t> state;
    DeviceBuffer<Digit> digits;
    DeviceBuffer<U> gold, gold_inverse, prime_inverse, sums;
    DeviceBuffer<Pair> prime, prime_after_square, roots;
    DeviceBuffer<uint2> spans;
    DeviceBuffer<unsigned> wraps, headers;

    static unsigned blocks(unsigned n) { return (n+threads-1)/threads; }

    template<bool Inverse>
    void transform61(Pair* data) const {
        const unsigned log_half = log_width-1;
        const unsigned tile = std::min(log_half,10u), tile_width = 1u << tile;
        const auto launch_tile = [&] {
            tile61<Inverse><<<dim3(half/tile_width,planes),std::min(threads,tile_width/2),tile_width*sizeof(Pair),work.value>>>(
                data,roots.data,log_half,tile);
        };
        const auto launch_outer = [&](unsigned low,unsigned layers) {
            const std::array kernels{outer61<Inverse,1>,outer61<Inverse,2>,outer61<Inverse,3>,outer61<Inverse,4>};
            kernels[layers-1]<<<dim3(blocks(half >> layers),planes),threads,0,work.value>>>(data,roots.data,log_half,low);
        };
        if constexpr (Inverse) {
            launch_tile();
            for (unsigned low = tile; low < log_half;) {
                const auto layers = std::min(log_half-low,4u);
                launch_outer(low,layers);
                low += layers;
            }
        } else {
            for (unsigned high = log_half; high > tile;) {
                const auto layers = std::min(high-tile,4u);
                high -= layers;
                launch_outer(high,layers);
            }
            launch_tile();
        }
    }

public:
    SquareProbe(unsigned p,unsigned length)
        : s{p,(p+31)/32,1,length,(p+length-1)/length,length},
          cubic(ecm_stage1::stage1_ntt_radix3(length)),planes(cubic ? 3 : 1),width(length/planes),
          log_width(ecm_stage1::stage1_ntt_length_log(width)),half(width/2),
          segments(stage1_segment_count(s.words)),gather_threads(p/length >= 4 ? threads : 32),
          omega(gl_pow_host(7,(GL_P-1)/width)),
          omega_inverse(gl_pow_host(omega,GL_P-2)),inverse_gold_mod61(pow61(reduce61(GL_P),m61-2)),
          radix3_delta(cubic ? radix3_delta61() : 0),
          state(s.words),digits(length),gold(length),gold_inverse(length),prime_inverse(length),
          sums(gather_threads==stage1_carry_segment ? 0 : s.words),
          prime(length/2),prime_after_square(length/2),roots(half),spans(s.words),wraps(4),headers(segments) {
        const FuseOverrides plan{int(std::min(log_width,12u)),4,true};
        fuse_init(gold_plan,width,log_width,omega,omega_inverse,true,&plan);
        ntt_fuse_cache_tables(gold_plan,omega,omega_inverse);
        const auto tables = weighted_tables(p,length,gl_pow_host(width,GL_P-2));
        // In M61, 2 has order 61, coprime to every probe length. Unlike
        // the Goldilocks cubic weight, this weight leaves Z^3 equal to 1.
        unsigned exponent = 0;
        while ((U(length)*exponent)%61 != p%61) ++exponent;
        std::vector<Digit> packing(length);
        std::vector<U> inverse(length);
        const U scale = pow61(length/2,m61-2);
        for (unsigned j = 0; j < length; ++j) {
            const auto d = tables.digits[j];
            const unsigned weight_power = unsigned((U(exponent)*j+61-d.bit%61)%61);
            packing[j] = {d.weight,1ull << ((61-weight_power)%61),d.bit,d.width};
            inverse[j] = mul61(scale,1ull << weight_power);
        }
        const auto lower = [&](unsigned bit) {
            return bit ? unsigned((U(bit-1)*length)/p+1) : 0;
        };
        const auto lower_for_fragment = [&](unsigned bit) {
            return std::min(length,lower(bit < coefficient_bits-1 ? 0 : bit-(coefficient_bits-1)));
        };
        std::vector<uint2> host_spans(s.words);
        for (unsigned i = 0; i < s.words; ++i)
            host_spans[i] = make_uint2(lower_for_fragment(i*32),std::min(length,lower((i+1)*32)));
        for (unsigned i = 0; i < s.words; i += gather_threads) {
            const unsigned end = std::min(s.words,i+gather_threads)-1;
            const unsigned first = gather_threads==stage1_carry_segment && i ? i-1 : i;
            gather_bytes = std::max(gather_bytes,unsigned(sizeof(Wide))*(host_spans[end].y-host_spans[first].x));
        }
        std::vector<unsigned> host_wraps(4);
        for (unsigned i = 0; i < 4; ++i) host_wraps[i] = lower_for_fragment(p+i*32);
        digits.upload(packing);
        roots.upload(roots61(half));
        spans.upload(host_spans);
        wraps.upload(host_wraps);
        gold_inverse.upload(tables.inverse);
        prime_inverse.upload(inverse);
        // Construction uploads use the legacy stream. The nonblocking
        // compute stream has no ordering relationship with those copies.
        CK(cudaStreamSynchronize(nullptr));
    }

    ~SquareProbe() { fuse_release(gold_plan); }

    cudaStream_t stream() const { return work.value; }

    void upload(const std::vector<uint32_t>& input) const {
        CK(cudaMemcpyAsync(state.data,input.data(),input.size()*sizeof(uint32_t),
                           cudaMemcpyHostToDevice,work.value));
        // Also keep the input buffer alive through staging, and leave the
        // stream idle before optional graph capture or event timing.
        CK(cudaStreamSynchronize(work.value));
    }
    std::vector<uint32_t> download() const {
        std::vector<uint32_t> out(s.words);
        CK(cudaMemcpy(out.data(),state.data,out.size()*sizeof(uint32_t),cudaMemcpyDeviceToHost));
        return out;
    }

    void square(unsigned scale) const {
        const auto q = work.value;
        const auto pack = cubic ? pack_both<true> : pack_both<false>;
        pack<<<dim3(blocks(half),planes),threads,0,q>>>(state.data,s.words,digits.data,gold.data,prime.data,half);
        ntt_forward_fused(gold.data,gold_plan,omega,planes,q);
        if (cubic) {
            square_gold_cubic<<<blocks(width),threads,0,q>>>(gold.data,width,ecm_stage1::stage1_ntt_cubic_twist(s.p,width));
            const unsigned tile_width = 1u << gold_plan.t;
            inverse_gold_tile<<<dim3(width/tile_width,planes),FUSE_TILE_THREADS,tile_width*sizeof(U),q>>>(
                gold.data,width,gold_plan.t,gold_plan.tblI);
            ntt_inverse_outer_fused(gold.data,gold_plan,omega_inverse,planes,q);
        } else {
            ntt_inverse_fused(gold.data,gold.data,gold_plan,omega_inverse,1,1,q);
        }
        transform61<false>(prime.data);
        const auto square_m61 = cubic ? square61<true> : square61<false>;
        square_m61<<<blocks(half),threads,0,q>>>(prime.data,prime_after_square.data,roots.data,half,log_width-1,radix3_delta);
        transform61<true>(prime_after_square.data);
        const bool fused_carry = gather_threads==stage1_carry_segment;
        const auto gather = cubic ? (fused_carry ? gather_crt_limbs<true,true> : gather_crt_limbs<true,false>)
                                  : (fused_carry ? gather_crt_limbs<false,true> : gather_crt_limbs<false,false>);
        gather<<<(s.words+gather_threads-1)/gather_threads,gather_threads,gather_bytes,q>>>(
            gold.data,prime_after_square.data,gold_inverse.data,prime_inverse.data,digits.data,spans.data,
            wraps.data,sums.data,s,width,inverse_gold_mod61,state.data,headers.data,scale);
        if (!fused_carry)
            segment_limb_sums<SegmentInput::ScaledLimbSums,false,false><<<segments,stage1_carry_segment,0,q>>>(
                state.data,sums.data,headers.data,s,{}, {},scale);
        if (segments > inline_carry_segments)
            resolve_segment_headers<false,pm1_carry_scan_passes><<<1,max_carry_scan_threads,0,q>>>(headers.data,s,{},{});
        finish_segment_carries<false><<<segments,stage1_carry_segment,0,q>>>(state.data,headers.data,s,{}, {},0);
        CK(cudaGetLastError());
    }
};

unsigned decimal(std::string_view text) {
    unsigned value = 0;
    const auto last = text.data()+text.size();
    const auto result = std::from_chars(text.data(),last,value);
    if (result.ec != std::errc{} || result.ptr != last) throw std::invalid_argument("expected an unsigned integer");
    return value;
}

void verify_residue(const std::vector<uint32_t>& input,const std::vector<uint32_t>& output,
                    unsigned p,unsigned steps,unsigned scale) {
    ecm_edwards::Integer expected,actual,modulus;
    mpz_import(expected.v,input.size(),-1,sizeof(uint32_t),0,0,input.data());
    mpz_import(actual.v,output.size(),-1,sizeof(uint32_t),0,0,output.data());
    mpz_setbit(modulus.v,p);
    mpz_sub_ui(modulus.v,modulus.v,1);
    for (unsigned i = 0; i < steps; ++i) {
        mpz_mul(expected.v,expected.v,expected.v);
        mpz_mul_ui(expected.v,expected.v,scale);
        mpz_mod(expected.v,expected.v,modulus.v);
    }
    if (mpz_cmp(expected.v,actual.v)) throw std::runtime_error("CRT residue differs from GMP");
}
}

int main(int argc,char** argv) try {
    const bool graph4 = argc > 7 && std::string_view(argv[argc-1])=="--graph4";
    if (graph4) --argc;
    if (argc < 7 || argc > 8)
        throw std::invalid_argument("usage: probe DEVICE P LENGTH STEPS SCALE RESIDUE_FILE [INPUT_FILE|--verify|--verify-near] [--graph4]");
    const unsigned p = decimal(argv[2]), length = decimal(argv[3]);
    const unsigned steps = decimal(argv[4]), scale = decimal(argv[5]);
    const unsigned max_p = ecm_stage1::pm1_ntt_max_exponent;
    if (p < 128 || p > max_p || length < 4 || length > p ||
        !(ecm_stage1::stage1_ntt_power_of_two(length) || ecm_stage1::stage1_ntt_radix3(length)) ||
        !steps || (scale != 1 && scale != 3))
        throw std::invalid_argument("unsupported probe geometry or iteration parameters");
    // 2*length*max_digit^2 < 2^124 < Goldilocks*M61 for each accepted plan.
    const unsigned bpw = (p+length-1)/length;
    const auto ceil_log_length = ecm_stage1::stage1_ntt_length_log(length-1)+1;
    if (2*bpw+1+ceil_log_length > 124)
        throw std::invalid_argument("weighted coefficient bound exceeds CRT product");
    const auto device = decimal(argv[1]);
    if (device > INT_MAX) throw std::invalid_argument("invalid CUDA device");
    CK(cudaSetDevice(int(device)));
    SquareProbe probe(p,length);
    std::vector<uint32_t> initial((p+31)/32);
    initial[0] = 3;
    const unsigned bytes = (p+7)/8;
    const uint32_t tail_mask = UINT32_MAX >> ((32-p%32)%32);
    const std::string_view input = argc==8 ? argv[7] : "";
    const bool verify = input=="--verify" || input=="--verify-near";
    if (input=="--verify") {
        uint32_t rng = 0x8ec8c5b3;
        for (auto& word : initial) {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            word = rng;
        }
        initial.back() &= tail_mask;
    } else if (input=="--verify-near") {
        std::fill(initial.begin(),initial.end(),UINT32_MAX);
        initial.back() &= tail_mask;
        initial.front() -= 2;
    } else if (!input.empty()) {
        std::ifstream file(argv[7],std::ios::binary);
        file.read(reinterpret_cast<char*>(initial.data()),bytes);
        if (!file || file.peek()!=EOF || initial.back()>tail_mask ||
            (initial.back()==tail_mask && std::all_of(initial.begin(),initial.end()-1,
                [](uint32_t word){ return word==UINT32_MAX; })))
            throw std::invalid_argument("input must be a canonical little-endian residue");
    }
    probe.upload(initial);
    for (unsigned i = 0; i < 4; ++i) probe.square(scale);
    probe.upload(initial);
    const auto stream = probe.stream();
    IterationGraph graph;
    constexpr unsigned group = 4;
    if (graph4 && steps >= group) {
        CK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        for (unsigned i = 0; i < group; ++i) probe.square(scale);
        CK(cudaStreamEndCapture(stream,&graph.graph));
        CK(cudaGraphInstantiateWithFlags(&graph.exec,graph.graph,0));
        CK(cudaGraphUpload(graph.exec,stream));
        CK(cudaStreamSynchronize(stream));
    }
    Events timer;
    CK(cudaEventRecord(timer.first,stream));
    unsigned done = 0;
    if (graph.exec)
        for (; done <= steps-group; done += group) CK(cudaGraphLaunch(graph.exec,stream));
    for (; done < steps; ++done) probe.square(scale);
    CK(cudaEventRecord(timer.last,stream));
    CK(cudaEventSynchronize(timer.last));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms,timer.first,timer.last));
    const auto residue = probe.download();
    if (verify) verify_residue(initial,residue,p,steps,scale);
    std::ofstream output(argv[6],std::ios::binary);
    output.write(reinterpret_cast<const char*>(residue.data()),bytes);
    if (!output) throw std::runtime_error("could not write probe residue");
    std::printf("p=%u length=%u steps=%u scale=%u graph=%u total_ms=%.6f us_per_step=%.6f verified=%s\n",
                p,length,steps,scale,graph.exec ? group : 0,ms,1000.*ms/steps,verify ? "GMP" : "no");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr,"%s\n",error.what());
    return 1;
}
