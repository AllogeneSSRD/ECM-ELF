#include "pm1_crt.h"
#include "m61_field.cuh"
#include "common/stage1/ntt/pm1_replay.h"
#include "ladder.h"
#include "cuda/ntt/runtime.h"
#include "cuda/ntt/device/tile_pass.cuh"
#include "../../../../kernels/cuda/stage1_ntt_segments.cuh"
#include <array>
#include <stdexcept>
#include <mutex>

namespace {
using namespace ecm_mersenne_ntt;
using namespace stage1_layout;
using U = unsigned long long;
using namespace ecm_mersenne_ntt::m61_field;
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

template<class T> struct Triple { T x,y,z; };

// The unnormalized length-three DFT uses a root in the M61 base field.
// Its linear combinations commute with pair conjugation and unpacking.
__device__ Triple<Pair> radix3_61(Triple<Pair> a,U delta) {
    const auto sum = add_pair(a.y,a.z), difference = sub_pair(a.y,a.z);
    const auto base = sub_pair(a.x,{half61(sum.x),half61(sum.y)});
    const Pair skew{mul61(difference.x,delta),mul61(difference.y,delta)};
    return {add_pair(a.x,sum),add_pair(base,skew),sub_pair(base,skew)};
}

U radix3_delta61() {
    for (U base = 2; base < 64; ++base) {
        const auto root = pow61(base,(m61-1)/3);
        if (root != 1) return half61(sub61(root,mul61(root,root)));
    }
    throw std::runtime_error("M61 radix-3 root unavailable");
}

struct Digit {
    U gold_weight;
    unsigned bit;
    uint16_t width, m61_shift;
};
static_assert(sizeof(Digit) == 16);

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
    prime[i] = {rotate61(x,a.m61_shift),rotate61(y,b.m61_shift)};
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

template<bool Cubic,bool Square>
__global__ void product61(const Pair* left,const Pair* right,Pair* output,const Pair* roots,
                          unsigned length,unsigned log_length,U radix3_delta) {
    const unsigned k = blockIdx.x*blockDim.x+threadIdx.x;
    if (k > length/2) return;
    // DIF leaves bit-reversed frequencies. One thread owns both frequencies
    // in a conjugate pair, with k=0 and k=length/2 as the fixed points.
    const unsigned at = __brev(k) >> (32-log_length);
    const unsigned mirror = __brev(-k & (length-1)) >> (32-log_length);
    const auto root = roots[k];
    if constexpr (Cubic) {
        const auto split = [&](const Pair* input,unsigned j) {
            return radix3_61({input[j],input[length+j],input[2*length+j]},radix3_delta);
        };
        const auto a = split(left,at), b = split(left,mirror);
        Triple<Pair> c{}, d{};
        if constexpr (!Square) {
            c = split(right,at);
            d = split(right,mirror);
        }
        const auto x = product_frequency61<Square>(a.x,b.x,c.x,d.x,root);
        const auto y = product_frequency61<Square>(a.y,b.y,c.y,d.y,root);
        const auto z = product_frequency61<Square>(a.z,b.z,c.z,d.z,root);
        // The inverse three-point DFT has base-field weights, so it preserves
        // the mirror relationship of the even and odd spectra independently.
        const auto even = radix3_61({x.even,y.even,z.even},m61-radix3_delta);
        const auto odd = radix3_61({x.odd,y.odd,z.odd},m61-radix3_delta);
        store_frequency61(output,at,mirror,even.x,odd.x);
        store_frequency61(output+length,at,mirror,even.y,odd.y);
        store_frequency61(output+2*length,at,mirror,even.z,odd.z);
    } else {
        const auto result = Square ? product_frequency61<true>(left[at],left[mirror],{},{},root)
                                   : product_frequency61<false>(left[at],left[mirror],right[at],right[mirror],root);
        store_frequency61(output,at,mirror,result.even,result.odd);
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

__global__ void multiply_gold_cubic(U* left,const U* right,unsigned width,unsigned shift) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= width) return;
    const auto scale = [=](U x) {
        if (shift) x = gl_add_dev(x,x);
        if (shift==2) x = gl_add_dev(x,x);
        return x;
    };
    const U a = left[i], b = left[width+i], c = left[2*width+i];
    const U x = right[i], y = right[width+i], z = right[2*width+i];
    const U ax = gl_mul(a,x), by = gl_mul(b,y), cz = gl_mul(c,z);
    const auto cross = [](U u,U v,U x,U y,U diagonal0,U diagonal1) {
        return gl_sub_dev(gl_mul(gl_add_dev(u,v),gl_add_dev(x,y)),gl_add_dev(diagonal0,diagonal1));
    };
    left[i] = gl_add_dev(ax,scale(cross(b,c,y,z,by,cz)));
    left[width+i] = gl_add_dev(cross(a,b,x,y,ax,by),scale(cz));
    left[2*width+i] = gl_add_dev(by,cross(a,c,x,z,ax,cz));
}

template<bool WarpTail>
__global__ void inverse_gold_tile(U* values,unsigned width,int tile,const U* twiddles) {
    extern __shared__ U gold_tile[];
    const unsigned tile_width = 1u << tile;
    auto* dest = values + blockIdx.y*width + blockIdx.x*tile_width;
    for (unsigned i = threadIdx.x; i < tile_width; i += blockDim.x) gold_tile[i] = dest[i];
    __syncthreads();
    ntt_tile_pass<true,WarpTail>(dest,gold_tile,tile_width,tile,twiddles);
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

static std::mutex& pm1_crt_setup_mutex() {
    static std::mutex mutex;
    return mutex;
}

class CrtLane {
    static constexpr unsigned coefficient_bits = 128;
    Shape s;
    const bool cubic;
    const unsigned planes, width, log_width, half, segments, gather_threads;
    unsigned gather_bytes = 0;
    struct GoldPlan : FuseCtx {
        ~GoldPlan() { fuse_release(*this); }
    } gold_plan{};
    Stream work;
    const U omega, omega_inverse, inverse_gold_mod61, radix3_delta;
    DeviceBuffer<uint32_t> state;
    std::unique_ptr<DeviceBuffer<uint32_t>> window_table;
    unsigned window_table_size = 0;
    DeviceBuffer<Digit> digits;
    DeviceBuffer<U> gold, gold_right, gold_inverse, prime_inverse, sums;
    DeviceBuffer<Pair> prime, prime_right, prime_product, roots;
    DeviceBuffer<uint2> spans;
    DeviceBuffer<unsigned> wraps, headers;

    static unsigned blocks(unsigned n) { return (n+threads-1)/threads; }

    template<bool Inverse>
    void transform61(Pair* data) const {
        const unsigned log_half = log_width-1;
        // At wide lengths, the smaller shared-memory tile gives the three
        // planes more blocks per SM. Keep the short-transform layout.
        const unsigned tile = log_half >= 16 ? 8u : std::min(log_half,10u);
        const unsigned tile_width = 1u << tile;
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
    CrtLane(unsigned p,unsigned length,const ecm_stage1::Stage1NttOptions& options,bool square_only = false)
        : s{p,(p+31)/32,1,length,(p+length-1)/length,length},
          cubic(ecm_stage1::stage1_ntt_radix3(length)),planes(cubic ? 3 : 1),width(length/planes),
          log_width(ecm_stage1::stage1_ntt_length_log(width)),half(width/2),
          segments(stage1_segment_count(s.words)),gather_threads(p/length >= 4 ? threads : 32),
          omega(gl_pow_host(7,(GL_P-1)/width)),
          omega_inverse(gl_pow_host(omega,GL_P-2)),inverse_gold_mod61(pow61(reduce61(GL_P),m61-2)),
          radix3_delta(cubic ? radix3_delta61() : 0),
          state(size_t(s.words)*(square_only ? 1 : pm1_detail::SlotCount)),digits(length),
          gold(length),gold_right(square_only ? 0 : length),gold_inverse(length),prime_inverse(length),
          sums(gather_threads==stage1_carry_segment ? 0 : s.words),
          prime(length/2),prime_right(square_only ? 0 : length/2),prime_product(length/2),
          roots(half),spans(s.words),wraps(4),headers(segments) {
        const FuseOverrides plan{int(std::min(log_width,options.tile ? options.tile : 12u)),
                                 int(options.outer_max ? options.outer_max : 4),
                                 options.warp_tail != 0};
        {
            fuse_init(gold_plan,width,log_width,omega,omega_inverse,true,&plan);
            ntt_fuse_cache_tables(gold_plan,omega,omega_inverse);
            CK(cudaStreamSynchronize(nullptr));
        }
        const auto tables = weighted_tables(p,length,gl_pow_host(width,GL_P-2));
        // In M61, 2 has order 61, coprime to every supported length. Unlike
        // the Goldilocks cubic weight, this weight leaves Z^3 equal to 1.
        unsigned exponent = 0;
        while ((U(length)*exponent)%61 != p%61) ++exponent;
        std::vector<Digit> packing(length);
        std::vector<U> inverse(length);
        const U scale = pow61(length/2,m61-2);
        for (unsigned j = 0; j < length; ++j) {
            const auto d = tables.digits[j];
            const unsigned weight_power = unsigned((U(exponent)*j+61-d.bit%61)%61);
            packing[j] = {d.weight,d.bit,uint16_t(d.width),uint16_t((61-weight_power)%61)};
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

    cudaStream_t stream() const { return work.value; }
    const FuseCtx& gold_layout() const { return gold_plan; }

    uint32_t* slot(unsigned index) const { return state.data + size_t(index)*s.words; }

    void upload(unsigned index,const std::vector<uint32_t>& input) const {
        CK(cudaMemcpyAsync(slot(index),input.data(),input.size()*sizeof(uint32_t),
                           cudaMemcpyHostToDevice,work.value));
        CK(cudaStreamSynchronize(work.value));
    }

    std::vector<uint32_t> download(unsigned index) const {
        std::vector<uint32_t> out(s.words);
        CK(cudaMemcpyAsync(out.data(),slot(index),out.size()*sizeof(uint32_t),
                           cudaMemcpyDeviceToHost,work.value));
        CK(cudaStreamSynchronize(work.value));
        return out;
    }

    void copy(unsigned dest,unsigned src) const {
        CK(cudaMemcpyAsync(slot(dest),slot(src),size_t(s.words)*sizeof(uint32_t),
                           cudaMemcpyDeviceToDevice,work.value));
    }

    uint32_t* window_slot(unsigned idx) const {
        return window_table->data + size_t(idx) * s.words;
    }

    unsigned prepare_window_table(unsigned requested_w) {
        if (requested_w == 1) return 1;
        unsigned w = requested_w >= 2 ? std::min(requested_w, 8u) : 6u;
        size_t free_mem = 0, total_mem = 0;
        CK(cudaMemGetInfo(&free_mem, &total_mem));
        const size_t max_bytes = std::min<size_t>(128ull * 1024 * 1024, free_mem / 4);
        const size_t slot_bytes = size_t(s.words) * sizeof(uint32_t);
        while (w > 2 && size_t(1u << (w - 1)) * slot_bytes > max_bytes) --w;
        const unsigned table_size = 1u << (w - 1);
        if (size_t(table_size) * slot_bytes > max_bytes) return 1;
        window_table = std::make_unique<DeviceBuffer<uint32_t>>(size_t(table_size) * s.words);
        window_table_size = table_size;
        CK(cudaMemcpyAsync(window_slot(0), slot(pm1_detail::PowerBase), slot_bytes,
                           cudaMemcpyDeviceToDevice, work.value));
        if (table_size > 1) {
            convolve(pm1_detail::BlockEnd, pm1_detail::PowerBase, pm1_detail::PowerBase);
            copy(pm1_detail::BlockStart, pm1_detail::PowerBase);
            for (unsigned k = 1; k < table_size; ++k) {
                convolve(pm1_detail::BlockStart, pm1_detail::BlockStart, pm1_detail::BlockEnd);
                CK(cudaMemcpyAsync(window_slot(k), slot(pm1_detail::BlockStart), slot_bytes,
                                   cudaMemcpyDeviceToDevice, work.value));
            }
        }
        return w;
    }

    void convolve_window(unsigned dest, unsigned left, unsigned table_idx) const {
        convolve(dest, left, pm1_detail::Scratch, 1, window_slot(table_idx));
    }

    void convolve(unsigned dest,unsigned left,unsigned right,unsigned scale = 1,
                  const uint32_t* right_override = nullptr) const {
        const auto q = work.value;
        const auto pack = cubic ? pack_both<true> : pack_both<false>;
        const auto pack_forward = [&](const uint32_t* input_ptr,U* g,Pair* m) {
            pack<<<dim3(blocks(half),planes),threads,0,q>>>(input_ptr,s.words,digits.data,g,m,half);
            ntt_forward_fused(g,gold_plan,omega,planes,q);
            transform61<false>(m);
        };
        const uint32_t* left_ptr = slot(left);
        const uint32_t* right_ptr = right_override ? right_override : slot(right);
        const bool square = left_ptr == right_ptr;
        pack_forward(left_ptr,gold.data,prime.data);
        if (!square) pack_forward(right_ptr,gold_right.data,prime_right.data);
        if (cubic) {
            const auto twist = ecm_stage1::stage1_ntt_cubic_twist(s.p,width);
            if (square)
                square_gold_cubic<<<blocks(width),threads,0,q>>>(gold.data,width,twist);
            else
                multiply_gold_cubic<<<blocks(width),threads,0,q>>>(gold.data,gold_right.data,width,twist);
            const unsigned tile_width = 1u << gold_plan.t;
            const auto inverse = gold_plan.warp_tail && gold_plan.t >= 5 ?
                inverse_gold_tile<true> : inverse_gold_tile<false>;
            inverse<<<dim3(width/tile_width,planes),FUSE_TILE_THREADS,tile_width*sizeof(U),q>>>(
                gold.data,width,gold_plan.t,gold_plan.tblI);
            ntt_inverse_outer_fused(gold.data,gold_plan,omega_inverse,planes,q);
        } else {
            ntt_inverse_fused(gold.data,square ? gold.data : gold_right.data,gold_plan,omega_inverse,1,1,q);
        }
        const auto product = cubic ? (square ? product61<true,true> : product61<true,false>)
                                   : (square ? product61<false,true> : product61<false,false>);
        product<<<blocks(half/2+1),threads,0,q>>>(prime.data,prime_right.data,prime_product.data,roots.data,
                                             half,log_width-1,radix3_delta);
        transform61<true>(prime_product.data);
        const bool fused_carry = gather_threads==stage1_carry_segment;
        const auto gather = cubic ? (fused_carry ? gather_crt_limbs<true,true> : gather_crt_limbs<true,false>)
                                  : (fused_carry ? gather_crt_limbs<false,true> : gather_crt_limbs<false,false>);
        gather<<<(s.words+gather_threads-1)/gather_threads,gather_threads,gather_bytes,q>>>(
            gold.data,prime_product.data,gold_inverse.data,prime_inverse.data,digits.data,spans.data,
            wraps.data,sums.data,s,width,inverse_gold_mod61,slot(dest),headers.data,scale);
        if (!fused_carry)
            segment_limb_sums<SegmentInput::ScaledLimbSums,false,false><<<segments,stage1_carry_segment,0,q>>>(
                slot(dest),sums.data,headers.data,s,{}, {},scale);
        if (segments > inline_carry_segments)
            resolve_segment_headers<false,pm1_carry_scan_passes><<<1,max_carry_scan_threads,0,q>>>(headers.data,s,{},{});
        finish_segment_carries<false><<<segments,stage1_carry_segment,0,q>>>(slot(dest),headers.data,s,{}, {},0);
        CK(cudaGetLastError());
    }
};

void capture(IterationGraph& graph,cudaStream_t stream,const std::function<void()>& body) {
    CK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    try {
        body();
    } catch (...) {
        cudaStreamEndCapture(stream,&graph.graph);
        throw;
    }
    CK(cudaStreamEndCapture(stream,&graph.graph));
    CK(cudaGraphInstantiateWithFlags(&graph.exec,graph.graph,0));
    CK(cudaGraphUpload(graph.exec,stream));
}

std::string pass_layout(const FuseCtx& ctx,bool inverse,bool cubic) {
    std::string out;
    const auto append = [&](unsigned layers) {
        if (!out.empty()) out += '+';
        out += std::to_string(layers);
    };
    if (inverse) append(ctx.t);
    for (int i = 0; i < ctx.nms; ++i) append(ctx.ms[inverse ? ctx.nms-1-i : i]);
    if (!inverse) append(ctx.t);
    return cubic ? "3x(" + out + ')' : out;
}

} // namespace

namespace ecm_mersenne_ntt {
unsigned pm1_crt_max_exp(unsigned length, unsigned bpw) {
    using namespace ecm_stage1;
    if (length < 4 || length > pm1_ntt_max_length ||
        !(stage1_ntt_power_of_two(length) || stage1_ntt_radix3(length))) return 0;
    const unsigned ceil_log_length = stage1_ntt_length_log(length - 1) + 1;
    if (ceil_log_length >= 123) return 0;
    const unsigned max_bpw = (123 - ceil_log_length) / 2;
    const unsigned effective_bpw = bpw ? std::min(bpw, max_bpw) : max_bpw;
    return std::min(pm1_ntt_max_exponent, length * effective_bpw);
}

unsigned pm1_crt_length(unsigned p,const ecm_stage1::Stage1NttOptions& options) {
    using namespace ecm_stage1;
    if (p < 128 || p > pm1_ntt_max_exponent)
        throw std::invalid_argument("P-1 NTT type 12 requires 128 to 20971520 bits");
    const auto accepts = [&](unsigned length) {
        if (length < 4 || length > p || length > pm1_ntt_max_length ||
            !(stage1_ntt_power_of_two(length) || stage1_ntt_radix3(length))) return false;
        const unsigned bpw = (p+length-1)/length;
        const unsigned ceil_log_length = stage1_ntt_length_log(length-1)+1;
        // The two digit widths can contribute a factor of 2 from alignment.
        // 2*length*max_digit^2 < 2^124 < Goldilocks*M61.
        return (!options.bpw || bpw <= options.bpw) && 2*bpw+1+ceil_log_length <= 124;
    };
    if (options.length) {
        if (accepts(options.length)) return options.length;
        throw std::invalid_argument("P-1 NTT type 12 length exceeds the coefficient bound or uses an unsupported radix");
    }
    for (unsigned power = 4; power <= pm1_ntt_max_length; power <<= 1) {
        if (accepts(power)) return power;
        if (accepts(power+power/2)) return power+power/2;
    }
    throw std::invalid_argument("no P-1 NTT type 12 length meets the packing limits");
}

static size_t pm1_crt_estimate_bytes(unsigned p, unsigned length) {
    const unsigned words = (p + 31) / 32;
    const bool cubic = ecm_stage1::stage1_ntt_radix3(length);
    const unsigned width = cubic ? length / 3 : length;
    const unsigned half = width / 2;
    const unsigned segments = stage1_segment_count(words);
    const bool fused_carry = p / length < 4;
    return size_t(words) * pm1_detail::SlotCount * sizeof(uint32_t) +
           size_t(length) * sizeof(Digit) +
           size_t(length) * 4 * sizeof(U) +
           (fused_carry ? 0 : size_t(words) * sizeof(U)) +
           (size_t(length) / 2 * 3 + size_t(half)) * sizeof(Pair) +
           size_t(words) * sizeof(uint2) +
           (4 + size_t(segments)) * sizeof(unsigned);
}

Run pm1_crt_probe(int device, unsigned p, const ecm_stage1::Stage1NttOptions& options,
                  Plan& plan, const Pm1Probe& probe, bool verify) {
    using namespace pm1_detail;
    const unsigned length = pm1_crt_length(p, options);
    if (options.tile > 12)
        throw std::invalid_argument("P-1 NTT type 12 supports Goldilocks tiles up to 12 bits");
    if (options.window > int(pm1_max_graph_bits))
        throw std::invalid_argument("P-1 NTT type 12 supports at most four graph bits");
    const unsigned graph_bits = options.window < 0 ? pm1_max_graph_bits : unsigned(options.window);
    const bool cubic = ecm_stage1::stage1_ntt_radix3(length);
    const unsigned width = cubic ? length / 3 : length;
    const unsigned log_width = ecm_stage1::stage1_ntt_length_log(width);
    plan = {};
    plan.length = plan.digits = length;
    plan.bpw = (p + length - 1) / length;
    plan.tile = std::min(log_width, options.tile ? options.tile : 12u);
    plan.outer_max = options.outer_max ? options.outer_max : 4u;
    plan.window = graph_bits;
    plan.warp_tail = options.warp_tail != 0;
    plan.weighted = true;
    plan.source = "crt";
    plan.carry_bits = 128;
    plan.pm1_type = pm1_goldilocks_m61;
    plan.max_exp = pm1_crt_max_exp(length, options.bpw);
    Run result{};
    result.length = length;
    result.digit_bits = plan.bpw;
    result.tile = plan.tile;
    result.owned_bytes = pm1_crt_estimate_bytes(p, length);
    if (!probe) return result;

    CK(cudaSetDevice(device));
    std::unique_lock<std::mutex> setup_lock(pm1_crt_setup_mutex());
    CrtLane lane(p, length, options);
    const auto& ctx = lane.gold_layout();
    plan.tile = ctx.t;
    plan.outer_max = ctx.m_max;
    plan.passes = unsigned(ctx.passes_fwd);
    plan.warp_tail = ctx.warp_tail;
    plan.forward = pass_layout(ctx, false, cubic);
    plan.inverse = pass_layout(ctx, true, cubic);

    const auto stream = lane.stream();
    const auto emit = [&](unsigned pattern, unsigned step_width) {
        unsigned scale = 1;
        for (unsigned i = 0; i < pattern; ++i) scale *= 3;
        for (unsigned i = 1; i < step_width; ++i) lane.convolve(Current, Current, Current);
        lane.convolve(Current, Current, Current, scale);
    };
    IterationGraph groups[1u << pm1_max_graph_bits];
    if (graph_bits) {
        for (unsigned pattern = 0; pattern < (1u << graph_bits); ++pattern)
            capture(groups[pattern], stream, [&] { emit(pattern, graph_bits); });
        CK(cudaStreamSynchronize(stream));
    }
    setup_lock.unlock();
    const auto advance = [&](unsigned pattern, unsigned step_width, Pm1Boundary) {
        if (graph_bits && step_width == graph_bits) CK(cudaGraphLaunch(groups[pattern].exec, stream));
        else emit(pattern, step_width);
    };

    std::vector<uint32_t> initial((p + 31) / 32);
    uint32_t word = 0x85ebca6bu;
    for (auto& limb : initial) {
        word ^= word << 13; word ^= word >> 17; word ^= word << 5;
        limb = word;
    }
    if (p % 32) initial.back() &= (1u << (p % 32)) - 1;
    initial.front() &= ~2u;

    if (verify) {
        const unsigned check_bits = std::max(1u, graph_bits);
        const unsigned power = 1u << check_bits;
        lane.upload(Current, initial);
        advance(power - 1, check_bits, {});
        const auto check = lane.download(Current);
        ecm_edwards::Integer expected, modulus, actual;
        mpz_import(expected.v, initial.size(), -1, 4, 0, 0, initial.data());
        mpz_setbit(modulus.v, p);
        mpz_sub_ui(modulus.v, modulus.v, 1);
        mpz_powm_ui(expected.v, expected.v, power, modulus.v);
        for (unsigned i = 1; i < power; ++i) mpz_mul_ui(expected.v, expected.v, 3);
        mpz_mod(expected.v, expected.v, modulus.v);
        mpz_import(actual.v, check.size(), -1, 4, 0, 0, check.data());
        if (mpz_cmp(actual.v, expected.v) != 0)
            throw std::runtime_error("P-1 type 12 tune residue mismatch");
    }

    lane.upload(Current, initial);
    probe(stream, advance);
    CK(cudaStreamSynchronize(stream));
    return result;
}

Pm1Progress pm1_crt_stage1(int device,unsigned p,const std::vector<uint32_t>& exponent,
                           Pm1Progress start,const ecm_stage1::Stage1NttOptions& options,
                           const std::function<bool(const Pm1Progress&)>& verified,
                           const std::vector<uint32_t>* extension_base,
                           const std::function<void(const Plan&)>& ready) {
    using namespace pm1_detail;
    const auto bits = exponent_bits(exponent);
    const unsigned words = (p+31)/32, length = pm1_crt_length(p,options);
    if (!start.k || start.k > bits || start.residue.size() != words ||
        (extension_base && extension_base->size() != words) ||
        std::none_of(start.residue.begin(),start.residue.end(),[](uint32_t word) { return word != 0; }))
        throw std::invalid_argument("invalid P-1 Stage1 checkpoint");
    if (options.tile > 12)
        throw std::invalid_argument("P-1 NTT type 12 supports Goldilocks tiles up to 12 bits");
    if (options.window > int(pm1_max_graph_bits))
        throw std::invalid_argument("P-1 NTT type 12 supports at most four graph bits");

    CK(cudaSetDevice(device));
    std::unique_lock<std::mutex> setup_lock(pm1_crt_setup_mutex());
    CrtLane lane(p,length,options);
    const auto stream = lane.stream();
    auto base = extension_base ? *extension_base : std::vector<uint32_t>(words);
    if (!extension_base) base.front() = 3;
    lane.upload(PowerBase,base);
    lane.upload(Current,start.residue);
    const unsigned graph_bits = options.window < 0 ? pm1_max_graph_bits : unsigned(options.window);
    const auto emit = [&](unsigned pattern,unsigned width) {
        if (extension_base) {
            while (width) {
                lane.convolve(Current,Current,Current);
                if ((pattern >> --width) & 1u) lane.convolve(Current,Current,PowerBase);
            }
        } else {
            // Square all but the last bit, then apply the folded base powers
            // in the carry pass of the last square.
            unsigned scale = 1;
            for (unsigned i = 0; i < pattern; ++i) scale *= 3;
            for (unsigned i = 1; i < width; ++i) lane.convolve(Current,Current,Current);
            lane.convolve(Current,Current,Current,scale);
        }
    };
    IterationGraph groups[1u << pm1_max_graph_bits];
    if (graph_bits) {
        for (unsigned pattern = 0; pattern < (1u << graph_bits); ++pattern)
            capture(groups[pattern],stream,[&] { emit(pattern,graph_bits); });
        CK(cudaStreamSynchronize(stream));
    }
    setup_lock.unlock();
    if (ready) {
        const auto& ctx = lane.gold_layout();
        Plan plan{};
        plan.length = plan.digits = length;
        plan.bpw = (p+length-1)/length;
        plan.tile = ctx.t;
        plan.outer_max = ctx.m_max;
        plan.window = graph_bits;
        plan.warp_tail = ctx.warp_tail;
        plan.weighted = true;
        plan.source = "crt";
        const auto cubic = ecm_stage1::stage1_ntt_radix3(length);
        plan.forward = pass_layout(ctx,false,cubic);
        plan.inverse = pass_layout(ctx,true,cubic);
        plan.carry_bits = 128;
        plan.pm1_type = pm1_goldilocks_m61;
        ready(plan);
    }
    if (extension_base) {
        const unsigned ext_w = lane.prepare_window_table(options.pm1_extension_window_bits);
        if (ext_w >= 2) {
            replay_windowed(
                exponent, start, verified, ext_w,
                [&](unsigned m) {
                    while (graph_bits && m >= graph_bits) {
                        CK(cudaGraphLaunch(groups[0].exec, stream));
                        m -= graph_bits;
                    }
                    while (m--) lane.convolve(Current, Current, Current);
                },
                [&](unsigned idx) { lane.convolve_window(Current, Current, idx); },
                [&](Slot dest, Slot src) { lane.copy(dest, src); },
                [&](Slot dest, Slot a, Slot b) { lane.convolve(dest, a, b); },
                [&](Slot src) { return lane.download(src); },
                [&](const auto& residue) { lane.upload(Current, residue); });
            return start;
        }
    }
    replay(exponent,start,verified,std::max(1u,graph_bits),
           [&](unsigned pattern,unsigned width,Pm1Boundary) {
               if (graph_bits && width == graph_bits) CK(cudaGraphLaunch(groups[pattern].exec,stream));
               else emit(pattern,width);
           },
           [&](Slot dest,Slot src) { lane.copy(dest,src); },
           [&](Slot dest,Slot a,Slot b) { lane.convolve(dest,a,b); },
           [&](Slot src) { return lane.download(src); },
           [&](const auto& residue) { lane.upload(Current,residue); });
    return start;
}

Pm1CrtSquareProbe pm1_crt_square_probe(int device,unsigned p,unsigned length,
                                      const std::vector<uint32_t>& initial,
                                      unsigned steps,unsigned scale,bool graph4) {
    CK(cudaSetDevice(device));
    CrtLane lane(p,length,{},true);
    const auto square = [&] { lane.convolve(0,0,0,scale); };
    lane.upload(0,initial);
    for (unsigned i = 0; i < 4; ++i) square();
    lane.upload(0,initial);
    const auto stream = lane.stream();
    IterationGraph graph;
    constexpr unsigned group = 4;
    if (graph4 && steps >= group) capture(graph,stream,[&] {
        for (unsigned i = 0; i < group; ++i) square();
    });
    CK(cudaStreamSynchronize(stream));
    Events timer;
    CK(cudaEventRecord(timer.first,stream));
    unsigned done = 0;
    if (graph.exec)
        for (; done <= steps-group; done += group) CK(cudaGraphLaunch(graph.exec,stream));
    for (; done < steps; ++done) square();
    CK(cudaEventRecord(timer.last,stream));
    CK(cudaEventSynchronize(timer.last));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms,timer.first,timer.last));
    return {lane.download(0),ms};
}

} // namespace ecm_mersenne_ntt
