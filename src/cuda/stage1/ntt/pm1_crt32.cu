#include "pm1_crt32.h"
#include "crt32.cuh"
#include "common/stage1/ntt/pm1_replay.h"
#include "ecm/integer.h"
#include "ecm/stage1/edwards_crt_sizes.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tuple>

namespace ecm_mersenne_ntt {
namespace {

namespace kernels = crt32;
namespace layout = stage1_layout;
using kernels::U;

constexpr unsigned block_threads = kernels::threads;
constexpr unsigned default_fused_window = 32;
constexpr unsigned max_chunk_bits = pm1_detail::kMaxChunkBits;
constexpr unsigned max_batch_lanes = 512;
constexpr unsigned ring_slots = 3;
constexpr unsigned aux_ring_slots = 4;

unsigned select_chunk_bits(unsigned length) {
    if (const char* env = std::getenv("ECM_PM1_CHUNK_BITS"); env && *env) {
        const unsigned v = unsigned(std::strtoul(env, nullptr, 10));
        if (v >= 64u && v <= max_chunk_bits)
            return v;
    }
    if (length <= 2048u)
        return 1024u;
    if (length <= 4096u)
        return 512u;
    return 256u;
}

void check(cudaError_t err) {
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}

size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

int device_max_optin_smem(int device) {
    static std::mutex mutex;
    static std::map<int, int> cache;
    std::lock_guard<std::mutex> lock(mutex);
    if (const auto it = cache.find(device); it != cache.end())
        return it->second;
    int optin = 0, base = 0;
    check(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    check(cudaDeviceGetAttribute(&base, cudaDevAttrMaxSharedMemoryPerBlock, device));
    const int limit = std::max(optin, base);
    cache.emplace(device, limit);
    return limit;
}

int device_sm_count(int device) {
    static std::mutex mutex;
    static std::map<int, int> cache;
    std::lock_guard<std::mutex> lock(mutex);
    if (const auto it = cache.find(device); it != cache.end())
        return it->second;
    int sms = 0;
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    sms = std::max(sms, 1);
    cache.emplace(device, sms);
    return sms;
}

int device_smem_per_sm(int device) {
    static std::mutex mutex;
    static std::map<int, int> cache;
    std::lock_guard<std::mutex> lock(mutex);
    if (const auto it = cache.find(device); it != cache.end())
        return it->second;
    int smem = 0;
    check(cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device));
    if (smem <= 0)
        smem = device_max_optin_smem(device);
    cache.emplace(device, smem);
    return smem;
}

size_t required_smem_bytes(unsigned p, unsigned length) {
    const unsigned words = (p + 31) / 32;
    return size_t(length) * sizeof(uint2) + size_t(words) * sizeof(U);
}

unsigned continuous_exp_uncapped(unsigned type, unsigned length) {
    const auto modulus = ecm_stage1::edwards_crt_modulus(type);
    if (!modulus)
        return 0;
    const auto limit = modulus - 1;
    unsigned bits = 31;
    for (; bits; --bits) {
        const auto digit = (1ull << bits) - 1;
        if (digit * digit <= limit / (2ull * length))
            break;
    }
    const unsigned upper = 31 * length;
    unsigned p = std::min(bits * length, upper);
    while (p < upper && ecm_stage1::weighted_coefficient_bound(p + 1, length, limit + 1))
        ++p;
    return p;
}

template <unsigned Type> const auto& pm1_crt32_max_table() {
    static const auto table = [] {
        std::array<unsigned, std::size(pm1_crt32_lengths)> out{};
        for (size_t i = 0; i < out.size(); ++i)
            out[i] = continuous_exp_uncapped(Type, pm1_crt32_lengths[i]);
        return out;
    }();
    return table;
}

template <class T> struct Buffer {
    T* data = nullptr;

    explicit Buffer(size_t count) {
        if (!count)
            return;
        const auto err = cudaMalloc(&data, count * sizeof(T));
        if (err == cudaErrorMemoryAllocation)
            throw BudgetError("P-1 CRT32 device allocation failed");
        check(err);
    }

    explicit Buffer(const std::vector<T>& src) : Buffer(src.size()) {
        if (!src.empty())
            check(cudaMemcpy(data, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    }

    ~Buffer() {
        if (data)
            cudaFree(data);
    }

    Buffer(const Buffer&) = delete;
};

struct Stream {
    cudaStream_t value{};

    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }

    ~Stream() {
        if (value)
            cudaStreamDestroy(value);
    }
};

struct Event {
    cudaEvent_t value{};

    explicit Event(unsigned flags = cudaEventDisableTiming) { check(cudaEventCreateWithFlags(&value, flags)); }

    ~Event() {
        if (value)
            cudaEventDestroy(value);
    }

    Event(const Event&) = delete;
};

template <unsigned BlockThreads, unsigned MaxLimbs, class Raw>
__device__ __forceinline__ void store_cyclic_carry(uint32_t* out, layout::Shape shape, Raw load) {
    constexpr unsigned NumWarps = BlockThreads / 32u;
    static_assert(BlockThreads % 32u == 0 && NumWarps <= 32u);
    __shared__ unsigned warp_tags[NumWarps];
    const unsigned stride = (shape.words + BlockThreads - 1) / BlockThreads;
    const unsigned begin = min(threadIdx.x * stride, shape.words);
    const unsigned end = min(begin + stride, shape.words);
    uint32_t raw[MaxLimbs];
    unsigned tag = 1, generate = 0, propagate = 0;
#pragma unroll
    for (unsigned j = 0; j < MaxLimbs; ++j) {
        const unsigned i = begin + j;
        if (i < end) {
            const auto mask = layout::limb_mask(shape, i);
            const U v = load(i, mask);
            raw[j] = uint32_t(v);
            generate |= unsigned(v > mask) << j;
            propagate |= unsigned(v == mask) << j;
            tag = kernels::JoinCarry{}(tag, v > mask ? 2u : v == mask ? 1u : 0u);
        }
    }
    // Single-barrier warp-ballot carry prefix scan (replaces cub::BlockScan, saving 1-2 barriers & ~1 KiB SMEM).
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp_id = threadIdx.x >> 5u;
    const uint32_t g_mask = __ballot_sync(0xffffffffu, tag == 2u);
    const uint32_t k_mask = __ballot_sync(0xffffffffu, tag == 0u);
    if (lane == 0u)
        warp_tags[warp_id] = (g_mask == 0u && k_mask == 0u) ? 1u : (g_mask > k_mask ? 2u : 0u);
    __syncthreads();

    const unsigned wt = (lane < NumWarps) ? warp_tags[lane] : 1u;
    const uint32_t wg = __ballot_sync(0xffffffffu, wt == 2u);
    const uint32_t wk = __ballot_sync(0xffffffffu, wt == 0u);
    const unsigned ring = (wg == 0u && wk == 0u) ? 1u : (wg > wk ? 2u : 0u);
    const uint32_t w_lower = (1u << warp_id) - 1u;
    const uint32_t wg_lo = wg & w_lower;
    const uint32_t wk_lo = wk & w_lower;
    const unsigned w_prefix = (wg_lo == 0u && wk_lo == 0u) ? 1u : (wg_lo > wk_lo ? 2u : 0u);

    const uint32_t l_lower = (1u << lane) - 1u;
    const uint32_t g_lo = g_mask & l_lower;
    const uint32_t k_lo = k_mask & l_lower;
    const unsigned l_prefix = (g_lo == 0u && k_lo == 0u) ? 1u : (g_lo > k_lo ? 2u : 0u);

    const unsigned prefix = (l_prefix == 1u) ? w_prefix : l_prefix;
    unsigned carry = (prefix == 1u ? ring : prefix) == 2u;
#pragma unroll
    for (unsigned j = 0; j < MaxLimbs; ++j) {
        const unsigned i = begin + j;
        if (i < end) {
            out[i] = ring == 1u ? 0u : (raw[j] + carry) & layout::limb_mask(shape, i);
            carry = ((generate | (propagate & (0u - carry))) >> j) & 1u;
        }
    }
}

template <class F, bool Cubic>
__device__ __forceinline__ void forward_into_shared(typename F::value* shared, const uint32_t* row,
                                                    const kernels::Tables<F>& tables) {
    using V = typename F::value;
    const auto pack = [&](unsigned j) {
        return F::mul(F::input(kernels::read_digit(row, tables.digits[j])), tables.forward_weight[j]);
    };
    const auto* twiddle = tables.forward_twiddle;
    if constexpr (Cubic) {
        kernels::radix3<false, F>(tables.width, tables.forward_cubic, pack,
                                  [=](unsigned j, V v) { shared[j] = v; });
        kernels::radix4<false, F, false, false, 3, true>(shared, tables.width, tables.log_width, twiddle);
    } else {
        const unsigned quarter = tables.width / 4;
        for (unsigned j = threadIdx.x; j < quarter; j += blockDim.x)
            kernels::radix4_forward_butterfly<F>(shared, tables.width, quarter, j, twiddle, pack);
        __syncthreads();
        kernels::radix4<false, F, true, false, 1, true>(shared, tables.width, tables.log_width, twiddle);
    }
}

template <class F, bool Cubic, unsigned BlockThreads, unsigned MaxLimbs>
__device__ __forceinline__ void inverse_and_carry(uint32_t* dest, U* arena, layout::Shape shape,
                                                  const kernels::Tables<F>& tables, uint32_t scale) {
    using V = typename F::value;
    auto* shared = reinterpret_cast<V*>(arena);
    auto* coefficients = arena;
    auto* sums = arena + shape.length;
    const auto* twiddle = tables.inverse_twiddle;
    const auto reconstruct = [=](unsigned j, V v) {
        coefficients[j] = F::coefficient(F::mul(v, tables.inverse_weight[j]));
    };
    const auto load = [=](unsigned j) { return shared[j]; };
    kernels::radix4<true, F, false, !Cubic, Cubic ? 3 : 1, true>(shared, tables.width, tables.log_width, twiddle);
    if constexpr (Cubic) {
        kernels::radix3<true, F>(tables.width, tables.inverse_cubic, load, reconstruct);
    } else {
        const unsigned quarter = tables.width / 4;
        for (unsigned j = threadIdx.x; j < quarter; j += blockDim.x)
            kernels::radix4_inverse_butterfly<F>(tables.width, quarter, j, twiddle, load, reconstruct);
        __syncthreads();
    }
    for (unsigned i = threadIdx.x; i < shape.words; i += blockDim.x) {
        sums[i] =
            layout::gather_carry_limb<0>(tables.carry, shape, i, [=](unsigned j) { return coefficients[j]; }) *
            U(scale);
    }
    __syncthreads();

    const unsigned last = shape.words - 1;
    const unsigned tail_bits = shape.p - 32 * last;
    const uint32_t last_mask = layout::limb_mask(shape, last);
    const U tail = (sums[last] & last_mask) + (sums[last - 1] >> 32);
    const U wrap = (sums[last] >> tail_bits) + (tail >> tail_bits);
    const uint32_t wrap_lo = uint32_t(wrap);
    const uint32_t wrap_hi = uint32_t(wrap >> 32);

    store_cyclic_carry<BlockThreads, MaxLimbs>(dest, shape, [=](unsigned i, uint32_t mask) -> U {
        if (i == 0)
            return (sums[0] & mask) + U(wrap_lo);
        if (i == 1)
            return (sums[1] & mask) + (sums[0] >> 32) + U(wrap_hi);
        if (i == last)
            return tail & last_mask;
        return (sums[i] & mask) + (sums[i - 1] >> 32);
    });
}

// Specialized CrtTile squaring / spectral-multiply step for length in {512, 768, 1024, 1536, 2048}:
// uses warp-local XOR-swizzled radix-4 stages (__syncwarp instead of __syncthreads),
// and for odd widths (512, 1536, 2048) fuses forward unpaired radix-2 + pointwise op + inverse
// unpaired radix-2 in registers to eliminate 2 full-block barriers and 2 smem round-trips.
template <class F, unsigned TileLength, unsigned BlockThreads, unsigned MaxLimbs, bool AllowRhs = false,
          bool HasScale = true>
__device__ __forceinline__ void square_step_tile(uint32_t* state_smem, U* arena, layout::Shape shape,
                                                 const kernels::Tables<F>& tables, uint32_t scale,
                                                 const typename F::value* rhs_spec = nullptr) {
    using V = typename F::value;
    using Tile = kernels::CrtTile<TileLength, BlockThreads, F>;
    auto* shared = reinterpret_cast<V*>(arena);
    auto* coefficients = arena;
    auto* sums = arena + TileLength;

    const auto pack = [&](unsigned j) {
        return F::mul(F::input(kernels::read_digit(state_smem, tables.digits[j])), tables.forward_weight[j]);
    };
    if constexpr (Tile::cubic) {
        kernels::radix3<false, F>(Tile::width, tables.forward_cubic, pack,
                                  [=](unsigned j, V v) { shared[j] = v; });
    } else {
        constexpr unsigned quarter = Tile::width / 4;
        for (unsigned j = threadIdx.x; j < quarter; j += BlockThreads)
            kernels::radix4_forward_butterfly<F>(shared, Tile::width, quarter, j, tables.forward_twiddle, pack);
        __syncthreads();
    }
    Tile::template transform<false>(shared, tables.forward_twiddle);

    if constexpr (Tile::odd) {
        for (unsigned i = threadIdx.x; i < TileLength / 2; i += BlockThreads) {
            const unsigned lo = 2 * i;
            const auto a = shared[lo], b = shared[lo + 1];
            const auto x = F::add(a, b), y = F::sub(a, b);
            V x2, y2;
            if constexpr (AllowRhs) {
                if (rhs_spec) {
                    const unsigned k = kernels::crt_tile_slot<true>(lo);
                    const uint4 pair = __ldg(reinterpret_cast<const uint4*>(rhs_spec) + (k >> 1));
                    x2 = F::mul(x, V{pair.x, pair.y});
                    y2 = F::mul(y, V{pair.z, pair.w});
                } else {
                    x2 = F::mul(x, x);
                    y2 = F::mul(y, y);
                }
            } else {
                x2 = F::mul(x, x);
                y2 = F::mul(y, y);
            }
            shared[lo] = F::add(x2, y2);
            shared[lo + 1] = F::sub(x2, y2);
        }
    } else {
        for (unsigned j = threadIdx.x; j < TileLength; j += BlockThreads) {
            if constexpr (AllowRhs) {
                shared[j] = rhs_spec ? F::mul(shared[j], __ldg(&rhs_spec[kernels::crt_tile_slot<false>(j)]))
                                     : F::mul(shared[j], shared[j]);
            } else {
                shared[j] = F::mul(shared[j], shared[j]);
            }
        }
    }
    __syncthreads();

    Tile::template transform<true>(shared, tables.inverse_twiddle);
    const auto reconstruct = [=](unsigned j, V v) {
        coefficients[j] = F::coefficient(F::mul(v, tables.inverse_weight[j]));
    };
    const auto load = [=](unsigned j) { return shared[j]; };
    if constexpr (Tile::cubic) {
        kernels::radix3<true, F>(Tile::width, tables.inverse_cubic, load, reconstruct);
    } else {
        constexpr unsigned quarter = Tile::width / 4;
        for (unsigned j = threadIdx.x; j < quarter; j += BlockThreads)
            kernels::radix4_inverse_butterfly<F>(Tile::width, quarter, j, tables.inverse_twiddle, load,
                                                 reconstruct);
        __syncthreads();
    }

    for (unsigned i = threadIdx.x; i < shape.words; i += BlockThreads) {
        const U gathered =
            layout::gather_carry_limb<0>(tables.carry, shape, i, [=](unsigned j) { return coefficients[j]; });
        sums[i] = HasScale ? (gathered * U(scale)) : gathered;
    }
    __syncthreads();

    const unsigned last = shape.words - 1;
    const unsigned tail_bits = shape.p - 32 * last;
    const uint32_t last_mask = layout::limb_mask(shape, last);
    const U tail = (sums[last] & last_mask) + (sums[last - 1] >> 32);
    const U wrap = (sums[last] >> tail_bits) + (tail >> tail_bits);
    const uint32_t wrap_lo = uint32_t(wrap);
    const uint32_t wrap_hi = uint32_t(wrap >> 32);

    store_cyclic_carry<BlockThreads, MaxLimbs>(state_smem, shape, [=](unsigned i, uint32_t mask) -> U {
        if (i == 0)
            return (sums[0] & mask) + U(wrap_lo);
        if (i == 1)
            return (sums[1] & mask) + (sums[0] >> 32) + U(wrap_hi);
        if (i == last)
            return tail & last_mask;
        return (sums[i] & mask) + (sums[i - 1] >> 32);
    });
    __syncthreads();
}

struct WindowOp {
    uint8_t squares;  // 0..255 consecutive pure squarings
    int8_t table_idx; // >= 0: multiply by window_spectra[table_idx]; -1: squares only; -2: Product = Product * Current
};

constexpr int8_t kWindowOpNone = -1;
constexpr int8_t kWindowOpMulProduct = -2;
constexpr unsigned max_window_ops = 192;
constexpr unsigned target_window_chunk_squares = 256;

template <class F> struct LaneStepDesc {
    uint32_t* state;
    uint32_t* product;                       // Optional: if non-null, fuse Product = Product * Current first.
    typename F::value* scratch;              // Spectrum scratch used when product != nullptr.
    const typename F::value* window_spectra; // Non-null selects Stage 1 batched sliding-window mode.
    layout::Shape shape;
    kernels::Tables<F> tables;

    union {
        uint32_t bits[32];                   // Stage 0: up to 1024 exponent bits, MSB at bit 0 (same 128B as window_ops).
        WindowOp window_ops[max_window_ops]; // Stage 1: packed (squares, table_idx) sequence.
    };

    unsigned width; // Stage 0: bit count; Stage 1: window_ops count.
};

__device__ __constant__ uint32_t kPow3[16] = {1u,      3u,       9u,       27u,      81u,    243u,
                                              729u,    2187u,    6561u,    19683u,   59049u, 177147u,
                                              531441u, 1594323u, 4782969u, 14348907u};

template <class F, bool Cubic, unsigned MaxLimbs, bool HasProduct, bool HasWindow = false>
__global__ __launch_bounds__(block_threads, MaxLimbs <= 7 ? 4 : 2) void pm1_crt32_steps_batch_kernel(
    const LaneStepDesc<F>* __restrict__ descs) {
    using V = typename F::value;
    extern __shared__ U arena[];
    __shared__ LaneStepDesc<F> d_smem;
    if (threadIdx.x == 0)
        d_smem = descs[blockIdx.x];
    __syncthreads();

    const unsigned length = d_smem.shape.length;
    const unsigned words = d_smem.shape.words;
    uint32_t* const global_state = d_smem.state;
    auto* shared = reinterpret_cast<V*>(arena);
    // Reuse arena + length (sums[] region) to keep the active residue in shared memory
    // across all squarings. store_cyclic_carry reads all sums[] into registers before BlockScan
    // (which synchronizes the block), so writing uint32_t words back to state_smem is race-free
    // and adds zero dynamic shared memory overhead.
    auto* state_smem = reinterpret_cast<uint32_t*>(arena + length);

    if constexpr (HasProduct) {
        if (d_smem.product && (!HasWindow || !d_smem.window_spectra)) {
            forward_into_shared<F, Cubic>(shared, global_state, d_smem.tables);
            for (unsigned j = threadIdx.x; j < length; j += blockDim.x)
                d_smem.scratch[j] = shared[j];
            __syncthreads();
            forward_into_shared<F, Cubic>(shared, d_smem.product, d_smem.tables);
            for (unsigned j = threadIdx.x; j < length; j += blockDim.x)
                shared[j] = F::mul(shared[j], d_smem.scratch[j]);
            __syncthreads();
            inverse_and_carry<F, Cubic, block_threads, MaxLimbs>(d_smem.product, arena, d_smem.shape,
                                                                 d_smem.tables, 1u);
            __syncthreads();
        }
    }

    // Load residue once from global memory into shared memory.
    for (unsigned i = threadIdx.x; i < words; i += blockDim.x)
        state_smem[i] = global_state[i];
    __syncthreads();

    if constexpr (HasWindow) {
        if (d_smem.window_spectra) {
            const unsigned op_count = d_smem.width;
            for (unsigned op_i = 0; op_i < op_count; ++op_i) {
                const WindowOp op = d_smem.window_ops[op_i];
                for (unsigned s = 0; s < op.squares; ++s) {
                    forward_into_shared<F, Cubic>(shared, state_smem, d_smem.tables);
                    for (unsigned j = threadIdx.x; j < length; j += blockDim.x)
                        shared[j] = F::mul(shared[j], shared[j]);
                    __syncthreads();
                    inverse_and_carry<F, Cubic, block_threads, MaxLimbs>(state_smem, arena, d_smem.shape,
                                                                         d_smem.tables, 1u);
                    __syncthreads();
                }
                if (op.table_idx >= 0) {
                    const V* spec = d_smem.window_spectra + size_t(op.table_idx) * length;
                    forward_into_shared<F, Cubic>(shared, state_smem, d_smem.tables);
                    for (unsigned j = threadIdx.x; j < length; j += blockDim.x)
                        shared[j] = F::mul(shared[j], __ldg(&spec[j]));
                    __syncthreads();
                    inverse_and_carry<F, Cubic, block_threads, MaxLimbs>(state_smem, arena, d_smem.shape,
                                                                         d_smem.tables, 1u);
                    __syncthreads();
                } else if (op.table_idx == kWindowOpMulProduct && d_smem.product) {
                    for (unsigned i = threadIdx.x; i < words; i += blockDim.x)
                        global_state[i] = state_smem[i];
                    __syncthreads();
                    forward_into_shared<F, Cubic>(shared, global_state, d_smem.tables);
                    for (unsigned j = threadIdx.x; j < length; j += blockDim.x)
                        d_smem.scratch[j] = shared[j];
                    __syncthreads();
                    forward_into_shared<F, Cubic>(shared, d_smem.product, d_smem.tables);
                    for (unsigned j = threadIdx.x; j < length; j += blockDim.x)
                        shared[j] = F::mul(shared[j], d_smem.scratch[j]);
                    __syncthreads();
                    inverse_and_carry<F, Cubic, block_threads, MaxLimbs>(d_smem.product, arena, d_smem.shape,
                                                                         d_smem.tables, 1u);
                    __syncthreads();
                    if (op_i + 1 < op_count) {
                        for (unsigned i = threadIdx.x; i < words; i += blockDim.x)
                            state_smem[i] = global_state[i];
                        __syncthreads();
                    } else {
                        return;
                    }
                }
            }
            for (unsigned i = threadIdx.x; i < words; i += blockDim.x)
                global_state[i] = state_smem[i];
            return;
        }
    }

    const unsigned total_width = d_smem.width;
    unsigned done = 0;
    while (done < total_width) {
        const unsigned step_bits = min(4u, total_width - done);
        unsigned nib = 0;
        for (unsigned i = 0; i < step_bits; ++i) {
            const unsigned pos = done + i;
            nib = (nib << 1) | ((d_smem.bits[pos >> 5] >> (pos & 31)) & 1u);
        }
        const uint32_t final_scale = kPow3[nib];
        for (unsigned sub = 0; sub < step_bits; ++sub) {
            const uint32_t scale = (sub + 1 == step_bits) ? final_scale : 1u;
            forward_into_shared<F, Cubic>(shared, state_smem, d_smem.tables);
            for (unsigned j = threadIdx.x; j < length; j += blockDim.x)
                shared[j] = F::mul(shared[j], shared[j]);
            __syncthreads();
            inverse_and_carry<F, Cubic, block_threads, MaxLimbs>(state_smem, arena, d_smem.shape, d_smem.tables,
                                                                 scale);
            __syncthreads();
        }
        done += step_bits;
    }

    // Store final residue once back to global memory.
    for (unsigned i = threadIdx.x; i < words; i += blockDim.x)
        global_state[i] = state_smem[i];
}

template <class F, unsigned TileLength, unsigned BlockThreads, unsigned MaxLimbs, bool HasProduct,
          bool HasWindow = false>
__global__ __launch_bounds__(BlockThreads, BlockThreads >= 768 ? 1 : (BlockThreads == 512 ? 2 : 4))
void pm1_crt32_steps_tile_kernel(const LaneStepDesc<F>* __restrict__ descs) {
    using V = typename F::value;
    [[maybe_unused]] constexpr bool Cubic = (TileLength % 3 == 0);
    extern __shared__ U arena[];
    __shared__ LaneStepDesc<F> d_smem;
    if (threadIdx.x == 0)
        d_smem = descs[blockIdx.x];
    __syncthreads();

    const unsigned words = d_smem.shape.words;
    uint32_t* const global_state = d_smem.state;
    auto* shared = reinterpret_cast<V*>(arena);
    auto* state_smem = reinterpret_cast<uint32_t*>(arena + TileLength);

    if constexpr (HasProduct) {
        if (d_smem.product && (!HasWindow || !d_smem.window_spectra)) {
            forward_into_shared<F, Cubic>(shared, global_state, d_smem.tables);
            for (unsigned j = threadIdx.x; j < TileLength; j += BlockThreads)
                d_smem.scratch[j] = shared[j];
            __syncthreads();
            forward_into_shared<F, Cubic>(shared, d_smem.product, d_smem.tables);
            for (unsigned j = threadIdx.x; j < TileLength; j += BlockThreads)
                shared[j] = F::mul(shared[j], d_smem.scratch[j]);
            __syncthreads();
            inverse_and_carry<F, Cubic, BlockThreads, MaxLimbs>(d_smem.product, arena, d_smem.shape, d_smem.tables,
                                                                1u);
            __syncthreads();
        }
    }

    for (unsigned i = threadIdx.x; i < words; i += BlockThreads)
        state_smem[i] = global_state[i];
    __syncthreads();

    if constexpr (HasWindow) {
        if (d_smem.window_spectra) {
            const unsigned op_count = d_smem.width;
            for (unsigned op_i = 0; op_i < op_count; ++op_i) {
                const WindowOp op = d_smem.window_ops[op_i];
                const unsigned total_iters = unsigned(op.squares) + (op.table_idx >= 0 ? 1u : 0u);
                for (unsigned s = 0; s < total_iters; ++s) {
                    const V* spec =
                        (s == op.squares) ? (d_smem.window_spectra + size_t(op.table_idx) * TileLength) : nullptr;
                    square_step_tile<F, TileLength, BlockThreads, MaxLimbs, true, false>(state_smem, arena, d_smem.shape,
                                                                                         d_smem.tables, 1u, spec);
                }
                if (op.table_idx == kWindowOpMulProduct && d_smem.product) {
                    for (unsigned i = threadIdx.x; i < words; i += BlockThreads)
                        global_state[i] = state_smem[i];
                    __syncthreads();
                    forward_into_shared<F, Cubic>(shared, global_state, d_smem.tables);
                    for (unsigned j = threadIdx.x; j < TileLength; j += BlockThreads)
                        d_smem.scratch[j] = shared[j];
                    __syncthreads();
                    forward_into_shared<F, Cubic>(shared, d_smem.product, d_smem.tables);
                    for (unsigned j = threadIdx.x; j < TileLength; j += BlockThreads)
                        shared[j] = F::mul(shared[j], d_smem.scratch[j]);
                    __syncthreads();
                    inverse_and_carry<F, Cubic, BlockThreads, MaxLimbs>(d_smem.product, arena, d_smem.shape,
                                                                        d_smem.tables, 1u);
                    __syncthreads();
                    if (op_i + 1 < op_count) {
                        for (unsigned i = threadIdx.x; i < words; i += BlockThreads)
                            state_smem[i] = global_state[i];
                        __syncthreads();
                    } else {
                        return;
                    }
                }
            }
            for (unsigned i = threadIdx.x; i < words; i += BlockThreads)
                global_state[i] = state_smem[i];
            return;
        }
    }

    const unsigned total_width = d_smem.width;
    unsigned done = 0;
    while (done < total_width) {
        const unsigned step_bits = min(4u, total_width - done);
        unsigned nib = 0;
        for (unsigned i = 0; i < step_bits; ++i) {
            const unsigned pos = done + i;
            nib = (nib << 1) | ((d_smem.bits[pos >> 5] >> (pos & 31)) & 1u);
        }
        const uint32_t final_scale = kPow3[nib];
        if constexpr (!HasWindow) {
            for (unsigned sub = 0; sub + 1 < step_bits; ++sub) {
                square_step_tile<F, TileLength, BlockThreads, MaxLimbs, false, false>(state_smem, arena, d_smem.shape,
                                                                                      d_smem.tables, 1u);
            }
            if (final_scale == 1u) {
                square_step_tile<F, TileLength, BlockThreads, MaxLimbs, false, false>(state_smem, arena, d_smem.shape,
                                                                                      d_smem.tables, 1u);
            } else {
                square_step_tile<F, TileLength, BlockThreads, MaxLimbs, false, true>(state_smem, arena, d_smem.shape,
                                                                                     d_smem.tables, final_scale);
            }
        } else {
            for (unsigned sub = 0; sub < step_bits; ++sub) {
                const uint32_t scale = (sub + 1 == step_bits) ? final_scale : 1u;
                square_step_tile<F, TileLength, BlockThreads, MaxLimbs, false, true>(state_smem, arena, d_smem.shape,
                                                                                     d_smem.tables, scale);
            }
        }
        done += step_bits;
    }

    for (unsigned i = threadIdx.x; i < words; i += BlockThreads)
        global_state[i] = state_smem[i];
}

template <class F, bool Cubic, unsigned MaxLimbs>
__global__ void pm1_crt32_mul_kernel(uint32_t* dest, const uint32_t* left, const uint32_t* right,
                                     typename F::value* scratch_spectrum, layout::Shape shape,
                                     kernels::Tables<F> tables) {
    using V = typename F::value;
    extern __shared__ U arena[];
    auto* shared = reinterpret_cast<V*>(arena);
    forward_into_shared<F, Cubic>(shared, right, tables);
    for (unsigned j = threadIdx.x; j < shape.length; j += blockDim.x)
        scratch_spectrum[j] = shared[j];
    __syncthreads();
    forward_into_shared<F, Cubic>(shared, left, tables);
    for (unsigned j = threadIdx.x; j < shape.length; j += blockDim.x)
        shared[j] = F::mul(shared[j], scratch_spectrum[j]);
    __syncthreads();
    inverse_and_carry<F, Cubic, block_threads, MaxLimbs>(dest, arena, shape, tables, 1u);
}

template <class F, bool Cubic>
__global__ void pm1_crt32_forward_kernel(typename F::value* dst_spectrum, const uint32_t* src, layout::Shape shape,
                                         kernels::Tables<F> tables) {
    using V = typename F::value;
    extern __shared__ U arena[];
    auto* shared = reinterpret_cast<V*>(arena);
    forward_into_shared<F, Cubic>(shared, src, tables);
    for (unsigned j = threadIdx.x; j < shape.length; j += blockDim.x)
        dst_spectrum[j] = shared[j];
}

template <class F, unsigned TileLength, unsigned BlockThreads, unsigned MaxLimbs>
void launch_tile_kernel(cudaStream_t stream, const LaneStepDesc<F>* dev_descs, unsigned count, size_t max_smem,
                        bool has_product, bool has_window = false) {
    const auto go = [&](auto has_prod_tag, auto has_win_tag) {
        constexpr bool HasProduct = decltype(has_prod_tag)::value;
        constexpr bool HasWindow = decltype(has_win_tag)::value;
        auto* kernel = pm1_crt32_steps_tile_kernel<F, TileLength, BlockThreads, MaxLimbs, HasProduct, HasWindow>;
        if (max_smem > 48 * 1024) {
            check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(max_smem)));
            check(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        }
        kernel<<<count, BlockThreads, max_smem, stream>>>(dev_descs);
        check(cudaGetLastError());
    };
    if (has_window)
        go(std::true_type{}, std::true_type{});
    else if (has_product)
        go(std::true_type{}, std::false_type{});
    else
        go(std::false_type{}, std::false_type{});
}

template <class F, bool Cubic>
void launch_steps_batch(cudaStream_t stream, const LaneStepDesc<F>* dev_descs, unsigned count, unsigned length,
                        unsigned max_words, size_t max_smem, int sm_count, int smem_per_sm,
                        bool has_product = false, bool has_window = false) {
    // Adaptive block-size tiers combining grid size and per-SM shared-memory occupancy:
    //  - When dynamic SMEM already limits residency to 1 block/SM (e.g. L=4096/6144 or high-p L=3072),
    //    always launch maximum threads/block (768t/1024t) for zero occupancy loss and full warp utilization.
    //  - When SMEM allows 2 blocks/SM, use 768t/1024t for single-wave (count <= sm_count) and 512t otherwise.
    //  - Otherwise (4 blocks/SM), scale 768t/1024t -> 512t -> 256t across 1 / 2 / 4+ waves.
    const unsigned sm_u = unsigned(std::max(sm_count, 1));
    const size_t block_smem = max_smem + 2048u; // dynamic SMEM + static LaneStepDesc/warp_tags margin
    const unsigned max_blocks_by_smem =
        smem_per_sm > 0 ? unsigned(std::max<size_t>(1, size_t(smem_per_sm) / block_smem)) : 4u;
    const bool use_single_wave = (max_blocks_by_smem <= 1u) || (count <= sm_u);
    const bool use_512 = (max_blocks_by_smem <= 2u) || (count <= sm_u * 2u);
    if constexpr (Cubic) {
        if (length == 768 && max_words <= 3 * 256) {
            launch_tile_kernel<F, 768, 256, 3>(stream, dev_descs, count, max_smem, has_product, has_window);
            return;
        }
        if (length == 1536) {
            if (use_single_wave && max_words <= 2 * 768) {
                launch_tile_kernel<F, 1536, 768, 2>(stream, dev_descs, count, max_smem, has_product, has_window);
                return;
            }
            if (use_512 && max_words <= 3 * 512) {
                launch_tile_kernel<F, 1536, 512, 3>(stream, dev_descs, count, max_smem, has_product, has_window);
                return;
            }
            if (max_words <= 6 * 256) {
                launch_tile_kernel<F, 1536, 256, 6>(stream, dev_descs, count, max_smem, has_product, has_window);
                return;
            }
        }
        if (length == 3072) {
            if (use_single_wave && max_words <= 4 * 768) {
                launch_tile_kernel<F, 3072, 768, 4>(stream, dev_descs, count, max_smem, has_product, has_window);
                return;
            }
            if (use_512 && max_words <= 6 * 512) {
                launch_tile_kernel<F, 3072, 512, 6>(stream, dev_descs, count, max_smem, has_product, has_window);
                return;
            }
            if (max_words <= 12 * 256) {
                launch_tile_kernel<F, 3072, 256, 12>(stream, dev_descs, count, max_smem, has_product, has_window);
                return;
            }
        }
        if (length == 6144) {
            if (use_single_wave && max_words <= 6 * 1024) {
                launch_tile_kernel<F, 6144, 1024, 6>(stream, dev_descs, count, max_smem, has_product, has_window);
                return;
            }
            if (use_512 && max_words <= 12 * 512) {
                launch_tile_kernel<F, 6144, 512, 12>(stream, dev_descs, count, max_smem, has_product, has_window);
                return;
            }
        }
    } else {
        if (length == 512 && max_words <= 2 * 256) {
            launch_tile_kernel<F, 512, 256, 2>(stream, dev_descs, count, max_smem, has_product, has_window);
            return;
        }
        if (length == 1024) {
            if (use_single_wave && max_words <= 2 * 512) {
                launch_tile_kernel<F, 1024, 512, 2>(stream, dev_descs, count, max_smem, has_product, has_window);
                return;
            }
            if (max_words <= 4 * 256) {
                launch_tile_kernel<F, 1024, 256, 4>(stream, dev_descs, count, max_smem, has_product, has_window);
                return;
            }
        }
        if (length == 2048) {
            if (use_single_wave && max_words <= 2 * 1024) {
                launch_tile_kernel<F, 2048, 1024, 2>(stream, dev_descs, count, max_smem, has_product, has_window);
                return;
            }
            if (use_512 && max_words <= 4 * 512) {
                launch_tile_kernel<F, 2048, 512, 4>(stream, dev_descs, count, max_smem, has_product, has_window);
                return;
            }
            if (max_words <= 8 * 256) {
                launch_tile_kernel<F, 2048, 256, 8>(stream, dev_descs, count, max_smem, has_product, has_window);
                return;
            }
        }
        if (length == 4096) {
            if (use_single_wave && max_words <= 4 * 1024) {
                launch_tile_kernel<F, 4096, 1024, 4>(stream, dev_descs, count, max_smem, has_product, has_window);
                return;
            }
            if (use_512 && max_words <= 8 * 512) {
                launch_tile_kernel<F, 4096, 512, 8>(stream, dev_descs, count, max_smem, has_product, has_window);
                return;
            }
        }
    }
    const unsigned limbs = (max_words + block_threads - 1) / block_threads;
    const auto launch = [&](auto max_limbs_tag, auto has_prod_tag, auto has_win_tag) {
        constexpr unsigned MaxLimbs = decltype(max_limbs_tag)::value;
        constexpr bool HasProduct = decltype(has_prod_tag)::value;
        constexpr bool HasWindow = decltype(has_win_tag)::value;
        auto* kernel = pm1_crt32_steps_batch_kernel<F, Cubic, MaxLimbs, HasProduct, HasWindow>;
        if (max_smem > 48 * 1024) {
            check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(max_smem)));
            check(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        }
        kernel<<<count, block_threads, max_smem, stream>>>(dev_descs);
        check(cudaGetLastError());
    };
    const auto dispatch = [&](auto has_prod_tag, auto has_win_tag) {
        if (limbs <= 7)
            launch(std::integral_constant<unsigned, 7>{}, has_prod_tag, has_win_tag);
        else if (limbs <= 13)
            launch(std::integral_constant<unsigned, 13>{}, has_prod_tag, has_win_tag);
        else
            launch(std::integral_constant<unsigned, 19>{}, has_prod_tag, has_win_tag);
    };
    if (has_window)
        dispatch(std::true_type{}, std::true_type{});
    else if (has_product)
        dispatch(std::true_type{}, std::false_type{});
    else
        dispatch(std::false_type{}, std::false_type{});
}

template <class F, bool Cubic>
void configure_and_launch_mul(cudaStream_t stream, uint32_t* dest, const uint32_t* left, const uint32_t* right,
                              typename F::value* scratch_spectrum, layout::Shape shape,
                              const kernels::Tables<F>& tables, size_t smem) {
    const unsigned limbs = (shape.words + block_threads - 1) / block_threads;
    const auto launch = [&](auto max_limbs_tag) {
        constexpr unsigned MaxLimbs = decltype(max_limbs_tag)::value;
        auto* kernel = pm1_crt32_mul_kernel<F, Cubic, MaxLimbs>;
        if (smem > 48 * 1024) {
            check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
            check(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
        }
        kernel<<<1, block_threads, smem, stream>>>(dest, left, right, scratch_spectrum, shape, tables);
        check(cudaGetLastError());
    };
    if (limbs <= 7)
        launch(std::integral_constant<unsigned, 7>{});
    else if (limbs <= 13)
        launch(std::integral_constant<unsigned, 13>{});
    else
        launch(std::integral_constant<unsigned, 19>{});
}

template <class F, bool Cubic>
void configure_and_launch_forward(cudaStream_t stream, typename F::value* dst_spectrum, const uint32_t* src,
                                  layout::Shape shape, const kernels::Tables<F>& tables, size_t smem) {
    auto* kernel = pm1_crt32_forward_kernel<F, Cubic>;
    if (smem > 48 * 1024) {
        check(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
        check(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    }
    kernel<<<1, block_threads, smem, stream>>>(dst_spectrum, src, shape, tables);
    check(cudaGetLastError());
}

// Coalesces concurrent same-(device, type, length) P-1 lanes into multi-block
// GPU launches (<<<batch, 256, smem>>>), keeping ring-buffered async pipelining
// and per-lane event synchronization so one lane's readback never stalls peers.
template <class F> class BatchDispatcher {
    int device_;
    int sm_count_;
    int smem_per_sm_;
    unsigned length_;
    bool cubic_;
    Stream stream_;
    LaneStepDesc<F>* host_ring_[ring_slots]{};
    LaneStepDesc<F>* dev_ring_[ring_slots]{};
    cudaEvent_t done_ring_[ring_slots]{};
    unsigned slot_ = 0;

    std::mutex mutex_;
    std::condition_variable cv_;
    unsigned registered_lanes_ = 0;
    unsigned active_stepping_ = 0;
    uint64_t generation_ = 0;
    std::vector<LaneStepDesc<F>> pending_;
    std::vector<size_t> pending_smem_;

    void flush_locked() {
        if (pending_.empty())
            return;

        struct FlushGuard {
            BatchDispatcher* self;

            ~FlushGuard() {
                self->pending_.clear();
                self->pending_smem_.clear();
                ++self->generation_;
                self->cv_.notify_all();
            }
        } guard{this};

        const unsigned count = unsigned(pending_.size());
        unsigned max_words = 0;
        size_t max_smem = 0;
        bool has_product = false;
        bool has_window = false;
        for (size_t i = 0; i < count; ++i) {
            max_words = std::max(max_words, pending_[i].shape.words);
            max_smem = std::max(max_smem, pending_smem_[i]);
            if (pending_[i].product)
                has_product = true;
            if (pending_[i].window_spectra)
                has_window = true;
        }
        const unsigned s = slot_;
        slot_ = (slot_ + 1) % ring_slots;
        check(cudaSetDevice(device_));
        if (cudaEventQuery(done_ring_[s]) == cudaErrorNotReady)
            check(cudaEventSynchronize(done_ring_[s]));
        std::memcpy(host_ring_[s], pending_.data(), count * sizeof(LaneStepDesc<F>));
        {
            std::lock_guard<std::mutex> stream_lock(stream_mutex_);
            check(cudaMemcpyAsync(dev_ring_[s], host_ring_[s], count * sizeof(LaneStepDesc<F>),
                                  cudaMemcpyHostToDevice, stream_.value));
            if (cubic_)
                launch_steps_batch<F, true>(stream_.value, dev_ring_[s], count, length_, max_words, max_smem,
                                            sm_count_, smem_per_sm_, has_product, has_window);
            else
                launch_steps_batch<F, false>(stream_.value, dev_ring_[s], count, length_, max_words, max_smem,
                                             sm_count_, smem_per_sm_, has_product, has_window);
            check(cudaEventRecord(done_ring_[s], stream_.value));
        }
    }

    std::mutex stream_mutex_;

  public:
    BatchDispatcher(int device, unsigned length)
        : device_(device), sm_count_(device_sm_count(device)), smem_per_sm_(device_smem_per_sm(device)),
          length_(length), cubic_(length % 3 == 0) {
        check(cudaSetDevice(device_));
        for (unsigned i = 0; i < ring_slots; ++i) {
            check(cudaMallocHost(&host_ring_[i], max_batch_lanes * sizeof(LaneStepDesc<F>)));
            check(cudaMalloc(&dev_ring_[i], max_batch_lanes * sizeof(LaneStepDesc<F>)));
            check(cudaEventCreateWithFlags(&done_ring_[i], cudaEventDisableTiming));
        }
    }

    ~BatchDispatcher() {
        for (unsigned i = 0; i < ring_slots; ++i) {
            if (done_ring_[i])
                cudaEventDestroy(done_ring_[i]);
            if (dev_ring_[i])
                cudaFree(dev_ring_[i]);
            if (host_ring_[i])
                cudaFreeHost(host_ring_[i]);
        }
    }

    int sm_count() const { return sm_count_; }

    int smem_per_sm() const { return smem_per_sm_; }

    cudaStream_t stream() const { return stream_.value; }

    std::mutex& stream_mutex() { return stream_mutex_; }

    void register_lane() {
        std::lock_guard<std::mutex> lock(mutex_);
        ++registered_lanes_;
    }

    void unregister_lane() {
        std::unique_lock<std::mutex> lock(mutex_);
        if (registered_lanes_)
            --registered_lanes_;
        if (!pending_.empty() && pending_.size() >= std::max(1u, registered_lanes_))
            flush_locked();
    }

    void enter_stepping() {
        std::lock_guard<std::mutex> lock(mutex_);
        ++active_stepping_;
    }

    void leave_stepping() {
        std::unique_lock<std::mutex> lock(mutex_);
        if (active_stepping_)
            --active_stepping_;
        if (!pending_.empty() && active_stepping_ == 0)
            flush_locked();
    }

    void submit_step(const LaneStepDesc<F>& desc, size_t smem) {
        std::unique_lock<std::mutex> lock(mutex_);
        const uint64_t my_gen = generation_;
        pending_.push_back(desc);
        pending_smem_.push_back(smem);
        const unsigned full_target = std::max(1u, registered_lanes_);
        if (pending_.size() >= full_target || pending_.size() >= max_batch_lanes) {
            flush_locked();
            return;
        }
        // If some registered lanes are briefly away in Gerbicz verify, wait up to 2ms
        // (hidden behind the in-flight GPU ring slots) so they rejoin as a full batch
        // instead of permanently splitting into N-1 + 1 waves.
        const unsigned active_target = std::max(1u, active_stepping_);
        const auto wait_us = (pending_.size() >= active_target && full_target > active_target)
                                 ? std::chrono::microseconds(2000)
                                 : std::chrono::microseconds(500);
        cv_.wait_for(lock, wait_us, [&] { return generation_ != my_gen; });
        if (generation_ == my_gen && !pending_.empty())
            flush_locked();
    }

    static std::shared_ptr<BatchDispatcher<F>> shared(int device, unsigned length) {
        static std::mutex reg_mutex;
        static std::map<std::pair<int, unsigned>, std::weak_ptr<BatchDispatcher<F>>> registry;
        std::lock_guard<std::mutex> lock(reg_mutex);
        auto& weak = registry[{device, length}];
        auto ptr = weak.lock();
        if (!ptr) {
            ptr = std::make_shared<BatchDispatcher<F>>(device, length);
            weak = ptr;
        }
        return ptr;
    }
};

template <class F> struct SteppingGuard {
    std::shared_ptr<BatchDispatcher<F>> dispatcher;

    explicit SteppingGuard(std::shared_ptr<BatchDispatcher<F>> d) : dispatcher(std::move(d)) {
        if (dispatcher)
            dispatcher->enter_stepping();
    }

    ~SteppingGuard() {
        if (dispatcher)
            dispatcher->leave_stepping();
    }
};

template <class F> struct RegisteredLaneGuard {
    std::shared_ptr<BatchDispatcher<F>> dispatcher;

    explicit RegisteredLaneGuard(std::shared_ptr<BatchDispatcher<F>> d) : dispatcher(std::move(d)) {
        if (dispatcher)
            dispatcher->register_lane();
    }

    ~RegisteredLaneGuard() {
        if (dispatcher)
            dispatcher->unregister_lane();
    }
};

template <class F> struct SharedTwiddles {
    using V = typename F::value;
    Buffer<V> forward_twiddle, inverse_twiddle;
    Buffer<V> forward_cubic, inverse_cubic;
    size_t bytes = 0;

    SharedTwiddles(unsigned width, bool cubic)
        : forward_twiddle(kernels::twiddle<F>(width, false, true)),
          inverse_twiddle(kernels::twiddle<F>(width, true, true)),
          forward_cubic(kernels::cubic_table<F>(width, cubic, false)),
          inverse_cubic(kernels::cubic_table<F>(width, cubic, true)) {
        bytes = (size_t(width) * 4 + (cubic ? (4 * size_t(width) + 2) : 0)) * sizeof(V);
        check(cudaStreamSynchronize(nullptr));
    }

    static std::shared_ptr<SharedTwiddles<F>> get(int device, unsigned width, bool cubic) {
        static std::mutex mutex;
        static std::map<std::tuple<int, unsigned, bool>, std::weak_ptr<SharedTwiddles<F>>> cache;
        std::lock_guard<std::mutex> lock(mutex);
        auto& weak = cache[{device, width, cubic}];
        auto ptr = weak.lock();
        if (!ptr) {
            check(cudaSetDevice(device));
            ptr = std::make_shared<SharedTwiddles<F>>(width, cubic);
            weak = ptr;
        }
        return ptr;
    }
};

template <class F> class Crt32Lane {
    using V = typename F::value;
    layout::Shape shape_;
    const bool cubic_;
    const unsigned width_, log_width_;
    const size_t smem_;
    std::shared_ptr<BatchDispatcher<F>> dispatcher_;
    std::shared_ptr<SharedTwiddles<F>> twiddles_;
    uint8_t* slab_ = nullptr;
    uint8_t* pinned_host_ = nullptr;
    size_t owned_bytes_ = 0;
    uint32_t* state_ = nullptr;
    V* scratch_spectrum_ = nullptr;
    V* window_spectra_ = nullptr;
    unsigned window_table_size_ = 0;
    kernels::Tables<F> tables_{};
    Stream aux_stream_;
    Event io_done_{cudaEventDisableTiming};
    Event main_done_{cudaEventDisableTiming};
    Event aux_done_{cudaEventDisableTiming};
    LaneStepDesc<F>* aux_host_ring_[aux_ring_slots]{};
    LaneStepDesc<F>* aux_dev_ring_[aux_ring_slots]{};
    cudaEvent_t aux_done_ring_[aux_ring_slots]{};
    mutable unsigned aux_slot_ = 0;
    mutable bool on_aux_ = true;

    void enter_aux() const {
        if (on_aux_)
            return;
        {
            std::lock_guard<std::mutex> sl(dispatcher_->stream_mutex());
            check(cudaEventRecord(main_done_.value, dispatcher_->stream()));
        }
        check(cudaStreamWaitEvent(aux_stream_.value, main_done_.value, 0));
        on_aux_ = true;
    }

    void enter_main() const {
        if (!on_aux_)
            return;
        // Wait ONLY on this lane's CPU thread for its own aux_stream_ (microseconds for D2D copy/upload),
        // NEVER inserting cudaStreamWaitEvent onto the shared dispatcher stream.
        check(cudaEventRecord(aux_done_.value, aux_stream_.value));
        check(cudaEventSynchronize(aux_done_.value));
        on_aux_ = false;
    }

  public:
    Crt32Lane(int device, unsigned p, unsigned length, const WeightedTables& geom)
        : shape_{p, (p + 31) / 32, 1, length, (p + length - 1) / length, length}, cubic_(length % 3 == 0),
          width_(cubic_ ? length / 3 : length), log_width_(ecm_stage1::stage1_ntt_length_log(width_)),
          smem_(required_smem_bytes(p, length)), dispatcher_(BatchDispatcher<F>::shared(device, length)),
          twiddles_(SharedTwiddles<F>::get(device, width_, cubic_)) {
        std::vector<V> fwd_w, inv_w;
        fwd_w.reserve(length);
        inv_w.reserve(length);
        kernels::weighted_pair_weights<F>(shape_, geom, fwd_w, inv_w);

        const size_t state_bytes = align256(size_t(shape_.words) * pm1_detail::SlotCount * sizeof(uint32_t));
        const size_t scratch_bytes = align256(size_t(length) * sizeof(V));
        const size_t fwd_bytes = align256(size_t(length) * sizeof(V));
        const size_t inv_bytes = align256(size_t(length) * sizeof(V));
        const size_t digits_bytes = align256(geom.digits.size() * sizeof(WeightedDigit));
        const size_t limbs_bytes = align256(geom.limbs.size() * sizeof(WeightedLimb));
        const size_t init_bytes = fwd_bytes + inv_bytes + digits_bytes + limbs_bytes;
        owned_bytes_ = state_bytes + scratch_bytes + init_bytes;

        try {
            const auto err = cudaMalloc(&slab_, owned_bytes_);
            if (err == cudaErrorMemoryAllocation)
                throw BudgetError("P-1 CRT32 device allocation failed");
            check(err);
            const size_t host_bytes = std::max(init_bytes, size_t(shape_.words) * sizeof(uint32_t));
            check(cudaMallocHost(&pinned_host_, host_bytes));
            for (unsigned i = 0; i < aux_ring_slots; ++i) {
                check(cudaMallocHost(&aux_host_ring_[i], sizeof(LaneStepDesc<F>)));
                check(cudaMalloc(&aux_dev_ring_[i], sizeof(LaneStepDesc<F>)));
                check(cudaEventCreateWithFlags(&aux_done_ring_[i], cudaEventDisableTiming));
            }

            state_ = reinterpret_cast<uint32_t*>(slab_);
            scratch_spectrum_ = reinterpret_cast<V*>(slab_ + state_bytes);
            uint8_t* dev_tables = slab_ + state_bytes + scratch_bytes;
            auto* dev_fwd = reinterpret_cast<V*>(dev_tables);
            auto* dev_inv = reinterpret_cast<V*>(dev_tables + fwd_bytes);
            auto* dev_digits = reinterpret_cast<WeightedDigit*>(dev_tables + fwd_bytes + inv_bytes);
            auto* dev_limbs = reinterpret_cast<WeightedLimb*>(dev_tables + fwd_bytes + inv_bytes + digits_bytes);

            std::memcpy(pinned_host_, fwd_w.data(), fwd_w.size() * sizeof(V));
            std::memcpy(pinned_host_ + fwd_bytes, inv_w.data(), inv_w.size() * sizeof(V));
            std::memcpy(pinned_host_ + fwd_bytes + inv_bytes, geom.digits.data(),
                        geom.digits.size() * sizeof(WeightedDigit));
            std::memcpy(pinned_host_ + fwd_bytes + inv_bytes + digits_bytes, geom.limbs.data(),
                        geom.limbs.size() * sizeof(WeightedLimb));
            check(
                cudaMemcpyAsync(dev_tables, pinned_host_, init_bytes, cudaMemcpyHostToDevice, aux_stream_.value));
            check(cudaEventRecord(io_done_.value, aux_stream_.value));
            check(cudaEventSynchronize(io_done_.value));
            on_aux_ = true;

            tables_ = {dev_fwd,
                       dev_inv,
                       twiddles_->forward_twiddle.data,
                       twiddles_->inverse_twiddle.data,
                       twiddles_->forward_cubic.data,
                       twiddles_->inverse_cubic.data,
                       dev_digits,
                       layout::WeightedLimbSource{nullptr, nullptr, dev_digits, dev_limbs, geom.wraps},
                       width_,
                       log_width_};
        } catch (...) {
            release_resources();
            throw;
        }
    }

    ~Crt32Lane() {
        if (!on_aux_ && dispatcher_) {
            try {
                std::lock_guard<std::mutex> sl(dispatcher_->stream_mutex());
                if (cudaEventRecord(main_done_.value, dispatcher_->stream()) == cudaSuccess)
                    cudaStreamWaitEvent(aux_stream_.value, main_done_.value, 0);
            } catch (...) {}
        }
        cudaStreamSynchronize(aux_stream_.value);
        release_resources();
    }

    Crt32Lane(const Crt32Lane&) = delete;

  private:
    void release_resources() noexcept {
        for (unsigned i = 0; i < aux_ring_slots; ++i) {
            if (aux_done_ring_[i]) {
                cudaEventDestroy(aux_done_ring_[i]);
                aux_done_ring_[i] = nullptr;
            }
            if (aux_dev_ring_[i]) {
                cudaFree(aux_dev_ring_[i]);
                aux_dev_ring_[i] = nullptr;
            }
            if (aux_host_ring_[i]) {
                cudaFreeHost(aux_host_ring_[i]);
                aux_host_ring_[i] = nullptr;
            }
        }
        if (window_spectra_) {
            cudaFree(window_spectra_);
            window_spectra_ = nullptr;
        }
        if (pinned_host_) {
            cudaFreeHost(pinned_host_);
            pinned_host_ = nullptr;
        }
        if (slab_) {
            cudaFree(slab_);
            slab_ = nullptr;
        }
    }

  public:
    size_t owned_bytes() const { return owned_bytes_; }

    cudaStream_t stream() const { return dispatcher_->stream(); }

    const std::shared_ptr<BatchDispatcher<F>>& dispatcher() const { return dispatcher_; }

    uint32_t* slot(unsigned index) const { return state_ + size_t(index) * shape_.words; }

    void upload(unsigned index, const std::vector<uint32_t>& host) const {
        enter_aux();
        const size_t bytes = host.size() * sizeof(uint32_t);
        check(cudaEventSynchronize(io_done_.value));
        std::memcpy(pinned_host_, host.data(), bytes);
        check(cudaMemcpyAsync(slot(index), pinned_host_, bytes, cudaMemcpyHostToDevice, aux_stream_.value));
        check(cudaEventRecord(io_done_.value, aux_stream_.value));
    }

    std::vector<uint32_t> download(unsigned index) const {
        enter_aux();
        const size_t bytes = size_t(shape_.words) * sizeof(uint32_t);
        check(cudaMemcpyAsync(pinned_host_, slot(index), bytes, cudaMemcpyDeviceToHost, aux_stream_.value));
        check(cudaEventRecord(io_done_.value, aux_stream_.value));
        check(cudaEventSynchronize(io_done_.value));
        std::vector<uint32_t> out(shape_.words);
        std::memcpy(out.data(), pinned_host_, bytes);
        return out;
    }

    void copy(unsigned dest, unsigned src) const {
        if (dest != src) {
            enter_aux();
            check(cudaMemcpyAsync(slot(dest), slot(src), size_t(shape_.words) * sizeof(uint32_t),
                                  cudaMemcpyDeviceToDevice, aux_stream_.value));
        }
    }

    void steps_chunk_aux(const pm1_detail::ChunkBits& chunk, bool fuse_mul_product = false) const {
        enter_aux();
        const unsigned s = aux_slot_;
        aux_slot_ = (aux_slot_ + 1) % aux_ring_slots;
        if (cudaEventQuery(aux_done_ring_[s]) == cudaErrorNotReady)
            check(cudaEventSynchronize(aux_done_ring_[s]));
        LaneStepDesc<F> desc{};
        desc.state = slot(pm1_detail::Current);
        desc.product = fuse_mul_product ? slot(pm1_detail::Product) : nullptr;
        desc.scratch = scratch_spectrum_;
        desc.shape = shape_;
        desc.tables = tables_;
        std::memcpy(desc.bits, chunk.words, sizeof(chunk.words));
        desc.width = chunk.count;
        *aux_host_ring_[s] = desc;
        check(cudaMemcpyAsync(aux_dev_ring_[s], aux_host_ring_[s], sizeof(LaneStepDesc<F>), cudaMemcpyHostToDevice,
                              aux_stream_.value));
        if (cubic_)
            launch_steps_batch<F, true>(aux_stream_.value, aux_dev_ring_[s], 1, shape_.length, shape_.words, smem_,
                                        dispatcher_->sm_count(), dispatcher_->smem_per_sm(), fuse_mul_product);
        else
            launch_steps_batch<F, false>(aux_stream_.value, aux_dev_ring_[s], 1, shape_.length, shape_.words,
                                         smem_, dispatcher_->sm_count(), dispatcher_->smem_per_sm(), fuse_mul_product);
        check(cudaEventRecord(aux_done_ring_[s], aux_stream_.value));
    }

    void steps_chunk(const pm1_detail::ChunkBits& chunk, bool fuse_mul_product) const {
        enter_main();
        LaneStepDesc<F> desc{};
        desc.state = slot(pm1_detail::Current);
        desc.product = fuse_mul_product ? slot(pm1_detail::Product) : nullptr;
        desc.scratch = scratch_spectrum_;
        desc.shape = shape_;
        desc.tables = tables_;
        std::memcpy(desc.bits, chunk.words, sizeof(chunk.words));
        desc.width = chunk.count;
        dispatcher_->submit_step(desc, smem_);
    }

    void steps(unsigned pattern, unsigned width) const {
        const auto chunk = pm1_detail::pack_chunk_bits(width, [&](unsigned i) { return (pattern >> i) & 1u; });
        steps_chunk(chunk, false);
    }

    void multiply(unsigned dest, unsigned left, unsigned right) const {
        enter_aux();
        if (cubic_)
            configure_and_launch_mul<F, true>(aux_stream_.value, slot(dest), slot(left), slot(right),
                                              scratch_spectrum_, shape_, tables_, smem_);
        else
            configure_and_launch_mul<F, false>(aux_stream_.value, slot(dest), slot(left), slot(right),
                                               scratch_spectrum_, shape_, tables_, smem_);
    }

    // Precompute odd-power NTT spectra base^1, base^3, ..., base^(2^w - 1) in device memory.
    void prepare_window_spectra(unsigned window_bits) {
        enter_aux();
        if (window_spectra_) {
            cudaFree(window_spectra_);
            window_spectra_ = nullptr;
            window_table_size_ = 0;
        }
        const unsigned table_size = 1u << (window_bits - 1);
        const size_t bytes = size_t(table_size) * size_t(shape_.length) * sizeof(V);
        const auto err = cudaMalloc(&window_spectra_, bytes);
        if (err == cudaErrorMemoryAllocation)
            throw BudgetError("P-1 CRT32 window table allocation failed");
        check(err);
        window_table_size_ = table_size;

        auto forward_slot = [&](unsigned idx, unsigned src_slot) {
            V* dst = window_spectra_ + size_t(idx) * shape_.length;
            if (cubic_)
                configure_and_launch_forward<F, true>(aux_stream_.value, dst, slot(src_slot), shape_, tables_,
                                                      smem_);
            else
                configure_and_launch_forward<F, false>(aux_stream_.value, dst, slot(src_slot), shape_, tables_,
                                                       smem_);
        };

        // T[0] = PowerBase; Scratch = PowerBase^2; BlockEnd holds running T[k] = T[k-1] * base^2.
        copy(pm1_detail::BlockEnd, pm1_detail::PowerBase);
        forward_slot(0, pm1_detail::BlockEnd);
        if (table_size > 1) {
            multiply(pm1_detail::Scratch, pm1_detail::PowerBase, pm1_detail::PowerBase);
            for (unsigned k = 1; k < table_size; ++k) {
                multiply(pm1_detail::BlockEnd, pm1_detail::BlockEnd, pm1_detail::Scratch);
                forward_slot(k, pm1_detail::BlockEnd);
            }
        }
    }

    void window_ops_chunk_aux(const WindowOp* ops, unsigned count, bool has_product_op = false) const {
        if (!count)
            return;
        enter_aux();
        const unsigned s = aux_slot_;
        aux_slot_ = (aux_slot_ + 1) % aux_ring_slots;
        if (cudaEventQuery(aux_done_ring_[s]) == cudaErrorNotReady)
            check(cudaEventSynchronize(aux_done_ring_[s]));
        LaneStepDesc<F> desc{};
        desc.state = slot(pm1_detail::Current);
        desc.product = has_product_op ? slot(pm1_detail::Product) : nullptr;
        desc.scratch = scratch_spectrum_;
        desc.window_spectra = window_spectra_;
        desc.shape = shape_;
        desc.tables = tables_;
        std::memcpy(desc.window_ops, ops, count * sizeof(WindowOp));
        desc.width = count;
        *aux_host_ring_[s] = desc;
        check(cudaMemcpyAsync(aux_dev_ring_[s], aux_host_ring_[s], sizeof(LaneStepDesc<F>), cudaMemcpyHostToDevice,
                              aux_stream_.value));
        if (cubic_)
            launch_steps_batch<F, true>(aux_stream_.value, aux_dev_ring_[s], 1, shape_.length, shape_.words, smem_,
                                        dispatcher_->sm_count(), dispatcher_->smem_per_sm(), has_product_op, true);
        else
            launch_steps_batch<F, false>(aux_stream_.value, aux_dev_ring_[s], 1, shape_.length, shape_.words,
                                         smem_, dispatcher_->sm_count(), dispatcher_->smem_per_sm(), has_product_op,
                                         true);
        check(cudaEventRecord(aux_done_ring_[s], aux_stream_.value));
    }

    void window_ops_chunk(const WindowOp* ops, unsigned count, bool fuse_mul_product = false) const {
        if (!count)
            return;
        enter_main();
        LaneStepDesc<F> desc{};
        desc.state = slot(pm1_detail::Current);
        desc.product = fuse_mul_product ? slot(pm1_detail::Product) : nullptr;
        desc.scratch = scratch_spectrum_;
        desc.window_spectra = window_spectra_;
        desc.shape = shape_;
        desc.tables = tables_;
        std::memcpy(desc.window_ops, ops, count * sizeof(WindowOp));
        desc.width = count;
        dispatcher_->submit_step(desc, smem_);
    }
};

Plan describe_plan(unsigned type, unsigned p, unsigned length, unsigned bpw, unsigned window) {
    const bool cubic = length % 3 == 0;
    const unsigned width = cubic ? length / 3 : length;
    const unsigned log_width = ecm_stage1::stage1_ntt_length_log(width);
    Plan plan{};
    plan.length = plan.digits = length;
    plan.bpw = (p + length - 1) / length;
    plan.tile = log_width;
    plan.outer_max = 0;
    plan.window = window;
    plan.tile_threads = block_threads;
    plan.inverse_tile_threads = block_threads;
    plan.tile_smem_bytes = unsigned(required_smem_bytes(p, length));
    plan.inverse_tile_smem_bytes = plan.tile_smem_bytes;
    plan.passes = 1;
    plan.warp_tail = false;
    plan.weighted = true;
    plan.source = "crt32";
    plan.forward = plan.inverse = (cubic ? "3x" : "") + std::to_string(log_width);
    plan.edwards_crt_type = type;
    plan.pm1_type = type;
    plan.max_exp = pm1_crt32_max_exp(type, length, bpw);
    plan.field_modulus = ecm_stage1::edwards_crt_modulus(type);
    return plan;
}

size_t estimate_owned_bytes(unsigned p, unsigned length) {
    const unsigned words = (p + 31) / 32;
    return align256(size_t(words) * pm1_detail::SlotCount * sizeof(uint32_t)) +
           align256(size_t(length) * sizeof(uint2)) * 3 + align256(size_t(length) * sizeof(WeightedDigit)) +
           align256(size_t(words) * sizeof(WeightedLimb));
}

template <class F>
Run run_probe_impl(int device, unsigned type, unsigned p, unsigned length,
                   const ecm_stage1::Stage1NttOptions& options, Plan& plan, const Pm1Probe& probe) {
    const unsigned window =
        options.window > 0 ? std::min(unsigned(options.window), default_fused_window) : default_fused_window;
    plan = describe_plan(type, p, length, options.bpw, window);
    Run result{};
    result.length = length;
    result.digit_bits = plan.bpw;
    result.passes = 1;
    result.tile = plan.tile;
    result.owned_bytes = estimate_owned_bytes(p, length);
    if (!probe)
        return result;

    check(cudaSetDevice(device));
    const auto geom = weighted_tables(p, length, 1);
    Crt32Lane<F> lane(device, p, length, geom);
    result.owned_bytes = lane.owned_bytes();

    std::vector<uint32_t> initial((p + 31) / 32);
    uint32_t word = 0x85ebca6bu;
    for (auto& limb : initial) {
        word ^= word << 13;
        word ^= word >> 17;
        word ^= word << 5;
        limb = word;
    }
    if (p % 32)
        initial.back() &= (1u << (p % 32)) - 1;
    initial.front() &= ~2u;

    const unsigned check_bits = std::min(window, 4u);
    const unsigned power = 1u << check_bits;
    lane.upload(pm1_detail::Current, initial);
    lane.steps(power - 1, check_bits);
    const auto got = lane.download(pm1_detail::Current);
    ecm_edwards::Integer expected, modulus, actual;
    mpz_import(expected.v, initial.size(), -1, 4, 0, 0, initial.data());
    mpz_setbit(modulus.v, p);
    mpz_sub_ui(modulus.v, modulus.v, 1);
    mpz_powm_ui(expected.v, expected.v, power, modulus.v);
    for (unsigned i = 1; i < power; ++i)
        mpz_mul_ui(expected.v, expected.v, 3);
    mpz_mod(expected.v, expected.v, modulus.v);
    mpz_import(actual.v, got.size(), -1, 4, 0, 0, got.data());
    if (mpz_cmp(actual.v, expected.v) != 0)
        throw std::runtime_error("P-1 CRT32 tune residue mismatch");

    lane.upload(pm1_detail::Current, initial);
    {
        SteppingGuard<F> guard(lane.dispatcher());
        probe(lane.stream(), [&](unsigned pattern, unsigned bits, Pm1Boundary) { lane.steps(pattern, bits); });
    }
    check(cudaStreamSynchronize(lane.stream()));
    return result;
}

template <class F>
Pm1Crt32BatchSample run_probe_batch_impl(int device, unsigned type, unsigned p, unsigned length,
                                         const ecm_stage1::Stage1NttOptions& options, unsigned batch,
                                         unsigned repeats, unsigned target_ms,
                                         const std::vector<uint8_t>& exponent_bits) {
    using V = typename F::value;
    if (!batch || batch > max_batch_lanes)
        throw std::invalid_argument("invalid P-1 CRT32 probe batch size");
    const unsigned window =
        options.window > 0 ? std::min(unsigned(options.window), max_chunk_bits) : default_fused_window;
    Pm1Crt32BatchSample out{};
    out.plan = describe_plan(type, p, length, options.bpw, window);

    check(cudaSetDevice(device));
    size_t initial_free = 0, total = 0;
    check(cudaMemGetInfo(&initial_free, &total));

    const layout::Shape shape{p, (p + 31) / 32, 1, length, (p + length - 1) / length, length};
    const bool cubic = length % 3 == 0;
    const unsigned width = cubic ? length / 3 : length;
    const unsigned log_width = ecm_stage1::stage1_ntt_length_log(width);
    const size_t smem = required_smem_bytes(p, length);

    const auto geom = weighted_tables(p, length, 1);
    std::vector<V> fwd_w, inv_w;
    fwd_w.reserve(length);
    inv_w.reserve(length);
    kernels::weighted_pair_weights<F>(shape, geom, fwd_w, inv_w);

    auto twiddles = SharedTwiddles<F>::get(device, width, cubic);
    Buffer<V> forward_weight(fwd_w), inverse_weight(inv_w);
    Buffer<WeightedDigit> digits(geom.digits);
    Buffer<WeightedLimb> limbs(geom.limbs);
    Buffer<uint32_t> states(size_t(batch) * shape.words);
    Stream stream;

    kernels::Tables<F> tables{forward_weight.data,
                              inverse_weight.data,
                              twiddles->forward_twiddle.data,
                              twiddles->inverse_twiddle.data,
                              twiddles->forward_cubic.data,
                              twiddles->inverse_cubic.data,
                              digits.data,
                              layout::WeightedLimbSource{nullptr, nullptr, digits.data, limbs.data, geom.wraps},
                              width,
                              log_width};

    std::vector<uint32_t> initial(size_t(batch) * shape.words);
    for (unsigned lane = 0; lane < batch; ++lane) {
        uint32_t word = 0x85ebca6bu ^ (0x9e3779b9u * lane);
        auto* dst = initial.data() + size_t(lane) * shape.words;
        for (unsigned i = 0; i < shape.words; ++i) {
            word ^= word << 13;
            word ^= word >> 17;
            word ^= word << 5;
            dst[i] = word;
        }
        if (p % 32)
            dst[shape.words - 1] &= (1u << (p % 32)) - 1;
        dst[0] &= ~2u;
    }
    check(cudaMemcpyAsync(states.data, initial.data(), initial.size() * sizeof(uint32_t), cudaMemcpyHostToDevice,
                          stream.value));

    LaneStepDesc<F>* host_ring[ring_slots]{};
    LaneStepDesc<F>* dev_ring[ring_slots]{};
    cudaEvent_t done_ring[ring_slots]{};

    struct RingCleanup {
        LaneStepDesc<F>** host;
        LaneStepDesc<F>** dev;
        cudaEvent_t* done;

        ~RingCleanup() {
            for (unsigned i = 0; i < ring_slots; ++i) {
                if (done[i])
                    cudaEventDestroy(done[i]);
                if (dev[i])
                    cudaFree(dev[i]);
                if (host[i])
                    cudaFreeHost(host[i]);
            }
        }
    } ring_guard{host_ring, dev_ring, done_ring};

    for (unsigned i = 0; i < ring_slots; ++i) {
        check(cudaMallocHost(&host_ring[i], size_t(batch) * sizeof(LaneStepDesc<F>)));
        check(cudaMalloc(&dev_ring[i], size_t(batch) * sizeof(LaneStepDesc<F>)));
        check(cudaEventCreateWithFlags(&done_ring[i], cudaEventDisableTiming));
    }

    const int sm_count = device_sm_count(device);
    const int smem_per_sm = device_smem_per_sm(device);
    unsigned ring_idx = 0;
    const auto launch_descs = [&](unsigned count) {
        const unsigned s = ring_idx;
        ring_idx = (ring_idx + 1) % ring_slots;
        if (cudaEventQuery(done_ring[s]) == cudaErrorNotReady)
            check(cudaEventSynchronize(done_ring[s]));
        check(cudaMemcpyAsync(dev_ring[s], host_ring[s], size_t(count) * sizeof(LaneStepDesc<F>),
                              cudaMemcpyHostToDevice, stream.value));
        if (cubic)
            launch_steps_batch<F, true>(stream.value, dev_ring[s], count, length, shape.words, smem, sm_count,
                                        smem_per_sm);
        else
            launch_steps_batch<F, false>(stream.value, dev_ring[s], count, length, shape.words, smem, sm_count,
                                         smem_per_sm);
        check(cudaEventRecord(done_ring[s], stream.value));
    };

    // Verify lane 0 once against GMP (x -> 3^15 * x^16 mod 2^p - 1).
    {
        const unsigned check_bits = std::min(window, 4u);
        const unsigned power = 1u << check_bits;
        LaneStepDesc<F> desc{};
        desc.state = states.data;
        desc.shape = shape;
        desc.tables = tables;
        const auto cb = pm1_detail::pack_chunk_bits(check_bits, [](unsigned) { return 1u; });
        std::memcpy(desc.bits, cb.words, sizeof(cb.words));
        desc.width = check_bits;
        host_ring[0][0] = desc;
        launch_descs(1);
        std::vector<uint32_t> got(shape.words);
        check(cudaMemcpyAsync(got.data(), states.data, shape.words * sizeof(uint32_t), cudaMemcpyDeviceToHost,
                              stream.value));
        check(cudaStreamSynchronize(stream.value));
        ecm_edwards::Integer expected, modulus, actual;
        mpz_import(expected.v, shape.words, -1, 4, 0, 0, initial.data());
        mpz_setbit(modulus.v, p);
        mpz_sub_ui(modulus.v, modulus.v, 1);
        mpz_powm_ui(expected.v, expected.v, power, modulus.v);
        for (unsigned i = 1; i < power; ++i)
            mpz_mul_ui(expected.v, expected.v, 3);
        mpz_mod(expected.v, expected.v, modulus.v);
        mpz_import(actual.v, got.size(), -1, 4, 0, 0, got.data());
        if (mpz_cmp(actual.v, expected.v) != 0)
            throw std::runtime_error("P-1 CRT32 tune residue mismatch");
        check(cudaMemcpyAsync(states.data, initial.data(), shape.words * sizeof(uint32_t), cudaMemcpyHostToDevice,
                              stream.value));
    }

    std::vector<size_t> cursors(batch);
    for (unsigned lane = 0; lane < batch; ++lane)
        cursors[lane] = size_t(lane) * exponent_bits.size() / batch;

    const unsigned chunk_bits = select_chunk_bits(length);
    const auto run_steps = [&](unsigned total_steps) {
        unsigned remaining = total_steps;
        while (remaining) {
            const unsigned step_w = std::min(remaining, chunk_bits);
            const unsigned s = ring_idx;
            ring_idx = (ring_idx + 1) % ring_slots;
            if (cudaEventQuery(done_ring[s]) == cudaErrorNotReady)
                check(cudaEventSynchronize(done_ring[s]));
            for (unsigned lane = 0; lane < batch; ++lane) {
                LaneStepDesc<F> desc{};
                desc.state = states.data + size_t(lane) * shape.words;
                desc.shape = shape;
                desc.tables = tables;
                desc.width = step_w;
                size_t cur = cursors[lane];
                for (unsigned i = 0; i < step_w; ++i) {
                    if (exponent_bits[cur])
                        desc.bits[i >> 5] |= (1u << (i & 31));
                    if (++cur == exponent_bits.size())
                        cur = 0;
                }
                cursors[lane] = cur;
                host_ring[s][lane] = desc;
            }
            check(cudaMemcpyAsync(dev_ring[s], host_ring[s], size_t(batch) * sizeof(LaneStepDesc<F>),
                                  cudaMemcpyHostToDevice, stream.value));
            if (cubic)
                launch_steps_batch<F, true>(stream.value, dev_ring[s], batch, length, shape.words, smem, sm_count,
                                            smem_per_sm);
            else
                launch_steps_batch<F, false>(stream.value, dev_ring[s], batch, length, shape.words, smem, sm_count,
                                             smem_per_sm);
            check(cudaEventRecord(done_ring[s], stream.value));
            remaining -= step_w;
        }
    };

    run_steps(std::min(window, 32u));
    check(cudaStreamSynchronize(stream.value));

    size_t after_free = 0;
    check(cudaMemGetInfo(&after_free, &total));
    out.owned_bytes = size_t(batch) * estimate_owned_bytes(p, length);
    out.peak_bytes = initial_free > after_free ? initial_free - after_free : out.owned_bytes;

    Event start_ev(cudaEventDefault), end_ev(cudaEventDefault);
    unsigned steps = std::min(window, 32u);
    unsigned refinements = 0;
    for (unsigned group = 0;; ++group) {
        check(cudaEventRecord(start_ev.value, stream.value));
        run_steps(steps);
        check(cudaEventRecord(end_ev.value, stream.value));
        check(cudaEventSynchronize(end_ev.value));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start_ev.value, end_ev.value));
        if (!(ms > 0))
            throw std::runtime_error("invalid P-1 CRT32 device timing");
        const auto calibrate = [&](double duration) {
            steps = unsigned(std::clamp(std::ceil(steps * double(target_ms) / duration), 1., double(UINT32_MAX)));
        };
        if (!group) {
            calibrate(ms);
            continue;
        }
        out.times_ms.push_back(ms);
        if (out.times_ms.size() == std::min(3u, repeats) && refinements < 2 && steps < UINT32_MAX) {
            auto sorted = out.times_ms;
            std::sort(sorted.begin(), sorted.end());
            const double median = 0.5 * (sorted[(sorted.size() - 1) / 2] + sorted[sorted.size() / 2]);
            if (median < 0.9 * target_ms) {
                ++refinements;
                calibrate(median);
                out.times_ms.clear();
                continue;
            }
        }
        if (out.times_ms.size() == repeats)
            break;
    }
    out.steps = steps;
    return out;
}

template <class F>
Pm1Progress
run_stage1_impl(int device, unsigned type, unsigned p, unsigned length, const std::vector<uint32_t>& exponent,
                Pm1Progress start, const ecm_stage1::Stage1NttOptions& options,
                const std::function<bool(const Pm1Progress&)>& verified,
                const std::vector<uint32_t>* extension_base, const std::function<void(const Plan&)>& ready) {
    using namespace pm1_detail;
    const auto bits = exponent_bits(exponent);
    const unsigned words = (p + 31) / 32;
    if (!start.k || start.k > bits || start.residue.size() != words ||
        (extension_base && extension_base->size() != words) ||
        std::none_of(start.residue.begin(), start.residue.end(), [](uint32_t w) { return w != 0; }))
        throw std::invalid_argument("invalid P-1 CRT32 Stage1 checkpoint");

    check(cudaSetDevice(device));
    const auto geom = weighted_tables(p, length, 1);
    Crt32Lane<F> lane(device, p, length, geom);
    auto base = extension_base ? *extension_base : std::vector<uint32_t>(words);
    if (!extension_base)
        base.front() = 3;
    lane.upload(PowerBase, base);
    lane.upload(Current, start.residue);
    const unsigned window =
        extension_base
            ? 1u
            : (options.window > 0 ? std::min(unsigned(options.window), max_chunk_bits) : default_fused_window);
    if (ready)
        ready(describe_plan(type, p, length, options.bpw, window));

    const auto on_verified = [&](const Pm1Progress& block) {
        lane.dispatcher()->leave_stepping();
        bool keep = true;
        try {
            keep = !verified || verified(block);
        } catch (...) {
            lane.dispatcher()->enter_stepping();
            throw;
        }
        lane.dispatcher()->enter_stepping();
        return keep;
    };
    const auto on_read = [&](Slot src) {
        lane.dispatcher()->leave_stepping();
        auto out = lane.download(src);
        lane.dispatcher()->enter_stepping();
        return out;
    };

    // Shared Gerbicz verify / main-stepping state controller for both Stage 0 and Stage 1.
    struct VerifyStepController {
        std::shared_ptr<BatchDispatcher<F>> disp;
        RegisteredLaneGuard<F> reg_guard;
        bool in_verify = true;
        bool stepping = false;

        explicit VerifyStepController(std::shared_ptr<BatchDispatcher<F>> d)
            : disp(std::move(d)), reg_guard(disp) {}

        void enter_step() {
            if (!stepping) {
                disp->enter_stepping();
                stepping = true;
            }
        }

        void leave_step() {
            if (stepping) {
                disp->leave_stepping();
                stepping = false;
            }
        }

        void on_copy(Slot dest, Slot src) {
            if (dest == BlockEnd && src == Current) {
                leave_step();
                in_verify = true;
            }
        }

        void after_copy(Slot dest, Slot src) {
            if (dest == Product && src == Current)
                in_verify = false;
        }

        ~VerifyStepController() { leave_step(); }
    };

    if (extension_base) {
        unsigned ext_w = 6u;
        if (options.pm1_extension_window_bits == 1) {
            ext_w = 1u;
        } else if (options.pm1_extension_window_bits >= 2) {
            ext_w = std::min(options.pm1_extension_window_bits, 8u);
        } else {
            // Auto-select w=7 when the precomputed odd-power spectra for the active batch fit
            // comfortably inside 75% of the GPU's L2 cache; otherwise stay at w=6.
            int l2_bytes = 0;
            if (cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device) == cudaSuccess && l2_bytes > 0) {
                const size_t lanes_est = std::max<size_t>(1, options.max_batch ? options.max_batch : 1);
                const size_t w7_bytes = lanes_est * 64ull * size_t(length) * sizeof(typename F::value);
                if (w7_bytes * 4ull <= size_t(l2_bytes) * 3ull)
                    ext_w = 7u;
            }
        }
        if (ext_w >= 2) {
            lane.prepare_window_spectra(ext_w);
            VerifyStepController ctrl(lane.dispatcher());

            // Exact NTT-cost budget mode (configurable via [stage1] pm1_stage1_cost_budget;
            // optional ECM_PM1_S1_BUDGET / ECM_PM1_S1_ALPHA overrides for tuning experiments).
            const char* env_budget = std::getenv("ECM_PM1_S1_BUDGET");
            const bool use_cost_budget =
                (env_budget && *env_budget) ? (std::strcmp(env_budget, "0") != 0) : options.pm1_stage1_cost_budget;
            const char* env_alpha = std::getenv("ECM_PM1_S1_ALPHA");
            // Cost weights in units of 1/16 NTT (256 NTTs = 4096 units); alpha = 0.90 empirically
            // minimizes mixed Stage 0/Stage 1 and all-Stage 1 tail latency with 128-bit __ldg loads.
            unsigned mul_cost_16 = 14u;
            if (env_alpha && *env_alpha) {
                const double a = std::atof(env_alpha);
                if (a >= 0.25 && a <= 4.0)
                    mul_cost_16 = unsigned(std::lround(a * 16.0));
            }
            constexpr unsigned prod_cost_16 = 28u; // ~1.75 NTTs for Product = Product * Current
            const unsigned chunk_bits = select_chunk_bits(length);
            const unsigned launch_budget_16 = chunk_bits * 16u;

            std::array<WindowOp, max_window_ops> op_buf{};
            unsigned op_count = 0;
            unsigned chunk_cost_16 = 0;
            unsigned pending_sq = 0;
            bool batch_has_product = false;

            const auto dispatch_ops = [&]() {
                if (!op_count)
                    return;
                if (ctrl.in_verify) {
                    lane.window_ops_chunk_aux(op_buf.data(), op_count, batch_has_product);
                } else {
                    ctrl.enter_step();
                    lane.window_ops_chunk(op_buf.data(), op_count, batch_has_product);
                }
                op_count = 0;
                chunk_cost_16 = 0;
                batch_has_product = false;
            };
            const auto push_op = [&](unsigned sq, int8_t tidx) {
                const unsigned op_tail_cost =
                    (tidx >= 0) ? mul_cost_16 : (tidx == kWindowOpMulProduct ? prod_cost_16 : 0u);
                if (use_cost_budget && !ctrl.in_verify) {
                    // Split long squaring runs across exact 256-NTT launch boundaries so every
                    // Stage 1 launch matches Stage 0's 256-NTT duration within < 1 NTT.
                    while (sq > 0) {
                        const unsigned avail_16 =
                            (chunk_cost_16 < launch_budget_16) ? (launch_budget_16 - chunk_cost_16) : 0u;
                        const unsigned max_sq_fit = std::min(255u, avail_16 / 16u);
                        if (op_count >= max_window_ops || (max_sq_fit == 0 && op_count > 0)) {
                            dispatch_ops();
                            continue;
                        }
                        if (sq <= max_sq_fit) {
                            if (op_tail_cost && chunk_cost_16 + sq * 16u + op_tail_cost > launch_budget_16 + 8u &&
                                (op_count > 0 || sq > 0)) {
                                if (sq > 0) {
                                    op_buf[op_count++] = WindowOp{uint8_t(sq), kWindowOpNone};
                                    chunk_cost_16 += sq * 16u;
                                    sq = 0;
                                }
                                dispatch_ops();
                                break;
                            }
                            op_buf[op_count++] = WindowOp{uint8_t(sq), tidx};
                            chunk_cost_16 += sq * 16u + op_tail_cost;
                            if (tidx == kWindowOpMulProduct)
                                batch_has_product = true;
                            sq = 0;
                            if (op_count >= max_window_ops || chunk_cost_16 >= launch_budget_16)
                                dispatch_ops();
                            return;
                        }
                        const unsigned take = std::max(1u, max_sq_fit);
                        op_buf[op_count++] = WindowOp{uint8_t(take), kWindowOpNone};
                        chunk_cost_16 += take * 16u;
                        sq -= take;
                        dispatch_ops();
                    }
                    if (tidx != kWindowOpNone) {
                        if (op_count >= max_window_ops)
                            dispatch_ops();
                        op_buf[op_count++] = WindowOp{0u, tidx};
                        chunk_cost_16 += op_tail_cost;
                        if (tidx == kWindowOpMulProduct)
                            batch_has_product = true;
                        if (op_count >= max_window_ops || chunk_cost_16 >= launch_budget_16)
                            dispatch_ops();
                    }
                    return;
                }
                while (sq > 255u) {
                    if (op_count >= max_window_ops)
                        dispatch_ops();
                    op_buf[op_count++] = WindowOp{255u, kWindowOpNone};
                    chunk_cost_16 += 255u * 16u;
                    sq -= 255u;
                    dispatch_ops();
                }
                if (op_count >= max_window_ops)
                    dispatch_ops();
                op_buf[op_count++] = WindowOp{uint8_t(sq), tidx};
                chunk_cost_16 += sq * 16u + op_tail_cost;
                if (tidx == kWindowOpMulProduct)
                    batch_has_product = true;
                if (op_count >= max_window_ops || chunk_cost_16 >= launch_budget_16 * 2u)
                    dispatch_ops();
            };
            const auto flush_all = [&]() {
                if (pending_sq) {
                    push_op(pending_sq, kWindowOpNone);
                    pending_sq = 0;
                }
                dispatch_ops();
            };

            // In budget mode, keep full chunk_bits Gerbicz sub-chunks because
            // Product = Product * Current is inlined into WindowOp without forcing a launch split.
            const unsigned s1_chunk_len =
                use_cost_budget ? chunk_bits : std::max(64u, (chunk_bits * (ext_w + 1u)) / (ext_w + 2u));

            replay_windowed(
                exponent, start, verified, ext_w,
                [&](unsigned m) {
                    pending_sq += m;
                    if (pending_sq >= target_window_chunk_squares) {
                        push_op(pending_sq, kWindowOpNone);
                        pending_sq = 0;
                    }
                },
                [&](unsigned idx) {
                    push_op(pending_sq, int8_t(idx));
                    pending_sq = 0;
                },
                [&](Slot dest, Slot src) {
                    flush_all();
                    ctrl.on_copy(dest, src);
                    lane.copy(dest, src);
                    ctrl.after_copy(dest, src);
                },
                [&](Slot dest, Slot a, Slot b) {
                    if (!ctrl.in_verify && dest == Product && a == Product && b == Current) {
                        push_op(pending_sq, kWindowOpMulProduct);
                        pending_sq = 0;
                        if (!use_cost_budget)
                            dispatch_ops();
                        return;
                    }
                    flush_all();
                    lane.multiply(dest, a, b);
                },
                [&](Slot src) {
                    flush_all();
                    return lane.download(src);
                },
                [&](const auto& residue) {
                    pending_sq = 0;
                    op_count = 0;
                    chunk_cost_16 = 0;
                    batch_has_product = false;
                    lane.upload(Current, residue);
                },
                s1_chunk_len);
            flush_all();
        } else {
            RegisteredLaneGuard<F> reg_guard(lane.dispatcher());
            SteppingGuard<F> guard(lane.dispatcher());
            replay(
                exponent, start, on_verified, 1u,
                [&](unsigned pattern, unsigned width, Pm1Boundary) {
                    while (width) {
                        lane.steps(0u, 1u);
                        if ((pattern >> --width) & 1u)
                            lane.multiply(Current, Current, PowerBase);
                    }
                },
                [&](Slot dest, Slot src) { lane.copy(dest, src); },
                [&](Slot dest, Slot a, Slot b) { lane.multiply(dest, a, b); }, on_read,
                [&](const auto& residue) { lane.upload(Current, residue); });
        }
    } else {
        VerifyStepController ctrl(lane.dispatcher());
        const unsigned chunk_bits = select_chunk_bits(length);
        replay_chunks(
            exponent, start, verified,
            [&](const ChunkBits& chunk, bool fuse_mul_product) {
                if (ctrl.in_verify) {
                    lane.steps_chunk_aux(chunk, false);
                } else {
                    ctrl.enter_step();
                    lane.steps_chunk(chunk, fuse_mul_product);
                }
            },
            [&](Slot dest, Slot src) {
                ctrl.on_copy(dest, src);
                lane.copy(dest, src);
                ctrl.after_copy(dest, src);
            },
            [&](Slot dest, Slot a, Slot b) { lane.multiply(dest, a, b); },
            [&](Slot src) { return lane.download(src); },
            [&](const auto& residue) { lane.upload(Current, residue); }, chunk_bits);
    }
    return start;
}

} // namespace

unsigned pm1_crt32_max_exp(unsigned type, unsigned length, unsigned bpw) {
    if (!is_pm1_crt32_type(type))
        return 0;
    const auto& table = type == 21 ? pm1_crt32_max_table<21>() : pm1_crt32_max_table<20>();
    const unsigned cap = bpw ? std::min(bpw, 31u) : 31u;
    unsigned best = 0;
    for (size_t i = 0; i < std::size(pm1_crt32_lengths); ++i) {
        const unsigned n = pm1_crt32_lengths[i];
        if (length && length != n)
            continue;
        best = std::max(best, std::min(cap * n, table[i]));
    }
    return best;
}

std::vector<unsigned> pm1_crt32_supported_lengths(int device, unsigned type, unsigned p,
                                                  const ecm_stage1::Stage1NttOptions& options) {
    std::vector<unsigned> out;
    if (!is_pm1_crt32_type(type))
        return out;
    const int smem_limit = device_max_optin_smem(device);
    const auto modulus = ecm_stage1::edwards_crt_modulus(type);
    for (const unsigned n : pm1_crt32_lengths) {
        if (options.length && options.length != n)
            continue;
        if (p < n || p > pm1_crt32_max_exp(type, n, options.bpw))
            continue;
        const unsigned bits = (p + n - 1) / n;
        if (bits > 31 || (options.bpw && bits > options.bpw))
            continue;
        if (required_smem_bytes(p, n) > size_t(smem_limit))
            continue;
        if (!ecm_stage1::weighted_coefficient_bound(p, n, modulus))
            continue;
        out.push_back(n);
    }
    return out;
}

unsigned pm1_crt32_wave_unit(int device) {
    return unsigned(device_sm_count(device));
}

unsigned pm1_crt32_length(int device, unsigned type, unsigned p, const ecm_stage1::Stage1NttOptions& options) {
    const auto lengths = pm1_crt32_supported_lengths(device, type, p, options);
    if (!lengths.empty())
        return lengths.front();
    throw std::invalid_argument(
        "no legal P-1 CRT32 NTT length for the requested exponent, device shared memory and digit bound");
}

Run pm1_crt32_probe(int device, unsigned p, const ecm_stage1::Stage1NttOptions& options, Plan& plan,
                    const Pm1Probe& probe) {
    const unsigned type = options.type_pm1;
    const unsigned length = pm1_crt32_length(device, type, p, options);
    if (type == 21)
        return run_probe_impl<kernels::Dual21>(device, type, p, length, options, plan, probe);
    return run_probe_impl<kernels::Dual>(device, type, p, length, options, plan, probe);
}

Pm1Crt32BatchSample pm1_crt32_probe_batch(int device, unsigned p, const ecm_stage1::Stage1NttOptions& options,
                                          unsigned batch, unsigned repeats, unsigned target_ms,
                                          const std::vector<uint8_t>& exponent_bits) {
    const unsigned type = options.type_pm1;
    const unsigned length = pm1_crt32_length(device, type, p, options);
    if (type == 21)
        return run_probe_batch_impl<kernels::Dual21>(device, type, p, length, options, batch, repeats, target_ms,
                                                     exponent_bits);
    return run_probe_batch_impl<kernels::Dual>(device, type, p, length, options, batch, repeats, target_ms,
                                               exponent_bits);
}

Pm1Progress pm1_crt32_stage1(int device, unsigned p, const std::vector<uint32_t>& exponent, Pm1Progress start,
                             const ecm_stage1::Stage1NttOptions& options,
                             const std::function<bool(const Pm1Progress&)>& verified,
                             const std::vector<uint32_t>* extension_base,
                             const std::function<void(const Plan&)>& ready) {
    const unsigned type = options.type_pm1;
    const unsigned length = pm1_crt32_length(device, type, p, options);
    if (type == 21)
        return run_stage1_impl<kernels::Dual21>(device, type, p, length, exponent, std::move(start), options,
                                                verified, extension_base, ready);
    return run_stage1_impl<kernels::Dual>(device, type, p, length, exponent, std::move(start), options, verified,
                                          extension_base, ready);
}

} // namespace ecm_mersenne_ntt
