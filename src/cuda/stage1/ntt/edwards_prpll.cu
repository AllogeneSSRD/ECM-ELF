// SPDX-License-Identifier: GPL-3.0-only
#include "dictionary_roots.h"
#include "device_edwards_map.h"
#include "pm1_prpll.h"
#include "tune.h"
#include "prpll_cache.h"
#include "prpll_plan_runtime.h"
#include "ecm/platform/logging.h"
#include "ecm/stage1/prpll_length.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <set>

namespace ecm_mersenne_ntt {
namespace {
using namespace ecm_prpll;
namespace map = device_edwards_map;
using Clock = std::chrono::steady_clock;
using Word = int64_t;

constexpr unsigned block_size = 256;
// Mixed-radix widths differ by at most one. Keep a 32-bit entry even
// for 8192K words by encoding the predecessor's width as a biased delta.
constexpr unsigned predecessor_bits = 24;
constexpr unsigned predecessor_mask = (1u << predecessor_bits) - 1;
constexpr unsigned width_bits = 6;
constexpr unsigned width_mask = (1u << width_bits) - 1;
constexpr unsigned delta_shift = predecessor_bits + width_bits;
static_assert(ecm_stage1::prpll_max_length - 1 <= predecessor_mask && delta_shift + 2 <= 32);

constexpr uint32_t pack_layout(unsigned prev, unsigned width, unsigned before) {
    return prev | (width << predecessor_bits) | ((before + 1 - width) << delta_shift);
}

__host__ __device__ constexpr unsigned previous_width(uint32_t placement, unsigned width) {
    return width - 1 + (placement >> delta_shift);
}

constexpr auto last_word = ecm_stage1::prpll_max_length - 1;
static_assert((pack_layout(last_word, 54, 53) & predecessor_mask) == last_word);
static_assert(previous_width(pack_layout(last_word, 54, 53), 54) == 53);
static_assert(previous_width(pack_layout(last_word, 31, 32), 31) == 32);

enum Register : unsigned {
    X,
    Y,
    Z,
    XX,
    YY,
    CC,
    Cross,
    E,
    F,
    G,
    H,
    T,
    Sum,
    DD,
    CurveD,
    Qx,
    Qy,
    Qdt,
    Qsum,
    Qz,
    register_count
};

void runtime(cudaError_t rc, const char* operation) {
    if (rc != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(rc));
}

// Split each signed word at its own mixed-radix boundary and add the
// predecessor's small carry, including the wrap from bit p back to bit 0.
// This leaves balanced words plus at most a few units of deferred carry,
// within the replay plan's centered CRT input bound.
__device__ __forceinline__ Word balanced_word(Word value, Word before, unsigned wide, unsigned previous_wide) {
    const Word half = Word{1} << (wide - 1);
    const Word before_half = Word{1} << (previous_wide - 1);
    return ((value + half) & (2 * half - 1)) - half + ((before + before_half) >> previous_wide);
}

__global__ void combine(Word* out, const Word* a, const Word* b, const Word* c, const uint32_t* layout, unsigned n,
                        int b_sign, int c_sign) {
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n)
        return;
    const unsigned placement = layout[at];
    const unsigned previous = placement & predecessor_mask;
    const unsigned wide = (placement >> predecessor_bits) & width_mask;
    const unsigned previous_wide = previous_width(placement, wide);
    const auto value = a[at] + b_sign * b[at] + c_sign * c[at];
    const auto before = a[previous] + b_sign * b[previous] + c_sign * c[previous];
    out[at] = balanced_word(value, before, wide, previous_wide);
}

__global__ void double_sums(Word* e, Word* f, Word* g, Word* h, const Word* xx, const Word* yy, const Word* cc,
                            const Word* cross, const uint32_t* layout, unsigned n) {
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n)
        return;
    const unsigned placement = layout[at];
    const unsigned previous = placement & predecessor_mask;
    const unsigned wide = (placement >> predecessor_bits) & width_mask;
    const unsigned previous_wide = previous_width(placement, wide);
    const Word x = xx[at], y = yy[at], px = xx[previous], py = yy[previous];
    const Word sum = x + y, previous_sum = px + py;
    e[at] = balanced_word(2 * cross[at], 2 * cross[previous], wide, previous_wide);
    f[at] = balanced_word(sum - 2 * cc[at], previous_sum - 2 * cc[previous], wide, previous_wide);
    g[at] = balanced_word(sum, previous_sum, wide, previous_wide);
    h[at] = balanced_word(x - y, px - py, wide, previous_wide);
}

template <class U, unsigned bits> __device__ U mersenne_reduce(U value) {
    constexpr U prime = (U{1} << bits) - 1;
    const U sum = (value & prime) + (value >> bits);
    return (sum & prime) + (sum >> bits);
}

template <class U, unsigned bits>
__device__ void combine_inverse_field(unsigned i, U* cross, const U* xx, U* yy, U* cc, U* h) {
    constexpr U prime = (U{1} << bits) - 1;
    const U x = mersenne_reduce<U, bits>(xx[i]);
    const U y = mersenne_reduce<U, bits>(yy[i]);
    const U z = mersenne_reduce<U, bits>(cc[i]);
    const U xy = mersenne_reduce<U, bits>(cross[i]);
    const U sum = mersenne_reduce<U, bits>(x + y);
    cross[i] = mersenne_reduce<U, bits>(xy + xy);
    cc[i] = mersenne_reduce<U, bits>(sum + prime - mersenne_reduce<U, bits>(z + z));
    yy[i] = sum;
    h[i] = mersenne_reduce<U, bits>(x + prime - y);
}

__global__ void double_inverse_sums(uint32_t* cross, const uint32_t* xx, uint32_t* yy, uint32_t* cc, uint32_t* h,
                                    unsigned words, unsigned field_blocks) {
    const bool wide = blockIdx.x >= field_blocks;
    const unsigned i = (blockIdx.x - (wide ? field_blocks : 0)) * blockDim.x + threadIdx.x;
    if (i >= words)
        return;
    if (wide) {
        combine_inverse_field<uint64_t, 61>(
            i, reinterpret_cast<uint64_t*>(cross + words), reinterpret_cast<const uint64_t*>(xx + words),
            reinterpret_cast<uint64_t*>(yy + words), reinterpret_cast<uint64_t*>(cc + words),
            reinterpret_cast<uint64_t*>(h + words));
    } else {
        combine_inverse_field<uint32_t, 31>(i, cross, xx, yy, cc, h);
    }
}

__global__ void add_sums(Word* e, Word* f, Word* g, Word* h, const Word* xx, const Word* yy, const Word* cc,
                         const Word* cross, const Word* zz, const uint32_t* layout, unsigned n, int sign) {
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n)
        return;
    const unsigned placement = layout[at];
    const unsigned previous = placement & predecessor_mask;
    const unsigned wide = (placement >> predecessor_bits) & width_mask;
    const unsigned previous_wide = previous_width(placement, wide);
    const Word x = xx[at], y = yy[at], xy = cross[at];
    const Word px = xx[previous], py = yy[previous], pxy = cross[previous];
    const Word z = zz[at], c = sign * cc[at], pz = zz[previous], pc = sign * cc[previous];
    e[at] = balanced_word(sign * (xy - y) - x, sign * (pxy - py) - px, wide, previous_wide);
    f[at] = balanced_word(z - c, pz - pc, wide, previous_wide);
    g[at] = balanced_word(z + c, pz + pc, wide, previous_wide);
    h[at] = balanced_word(y - sign * x, py - sign * px, wide, previous_wide);
}

__global__ void select_dictionary(Word* out, const Word* table, const int16_t* digits, const unsigned* cursor,
                                  unsigned stride) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stride)
        return;
    const int digit = digits[*cursor];
    const unsigned entry = unsigned(digit > 0 ? digit : -digit) / 2;
    out[i] = table[size_t(entry) * stride + i];
}

__global__ void advance(unsigned* cursor, unsigned columns) {
    const unsigned next = *cursor + 1;
    *cursor = next == columns ? 0 : next;
}

__global__ void copy_curve_words(Word* out, const Word* in, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = in[i];
}

Buffer allocate(Session& gpu, size_t bytes) {
    gpu.buffers.push_back({0, bytes});
    auto& buffer = gpu.buffers.back();
    cuda(cuMemAlloc(&buffer.address, bytes), "allocate Edwards PRPLL buffer");
    return buffer;
}

Launch kernel(const void* symbol, unsigned grid, unsigned block, std::initializer_list<uint64_t> args) {
    Launch launch;
    auto& params = launch.params;
    cudaFunction_t function{};
    runtime(cudaGetFuncBySymbol(&function, symbol), "find Edwards PRPLL helper kernel");
    params.func = function;
    params.gridDimX = grid;
    params.gridDimY = params.gridDimZ = 1;
    params.blockDimX = block;
    params.blockDimY = params.blockDimZ = 1;
    launch.args = args;
    return launch;
}

// In an in-place 3161 plan the first half of multiply transforms its
// unchanged right operand through both middle passes. The tail kernels take
// separate input and output pointers, so the middle spectra can be shared.
struct SpectralPhases {
    Phase forward, square, multiply, multiply_to_width;
    Phase square_inverse, multiply_inverse;
    Launch carry_to_width;
    std::array<const Launch*, 2> edwards_tail{};
    const Launch* edwards_carry{};
    bool quad_tail{}, late_z{};
    CUdeviceptr right{}, square_work{}, multiply_work{};
    size_t bytes{};

    SpectralPhases(const ecm_prpll::Plan& plan, const Session& gpu) {
        // The guarded plan's third spectrum makes the dictionary larger.
        // Keep its word dictionary in the range covered by the exact CRT.
        if (plan.type == prpll_323161 && plan.geometry.coefficientBoundBits() <= 90)
            return;
        const auto& mul = plan.phases.at("multiply");
        const auto& sq = plan.phases.at("single1");
        const auto forward_middle = [](const Launch& launch) {
            return launch.symbol == "fftMiddleIn" || launch.symbol == "fftMiddleInGF31" ||
                   launch.symbol == "fftMiddleInGF61";
        };
        const auto prefix = [&](const Phase& phase, CUdeviceptr input) {
            if (phase.empty() || phase.front().symbol != "fftP" || phase.front().args.size() < 2 ||
                phase.front().args[1] != input)
                return CUdeviceptr{};
            return CUdeviceptr(phase.front().args[0]);
        };
        right = prefix(mul, plan.right.address);
        square_work = prefix(sq, plan.current.address);
        const auto left =
            std::find_if(mul.begin() + 1, mul.end(), [](const Launch& launch) { return launch.symbol == "fftP"; });
        if (!right || !square_work || left == mul.end() || left->args.size() < 2 ||
            left->args[1] != plan.current.address || !std::all_of(mul.begin() + 1, left, forward_middle))
            return;
        multiply_work = left->args[0];
        const auto storage_bytes = [&](CUdeviceptr address) {
            const auto found = std::find_if(gpu.buffers.begin(), gpu.buffers.end(),
                                            [=](Buffer buffer) { return buffer.address == address; });
            return found == gpu.buffers.end() ? size_t{} : found->bytes;
        };
        const auto capacity = storage_bytes(right);
        if (capacity < plan.input.bytes || storage_bytes(square_work) != capacity ||
            storage_bytes(multiply_work) != capacity || right == multiply_work)
            return;
        forward.assign(mul.begin(), left);
        std::copy_if(sq.begin() + 1, sq.end(), std::back_inserter(square),
                     [&](const Launch& launch) { return !forward_middle(launch); });
        std::copy_if(left + 1, mul.end(), std::back_inserter(multiply),
                     [&](const Launch& launch) { return !forward_middle(launch); });
        bytes = capacity;

        // FFT3161 can also combine its two integer spectra before carry.
        // Both square and multiply leave the two residues in the same layout
        // after the inverse middle passes. Reuse step1's in-place carry that
        // also performs the first forward pass of the next operation.
        if (plan.type != prpll_3161)
            return;
        const auto step = plan.phases.find("step1");
        if (step == plan.phases.end() || step->second.empty() || multiply.size() != 8)
            return;
        const auto& carry = step->second.back();
        if (carry.symbol != "carryFused" || carry.args.size() < 2 || (carry.bufferArgs & 3u) != 3u ||
            carry.args[0] != square_work || carry.args[1] != square_work)
            return;
        const std::array<std::string_view, 8> standalone{
            "tailMulGF31",      "fftMiddleOutGF31", "fftWGF31", "tailMulGF61",
            "fftMiddleOutGF61", "fftWGF61",         "carry",    "carryB"};
        if (!std::equal(multiply.begin(), multiply.end(), standalone.begin(),
                        [](const Launch& launch, std::string_view symbol) { return launch.symbol == symbol; }))
            return;
        multiply_inverse = {multiply[0], multiply[1], multiply[3], multiply[4]};
        carry_to_width = carry;
        multiply_to_width = multiply_inverse;
        multiply_to_width.push_back(carry);
        auto& fused = multiply_to_width.back();
        fused.args[0] = fused.args[1] = multiply_work;

        // Check the complete suffix before dropping the inverse width and carry.
        const std::array<std::string_view, 8> standalone_square{
            "tailSquareGF31",   "fftMiddleOutGF31", "fftWGF31", "tailSquareGF61",
            "fftMiddleOutGF61", "fftWGF61",         "carry",    "carryB"};
        if (std::equal(square.begin(), square.end(), standalone_square.begin(), standalone_square.end(),
                       [](const Launch& launch, std::string_view symbol) { return launch.symbol == symbol; }))
            square_inverse = {square[0], square[1], square[3], square[4]};
        if (square_inverse.empty())
            return;

        const auto find = [&](const char* phase, const char* symbol, size_t args,
                              uint32_t buffers) -> const Launch* {
            const auto entry = plan.phases.find(phase);
            if (entry == plan.phases.end() || entry->second.size() != 1)
                return nullptr;
            const auto& node = entry->second.front();
            return node.symbol == symbol && node.args.size() == args && node.bufferArgs == buffers ? &node
                                                                                                   : nullptr;
        };
        const auto tail = [&](const char* phase) { return find(phase, "edwardsTail", 9, 0x17f); };
        const auto* late = tail("edwardsQuadLate61");
        edwards_tail = {tail("edwardsQuad31"), late ? late : tail("edwardsQuad61")};
        quad_tail = edwards_tail[0] && edwards_tail[1];
        late_z = quad_tail && late;
        if (!quad_tail) {
            edwards_tail = {tail("edwardsTail31"), tail("edwardsTail61")};
            if (!edwards_tail[0] || !edwards_tail[1])
                edwards_tail = {};
            edwards_carry = find("edwardsCarry", "carryFused", 11, 0x3fb);
        }
    }
};

class Replay {
    enum class PointForm { Words, Width };

    struct Step {
        Phase phase;
        std::unique_ptr<Graph> graph;
    };

    static constexpr unsigned max_zero_group = 8;
    Session gpu;
    ecm_prpll::Plan plan;
    SpectralPhases spectral;
    Buffer registers, dictionary, layout, digits, cursor;
    std::array<CUdeviceptr, 3> frequencies{};
    std::array<Step, 3> steps;
    std::vector<Step> indexed_steps;
    std::array<std::unique_ptr<Graph>, 3> zero_groups;
    size_t dictionary_stride{};
    const bool graph_mode;
    unsigned inverse_field_words{};
    const bool projective_dictionary;
    const unsigned columns;
    const unsigned entries;
    std::future<std::pair<std::vector<uint32_t>, double>> root_check;

    size_t words_bytes() const { return plan.input.bytes; }

    CUdeviceptr slot(Register reg) const { return registers.address + reg * words_bytes(); }

    unsigned dictionary_planes() const { return projective_dictionary ? 5 : 4; }

    size_t entry_bytes() const { return 4 * dictionary_stride + (projective_dictionary ? words_bytes() : 0); }

    CUdeviceptr entry_at(unsigned entry, unsigned coordinate) const {
        return dictionary.address + entry_bytes() * entry + dictionary_stride * coordinate;
    }

    size_t signed_step(int digit) const { return (unsigned(std::abs(digit)) & ~1u) + unsigned(digit < 0); }

    void upload_bytes(CUdeviceptr out, const void* value, size_t bytes) const {
        runtime(cudaMemcpyAsync(reinterpret_cast<void*>(out), value, bytes, cudaMemcpyHostToDevice,
                                reinterpret_cast<cudaStream_t>(gpu.stream)),
                "upload Edwards PRPLL buffer");
    }

    Phase point_io(const char* phase, CUdeviceptr point) const {
        auto launches = plan.phases.at(phase);
        for (auto& launch : launches)
            for (size_t i = 0; i < launch.args.size(); ++i)
                if ((launch.bufferArgs & (1u << i)) && launch.args[i] == plan.current.address)
                    launch.args[i] = point;
        return launches;
    }

    void transpose(CUdeviceptr out, const std::vector<Word>& words) {
        upload_bytes(plan.input.address, words.data(), words_bytes());
        gpu.runDirect(point_io("load", out));
        cuda(cuStreamSynchronize(gpu.stream), "transpose Edwards PRPLL input");
    }

    void init_layout() {
        const unsigned n = plan.geometry.n;
        // Discover the transposition from the exported plan itself. This also
        // covers the different permutations used by PFA shapes.
        std::vector<Word> logical(n), transposed(n);
        std::iota(logical.begin(), logical.end(), Word{0});
        transpose(slot(X), logical);
        cuda(cuMemcpyDtoH(transposed.data(), slot(X), words_bytes()), "read PRPLL word order");
        std::vector<unsigned> physical(n, n), widths(n);
        for (unsigned i = 0; i < n; ++i) {
            const auto index = static_cast<size_t>(transposed[i]);
            if (index >= n || physical[index] != n)
                throw std::runtime_error("invalid Edwards PRPLL word permutation at " + std::to_string(i));
            physical[index] = i;
            widths[index] = plan.geometry.width(index);
        }
        std::vector<uint32_t> map(n);
        for (unsigned i = 0; i < n; ++i) {
            const unsigned prev = i ? i - 1 : n - 1;
            if (widths[i] == 0 || widths[i] > width_mask || widths[prev] + 1 < widths[i] ||
                widths[prev] > widths[i] + 1)
                throw std::runtime_error("invalid Edwards PRPLL mixed-radix widths");
            map[physical[i]] = pack_layout(physical[prev], widths[i], widths[prev]);
        }
        upload_bytes(layout.address, map.data(), layout.bytes);
        cuda(cuStreamSynchronize(gpu.stream), "finish Edwards PRPLL word layout");
    }

    void upload(CUdeviceptr dest, const uint32_t* limbs) {
        std::vector<uint8_t> bytes(plan.geometry.bytes());
        std::memcpy(bytes.data(), limbs, bytes.size());
        transpose(dest, expand(plan.geometry, bytes));
    }

    void append_product(Phase& sequence, const char* phase, CUdeviceptr out, CUdeviceptr left, CUdeviceptr right) {
        unsigned input_nodes = 0;
        for (auto launch : plan.phases.at(phase)) {
            for (size_t i = 0; i < launch.args.size(); ++i) {
                if (!(launch.bufferArgs & (1u << i)))
                    continue;
                auto& arg = launch.args[i];
                if (arg == plan.current.address) {
                    // The first forward reads the left operand. Carry writes
                    // directly to the destination, even when they are distinct.
                    const bool read = i == 1 && launch.symbol == "fftP";
                    input_nodes += read;
                    arg = read ? left : out;
                } else if (arg == plan.right.address) {
                    arg = right;
                }
            }
            sequence.push_back(std::move(launch));
        }
        if (input_nodes != 1)
            throw std::runtime_error("unsupported Edwards PRPLL product entry point");
    }

    void product(Phase& phase, Register out, Register left, Register right) {
        append_product(phase, "multiply", slot(out), slot(left), slot(right));
    }

    void square(Phase& phase, Register out, Register in) {
        append_product(phase, "single1", slot(out), slot(in), slot(in));
    }

    void transform(Phase& phase, CUdeviceptr out, CUdeviceptr input, PointForm form = PointForm::Words) const {
        const auto begin = spectral.forward.begin() + (form == PointForm::Width);
        for (auto it = begin; it != spectral.forward.end(); ++it) {
            auto launch = *it;
            for (size_t i = 0; i < launch.args.size(); ++i) {
                if (!(launch.bufferArgs & (1u << i)))
                    continue;
                auto& arg = launch.args[i];
                if (arg == spectral.right)
                    arg = out;
                else if (arg == plan.right.address)
                    arg = input;
            }
            phase.push_back(std::move(launch));
        }
    }

    void append_frequency_product(Phase& phase, const Phase& nodes, Register out, CUdeviceptr left,
                                  CUdeviceptr right, CUdeviceptr output_spectrum) const {
        const auto work = right ? spectral.multiply_work : spectral.square_work;
        for (auto launch : nodes) {
            const bool tail = launch.symbol.compare(0, 4, "tail") == 0;
            for (size_t i = 0; i < launch.args.size(); ++i) {
                if (!(launch.bufferArgs & (1u << i)))
                    continue;
                auto& arg = launch.args[i];
                if (arg == work)
                    arg = tail && i == 1 ? left : output_spectrum;
                else if (right && arg == spectral.right)
                    arg = right;
                else if (arg == plan.current.address)
                    arg = slot(out);
            }
            phase.push_back(std::move(launch));
        }
    }

    void frequency_product(Phase& phase, Register out, CUdeviceptr left, CUdeviceptr right, bool consume_left,
                           PointForm form = PointForm::Words, CUdeviceptr destination = 0) const {
        const auto& nodes = form == PointForm::Width ? spectral.multiply_to_width
                            : right                  ? spectral.multiply
                                                     : spectral.square;
        append_frequency_product(phase, nodes, out, left, right,
                                 destination    ? destination
                                 : consume_left ? left
                                                : spectral.multiply_work);
    }

    void sum(Phase& phase, Register out, Register a, Register b, int b_sign, Register c = X, int c_sign = 0) {
        // Use b again for two-operand expressions to keep every read valid.
        const auto third = c_sign ? c : b;
        const unsigned n = plan.geometry.n;
        phase.push_back(kernel(reinterpret_cast<const void*>(combine), (n + block_size - 1) / block_size,
                               block_size,
                               {slot(out), slot(a), slot(b), slot(third), layout.address, n,
                                uint64_t(uint32_t(b_sign)), uint64_t(uint32_t(c_sign))}));
    }

    void finish(Phase& phase, bool extended, PointForm output = PointForm::Words) {
        if (frequencies.front()) {
            // Consume each spectrum at its last product. After Z, the F
            // buffer can hold H without keeping four coordinates resident.
            transform(phase, frequencies[0], slot(E));
            transform(phase, frequencies[1], slot(F));
            frequency_product(phase, X, frequencies[0], frequencies[1], !extended, output);
            transform(phase, frequencies[2], slot(G));
            // G remains available for Y. In width form keep Z in the
            // multiply workspace so F's buffer can still be reused for H.
            frequency_product(phase, Z, frequencies[1], frequencies[2], output == PointForm::Words, output);
            transform(phase, frequencies[1], slot(H));
            frequency_product(phase, Y, frequencies[2], frequencies[1], true, output);
            if (extended)
                frequency_product(phase, T, frequencies[0], frequencies[1], true);
            return;
        }
        product(phase, X, E, F);
        product(phase, Y, G, H);
        product(phase, Z, F, G);
        if (extended)
            product(phase, T, E, H);
    }

    void double_with_inverse_sums(Phase& phase, bool extended, PointForm input, PointForm output) {
        const auto xx = frequencies[0], yy = frequencies[2], cross = spectral.multiply_work;
        // E and F's integer slots are idle in this path and fit one full spectrum.
        const auto cc = slot(E), h = frequencies[1];
        const auto z = input == PointForm::Width ? cross : h;
        const auto e = spectral.late_z ? xx : cross;
        transform(phase, z, input == PointForm::Width ? z : slot(Z), input);
        if (!spectral.quad_tail)
            append_frequency_product(phase, spectral.square_inverse, CC, z, 0, cc);
        transform(phase, xx, input == PointForm::Width ? xx : slot(X), input);
        transform(phase, yy, input == PointForm::Width ? yy : slot(Y), input);
        if (spectral.edwards_tail.front()) {
            const auto last = spectral.quad_tail ? h : xx;
            for (size_t field = 0; field < spectral.edwards_tail.size(); ++field) {
                auto tail = *spectral.edwards_tail[field];
                const std::array inputs{e, cc, yy, last, xx, yy, z};
                std::copy(inputs.begin(), inputs.end(), tail.args.begin());
                phase.push_back(std::move(tail));
                for (auto address : {e, cc, yy, last}) {
                    if (!spectral.quad_tail && address == cc)
                        continue;
                    auto middle = spectral.square_inverse[2 * field + 1];
                    middle.args[0] = middle.args[1] = address;
                    phase.push_back(std::move(middle));
                }
            }
        } else {
            append_frequency_product(phase, spectral.multiply_inverse, Cross, xx, yy, cross);
            append_frequency_product(phase, spectral.square_inverse, XX, xx, 0, xx);
            append_frequency_product(phase, spectral.square_inverse, YY, yy, 0, yy);
        }

        // Linearity permits E/F/G/H before the final inverse pass and CRT.
        if (spectral.edwards_carry) {
            const auto combine = [&](CUdeviceptr out, CUdeviceptr a, CUdeviceptr b, CUdeviceptr c, unsigned mode) {
                auto carry = *spectral.edwards_carry;
                carry.args[0] = out;
                carry.args[1] = a;
                carry.args[8] = b;
                carry.args[9] = c;
                carry.args[10] = mode;
                phase.push_back(std::move(carry));
            };
            combine(cross, cross, cross, cross, 0);
            combine(h, xx, yy, xx, 2);
            combine(cc, xx, yy, cc, 3);
            combine(yy, xx, yy, xx, 1);
        } else {
            if (!spectral.quad_tail) {
                const auto field_blocks = (inverse_field_words + block_size - 1) / block_size;
                phase.push_back(kernel(reinterpret_cast<const void*>(double_inverse_sums), 2 * field_blocks,
                                       block_size, {cross, xx, yy, cc, h, inverse_field_words, field_blocks}));
            }
            for (auto address : {e, cc, yy, h}) {
                auto carry = spectral.carry_to_width;
                carry.args[0] = carry.args[1] = address;
                phase.push_back(std::move(carry));
            }
        }

        // With the delayed Z load, E shares the outgoing X buffer. An
        // extended point still needs E for T, so X uses free scratch there.
        transform(phase, e, e, PointForm::Width);
        transform(phase, cc, cc, PointForm::Width);
        frequency_product(phase, X, e, cc, false, output, extended && spectral.late_z ? cross : xx);
        transform(phase, yy, yy, PointForm::Width);
        frequency_product(phase, Z, cc, yy, false, output, extended ? cc : cross);
        transform(phase, h, h, PointForm::Width);
        frequency_product(phase, Y, yy, h, true, output);
        if (extended)
            frequency_product(phase, T, e, h, true);
    }

    void double_point(Phase& phase, bool extended, PointForm input = PointForm::Words,
                      PointForm output = PointForm::Words) {
        if (inverse_field_words) {
            double_with_inverse_sums(phase, extended, input, output);
            return;
        }
        if (frequencies.front()) {
            const auto x = frequencies[0];
            const auto y = frequencies[input == PointForm::Width ? 2 : 1];
            if (input == PointForm::Width) {
                // Cross needs the multiply workspace. Consume Z there first.
                const auto z = spectral.multiply_work;
                transform(phase, z, z, input);
                frequency_product(phase, CC, z, 0, true);
                transform(phase, x, x, input);
                transform(phase, y, y, input);
            } else {
                transform(phase, x, slot(X));
                transform(phase, y, slot(Y));
            }
            frequency_product(phase, Cross, x, y, false);
            frequency_product(phase, XX, x, 0, true);
            frequency_product(phase, YY, y, 0, true);
            if (input == PointForm::Words)
                square(phase, CC, Z);
        } else {
            square(phase, XX, X);
            square(phase, YY, Y);
            square(phase, CC, Z);
            product(phase, Cross, X, Y);
        }
        const unsigned n = plan.geometry.n;
        phase.push_back(kernel(
            reinterpret_cast<const void*>(double_sums), (n + block_size - 1) / block_size, block_size,
            {slot(E), slot(F), slot(G), slot(H), slot(XX), slot(YY), slot(CC), slot(Cross), layout.address, n}));
        finish(phase, extended, output);
    }

    void add_point(Phase& phase, int sign, bool projective, bool extended, unsigned entry) {
        const bool indexed = entry < entries;
        const auto table_product = [&](Register out, Register left, Register q) {
            if (!indexed) {
                product(phase, out, left, q);
            } else if (q == Qz) {
                append_product(phase, "multiply", slot(out), slot(left), entry_at(entry, 4));
            } else {
                transform(phase, frequencies.front(), slot(left));
                frequency_product(phase, out, frequencies.front(), entry_at(entry, q - Qx), true);
            }
        };
        sum(phase, Sum, Y, X, sign);
        table_product(XX, X, Qx);
        table_product(YY, Y, Qy);
        table_product(CC, T, Qdt);
        table_product(Cross, Sum, Qsum);
        if (projective)
            table_product(DD, Z, Qz);
        const auto zz = projective ? DD : Z;
        const unsigned n = plan.geometry.n;
        phase.push_back(kernel(reinterpret_cast<const void*>(add_sums), (n + block_size - 1) / block_size,
                               block_size,
                               {slot(E), slot(F), slot(G), slot(H), slot(XX), slot(YY), slot(CC), slot(Cross),
                                slot(zz), layout.address, n, uint64_t(uint32_t(sign))}));
        finish(phase, extended);
    }

    Phase make_step(int digit) {
        const int sign = (digit > 0) - (digit < 0);
        Phase phase;
        double_point(phase, sign != 0);
        if (sign) {
            if (indexed_steps.empty()) {
                const unsigned stride = dictionary_planes() * plan.geometry.n;
                phase.push_back(kernel(reinterpret_cast<const void*>(select_dictionary),
                                       (stride + block_size - 1) / block_size, block_size,
                                       {slot(Qx), dictionary.address, digits.address, cursor.address, stride}));
                add_point(phase, sign, projective_dictionary, false, entries);
            } else {
                add_point(phase, sign, projective_dictionary, false, unsigned(std::abs(digit)) / 2);
            }
        }
        if (cursor.address)
            phase.push_back(kernel(reinterpret_cast<const void*>(advance), 1, 1, {cursor.address, columns}));
        return phase;
    }

    void copy(CUdeviceptr dest, CUdeviceptr from) const {
        cuda(cuMemcpyDtoDAsync(dest, from, words_bytes(), gpu.stream), "copy Edwards dictionary point");
    }

    void multiply(CUdeviceptr dest, CUdeviceptr left, CUdeviceptr right) {
        Phase phase;
        append_product(phase, "multiply", dest, left, right);
        gpu.runDirect(phase);
    }

    void download(CUdeviceptr point, uint32_t* out) const {
        cuda(cuMemsetD8Async(plan.checksum.address, 0, plan.checksum.bytes, gpu.stream), "reset PRPLL checksum");
        gpu.runDirect(point_io("decode", point));
        cuda(cuStreamSynchronize(gpu.stream), "finish Edwards PRPLL residue decode");
        plan.checkHybrid();
        std::vector<Word> words(plan.geometry.n);
        uint64_t sum{};
        cuda(cuMemcpyDtoH(words.data(), plan.input.address, words_bytes()), "read Edwards PRPLL words");
        cuda(cuMemcpyDtoH(&sum, plan.checksum.address, sizeof(sum)), "read Edwards PRPLL checksum");
        if (std::accumulate(words.begin(), words.end(), uint64_t{}) != sum)
            throw std::runtime_error("Edwards PRPLL residue checksum mismatch");
        const Word limit = Word{1} << (plan.geometry.maxWordBits() + 1);
        if (std::any_of(words.begin(), words.end(), [=](Word word) { return word < -limit || word > limit; }))
            throw std::runtime_error("Edwards PRPLL exit words exceeded the deferred-carry bound");
        const auto bytes = compact(plan.geometry, words);
        std::memcpy(out, bytes.data(), bytes.size());
    }

    auto map_field(Phase& phase) {
        const unsigned n = plan.geometry.n;
        const auto append_copy = [&, n](unsigned out, unsigned in) {
            if (out != in)
                phase.push_back(kernel(reinterpret_cast<const void*>(copy_curve_words),
                                       (n + block_size - 1) / block_size, block_size,
                                       {slot(Register(out)), slot(Register(in)), n}));
        };
        return map::Field{append_copy,
                          [&, append_copy](unsigned out, unsigned a, unsigned b, bool subtract) {
                              const bool alias = out == a || out == b;
                              sum(phase, Register(alias ? unsigned(map::Alias) : out), Register(a), Register(b),
                                  subtract ? -1 : 1);
                              if (alias)
                                  append_copy(out, map::Alias);
                          },
                          [&, append_copy](unsigned out, unsigned a, unsigned b) {
                              const bool alias = out == a || out == b;
                              const auto dest = Register(alias ? unsigned(map::Alias) : out);
                              if (a == b)
                                  square(phase, dest, Register(a));
                              else
                                  product(phase, dest, Register(a), Register(b));
                              if (alias)
                                  append_copy(out, map::Alias);
                          }};
    }

    void auxiliary_phases(Phase& doubling, Phase& addition) {
        auto dbl = map_field(doubling);
        // Jacobian doubling on y² = x³ - 8x - 32.
        dbl.square(XX, X);
        dbl.square(YY, Y);
        dbl.square(CC, YY);
        dbl.mul(E, X, YY);
        map::scale(dbl, E, E, 4);
        dbl.square(DD, Z);
        dbl.square(DD, DD);
        map::scale(dbl, DD, DD, 8);
        map::scale(dbl, F, XX, 3);
        dbl.sub(F, F, DD);
        dbl.square(G, F);
        dbl.sub(G, G, E);
        dbl.sub(G, G, E);
        dbl.sub(H, E, G);
        dbl.mul(H, F, H);
        map::scale(dbl, CC, CC, 8);
        dbl.mul(Z, Y, Z);
        dbl.add(Z, Z, Z);
        dbl.copy(X, G);
        dbl.sub(Y, H, CC);

        // Mixed Jacobian addition with the affine base (12,40).
        auto add = map_field(addition);
        add.square(XX, Z);
        add.mul(YY, XX, Z);
        map::scale(add, XX, XX, 12);
        map::scale(add, YY, YY, 40);
        add.sub(H, XX, X);
        add.sub(E, YY, Y);
        add.square(F, H);
        add.mul(G, F, H);
        add.mul(DD, X, F);
        add.square(CC, E);
        add.sub(CC, CC, G);
        add.sub(CC, CC, DD);
        add.sub(CC, CC, DD);
        add.sub(Cross, DD, CC);
        add.mul(Cross, E, Cross);
        add.mul(YY, Y, G);
        add.sub(Y, Cross, YY);
        add.mul(Z, Z, H);
        add.copy(X, CC);
    }

    template <class Work> float device_time(const Work& work) {
        cuda(cuEventRecord(gpu.start, gpu.stream), "start Edwards initialization phase");
        work();
        cuda(cuEventRecord(gpu.stop, gpu.stream), "end Edwards initialization phase");
        cuda(cuEventSynchronize(gpu.stop), "wait for Edwards initialization phase");
        float elapsed = 0;
        cuda(cuEventElapsedTime(&elapsed, gpu.start, gpu.stop), "time Edwards initialization phase");
        return elapsed;
    }

    void build_dictionary(const EdwardsNaf& naf, unsigned limbs, Run& run, const std::set<int>& active_digits) {
        const auto started = Clock::now();
        run.dictionary_built_on_gpu = true;
        run.dictionary_projective = projective_dictionary;
        const auto z_plane = projective_dictionary ? 4u : unsigned(Z);
        const auto save_point = [&](unsigned entry) {
            for (Register reg : {X, Y})
                copy(entry_at(entry, reg), slot(reg));
            copy(entry_at(entry, z_plane), slot(Z));
            if (projective_dictionary) {
                multiply(entry_at(entry, 2), slot(T), slot(CurveD));
                Phase phase;
                sum(phase, Sum, X, Y, 1);
                gpu.runDirect(phase);
                copy(entry_at(entry, 3), slot(Sum));
            }
        };

        std::vector<uint32_t> one(limbs);
        one[0] = 1;
        upload(slot(X), naf.dictionary.data());
        upload(slot(Y), naf.dictionary.data() + limbs);
        upload(slot(Z), one.data());
        upload(slot(CurveD), naf.dictionary.data() + 2 * limbs);
        if (projective_dictionary)
            multiply(slot(T), slot(X), slot(Y));
        save_point(0);
        if (entries > 1) {
            Phase twice;
            double_point(twice, true);
            product(twice, Qdt, T, CurveD);
            sum(twice, Qsum, X, Y, 1);
            gpu.runDirect(twice);
            copy(slot(Qx), slot(X));
            copy(slot(Qy), slot(Y));
            copy(slot(Qz), slot(Z));
            for (Register reg : {X, Y})
                copy(slot(reg), entry_at(0, reg));
            copy(slot(Z), entry_at(0, z_plane));
            multiply(slot(T), slot(X), slot(Y));
            Phase add;
            add_point(add, 1, true, true, entries);
            for (unsigned entry = 1; entry < entries; ++entry) {
                gpu.runDirect(add);
                save_point(entry);
            }
        }

        const auto tree_index = gpu.buffers.size();
        const auto internal =
            entries == 1 ? CUdeviceptr{} : allocate(gpu, size_t(entries - 1) * words_bytes()).address;
        const auto tree = [&](unsigned node) {
            return node < entries ? internal + (node - 1) * words_bytes() : entry_at(node - entries, z_plane);
        };
        for (unsigned node = entries - 1; node; --node)
            multiply(tree(node), tree(node * 2), tree(node * 2 + 1));
        std::vector<uint32_t> root(limbs);
        download(tree(1), root.data());
        if (projective_dictionary) {
            run.dictionary_status.assign(1, 0);
            root_check = std::async(std::launch::async, [p = plan.geometry.p, target = naf.check_modulus,
                                                         root = std::move(root)]() mutable {
                const auto started = Clock::now();
                ecm_edwards::Integer value, modulus, gcd;
                dictionary_modulus(modulus.v, p, target);
                mpz_import(value.v, root.size(), -1, sizeof(uint32_t), 0, 0, root.data());
                mpz_gcd(gcd.v, value.v, modulus.v);
                if (mpz_cmp_ui(gcd.v, 1) == 0)
                    root.clear();
                return std::make_pair(std::move(root),
                                      std::chrono::duration<double, std::milli>(Clock::now() - started).count());
            });
        } else {
            invert_dictionary_roots(plan.geometry.p, limbs, 1, entries, naf.check_modulus, root, run,
                                    [&](unsigned, auto& leaves) {
                                        for (unsigned entry = 0; entry < entries; ++entry)
                                            download(tree(entries + entry), leaves.data() + size_t(entry) * limbs);
                                    });
        }
        if (!projective_dictionary && run.dictionary_status.front() == 0) {
            upload(tree(1), root.data());
            for (unsigned node = 1; node < entries; ++node) {
                multiply(slot(XX), tree(node), tree(2 * node + 1));
                multiply(tree(2 * node + 1), tree(node), tree(2 * node));
                copy(tree(2 * node), slot(XX));
            }
            Phase affine_sum;
            sum(affine_sum, Sum, X, Y, 1);
            for (unsigned entry = 0; entry < entries; ++entry) {
                multiply(slot(X), entry_at(entry, X), tree(entries + entry));
                multiply(slot(Y), entry_at(entry, Y), tree(entries + entry));
                multiply(slot(T), slot(X), slot(Y));
                multiply(entry_at(entry, Z), slot(T), slot(CurveD));
                gpu.runDirect(affine_sum);
                copy(entry_at(entry, X), slot(X));
                copy(entry_at(entry, Y), slot(Y));
                copy(entry_at(entry, 3), slot(Sum));
            }
        }
        cuda(cuStreamSynchronize(gpu.stream), "finish Edwards PRPLL device dictionary");
        if (internal) {
            cuda(cuMemFree(internal), "release Edwards PRPLL product tree");
            gpu.buffers[tree_index].address = 0;
        }
        if (!indexed_steps.empty() && run.dictionary_status.front() == 0) {
            std::vector<bool> ready(entries);
            for (int digit : active_digits) {
                const unsigned entry = unsigned(std::abs(digit)) / 2;
                if (ready[entry])
                    continue;
                ready[entry] = true;
                for (unsigned coordinate = 0; coordinate < 4; ++coordinate) {
                    const auto address = entry_at(entry, coordinate);
                    Phase forward;
                    // The dictionary slot still contains words. Use a word
                    // register as input while the transform fills the slot.
                    copy(slot(Qx), address);
                    transform(forward, address, slot(Qx));
                    gpu.runDirect(forward);
                }
            }
            cuda(cuStreamSynchronize(gpu.stream), "finish Edwards PRPLL dictionary spectra");
        }
        run.dictionary_device_wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
        run.dictionary_gpu_ms = std::max(0., run.dictionary_device_wall_ms - run.dictionary_inverse_ms);
    }

  public:
    Replay(int device, const std::filesystem::path& path, const PrpllCandidate& candidate,
           const ecm_stage1::Stage1NttOptions& options, const EdwardsNaf& naf,
           const std::vector<uint32_t>& initial, unsigned start, Run& run, bool seed_only = false,
           bool tune_sample = false, const std::shared_ptr<ecm_prpll::PlanAssets>& assets = {}, unsigned lanes = 1)
        : plan(gpu, path, device, true, true, options.window != 0 && options.prpll_l2, assets, lanes),
          spectral(plan, gpu), graph_mode(options.window != 0), projective_dictionary(run.dictionary_projective),
          columns(unsigned(naf.digits.size())), entries(1u << (naf.window - 2)) {
        const auto n = plan.geometry.n;
        if (plan.geometry.p != candidate.p || n != candidate.length || plan.type != candidate.type ||
            !plan.current.address || !plan.right.address)
            throw std::runtime_error("Edwards PRPLL plan changed during selection");
        registers = allocate(gpu, (seed_only ? unsigned(map::Slots) : unsigned(register_count)) * words_bytes());
        layout = allocate(gpu, n * sizeof(uint32_t));
        if (seed_only) {
            init_layout();
            return;
        }
        const size_t extra = (frequencies.size() - 1) * spectral.bytes;
        if (extra && extra <= run.budget_bytes - run.owned_bytes) {
            frequencies.front() = spectral.right;
            for (size_t i = 1; i < frequencies.size(); ++i)
                frequencies[i] = allocate(gpu, spectral.bytes).address;
            run.owned_bytes += extra;
        }
        dictionary_stride = words_bytes();
        std::set<int> active_digits;
        if (frequencies.front()) {
            for (auto digit = naf.digits.begin() + start; digit != naf.digits.end(); ++digit)
                if (*digit)
                    active_digits.insert(*digit);
            const size_t padded = (spectral.bytes + 255) & ~size_t(255);
            const size_t dictionary_extra = 4ull * entries * (padded - words_bytes());
            const bool dictionary_fits =
                !naf.dictionary_budget ||
                size_t(dictionary_planes()) * entries * words_bytes() + dictionary_extra <= naf.dictionary_budget;
            // Bound graph instantiations for large windows. Their word table still
            // uses shared spectra in both point formulas.
            if (!active_digits.empty() && (!graph_mode || active_digits.size() <= 128) && dictionary_fits &&
                dictionary_extra <= run.budget_bytes - run.owned_bytes) {
                dictionary_stride = padded;
                run.owned_bytes += dictionary_extra;
                run.owned_bytes -= naf.digits.size() * sizeof(int16_t) + sizeof(start);
                run.dictionary_spectra_bytes = 4ull * entries * dictionary_stride;
                indexed_steps.resize(2ull * entries);
            }
        }
        dictionary = allocate(gpu, entries * entry_bytes());
        if (indexed_steps.empty()) {
            digits = allocate(gpu, naf.digits.size() * sizeof(int16_t));
            cursor = allocate(gpu, sizeof(start));
            upload_bytes(digits.address, naf.digits.data(), digits.bytes);
        }
        init_layout();
        build_dictionary(naf, (plan.geometry.p + 31) / 32, run, active_digits);
        if (run.dictionary_status.front() != 0)
            return;
        reset(initial, start);
        const auto in_place = prpll_use_value(candidate.uses, "INPLACE").value_or(1);
        const auto in_place32 = prpll_use_value(candidate.uses, "INPLACE32").value_or(in_place);
        const auto in_place64 = prpll_use_value(candidate.uses, "INPLACE64").value_or(in_place);
        // Layouts 1 and 2 allocate the same number of elements per field.
        // Layout 3 pads in bytes, so the plane sizes need not have ratio 1:2.
        // Reserve two extra CRT bits for XX + YY - 2*CC.
        if (frequencies.front() && !spectral.square_inverse.empty() && in_place32 >= 1 && in_place32 <= 2 &&
            in_place64 >= 1 && in_place64 <= 2 && spectral.bytes <= 2 * words_bytes() &&
            spectral.bytes % (6 * sizeof(uint32_t)) == 0 && plan.geometry.coefficientBoundBits() <= 88) {
            inverse_field_words = unsigned(spectral.bytes / (3 * sizeof(uint32_t)));
            // The mixer covers both complete planes, including unused padding
            // that the FFT kernels do not populate.
            for (auto address : {frequencies[0], frequencies[2], spectral.multiply_work, slot(E)})
                cuda(cuMemsetD8Async(address, 0, spectral.bytes, gpu.stream), "initialize inverse sum workspace");
        }
        const auto prepare = [&](Step& step, int digit) {
            step.phase = make_step(digit);
            if (graph_mode) {
                step.graph = std::make_unique<Graph>();
                gpu.prepare(*step.graph, {&step.phase});
            }
        };
        prepare(steps[1], 0);
        if (indexed_steps.empty()) {
            prepare(steps[0], -1);
            prepare(steps[2], 1);
        } else {
            for (int digit : active_digits)
                prepare(indexed_steps[signed_step(digit)], digit);
            if (graph_mode) {
                const bool fused = !spectral.multiply_to_width.empty();
                Phase first, middle, last;
                if (fused) {
                    double_point(first, false, PointForm::Words, PointForm::Width);
                    double_point(middle, false, PointForm::Width, PointForm::Width);
                    double_point(last, false, PointForm::Width, PointForm::Words);
                }
                for (size_t group = 0; group < zero_groups.size(); ++group) {
                    std::vector<const Phase*> phases(2u << group, &steps[1].phase);
                    if (fused) {
                        std::fill(phases.begin(), phases.end(), &middle);
                        phases.front() = &first;
                        phases.back() = &last;
                    }
                    zero_groups[group] = std::make_unique<Graph>();
                    gpu.prepare(*zero_groups[group], phases);
                }
            }
        }
        if (!tune_sample)
            ecm_ts_fprintf(
                stdout,
                "stage1_ntt_prpll_reuse: middle=%u dictionary_spectra_bytes=%zu signed_graphs=%zu zero_group=%u zero_carry_fused=%u inverse_sums=%u edwards_tail=%s late_z=%u mixed_carry=%u\n",
                unsigned(bool(frequencies.front())), run.dictionary_spectra_bytes,
                graph_mode && !indexed_steps.empty() ? active_digits.size() : size_t{},
                zero_groups.front() ? max_zero_group : 1,
                unsigned(bool(zero_groups.front()) && !spectral.multiply_to_width.empty()),
                unsigned(inverse_field_words != 0),
                inverse_field_words && spectral.edwards_tail.front() ? (spectral.quad_tail ? "quad" : "triple")
                                                                     : "separate",
                unsigned(inverse_field_words && spectral.late_z),
                unsigned(inverse_field_words && spectral.edwards_carry));
    }

    DeviceEdwardsSeeds initialize_curve(uint64_t sigma, mpz_srcptr modulus) {
        static_assert(unsigned(X) == unsigned(map::X) && unsigned(Y) == unsigned(map::Y) &&
                      unsigned(Z) == unsigned(map::Z));
        const unsigned words = (plan.geometry.p + 31) / 32;
        std::vector<uint32_t> value(words);
        const std::array<uint32_t, 3> base{12, 40, 1};
        for (Register coordinate : {X, Y, Z}) {
            value.front() = base[coordinate];
            upload(slot(coordinate), value.data());
        }
        Phase doubling, addition, projective, normalize;
        auxiliary_phases(doubling, addition);
        auto projective_field = map_field(projective);
        auto normalize_field = map_field(normalize);
        map::projective(projective_field);
        map::normalize(normalize_field);
        Graph double_graph, add_graph;
        gpu.prepare(double_graph, {&doubling});
        gpu.prepare(add_graph, {&addition});
        DeviceEdwardsSeeds seeds;
        seeds.auxiliary_ms = device_time([&] {
            uint64_t bit = uint64_t{1} << 63;
            while (!(sigma & bit))
                bit >>= 1;
            while ((bit >>= 1)) {
                gpu.run(double_graph);
                if (sigma & bit)
                    gpu.run(add_graph);
            }
        });
        seeds.projective_ms = device_time([&] { gpu.runDirect(projective); });
        const auto read = [&](unsigned at) {
            std::vector<uint32_t> out(words);
            download(slot(Register(at)), out.data());
            return out;
        };
        auto inverse = map::invert(words, 1, modulus, read, seeds);
        if (seeds.status.front())
            return seeds;
        upload(slot(Register(map::Inverse)), inverse.data());
        seeds.normalize_ms = device_time([&] { gpu.runDirect(normalize); });
        map::finish(words, 1, modulus, read, seeds);
        return seeds;
    }

    bool finish_dictionary_check(Run& run, mpz_srcptr target, bool wait) {
        if (!root_check.valid())
            return true;
        if (!wait && root_check.wait_for(std::chrono::seconds(0)) == std::future_status::timeout)
            return false;
        auto [root, elapsed] = root_check.get();
        run.dictionary_root_check_ms = elapsed;
        if (!root.empty()) {
            const auto limbs = unsigned(root.size());
            // Match the affine path's factor and degenerate classification.
            invert_dictionary_roots(plan.geometry.p, limbs, 1, entries, target, root, run,
                                    [&](unsigned, auto& leaves) {
                                        for (unsigned entry = 0; entry < entries; ++entry)
                                            download(entry_at(entry, 4), leaves.data() + size_t(entry) * limbs);
                                    });
        }
        return true;
    }

    void reset(const std::vector<uint32_t>& points, unsigned start) {
        const unsigned limbs = (plan.geometry.p + 31) / 32;
        if (cursor.address)
            upload_bytes(cursor.address, &start, sizeof(start));
        for (Register reg : {X, Y, Z})
            upload(slot(reg), points.data() + reg * limbs);
    }

    void step(int digit) const {
        const unsigned index = digit > 0 ? 2 : digit == 0 ? 1 : 0;
        const auto& step = digit && !indexed_steps.empty() ? indexed_steps[signed_step(digit)] : steps[index];
        if (graph_mode)
            gpu.run(*step.graph);
        else
            gpu.runDirect(step.phase);
    }

    void run_columns(const std::vector<int16_t>& naf, size_t start, size_t end) const {
        while (start < end) {
            if (naf[start] || !zero_groups.front()) {
                step(naf[start++]);
                continue;
            }
            size_t zeros = 1;
            while (zeros < max_zero_group && start + zeros < end && !naf[start + zeros])
                ++zeros;
            if (zeros == 1) {
                step(0);
                ++start;
                continue;
            }
            const unsigned group = zeros >= 8 ? 2 : zeros >= 4 ? 1 : 0;
            gpu.run(*zero_groups[group]);
            start += 2u << group;
        }
    }

    CUstream stream() const { return gpu.stream; }

    CUevent begin() const { return gpu.start; }

    CUevent end() const { return gpu.stop; }

    const auto& assets() const { return gpu.assets; }

    void check_arithmetic() const { plan.checkHybrid(); }

    std::vector<uint32_t> points() const {
        const unsigned limbs = (plan.geometry.p + 31) / 32;
        std::vector<uint32_t> points(3ull * limbs);
        for (Register reg : {X, Y, Z})
            download(slot(reg), points.data() + reg * limbs);
        return points;
    }
};

struct ReplayMemory {
    size_t plane, workspace, other;

    ReplayMemory(const PrpllCandidate& candidate, unsigned window, size_t columns)
        : plane(size_t(1u << (window - 2)) * candidate.length * sizeof(Word)),
          workspace(plane - size_t(candidate.length) * sizeof(Word)),
          other(candidate.buffer_bytes - candidate.shared_bytes + workspace +
                size_t(register_count) * candidate.length * sizeof(Word) + candidate.length * sizeof(uint32_t) +
                columns * sizeof(int16_t) + sizeof(unsigned)) {}
};
} // namespace

unsigned edwards_prpll_capacity(int device, unsigned p, unsigned window, size_t columns, size_t naf_budget,
                                size_t device_budget, const ecm_stage1::Stage1NttOptions& options) {
    PrpllCandidate candidate{};
    edwards_prpll_plan(device, p, options, candidate);
    if (candidate.shared_bytes >= device_budget)
        return 0;
    const ReplayMemory memory(candidate, window, columns);
    auto capacity = std::min<size_t>(options.max_batch,
                                     (device_budget - candidate.shared_bytes) / (memory.other + 4 * memory.plane));
    if (naf_budget)
        capacity = std::min(capacity, naf_budget / (memory.workspace + 4 * memory.plane));
    return unsigned(capacity);
}

DeviceEdwardsSeeds edwards_prpll_init(int device, unsigned p, const std::vector<uint64_t>& sigmas,
                                      mpz_srcptr modulus, const ecm_stage1::Stage1NttOptions& options) {
    if (sigmas.empty() || std::find(sigmas.begin(), sigmas.end(), 0) != sigmas.end())
        throw std::invalid_argument("invalid Edwards auxiliary scalar");
    PrpllCandidate candidate{};
    auto exact = options;
    if (options.edwards_prpll_type() == prpll_323161) {
        exact.convolution = ecm_stage1::NttConvolution::Prpll3161;
        exact.length = exact.bpw = 0;
        exact.prpll_fft.clear();
        exact.prpll_uses.clear();
        exact.prpll_plan.clear();
    }
    const auto path = edwards_prpll_plan(device, p, exact, candidate);
    runtime(cudaSetDevice(device), "select Edwards PRPLL initialization device");
    size_t free{}, capacity{};
    runtime(cudaMemGetInfo(&free, &capacity), "query Edwards PRPLL initialization memory");
    const size_t needed = candidate.buffer_bytes + size_t(map::Slots) * candidate.length * sizeof(Word) +
                          size_t(candidate.length) * sizeof(uint32_t);
    if (needed > memory_budget(free, options.memory_mib))
        throw BudgetError("Edwards PRPLL curve initialization exceeds the device memory budget");
    const std::vector<int16_t> digits;
    const std::vector<uint32_t> points;
    EdwardsNaf naf{2, digits, points};
    Run run;
    Replay replay(device, path, candidate, exact, naf, points, 0, run, true);
    if (sigmas.size() == 1)
        return replay.initialize_curve(sigmas.front(), modulus);
    using Seeds = DeviceEdwardsSeeds;
    const size_t words = (p + 31) / 32;
    Seeds seeds;
    seeds.status.reserve(sigmas.size());
    seeds.values.resize(Seeds::FieldCount * sigmas.size() * words);
    for (size_t lane = 0; lane < sigmas.size(); ++lane) {
        const auto single = replay.initialize_curve(sigmas[lane], modulus);
        seeds.status.push_back(single.status.front());
        seeds.auxiliary_ms += single.auxiliary_ms;
        seeds.projective_ms += single.projective_ms;
        seeds.inverse_ms += single.inverse_ms;
        seeds.inverse_device_ms += single.inverse_device_ms;
        seeds.inverse_device_curves += single.inverse_device_curves;
        seeds.normalize_ms += single.normalize_ms;
        if (single.status.front())
            continue;
        for (unsigned field = 0; field < Seeds::FieldCount; ++field)
            std::copy_n(single.values.data() + field * words, words,
                        seeds.values.data() + (field * sigmas.size() + lane) * words);
    }
    return seeds;
}

static Run run_prpll_batch(int device, unsigned p, unsigned curves, const std::vector<uint32_t>& initial,
                           const EdwardsNaf& naf, const ecm_stage1::Stage1NttOptions& options,
                           const Control& control, unsigned samples) {
    const auto setup = Clock::now();
    const unsigned limbs = (p + 31) / 32;
    if (naf.window < 2 || naf.window > 12)
        throw std::invalid_argument("Edwards PRPLL NAF window must be between 2 and 12");
    const bool tune_sample = control.sample_target_ms != 0;
    const size_t stride = size_t(curves) * limbs;
    // Tune samples broadcast one calibration point and seed to all curves.
    const size_t input_stride = tune_sample ? limbs : stride;
    if (!curves || curves > ecm_stage1::stage1_ntt_max_curves || !naf.build_dictionary ||
        initial.size() != 3 * input_stride || naf.dictionary.size() != 3 * input_stride || naf.digits.empty() ||
        control.resume > naf.digits.size())
        throw std::invalid_argument("invalid Edwards PRPLL input");

    PrpllCandidate candidate{};
    const auto path = edwards_prpll_plan(device, p, options, candidate);
    runtime(cudaSetDevice(device), "select Edwards PRPLL device");
    size_t free{}, capacity{};
    runtime(cudaMemGetInfo(&free, &capacity), "query Edwards PRPLL memory");
    const ReplayMemory memory(candidate, naf.window, naf.digits.size());
    const size_t dictionary_plane_bytes = memory.plane;
    Run result;
    result.length = candidate.length;
    result.digit_bits = candidate.bpw;
    result.budget_bytes = std::min(memory_budget(free, options.memory_mib), control.device_budget.value_or(free));
    if (result.budget_bytes < candidate.shared_bytes)
        throw BudgetError("Edwards PRPLL constant tables exceed the device memory budget");
    const size_t lane_budget = (result.budget_bytes - candidate.shared_bytes) / curves;
    const size_t dict_budget = naf.dictionary_budget ? naf.dictionary_budget / curves : 0;
    const size_t dictionary_workspace = memory.workspace;
    result.dictionary_workspace_bytes = curves * dictionary_workspace;
    const size_t other_bytes = memory.other;
    // The extra multiplication on each signed addition pays for itself on
    // short wide jobs. Keep affine throughput for long jobs and tune samples.
    const bool projective_fits =
        other_bytes + 5 * dictionary_plane_bytes <= lane_budget &&
        (!naf.dictionary_budget || 5 * dictionary_plane_bytes + dictionary_workspace <= dict_budget);
    result.dictionary_projective = !control.sample_target_ms && p >= (1u << 20) && projective_fits &&
                                   std::count_if(naf.digits.begin() + control.resume, naf.digits.end(),
                                                 [](auto digit) { return digit != 0; }) <= 16384;
    const size_t dictionary_bytes = (result.dictionary_projective ? 5 : 4) * dictionary_plane_bytes;
    if (other_bytes + dictionary_bytes > lane_budget ||
        (naf.dictionary_budget && dictionary_bytes + dictionary_workspace > dict_budget))
        throw BudgetError("Edwards PRPLL exceeds the NTT or NAF device memory budget");
    if (!tune_sample)
        ecm_ts_fprintf(
            stdout,
            "stage1_ntt_prpll: type=%u p=%u length=%u fft=%s plan=%s dictionary_bytes=%zu projective=%u batch=%u shared_bytes=%zu\n",
            candidate.type, p, candidate.length, candidate.fft.empty() ? "-" : candidate.fft.c_str(),
            candidate.id.c_str(), curves * dictionary_bytes, unsigned(result.dictionary_projective), curves,
            candidate.shared_bytes);

    const auto unpack = [&](const auto& batch, unsigned lane, auto& point) {
        const size_t offset = tune_sample ? 0 : size_t(lane) * limbs;
        for (unsigned coordinate = 0; coordinate < 3; ++coordinate)
            std::copy_n(batch.data() + coordinate * input_stride + offset, limbs,
                        point.data() + size_t(coordinate) * limbs);
    };
    std::vector<uint32_t> point(3ull * limbs), seed(3ull * limbs);
    std::vector<Run> lanes(curves);
    std::vector<std::unique_ptr<Replay>> replays;
    replays.reserve(curves);
    result.dictionary_status.resize(curves);
    result.owned_bytes = candidate.shared_bytes;
    for (unsigned lane = 0; lane < curves; ++lane) {
        unpack(initial, lane, point);
        unpack(naf.dictionary, lane, seed);
        auto& state = lanes[lane];
        state.budget_bytes = lane_budget;
        state.owned_bytes = other_bytes + dictionary_bytes;
        state.dictionary_projective = result.dictionary_projective;
        const EdwardsNaf lane_naf{naf.window,
                                  naf.digits,
                                  seed,
                                  naf.dictionary_budget ? dict_budget - dictionary_workspace : 0,
                                  true,
                                  {},
                                  naf.check_modulus};
        const auto assets = lane ? replays.front()->assets() : std::make_shared<ecm_prpll::PlanAssets>();
        replays.push_back(std::make_unique<Replay>(device, path, candidate, options, lane_naf, point,
                                                   control.resume, state, false, tune_sample, assets, curves));
        result.owned_bytes += state.owned_bytes;
        result.dictionary_built_on_gpu |= state.dictionary_built_on_gpu;
        result.dictionary_spectra_bytes += state.dictionary_spectra_bytes;
        result.dictionary_device_wall_ms += state.dictionary_device_wall_ms;
        result.dictionary_gpu_ms += state.dictionary_gpu_ms;
        result.dictionary_inverse_ms += state.dictionary_inverse_ms;
    }
    const auto check_dictionaries = [&](bool wait) {
        bool checked = true;
        for (unsigned lane = 0; lane < curves; ++lane) {
            auto& state = lanes[lane];
            if (!replays[lane]->finish_dictionary_check(state, naf.check_modulus, wait))
                checked = false;
            result.dictionary_status[lane] = state.dictionary_status.front();
        }
        return checked;
    };
    const auto ready = [&] {
        return std::find(result.dictionary_status.begin(), result.dictionary_status.end(), 0) !=
               result.dictionary_status.end();
    };
    const auto points = [&] {
        auto all = tune_sample ? std::vector<uint32_t>(3 * stride) : initial;
        for (unsigned lane = 0; lane < curves; ++lane) {
            if (result.dictionary_status[lane])
                continue;
            const auto single = replays[lane]->points();
            for (unsigned coordinate = 0; coordinate < 3; ++coordinate)
                std::copy_n(single.data() + size_t(coordinate) * limbs, limbs,
                            all.data() + coordinate * stride + size_t(lane) * limbs);
        }
        return all;
    };
    // Measure the whole batch on a shared event timeline while each lane
    // runs its own graph and uses independent device storage.
    const auto time = [&](const auto& enqueue) {
        auto& clock = *replays.front();
        cuda(cuEventRecord(clock.begin(), clock.stream()), "start Edwards PRPLL batch slice");
        for (unsigned lane = 0; lane < curves; ++lane) {
            if (result.dictionary_status[lane])
                continue;
            auto& replay = *replays[lane];
            if (lane)
                cuda(cuStreamWaitEvent(replay.stream(), clock.begin(), 0), "start Edwards PRPLL lane");
            enqueue(replay);
            if (lane)
                cuda(cuEventRecord(replay.end(), replay.stream()), "finish Edwards PRPLL lane");
        }
        for (unsigned lane = 1; lane < curves; ++lane) {
            if (!result.dictionary_status[lane])
                cuda(cuStreamWaitEvent(clock.stream(), replays[lane]->end(), 0), "join Edwards PRPLL lane");
        }
        cuda(cuEventRecord(clock.end(), clock.stream()), "finish Edwards PRPLL batch slice");
        cuda(cuEventSynchronize(clock.end()), "wait for Edwards PRPLL batch slice");
        float ms{};
        cuda(cuEventElapsedTime(&ms, clock.begin(), clock.end()), "time Edwards PRPLL batch slice");
        return double(ms);
    };
    size_t remaining{};
    runtime(cudaMemGetInfo(&remaining, &capacity), "observe Edwards PRPLL memory");
    result.observed_bytes = free > remaining ? free - remaining : 0;
    Plan description{};
    description.length = description.digits = candidate.length;
    description.bpw = candidate.bpw;
    description.max_exp = candidate.max_exp;
    description.window = options.window != 0;
    description.source = candidate.type == prpll_323161 ? "prpll-323161" : "prpll-3161";
    description.weighted = true;
    description.pm1_type = candidate.type;
    description.prpll_fft = candidate.fft;
    description.prpll_uses = candidate.uses;
    if (control.describe)
        control.describe(description);
    check_dictionaries(false);
    if (ready() && control.iterations_started)
        control.iterations_started(result.budget_bytes - result.owned_bytes);
    const auto loop = Clock::now();
    result.setup_seconds = std::chrono::duration<double>(loop - setup).count();
    result.completed_bits = control.resume;
    if (control.sample_target_ms) {
        if (std::any_of(result.dictionary_status.begin(), result.dictionary_status.end(),
                        [](auto status) { return status != 0; }))
            return result;
        const auto measure = [&](unsigned blocks) {
            return time([&](const Replay& replay) {
                for (unsigned block = 0; block < blocks; ++block)
                    replay.run_columns(naf.digits, 0, naf.digits.size());
            });
        };
        const auto pilot = measure(1);
        result.points = points();
        result.blocks_per_sample =
            unsigned(std::clamp(std::round(control.sample_target_ms / std::max(.001, pilot)), 1., 1024.));
        for (unsigned sample = 0; sample < samples; ++sample) {
            if (control.poll && control.poll(0).stop) {
                result.stopped = true;
                return result;
            }
            for (unsigned lane = 0; lane < curves; ++lane) {
                unpack(initial, lane, point);
                replays[lane]->reset(point, 0);
            }
            result.device_ms.push_back(measure(result.blocks_per_sample));
            for (const auto& replay : replays)
                replay->check_arithmetic();
        }
        result.completed_bits = unsigned(naf.digits.size());
        return result;
    }
    double device_ms = 0;
    while (result.completed_bits < naf.digits.size()) {
        const bool checked = check_dictionaries(false);
        if (!ready())
            break;
        if (control.poll) {
            const auto action = control.poll(result.completed_bits);
            if (action.stop && !checked)
                check_dictionaries(true);
            if (!ready())
                break;
            if (action.save && (checked || action.stop) && control.checkpoint)
                control.checkpoint(result.completed_bits, points());
            if (action.stop) {
                result.stopped = true;
                break;
            }
        }
        const auto end = std::min<size_t>(result.completed_bits + 32ull, naf.digits.size());
        device_ms +=
            time([&](const Replay& replay) { replay.run_columns(naf.digits, result.completed_bits, end); });
        result.completed_bits = unsigned(end);
    }
    check_dictionaries(true);
    for (unsigned lane = 0; lane < curves; ++lane) {
        const auto& state = lanes[lane];
        result.dictionary_root_check_ms += state.dictionary_root_check_ms;
        if (result.dictionary_status[lane] != 1)
            continue;
        result.dictionary_factors.resize(stride);
        std::copy_n(state.dictionary_factors.data(), limbs,
                    result.dictionary_factors.data() + size_t(lane) * limbs);
    }
    if (!ready()) {
        result.completed_bits = control.resume;
        result.points = initial;
        result.wall_ms = result.device_ms = {0.};
        result.stopped = false;
        return result;
    }
    const auto readback = Clock::now();
    result.wall_ms.push_back(std::chrono::duration<double, std::milli>(readback - loop).count());
    result.device_ms.push_back(device_ms);
    if (!result.stopped)
        result.points = points();
    result.readback_seconds = std::chrono::duration<double>(Clock::now() - readback).count();
    return result;
}

Run edwards_prpll_naf(int device, unsigned p, unsigned curves, const std::vector<uint32_t>& initial,
                      const EdwardsNaf& naf, const ecm_stage1::Stage1NttOptions& options, const Control& control,
                      unsigned samples) {
    if (options.edwards_prpll_type() != prpll_323161 || control.sample_target_ms)
        return run_prpll_batch(device, p, curves, initial, naf, options, control, samples);

    auto guarded = control;
    auto exact = control;
    std::vector<uint32_t> verified;
    if (control.checkpoint)
        guarded.checkpoint = [&](unsigned cursor, const auto& points) {
            control.checkpoint(cursor, points);
            exact.resume = cursor;
            verified = points;
        };
    try {
        return run_prpll_batch(device, p, curves, initial, naf, options, guarded, samples);
    } catch (const ecm_prpll::HybridRejected& error) {
        ecm_ts_fprintf(stdout, "stage1_ntt_prpll_retry: p=%u batch=%u resume=%u from=74 to=71 (%s)\n", p, curves,
                       exact.resume, error.what());
    }
    auto fallback = options;
    fallback.convolution = ecm_stage1::NttConvolution::Prpll3161;
    fallback.length = fallback.bpw = 0;
    fallback.prpll_fft.clear();
    fallback.prpll_uses.clear();
    fallback.prpll_plan.clear();
    return run_prpll_batch(device, p, curves, verified.empty() ? initial : verified, naf, fallback, exact,
                           samples);
}
} // namespace ecm_mersenne_ntt
