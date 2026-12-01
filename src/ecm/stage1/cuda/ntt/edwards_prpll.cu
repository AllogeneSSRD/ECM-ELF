// SPDX-License-Identifier: GPL-3.0-only
#include "ladder.h"
#include "pm1_prpll.h"
#include "prpll_plan_runtime.h"
#include "ecm/platform/logging.h"
#include <cuda_runtime.h>
#include <chrono>
#include <cstring>
#include <memory>

namespace ecm_mersenne_ntt {
namespace {
using namespace ecm_prpll;
using Clock = std::chrono::steady_clock;
using Word = int64_t;

constexpr unsigned block_size = 256;
constexpr unsigned predecessor_bits = 20;
constexpr unsigned predecessor_mask = (1u << predecessor_bits) - 1;
constexpr unsigned width_bits = 6;
constexpr unsigned width_mask = (1u << width_bits) - 1;

enum Register { X, Y, Z, XX, YY, CC, Cross, E, F, G, H, T, Sum, Qx, Qy, Qdt, Qsum, register_count };

void runtime(cudaError_t rc, const char* operation) {
    if (rc != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(rc));
}

// Split each signed word at its own mixed-radix boundary and add the
// predecessor's small carry, including the wrap from bit p back to bit 0.
// This leaves balanced words plus at most a few units of deferred carry,
// within the replay plan's centered CRT input bound.
__global__ void combine(Word* out, const Word* a, const Word* b, const Word* c,
                        const uint32_t* layout, unsigned n, int b_sign, int c_sign) {
    const unsigned at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n) return;
    const unsigned placement = layout[at];
    const unsigned previous = placement & predecessor_mask;
    const unsigned wide = (placement >> predecessor_bits) & width_mask;
    const unsigned previous_wide = placement >> (predecessor_bits + width_bits);
    const auto value = a[at] + b_sign * b[at] + c_sign * c[at];
    const auto before = a[previous] + b_sign * b[previous] + c_sign * c[previous];
    const Word half = Word{1} << (wide - 1);
    const Word before_half = Word{1} << (previous_wide - 1);
    const Word low = ((value + half) & (2 * half - 1)) - half;
    out[at] = low + ((before + before_half) >> previous_wide);
}

__global__ void select_dictionary(Word* out, const Word* table, const int16_t* digits,
                                  const unsigned* cursor, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4u * n) return;
    const int digit = digits[*cursor];
    const unsigned entry = unsigned(digit > 0 ? digit : -digit) / 2;
    out[i] = table[size_t(entry) * 4 * n + i];
}

__global__ void advance(unsigned* cursor) { ++*cursor; }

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

class Replay {
    Session gpu;
    ecm_prpll::Plan plan;
    Buffer registers, dictionary, layout, digits, cursor;
    std::array<Phase,3> steps;
    std::array<std::unique_ptr<Graph>,3> graphs;
    const bool graph_mode;

    size_t words_bytes() const { return plan.input.bytes; }
    CUdeviceptr slot(Register reg) const { return registers.address + reg * words_bytes(); }

    void upload_bytes(CUdeviceptr out, const void* value, size_t bytes) const {
        runtime(cudaMemcpyAsync(reinterpret_cast<void*>(out), value, bytes, cudaMemcpyHostToDevice,
                                reinterpret_cast<cudaStream_t>(gpu.stream)), "upload Edwards PRPLL buffer");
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
            map[physical[i]] = physical[prev] | (widths[i] << predecessor_bits) |
                (widths[prev] << (predecessor_bits + width_bits));
        }
        upload_bytes(layout.address, map.data(), layout.bytes);
        cuda(cuStreamSynchronize(gpu.stream), "finish Edwards PRPLL word layout");
    }

    void upload(CUdeviceptr dest, const uint32_t* limbs) {
        std::vector<uint8_t> bytes(plan.geometry.bytes());
        std::memcpy(bytes.data(), limbs, bytes.size());
        transpose(dest, expand(plan.geometry, bytes));
    }

    void append_product(Phase& sequence, const char* phase, Register out, Register left, Register right) {
        unsigned input_nodes = 0;
        for (auto launch : plan.phases.at(phase)) {
            for (size_t i = 0; i < launch.args.size(); ++i) {
                if (!(launch.bufferArgs & (1u << i))) continue;
                auto& arg = launch.args[i];
                if (arg == plan.current.address) {
                    // The first forward reads the left operand. Carry writes
                    // directly to the destination, even when they are distinct.
                    const bool read = i == 1 && launch.symbol == "fftP";
                    input_nodes += read;
                    arg = slot(read ? left : out);
                } else if (arg == plan.right.address) {
                    arg = slot(right);
                }
            }
            sequence.push_back(std::move(launch));
        }
        if (input_nodes != 1)
            throw std::runtime_error("unsupported Edwards PRPLL product entry point");
    }

    Phase make_step(int sign) {
        Phase phase;
        const auto square = [&](Register out, Register in) {
            append_product(phase, "single1", out, in, in);
        };
        const auto product = [&](Register out, Register left, Register right) {
            append_product(phase, "multiply", out, left, right);
        };
        const unsigned n = plan.geometry.n;
        const unsigned blocks = (n + block_size - 1) / block_size;
        const auto sum = [&](Register out, Register a, Register b, int b_sign,
                             Register c = X, int c_sign = 0) {
            // Use b again for two-operand expressions to keep every read valid.
            const auto third = c_sign ? c : b;
            phase.push_back(kernel(reinterpret_cast<const void*>(combine), blocks, block_size,
                {slot(out), slot(a), slot(b), slot(third), layout.address, n,
                 uint64_t(uint32_t(b_sign)), uint64_t(uint32_t(c_sign))}));
        };
        const auto finish = [&] {
            product(X, E, F);
            product(Y, G, H);
            product(Z, F, G);
        };

        square(XX, X);
        square(YY, Y);
        square(CC, Z);
        product(Cross, X, Y);
        sum(E, Cross, Cross, 1);
        sum(G, XX, YY, 1);
        sum(H, XX, YY, -1);
        sum(F, G, CC, -1, CC, -1);
        finish();
        if (sign) {
            product(T, E, H);
            phase.push_back(kernel(reinterpret_cast<const void*>(select_dictionary), 4 * blocks, block_size,
                {slot(Qx), dictionary.address, digits.address, cursor.address, n}));
            sum(Sum, Y, X, sign);
            product(XX, X, Qx);
            product(YY, Y, Qy);
            product(CC, T, Qdt);
            product(Cross, Sum, Qsum);
            if (sign > 0) sum(E, Cross, XX, -1, YY, -1);
            else sum(E, YY, XX, -1, Cross, -1);
            sum(F, Z, CC, -sign);
            sum(G, Z, CC, sign);
            sum(H, YY, XX, -sign);
            finish();
        }
        phase.push_back(kernel(reinterpret_cast<const void*>(advance), 1, 1, {cursor.address}));
        return phase;
    }

public:
    Replay(int device, const std::filesystem::path& path, const PrpllCandidate& candidate,
           const ecm_stage1::Stage1NttOptions& options,
           const EdwardsNaf& naf, const std::vector<uint32_t>& initial, unsigned start)
        : plan(gpu, path, device, true, false, options.prpll_l2), graph_mode(options.window != 0) {
        const auto n = plan.geometry.n;
        if (plan.geometry.p != candidate.p || n != candidate.length || plan.type != pm1_prpll_3161 ||
            !plan.current.address || !plan.right.address)
            throw std::runtime_error("Edwards PRPLL plan changed during selection");
        const unsigned limbs = (plan.geometry.p + 31) / 32;
        registers = allocate(gpu, register_count * words_bytes());
        dictionary = allocate(gpu, (naf.dictionary.size() / limbs) * words_bytes());
        layout = allocate(gpu, n * sizeof(uint32_t));
        digits = allocate(gpu, naf.digits.size() * sizeof(int16_t));
        cursor = allocate(gpu, sizeof(start));
        init_layout();
        upload_bytes(digits.address, naf.digits.data(), digits.bytes);
        upload_bytes(cursor.address, &start, sizeof(start));
        for (Register reg : {X, Y, Z}) upload(slot(reg), initial.data() + reg * limbs);
        for (size_t at = 0; at < naf.dictionary.size(); at += limbs)
            upload(dictionary.address + (at / limbs) * words_bytes(), naf.dictionary.data() + at);
        for (int sign : {0, 1, -1}) {
            const size_t index = sign + 1;
            steps[index] = make_step(sign);
            if (graph_mode) {
                graphs[index] = std::make_unique<Graph>();
                gpu.prepare(*graphs[index], {&steps[index]});
            }
        }
    }

    void step(int digit) const {
        const unsigned index = digit > 0 ? 2 : digit == 0 ? 1 : 0;
        if (graph_mode) gpu.run(*graphs[index]);
        else gpu.runDirect(steps[index]);
    }

    CUstream stream() const { return gpu.stream; }
    CUevent begin() const { return gpu.start; }
    CUevent end() const { return gpu.stop; }

    std::vector<uint32_t> points() const {
        const unsigned limbs = (plan.geometry.p + 31) / 32;
        std::vector<uint32_t> points(3ull * limbs);
        std::vector<Word> words(plan.geometry.n);
        for (Register reg : {X, Y, Z}) {
            cuda(cuMemsetD8Async(plan.checksum.address, 0, plan.checksum.bytes, gpu.stream), "reset PRPLL checksum");
            gpu.runDirect(point_io("decode", slot(reg)));
            cuda(cuStreamSynchronize(gpu.stream), "finish Edwards PRPLL residue decode");
            uint64_t sum{};
            cuda(cuMemcpyDtoH(words.data(), plan.input.address, words_bytes()), "read Edwards PRPLL words");
            cuda(cuMemcpyDtoH(&sum, plan.checksum.address, sizeof(sum)), "read Edwards PRPLL checksum");
            if (std::accumulate(words.begin(), words.end(), uint64_t{}) != sum)
                throw std::runtime_error("Edwards PRPLL residue checksum mismatch");
            const Word limit = Word{1} << (plan.geometry.maxWordBits() + 1);
            if (std::any_of(words.begin(), words.end(), [=](Word word) { return word < -limit || word > limit; }))
                throw std::runtime_error("Edwards PRPLL exit words exceeded the deferred-carry bound");
            const auto bytes = compact(plan.geometry, words);
            std::memcpy(points.data() + reg * limbs, bytes.data(), bytes.size());
        }
        return points;
    }
};
} // namespace

Run edwards_prpll_naf(int device, unsigned p, const std::vector<uint32_t>& initial, const EdwardsNaf& naf,
                      const ecm_stage1::Stage1NttOptions& options, const Control& control) {
    const auto setup = Clock::now();
    const unsigned limbs = (p + 31) / 32;
    if (naf.window < 2 || naf.window > 12)
        throw std::invalid_argument("Edwards PRPLL NAF window must be between 2 and 12");
    const unsigned entries = 1u << (naf.window - 2);
    if (initial.size() != 3ull * limbs || naf.dictionary.size() != 4ull * entries * limbs ||
        naf.build_dictionary || naf.digits.empty() || control.resume > naf.digits.size())
        throw std::invalid_argument("invalid Edwards PRPLL input");

    PrpllCandidate candidate{};
    const auto path = edwards_prpll_plan(device, p, options, candidate);
    runtime(cudaSetDevice(device), "select Edwards PRPLL device");
    size_t free{}, capacity{};
    runtime(cudaMemGetInfo(&free, &capacity), "query Edwards PRPLL memory");
    const size_t dictionary_bytes = 4ull * entries * candidate.length * sizeof(Word);
    Run result;
    result.length = candidate.length;
    result.digit_bits = candidate.bpw;
    result.budget_bytes = memory_budget(free, options.memory_mib);
    result.owned_bytes = candidate.buffer_bytes + register_count * candidate.length * sizeof(Word) +
        dictionary_bytes + candidate.length * sizeof(uint32_t) + naf.digits.size() * sizeof(int16_t) + sizeof(unsigned);
    if (result.owned_bytes > result.budget_bytes ||
        (naf.dictionary_budget && dictionary_bytes > naf.dictionary_budget))
        throw BudgetError("Edwards PRPLL exceeds the NTT or NAF device memory budget");
    ecm_ts_fprintf(stdout, "stage1_ntt_prpll: type=71 p=%u length=%u fft=%s plan=%s dictionary_bytes=%zu\n",
                    p, candidate.length, candidate.fft.empty() ? "-" : candidate.fft.c_str(),
                    candidate.id.c_str(), dictionary_bytes);

    Replay replay(device, path, candidate, options, naf, initial, control.resume);
    size_t remaining{};
    runtime(cudaMemGetInfo(&remaining, &capacity), "observe Edwards PRPLL memory");
    result.observed_bytes = free > remaining ? free - remaining : 0;
    Plan description{};
    description.length = description.digits = candidate.length;
    description.bpw = candidate.bpw;
    description.max_exp = candidate.max_exp;
    description.window = options.window != 0;
    description.source = "prpll-3161";
    description.weighted = true;
    description.pm1_type = pm1_prpll_3161;
    if (control.describe) control.describe(description);
    if (control.iterations_started) control.iterations_started(result.budget_bytes - result.owned_bytes);
    const auto loop = Clock::now();
    result.setup_seconds = std::chrono::duration<double>(loop - setup).count();
    result.completed_bits = control.resume;
    double device_ms = 0;
    while (result.completed_bits < naf.digits.size()) {
        if (control.poll) {
            const auto action = control.poll(result.completed_bits);
            if (action.save && control.checkpoint) control.checkpoint(result.completed_bits, replay.points());
            if (action.stop) {
                result.stopped = true;
                break;
            }
        }
        const auto end = std::min<size_t>(result.completed_bits + 32ull, naf.digits.size());
        cuda(cuEventRecord(replay.begin(), replay.stream()), "start Edwards PRPLL slice");
        for (auto at = result.completed_bits; at < end; ++at) replay.step(naf.digits[at]);
        cuda(cuEventRecord(replay.end(), replay.stream()), "finish Edwards PRPLL slice");
        cuda(cuEventSynchronize(replay.end()), "wait for Edwards PRPLL slice");
        float slice_ms{};
        cuda(cuEventElapsedTime(&slice_ms, replay.begin(), replay.end()), "time Edwards PRPLL slice");
        device_ms += slice_ms;
        result.completed_bits = unsigned(end);
    }
    const auto readback = Clock::now();
    result.wall_ms.push_back(std::chrono::duration<double, std::milli>(readback - loop).count());
    result.device_ms.push_back(device_ms);
    if (!result.stopped) result.points = replay.points();
    result.readback_seconds = std::chrono::duration<double>(Clock::now() - readback).count();
    return result;
}
} // namespace ecm_mersenne_ntt
