#pragma once

#include "../stage1/montgomery/scalar_montgomery.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include "ecm/stage1/task.h"
#include "../../common/curve/edwards_init.h"
#include "ecm/stage1/gwnum_abi.h"
#include "stage1_layout.h"
#include "../stage1/edwards/scalar_edwards.h"

// Production and tuning must budget identical dictionaries and use the same
// block boundaries (notably for the alternate 3K Edwards formula).
GwnumPlanInfo gwnum_plan_info(unsigned exponent, const ecm_gw_fft_layout& layout = {});

inline uint64_t gwnum_worker_bytes(size_t bits, uint64_t entries, const GwnumPlanInfo& plan) {
    const auto limb_bytes = (uint64_t(bits) + 63) / 64 * 8;
    constexpr uint64_t reserve = 2ull << 20;
    if (!plan.operand_bytes || !entries)
        return reserve + (256 + 48 * entries) * (limb_bytes + 256);
    // A native dictionary has three spectra per entry and a blocked prefix.
    // Budget the retained plan even during degenerate denominator replay:
    // four packed coordinates and five GMP values with double-width capacity.
    const auto prefix = std::min<uint64_t>(entries, 15 + entries / 16);
    const auto fft = (64 + 3 * entries + prefix) * (uint64_t(plan.operand_bytes) + 256);
    const auto replay = (128 + 16 * entries) * (limb_bytes + 256);
    return reserve + plan.setup_bytes + fft + replay;
}

inline uint32_t edwards_chunk_bits(size_t scalar_bits, size_t bits, bool gwnum) {
    return uint32_t(std::clamp<size_t>(scalar_bits / 512, gwnum && bits <= 65536 ? 1024 : 64, 4096));
}

// A tuning request is worker-local. A null request runs the full scalar.
struct GwnumLoopProbe {
    using Clock = std::chrono::steady_clock;
    size_t warmup = 0, iterations = 0;
    unsigned duration_ms = 0; // zero selects a fixed number of iterations
    unsigned segments = 1;

    // A fixed-size sample may splice disjoint scalar ranges. Spread the
    // skipped columns uniformly between ranges, including both endpoints.
    // The returned run never crosses a gap. Positions exclude ladder's MSB.
    struct Span { size_t offset, count; };
    Span span(size_t total, size_t offset, size_t count) const {
        if (segments == 1 || offset < warmup) return {offset, count};
        const size_t pos = offset - warmup;
        const size_t part = pos * segments / iterations;
        const size_t end = ((part + 1) * iterations + segments - 1) / segments;
        const size_t gap = (total - warmup - iterations) * part / (segments - 1);
        return {offset + gap, std::min(count, end - pos)};
    }
    ecm_gw_fft_layout layout{};
    std::function<void()> synchronize;
    Clock::time_point begin{}, end{};
    uint32_t length = 0;
    double roundoff = 0;
};

// Immutable arithmetic input and per-batch production counters.
struct GwnumTarget {
    mutable std::atomic<uint64_t> iterations{0}, nanoseconds{0};
    mutable std::atomic<bool> reported_layout{false};
    void report_loop(const char* curve, unsigned threads, int window) const;
    ecm_gw_fft_layout layout{};
    uint64_t recovery_budget = 0; // per worker, including the current plan
    unsigned exponent = 0;
    std::vector<uint32_t> modulus;
    GwnumTarget(mpz_srcptr n, const ecm_stage1::Stage1Identity& identity, bool enabled);
};

// Null on success. The optional DLL is loaded only on the first GWNUM request.
const char* mont_stage1_gwnum_load_error();
const char* edwards_stage1_gwnum_load_error();
bool gwnum_has_native_dictionary(unsigned exponent);

// Measured starting windows for the native Mersenne dictionary. The
// table doubles at each step, so short chains keep smaller dictionaries.
inline int gwnum_auto_window(unsigned exponent, double b1) {
    if (b1 < 5000 || exponent > 65536 || !gwnum_has_native_dictionary(exponent)) return 6;
    if (b1 < 10000) return 7;
    if (b1 < 20000) return 8;
    if (b1 < 50000) return 9;
    return 10;
}

class GwnumEdwards final : public EdwardsNafEngine {
    const GwnumTarget& target;
    ecm_edwards::GwnumInitialization auxiliary;
    const ecm_gwnum_naf_api* api = nullptr;
    void* plan = nullptr;
    unsigned entries = 0;
    GwnumLoopProbe* probe;

public:
    GwnumEdwards(const GwnumTarget& input, mpz_srcptr n, GwnumLoopProbe* sample = nullptr)
        : target(input), auxiliary(n, input.exponent), probe(sample) {}
    GwnumEdwards(const GwnumEdwards&) = delete;
    GwnumEdwards& operator=(const GwnumEdwards&) = delete;
    ~GwnumEdwards() override { if (plan) api->destroy(plan); }
    void prepare(ecm_edwards::CurveSeed& seed, mpz_srcptr n, uint64_t sigma) {
        seed.prepare(n, sigma, auxiliary);
    }
    Result multiply(mpz_ptr x, mpz_ptr y, mpz_ptr z, mpz_ptr factor, mpz_srcptr n,
                    const ecm_edwards::CurveSeed& seed, const EdwardsNafPlan& naf,
                    uint32_t chunk, const edwards_checkpoint_t* resume,
                    edwards_checkpoint_t& current, edwards_progress_fn progress, void* ctx) override;
};

// GWNUM implementation of the PARAM0 binary ladder. Checkpoints use the
// same plain-domain coordinates and bit offsets as mont_stage1_curve_bits_ex.
int mont_stage1_curve_gwnum_bits_ex(mpz_t factor, mpz_t Qx, mpz_t Qz, const mpz_t N,
                                   uint64_t sigma, const uint8_t* bits, size_t nbits,
                                   size_t start_bit, mont_ladder_state_t* st,
                                   mont_progress_fn cb, void* cb_ctx, size_t chunk_bits,
                                   const GwnumTarget& target, GwnumLoopProbe* probe = nullptr);
