#pragma once

#include <cstdint>

namespace ecm_stage1 {

struct Stage1Identity;
enum class CurveModel;

// Validate the complete sequence first + [0, curves), without unsigned wrap.
bool sigma_batch_fits(uint64_t first, uint32_t curves, uint64_t minimum = 0,
                      uint64_t maximum = UINT64_MAX) noexcept;
bool montgomery_sigma_batch_fits(uint64_t first, uint32_t curves, int param) noexcept;

// Historical independent sampler: 6 <= sigma < 2^53. Shares process rand state;
// callers must generate before launching worker threads. Not a full-u64 sampler.
uint64_t random_sigma53();

// Choose a starting value whose last lane still fits uint32_t. PARAM2 uses
// minimum=2; PARAM3 uses minimum=1. Requires curves > 0 and a nonempty range.
uint32_t random_sigma32(uint32_t curves, uint32_t minimum = 1);

// Sample one Edwards seed per task. Derivation is a separate, stable permutation.
uint64_t edwards_task_seed(uint32_t worker);
inline uint64_t edwards_curve_sigma(uint64_t seed, uint32_t index) noexcept {
    constexpr uint64_t edwards_sigma_mask = (uint64_t{1} << 53) - 1;
    constexpr uint64_t edwards_sigma_count = edwards_sigma_mask - 5;
    uint64_t value = (seed - 6 + index) % edwards_sigma_count + 6;
    // Cycle-walk the original NTT permutation to exclude values 0 through 5.
    // Existing NTT checkpoint seeds depend on this exact mapping.
    do {
        value = ((value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull) & edwards_sigma_mask;
        value = ((value ^ (value >> 27)) * 0x94d049bb133111ebull) & edwards_sigma_mask;
        value ^= value >> 31;
    } while (value < 6);
    return value;
}

// A nonzero saved value must already have passed the caller's checkpoint
// validation. These functions neither read checkpoints nor resolve conflicts.
// Independent curves and contiguous Montgomery batches retain separate policies.
uint64_t select_curve_sigma(uint64_t saved, bool fixed, uint64_t first, uint32_t index);
uint64_t select_batch_sigma(uint64_t saved, bool fixed, uint64_t first,
                          uint32_t curves, int param);

// Select in curve index order. Stored sigmas retain their curve identity.
class CurveSigmas {
public:
    CurveSigmas(const Stage1Identity& identity, CurveModel curve);
    uint64_t next(uint64_t saved, uint32_t index);

    // Persist the generator separately from the actual per-lane values.
    // A fresh independent CPU job uses the versioned 53-bit permutation.
    template<class Checkpoint>
    uint64_t next(Checkpoint& checkpoint, uint64_t saved, uint32_t index) {
        const uint32_t mode = independent_ ? 2 : 1;
        if (!index && !first_) first_ = checkpoint.seed(mode);
        if (!index && !saved && independent_ && !first_) first_ = edwards_task_seed(worker_);
        const auto value = !saved && independent_ && first_ ? edwards_curve_sigma(first_, index)
                                                           : next(saved, index);
        if (!index && !saved) checkpoint.set_seed(mode, first_);
        return checkpoint.sigma(index, value);
    }
private:
    bool edwards_;
    bool independent_;
    uint64_t first_;
    uint32_t worker_;
};

} // namespace ecm_stage1

// Historical exported C ABI, including its curves=0/UINT32_MAX return value.
extern "C" uint32_t gpu_pick_random_sigma(uint32_t curves);
