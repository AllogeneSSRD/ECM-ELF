#pragma once
#include "ecm/stage1/selection.h"
#include <atomic>
#include <cstdint>
#include <gmp.h>
#include "ecm/stage1/progress.h"
#include <algorithm>
#include <mutex>
#include <vector>

namespace indicators {
class ProgressBar;
}

namespace ecm_stage1 {
struct Stage1Identity;
struct Stage1Request;
}

namespace ecm_cpu_stage1 {
extern std::mutex g_stage1_out_mutex;
int to_ifma_field_mode(ecm_stage1::SimdReduction);
int driver_simd_isa_ok();
ecm_stage1::CpuImplementationCapabilities probe_cpu_implementation_capabilities(
    mpz_srcptr modulus, const ecm_stage1::Stage1Identity& identity, double b1,
    ecm_stage1::CurveModel curve);
bool freeze_cpu_implementation_policy(const ecm_stage1::Stage1Request&, ecm_stage1::Selection&);
// Display accounting only. A negative slot marks a confirmed completion.
// The caller serializes updates and snapshots with g_stage1_out_mutex.
class CurveProgress {
    std::vector<double> fractions_;
    double restored_ = 0, earned_ = 0;
    uint32_t completed_ = 0;
public:
    explicit CurveProgress(uint32_t count = 0) : fractions_(count) {}
    uint32_t total() const { return static_cast<uint32_t>(fractions_.size()); }
    uint32_t completed() const { return completed_; }
    double earned() const { return earned_; }
    double work() const {
        return completed_ == total() ? total() : std::min<double>(total(), restored_ + earned_);
    }
    void advance(uint32_t id, double fraction, bool restored = false) {
        auto& previous = fractions_.at(id);
        if (previous < 0 || !(fraction > previous && fraction <= 1)) return;
        (restored ? restored_ : earned_) += fraction - previous;
        previous = fraction;
    }
    void finish(uint32_t id, bool restored = false) {
        if (fractions_.at(id) < 0) return;
        advance(id, 1, restored);
        fractions_[id] = -1;
        ++completed_;
    }
    double eta(double rate, uint32_t active, double longest, bool known) const {
        if (completed_ == total()) return 0;
        if (active == total() - completed_) return known ? longest : -1;
        if (!(rate > 0)) return -1;
        return std::max(longest, (total() - work()) / rate);
    }
};

void reset_progress(uint32_t total);
void restore_progress(uint32_t first, uint32_t count, double fraction, const bool* inactive = nullptr);
void complete_progress(uint32_t first, uint32_t count, bool restored = false,
                       const uint32_t* indices = nullptr);
void report_progress();

// Each live callback publishes its own batch under the progress output lock.
class BatchProgress {
    uint32_t first_id_ = 0;
    double first_fraction_ = -1, first_time_ = 0;
public:
    BatchProgress() = default;
    BatchProgress(const BatchProgress&) = delete;
    BatchProgress& operator=(const BatchProgress&) = delete;
    ~BatchProgress();
    void sample(double fraction, uint32_t first, uint32_t count = 1,
                const bool* inactive = nullptr, const uint32_t* indices = nullptr);
};

// Own the optional terminal widget; worker callbacks only borrow its lifetime.
class Stage1Progress {
    indicators::ProgressBar* bar_ = nullptr;

public:
    Stage1Progress();
    ~Stage1Progress();
    Stage1Progress(const Stage1Progress&) = delete;
    Stage1Progress& operator=(const Stage1Progress&) = delete;
    void finish() noexcept;
};
} // namespace ecm_cpu_stage1
