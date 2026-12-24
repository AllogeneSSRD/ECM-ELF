#pragma once
#include "ecm/stage1/selection.h"
#include <atomic>
#include <cstdint>
#include <gmp.h>
#include <mutex>
#include <vector>

namespace indicators {
class ProgressBar;
}

namespace ecm_stage1 { struct Stage1Request; }

namespace ecm_cpu_stage1 {
extern std::mutex g_stage1_out_mutex;
extern std::atomic<uint32_t> g_stage1_done;
int to_ifma_field_mode(ecm_stage1::SimdReduction);
int driver_simd_isa_ok();
bool freeze_cpu_implementation_policy(const ecm_stage1::Stage1Request&, ecm_stage1::Selection&);
void apply_thread_affinity(const std::vector<unsigned>&, uint32_t thread);
void stage1_progress_set(double done, uint32_t total);

// One per live callback context. Only the selected batch publishes telemetry.
// Updates share the output lock with the task progress line.
class BatchProgress {
    bool selected_ = false;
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
