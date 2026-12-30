#pragma once

#include "ecm/stage1/task.h"
#include "ecm/stage1/progress.h"
#include "io/worktodo.h"
#include <chrono>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace ecm_pm1 {
struct Outcome {
    bool completed = false;
    std::string factor; // A proper divisor of the target cofactor, in decimal.
    bool whole_target = false;
    uint64_t save_hash = 0;
};

// Read only the contiguous Pminus1 prefix starting at the selected queue row.
std::vector<Pm1Task> batch_prefix(const std::string& path, size_t source_line, Pm1Task first,
                                  const ecm_stage1::Stage1NttOptions&);
std::vector<Pm1Task> refill_prefix(const std::string& path, int worker, WorktodoSelection,
                                   const std::vector<const Pm1Task*>& active, size_t vacancies,
                                   const std::function<bool(unsigned)>& accepts);

class BatchProgress {
    using Clock = std::chrono::steady_clock;

    struct Lane {
        uint64_t cursor = 0, total = 0, old_b1 = 0, target_b1 = 0;
        uint64_t b1_old = 0, b1_target = 0, b1_done = 0, b1_total = 0;
        const char* phase = nullptr;
        ecm_stage1_gpu_progress::SpeedWindow speed{};
        unsigned p = 0;
        Clock::time_point last{}, b1_begin{}, b1_last{};
        bool active = false;
        bool b1_reported = false;
        ecm_log::IterationSegment segment;
        std::string ntt;
    };

    std::vector<Lane> lanes_;
    std::mutex mutex_;
    Clock::time_point begin_{};
    size_t head_ = 0;
    void report(size_t index, bool force);

  public:
    explicit BatchProgress(size_t lanes) : lanes_(lanes) {}

    void admit(size_t lane, unsigned p);
    void retire(size_t lane);
    void pool(size_t active, size_t head, const Pm1Task* focus, uint64_t b2);
    void ready(size_t lane, std::string ntt);
    void segment(size_t lane, ecm_log::IterationSegment interval);
    void start(size_t lane, uint64_t done, uint64_t total, uint64_t old_b1, uint64_t target_b1, const char* phase);
    void update(size_t lane, uint64_t done, double block_ms);
    void b1_start(size_t lane, uint64_t old_b1, uint64_t target_b1);
    void b1_update(size_t lane, uint64_t done, uint64_t total);
};

Outcome run(const Pm1Task&, uint64_t b2, const ecm_stage1::Stage1Options&, const std::filesystem::path& owl_root,
            const std::filesystem::path& prime95_dir, BatchProgress&, size_t lane);
} // namespace ecm_pm1
