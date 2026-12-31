#pragma once

#include "ecm/stage2_gw_abi.h"
#include "io/pm1_saves.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace ecm_pm1_stage2 {

struct RunOptions {
    unsigned p = 0;
    uint64_t b1 = 0;              // Requested B1 (0 = accept save's B_done)
    uint64_t b2 = 0;              // Explicit target B2 (> B1); 0 is rejected (no auto-B2)
    uint64_t b2_start = 0;        // Optional B2_start (>= B1)
    std::vector<std::string> known_factors;
    std::filesystem::path save_path;
    unsigned threads = 1;
    uint64_t memory_mib = 4096;
    uint64_t forced_d = 0;
    uint32_t compress_mode = 2;   // 0=off, 1=transpose, 2=transpose+compress
    uint32_t checkpoint_seconds = 600;
    bool dry_run = false;
    bool gw_check = false;
    bool quiet = false;
    bool skip_stage1_gcd = false; // Like Prime95 Stage1GCD=-1
    bool keep_save = true;
    std::vector<ecm_gw_fft_layout> fft_layouts;
    int (*stop)() = nullptr;
    std::function<void(const ecm_gw_pm1_progress_v1&)> on_progress;
};

struct RunOutcome {
    bool completed = false;
    bool already_covered = false;
    bool whole_target = false;
    int factor_stage = 0;         // 0=NF, 1=Stage1/invx, 2=Stage2
    std::string factor;
    uint64_t actual_b1 = 0;
    uint64_t actual_b2 = 0;
    ecm_gw_pm1_stats_v1 stats{};
    double gcd_seconds = 0.0;
    std::string more_info_json;
};

RunOutcome run_pm1_stage2(const RunOptions& opt);

enum class QueueTaskStatus {
    Completed = 0, // Finished and advanced worktodo
    Stopped = 1,   // Stopped cleanly with checkpoint saved; worktodo retained
    Retained = 2,  // Missing save or unready config; worktodo retained
    Invalid = 3,   // Malformed Pminus1= assignment
};

struct QueueTaskRequest {
    std::string raw_line;
    std::filesystem::path ini_dir;
    std::filesystem::path saves_dir;
    std::filesystem::path sync_dir;
    std::filesystem::path worktodo;
    std::filesystem::path finished;
    std::filesystem::path submission;
    int worker = 1;
    unsigned threads = 1;
    uint64_t memory_mib = 4096;
    uint64_t b2_ratio = 0;
    uint32_t checkpoint_seconds = 600;
    bool prp_cf_auto = false;
    bool dry_run = false;
    std::string user;
    std::string computer;
    std::vector<ecm_gw_fft_layout> fft_layouts;
    int (*stop)() = nullptr;
    std::function<void(const std::string&, bool)> report; // (message, is_error)
};

QueueTaskStatus run_pm1_queue_task(const QueueTaskRequest& req);

} // namespace ecm_pm1_stage2
