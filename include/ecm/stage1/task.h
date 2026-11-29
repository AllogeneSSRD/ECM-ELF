#pragma once
#include "ecm/stage1/ntt_length.h"
#include "ecm/stage1/selection.h"
#include <gmp.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ecm_save { struct Range; struct Naming; }

namespace ecm_stage1 {

// Resolved per-task values, separated by the responsibilities that consume them.
struct Stage1NttOptions {
    unsigned length = 0, bpw = 0, tile = 0, outer_max = 0;
    unsigned profile = 0;
    int window = -1, warp_tail = -1;
    bool weighted = false;
    bool automatic = true;
    unsigned memory_mib = 0;
    std::string tune_file;
    bool tight_weighted_bound = true;
    bool pad_batch = false;
    bool observe_batch = false; // Runtime tuning uses normally scheduled task batches.
    bool allow_known_factors = true;
    enum class MixedLayout { Automatic, Twiddle, Pfa, Coalesced };
    MixedLayout mixed_layout = MixedLayout::Automatic;
    bool fused_radix5_inverse = false;
    bool fused_radix5_forward = false;
    bool runtime_enabled = true;
    unsigned max_batch = stage1_ntt_max_curves;
    unsigned batch_target_percent = 95;
    unsigned naf_gpu_min_bits = 0;
};

struct Stage1ExecutionPreferences {
    Stage1ExecutionPreferences();
    Selection selection{};
    Stage1NttOptions ntt;
    uint32_t stage1_threads;
    uint32_t gpu_init_threads = 0;
    unsigned worker_cpu_count = 0; // 0 leaves the backend's hardware limit in effect.
    std::vector<unsigned> affinity_cpus;
    int naf_w;
    std::optional<int> edwards_doubling;
    unsigned naf_memory_mb = 0;
    std::string cuda_montgomery_chain; // Empty allows the legacy environment fallback.
    unsigned cuda_prac_search = 0; // Zero uses the generated configuration default.
    unsigned cpu_prac_search = 0; // Zero uses the generated configuration default.
    unsigned cuda_slice_depth = 0; // Zero uses the generated configuration default.
    unsigned cuda_thread_block_size = 128;
    bool cuda_low_cpu = false;
    int verbose=0;
    bool ntt_diagnostics = false;
    int device_index;
    std::string gpu_mul_path,gpu_sqr_path,gpu_add_path,gpu_sub_path,gpu_special_mult_path;
};

struct Stage1Identity {
    bool sigma_fixed=false;
    bool random_sigma=true;
    uint64_t fixed_sigma64=0;
    uint32_t sigma_worker=UINT32_MAX; // Reserved sampling input for direct commands.
    bool target_kbnc=false;
    double handoff_k=1.0;
    std::string handoff_k_str="1";
    uint32_t handoff_b=2,handoff_n=0;
    int32_t handoff_c=-1;
    std::string handoff_factors;
    std::string result_user,result_computer,result_aid;
};

struct Stage1Persistence {
    Stage1Persistence();
    std::string save_name_pattern;
    std::string legacy_save_source;
    std::string tmp_dir;
    std::string exponent_cache_dir; // Empty explicitly disables the optional cache.
    unsigned long ckpt_ms;
    unsigned ckpt_backups;
    std::string results_file="stage1_results.jsonl",submission_file="results.json.txt";
    bool retain_completed_checkpoint=false;
};

struct Stage1Options {
    Stage1ExecutionPreferences execution;
    Stage1Identity identity;
    Stage1Persistence persistence;
};

// Synchronous request: N, strings and resolved options are borrowed until
// run_stage1_task returns. Its owned result retains none of these references.
struct Stage1Request {
    mpz_srcptr modulus;
    double b1, b2;
    uint32_t curves;
    const std::string &save_file;
    bool append_save;
    const std::string &expression;
    const Stage1Options &options;
};

enum class TaskStatus { Completed, Stopped, Failed };
enum class FailureSource { None, Preparation, Execution, Publication, Persistence, Device };

struct TaskDependencies;
struct PartialHandoff {
    std::string source;
    bool enabled;
    std::function<void(const std::string&, uint64_t, uint32_t)> publish;
};

// Owns the per-curve payload. Getter pointers remain borrowed until this value
// is moved or destroyed; factor/found/sigma indices must be below curves().
class TaskResult {
    struct State;
    std::unique_ptr<State> data_;
    friend TaskResult run_stage1_task(const Stage1Request &, const TaskDependencies &, const PartialHandoff*);
public:
    TaskResult();
    ~TaskResult();
    TaskResult(TaskResult &&) noexcept;
    TaskResult &operator=(TaskResult &&) noexcept;
    TaskResult(const TaskResult &) = delete;
    TaskResult &operator=(const TaskResult &) = delete;
    TaskStatus status() const noexcept;
    FailureSource failure_source() const noexcept;
    int task_return() const noexcept;
    int legacy_return() const noexcept;
    uint32_t curves() const noexcept;
    uint32_t first_sigma() const noexcept;
    bool has_factors() const noexcept;
    bool has_found() const noexcept;
    bool has_sigmas() const noexcept;
    mpz_srcptr factor(uint32_t index) const noexcept;
    int found(uint32_t index) const noexcept;
    uint64_t sigma(uint32_t index) const noexcept;
    const ecm_save::Range &save_range() const noexcept;
    const std::string& handoff_group() const noexcept;
    const std::string &completed_checkpoint() const noexcept;
};

TaskResult run_stage1_task(const Stage1Request &, const TaskDependencies &, const PartialHandoff* = nullptr);
// Used while applying a GPU range policy to retain an in-flight NTT task.
std::optional<GpuAlgorithm> stage1_checkpoint_gpu_algorithm(const Stage1Request&);

// Project the resolved task identity into the IO naming contract.
ecm_save::Naming save_naming(const Stage1Options &);

} // namespace ecm_stage1
