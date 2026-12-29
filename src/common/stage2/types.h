#pragma once

// Private normalized invocation/state shared by the Stage2 executable modules.
// TOML Settings stays in the application; computation modules borrow no parser.
#include <gmp.h>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include "../../platform/generated/configuration_defaults.h"
#include "../../io/worktodo.h"
#include "gpu_engine.h"
#include "planning/portable_model.h"
#include "reduce_backend.h"
#include "ecm/stage2/groot_subtree_policy.h"
namespace s2prod {
namespace fs=std::filesystem;
enum class ParallelMode : unsigned { automatic=0, serial=1, paired=2 };
// These statuses also cross the native OpenCL companion process boundary.
enum QueueDispatchStatus { DispatchAdvanced=80, DispatchInvalid, DispatchChanged, DispatchDeferred };
struct TaskInputError : std::runtime_error { using std::runtime_error::runtime_error; };
struct Big {
    mpz_t z;
    Big() { mpz_init(z); }
    ~Big() { mpz_clear(z); }
    Big(const Big &) = delete;
    Big &operator=(const Big &) = delete;
};
enum class EdwardsPreparation { Construct, ValidateOnly, ConstructIfZero };
struct Record {
    std::string n, x, a24;
    uint64_t sigma = 0, b1 = 0, offset = 0, hash = 0, index = 0;
    bool checksum = false, edwards = false, factor = false;
    bool skip_stage2 = false;
    bool projected = false;
    unsigned param = 0; // Montgomery parameterization. Edwards records do not use it.
};
struct PreparedRuntimeProfile;
struct Options {
    std::string ini, save, worktodo, results, log, debug_file, receipt,submission,submission_aid;
    std::string projection_target;
    std::string worker_cpu_affinity;
    std::string worker_cpu_isa;
    std::string cli_cpu_isa;
    std::string result_user, result_computer;
    bool frozen_publication = false;
    uint64_t submission_exponent=0;
    std::vector<std::string> submission_known;
    bool debug_log = false;
    bool low_cpu_wait=ecm_config::defaults::stage2_stage2_low_cpu_wait;
    uint64_t b2 = 0, d = 0, skip = 0, curves = 0, batch = 0, arena = 0;
    uint64_t b2_min = 0; // Explicit Stage2 lower bound, separate from saved B1.
    unsigned carrier_exponent=0;
    bool has_carrier=false;
    bool auto_carrier=ecm_config::defaults::stage2_stage2_auto_carrier;
    std::string gpu_backend;
    EcmStage2GpuAlgorithm gpu_algorithm = EcmStage2GpuAlgorithm::Auto;
    int device = -1, worker = 1;
    int log_level = -1;
    uint64_t log_max_kb = 0;
    bool ntt_counts=ecm_config::defaults::stage2_stage2_ntt_counts;
    bool relocation=ecm_config::defaults::stage2_stage2_relocation;
    bool giant_tail_balance=ecm_config::defaults::stage2_stage2_giant_tail_balance;
    // The production driver resolves the configured default. Internal probes and OpenCL use fixed bounds.
    bool b2_round_chain=false;
    std::string giant_chain=ecm_config::defaults::stage2_stage2_giant_chain;
    unsigned selected_chain=64;
#ifdef ECM_STAGE2_OPENCL
    std::string baby_backend="scalar", giant_backend="scalar", seed_backend="scalar";
#else
    std::string baby_backend=ecm_config::defaults::stage2_stage2_baby_backend;
    std::string giant_backend=ecm_config::defaults::stage2_stage2_giant_backend;
    std::string seed_backend=ecm_config::defaults::stage2_stage2_seed_backend;
#endif
    std::string reduce_backend=ecm_config::defaults::stage2_stage2_reduce_backend;
    unsigned selected_baby_coop=0,selected_giant_coop=0,selected_seed_coop=0;
    unsigned selected_reduce_coop=0,selected_reduce_threads=0,selected_reduce_kernel=0;
    unsigned reduce_threads=ecm_stage2::reduce_default_threads,reduce_kernel=0; // 0 permits the bounded old/merged comparison in auto.
    bool dry = false, once = false, selection = false, help = false;
    bool has_d = false, has_batch = false, has_arena = false;
    bool child = false;
    bool checkpoint_outcome = false;
    bool gui_events=false;
    uint64_t stop_handle=0;
    std::optional<uint64_t> dispatch_row;
    uint64_t offset = 0, hash = 0, index = 0;
    bool plan_only = false, tune_options = false;
    bool preplan = false;
    unsigned preplan_mersenne = 0, preplan_digits = 0;
    uint64_t preplan_b1 = 0;
    int preplan_param = -2;
    std::string preplan_number;
    std::string tune, tune_file;
    int tune_first = 16, tune_last = 27, tune_repeats = 5;
    std::vector<uint64_t> tune_slices{1};bool has_tune_slices=false;
    int tune_level = 0;
    bool has_tune_lengths = false, has_tune_repeats = false,has_tune_memory=false;
    bool tune_child=false;
    std::string tune_save;
    std::string tune_worktodo;
    bool tune_warmup=ecm_config::defaults::stage2_stage2_tune_warmup;
    std::vector<std::string> tune_merge;
    std::vector<std::string> tune_ntt_profiles;
    std::vector<uint64_t> tune_ds,tune_b2s,tune_exponents;
    unsigned tune_carrier=0;
    uint64_t tune_max_batches=0;bool has_tune_max_batches=false;
    unsigned tune_tail_samples=0;bool has_tune_tail_samples=false;
    uint64_t tune_memory_mb = 1024;
    bool factorize_hits = false;
    bool factor_only = false;
    bool has_gp = false, has_factor_timeout = false;
    std::string gp = ecm_config::defaults::stage2_stage2_gp;
    unsigned factor_timeout = static_cast<unsigned>(ecm_config::defaults::stage2_stage2_factor_timeout);
    bool auto_b2=false,cost_device_info=false;
    std::string tune_profile,stage1_tune_file,stage1_tune_config;
    uint64_t auto_min=0,auto_max=0,owner_mb=ecm_config::defaults::stage2_stage2_fold_mb;
    std::string stage1_exponent="lcm",check_stage1_profile;
    int stage1_tune_device=-1;
    unsigned stage1_tune_max_batch=512,stage1_tune_memory_mib=0;
    double auto_ratio_min=0,auto_ratio_max=0,auto_stage1_seconds=0;
    uint64_t auto_requested_b2=0;
    bool has_stage1_exponent=false;
    double ratio_adjust=ecm_config::defaults::stage2_stage2_ratio_adjust;
    double learned_ratio_adjust=0;
    bool adjust_enabled=ecm_config::defaults::stage2_stage2_adjust_enabled;
    std::string tune_ignore="gpu,driver,cuda,backend,environment",condition_tag;
    uint64_t tune_budget=1800,short_budget=10,factor_bits=0;
    unsigned inferred_carrier=0;
    int groot_layout=-1;
    std::string groot_subtree=ecm_config::defaults::stage2_stage2_groot_subtree;
    std::vector<ecm_stage2::GrootSubtreeRule> groot_subtree_rules=ecm_stage2::parse_groot_subtree_policy(groot_subtree);
    int selected_groot_subtree=-1;
    int groot_subtree_mode(unsigned target_bits) const {
        return selected_groot_subtree>=0 ? selected_groot_subtree : ecm_stage2::groot_subtree_mode(groot_subtree_rules,target_bits);
    }
    bool short_calibration=true;
    bool short_batch_tune=false;
    bool pack_zero=ecm_config::defaults::stage2_stage2_pack_zero;
    bool weighted_ntt=ecm_config::defaults::stage2_stage2_weighted_ntt;
    bool ntt_two_axis=ecm_config::defaults::stage2_stage2_ntt_two_axis;
    bool tune_runtime=ecm_config::defaults::stage2_stage2_tune_runtime;
    ParallelMode parallel=ParallelMode(ecm_config::defaults::stage2_stage2_parallel);
    unsigned parallel_workspace=ecm_config::defaults::stage2_stage2_parallel_workspace;
    uint64_t parallel_tune_curves=ecm_config::defaults::stage2_stage2_parallel_tune_curves;
    bool fixed_queue_route=false;
    uint64_t queue_requested_b2=0;
    uint64_t queue_gpu_start=0,queue_gpu_done=0,queue_gpu_input=0;
    std::shared_ptr<const PreparedRuntimeProfile> queue_tune_snapshot;
    std::string queue_tune_observation;
    std::string queue_phase_gate;
    unsigned queue_workspace_lease=0;
    uint64_t runtime_samples=ecm_config::defaults::stage2_stage2_cpu_tune_repeat_max;
    uint64_t tune_min_repeats=ecm_config::defaults::stage2_stage2_cpu_tune_repeat_min;
    bool runtime_probe=false;
    uint64_t runtime_remaining=0; // Parent queue hint; not part of a measurement identity.
    bool runtime_prepare_cache=true; // Diagnostic A/B switch; not an arithmetic or timing-data identity.
    std::string runtime_prepare_hints; // Parent-memory cost-search pauses, never a checkpoint.
    std::string runtime_route_hints; // Sealed, successful geometry plans for this parent only.
    std::string prediction_policy="model",tune_arithmetic="both";
    double tune_error=.08;
    std::set<std::string> portable_cli;
    bool has_owner=false,has_ratio=false;
};
struct QueueSelection {
    EcmStage2Task task;
    uint64_t b2 = 0, b2_min = 0, skip = 0, count = 0;
};

struct RuntimeTuneObservation {
    ecm_stage2::tune::portable::Shape shape;
    ecm_stage2::tune::Fields condition,sample;
    uint64_t plan_cache_hits=0;
};
// These are the only Settings fields consumed by planning/process output.
// Preserve the original configured console budgets, not a tuned Options budget.
struct TaskDefaults {uint64_t b2,arena,owner_mb;};
}
