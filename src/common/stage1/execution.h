#pragma once
#include "ecm/stage1/task.h"
#include "ecm/io/save.h"
#include "libecm_compat.h"
#include <functional>
#include <vector>

// Host computation interface and private compatibility storage for old kernels.
namespace ecm_stage1_checkpoint { class Context; }

namespace ecm_cuda_stage1 { struct CurvePrefetch; struct BatchPlanCache; }
namespace ecm_opencl::ntt { class Runtime; }

namespace ecm_stage1 {

// Private mutable execution state. The caller's resolved options remain immutable.
struct CurveOutcome;
struct ExecutionOptions : Stage1Options {
    // Workers report immutable, checkpointed intervals in original curve order.
    std::function<bool(CurveOutcome*, uint32_t, uint32_t)> batch_completed;
    explicit ExecutionOptions(const Stage1Options& options);
    ecm_cuda_stage1::CurvePrefetch* curve_prefetch = nullptr;
    ecm_cuda_stage1::BatchPlanCache* ntt_plan_cache = nullptr;
    ecm_opencl::ntt::Runtime* opencl_ntt_runtime = nullptr;
    long long stage1_t0_ms = 0;
    uint32_t stage1_curves = 0;
    // CGBN ladder/resident/PRAC request used by the task identity and CGBN workflow.
    std::string cgbn_algorithm;
};

enum class CurveKind { Legacy, Factor, Stage2Point, CompletedWithoutPoint, Degenerate, Failed };

struct LegacyExecutionResult {
    using CurveKind = ecm_stage1::CurveKind;
    std::vector<CurveKind> curve_kinds;
    // Legacy CPU/OpenCL collaborators may still report through the old flags.
    // CUDA workflows report failure or stop explicitly, before returning.
    enum class Completion { Legacy, Completed, Stopped, SampleLimit, Failed };
    Completion completion = Completion::Legacy;
    TaskStatus status = TaskStatus::Failed;
    FailureSource failure_source = FailureSource::None;
    int task_return = ECM_ERROR; // Preserve the task/legacy return-code distinction.
    int ret = ECM_ERROR;
    bool prepare_failed = false;
    bool publish_failed = false;
    uint32_t curves = 0;
    uint32_t firstsigma = 0;
    uint64_t firstsigma64 = 0; // full 64-bit sigma
    mpz_t* factors = nullptr;
    int* array_found = nullptr;
    LegacyExecutionResult() = default;
    LegacyExecutionResult(const LegacyExecutionResult&) = delete;
    LegacyExecutionResult& operator=(const LegacyExecutionResult&) = delete;
    LegacyExecutionResult(LegacyExecutionResult&& other) noexcept;
    LegacyExecutionResult& operator=(LegacyExecutionResult&& other) noexcept;
    ~LegacyExecutionResult();
    void allocate_curves(uint32_t count);
    void set_curve(uint32_t, CurveKind, mpz_srcptr, uint64_t sigma);
    void validate_curves(mpz_srcptr modulus) const;
    void fail(FailureSource source) noexcept;
    void stop() noexcept;
    void finish_task(int code, bool stopped) noexcept;
    void swap(LegacyExecutionResult& other) noexcept;
    // Per-curve sigma of THIS batch (malloc'd, `curves` entries, owned by this result; may be
    // null when a path does not know them). Needed because one batch does NOT always
    // share a sigma sequence: the Edwards path draws a random 64-bit sigma per curve,
    // so "firstsigma + i" would be wrong there. Consumers: the hit lines (D3, see
    // docs/usage/GUI.md) and therefore the GUI's results.txt sigma list.
    uint64_t* sigmas = nullptr;
};

// Computation owns one classified value per attempted curve. Raw arrays above
// are compatibility storage for old kernels/CPU workers and never reach task.
struct CurveOutcome {
    using Kind = CurveKind;
    Kind kind = Kind::Failed;
    uint64_t sigma = 0;
    mpz_t value;
    ecm_edwards::SavedEndpoint endpoint;

    CurveOutcome() {
        mpz_init(value);
    }

    ~CurveOutcome() {
        mpz_clear(value);
    }

    CurveOutcome(CurveOutcome&& other) noexcept
        : kind(other.kind), sigma(other.sigma), endpoint(std::move(other.endpoint)) {
        mpz_init(value);
        mpz_swap(value, other.value);
    }

    CurveOutcome& operator=(CurveOutcome&& other) noexcept {
        kind = other.kind;
        sigma = other.sigma;
        endpoint = std::move(other.endpoint);
        mpz_swap(value, other.value);
        return *this;
    }

    CurveOutcome(const CurveOutcome&) = delete;
    CurveOutcome& operator=(const CurveOutcome&) = delete;
    void validate(mpz_srcptr modulus) const;
    void save_factor_endpoint(mpz_srcptr modulus, mpz_srcptr x, mpz_srcptr z);
};

struct ComputationResult {
    enum class Completion { Completed, Stopped, Failed };
    Completion completion = Completion::Failed;
    FailureSource failure = FailureSource::None;
    int legacy_code = ECM_ERROR;
    std::vector<CurveOutcome> curves;
    bool retry_smaller_ntt_batch = false;
    void set_curve(uint32_t, CurveKind, mpz_srcptr, uint64_t sigma);
    void fail(FailureSource) noexcept;
    void stop() noexcept;
    void validate(mpz_srcptr) const;
};

// A single compatibility conversion owns status mapping and moves GMP values.
ComputationResult take_computation_result(LegacyExecutionResult&&, int code, bool stopped);
using Stage1Entry = ComputationResult (*)(const Stage1Request&, ExecutionOptions&, ecm_stage1_checkpoint::Context&);

struct TaskDependencies {
    Stage1Entry execute;
    const std::string& (*build_identity)();
    int (*default_naf_window)();
    bool defer_gpu_checkpoint_validation = false;
    bool (*resolve_cpu_policy)(const Stage1Request&, Selection&) = nullptr;
};

// Shared scalar/cache/log preparation; implementations live with task.
bool compute_batch_s(mpz_t, double, unsigned torsion = 1, const std::string &cache_dir = {});

bool validate_stage1_factor(mpz_srcptr modulus, mpz_srcptr factor) noexcept;

#if defined(ECM_HAS_CUDA_STAGE1) && ECM_HAS_CUDA_STAGE1
inline constexpr bool defer_gpu_checkpoint_validation = true;
#else
inline constexpr bool defer_gpu_checkpoint_validation = false;
#endif
// Resolve the actual task route without executing a backend or changing input.
Stage1Entry select_stage1_entry(const Selection&);
} // namespace ecm_stage1

// Own computation and checkpoint safe points; final file publication belongs to task.
namespace ecm_cpu_stage1 {
ecm_stage1::ComputationResult run_mont_stage1(const ecm_stage1::Stage1Request&,
                                              ecm_stage1::ExecutionOptions&,
                                              ecm_stage1_checkpoint::Context& checkpoint);
ecm_stage1::ComputationResult run_edwards_stage1(const ecm_stage1::Stage1Request&,
                                                 ecm_stage1::ExecutionOptions&,
                                                 ecm_stage1_checkpoint::Context& checkpoint);
} // namespace ecm_cpu_stage1

// Own computation and checkpoint safe points; final file publication belongs to task.
namespace ecm_cuda_stage1 {
ecm_stage1::ComputationResult run_edwards_thread_stage1(const ecm_stage1::Stage1Request&,
    ecm_stage1::ExecutionOptions&, ecm_stage1_checkpoint::Context&);
ecm_stage1::ComputationResult run_mont_stage1(const ecm_stage1::Stage1Request&,
                                              ecm_stage1::ExecutionOptions&, ecm_stage1_checkpoint::Context& checkpoint);
ecm_stage1::ComputationResult run_edwards_stage1(const ecm_stage1::Stage1Request&,
                                                 ecm_stage1::ExecutionOptions&, ecm_stage1_checkpoint::Context& checkpoint);
} // namespace ecm_cuda_stage1
