#pragma once
#include <cstdint>
#include <cstddef>
#include "phase_times.h"

// Production defaults to batch progress (3); development keeps full diagnostics
// (4). Lower levels never disable mandatory arithmetic/error checks.
enum class EcmStage2GpuAlgorithm { Auto = 0, Poly = 1, Eds = 2 };

int ecm_gpu_stage2_default_log_level();
int ecm_gpu_stage2_set_log_level(int level);
int ecm_gpu_stage2_set_ntt_counts(bool enabled);
int ecm_gpu_stage2_set_relocation(bool enabled);
int ecm_gpu_stage2_set_algorithm(EcmStage2GpuAlgorithm algorithm);
int ecm_gpu_stage2_check_configuration();
// Presence before production defaults: preserve expert environment overrides
// only when neither CLI nor an explicit worker TOML key supplies a policy.
unsigned ecm_cuda_stage2_point_environment_overrides();
struct EcmStage2NttBatchSample { uint64_t length=0,batch=0;double seconds=0; };
// Copies immutable short-length timings before planning/running a curve. Empty
// input restores legacy chunking. Does not select a different arithmetic kernel.
int ecm_gpu_stage2_set_short_ntt_batches(const EcmStage2NttBatchSample *samples,size_t count);

// One normalized Stage1 point per process. A null a24_hex reconstructs Suyama
// PARAM0 from sigma; an explicit canonical a24 supplies (A+2)/4 modulo saved N
// for a previously verified curve (including Edwards). The callback is invoked only
// after Stage2 and its arithmetic checks have completed successfully.
// carrier_exponent=0 keeps arithmetic modulo saved N. An explicit p requires
// N | (2^p-1); arithmetic uses that carrier, inverses/GCDs still target saved N.
// Optional structured benchmark evidence, populated after the final oracle drain.
// Legacy component timers overlap. phases partitions the existing engine total;
// startup/planning/Stage1 remain outside that boundary.
struct EcmStage2Metrics {
    unsigned baby_coop=0,giant_coop=0,seed_coop=0;
    unsigned reduce_coop=0,reduce_threads=0,reduce_kernel=0;
    uint64_t d=0,p=0,giant_points=0,selftest_cases=0,checked=0,bad=0;
    uint64_t giant_first=1,giant_last=0,relocation_points=0,relocation_prime=0;
    bool relocation=false,relocation_replayed=false;
    bool giant_tail_balance=false,point_policy_replayed=false;
    double relocation_probe_seconds=0,relocation_replay_seconds=0;
    double total_seconds=0,init_seconds=0,main_seconds=0;
    double point_check_seconds=0; // Mandatory point selftests, before engine init.
    double giant_seconds=0,gtrees_seconds=0,fold_seconds=0,descent_seconds=0;
    double inverse_seconds=0,accum_seconds=0;
    ecm_stage2::timing::PhaseTimes phases;
    bool clean=false,fold_resident=false,frontier_resident=false,groot_balanced=false;
    bool groot_subtree=false;
};
struct EcmStage2GpuHandoff {
    void (*ready)(void *)=nullptr;
    void *context=nullptr;
};
struct EcmStage2RunPlan {
    uint64_t d, p, giant_points, arithmetic_bits;
    uint64_t estimated_bytes, budget_bytes, free_bytes;
};
struct EcmStage2RunPlanHook {
    void (*report)(const EcmStage2RunPlan &,void *) = nullptr;
    void *context = nullptr;
};
int ecm_gpu_stage2_run(const char *n_hex, const char *x_hex, uint64_t sigma,
                       uint64_t b1, uint64_t b2, uint64_t d, int device,
                       void (*report)(const char *, void *), void *context,
                       unsigned carrier_exponent=0,EcmStage2Metrics *metrics=nullptr,
                       const char *a24_hex=nullptr,const EcmStage2GpuHandoff *handoff=nullptr,
                       uint64_t b2_min=0,const EcmStage2RunPlanHook *run_plan=nullptr);

// Planning initializes the CUDA context and queries live memory, but performs
// no curve arithmetic. All time/memory estimates are explicitly labelled.
int ecm_gpu_stage2_plan(const char *n_hex, uint64_t sigma, uint64_t b1,
                        uint64_t b2, uint64_t d, int device,
                        void (*report)(const char *, void *), void *context,
                        unsigned carrier_exponent=0,uint64_t b2_min=0);
// One iteration is two forwards plus the fused product/scale/inverse.
// This measures field convolution only, not packing/carry/ECM reduction.
// Warmup is opt-in; formal repeats are always checked and reported separately.
int ecm_gpu_stage2_tune_ntt(int device, int min_log2, int max_log2,
                            int repeats, uint64_t memory_bytes,
                            void (*report)(const char *, void *), void *context,bool warmup=false);
int ecm_gpu_stage2_tune_ntt_batches(int device,int min_log2,int max_log2,
                                    int repeats,uint64_t memory_bytes,
                                    const uint64_t *slices,size_t count,
                                    void (*report)(const char *, void *),void *context,bool warmup=false);

// Cost planning queries the same integer packing backend. No CUDA allocation or
// curve arithmetic occurs in shape_query; device_info initializes a CUDA context.
bool ecm_gpu_stage2_shape_query(uint64_t coefficients, int bits,
                                uint64_t *length, uint64_t *output_slots);
struct EcmStage2DeviceInfo {
    uint64_t free_bytes=0,total_bytes=0;
    int major=0,minor=0,runtime=0,driver=0,fixed_mode=-1,outer_unroll_u=0;
    char uuid_hex[33]{};
};
int ecm_gpu_stage2_device_info(int device,EcmStage2DeviceInfo *info,const char *expected_uuid=nullptr);
