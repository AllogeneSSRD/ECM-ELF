#pragma once
#include <gmp.h>
#include <cstdint>
#include <string>
#include <vector>
#include "ecm/stage2_gw_abi.h"
#include "eds.h"
#include "ecm/polymult_abi.h"

struct ecm_gw_eds_stats {
    ecm_eds_stats eds;
    ecm_gw_stage2_stats gw;
    uint64_t fft_count;
};

// The sidecar ABI shares the fixed-width Stage2 request; b1 is the lower endpoint.
using ecm_gw_eds_run_fn = int (*)(const ecm_gw_stage2_request*, uint32_t*,
                                 ecm_gw_eds_stats*, char*, uint32_t);
struct ecm_gw_eds_tune_plan {
    ecm_gw_stage2_tune_plan base;
    uint64_t length;
    uint32_t lanes, cache;
};
// Separate EDS entry points keep the v1-v3 result and request layouts intact.
struct ecm_gw_eds_execution {
    int32_t lanes = -1; // Unknown when using an older sidecar.
    uint32_t cache = 0;
};
using ecm_gw_eds_search_lanes_fn = int (*)(const ecm_gw_stage2_request_v6*, int32_t,
    uint64_t, ecm_gw_eds_tune_plan*, uint32_t, char*, uint32_t);
using ecm_gw_eds_run_lanes_fn = int (*)(const ecm_gw_stage2_request_v6*, int32_t, uint64_t,
    uint32_t*, ecm_gw_eds_stats*, ecm_gw_eds_execution*, ecm_gw_stage2_progress_fn, void*, char*, uint32_t);
using ecm_gw_eds_run_checkpoint_fn = int (*)(const ecm_gw_stage2_request_v6*, int32_t, uint64_t,
    const char*, uint32_t, uint32_t*, ecm_gw_eds_stats*, ecm_gw_eds_execution*,
    ecm_gw_stage2_progress_fn, void*, char*, uint32_t);
using ecm_gw_eds_search_fn = int (*)(const ecm_gw_stage2_request_v6*, ecm_gw_eds_tune_plan*,
                                    uint32_t, char*, uint32_t);
using ecm_gw_eds_run_plan_fn = int (*)(const ecm_gw_stage2_request_v6*, uint64_t, uint32_t*,
                                      ecm_gw_eds_stats*, char*, uint32_t);
using ecm_gw_eds_run_progress_fn = int (*)(const ecm_gw_stage2_request_v6*, uint64_t, uint32_t*,
                                          ecm_gw_eds_stats*, ecm_gw_stage2_progress_fn, void*, char*, uint32_t);
using ecm_gw_eds_clear_thread_cache_fn = void (*)() noexcept;

namespace ecm_gwpoly {
// The IF table covers psi[D] through psi[(phi-1)D]. Leave four rows
// for seeds and amortize recovery over at least one more full wave.
inline uint64_t eds_table_skip(uint64_t phi,uint64_t lanes,bool starts_at_home) {
    return starts_at_home && lanes && phi>=4096 && phi>8*lanes ? phi-1-4*lanes : 0;
}
// Home needs only IF[0..phi/2). In an uncached plan the ring can
// coexist with the source, so copy remaining inverse terms before
// finishing the prefix. The four raw seed rows still need recovery.
inline uint64_t eds_table_copies(uint64_t phi,uint64_t skip,bool cache) {
    return !cache && skip && skip+1>phi/2 ? skip+1-phi/2 : 0;
}
inline constexpr unsigned eds_table_batch=512;

// Once the source is pretransformed, its coefficient array can become
// the inverse ring if even the last block uses the same transform.
inline bool reuse_source_rows(uint64_t phi,uint64_t shifts,uint64_t length,unsigned lanes) {
    if(!lanes || length<49152 || length<=phi || phi<2)return false;
    const auto block=length-phi+1,tail=shifts%block;
    // Avoid replacing a cheap short tail with another long transform.
    // Keep the padded portion below 1/8 of a block, or amortize at
    // most one extra block over twelve complete ones.
    const auto full=shifts/block;
    return full>=2 && (!tail || tail*8>=block*7 || full>=12);
}

inline constexpr uint64_t max_b2=1000000000000000ull;
inline constexpr uint64_t eds_max_b2=(uint64_t{1}<<61)-1;
inline constexpr uint64_t eds_max_length=uint64_t{1}<<24;
inline constexpr uint64_t eds_default_memory_mib=4096;
inline constexpr unsigned eds_max_lanes=2048;
inline constexpr int eds_lanes_auto=-1, eds_lanes_enabled=-2;
inline constexpr bool valid_eds_lanes(int lanes) {
    return lanes==0 || lanes==64 || lanes==128 || lanes==256 || lanes==512 ||
           lanes==1024 || lanes==2048;
}
inline constexpr int automatic_tree=-1, segmented_tree=-2, compact_full_tree=62, compact_tree=63;
inline constexpr unsigned max_tune_candidates=16;
struct Options {
    uint64_t d=0,exponent=0,memory_mib=512;
    unsigned threads=1;
    int (*stop)()=nullptr;
    bool check=false,quiet=false;
    ecm_gw_stage2_progress_fn progress=nullptr;
    void* progress_context=nullptr;
    int f_tree_splits=automatic_tree;
    unsigned tune_candidate_limit=0; // Zero uses the ABI 4 search.
    bool dense_d=false;
    std::vector<ecm_gw_fft_layout> fft_layouts;
    uint64_t eds_length=0;
    int eds_lanes=eds_lanes_auto;
    bool eds_explore_lanes=true;
    std::string checkpoint_path;
    uint32_t checkpoint_seconds=600;
};
struct Stats : ecm_gw_stage2_stats {
    ecm_gw_stage2_phases phases{};
};
using TuneCandidate = ecm_gw_stage2_tune_plan;
// Baseline first, followed by admitted D and F-tree alternatives.
std::vector<TuneCandidate> tune_candidates(mpz_srcptr n,uint64_t b1,uint64_t b2,const Options&);
ecm_pm::Exchange polymult_exchange();
int benchmark_polymult(const ecm_pm::Request&,ecm_pm::Sample*,uint32_t,
                       const ecm_pm::Bounds* =nullptr,ecm_pm::Geometry* =nullptr);
const char* cpu();
const char* identity();
const char* load_error();
const char* eds_load_error();
const char* pm1_load_error();
bool eds_tuning_available();
bool eds_lane_plans_available();
bool eds_progress_available();
bool measure_costs(mpz_srcptr n,uint64_t lower,uint64_t upper,const Options&,
                   const TuneCandidate&,uint32_t milliseconds,ecm_gw_stage2_costs&);
std::vector<ecm_gw_eds_tune_plan> eds_tune_candidates(mpz_srcptr n,uint64_t lower,uint64_t upper,const Options&);
ecm_eds_result eds_stage2(mpz_ptr factor, mpz_srcptr n, mpz_srcptr x, mpz_srcptr a24,
                         uint64_t lower, uint64_t upper, const Options&, ecm_gw_eds_stats&,
                         ecm_gw_eds_execution* = nullptr);
void eds_clear_thread_cache() noexcept;
void pm1_plan(const ecm_gw_pm1_request_v1& request, ecm_gw_pm1_plan_v1_data& plan);
/* Returns 0 on completion, 2 on clean stop; throws on error. */
int pm1_stage2(const ecm_gw_pm1_request_v1& request, uint32_t* gg_out, ecm_gw_pm1_stats_v1& stats,
               ecm_gw_pm1_progress_fn progress = nullptr, ecm_gw_pm1_checkpoint_fn checkpoint = nullptr,
               void* ctx = nullptr);
unsigned stage2_abi();
const ecm_gw_fft_api* fft_api();
// x and a24 are residues modulo the actual N; they are never modified. True
// means f is a proper divisor of N. Interruption and saturated GCD throw.
bool stage2(mpz_t f,const mpz_t n,const mpz_t x,const mpz_t a24,
            uint64_t b1,uint64_t b2,const Options &options,Stats &stats);
void selftest(unsigned threads);
const char *version();
}
