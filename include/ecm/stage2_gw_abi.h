#pragma once
#include <stdint.h>
#include "ecm/gwnum_fft_abi.h"

/* Windows x64 ABI v1. All buffers belong to the caller. Each integer has
 * words unsigned 32-bit limbs, least significant first, zero padded. */
typedef struct {
    uint64_t d, poly_size, fft_length, blocks, giants, polymults, checked_values;
    double init_seconds, main_seconds, max_roundoff, estimated_memory_mib;
    double point_seconds, tree_seconds, fold_seconds, descent_seconds;
    char fft_description[256], polymult_isa[16];
} ecm_gw_stage2_stats;

typedef struct {
    uint32_t words, threads, check;
    uint64_t b1, b2, d, exponent, memory_mib;
    const uint32_t *n, *x, *a24;
    int (*stop)(void);
} ecm_gw_stage2_request;
/* Sidecars exporting the EDS v3 progress entry also accept these flags in
 * check. Earlier sidecars accept only 0 or 1. */
enum { ECM_GW_CHECK_ARITHMETIC = 1, ECM_GW_QUIET = 2 };

typedef struct {
    uint32_t abi, size;
    const char *version, *build, *cpu;
    /* 0 = complete, 1 = factor, -1 = failure (including stop). */
    int (*run)(const ecm_gw_stage2_request*, uint32_t* factor,
               ecm_gw_stage2_stats*, char* error, uint32_t error_size);
    int (*selftest)(uint32_t threads, char* error, uint32_t error_size);
} ecm_gw_stage2_api;
typedef const ecm_gw_stage2_api* (*ecm_gw_stage2_get_api_fn)(uint32_t);

/* ABI 2 adds complete-curve phase observations and allocation preflight.
 * The ABI 1 layout and get_api(1) remain available to old workers. */
typedef struct {
    double baby_seconds, ftree_seconds, reciprocal_seconds, giant_seconds;
    double gtree_seconds, fold_seconds, scale_seconds, descent_seconds, leaf_gcd_seconds;
} ecm_gw_stage2_phases;

typedef struct {
    uint64_t d, poly_size, fft_length;
} ecm_gw_stage2_tune_candidate;

typedef struct {
    ecm_gw_stage2_api base;
    int (*run_with_phases)(const ecm_gw_stage2_request*, uint32_t* factor,
                           ecm_gw_stage2_stats*, ecm_gw_stage2_phases*,
                           char* error, uint32_t error_size);
    /* Uses n only. Returns the number of candidates written, or -1 on error. */
    int (*tune_candidates)(const ecm_gw_stage2_request*, ecm_gw_stage2_tune_candidate*,
                           uint32_t capacity, char* error, uint32_t error_size);
} ecm_gw_stage2_api_v2;

typedef enum {
    ECM_GW_PLAN, ECM_GW_BABY, ECM_GW_FTREE, ECM_GW_INVERSE,
    ECM_GW_GIANT, ECM_GW_BATCH, ECM_GW_DESCENT, ECM_GW_GCD, ECM_GW_REPLAY
} ecm_gw_stage2_progress_kind;

typedef struct {
    uint32_t kind;
    uint64_t batch, batches, d, poly_size;
    double elapsed;
} ecm_gw_stage2_progress;

/* Called synchronously on the calling thread. The event is valid only during
 * the callback, which must not throw across the DLL boundary. */
typedef void (*ecm_gw_stage2_progress_fn)(void*, const ecm_gw_stage2_progress*);

typedef struct {
    ecm_gw_stage2_api_v2 base;
    int (*run_with_progress)(const ecm_gw_stage2_request*, uint32_t* factor,
                             ecm_gw_stage2_stats*, ecm_gw_stage2_phases*,
                             ecm_gw_stage2_progress_fn, void*, char* error, uint32_t error_size);
} ecm_gw_stage2_api_v3;

/* ABI 4 exposes the admitted coefficient FFT and F-tree memory plan. */
typedef struct {
    uint64_t d, poly_size, fft_length, fft_exponent, max_exponent;
    uint32_t f_tree_splits;
    double planned_mib;
    char fft_layout[256], polymult_isa[16];
} ecm_gw_stage2_tune_plan;

typedef struct {
    ecm_gw_stage2_api_v3 base;
    int (*tune_plans)(const ecm_gw_stage2_request*, ecm_gw_stage2_tune_plan*,
                      uint32_t capacity, char* error, uint32_t error_size);
} ecm_gw_stage2_api_v4;

/* ABI 5 lets runtime tuning execute the exact F-tree layout it tested. */
typedef struct {
    ecm_gw_stage2_request base;
    int32_t f_tree_splits; /* -1 auto, -2 segmented, 0 full F tree, 1..61 fixed splits. */
    /* 62 compact with full giant denominators, 63 compact with half a block. */
    uint32_t tune_candidates, dense_d;
} ecm_gw_stage2_request_v5;

typedef struct {
    ecm_gw_stage2_api_v4 base;
    int (*run_plan)(const ecm_gw_stage2_request_v5*, uint32_t* factor,
                    ecm_gw_stage2_stats*, ecm_gw_stage2_phases*,
                    ecm_gw_stage2_progress_fn, void*, char* error, uint32_t error_size);
    int (*search_plans)(const ecm_gw_stage2_request_v5*, ecm_gw_stage2_tune_plan*,
                        uint32_t capacity, char* error, uint32_t error_size);
} ecm_gw_stage2_api_v5;

/* ABI 6 adds read-only coefficient FFT preferences. All older request and
 * result layouts remain available through the preceding entry points. */
typedef struct {
    ecm_gw_stage2_request_v5 base;
    const ecm_gw_fft_layout* fft_layouts;
    uint32_t fft_layout_count;
} ecm_gw_stage2_request_v6;

typedef struct {
    ecm_gw_stage2_api_v5 base;
    int (*run_fft_plan)(const ecm_gw_stage2_request_v6*, uint32_t*, ecm_gw_stage2_stats*,
                        ecm_gw_stage2_phases*, ecm_gw_stage2_progress_fn, void*, char*, uint32_t);
    int (*search_fft_plans)(const ecm_gw_stage2_request_v6*, ecm_gw_stage2_tune_plan*, uint32_t, char*, uint32_t);
} ecm_gw_stage2_api_v6;

/* Independent component probe ABI. Prices are wall seconds. A stream price
 * is per operation across the entire worker team, not per helper. */
enum { ECM_GW_COST_SAMPLES = 8 };
typedef struct {
    uint64_t degree, circular_length;
    double tree, truncated, fold, circular, circular_tail, circular_prepared, prepare;
} ecm_gw_cost_sample;

typedef struct {
    double setup, serial_mul, stream_mul, inverse, gcd;
    uint32_t samples;
    ecm_gw_cost_sample poly[ECM_GW_COST_SAMPLES];
} ecm_gw_stage2_costs;

typedef int (*ecm_gw_stage2_measure_fn)(const ecm_gw_stage2_request_v6*,
    const ecm_gw_stage2_tune_plan*, uint64_t eds_length, uint32_t milliseconds,
    ecm_gw_stage2_costs*, char*, uint32_t);

/* P-1 Stage 2 GWNUM/polymult ABI v1.
 * All integer buffers use `words` little-endian uint32_t limbs, zero-padded. */
typedef struct {
    uint32_t words;
    uint32_t threads;
    uint32_t check;          /* ECM_GW_CHECK_ARITHMETIC / ECM_GW_QUIET */
    uint32_t compress_mode;  /* 0=none, 1=transpose, 2=transpose+compress */
    uint64_t exponent;       /* Mersenne exponent p */
    uint64_t b1;             /* B_done */
    uint64_t b2;             /* Target B2 (> b1) */
    uint64_t b2_start;       /* Optional lower bound (>= b1) */
    uint64_t c_done;         /* Already covered upper bound (resume/extension) */
    uint64_t memory_mib;     /* Memory budget in MiB */
    uint64_t forced_d;       /* 0 = auto from Prime95 poly_D_data */
    int32_t  resume_d;
    int32_t  resume_numrels;
    int32_t  required_missing;
    int32_t  reserved;
    uint64_t resume_b2_start;
    uint64_t resume_num_d_sections;
    uint64_t resume_d_section;
    uint64_t first_relocatable;
    uint64_t last_relocatable;
    const uint32_t* x;
    const uint32_t* invx;
    const uint32_t* gg_in;   /* NULL => initialize gg = x - 1 */
    const ecm_gw_fft_layout* fft_layouts;
    uint32_t fft_layout_count;
    uint32_t checkpoint_seconds;
    int (*stop)(void);
} ecm_gw_pm1_request_v1;

typedef struct {
    int32_t  d;
    int32_t  numrels;
    int32_t  first_missing_prime;
    int32_t  required_missing;
    uint64_t poly1_size;
    uint64_t poly2_size;
    uint64_t outpoly_size;
    uint64_t num_points;
    uint64_t b2_start;
    uint64_t b2_end;
    uint64_t num_d_sections;
    uint64_t start_d_section;
    uint64_t fft_length;
    uint32_t fft_extra_steps;
    uint32_t resumed_same_plan;
    double   estimated_memory_mib;
    double   estimated_cost;
    char     fft_description[256];
    char     polymult_isa[16];
} ecm_gw_pm1_plan_v1_data;

typedef struct {
    ecm_gw_pm1_plan_v1_data plan;
    uint64_t completed_d_sections;
    uint64_t polymults;
    uint64_t fft_count;
    double   init_seconds;
    double   main_seconds;
    double   max_roundoff;
} ecm_gw_pm1_stats_v1;

typedef struct {
    uint64_t completed_d_sections;
    uint64_t total_d_sections;
    uint64_t current_b2;
    uint64_t target_b2;
    int32_t  d;
    int32_t  required_missing;
    uint64_t b2_start;
    uint64_t poly1_size;
    uint64_t poly2_size;
    double   elapsed_seconds;
    double   estimated_memory_mib;
    double   max_roundoff;
    uint32_t phase; /* 0=plan, 1=poly1_lucas, 2=poly1_tree, 3=poly1_chirp, 4=main_loop, 5=done */
    uint32_t is_checkpoint;
} ecm_gw_pm1_progress_v1;

typedef void (*ecm_gw_pm1_progress_fn)(void*, const ecm_gw_pm1_progress_v1*);
typedef int (*ecm_gw_pm1_checkpoint_fn)(void*, const ecm_gw_pm1_progress_v1*,
                                        const uint32_t* gg_words, uint32_t words);

/* Return codes: 0=complete (gg_out written), 2=stopped cleanly, -1=error. */
typedef int (*ecm_gw_pm1_plan_fn)(const ecm_gw_pm1_request_v1*, ecm_gw_pm1_plan_v1_data*,
                                  char* error, uint32_t error_size);
typedef int (*ecm_gw_pm1_run_fn)(const ecm_gw_pm1_request_v1*, uint32_t* gg_out,
                                 ecm_gw_pm1_stats_v1*, ecm_gw_pm1_progress_fn,
                                 ecm_gw_pm1_checkpoint_fn, void* ctx,
                                 char* error, uint32_t error_size);
