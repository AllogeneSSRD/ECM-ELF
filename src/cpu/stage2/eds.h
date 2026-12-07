#pragma once

#include <gmp.h>
#include <stdint.h>
#include "ecm/stage2_gw_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

enum ecm_eds_result {
    ECM_EDS_ERROR = -1,
    ECM_EDS_COMPLETE = 0,
    ECM_EDS_FACTOR = 1,
    ECM_EDS_STOPPED = 2
};

typedef struct {
    uint64_t d, phi, ntt_length, rns_primes;
    int64_t giant_first, giant_last, wheel_max_offset;
    double planned_bytes;
    uint64_t polymult_length, mulmods, seed_mulmods, inversions, spectrum_reuses;
} ecm_eds_stats;

/* The comparison backend accepts explicit interval endpoints and ordinary
   target-N residues. Its padded wheel can find valid factors outside them. */
enum ecm_eds_result ecm_eds_run(mpz_ptr factor, mpz_srcptr n, mpz_srcptr u,
                               mpz_srcptr a24, uint64_t lower, uint64_t upper,
                               uint64_t d, uint64_t memory_mib, unsigned threads,
                               int (*stop)(void), ecm_eds_stats *stats);
enum ecm_eds_result ecm_eds_run_progress(mpz_ptr factor, mpz_srcptr n, mpz_srcptr u,
                               mpz_srcptr a24, uint64_t lower, uint64_t upper,
                               uint64_t d, uint64_t memory_mib, unsigned threads,
                               int (*stop)(void), ecm_eds_stats *stats,
                               ecm_gw_stage2_progress_fn progress, void *context);

#ifdef __cplusplus
}
#endif
