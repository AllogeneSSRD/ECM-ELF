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

/* Deterministic CPU reference hooks (representation-independent canonical mod N)
   for verifying GPU EDS primitives and end-to-end products. */
int ecm_eds_ref_mont_to_weierstrass(mpz_ptr factor, mpz_ptr wx, mpz_ptr wy, mpz_ptr wa,
                                    mpz_srcptr n, mpz_srcptr u, mpz_srcptr a24);
int ecm_eds_ref_setup(mpz_ptr factor, mpz_ptr b, mpz_ptr p2, mpz_ptr p3,
                      mpz_ptr p4, mpz_ptr p5, mpz_ptr ip2,
                      mpz_srcptr n, mpz_srcptr x, mpz_srcptr y, mpz_srcptr a);
int ecm_eds_ref_psi(mpz_ptr factor, mpz_t *out, mpz_srcptr n,
                    mpz_srcptr x, mpz_srcptr y, mpz_srcptr a,
                    const int64_t *ks, size_t nk);
int ecm_eds_ref_prog(mpz_ptr factor, mpz_t *out, mpz_t *inv, mpz_srcptr n,
                     mpz_srcptr x, mpz_srcptr y, mpz_srcptr a,
                     int64_t e, int64_t step, size_t len);
int ecm_eds_ref_IF(mpz_ptr factor, mpz_t *out, mpz_srcptr n,
                   mpz_srcptr x, mpz_srcptr y, mpz_srcptr a,
                   int64_t D, size_t nmax);
int ecm_eds_ref_shift(mpz_ptr factor, mpz_t *out, mpz_srcptr n,
                      mpz_srcptr x, mpz_srcptr y, mpz_srcptr a,
                      int64_t D, const mpz_t *T, size_t n1,
                      int64_t v0, int64_t w0, size_t M);
enum ecm_eds_result ecm_eds_ref_stage2_product(mpz_ptr out_product, mpz_ptr factor,
                                               mpz_srcptr n, mpz_srcptr u, mpz_srcptr a24,
                                               uint64_t lower, uint64_t upper, uint64_t d,
                                               uint64_t memory_mib, ecm_eds_stats *stats);

#ifdef __cplusplus
}
#endif
