/* ---------------------------------------------------------------------------
 * ecm_stage1_exp_cache.h -- persistent cache for s = torsion * lcm(1..B1).
 *
 * WHY: at B1 = 260e6 the product is 375 Mbit (47 MB) and building it costs ~10.6 s even after
 * the optimisations in ecm_stage1_exp.cpp (the remaining time is inherent: GMP's FFT multiply
 * of two ~190 Mbit operands alone is 0.87 s, and a product tree over 375 Mbit needs several of
 * those, see docs/performance/STAGE1.md).  Every queue task repeats that build, so a
 * worktodo full of tasks at the same B1 pays it over and over.  Loading a validated cache file
 * costs ~0.3 s instead (hash + import + two divisibility checks).
 *
 * VALIDATION (a cache that cannot be trusted is worse than no cache):
 *   1. header: magic / format version / semantics id / exact B1 / exact torsion;
 *   2. sanity: bit length of lcm(1..B1) lies in a narrow band around 1.4427*B1, and the payload
 *      size matches the declared word count exactly (catches truncation);
 *   3. integrity: FNV-1a 64 + additive checksum over header fields AND payload (catches
 *      corruption and any edit of the header, e.g. renaming a cache built for another B1);
 *   4. SEMANTIC: the loaded value must be divisible by the product of the highest prime powers
 *      of (a) the first 32 primes <= B1 and (b) the 32 primes just below B1.  (b) is what proves
 *      the payload really belongs to this B1 -- a cache built for a smaller B1 fails it, and a
 *      cache built for a larger one is caught by the exact B1 comparison in (1).
 *   A cache that fails any check is ignored (the caller rebuilds and overwrites it).
 *
 * Each writer uses its own process/sequence temporary file, then renames over the target.
 * Concurrent writers cannot truncate one another's pending file. Cache write failures
 * remain optional: a successfully built exponent is still usable without a cache entry.
 * ------------------------------------------------------------------------- */
#ifndef ECM_STAGE1_EXP_CACHE_H
#define ECM_STAGE1_EXP_CACHE_H

#include <gmp.h>
#include <stdint.h>

#include "ecm/stage1/scalar.h"

#include <string>
#include <vector>

/* Build s = torsion * lcm(1..B1), reusing `cache_dir` when it holds a valid entry.
 * `cache_dir` empty (or B1 below the minimum) means "build every time".
 * `detail` receives a one-line human-readable status for the log, e.g.
 *   "cache hit 0.31 s (ecm_exp_lcm_260000000_t1_v1.bin)"
 *   "built in 10.6 s, cached"
 *   "cache ignored: payload checksum mismatch"
 * Returns false only when the value could not be produced at all. */
bool ecm_build_lcm_exponent_cached(mpz_t s, uint64_t B1, uint64_t torsion,
                                   const std::string& cache_dir, std::string* detail,
                                   const EcmExponentProgress& progress = {},
                                   const EcmExponentCancel& cancel = {},
                                   unsigned threads = 0);

/* Build s = lcm(1..new_b1) / lcm(1..old_b1), reusing `cache_dir` when it holds a valid entry
 * (named ecm_B1_<old_b1>_to_<new_b1>_v1.bin). */
bool ecm_build_lcm_extension_cached(mpz_t s, uint64_t old_b1, uint64_t new_b1,
                                    const std::string& cache_dir, std::string* detail,
                                    const EcmExponentProgress& progress = {},
                                    const EcmExponentCancel& cancel = {},
                                    unsigned threads = 0);

/* Concurrent callers in one process build the same requested exponent once.
 * The first caller builds it, the others wait and copy the shared value. A
 * cache hit performs no build and invokes no progress callback. */

/* Path of the cache entry for (B1, torsion) or interval (old_b1, new_b1] inside `dir`. */
std::string ecm_exp_cache_path(const std::string& dir, uint64_t B1, uint64_t torsion);
std::string ecm_exp_extension_cache_path(const std::string& dir, uint64_t old_b1, uint64_t new_b1);

/* Lower bound of B1 for which caching makes sense (below it the build is instantaneous). */
extern const uint64_t ECM_EXP_CACHE_MIN_B1;

/* Low-level pieces, exposed for the tests in test/stage1/stage1_exp_check.cpp. */
bool ecm_exp_cache_load(const std::string& path, mpz_t s, uint64_t B1, uint64_t torsion,
                        std::string* why);
bool ecm_exp_cache_save(const std::string& path, const mpz_t s, uint64_t B1, uint64_t torsion,
                        std::string* why);
bool ecm_exp_extension_cache_load(const std::string& path, mpz_t s, uint64_t old_b1,
                                  uint64_t new_b1, std::string* why);
bool ecm_exp_extension_cache_save(const std::string& path, const mpz_t s, uint64_t old_b1,
                                  uint64_t new_b1, std::string* why);

/* Validation helpers used by the loader (also exercised directly by the tests). */
bool ecm_exp_semantic_check(const mpz_t s, uint64_t B1, std::string* why);
bool ecm_exp_extension_semantic_check(const mpz_t s, uint64_t old_b1, uint64_t new_b1,
                                      std::string* why);

/* Streaming window reader over a validated on-disk exponent cache file.
 * Keeps host RAM bounded to one window (~64 MiB) even for multi-GiB full B1 exponents,
 * while producing bit-identical MSB-first slices for multiplier * lcm(1..B1) (e.g. 2*p). */
struct EcmStreamedExponent {
    std::string path;
    uint64_t payload_offset = 64;
    uint64_t nwords = 0;       /* uint64_t words in on-disk payload */
    uint64_t multiplier = 1;   /* 2*p for base P-1, 1 for extension */
    uint64_t stride_words = 0; /* uint64_t words per carry checkpoint */
    uint64_t total_bits = 0;   /* exact bit length of (multiplier * payload) */
    uint64_t top_carry = 0;    /* carry word above payload[nwords-1], if nonzero */
    std::vector<uint64_t> window_carries;

    bool open_base(const std::string& file, uint64_t B1, uint64_t torsion,
                   uint64_t mult, size_t window_bytes, std::string* why);
    bool open_extension(const std::string& file, uint64_t old_b1, uint64_t new_b1,
                        size_t window_bytes, std::string* why);
    /* Extract `count_bits` starting at MSB-first cursor `global_k` (1 <= global_k < total_bits),
     * prepending a synthetic leading 1 bit so exponent_bits(out_words) == count_bits + 1. */
    bool extract_msb_window(uint64_t global_k, uint64_t count_bits,
                            std::vector<uint32_t>& out_words, std::string* why) const;
};

#endif /* ECM_STAGE1_EXP_CACHE_H */
