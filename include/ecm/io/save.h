#pragma once
#include "ecm/integer.h"
#include <cstdint>
#include <filesystem>
#include <iosfwd>
#include <string>
#include <vector>

namespace ecm_save {
// Filename policy data only: IO does not depend on Stage1Options.
struct Naming {
    std::string curve = "m0";
    bool target_kbnc = false;
    uint64_t target_n = 0;
    bool mersenne = false;
};
std::string curve_prefix(bool edwards, int param);
std::string prefixed_name(const std::string&, const std::string& prefix);
std::string format_name(const std::string& pattern, mpz_srcptr, double b1,
                        const Naming& naming = {});
// Import one validated snapshot into an empty destination. param=-1 is Edwards.
// Preserve the original source and any history already present at the destination.
void copy_history(const std::string& source, const std::string& destination, int param);

// A contiguous range of METHOD records in committed save history.
struct Range {
    std::string path;
    uint64_t skip = 0;
    std::vector<std::string> records;
    bool valid = false;
};
} // namespace ecm_save

/** Resolve relative paths against {@link ecm_io::set_work_dir}; absolute paths unchanged. */

bool opencl_ecm_check_save_file_writable(const std::string& savefilename, bool saveappend);

std::string ecm_save_modulus_expression(const std::string& original_expr, const mpz_t N);

/**
 * Append one text save line per curve in the gmp-ecm batch form (`METHOD=ECM; PARAM=id`).
 *
 * `param_id` selects the parametrization recorded in the `PARAM=` key and mixed into the
 * line checksum: 3 = the batch family (default) or 2 = the 6-torsion "batch 2"
 * family (gpu_param = 2). gmp-ecm reads
 * both back (`-param 2` / `-param 3`); Prime95 can read param 3 but not param 2
 * (its GMP-ECM resume reader maps param 3 to sigma_type 3).
 */
bool opencl_ecm_append_save_lines(const std::string& savefilename, const mpz_t N, double B1,
                                  uint32_t firstsigma, uint32_t curves, mpz_t* factors,
                                  const std::string& n_expr_save,
                                  /* ECM_PARAM_BATCH_32BITS_D, spelled out so this header
                                     does not have to pull in the param-id enum */
                                  int param_id = 3);

/**
 * Append one text save line per curve for the **Suyama-sigma Montgomery** path
 * (gmp-ecm `-param 0`), in the same field family as the param3 writer above.
 *
 * Differences that matter (see docs/architecture/STAGE1.md 9):
 *   * `SIGMA` is **64-bit** here (gmp-ecm generates sigmas beyond 32 bits; the
 *     param3 API above is uint32_t because param3's convention is 32-bit),
 *   * no `PARAM=` key is written (the reference omits it for param 0),
 *   * `X` is the normalised Montgomery x of [s]P for curves that did NOT hit, and
 *     the found factor for curves that DID hit (hit[i] != 0) -- a hit makes the
 *     normalised x meaningless (Z is not invertible).
 *
 * `sigmas` is the FULL per-curve array, not a base value: a run with random sigmas
 * has no sigmas[i] == sigmas[0] + i relationship, and writing a sigma that does not
 * belong to the stored X makes a stage-2 handoff rebuild a different curve (it then
 * searches a curve whose point it never had).
 */
bool ecm_append_save_lines_mont(const std::string& savefilename, const mpz_t N, double B1,
                                const uint64_t* sigmas, uint32_t curves, const mpz_t* xs,
                                const int* hit, const std::string& n_expr_save);

// Borrowed values, consumed synchronously by the pure text encoder.
struct EcmSavePoint {
    uint64_t sigma;
    mpz_srcptr value;
};

std::string ecm_encode_mont_save(mpz_srcptr, double, int, const std::vector<EcmSavePoint>&,
                                 const std::string&);

namespace ecm_save {
// Missing/empty is zero; unreadable/corrupt files throw. Old comments are retained.
uint64_t record_count(const std::string& path);
// Capture the readable prefix of an open binary save and rewind the stream.
uint64_t committed_end(std::istream& input, const std::filesystem::path& path);
std::string read_snapshot(const std::filesystem::path& path);
struct RangeSnapshot {
    Range range;
    std::string bytes;
};
RangeSnapshot read_range_snapshot(const std::string& path, uint64_t skip, uint32_t count);
std::string verified_snapshot(const Range& range, uint64_t* record_count = nullptr);
Range inspect_range(const std::string& path, uint64_t skip, uint32_t count);
Range publish_batch(const std::string& path, const std::string& lines, bool append);
bool publish(const std::string& path, const std::string& lines, bool append);
// Serialization identity/checksums shared by new batches and legacy P95 replay.
// param=-1 denotes Edwards. Legacy Edwards may complete lanes without a point;
// allow_missing_points accepts only a subset of the supplied batch identities.
void validate_batch(const Range&, mpz_srcptr modulus, uint64_t b1, int param,
                    const std::vector<uint64_t>& sigmas = {}, bool allow_missing_points = false);
void validate_p95_batch(const Range&, mpz_srcptr modulus);
} // namespace ecm_save

namespace ecm_edwards {
uint64_t save_checksum(const std::string&, const std::string&, uint64_t sigma, uint64_t b1,
                       bool factor, bool identity = false);

struct SavedEndpoint {
    std::string x, z; // Canonical hex; for FACTOR these coordinates are modulo N / X.
};

std::string save_line(mpz_srcptr n, mpz_srcptr x, uint64_t sigma, uint64_t b1, bool factor,
                      const SavedEndpoint& endpoint = {}, bool identity = false);
SavedEndpoint save_endpoint(mpz_srcptr n, mpz_srcptr x, mpz_srcptr z);

struct SavedCurve {
    std::string n, x;
    uint64_t sigma = 0, b1 = 0, line = 0;
    bool factor = false;
    bool identity = false;
    SavedEndpoint endpoint;
};

SavedCurve parse_saved_curve(std::string);
std::vector<SavedCurve> read_saved_curves(const std::string&);

struct CofactorBatch {
    std::vector<std::string> factors;
    std::size_t modulus_bits = 0;
};
bool project_saved_curve(mpz_ptr x, const SavedCurve&, mpz_srcptr modulus);
CofactorBatch cofactor_batch(const std::vector<std::string>& records);
} // namespace ecm_edwards
