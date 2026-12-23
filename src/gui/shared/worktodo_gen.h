#pragma once

// worktodo generator (docs/usage/GUI.md).
//
// ECM, PRP and P-1 imports share worker distribution and queue publication.
// The ECM pipeline converts PrimeNet assignments to a local worktodo queue:
// parse -> filter -> dedup -> rewrite -> sort -> save-name check -> emit ECMSTAGE1= lines,
// with each line's recommended curves taken from the matching GPU tier. Without a
// matching tier, retain the assignment's curve count and report a warning.
//
// The reference implementation is tools/ecm_worktodo/ecm.py, and the byte-for-byte test
// (test/gui/legacy/test_gui_generator.ps1) compares the two on the same input, so the C++ side
// mirrors ecm.py's field order, quoting and default save pattern exactly. What is NOT
// mirrored on purpose (documented, not silently different):
//   * the exact divisibility check of the known factors (needs bignum; the GUI links no
//     GMP) -- the generator checks the SHAPE (integer > 1) and says so;
//   * the CLI emitters (--emit-cli) and the ECM=/ECM2= Prime95 emitter: scope A is the
//     ECMSTAGE1= queue only;
//   * one invocation writes MULTIPLE [Worker #N] sections (ecm.py needs one run per worker).
//
// Why an estimate is enough for the tiers: the kernel picks the smallest CGBN container
// with `bits >= bits(N) + CARRY_BITS`, and a tier is 128 bits wide or more, so an error of
// a bit or two only matters near a boundary -- and near a boundary the recommendation is
// intentionally the larger tier anyway.

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace ecmgui {

// ── GPU profile (`ecm_cuda.exe --gpu-info`, D4) ───────────────────────────────────────

struct GpuTier {
    int bits = 0;                 // CGBN container size
    int tpb = 0;                  // threads per block
    int tpi = 0;                  // threads per curve
    int ipb = 0;                  // curves per block (tpb / tpi)
    int blocks_per_sm = 0;        // register-allowed resident blocks per SM
    int blocks_min = 0;           // one block per SM
    long long curves_min = 0;     // blocks_min * ipb  (the kernel's under-occupancy value)
    int blocks_wave = 0;          // register-allowed block slots
    long long curves_wave = 0;    // blocks_wave * ipb (a whole multiple = no partial wave)
};

struct GpuProfile {
    bool valid = false;
    bool not_applicable = false;  // the OpenCL build: --gpu-info prints "not_applicable"
    int device = 0;
    int sm_count = 0;
    int carry_bits = 6;
    int gpu_param = 3;
    std::string curve_model = "mont";
    int fold = 0;
    std::string name;
    std::string error;            // why it is not valid
    std::vector<GpuTier> tiers;   // ascending `bits`

    // The tier the kernel would pick for an N of `bits` bits (nullptr = none is large
    // enough). Same rule as src/cuda/stage1/montgomery.cu and `--gpu-info --bits`.
    const GpuTier *pick(int bits) const;
};

// Parses the `key=value` text of --gpu-info (the `tier …` lines carry the tier fields).
bool parse_gpu_info(const std::string &text, GpuProfile &out, std::string &err);

// ── tasks ────────────────────────────────────────────────────────────────────────────

struct GenTask {
    int source_line = 0;
    int idx = 0;                        // input order (stable tie-break, like ecm.py)
    std::string keyword;                // "ECM2" | "ECM"
    std::string aid;                    // may be empty / "N/A"
    std::string fft2, fft_hint;
    std::string k, b, c;                // original spelling
    long long n = 0;
    std::string b1, b2 = "0";           // original spelling ("110e6" stays "110e6")
    long long curves = 100;
    std::string sigma;
    std::vector<std::string> factors;
    int bits = 0;                       // effective bits of N (filled by the pipeline)
    long long curves_out = 0;           // curves the emitted line carries
};

enum class AidMode { Keep, Remove, ReplaceNA };
enum class B2Mode { Keep, Absolute, Ratio, Zero };
struct B2Override {
    B2Mode mode = B2Mode::Keep;
    std::string absolute, ratio;
    bool active() const { return mode != B2Mode::Keep; }
};

struct GenOptions {
    std::string save_pattern = "{curve}_{target}_{b1}.save";
    std::string curve_type = "m0";      // e, m0, m2, m3; the Stage1 save identity
    bool normalize_curve_prefix = true; // match Stage1's filename prefix override
    long long skip_curves = 0;
    // >= 0: use this many curves for every line (what ecm.py's --gpu-curves does, and what
    // the byte-for-byte test uses). < 0: use the recommendation.
    long long curves_fixed = -1;
    bool use_recommended = true;        // ☑ "use the recommended curves" (default on)
    int blocks_per_sm = 2;              // the `n` in curves = n * sm_count * ipb
    bool dedup = true;
    std::string sort_by = "n";          // "", "n", "n,k,b,c", "b1", … (ecm.py's field names)
    bool sort_desc = false;
    bool sort_factors = false;          // false keeps the input order (ecm.py default)
    std::string set_b1;                 // "" = keep
    std::string set_b2;                 // legacy v1 / ecm.py verbatim spelling
    B2Override b2;
    bool set_has_na = false;
    AidMode aid = AidMode::Keep;
    long long min_n = -1, max_n = -1;              // -1 = no limit
    long long min_curves = -1, max_curves = -1;
    bool valid = false;
    std::string error;
    // GUI v2 selects explicit workers. Legacy callers filter worker_devices by device.
    std::vector<int> targets;
    std::vector<std::pair<int, int>> worker_devices;
    int target_device = 0;
};

struct Pm1Options {
    bool convert = true;
    B2Override b2;
    bool drop_depth = true;
    std::string b1;
    AidMode aid = AidMode::Keep;
};

struct GenSegment {
    int worker = 0;                     // 0 = no section header
    std::vector<std::string> lines;
};

struct GenResult {
    bool ok = false;
    std::string error;
    std::string copy_only;              // non-empty if any row requires an external reader
    int converted = 0;
    int b2_overrides = 0;
    uint64_t b2_min = 0, b2_max = 0;
    void record_b2(uint64_t value) {
        if (!b2_overrides || value < b2_min) b2_min = value;
        if (!b2_overrides || value > b2_max) b2_max = value;
        ++b2_overrides;
    }
    int output_count() const {
        int count = 0;
        for (const auto& section : segments) count += static_cast<int>(section.lines.size());
        return count;
    }
    std::vector<GenTask> tasks;         // after the whole pipeline
    std::vector<std::string> warnings;
    std::vector<GenSegment> segments;   // only workers that got at least one line
    std::string text;                   // preview batch (CRLF); apply may merge it into existing sections
    int read = 0;                       // assignments seen
    int skipped_comment = 0;
    int skipped_other = 0;              // ECMSTAGE2=/other prefixes
    int skipped_unknown = 0;            // unparseable
    int filtered = 0;
    int duplicates = 0;
    std::vector<std::string> parse_errors;   // one line per rejected input line
};

// ── pipeline ─────────────────────────────────────────────────────────────────────────

// bits(k*b^n + c) - sum(bits(factor)), plain arithmetic (no bignum). Returns false with
// `err` when k/b/c/n are not usable.
bool effective_bits(const std::string &k, const std::string &b, long long n,
                    const std::string &c, const std::vector<std::string> &factors,
                    int &bits_out, std::string &err);

// Parses ONE ECM=/ECM2= line. Returns false with `err` (the same reasons ecm.py reports).
bool parse_assignment(const std::string &line, int idx, GenTask &out, std::string &err);

enum class GenFamily { Empty, Ecm, Prp, Pm1, Mixed };
struct GenInput {
    GenFamily family = GenFamily::Empty;
    int tasks = 0;
    bool pfactor = false;
};
GenInput inspect_input(const std::string& input);
int count_assignments(const std::string &input);
std::string section_text(const GenSegment&);
GenResult preview_prp(const std::string& input, const std::vector<int>& workers);
inline GenResult preview_prp(const std::string& input, int worker) {
    return preview_prp(input, std::vector<int>{worker});
}
GenResult preview_pm1(const std::string& input, const std::vector<int>& workers, const Pm1Options&);

// If multiple GPUs are selected, recommendations follow each line's assigned device.
GenResult generate(const std::string &input, const GpuProfile &gpu, const GenOptions &opt,
                   const std::map<int, GpuProfile>& profiles = {});

// Save name: the shared Stage1 {curve}_{target}_{b1} tokens plus legacy k/b/c/n/b2.
std::string render_save_name(const std::string &pattern, const GenTask &t,
                             const std::string &curve_type="m0");
// nullptr when the name is fine, else the reason (mirrors ecm_extract_b1_from_save_name:
// must end with ".save" and carry a _<B1> token whose value is a positive number).
const char *check_save_name(const std::string &name);

// ── applying ─────────────────────────────────────────────────────────────────────────

// What the target file looked like when the preview was generated: apply_append() refuses
// to write when it changed in the meantime (the queue may be running and the user may have
// edited it), which is the "re-validate mtime before apply" rule.
struct FileStamp {
    bool exists = false;
    long long size = 0;
    long long mtime = 0;
    std::uint64_t hash = 0;
};
bool stamp_file(const std::string &path, FileStamp &out);
struct QueueBatch {
    std::string path, text;
    FileStamp stamp;
};
// Lock and verify every affected file before publishing any of them. Each file
// is replaced atomically. Preserve all tasks, comments and section identities.
bool apply_batches(const std::vector<QueueBatch>&, std::string& err, size_t* appended = nullptr);
bool apply_append(const std::string &path, const std::string &text, const FileStamp &expected,
                  std::string &err, size_t *appended = nullptr);

} // namespace ecmgui
