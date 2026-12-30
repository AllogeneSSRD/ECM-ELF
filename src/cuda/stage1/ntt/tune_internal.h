#pragma once

// Host-only declarations shared by the CUDA NTT tuning and selection units.
// Backend callers use tune.h. Keep device launchers and CUDA SDK headers out of this file.
#include "tune.h"
#include "ladder.h"
#include "common/stage1/ntt/batch_policy.h"
#include "common/tune/profile.h"
#include "ecm/integer.h"
#include <algorithm>
#include <array>
#include <filesystem>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ecm_io {
class TuneFileWriter;
}

namespace ecm_stage2::tune::portable {
struct Profile;
}

namespace ecm_mersenne_ntt::tuning {
using ecm_stage1::NttConvolution;
using ecm_stage1::NttBatchDecision;
using ecm_stage1::NttBatchRates;
using ecm_stage1::choose_ntt_batch;
using ecm_stage1::Stage1NttOptions;
namespace pt = ecm_stage2::tune::portable;
using ecm_stage2::tune::Fields;
inline constexpr double near_peak = 0.95;

struct Cancelled : std::runtime_error {
    Cancelled() : std::runtime_error("Stage1 NTT tune stopped") {}
};

struct TimeLimit {};

// Measurements and candidate shapes
struct Device {
    int index;
    std::string uuid;
    size_t budget;
    size_t device_budget;
    unsigned sm_count = 1;
};

struct Measurement {
    unsigned batch = 0;
    Plan plan{};
    std::vector<double> ms;
    size_t owned = 0, observed = 0, budget = 0, naf_memory = 0;
    unsigned steps = 0, blocks = 1;
    unsigned naf_columns = 0, sample_nonzero = 0, pool_steps = 0;

    double total_ms() const { return std::accumulate(ms.begin(), ms.end(), 0.0); }

    double time() const {
        auto ordered = ms;
        std::sort(ordered.begin(), ordered.end());
        const auto middle = ordered.size() / 2;
        return ordered.size() % 2 ? ordered[middle] : (ordered[middle - 1] + ordered[middle]) / 2;
    }

    double group_ms() const { return naf_columns ? total_ms() / ms.size() : time(); }

    double throughput() const { return 1000.0 * batch / group_ms(); }
};

struct Score {
    unsigned batch = 0;
    Plan plan{};
    double rate = 0;
    double relative_sd = 0;
    double group_ms = 0;
    unsigned groups = 0;
    double run_spread = -1;
};

struct CachedPlan {
    Stage1NttOptions options;
    double rate;
};

struct Candidate {
    Stage1NttOptions options;
    Packing shape;
    bool tier_candidate = false;
};

enum : unsigned { Linear, Weighted, Mixed, Cubic, Adjacent, CandidateCount = Adjacent + 4 };

using Candidates = std::array<std::optional<Candidate>, CandidateCount>;

// One search per table entry. Competing NAF windows and radix-5 layouts
// remain local to this transform, including compaction of the four batch roles.
struct TuneSize {
    unsigned max_exp, reference_bits;
    Candidates shapes;
    std::optional<Stage1NttOptions> crt;
    unsigned prpll_length = 0, prpll_type = 0;
};

struct BatchRate {
    double rate = 0;
    unsigned repeats = 0;
};

enum BatchRole : unsigned { Single = 1, Capacity = 2, Fastest = 4, Economical = 8 };

struct BatchSelection {
    unsigned best = 0, economical = 0, find_target = 0;
    bool keep_frontier = false;
    unsigned crt_batch_first = 0; // Publish only one row per selected batch role.
};
enum class SamplePhase : unsigned { Coarse = 1, Fine = 2 };
// Extra graph instantiation is outside the timed loop. Prefer direct
// launches for close rates, both in live reporting and in the saved recipe.
inline constexpr double signed_graph_min_gain = 1.02;
enum class FineHistory { All, Hits, Snapshot };

struct SampleReport {
    bool reused = false;
    std::string skip_reason;
};

// Shared sample state for explicit tuning and runtime selection
struct NafSample {
    unsigned columns = 0, nonzero = 0;
    std::vector<int16_t> digits;
    std::vector<TuneBlock> blocks;
};

// One scalar per tuning command, one immutable sample per requested window.
class TuneNafSamples {
    uint64_t b1_;
    const std::vector<int16_t>* encoded_;
    bool fixed_block_;
    std::string cache_dir_;
    ecm_edwards::Integer scalar_;
    std::map<unsigned, NafSample> windows_;

  public:
    explicit TuneNafSamples(uint64_t b1, const std::vector<int16_t>* encoded = nullptr,
                            const std::string& cache_dir = {}, bool fixed_block = false)
        : b1_(b1), encoded_(encoded), fixed_block_(fixed_block), cache_dir_(cache_dir) {}

    bool fixed_block() const { return fixed_block_; }

    const NafSample& get(unsigned window);
};

class Calibration {
    const Device& device_;
    unsigned p_, bits_;
    std::vector<uint32_t> scalar_;
    unsigned window_ = 0;
    const NafSample* naf_sample_ = nullptr;
    size_t dictionary_limit_ = 0;
    std::vector<uint32_t> dictionary_;
    std::vector<uint32_t> projective_unit_;
    std::vector<TuneBlock> binary_blocks_;
    // One compact endpoint per coordinate and lane, keyed by the replayed block.
    std::map<unsigned, std::vector<std::array<size_t, 4>>> references_;

  public:
    Calibration(const Device& device, unsigned p, unsigned bits);

    void native(unsigned window, const NafSample& sample, size_t dictionary_limit,
                const Stage1NttOptions& options);

    Measurement measure(unsigned batch, const Stage1NttOptions& options, unsigned samples, unsigned target_ms = 0,
                        unsigned fixed_naf_steps = 0);
};

class TuneMatrix {
    const Device& device_;
    const ecm_stage1::Stage1Request& request_;
    unsigned p_, window_;
    ecm_stage1::NttTuneGrid grid_;
    double deadline_;
    TuneNafSamples& naf_samples_;
    std::optional<Calibration> calibration_;
    std::vector<Fields> history_, legacy_, pending_;
    std::set<size_t> hits_;
    std::map<unsigned, Score> measured_fine_;
    std::string checkpoint_;
    std::map<unsigned, std::pair<SamplePhase, Score>> length_bests_;

    NttBatchRates policy_rates_;
    std::map<unsigned, Score> policy_scores_;
    Score observe(SamplePhase phase, const Score& score);

  public:
    const auto& fine_scores() const { return policy_scores_; }

    void report_selection() const;
    bool header_pending = true;
    unsigned measured = 0;
    Score measured95() const;
    TuneMatrix(const Device& device, const ecm_stage1::Stage1Request& request, unsigned p, unsigned window,
               const pt::Profile& db, TuneNafSamples& naf_samples, const ecm_stage1::NttTuneGrid& grid = {},
               double deadline = 0, bool include_crt = false);

    void release_calibration() { calibration_.reset(); }

    size_t reused() const { return hits_.size(); }

    void report_lengths() const;
    void open_checkpoint(const std::string& scope, const std::string& search);
    void finish_checkpoint();
    void recheck(Score& best, const std::string& scope, const std::string& search, bool preserve_batches = false);
    std::optional<Stage1NttOptions> previous_plan(const Stage1NttOptions& options, unsigned batch,
                                                  const Plan& plan) const;
    unsigned interior(const Stage1NttOptions& options, unsigned cap) const;
    // Explicit batch ranges have no compact role rows. Recover their finer
    // measurements, including midpoints absent from the initial shortlist.
    void restore_finals(const Stage1NttOptions& base, unsigned cap, std::map<unsigned, Score>& finals,
                        FineHistory mode);
    void flush();
    bool restore_batches(const std::string& scope, const std::string& search, std::map<BatchRole, Score>& result,
                         Score& endpoint, const Stage1NttOptions* crt = nullptr, bool coarse_only = false,
                         unsigned expected_cap = 0);

    void save_batches(const std::string& scope, const std::string& search, bool complete,
                      BatchSelection selection);
    Score sample(const Stage1NttOptions& options, unsigned batch, SamplePhase phase,
                 Fields* remeasurement = nullptr, unsigned saved_target = 0, bool fresh = false,
                 SampleReport* report = nullptr, unsigned paired_steps = 0);
};

// Device, plan and cache lookup
Device device_info(int index, unsigned memory_mib);
unsigned ntt_wave_unit(const Device& device, const Stage1NttOptions& opts, unsigned length, bool is_pm1);
pt::Profile load_profile(const std::filesystem::path& path, const ecm_io::TuneFileWriter* writer = nullptr);
unsigned tile_log(unsigned length);
Stage1NttOptions fixed_plan(Stage1NttOptions o, const Plan& plan);
Fields encode_measurement(const Measurement& m, unsigned iterations);
void save_measurements(const std::string& path, const Device& device, std::vector<Fields> rows,
                       const std::string& replace_scope = {}, bool partial = false, bool observation = false,
                       const std::string& forced_search = {}, const ecm_stage1::Stage1Request* request = nullptr,
                       BatchSelection selection = {});
unsigned candidate_mode(bool weighted, unsigned length);
std::optional<Candidate> make_candidate(unsigned p, Stage1NttOptions options, bool prefer_radix5,
                                        WeightedBound bound);
std::optional<CachedPlan> decode_plan(const Fields& row, const Packing& shape, unsigned p, unsigned batch,
                                      const Stage1NttOptions& base);
unsigned naf_window(const ecm_stage1::Stage1Request& request);
const char* curve_name(const ecm_stage1::Stage1Request& request);
Candidates production_shapes(unsigned p, Stage1NttOptions options, bool native_edwards);
Candidates tune_shapes(unsigned p, const Stage1NttOptions& options, bool native_edwards);
std::vector<unsigned> crt_lengths(unsigned type);
std::vector<Stage1NttOptions> crt_candidates(unsigned p, const Stage1NttOptions& base, unsigned type,
                                             ecm_stage1::TuneRange lengths = {}, bool compare_fusion = false);
std::vector<Stage1NttOptions> short_crt_candidates(unsigned p, const Stage1NttOptions& base, unsigned type,
                                                   bool compare_fusion);
std::optional<CachedPlan> decode_crt(const Fields& row, const Stage1NttOptions& base, unsigned p, unsigned batch,
                                     unsigned window, bool observations = false);
std::vector<TuneSize> plan_tune_lengths(const Stage1NttOptions& options, const ecm_stage1::NttTuneGrid& grid,
                                        bool native_edwards);
std::array<BatchMemory, CandidateCount> production_capacity(const ecm_stage1::Stage1Request& request,
                                                            const Device& device, unsigned p, unsigned window,
                                                            const Candidates& shapes,
                                                            bool reserve_dictionary_workspace = true);
Plan describe_dispatch(const Device&, unsigned p, unsigned batch, const Stage1NttOptions&, unsigned window,
                       size_t dictionary_budget = 0);
bool compatible_workload(const Fields& row, const ecm_stage1::Stage1Request& request, unsigned window);
bool fits_recorded_memory(const Fields& row, const Device& device, const ecm_stage1::Stage1Request& request);
bool same_dispatch(const Fields& row, const Plan& plan, bool pm1 = false);
bool reusable_dispatch(const Fields& row, const Device& device, unsigned p, unsigned batch,
                       const Stage1NttOptions& options, unsigned window);

// Batch and measurement reports
NttBatchRates batch_rates(const std::map<unsigned, BatchRate>& rows);
unsigned recommended_batch(const std::map<unsigned, BatchRate>& rows, unsigned percent = 95);
void report_batch_policy(unsigned p, unsigned window, const NttBatchRates& rates, const Stage1NttOptions& options);
void table_header(bool diagnostics);
void print_measurement(const Measurement& m, bool diagnostics, const char* batch_unit = "c");
std::string throughput_change(double current, double previous);
void use_table_header(const char* values, int option_width = 22, bool compare_baseline = false);
void use_table_row(const char* option, double rate, double ms, const char* status, const std::string& values,
                   int option_width = 22, double baseline_rate = 0);
void round_header(unsigned p, unsigned window, const char* phase);
void report_batch_rows(const std::map<BatchRole, Score>& scores, unsigned percent, const char* batch_unit,
                       bool diagnostics);
void report_batches(const std::map<BatchRole, Score>& scores, const Score& old95, const Score& measured95,
                    unsigned p, unsigned w, bool diagnostics, unsigned percent = 95);

// Curve and P-1 searches
using EdwardsPrpllRows = std::map<unsigned, const Fields*>;
pt::Profile load_edwards_prpll_runtime(const std::string& path);
EdwardsPrpllRows edwards_prpll_rows(const pt::Profile& db, const Device& device, unsigned p, unsigned window,
                                    const Stage1NttOptions& options, size_t naf_budget = 0, bool exact = false);
NttBatchDecision edwards_prpll_batch(const EdwardsPrpllRows& rows, unsigned limit, const Stage1NttOptions& ntt);
bool tune_windows(const Device& device, const ecm_stage1::Stage1Request& request, unsigned p,
                  const Candidates& shapes, const ecm_stage1::NttTuneGrid& grid, TuneNafSamples& naf_samples,
                  const std::vector<unsigned>& windows, bool compete, bool exhaustive, double deadline,
                  bool recheck_cached = false);
bool tune_edwards_prpll(const ecm_stage1::Stage1Options& task, uint64_t b1, const ecm_stage1::NttTuneGrid& grid,
                        double deadline, bool runtime_probe = false);
bool tune_crt_windows(const Device& device, const ecm_stage1::Stage1Request& request,
                      const ecm_stage1::NttTuneGrid& grid, TuneNafSamples& naf_samples, const pt::Profile& db,
                      unsigned p, const Stage1NttOptions& candidate, const std::vector<unsigned>& windows,
                      bool compete, double deadline, Score* comparison_best);
void append_crt_tune_lengths(std::vector<TuneSize>& plan, const Stage1NttOptions& base,
                             const ecm_stage1::NttTuneGrid& grid);
void append_prpll_tune_lengths(std::vector<TuneSize>& plan, const Stage1NttOptions& base,
                               const ecm_stage1::NttTuneGrid& grid, unsigned type);
int tune_pm1(const ecm_stage1::Stage1Options& task, uint64_t b1, const ecm_stage1::NttTuneGrid& grid,
             bool exhaustive, unsigned seconds);
} // namespace ecm_mersenne_ntt::tuning
