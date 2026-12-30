#include "tune.h"
#include "common/stage1/ntt/adaptive_tune.h"
#include "../../runtime/tune_device.h"
#include "crt_edwards.h"
#include "edwards_tune_store.h"
#include "common/stage1/ntt/batch_timing.h"
#include "common/stage1/ntt/naf_tune.h"
#include "pm1_crt.h"
#include "pm1_crt32.h"
#include "pm1_prpll.h"
#include "prpll_cache.h"
#include "pm1_timing.h"
#include "profiles.h"
#include "ecm/stage1/bounds.h"
#include "ecm/stage1/ntt_target.h"
#include "ladder.h"
#include "ecm/stage1/scalar.h"
#include "../../../common/stage1/execution.h"
#include "../../../common/stage1/ntt/dictionary.h"
#include "dictionary_layout.h"
#include <set>
#include "ecm/stage1/ntt_sizes.h"
#include "ecm/stage1/ntt_shape_text.h"
#include "ecm/stage1/prpll_uses.h"
#include "../../../cuda/ntt/runtime.h"
#include "../../../common/stage1/edwards/memory.h"
#include "../../../io/files.h"
#include "io/tune_file.h"
#include "../../../common/stage2/planning/tune_portable.h"
#include "ecm/platform/logging.h"
#include "ecm/platform/program_version.h"
#include "ecm/platform/stop.h"
#include <algorithm>
#include <cstdio>
#include <array>
#include <charconv>
#include <climits>
#include <cmath>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iterator>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <tuple>

namespace ecm_mersenne_ntt {
namespace {
using ecm_stage1::NttConvolution;
using ecm_stage1::NttBatchDecision;
using ecm_stage1::NttBatchRates;
using ecm_stage1::choose_ntt_batch;
using ecm_stage1::Stage1NttOptions;
namespace pt = ecm_stage2::tune::portable;
using ecm_stage2::tune::Fields;
constexpr double near_peak = 0.95;
constexpr const char* modes[] = {"linear", "weighted"};

struct Device {
    int index;
    std::string uuid;
    size_t budget;
    size_t device_budget;
    unsigned sm_count = 1;
};

Device device_info(int index, unsigned memory_mib) {
    pt::discover_devices();
    CK(cudaSetDevice(index));
    CK(cudaFree(nullptr));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, index));
    size_t free = 0, total = 0;
    CK(cudaMemGetInfo(&free, &total));
    std::string uuid;
    constexpr char hex[] = "0123456789abcdef";
    for (unsigned char byte : prop.uuid.bytes) {
        uuid += hex[byte >> 4];
        uuid += hex[byte & 15];
    }
    return {index, uuid, memory_budget(free, memory_mib), memory_budget(free, 0),
            unsigned(std::max(prop.multiProcessorCount, 1))};
}

unsigned ntt_wave_unit(const Device& device, const Stage1NttOptions& opts, unsigned length, bool is_pm1) {
    if (is_pm1) {
        if (is_pm1_crt32_type(opts.type_pm1)) return pm1_crt32_wave_unit(device.index);
        if (is_prpll_type(opts.type_pm1)) return 1u;
        const unsigned tile = opts.tile ? (1u << opts.tile) : 256u;
        const unsigned g1 = length ? std::max(1u, length / tile) : 1u;
        return ecm_stage1::wave_batch_unit(device.sm_count, 1u, g1);
    }
    if (opts.edwards_crt_type()) {
        // Edwards CRT20/21/13 core inverse kernels launch dim3(group.count, 4).
        return ecm_stage1::wave_batch_unit(device.sm_count, 1u, 4u);
    }
    const unsigned tile = opts.tile ? (1u << opts.tile) : 256u;
    const unsigned g1 = length ? std::max(1u, length / tile) : 1u;
    return ecm_stage1::wave_batch_unit(device.sm_count, 1u, g1);
}

pt::Profile load(const std::filesystem::path& path, const ecm_io::TuneFileWriter* writer = nullptr) {
    if (path.empty()) return {};
    pt::discover_devices();
    const auto bytes = writer ? writer->read() : ecm_io::read_tune_file(path);
    if (bytes) return pt::Profile::parse(*bytes,false,path);
    const auto legacy = path.parent_path() / "stage2_ecm_tune.toml";
    if (path.filename() == "tune.toml")
        if (const auto prior = ecm_io::read_tune_file(legacy)) return pt::Profile::parse(*prior,false,legacy);
    return {};
}

unsigned tile_log(unsigned length) {
    return ecm_stage1::stage1_ntt_length_log(ecm_stage1::stage1_ntt_radix2_length(length));
}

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

unsigned linear_exponent_limit(unsigned length, unsigned bpw) {
    unsigned lo = 0, hi = (length - 1) / 2;
    while (lo < hi) {
        const unsigned mid = lo + (hi - lo + 1) / 2;
        if (exact_ok_terms(mid, bpw)) lo = mid;
        else hi = mid - 1;
    }
    return lo * bpw;
}

ecm_stage1::NttPfaCode pfa_code(const Plan& plan) {
    using Code = ecm_stage1::NttPfaCode;
    if (plan.dataflow & Radix5ForwardOuter) return Code::FusedOuter;
    if (plan.dataflow & CoalescedRadix5) return Code::Coalesced;
    return plan.dataflow & PfaRadix5 ? Code::Direct : Code::None;
}

void table_header(bool diagnostics) {
    ecm_ts_fprintf(stdout,"%6s %7s %-22s %5s %11s %11s %7s %6s %11s%s %s\n",
        "length", "max_exp", "ntt_shape", "batch", "iter/s", "graph_steps",
        "GPU ms", "steps", "steps/block", diagnostics ? " dataflow" : "", "pipeline");
}

void print_measurement(const Measurement& m, bool diagnostics, const char* batch_unit="c") {
    const auto& p = m.plan;
    const auto shape = tune_shape_descriptor(p);
    const auto batch = std::to_string(m.batch) + batch_unit;
    ecm_ts_fprintf(stdout,"%6u %7u %-22s %5s %11.3f %11u %7.3f %6u %11u%s %s\n",
        p.length, p.max_exp, shape.c_str(), batch.c_str(), m.throughput()*m.steps, p.window,
        m.group_ms(), m.steps, m.steps / m.blocks, ntt_dataflow_suffix(p,diagnostics).c_str(),
        ntt_pipeline(p).c_str());
}

void apply_radix5_layout(Stage1NttOptions& options, unsigned flow) {
    using Layout = Stage1NttOptions::MixedLayout;
    options.mixed_layout = flow & CoalescedRadix5 ? Layout::Coalesced :
                           flow & PfaRadix5 ? Layout::Pfa : Layout::Twiddle;
    options.fused_radix5_inverse = (flow & Radix5InverseLimbSums) != 0;
    options.fused_radix5_forward = (flow & Radix5ForwardOuter) != 0;
}

NttConvolution crt_convolution(unsigned type) {
    return type == 13 ? NttConvolution::Crt13 : type == 21 ? NttConvolution::Crt21 : NttConvolution::Crt20;
}

const char* tune_ntt_type(const Plan& plan) {
    if (plan.edwards_crt_type == 13) return pt::crt13_ntt_type;
    if (plan.edwards_crt_type == 20) return pt::crt20_ntt_type;
    if (plan.edwards_crt_type == 21) return pt::crt21_ntt_type;
    return plan.weighted ? pt::weighted_ntt_type : pt::linear_ntt_type;
}

Stage1NttOptions fixed_plan(Stage1NttOptions o, const Plan& plan) {
    if (ecm_stage1::stage1_ntt_radix5(plan.length)) apply_radix5_layout(o, plan.dataflow);
    o.convolution = plan.weighted ? NttConvolution::Weighted : NttConvolution::Linear;
    o.length = plan.length;
    // Weighted CRT recalculates digit widths for the exponent under the configured cap.
    if (!ecm_stage1::is_edwards_weighted_crt(plan.edwards_crt_type)) o.bpw = plan.bpw;
    o.tile = plan.tile;
    o.outer_max = plan.outer_max;
    o.window = int(plan.window);
    o.warp_tail = int(plan.warp_tail);
    o.uses = plan.uses;
    if (plan.edwards_crt_type) {
        o.convolution = crt_convolution(plan.edwards_crt_type);
        o.crt_fusion = plan.dataflow & Edwards2XYFrequency ? Stage1NttOptions::CrtFusion::FourWay :
            Stage1NttOptions::CrtFusion::Separate;
    }
    return o;
}

Fields encode(const Measurement& m, unsigned iterations) {
    const auto& plan = m.plan;
    Fields row{
        {"length", std::to_string(plan.length)},
        {"max_exp", std::to_string(plan.max_exp)},
        {"iter_per_s", pt::numeric(m.throughput() * iterations)}, {"batch", std::to_string(m.batch)},
        {"ntt_type", pt::quoted(tune_ntt_type(plan))},
        {"bpw", std::to_string(plan.bpw)}, {"tile", std::to_string(plan.tile)},
        {"max_radix_bits", std::to_string(plan.outer_max)}, {"passes_forward", std::to_string(plan.passes)},
        {"forward", pt::quoted(plan.forward)}, {"inverse", pt::quoted(plan.inverse)},
        {"graph_bits", std::to_string(plan.window)}, {"warp_tail", std::to_string(plan.warp_tail)},
        {"dataflow", std::to_string(plan.dataflow)},
        {"repeats", std::to_string(m.ms.size())}, {"ntt_memory_bytes", std::to_string(m.owned)},
        {"naf_memory_bytes", std::to_string(m.naf_memory)},
        {"peak_bytes", std::to_string(std::max(m.owned, m.observed))},
        {"budget_bytes", std::to_string(m.budget)}
    };
    if (!plan.uses.empty()) row["uses"] = pt::quoted(plan.uses.text());
    pt::stamp_provenance(row);
    return row;
}

struct BatchSelection {
    unsigned best = 0, economical = 0, find_target = 0;
    bool keep_frontier = false;
    unsigned crt_batch_first = 0; // Publish only one row per selected batch role.
};

std::vector<Fields> compact_batch_rows(std::vector<Fields> rows, const std::string& search, BatchSelection selection = {});
bool fits_recorded_memory(const Fields&, const Device&, const ecm_stage1::Stage1Request&);

void persist(const std::string& path, const Device& device, std::vector<Fields> rows,
             const std::string& replace_scope = {}, bool partial = false, bool observation = false,
             const std::string& forced_search = {}, const ecm_stage1::Stage1Request* request = nullptr, BatchSelection selection = {}) {
    if (path.empty() || rows.empty()) return;
    ecm_io::TuneFileWriter writer{std::filesystem::path(path)};
    auto production = load(std::filesystem::path(path), &writer);
    // Goldilocks searches keep their batch/Graph search state in the same
    // device-local history as CRT. Paired decisions stay in production.
    const bool gold_search = !partial && !replace_scope.empty() && !selection.crt_batch_first &&
        edwards_store::managed(rows.front());
    pt::Profile gold_history;
    if (gold_search) gold_history=edwards_store::history(path);
    const bool gold_imported=gold_search && edwards_store::import_legacy(gold_history,production);
    auto& db=gold_search ? gold_history : production;
    // Short probes can flush both Goldilocks and CRT samples together.
    const auto split=partial || gold_search ? rows.end() : std::stable_partition(rows.begin(),rows.end(),
        [](const Fields& r){return !edwards_store::managed(r);});
    if (split!=rows.end()) {
        auto history=edwards_store::history(path);
        const bool imported=edwards_store::import_legacy(history,db);
        const auto id=std::to_string(history.condition({{"uuid_hex",pt::quoted(device.uuid)}}));
        std::vector<Fields> samples(std::make_move_iterator(split),std::make_move_iterator(rows.end()));
        rows.erase(split,rows.end());
        for (auto& row:samples) row["condition"]=id;
        if (selection.crt_batch_first) {
            pt::Profile merged;
            merged.conditions=history.conditions;
            auto& prior=history.stage1_ntt;
            for (auto& old:prior) {
                if (old.at("condition")!=id || !old.count("batch_search") ||
                    pt::text(old,"batch_scope")!=replace_scope) continue;
                if (request && pt::text(old,"batch_search")==forced_search && fits_recorded_memory(old,device,*request)) {
                    merged.update_stage1_ntt(std::move(old));
                    old.clear();
                } else edwards_store::retire(old);
            }
            prior.erase(std::remove_if(prior.begin(),prior.end(),[](const Fields& row){return row.empty();}),prior.end());
            for (auto& sample:samples) merged.update_stage1_ntt(std::move(sample));
            samples=compact_batch_rows(std::move(merged.stage1_ntt),forced_search,selection);
        }
        for (auto& sample:samples) history.update_stage1_ntt(std::move(sample));
        for (auto& row:rows) {
            row["condition"]=std::to_string(db.condition({{"uuid_hex",pt::quoted(device.uuid)}}));
            db.update_stage1_ntt(std::move(row),observation);
        }
        edwards_store::publish(path,writer,db,history,imported);
        return;
    }
    for (auto& row:rows)
        if (pt::edwards_crt_type(row)) row["min_exp"]=std::to_string(pt::crt_min_exp(row));
    const auto condition = std::to_string(db.condition({{"uuid_hex", pt::quoted(device.uuid)}}));
    for (auto& row : rows) row["condition"] = condition;
    if (!replace_scope.empty()) {
        const auto belongs = [&](const Fields& r) {
            return r.at("condition") == condition && r.count("batch_scope") &&
                   pt::text(r,"batch_scope") == replace_scope;
        };
        if (pt::stage1_paired(rows.front())) {
            db.stage1_ntt.erase(std::remove_if(db.stage1_ntt.begin(),db.stage1_ntt.end(),belongs),db.stage1_ntt.end());
            db.update_stage1_ntt(std::move(rows.front()));
            writer.write(db.production_bytes(true));
            return;
        }
        // Force searches run cold. Compare with the latest completed search only
        // at publication, so a slower rerun cannot demote its best batch.
        if (!forced_search.empty()) {
            pt::Profile merged;
            merged.conditions = db.conditions;
            for (const auto& old : db.stage1_ntt)
                if (belongs(old) && old.count("batch_search") && pt::text(old,"batch_search")==forced_search &&
                    fits_recorded_memory(old,device,*request))
                    merged.update_stage1_ntt(old);
            for (auto& row : rows) merged.update_stage1_ntt(std::move(row));
            rows = compact_batch_rows(std::move(merged.stage1_ntt),forced_search,selection);
        }
        // An unselected batch normally stays out of a compact search. Keep
        // measuring published decisions, and retain new memory/rate tradeoffs.
        const auto less=[](const Fields& a,const Fields& b) {
            return pt::matrix_row_less(a,b,pt::ntt_row_order);
        };
        pt::Profile alternatives;
        alternatives.conditions = db.conditions;
        for (const auto& row : rows)
            if (!row.count("batch_scope")) alternatives.update_stage1_ntt(row);
        std::map<Fields,unsigned,decltype(less)> counts(less);
        for (const auto& row : alternatives.stage1_ntt) ++counts[row];
        for (const auto& old : db.stage1_ntt) {
            const auto it = counts.find(old);
            if (it != counts.end() && (!belongs(old) || old.count("batch_search") || pt::optional_uint(old,"explicit_batch")))
                ++it->second;
        }
        rows.erase(std::remove_if(rows.begin(),rows.end(),[&](const Fields& row) {
            return !row.count("batch_scope") && counts.at(row) < 2;
        }),rows.end());
        // Superseded search roles expire, but their measurements can still
        // be the best choice under another memory budget.
        db.stage1_ntt.erase(std::remove_if(db.stage1_ntt.begin(),db.stage1_ntt.end(),[&](const Fields& old) {
            return belongs(old) && !old.count("batch_search") && !pt::optional_uint(old,"explicit_batch");
        }),db.stage1_ntt.end());
        for (auto& old : db.stage1_ntt)
            if (belongs(old))
                for (const char* key : {"batch_scope","batch_search","batch_roles","capacity_iter_per_s"}) old.erase(key);
    }
    for (auto& row : rows) db.update_stage1_ntt(std::move(row),observation);
    if (gold_search) edwards_store::publish(path,writer,production,db,gold_imported);
    // A partial search resumes into UUID-local history, including the
    // original budget validation. Project only completed production rows.
    else writer.write(partial ? db.serialize(false) : db.production_bytes(!observation));
}

struct Cancelled : std::runtime_error { Cancelled() : std::runtime_error("Stage1 NTT tune stopped") {} };
struct TimeLimit {};

struct NafSample {
    unsigned columns = 0, nonzero = 0;
    std::vector<int16_t> digits;
    std::vector<TuneBlock> blocks;
};

void prepare_blocks(NafSample& sample) {
    auto blocks = ecm_stage1::ntt_tune::naf_blocks(sample.digits, sample.columns, sample.nonzero);
    for (auto& block : blocks)
        sample.blocks.push_back({block.steps, block.span, block.nonzero, std::move(block.digits)});
}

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

    const NafSample& get(unsigned window) {
        const auto found = windows_.find(window);
        if (found != windows_.end()) return found->second;
        std::optional<EcmEdwardsNaf> encoding;
        if (!encoded_) {
            if (!mpz_sgn(scalar_.v)) {
                const bool ready = cache_dir_.empty() ? ecm_build_lcm_exponent(scalar_.v, b1_, 48) :
                    ecm_stage1::compute_batch_s(scalar_.v, double(b1_), 48, cache_dir_);
                if (!ready) throw std::runtime_error("cannot build tune scalar");
            }
            encoding.emplace(scalar_.v, window);
        }
        using namespace ecm_stage1;
        NafSample sample;
        sample.columns = encoded_ ? unsigned(encoded_->size()) : encoding->bits;
        sample.digits = ntt_tune::sample_naf(sample.columns, [&](unsigned i) {
            return encoded_ ? (*encoded_)[i] : int16_t(encoding->digit(sample.columns - 1 - i));
        });
        const auto bits = unsigned(sample.digits.size());
        sample.nonzero = unsigned(std::count_if(sample.digits.begin(), sample.digits.end(),
                                                [](auto digit) { return digit != 0; }));
        prepare_blocks(sample);
        ecm_log_accent(EcmLogAccent::Subtitle,"stage1_ntt_naf_sample: b1=%llu naf=%u columns=%u sampled=%u nonzero=%u\n",
                       static_cast<unsigned long long>(b1_), window, sample.columns, bits, sample.nonzero);
        return windows_.emplace(window, std::move(sample)).first->second;
    }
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
    std::map<unsigned, std::vector<std::array<size_t,4>>> references_;
public:
    Calibration(const Device& device, unsigned p, unsigned bits)
        : device_(device), p_(p), bits_(bits), scalar_((bits + 31) / 32) {
        std::mt19937 random(0x67ae128bu);
        for (auto& word : scalar_) word = random();
        for (unsigned steps = 4; steps < bits; steps *= 2) binary_blocks_.push_back({steps, 0, 0, {}});
        binary_blocks_.push_back({bits, 0, 0, {}});
    }

    void native(unsigned window, const NafSample& sample, size_t dictionary_limit,
                const Stage1NttOptions& options) {
        window_ = window;
        dictionary_limit_ = dictionary_limit;
        naf_sample_ = &sample;
        const unsigned words = (p_ + 31) / 32;
        bool use_gpu = !options.edwards_crt_type() &&
            ecm_edwards::ntt::prefer_device_dictionary(p_,1,window,options.naf_gpu_min_bits);
        const bool report_setup = use_gpu || options.naf_gpu_min_bits || p_ >= (1u << 20);
        const double started = now_s();
        if (report_setup)
            ecm_log_accent(EcmLogAccent::Subtitle,"stage1_ntt_dictionary: p=%u naf=%u entries=%u preparing\n",
                           p_,window,1u << (window-2));
        dictionary_.resize(size_t(4u << (window - 2)) * words);
        ecm_edwards::Integer n, d, x, y, a24, factor;
        mpz_setbit(n.v, p_);
        mpz_sub_ui(n.v, n.v, 1);
        // Represent the neutral point as (0:u:u). Dense coordinates exercise
        // normal reduction costs from the first doubling of a short sample.
        std::mt19937 random(0x1f83d9abu);
        projective_unit_.resize(words);
        do {
            std::generate(projective_unit_.begin(), projective_unit_.end(), [&]{ return random(); });
            if (p_ % 32) projective_unit_.back() &= (1u << (p_ % 32)) - 1;
            mpz_import(y.v, words, -1, sizeof(uint32_t), 0, 0, projective_unit_.data());
            mpz_gcd(factor.v, y.v, n.v);
        } while (mpz_cmp_ui(factor.v, 1) != 0);
        ecm_edwards::MersenneConstruction context(n.v);
        const auto build = [&] {
            if (use_gpu) {
                std::vector<uint32_t> seed(3ull * words);
                auto* dst = seed.data();
                for (mpz_srcptr coordinate : {x.v,y.v,d.v}) {
                    mpz_export(dst,nullptr,-1,sizeof(uint32_t),0,0,coordinate);
                    dst += words;
                }
                EdwardsNaf naf{window,sample.digits,seed,dictionary_limit,true};
                naf.affine_output = &dictionary_;
                try {
                    const auto prep = edwards_naf(device_.index,p_,1,seed,naf,options,Control{});
                    return prep.dictionary_status.at(0) == 0;
                } catch (const BudgetError&) {
                    use_gpu = false;
                }
            }
            return ecm_edwards::ntt::affine_dictionary(dictionary_,1,0,words,window,x.v,y.v,d.v,n.v,factor.v)
                == ecm_edwards::Setup::Ready;
        };
        for (unsigned sigma = 26; sigma < 42; ++sigma) {
            if (ecm_stage1_stop_requested()) throw Cancelled();
            if (ecm_edwards::construct(d.v, x.v, y.v, a24.v, factor.v, sigma, n.v, &context)
                    == ecm_edwards::Setup::Ready && build()) break;
            if (sigma != 41) continue;
            // An order-four point also has a valid affine table over this ring.
            ecm_log_accent(EcmLogAccent::Subtitle,"stage1_ntt_probe: p=%u using order-four calibration point\n", p_);
            use_gpu = false;
            ecm_edwards::ntt::order_four_calibration_dictionary(dictionary_,words,n.v);
        }
        if (report_setup)
            ecm_log_accent(EcmLogAccent::Subtitle,"stage1_ntt_dictionary: p=%u naf=%u builder=%s setup_ms=%.3f\n",
                           p_,window,use_gpu ? "gpu" : "host",1000*(now_s()-started));
    }

    Measurement measure(unsigned batch, const Stage1NttOptions& options, unsigned samples, unsigned target_ms = 0,
                        unsigned fixed_naf_steps = 0) {
        if (ecm_stage1_stop_requested()) throw Cancelled();
        const unsigned words = (p_ + 31) / 32;
        const size_t stride = size_t(words) * batch;
        std::vector<uint32_t> active((window_ ? 3 : 6) * stride);
        Measurement m;
        m.batch = batch;
        Control control;
        control.describe = [&](const Plan& plan) { m.plan = plan; };
        control.poll = [](unsigned) { return Control::Action{false, ecm_stage1_stop_requested()}; };
        control.sample_target_ms = target_ms;
        const auto& pool = window_ ? naf_sample_->blocks : binary_blocks_;
        std::vector<TuneBlock> fixed;
        if (fixed_naf_steps) {
            auto block = std::upper_bound(pool.begin(),pool.end(),fixed_naf_steps,
                [](unsigned steps,const TuneBlock& candidate){ return steps < candidate.steps; });
            fixed.push_back(block == pool.begin() ? pool.front() : *std::prev(block));
        }
        const auto& blocks = fixed.empty() ? pool : fixed;
        control.sample_blocks = &blocks;
        Run run;
        if (window_) {
            m.naf_columns = naf_sample_->columns;
            for (unsigned slot : {1u, 2u})
                for (unsigned lane = 0; lane < batch; ++lane)
                    std::copy(projective_unit_.begin(), projective_unit_.end(),
                              active.begin() + slot*stride + size_t(lane)*words);
            const size_t slots = dictionary_.size() / words;
            if (batch > 1 && slots * stride > ecm_edwards_memory::ntt_host_budget() / sizeof(uint32_t))
                throw BudgetError("calibration host dictionary exceeds available memory");
            std::vector<uint32_t> table(batch > 1 ? slots * stride : 0);
            for (size_t i = 0; batch > 1 && i < slots; ++i)
                for (unsigned lane = 0; lane < batch; ++lane)
                    std::copy_n(dictionary_.data() + i * words, words, table.data() + i * stride + lane * words);
            EdwardsNaf naf{window_, naf_sample_->digits, batch == 1 ? dictionary_ : table, dictionary_limit_};
            run = options.edwards_crt_type() ? edwards_crt_naf(device_.index,p_,batch,active,naf,options,control,samples) :
                edwards_naf(device_.index,p_,batch,active,naf,options,control,samples);
        } else {
            for (unsigned slot=0; slot<6; ++slot) {
                std::mt19937 random(0x67ae128bu + slot);
                auto first = active.begin() + slot*stride;
                for (unsigned lane=0; lane<batch; ++lane, first+=words) {
                    std::generate_n(first,words,[&]{return random();});
                    if (p_ % 32) first[words-1] &= (1u << (p_%32)) - 1;
                    *first &= 0xfffffffeu; // Keep every residue below M.
                }
            }
            run = ladder(device_.index, p_, batch, active, scalar_, bits_, options, control, samples);
        }
        m.blocks = run.blocks_per_sample;
        if (run.stopped) throw Cancelled();
        const auto& block = blocks[run.sample_block_index];
        m.pool_steps = pool.back().steps;
        m.steps = block.steps * m.blocks;
        m.sample_nonzero = block.nonzero;
        auto& reference = references_[block.steps];
        const auto common = reference.size();
        if (common < batch) reference.resize(batch);
        for (unsigned slot = 0; slot < (window_ ? 3u : 4u); ++slot) {
            for (unsigned lane = 0; lane < batch; ++lane) {
                const auto* coordinate = run.points.data() + slot*stride + size_t(lane)*words;
                const std::string_view bytes(reinterpret_cast<const char*>(coordinate), words*sizeof(*coordinate));
                const auto hash = std::hash<std::string_view>{}(bytes);
                if (lane < common && hash != reference[lane][slot])
                    throw std::runtime_error("NTT tune endpoint mismatch at length=" + std::to_string(m.plan.length) +
                        " columns=" + std::to_string(block.steps) + " curve=" + std::to_string(lane) +
                        " coordinate=" + std::to_string(slot));
                reference[lane][slot] = hash;
            }
        }
        m.ms = std::move(run.device_ms);
        m.owned = run.owned_bytes;
        m.observed = run.observed_bytes;
        m.budget = run.budget_bytes;
        m.naf_memory = run.dictionary_spectra_bytes + run.dictionary_workspace_bytes;
        return m;
    }
};

struct Cached {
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

unsigned candidate_mode(bool weighted, unsigned length) {
    if (!weighted) return Linear;
    if (ecm_stage1::stage1_ntt_radix3(length)) return Cubic;
    return ecm_stage1::stage1_ntt_radix5(length) ? Mixed : Weighted;
}

std::optional<Candidate> candidate(unsigned p, Stage1NttOptions options, bool prefer_radix5,
                                   WeightedBound bound) {
    try {
        const auto shape = resolve_packing(p, options, prefer_radix5, bound);
        if (options.tile <= tile_log(shape.length)) {
            options.length = shape.length;
            return Candidate{std::move(options), shape};
        }
    } catch (const std::invalid_argument&) {}
    return {};
}

enum class TuneMatch { Exact, LayoutHint };

// Older profiles can use a broader max_exp than the measured tier.
bool same_edwards_tier(const Fields& row, unsigned p) {
    const auto n = unsigned(pt::optional_uint(row,"length"));
    const auto ref = unsigned(pt::optional_uint(row,"reference_bits"));
    if (n < 64 || !ref || ref == p || !pt::optional_uint(row,"naf_window") ||
        pt::text(row,"ntt_type") != pt::weighted_ntt_type) return true;
    return ecm_stage1::edwards_ntt_terms(ref,n) == ecm_stage1::edwards_ntt_terms(p,n);
}

std::optional<Cached> decode(const Fields& row, const Packing& shape, unsigned p, unsigned batch,
                            const Stage1NttOptions& base) {
    using ecm_stage2::tune::uint;
    if (pt::edwards_crt_type(row)) return {};
    const bool weighted = pt::text(row,"ntt_type") == pt::weighted_ntt_type;
    if (uint(row,"batch") != batch || uint(row,"length") != shape.length || weighted != base.weighted()) return {};
    const unsigned tile = unsigned(uint(row,"tile")), outer = unsigned(uint(row,"max_radix_bits"));
    const auto window = int(uint(row,"graph_bits")), warp = int(uint(row,"warp_tail"));
    const auto fixed = layout_constraints(base, int(tile_log(shape.length)), false);
    if ((fixed.tile && tile != unsigned(fixed.tile)) || (fixed.outer && outer != unsigned(fixed.outer)) ||
        (fixed.window >= 0 && window != fixed.window) ||
        (fixed.warp_tail == 0 && warp) || (fixed.warp_tail == 1 && tile >= 5 && !warp)) return {};
    if (weighted && base.tight_weighted_bound &&
        (p < pt::optional_uint(row,"min_exp") || !same_edwards_tier(row,p))) return {};
    auto o = base;
    o.length = shape.length;
    o.bpw = shape.bpw;
    o.tile = tile;
    o.outer_max = outer;
    o.window = window;
    o.warp_tail = warp;
    if (row.count("uses")) o.uses = ecm_stage1::parse_ntt_uses(pt::text(row,"uses"));
    if (ecm_stage1::stage1_ntt_radix5(shape.length) && row.count("dataflow")) {
        apply_radix5_layout(o, unsigned(uint(row,"dataflow")));
        if (o.fused_radix5_inverse && p / shape.length < radix5_limb_min_digit_bits) return {};
    }
    return Cached{std::move(o), ecm_stage2::tune::real(row,"iter_per_s")};
}

unsigned naf_window(const ecm_stage1::Stage1Request& request) {
    return request.options.execution.selection.curve == ecm_stage1::CurveModel::Edwards
        ? unsigned(request.options.execution.naf_w) : 0;
}

const char* curve_name(const ecm_stage1::Stage1Request& request) {
    return request.options.execution.selection.curve == ecm_stage1::CurveModel::Edwards ? "edwards" : "mont0";
}

Candidates production_shapes(unsigned p, Stage1NttOptions options, bool native_edwards) {
    using ecm_stage1::ntt_max_exp;
    const auto bound = native_edwards ? WeightedBound::UnsignedProducts : WeightedBound::Conservative;
    Candidates shapes;
    if (!options.automatic()) {
        const auto packing = resolve_packing(p, options, true, bound);
        const unsigned mode = candidate_mode(options.weighted(), packing.length);
        options.length = packing.length;
        shapes[mode] = Candidate{std::move(options), packing};
        return shapes;
    }
    options.convolution = NttConvolution::Linear;
    shapes[Linear] = candidate(p, options, false, bound);
    options.convolution = NttConvolution::Weighted;
    auto binary = candidate(p, options, false, bound);
    if (binary && !ecm_stage1::stage1_ntt_radix5(binary->shape.length)) shapes[Weighted] = binary;
    auto mixed = candidate(p, options, true, bound);
    if (mixed && ecm_stage1::stage1_ntt_radix5(mixed->shape.length)) shapes[Mixed] = mixed;
    if (!options.length && native_edwards) {
        // Consider the wide family once the preceding radix-5 length reaches its limit.
        constexpr std::pair<unsigned, unsigned> cubic_ranges[] = {{768, 13313}, {1536, 26113}, {3072, 63489},
            {6144, ntt_max_exp(5120, true, true) + 1}, {12288, ntt_max_exp(10240, true, true) + 1},
            {24576, ntt_max_exp(20480, true, true) + 1}, {49152, ntt_max_exp(40960, true, true) + 1},
            {98304, ntt_max_exp(81920, true, true) + 1}, {196608, ntt_max_exp(163840, true, true) + 1}};
        for (const auto& [length, first] : cubic_ranges) {
            if (p < first || p > ecm_stage1::ntt_max_exp(length, true, options.tight_weighted_bound)) continue;
            options.length = length;
            shapes[Cubic] = candidate(p, options, false, bound);
            break;
        }
        // The fastest family may change before the previous length runs
        // out of digits. Include the first usable length in each tier.
        if (options.tight_weighted_bound) {
            unsigned shortest = 0, covered = 0, next = Adjacent;
            for (const auto& size : ecm_stage1::ntt_sizes) {
                const auto n = size.length;
                if (n > p || (covered == 4 && 2*n > 3*shortest)) break;
                if (n < 64 || p > size.edwards) continue;
                const bool special = shortest && 2*n <= 3*shortest && (n == 32768 || n == 262144);
                const auto terms = ecm_stage1::edwards_ntt_terms(p,n);
                if (terms <= covered && !special) continue;
                options.length = n;
                const auto shape = candidate(p,options,ecm_stage1::stage1_ntt_radix5(n),bound);
                if (!shape) continue;
                if (!shortest) shortest = n;
                covered = std::max(covered,terms);
                auto slot = std::find_if(shapes.begin()+Weighted,shapes.end(),[n](const auto& existing) {
                    return existing && existing->shape.length == n;
                });
                if (slot == shapes.end()) {
                    slot = shapes.begin() + next++;
                    *slot = shape;
                }
                (*slot)->tier_candidate = true;
            }
        }
    }
    return shapes;
}

Candidates tune_shapes(unsigned p, const Stage1NttOptions& options, bool native_edwards) {
    try { return production_shapes(p, options, native_edwards); }
    catch (const std::invalid_argument&) { return {}; }
}

std::vector<unsigned> crt_lengths(unsigned type) {
    using namespace ecm_stage1;
    if (type == 13) return {std::begin(crt_edwards_linear_lengths),std::end(crt_edwards_linear_lengths)};
    return {std::begin(crt_edwards_weighted_lengths),std::end(crt_edwards_weighted_lengths)};
}

std::vector<Stage1NttOptions> crt_candidates(unsigned p, const Stage1NttOptions& base,
        unsigned type, ecm_stage1::TuneRange lengths = {}, bool compare_fusion = false) {
    using namespace ecm_stage1;
    using Fusion = Stage1NttOptions::CrtFusion;
    std::vector<Stage1NttOptions> result;
    for (const unsigned length : crt_lengths(type)) {
        if (!lengths.contains(length) || (base.length && base.length != length)) continue;
        if (type == 21 && !edwards_crt21_tune_eligible(p,length,base.bpw)) continue;
        const auto packing = edwards_crt_packing(type,p,length,base.bpw);
        if (!packing) continue;
        auto options = base;
        options.convolution = crt_convolution(type);
        options.length = length;
        if (type == 13) options.bpw = packing->bpw;
        options.uses = {};
        options.crt_fusion = packing->fused ? Fusion::FourWay : Fusion::Separate;
        result.push_back(options);
        if (compare_fusion && packing->fused && type != 21) {
            options.crt_fusion = Fusion::Separate;
            result.push_back(options);
        }
    }
    return result;
}

std::vector<Stage1NttOptions> short_crt_candidates(unsigned p, const Stage1NttOptions& base,
        unsigned type, bool compare_fusion) {
    using Fusion = Stage1NttOptions::CrtFusion;
    auto candidates = crt_candidates(p,base,type,{},compare_fusion);
    if (candidates.empty()) return candidates;
    const auto shortest = candidates.front().length;
    const auto first_fused = std::find_if(candidates.begin(),candidates.end(),[](const auto& plan) {
        return plan.crt_fusion == Fusion::FourWay;
    });
    const auto fused_length = first_fused == candidates.end() ? 0 : first_fused->length;
    candidates.erase(std::remove_if(candidates.begin(),candidates.end(),[&](const auto& plan) {
        return plan.length != shortest && (plan.length != fused_length || plan.crt_fusion != Fusion::FourWay);
    }),candidates.end());
    return candidates;
}

std::optional<Cached> decode_crt(const Fields& row, const Stage1NttOptions& base,
                                unsigned p, unsigned batch, unsigned window, bool observations = false) {
    using ecm_stage2::tune::uint;
    using ecm_stage1::edwards_crt_packing;
    const auto type = pt::edwards_crt_type(row);
    if (!type || (!pt::is_stratified_naf(row) && !(observations && pt::is_runtime_stage1_ntt(row))) ||
        p < (row.count("min_exp") ? uint(row,"min_exp") : pt::crt_min_exp(row)) ||
        p > uint(row,"max_exp") || uint(row,"batch") != batch ||
        uint(row,"naf_window") != window ||
        (base.edwards_crt_type() && base.edwards_crt_type() != type) ||
        (base.length && base.length != uint(row,"length")) ||
        (base.window >= 0 && unsigned(base.window) != uint(row,"graph_bits"))) return {};
    const auto length = unsigned(uint(row,"length"));
    const auto flow = unsigned(uint(row,"dataflow"));
    if (type == 21 && (flow != Edwards2XYFrequency ||
        !ecm_stage1::edwards_crt21_tune_eligible(p,length,base.bpw))) return {};
    const auto packing = edwards_crt_packing(type,p,length,base.bpw);
    if (!packing) return {};
    Plan plan{};
    plan.edwards_crt_type = type;
    plan.length = length;
    plan.bpw = packing->bpw;
    plan.window = unsigned(uint(row,"graph_bits"));
    plan.dataflow = flow;
    if (row.count("uses")) plan.uses = ecm_stage1::parse_ntt_uses(pt::text(row,"uses"));
    // Legacy Type20 rows timed four spectra, including at smaller exponents.
    if (type == 20 && plan.uses[ecm_stage1::NttUse::MixedThree] == ecm_stage1::NttUses::automatic &&
        p <= ecm_stage1::crt20_mixed_max_exp(length,base.bpw))
        plan.uses[ecm_stage1::NttUse::MixedThree] = 0;
    return Cached{fixed_plan(base,plan),ecm_stage2::tune::real(row,"iter_per_s")};
}

bool allows_auto_crt(unsigned p, const Stage1NttOptions& options) {
    return options.automatic() && !options.profile && !options.tile && !options.outer_max && options.warp_tail < 0 &&
        options.uses.empty() &&
        (ecm_stage1::edwards_crt_packing(13,p,options.length,options.bpw) ||
         ecm_stage1::edwards_crt_packing(20,p,options.length,options.bpw));
}

unsigned crt_batch_capacity(const ecm_stage1::Stage1Request& request, unsigned p, unsigned window) {
    const auto& exec = request.options.execution;
    if (exec.ntt.edwards_crt_type())
        return edwards_crt_capacity(exec.device_index,p,window,exec.naf_memory_mb,exec.ntt).max_curves;
    if (!window || !allows_auto_crt(p,exec.ntt)) return 0;
    unsigned maximum = 0;
    for (unsigned type : {13u,20u,21u}) {
        const auto candidates = crt_candidates(p,exec.ntt,type);
        if (!candidates.empty())
            maximum = std::max(maximum,edwards_crt_capacity(exec.device_index,p,window,exec.naf_memory_mb,
                candidates.front()).max_curves);
    }
    return maximum;
}

// One search per table entry. Competing NAF windows and radix-5 layouts
// remain local to this transform, including compaction of the four batch roles.
struct TuneSize {
    unsigned max_exp, reference_bits;
    Candidates shapes;
    std::optional<Stage1NttOptions> crt;
    unsigned prpll_length = 0, prpll_type = 0;
};

std::vector<TuneSize> plan_tune_lengths(const Stage1NttOptions& options,
        const ecm_stage1::NttTuneGrid& grid, bool native_edwards) {
    using namespace ecm_stage1;
    const bool tight = native_edwards && options.tight_weighted_bound;
    std::vector<TuneSize> plan;
    for (const auto& size : ntt_sizes) {
        if (!grid.length.contains(size.length) || (options.length && options.length != size.length)) continue;
        for (const bool weighted : {false,true}) {
            if (!grid.accepts_type(unsigned(weighted))) continue;
            if (!options.automatic() && options.weighted() != weighted) continue;
            const unsigned capacity = grid.pm1 ? ntt_max_exp(size.length,true,tight,true) :
                weighted ? (tight ? size.edwards : size.weighted) : size.linear;
            if (!capacity) continue;
            unsigned limit = capacity;
            if (options.bpw)
                limit = std::min(limit,weighted ? size.length * options.bpw :
                                 linear_exponent_limit(size.length,options.bpw));
            if (limit < stage1_ntt_min_exponent) continue;
            auto fixed = options;
            fixed.length = size.length;
            fixed.convolution = weighted ? NttConvolution::Weighted : NttConvolution::Linear;
            const auto mode = candidate_mode(weighted, size.length);
            const bool tiered = !grid.pm1 && tight && weighted && size.length >= 64;
            const auto add = [&](unsigned reference) {
                auto shape = candidate(reference,fixed,mode==Mixed,grid.pm1 ? WeightedBound::Pm1 :
                    tight ? WeightedBound::UnsignedProducts : WeightedBound::Conservative);
                if (!shape) return;
                // Filter length families by physical capacity before sorting their tiers.
                TuneSize entry{capacity,reference,{}};
                entry.shapes[mode] = std::move(shape);
                plan.push_back(std::move(entry));
            };
            if (tiered) {
                const auto caps = edwards_ntt_limits(size.length);
                // The expanded exp grid also includes shorter neighbours.
                // Measure their highest tier, even below the requested interval.
                const auto lower = std::min(grid.exp.first,limit);
                const auto upper = grid.exp.last ? std::min(grid.exp.last,limit) : limit;
                unsigned first = size.length;
                for (const unsigned cap : {caps.four,caps.two,caps.single}) {
                    const auto last = std::min(upper,cap);
                    if (std::max(lower,first) <= last) {
                        // Short periods can enable a stronger formula exactly
                        // at the endpoint. Prefer a full period within this tier.
                        auto ref = last;
                        const auto floor = grid.exp.first > limit ? first : std::max(lower,first);
                        while (ref > floor && std::gcd(ref,size.length) != 1) --ref;
                        add(ref);
                    }
                    first = cap+1;
                }
            } else add(limit);
            // Preserve the independent pre-segmentation carry sample.
            constexpr auto carry_ref = 32 * (ntt_4096_segmented_min_words - 1);
            if (!grid.pm1 && native_edwards && weighted && size.length == 4096 &&
                limit > carry_ref && grid.exp.contains(carry_ref) &&
                (!tiered || !grid.exp.last || grid.exp.last > carry_ref + 1))
                add(carry_ref);
        }
    }
    std::stable_sort(plan.begin(),plan.end(),[](const TuneSize& a,const TuneSize& b){
        return a.max_exp < b.max_exp;
    });
    if (grid.exp.first && !plan.empty()) {
        if (5 * plan.back().max_exp <= 4 * grid.exp.first) return {};
        const auto first_above = [&](unsigned scaled) {
            const auto it = std::find_if(plan.begin(),plan.end(),[&](const TuneSize& entry){
                return 5 * entry.max_exp > scaled;
            });
            return it == plan.end() ? plan.back().max_exp : it->max_exp;
        };
        const unsigned first = first_above(4 * grid.exp.first), last = first_above(6 * grid.exp.last);
        plan.erase(std::remove_if(plan.begin(),plan.end(),[&](const TuneSize& entry){
            return entry.max_exp < first || entry.max_exp > last;
        }),plan.end());
    }
    if (!grid.pm1 && tight) {
        for (auto& entry : plan)
            for (const auto& shape : entry.shapes)
                if (shape && shape->options.weighted())
                    entry.max_exp = edwards_tune_max_exp(entry.reference_bits,shape->shape.length);
    }
    return plan;
}

Plan describe(const Device&, unsigned p, unsigned batch, const Stage1NttOptions&, unsigned window,
              size_t dictionary_budget = 0);

std::array<BatchMemory, CandidateCount> production_capacity(const ecm_stage1::Stage1Request& request,
        const Device& device, unsigned p, unsigned window, const Candidates& shapes,
        bool reserve_dictionary_workspace = true) {
    if (window && (window < 2 || window > 12))
        throw std::invalid_argument("Edwards NTT NAF requires a window from 2 to 12");
    if (!std::isfinite(request.b1) || request.b1 < 0 || request.b1 > double(ecm_stage1::max_b1))
        throw std::invalid_argument("invalid Stage1 NTT B1");
    const size_t words = (p + 31) / 32, entries = window ? 1u << (window - 2) : 0;
    const auto dictionary_mb = request.options.execution.naf_memory_mb;
    const auto dictionary_budget = size_t(dictionary_mb) * ecm_edwards_memory::mb;
    const unsigned batch_limit = request.options.execution.ntt.max_batch;
    const size_t host_budget = entries ? ecm_edwards_memory::ntt_host_budget() : SIZE_MAX;
    std::array<BatchMemory, CandidateCount> capacities{};
    for (unsigned mode = 0; mode < CandidateCount; ++mode) {
        if (!shapes[mode]) continue;
        const auto length = size_t(shapes[mode]->shape.length);
        // Reuse the real dispatcher's coefficient, tile and uses checks.
        // One lane suffices: the field count does not depend on batch size.
        unsigned fields = 4;
        if (entries && shapes[mode]->options.weighted()) {
            try {
                const auto plan = describe(device,p,1,shapes[mode]->options,window);
                if (plan.uses[ecm_stage1::NttUse::MixedThree] == 1) fields = 3;
            } catch (const BudgetError&) {
                continue;
            }
        }
        const DictionaryLayout layout{entries,words,length,fields};
        const auto spectra = layout.spectra();
        const auto ladder = 88 * length + 128 * words;
        auto per_curve = ladder + spectra;
        const auto fixed = 160 * length + 32 * words + size_t(request.b1 / 4 + 16);
        size_t cap = std::min<size_t>(batch_limit, device.budget > fixed ? (device.budget - fixed) / per_curve : 0);
        if (dictionary_budget && spectra)
            cap = std::min(cap, dictionary_budget / spectra);
        while (entries && cap) {
            const bool gpu = ecm_edwards::ntt::production_device_dictionary(
                p, unsigned(cap), window, request.options.execution.ntt.naf_gpu_min_bits);
            // Only the GPU builder needs device workspace. Direct batches
            // may fall back to the host if the spectra alone fit.
            const auto dictionary = spectra + (gpu && reserve_dictionary_workspace ? layout.extra() : 0);
            per_curve = ladder + dictionary;
            const size_t prep = ecm_edwards::ntt::preparation_bytes(gpu, entries, words, cap);
            if (fixed + per_curve * cap <= device.budget &&
                (!dictionary_budget || dictionary * cap <= dictionary_budget) &&
                prep + size_t(request.b1) * 5 <= host_budget) break;
            --cap;
        }
        capacities[mode] = {per_curve, device.device_budget, request.options.execution.ntt.memory_mib,
                            window ? dictionary_mb : 0u, unsigned(cap)};
    }
    return capacities;
}

struct BatchRate {
    double rate = 0;
    unsigned repeats = 0;
};

NttBatchRates batch_rates(const std::map<unsigned,BatchRate>& rows) {
    NttBatchRates samples;
    for (const auto& [batch,row] : rows)
        if (row.repeats) samples.add(batch,row.rate);
    return samples;
}

unsigned recommended_batch(const std::map<unsigned, BatchRate>& rows, unsigned percent = 95) {
    Stage1NttOptions options;
    options.batch_target_percent = percent;
    return choose_ntt_batch(batch_rates(rows),options).batch;
}

void report_policy(unsigned p, unsigned window, const NttBatchRates& rates, const Stage1NttOptions& options) {
    const auto selected = choose_ntt_batch(rates,options);
    ecm_ts_fprintf(stdout,"stage1_ntt_recommendation: p=%u naf=%u selected_batch=%u%s\n",
        p,window,selected.batch,(selected.details(options)+rates.evidence(selected.batch)).c_str());
}

// Ask the production dispatcher for its exact tile and arithmetic flags before
// reusing timings. This path allocates no device tables and runs no ladder.
Plan describe(const Device& device, unsigned p, unsigned batch, const Stage1NttOptions& options, unsigned window,
              size_t dictionary_budget) {
    Plan plan{};
    Control control;
    control.describe_only = true;
    control.describe = [&](const Plan& actual) { plan = actual; };
    if (window) {
        const std::vector<int16_t> digits;
        const std::vector<uint32_t> table;
        const EdwardsNaf naf{window,digits,table,dictionary_budget};
        if (options.edwards_crt_type()) edwards_crt_naf(device.index,p,batch,{},naf,options,control);
        else edwards_naf(device.index,p,batch,{},naf,options,control);
    } else ladder(device.index, p, batch, {}, {}, 0, options, control);
    return plan;
}

bool compatible_workload(const Fields& row, const ecm_stage1::Stage1Request& request, unsigned window) {
    using ecm_stage2::tune::uint;
    return (row.count("sample_target_ms") || row.count("quality")) && pt::text(row,"curve") == curve_name(request) &&
           uint(row,"naf_window") == window;
}

bool fits_recorded_memory(const Fields& row, const Device& device, const ecm_stage1::Stage1Request& request) {
    const size_t naf_budget = size_t(request.options.execution.naf_memory_mb) * ecm_edwards_memory::mb;
    return ecm_stage2::tune::uint(row,"ntt_memory_bytes") <= device.budget &&
           (!naf_budget || pt::optional_uint(row,"naf_memory_bytes") <= naf_budget);
}

bool same_workload(const Fields& row, const ecm_stage1::Stage1Request& request, unsigned window) {
    return compatible_workload(row,request,window) && row.count("benchmark_kind") &&
           pt::text(row,"benchmark_kind") == (window ? pt::stratified_naf_kind : pt::stage1_graph_ntt_kind);
}

bool same_dispatch(const Fields& row, const Plan& plan, bool pm1 = false) {
    using ecm_stage2::tune::uint;
    auto uses = plan.uses;
    const auto saved = row.count("uses") ? pt::text(row,"uses") : std::string{};
    if (plan.edwards_crt_type == 20 && uses[ecm_stage1::NttUse::MixedThree] == 0 &&
        ecm_stage1::parse_ntt_uses(saved)[ecm_stage1::NttUse::MixedThree] == ecm_stage1::NttUses::automatic)
        uses[ecm_stage1::NttUse::MixedThree] = ecm_stage1::NttUses::automatic;
    return uint(row,"length") == plan.length &&
           (!plan.weighted || plan.edwards_crt_type || !pt::optional_uint(row,"naf_window") ||
            pt::optional_uint(row,"max_exp") == plan.max_exp) && (!pm1 || uint(row,"bpw") == plan.bpw) &&
           pt::text(row,"ntt_type") == tune_ntt_type(plan) &&
           row.count("dataflow") &&
           uint(row,"dataflow") == plan.dataflow &&
           saved == uses.text() &&
           uint(row,"tile") == plan.tile && uint(row,"max_radix_bits") == plan.outer_max &&
           uint(row,"graph_bits") == plan.window && uint(row,"warp_tail") == unsigned(plan.warp_tail) &&
           uint(row,"passes_forward") == plan.passes &&
           pt::text(row,"forward") == plan.forward && pt::text(row,"inverse") == plan.inverse;
}

bool reusable_dispatch(const Fields& row, const Device& device, unsigned p, unsigned batch,
                       const Stage1NttOptions& options, unsigned window) {
    try {
        return same_dispatch(row,describe(device,p,batch,options,window));
    } catch (const BudgetError&) {
        return false;
    }
}

std::optional<BatchMemory> reusable_crt_memory(const Fields& row, const Device& device, unsigned p, unsigned batch,
        unsigned window, unsigned naf_budget_mb, const Stage1NttOptions& options) {
    try {
        const auto memory = edwards_crt_capacity(device.index,p,window,naf_budget_mb,options);
        if (memory.max_curves >= batch && reusable_dispatch(row,device,p,batch,options,window)) return memory;
    } catch (const std::invalid_argument&) {
        // A valid recorded recipe can be inapplicable at a different exponent.
    }
    return {};
}

// Validate the candidate at the current exponent before comparing its saved rate.
unsigned production_quality(const Fields& row, const Device& device, unsigned p, unsigned batch,
                            const Stage1NttOptions& options, unsigned window, TuneMatch match) {
    try {
        const auto plan=describe(device,p,batch,options,window);
        for (const auto& spec : ecm_stage1::ntt_use_specs) {
            const auto requested = options.uses[spec.use];
            if (requested != ecm_stage1::NttUses::automatic && plan.uses[spec.use] != requested) return 0;
        }
        if (p <= pt::optional_uint(row,"max_exp") && (match == TuneMatch::LayoutHint || same_dispatch(row,plan))) return 3;
    } catch (const BudgetError&) {
    } catch (const std::invalid_argument&) {
    }
    return 0;
}

struct Score {
    unsigned batch = 0;
    Plan plan{};
    double rate = 0;
    double relative_sd = 0;
    double group_ms = 0;
    unsigned groups = 0;
    double run_spread = -1;
};

double stored_group_ms(const Fields& row) {
    using ecm_stage2::tune::real;
    return pt::is_stratified_naf(row) ? real(row,"total_device_ms") / ecm_stage2::tune::uint(row,"repeats")
                                      : real(row,"median_ms");
}

std::string throughput_change(double current, double previous) {
    if (current <= 0 || previous <= 0) return "n/a";
    const double percent = 100 * ((current - previous) / previous);
    char change[64];
    std::snprintf(change,sizeof(change),percent == 0 ? "%.2f%%" : "%+.2f%%",percent);
    return change;
}

void use_table_header(const char* values, int option_width = 22, bool compare_baseline = false) {
    ecm_ts_fprintf(stdout,"  %-*s %12s%s %11s  %-8s %s\n",option_width,"Option","iter/s",
                   compare_baseline ? "  vs Base" : "","GPU ms","Status",values);
}

void use_table_row(const char* option, double rate, double ms, const char* status, const std::string& values,
                   int option_width = 22, double baseline_rate = 0) {
    char comparison[72]{};
    if (baseline_rate > 0) {
        const auto change = rate > 0 ? throughput_change(rate,baseline_rate) : "-";
        std::snprintf(comparison,sizeof(comparison)," %8s",change.c_str());
    }
    if (rate > 0)
        ecm_ts_fprintf(stdout,"  %-*s %12.3f%s %11.3f  %-8s %s\n",option_width,option,rate,comparison,ms,status,values.c_str());
    else
        ecm_ts_fprintf(stdout,"  %-*s %12s%s %11s  %-8s %s\n",option_width,option,"-",comparison,"-",status,values.c_str());
}

enum BatchRole : unsigned { Single = 1, Capacity = 2, Fastest = 4, Economical = 8 };

void round_header(unsigned p, unsigned window, const char* phase) {
    ecm_log_accent(EcmLogAccent::Subtitle,"stage1_ntt_round: p=%u naf=%u phase=%s\n",p,window,phase);
}

void report_batch_rows(const std::map<BatchRole,Score>& scores, unsigned percent, const char* batch_unit,
                       bool diagnostics) {
    std::vector<std::array<std::string,9>> rows;
    std::array<int,6> widths{};
    const auto target_label = std::to_string(percent) + "%";
    for (const auto& [role,label] : {std::pair{Single,"Single"}, {Capacity,"Max"},
                                    {Fastest,"Best"}, {Economical,target_label.c_str()}}) {
        const auto found = scores.find(role);
        if (found == scores.end()) continue;
        const auto& s = found->second;
        std::ostringstream rate;
        rate << std::fixed << std::setprecision(0) << s.rate;
        rows.push_back({role==Single && s.batch!=1 ? "Min" : label,std::to_string(s.plan.length),std::to_string(s.plan.max_exp),
                        tune_shape_descriptor(s.plan),std::to_string(s.batch)+batch_unit,rate.str(),
                        std::to_string(s.plan.window),ntt_pipeline(s.plan),ntt_dataflow_suffix(s.plan,diagnostics)});
        for (size_t i=0; i<widths.size(); ++i)
            widths[i] = std::max(widths[i],int(rows.back()[i].size()));
    }
    for (const auto& row : rows)
        ecm_log_accent(EcmLogAccent::BatchResult,"%-*s %*s %*s %-*s %*s %*s iter/s graph_steps=%s pipeline=%s%s\n",
            widths[0],row[0].c_str(),widths[1],row[1].c_str(),widths[2],row[2].c_str(),
            widths[3],row[3].c_str(),widths[4],row[4].c_str(),widths[5],row[5].c_str(),
            row[6].c_str(),row[7].c_str(),row[8].c_str());
}

void report_batches(const std::map<BatchRole,Score>& scores, const Score& old95, const Score& measured95,
                    unsigned p, unsigned w, bool diagnostics, unsigned percent = 95) {
    if (old95.rate > 0 && measured95.rate > 0) {
        const auto& published = scores.at(Economical);
        const bool changed = published.batch != old95.batch || published.rate != old95.rate;
        const auto accent = changed ? EcmLogAccent::Improved : EcmLogAccent::Retained;
        ecm_log_accent(accent,"stage1_ntt_95_compare: p=%u naf=%u length=%u batch=%u graph=%u\n",
                       p,w,measured95.plan.length,measured95.batch,measured95.plan.window);
        ecm_log_accent(accent,"%uc, %.9g vs %uc, %.9g (old)  %s, status=%s\n",
                       measured95.batch,measured95.rate,old95.batch,old95.rate,
                       throughput_change(measured95.rate,old95.rate).c_str(),changed ? "updated" : "kept");
    }
    report_batch_rows(scores,percent,"c",diagnostics);
}

enum class SamplePhase : unsigned { Coarse = 1, Fine = 2 };
SamplePhase sample_phase(const Fields& row) {
    const unsigned legacy = ecm_stage2::tune::uint(row,"repeats") == 5 ? 2 : 1;
    return static_cast<SamplePhase>(pt::optional_uint(row,"sample_phase",legacy));
}

// Extra graph instantiation is outside the timed loop. Prefer direct
// launches for close rates, both in live reporting and in the saved recipe.
constexpr double signed_graph_min_gain = 1.02;

std::vector<Fields> compact_batch_rows(std::vector<Fields> rows, const std::string& search, BatchSelection selection) {
    using ecm_stage2::tune::uint;
    // Compare fine measurements when available. Coarse-only families still
    // establish a genuine upper admission endpoint even if pruned in refinement.
    const auto quality = [&](size_t j) {
        return std::make_pair(pt::tested_fine(rows[j]),ecm_stage2::tune::real(rows[j],"iter_per_s"));
    };
    // Apply the margin only between recipes of the same batch. Keep the
    // measured rate for comparisons across batches and for publication.
    const auto recipe_rank = [&](size_t j) {
        using ecm_stage1::NttUse;
        const auto q = quality(j);
        bool replay = false, shared = false;
        if (pt::edwards_crt_type(rows[j]) == 20 && rows[j].count("uses")) {
            const auto uses = ecm_stage1::parse_ntt_uses(pt::text(rows[j],"uses"));
            replay = uses[NttUse::CrtSignedGraph] > 0;
            shared = uses[NttUse::CrtDoubleShared] == 1;
        }
        return std::make_tuple(q.first,replay ? q.second : q.second*signed_graph_min_gain,!replay,!shared);
    };
    std::map<unsigned,size_t> winners;
    for (size_t i=0; i<rows.size(); ++i) {
        const auto b = unsigned(uint(rows[i],"batch"));
        auto [at,inserted] = winners.try_emplace(b,i);
        if (!inserted && recipe_rank(i) > recipe_rank(at->second)) at->second=i;
    }
    const auto best = std::max_element(winners.begin(),winners.end(),[&](const auto& a,const auto& b){
        return quality(a.second)<quality(b.second);
    });
    const auto peak = quality(best->second);
    const auto economic = std::find_if(winners.begin(),winners.end(),[&](const auto& a){
        const auto q=quality(a.second);
        return q.first==peak.first && q.second>=near_peak*peak.second;
    });
    std::map<unsigned,unsigned> roles;
    if (winners.count(1)) roles[1] = Single;
    else if (selection.crt_batch_first) roles.try_emplace(winners.begin()->first,0);
    roles[winners.rbegin()->first] |= Capacity;
    roles[winners.count(selection.best) ? selection.best : best->first] |= Fastest;
    roles[winners.count(selection.economical) ? selection.economical : economic->first] |= Economical;
    // Keep the requested target available to production alongside the
    // standard cached roles, even when fresh anchor rates differ from history.
    if (selection.find_target) roles.try_emplace(selection.find_target,0);
    // A dominated point can still bracket a crossing. Remember its search
    // membership so a warm run does not have to rediscover a rejected width.
    if (selection.keep_frontier)
        for (const auto& [batch,index] : winners)
            if (quality(index).first) roles.try_emplace(batch,0);
    for (const auto& row : rows)
        if (pt::optional_uint(row,"explicit_batch")) roles.try_emplace(unsigned(uint(row,"batch")),0);
    const auto capacity=winners.rbegin()->first;
    double capacity_rate=0;
    for (const auto& row:rows) {
        if (uint(row,"batch")!=capacity) continue;
        if (row.count("capacity_iter_per_s"))
            capacity_rate=std::max(capacity_rate,ecm_stage2::tune::real(row,"capacity_iter_per_s"));
        else if (sample_phase(row)==SamplePhase::Coarse)
            capacity_rate=std::max(capacity_rate,ecm_stage2::tune::real(row,"iter_per_s"));
    }
    std::vector<Fields> retained;
    for (size_t i=0; i<rows.size(); ++i) {
        auto& row=rows[i];
        const auto b=unsigned(uint(row,"batch"));
        if (selection.crt_batch_first && (!roles.count(b) || winners.at(b)!=i)) {
            edwards_store::retire(row);
            retained.push_back(std::move(row));
            continue;
        }
        if (!roles.count(b)) {
            for (const char* key : {"batch_scope","batch_search","batch_roles","capacity_iter_per_s"}) row.erase(key);
            retained.push_back(std::move(row));
            continue;
        }
        if (!search.empty()) row["batch_search"]=pt::quoted(search);
        row["batch_roles"]=std::to_string(winners.at(b)==i ? roles.at(b) : 0);
        if (capacity_rate && b==capacity && winners.at(b)==i)
            row["capacity_iter_per_s"]=pt::numeric(capacity_rate);
        retained.push_back(std::move(row));
    }
    return retained;
}

enum class FineHistory { All, Hits, Snapshot };

struct SampleReport {
    bool reused = false;
    std::string skip_reason;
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
    std::map<unsigned,Score> measured_fine_;
    std::string checkpoint_;
    std::map<unsigned,std::pair<SamplePhase,Score>> length_bests_;

    NttBatchRates policy_rates_;
    std::map<unsigned,Score> policy_scores_;
    Score observe(SamplePhase phase, const Score& score) {
        if (phase == SamplePhase::Fine && score.rate > 0) {
            policy_rates_.add(score.batch,score.rate,{score.groups,score.relative_sd,score.run_spread});
            if (score.rate > policy_scores_[score.batch].rate) policy_scores_[score.batch] = score;
        }
        auto& best = length_bests_[score.plan.length];
        if (phase > best.first || (phase == best.first && score.rate > best.second.rate))
            best = {phase,score};
        return score;
    }
public:
    const auto& fine_scores() const { return policy_scores_; }
    void report_selection() const {
        if (policy_rates_.rows.empty()) return;
        auto options=request_.options.execution.ntt;
        if (grid_.find_percent) options.batch_target_percent=grid_.find_percent;
        report_policy(p_,window_,policy_rates_,options);
    }
    bool header_pending = true;
    unsigned measured = 0;
    Score measured95() const {
        const auto peak = std::max_element(measured_fine_.begin(),measured_fine_.end(),[](const auto& a,const auto& b){
            return a.second.rate < b.second.rate;
        });
        if (peak == measured_fine_.end()) return {};
        return std::find_if(measured_fine_.begin(),measured_fine_.end(),[&](const auto& item){
            return item.second.rate >= near_peak*peak->second.rate;
        })->second;
    }
    TuneMatrix(const Device& device, const ecm_stage1::Stage1Request& request, unsigned p,
               unsigned window, const pt::Profile& db, TuneNafSamples& naf_samples, const ecm_stage1::NttTuneGrid& grid = {},
               double deadline = 0, bool include_crt = false)
        : device_(device), request_(request), p_(p), window_(window), grid_(grid), deadline_(deadline),
          naf_samples_(naf_samples) {
        for (const auto& row : db.stage1_ntt) {
            if (pt::stage1_paired(row) || row.count("quality")) continue;
            const auto crt = pt::edwards_crt_type(row);
            if (crt && (ecm_stage2::tune::uint(row,"reference_bits")!=p ||
                ecm_stage2::tune::uint(row,"b1")!=uint64_t(request.b1))) continue;
            if (crt && !include_crt && !request.options.execution.ntt.edwards_crt_type()) continue;
            const auto& condition = db.conditions.at(ecm_stage2::tune::uint(row,"condition"));
            if ((!crt && !fits_recorded_memory(row,device,request)) || !pt::device_matches(condition,device.uuid) ||
                pt::is_runtime_stage1_ntt(row)) continue;
            if (!crt && window && request.options.execution.ntt.tight_weighted_bound && !same_edwards_tier(row,p))
                continue;
            if (same_workload(row, request, window)) history_.push_back(row);
            else if (!row.count("sample_target_ms")) legacy_.push_back(row);
        }
        std::stable_partition(history_.begin(),history_.end(),[](const Fields& r){ return !r.count("batch_scope"); });
    }
    void release_calibration() { calibration_.reset(); }
    size_t reused() const { return hits_.size(); }
    void report_lengths() const {
        for (const auto& [length,best] : length_bests_) {
            const auto& [phase,score] = best;
            ecm_log_accent(EcmLogAccent::Report,
                "stage1_ntt_length_done: p=%u naf=%u length=%u phase=%s batch=%u graph=%u iter_per_s=%.9g\n",
                p_,window_,length,phase==SamplePhase::Fine ? "fine" : "coarse",
                score.batch,score.plan.window,score.rate);
        }
    }
    void open_checkpoint(const std::string& scope, const std::string& search) {
        const auto& path = request_.options.execution.ntt.tune_file;
        if (path.empty()) return;
        const auto key = device_.uuid + "/" + scope + "/" + search + "/" + std::to_string(grid_.group_ms);
        const auto suffix = "." + std::to_string(ecm_io::fingerprint(key)) + ".partial";
        checkpoint_ = edwards_store::cache(path).string() + suffix;
        if (!std::filesystem::exists(checkpoint_) && std::filesystem::exists(path+suffix))
            checkpoint_ = path+suffix;
        if (grid_.force) return;
        for (const auto& row : load(checkpoint_).stage1_ntt)
            if (fits_recorded_memory(row,device_,request_) && row.count("batch_scope") && pt::text(row,"batch_scope")==scope && same_workload(row,request_,window_))
                history_.push_back(row);
    }
    void finish_checkpoint() {
        if (checkpoint_.empty() || !std::filesystem::exists(checkpoint_)) return;
        ecm_io::FileLock lock(checkpoint_);
        std::filesystem::remove(checkpoint_);
    }
    void recheck(Score& best, const std::string& scope, const std::string& search, bool preserve_batches = false) {
        using ecm_stage2::tune::uint;
        using ecm_stage2::tune::real;
        const auto& path = request_.options.execution.ntt.tune_file;
        const auto matches = [&](const Fields& row) {
            return fits_recorded_memory(row,device_,request_) && same_workload(row,request_,window_) &&
                   uint(row,"batch")==best.batch && uint(row,"length")==best.plan.length &&
                   (pt::text(row,"ntt_type")==pt::weighted_ntt_type)==best.plan.weighted &&
                   pt::tested_ms(row,2,grid_.fine_repeats) && same_dispatch(row,best.plan);
        };
        unsigned target = 0;
        for (auto i : hits_) {
            const auto& row = history_[i];
            if (matches(row) && real(row,"iter_per_s")==best.rate) {
                target = pt::tested_ms(row,2,grid_.fine_repeats);
                break;
            }
        }
        if (!target || path.empty()) return;
        round_header(p_,window_,"recheck");
        header_pending = true;
        Fields fresh;
        auto options = fixed_plan(request_.options.execution.ntt,best.plan);
        const auto test = sample(options,best.batch,SamplePhase::Fine,&fresh,target);
        double previous = best.rate;
        auto accent = EcmLogAccent::Retained;
        const char* status = test.rate ? "kept" : "unavailable";
        if (test.rate > 0) {
            // Another process may have raised the record or changed this search while the GPU ran.
            ecm_io::TuneFileWriter writer{std::filesystem::path(path)};
            auto production=load(std::filesystem::path(path),&writer);
            pt::Profile history;
            if (window_) history=edwards_store::history(path);
            auto& db=window_ ? history : production;
            const auto belongs = [&](const Fields& row) {
                const auto& condition = db.conditions.at(uint(row,"condition"));
                if (!pt::device_matches(condition,device_.uuid)) return false;
                if (!fits_recorded_memory(row,device_,request_)) return false;
                if (scope.empty()) return true;
                return row.count("batch_scope") && pt::text(row,"batch_scope")==scope &&
                       row.count("batch_search") && pt::text(row,"batch_search")==search;
            };
            auto at = db.stage1_ntt.end();
            for (auto it = db.stage1_ntt.begin(); it != db.stage1_ntt.end(); ++it) {
                if (belongs(*it) && matches(*it) && pt::tested_ms(*it,2,grid_.fine_repeats)==target &&
                    (scope.empty() || (uint(*it,"batch_roles") & Fastest)) &&
                    (at == db.stage1_ntt.end() || real(*it,"iter_per_s") > real(*at,"iter_per_s"))) at = it;
            }
            if (at == db.stage1_ntt.end()) status = "superseded";
            else previous = real(*at,"iter_per_s");
            if (at != db.stage1_ntt.end() && !pt::stage1_supersedes(*at,fresh)) {
                const bool newer = pt::stage1_release_order(fresh,*at)>0;
                fresh["condition"] = at->at("condition");
                if (!scope.empty()) {
                    fresh["batch_scope"] = at->at("batch_scope");
                    fresh["batch_search"] = at->at("batch_search");
                    if (at->count("capacity_iter_per_s")) fresh["capacity_iter_per_s"]=at->at("capacity_iter_per_s");
                }
                pt::validate_stage1_ntt(fresh);
                db.update_stage1_ntt(std::move(fresh));
                if (!scope.empty()) {
                    std::vector<Fields> group;
                    BatchSelection selection;
                    selection.keep_frontier = !request_.options.execution.ntt.batch_policy.legacy();
                    for (const auto& row : db.stage1_ntt) {
                        if (pt::stage1_paired(row)) continue;
                        if (!belongs(row)) continue;
                        group.push_back(row);
                        if (preserve_batches) {
                            const auto roles = pt::optional_uint(row,"batch_roles");
                            if (roles & Fastest) selection.best = unsigned(uint(row,"batch"));
                            if (roles & Economical) selection.economical = unsigned(uint(row,"batch"));
                        }
                    }
                    auto retained = compact_batch_rows(std::move(group),search,selection);
                    db.stage1_ntt.erase(std::remove_if(db.stage1_ntt.begin(),db.stage1_ntt.end(),belongs),db.stage1_ntt.end());
                    db.stage1_ntt.insert(db.stage1_ntt.end(),retained.begin(),retained.end());
                    history_ = std::move(retained);
                }
                if (window_) edwards_store::publish(path,writer,production,db,false);
                else writer.write(db.production_bytes(true));
                if (newer || test.rate > previous) {
                    best = test;
                    policy_rates_.add(test.batch,test.rate,{test.groups,test.relative_sd,test.run_spread});
                }
                status = newer || test.rate > previous ? "updated" : "retained";
                accent = EcmLogAccent::Improved;
            }
        }
        ecm_log_accent(accent,"stage1_ntt_recheck: p=%u naf=%u length=%u batch=%u graph=%u\n",
            p_,window_,best.plan.length,best.batch,best.plan.window);
        ecm_log_accent(accent,"%.9g vs %.9g (old)  %s, status=%s\n",test.rate,previous,throughput_change(test.rate,previous).c_str(),status);
    }
    std::optional<Stage1NttOptions> previous_plan(const Stage1NttOptions& options, unsigned batch,
                                                  const Plan& plan) const {
        std::optional<Cached> best;
        for (const auto& row : legacy_) {
            if ((pt::text(row,"ntt_type")==pt::weighted_ntt_type) != plan.weighted) continue;
            auto hint = decode(row,{plan.length,plan.bpw,plan.digits},p_,batch,options);
            if (hint && (!best || hint->rate>best->rate)) best=std::move(hint);
        }
        return best ? std::optional<Stage1NttOptions>(best->options) : std::nullopt;
    }
    unsigned interior(const Stage1NttOptions& options, unsigned cap) const {
        if (cap <= 2) return 1;
        const unsigned fallback = std::min(cap - 1, p_ >= 262144 ? 4u : 8u);
        std::map<unsigned, BatchRate> prior;
        using ecm_stage2::tune::uint;
        for (const auto& row : history_) {
            const auto b = unsigned(uint(row,"batch"));
            if (b <= 1 || b >= cap || sample_phase(row) != SamplePhase::Coarse || uint(row,"repeats") != grid_.coarse_repeats ||
                uint(row,"length") != options.length ||
                (pt::text(row,"ntt_type") == pt::weighted_ntt_type) != options.weighted()) continue;
            if (!reusable_dispatch(row,device_,p_,b,options,window_)) continue;
            if (b == fallback) return b;
            const auto rate = ecm_stage2::tune::real(row,"iter_per_s");
            if (rate > prior[b].rate) prior[b] = {rate,1};
        }
        const unsigned previous = recommended_batch(prior);
        return previous ? previous : fallback;
    }
    // Explicit batch ranges have no compact role rows. Recover their finer
    // measurements, including midpoints absent from the initial shortlist.
    void restore_finals(const Stage1NttOptions& base, unsigned cap, std::map<unsigned,Score>& finals, FineHistory mode) {
        using ecm_stage2::tune::uint;
        const auto shape = candidate(p_,base,ecm_stage1::stage1_ntt_radix5(base.length),
            window_ ? WeightedBound::UnsignedProducts : WeightedBound::Conservative);
        if (!shape) return;
        for (size_t i=0; i<history_.size(); ++i) {
            if (mode == FineHistory::Hits && !hits_.count(i)) continue;
            const auto& row = history_[i];
            const unsigned batch = unsigned(uint(row,"batch"));
            if (batch < grid_.batch.first || batch > cap || p_ > uint(row,"max_exp") || uint(row,"length") != base.length ||
                (pt::text(row,"ntt_type")==pt::weighted_ntt_type) != base.weighted() ||
                sample_phase(row)!=SamplePhase::Fine ||
                pt::tested_ms(row,2,grid_.fine_repeats) < grid_.group_ms) continue;
            auto hit = decode(row,shape->shape,p_,batch,base);
            if (!hit || (base.mixed_layout != Stage1NttOptions::MixedLayout::Automatic &&
                         hit->options.mixed_layout != base.mixed_layout)) continue;
            try {
                auto plan = describe(device_,p_,batch,hit->options,window_);
                if (!same_dispatch(row,plan)) continue;
                const auto ms = stored_group_ms(row);
                const Score score{batch,plan,hit->rate,1000*ecm_stage2::tune::real(row,"stddev_seconds")/ms,
                                  ms,unsigned(uint(row,"repeats"))};
                if (mode != FineHistory::Snapshot) hits_.insert(i);
                if (score.rate > finals[batch].rate)
                    finals[batch] = mode == FineHistory::Snapshot ? score : observe(SamplePhase::Fine,score);
            } catch (const BudgetError&) {}
        }
    }
    void flush() {
        persist(request_.options.execution.ntt.tune_file, device_, pending_);
        pending_.clear();
    }
    bool restore_batches(const std::string& scope, const std::string& search,
                         std::map<BatchRole,Score>& result, Score& endpoint,
                         const Stage1NttOptions* crt = nullptr, bool coarse_only = false, unsigned expected_cap = 0) {
        Score coarse, minimum;
        using ecm_stage2::tune::uint;
        std::map<BatchRole,Score> selected;
        double capacity_rate=0;
        std::set<size_t> matches;
        std::vector<std::pair<SamplePhase,Score>> restored;
        for (size_t i=0; i<history_.size(); ++i) {
            const auto& row = history_[i];
            if (!row.count("batch_scope") || pt::text(row,"batch_scope") != scope ||
                !row.count("batch_search") || pt::text(row,"batch_search") != search) continue;
            if (p_ > uint(row,"max_exp")) return false;
            const auto fine_ms = pt::tested_ms(row,2,grid_.fine_repeats);
            // Recover the actual fine timing before publishing the restored scope.
            // Coverage alone does not prove which observation supplied the rate.
            if (!coarse_only && fine_ms && sample_phase(row)==SamplePhase::Coarse) return false;
            const auto coarse_ms = pt::tested_ms(row,1,grid_.coarse_repeats);
            if ((coarse_only ? coarse_ms : crt ? fine_ms : std::max(coarse_ms,fine_ms)) < grid_.group_ms) return false;
            const unsigned batch = unsigned(uint(row,"batch"));
            auto options = request_.options.execution.ntt;
            options.convolution = pt::text(row,"ntt_type") == pt::weighted_ntt_type ? NttConvolution::Weighted : NttConvolution::Linear;
            std::optional<Cached> decoded;
            if (crt) decoded = decode_crt(row,*crt,p_,batch,window_);
            else {
                options.length = unsigned(uint(row,"length"));
                const auto shape = candidate(p_,options,ecm_stage1::stage1_ntt_radix5(options.length),
                    window_ ? WeightedBound::UnsignedProducts : WeightedBound::Conservative);
                if (shape) decoded = decode(row,shape->shape,p_,batch,shape->options);
            }
            if (!decoded) return false;
            try {
                const size_t dictionary_budget = crt ? size_t(request_.options.execution.naf_memory_mb) * ecm_edwards_memory::mb : 0;
                const auto plan = describe(device_,p_,batch,decoded->options,window_,dictionary_budget);
                if (!same_dispatch(row,plan)) return false;
                const auto ms = stored_group_ms(row);
                restored.emplace_back(sample_phase(row),
                    Score{batch,plan,decoded->rate,1000*ecm_stage2::tune::real(row,"stddev_seconds")/ms,
                          ms,unsigned(uint(row,"repeats"))});
                if (crt && (!minimum.rate || batch < minimum.batch)) minimum = {batch,plan,decoded->rate};
                if (coarse_ms >= grid_.group_ms &&
                    (batch > coarse.batch || (batch == coarse.batch && decoded->rate > coarse.rate)))
                    coarse = {batch,plan,decoded->rate};
                for (auto role : {Single, Capacity, Fastest, Economical})
                    if ((pt::optional_uint(row,"batch_roles",0) & role) && decoded->rate > selected[role].rate) {
                        selected[role] = {batch,plan,decoded->rate};
                        if (role==Capacity && row.count("capacity_iter_per_s"))
                            capacity_rate=ecm_stage2::tune::real(row,"capacity_iter_per_s");
                    }
            } catch (const BudgetError&) { return false; }
              catch (const std::invalid_argument&) { return false; }
            matches.insert(i);
        }
        if (!selected.count(Capacity) || !selected.count(Fastest) || !selected.count(Economical)) return false;
        if (expected_cap && selected.at(Capacity).batch != expected_cap) return false;
        // Failed or incomplete cache matches must not contribute to the next search.
        for (const auto& [phase,score] : restored) observe(phase,score);
        endpoint=selected.at(Capacity);
        if (capacity_rate>0) endpoint.rate=capacity_rate;
        else if (coarse.batch==endpoint.batch) endpoint=coarse;
        if (crt && minimum.rate) selected[Single] = minimum;
        result = std::move(selected);
        hits_ = std::move(matches);
        return true;
    }

    void save_batches(const std::string& scope, const std::string& search, bool complete, BatchSelection selection) {
        using ecm_stage2::tune::uint;
        std::vector<Fields> rows = std::move(pending_);
        for (auto i : hits_) rows.push_back(history_[i]);
        if (rows.empty()) return;
        for (auto& row : rows) {
            row["batch_scope"]=pt::quoted(scope);
            row.erase("history_candidate");
            if (selection.crt_batch_first) row.erase("explicit_batch");
            else if (grid_.batch_explicit) row["explicit_batch"]="1";
            row.erase("batch_search");
            row.erase("batch_roles");
        }
        if (!complete) {
            if (!checkpoint_.empty()) persist(checkpoint_,device_,std::move(rows),{},true);
            return;
        }
        selection.keep_frontier = !request_.options.execution.ntt.batch_policy.legacy();
        if (grid_.force || selection.crt_batch_first)
            persist(request_.options.execution.ntt.tune_file,device_,std::move(rows),scope,false,false,search,
                    grid_.force ? &request_ : nullptr,selection);
        else {
            auto retained = compact_batch_rows(std::move(rows),search,selection);
            persist(request_.options.execution.ntt.tune_file,device_,std::move(retained),scope,false,false,{},nullptr,selection);
        }
        finish_checkpoint();
    }
    Score sample(const Stage1NttOptions& options, unsigned batch, SamplePhase phase,
                 Fields* remeasurement = nullptr, unsigned saved_target = 0, bool fresh = false,
                 SampleReport* report = nullptr, unsigned paired_steps = 0) {
        const unsigned groups = paired_steps ? 1 : phase == SamplePhase::Fine ? grid_.fine_repeats : grid_.coarse_repeats;
        const unsigned target = remeasurement ? saved_target : grid_.group_ms;
        if (ecm_stage1_stop_requested()) throw Cancelled();
        const auto skip = [&](const char* reason) -> Score {
            if (report) report->skip_reason = reason;
            else ecm_ts_fprintf(stdout,"stage1_ntt_skip: length=%u batch=%u reason=%s\n",options.length,batch,reason);
            return {};
        };
        try {
            const size_t dictionary_budget = size_t(request_.options.execution.naf_memory_mb) * ecm_edwards_memory::mb;
            auto plan = describe(device_, p_, batch, options, window_, dictionary_budget);
            if (options.fused_radix5_forward && !(plan.dataflow & Radix5ForwardOuter)) return {};
            const auto carry = ecm_stage1::NttUse::BlockCarry;
            if (options.uses[carry] == 2 && plan.uses[carry] != 2) return skip("inverse_carry_unavailable");
            const auto mixed = ecm_stage1::NttUse::MixedThree;
            if (options.uses[mixed] != ecm_stage1::NttUses::automatic &&
                options.uses[mixed] != plan.uses[mixed]) return skip("mixed_add_unavailable");
            using ecm_stage2::tune::uint;
            const auto lookup = [&](const std::vector<Fields>& rows, bool previous) -> Score {
                Score best;
                size_t selected = 0;
                for (size_t i=0; i<rows.size(); ++i) {
                    const auto& row = rows[i];
                    if (uint(row,"length") != plan.length ||
                        pt::text(row,"ntt_type") != tune_ntt_type(plan) ||
                        p_ > uint(row,"max_exp") ||
                        (phase==SamplePhase::Fine && sample_phase(row)!=SamplePhase::Fine) ||
                        pt::tested_ms(row,unsigned(phase),groups) < target || uint(row,"batch") != batch ||
                        !same_dispatch(row,plan)) continue;
                    // An explicit search owns its existing unscoped rows. Scoped
                    // samples can seed it when that configuration is missing.
                    if (best.rate && grid_.batch_explicit && !rows[selected].count("batch_scope") &&
                        row.count("batch_scope")) continue;
                    const auto rate = ecm_stage2::tune::real(row,"iter_per_s");
                    if (rate <= best.rate) continue;
                    selected = i;
                    const auto ms = stored_group_ms(row);
                    best = {batch,plan,rate,1000 * ecm_stage2::tune::real(row,"stddev_seconds") / ms,ms,unsigned(uint(row,"repeats"))};
                }
                if (previous && best.rate && hits_.insert(selected).second && !report)
                    ecm_ts_fprintf(stdout,"stage1_ntt_reuse: length=%u batch=%u ntt_shape=%s "
                        "graph_steps=%u pipeline=%s target_ms=%u iter_per_s=%.0f%s\n",plan.length,batch,
                        tune_shape_descriptor(plan).c_str(),plan.window,ntt_pipeline(plan).c_str(),target,best.rate,
                        ntt_dataflow_suffix(plan,request_.options.execution.ntt_diagnostics).c_str());
                if (report && best.rate) report->reused = true;
                return best;
            };
            if (!remeasurement && !fresh) {
                if (auto hit = lookup(pending_, false); hit.rate) return observe(phase,hit);
                if (auto hit = lookup(history_, true); hit.rate) return observe(phase,hit);
            }
            if (deadline_ && now_s() >= deadline_) throw TimeLimit{};
            if (!calibration_) {
                Calibration prepared(device_, p_, 64);
                if (window_) prepared.native(window_, naf_samples_.get(window_),
                    size_t(request_.options.execution.naf_memory_mb) * ecm_edwards_memory::mb,options);
                calibration_.emplace(std::move(prepared));
            }
            const auto measure = [&] {
                return calibration_->measure(batch, options, groups, target,
                    paired_steps ? paired_steps : naf_samples_.fixed_block() ? 64u : 0u);
            };
            auto m = measure();
            double spread = -1;
            if (phase == SamplePhase::Fine && !paired_steps) {
                const auto extra = ecm_stage1::stabilize_ntt_sample(m,batch,options.batch_policy,
                    {groups,pt::deviation(m.ms)/m.group_ms()},measure,
                    [](const Measurement& run) { return run.throughput()*run.steps; },
                    [&] { return ecm_stage1_stop_requested() || (deadline_ && now_s() >= deadline_); },&spread);
                measured += extra;
                if (extra == 2) ecm_ts_fprintf(stdout,"stage1_ntt_stability: batch=%u groups=%u extra_runs=2 "
                    "run_spread_pct=%.4g rel_sd_pct=%.4g\n",batch,groups,100*spread,100*pt::deviation(m.ms)/m.group_ms());
            }
            auto row = encode(m, m.steps);
            row["benchmark_kind"] = pt::quoted(window_ ? pt::stratified_naf_kind : pt::stage1_graph_ntt_kind);
            if (window_) {
                row["total_device_ms"] = pt::numeric(m.total_ms());
                row["naf_columns"] = std::to_string(m.naf_columns);
                row["sample_nonzero"] = std::to_string(m.sample_nonzero);
            }
            row["sample_phase"] = std::to_string(unsigned(phase));
            row["sample_target_ms"] = std::to_string(target);
            row["reference_bits"] = std::to_string(p_);
            row["timed_steps"] = std::to_string(m.steps);
            row["block_steps"] = std::to_string(m.steps / m.blocks);
            row["sample_pool_steps"] = std::to_string(m.pool_steps);
            row["curve"] = pt::quoted(curve_name(request_));
            row["b1"] = std::to_string(uint64_t(request_.b1));
            row["naf_window"] = std::to_string(window_);
            row["segments"] = std::to_string((p_ + 8191) / 8192);
            row["uniform_digits"] = std::to_string(unsigned(m.plan.weighted && p_ % m.plan.length == 0));
            row["carry_bits"] = std::to_string(m.plan.carry_bits);
            row["median_ms"] = pt::numeric(m.time());
            row["stddev_seconds"] = pt::numeric(pt::deviation(m.ms) / 1000);
            if (remeasurement) *remeasurement = std::move(row);
            else pending_.push_back(std::move(row));
            ++measured;
            if (!report) {
                const bool diagnostics = request_.options.execution.ntt_diagnostics;
                if (header_pending) {
                    table_header(diagnostics);
                    header_pending = false;
                }
                print_measurement(m, diagnostics);
            }
            const auto ms = m.group_ms();
            Score score{batch,m.plan,m.throughput()*m.steps,pt::deviation(m.ms)/ms,ms,groups,spread};
            if (phase == SamplePhase::Fine && score.rate > measured_fine_[batch].rate)
                measured_fine_[batch] = score;
            return observe(phase,score);
        } catch (const BudgetError& e) {
            return skip(e.what());
        } catch (const std::invalid_argument& e) {
            return skip(e.what());
        } catch (const std::runtime_error& e) {
            if (std::string_view(e.what()) != cudaGetErrorString(cudaErrorMemoryAllocation)) throw;
            cudaGetLastError();
            return skip("cuda_allocation");
        }
    }
};

void scan_ntt_graph(TuneMatrix& matrix, const Stage1NttOptions& base, unsigned p, unsigned window, Score& winner) {
    auto options = fixed_plan(base,winner.plan);
    ecm_log_accent(EcmLogAccent::Subtitle,"stage1_ntt_graph_scan: p=%u naf=%u batch=%u length=%u\n",
                   p,window,winner.batch,winner.plan.length);
    matrix.header_pending = true;
    const int measured_window = int(winner.plan.window);
    const auto compare_graph = [&](int steps) {
        if (steps == measured_window) return;
        options.window = steps;
        const auto score = matrix.sample(options,winner.batch,SamplePhase::Fine);
        if (score.rate > winner.rate) winner = score;
    };
    for (const int steps : {0,8,32}) compare_graph(steps);
    if (winner.plan.window == 8) compare_graph(4);
    if (winner.plan.window == 32) compare_graph(64);
}

template<class Measure>
Score search_ntt_batch(TuneMatrix& matrix, unsigned p, unsigned window, unsigned percent,
                       unsigned first, Score& best, Score selected, const Measure& measure) {
    ecm_log_accent(EcmLogAccent::Subtitle,"stage1_ntt_find: p=%u naf=%u target=%u best_batch=%u graph=%u\n",
                   p,window,percent,best.batch,best.plan.window);
    matrix.header_pending = true;
    const double fraction = percent / 100.0;
    // A qualifying endpoint bounds the search. If a midpoint raises the peak,
    // it also qualifies, and earlier failures still miss the higher target.
    while (first < selected.batch) {
        const auto batch = first + (selected.batch - first) / 2;
        const auto score = measure(batch);
        if (score.rate > best.rate) best = score;
        if (score.rate > fraction * best.rate) selected = score;
        else first = batch + 1;
    }
    return selected;
}

struct Family {
    Stage1NttOptions options;
    unsigned cap;
    unsigned coarse_peak_batch = 0;
    Score single, peak;
    std::map<unsigned, Score> best;
    void keep(const Score& score) {
        if (!score.rate) return;
        if (score.batch == 1 && score.rate > single.rate) single = score;
        if (score.rate > peak.rate) peak = score;
        if (score.rate > best[score.batch].rate) best[score.batch] = score;
    }
    bool coarse(TuneMatrix& matrix, unsigned first) {
        // Bisect from the last measured batch if actual admission falls short.
        for (auto batch : std::set<unsigned>{first,std::max(first,matrix.interior(options,cap)),cap}) {
            const auto score = matrix.sample(options,batch,SamplePhase::Coarse);
            keep(score);
            if (score.rate) continue;
            unsigned lo = best.empty() ? first - 1 : best.rbegin()->first, hi = batch;
            while (hi > lo + 1) {
                const unsigned mid = lo + (hi-lo)/2;
                const auto test = matrix.sample(options,mid,SamplePhase::Coarse);
                keep(test);
                if (test.rate) lo = mid;
                else hi = mid;
            }
            cap = lo;
            return false;
        }
        return true;
    }
};

void refine_batch(TuneMatrix& matrix, Family& f, unsigned batch, std::map<unsigned,Score>& finals, bool explore) {
    if (f.best.count(batch)) return;
    auto best = matrix.sample(f.options,batch,SamplePhase::Fine);
    if (!best.rate) return;
    const auto base = best.plan;
    std::vector<Stage1NttOptions> trials;
    const auto& o = f.options;
    if (explore) {
        if (auto previous=matrix.previous_plan(o,batch,base)) {
            previous->mixed_layout = o.mixed_layout;
            previous->window = o.window;
            trials.push_back(*previous);
        }
    }
    if (explore && !o.profile && !o.tile && base.tile >= 5) {
        auto alt=o; alt.tile=base.tile-2; trials.push_back(alt);
        if (batch==1 && base.weighted && base.length==16384 && base.tile==12 && !o.outer_max) {
            alt.outer_max=2;
            trials.push_back(alt);
        }
    }
    if (explore && !o.profile && !o.outer_max && tile_log(base.length)>base.tile) {
        auto alt=o; alt.outer_max=base.outer_max==2 ? 4 : 2; trials.push_back(alt);
    }
    for (const auto& alt : trials) {
        const auto pilot=matrix.sample(alt,batch,SamplePhase::Coarse);
        if (pilot.rate < 0.90*best.rate) continue;
        auto score = matrix.sample(alt,batch,SamplePhase::Fine);
        if (score.rate>best.rate) best = score;
    }
    f.keep(best);
    if (best.rate>finals[batch].rate) finals[batch]=best;
}

void scan_ntt_uses(TuneMatrix& matrix, const Stage1NttOptions& layout, Score& winner, unsigned p, unsigned w) {
    using ecm_stage1::NttUse;
    using ecm_stage1::NttUses;
    const bool crt_shared = winner.plan.edwards_crt_type == 20 &&
        ecm_stage1::edwards_crt_double_shared_eligible(p,winner.plan.length,layout.bpw);
    const bool crt_dual_stream = winner.plan.edwards_crt_type == 20 && winner.batch > 1;
    const int graph_mode = w <= ecm_stage1::crt_signed_graph_max_window ? 1 : 2;
    const bool signed_graph = winner.plan.edwards_crt_type == 20 &&
        ecm_stage1::crt_signed_graph_available(w,winner.plan.window,graph_mode);
    if (winner.plan.uses.empty() && !crt_shared && !crt_dual_stream && !signed_graph) return;
    ecm_log_accent(EcmLogAccent::Subtitle,
        "stage1_ntt_use_scan: p=%u naf=%u batch=%u length=%u graph=%u baseline_iter_per_s=%.3f uses=\"%s\"\n",
        p,w,winner.batch,winner.plan.length,winner.plan.window,winner.rate,winner.plan.uses.text().c_str());
    constexpr int option_width = 29;
    if (winner.plan.edwards_crt_type == 20) {
        // Host submission and GPU overlap change with the number of kernels per
        // signed column. Compare all stream modes, even if synchronous dual lost.
        const auto baseline = winner;
        const bool mixed = baseline.plan.uses[NttUse::MixedThree] != NttUses::automatic;
        const auto modes = crt_dual_stream ? 3 : 1;
        std::array<Score,3> stream_best{};
        const auto option_name = [](const NttUses& uses) {
            std::string name = uses[NttUse::MixedThree] == 1 ? "3spec" : "4spec";
            if (uses[NttUse::CrtDoubleShared] == 1) name += "+shared";
            if (uses[NttUse::CrtSignedGraph] == 1) name += "+signed";
            if (uses[NttUse::CrtSignedGraph] == 2) name += "+parts";
            name += uses[NttUse::CrtDualStream] != 1 ? "+single" :
                    uses[NttUse::CrtDualStreamAsync] == 1 ? "+async" : "+dual";
            return name;
        };
        ecm_log_accent(EcmLogAccent::Subtitle,
            "stage1_ntt_crt_joint: mixed_choices=%d double_choices=%d stream_choices=%d\n",
            mixed ? 2 : 1,crt_shared ? 2 : 1,modes);
        use_table_header("Uses",option_width,true);
        for (int three = mixed ? 1 : 0; three >= 0; --three)
            for (int shared = 0; shared <= int(crt_shared); ++shared)
                for (int mode = 0; mode < modes; ++mode) {
                    auto options = fixed_plan(layout,baseline.plan);
                    auto& uses = options.uses;
                    if (mixed) uses[NttUse::MixedThree] = three;
                    if (shared) uses[NttUse::CrtDoubleShared] = 1;
                    if (mode) {
                        uses[NttUse::CrtDualStream] = 1;
                        uses[NttUse::CrtDualStreamAsync] = mode-1;
                    }
                    const auto name = option_name(uses);
                    SampleReport report;
                    const bool original = uses.values == baseline.plan.uses.values;
                    const auto score = original ? baseline :
                        matrix.sample(options,baseline.batch,SamplePhase::Fine,nullptr,0,false,&report);
                    auto details = uses.text();
                    if (!report.skip_reason.empty()) details += " (" + report.skip_reason + ')';
                    use_table_row(name.c_str(),score.rate,score.group_ms,
                                  !score.rate ? "skipped" : original || report.reused ? "reused" : "measured",
                                  details,option_width,baseline.rate);
                    if (score.rate > stream_best[mode].rate) stream_best[mode] = score;
                    if (score.rate > winner.rate) winner = score;
                }
        // Replaying signed columns changes the host work per stream. Give
        // each stream mode one extra measurement, even if it lost above.
        if (signed_graph) {
            const auto direct = winner.rate;
            ecm_log_accent(EcmLogAccent::Subtitle,
                "stage1_ntt_crt_graph: mode=%s base=%s baseline_iter_per_s=%.3f\n",
                graph_mode == 1 ? "signed" : "parts",option_name(winner.plan.uses).c_str(),direct);
            use_table_header("Uses",option_width,true);
            for (int mode = 0; mode < modes; ++mode) {
                const auto& best = stream_best[mode];
                if (!best.rate) continue;
                auto options = fixed_plan(layout,best.plan);
                options.uses[NttUse::CrtSignedGraph] = graph_mode;
                SampleReport report;
                const auto score = matrix.sample(options,best.batch,SamplePhase::Fine,nullptr,0,false,&report);
                const auto name = option_name(options.uses);
                auto details = options.uses.text();
                if (!report.skip_reason.empty()) details += " (" + report.skip_reason + ')';
                use_table_row(name.c_str(),score.rate,score.group_ms,
                              !score.rate ? "skipped" : report.reused ? "reused" : "measured",
                              details,option_width,direct);
                if (score.rate > direct*signed_graph_min_gain && score.rate > winner.rate) winner = score;
            }
        }
    } else {
        NttUses locked;
        for (const auto& spec : ecm_stage1::ntt_use_specs) {
            const auto baseline = winner;
            const int fallback = NttUses::automatic;
            const int current = baseline.plan.uses.value_or(spec.use,fallback);
            if (current == NttUses::automatic) continue;
            const auto key = std::string(spec.key);
            const auto option_name = [&](int value) { return key + '=' + std::to_string(value); };
            ecm_log_accent(EcmLogAccent::Subtitle,
                "stage1_ntt_use_axis: key=%s fixed=\"%s\" baseline_iter_per_s=%.3f use=\"%s\"\n",
                key.c_str(),locked.text().c_str(),baseline.rate,baseline.plan.uses.text().c_str());
            use_table_header("Uses",option_width,true);
            auto options = fixed_plan(layout,baseline.plan);
            for (const int choice : spec.choices) {
                if (!ecm_stage1::ntt_use_value_supported(spec.use,baseline.plan.length,choice)) continue;
                const auto option = option_name(choice);
                if (choice == current) {
                    use_table_row(option.c_str(),baseline.rate,baseline.group_ms,"reused",baseline.plan.uses.text(),option_width,baseline.rate);
                    continue;
                }
                options.uses = baseline.plan.uses;
                options.uses[spec.use] = choice;
                if (spec.use == NttUse::BlockCarry && choice == 2) {
                    // A single CTA owns the inverse tile and its carry scratch.
                    if (baseline.plan.passes != 1 || !(baseline.plan.dataflow & InverseWarpInput)) continue;
                    for (auto use : {NttUse::SharedInverse,NttUse::InverseThreads,NttUse::ReuseCarryScratch})
                        options.uses[use] = NttUses::automatic;
                }
                // Scratch belongs to block carry and is only available while it is on.
                if (spec.use == NttUse::BlockCarry && choice == 0)
                    options.uses[NttUse::ReuseCarryScratch] = NttUses::automatic;
                SampleReport report;
                const auto score = matrix.sample(options,baseline.batch,SamplePhase::Fine,nullptr,0,false,&report);
                auto uses = score.rate > 0 ? score.plan.uses.text() : options.uses.text();
                if (!report.skip_reason.empty()) uses += " (" + report.skip_reason + ')';
                use_table_row(option.c_str(),score.rate,score.group_ms,
                              score.rate > 0 ? (report.reused ? "reused" : "measured") : "skipped",uses,option_width,baseline.rate);
                if (score.rate > winner.rate) winner = score;
            }
            locked[spec.use] = winner.plan.uses.value_or(spec.use,fallback);
            ecm_log_accent(EcmLogAccent::Report,
                "stage1_ntt_use_axis_best: option=%s iter_per_s=%.3f uses=\"%s\"\n",
                option_name(locked[spec.use]).c_str(),winner.rate,winner.plan.uses.text().c_str());
        }
    }
    ecm_log_accent(EcmLogAccent::Report,
        "stage1_ntt_use_best: batch=%u length=%u iter_per_s=%.3f uses=\"%s\"\n",
        winner.batch,winner.plan.length,winner.rate,winner.plan.uses.text().c_str());
}

struct WindowSearch {
    const Device& device;
    unsigned w, p;
    const ecm_stage1::NttTuneGrid& grid;
    TuneMatrix matrix;
    std::vector<Family> families;
    std::ostringstream scope, search;
    Score capacity, old95;
    const bool scan_graph, diagnostics;
    double single = 0, peak = 0;
    bool reached_caps = true, cached_fine = false, persisted = false, select_uses = false;
    double seconds = 0;
    std::map<BatchRole,Score> cached, found, tuned_batches;
    std::map<unsigned,Score> finals;

    WindowSearch(const Device& device, const ecm_stage1::Stage1Request& request, unsigned p, unsigned w,
                 const Candidates& shapes, const ecm_stage1::NttTuneGrid& grid, TuneNafSamples& naf_samples,
                 const pt::Profile& db, bool exhaustive, double deadline)
        : device(device), w(w), p(p), grid(grid), matrix(device,request,p,w,db,naf_samples,grid,deadline),
          scan_graph(!request.options.execution.ntt.profile && request.options.execution.ntt.window < 0),
          diagnostics(request.options.execution.ntt_diagnostics) {
        using Layout = Stage1NttOptions::MixedLayout;
        const auto& options = request.options.execution.ntt;
        const auto caps = production_capacity(request,device,p,w,shapes);
        for (unsigned mode=0; mode<CandidateCount; ++mode) {
            if (!shapes[mode]) continue;
            const auto& shape = *shapes[mode];
            const unsigned cap = std::min(caps[mode].max_curves, grid.batch.last);
            ecm_log_accent(EcmLogAccent::Subtitle,"stage1_ntt_plan: p=%u length=%u bpw=%u naf=%u capacity=%u%s\n",
                p,shape.shape.length,shape.shape.bpw,w,cap,cap ? "" : " reason=memory_budget");
            if (cap < grid.batch.first) continue;
            auto base = shape.options;
            if (ecm_stage1::stage1_ntt_radix5(shape.shape.length)) base.mixed_layout = Layout::Coalesced;
            families.push_back({base, cap});
        }
        // Hold Graph size constant while comparing windows, layouts and batches.
        if (scan_graph)
            for (auto& family : families) family.options.window = 16;
        if (families.empty()) return;
        if (grid.batch_explicit) {
            std::map<unsigned,Score> historical;
            restore_fine_scores(historical,FineHistory::Snapshot);
            if (!historical.empty()) {
                const auto best = std::max_element(historical.begin(),historical.end(),[](const auto& a,const auto& b){
                    return a.second.rate < b.second.rate;
                });
                old95 = std::find_if(historical.begin(),historical.end(),[&](const auto& item){
                    return item.second.rate >= near_peak*best->second.rate;
                })->second;
            }
        }
        scope << curve_name(request) << '/' << w
              << '/' << options.profile << '/' << options.tile << '/' << options.outer_max
              << '/' << options.window << '/' << options.warp_tail;
        if (!options.batch_policy.legacy()) search << "frontier/";
        search << exhaustive << '/' << grid.batch.first << "/final-graph/repeat=" << grid.coarse_repeats << ':' << grid.fine_repeats;
        for (const auto& shape : shapes) {
            if (!shape) continue;
            auto identity = shape->options;
            identity.memory_mib = 0;
            scope << ':' << identity.weighted() << '/' << identity.length << '/' << int(identity.mixed_layout);
            try {
                const auto base=describe(device,p,1,identity,w);
                scope << '/' << base.bpw << '/' << base.dataflow;
                if (w && identity.weighted() && identity.tight_weighted_bound)
                    scope << "/max=" << base.max_exp << "/" << ecm_stage1::edwards_ntt_terms(p,identity.length);
            } catch (const BudgetError&) { scope << "/unavailable/" << p; }
        }
        for (const auto& f : families) {
            // Completed searches at different admission limits remain usable
            // when a worker returns to an earlier memory budget.
            scope << ":cap=" << f.cap;
            search << ':' << f.options.weighted() << '/' << f.options.length << '/' << int(f.options.mixed_layout) << '/' << f.cap;
        }
        select_uses = w && std::any_of(families.begin(),families.end(),[](const Family& f) {
            return f.options.weighted();
        });
        if (select_uses) {
            search << "/uses-v7";
            if (grid.find_percent) search << "/find=" << grid.find_percent;
        }
        if (grid.batch_explicit) scope << ":explicit";
        matrix.open_checkpoint(scope.str(),search.str());
        cached_fine = matrix.restore_batches(scope.str(),search.str(),cached,capacity);
        if (cached_fine) old95 = cached.at(Economical);
        else matrix.restore_batches(scope.str(),search.str()+"/screen",cached,capacity);
    }

    void coarse() {
        for (auto& f : families) {
            if (!f.coarse(matrix,grid.batch.first)) reached_caps = false;
            if (f.best.count(grid.batch.first)) f.single = f.best.at(grid.batch.first);
            if (!f.best.empty()) {
                const auto& endpoint = f.best.rbegin()->second;
                if (endpoint.batch>capacity.batch || (endpoint.batch==capacity.batch && endpoint.rate>capacity.rate))
                    capacity=endpoint;
            }
            single = std::max(single,f.single.rate);
            peak = std::max(peak,f.peak.rate);
        }
    }

    void adaptive(bool warm) {
        const auto& settings = families.front().options;
        if (settings.batch_policy.legacy()) return;
        const unsigned wave = ntt_wave_unit(device, settings, settings.length, false);
        ecm_stage1::NttBatchSearch searcher(wave);
        NttBatchRates rates;
        for (const auto& [batch,score] : finals) rates.add(batch,score.rate);
        while (const auto batch = searcher.next(rates,settings)) {
            ecm_ts_fprintf(stdout,"stage1_ntt_adaptive: p=%u naf=%u batch=%u cached=%u\n",p,w,batch,unsigned(warm));
            for (auto& f : families)
                if (batch <= f.cap && (warm || !f.best.empty())) refine_batch(matrix,f,batch,finals,false);
            const auto it = finals.find(batch);
            if (it != finals.end()) rates.add(batch,it->second.rate);
        }
    }

    bool refine(bool exhaustive) {
        if (cached_fine) {
            if (!exhaustive && !families.front().options.batch_policy.legacy()) {
                finals = matrix.fine_scores();
                std::set<unsigned> known;
                for (const auto& [batch,score] : finals) known.insert(batch);
                adaptive(true);
                if (finals.size() > known.size()) {
                    if (select_uses) {
                        NttBatchRates rates;
                        for (const auto& [b,s] : finals) rates.add(b,s.rate);
                        const auto pick = choose_ntt_batch(rates,families.front().options);
                        if (pick.rate && !known.count(pick.batch) && !finals.at(pick.batch).plan.uses.empty())
                            scan_ntt_uses(matrix,families.front().options,finals.at(pick.batch),p,w);
                    }
                    cached = refined_batches();
                }
            }
            return true;
        }
        if (!cached.empty()) coarse(); // Rebuild per-family anchors if a screened window now advances.
        std::map<unsigned,std::vector<Family*>> rounds;
        for (auto& f : families) {
            if (!f.cap || !f.peak.rate) continue;
            const auto close = [](const Score& s, double top) {
                return s.rate >= top * (1 - std::clamp(2*s.relative_sd,0.05,0.20));
            };
            const auto endpoint = f.best.find(capacity.batch);
            const bool covers_capacity = endpoint != f.best.end() && endpoint->second.rate == capacity.rate;
            if (!exhaustive && !covers_capacity && !close(f.single,single) && !close(f.peak,peak)) {
                f.best.clear();
                continue;
            }
            const unsigned wave = ntt_wave_unit(device, f.options, f.options.length, false);
            std::set<unsigned> batches = ecm_stage1::build_wave_batch_anchors(grid.batch.first, f.cap, wave, exhaustive);
            if (f.peak.batch >= grid.batch.first && f.peak.batch <= f.cap) batches.insert(f.peak.batch);
            for (auto batch : batches) rounds[batch].push_back(&f);
            f.coarse_peak_batch=f.peak.batch;
            f.best.clear();
            f.peak = {};
            f.single = {};
        }
        // Adjacent measurements compare competing layouts at the same batch.
        // Alternate their order across batches to distribute clock drift.
        bool reverse = false;
        for (auto& [batch, contenders] : rounds) {
            if (reverse) std::reverse(contenders.begin(),contenders.end());
            for (auto* f : contenders) {
                const bool explore=exhaustive || batch==grid.batch.first || batch==f->coarse_peak_batch || batch==f->cap;
                refine_batch(matrix,*f,batch,finals,explore);
            }
            reverse = !reverse;
        }
        if (!exhaustive) {
            adaptive(false);
            const auto& settings=families.front().options;
            NttBatchRates ratings;
            if (!settings.batch_policy.legacy())
                for (const auto& [batch,score] : finals) ratings.add(batch,score.rate);
            const auto choice=choose_ntt_batch(ratings,settings);
            for (auto& f : families) {
                if (f.best.empty() || !f.peak.batch) continue;
                const unsigned wave = ntt_wave_unit(device, f.options, f.options.length, false);
                // A latency cap can put the optimum well below saturation.
                const auto around = [&](unsigned center) {
                    const unsigned step = (wave > 1 && center >= wave && center % wave == 0) ? wave : 1u;
                    for (unsigned b : {center > step ? center - step : 0u, center + step})
                        if (b>=grid.batch.first && b<=f.cap) refine_batch(matrix,f,b,finals,false);
                };
                around(f.peak.batch);
                if (choice.rate) around(choice.batch);
            }
        }
        if (finals.empty()) return false;
        const auto best = std::max_element(finals.begin(),finals.end(),[](const auto& a,const auto& b){
            return a.second.rate<b.second.rate;
        });
        auto& winner = best->second;
        if (ecm_stage1::stage1_ntt_radix5(winner.plan.length)) {
            using Layout = Stage1NttOptions::MixedLayout;
            auto options = fixed_plan(families.front().options,winner.plan);
            ecm_log_accent(EcmLogAccent::Subtitle,"stage1_ntt_pfa_scan: p=%u naf=%u batch=%u length=%u graph=%u\n",
                           p,w,winner.batch,winner.plan.length,winner.plan.window);
            matrix.header_pending = true;
            options.fused_radix5_forward = false;
            for (const auto layout : {Layout::Twiddle,Layout::Pfa,Layout::Coalesced}) {
                options.mixed_layout = layout;
                const auto score = matrix.sample(options,winner.batch,SamplePhase::Fine);
                if (score.rate > winner.rate) winner = score;
            }
            if (w && winner.plan.passes > 2 && (winner.plan.dataflow & ForwardTileInput)) {
                options.mixed_layout = Layout::Coalesced;
                options.fused_radix5_forward = true;
                const auto score = matrix.sample(options,winner.batch,SamplePhase::Fine);
                if (score.rate > winner.rate) winner = score;
            }
            if (p / winner.plan.length >= radix5_limb_min_digit_bits) {
                options = fixed_plan(families.front().options, winner.plan);
                options.fused_radix5_inverse = !options.fused_radix5_inverse;
                const auto score = matrix.sample(options,winner.batch,SamplePhase::Fine);
                if (score.rate > winner.rate) winner = score;
            }
        }
        if (scan_graph) scan_ntt_graph(matrix,families.front().options,p,w,winner);
        return true;
    }

    void restore_fine_scores(std::map<unsigned,Score>& scores, FineHistory mode) {
        for (const auto& f : families) {
            auto base = f.options;
            if (scan_graph) base.window = -1;
            base.mixed_layout = Stage1NttOptions::MixedLayout::Automatic;
            matrix.restore_finals(base,f.cap,scores,mode);
        }
    }

    void find_target() {
        if (grid.batch_explicit) restore_fine_scores(finals,FineHistory::All);
        const auto peak = cached_fine ? cached.at(Fastest) :
            std::max_element(finals.begin(),finals.end(),[](const auto& a,const auto& b){
                return a.second.rate < b.second.rate;
            })->second;
        const auto single_plan = cached_fine && cached.count(Single) ? cached.at(Single).plan :
                                 finals.count(1) ? finals.at(1).plan : peak.plan;
        const auto fine_capacity = finals.find(capacity.batch);
        const auto max_plan = cached_fine ? cached.at(Capacity) :
            fine_capacity != finals.end() ? fine_capacity->second : capacity;
        const auto measure_anchor = [&](unsigned batch, const Plan& plan) {
            return matrix.sample(fixed_plan(families.front().options,plan),batch,SamplePhase::Fine,nullptr,0,true);
        };
        round_header(p,w,"find_anchors");
        matrix.header_pending = true;
        const auto single = measure_anchor(1,peak.batch == 1 ? peak.plan : single_plan);
        const auto remeasured_peak = peak.batch == 1 ? single : measure_anchor(peak.batch,peak.plan);
        const auto maximum = max_plan.batch == peak.batch ? remeasured_peak :
            measure_anchor(max_plan.batch,max_plan.plan);
        if (!single.rate || !remeasured_peak.rate || !maximum.rate)
            throw BudgetError("could not remeasure Stage1 NTT find anchors");
        auto best = maximum.rate > remeasured_peak.rate ? maximum : remeasured_peak;
        auto first = grid.batch.first;
        if (first == 1 && single.rate > best.rate) best = single;
        auto options = fixed_plan(families.front().options,best.plan);
        options.uses = {};
        const double fraction = grid.find_percent / 100.0;
        auto selected = remeasured_peak.batch < best.batch && remeasured_peak.rate > fraction * best.rate
            ? remeasured_peak : best;
        if (first == 1) {
            if (single.rate > fraction * best.rate) selected = single;
            else ++first;
        }
        selected = search_ntt_batch(matrix,p,w,grid.find_percent,first,best,selected,[&](unsigned batch) {
            return matrix.sample(options,batch,SamplePhase::Fine);
        });
        found = {{Single,single},{Capacity,maximum},{Fastest,best},{Economical,selected}};
    }

    std::map<BatchRole,Score> refined_batches() const {
        const auto best = std::max_element(finals.begin(),finals.end(),[](const auto& a,const auto& b){
            return a.second.rate<b.second.rate;
        });
        const auto economical = std::find_if(finals.begin(),finals.end(),[&](const auto& item){
            return item.second.rate>=near_peak*best->second.rate;
        });
        std::map<BatchRole,Score> scores{{Capacity,finals.count(capacity.batch) ? finals.at(capacity.batch) : capacity},
                                        {Fastest,best->second},{Economical,economical->second}};
        if (finals.count(1)) scores[Single] = finals.at(1);
        return scores;
    }

    void tune_selected_uses() {
        if (!select_uses || (cached_fine && found.empty())) return;
        auto scores = found.empty() ? refined_batches() : found;
        std::map<unsigned,Score> scanned;
        for (auto role : {Single,Fastest,Economical}) {
            const auto at = scores.find(role);
            if (at == scores.end() || at->second.plan.uses.empty()) continue;
            auto [entry,inserted] = scanned.try_emplace(at->second.batch,at->second);
            if (inserted) scan_ntt_uses(matrix,families.front().options,entry->second,p,w);
        }
        const auto& settings=families.front().options;
        if (!settings.batch_policy.legacy()) {
            NttBatchRates rates;
            for (const auto& [batch,score]:finals) rates.add(batch,score.rate);
            const auto pick=choose_ntt_batch(rates,settings);
            if (pick.rate && !scanned.count(pick.batch) && !finals.at(pick.batch).plan.uses.empty())
                scan_ntt_uses(matrix,settings,finals.at(pick.batch),p,w);
        }
        if (scanned.empty()) return;
        for (auto& item : scores) {
            const auto at = scanned.find(item.second.batch);
            if (at != scanned.end()) item.second = at->second;
        }
        tuned_batches = std::move(scores);
    }

    void report(bool repeat) {
        if (!tuned_batches.empty()) {
            if (repeat && grid.batch_explicit) {
                auto& best = tuned_batches.at(Fastest);
                matrix.recheck(best,{},{});
                for (auto& item : tuned_batches)
                    if (item.second.batch == best.batch) item.second = best;
            }
            if (found.empty()) report_batches(tuned_batches,old95,matrix.measured95(),p,w,diagnostics);
            else report_batches(tuned_batches,{},{},p,w,diagnostics,grid.find_percent);
            return;
        }
        if (!found.empty()) {
            report_batches(found,{},{},p,w,diagnostics,grid.find_percent);
            return;
        }
        if (cached_fine) {
            if (repeat) {
                auto& best = cached.at(Fastest);
                const double previous = best.rate;
                matrix.recheck(best,scope.str(),search.str(),select_uses);
                if (best.rate != previous)
                    matrix.restore_batches(scope.str(),search.str(),cached,capacity);
            }
            report_batches(cached,old95,matrix.measured95(),p,w,diagnostics);
            return;
        }
        if (repeat && grid.batch_explicit) matrix.recheck(finals.at(refined_batches().at(Fastest).batch),{},{});
        report_batches(refined_batches(),old95,matrix.measured95(),p,w,diagnostics);
    }

    void save(bool complete, bool refined) {
        const auto id = search.str() + (reached_caps ? "" : "/recheck") + (refined ? "" : "/screen");
        BatchSelection selection;
        if (!tuned_batches.empty()) {
            selection.best = tuned_batches.at(Fastest).batch;
            selection.economical = tuned_batches.at(Economical).batch;
        } else if (!found.empty()) selection.find_target = found.at(Economical).batch;
        matrix.save_batches(scope.str(),id,complete,selection);
    }
};

bool tune_windows(const Device& device, const ecm_stage1::Stage1Request& request, unsigned p,
                  const Candidates& shapes, const ecm_stage1::NttTuneGrid& grid, TuneNafSamples& naf_samples,
                  const std::vector<unsigned>& windows, bool compete, bool exhaustive, double deadline,
                  bool recheck_cached = false) {
    const auto& path=request.options.execution.ntt.tune_file;
    const auto db = grid.force ? pt::Profile{} :
        (!windows.empty() && windows.front() ? edwards_store::history(path) : load(path));
    std::deque<WindowSearch> searches;
    std::map<unsigned,WindowSearch*> leaders;
    bool finished = false;
    try {
        for (unsigned w : windows) {
            if (ecm_stage1_stop_requested()) throw Cancelled();
            if (deadline && now_s() >= deadline) throw TimeLimit{};
            const double started = now_s();
            round_header(p,w,"coarse");
            auto& trial = searches.emplace_back(device,request,p,w,shapes,grid,naf_samples,db,exhaustive,deadline);
            if (trial.families.empty()) continue;
            if (trial.cached.empty()) trial.coarse();
            if (windows.size() > 1) trial.matrix.release_calibration();
            trial.seconds = now_s() - started;
            if (!trial.capacity.rate) continue;
            auto& leader = leaders[trial.capacity.batch];
            if (!leader || trial.capacity.rate > leader->capacity.rate) leader = &trial;
        }
        for (auto& trial : searches) {
            if (!trial.capacity.rate) continue;
            const double started = now_s();
            const bool advance = !compete || leaders.at(trial.capacity.batch) == &trial;
            if (advance) {
                round_header(p,trial.w,"fine");
                trial.matrix.header_pending = true;
            }
            if (compete)
                ecm_log_accent(EcmLogAccent::Subtitle,"stage1_ntt_naf_screen: p=%u naf=%u capacity=%u iter_per_s=%.0f refine=%u\n",
                               p,trial.w,trial.capacity.batch,trial.capacity.rate,unsigned(advance));
            const bool refined = advance && trial.refine(exhaustive);
            finished |= refined;
            if (refined && grid.find_percent) trial.find_target();
            if (refined) trial.tune_selected_uses();
            if (trial.cached.empty() || (refined && (!trial.cached_fine || grid.find_percent || trial.matrix.measured)))
                trial.save(!advance || refined,refined);
            else trial.matrix.finish_checkpoint();
            trial.persisted = true;
            if (refined) trial.report(recheck_cached && !grid.find_percent && !trial.matrix.measured);
            if (refined) trial.matrix.report_selection();
            trial.matrix.release_calibration();
            trial.matrix.report_lengths();
            ecm_log_accent(EcmLogAccent::Report,"stage1_ntt_tune: p=%u measured=%u reused=%zu seconds=%.3f naf=%u\n",
                           p,trial.matrix.measured,trial.matrix.reused(),trial.seconds+now_s()-started,trial.w);
            ecm_ts_fprintf(stdout,"============================================================\n");
        }
    } catch (...) {
        for (auto& trial : searches)
            if (!trial.persisted && trial.matrix.measured) trial.save(false,false);
        throw;
    }
    return finished;
}

} // namespace

std::string tune_shape_descriptor(const Plan& plan) {
    if (is_prpll_type(plan.pm1_type)) return ecm_stage1::prpll_shape_text(plan.pm1_type, plan.prpll_fft);
    const auto type = plan.edwards_crt_type ? plan.edwards_crt_type : plan.weighted ? plan.pm1_type : 0;
    const auto pfa = pfa_code(plan);
    auto shape = ecm_stage1::ntt_shape_text(type, plan.forward, pfa);
    if (!shape.empty()) return shape;
    return std::to_string(type) + ":?:" + static_cast<char>(pfa);
}

std::string ntt_pipeline(const Plan& plan) {
    if (is_pm1_crt32_type(plan.pm1_type)) return "crt32,fused-steps";
    if (plan.uses[ecm_stage1::NttUse::CrtDoubleShared] == 1) return "crt32,double-shared";
    if (plan.edwards_crt_type) return plan.dataflow & Edwards2XYFrequency ? "crt32,2xy+inverse" : "crt32";
    if (plan.pm1_type == pm1_goldilocks_m61) return "goldilocks+m61+crt";
    if (plan.pm1_type == prpll_3161) return "prpll-fft3161";
    if (plan.pm1_type == prpll_323161) return "prpll-fft323161-guarded";
    std::string pipeline;
    const auto add = [&](unsigned mask, const char* name) {
        if (!(plan.dataflow & mask)) return;
        if (!pipeline.empty()) pipeline += ',';
        pipeline += name;
    };
    add(PackedWeightedOuter, "pack+outer");
    add(PackedForward, "pack+forward");
    add(Pm1SquareTile, "square+tiles");
    add(DictionaryProductTile, "dictionary+tiles");
    if (plan.dataflow & Edwards2XYSharedInverse) add(Edwards2XYSharedInverse, "2xy+shared-inverse");
    else add(Edwards2XYInverseInput, "2xy+inverse");
    add(Radix5InverseLimbSums, "inverse+deweight");
    add(FusedWeightedCarry, "deweight+carry");
    add(Pm1WindowScale, "mul3+carry");
    add(Pm1CarryPack, "carry+pack");
    return pipeline.empty() ? "-" : pipeline;
}

std::string ntt_uses_suffix(const Plan& plan) {
    std::ostringstream suffix;
    if (!plan.uses.empty()) suffix << " uses=" << std::quoted(plan.uses.text());
    if (!plan.prpll_uses.empty()) suffix << " prpll_uses=" << std::quoted(plan.prpll_uses);
    return suffix.str();
}

std::string ntt_dataflow_suffix(const Plan& plan, bool diagnostics) {
    if (!diagnostics) return {};
    return " dataflow=" + std::to_string(plan.dataflow) + ntt_uses_suffix(plan);
}

namespace {
std::optional<Pm1BatchPlan> tuned_pm1_prpll_batch(const Device& device, const std::vector<unsigned>& exponents,
                                               const Stage1NttOptions& base, const pt::Profile& db,
                                               bool select_tuned_type, NttBatchDecision& choice,
                                               const NttBatchRates& gold = {}, unsigned full = 0,
                                               bool report_selection = true) {
    using ecm_stage2::tune::uint;
    using ecm_stage2::tune::real;
    const auto p=exponents.front();
    // Group exponents with the same default transform class. The measured
    // exponent can use a different default when the tune fixed the length.
    const auto shortest=[length=base.length,bpw=base.bpw](unsigned type,unsigned exponent) {
        const auto recipes=prpll_recipes(type,exponent,length,bpw);
        return recipes.empty() ? 0u : prpll_recipe_length(recipes.front().fft);
    };
    struct CandidateBatch {
        Stage1NttOptions options;
        unsigned available, distance, max_exp, length_class;
        double rate;
    };
    std::map<unsigned,std::map<unsigned,CandidateBatch>> candidates;
    for (const auto& row:db.pm1_stage1) {
        const auto type=unsigned(pt::optional_uint(row,"pm1_type",1));
        if (!is_prpll_type(type) || (!select_tuned_type && type!=base.type_pm1)) continue;
        const auto batch=unsigned(uint(row,"batch"));
        const auto reference=unsigned(uint(row,"reference_bits"));
        const auto max_exp=unsigned(uint(row,"max_exp"));
        if (batch>base.max_batch || batch>exponents.size() || p>max_exp ||
            (base.length && uint(row,"length")!=base.length) || uint(row,"peak_bytes")>device.budget ||
            (base.window>=0 && uint(row,"graph_bits")!=unsigned(base.window))) continue;
        const auto& condition=db.conditions.at(uint(row,"condition"));
        if (!pt::device_matches(condition,device.uuid)) continue;
        if (reference!=p && !row.count("timed_steps")) continue;
        auto options=base;
        options.type_pm1=type;
        options.length=unsigned(uint(row,"length"));
        options.window=int(uint(row,"graph_bits"));
        options.prpll_fft=pt::text(row,"fft");
        if (row.count("prpll_uses")) options.prpll_uses=pt::text(row,"prpll_uses");
        options.prpll_l2=uint(row,"l2_persist")!=0;
        options.prpll_plan.clear();
        const auto length_class=shortest(type,p);
        const auto incompatible=std::find_if(exponents.begin(),exponents.end(),[&](unsigned exponent) {
            return exponent>max_exp || shortest(type,exponent)!=length_class ||
                !prpll_recipe_accepts(type,exponent,options.prpll_fft,options.bpw);
        });
        const auto available=unsigned(incompatible-exponents.begin());
        if (available<batch) continue;
        const auto distance=p>reference ? p-reference : reference-p;
        const auto rate=real(row,"iter_per_s");
        auto& batches=candidates[type];
        const auto prior=batches.find(batch);
        if (prior==batches.end() || std::pair{distance,-rate}<std::pair{prior->second.distance,-prior->second.rate})
            batches.insert_or_assign(batch,CandidateBatch{std::move(options),available,distance,max_exp,length_class,rate});
    }
    const auto fallback=choice;
    for (;;) {
        choice=fallback;
        unsigned type=0, batch=0;
        if (base.batch_policy.legacy()) {
            // Preserve the historical per-backend threshold before comparing winners.
            for (const auto& [backend,batches]:candidates) {
                NttBatchRates rates;
                for (const auto& [count,entry]:batches) rates.add(count,entry.rate);
                const auto ranked=choose_ntt_batch(rates,base);
                if (ranked.rate>choice.rate) {
                    type=backend;
                    batch=ranked.batch;
                    choice=ranked;
                }
            }
        } else {
            auto rates=gold;
            std::map<unsigned,unsigned> owners;
            for (const auto& [backend,batches]:candidates)
                for (const auto& [count,entry]:batches) {
                    if (rates.rows.count(count) && rates.rows.at(count)>=entry.rate) continue;
                    rates.add(count,entry.rate);
                    owners[count]=backend;
                }
            choice=choose_ntt_batch(rates,base,full);
            if (choice.rate && owners.count(choice.batch)) {
                batch=choice.batch;
                type=owners.at(batch);
            }
        }
        if (!batch) return {};
        const auto& entry=candidates.at(type).at(batch);
        auto options=entry.options;
        options.max_batch=batch;
        const auto per_lane=device.budget/batch;
        const auto fits=[index=device.index,options,per_lane](unsigned exponent) -> std::optional<PrpllCandidate> {
            try {
                auto plan=pm1_prpll_plan(index,exponent,options);
                if (plan.buffer_bytes<=per_lane) return plan;
            } catch (const std::exception&) {}
            return {};
        };
        const auto first=fits(p);
        if (!first || !std::all_of(exponents.begin()+1,exponents.begin()+batch,
                                    [&](unsigned exponent) { return fits(exponent).has_value(); })) {
            candidates.at(type).erase(batch);
            continue;
        }
        Pm1BatchPlan selected{batch,entry.available,std::move(options),{}};
        selected.selection=choice.details(base);
        if (batch==1) selected.ntt.prpll_plan=first->id;
        else selected.accepts=[shortest,type,length_class=entry.length_class,options=selected.ntt,limit=entry.max_exp,fits](unsigned exponent) {
            return exponent<=limit && shortest(type,exponent)==length_class &&
                prpll_recipe_accepts(type,exponent,options.prpll_fft,options.bpw) && fits(exponent).has_value();
        };
        if (report_selection) ecm_ts_fprintf(stdout,"pm1_stage1_prpll_selection: p=%u type=%u length=%u plan=%s graph=%d l2=%u batch=%u\n",
                       p,type,selected.ntt.length,first->id.c_str(),selected.ntt.window,unsigned(selected.ntt.prpll_l2),batch);
        return selected;
    }
}

Pm1BatchPlan select_pm1_goldilocks_batch(int index, const std::vector<unsigned>& exponents, const Stage1NttOptions& weighted,
                                       const pt::Profile& db, const Device* device, bool select_tuned_type) {
    using ecm_stage2::tune::uint;
    using ecm_stage2::tune::real;
    Pm1BatchPlan selected{1,1,weighted,{}};
    cudaDeviceProp prop{};
    if (!weighted.length) CK(cudaGetDeviceProperties(&prop,index));
    const bool wide_radix5=is_laptop_4060(prop.major,prop.minor,prop.multiProcessorCount,prop.name);
    const auto fallback=[weighted,wide_radix5](unsigned p) {
        const auto normal=resolve_packing(p,weighted,true,WeightedBound::Pm1).length;
        if (weighted.weighted() && wide_radix5 && (normal==393216 || normal==786432)) {
            auto shorter=weighted;
            shorter.length=normal/6*5;
            if (candidate(p,shorter,true,WeightedBound::Pm1)) return shorter.length;
        }
        return normal;
    };
    selected.ntt.length=fallback(exponents.at(0));
    selected.selection=choose_ntt_batch({},weighted).details(weighted);
    if (!device) return selected;
    std::vector<Fields> rows;
    for (const auto& row:db.pm1_stage1) {
        const auto& condition=db.conditions.at(uint(row,"condition"));
        if (pt::optional_uint(row,"pm1_type",1)==weighted.type_pm1 && pt::tested_fine(row) && uint(row,"batch")<=weighted.max_batch &&
            uint(row,"peak_bytes")<=device->budget && pt::device_matches(condition,device->uuid)) rows.push_back(row);
    }
    NttBatchRates rates;
    struct BatchShape { Stage1NttOptions ntt; unsigned max_exp; };
    std::map<unsigned,BatchShape> plans;
    const auto length_for = [weighted, fallback](unsigned p, const std::vector<Fields>& candidates) {
        unsigned length=0;
        double best=0;
        auto options=weighted;
        std::map<unsigned,std::optional<Candidate>> shapes;
        for (const auto& row:candidates) {
            if (uint(row,"max_exp")<p) continue;
            const auto n=unsigned(uint(row,"length")), batch=unsigned(uint(row,"batch"));
            if (weighted.length && n!=weighted.length) continue;
            auto [it,inserted]=shapes.try_emplace(n);
            if (inserted) {
                options.length=n;
                it->second=candidate(p,options,true,WeightedBound::Pm1);
            }
            const auto& shape=it->second;
            if (!shape || !decode(row,shape->shape,p,batch,weighted)) continue;
            const auto rate=real(row,"iter_per_s");
            if (rate>best) { best=rate; length=n; }
        }
        return length ? length : fallback(p);
    };
    // Resolve each task against its own coefficient and packing bounds before
    // grouping. Two moduli sharing a transform can use different digit widths.
    unsigned common=0;
    for (unsigned i=0;i<exponents.size();++i) {
        unsigned length;
        try { length=length_for(exponents[i],rows); }
        catch (const std::invalid_argument&) { if (i) break; throw; }
        if (!i) common=length;
        if (length!=common) break;
        selected.available=i+1;
    }
    selected.ntt.length=common;
    for (const auto& row:rows) {
        const unsigned batch=unsigned(uint(row,"batch"));
        if (uint(row,"length")!=common || (!weighted.batch_policy.legacy() && batch>selected.available)) continue;
        const auto count=std::min(batch,selected.available);
        const auto largest=*std::max_element(exponents.begin(),exponents.begin()+count);
        if (largest>uint(row,"max_exp")) continue;
        const auto shape=resolve_packing(largest,selected.ntt,true,WeightedBound::Pm1);
        const auto cached=decode(row,shape,largest,batch,selected.ntt);
        if (!cached) continue;
        if (rates.rows.count(batch) && cached->rate<=rates.rows.at(batch)) continue;
        rates.add(batch,cached->rate);
        auto& plan=plans.insert_or_assign(batch,BatchShape{cached->options,unsigned(uint(row,"max_exp"))}).first->second;
        plan.ntt.bpw=weighted.bpw;
        // Legacy single-bit rows still provide the launch shape and batch.
        // Use the grouped default until this shape has been measured on the
        // scaled-carry path, unless the user explicitly fixed the window.
        if (weighted.window<0 && cached->options.window==1 &&
            common>=pm1_grouped_graph_min_length && largest/common>=pm1_scaled_min_digit_bits &&
            !(uint(row,"dataflow") & Pm1WindowScale))
            plan.ntt.window=pm1_max_graph_bits;
    }
    auto choice=choose_ntt_batch(rates,weighted,selected.available>1 ? selected.available : 0);
    if (select_tuned_type)
        if (auto tuned=tuned_pm1_prpll_batch(*device,exponents,weighted,db,true,choice,rates,selected.available))
            return std::move(*tuned);
    selected.selection=choice.details(weighted);
    const auto batch=choice.batch;
    if (choice.rate) {
        selected.batch=batch;
        selected.ntt=plans.at(batch).ntt;
    }
    if (selected.batch>1) {
        selected.accepts=[length_for, common, plan=plans.at(batch), rows=std::move(rows)](unsigned p) {
            if (p>plan.max_exp) return false;
            try {
                return length_for(p,rows)==common &&
                       resolve_packing(p,plan.ntt,true,WeightedBound::Pm1).length==common;
            } catch (const std::invalid_argument&) { return false; }
        };
    }
    return selected;
}

std::optional<Pm1BatchPlan> select_pm1_crt_batch(int index, const std::vector<unsigned>& exponents,
                                                 const Stage1NttOptions& base, const pt::Profile& db,
                                                 const Device* device, unsigned type,
                                                 double* best_rate = nullptr) {
    using ecm_stage2::tune::uint;
    using ecm_stage2::tune::real;
    auto options = pm1_options(base);
    options.type_pm1 = type;
    if (is_pm1_crt32_type(type)) options.window = base.window;
    const auto resolve_length = [&](unsigned p) -> std::optional<unsigned> {
        try {
            if (is_pm1_crt32_type(type)) return pm1_crt32_length(index, type, p, options);
            return pm1_crt_length(p, options);
        } catch (const std::exception&) {
            return {};
        }
    };
    const auto first_length = resolve_length(exponents.front());
    if (!first_length) return {};
    unsigned available = 1;
    for (size_t i = 1; i < exponents.size(); ++i) {
        const auto len = resolve_length(exponents[i]);
        if (!len || *len != *first_length) break;
        ++available;
    }
    Pm1BatchPlan selected{1, available, options, {}};
    selected.ntt.length = *first_length;
    selected.selection = choose_ntt_batch({}, options).details(options);
    if (device) {
        NttBatchRates rates;
        struct RowInfo { int window; unsigned tile; unsigned outer_max; unsigned max_exp; double rate; };
        std::map<unsigned, RowInfo> plans;
        for (const auto& row : db.pm1_stage1) {
            if (pt::optional_uint(row, "pm1_type", 1) != type) continue;
            const auto& condition = db.conditions.at(uint(row, "condition"));
            if (!pt::device_matches(condition, device->uuid)) continue;
            if (pt::optional_uint(row, "sample_phase", 2) != 2) continue;
            const unsigned batch = unsigned(uint(row, "batch"));
            if (!batch || batch > options.max_batch || uint(row, "peak_bytes") > device->budget) continue;
            if (uint(row, "length") != *first_length) continue;
            if (!options.batch_policy.legacy() && batch > available) continue;
            const auto count = std::min(batch, available);
            const auto largest = *std::max_element(exponents.begin(), exponents.begin() + count);
            const unsigned max_exp = unsigned(uint(row, "max_exp"));
            if (largest > max_exp) continue;
            const int row_window = int(uint(row, "graph_bits"));
            if (base.window >= 0 && row_window != base.window) continue;
            const double rate = real(row, "iter_per_s");
            if (rates.rows.count(batch) && rate <= rates.rows.at(batch)) continue;
            rates.add(batch, rate);
            plans.insert_or_assign(batch, RowInfo{
                row_window, unsigned(pt::optional_uint(row, "tile")),
                unsigned(pt::optional_uint(row, "max_radix_bits")), max_exp, rate});
        }
        if (!rates.rows.empty()) {
            const auto choice = choose_ntt_batch(rates, options, available > 1 ? available : 0);
            selected.selection = choice.details(options);
            if (choice.rate) {
                selected.batch = choice.batch;
                const auto& info = plans.at(choice.batch);
                selected.ntt.window = info.window;
                if (!base.tile && info.tile && type == pm1_goldilocks_m61) selected.ntt.tile = info.tile;
                if (!base.outer_max && info.outer_max && type == pm1_goldilocks_m61) selected.ntt.outer_max = info.outer_max;
                if (best_rate) *best_rate = choice.rate;
                if (selected.batch > 1) {
                    const unsigned common = *first_length;
                    const unsigned cap_exp = info.max_exp;
                    selected.accepts = [index, type, options, common, cap_exp](unsigned p) {
                        if (p > cap_exp) return false;
                        try {
                            const unsigned len = is_pm1_crt32_type(type)
                                ? pm1_crt32_length(index, type, p, options)
                                : pm1_crt_length(p, options);
                            return len == common;
                        } catch (const std::exception&) { return false; }
                    };
                }
                return selected;
            }
        }
    }
    // Untuned parallelism when the user explicitly configured max_batch_pm1 > 1.
    if (base.max_batch_pm1 > 1 && available > 1) {
        const auto dev = device ? *device : device_info(index, base.memory_mib);
        Plan dry_plan;
        const auto dry = is_pm1_crt32_type(type)
            ? pm1_crt32_probe(index, exponents.front(), selected.ntt, dry_plan, {})
            : pm1_crt_probe(index, exponents.front(), selected.ntt, dry_plan, {});
        const unsigned mem_cap = dry.owned_bytes ? unsigned(std::min<size_t>(available, dev.budget / dry.owned_bytes)) : available;
        const unsigned raw_untuned = std::min({available, base.max_batch_pm1, mem_cap});
        const unsigned wave = ntt_wave_unit(dev, selected.ntt, *first_length, true);
        const unsigned untuned = ecm_stage1::snap_batch_to_wave(raw_untuned, wave);
        if (untuned > 1) {
            selected.batch = untuned;
            const unsigned common = *first_length;
            selected.accepts = [index, type, options, common](unsigned p) {
                try {
                    const unsigned len = is_pm1_crt32_type(type)
                        ? pm1_crt32_length(index, type, p, options)
                        : pm1_crt_length(p, options);
                    return len == common;
                } catch (const std::exception&) { return false; }
            };
        }
    }
    return selected;
}
} // namespace

Pm1BatchPlan select_pm1_batch(int index, const std::vector<unsigned>& exponents, const Stage1NttOptions& base,
                             bool select_tuned_type, bool report_selection) {
    const auto weighted=pm1_options(base);
    pt::Profile db;
    try { db=load(base.tune_file); }
    catch (const std::exception& e) { ecm_ts_fprintf(stderr,"P-1 tune read: %s\n",e.what()); }
    std::optional<Device> device;
    if (!db.pm1_stage1.empty()) device=device_info(index,base.memory_mib);
    if (base.type_pm1 == pm1_goldilocks_m61 || is_pm1_crt32_type(base.type_pm1)) {
        if (auto selected = select_pm1_crt_batch(index, exponents, base, db, device ? &*device : nullptr, base.type_pm1))
            return std::move(*selected);
        throw std::invalid_argument("selected P-1 CRT type does not support this exponent or length");
    }
    auto choice=choose_ntt_batch({},weighted);
    const auto prpll=[&]() -> std::optional<Pm1BatchPlan> {
        if (device) return tuned_pm1_prpll_batch(*device,exponents,weighted,db,select_tuned_type,choice,{},0,report_selection);
        return {};
    };
    if (is_prpll_type(base.type_pm1)) {
        if (auto tuned=prpll()) return std::move(*tuned);
        const auto plan=pm1_prpll_plan(index,exponents.front(),weighted);
        unsigned batch = 1;
        unsigned available = 1;
        const unsigned limit = weighted.max_batch ? std::min<unsigned>(unsigned(exponents.size()), weighted.max_batch) : 1u;
        if (limit > 1) {
            size_t free = 0, total = 0;
            if (cudaSetDevice(index) == cudaSuccess && cudaMemGetInfo(&free, &total) == cudaSuccess) {
                const auto budget = memory_budget(free, base.memory_mib);
                const size_t per_lane = plan.buffer_bytes > plan.shared_bytes
                    ? (plan.buffer_bytes - plan.shared_bytes) : plan.buffer_bytes;
                const size_t shared = plan.shared_bytes;
                unsigned compatible = 1;
                for (size_t i = 1; i < exponents.size() && compatible < limit; ++i) {
                    if (!prpll_recipe_accepts(base.type_pm1, exponents[i], plan.fft, weighted.bpw)) break;
                    const size_t needed = shared + size_t(compatible + 1) * per_lane;
                    if (needed > budget) break;
                    ++compatible;
                }
                batch = available = compatible;
            }
        }
        Pm1BatchPlan selected{batch,available,weighted,{}};
        selected.ntt.length=plan.length;
        selected.ntt.prpll_fft=plan.fft;
        selected.ntt.prpll_uses=plan.uses;
        selected.ntt.prpll_plan=batch == 1 ? plan.id : std::string{};
        selected.selection=choice.details(weighted);
        return selected;
    }
    std::optional<Pm1BatchPlan> best_crt;
    double best_crt_rate = 0;
    if (select_tuned_type && device) {
        for (const unsigned crt_type : {20u, 21u, pm1_goldilocks_m61}) {
            double rate = 0;
            if (auto cand = select_pm1_crt_batch(index, exponents, base, db, &*device, crt_type, &rate)) {
                if (rate > best_crt_rate) {
                    best_crt_rate = rate;
                    best_crt = std::move(*cand);
                }
            }
        }
    }
    try {
        auto gold = select_pm1_goldilocks_batch(index,exponents,weighted,db,device ? &*device : nullptr,select_tuned_type);
        if (best_crt && best_crt_rate > 0) {
            // Compare against tuned Goldilocks rate (if any).
            double gold_rate = 0;
            if (device) {
                for (const auto& row : db.pm1_stage1) {
                    if (pt::optional_uint(row, "pm1_type", 1) != gold.ntt.type_pm1 ||
                        !pt::tested_fine(row) ||
                        ecm_stage2::tune::uint(row, "length") != gold.ntt.length ||
                        ecm_stage2::tune::uint(row, "batch") != gold.batch) continue;
                    const auto& cond = db.conditions.at(ecm_stage2::tune::uint(row, "condition"));
                    if (pt::device_matches(cond, device->uuid))
                        gold_rate = std::max(gold_rate, ecm_stage2::tune::real(row, "iter_per_s"));
                }
            }
            if (best_crt_rate > gold_rate) return std::move(*best_crt);
        }
        return gold;
    } catch (const std::invalid_argument&) {
        if (best_crt) return std::move(*best_crt);
        if (select_tuned_type)
            if (auto tuned=prpll()) return std::move(*tuned);
        throw;
    }
}

namespace {
struct Pm1Sample {
    std::vector<uint8_t> bits;
    unsigned chunk;
    // One workload (p, B1) at a time. Resize before starting the lanes,
    // which each populate only their own entry. Bound the host cache at 64 MiB.
    using References = std::vector<std::vector<uint32_t>>;
    std::array<References,pm1_max_graph_bits> checks{};
};

Measurement measure_pm1(const Device& device, unsigned p, const Stage1NttOptions& options,
                        unsigned batch, unsigned repeats, unsigned target_ms, Pm1Sample& sample) {
    Measurement m;
    m.batch=batch;
    m.budget=device.budget;
    auto probe_options=options;
    probe_options.max_batch=batch;
    if (is_pm1_crt32_type(options.type_pm1)) {
        const auto dry=pm1_crt32_probe(device.index,p,probe_options,m.plan,{});
        if (dry.owned_bytes>device.budget/batch) throw BudgetError("P-1 batch exceeds VRAM budget");
        auto batched=pm1_crt32_probe_batch(device.index,p,probe_options,batch,repeats,target_ms,sample.bits);
        m.plan=std::move(batched.plan);
        m.owned=batched.owned_bytes;
        m.observed=batched.peak_bytes;
        if (std::max(m.owned,m.observed)>device.budget) throw BudgetError("P-1 batch exceeds measured VRAM budget");
        m.steps=batched.steps;
        m.ms=std::move(batched.times_ms);
        return m;
    }
    Pm1Sample::References* references=nullptr;
    const auto probe_lane=[&](Plan& plan,const Pm1Probe& probe,unsigned lane) {
        if (is_prpll_type(options.type_pm1)) {
            auto* check=references && lane<references->size() ? &(*references)[lane] : nullptr;
            return pm1_prpll_probe(device.index,p,probe_options,plan,probe,lane,check);
        }
        if (options.type_pm1==pm1_goldilocks_m61)
            return pm1_crt_probe(device.index,p,probe_options,plan,probe,lane==0);
        return pm1_probe_lane(device.index,p,options,plan,probe,lane==0);
    };
    const auto dry=probe_lane(m.plan,{},0);
    if (is_prpll_type(options.type_pm1)) {
        references=&sample.checks.at(std::max(1u,m.plan.window)-1);
        constexpr size_t budget = (64u<<20)/pm1_max_graph_bits;
        const auto count=std::min<size_t>(batch,budget/(((p+31)/32)*sizeof(uint32_t)));
        if (references->size()<count) references->resize(count);
    }
    if (dry.owned_bytes>device.budget/batch) throw BudgetError("P-1 batch exceeds VRAM budget");
    size_t initial_free,total;
    CK(cudaMemGetInfo(&initial_free,&total));
    Pm1TimingGroup group(batch);
    std::vector<std::future<Run>> lanes;
    try {
        for (unsigned lane=0;lane<batch;++lane) {
            lanes.push_back(std::async(std::launch::async,[&,lane] {
                try {
                    Plan plan;
                    return probe_lane(plan,[&](auto stream,const auto& step) {
                        group.measure(lane,stream,step,std::max(1u,plan.window),repeats,target_ms,initial_free,
                                      sample.bits,options.type_pm1==prpll_323161 ? sample.chunk : UINT_MAX);
                    },lane);
                } catch (...) { group.cancel(std::current_exception()); throw; }
            }));
        }
        for (auto& lane:lanes) m.owned+=lane.get().owned_bytes;
    } catch (...) { group.cancel(std::current_exception()); throw; }
    m.observed=group.peak_bytes;
    if (std::max(m.owned,m.observed)>device.budget) throw BudgetError("P-1 batch exceeds measured VRAM budget");
    m.steps=group.steps;
    m.ms=std::move(group.times);
    return m;
}

Pm1Sample pm1_sample_bits(mpz_srcptr lcm,unsigned p) {
    ecm_edwards::Integer exponent;
    mpz_mul_ui(exponent.v,lcm,2ul*p);
    const auto count=mpz_sizeinbase(exponent.v,2)-1;
    std::vector<uint8_t> bits(std::min<size_t>(count,512));
    for (size_t i=0;i<bits.size();++i) {
        const auto bit=count-1-uint64_t(i)*count/bits.size();
        bits[i]=uint8_t((mpz_getlimbn(exponent.v,mp_size_t(bit/GMP_NUMB_BITS))>>(bit%GMP_NUMB_BITS))&1);
    }
    return {std::move(bits),pm1_detail::chunk_length(count+1)};
}

bool tune_pm1_local(const ecm_stage1::Stage1Options& task,uint64_t b1,const ecm_stage1::NttTuneGrid& grid,
                    bool exhaustive,double deadline,const Device& device,mpz_srcptr lcm,const TuneSize& entry) {
    using ecm_stage2::tune::uint;
    using ecm_stage2::tune::real;
    const auto base=pm1_options(task.execution.ntt);
    auto db=grid.force ? pt::Profile{} : load(base.tune_file);
    const auto identity=Fields{{"uuid_hex",pt::quoted(device.uuid)}};
    const auto id=db.condition(identity);
    const auto shape=std::find_if(entry.shapes.begin(),entry.shapes.end(),[](const auto& c){return bool(c);});
    if (shape==entry.shapes.end()) return false;
    const auto p=entry.reference_bits;
    auto bits=pm1_sample_bits(lcm,p);
    auto options=shape->value().options;
    options.window=base.window<0 ? 1 : base.window;
    Plan plan;
    const auto dry=pm1_probe_lane(device.index,p,options,plan,{});
    const unsigned cap=unsigned(std::min<size_t>({base.max_batch,grid.batch.last,device.budget/dry.owned_bytes}));
    std::map<unsigned,BatchRate> rates;
    std::set<unsigned> failed;
    const unsigned wave = ntt_wave_unit(device, options, plan.length, true);
    std::set<unsigned> anchors = ecm_stage1::build_wave_batch_anchors(
        grid.batch.first, cap, wave, exhaustive || grid.batch_explicit);
    ecm_log_accent(EcmLogAccent::Subtitle,"pm1_stage1_plan: p=%u B1=%llu length=%u capacity=%u wave=%u\n",
                   p,(unsigned long long)b1,plan.length,cap,wave);
    if (anchors.empty()) return false;
    // Keep this search's cache independent of the peak retained on disk
    // for a different reference workload with the same execution plan.
    db.pm1_stage1.erase(std::remove_if(db.pm1_stage1.begin(),db.pm1_stage1.end(),[&](const Fields& row) {
        return pt::optional_uint(row,"pm1_type",1)==base.type_pm1 && uint(row,"length")==plan.length &&
            (uint(row,"b1")!=b1 || uint(row,"reference_bits")!=p ||
                                                   uint(row,"peak_bytes")>device.budget);
    }),db.pm1_stage1.end());
    enum class Round { Graph, Coarse, Fine, Recheck };
    unsigned last_batch=0, measured_count=0, reused_count=0;
    Round last_round=Round::Graph;
    std::map<unsigned,Score> fine_scores;
    std::map<unsigned,Stage1NttOptions> cached_fine;
    std::ostringstream search;
    const bool fixed_layout=base.profile || base.tile || base.outer_max || base.window>=0 ||
                            base.warp_tail>=0 || base.bpw || !base.tight_weighted_bound;
    search << (fixed_layout ? "pm1-fixed/1/" : "pm1-layout-1/") << base.profile << '/' << base.tile << '/' << base.outer_max << '/'
           << base.window << '/' << base.warp_tail << '/' << base.bpw << '/' << base.tight_weighted_bound;
    const auto scope=search.str();
    const auto enough=[&](const Fields& row,unsigned phase,unsigned repeats) {
        if (phase==2 && uint(row,"sample_phase")!=2) return false;
        const auto coverage=pt::group_coverage(row);
        return std::any_of(coverage.begin(),coverage.end(),[&](const auto& tested) {
            return tested.first.first==phase && tested.first.second>=repeats && tested.second>=grid.group_ms;
        });
    };
    const auto sample=[&](unsigned batch,const Stage1NttOptions& candidate,Round round) -> Score {
        if (ecm_stage1_stop_requested() || (deadline && now_s()>=deadline)) throw TimeLimit{};
        const unsigned phase=(round==Round::Graph || round==Round::Coarse) ? 1 : 2;
        const unsigned repeats=phase==1 ? grid.coarse_repeats : grid.fine_repeats;
        Plan expected;
        const auto lane=pm1_probe_lane(device.index,p,candidate,expected,{});
        if (round!=Round::Recheck) for (const auto& row:db.pm1_stage1) {
            if (pt::optional_uint(row,"pm1_type",1)!=base.type_pm1 || uint(row,"condition")!=id || uint(row,"batch")!=batch ||
                uint(row,"max_exp")!=expected.max_exp || uint(row,"ntt_memory_bytes")!=batch*lane.owned_bytes ||
                uint(row,"peak_bytes")>device.budget || !same_dispatch(row,expected,true)) continue;
            if (!enough(row,phase,repeats)) continue;
            ++reused_count;
            if (round==Round::Fine) cached_fine.emplace(batch,candidate);
            return {batch,expected,real(row,"iter_per_s")};
        }
        if (batch!=last_batch || round!=last_round) {
            const char* label=round==Round::Graph ? "graph" : round==Round::Coarse ? "coarse" :
                              round==Round::Fine ? "fine" : "recheck";
            ecm_log_accent(EcmLogAccent::Subtitle,"pm1_stage1_round: length=%u batch=%u phase=%s\n",
                           plan.length,batch,label);
            table_header(task.execution.ntt_diagnostics);
            last_batch=batch;
            last_round=round;
        }
        const auto measure = [&] { return measure_pm1(device,p,candidate,batch,repeats,grid.group_ms,bits); };
        auto m=measure();
        if (phase == 2)
            measured_count += ecm_stage1::stabilize_ntt_sample(m,batch,base.batch_policy,
                {repeats,pt::deviation(m.ms)/m.group_ms()},measure,
                [](const Measurement& run) { return run.throughput()*run.steps; },
                [&] { return ecm_stage1_stop_requested() || (deadline && now_s() >= deadline); });
        if (round==Round::Fine) cached_fine.erase(batch);
        ++measured_count;
        print_measurement(m,task.execution.ntt_diagnostics,"");
        const double rate=m.throughput()*m.steps;
        auto row=encode(m,m.steps);
        row.erase("naf_memory_bytes");
        row["condition"]=std::to_string(id);
        if (base.type_pm1==0) row["pm1_type"]="0";
        row["reference_bits"]=std::to_string(p);
        row["b1"]=std::to_string(b1);
        row["sample_phase"]=std::to_string(phase);
        row["sample_target_ms"]=std::to_string(grid.group_ms);
        row["timed_steps"]=std::to_string(m.steps);
        row["median_ms"]=pt::numeric(m.time());
        row["stddev_seconds"]=pt::numeric(pt::deviation(m.ms)/1000);
        double previous=0;
        const auto& local=db.update_pm1(std::move(row),&previous);
        if (previous>0 && round==Round::Recheck) {
            const bool accepted=rate==real(local,"iter_per_s") && uint(local,"peak_bytes")==std::max(m.owned,m.observed);
            const char* status=accepted ? (rate>previous ? "updated" : "retained") : "kept";
            ecm_log_accent(accepted ? EcmLogAccent::Improved : EcmLogAccent::Retained,
                           "pm1_stage1_recheck: length=%u batch=%u %.9g vs %.9g (old)  %s, status=%s\n",
                           plan.length,batch,rate,previous,throughput_change(rate,previous).c_str(),status);
        }
        return {batch,m.plan,round==Round::Fine ? real(local,"iter_per_s") : rate};
    };
    const auto fits=[&](const auto& run) {
        try { run(); return true; }
        catch (const BudgetError&) { return false; }
        catch (const std::runtime_error& error) {
            if (std::string_view(error.what())!=cudaGetErrorString(cudaErrorMemoryAllocation)) throw;
            return false;
        }
    };
    const auto probe_batch=*anchors.begin();
    const bool auto_graph=base.window<0;
    const bool rescan_graph=auto_graph && plan.length>=pm1_grouped_graph_min_length;
    const bool scan_tile=!base.profile && ((!base.tile && plan.tile>=5) ||
                         (!base.outer_max && tile_log(plan.length)>plan.tile));
    for (const auto& row:db.pm1_stage1) {
        const auto batch=unsigned(uint(row,"batch"));
        if (pt::optional_uint(row,"pm1_type",1)!=base.type_pm1 || uint(row,"condition")!=id || uint(row,"length")!=plan.length ||
            batch<probe_batch || batch>cap || uint(row,"graph_bits")>pm1_max_graph_bits ||
            !row.count("batch_scope") || pt::text(row,"batch_scope")!=scope ||
            !enough(row,2,grid.fine_repeats)) continue;
        const auto cached=decode(row,shape->value().shape,p,batch,base);
        if (!cached) continue;
        fits([&] {
            Plan actual;
            const auto lane=pm1_probe_lane(device.index,p,cached->options,actual,{});
            if (!same_dispatch(row,actual,true) || uint(row,"ntt_memory_bytes")!=batch*lane.owned_bytes ||
                cached->rate<=rates[batch].rate) return;
            rates[batch]={cached->rate,grid.fine_repeats};
            fine_scores.insert_or_assign(batch,Score{batch,actual,cached->rate});
            cached_fine.insert_or_assign(batch,cached->options);
        });
    }
    const bool restored=std::all_of(anchors.begin(),anchors.end(),[&](unsigned batch) {
        return fine_scores.count(batch)!=0;
    });
    if (restored) {
        options=cached_fine.at(probe_batch);
        reused_count=unsigned(fine_scores.size());
    } else {
        rates.clear();
        fine_scores.clear();
        cached_fine.clear();
    }
    if (!restored && auto_graph) {
        double best_rate=0;
        for (const int window:{0,1,2,int(pm1_max_graph_bits)}) {
            auto candidate=options;
            candidate.window=window;
            fits([&] {
                const auto score=sample(probe_batch,candidate,Round::Graph);
                if (score.rate>best_rate) { best_rate=score.rate; options.window=window; }
            });
        }
        if (!best_rate) return false;
    }
    ecm_log_accent(EcmLogAccent::Report,"pm1_stage1_graph: length=%u batch=%u graph_bits=%d mode=%s\n",
                   plan.length,probe_batch,options.window,restored ? "cached" : auto_graph ? "tuned" : "fixed");
    const auto scan=[&](unsigned batch,bool explore_layout) {
        if (!fits([&] {
            auto best=options;
            if (const auto prior=fine_scores.find(batch);prior!=fine_scores.end())
                best=fixed_plan(options,prior->second.plan);
            double rate=explore_layout ? sample(batch,best,Round::Coarse).rate : 0;
            auto compare=[&](Stage1NttOptions other) {
                const auto measured=sample(batch,other,Round::Coarse).rate;
                if (measured>rate) { rate=measured; best=other; }
            };
            if (explore_layout && !base.tile && !base.profile && plan.tile>=5) {
                auto alt=best;
                const bool wide_cubic = plan.length>=pm1_wide_cubic_min_length &&
                    ecm_stage1::stage1_ntt_radix3(plan.length);
                alt.tile=best.tile && best.tile!=plan.tile ? plan.tile : wide_cubic ? 12 : plan.tile-2;
                compare(alt);
            }
            if (explore_layout && !base.outer_max && !base.profile && tile_log(plan.length)>(best.tile ? best.tile : plan.tile)) {
                auto alt=best;
                alt.outer_max=(best.outer_max ? best.outer_max : plan.outer_max)==2 ? 4 : 2;
                compare(alt);
            }
            if (explore_layout && !fine_scores.count(batch) && ecm_stage1::stage1_ntt_radix5(plan.length)) {
                using Layout=Stage1NttOptions::MixedLayout;
                for (const auto layout:{Layout::Twiddle,Layout::Pfa,Layout::Coalesced}) {
                    if (layout==best.mixed_layout || (layout==Layout::Coalesced && best.mixed_layout==Layout::Automatic)) continue;
                    auto alt=best;
                    alt.mixed_layout=layout;
                    compare(alt);
                }
                if (p/plan.length>=radix5_limb_min_digit_bits) {
                    auto alt=best;
                    alt.fused_radix5_inverse=true;
                    compare(alt);
                }
            }
            if (explore_layout && batch!=probe_batch && rescan_graph) {
                for (const int graph:{0,1,2,int(pm1_max_graph_bits)}) {
                    if (graph==best.window) continue;
                    auto alt=best;
                    alt.window=graph;
                    compare(alt);
                }
            }
            const auto fine=sample(batch,best,Round::Fine);
            if (fine.rate>=rates[batch].rate) {
                rates[batch]={fine.rate,grid.fine_repeats};
                fine_scores.insert_or_assign(batch,fine);
            }
        }) && !fine_scores.count(batch)) failed.insert(batch);
    };
    auto fastest=[&] { return std::max_element(fine_scores.begin(),fine_scores.end(),[](const auto& a,const auto& b) {
        return a.second.rate<b.second.rate;
    }); };
    if (!restored) {
        double peak_anchor = 0;
        for (auto b:anchors) {
            scan(b,b==probe_batch);
            if (failed.count(b)) break;
            if (b==probe_batch) options=fixed_plan(options,fine_scores.at(b).plan);
            const double rate = rates.count(b) ? rates.at(b).rate : 0;
            const bool aligned_stop = (wave <= 1) ? (b >= 32) : (b >= 2 * wave && b % wave == 0);
            if (!exhaustive && !grid.batch_explicit && aligned_stop && peak_anchor>0 && rate<peak_anchor*0.90) break;
            if (wave <= 1 || b % wave == 0 || b < wave) peak_anchor = std::max(peak_anchor, rate);
        }
        if ((scan_tile || rescan_graph) && !fine_scores.empty() && fastest()->first!=probe_batch)
            scan(fastest()->first,true);
    }
    if (rates.empty()) return false;
    if (!exhaustive && !grid.batch_explicit) {
        ecm_stage1::NttBatchSearch search(wave);
        while (const auto batch = search.next(batch_rates(rates),base)) scan(batch,false);
    }
    const auto percent=grid.find_percent ? grid.find_percent : base.batch_target_percent;
    if (grid.find_percent) {
        unsigned high=recommended_batch(rates,percent), low=grid.batch.first;
        while (low<high) {
            const unsigned mid=low+(high-low)/2;
            if (!rates.count(mid) && !failed.count(mid)) scan(mid,false);
            if (!failed.count(mid) && recommended_batch(rates,percent)<=mid) high=mid;
            else low=mid+1;
        }
    }
    auto best=fastest();
    while (restored && best!=fine_scores.end() && cached_fine.count(best->first)) {
        const unsigned batch=best->first;
        if (fits([&] {
            const auto check=sample(batch,cached_fine.at(batch),Round::Recheck);
            if (check.rate>best->second.rate) best->second=check;
            rates[batch].rate=best->second.rate;
        })) break;
        rates.erase(batch);
        fine_scores.erase(best);
        best=fastest();
    }
    if (best==fine_scores.end()) return false;
    if (!base.tune_file.empty()) {
        const auto path=std::filesystem::path(base.tune_file);
        ecm_io::TuneFileWriter writer(path);
        auto latest=load(path,&writer);
        const auto condition=std::to_string(latest.condition(identity));
        for (const auto& [batch,score]:fine_scores) {
            const auto winner=std::find_if(db.pm1_stage1.begin(),db.pm1_stage1.end(),[&](const Fields& row) {
                return pt::optional_uint(row,"pm1_type",1)==base.type_pm1 && uint(row,"condition")==id && uint(row,"batch")==batch &&
                       uint(row,"b1")==b1 && uint(row,"reference_bits")==p && pt::tested_fine(row) &&
                       real(row,"iter_per_s")==score.rate && same_dispatch(row,score.plan,true);
            });
            if (winner==db.pm1_stage1.end()) continue;
            auto row=*winner;
            row["condition"]=condition;
            row["batch_scope"]=pt::quoted(scope);
            latest.update_pm1(std::move(row));
        }
        writer.write(latest.production_bytes(true));
    }
    const auto selected=recommended_batch(rates,percent);
    ecm_log_accent(EcmLogAccent::Report,
                   "pm1_stage1_length_done: p=%u length=%u phase=fine batch=%u graph=%u iter_per_s=%.9g\n",
                   p,plan.length,best->first,best->second.plan.window,best->second.rate);
    std::map<BatchRole,Score> roles{{Capacity,fine_scores.rbegin()->second},{Fastest,best->second},
                                   {Economical,fine_scores.at(selected)}};
    if (fine_scores.count(1)) roles.emplace(Single,fine_scores.at(1));
    report_batch_rows(roles,percent,"",task.execution.ntt_diagnostics);
    auto settings=base;
    settings.batch_target_percent=percent;
    auto measured_rates=batch_rates(rates);
    for (const auto& row:db.pm1_stage1) {
        const auto batch=unsigned(uint(row,"batch"));
        if (!fine_scores.count(batch) || real(row,"iter_per_s")!=fine_scores.at(batch).rate ||
            !same_dispatch(row,fine_scores.at(batch).plan,true) || uint(row,"condition")!=id) continue;
        measured_rates.timings[batch]={unsigned(uint(row,"repeats")),row.count("stddev_seconds") ?
            real(row,"stddev_seconds")*1000/real(row,"median_ms") : -1};
    }
    report_policy(p,0,measured_rates,settings);
    ecm_log_accent(EcmLogAccent::Report,"pm1_stage1_tune: length=%u target=%u%% batch=%u measured=%u reused=%u\n",
                   plan.length,percent,selected,measured_count,reused_count);
    ecm_ts_fprintf(stdout,"============================================================\n");
    return true;
}

struct Pm1ScreenCandidate {
    Stage1NttOptions options;
    std::optional<TuneSize> local;
    double rate=0;
};

void check_pm1_tune_time(double deadline) {
    if (ecm_stage1_stop_requested() || (deadline && now_s()>=deadline)) throw TimeLimit{};
}

constexpr auto prpll_use_benchmark = "prpll-native-use-v3";

struct PrpllUseTiming {
    double rate;
    double ms;
};

PrpllUseTiming prpll_use_timing(const Measurement& sample) {
    return {sample.throughput()*sample.steps,sample.group_ms()};
}

template<class Current, class Measure>
void tune_prpll_uses(const Device& device,unsigned p,double deadline,const Stage1NttOptions& runtime,PrpllPlanKind kind,
                     Current current,Measure measure) {
    const bool edwards = kind == PrpllPlanKind::Edwards;
    const auto type = prpll_plan_type(runtime,kind);
    const bool fused_carry = !edwards && (runtime.window>1 ||
        (type==prpll_323161 && runtime.window==1));
    std::map<std::string,std::optional<PrpllUseTiming>> measurements;
    bool measured=false;
    const auto scan=[&](const PrpllUseAxis& axis) {
        check_pm1_tune_time(deadline);
        const auto& [key,label,place,values,paired_key,paired_values]=axis;
        const auto [base,timing]=current();
        const int packed=prpll_use_value(base,key).value_or(0);
        const int paired_packed=paired_key ? prpll_use_value(base,paired_key).value_or(0) : 0;
        const auto option_name=[&](int value,int paired_value) {
            auto name=std::string(label)+(place ? "" : "=")+std::to_string(value);
            if (paired_key) name+='/'+std::to_string(paired_value);
            return name;
        };
        const auto replace=[&](int setting,int value) { return place ? setting+(value-setting/place%10)*place : value; };
        const auto digit=[&](int setting) { return place ? setting/place%10 : setting; };
        ecm_log_accent(EcmLogAccent::Subtitle,
                       "prpll_use_scan: axis=%s key=%s graph=%d l2=%u baseline_iter_per_s=%.3f use=\"%s\"\n",
                       label,key,runtime.window,unsigned(runtime.prpll_l2),timing.rate,base.c_str());
        use_table_header("Compiled value");
        for (size_t i=0; i<values.size(); ++i) {
            const int value=values[i];
            const int paired_value=paired_key ? paired_values[i] : 0;
            const int encoded=replace(packed,value);
            auto candidate=prpll_set_use(base,key,encoded);
            auto compiled=std::string(key)+'='+std::to_string(encoded);
            if (paired_key) {
                const int paired_encoded=replace(paired_packed,paired_value);
                candidate=prpll_set_use(candidate,paired_key,paired_encoded);
                compiled+=' '+std::string(paired_key)+'='+std::to_string(paired_encoded);
            }
            const auto found=measurements.find(candidate);
            const bool reused=candidate==base || found!=measurements.end();
            const auto tested=candidate==base ? std::optional{timing}
                : found!=measurements.end() ? found->second : measure(candidate);
            if (!reused) measurements.emplace(std::move(candidate),tested);
            const auto option=option_name(value,paired_value);
            if (tested) {
                use_table_row(option.c_str(),tested->rate,tested->ms,reused ? "reused" : "measured",compiled);
                measured |= !reused;
            } else {
                use_table_row(option.c_str(),0,0,"skipped",compiled);
            }
        }
        const auto [winner,result]=current();
        const auto encoded=prpll_use_value(winner,key);
        const auto second=paired_key ? prpll_use_value(winner,paired_key) : std::optional<int>{};
        const auto option=encoded || second ? option_name(digit(encoded.value_or(0)),digit(second.value_or(0))) : "default";
        ecm_log_accent(EcmLogAccent::Report,"prpll_use_best: axis=%s option=%s iter_per_s=%.3f use=\"%s\"\n",
                       label,option.c_str(),result.rate,winner.c_str());
    };
    for (const auto& axis:prpll_use_axes(type,runtime.prpll_fft,fused_carry)) scan(axis);
    check_pm1_tune_time(deadline);
    auto settled=runtime;
    settled.prpll_uses=current().first;
    const auto swizzle=prpll_lds_swizzle_axes(device.index,{settled.prpll_fft,settled.prpll_uses});
    if (swizzle & 1) scan({"LDSSWIZ_W","LDSSWIZ_W",0,{0,1}});
    if (swizzle & 2) scan({"LDSSWIZ_H","LDSSWIZ_H",0,{0,1}});
    settled.prpll_uses=current().first;
    const bool edwards_fused = edwards && type==prpll_3161;
    for (const auto& axis:prpll_register_axes(device.index,p,settled,fused_carry || edwards_fused,kind)) scan(axis);
    if (!measured) throw std::runtime_error("no native PRPLL -use variant passed tuning");
}

bool tune_pm1_prpll(const Device& device,unsigned p,uint64_t b1,const ecm_stage1::NttTuneGrid& grid,
                    double deadline,Pm1Sample& bits,const Pm1ScreenCandidate& screen,
                    bool diagnostics,bool exhaustive) {
    using ecm_stage2::tune::uint;
    constexpr auto batch_benchmark = "prpll-native-batch-v1";
    const auto& configured=screen.options;
    auto anchor=configured;
    std::map<unsigned,PrpllRecipe> recipes;
    if (!grid.force && !configured.tune_file.empty()) {
        const auto db=load(configured.tune_file);
        for (const auto& row:db.pm1_stage1) {
            if (pt::optional_uint(row,"pm1_type",1)!=configured.type_pm1 || uint(row,"reference_bits")!=p ||
                uint(row,"length")!=configured.length || uint(row,"b1")!=b1 ||
                (configured.window>=0 && uint(row,"graph_bits")!=unsigned(configured.window))) continue;
            const auto& condition=db.conditions.at(uint(row,"condition"));
            const auto benchmark=row.count("benchmark_kind") ? pt::text(row,"benchmark_kind") : "";
            if (!pt::device_matches(condition,device.uuid) ||
                (benchmark!=batch_benchmark && benchmark!=prpll_use_benchmark)) continue;
            const auto fft=pt::text(row,"fft");
            if (!prpll_recipe_accepts(configured.type_pm1,p,fft,configured.bpw)) continue;
            const auto batch=unsigned(uint(row,"batch"));
            recipes.emplace(batch,PrpllRecipe{fft,row.count("prpll_uses") ? pt::text(row,"prpll_uses") : ""});
        }
    }
    const bool reuse=!recipes.empty();
    if (reuse)
        ecm_log_accent(EcmLogAccent::Subtitle,"pm1_stage1_prpll_recheck: p=%u type=%u recipes=%zu b1=%llu\n",
                      p,anchor.type_pm1,recipes.size(),static_cast<unsigned long long>(b1));
    // Rechecks may mix memory footprints. measure_pm1 checks the actual
    // plan against the budget before launching any lanes.
    auto cap=std::min(configured.max_batch,grid.batch.last);
    if (!reuse) {
        const auto initial=pm1_prpll_plan(device.index,p,anchor);
        cap=unsigned(std::min<size_t>(cap,device.budget/initial.buffer_bytes));
    }
    struct Sample {
        Stage1NttOptions options;
        Measurement measurement;
        double rate() const { return prpll_use_timing(measurement).rate; }
    };
    std::map<unsigned,Sample> samples;
    const auto sample = [&](unsigned batch,const Stage1NttOptions& candidate,bool report_runtime) -> std::optional<PrpllUseTiming> {
        check_pm1_tune_time(deadline);
        try {
            const auto measure = [&] { return measure_pm1(device,p,candidate,batch,grid.fine_repeats,grid.group_ms,bits); };
            auto measurement=measure();
            ecm_stage1::stabilize_ntt_sample(measurement,batch,configured.batch_policy,
                {grid.fine_repeats,pt::deviation(measurement.ms)/measurement.group_ms()},measure,
                [](const Measurement& run) { return prpll_use_timing(run).rate; },
                [&] { return ecm_stage1_stop_requested() || (deadline && now_s() >= deadline); });
            const auto timing=prpll_use_timing(measurement);
            if (report_runtime) ecm_ts_fprintf(stdout,
                "  Batch %u Graph %d L2 %u %12.3f iter/s %9.3f ms\n",
                batch,candidate.window,unsigned(candidate.prpll_l2),timing.rate,timing.ms);
            if (diagnostics) print_measurement(measurement,true,"");
            const auto old=samples.find(batch);
            if (old==samples.end() || timing.rate>old->second.rate())
                samples.insert_or_assign(batch,Sample{candidate,std::move(measurement)});
            return timing;
        } catch (const std::exception& error) {
            ecm_ts_fprintf(stderr,"pm1_stage1_prpll_skip: p=%u type=%u fft=%s batch=%u graph=%d l2=%u use=\"%s\" (%s)\n",
                           p,candidate.type_pm1,candidate.prpll_fft.c_str(),batch,candidate.window,unsigned(candidate.prpll_l2),
                           candidate.prpll_uses.c_str(),error.what());
            return {};
        }
    };
    const auto scan_runtime = [&](unsigned batch,const Stage1NttOptions& recipe,bool final) {
        ecm_log_accent(EcmLogAccent::Subtitle,"pm1_stage1_prpll_graph_scan: p=%u type=%u fft=%s batch=%u phase=%s use=\"%s\"\n",
                       p,recipe.type_pm1,recipe.prpll_fft.c_str(),batch,final ? "final" : "initial",recipe.prpll_uses.c_str());
        const auto windows=configured.window>=0 ? std::vector<int>{configured.window}
            : std::vector<int>{0,1,2,int(pm1_max_graph_bits)};
        for (const int window:windows) {
            for (const bool l2:{false,true}) {
                if ((!window && l2) || (final && window==recipe.window && l2==recipe.prpll_l2)) continue;
                auto candidate=recipe;
                candidate.window=window;
                candidate.prpll_l2=l2;
                sample(batch,candidate,true);
            }
        }
    };
    const auto percent=grid.find_percent ? grid.find_percent : configured.batch_target_percent;
    auto settings=configured;
    settings.batch_target_percent=percent;
    const auto measured_rates=[&] {
        NttBatchRates rates;
        for (const auto& [batch,entry]:samples)
            rates.add(batch,entry.rate(),{unsigned(entry.measurement.ms.size()),
                      pt::deviation(entry.measurement.ms)/entry.measurement.group_ms()});
        return rates;
    };
    const auto choose=[&] {
        const auto choice=choose_ntt_batch(measured_rates(),settings);
        return choice.rate ? choice.batch : samples.begin()->first;
    };

    const bool every_batch=grid.batch_explicit || exhaustive;
    double peak=0;
    // Include the intermediate widths around the Ada saturation point before
    // expanding to larger batches. Explicit ranges are always measured in full.
    for (unsigned batch=grid.batch.first;batch<=cap;) {
        if (reuse) {
            // Preserve each batch's own FFT and compiled options. Only missing
            // batches borrow the closest recipe, preferring the smaller on ties.
            auto source=recipes.lower_bound(batch);
            if (source==recipes.end() || (source!=recipes.begin() &&
                batch-std::prev(source)->first<=source->first-batch)) --source;
            auto candidate=configured;
            candidate.prpll_fft=source->second.fft;
            candidate.prpll_uses=source->second.uses;
            ecm_ts_fprintf(stdout,"pm1_stage1_recipe: batch=%u source_batch=%u\n",batch,source->first);
            scan_runtime(batch,candidate,false);
            if (!samples.count(batch) && (candidate.prpll_fft!=configured.prpll_fft ||
                                         candidate.prpll_uses!=configured.prpll_uses))
                scan_runtime(batch,configured,false);
        } else scan_runtime(batch,anchor,false);
        const auto measured=samples.find(batch);
        if (measured==samples.end()) {
            if (!every_batch) break;
        } else {
            const auto rate=measured->second.rate();
            if (!every_batch && batch>=4 && rate<peak*.95) break;
            peak=std::max(peak,rate);
        }
        if (batch==cap) break;
        const bool dense=every_batch || batch<4 || (configured.type_pm1==prpll_323161 && batch<6);
        const unsigned next=dense ? batch+1 : batch<8 ? batch+2 : batch*2;
        batch=std::min(cap,next);
    }
    if (samples.empty()) return false;

    if (!reuse) {
        const auto batch=choose();
        const auto tune_uses=[&] {
            const auto runtime=samples.at(batch).options;
            tune_prpll_uses(device,p,deadline,runtime,PrpllPlanKind::Pm1,[&] {
                const auto& current=samples.at(batch);
                return std::pair{current.options.prpll_uses,prpll_use_timing(current.measurement)};
            },[&](std::string uses) {
                auto candidate=runtime;
                candidate.prpll_uses=std::move(uses);
                return sample(batch,candidate,false);
            });
            const auto winner=samples.at(batch).options;
            scan_runtime(batch,winner,true);
        };
        const int fused_min=configured.type_pm1==prpll_323161 ? 1 : 2;
        const bool started_fused=samples.at(batch).options.window>=fused_min;
        tune_uses();
        if (!started_fused && samples.at(batch).options.window>=fused_min) tune_uses();
        const auto settled=samples.at(batch).options;
        if (settled.prpll_uses!=anchor.prpll_uses) {
            for (const auto& [other,entry]:samples)
                if (other!=batch) scan_runtime(other,settled,false);
        }
        anchor=settled;
    }

    if (!every_batch) {
        ecm_stage1::NttBatchSearch search;
        while (const auto batch = search.next(measured_rates(),settings)) scan_runtime(batch,anchor,false);
    }
    if (grid.find_percent && !every_batch) {
        auto target_settings=settings;
        target_settings.batch_policy={};
        unsigned lower=grid.batch.first, upper=choose_ntt_batch(measured_rates(),target_settings).batch;
        while (lower<upper) {
            const unsigned middle=lower+(upper-lower)/2;
            if (!samples.count(middle)) scan_runtime(middle,anchor,false);
            if (samples.count(middle) && choose_ntt_batch(measured_rates(),target_settings).batch<=middle) upper=middle;
            else lower=middle+1;
        }
    }
    if (!configured.tune_file.empty()) {
        const auto path=std::filesystem::path(configured.tune_file);
        ecm_io::TuneFileWriter writer(path);
        auto db=load(path,&writer);
        const auto id=db.condition({{"uuid_hex",pt::quoted(device.uuid)}});
        for (const auto& [batch,entry]:samples) {
            const auto& options=entry.options;
            const auto& measurement=entry.measurement;
            const auto plan=pm1_prpll_plan(device.index,p,options);
            Fields row{{"condition",std::to_string(id)},{"pm1_type",std::to_string(options.type_pm1)},
                       {"ntt_type",pt::quoted(pt::weighted_ntt_type)},{"length",std::to_string(plan.length)},
                       {"max_exp",std::to_string(plan.max_exp)},{"reference_bits",std::to_string(p)},
                       {"batch",std::to_string(batch)},{"b1",std::to_string(b1)},{"prpll_build_kernel",pt::quoted(plan.id)},
                       {"graph_bits",std::to_string(measurement.plan.window)},{"l2_persist",options.prpll_l2 ? "1" : "0"},
                       {"iter_per_s",pt::numeric(entry.rate())},{"peak_bytes",std::to_string(std::max(measurement.owned,measurement.observed))},
                       {"ntt_memory_bytes",std::to_string(measurement.owned)},{"timed_steps",std::to_string(measurement.steps)},
                       {"median_ms",pt::numeric(measurement.time())},{"sample_target_ms",std::to_string(grid.group_ms)},
                       {"repeats",std::to_string(measurement.ms.size())},{"fft",pt::quoted(plan.fft)},
                       {"prpll_uses",pt::quoted(plan.uses)},{"benchmark_kind",pt::quoted(batch_benchmark)}};
            pt::stamp_provenance(row);
            db.update_pm1(std::move(row));
        }
        writer.write(db.production_bytes(true));
    }
    report_policy(p,0,measured_rates(),settings);
    const auto batch=choose();
    const auto& entry=samples.at(batch);
    const auto& options=entry.options;
    const auto selected=pm1_prpll_plan(device.index,p,options);
    ecm_log_accent(EcmLogAccent::Report,
                   "pm1_stage1_length_done: p=%u length=%u phase=fine batch=%u graph=%u iter_per_s=%.9g type=%u plan=%s l2=%u fft=%s use=\"%s\"\n",
                   p,selected.length,batch,entry.measurement.plan.window,entry.rate(),options.type_pm1,selected.id.c_str(),
                   unsigned(options.prpll_l2),selected.fft.c_str(),selected.uses.c_str());
    return true;
}

bool tune_pm1_crt(const Device& device, unsigned p, uint64_t b1, const ecm_stage1::NttTuneGrid& grid,
                  double deadline, Pm1Sample& bits, const Pm1ScreenCandidate& screen,
                  bool diagnostics, bool exhaustive) {
    using ecm_stage2::tune::uint;
    using ecm_stage2::tune::real;
    const auto base = screen.options;
    const unsigned type = base.type_pm1;
    const bool crt32 = is_pm1_crt32_type(type);
    Plan plan;
    const auto dry = crt32 ? pm1_crt32_probe(device.index, p, base, plan, {})
                           : pm1_crt_probe(device.index, p, base, plan, {});
    const unsigned cap = unsigned(std::min<size_t>({base.max_batch, grid.batch.last,
                                                    dry.owned_bytes ? device.budget / dry.owned_bytes : size_t(base.max_batch)}));
    std::map<unsigned, BatchRate> rates;
    std::map<unsigned, Score> fine_scores;
    std::set<unsigned> failed;
    const unsigned wave = ntt_wave_unit(device, base, plan.length, true);
    std::set<unsigned> anchors = ecm_stage1::build_wave_batch_anchors(
        grid.batch.first, cap, wave, exhaustive || grid.batch_explicit);
    ecm_log_accent(EcmLogAccent::Subtitle, "pm1_stage1_plan: p=%u B1=%llu type=%u length=%u capacity=%u wave=%u\n",
                   p, (unsigned long long)b1, type, plan.length, cap, wave);
    if (anchors.empty()) return false;

    auto db = grid.force ? pt::Profile{} : load(base.tune_file);
    const auto identity = Fields{{"uuid_hex", pt::quoted(device.uuid)}};
    const auto id = db.condition(identity);
    unsigned measured_count = 0;

    auto options = base;
    const auto sample = [&](unsigned batch, const Stage1NttOptions& candidate, unsigned phase) -> Score {
        check_pm1_tune_time(deadline);
        const unsigned repeats = phase == 1 ? grid.coarse_repeats : grid.fine_repeats;
        const char* label = phase == 1 ? "coarse" : "fine";
        ecm_log_accent(EcmLogAccent::Subtitle, "pm1_stage1_round: length=%u batch=%u phase=%s\n",
                       plan.length, batch, label);
        table_header(diagnostics);
        const auto measure = [&] { return measure_pm1(device, p, candidate, batch, repeats, grid.group_ms, bits); };
        auto m = measure();
        if (phase == 2)
            measured_count += ecm_stage1::stabilize_ntt_sample(m, batch, base.batch_policy,
                {repeats, pt::deviation(m.ms) / m.group_ms()}, measure,
                [](const Measurement& run) { return run.throughput() * run.steps; },
                [&] { return ecm_stage1_stop_requested() || (deadline && now_s() >= deadline); });
        ++measured_count;
        print_measurement(m, diagnostics, "");
        const double rate = m.throughput() * m.steps;
        auto row = encode(m, m.steps);
        row.erase("naf_memory_bytes");
        row["condition"] = std::to_string(id);
        row["pm1_type"] = std::to_string(type);
        row["ntt_type"] = pt::quoted(type == 20 ? pt::crt20_ntt_type :
                                     type == 21 ? pt::crt21_ntt_type : pt::weighted_ntt_type);
        row["reference_bits"] = std::to_string(p);
        row["b1"] = std::to_string(b1);
        row["sample_phase"] = std::to_string(phase);
        row["sample_target_ms"] = std::to_string(grid.group_ms);
        row["timed_steps"] = std::to_string(m.steps);
        row["median_ms"] = pt::numeric(m.time());
        row["stddev_seconds"] = pt::numeric(pt::deviation(m.ms) / 1000);
        const auto& local = db.update_pm1(std::move(row));
        return {batch, m.plan, phase == 2 ? real(local, "iter_per_s") : rate};
    };
    const auto fits = [&](const auto& run) {
        try { run(); return true; }
        catch (const BudgetError&) { return false; }
        catch (const std::runtime_error& error) {
            if (std::string_view(error.what()) != cudaGetErrorString(cudaErrorMemoryAllocation)) throw;
            return false;
        }
    };
    const auto probe_batch = *anchors.begin();
    if (!crt32 && base.window < 0) {
        double best_rate = 0;
        for (const int w : {0, 1, 2, int(pm1_max_graph_bits)}) {
            auto candidate = options;
            candidate.window = w;
            fits([&] {
                const auto s = sample(probe_batch, candidate, 1);
                if (s.rate > best_rate) { best_rate = s.rate; options.window = w; }
            });
        }
        if (!best_rate) return false;
    }
    const auto scan = [&](unsigned batch) {
        if (!fits([&] {
            const auto fine = sample(batch, options, 2);
            if (fine.rate >= rates[batch].rate) {
                rates[batch] = {fine.rate, grid.fine_repeats};
                fine_scores.insert_or_assign(batch, fine);
            }
        }) && !fine_scores.count(batch)) failed.insert(batch);
    };
    double peak_anchor = 0;
    for (auto b : anchors) {
        scan(b);
        if (failed.count(b)) break;
        const double rate = rates.count(b) ? rates.at(b).rate : 0;
        const bool aligned_stop = (wave <= 1) ? (b >= 32) : (b >= 2 * wave && b % wave == 0);
        if (!exhaustive && !grid.batch_explicit && aligned_stop && peak_anchor > 0 && rate < peak_anchor * 0.90) break;
        if (wave <= 1 || b % wave == 0 || b < wave) peak_anchor = std::max(peak_anchor, rate);
    }
    if (rates.empty()) return false;
    if (!exhaustive && !grid.batch_explicit) {
        ecm_stage1::NttBatchSearch search(wave);
        while (const auto batch = search.next(batch_rates(rates), base)) scan(batch);
    }
    const auto percent = grid.find_percent ? grid.find_percent : base.batch_target_percent;
    if (grid.find_percent) {
        unsigned high = recommended_batch(rates, percent), low = grid.batch.first;
        while (low < high) {
            const unsigned mid = low + (high - low) / 2;
            if (!rates.count(mid) && !failed.count(mid)) scan(mid);
            if (!failed.count(mid) && recommended_batch(rates, percent) <= mid) high = mid;
            else low = mid + 1;
        }
    }
    auto best = std::max_element(fine_scores.begin(), fine_scores.end(), [](const auto& a, const auto& b) {
        return a.second.rate < b.second.rate;
    });
    if (best == fine_scores.end()) return false;
    if (!base.tune_file.empty()) {
        const auto path = std::filesystem::path(base.tune_file);
        ecm_io::TuneFileWriter writer(path);
        auto latest = load(path, &writer);
        const auto condition = std::to_string(latest.condition(identity));
        for (const auto& [batch, score] : fine_scores) {
            const auto winner = std::find_if(db.pm1_stage1.begin(), db.pm1_stage1.end(), [&](const Fields& row) {
                return pt::optional_uint(row, "pm1_type", 1) == type && uint(row, "condition") == id &&
                       uint(row, "batch") == batch && uint(row, "length") == plan.length &&
                       uint(row, "b1") == b1 && uint(row, "reference_bits") == p &&
                       pt::optional_uint(row, "sample_phase", 2) == 2 &&
                       real(row, "iter_per_s") == score.rate;
            });
            if (winner == db.pm1_stage1.end()) continue;
            auto row = *winner;
            row["condition"] = condition;
            latest.update_pm1(std::move(row));
        }
        writer.write(latest.production_bytes(true));
    }
    const auto selected = recommended_batch(rates, percent);
    ecm_log_accent(EcmLogAccent::Report,
                   "pm1_stage1_length_done: p=%u length=%u phase=fine batch=%u graph=%u iter_per_s=%.9g type=%u\n",
                   p, plan.length, best->first, best->second.plan.window, best->second.rate, type);
    std::map<BatchRole, Score> roles{{Capacity, fine_scores.rbegin()->second}, {Fastest, best->second},
                                     {Economical, fine_scores.at(selected)}};
    if (fine_scores.count(1)) roles.emplace(Single, fine_scores.at(1));
    report_batch_rows(roles, percent, "", diagnostics);
    auto settings = base;
    settings.batch_target_percent = percent;
    report_policy(p, 0, batch_rates(rates), settings);
    ecm_log_accent(EcmLogAccent::Report, "pm1_stage1_tune: type=%u length=%u target=%u%% batch=%u measured=%u reused=0\n",
                   type, plan.length, percent, selected, measured_count);
    ecm_ts_fprintf(stdout, "============================================================\n");
    return true;
}

int tune_pm1(const ecm_stage1::Stage1Options& task,uint64_t b1,const ecm_stage1::NttTuneGrid& grid,
             bool exhaustive,unsigned seconds) {
    if (grid.naf.first) throw std::invalid_argument("P-1 tune has no NAF window");
    auto base=pm1_options(task.execution.ntt);
    if (grid.prpll_type) base.type_pm1=grid.prpll_type;
    const auto accepts_type=[&](unsigned t) {
        if (!grid.types.empty()) return grid.accepts_type(t);
        if (grid.prpll_type) return grid.prpll_type == t;
        return true;
    };
    const bool prpll_only = (!grid.types.empty() && std::all_of(grid.types.begin(), grid.types.end(), is_prpll_type))
                            || (grid.types.empty() && is_prpll_type(base.type_pm1));
    if (grid.batch.first>base.max_batch)
        throw std::invalid_argument("requested batch exceeds the effective P-1 limit (ntt_max_batch_pm1 or ntt_max_batch)");
    const auto device=device_info(task.execution.device_index,base.memory_mib);
    const auto deadline=seconds ? now_s()+seconds : 0;
    ecm_edwards::Integer lcm;
    if (!ecm_build_lcm_exponent(lcm.v,b1,1)) throw std::runtime_error("cannot build P-1 tuning exponent");

    // Compare speeds only with the same exponent and B1. Each type/length
    // has a default candidate and, for PRPLL, possibly alternate FFT shapes.
    using Group = std::vector<Pm1ScreenCandidate>;
    using Groups = std::map<std::pair<unsigned,unsigned>,Group>;
    std::map<unsigned,Groups> workloads;
    std::map<unsigned,unsigned> reference_lengths;
    if (grid.exp.first) {
        workloads[grid.exp.first];
        workloads[grid.exp.last];
    }
    auto native=base;
    native.type_pm1=base.type_pm1==0 ? 0 : 1;
    native=pm1_options(native);
    if (!prpll_only && (accepts_type(0) || accepts_type(1)) && (!grid.exp.first || grid.exp.first!=grid.exp.last)) {
        for (const auto& reference:plan_tune_lengths(native,grid,true)) {
            if (!grid.exp.contains(reference.reference_bits)) continue;
            workloads[reference.reference_bits];
            for (const auto& shape:reference.shapes) if (shape) {
                reference_lengths[reference.reference_bits]=shape->shape.length;
                break;
            }
        }
    }
    if (!prpll_only && (accepts_type(20) || accepts_type(21)) && (!grid.exp.first || grid.exp.first!=grid.exp.last)) {
        for (const unsigned crt_type : {20u, 21u}) {
            if (!accepts_type(crt_type)) continue;
            for (const unsigned len : pm1_crt32_lengths) {
                if ((base.length && base.length != len) || !grid.length.contains(len)) continue;
                const unsigned max_e = pm1_crt32_max_exp(crt_type, len, base.bpw);
                if (!max_e) continue;
                const unsigned ref_p = grid.exp.first ? std::min(max_e, grid.exp.last) : max_e;
                if (ref_p >= len && grid.exp.contains(ref_p)) {
                    auto probe_opt = base;
                    probe_opt.type_pm1 = crt_type;
                    probe_opt.length = len;
                    if (!pm1_crt32_supported_lengths(device.index, crt_type, ref_p, probe_opt).empty())
                        workloads[ref_p];
                }
            }
        }
    }
    if (!prpll_only && accepts_type(12) && !grid.exp.first) {
        for (unsigned power = 128; power <= ecm_stage1::pm1_ntt_max_length; power <<= 1) {
            for (const unsigned len : {power, power + power / 2}) {
                if ((base.length && base.length != len) || !grid.length.contains(len)) continue;
                const unsigned max_e = pm1_crt_max_exp(len, base.bpw);
                if (max_e >= 128 && grid.exp.contains(max_e)) workloads[max_e];
            }
        }
    }
    if (!grid.exp.first && (accepts_type(prpll_3161) || accepts_type(prpll_323161))) {
        for (unsigned units : ecm_stage1::prpll_units) {
            const auto length=ecm_stage1::prpll_min_length*units;
            if (!grid.length.contains(length) || (base.length && base.length!=length)) continue;
            const auto same_length=[&](const auto& reference) { return reference.second==length; };
            if (std::any_of(reference_lengths.begin(),reference_lengths.end(),same_length)) continue;
            // Use a mixed-width PRPLL workload near 22 bits per word.
            workloads[ecm_stage1::prpll_sample(length)];
        }
    }

    bool found=false;
    for (auto& [p,groups]:workloads) {
        check_pm1_tune_time(deadline);
        auto bits=pm1_sample_bits(lcm.v,p);
        if (!prpll_only && p <= ecm_stage1::pm1_ntt_max_exponent) for (const unsigned type:{0u,1u}) {
            if (!accepts_type(type)) continue;
            auto options=base;
            options.type_pm1=type;
            options=pm1_options(options);
            if (!options.length && !grid.exp.first) {
                if (const auto it=reference_lengths.find(p); it!=reference_lengths.end()) options.length=it->second;
            }
            const auto shape=candidate(p,options,true,WeightedBound::Pm1);
            if (!shape || !grid.length.contains(shape->shape.length)) continue;
            const auto length=shape->shape.length;
            TuneSize local{ecm_stage1::ntt_max_exp(length,type==1,true,true),p,{}};
            local.shapes[candidate_mode(type==1,length)]=shape;
            groups[{type,length}].push_back({shape->options,std::move(local)});
        }

        if (!prpll_only && accepts_type(pm1_goldilocks_m61) && p >= 128 && p <= ecm_stage1::pm1_ntt_max_exponent) {
            try {
                auto options = base;
                options.type_pm1 = pm1_goldilocks_m61;
                const unsigned length = pm1_crt_length(p, options);
                if (grid.length.contains(length)) {
                    options.length = length;
                    groups[{pm1_goldilocks_m61, length}].push_back({std::move(options), {}});
                }
            } catch (const std::exception&) {}
        }

        if (!prpll_only) for (const unsigned crt_type : {20u, 21u}) {
            if (!accepts_type(crt_type)) continue;
            auto options = task.execution.ntt;
            options.type_pm1 = crt_type;
            options.max_batch = options.pm1_batch_limit();
            const auto lengths = pm1_crt32_supported_lengths(device.index, crt_type, p, options);
            for (const unsigned length : lengths) {
                if (!grid.length.contains(length)) continue;
                auto cand = options;
                cand.length = length;
                groups[{crt_type, length}].push_back({std::move(cand), {}});
                if (!base.length && !grid.length.first) break;
            }
        }

        for (const unsigned type:{prpll_3161,prpll_323161}) {
            if (!accepts_type(type)) continue;
            if (prpll_only && grid.prpll_type && type!=grid.prpll_type) continue;
            std::set<unsigned> lengths;
            for (const auto& recipe:prpll_recipes(type,p,base.length,base.bpw)) {
                const auto length=prpll_recipe_length(recipe.fft);
                if (!grid.length.contains(length)) continue;
                if (!base.length && !grid.length.first && lengths.size()>=2 && !lengths.count(length)) break;
                lengths.insert(length);
                auto options=base;
                options.type_pm1=type;
                options.length=length;
                options.prpll_fft=recipe.fft;
                options.prpll_uses=recipe.uses;
                groups[{type,length}].push_back({std::move(options),{}});
            }
        }

        const auto screen_batch_for = [&](const Stage1NttOptions& opts) -> unsigned {
            if (grid.batch_explicit) return grid.batch.first;
            unsigned target = 8u;
            if (is_pm1_crt32_type(opts.type_pm1)) {
                target = std::max(8u, pm1_crt32_wave_unit(device.index));
            } else if (is_prpll_type(opts.type_pm1)) {
                target = 4u;
            } else {
                const unsigned wave = ntt_wave_unit(device, opts, opts.length, true);
                if (wave > 1) target = std::max(8u, wave);
            }
            const unsigned lim = opts.max_batch ? opts.max_batch : base.max_batch;
            return std::min({lim, grid.batch.last, std::max(grid.batch.first, target)});
        };
        const auto screen = [&](Pm1ScreenCandidate& item,const char* phase) {
            check_pm1_tune_time(deadline);
            auto options=item.options;
            if (options.window<0 && !is_pm1_crt32_type(options.type_pm1))
                options.window=int(pm1_default_window(options.length));
            try {
                unsigned try_batch = screen_batch_for(options);
                Measurement measured;
                try {
                    measured = measure_pm1(device,p,options,try_batch,grid.coarse_repeats,grid.group_ms,bits);
                } catch (const BudgetError&) {
                    if (try_batch == grid.batch.first) throw;
                    try_batch = grid.batch.first;
                    measured = measure_pm1(device,p,options,try_batch,grid.coarse_repeats,grid.group_ms,bits);
                }
                item.rate=measured.throughput()*measured.steps;
                ecm_log_accent(EcmLogAccent::Subtitle,
                    "pm1_stage1_screen: p=%u type=%u length=%u batch=%u phase=%s fft=%s plan=%s iter_per_s=%.9g actual_ms=%.3f target_ms=%u\n",
                    p,options.type_pm1,options.length,try_batch,phase,options.prpll_fft.empty() ? "-" : options.prpll_fft.c_str(),
                    options.prpll_plan.empty() ? "-" : options.prpll_plan.c_str(),item.rate,measured.group_ms(),grid.group_ms);
            } catch (const std::exception& error) {
                ecm_ts_fprintf(stderr,"pm1_stage1_screen_skip: p=%u type=%u length=%u plan=%s (%s)\n",
                               p,options.type_pm1,options.length,options.prpll_plan.c_str(),error.what());
            }
        };
        for (auto& [key,group]:groups) screen(group.front(),"default");
        std::vector<const Pm1ScreenCandidate*> ranked;
        for (auto& [key,group]:groups) {
            for (auto it=group.begin()+1;it!=group.end();++it) screen(*it,"fft");
            const auto best=std::max_element(group.begin(),group.end(),[](const auto& a,const auto& b) {return a.rate<b.rate;});
            if (best->rate>0) ranked.push_back(&*best);
        }
        std::stable_sort(ranked.begin(),ranked.end(),[](const auto* a,const auto* b) {return a->rate>b->rate;});
        const auto keep = !grid.types.empty() ? ranked.size()
            : std::min(ranked.size(), std::max<size_t>(2, (ranked.size() + 4) / 5));
        ecm_log_accent(EcmLogAccent::Report,"pm1_stage1_screen_done: p=%u eligible=%zu admitted=%zu\n",p,ranked.size(),keep);
        ranked.resize(keep);
        for (const auto* winner:ranked) {
            if (winner->local) {
                auto scoped=task;
                scoped.execution.ntt=winner->options;
                found|=tune_pm1_local(scoped,b1,grid,exhaustive,deadline,device,lcm.v,*winner->local);
            } else if (is_pm1_crt32_type(winner->options.type_pm1) || winner->options.type_pm1 == pm1_goldilocks_m61) {
                found|=tune_pm1_crt(device,p,b1,grid,deadline,bits,*winner,task.execution.ntt_diagnostics,exhaustive);
            } else {
                found|=tune_pm1_prpll(device,p,b1,grid,deadline,bits,*winner,task.execution.ntt_diagnostics,exhaustive);
            }
        }
    }
    if (!found) throw BudgetError("no P-1 NTT length or batch fits the grid and memory budget");
    return 0;
}
using EdwardsPrpllRows = std::map<unsigned,const Fields*>;

pt::Profile load_edwards_prpll_runtime(const std::string& path) {
    try { return load(path); }
    catch (const std::exception& error) {
        ecm_ts_fprintf(stderr,"Stage1 PRPLL tune read: %s\n",error.what());
        return {};
    }
}

EdwardsPrpllRows edwards_prpll_rows(const pt::Profile& db, const Device& device, unsigned p,
                                   unsigned window, const Stage1NttOptions& options,
                                   size_t naf_budget=0, bool exact=false) {
    using ecm_stage2::tune::uint;
    const auto distance=[&](const Fields& row) {
        const auto measured=uint(row,"reference_bits");
        return measured>p ? measured-p : p-measured;
    };
    EdwardsPrpllRows rows;
    for (const auto& row : db.edwards_prpll) {
        const auto& condition = db.conditions.at(uint(row,"condition"));
        const auto length=unsigned(uint(row,"length"));
        const auto batch=unsigned(uint(row,"batch"));
        if (pt::edwards_prpll_type(row)!=options.edwards_prpll_type() ||
            !pt::device_matches(condition,device.uuid) ||
            (exact && distance(row)) || (window && uint(row,"naf_window") != window) ||
            batch>options.max_batch || p>uint(row,"max_exp") ||
            (options.length && length != options.length) ||
            !prpll_recipe_accepts(options.edwards_prpll_type(),p,pt::text(row,"fft"),options.bpw) ||
            (naf_budget && pt::optional_uint(row,"naf_memory_bytes")>naf_budget) ||
            uint(row,"ntt_memory_bytes") > device.budget) continue;
        auto& best=rows[batch];
        const auto score=[&](const Fields& candidate) {
            return std::pair{distance(candidate),-ecm_stage2::tune::real(candidate,"iter_per_s")};
        };
        if (!best || score(row)<score(*best)) best=&row;
    }
    return rows;
}

NttBatchDecision edwards_prpll_batch(const EdwardsPrpllRows& rows,unsigned limit,const Stage1NttOptions& ntt) {
    NttBatchRates rates;
    for (const auto& [batch,row]:rows) {
        if (batch>limit) break;
        rates.add(batch,ecm_stage2::tune::real(*row,"iter_per_s"));
    }
    return choose_ntt_batch(rates,ntt,limit);
}

bool tune_edwards_prpll(const ecm_stage1::Stage1Options& task, uint64_t b1,
                        const ecm_stage1::NttTuneGrid& grid, double deadline, bool runtime_probe = false) {
    using namespace ecm_stage1;
    if (task.execution.selection.curve != CurveModel::Edwards)
        throw std::invalid_argument("PRPLL tune requires Edwards");
    if (grid.exp.first && grid.exp.last < prpll_short_carry_min_exponent)
        throw std::invalid_argument("FFT3161 tune exponent is below the short-carry limit");
    const auto& configured = task.execution.ntt;
    const auto type = configured.edwards_prpll_type();
    if (grid.batch.first > configured.max_batch)
        throw std::invalid_argument("requested batch exceeds [stage1] ntt_max_batch");
    const auto last_batch = std::min(grid.batch.last, configured.max_batch);
    const auto device = device_info(task.execution.device_index, configured.memory_mib);
    const auto db = load(configured.tune_file);
    std::set<unsigned> exponents;
    const auto add_exp = [&](unsigned p) {
        if (p >= prpll_short_carry_min_exponent && grid.exp.contains(p)) exponents.insert(p);
    };
    if (grid.exp.first) { add_exp(grid.exp.first); add_exp(grid.exp.last); }
    for (const auto& row : db.edwards_prpll)
        if (grid.length.contains(unsigned(ecm_stage2::tune::uint(row,"length")))) add_exp(unsigned(ecm_stage2::tune::uint(row,"reference_bits")));
    if (!grid.exp.first || grid.exp.first != grid.exp.last) {
        for (unsigned multiplier : prpll_units) {
            const unsigned length = prpll_min_length * multiplier;
            if (grid.length.contains(length) && (!configured.length || configured.length == length))
                add_exp(std::min(prpll_bounds(type, length, configured.bpw).max, prpll_sample(length)));
        }
    }
    if (exponents.empty())
        throw std::invalid_argument("no PRPLL exponent matches the requested tune range");

    TuneNafSamples samples(b1);
    const unsigned default_window = task.execution.naf_w ? unsigned(task.execution.naf_w) : 6u;
    const unsigned w = grid.naf.first ? std::clamp(default_window,grid.naf.first,grid.naf.last) : default_window;
    std::set<unsigned> windows;
    if (grid.naf.first) {
        for (unsigned window=grid.naf.first;window<=grid.naf.last;++window) windows.insert(window);
    } else {
        windows={6,7,8,w};
    }
    bool published = false;
    for (const unsigned p : exponents) {
        ecm_edwards::Integer modulus, value, gcd;
        mpz_setbit(modulus.v,p);
        mpz_sub_ui(modulus.v,modulus.v,1);
        const unsigned words = (p+31)/32;
        std::vector<uint32_t> seed(3ull*words), initial(3ull*words);
        // The order-four calibration point has a valid device dictionary over
        // every admitted target. A dense unit scales the neutral accumulator.
        seed.front()=1;
        seed[2ull*words]=2;
        std::mt19937 random(0x1f83d9abu);
        auto* unit=initial.data()+words;
        do {
            std::generate_n(unit,words,[&] { return random(); });
            if (p%32) unit[words-1]&=(1u<<(p%32))-1;
            mpz_import(value.v,words,-1,sizeof(uint32_t),0,0,unit);
            mpz_gcd(gcd.v,value.v,modulus.v);
        } while (mpz_cmp_ui(gcd.v,1)!=0);
        std::copy_n(unit,words,unit+words);

        {
            if (ecm_stage1_stop_requested()) throw Cancelled();
            if (deadline && now_s() >= deadline) throw TimeLimit();
            const size_t dict_budget=size_t(task.execution.naf_memory_mb)*ecm_edwards_memory::mb;

            std::vector<PrpllRecipe> candidates;
            std::set<std::pair<std::string,std::string>> seen;
            const auto add = [&](PrpllRecipe candidate) {
                const auto length=prpll_recipe_length(candidate.fft);
                if (!length || !grid.length.contains(length) || (configured.length && configured.length!=length)) return;
                if (seen.emplace(candidate.fft,candidate.uses).second)
                    candidates.push_back(std::move(candidate));
            };
            const auto saved=edwards_prpll_rows(db,device,p,w,configured,dict_budget,true);
            const auto* old=saved.empty() ? nullptr : saved.begin()->second;
            const bool recheck=old && !grid.force && old->count("benchmark_kind") &&
                pt::text(*old,"benchmark_kind")==prpll_use_benchmark &&
                ecm_stage2::tune::uint(*old,"b1")==b1 &&
                grid.length.contains(unsigned(ecm_stage2::tune::uint(*old,"length")));
            if (old) add({pt::text(*old,"fft"),old->count("prpll_uses") ? pt::text(*old,"prpll_uses") : ""});
            const auto add_screen_candidates = [&] {
                std::set<unsigned> lengths;
                for (auto recipe : prpll_recipes(type,p,configured.length,configured.bpw)) {
                    const auto length=prpll_recipe_length(recipe.fft);
                    if (!grid.length.contains(length)) continue;
                    if (!grid.length.first && lengths.size()>=2 && !lengths.count(length)) break;
                    lengths.insert(length);
                    add(std::move(recipe));
                    if (runtime_probe) break;
                }
            };
            struct Score {
                PrpllRecipe choice;
                Stage1NttOptions options;
                Measurement sample;
                double rate() const {return sample.throughput()*sample.steps;}
            };
            std::map<unsigned,std::vector<uint32_t>> references;
            const auto measure = [&](const PrpllRecipe& candidate,int graph,bool l2,unsigned repeats,
                                     unsigned window=0,unsigned batch=1) -> std::optional<Score> {
                if (deadline && now_s() >= deadline) throw TimeLimit();
                if (ecm_stage1_stop_requested()) throw Cancelled();
                if (!window) window=w;
                const auto& naf_sample=samples.get(window);
                const auto& block = ntt_tune::prpll_block(naf_sample.blocks);
                const auto& digits=block.digits.empty() ? naf_sample.digits : block.digits;
                const EdwardsNaf naf{window,digits,seed,dict_budget,true};
                auto options=configured;
                options.length=prpll_recipe_length(candidate.fft);
                options.window=graph;
                options.prpll_l2=l2;
                options.prpll_fft=candidate.fft;
                options.prpll_uses=candidate.uses;
                try {
                    const auto path=cache_prpll_recipe(device.index,p,candidate,options,PrpllPlanKind::Edwards);
                    options.prpll_plan=path.filename().u8string();
                } catch (const std::exception& error) {
                    ecm_ts_fprintf(stderr,"stage1_ntt_prpll_skip: p=%u fft=%s use=\"%s\" %s\n",
                                    p,candidate.fft.c_str(),candidate.uses.c_str(),error.what());
                    return {};
                }
                Measurement m;
                m.batch=batch;
                Control control;
                control.describe=[&](const Plan& plan){m.plan=plan;};
                control.poll=[](unsigned) {return Control::Action{false,ecm_stage1_stop_requested()};};
                control.sample_target_ms=grid.group_ms;
                Run run;
                const auto skipped=[&](const char* reason) {
                    ecm_ts_fprintf(stderr,"stage1_ntt_prpll_skip: p=%u naf=%u batch=%u fft=%s use=\"%s\" %s\n",
                                   p,window,batch,candidate.fft.c_str(),candidate.uses.c_str(),reason);
                };
                try {
                    run=edwards_prpll_naf(device.index,p,batch,initial,naf,options,control,repeats);
                } catch (const BudgetError& error) {
                    skipped(error.what());
                    if (batch>1) throw;
                    return {};
                } catch (const std::exception& error) {
                    skipped(error.what());
                    return {};
                }
                if (run.stopped) throw Cancelled();
                if (run.device_ms.empty() || std::any_of(run.dictionary_status.begin(),run.dictionary_status.end(),
                                                        [](auto status) {return status!=0;})) {
                    skipped("calibration dictionary rejected");
                    return {};
                }
                auto& reference=references[window];
                if (reference.empty() && batch==1) reference=std::move(run.points);
                else {
                    for (unsigned coordinate=0;coordinate<3;++coordinate) {
                        const auto* expected=reference.data()+size_t(coordinate)*words;
                        for (unsigned lane=0;lane<batch;++lane) {
                            if (std::equal(expected,expected+words,
                                           run.points.data()+(size_t(coordinate)*batch+lane)*words)) continue;
                            skipped("calibration residue mismatch");
                            return {};
                        }
                    }
                }
                m.steps=unsigned(digits.size())*run.blocks_per_sample;
                m.blocks=run.blocks_per_sample;
                m.ms=std::move(run.device_ms);
                m.owned=run.owned_bytes;
                m.naf_memory=run.dictionary_workspace_bytes+
                    std::max(run.dictionary_spectra_bytes,size_t(batch)*(1u<<(window-2))*4*options.length*sizeof(uint64_t));
                m.observed=run.observed_bytes;
                m.budget=run.budget_bytes;
                return Score{candidate,std::move(options),std::move(m)};
            };
            const auto faster=[](const Score& a,const Score& b) {
                return a.rate()>b.rate() || (a.rate()==b.rate() && a.sample.owned<b.sample.owned);
            };
            std::optional<Score> best;
            const auto accept=[&](std::optional<Score> item) {
                if (!item) return false;
                if (!best || faster(*item,*best)) best=std::move(item);
                return true;
            };
            const int graph=configured.window==0 ? 0 : 1;
            if ((recheck || runtime_probe) && !candidates.empty()) {
                ecm_log_accent(EcmLogAccent::Subtitle,"stage1_ntt_prpll_recheck: p=%u naf=%u target_ms=%u\n",p,w,grid.group_ms);
                const int cached_graph=configured.window<0 ? int(ecm_stage2::tune::uint(*old,"graph_bits")) : graph;
                for (bool l2 : {false,true}) {
                    if (l2 && !cached_graph) break;
                    auto tested=measure(candidates.front(),cached_graph,l2,grid.fine_repeats);
                    if (tested) ecm_ts_fprintf(stdout,"  Graph %d L2 %u %12.3f iter/s %9.3f ms\n",
                                              cached_graph,unsigned(l2),tested->rate(),tested->sample.group_ms());
                    accept(std::move(tested));
                }
            }
            if (!best) {
                add_screen_candidates();
                std::map<unsigned,Score> length_winners;
                for (const auto& candidate : candidates) {
                    if (auto tested=measure(candidate,graph,graph!=0,grid.coarse_repeats)) {
                        const auto length=tested->options.length;
                        ecm_ts_fprintf(stdout,"stage1_ntt_prpll_screen: p=%u naf=%u length=%u fft=%s iter_per_s=%.3f use=\"%s\"\n",
                                       p,w,length,candidate.fft.c_str(),tested->rate(),candidate.uses.c_str());
                        const auto winner=length_winners.find(length);
                        if (winner==length_winners.end() || faster(*tested,winner->second))
                            length_winners.insert_or_assign(length,std::move(*tested));
                    }
                }
                std::vector<Score> screen;
                for (auto& [length,winner] : length_winners) {
                    ecm_log_accent(EcmLogAccent::Report,"stage1_ntt_prpll_length: p=%u naf=%u length=%u fft=%s coarse_iter_per_s=%.3f target_ms=%u\n",
                                   p,w,length,winner.choice.fft.c_str(),winner.rate(),grid.group_ms);
                    screen.push_back(std::move(winner));
                }
                std::stable_sort(screen.begin(),screen.end(),faster);
                const auto admitted=(screen.size()+4)/5;
                for (size_t i=0; i<admitted; ++i) {
                    const auto& candidate=screen[i].choice;
                    const auto tune_runtime = [&](const PrpllRecipe& recipe,const Stage1NttOptions* previous) {
                        ecm_log_accent(EcmLogAccent::Subtitle,
                            "stage1_ntt_prpll_graph_scan: p=%u naf=%u fft=%s phase=%s use=\"%s\"\n",
                            p,w,recipe.fft.c_str(),previous ? "final" : "initial",recipe.uses.c_str());
                        for (int run_graph:{graph,0}) {
                            if (run_graph==0 && graph && configured.window>=0) continue;
                            for (bool l2:{false,true}) {
                                if ((!run_graph && l2) ||
                                    (previous && previous->window==run_graph && previous->prpll_l2==l2)) continue;
                                auto tested=measure(recipe,run_graph,l2,grid.fine_repeats);
                                if (tested) ecm_ts_fprintf(stdout,"  Graph %d L2 %u %12.3f iter/s %9.3f ms\n",
                                                          run_graph,unsigned(l2),tested->rate(),tested->sample.group_ms());
                                accept(std::move(tested));
                            }
                            if (!graph) break;
                        }
                    };
                    // Keep each admitted shape's best runtime and use recipe together.
                    auto previous_shape=std::move(best);
                    best.reset();
                    tune_runtime(candidate,nullptr);
                    if (best) {
                        const auto runtime=best->options;
                        if (!runtime_probe) tune_prpll_uses(device,p,deadline,runtime,PrpllPlanKind::Edwards,[&] {
                            return std::pair{best->choice.uses,prpll_use_timing(best->sample)};
                        },[&](std::string uses) -> std::optional<PrpllUseTiming> {
                            auto tested=measure({candidate.fft,std::move(uses)},runtime.window,runtime.prpll_l2,grid.fine_repeats);
                            if (!tested) return {};
                            const auto timing=prpll_use_timing(tested->sample);
                            accept(std::move(tested));
                            return timing;
                        });
                        const auto winner=best->choice;
                        if (!runtime_probe) tune_runtime(winner,&runtime);
                    }
                    accept(std::move(previous_shape));
                }
            }
            if (!best) continue;
            const auto publish=[&](unsigned window,const Score& pick) {
                const unsigned batch=pick.sample.batch;
                if (!configured.tune_file.empty()) {
                    const auto path=std::filesystem::path(configured.tune_file);
                    ecm_io::TuneFileWriter writer(path);
                    auto profile=load(path,&writer);
                    const auto condition=profile.condition({{"uuid_hex",pt::quoted(device.uuid)}});
                    Fields row{{"condition",std::to_string(condition)},{"ntt_type",std::to_string(type)},
                        {"curve",pt::quoted("edwards")},{"length",std::to_string(pick.options.length)},{"batch",std::to_string(batch)},
                        {"max_exp",std::to_string(pick.sample.plan.max_exp)},{"reference_bits",std::to_string(p)},
                        {"bpw",std::to_string(pick.sample.plan.bpw)},{"naf_window",std::to_string(window)},
                        {"b1",std::to_string(b1)},{"fft",pt::quoted(pick.options.prpll_fft)},
                        {"prpll_uses",pt::quoted(pick.options.prpll_uses)},{"prpll_build_kernel",pt::quoted(pick.options.prpll_plan)},
                        {"l2_persist",pick.options.prpll_l2 ? "1" : "0"},{"graph_bits",std::to_string(pick.options.window)},
                        {"iter_per_s",pt::numeric(pick.rate())},{"timed_steps",std::to_string(uint64_t(pick.sample.steps)*batch)},
                        {"median_ms",pt::numeric(pick.sample.time())},{"sample_target_ms",std::to_string(grid.group_ms)},
                        {"benchmark_kind",pt::quoted(runtime_probe ? "prpll-runtime-v1" : prpll_use_benchmark)},
                        {"repeats",std::to_string(pick.sample.ms.size())},{"ntt_memory_bytes",std::to_string(pick.sample.owned)},
                        {"naf_memory_bytes",std::to_string(pick.sample.naf_memory)}};
                    pt::stamp_provenance(row);
                    profile.update_edwards_prpll(std::move(row));
                    writer.write(profile.production_bytes(true));
                }
                ecm_log_accent(EcmLogAccent::Report,"stage1_ntt_prpll_best: p=%u naf=%u type=%u length=%u fft=%s use=\"%s\" graph=%d l2=%u iter_per_s=%.3f actual_ms=%.3f target_ms=%u batch=%u\n",
                               p,window,type,pick.options.length,pick.options.prpll_fft.c_str(),pick.options.prpll_uses.c_str(),pick.options.window,
                               unsigned(pick.options.prpll_l2),pick.rate(),pick.sample.time(),grid.group_ms,batch);
                published=true;
            };
            if (grid.batch.contains(1)) publish(w,*best);
            if (windows.size()==1 && last_batch==1) {
                NttBatchRates measured;
                measured.add(1,best->rate());
                report_policy(p,w,measured,configured);
                continue;
            }
            ecm_log_accent(EcmLogAccent::Subtitle,
                           "stage1_ntt_prpll_naf_batch_scan: p=%u fft=%s anchor_naf=%u windows=%zu batch=%u-%u\n",
                           p,best->choice.fft.c_str(),w,windows.size(),grid.batch.first,last_batch);
            const auto replay=[&](unsigned window,unsigned batch) {
                return measure(best->choice,best->options.window,best->options.prpll_l2,grid.fine_repeats,window,batch);
            };
            std::map<unsigned,double> single_rates;
            for (unsigned window:windows) {
                const auto single=window==w ? best : replay(window,1);
                if (!single) continue;
                if (window!=w && grid.batch.contains(1)) publish(window,*single);
                single_rates.emplace(window,single->rate());
            }
            for (const auto& [window,single_rate]:single_rates) {
                const unsigned start_batch=std::max(2u,grid.batch.first);
                double peak=single_rate;
                unsigned peak_batch=1, lower_batch=1;
                std::map<unsigned,double> rates{{1,peak}};
                for (unsigned batch=start_batch;batch<=last_batch;) {
                    std::optional<Score> sample;
                    try { sample=replay(window,batch); }
                    catch (const BudgetError&) { break; }
                    if (!sample) {
                        if (!grid.batch_explicit) break;
                    } else {
                        publish(window,*sample);
                        rates.emplace(batch,sample->rate());
                        if (sample->rate()>peak) {
                            peak=sample->rate();
                            peak_batch=batch;
                        } else if (!grid.batch_explicit) break;
                    }
                    if (batch==last_batch) break;
                    batch=grid.batch_explicit ? batch+1 : std::min(last_batch,batch*2);
                }
                if (!grid.batch_explicit) {
                    NttBatchRates ratings;
                    for (const auto& [b,r] : rates) if (grid.batch.contains(b)) ratings.add(b,r);
                    ecm_stage1::NttBatchSearch search;
                    while (const auto b = search.next(ratings,configured)) {
                        try {
                            if (const auto point=replay(window,b)) {
                                publish(window,*point);
                                ratings.add(b,point->rate());
                                rates.emplace(b,point->rate());
                                if (point->rate()>peak) { peak=point->rate(); peak_batch=b; }
                            }
                        } catch (const BudgetError&) {}
                    }
                }
                const auto recommend=[&] {
                    NttBatchRates measured;
                    for (const auto& [batch,rate]:rates)
                        if (grid.batch.contains(batch)) measured.add(batch,rate);
                    auto settings=configured;
                    if (grid.find_percent) settings.batch_target_percent=grid.find_percent;
                    if (!measured.rows.empty()) report_policy(p,window,measured,settings);
                };
                if (!grid.find_percent || grid.batch_explicit) {
                    recommend();
                    continue;
                }
                const auto fraction=double(grid.find_percent)/100.;
                auto upper_batch=peak_batch;
                for (const auto& [batch,rate]:rates) {
                    if (batch>=upper_batch || rate>=peak*fraction) {
                        upper_batch=batch;
                        break;
                    }
                    lower_batch=batch;
                }
                while (lower_batch+1<upper_batch) {
                    const auto batch=lower_batch+(upper_batch-lower_batch)/2;
                    std::optional<Score> sample;
                    try { sample=replay(window,batch); }
                    catch (const BudgetError&) { break; }
                    if (sample) {
                        publish(window,*sample);
                        rates.emplace(batch,sample->rate());
                        peak=std::max(peak,sample->rate());
                    }
                    if (sample && sample->rate()>=peak*fraction) upper_batch=batch;
                    else lower_batch=batch;
                }
                recommend();
            }
        }
    }
    return published;
}
} // namespace

namespace {
struct CrtWindowSearch {
    const Device& device;
    unsigned window, last;
    TuneMatrix matrix;
    std::string scope, search;
    std::map<BatchRole,Score> cached;
    Score endpoint;
    bool cached_fine = false, cached_screen = false, persisted = false;

    CrtWindowSearch(const Device& device, const ecm_stage1::Stage1Request& request,
                    const ecm_stage1::NttTuneGrid& grid, TuneNafSamples& naf_samples, const pt::Profile& db,
                    unsigned p, unsigned w, const Stage1NttOptions& candidate, unsigned cap, double deadline)
        : device(device), window(w), last(cap), matrix(device,request,p,w,db,naf_samples,grid,deadline,true) {
        const bool auto_graph = !candidate.profile && candidate.window < 0;
        const int graph_key = auto_graph ? -1 : candidate.window < 0 ? 16 : candidate.window;
        std::ostringstream key, settings;
        key << "crt/" << candidate.edwards_crt_type() << '/' << p << '/' << uint64_t(request.b1) << '/' << w
            << '/' << candidate.length << '/' << candidate.bpw << '/' << graph_key << '/' << grid.batch_explicit
            << '/' << grid.batch.first << '/' << cap;
        settings << (candidate.edwards_crt_type() == 20 ? "fusion-roles-v8/" : "fusion-roles-v2/")
                 << grid.fine_repeats << '/' << grid.group_ms << '/' << grid.find_percent;
        if (!candidate.batch_policy.legacy()) settings << "/frontier";
        scope = key.str();
        search = settings.str();
        cached_fine = matrix.restore_batches(scope,search,cached,endpoint,&candidate,/*coarse_only=*/false,cap);
        if (!cached_fine) matrix.open_checkpoint(scope,search);
    }
};

bool tune_crt_batches(CrtWindowSearch& trial, const ecm_stage1::Stage1Request& request,
                      const ecm_stage1::NttTuneGrid& grid, unsigned p, const Stage1NttOptions& candidate,
                      Score* comparison_best) {
    using Fusion = Stage1NttOptions::CrtFusion;
    using BatchScores = std::map<unsigned,Score>;
    const unsigned type = candidate.edwards_crt_type();
    const unsigned window = trial.window, last = trial.last;
    auto& matrix = trial.matrix;
    const unsigned percent = grid.find_percent ? grid.find_percent : unsigned(100*near_peak);
    const bool auto_graph = !candidate.profile && candidate.window < 0;
    const auto report = [&](const std::map<BatchRole,Score>& roles) {
        if (comparison_best && roles.at(Fastest).rate > comparison_best->rate) *comparison_best = roles.at(Fastest);
        report_batches(roles,{},{},p,window,request.options.execution.ntt_diagnostics,percent);
        matrix.report_selection();
        matrix.report_lengths();
        ecm_ts_fprintf(stdout,"stage1_ntt_crt_find: type=%u p=%u naf=%u length=%u target=%u batch=%u peak_batch=%u\n",
            type,p,window,candidate.length,percent,roles.at(Economical).batch,roles.at(Fastest).batch);
    };
    if (trial.cached_fine) {
        ecm_ts_fprintf(stdout,"stage1_ntt_reuse: type=%u p=%u naf=%u length=%u capacity=%u\n",
            type,p,window,candidate.length,trial.endpoint.batch);
        if (grid.batch_explicit || candidate.batch_policy.legacy()) {
            report(trial.cached);
            return true;
        }
    }
    const auto fastest = [](const BatchScores& scores) {
        return std::max_element(scores.begin(),scores.end(),[](const auto& a,const auto& b) {
            return a.second.rate < b.second.rate;
        });
    };
    const auto find_batch = [percent,&grid](const BatchScores& scores, double peak) {
        const auto target = (percent / 100.0) * peak;
        return std::find_if(scores.begin(),scores.end(),[&](const auto& sample) {
            return grid.find_percent ? sample.second.rate > target : sample.second.rate >= target;
        })->second;
    };
    BatchSelection selection;
    selection.crt_batch_first = grid.batch.first;
    try {
        round_header(p,window,"fine");
        BatchScores baseline;
        const auto sample_batch = [&](unsigned batch, const Stage1NttOptions& options) {
            const auto score = matrix.sample(options,batch,SamplePhase::Fine);
            auto at = baseline.find(batch);
            if (score.rate) {
                if (at == baseline.end()) at = baseline.emplace(batch,score).first;
                else if (score.rate > at->second.rate) at->second = score;
            }
            return at == baseline.end() ? Score{} : at->second;
        };
        const unsigned wave = ntt_wave_unit(trial.device, candidate, candidate.length, false);
        if (trial.cached_fine) baseline = matrix.fine_scores();
        else {
            const auto anchors = ecm_stage1::build_wave_batch_anchors(
                grid.batch.first, last, wave, grid.batch_explicit);
            for (const unsigned batch : anchors) sample_batch(batch,candidate);
        }
        if (!grid.batch_explicit) {
            NttBatchRates rates;
            for (const auto& [batch,score] : baseline) rates.add(batch,score.rate);
            ecm_stage1::NttBatchSearch search(wave);
            const auto count = baseline.size();
            while (const auto batch = search.next(rates,candidate)) {
                const auto score = sample_batch(batch,candidate);
                rates.add(batch,score.rate);
            }
            if (trial.cached_fine && count == baseline.size()) {
                report(trial.cached);
                return true;
            }
        }
        if (baseline.empty()) return false;

        auto peak = fastest(baseline)->second;
        const unsigned minimum = baseline.begin()->first;
        const unsigned maximum = baseline.rbegin()->first;
        const auto base_graph = peak.plan.window;
        if (auto_graph) scan_ntt_graph(matrix,candidate,p,window,peak);
        baseline[peak.batch] = peak;
        const auto options = fixed_plan(candidate,peak.plan);
        if (peak.plan.window != base_graph) {
            round_header(p,window,"graph_anchors");
            matrix.header_pending = true;
            for (unsigned batch : std::set<unsigned>{minimum,maximum,find_batch(baseline,peak.rate).batch})
                if (batch != peak.batch) sample_batch(batch,options);
        }
        peak = fastest(baseline)->second;
        auto found = find_batch(baseline,peak.rate);
        if (grid.find_percent)
            found = search_ntt_batch(matrix,p,window,percent,minimum,peak,found,[&](unsigned batch) {
                return sample_batch(batch,options);
            });

        BatchScores roles;
        for (unsigned batch : {minimum,maximum,peak.batch,found.batch})
            roles.try_emplace(batch,baseline.at(batch));
        if (!candidate.batch_policy.legacy()) {
            NttBatchRates rates;
            for (const auto& [batch,score]:baseline) rates.add(batch,score.rate);
            const auto pick=choose_ntt_batch(rates,candidate);
            if (pick.rate) roles.try_emplace(pick.batch,baseline.at(pick.batch));
        }
        if (candidate.crt_fusion == Fusion::FourWay && type != 21) {
            ecm_log_accent(EcmLogAccent::Subtitle,
                "stage1_ntt_crt_fusion_scan: type=%u p=%u naf=%u length=%u min=%u max=%u best=%u find=%u\n",
                type,p,window,candidate.length,minimum,maximum,peak.batch,found.batch);
            matrix.header_pending = true;
            for (auto& [batch,winner] : roles) {
                auto separate = fixed_plan(candidate,winner.plan);
                separate.crt_fusion = Fusion::Separate;
                const auto score = matrix.sample(separate,batch,SamplePhase::Fine);
                if (score.rate > winner.rate) winner = score;
            }
        }
        const auto winner = fastest(roles);
        selection.best = winner->first;
        selection.economical = find_batch(roles,winner->second.rate).batch;
        if (type == 20)
            for (auto& [batch,score] : roles) scan_ntt_uses(matrix,candidate,score,p,window);
        matrix.save_batches(trial.scope,trial.search,true,selection);
        report({{Single,roles.at(minimum)},{Capacity,roles.at(maximum)},
                {Fastest,roles.at(selection.best)},{Economical,roles.at(selection.economical)}});
        return true;
    } catch (const Cancelled&) {
        matrix.save_batches(trial.scope,trial.search,false,selection);
        trial.persisted = true;
        throw;
    } catch (const TimeLimit&) {
        matrix.save_batches(trial.scope,trial.search,false,selection);
        trial.persisted = true;
        throw;
    }
}

bool tune_crt_windows(const Device& device, const ecm_stage1::Stage1Request& request,
                      const ecm_stage1::NttTuneGrid& grid, TuneNafSamples& naf_samples, const pt::Profile& db,
                      unsigned p, const Stage1NttOptions& candidate, const std::vector<unsigned>& windows,
                      bool compete, double deadline, Score* comparison_best) {
    std::deque<CrtWindowSearch> searches;
    std::map<unsigned,unsigned> leaders;
    BatchSelection selection;
    selection.crt_batch_first = grid.batch.first;
    try {
        for (unsigned w : windows) {
            const auto memory = edwards_crt_capacity(device.index,p,w,request.options.execution.naf_memory_mb,candidate);
            const unsigned cap = std::min(grid.batch.last,memory.max_curves);
            if (cap < grid.batch.first) continue;
            auto& trial = searches.emplace_back(device,request,grid,naf_samples,db,p,w,candidate,cap,deadline);
            if (!compete) continue;
            if (!trial.cached_fine) {
                trial.cached_screen = trial.matrix.restore_batches(trial.scope+"/screen",trial.search,
                    trial.cached,trial.endpoint,&candidate,/*coarse_only=*/true,cap);
                if (!trial.cached_screen) {
                    round_header(p,w,"coarse");
                    Family family{candidate,cap};
                    family.coarse(trial.matrix,grid.batch.first);
                    if (family.best.empty()) continue;
                    trial.endpoint = family.best.rbegin()->second;
                }
            }
            trial.last = trial.endpoint.batch;
            auto& winner = leaders[trial.last];
            winner = std::max(winner,w);
        }
        bool measured = false;
        for (auto& trial : searches) {
            if (compete && !trial.endpoint.rate) continue;
            const bool advance = !compete || leaders.at(trial.last) == trial.window;
            if (compete)
                ecm_log_accent(EcmLogAccent::Subtitle,
                    "stage1_ntt_naf_screen: p=%u naf=%u capacity=%u iter_per_s=%.0f refine=%u type=%u length=%u\n",
                    p,trial.window,trial.last,trial.endpoint.rate,unsigned(advance),candidate.edwards_crt_type(),candidate.length);
            if (advance) {
                trial.matrix.header_pending = true;
                measured |= tune_crt_batches(trial,request,grid,p,candidate,comparison_best);
            } else {
                if (!trial.cached_fine && !trial.cached_screen)
                    trial.matrix.save_batches(trial.scope+"/screen",trial.search,true,selection);
                if (!trial.cached_fine) trial.matrix.report_lengths();
            }
            trial.persisted = true;
            trial.matrix.release_calibration();
        }
        return measured;
    } catch (...) {
        for (auto& trial : searches)
            if (!trial.persisted && trial.matrix.measured)
                trial.matrix.save_batches(trial.scope,trial.search,false,selection);
        throw;
    }
}

void append_crt_tune_lengths(std::vector<TuneSize>& plan, const Stage1NttOptions& base,
                             const ecm_stage1::NttTuneGrid& grid) {
    using namespace ecm_stage1;
    using Fusion = Stage1NttOptions::CrtFusion;
    const auto requested = base.edwards_crt_type();
    std::set<unsigned> type21_exponents;
    const auto add = [&](unsigned p, Stage1NttOptions options) {
        const auto type = options.edwards_crt_type();
        auto cap = edwards_crt_max_exp(type,options.length,base.bpw,options.crt_fusion==Fusion::FourWay);
        if (type == 20 && p <= crt20_mixed_max_exp(options.length,base.bpw))
            cap = std::min(cap,crt20_mixed_max_exp(options.length,base.bpw));
        if (std::none_of(plan.begin(),plan.end(),[&](const auto& entry) {
            return entry.crt && entry.reference_bits == p && entry.crt->length == options.length &&
                   entry.crt->edwards_crt_type() == type;
        })) plan.push_back({cap,p,{},std::move(options)});
        if (type == 21) type21_exponents.insert(p);
    };
    for (unsigned type : {13u,20u,21u}) {
        if ((requested && requested != type) || !grid.accepts_type(type)) continue;
        for (unsigned length : crt_lengths(type)) {
            if (!grid.length.contains(length) || (base.length && base.length != length)) continue;
            const auto limit = edwards_crt_max_exp(type,length,base.bpw,type == 21);
            if (!limit || grid.exp.first > limit) continue;
            const unsigned p = grid.exp.last ? std::min(grid.exp.last,limit) : limit;
            const auto add_at = [&](unsigned bits) {
                for (auto& options : crt_candidates(bits,base,type,{length,length})) add(bits,std::move(options));
            };
            add_at(p);
            if (type == 20) {
                const auto mixed = crt20_mixed_max_exp(length,base.bpw);
                if (mixed < p && grid.exp.contains(mixed)) add_at(mixed);
            }
            const auto fused_limit = edwards_crt_max_exp(type,length,base.bpw,true);
            if (fused_limit && fused_limit < p && grid.exp.contains(fused_limit)) add_at(fused_limit);
        }
    }
    // Compare at the candidate's actual exponent, even when type 20's usual
    // representative exponent or its first fused length is outside the grid.
    for (const auto p : type21_exponents)
        for (auto& options : short_crt_candidates(p,base,20,false)) add(p,std::move(options));
}

void append_prpll_tune_lengths(std::vector<TuneSize>& plan, const Stage1NttOptions& base,
                               const ecm_stage1::NttTuneGrid& grid,unsigned type) {
    using namespace ecm_stage1;
    for (unsigned units : prpll_units) {
        const auto length = prpll_min_length * units;
        if (!grid.length.contains(length) || (base.length && base.length != length)) continue;
        const auto bounds = prpll_bounds(type, length, base.bpw);
        const auto limit = bounds.max;
        const auto p = std::min(limit,grid.exp.last ? grid.exp.last : prpll_sample(length));
        if (p >= bounds.min && grid.exp.contains(p) && !prpll_recipes(type,p,length,base.bpw).empty())
            plan.push_back({limit,p,{},std::nullopt,length,type});
    }
}
} // namespace

int tune_command(const ecm_stage1::Stage1Options& task, double b1, const ecm_stage1::NttTuneGrid& grid,
                 bool exhaustive, unsigned seconds) {
    using namespace ecm_stage1;
    try {
        if (grid.reselect) {
            const auto& path=task.execution.ntt.tune_file;
            ecm_io::TuneFileWriter writer{std::filesystem::path(path)};
            auto profile=load(path,&writer);
            auto history=edwards_store::history(path);
            const bool imported=edwards_store::import_legacy(history,profile);
            edwards_store::publish(path,writer,profile,history,imported,true);
            return 0;
        }
        if (!(b1 >= 2 && b1 <= double(ecm_stage1::max_b1))) throw std::invalid_argument("invalid tune B1");
        if(grid.exact_width && grid.pm1)
            throw std::invalid_argument("exact-width NTT tune requires ECM");
        if (grid.pm1) return tune_pm1(task,uint64_t(b1),grid,exhaustive,seconds);
        const double deadline = seconds ? now_s()+seconds : 0;
        auto tune_task = task;
        auto& ntt = tune_task.execution.ntt;
        const bool edwards = task.execution.selection.curve == CurveModel::Edwards;
        const bool selected_types = !grid.types.empty();
        const bool wide_grid = grid.exp.first > stage1_ntt_max_exponent || grid.length.first > stage1_ntt_max_length;
        std::vector<unsigned> prpll_types;
        if (selected_types) {
            for (unsigned type : {71u,74u}) if (grid.accepts_type(type)) prpll_types.push_back(type);
        } else if (const auto type = ntt.edwards_prpll_type()) {
            prpll_types.push_back(type);
        } else if (ntt.automatic() && edwards && wide_grid) {
            prpll_types.push_back(71);
        }
        const bool prpll = !prpll_types.empty();
        const auto tune_prpll = [&](unsigned type,const NttTuneGrid& point) {
            auto prpll_task = tune_task;
            prpll_task.execution.ntt.convolution = type == 71 ? NttConvolution::Prpll3161 : NttConvolution::Prpll323161;
            auto batch_grid = point;
            batch_grid.batch_explicit |= exhaustive;
            return tune_edwards_prpll(prpll_task,uint64_t(b1),batch_grid,deadline);
        };
        const bool gold = selected_types ? grid.accepts_type(0) || grid.accepts_type(1) : !prpll && !ntt.edwards_crt_type();
        const bool crt = selected_types ? grid.accepts_type(13) || grid.accepts_type(20) || grid.accepts_type(21) :
            !prpll && (ntt.edwards_crt_type() || (ntt.automatic() && edwards));
        if (crt && !edwards) throw std::invalid_argument("Edwards CRT tune requires Edwards (--param e)");
        if (prpll && !edwards) throw std::invalid_argument("PRPLL tune requires Edwards (--param e)");
        if (selected_types) ntt.convolution = NttConvolution::Automatic;
        if (prpll && !gold && !crt) {
            bool measured = false;
            for (const auto type : prpll_types) measured |= tune_prpll(type,grid);
            if (!measured) throw std::runtime_error("no Edwards PRPLL plan matched the tune request");
            return 0;
        }
        if (gold && !prpll && (grid.exp.last > stage1_ntt_max_exponent || grid.length.last > stage1_ntt_max_length))
            throw std::invalid_argument("Goldilocks ECM tune supports at most " + std::to_string(stage1_ntt_max_exponent) +
                " exponent bits and " + std::to_string(stage1_ntt_max_length) +
                " NTT points. Use Edwards (--param e) and type=71 for a wider grid.");
        if (grid.exp.first && grid.exp.first < stage1_ntt_min_exponent)
            throw std::invalid_argument("tune exponent outside supported range");
        if (grid.naf.first && !edwards) throw std::invalid_argument("naf requires Edwards (--param e)");
        if (grid.batch.first > task.execution.ntt.max_batch)
            throw std::invalid_argument("requested batch exceeds [stage1] ntt_max_batch");
        const auto& path=task.execution.ntt.tune_file;
        if (!path.empty() && (std::filesystem::is_regular_file(path) ||
                (edwards && std::filesystem::is_regular_file(edwards_store::history_path(path))))) {
            ecm_io::TuneFileWriter writer{std::filesystem::path(path)};
            auto profile=load(std::filesystem::path(path),&writer);
            if (edwards && (crt || gold)) {
                auto history=edwards_store::history(path);
                const bool imported=edwards_store::import_legacy(history,profile);
                if (imported || (!history.stage1_ntt.empty() &&
                    std::none_of(profile.stage1_ntt.begin(),profile.stage1_ntt.end(),edwards_store::managed)))
                    edwards_store::publish(path,writer,profile,history,imported,true);
            }
            const bool graph_compacted=pt::compact_stage1_graphs(profile.stage1_ntt);
            if (!profile.stage1_ntt.empty() && (graph_compacted || profile.stage1_compacted ||
                    pt::optional_uint(profile.metadata,"format")<pt::format))
                writer.write(profile.production_bytes(true));
        }
        const auto device = device_info(task.execution.device_index, task.execution.ntt.memory_mib);
        ecm_ts_fprintf(stdout,"stage1_ntt_memory: ntt_memory_mib=%u available_budget_mib=%.1f naf_memory_mb=%u\n",
            ntt.memory_mib,double(device.budget)/1048576.0,task.execution.naf_memory_mb);
        ecm_ts_fprintf(stdout,"ntt_shape = type:forward_points:pfa or PRPLL_type:H:M:W:variant\n");
        ecm_ts_fprintf(stdout,"convolution 0=linear 1=weighted 13=KoalaBear+TeddyBear 20=weighted CRT 21=weighted CRT (fusion windows)\n");
        std::vector<unsigned> windows;
        if (!edwards) windows = {0};
        else if (grid.naf.first) {
            for (unsigned w=grid.naf.first; w<=grid.naf.last; ++w) windows.push_back(w);
        } else windows = {6,8,10,12};

        const std::string empty;
        bool measured = false;
        TuneNafSamples naf_samples{uint64_t(b1)};
        const Stage1Request request{nullptr,b1,b1,ntt.max_batch,empty,false,empty,tune_task};
        if(grid.exact_width) {
            const unsigned p=grid.exp.first;
            if(gold) {
                auto shapes=tune_shapes(p,ntt,edwards);
                for(auto &shape:shapes)
                    if(shape && !grid.accepts_type(unsigned(shape->options.weighted())))shape.reset();
                if(std::any_of(shapes.begin(),shapes.end(),[](const auto& shape){return shape.has_value();}))
                    measured=tune_windows(device,request,p,shapes,grid,naf_samples,windows,
                        windows.size()>1,exhaustive,deadline,true);
            }
            if(!measured && crt) {
                const auto db=grid.force?pt::Profile{}:edwards_store::history(ntt.tune_file);
                for(const unsigned type:{20u,13u,21u}) {
                    if(!grid.accepts_type(type) || (ntt.edwards_crt_type() && ntt.edwards_crt_type()!=type))continue;
                    for(const auto& options:short_crt_candidates(p,ntt,type,false)) {
                        if(!grid.length.contains(options.length))continue;
                        if(tune_crt_windows(device,request,grid,naf_samples,db,p,options,windows,
                            windows.size()>1,deadline,nullptr)){measured=true;break;}
                    }
                    if(measured)break;
                }
            }
            if(!measured)throw BudgetError("no measured ECM NTT plan at the requested exact width");
            return 0;
        }
        auto plan = gold && !wide_grid ? plan_tune_lengths(ntt,grid,edwards) : std::vector<TuneSize>{};
        if (crt) append_crt_tune_lengths(plan,ntt,grid);
        for (const auto type : prpll_types) append_prpll_tune_lengths(plan,ntt,grid,type);
        const auto crt_db = !grid.force && crt ? edwards_store::history(ntt.tune_file) : pt::Profile{};
        std::stable_sort(plan.begin(),plan.end(),[](const auto& a,const auto& b) { return a.max_exp < b.max_exp; });
        std::map<unsigned,std::array<Score,2>> crt_comparisons;
        for (const auto& entry : plan)
            if (entry.crt && entry.crt->edwards_crt_type() == 21) crt_comparisons.try_emplace(entry.reference_bits);
        if (plan.empty() && (ntt.edwards_crt_type() == 21 || grid.types == std::vector<unsigned>{21}))
            throw std::invalid_argument("no type 21 four-way fusion window matches the requested length, exponent and digit limit");
        for (const auto& entry : plan) {
            if (deadline && now_s() >= deadline) throw TimeLimit{};
            if (entry.prpll_length) {
                ecm_log_accent(EcmLogAccent::Subtitle,"stage1_ntt_entry: type=%u length=%u max_exp=%u p=%u\n",
                    entry.prpll_type,entry.prpll_length,entry.max_exp,entry.reference_bits);
                auto point = grid;
                point.exp = {entry.reference_bits,entry.reference_bits};
                point.length = {entry.prpll_length,entry.prpll_length};
                measured |= tune_prpll(entry.prpll_type,point);
                continue;
            }
            const auto& selected = entry.crt ? *entry.crt : (*std::find_if(entry.shapes.begin(),entry.shapes.end(),
                [](const auto& shape) { return shape.has_value(); }))->options;
            const unsigned type = entry.crt ? selected.edwards_crt_type() : unsigned(selected.weighted());
            ecm_log_accent(EcmLogAccent::Subtitle,"stage1_ntt_entry: type=%u length=%u max_exp=%u p=%u\n",
                type,selected.length,entry.max_exp,entry.reference_bits);
            const bool compete = !grid.naf.first && windows.size()>1 && !exhaustive;
            if (entry.crt) {
                const auto compare = crt_comparisons.find(entry.reference_bits);
                auto* peak = compare != crt_comparisons.end() && is_edwards_weighted_crt(type) ? &compare->second[type == 21] : nullptr;
                measured |= tune_crt_windows(device,request,grid,naf_samples,crt_db,entry.reference_bits,selected,windows,compete,deadline,peak);
            } else {
                measured |= tune_windows(device,request,entry.reference_bits,entry.shapes,grid,naf_samples,windows,
                                          compete,exhaustive,deadline,true);
            }
        }
        for (const auto& [p,comparison] : crt_comparisons) {
            const auto& [reference,challenger] = comparison;
            if (reference.rate && challenger.rate)
                ecm_ts_fprintf(stdout,"stage1_ntt_crt21_compare: source=command p=%u type20_length=%u type20_batch=%u "
                    "type20_iter_per_s=%.9g type21_length=%u type21_batch=%u type21_iter_per_s=%.9g winner=%u\n",
                    p,reference.plan.length,reference.batch,reference.rate,challenger.plan.length,challenger.batch,
                    challenger.rate,challenger.rate > reference.rate ? 21u : 20u);
        }
        if (!measured) throw BudgetError("no matching Stage1 NTT length, width or batch fits the requested grid");
        return 0;
    } catch (const TimeLimit&) {
        ecm_ts_fprintf(stdout,"%s: status=time_limit\n",grid.pm1 ? "pm1_stage1_tune" : "stage1_ntt_grid");
        return 0;
    } catch (const Cancelled&) {
        return 0;
    } catch (const std::exception& e) {
        ecm_ts_fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}

bool stage1_ntt_supports_edwards(unsigned p, const Stage1NttOptions& options) {
    if (allows_auto_crt(p,options)) return true;
    const auto shapes = tune_shapes(p, options, true);
    return std::any_of(shapes.begin(), shapes.end(), [](const auto& shape) { return bool(shape); });
}

namespace {
std::optional<Cached> best_crt_plan(const ecm_stage1::Stage1Request& request, const Device& device,
        const pt::Profile& db, TuneMatrix& matrix, unsigned p, unsigned batch, unsigned window,
        const Stage1NttOptions& options, BatchMemory& best_memory, bool& measured) {
    using ecm_stage2::tune::uint;
    using Fusion = Stage1NttOptions::CrtFusion;
    const unsigned explicit_type = options.edwards_crt_type();
    const auto naf_budget_mb = request.options.execution.naf_memory_mb;
    const auto type21 = short_crt_candidates(p,options,21,true);
    const bool compare_type21 = !explicit_type && !type21.empty();
    std::optional<Cached> best, best_type20;
    for (unsigned type : {13u,20u,21u}) {
        if (explicit_type && explicit_type != type) continue;
        const auto candidates = type == 21 ? type21 : short_crt_candidates(p,options,type,true);
        if (candidates.empty()) continue;
        const bool fill_reference = type == 20 && compare_type21;
        std::set<std::pair<unsigned,Fusion>> covered;
        std::optional<Cached> saved;
        BatchMemory saved_memory{};
        bool fresh = false;
        // Different reference exponents, B1s and Graph lengths can compete
        // for this request. Keep the original rows for other requests.
        struct Entry { const Fields* row; Cached plan; };
        std::vector<Entry> ranked;
        for (const auto& row : db.stage1_ntt) {
            if (pt::edwards_crt_type(row) != type) continue;
            const auto& condition = db.conditions.at(uint(row,"condition"));
            if (!pt::device_matches(condition,device.uuid)) continue;
            auto plan = decode_crt(row,options,p,batch,window);
            if (plan && plan->rate > 0) ranked.push_back({&row,std::move(*plan)});
        }
        std::stable_sort(ranked.begin(),ranked.end(),[](const Entry& a,const Entry& b) {
            return a.plan.rate > b.plan.rate;
        });
        const bool probe = options.runtime_enabled && request.b1 >= 2;
        unsigned checked = 0;
        const Fields* selected = nullptr;
        for (const auto& entry : ranked) {
            const auto& plan = entry.plan;
            const auto key = std::make_pair(plan.options.length,plan.options.crt_fusion);
            // Only runtime probes need to know about slower, already covered
            // shapes. Never mark a shape covered before checking admission.
            if (saved) {
                if (!probe || type != 20) break;
                if (!fill_reference) {
                    if (saved->options.crt_fusion == Fusion::FourWay) break;
                    if (key.first != saved->options.length || key.second != Fusion::FourWay) continue;
                }
                if (covered.count(key)) continue;
            }
            ++checked;
            const auto memory = reusable_crt_memory(*entry.row,device,p,batch,window,naf_budget_mb,plan.options);
            if (!memory) continue;
            if (type == 20) covered.insert(key);
            if (!saved) {
                saved = plan;
                saved_memory = *memory;
                selected = entry.row;
            }
        }
        if (request.options.execution.ntt_diagnostics && selected && ranked.size() > 1)
            ecm_ts_fprintf(stdout,"stage1_ntt_crt_cache: type=%u p=%u batch=%u naf=%u candidates=%zu checked=%u "
                "length=%u max_exp=%u graph=%u reference_bits=%u b1=%llu iter_per_s=%.3f\n",
                type,p,batch,window,ranked.size(),checked,saved->options.length,unsigned(uint(*selected,"max_exp")),
                unsigned(saved->options.window),unsigned(pt::optional_uint(*selected,"reference_bits")),
                static_cast<unsigned long long>(pt::optional_uint(*selected,"b1")),saved->rate);
        if (probe) {
            const auto sample = [&](const Stage1NttOptions& candidate) {
                const auto key = std::make_pair(candidate.length,candidate.crt_fusion);
                if (covered.count(key)) return;
                const auto memory = edwards_crt_capacity(device.index,p,window,naf_budget_mb,candidate);
                if (memory.max_curves < batch) return;
                const auto score = matrix.sample(candidate,batch,SamplePhase::Coarse);
                if (!score.rate) return;
                covered.insert(key);
                if (!saved || score.rate > saved->rate) {
                    saved = Cached{fixed_plan(candidate,score.plan),score.rate};
                    saved_memory = memory;
                    fresh = true;
                }
            };
            if (type == 20 && saved && saved->options.crt_fusion == Fusion::Separate) {
                auto fused = saved->options;
                const auto packing = ecm_stage1::edwards_crt_packing(type,p,fused.length,options.bpw);
                if (packing && packing->fused) {
                    fused.crt_fusion = Fusion::FourWay;
                    sample(fused);
                }
            }
            if (!saved || fill_reference)
                for (const auto& candidate : candidates) sample(candidate);
        }
        if (type == 20) best_type20 = saved;
        if (type == 21 && compare_type21) {
            if (!saved || !best_type20) continue;
            ecm_ts_fprintf(stdout,"stage1_ntt_crt21_compare: source=runtime p=%u batch=%u naf=%u type20_length=%u "
                "type20_iter_per_s=%.9g type21_length=%u type21_iter_per_s=%.9g winner=%u\n",
                p,batch,window,best_type20->options.length,best_type20->rate,saved->options.length,saved->rate,
                saved->rate > best_type20->rate ? 21u : 20u);
        }
        if (saved && (!best || saved->rate > best->rate)) {
            best = std::move(saved);
            best_memory = saved_memory;
            measured = fresh;
        }
    }
    return best;
}

// One actual batch must amortize four 100 ms groups plus setup. Don't
// charge a short tail batch for the work of the entire original request.
bool amortizes_probe(double b1, unsigned batch, double rate) {
    return rate > 0 && 1.44 * b1 * batch >= 20 * rate;
}

std::string paired_key(const Plan& plan) {
    std::ostringstream out;
    out << plan.length << '/' << plan.bpw << '/' << plan.max_exp << '/' << plan.tile << '/'
        << plan.outer_max << '/' << plan.window << '/' << plan.warp_tail << '/' << plan.dataflow
        << '/' << plan.forward << '/' << plan.inverse << '/' << plan.uses.text();
    return out.str();
}

// Keep the decision separate from length, window and batch measurements.
// The two passes share a calibration point and a stratified NAF block.
unsigned paired_selection(const ecm_stage1::Stage1Request& request, const Device& device,
        const pt::Profile& db, TuneMatrix& matrix, unsigned p, unsigned batch, unsigned window,
        const std::array<std::optional<Cached>,CandidateCount>& choices,
        const std::array<unsigned,CandidateCount>& quality, unsigned first, const char*& source) {
    const auto& config = request.options.execution.ntt;
    if (!window || config.length || !config.tight_weighted_bound || !quality[first] ||
        !choices[first]->options.weighted()) return first;
    unsigned second = CandidateCount;
    for (unsigned i=Weighted; i<CandidateCount; ++i) {
        if (i == first || !choices[i] || quality[i] != quality[first]) continue;
        if (second == CandidateCount || choices[i]->rate > choices[second]->rate) second = i;
    }
    if (second == CandidateCount || choices[second]->rate < 0.94 * choices[first]->rate) return first;
    const bool probe = config.runtime_enabled && amortizes_probe(request.b1,batch,choices[first]->rate);
    if (!probe && config.tune_file.empty()) return first;
    const unsigned finalists[] = {first,second};
    std::array<Plan,2> plans;
    try {
        for (unsigned i=0; i<2; ++i)
            plans[i] = describe(device,p,batch,choices[finalists[i]]->options,window,
                size_t(request.options.execution.naf_memory_mb) * ecm_edwards_memory::mb);
    } catch (const BudgetError&) { return first; }
      catch (const std::invalid_argument&) { return first; }
    const auto scope = "paired-v1/" + std::to_string(p) + "/" + std::to_string(uint64_t(request.b1)) +
        "/" + std::to_string(window) + "/" + std::to_string(batch);
    const auto key_a = paired_key(plans[0]), key_b = paired_key(plans[1]);
    const auto keys = std::minmax(key_a,key_b);
    const auto search = std::string(ecm_program::version) + "/" + keys.first + ":" + keys.second;
    using ecm_stage2::tune::uint;
    for (const auto& row : db.stage1_ntt) {
        if (!pt::stage1_paired(row) || pt::text(row,"batch_scope") != scope || !row.count("batch_search") ||
            pt::text(row,"batch_search") != search || !fits_recorded_memory(row,device,request)) continue;
        const auto& condition = db.conditions.at(uint(row,"condition"));
        if (!pt::device_matches(condition,device.uuid)) continue;
        for (unsigned i=0; i<2; ++i) {
            if (!same_dispatch(row,plans[i])) continue;
            source = "paired_cache";
            return finalists[i];
        }
    }
    if (!probe) return first;
    const double started = now_s();
    std::array<Fields,2> rows;
    // Limit the pilot block on slow plans. Calibration rounds down to
    // a balanced block, or one addition cycle for the smallest sample.
    const unsigned steps = unsigned(std::clamp(0.05 * choices[second]->rate / batch,1.,64.));
    double rates[2][2]{};
    for (unsigned round=0; round<4; ++round) {
        const unsigned i = round == 1 || round == 2;
        SampleReport report;
        Fields row;
        const auto sample = matrix.sample(choices[finalists[i]]->options,batch,SamplePhase::Coarse,
            &row,100,true,&report,steps);
        if (!(sample.rate > 0) || !same_dispatch(row,plans[i])) return first;
        rates[i][round/2] = sample.rate;
        // Keep one real group as evidence, not a fictitious averaged block.
        if (round < 2 || sample.rate < rates[i][0]) rows[i] = std::move(row);
    }
    const auto mean = [&](unsigned i) { return 2 / (1/rates[i][0] + 1/rates[i][1]); };
    const unsigned win = rates[1][0] > rates[0][0] && rates[1][1] > rates[0][1] && mean(1) > mean(0)*1.01;
    auto& row = rows[win];
    row["batch_scope"] = pt::quoted(scope);
    row["batch_search"] = pt::quoted(search);
    try { persist(config.tune_file,device,{std::move(row)},scope); }
    catch (const std::exception& e) { ecm_ts_fprintf(stderr,"Stage1 NTT paired write: %s\n",e.what()); }
    ecm_ts_fprintf(stdout,"stage1_ntt_paired: p=%u batch=%u naf=%u a=%u b=%u abba_iter_s=%.3f,%.3f,%.3f,%.3f "
        "winner=%u elapsed_ms=%.3f\n",p,batch,window,plans[0].length,plans[1].length,
        rates[0][0],rates[1][0],rates[1][1],rates[0][1],plans[win].length,1000*(now_s()-started));
    source = "paired";
    return finalists[win];
}

} // namespace

Stage1NttOptions select_tuned_plan(const ecm_stage1::Stage1Request& request, unsigned p, unsigned batch,
        const Stage1NttOptions& options, unsigned window, bool require_capacity, BatchMemory& memory,
        unsigned preferred_batch, const std::vector<int16_t>* resume_naf) {
    const auto type = options.edwards_crt_type();
    const auto device = device_info(request.options.execution.device_index, options.memory_mib);
    const bool compare_crt = window && allows_auto_crt(p,options);
    auto candidates = type ? Candidates{} : compare_crt ? tune_shapes(p,options,true) :
        production_shapes(p, options, window != 0);
    const auto capacities = production_capacity(request, device, p, window, candidates);
    const bool any_fits = std::any_of(capacities.begin(), capacities.end(),
        [batch](const BatchMemory& capacity) { return capacity.max_curves >= batch; });
    if (any_fits || (require_capacity && batch > 1)) {
        for (unsigned mode = 0; mode < CandidateCount; ++mode)
            if (capacities[mode].max_curves < batch) candidates[mode].reset();
    }
    if (!type && !compare_crt && std::none_of(candidates.begin(), candidates.end(), [](const auto& plan) { return plan.has_value(); }))
        throw BudgetError("no Stage1 NTT plan fits the batch memory budget");
    std::array<std::optional<Cached>, CandidateCount> choices;
    std::array<unsigned,CandidateCount> quality{};
    const bool resume_probe = resume_naf && !compare_crt && options.automatic() && options.runtime_enabled && !options.tune_file.empty();
    std::array<std::optional<Cached>, CandidateCount> resume_hints;
    std::array<unsigned, CandidateCount> resume_distances{};
    pt::Profile db;
    try { db = load(options.tune_file); }
    catch (const std::exception& e) { ecm_ts_fprintf(stderr,"Stage1 NTT tune read: %s\n",e.what()); }
    using ecm_stage2::tune::uint;
    for (const auto& row : db.stage1_ntt) {
        if (pt::stage1_paired(row)) continue;
        if (pt::edwards_crt_type(row)) continue;
        if (compare_crt && options.runtime_enabled && (!pt::is_stratified_naf(row) || uint(row,"batch") != batch)) continue;
        const auto measured_batch = unsigned(uint(row,"batch"));
        const bool shrinking = measured_batch > batch && measured_batch == preferred_batch;
        const bool resume_hint = resume_probe && measured_batch != batch;
        if (measured_batch != batch && !shrinking && !resume_hint) continue;
        // A larger measurement provides a shape hint. Admission uses the
        // current capacity and dispatch at the actual, smaller batch below.
        if (!shrinking && !resume_hint && !fits_recorded_memory(row,device,request)) continue;
        if (p > pt::optional_uint(row,"max_exp")) continue;
        const bool current = compatible_workload(row,request,window) || (pt::is_runtime_stage1_ntt(row) &&
            pt::text(row,"curve")==curve_name(request) && uint(row,"naf_window")==window);
        if (!current && (shrinking || resume_hint || row.count("benchmark_kind") || window)) continue;
        const auto& condition = db.conditions.at(uint(row,"condition"));
        if (!pt::device_matches(condition,device.uuid)) continue;
        const bool weighted = pt::text(row,"ntt_type") == pt::weighted_ntt_type;
        for (unsigned mode=0; mode<CandidateCount; ++mode) {
            const auto& plan = candidates[mode];
            if (!plan || plan->options.weighted()!=weighted || ((shrinking || resume_hint) && capacities[mode].max_curves < batch)) continue;
            auto sample = decode(row,plan->shape,p,measured_batch,plan->options);
            if (!sample) continue;
            if (measured_batch != batch) sample->options.uses = {};
            if (resume_hint) {
                if (choices[mode]) continue;
                const unsigned distance = std::max(batch,measured_batch) - std::min(batch,measured_batch);
                if (resume_hints[mode] && (distance > resume_distances[mode] ||
                    (distance == resume_distances[mode] && sample->rate <= resume_hints[mode]->rate))) continue;
                if (!production_quality(row,device,p,batch,sample->options,window,TuneMatch::LayoutHint)) continue;
                resume_hints[mode] = std::move(sample);
                resume_distances[mode] = distance;
                continue;
            }
            const bool same_resume_exponent = resume_probe && pt::optional_uint(row,"reference_bits") == p;
            const unsigned preference = unsigned(shrinking || same_resume_exponent);
            const unsigned possible_quality = current ? 3 + preference : 0;
            if (choices[mode] && (quality[mode] > possible_quality ||
                (quality[mode] == possible_quality && choices[mode]->rate >= sample->rate))) continue;
            unsigned q = current ? production_quality(row,device,p,batch,sample->options,window,TuneMatch::LayoutHint) : 0;
            if (current && !q) continue;
            q += preference;
            if (!choices[mode] || q>quality[mode] || (q==quality[mode] && sample->rate>choices[mode]->rate)) {
                choices[mode]=std::move(sample);
                quality[mode]=q;
            }
        }
    }
    const char* source = "tune";
    if (!options.automatic() && !type) {
        for (unsigned mode=0; mode<CandidateCount; ++mode) {
            if (!candidates[mode]) continue;
            memory=capacities[mode];
            return choices[mode] ? choices[mode]->options : options;
        }
    }
    bool compare_resume = false;
    for (unsigned mode=0; mode<CandidateCount; ++mode)
        compare_resume |= resume_hints[mode] && !choices[mode];

    ecm_stage1::NttTuneGrid grid;
    if (compare_resume) grid.group_ms = 100;
    TuneNafSamples naf_samples{uint64_t(request.b1), (compare_resume || compare_crt || type) ? resume_naf : nullptr,
        request.options.persistence.exponent_cache_dir,compare_resume};
    TuneMatrix matrix(device,request,p,window,db,naf_samples,grid,0,compare_crt);
    const bool covered = std::any_of(quality.begin(),quality.end(),[](unsigned q){return q != 0;});
    if (compare_resume) {
        ecm_log_accent(EcmLogAccent::Subtitle,
            "stage1_ntt_resume_probe: p=%u naf=%u batch=%u target_ms=%u\n",p,window,batch,grid.group_ms);
        std::array<std::optional<Cached>, CandidateCount> measured;
        for (unsigned mode=0; mode<CandidateCount; ++mode) {
            if (capacities[mode].max_curves < batch) continue;
            const auto& candidate = choices[mode] ? choices[mode] : resume_hints[mode];
            if (!candidate) continue;
            const auto score = matrix.sample(candidate->options,batch,SamplePhase::Coarse,nullptr,0,true);
            if (score.rate) measured[mode] = Cached{fixed_plan(candidate->options,score.plan),score.rate};
        }
        if (matrix.measured) {
            choices = std::move(measured);
            quality.fill(3);
            source = "resume_probe";
        }
    }
    const bool measured_resume = compare_resume && matrix.measured;
    double reference_rate = 0;
    for (const auto& choice : choices)
        if (choice) reference_rate = std::max(reference_rate,choice->rate);
    for (unsigned mode=0; mode<CandidateCount; ++mode) {
        if (measured_resume || !options.runtime_enabled || !candidates[mode]) continue;
        if (covered && choices[mode]) continue;
        if (covered && (mode >= Adjacent || (!compare_crt && mode != Cubic))) {
            // A frontier length can occupy an existing binary or radix-5 slot.
            if (!candidates[mode]->tier_candidate || resume_naf ||
                !amortizes_probe(request.b1,batch,reference_rate)) continue;
        }
        const auto plan=choices[mode] ? choices[mode]->options : candidates[mode]->options;
        choices[mode].reset();
        auto row=matrix.sample(plan,batch,SamplePhase::Coarse);
        if (!row.rate) continue;
        choices[mode]=Cached{fixed_plan(plan,row.plan),row.rate};
        quality[mode]=3;
        source="short_tune";
    }
    BatchMemory crt_memory{};
    bool crt_measured = false;
    const auto crt = type || compare_crt ? best_crt_plan(request,device,db,matrix,p,batch,window,options,
        crt_memory,crt_measured) : std::nullopt;
    try { matrix.flush(); }
    catch (const std::exception& e) { ecm_ts_fprintf(stderr,"Stage1 NTT tune write: %s\n",e.what()); }
    unsigned winner_mode = CandidateCount;
    for (unsigned mode = 0; mode < CandidateCount; ++mode)
        if (choices[mode] && (winner_mode == CandidateCount || quality[mode] > quality[winner_mode] ||
            (quality[mode] == quality[winner_mode] && choices[mode]->rate > choices[winner_mode]->rate)))
            winner_mode = mode;
    if (crt && (winner_mode == CandidateCount || crt->rate > choices[winner_mode]->rate)) {
        memory = crt_memory;
        ecm_ts_fprintf(stdout,"stage1_ntt_selection: source=%s p=%u batch=%u type=%u length=%u fusion=%u\n",
            crt_measured ? "short_tune" : "tune",p,batch,crt->options.edwards_crt_type(),crt->options.length,
            unsigned(crt->options.crt_fusion == Stage1NttOptions::CrtFusion::FourWay));
        return crt->options;
    }
    if (type) {
        memory = edwards_crt_capacity(device.index,p,window,request.options.execution.naf_memory_mb,options);
        if (memory.max_curves < batch) throw BudgetError("Edwards CRT NTT exceeds its batch memory budget");
        return options;
    }
    if (winner_mode == CandidateCount && !options.runtime_enabled) {
        constexpr unsigned fallback[] = {Mixed,Weighted,Linear,Cubic};
        for (unsigned i=0; i<CandidateCount; ++i) {
            const auto mode = i < Adjacent ? fallback[i] : i;
            if (!candidates[mode]) continue;
            memory = capacities[mode];
            return candidates[mode]->options;
        }
    }
    if (winner_mode == CandidateCount) throw BudgetError("no safe Stage1 NTT auto plan under the current VRAM budget");
    if (!resume_naf)
        winner_mode = paired_selection(request,device,db,matrix,p,batch,window,choices,quality,winner_mode,source);
    const auto& winner = *choices[winner_mode];
    memory = capacities[winner_mode];
    const unsigned reference_batch = quality[winner_mode] > 3 && preferred_batch > batch ? preferred_batch : batch;
    ecm_ts_fprintf(stdout, "stage1_ntt_selection: source=%s p=%u batch=%u convolution=%s length=%u reference_batch=%u\n",
                   source, p, batch, modes[winner.options.weighted()], winner.options.length, reference_batch);
    return winner.options;
}

bool reuse_tuned_plan(const ecm_stage1::Stage1Request& request, unsigned p, unsigned batch, unsigned window,
                      const Stage1NttOptions& options, BatchMemory& memory) {
    if (options.edwards_crt_type()) {
        memory = edwards_crt_capacity(request.options.execution.device_index,p,window,
            request.options.execution.naf_memory_mb,options);
        return memory.max_curves >= batch;
    }
    const auto device = device_info(request.options.execution.device_index, options.memory_mib);
    // The fixed packing was already checked at this exponent. Only recheck
    // the live budgets of its one transform before entering the allocator.
    Candidates shapes;
    shapes[0] = Candidate{options,Packing{options.length}};
    memory = production_capacity(request,device,p,window,shapes)[0];
    return memory.max_curves >= batch;
}

unsigned production_window(const ecm_stage1::Stage1Request& request, unsigned p, bool fixed_batch) {
    using namespace ecm_stage1;
    using ecm_stage2::tune::uint;
    const auto& exec = request.options.execution;
    const unsigned configured = naf_window(request);
    const bool edwards = exec.selection.curve == CurveModel::Edwards;
    const bool crt = exec.ntt.edwards_crt_type() || (edwards && allows_auto_crt(p,exec.ntt));
    if (crt && configured) return configured;
    if (exec.ntt.edwards_prpll_type()) {
        if (configured) return configured;
        if (!exec.ntt.tune_file.empty()) {
            const auto profile=load_edwards_prpll_runtime(exec.ntt.tune_file);
            const auto device=device_info(exec.device_index,exec.ntt.memory_mib);
            const size_t budget=size_t(exec.naf_memory_mb)*ecm_edwards_memory::mb;
            const auto rows=edwards_prpll_rows(profile,device,p,0,exec.ntt,budget);
            const unsigned limit=std::min(request.curves,exec.ntt.max_batch);
            const unsigned batch=fixed_batch ? limit : edwards_prpll_batch(rows,limit,exec.ntt).batch;
            if (const auto row=rows.find(batch);row!=rows.end())
                return unsigned(uint(*row->second,"naf_window"));
        }
        return 6;
    }
    if (exec.ntt.tune_file.empty()) return crt ? 6 : configured;
    const auto device = device_info(exec.device_index, exec.ntt.memory_mib);
    const unsigned limit = std::min(request.curves, exec.ntt.max_batch);
    auto best_window = [&](const pt::Profile& db) -> std::optional<unsigned> {
        std::optional<unsigned> best;
        std::tuple<bool,unsigned,double> fastest{};
        NttBatchRates rates;
        std::map<unsigned,unsigned> windows;
        const auto consider = [&](unsigned batch,unsigned w,double rate) {
            if (fixed_batch || exec.ntt.batch_policy.legacy() || batch>limit) return;
            if (!rates.rows.count(batch) || rate>rates.rows.at(batch)) {
                rates.add(batch,rate);
                windows[batch]=w;
            }
        };
        std::map<unsigned,std::array<BatchMemory,CandidateCount>> capacities;
        std::map<unsigned,Candidates> shapes;
        for (const auto& row : db.stage1_ntt) {
            if (pt::stage1_paired(row)) continue;
            const auto crt_row = pt::edwards_crt_type(row);
            if (!crt_row && !fits_recorded_memory(row,device,request)) continue;
            const bool runtime = pt::is_runtime_stage1_ntt(row);
            if (!runtime && !row.count("sample_target_ms") && !row.count("quality")) continue;
            const auto w = unsigned(uint(row,"naf_window")), batch = unsigned(uint(row,"batch"));
            if ((configured && w != configured) || (!edwards && w) || (edwards && !w && !configured) ||
                (fixed_batch && batch != limit)) continue;
            if (p > pt::optional_uint(row,"max_exp") || pt::text(row,"curve") != curve_name(request)) continue;
            const auto& condition = db.conditions.at(uint(row,"condition"));
            if (!pt::device_matches(condition,device.uuid)) continue;
            if (crt_row) {
                // The queue can run a measured sub-batch at this window.
                if (!crt || batch > limit) continue;
                const auto plan = decode_crt(row,exec.ntt,p,batch,w,!fixed_batch);
                if (!plan) continue;
                const auto score = std::make_tuple(true,3u,plan->rate);
                if ((score > fastest || !exec.ntt.batch_policy.legacy()) &&
                    reusable_crt_memory(row,device,p,batch,w,exec.naf_memory_mb,plan->options)) {
                    consider(batch,w,plan->rate);
                    if (score <= fastest) continue;
                    fastest = score;
                    best = w;
                }
                continue;
            }
            if (exec.ntt.edwards_crt_type()) continue;

            if (!shapes.count(w)) {
                shapes[w] = production_shapes(p,exec.ntt,w != 0);
                capacities[w] = production_capacity(request,device,p,w,shapes.at(w));
            }
            for (unsigned mode=0; mode<CandidateCount; ++mode) {
                const auto& candidate = shapes.at(w)[mode];
                if (!candidate || batch > capacities.at(w)[mode].max_curves ||
                    candidate->options.weighted() != (pt::text(row,"ntt_type") == pt::weighted_ntt_type)) continue;
                auto decoded = decode(row,candidate->shape,p,batch,candidate->options);
                if (!decoded) continue;
                const unsigned quality=production_quality(row,device,p,batch,decoded->options,w,TuneMatch::LayoutHint);
                // Larger batches can supply a window when there is no
                // usable sample at or below the request.
                const auto score=std::make_tuple(batch <= limit,quality,ecm_stage2::tune::real(row,"iter_per_s"));
                if (quality) consider(batch,w,decoded->rate);
                if (!quality || score<=fastest) continue;
                fastest = score;
                best = w;
            }
        }
        if (!rates.rows.empty()) {
            const auto choice=choose_ntt_batch(rates,exec.ntt,limit);
            if (choice.rate) return windows.at(choice.batch);
        }
        return best;
    };
    pt::Profile db;
    try { db = load(exec.ntt.tune_file); }
    catch (const std::exception& e) {
        ecm_ts_fprintf(stderr,"Stage1 NTT tune read: %s\n",e.what());
        return configured;
    }
    auto best = best_window(db);
    if (!best && exec.ntt.runtime_enabled && !crt && request.b1 >= 2) {
        TuneNafSamples naf_samples{uint64_t(request.b1)};
        NttTuneGrid grid;
        grid.batch = {fixed_batch ? limit : 1u, limit};
        grid.batch_explicit = fixed_batch;
        std::vector<unsigned> windows{configured};
        if (edwards && !configured) windows = {6,8,10,12};
        ecm_ts_fprintf(stdout,"stage1_ntt_runtime_tune: p=%u batch=%u-%u\n",p,grid.batch.first,limit);
        try {
            for (const auto& shape : tune_shapes(p,exec.ntt,edwards)) {
                if (!shape) continue;
                Candidates one{};
                const unsigned mode = candidate_mode(shape->options.weighted(), shape->shape.length);
                one[mode] = shape;
                tune_windows(device,request,p,one,grid,naf_samples,windows,windows.size()>1,false,0);
            }
        } catch (const Cancelled&) { return configured; }
        best = best_window(load(exec.ntt.tune_file));
    }
    const unsigned selected = best.value_or(crt ? 6 : configured);
    if (edwards && !configured)
        ecm_ts_fprintf(stdout,"stage1_ntt_naf_selection: p=%u naf=%u source=%s\n",p,selected,best ? "tune" : "default");
    return selected;
}

Stage1NttOptions select_edwards_prpll_plan(int index, unsigned p, unsigned window, unsigned batch,
                                         const Stage1NttOptions& base, size_t naf_budget) {
    if (base.tune_file.empty()) return base;
    const auto device=device_info(index,base.memory_mib);
    const auto profile=load_edwards_prpll_runtime(base.tune_file);
    const auto find=[&](unsigned wanted_window) -> const Fields* {
        const auto rows=edwards_prpll_rows(profile,device,p,wanted_window,base,naf_budget);
        if (rows.count(batch)) return rows.at(batch);
        return rows.empty() ? nullptr : rows.begin()->second;
    };
    const auto* row=find(window);
    if (!row && window) row=find(0);
    if (!row) return base;
    using ecm_stage2::tune::uint;
    auto options=base;
    options.prpll_fft=pt::text(*row,"fft");
    options.prpll_uses=row->count("prpll_uses") ? pt::text(*row,"prpll_uses") : "";
    if (base.window<0) options.window=int(uint(*row,"graph_bits"));
    options.prpll_l2=uint(*row,"l2_persist")!=0;
    return options;
}

bool production_batch_fits(const ecm_stage1::Stage1Request& request, unsigned p, unsigned window) {
    const auto& exec = request.options.execution;
    if (exec.ntt.edwards_prpll_type()) {
        const auto device=device_info(exec.device_index,exec.ntt.memory_mib);
        const size_t budget=size_t(exec.naf_memory_mb)*ecm_edwards_memory::mb;
        const auto options=select_edwards_prpll_plan(exec.device_index,p,window,request.curves,exec.ntt,budget);
        const auto cap=edwards_prpll_capacity(exec.device_index,p,window,2*uint64_t(request.b1)+32,budget,device.budget,options);
        return request.curves<=cap;
    }
    const auto crt_capacity = crt_batch_capacity(request,p,window);
    if (crt_capacity >= request.curves) return true;
    if (exec.ntt.edwards_crt_type())
        return false;
    const auto device = device_info(exec.device_index, exec.ntt.memory_mib);
    const auto shapes = tune_shapes(p, exec.ntt, window != 0);
    const auto capacities = production_capacity(request, device, p, window, shapes, false);
    return std::any_of(capacities.begin(), capacities.end(),
        [&](const BatchMemory& capacity) { return capacity.max_curves >= request.curves; });
}

unsigned select_production_batch(const ecm_stage1::Stage1Request& request, unsigned remaining) {
    const auto span_started = std::chrono::steady_clock::now();
    const double started = now_s();
    if (!remaining) return 0;
    const auto& exec = request.options.execution;
    const auto p = ecm_stage1::ntt_arithmetic_bits(request.modulus, request.options);
    const auto window = naf_window(request);
    const auto device = device_info(exec.device_index, exec.ntt.memory_mib);
    if (exec.ntt.edwards_prpll_type()) {
        const unsigned w=production_window(request,p,false);
        const size_t budget=size_t(exec.naf_memory_mb)*ecm_edwards_memory::mb;
        const auto options=select_edwards_prpll_plan(device.index,p,w,remaining,exec.ntt,budget);
        const auto cap=std::min(remaining,edwards_prpll_capacity(device.index,p,w,2*uint64_t(request.b1)+32,
                                                             budget,device.budget,options));
        if (!cap) throw BudgetError("no Edwards PRPLL curve fits the NTT or NAF device memory budget");
        auto profile=load_edwards_prpll_runtime(exec.ntt.tune_file);
        auto rows=edwards_prpll_rows(profile,device,p,w,exec.ntt,budget);
        bool measured=false;
        if (cap>1 && exec.ntt.runtime_enabled && !exec.ntt.tune_file.empty() &&
            (rows.empty() || (remaining==cap && !rows.count(cap)))) {
            auto task=request.options;
            task.execution.naf_w=int(w);
            ecm_stage1::NttTuneGrid grid;
            grid.exp={p,p};
            grid.naf={w,w};
            grid.batch=rows.empty() ? ecm_stage1::TuneRange{1,cap} : ecm_stage1::TuneRange{cap,cap};
            grid.batch_explicit=!rows.empty();
            grid.coarse_repeats=grid.fine_repeats=1;
            ecm_ts_fprintf(stdout,"stage1_ntt_runtime_tune: p=%u naf=%u type=%u batch=%u-%u\n",
                           p,w,exec.ntt.edwards_prpll_type(),grid.batch.first,cap);
            try {
                measured=tune_edwards_prpll(task,uint64_t(request.b1),grid,0,true);
                if (measured) {
                    profile=load_edwards_prpll_runtime(exec.ntt.tune_file);
                    rows=edwards_prpll_rows(profile,device,p,w,exec.ntt,budget);
                }
            } catch (const Cancelled&) {
                return cap;
            } catch (const std::exception& error) {
                ecm_ts_fprintf(stderr,"Stage1 PRPLL runtime tune: %s\n",error.what());
            }
        }
        const auto choice=edwards_prpll_batch(rows,cap,exec.ntt);
        const auto selected=choice.batch ? choice.batch : cap;
        ecm_ts_fprintf(stdout,"stage1_ntt_batch_selection: source=%s p=%u remaining=%u batch=%u capacity=%u type=%u ms=%.3f%s\n",
            choice.rate ? (measured ? "request_probe" : "tune") : "default",
            p,remaining,selected,cap,exec.ntt.edwards_prpll_type(),1000*(now_s()-started),choice.details(exec.ntt).c_str());
        log_batch_span("select_batch",span_started);
        return selected;
    }
    const auto crt_cap = crt_batch_capacity(request,p,window);
    const auto shapes = exec.ntt.edwards_crt_type() ? Candidates{} : tune_shapes(p,exec.ntt,window != 0);
    if (!crt_cap && std::none_of(shapes.begin(), shapes.end(), [](const auto& plan) { return plan.has_value(); }))
        throw std::invalid_argument("no legal Stage1 NTT packing for the requested parameters");
    const auto capacities = production_capacity(request, device, p, window, shapes);
    const auto linear_cap = capacities[Linear].max_curves;
    unsigned weighted_cap = 0;
    for (unsigned mode=Weighted; mode<CandidateCount; ++mode)
        weighted_cap = std::max(weighted_cap,capacities[mode].max_curves);
    const auto cap = std::min(remaining, std::max({1u, linear_cap, weighted_cap, crt_cap}));
    std::map<unsigned, BatchRate> eligible;
    std::map<unsigned, bool> runtime_winner;
    std::array<std::optional<Cached>, CandidateCount> probe_hints;
    unsigned best_batch = 0;
    double best_rate = 0;
    pt::Profile db;
    using ecm_stage2::tune::uint;
    using ecm_stage2::tune::real;
    try {
        db = load(exec.ntt.tune_file);
        for (const auto& row : db.stage1_ntt) {
            if (pt::stage1_paired(row)) continue;
            const auto crt = pt::edwards_crt_type(row);
            if (!crt && !fits_recorded_memory(row,device,request)) continue;
            const auto& condition = db.conditions.at(uint(row,"condition"));
            const auto batch = unsigned(uint(row,"batch"));
            if (!pt::device_matches(condition,device.uuid))
                continue;
            if (crt && !crt_cap) continue;
            const bool weighted = pt::text(row,"ntt_type") == pt::weighted_ntt_type;
            if (p > pt::optional_uint(row,"max_exp")) continue;
            const bool modern = row.count("sample_target_ms") || row.count("quality");
            if (modern && !compatible_workload(row,request,window)) continue;
            if (!modern && window && !pt::is_runtime_stage1_ntt(row)) continue;
            const bool runtime = pt::is_runtime_stage1_ntt(row);
            if (runtime && (uint(row,"naf_window") != window ||
                            pt::text(row,"curve") != curve_name(request)))
                continue;
            const auto rate = real(row,"iter_per_s");
            const auto incumbent = eligible.find(batch);
            bool usable = false;
            if (crt) {
                const auto plan = decode_crt(row,exec.ntt,p,batch,window,true);
                usable = plan && reusable_crt_memory(row,device,p,batch,window,exec.naf_memory_mb,plan->options);
            }
            for (unsigned mode = 0; !crt && mode < CandidateCount; ++mode) {
                const auto& shape = shapes[mode];
                if (!shape || batch>capacities[mode].max_curves || shape->options.weighted()!=weighted) continue;
                auto& hint_options = probe_hints[mode];
                const bool better_hint = remaining > 1 && remaining <= capacities[mode].max_curves &&
                    (!hint_options || rate > hint_options->rate);
                if (!better_hint && rate <= best_rate &&
                    (batch > cap || (incumbent != eligible.end() && rate <= incumbent->second.rate))) continue;
                const auto match = modern || runtime ? TuneMatch::LayoutHint : TuneMatch::Exact;
                auto decoded = decode(row,shape->shape,p,batch,shape->options);
                if (!decoded || (modern && !production_quality(row,device,p,batch,decoded->options,window,match)))
                    continue;
                usable = true;
                if (better_hint) {
                    if (batch != remaining) decoded->options.uses = {};
                    hint_options = std::move(decoded);
                }
            }
            if (!usable) continue;
            if (rate > best_rate) {
                best_batch = batch;
                best_rate = rate;
            }
            if (batch > cap) continue;
            auto& value = eligible[batch];
            if (rate > value.rate) {
                value = {rate,1};
                runtime_winner[batch] = runtime;
            }
        }
    } catch (const std::exception& e) {
        ecm_ts_fprintf(stderr, "Stage1 NTT batch tune read: %s\n", e.what());
    }
    unsigned selected = 0;
    const char* source = "default";
    unsigned fallback_cap = cap;
    const bool legacy = exec.ntt.batch_policy.legacy();
    unsigned probed = 0;
    if (remaining > 1 && remaining <= cap && best_rate > 0) {
        const double target = best_rate * (exec.ntt.batch_target_percent / 100.0);
        const auto exact = eligible.find(remaining);
        double rate = exact == eligible.end() ? 0 : exact->second.rate;
        const bool probe = exact == eligible.end() && exec.ntt.runtime_enabled && !exec.ntt.tune_file.empty() &&
            std::any_of(probe_hints.begin(),probe_hints.end(),[](const auto& hint) { return hint.has_value(); });
        if (probe) {
            const ecm_stage1::NttTuneGrid grid;
            ecm_log_accent(EcmLogAccent::Subtitle,
                "stage1_ntt_batch_probe: p=%u naf=%u batch=%u best_batch=%u target_ms=%u\n",
                p,window,remaining,best_batch,grid.group_ms);
            TuneNafSamples naf_samples{uint64_t(request.b1), nullptr, request.options.persistence.exponent_cache_dir};
            TuneMatrix matrix(device,request,p,window,db,naf_samples,grid);
            try {
                for (const auto& hint : probe_hints) {
                    if (!hint) continue;
                    rate = std::max(rate,matrix.sample(hint->options,remaining,SamplePhase::Coarse,nullptr,0,true).rate);
                }
            } catch (const Cancelled&) {
                return std::min(cap,64u);
            }
            try { matrix.flush(); }
            catch (const std::exception& e) { ecm_ts_fprintf(stderr,"Stage1 NTT tune write: %s\n",e.what()); }
            if (rate > 0) {
                eligible[remaining] = {rate,1};
                runtime_winner[remaining] = false;
                probed = remaining;
            }
            if (legacy)
                ecm_ts_fprintf(stdout,"stage1_ntt_batch_probe_done: batch=%u iter_per_s=%.3f best_iter_per_s=%.3f "
                               "target_iter_per_s=%.3f status=%s\n",remaining,rate,best_rate,target,
                               rate >= target ? "accepted" : rate > 0 ? "below_target" : "unavailable");
            else ecm_ts_fprintf(stdout,"stage1_ntt_batch_probe_done: batch=%u iter_per_s=%.3f status=%s\n",
                                remaining,rate,rate > 0 ? "measured" : "unavailable");
        }
        if (legacy && rate >= target) {
            selected = remaining;
            source = probe ? "request_probe" : runtime_winner.at(remaining) ? "production" : "tune";
        } else if (legacy && rate > 0) {
            eligible.erase(remaining);
            fallback_cap = remaining - 1;
        }
    }
    // With a cap, apply the full-request preference only after latency filtering.
    const unsigned full = legacy ? selected : (remaining == cap ? remaining : 0u);
    const auto choice = choose_ntt_batch(batch_rates(eligible),exec.ntt,full);
    if (!selected) {
        const unsigned tuned = choice.batch;
        const unsigned wave = ntt_wave_unit(device, exec.ntt, exec.ntt.length, false);
        const unsigned fallback_snapped = exec.ntt.edwards_crt_type()
            ? ecm_stage1::snap_batch_to_wave(fallback_cap, wave)
            : std::min(fallback_cap, 64u);
        selected = tuned ? tuned : fallback_snapped;
        if (choice.rate) source = tuned == probed ? "request_probe" : runtime_winner.at(tuned) ? "production" : "tune";
        if (!tuned && exec.ntt.runtime_enabled && !exec.ntt.tune_file.empty() && remaining > cap) {
            selected = exec.ntt.edwards_crt_type() ? ecm_stage1::snap_batch_to_wave(cap, wave) : cap;
            source = "production_trial";
        }
    }
    ecm_ts_fprintf(stdout, "stage1_ntt_batch_selection: source=%s p=%u remaining=%u batch=%u capacity=%u "
                   "linear_capacity=%u weighted_capacity=%u ms=%.3f%s\n",
                   source, p, remaining, selected, cap, linear_cap, weighted_cap, 1000 * (now_s() - started),
                   choice.details(exec.ntt).c_str());
    log_batch_span("select_batch",span_started);
    return selected;
}

void record_production_sample(const ecm_stage1::Stage1Request& request, const Plan& plan, const Run& run,
                              unsigned valid, unsigned batch, double compute_seconds) {
    const auto& exec = request.options.execution;
    if (!exec.ntt.runtime_enabled || !exec.ntt.observe_batch || exec.ntt.tune_file.empty() || !valid || !run.completed_bits || run.device_ms.empty() ||
        !(run.device_ms.front() > 0) || !(compute_seconds > 0) || request.b1 < 2)
        return;
    const auto p = ecm_stage1::ntt_arithmetic_bits(request.modulus, request.options);
    if (plan.edwards_crt_type == 21 && (!(plan.dataflow & Edwards2XYFrequency) ||
        !ecm_stage1::edwards_crt21_tune_eligible(unsigned(p),plan.length,exec.ntt.bpw))) return;
    try {
        // Device identity is queried by the normal selector as well. Read the
        // recorded budget from the observed run rather than its teardown state.
        const auto device = device_info(exec.device_index, exec.ntt.memory_mib);
        const double rate = double(valid) * run.completed_bits * 1000 / run.device_ms.front();
        const double compute_rate = valid / compute_seconds;
        auto row = encode(Measurement{batch, plan, run.device_ms, run.owned_bytes, run.observed_bytes,
                                      run.budget_bytes, run.dictionary_spectra_bytes + run.dictionary_workspace_bytes}, run.completed_bits);
        row["benchmark_kind"] = pt::quoted(pt::stage1_runtime_ntt_kind);
        row["curve"] = pt::quoted(curve_name(request));
        row["reference_bits"] = std::to_string(p);
        row["b1"] = std::to_string(uint64_t(std::floor(request.b1 + 0.0001)));
        row["naf_window"] = std::to_string(naf_window(request));
        row["iter_per_s"] = pt::numeric(rate);
        row["curves_per_s"] = pt::numeric(compute_rate);
        const auto store_span = std::chrono::steady_clock::now();
        const double store_started = now_s();
        persist(exec.ntt.tune_file, device, {std::move(row)}, {}, false, true);
        log_batch_span("tune_write",store_span);
        ecm_ts_fprintf(stdout, "stage1_ntt_production_sample: batch=%u valid_curves=%u iter_per_s=%.3f "
            "curves_per_s=%.6f compute_seconds=%.6f persist_ms=%.3f\n", batch, valid, rate, compute_rate, compute_seconds,
            1000 * (now_s() - store_started));
    } catch (const std::exception& e) {
        ecm_ts_fprintf(stderr, "Stage1 NTT production tune write: %s\n", e.what());
    }
}

} // namespace ecm_mersenne_ntt
