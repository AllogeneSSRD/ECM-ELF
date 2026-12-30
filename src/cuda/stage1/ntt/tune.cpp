// CUDA Stage1 NTT tuning command, common measurements and persisted records.
#include "tune_internal.h"
#include "cuda/ntt/runtime.h"
#include "../../runtime/tune_device.h"
#include "common/stage1/ntt/adaptive_tune.h"
#include "common/stage1/ntt/batch_timing.h"
#include "common/stage1/ntt/naf_tune.h"
#include "common/stage1/ntt/dictionary.h"
#include "common/stage1/cached_scalar.h"
#include "common/stage1/edwards/memory.h"
#include "crt_edwards.h"
#include "dictionary_layout.h"
#include "edwards_tune_store.h"
#include "pm1_crt.h"
#include "pm1_crt32.h"
#include "pm1_prpll.h"
#include "profiles.h"
#include "prpll_cache.h"
#include "ecm/stage1/ntt_target.h"
#include "ecm/stage1/bounds.h"
#include "ecm/stage1/scalar.h"
#include "ecm/stage1/ntt_shape_text.h"
#include "ecm/stage1/prpll_uses.h"
#include "io/tune_file.h"
#include "common/stage2/planning/tune_portable.h"
#include "ecm/stage1/ntt_sizes.h"
#include "ecm/platform/logging.h"
#include "ecm/platform/stop.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iterator>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace ecm_mersenne_ntt::tuning {

// Device and profile input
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
        if (is_pm1_crt32_type(opts.type_pm1))
            return pm1_crt32_wave_unit(device.index);
        if (is_prpll_type(opts.type_pm1))
            return 1u;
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

pt::Profile load_profile(const std::filesystem::path& path, const ecm_io::TuneFileWriter* writer) {
    if (path.empty())
        return {};
    pt::discover_devices();
    const auto bytes = writer ? writer->read() : ecm_io::read_tune_file(path);
    if (bytes)
        return pt::Profile::parse(*bytes, false, path);
    const auto legacy = path.parent_path() / "stage2_ecm_tune.toml";
    if (path.filename() == "tune.toml")
        if (const auto prior = ecm_io::read_tune_file(legacy))
            return pt::Profile::parse(*prior, false, legacy);
    return {};
}

unsigned tile_log(unsigned length) {
    return ecm_stage1::stage1_ntt_length_log(ecm_stage1::stage1_ntt_radix2_length(length));
}

// Plan descriptions and measurement records
static unsigned linear_exponent_limit(unsigned length, unsigned bpw) {
    unsigned lo = 0, hi = (length - 1) / 2;
    while (lo < hi) {
        const unsigned mid = lo + (hi - lo + 1) / 2;
        if (exact_ok_terms(mid, bpw))
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo * bpw;
}

static ecm_stage1::NttPfaCode pfa_code(const Plan& plan) {
    using Code = ecm_stage1::NttPfaCode;
    if (plan.dataflow & Radix5ForwardOuter)
        return Code::FusedOuter;
    if (plan.dataflow & CoalescedRadix5)
        return Code::Coalesced;
    return plan.dataflow & PfaRadix5 ? Code::Direct : Code::None;
}

void table_header(bool diagnostics) {
    ecm_ts_fprintf(stdout, "%6s %7s %-22s %5s %11s %11s %7s %6s %11s%s %s\n", "length", "max_exp", "ntt_shape",
                   "batch", "iter/s", "graph_steps", "GPU ms", "steps", "steps/block",
                   diagnostics ? " dataflow" : "", "pipeline");
}

void print_measurement(const Measurement& m, bool diagnostics, const char* batch_unit) {
    const auto& p = m.plan;
    const auto shape = tune_shape_descriptor(p);
    const auto batch = std::to_string(m.batch) + batch_unit;
    ecm_ts_fprintf(stdout, "%6u %7u %-22s %5s %11.3f %11u %7.3f %6u %11u%s %s\n", p.length, p.max_exp,
                   shape.c_str(), batch.c_str(), m.throughput() * m.steps, p.window, m.group_ms(), m.steps,
                   m.steps / m.blocks, ntt_dataflow_suffix(p, diagnostics).c_str(), ntt_pipeline(p).c_str());
}

static void apply_radix5_layout(Stage1NttOptions& options, unsigned flow) {
    using Layout = Stage1NttOptions::MixedLayout;
    options.mixed_layout = flow & CoalescedRadix5 ? Layout::Coalesced
                           : flow & PfaRadix5     ? Layout::Pfa
                                                  : Layout::Twiddle;
    options.fused_radix5_inverse = (flow & Radix5InverseLimbSums) != 0;
    options.fused_radix5_forward = (flow & Radix5ForwardOuter) != 0;
}

static NttConvolution crt_convolution(unsigned type) {
    return type == 13 ? NttConvolution::Crt13 : type == 21 ? NttConvolution::Crt21 : NttConvolution::Crt20;
}

static const char* tune_ntt_type(const Plan& plan) {
    if (plan.edwards_crt_type == 13)
        return pt::crt13_ntt_type;
    if (plan.edwards_crt_type == 20)
        return pt::crt20_ntt_type;
    if (plan.edwards_crt_type == 21)
        return pt::crt21_ntt_type;
    return plan.weighted ? pt::weighted_ntt_type : pt::linear_ntt_type;
}

Stage1NttOptions fixed_plan(Stage1NttOptions o, const Plan& plan) {
    if (ecm_stage1::stage1_ntt_radix5(plan.length))
        apply_radix5_layout(o, plan.dataflow);
    o.convolution = plan.weighted ? NttConvolution::Weighted : NttConvolution::Linear;
    o.length = plan.length;
    // Weighted CRT recalculates digit widths for the exponent under the configured cap.
    if (!ecm_stage1::is_edwards_weighted_crt(plan.edwards_crt_type))
        o.bpw = plan.bpw;
    o.tile = plan.tile;
    o.outer_max = plan.outer_max;
    o.window = int(plan.window);
    o.warp_tail = int(plan.warp_tail);
    o.uses = plan.uses;
    if (plan.edwards_crt_type) {
        o.convolution = crt_convolution(plan.edwards_crt_type);
        o.crt_fusion = plan.dataflow & Edwards2XYFrequency ? Stage1NttOptions::CrtFusion::FourWay
                                                           : Stage1NttOptions::CrtFusion::Separate;
    }
    return o;
}

Fields encode_measurement(const Measurement& m, unsigned iterations) {
    const auto& plan = m.plan;
    Fields row{{"length", std::to_string(plan.length)},
               {"max_exp", std::to_string(plan.max_exp)},
               {"iter_per_s", pt::numeric(m.throughput() * iterations)},
               {"batch", std::to_string(m.batch)},
               {"ntt_type", pt::quoted(tune_ntt_type(plan))},
               {"bpw", std::to_string(plan.bpw)},
               {"tile", std::to_string(plan.tile)},
               {"max_radix_bits", std::to_string(plan.outer_max)},
               {"passes_forward", std::to_string(plan.passes)},
               {"forward", pt::quoted(plan.forward)},
               {"inverse", pt::quoted(plan.inverse)},
               {"graph_bits", std::to_string(plan.window)},
               {"warp_tail", std::to_string(plan.warp_tail)},
               {"dataflow", std::to_string(plan.dataflow)},
               {"repeats", std::to_string(m.ms.size())},
               {"ntt_memory_bytes", std::to_string(m.owned)},
               {"naf_memory_bytes", std::to_string(m.naf_memory)},
               {"peak_bytes", std::to_string(std::max(m.owned, m.observed))},
               {"budget_bytes", std::to_string(m.budget)}};
    if (!plan.uses.empty())
        row["uses"] = pt::quoted(plan.uses.text());
    pt::stamp_provenance(row);
    return row;
}

static std::vector<Fields> compact_batch_rows(std::vector<Fields> rows, const std::string& search,
                                              BatchSelection selection = {});

// Profile updates
void save_measurements(const std::string& path, const Device& device, std::vector<Fields> rows,
                       const std::string& replace_scope, bool partial, bool observation,
                       const std::string& forced_search, const ecm_stage1::Stage1Request* request,
                       BatchSelection selection) {
    if (path.empty() || rows.empty())
        return;
    ecm_io::TuneFileWriter writer{std::filesystem::path(path)};
    auto production = load_profile(std::filesystem::path(path), &writer);
    // Goldilocks searches keep their batch/Graph search state in the same
    // device-local history as CRT. Paired decisions stay in production.
    const bool gold_search =
        !partial && !replace_scope.empty() && !selection.crt_batch_first && edwards_store::managed(rows.front());
    pt::Profile gold_history;
    if (gold_search)
        gold_history = edwards_store::history(path);
    const bool gold_imported = gold_search && edwards_store::import_legacy(gold_history, production);
    auto& db = gold_search ? gold_history : production;
    // Short probes can flush both Goldilocks and CRT samples together.
    const auto split =
        partial || gold_search ? rows.end() : std::stable_partition(rows.begin(), rows.end(), [](const Fields& r) {
            return !edwards_store::managed(r);
        });
    if (split != rows.end()) {
        auto history = edwards_store::history(path);
        const bool imported = edwards_store::import_legacy(history, db);
        const auto id = std::to_string(history.condition({{"uuid_hex", pt::quoted(device.uuid)}}));
        std::vector<Fields> samples(std::make_move_iterator(split), std::make_move_iterator(rows.end()));
        rows.erase(split, rows.end());
        for (auto& row : samples)
            row["condition"] = id;
        if (selection.crt_batch_first) {
            pt::Profile merged;
            merged.conditions = history.conditions;
            auto& prior = history.stage1_ntt;
            for (auto& old : prior) {
                if (old.at("condition") != id || !old.count("batch_search") ||
                    pt::text(old, "batch_scope") != replace_scope)
                    continue;
                if (request && pt::text(old, "batch_search") == forced_search &&
                    fits_recorded_memory(old, device, *request)) {
                    merged.update_stage1_ntt(std::move(old));
                    old.clear();
                } else
                    edwards_store::retire(old);
            }
            prior.erase(std::remove_if(prior.begin(), prior.end(), [](const Fields& row) { return row.empty(); }),
                        prior.end());
            for (auto& sample : samples)
                merged.update_stage1_ntt(std::move(sample));
            samples = compact_batch_rows(std::move(merged.stage1_ntt), forced_search, selection);
        }
        for (auto& sample : samples)
            history.update_stage1_ntt(std::move(sample));
        for (auto& row : rows) {
            row["condition"] = std::to_string(db.condition({{"uuid_hex", pt::quoted(device.uuid)}}));
            db.update_stage1_ntt(std::move(row), observation);
        }
        edwards_store::publish(path, writer, db, history, imported);
        return;
    }
    for (auto& row : rows)
        if (pt::edwards_crt_type(row))
            row["min_exp"] = std::to_string(pt::crt_min_exp(row));
    const auto condition = std::to_string(db.condition({{"uuid_hex", pt::quoted(device.uuid)}}));
    for (auto& row : rows)
        row["condition"] = condition;
    if (!replace_scope.empty()) {
        const auto belongs = [&](const Fields& r) {
            return r.at("condition") == condition && r.count("batch_scope") &&
                   pt::text(r, "batch_scope") == replace_scope;
        };
        if (pt::stage1_paired(rows.front())) {
            db.stage1_ntt.erase(std::remove_if(db.stage1_ntt.begin(), db.stage1_ntt.end(), belongs),
                                db.stage1_ntt.end());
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
                if (belongs(old) && old.count("batch_search") && pt::text(old, "batch_search") == forced_search &&
                    fits_recorded_memory(old, device, *request))
                    merged.update_stage1_ntt(old);
            for (auto& row : rows)
                merged.update_stage1_ntt(std::move(row));
            rows = compact_batch_rows(std::move(merged.stage1_ntt), forced_search, selection);
        }
        // An unselected batch normally stays out of a compact search. Keep
        // measuring published decisions, and retain new memory/rate tradeoffs.
        const auto less = [](const Fields& a, const Fields& b) {
            return pt::matrix_row_less(a, b, pt::ntt_row_order);
        };
        pt::Profile alternatives;
        alternatives.conditions = db.conditions;
        for (const auto& row : rows)
            if (!row.count("batch_scope"))
                alternatives.update_stage1_ntt(row);
        std::map<Fields, unsigned, decltype(less)> counts(less);
        for (const auto& row : alternatives.stage1_ntt)
            ++counts[row];
        for (const auto& old : db.stage1_ntt) {
            const auto it = counts.find(old);
            if (it != counts.end() &&
                (!belongs(old) || old.count("batch_search") || pt::optional_uint(old, "explicit_batch")))
                ++it->second;
        }
        rows.erase(
            std::remove_if(rows.begin(), rows.end(),
                           [&](const Fields& row) { return !row.count("batch_scope") && counts.at(row) < 2; }),
            rows.end());
        // Superseded search roles expire, but their measurements can still
        // be the best choice under another memory budget.
        db.stage1_ntt.erase(std::remove_if(db.stage1_ntt.begin(), db.stage1_ntt.end(),
                                           [&](const Fields& old) {
                                               return belongs(old) && !old.count("batch_search") &&
                                                      !pt::optional_uint(old, "explicit_batch");
                                           }),
                            db.stage1_ntt.end());
        for (auto& old : db.stage1_ntt)
            if (belongs(old))
                for (const char* key : {"batch_scope", "batch_search", "batch_roles", "capacity_iter_per_s"})
                    old.erase(key);
    }
    for (auto& row : rows)
        db.update_stage1_ntt(std::move(row), observation);
    if (gold_search)
        edwards_store::publish(path, writer, production, db, gold_imported);
    // A partial search resumes into UUID-local history, including the
    // original budget validation. Project only completed production rows.
    else
        writer.write(partial ? db.serialize(false) : db.production_bytes(!observation));
}

// Calibration
static void prepare_naf_blocks(NafSample& sample) {
    auto blocks = ecm_stage1::ntt_tune::naf_blocks(sample.digits, sample.columns, sample.nonzero);
    for (auto& block : blocks)
        sample.blocks.push_back({block.steps, block.span, block.nonzero, std::move(block.digits)});
}

const NafSample& TuneNafSamples::get(unsigned window) {
    const auto found = windows_.find(window);
    if (found != windows_.end())
        return found->second;
    std::optional<EcmEdwardsNaf> encoding;
    if (!encoded_) {
        if (!mpz_sgn(scalar_.v)) {
            const bool ready = cache_dir_.empty()
                                   ? ecm_build_lcm_exponent(scalar_.v, b1_, 48)
                                   : ecm_stage1::prepare_cached_scalar(scalar_.v, double(b1_), 48, cache_dir_);
            if (!ready)
                throw std::runtime_error("cannot build tune scalar");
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
    sample.nonzero =
        unsigned(std::count_if(sample.digits.begin(), sample.digits.end(), [](auto digit) { return digit != 0; }));
    prepare_naf_blocks(sample);
    ecm_log_accent(EcmLogAccent::Subtitle,
                   "stage1_ntt_naf_sample: b1=%llu naf=%u columns=%u sampled=%u nonzero=%u\n",
                   static_cast<unsigned long long>(b1_), window, sample.columns, bits, sample.nonzero);
    return windows_.emplace(window, std::move(sample)).first->second;
}

Calibration::Calibration(const Device& device, unsigned p, unsigned bits)
    : device_(device), p_(p), bits_(bits), scalar_((bits + 31) / 32) {
    std::mt19937 random(0x67ae128bu);
    for (auto& word : scalar_)
        word = random();
    for (unsigned steps = 4; steps < bits; steps *= 2)
        binary_blocks_.push_back({steps, 0, 0, {}});
    binary_blocks_.push_back({bits, 0, 0, {}});
}

void Calibration::native(unsigned window, const NafSample& sample, size_t dictionary_limit,
                         const Stage1NttOptions& options) {
    window_ = window;
    dictionary_limit_ = dictionary_limit;
    naf_sample_ = &sample;
    const unsigned words = (p_ + 31) / 32;
    bool use_gpu = !options.edwards_crt_type() &&
                   ecm_edwards::ntt::prefer_device_dictionary(p_, 1, window, options.naf_gpu_min_bits);
    const bool report_setup = use_gpu || options.naf_gpu_min_bits || p_ >= (1u << 20);
    const double started = now_s();
    if (report_setup)
        ecm_log_accent(EcmLogAccent::Subtitle, "stage1_ntt_dictionary: p=%u naf=%u entries=%u preparing\n", p_,
                       window, 1u << (window - 2));
    dictionary_.resize(size_t(4u << (window - 2)) * words);
    ecm_edwards::Integer n, d, x, y, a24, factor;
    mpz_setbit(n.v, p_);
    mpz_sub_ui(n.v, n.v, 1);
    // Represent the neutral point as (0:u:u). Dense coordinates exercise
    // normal reduction costs from the first doubling of a short sample.
    std::mt19937 random(0x1f83d9abu);
    projective_unit_.resize(words);
    do {
        std::generate(projective_unit_.begin(), projective_unit_.end(), [&] { return random(); });
        if (p_ % 32)
            projective_unit_.back() &= (1u << (p_ % 32)) - 1;
        mpz_import(y.v, words, -1, sizeof(uint32_t), 0, 0, projective_unit_.data());
        mpz_gcd(factor.v, y.v, n.v);
    } while (mpz_cmp_ui(factor.v, 1) != 0);
    ecm_edwards::MersenneConstruction context(n.v);
    const auto build = [&] {
        if (use_gpu) {
            std::vector<uint32_t> seed(3ull * words);
            auto* dst = seed.data();
            for (mpz_srcptr coordinate : {x.v, y.v, d.v}) {
                mpz_export(dst, nullptr, -1, sizeof(uint32_t), 0, 0, coordinate);
                dst += words;
            }
            EdwardsNaf naf{window, sample.digits, seed, dictionary_limit, true};
            naf.affine_output = &dictionary_;
            try {
                const auto prep = edwards_naf(device_.index, p_, 1, seed, naf, options, Control{});
                return prep.dictionary_status.at(0) == 0;
            } catch (const BudgetError&) {
                use_gpu = false;
            }
        }
        return ecm_edwards::ntt::affine_dictionary(dictionary_, 1, 0, words, window, x.v, y.v, d.v, n.v,
                                                   factor.v) == ecm_edwards::Setup::Ready;
    };
    for (unsigned sigma = 26; sigma < 42; ++sigma) {
        if (ecm_stage1_stop_requested())
            throw Cancelled();
        if (ecm_edwards::construct(d.v, x.v, y.v, a24.v, factor.v, sigma, n.v, &context) ==
                ecm_edwards::Setup::Ready &&
            build())
            break;
        if (sigma != 41)
            continue;
        // An order-four point also has a valid affine table over this ring.
        ecm_log_accent(EcmLogAccent::Subtitle, "stage1_ntt_probe: p=%u using order-four calibration point\n", p_);
        use_gpu = false;
        ecm_edwards::ntt::order_four_calibration_dictionary(dictionary_, words, n.v);
    }
    if (report_setup)
        ecm_log_accent(EcmLogAccent::Subtitle, "stage1_ntt_dictionary: p=%u naf=%u builder=%s setup_ms=%.3f\n", p_,
                       window, use_gpu ? "gpu" : "host", 1000 * (now_s() - started));
}

Measurement Calibration::measure(unsigned batch, const Stage1NttOptions& options, unsigned samples,
                                 unsigned target_ms, unsigned fixed_naf_steps) {
    if (ecm_stage1_stop_requested())
        throw Cancelled();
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
        auto block =
            std::upper_bound(pool.begin(), pool.end(), fixed_naf_steps,
                             [](unsigned steps, const TuneBlock& candidate) { return steps < candidate.steps; });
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
                          active.begin() + slot * stride + size_t(lane) * words);
        const size_t slots = dictionary_.size() / words;
        if (batch > 1 && slots * stride > ecm_edwards_memory::ntt_host_budget() / sizeof(uint32_t))
            throw BudgetError("calibration host dictionary exceeds available memory");
        std::vector<uint32_t> table(batch > 1 ? slots * stride : 0);
        for (size_t i = 0; batch > 1 && i < slots; ++i)
            for (unsigned lane = 0; lane < batch; ++lane)
                std::copy_n(dictionary_.data() + i * words, words, table.data() + i * stride + lane * words);
        EdwardsNaf naf{window_, naf_sample_->digits, batch == 1 ? dictionary_ : table, dictionary_limit_};
        run = options.edwards_crt_type()
                  ? edwards_crt_naf(device_.index, p_, batch, active, naf, options, control, samples)
                  : edwards_naf(device_.index, p_, batch, active, naf, options, control, samples);
    } else {
        for (unsigned slot = 0; slot < 6; ++slot) {
            std::mt19937 random(0x67ae128bu + slot);
            auto first = active.begin() + slot * stride;
            for (unsigned lane = 0; lane < batch; ++lane, first += words) {
                std::generate_n(first, words, [&] { return random(); });
                if (p_ % 32)
                    first[words - 1] &= (1u << (p_ % 32)) - 1;
                *first &= 0xfffffffeu; // Keep every residue below M.
            }
        }
        run = ladder(device_.index, p_, batch, active, scalar_, bits_, options, control, samples);
    }
    m.blocks = run.blocks_per_sample;
    if (run.stopped)
        throw Cancelled();
    const auto& block = blocks[run.sample_block_index];
    m.pool_steps = pool.back().steps;
    m.steps = block.steps * m.blocks;
    m.sample_nonzero = block.nonzero;
    auto& reference = references_[block.steps];
    const auto common = reference.size();
    if (common < batch)
        reference.resize(batch);
    for (unsigned slot = 0; slot < (window_ ? 3u : 4u); ++slot) {
        for (unsigned lane = 0; lane < batch; ++lane) {
            const auto* coordinate = run.points.data() + slot * stride + size_t(lane) * words;
            const std::string_view bytes(reinterpret_cast<const char*>(coordinate), words * sizeof(*coordinate));
            const auto hash = std::hash<std::string_view>{}(bytes);
            if (lane < common && hash != reference[lane][slot])
                throw std::runtime_error("NTT tune endpoint mismatch at length=" + std::to_string(m.plan.length) +
                                         " columns=" + std::to_string(block.steps) +
                                         " curve=" + std::to_string(lane) + " coordinate=" + std::to_string(slot));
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

// Candidate shapes
unsigned candidate_mode(bool weighted, unsigned length) {
    if (!weighted)
        return Linear;
    if (ecm_stage1::stage1_ntt_radix3(length))
        return Cubic;
    return ecm_stage1::stage1_ntt_radix5(length) ? Mixed : Weighted;
}

std::optional<Candidate> make_candidate(unsigned p, Stage1NttOptions options, bool prefer_radix5,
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

// Older profiles can use a broader max_exp than the measured tier.
static bool same_edwards_tier(const Fields& row, unsigned p) {
    const auto n = unsigned(pt::optional_uint(row, "length"));
    const auto ref = unsigned(pt::optional_uint(row, "reference_bits"));
    if (n < 64 || !ref || ref == p || !pt::optional_uint(row, "naf_window") ||
        pt::text(row, "ntt_type") != pt::weighted_ntt_type)
        return true;
    return ecm_stage1::edwards_ntt_terms(ref, n) == ecm_stage1::edwards_ntt_terms(p, n);
}

std::optional<CachedPlan> decode_plan(const Fields& row, const Packing& shape, unsigned p, unsigned batch,
                                      const Stage1NttOptions& base) {
    using ecm_stage2::tune::uint;
    if (pt::edwards_crt_type(row))
        return {};
    const bool weighted = pt::text(row, "ntt_type") == pt::weighted_ntt_type;
    if (uint(row, "batch") != batch || uint(row, "length") != shape.length || weighted != base.weighted())
        return {};
    const unsigned tile = unsigned(uint(row, "tile")), outer = unsigned(uint(row, "max_radix_bits"));
    const auto window = int(uint(row, "graph_bits")), warp = int(uint(row, "warp_tail"));
    const auto fixed = layout_constraints(base, int(tile_log(shape.length)), false);
    if ((fixed.tile && tile != unsigned(fixed.tile)) || (fixed.outer && outer != unsigned(fixed.outer)) ||
        (fixed.window >= 0 && window != fixed.window) || (fixed.warp_tail == 0 && warp) ||
        (fixed.warp_tail == 1 && tile >= 5 && !warp))
        return {};
    if (weighted && base.tight_weighted_bound &&
        (p < pt::optional_uint(row, "min_exp") || !same_edwards_tier(row, p)))
        return {};
    auto o = base;
    o.length = shape.length;
    o.bpw = shape.bpw;
    o.tile = tile;
    o.outer_max = outer;
    o.window = window;
    o.warp_tail = warp;
    if (row.count("uses"))
        o.uses = ecm_stage1::parse_ntt_uses(pt::text(row, "uses"));
    if (ecm_stage1::stage1_ntt_radix5(shape.length) && row.count("dataflow")) {
        apply_radix5_layout(o, unsigned(uint(row, "dataflow")));
        if (o.fused_radix5_inverse && p / shape.length < radix5_limb_min_digit_bits)
            return {};
    }
    return CachedPlan{std::move(o), ecm_stage2::tune::real(row, "iter_per_s")};
}

unsigned naf_window(const ecm_stage1::Stage1Request& request) {
    return request.options.execution.selection.curve == ecm_stage1::CurveModel::Edwards
               ? unsigned(request.options.execution.naf_w)
               : 0;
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
    shapes[Linear] = make_candidate(p, options, false, bound);
    options.convolution = NttConvolution::Weighted;
    auto binary = make_candidate(p, options, false, bound);
    if (binary && !ecm_stage1::stage1_ntt_radix5(binary->shape.length))
        shapes[Weighted] = binary;
    auto mixed = make_candidate(p, options, true, bound);
    if (mixed && ecm_stage1::stage1_ntt_radix5(mixed->shape.length))
        shapes[Mixed] = mixed;
    if (!options.length && native_edwards) {
        // Consider the wide family once the preceding radix-5 length reaches its limit.
        constexpr std::pair<unsigned, unsigned> cubic_ranges[] = {{768, 13313},
                                                                  {1536, 26113},
                                                                  {3072, 63489},
                                                                  {6144, ntt_max_exp(5120, true, true) + 1},
                                                                  {12288, ntt_max_exp(10240, true, true) + 1},
                                                                  {24576, ntt_max_exp(20480, true, true) + 1},
                                                                  {49152, ntt_max_exp(40960, true, true) + 1},
                                                                  {98304, ntt_max_exp(81920, true, true) + 1},
                                                                  {196608, ntt_max_exp(163840, true, true) + 1}};
        for (const auto& [length, first] : cubic_ranges) {
            if (p < first || p > ecm_stage1::ntt_max_exp(length, true, options.tight_weighted_bound))
                continue;
            options.length = length;
            shapes[Cubic] = make_candidate(p, options, false, bound);
            break;
        }
        // The fastest family may change before the previous length runs
        // out of digits. Include the first usable length in each tier.
        if (options.tight_weighted_bound) {
            unsigned shortest = 0, covered = 0, next = Adjacent;
            for (const auto& size : ecm_stage1::ntt_sizes) {
                const auto n = size.length;
                if (n > p || (covered == 4 && 2 * n > 3 * shortest))
                    break;
                if (n < 64 || p > size.edwards)
                    continue;
                const bool special = shortest && 2 * n <= 3 * shortest && (n == 32768 || n == 262144);
                const auto terms = ecm_stage1::edwards_ntt_terms(p, n);
                if (terms <= covered && !special)
                    continue;
                options.length = n;
                const auto shape = make_candidate(p, options, ecm_stage1::stage1_ntt_radix5(n), bound);
                if (!shape)
                    continue;
                if (!shortest)
                    shortest = n;
                covered = std::max(covered, terms);
                auto slot = std::find_if(shapes.begin() + Weighted, shapes.end(), [n](const auto& existing) {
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
    try {
        return production_shapes(p, options, native_edwards);
    } catch (const std::invalid_argument&) {
        return {};
    }
}

std::vector<unsigned> crt_lengths(unsigned type) {
    using namespace ecm_stage1;
    if (type == 13)
        return {std::begin(crt_edwards_linear_lengths), std::end(crt_edwards_linear_lengths)};
    return {std::begin(crt_edwards_weighted_lengths), std::end(crt_edwards_weighted_lengths)};
}

std::vector<Stage1NttOptions> crt_candidates(unsigned p, const Stage1NttOptions& base, unsigned type,
                                             ecm_stage1::TuneRange lengths, bool compare_fusion) {
    using namespace ecm_stage1;
    using Fusion = Stage1NttOptions::CrtFusion;
    std::vector<Stage1NttOptions> result;
    for (const unsigned length : crt_lengths(type)) {
        if (!lengths.contains(length) || (base.length && base.length != length))
            continue;
        if (type == 21 && !edwards_crt21_tune_eligible(p, length, base.bpw))
            continue;
        const auto packing = edwards_crt_packing(type, p, length, base.bpw);
        if (!packing)
            continue;
        auto options = base;
        options.convolution = crt_convolution(type);
        options.length = length;
        if (type == 13)
            options.bpw = packing->bpw;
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

std::vector<Stage1NttOptions> short_crt_candidates(unsigned p, const Stage1NttOptions& base, unsigned type,
                                                   bool compare_fusion) {
    using Fusion = Stage1NttOptions::CrtFusion;
    auto candidates = crt_candidates(p, base, type, {}, compare_fusion);
    if (candidates.empty())
        return candidates;
    const auto shortest = candidates.front().length;
    const auto first_fused = std::find_if(candidates.begin(), candidates.end(),
                                          [](const auto& plan) { return plan.crt_fusion == Fusion::FourWay; });
    const auto fused_length = first_fused == candidates.end() ? 0 : first_fused->length;
    candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                    [&](const auto& plan) {
                                        return plan.length != shortest &&
                                               (plan.length != fused_length || plan.crt_fusion != Fusion::FourWay);
                                    }),
                     candidates.end());
    return candidates;
}

std::optional<CachedPlan> decode_crt(const Fields& row, const Stage1NttOptions& base, unsigned p, unsigned batch,
                                     unsigned window, bool observations) {
    using ecm_stage2::tune::uint;
    using ecm_stage1::edwards_crt_packing;
    const auto type = pt::edwards_crt_type(row);
    if (!type || (!pt::is_stratified_naf(row) && !(observations && pt::is_runtime_stage1_ntt(row))) ||
        p < (row.count("min_exp") ? uint(row, "min_exp") : pt::crt_min_exp(row)) || p > uint(row, "max_exp") ||
        uint(row, "batch") != batch || uint(row, "naf_window") != window ||
        (base.edwards_crt_type() && base.edwards_crt_type() != type) ||
        (base.length && base.length != uint(row, "length")) ||
        (base.window >= 0 && unsigned(base.window) != uint(row, "graph_bits")))
        return {};
    const auto length = unsigned(uint(row, "length"));
    const auto flow = unsigned(uint(row, "dataflow"));
    if (type == 21 &&
        (flow != Edwards2XYFrequency || !ecm_stage1::edwards_crt21_tune_eligible(p, length, base.bpw)))
        return {};
    const auto packing = edwards_crt_packing(type, p, length, base.bpw);
    if (!packing)
        return {};
    Plan plan{};
    plan.edwards_crt_type = type;
    plan.length = length;
    plan.bpw = packing->bpw;
    plan.window = unsigned(uint(row, "graph_bits"));
    plan.dataflow = flow;
    if (row.count("uses"))
        plan.uses = ecm_stage1::parse_ntt_uses(pt::text(row, "uses"));
    // Legacy Type20 rows timed four spectra, including at smaller exponents.
    if (type == 20 && plan.uses[ecm_stage1::NttUse::MixedThree] == ecm_stage1::NttUses::automatic &&
        p <= ecm_stage1::crt20_mixed_max_exp(length, base.bpw))
        plan.uses[ecm_stage1::NttUse::MixedThree] = 0;
    return CachedPlan{fixed_plan(base, plan), ecm_stage2::tune::real(row, "iter_per_s")};
}

// Requested lengths and capacity
std::vector<TuneSize> plan_tune_lengths(const Stage1NttOptions& options, const ecm_stage1::NttTuneGrid& grid,
                                        bool native_edwards) {
    using namespace ecm_stage1;
    const bool tight = native_edwards && options.tight_weighted_bound;
    std::vector<TuneSize> plan;
    for (const auto& size : ntt_sizes) {
        if (!grid.length.contains(size.length) || (options.length && options.length != size.length))
            continue;
        for (const bool weighted : {false, true}) {
            if (!grid.accepts_type(unsigned(weighted)))
                continue;
            if (!options.automatic() && options.weighted() != weighted)
                continue;
            const unsigned capacity = grid.pm1   ? ntt_max_exp(size.length, true, tight, true)
                                      : weighted ? (tight ? size.edwards : size.weighted)
                                                 : size.linear;
            if (!capacity)
                continue;
            unsigned limit = capacity;
            if (options.bpw)
                limit = std::min(limit, weighted ? size.length * options.bpw
                                                 : linear_exponent_limit(size.length, options.bpw));
            if (limit < stage1_ntt_min_exponent)
                continue;
            auto fixed = options;
            fixed.length = size.length;
            fixed.convolution = weighted ? NttConvolution::Weighted : NttConvolution::Linear;
            const auto mode = candidate_mode(weighted, size.length);
            const bool tiered = !grid.pm1 && tight && weighted && size.length >= 64;
            const auto add = [&](unsigned reference) {
                auto shape = make_candidate(reference, fixed, mode == Mixed,
                                            grid.pm1 ? WeightedBound::Pm1
                                            : tight  ? WeightedBound::UnsignedProducts
                                                     : WeightedBound::Conservative);
                if (!shape)
                    return;
                // Filter length families by physical capacity before sorting their tiers.
                TuneSize entry{capacity, reference, {}};
                entry.shapes[mode] = std::move(shape);
                plan.push_back(std::move(entry));
            };
            if (tiered) {
                const auto caps = edwards_ntt_limits(size.length);
                // The expanded exp grid also includes shorter neighbours.
                // Measure their highest tier, even below the requested interval.
                const auto lower = std::min(grid.exp.first, limit);
                const auto upper = grid.exp.last ? std::min(grid.exp.last, limit) : limit;
                unsigned first = size.length;
                for (const unsigned cap : {caps.four, caps.two, caps.single}) {
                    const auto last = std::min(upper, cap);
                    if (std::max(lower, first) <= last) {
                        // Short periods can enable a stronger formula exactly
                        // at the endpoint. Prefer a full period within this tier.
                        auto ref = last;
                        const auto floor = grid.exp.first > limit ? first : std::max(lower, first);
                        while (ref > floor && std::gcd(ref, size.length) != 1)
                            --ref;
                        add(ref);
                    }
                    first = cap + 1;
                }
            } else
                add(limit);
            // Preserve the independent pre-segmentation carry sample.
            constexpr auto carry_ref = 32 * (ntt_4096_segmented_min_words - 1);
            if (!grid.pm1 && native_edwards && weighted && size.length == 4096 && limit > carry_ref &&
                grid.exp.contains(carry_ref) && (!tiered || !grid.exp.last || grid.exp.last > carry_ref + 1))
                add(carry_ref);
        }
    }
    std::stable_sort(plan.begin(), plan.end(),
                     [](const TuneSize& a, const TuneSize& b) { return a.max_exp < b.max_exp; });
    if (grid.exp.first && !plan.empty()) {
        if (5 * plan.back().max_exp <= 4 * grid.exp.first)
            return {};
        const auto first_above = [&](unsigned scaled) {
            const auto it = std::find_if(plan.begin(), plan.end(),
                                         [&](const TuneSize& entry) { return 5 * entry.max_exp > scaled; });
            return it == plan.end() ? plan.back().max_exp : it->max_exp;
        };
        const unsigned first = first_above(4 * grid.exp.first), last = first_above(6 * grid.exp.last);
        plan.erase(
            std::remove_if(plan.begin(), plan.end(),
                           [&](const TuneSize& entry) { return entry.max_exp < first || entry.max_exp > last; }),
            plan.end());
    }
    if (!grid.pm1 && tight) {
        for (auto& entry : plan)
            for (const auto& shape : entry.shapes)
                if (shape && shape->options.weighted())
                    entry.max_exp = edwards_tune_max_exp(entry.reference_bits, shape->shape.length);
    }
    return plan;
}

std::array<BatchMemory, CandidateCount> production_capacity(const ecm_stage1::Stage1Request& request,
                                                            const Device& device, unsigned p, unsigned window,
                                                            const Candidates& shapes,
                                                            bool reserve_dictionary_workspace) {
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
        if (!shapes[mode])
            continue;
        const auto length = size_t(shapes[mode]->shape.length);
        // Reuse the real dispatcher's coefficient, tile and uses checks.
        // One lane suffices: the field count does not depend on batch size.
        unsigned fields = 4;
        if (entries && shapes[mode]->options.weighted()) {
            try {
                const auto plan = describe_dispatch(device, p, 1, shapes[mode]->options, window);
                if (plan.uses[ecm_stage1::NttUse::MixedThree] == 1)
                    fields = 3;
            } catch (const BudgetError&) {
                continue;
            }
        }
        const DictionaryLayout layout{entries, words, length, fields};
        const auto spectra = layout.spectra();
        const auto ladder = 88 * length + 128 * words;
        auto per_curve = ladder + spectra;
        const auto fixed = 160 * length + 32 * words + size_t(request.b1 / 4 + 16);
        size_t cap =
            std::min<size_t>(batch_limit, device.budget > fixed ? (device.budget - fixed) / per_curve : 0);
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
                prep + size_t(request.b1) * 5 <= host_budget)
                break;
            --cap;
        }
        capacities[mode] = {per_curve, device.device_budget, request.options.execution.ntt.memory_mib,
                            window ? dictionary_mb : 0u, unsigned(cap)};
    }
    return capacities;
}

// Recorded batches and dispatch compatibility
NttBatchRates batch_rates(const std::map<unsigned, BatchRate>& rows) {
    NttBatchRates samples;
    for (const auto& [batch, row] : rows)
        if (row.repeats)
            samples.add(batch, row.rate);
    return samples;
}

unsigned recommended_batch(const std::map<unsigned, BatchRate>& rows, unsigned percent) {
    Stage1NttOptions options;
    options.batch_target_percent = percent;
    return choose_ntt_batch(batch_rates(rows), options).batch;
}

void report_batch_policy(unsigned p, unsigned window, const NttBatchRates& rates,
                         const Stage1NttOptions& options) {
    const auto selected = choose_ntt_batch(rates, options);
    ecm_ts_fprintf(stdout, "stage1_ntt_recommendation: p=%u naf=%u selected_batch=%u%s\n", p, window,
                   selected.batch, (selected.details(options) + rates.evidence(selected.batch)).c_str());
}

// Ask the production dispatcher for its exact tile and arithmetic flags before
// reusing timings. This path allocates no device tables and runs no ladder.
Plan describe_dispatch(const Device& device, unsigned p, unsigned batch, const Stage1NttOptions& options,
                       unsigned window, size_t dictionary_budget) {
    Plan plan{};
    Control control;
    control.describe_only = true;
    control.describe = [&](const Plan& actual) { plan = actual; };
    if (window) {
        const std::vector<int16_t> digits;
        const std::vector<uint32_t> table;
        const EdwardsNaf naf{window, digits, table, dictionary_budget};
        if (options.edwards_crt_type())
            edwards_crt_naf(device.index, p, batch, {}, naf, options, control);
        else
            edwards_naf(device.index, p, batch, {}, naf, options, control);
    } else
        ladder(device.index, p, batch, {}, {}, 0, options, control);
    return plan;
}

bool compatible_workload(const Fields& row, const ecm_stage1::Stage1Request& request, unsigned window) {
    using ecm_stage2::tune::uint;
    return (row.count("sample_target_ms") || row.count("quality")) &&
           pt::text(row, "curve") == curve_name(request) && uint(row, "naf_window") == window;
}

bool fits_recorded_memory(const Fields& row, const Device& device, const ecm_stage1::Stage1Request& request) {
    const size_t naf_budget = size_t(request.options.execution.naf_memory_mb) * ecm_edwards_memory::mb;
    return ecm_stage2::tune::uint(row, "ntt_memory_bytes") <= device.budget &&
           (!naf_budget || pt::optional_uint(row, "naf_memory_bytes") <= naf_budget);
}

static bool same_workload(const Fields& row, const ecm_stage1::Stage1Request& request, unsigned window) {
    return compatible_workload(row, request, window) && row.count("benchmark_kind") &&
           pt::text(row, "benchmark_kind") == (window ? pt::stratified_naf_kind : pt::stage1_graph_ntt_kind);
}

bool same_dispatch(const Fields& row, const Plan& plan, bool pm1) {
    using ecm_stage2::tune::uint;
    auto uses = plan.uses;
    const auto saved = row.count("uses") ? pt::text(row, "uses") : std::string{};
    if (plan.edwards_crt_type == 20 && uses[ecm_stage1::NttUse::MixedThree] == 0 &&
        ecm_stage1::parse_ntt_uses(saved)[ecm_stage1::NttUse::MixedThree] == ecm_stage1::NttUses::automatic)
        uses[ecm_stage1::NttUse::MixedThree] = ecm_stage1::NttUses::automatic;
    return uint(row, "length") == plan.length &&
           (!plan.weighted || plan.edwards_crt_type || !pt::optional_uint(row, "naf_window") ||
            pt::optional_uint(row, "max_exp") == plan.max_exp) &&
           (!pm1 || uint(row, "bpw") == plan.bpw) && pt::text(row, "ntt_type") == tune_ntt_type(plan) &&
           row.count("dataflow") && uint(row, "dataflow") == plan.dataflow && saved == uses.text() &&
           uint(row, "tile") == plan.tile && uint(row, "max_radix_bits") == plan.outer_max &&
           uint(row, "graph_bits") == plan.window && uint(row, "warp_tail") == unsigned(plan.warp_tail) &&
           uint(row, "passes_forward") == plan.passes && pt::text(row, "forward") == plan.forward &&
           pt::text(row, "inverse") == plan.inverse;
}

bool reusable_dispatch(const Fields& row, const Device& device, unsigned p, unsigned batch,
                       const Stage1NttOptions& options, unsigned window) {
    try {
        return same_dispatch(row, describe_dispatch(device, p, batch, options, window));
    } catch (const BudgetError&) {
        return false;
    }
}

static double stored_group_ms(const Fields& row) {
    using ecm_stage2::tune::real;
    return pt::is_stratified_naf(row) ? real(row, "total_device_ms") / ecm_stage2::tune::uint(row, "repeats")
                                      : real(row, "median_ms");
}

// Measurement reports
std::string throughput_change(double current, double previous) {
    if (current <= 0 || previous <= 0)
        return "n/a";
    const double percent = 100 * ((current - previous) / previous);
    char change[64];
    std::snprintf(change, sizeof(change), percent == 0 ? "%.2f%%" : "%+.2f%%", percent);
    return change;
}

void use_table_header(const char* values, int option_width, bool compare_baseline) {
    ecm_ts_fprintf(stdout, "  %-*s %12s%s %11s  %-8s %s\n", option_width, "Option", "iter/s",
                   compare_baseline ? "  vs Base" : "", "GPU ms", "Status", values);
}

void use_table_row(const char* option, double rate, double ms, const char* status, const std::string& values,
                   int option_width, double baseline_rate) {
    char comparison[72]{};
    if (baseline_rate > 0) {
        const auto change = rate > 0 ? throughput_change(rate, baseline_rate) : "-";
        std::snprintf(comparison, sizeof(comparison), " %8s", change.c_str());
    }
    if (rate > 0)
        ecm_ts_fprintf(stdout, "  %-*s %12.3f%s %11.3f  %-8s %s\n", option_width, option, rate, comparison, ms,
                       status, values.c_str());
    else
        ecm_ts_fprintf(stdout, "  %-*s %12s%s %11s  %-8s %s\n", option_width, option, "-", comparison, "-", status,
                       values.c_str());
}

void round_header(unsigned p, unsigned window, const char* phase) {
    ecm_log_accent(EcmLogAccent::Subtitle, "stage1_ntt_round: p=%u naf=%u phase=%s\n", p, window, phase);
}

void report_batch_rows(const std::map<BatchRole, Score>& scores, unsigned percent, const char* batch_unit,
                       bool diagnostics) {
    std::vector<std::array<std::string, 9>> rows;
    std::array<int, 6> widths{};
    const auto target_label = std::to_string(percent) + "%";
    for (const auto& [role, label] :
         {std::pair{Single, "Single"}, {Capacity, "Max"}, {Fastest, "Best"}, {Economical, target_label.c_str()}}) {
        const auto found = scores.find(role);
        if (found == scores.end())
            continue;
        const auto& s = found->second;
        std::ostringstream rate;
        rate << std::fixed << std::setprecision(0) << s.rate;
        rows.push_back({role == Single && s.batch != 1 ? "Min" : label, std::to_string(s.plan.length),
                        std::to_string(s.plan.max_exp), tune_shape_descriptor(s.plan),
                        std::to_string(s.batch) + batch_unit, rate.str(), std::to_string(s.plan.window),
                        ntt_pipeline(s.plan), ntt_dataflow_suffix(s.plan, diagnostics)});
        for (size_t i = 0; i < widths.size(); ++i)
            widths[i] = std::max(widths[i], int(rows.back()[i].size()));
    }
    for (const auto& row : rows)
        ecm_log_accent(EcmLogAccent::BatchResult,
                       "%-*s %*s %*s %-*s %*s %*s iter/s graph_steps=%s pipeline=%s%s\n", widths[0],
                       row[0].c_str(), widths[1], row[1].c_str(), widths[2], row[2].c_str(), widths[3],
                       row[3].c_str(), widths[4], row[4].c_str(), widths[5], row[5].c_str(), row[6].c_str(),
                       row[7].c_str(), row[8].c_str());
}

void report_batches(const std::map<BatchRole, Score>& scores, const Score& old95, const Score& measured95,
                    unsigned p, unsigned w, bool diagnostics, unsigned percent) {
    if (old95.rate > 0 && measured95.rate > 0) {
        const auto& published = scores.at(Economical);
        const bool changed = published.batch != old95.batch || published.rate != old95.rate;
        const auto accent = changed ? EcmLogAccent::Improved : EcmLogAccent::Retained;
        ecm_log_accent(accent, "stage1_ntt_95_compare: p=%u naf=%u length=%u batch=%u graph=%u\n", p, w,
                       measured95.plan.length, measured95.batch, measured95.plan.window);
        ecm_log_accent(accent, "%uc, %.9g vs %uc, %.9g (old)  %s, status=%s\n", measured95.batch, measured95.rate,
                       old95.batch, old95.rate, throughput_change(measured95.rate, old95.rate).c_str(),
                       changed ? "updated" : "kept");
    }
    report_batch_rows(scores, percent, "c", diagnostics);
}

static SamplePhase parse_sample_phase(const Fields& row) {
    const unsigned legacy = ecm_stage2::tune::uint(row, "repeats") == 5 ? 2 : 1;
    return static_cast<SamplePhase>(pt::optional_uint(row, "sample_phase", legacy));
}

// Batch history
static std::vector<Fields> compact_batch_rows(std::vector<Fields> rows, const std::string& search,
                                              BatchSelection selection) {
    using ecm_stage2::tune::uint;
    // Compare fine measurements when available. Coarse-only families still
    // establish a genuine upper admission endpoint even if pruned in refinement.
    const auto quality = [&](size_t j) {
        return std::make_pair(pt::tested_fine(rows[j]), ecm_stage2::tune::real(rows[j], "iter_per_s"));
    };
    // Apply the margin only between recipes of the same batch. Keep the
    // measured rate for comparisons across batches and for publication.
    const auto recipe_rank = [&](size_t j) {
        using ecm_stage1::NttUse;
        const auto q = quality(j);
        bool replay = false, shared = false;
        if (pt::edwards_crt_type(rows[j]) == 20 && rows[j].count("uses")) {
            const auto uses = ecm_stage1::parse_ntt_uses(pt::text(rows[j], "uses"));
            replay = uses[NttUse::CrtSignedGraph] > 0;
            shared = uses[NttUse::CrtDoubleShared] == 1;
        }
        return std::make_tuple(q.first, replay ? q.second : q.second * signed_graph_min_gain, !replay, !shared);
    };
    std::map<unsigned, size_t> winners;
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto b = unsigned(uint(rows[i], "batch"));
        auto [at, inserted] = winners.try_emplace(b, i);
        if (!inserted && recipe_rank(i) > recipe_rank(at->second))
            at->second = i;
    }
    const auto best = std::max_element(winners.begin(), winners.end(), [&](const auto& a, const auto& b) {
        return quality(a.second) < quality(b.second);
    });
    const auto peak = quality(best->second);
    const auto economic = std::find_if(winners.begin(), winners.end(), [&](const auto& a) {
        const auto q = quality(a.second);
        return q.first == peak.first && q.second >= near_peak * peak.second;
    });
    std::map<unsigned, unsigned> roles;
    if (winners.count(1))
        roles[1] = Single;
    else if (selection.crt_batch_first)
        roles.try_emplace(winners.begin()->first, 0);
    roles[winners.rbegin()->first] |= Capacity;
    roles[winners.count(selection.best) ? selection.best : best->first] |= Fastest;
    roles[winners.count(selection.economical) ? selection.economical : economic->first] |= Economical;
    // Keep the requested target available to production alongside the
    // standard cached roles, even when fresh anchor rates differ from history.
    if (selection.find_target)
        roles.try_emplace(selection.find_target, 0);
    // A dominated point can still bracket a crossing. Remember its search
    // membership so a warm run does not have to rediscover a rejected width.
    if (selection.keep_frontier)
        for (const auto& [batch, index] : winners)
            if (quality(index).first)
                roles.try_emplace(batch, 0);
    for (const auto& row : rows)
        if (pt::optional_uint(row, "explicit_batch"))
            roles.try_emplace(unsigned(uint(row, "batch")), 0);
    const auto capacity = winners.rbegin()->first;
    double capacity_rate = 0;
    for (const auto& row : rows) {
        if (uint(row, "batch") != capacity)
            continue;
        if (row.count("capacity_iter_per_s"))
            capacity_rate = std::max(capacity_rate, ecm_stage2::tune::real(row, "capacity_iter_per_s"));
        else if (parse_sample_phase(row) == SamplePhase::Coarse)
            capacity_rate = std::max(capacity_rate, ecm_stage2::tune::real(row, "iter_per_s"));
    }
    std::vector<Fields> retained;
    for (size_t i = 0; i < rows.size(); ++i) {
        auto& row = rows[i];
        const auto b = unsigned(uint(row, "batch"));
        if (selection.crt_batch_first && (!roles.count(b) || winners.at(b) != i)) {
            edwards_store::retire(row);
            retained.push_back(std::move(row));
            continue;
        }
        if (!roles.count(b)) {
            for (const char* key : {"batch_scope", "batch_search", "batch_roles", "capacity_iter_per_s"})
                row.erase(key);
            retained.push_back(std::move(row));
            continue;
        }
        if (!search.empty())
            row["batch_search"] = pt::quoted(search);
        row["batch_roles"] = std::to_string(winners.at(b) == i ? roles.at(b) : 0);
        if (capacity_rate && b == capacity && winners.at(b) == i)
            row["capacity_iter_per_s"] = pt::numeric(capacity_rate);
        retained.push_back(std::move(row));
    }
    return retained;
}

// Measurement matrix
Score TuneMatrix::observe(SamplePhase phase, const Score& score) {
    if (phase == SamplePhase::Fine && score.rate > 0) {
        policy_rates_.add(score.batch, score.rate, {score.groups, score.relative_sd, score.run_spread});
        if (score.rate > policy_scores_[score.batch].rate)
            policy_scores_[score.batch] = score;
    }
    auto& best = length_bests_[score.plan.length];
    if (phase > best.first || (phase == best.first && score.rate > best.second.rate))
        best = {phase, score};
    return score;
}

void TuneMatrix::report_selection() const {
    if (policy_rates_.rows.empty())
        return;
    auto options = request_.options.execution.ntt;
    if (grid_.find_percent)
        options.batch_target_percent = grid_.find_percent;
    report_batch_policy(p_, window_, policy_rates_, options);
}

Score TuneMatrix::measured95() const {
    const auto peak = std::max_element(measured_fine_.begin(), measured_fine_.end(),
                                       [](const auto& a, const auto& b) { return a.second.rate < b.second.rate; });
    if (peak == measured_fine_.end())
        return {};
    return std::find_if(measured_fine_.begin(), measured_fine_.end(),
                        [&](const auto& item) { return item.second.rate >= near_peak * peak->second.rate; })
        ->second;
}

TuneMatrix::TuneMatrix(const Device& device, const ecm_stage1::Stage1Request& request, unsigned p, unsigned window,
                       const pt::Profile& db, TuneNafSamples& naf_samples, const ecm_stage1::NttTuneGrid& grid,
                       double deadline, bool include_crt)
    : device_(device), request_(request), p_(p), window_(window), grid_(grid), deadline_(deadline),
      naf_samples_(naf_samples) {
    for (const auto& row : db.stage1_ntt) {
        if (pt::stage1_paired(row) || row.count("quality"))
            continue;
        const auto crt = pt::edwards_crt_type(row);
        if (crt && (ecm_stage2::tune::uint(row, "reference_bits") != p ||
                    ecm_stage2::tune::uint(row, "b1") != uint64_t(request.b1)))
            continue;
        if (crt && !include_crt && !request.options.execution.ntt.edwards_crt_type())
            continue;
        const auto& condition = db.conditions.at(ecm_stage2::tune::uint(row, "condition"));
        if ((!crt && !fits_recorded_memory(row, device, request)) || !pt::device_matches(condition, device.uuid) ||
            pt::is_runtime_stage1_ntt(row))
            continue;
        if (!crt && window && request.options.execution.ntt.tight_weighted_bound && !same_edwards_tier(row, p))
            continue;
        if (same_workload(row, request, window))
            history_.push_back(row);
        else if (!row.count("sample_target_ms"))
            legacy_.push_back(row);
    }
    std::stable_partition(history_.begin(), history_.end(),
                          [](const Fields& r) { return !r.count("batch_scope"); });
}

void TuneMatrix::report_lengths() const {
    for (const auto& [length, best] : length_bests_) {
        const auto& [phase, score] = best;
        ecm_log_accent(
            EcmLogAccent::Report,
            "stage1_ntt_length_done: p=%u naf=%u length=%u phase=%s batch=%u graph=%u iter_per_s=%.9g\n", p_,
            window_, length, phase == SamplePhase::Fine ? "fine" : "coarse", score.batch, score.plan.window,
            score.rate);
    }
}

void TuneMatrix::open_checkpoint(const std::string& scope, const std::string& search) {
    const auto& path = request_.options.execution.ntt.tune_file;
    if (path.empty())
        return;
    const auto key = device_.uuid + "/" + scope + "/" + search + "/" + std::to_string(grid_.group_ms);
    const auto suffix = "." + std::to_string(ecm_io::fingerprint(key)) + ".partial";
    checkpoint_ = edwards_store::cache(path).string() + suffix;
    if (!std::filesystem::exists(checkpoint_) && std::filesystem::exists(path + suffix))
        checkpoint_ = path + suffix;
    if (grid_.force)
        return;
    for (const auto& row : load_profile(checkpoint_).stage1_ntt)
        if (fits_recorded_memory(row, device_, request_) && row.count("batch_scope") &&
            pt::text(row, "batch_scope") == scope && same_workload(row, request_, window_))
            history_.push_back(row);
}

void TuneMatrix::finish_checkpoint() {
    if (checkpoint_.empty() || !std::filesystem::exists(checkpoint_))
        return;
    ecm_io::FileLock lock(checkpoint_);
    std::filesystem::remove(checkpoint_);
}

void TuneMatrix::recheck(Score& best, const std::string& scope, const std::string& search, bool preserve_batches) {
    using ecm_stage2::tune::uint;
    using ecm_stage2::tune::real;
    const auto& path = request_.options.execution.ntt.tune_file;
    const auto matches = [&](const Fields& row) {
        return fits_recorded_memory(row, device_, request_) && same_workload(row, request_, window_) &&
               uint(row, "batch") == best.batch && uint(row, "length") == best.plan.length &&
               (pt::text(row, "ntt_type") == pt::weighted_ntt_type) == best.plan.weighted &&
               pt::tested_ms(row, 2, grid_.fine_repeats) && same_dispatch(row, best.plan);
    };
    unsigned target = 0;
    for (auto i : hits_) {
        const auto& row = history_[i];
        if (matches(row) && real(row, "iter_per_s") == best.rate) {
            target = pt::tested_ms(row, 2, grid_.fine_repeats);
            break;
        }
    }
    if (!target || path.empty())
        return;
    round_header(p_, window_, "recheck");
    header_pending = true;
    Fields fresh;
    auto options = fixed_plan(request_.options.execution.ntt, best.plan);
    const auto test = sample(options, best.batch, SamplePhase::Fine, &fresh, target);
    double previous = best.rate;
    auto accent = EcmLogAccent::Retained;
    const char* status = test.rate ? "kept" : "unavailable";
    if (test.rate > 0) {
        // Another process may have raised the record or changed this search while the GPU ran.
        ecm_io::TuneFileWriter writer{std::filesystem::path(path)};
        auto production = load_profile(std::filesystem::path(path), &writer);
        pt::Profile history;
        if (window_)
            history = edwards_store::history(path);
        auto& db = window_ ? history : production;
        const auto belongs = [&](const Fields& row) {
            const auto& condition = db.conditions.at(uint(row, "condition"));
            if (!pt::device_matches(condition, device_.uuid))
                return false;
            if (!fits_recorded_memory(row, device_, request_))
                return false;
            if (scope.empty())
                return true;
            return row.count("batch_scope") && pt::text(row, "batch_scope") == scope &&
                   row.count("batch_search") && pt::text(row, "batch_search") == search;
        };
        auto at = db.stage1_ntt.end();
        for (auto it = db.stage1_ntt.begin(); it != db.stage1_ntt.end(); ++it) {
            if (belongs(*it) && matches(*it) && pt::tested_ms(*it, 2, grid_.fine_repeats) == target &&
                (scope.empty() || (uint(*it, "batch_roles") & Fastest)) &&
                (at == db.stage1_ntt.end() || real(*it, "iter_per_s") > real(*at, "iter_per_s")))
                at = it;
        }
        if (at == db.stage1_ntt.end())
            status = "superseded";
        else
            previous = real(*at, "iter_per_s");
        if (at != db.stage1_ntt.end() && !pt::stage1_supersedes(*at, fresh)) {
            const bool newer = pt::stage1_release_order(fresh, *at) > 0;
            fresh["condition"] = at->at("condition");
            if (!scope.empty()) {
                fresh["batch_scope"] = at->at("batch_scope");
                fresh["batch_search"] = at->at("batch_search");
                if (at->count("capacity_iter_per_s"))
                    fresh["capacity_iter_per_s"] = at->at("capacity_iter_per_s");
            }
            pt::validate_stage1_ntt(fresh);
            db.update_stage1_ntt(std::move(fresh));
            if (!scope.empty()) {
                std::vector<Fields> group;
                BatchSelection selection;
                selection.keep_frontier = !request_.options.execution.ntt.batch_policy.legacy();
                for (const auto& row : db.stage1_ntt) {
                    if (pt::stage1_paired(row))
                        continue;
                    if (!belongs(row))
                        continue;
                    group.push_back(row);
                    if (preserve_batches) {
                        const auto roles = pt::optional_uint(row, "batch_roles");
                        if (roles & Fastest)
                            selection.best = unsigned(uint(row, "batch"));
                        if (roles & Economical)
                            selection.economical = unsigned(uint(row, "batch"));
                    }
                }
                auto retained = compact_batch_rows(std::move(group), search, selection);
                db.stage1_ntt.erase(std::remove_if(db.stage1_ntt.begin(), db.stage1_ntt.end(), belongs),
                                    db.stage1_ntt.end());
                db.stage1_ntt.insert(db.stage1_ntt.end(), retained.begin(), retained.end());
                history_ = std::move(retained);
            }
            if (window_)
                edwards_store::publish(path, writer, production, db, false);
            else
                writer.write(db.production_bytes(true));
            if (newer || test.rate > previous) {
                best = test;
                policy_rates_.add(test.batch, test.rate, {test.groups, test.relative_sd, test.run_spread});
            }
            status = newer || test.rate > previous ? "updated" : "retained";
            accent = EcmLogAccent::Improved;
        }
    }
    ecm_log_accent(accent, "stage1_ntt_recheck: p=%u naf=%u length=%u batch=%u graph=%u\n", p_, window_,
                   best.plan.length, best.batch, best.plan.window);
    ecm_log_accent(accent, "%.9g vs %.9g (old)  %s, status=%s\n", test.rate, previous,
                   throughput_change(test.rate, previous).c_str(), status);
}

std::optional<Stage1NttOptions> TuneMatrix::previous_plan(const Stage1NttOptions& options, unsigned batch,
                                                          const Plan& plan) const {
    std::optional<CachedPlan> best;
    for (const auto& row : legacy_) {
        if ((pt::text(row, "ntt_type") == pt::weighted_ntt_type) != plan.weighted)
            continue;
        auto hint = decode_plan(row, {plan.length, plan.bpw, plan.digits}, p_, batch, options);
        if (hint && (!best || hint->rate > best->rate))
            best = std::move(hint);
    }
    return best ? std::optional<Stage1NttOptions>(best->options) : std::nullopt;
}

unsigned TuneMatrix::interior(const Stage1NttOptions& options, unsigned cap) const {
    if (cap <= 2)
        return 1;
    const unsigned fallback = std::min(cap - 1, p_ >= 262144 ? 4u : 8u);
    std::map<unsigned, BatchRate> prior;
    using ecm_stage2::tune::uint;
    for (const auto& row : history_) {
        const auto b = unsigned(uint(row, "batch"));
        if (b <= 1 || b >= cap || parse_sample_phase(row) != SamplePhase::Coarse ||
            uint(row, "repeats") != grid_.coarse_repeats || uint(row, "length") != options.length ||
            (pt::text(row, "ntt_type") == pt::weighted_ntt_type) != options.weighted())
            continue;
        if (!reusable_dispatch(row, device_, p_, b, options, window_))
            continue;
        if (b == fallback)
            return b;
        const auto rate = ecm_stage2::tune::real(row, "iter_per_s");
        if (rate > prior[b].rate)
            prior[b] = {rate, 1};
    }
    const unsigned previous = recommended_batch(prior);
    return previous ? previous : fallback;
}

void TuneMatrix::restore_finals(const Stage1NttOptions& base, unsigned cap, std::map<unsigned, Score>& finals,
                                FineHistory mode) {
    using ecm_stage2::tune::uint;
    const auto shape = make_candidate(p_, base, ecm_stage1::stage1_ntt_radix5(base.length),
                                      window_ ? WeightedBound::UnsignedProducts : WeightedBound::Conservative);
    if (!shape)
        return;
    for (size_t i = 0; i < history_.size(); ++i) {
        if (mode == FineHistory::Hits && !hits_.count(i))
            continue;
        const auto& row = history_[i];
        const unsigned batch = unsigned(uint(row, "batch"));
        if (batch < grid_.batch.first || batch > cap || p_ > uint(row, "max_exp") ||
            uint(row, "length") != base.length ||
            (pt::text(row, "ntt_type") == pt::weighted_ntt_type) != base.weighted() ||
            parse_sample_phase(row) != SamplePhase::Fine ||
            pt::tested_ms(row, 2, grid_.fine_repeats) < grid_.group_ms)
            continue;
        auto hit = decode_plan(row, shape->shape, p_, batch, base);
        if (!hit || (base.mixed_layout != Stage1NttOptions::MixedLayout::Automatic &&
                     hit->options.mixed_layout != base.mixed_layout))
            continue;
        try {
            auto plan = describe_dispatch(device_, p_, batch, hit->options, window_);
            if (!same_dispatch(row, plan))
                continue;
            const auto ms = stored_group_ms(row);
            const Score score{batch,     plan,
                              hit->rate, 1000 * ecm_stage2::tune::real(row, "stddev_seconds") / ms,
                              ms,        unsigned(uint(row, "repeats"))};
            if (mode != FineHistory::Snapshot)
                hits_.insert(i);
            if (score.rate > finals[batch].rate)
                finals[batch] = mode == FineHistory::Snapshot ? score : observe(SamplePhase::Fine, score);
        } catch (const BudgetError&) {}
    }
}

void TuneMatrix::flush() {
    save_measurements(request_.options.execution.ntt.tune_file, device_, pending_);
    pending_.clear();
}

bool TuneMatrix::restore_batches(const std::string& scope, const std::string& search,
                                 std::map<BatchRole, Score>& result, Score& endpoint, const Stage1NttOptions* crt,
                                 bool coarse_only, unsigned expected_cap) {
    Score coarse, minimum;
    using ecm_stage2::tune::uint;
    std::map<BatchRole, Score> selected;
    double capacity_rate = 0;
    std::set<size_t> matches;
    std::vector<std::pair<SamplePhase, Score>> restored;
    for (size_t i = 0; i < history_.size(); ++i) {
        const auto& row = history_[i];
        if (!row.count("batch_scope") || pt::text(row, "batch_scope") != scope || !row.count("batch_search") ||
            pt::text(row, "batch_search") != search)
            continue;
        if (p_ > uint(row, "max_exp"))
            return false;
        const auto fine_ms = pt::tested_ms(row, 2, grid_.fine_repeats);
        // Recover the actual fine timing before publishing the restored scope.
        // Coverage alone does not prove which observation supplied the rate.
        if (!coarse_only && fine_ms && parse_sample_phase(row) == SamplePhase::Coarse)
            return false;
        const auto coarse_ms = pt::tested_ms(row, 1, grid_.coarse_repeats);
        if ((coarse_only ? coarse_ms : crt ? fine_ms : std::max(coarse_ms, fine_ms)) < grid_.group_ms)
            return false;
        const unsigned batch = unsigned(uint(row, "batch"));
        auto options = request_.options.execution.ntt;
        options.convolution =
            pt::text(row, "ntt_type") == pt::weighted_ntt_type ? NttConvolution::Weighted : NttConvolution::Linear;
        std::optional<CachedPlan> decoded;
        if (crt)
            decoded = decode_crt(row, *crt, p_, batch, window_);
        else {
            options.length = unsigned(uint(row, "length"));
            const auto shape =
                make_candidate(p_, options, ecm_stage1::stage1_ntt_radix5(options.length),
                               window_ ? WeightedBound::UnsignedProducts : WeightedBound::Conservative);
            if (shape)
                decoded = decode_plan(row, shape->shape, p_, batch, shape->options);
        }
        if (!decoded)
            return false;
        try {
            const size_t dictionary_budget =
                crt ? size_t(request_.options.execution.naf_memory_mb) * ecm_edwards_memory::mb : 0;
            const auto plan = describe_dispatch(device_, p_, batch, decoded->options, window_, dictionary_budget);
            if (!same_dispatch(row, plan))
                return false;
            const auto ms = stored_group_ms(row);
            restored.emplace_back(parse_sample_phase(row),
                                  Score{batch, plan, decoded->rate,
                                        1000 * ecm_stage2::tune::real(row, "stddev_seconds") / ms, ms,
                                        unsigned(uint(row, "repeats"))});
            if (crt && (!minimum.rate || batch < minimum.batch))
                minimum = {batch, plan, decoded->rate};
            if (coarse_ms >= grid_.group_ms &&
                (batch > coarse.batch || (batch == coarse.batch && decoded->rate > coarse.rate)))
                coarse = {batch, plan, decoded->rate};
            for (auto role : {Single, Capacity, Fastest, Economical})
                if ((pt::optional_uint(row, "batch_roles", 0) & role) && decoded->rate > selected[role].rate) {
                    selected[role] = {batch, plan, decoded->rate};
                    if (role == Capacity && row.count("capacity_iter_per_s"))
                        capacity_rate = ecm_stage2::tune::real(row, "capacity_iter_per_s");
                }
        } catch (const BudgetError&) {
            return false;
        } catch (const std::invalid_argument&) {
            return false;
        }
        matches.insert(i);
    }
    if (!selected.count(Capacity) || !selected.count(Fastest) || !selected.count(Economical))
        return false;
    if (expected_cap && selected.at(Capacity).batch != expected_cap)
        return false;
    // Failed or incomplete cache matches must not contribute to the next search.
    for (const auto& [phase, score] : restored)
        observe(phase, score);
    endpoint = selected.at(Capacity);
    if (capacity_rate > 0)
        endpoint.rate = capacity_rate;
    else if (coarse.batch == endpoint.batch)
        endpoint = coarse;
    if (crt && minimum.rate)
        selected[Single] = minimum;
    result = std::move(selected);
    hits_ = std::move(matches);
    return true;
}

void TuneMatrix::save_batches(const std::string& scope, const std::string& search, bool complete,
                              BatchSelection selection) {
    using ecm_stage2::tune::uint;
    std::vector<Fields> rows = std::move(pending_);
    for (auto i : hits_)
        rows.push_back(history_[i]);
    if (rows.empty())
        return;
    for (auto& row : rows) {
        row["batch_scope"] = pt::quoted(scope);
        row.erase("history_candidate");
        if (selection.crt_batch_first)
            row.erase("explicit_batch");
        else if (grid_.batch_explicit)
            row["explicit_batch"] = "1";
        row.erase("batch_search");
        row.erase("batch_roles");
    }
    if (!complete) {
        if (!checkpoint_.empty())
            save_measurements(checkpoint_, device_, std::move(rows), {}, true);
        return;
    }
    selection.keep_frontier = !request_.options.execution.ntt.batch_policy.legacy();
    if (grid_.force || selection.crt_batch_first)
        save_measurements(request_.options.execution.ntt.tune_file, device_, std::move(rows), scope, false, false,
                          search, grid_.force ? &request_ : nullptr, selection);
    else {
        auto retained = compact_batch_rows(std::move(rows), search, selection);
        save_measurements(request_.options.execution.ntt.tune_file, device_, std::move(retained), scope, false,
                          false, {}, nullptr, selection);
    }
    finish_checkpoint();
}

Score TuneMatrix::sample(const Stage1NttOptions& options, unsigned batch, SamplePhase phase, Fields* remeasurement,
                         unsigned saved_target, bool fresh, SampleReport* report, unsigned paired_steps) {
    const unsigned groups = paired_steps                 ? 1
                            : phase == SamplePhase::Fine ? grid_.fine_repeats
                                                         : grid_.coarse_repeats;
    const unsigned target = remeasurement ? saved_target : grid_.group_ms;
    if (ecm_stage1_stop_requested())
        throw Cancelled();
    const auto skip = [&](const char* reason) -> Score {
        if (report)
            report->skip_reason = reason;
        else
            ecm_ts_fprintf(stdout, "stage1_ntt_skip: length=%u batch=%u reason=%s\n", options.length, batch,
                           reason);
        return {};
    };
    try {
        const size_t dictionary_budget = size_t(request_.options.execution.naf_memory_mb) * ecm_edwards_memory::mb;
        auto plan = describe_dispatch(device_, p_, batch, options, window_, dictionary_budget);
        if (options.fused_radix5_forward && !(plan.dataflow & Radix5ForwardOuter))
            return {};
        const auto carry = ecm_stage1::NttUse::BlockCarry;
        if (options.uses[carry] == 2 && plan.uses[carry] != 2)
            return skip("inverse_carry_unavailable");
        const auto mixed = ecm_stage1::NttUse::MixedThree;
        if (options.uses[mixed] != ecm_stage1::NttUses::automatic && options.uses[mixed] != plan.uses[mixed])
            return skip("mixed_add_unavailable");
        using ecm_stage2::tune::uint;
        const auto lookup = [&](const std::vector<Fields>& rows, bool previous) -> Score {
            Score best;
            size_t selected = 0;
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto& row = rows[i];
                if (uint(row, "length") != plan.length || pt::text(row, "ntt_type") != tune_ntt_type(plan) ||
                    p_ > uint(row, "max_exp") ||
                    (phase == SamplePhase::Fine && parse_sample_phase(row) != SamplePhase::Fine) ||
                    pt::tested_ms(row, unsigned(phase), groups) < target || uint(row, "batch") != batch ||
                    !same_dispatch(row, plan))
                    continue;
                // An explicit search owns its existing unscoped rows. Scoped
                // samples can seed it when that configuration is missing.
                if (best.rate && grid_.batch_explicit && !rows[selected].count("batch_scope") &&
                    row.count("batch_scope"))
                    continue;
                const auto rate = ecm_stage2::tune::real(row, "iter_per_s");
                if (rate <= best.rate)
                    continue;
                selected = i;
                const auto ms = stored_group_ms(row);
                best = {batch, plan,
                        rate,  1000 * ecm_stage2::tune::real(row, "stddev_seconds") / ms,
                        ms,    unsigned(uint(row, "repeats"))};
            }
            if (previous && best.rate && hits_.insert(selected).second && !report)
                ecm_ts_fprintf(stdout,
                               "stage1_ntt_reuse: length=%u batch=%u ntt_shape=%s "
                               "graph_steps=%u pipeline=%s target_ms=%u iter_per_s=%.0f%s\n",
                               plan.length, batch, tune_shape_descriptor(plan).c_str(), plan.window,
                               ntt_pipeline(plan).c_str(), target, best.rate,
                               ntt_dataflow_suffix(plan, request_.options.execution.ntt_diagnostics).c_str());
            if (report && best.rate)
                report->reused = true;
            return best;
        };
        if (!remeasurement && !fresh) {
            if (auto hit = lookup(pending_, false); hit.rate)
                return observe(phase, hit);
            if (auto hit = lookup(history_, true); hit.rate)
                return observe(phase, hit);
        }
        if (deadline_ && now_s() >= deadline_)
            throw TimeLimit{};
        if (!calibration_) {
            Calibration prepared(device_, p_, 64);
            if (window_)
                prepared.native(window_, naf_samples_.get(window_),
                                size_t(request_.options.execution.naf_memory_mb) * ecm_edwards_memory::mb,
                                options);
            calibration_.emplace(std::move(prepared));
        }
        const auto measure = [&] {
            return calibration_->measure(batch, options, groups, target,
                                         paired_steps                 ? paired_steps
                                         : naf_samples_.fixed_block() ? 64u
                                                                      : 0u);
        };
        auto m = measure();
        double spread = -1;
        if (phase == SamplePhase::Fine && !paired_steps) {
            const auto extra = ecm_stage1::stabilize_ntt_sample(
                m, batch, options.batch_policy, {groups, pt::deviation(m.ms) / m.group_ms()}, measure,
                [](const Measurement& run) { return run.throughput() * run.steps; },
                [&] { return ecm_stage1_stop_requested() || (deadline_ && now_s() >= deadline_); }, &spread);
            measured += extra;
            if (extra == 2)
                ecm_ts_fprintf(stdout,
                               "stage1_ntt_stability: batch=%u groups=%u extra_runs=2 "
                               "run_spread_pct=%.4g rel_sd_pct=%.4g\n",
                               batch, groups, 100 * spread, 100 * pt::deviation(m.ms) / m.group_ms());
        }
        auto row = encode_measurement(m, m.steps);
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
        if (remeasurement)
            *remeasurement = std::move(row);
        else
            pending_.push_back(std::move(row));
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
        Score score{batch, m.plan, m.throughput() * m.steps, pt::deviation(m.ms) / ms, ms, groups, spread};
        if (phase == SamplePhase::Fine && score.rate > measured_fine_[batch].rate)
            measured_fine_[batch] = score;
        return observe(phase, score);
    } catch (const BudgetError& e) {
        return skip(e.what());
    } catch (const std::invalid_argument& e) {
        return skip(e.what());
    } catch (const std::runtime_error& e) {
        if (std::string_view(e.what()) != cudaGetErrorString(cudaErrorMemoryAllocation))
            throw;
        cudaGetLastError();
        return skip("cuda_allocation");
    }
}

} // namespace ecm_mersenne_ntt::tuning

namespace ecm_mersenne_ntt {
using namespace tuning;

// Plan text for workflow logs
std::string tune_shape_descriptor(const Plan& plan) {
    if (is_prpll_type(plan.pm1_type))
        return ecm_stage1::prpll_shape_text(plan.pm1_type, plan.prpll_fft);
    const auto type = plan.edwards_crt_type ? plan.edwards_crt_type : plan.weighted ? plan.pm1_type : 0;
    const auto pfa = pfa_code(plan);
    auto shape = ecm_stage1::ntt_shape_text(type, plan.forward, pfa);
    if (!shape.empty())
        return shape;
    return std::to_string(type) + ":?:" + static_cast<char>(pfa);
}

std::string ntt_pipeline(const Plan& plan) {
    if (is_pm1_crt32_type(plan.pm1_type))
        return "crt32,fused-steps";
    if (plan.uses[ecm_stage1::NttUse::CrtDoubleShared] == 1)
        return "crt32,double-shared";
    if (plan.edwards_crt_type)
        return plan.dataflow & Edwards2XYFrequency ? "crt32,2xy+inverse" : "crt32";
    if (plan.pm1_type == pm1_goldilocks_m61)
        return "goldilocks+m61+crt";
    if (plan.pm1_type == prpll_3161)
        return "prpll-fft3161";
    if (plan.pm1_type == prpll_323161)
        return "prpll-fft323161-guarded";
    std::string pipeline;
    const auto add = [&](unsigned mask, const char* name) {
        if (!(plan.dataflow & mask))
            return;
        if (!pipeline.empty())
            pipeline += ',';
        pipeline += name;
    };
    add(PackedWeightedOuter, "pack+outer");
    add(PackedForward, "pack+forward");
    add(Pm1SquareTile, "square+tiles");
    add(DictionaryProductTile, "dictionary+tiles");
    if (plan.dataflow & Edwards2XYSharedInverse)
        add(Edwards2XYSharedInverse, "2xy+shared-inverse");
    else
        add(Edwards2XYInverseInput, "2xy+inverse");
    add(Radix5InverseLimbSums, "inverse+deweight");
    add(FusedWeightedCarry, "deweight+carry");
    add(Pm1WindowScale, "mul3+carry");
    add(Pm1CarryPack, "carry+pack");
    return pipeline.empty() ? "-" : pipeline;
}

std::string ntt_uses_suffix(const Plan& plan) {
    std::ostringstream suffix;
    if (!plan.uses.empty())
        suffix << " uses=" << std::quoted(plan.uses.text());
    if (!plan.prpll_uses.empty())
        suffix << " prpll_uses=" << std::quoted(plan.prpll_uses);
    return suffix.str();
}

std::string ntt_dataflow_suffix(const Plan& plan, bool diagnostics) {
    if (!diagnostics)
        return {};
    return " dataflow=" + std::to_string(plan.dataflow) + ntt_uses_suffix(plan);
}

// Command entry
int tune_command(const ecm_stage1::Stage1Options& task, double b1, const ecm_stage1::NttTuneGrid& grid,
                 bool exhaustive, unsigned seconds) {
    using namespace ecm_stage1;
    try {
        if (grid.reselect) {
            const auto& path = task.execution.ntt.tune_file;
            ecm_io::TuneFileWriter writer{std::filesystem::path(path)};
            auto profile = load_profile(path, &writer);
            auto history = edwards_store::history(path);
            const bool imported = edwards_store::import_legacy(history, profile);
            edwards_store::publish(path, writer, profile, history, imported, true);
            return 0;
        }
        if (!(b1 >= 2 && b1 <= double(ecm_stage1::max_b1)))
            throw std::invalid_argument("invalid tune B1");
        if (grid.exact_width && grid.pm1)
            throw std::invalid_argument("exact-width NTT tune requires ECM");
        if (grid.pm1)
            return tune_pm1(task, uint64_t(b1), grid, exhaustive, seconds);
        const double deadline = seconds ? now_s() + seconds : 0;
        auto tune_task = task;
        auto& ntt = tune_task.execution.ntt;
        const bool edwards = task.execution.selection.curve == CurveModel::Edwards;
        const bool selected_types = !grid.types.empty();
        const bool wide_grid =
            grid.exp.first > stage1_ntt_max_exponent || grid.length.first > stage1_ntt_max_length;
        std::vector<unsigned> prpll_types;
        if (selected_types) {
            for (unsigned type : {71u, 74u})
                if (grid.accepts_type(type))
                    prpll_types.push_back(type);
        } else if (const auto type = ntt.edwards_prpll_type()) {
            prpll_types.push_back(type);
        } else if (ntt.automatic() && edwards && wide_grid) {
            prpll_types.push_back(71);
        }
        const bool prpll = !prpll_types.empty();
        const auto tune_prpll = [&](unsigned type, const NttTuneGrid& point) {
            auto prpll_task = tune_task;
            prpll_task.execution.ntt.convolution =
                type == 71 ? NttConvolution::Prpll3161 : NttConvolution::Prpll323161;
            auto batch_grid = point;
            batch_grid.batch_explicit |= exhaustive;
            return tune_edwards_prpll(prpll_task, uint64_t(b1), batch_grid, deadline);
        };
        const bool gold =
            selected_types ? grid.accepts_type(0) || grid.accepts_type(1) : !prpll && !ntt.edwards_crt_type();
        const bool crt = selected_types ? grid.accepts_type(13) || grid.accepts_type(20) || grid.accepts_type(21)
                                        : !prpll && (ntt.edwards_crt_type() || (ntt.automatic() && edwards));
        if (crt && !edwards)
            throw std::invalid_argument("Edwards CRT tune requires Edwards (--param e)");
        if (prpll && !edwards)
            throw std::invalid_argument("PRPLL tune requires Edwards (--param e)");
        if (selected_types)
            ntt.convolution = NttConvolution::Automatic;
        if (prpll && !gold && !crt) {
            bool measured = false;
            for (const auto type : prpll_types)
                measured |= tune_prpll(type, grid);
            if (!measured)
                throw std::runtime_error("no Edwards PRPLL plan matched the tune request");
            return 0;
        }
        if (gold && !prpll &&
            (grid.exp.last > stage1_ntt_max_exponent || grid.length.last > stage1_ntt_max_length))
            throw std::invalid_argument("Goldilocks ECM tune supports at most " +
                                        std::to_string(stage1_ntt_max_exponent) + " exponent bits and " +
                                        std::to_string(stage1_ntt_max_length) +
                                        " NTT points. Use Edwards (--param e) and type=71 for a wider grid.");
        if (grid.exp.first && grid.exp.first < stage1_ntt_min_exponent)
            throw std::invalid_argument("tune exponent outside supported range");
        if (grid.naf.first && !edwards)
            throw std::invalid_argument("naf requires Edwards (--param e)");
        if (grid.batch.first > task.execution.ntt.max_batch)
            throw std::invalid_argument("requested batch exceeds [stage1] ntt_max_batch");
        const auto& path = task.execution.ntt.tune_file;
        if (!path.empty() && (std::filesystem::is_regular_file(path) ||
                              (edwards && std::filesystem::is_regular_file(edwards_store::history_path(path))))) {
            ecm_io::TuneFileWriter writer{std::filesystem::path(path)};
            auto profile = load_profile(std::filesystem::path(path), &writer);
            if (edwards && (crt || gold)) {
                auto history = edwards_store::history(path);
                const bool imported = edwards_store::import_legacy(history, profile);
                if (imported ||
                    (!history.stage1_ntt.empty() &&
                     std::none_of(profile.stage1_ntt.begin(), profile.stage1_ntt.end(), edwards_store::managed)))
                    edwards_store::publish(path, writer, profile, history, imported, true);
            }
            const bool graph_compacted = pt::compact_stage1_graphs(profile.stage1_ntt);
            if (!profile.stage1_ntt.empty() && (graph_compacted || profile.stage1_compacted ||
                                                pt::optional_uint(profile.metadata, "format") < pt::format))
                writer.write(profile.production_bytes(true));
        }
        const auto device = device_info(task.execution.device_index, task.execution.ntt.memory_mib);
        ecm_ts_fprintf(stdout, "stage1_ntt_memory: ntt_memory_mib=%u available_budget_mib=%.1f naf_memory_mb=%u\n",
                       ntt.memory_mib, double(device.budget) / 1048576.0, task.execution.naf_memory_mb);
        ecm_ts_fprintf(stdout, "ntt_shape = type:forward_points:pfa or PRPLL_type:H:M:W:variant\n");
        ecm_ts_fprintf(
            stdout,
            "convolution 0=linear 1=weighted 13=KoalaBear+TeddyBear 20=weighted CRT 21=weighted CRT (fusion windows)\n");
        std::vector<unsigned> windows;
        if (!edwards)
            windows = {0};
        else if (grid.naf.first) {
            for (unsigned w = grid.naf.first; w <= grid.naf.last; ++w)
                windows.push_back(w);
        } else
            windows = {6, 8, 10, 12};

        const std::string empty;
        bool measured = false;
        TuneNafSamples naf_samples{uint64_t(b1)};
        const Stage1Request request{nullptr, b1, b1, ntt.max_batch, empty, false, empty, tune_task};
        if (grid.exact_width) {
            const unsigned p = grid.exp.first;
            if (gold) {
                auto shapes = tune_shapes(p, ntt, edwards);
                for (auto& shape : shapes)
                    if (shape && !grid.accepts_type(unsigned(shape->options.weighted())))
                        shape.reset();
                if (std::any_of(shapes.begin(), shapes.end(), [](const auto& shape) { return shape.has_value(); }))
                    measured = tune_windows(device, request, p, shapes, grid, naf_samples, windows,
                                            windows.size() > 1, exhaustive, deadline, true);
            }
            if (!measured && crt) {
                const auto db = grid.force ? pt::Profile{} : edwards_store::history(ntt.tune_file);
                for (const unsigned type : {20u, 13u, 21u}) {
                    if (!grid.accepts_type(type) || (ntt.edwards_crt_type() && ntt.edwards_crt_type() != type))
                        continue;
                    for (const auto& options : short_crt_candidates(p, ntt, type, false)) {
                        if (!grid.length.contains(options.length))
                            continue;
                        if (tune_crt_windows(device, request, grid, naf_samples, db, p, options, windows,
                                             windows.size() > 1, deadline, nullptr)) {
                            measured = true;
                            break;
                        }
                    }
                    if (measured)
                        break;
                }
            }
            if (!measured)
                throw BudgetError("no measured ECM NTT plan at the requested exact width");
            return 0;
        }
        auto plan = gold && !wide_grid ? plan_tune_lengths(ntt, grid, edwards) : std::vector<TuneSize>{};
        if (crt)
            append_crt_tune_lengths(plan, ntt, grid);
        for (const auto type : prpll_types)
            append_prpll_tune_lengths(plan, ntt, grid, type);
        const auto crt_db = !grid.force && crt ? edwards_store::history(ntt.tune_file) : pt::Profile{};
        std::stable_sort(plan.begin(), plan.end(),
                         [](const auto& a, const auto& b) { return a.max_exp < b.max_exp; });
        std::map<unsigned, std::array<Score, 2>> crt_comparisons;
        for (const auto& entry : plan)
            if (entry.crt && entry.crt->edwards_crt_type() == 21)
                crt_comparisons.try_emplace(entry.reference_bits);
        if (plan.empty() && (ntt.edwards_crt_type() == 21 || grid.types == std::vector<unsigned>{21}))
            throw std::invalid_argument(
                "no type 21 four-way fusion window matches the requested length, exponent and digit limit");
        for (const auto& entry : plan) {
            if (deadline && now_s() >= deadline)
                throw TimeLimit{};
            if (entry.prpll_length) {
                ecm_log_accent(EcmLogAccent::Subtitle, "stage1_ntt_entry: type=%u length=%u max_exp=%u p=%u\n",
                               entry.prpll_type, entry.prpll_length, entry.max_exp, entry.reference_bits);
                auto point = grid;
                point.exp = {entry.reference_bits, entry.reference_bits};
                point.length = {entry.prpll_length, entry.prpll_length};
                measured |= tune_prpll(entry.prpll_type, point);
                continue;
            }
            const auto& selected =
                entry.crt ? *entry.crt
                          : (*std::find_if(entry.shapes.begin(), entry.shapes.end(), [](const auto& shape) {
                                return shape.has_value();
                            }))->options;
            const unsigned type = entry.crt ? selected.edwards_crt_type() : unsigned(selected.weighted());
            ecm_log_accent(EcmLogAccent::Subtitle, "stage1_ntt_entry: type=%u length=%u max_exp=%u p=%u\n", type,
                           selected.length, entry.max_exp, entry.reference_bits);
            const bool compete = !grid.naf.first && windows.size() > 1 && !exhaustive;
            if (entry.crt) {
                const auto compare = crt_comparisons.find(entry.reference_bits);
                auto* peak = compare != crt_comparisons.end() && is_edwards_weighted_crt(type)
                                 ? &compare->second[type == 21]
                                 : nullptr;
                measured |= tune_crt_windows(device, request, grid, naf_samples, crt_db, entry.reference_bits,
                                             selected, windows, compete, deadline, peak);
            } else {
                measured |= tune_windows(device, request, entry.reference_bits, entry.shapes, grid, naf_samples,
                                         windows, compete, exhaustive, deadline, true);
            }
        }
        for (const auto& [p, comparison] : crt_comparisons) {
            const auto& [reference, challenger] = comparison;
            if (reference.rate && challenger.rate)
                ecm_ts_fprintf(
                    stdout,
                    "stage1_ntt_crt21_compare: source=command p=%u type20_length=%u type20_batch=%u "
                    "type20_iter_per_s=%.9g type21_length=%u type21_batch=%u type21_iter_per_s=%.9g winner=%u\n",
                    p, reference.plan.length, reference.batch, reference.rate, challenger.plan.length,
                    challenger.batch, challenger.rate, challenger.rate > reference.rate ? 21u : 20u);
        }
        if (!measured)
            throw BudgetError("no matching Stage1 NTT length, width or batch fits the requested grid");
        return 0;
    } catch (const TimeLimit&) {
        ecm_ts_fprintf(stdout, "%s: status=time_limit\n", grid.pm1 ? "pm1_stage1_tune" : "stage1_ntt_grid");
        return 0;
    } catch (const Cancelled&) {
        return 0;
    } catch (const std::exception& e) {
        ecm_ts_fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}

} // namespace ecm_mersenne_ntt
