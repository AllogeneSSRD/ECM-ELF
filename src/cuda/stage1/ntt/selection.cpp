// Resolve production plans from recorded measurements and bounded runtime probes.
#include "tune_internal.h"
#include "cuda/ntt/runtime.h"
#include "common/stage1/execution.h"
#include "common/stage1/edwards/memory.h"
#include "common/stage1/ntt/adaptive_tune.h"
#include "common/stage1/ntt/batch_timing.h"
#include "common/stage1/ntt/dictionary.h"
#include "crt_edwards.h"
#include "dictionary_layout.h"
#include "pm1_crt.h"
#include "pm1_crt32.h"
#include "pm1_prpll.h"
#include "prpll_cache.h"
#include "profiles.h"
#include "ecm/stage1/ntt_target.h"
#include "ecm/stage1/prpll_uses.h"
#include "ecm/platform/program_version.h"
#include "common/stage2/planning/tune_portable.h"
#include "ecm/stage1/ntt_sizes.h"
#include "ecm/platform/logging.h"
#include "ecm/platform/stop.h"
#include "io/tune_file.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace ecm_mersenne_ntt::tuning {

constexpr const char* modes[] = {"linear", "weighted"};

enum class TuneMatch { Exact, LayoutHint };

static bool allows_auto_crt(unsigned p, const Stage1NttOptions& options) {
    return options.automatic() && !options.profile && !options.tile && !options.outer_max &&
           options.warp_tail < 0 && options.uses.empty() &&
           (ecm_stage1::edwards_crt_packing(13, p, options.length, options.bpw) ||
            ecm_stage1::edwards_crt_packing(20, p, options.length, options.bpw));
}

static unsigned crt_batch_capacity(const ecm_stage1::Stage1Request& request, unsigned p, unsigned window) {
    const auto& exec = request.options.execution;
    if (exec.ntt.edwards_crt_type())
        return edwards_crt_capacity(exec.device_index, p, window, exec.naf_memory_mb, exec.ntt).max_curves;
    if (!window || !allows_auto_crt(p, exec.ntt))
        return 0;
    unsigned maximum = 0;
    for (unsigned type : {13u, 20u, 21u}) {
        const auto candidates = crt_candidates(p, exec.ntt, type);
        if (!candidates.empty())
            maximum = std::max(
                maximum, edwards_crt_capacity(exec.device_index, p, window, exec.naf_memory_mb, candidates.front())
                             .max_curves);
    }
    return maximum;
}

static std::optional<BatchMemory> reusable_crt_memory(const Fields& row, const Device& device, unsigned p,
                                                      unsigned batch, unsigned window, unsigned naf_budget_mb,
                                                      const Stage1NttOptions& options) {
    try {
        const auto memory = edwards_crt_capacity(device.index, p, window, naf_budget_mb, options);
        if (memory.max_curves >= batch && reusable_dispatch(row, device, p, batch, options, window))
            return memory;
    } catch (const std::invalid_argument&) {
        // A valid recorded recipe can be inapplicable at a different exponent.
    }
    return {};
}

// Validate the candidate at the current exponent before comparing its saved rate.
static unsigned production_quality(const Fields& row, const Device& device, unsigned p, unsigned batch,
                                   const Stage1NttOptions& options, unsigned window, TuneMatch match) {
    try {
        const auto plan = describe_dispatch(device, p, batch, options, window);
        for (const auto& spec : ecm_stage1::ntt_use_specs) {
            const auto requested = options.uses[spec.use];
            if (requested != ecm_stage1::NttUses::automatic && plan.uses[spec.use] != requested)
                return 0;
        }
        if (p <= pt::optional_uint(row, "max_exp") && (match == TuneMatch::LayoutHint || same_dispatch(row, plan)))
            return 3;
    } catch (const BudgetError&) {
    } catch (const std::invalid_argument&) {}
    return 0;
}

// P-1 batch selection
static std::optional<Pm1BatchPlan>
tuned_pm1_prpll_batch(const Device& device, const std::vector<unsigned>& exponents, const Stage1NttOptions& base,
                      const pt::Profile& db, bool select_tuned_type, NttBatchDecision& choice,
                      const NttBatchRates& gold = {}, unsigned full = 0, bool report_selection = true) {
    using ecm_stage2::tune::uint;
    using ecm_stage2::tune::real;
    const auto p = exponents.front();
    // Group exponents with the same default transform class. The measured
    // exponent can use a different default when the tune fixed the length.
    const auto shortest = [length = base.length, bpw = base.bpw](unsigned type, unsigned exponent) {
        const auto recipes = prpll_recipes(type, exponent, length, bpw);
        return recipes.empty() ? 0u : prpll_recipe_length(recipes.front().fft);
    };

    struct CandidateBatch {
        Stage1NttOptions options;
        unsigned available, distance, max_exp, length_class;
        double rate;
    };

    std::map<unsigned, std::map<unsigned, CandidateBatch>> candidates;
    for (const auto& row : db.pm1_stage1) {
        const auto type = unsigned(pt::optional_uint(row, "pm1_type", 1));
        if (!is_prpll_type(type) || (!select_tuned_type && type != base.type_pm1))
            continue;
        const auto batch = unsigned(uint(row, "batch"));
        const auto reference = unsigned(uint(row, "reference_bits"));
        const auto max_exp = unsigned(uint(row, "max_exp"));
        if (batch > base.max_batch || batch > exponents.size() || p > max_exp ||
            (base.length && uint(row, "length") != base.length) || uint(row, "peak_bytes") > device.budget ||
            (base.window >= 0 && uint(row, "graph_bits") != unsigned(base.window)))
            continue;
        const auto& condition = db.conditions.at(uint(row, "condition"));
        if (!pt::device_matches(condition, device.uuid))
            continue;
        if (reference != p && !row.count("timed_steps"))
            continue;
        auto options = base;
        options.type_pm1 = type;
        options.length = unsigned(uint(row, "length"));
        options.window = int(uint(row, "graph_bits"));
        options.prpll_fft = pt::text(row, "fft");
        if (row.count("prpll_uses"))
            options.prpll_uses = pt::text(row, "prpll_uses");
        options.prpll_l2 = uint(row, "l2_persist") != 0;
        options.prpll_plan.clear();
        const auto length_class = shortest(type, p);
        const auto incompatible = std::find_if(exponents.begin(), exponents.end(), [&](unsigned exponent) {
            return exponent > max_exp || shortest(type, exponent) != length_class ||
                   !prpll_recipe_accepts(type, exponent, options.prpll_fft, options.bpw);
        });
        const auto available = unsigned(incompatible - exponents.begin());
        if (available < batch)
            continue;
        const auto distance = p > reference ? p - reference : reference - p;
        const auto rate = real(row, "iter_per_s");
        auto& batches = candidates[type];
        const auto prior = batches.find(batch);
        if (prior == batches.end() ||
            std::pair{distance, -rate} < std::pair{prior->second.distance, -prior->second.rate})
            batches.insert_or_assign(
                batch, CandidateBatch{std::move(options), available, distance, max_exp, length_class, rate});
    }
    const auto fallback = choice;
    for (;;) {
        choice = fallback;
        unsigned type = 0, batch = 0;
        if (base.batch_policy.legacy()) {
            // Preserve the historical per-backend threshold before comparing winners.
            for (const auto& [backend, batches] : candidates) {
                NttBatchRates rates;
                for (const auto& [count, entry] : batches)
                    rates.add(count, entry.rate);
                const auto ranked = choose_ntt_batch(rates, base);
                if (ranked.rate > choice.rate) {
                    type = backend;
                    batch = ranked.batch;
                    choice = ranked;
                }
            }
        } else {
            auto rates = gold;
            std::map<unsigned, unsigned> owners;
            for (const auto& [backend, batches] : candidates)
                for (const auto& [count, entry] : batches) {
                    if (rates.rows.count(count) && rates.rows.at(count) >= entry.rate)
                        continue;
                    rates.add(count, entry.rate);
                    owners[count] = backend;
                }
            choice = choose_ntt_batch(rates, base, full);
            if (choice.rate && owners.count(choice.batch)) {
                batch = choice.batch;
                type = owners.at(batch);
            }
        }
        if (!batch)
            return {};
        const auto& entry = candidates.at(type).at(batch);
        auto options = entry.options;
        options.max_batch = batch;
        const auto per_lane = device.budget / batch;
        const auto fits = [index = device.index, options,
                           per_lane](unsigned exponent) -> std::optional<PrpllCandidate> {
            try {
                auto plan = pm1_prpll_plan(index, exponent, options);
                if (plan.buffer_bytes <= per_lane)
                    return plan;
            } catch (const std::exception&) {}
            return {};
        };
        const auto first = fits(p);
        if (!first || !std::all_of(exponents.begin() + 1, exponents.begin() + batch,
                                   [&](unsigned exponent) { return fits(exponent).has_value(); })) {
            candidates.at(type).erase(batch);
            continue;
        }
        Pm1BatchPlan selected{batch, entry.available, std::move(options), {}};
        selected.selection = choice.details(base);
        if (batch == 1)
            selected.ntt.prpll_plan = first->id;
        else
            selected.accepts = [shortest, type, length_class = entry.length_class, options = selected.ntt,
                                limit = entry.max_exp, fits](unsigned exponent) {
                return exponent <= limit && shortest(type, exponent) == length_class &&
                       prpll_recipe_accepts(type, exponent, options.prpll_fft, options.bpw) &&
                       fits(exponent).has_value();
            };
        if (report_selection)
            ecm_ts_fprintf(stdout,
                           "pm1_stage1_prpll_selection: p=%u type=%u length=%u plan=%s graph=%d l2=%u batch=%u\n",
                           p, type, selected.ntt.length, first->id.c_str(), selected.ntt.window,
                           unsigned(selected.ntt.prpll_l2), batch);
        return selected;
    }
}

static Pm1BatchPlan select_pm1_goldilocks_batch(int index, const std::vector<unsigned>& exponents,
                                                const Stage1NttOptions& weighted, const pt::Profile& db,
                                                const Device* device, bool select_tuned_type) {
    using ecm_stage2::tune::uint;
    using ecm_stage2::tune::real;
    Pm1BatchPlan selected{1, 1, weighted, {}};
    cudaDeviceProp prop{};
    if (!weighted.length)
        CK(cudaGetDeviceProperties(&prop, index));
    const bool wide_radix5 = is_laptop_4060(prop.major, prop.minor, prop.multiProcessorCount, prop.name);
    const auto fallback = [weighted, wide_radix5](unsigned p) {
        const auto normal = resolve_packing(p, weighted, true, WeightedBound::Pm1).length;
        if (weighted.weighted() && wide_radix5 && (normal == 393216 || normal == 786432)) {
            auto shorter = weighted;
            shorter.length = normal / 6 * 5;
            if (make_candidate(p, shorter, true, WeightedBound::Pm1))
                return shorter.length;
        }
        return normal;
    };
    selected.ntt.length = fallback(exponents.at(0));
    selected.selection = choose_ntt_batch({}, weighted).details(weighted);
    if (!device)
        return selected;
    std::vector<Fields> rows;
    for (const auto& row : db.pm1_stage1) {
        const auto& condition = db.conditions.at(uint(row, "condition"));
        if (pt::optional_uint(row, "pm1_type", 1) == weighted.type_pm1 && pt::tested_fine(row) &&
            uint(row, "batch") <= weighted.max_batch && uint(row, "peak_bytes") <= device->budget &&
            pt::device_matches(condition, device->uuid))
            rows.push_back(row);
    }
    NttBatchRates rates;

    struct BatchShape {
        Stage1NttOptions ntt;
        unsigned max_exp;
    };

    std::map<unsigned, BatchShape> plans;
    const auto length_for = [weighted, fallback](unsigned p, const std::vector<Fields>& candidates) {
        unsigned length = 0;
        double best = 0;
        auto options = weighted;
        std::map<unsigned, std::optional<Candidate>> shapes;
        for (const auto& row : candidates) {
            if (uint(row, "max_exp") < p)
                continue;
            const auto n = unsigned(uint(row, "length")), batch = unsigned(uint(row, "batch"));
            if (weighted.length && n != weighted.length)
                continue;
            auto [it, inserted] = shapes.try_emplace(n);
            if (inserted) {
                options.length = n;
                it->second = make_candidate(p, options, true, WeightedBound::Pm1);
            }
            const auto& shape = it->second;
            if (!shape || !decode_plan(row, shape->shape, p, batch, weighted))
                continue;
            const auto rate = real(row, "iter_per_s");
            if (rate > best) {
                best = rate;
                length = n;
            }
        }
        return length ? length : fallback(p);
    };
    // Resolve each task against its own coefficient and packing bounds before
    // grouping. Two moduli sharing a transform can use different digit widths.
    unsigned common = 0;
    for (unsigned i = 0; i < exponents.size(); ++i) {
        unsigned length;
        try {
            length = length_for(exponents[i], rows);
        } catch (const std::invalid_argument&) {
            if (i)
                break;
            throw;
        }
        if (!i)
            common = length;
        if (length != common)
            break;
        selected.available = i + 1;
    }
    selected.ntt.length = common;
    for (const auto& row : rows) {
        const unsigned batch = unsigned(uint(row, "batch"));
        if (uint(row, "length") != common || (!weighted.batch_policy.legacy() && batch > selected.available))
            continue;
        const auto count = std::min(batch, selected.available);
        const auto largest = *std::max_element(exponents.begin(), exponents.begin() + count);
        if (largest > uint(row, "max_exp"))
            continue;
        const auto shape = resolve_packing(largest, selected.ntt, true, WeightedBound::Pm1);
        const auto cached = decode_plan(row, shape, largest, batch, selected.ntt);
        if (!cached)
            continue;
        if (rates.rows.count(batch) && cached->rate <= rates.rows.at(batch))
            continue;
        rates.add(batch, cached->rate);
        auto& plan = plans.insert_or_assign(batch, BatchShape{cached->options, unsigned(uint(row, "max_exp"))})
                         .first->second;
        plan.ntt.bpw = weighted.bpw;
        // Legacy single-bit rows still provide the launch shape and batch.
        // Use the grouped default until this shape has been measured on the
        // scaled-carry path, unless the user explicitly fixed the window.
        if (weighted.window < 0 && cached->options.window == 1 && common >= pm1_grouped_graph_min_length &&
            largest / common >= pm1_scaled_min_digit_bits && !(uint(row, "dataflow") & Pm1WindowScale))
            plan.ntt.window = pm1_max_graph_bits;
    }
    auto choice = choose_ntt_batch(rates, weighted, selected.available > 1 ? selected.available : 0);
    if (select_tuned_type)
        if (auto tuned =
                tuned_pm1_prpll_batch(*device, exponents, weighted, db, true, choice, rates, selected.available))
            return std::move(*tuned);
    selected.selection = choice.details(weighted);
    const auto batch = choice.batch;
    if (choice.rate) {
        selected.batch = batch;
        selected.ntt = plans.at(batch).ntt;
    }
    if (selected.batch > 1) {
        selected.accepts = [length_for, common, plan = plans.at(batch), rows = std::move(rows)](unsigned p) {
            if (p > plan.max_exp)
                return false;
            try {
                return length_for(p, rows) == common &&
                       resolve_packing(p, plan.ntt, true, WeightedBound::Pm1).length == common;
            } catch (const std::invalid_argument&) {
                return false;
            }
        };
    }
    return selected;
}

static std::optional<Pm1BatchPlan> select_pm1_crt_batch(int index, const std::vector<unsigned>& exponents,
                                                        const Stage1NttOptions& base, const pt::Profile& db,
                                                        const Device* device, unsigned type,
                                                        double* best_rate = nullptr) {
    using ecm_stage2::tune::uint;
    using ecm_stage2::tune::real;
    auto options = pm1_options(base);
    options.type_pm1 = type;
    if (is_pm1_crt32_type(type))
        options.window = base.window;
    const auto resolve_length = [&](unsigned p) -> std::optional<unsigned> {
        try {
            if (is_pm1_crt32_type(type))
                return pm1_crt32_length(index, type, p, options);
            return pm1_crt_length(p, options);
        } catch (const std::exception&) {
            return {};
        }
    };
    const auto first_length = resolve_length(exponents.front());
    if (!first_length)
        return {};
    unsigned available = 1;
    for (size_t i = 1; i < exponents.size(); ++i) {
        const auto len = resolve_length(exponents[i]);
        if (!len || *len != *first_length)
            break;
        ++available;
    }
    Pm1BatchPlan selected{1, available, options, {}};
    selected.ntt.length = *first_length;
    selected.selection = choose_ntt_batch({}, options).details(options);
    if (device) {
        NttBatchRates rates;

        struct RowInfo {
            int window;
            unsigned tile;
            unsigned outer_max;
            unsigned max_exp;
            double rate;
        };

        std::map<unsigned, RowInfo> plans;
        for (const auto& row : db.pm1_stage1) {
            if (pt::optional_uint(row, "pm1_type", 1) != type)
                continue;
            const auto& condition = db.conditions.at(uint(row, "condition"));
            if (!pt::device_matches(condition, device->uuid))
                continue;
            if (pt::optional_uint(row, "sample_phase", 2) != 2)
                continue;
            const unsigned batch = unsigned(uint(row, "batch"));
            if (!batch || batch > options.max_batch || uint(row, "peak_bytes") > device->budget)
                continue;
            if (uint(row, "length") != *first_length)
                continue;
            if (!options.batch_policy.legacy() && batch > available)
                continue;
            const auto count = std::min(batch, available);
            const auto largest = *std::max_element(exponents.begin(), exponents.begin() + count);
            const unsigned max_exp = unsigned(uint(row, "max_exp"));
            if (largest > max_exp)
                continue;
            const int row_window = int(uint(row, "graph_bits"));
            if (base.window >= 0 && row_window != base.window)
                continue;
            const double rate = real(row, "iter_per_s");
            if (rates.rows.count(batch) && rate <= rates.rows.at(batch))
                continue;
            rates.add(batch, rate);
            plans.insert_or_assign(batch,
                                   RowInfo{row_window, unsigned(pt::optional_uint(row, "tile")),
                                           unsigned(pt::optional_uint(row, "max_radix_bits")), max_exp, rate});
        }
        if (!rates.rows.empty()) {
            auto choice = choose_ntt_batch(rates, options, available > 1 ? available : 0);
            // If available tasks exceed the largest tuned anchor <= available (e.g. 24 tasks
            // on a 60-SM GPU when anchors are 1,2,4,8,16,32,60), micro-probe the wave-snapped
            // target batch (~100ms) so the GPU isn't left under-utilized at batch=16.
            if (is_pm1_crt32_type(type) && options.runtime_enabled && available > 1) {
                const unsigned wave = ntt_wave_unit(*device, selected.ntt, *first_length, true);
                const unsigned cap_avail = std::min(available, options.max_batch);
                const unsigned probe_target = ecm_stage1::snap_batch_to_wave(cap_avail, wave);
                if (probe_target > 1 && probe_target > choice.batch && !rates.rows.count(probe_target)) {
                    try {
                        Plan dry_plan;
                        const auto dry = pm1_crt32_probe(index, exponents.front(), selected.ntt, dry_plan, {});
                        const size_t est_bytes = dry.owned_bytes ? size_t(probe_target) * dry.owned_bytes : 0;
                        if (est_bytes <= device->budget) {
                            const unsigned largest =
                                *std::max_element(exponents.begin(), exponents.begin() + probe_target);
                            std::vector<uint8_t> probe_bits(2048);
                            uint32_t rng = 0x9e3779b9u ^ largest;
                            for (auto& b : probe_bits) {
                                rng ^= rng << 13;
                                rng ^= rng >> 17;
                                rng ^= rng << 5;
                                b = uint8_t(rng & 1u);
                            }
                            const auto sample = pm1_crt32_probe_batch(index, largest, selected.ntt, probe_target,
                                                                      /*repeats=*/2, /*target_ms=*/50, probe_bits);
                            if (!sample.times_ms.empty() && sample.steps && sample.peak_bytes <= device->budget) {
                                auto ordered = sample.times_ms;
                                std::sort(ordered.begin(), ordered.end());
                                const double median_ms =
                                    ordered.size() % 2
                                        ? ordered[ordered.size() / 2]
                                        : 0.5 * (ordered[ordered.size() / 2 - 1] + ordered[ordered.size() / 2]);
                                if (median_ms > 0) {
                                    const double probe_rate =
                                        1000.0 * double(probe_target) * double(sample.steps) / median_ms;
                                    rates.add(probe_target, probe_rate);
                                    plans.insert_or_assign(
                                        probe_target,
                                        RowInfo{int(sample.plan.window), sample.plan.tile, sample.plan.outer_max,
                                                sample.plan.max_exp, probe_rate});
                                    choice = choose_ntt_batch(rates, options, probe_target);
                                    ecm_ts_fprintf(
                                        stdout,
                                        "pm1_stage1_batch_probe: type=%u length=%u batch=%u iter_per_s=%.3f "
                                        "selected=%u\n",
                                        type, *first_length, probe_target, probe_rate, choice.batch);
                                    if (!base.tune_file.empty()) {
                                        try {
                                            const auto path = std::filesystem::path(base.tune_file);
                                            ecm_io::TuneFileWriter writer(path);
                                            auto latest = load_profile(path, &writer);
                                            const auto cond_id =
                                                latest.condition({{"uuid_hex", pt::quoted(device->uuid)}});
                                            Measurement m;
                                            m.batch = probe_target;
                                            m.plan = sample.plan;
                                            m.ms = sample.times_ms;
                                            m.owned = sample.owned_bytes;
                                            m.observed = sample.peak_bytes;
                                            m.budget = device->budget;
                                            m.steps = sample.steps;
                                            auto row = encode_measurement(m, sample.steps);
                                            row.erase("naf_memory_bytes");
                                            row["condition"] = std::to_string(cond_id);
                                            row["pm1_type"] = std::to_string(type);
                                            row["ntt_type"] = pt::quoted(type == 20 ? pt::crt20_ntt_type
                                                                                    : pt::crt21_ntt_type);
                                            row["reference_bits"] = std::to_string(largest);
                                            row["b1"] = "128";
                                            row["sample_phase"] = "2";
                                            row["sample_target_ms"] = "50";
                                            row["timed_steps"] = std::to_string(sample.steps);
                                            row["median_ms"] = pt::numeric(median_ms);
                                            latest.update_pm1(std::move(row));
                                            writer.write(latest.production_bytes(true));
                                        } catch (const std::exception& e) {
                                            ecm_ts_fprintf(stderr, "P-1 batch probe tune write: %s\n", e.what());
                                        }
                                    }
                                }
                            }
                        }
                    } catch (const std::exception& e) {
                        ecm_ts_fprintf(stderr, "pm1_stage1_batch_probe_skip: type=%u batch=%u (%s)\n", type,
                                       probe_target, e.what());
                    }
                }
            }
            selected.selection = choice.details(options);
            if (choice.rate) {
                selected.batch = choice.batch;
                const auto& info = plans.at(choice.batch);
                selected.ntt.window = info.window;
                if (!base.tile && info.tile && type == pm1_goldilocks_m61)
                    selected.ntt.tile = info.tile;
                if (!base.outer_max && info.outer_max && type == pm1_goldilocks_m61)
                    selected.ntt.outer_max = info.outer_max;
                if (best_rate)
                    *best_rate = choice.rate;
                if (selected.batch > 1) {
                    const unsigned common = *first_length;
                    const unsigned cap_exp = info.max_exp;
                    selected.accepts = [index, type, options, common, cap_exp](unsigned p) {
                        if (p > cap_exp)
                            return false;
                        try {
                            const unsigned len = is_pm1_crt32_type(type)
                                                     ? pm1_crt32_length(index, type, p, options)
                                                     : pm1_crt_length(p, options);
                            return len == common;
                        } catch (const std::exception&) {
                            return false;
                        }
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
        const unsigned mem_cap =
            dry.owned_bytes ? unsigned(std::min<size_t>(available, dev.budget / dry.owned_bytes)) : available;
        const unsigned raw_untuned = std::min({available, base.max_batch_pm1, mem_cap});
        const unsigned wave = ntt_wave_unit(dev, selected.ntt, *first_length, true);
        const unsigned untuned = ecm_stage1::snap_batch_to_wave(raw_untuned, wave);
        if (untuned > 1) {
            selected.batch = untuned;
            const unsigned common = *first_length;
            selected.accepts = [index, type, options, common](unsigned p) {
                try {
                    const unsigned len = is_pm1_crt32_type(type) ? pm1_crt32_length(index, type, p, options)
                                                                 : pm1_crt_length(p, options);
                    return len == common;
                } catch (const std::exception&) {
                    return false;
                }
            };
        }
    }
    return selected;
}

// Runtime plan comparison
static std::optional<CachedPlan> best_crt_plan(const ecm_stage1::Stage1Request& request, const Device& device,
                                               const pt::Profile& db, TuneMatrix& matrix, unsigned p,
                                               unsigned batch, unsigned window, const Stage1NttOptions& options,
                                               BatchMemory& best_memory, bool& measured) {
    using ecm_stage2::tune::uint;
    using Fusion = Stage1NttOptions::CrtFusion;
    const unsigned explicit_type = options.edwards_crt_type();
    const auto naf_budget_mb = request.options.execution.naf_memory_mb;
    const auto type21 = short_crt_candidates(p, options, 21, true);
    const bool compare_type21 = !explicit_type && !type21.empty();
    std::optional<CachedPlan> best, best_type20;
    for (unsigned type : {13u, 20u, 21u}) {
        if (explicit_type && explicit_type != type)
            continue;
        const auto candidates = type == 21 ? type21 : short_crt_candidates(p, options, type, true);
        if (candidates.empty())
            continue;
        const bool fill_reference = type == 20 && compare_type21;
        std::set<std::pair<unsigned, Fusion>> covered;
        std::optional<CachedPlan> saved;
        BatchMemory saved_memory{};
        bool fresh = false;

        // Different reference exponents, B1s and Graph lengths can compete
        // for this request. Keep the original rows for other requests.
        struct Entry {
            const Fields* row;
            CachedPlan plan;
        };

        std::vector<Entry> ranked;
        for (const auto& row : db.stage1_ntt) {
            if (pt::edwards_crt_type(row) != type)
                continue;
            const auto& condition = db.conditions.at(uint(row, "condition"));
            if (!pt::device_matches(condition, device.uuid))
                continue;
            auto plan = decode_crt(row, options, p, batch, window);
            if (plan && plan->rate > 0)
                ranked.push_back({&row, std::move(*plan)});
        }
        std::stable_sort(ranked.begin(), ranked.end(),
                         [](const Entry& a, const Entry& b) { return a.plan.rate > b.plan.rate; });
        const bool probe = options.runtime_enabled && request.b1 >= 2;
        unsigned checked = 0;
        const Fields* selected = nullptr;
        for (const auto& entry : ranked) {
            const auto& plan = entry.plan;
            const auto key = std::make_pair(plan.options.length, plan.options.crt_fusion);
            // Only runtime probes need to know about slower, already covered
            // shapes. Never mark a shape covered before checking admission.
            if (saved) {
                if (!probe || type != 20)
                    break;
                if (!fill_reference) {
                    if (saved->options.crt_fusion == Fusion::FourWay)
                        break;
                    if (key.first != saved->options.length || key.second != Fusion::FourWay)
                        continue;
                }
                if (covered.count(key))
                    continue;
            }
            ++checked;
            const auto memory =
                reusable_crt_memory(*entry.row, device, p, batch, window, naf_budget_mb, plan.options);
            if (!memory)
                continue;
            if (type == 20)
                covered.insert(key);
            if (!saved) {
                saved = plan;
                saved_memory = *memory;
                selected = entry.row;
            }
        }
        if (request.options.execution.ntt_diagnostics && selected && ranked.size() > 1)
            ecm_ts_fprintf(stdout,
                           "stage1_ntt_crt_cache: type=%u p=%u batch=%u naf=%u candidates=%zu checked=%u "
                           "length=%u max_exp=%u graph=%u reference_bits=%u b1=%llu iter_per_s=%.3f\n",
                           type, p, batch, window, ranked.size(), checked, saved->options.length,
                           unsigned(uint(*selected, "max_exp")), unsigned(saved->options.window),
                           unsigned(pt::optional_uint(*selected, "reference_bits")),
                           static_cast<unsigned long long>(pt::optional_uint(*selected, "b1")), saved->rate);
        if (probe) {
            const auto sample = [&](const Stage1NttOptions& candidate) {
                const auto key = std::make_pair(candidate.length, candidate.crt_fusion);
                if (covered.count(key))
                    return;
                const auto memory = edwards_crt_capacity(device.index, p, window, naf_budget_mb, candidate);
                if (memory.max_curves < batch)
                    return;
                const auto score = matrix.sample(candidate, batch, SamplePhase::Coarse);
                if (!score.rate)
                    return;
                covered.insert(key);
                if (!saved || score.rate > saved->rate) {
                    saved = CachedPlan{fixed_plan(candidate, score.plan), score.rate};
                    saved_memory = memory;
                    fresh = true;
                }
            };
            if (type == 20 && saved && saved->options.crt_fusion == Fusion::Separate) {
                auto fused = saved->options;
                const auto packing = ecm_stage1::edwards_crt_packing(type, p, fused.length, options.bpw);
                if (packing && packing->fused) {
                    fused.crt_fusion = Fusion::FourWay;
                    sample(fused);
                }
            }
            if (!saved || fill_reference)
                for (const auto& candidate : candidates)
                    sample(candidate);
        }
        if (type == 20)
            best_type20 = saved;
        if (type == 21 && compare_type21) {
            if (!saved || !best_type20)
                continue;
            ecm_ts_fprintf(stdout,
                           "stage1_ntt_crt21_compare: source=runtime p=%u batch=%u naf=%u type20_length=%u "
                           "type20_iter_per_s=%.9g type21_length=%u type21_iter_per_s=%.9g winner=%u\n",
                           p, batch, window, best_type20->options.length, best_type20->rate, saved->options.length,
                           saved->rate, saved->rate > best_type20->rate ? 21u : 20u);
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
static bool amortizes_probe(double b1, unsigned batch, double rate) {
    return rate > 0 && 1.44 * b1 * batch >= 20 * rate;
}

static std::string paired_key(const Plan& plan) {
    std::ostringstream out;
    out << plan.length << '/' << plan.bpw << '/' << plan.max_exp << '/' << plan.tile << '/' << plan.outer_max
        << '/' << plan.window << '/' << plan.warp_tail << '/' << plan.dataflow << '/' << plan.forward << '/'
        << plan.inverse << '/' << plan.uses.text();
    return out.str();
}

// Keep the decision separate from length, window and batch measurements.
// The two passes share a calibration point and a stratified NAF block.
static unsigned paired_selection(const ecm_stage1::Stage1Request& request, const Device& device,
                                 const pt::Profile& db, TuneMatrix& matrix, unsigned p, unsigned batch,
                                 unsigned window,
                                 const std::array<std::optional<CachedPlan>, CandidateCount>& choices,
                                 const std::array<unsigned, CandidateCount>& quality, unsigned first,
                                 const char*& source) {
    const auto& config = request.options.execution.ntt;
    if (!window || config.length || !config.tight_weighted_bound || !quality[first] ||
        !choices[first]->options.weighted())
        return first;
    unsigned second = CandidateCount;
    for (unsigned i = Weighted; i < CandidateCount; ++i) {
        if (i == first || !choices[i] || quality[i] != quality[first])
            continue;
        if (second == CandidateCount || choices[i]->rate > choices[second]->rate)
            second = i;
    }
    if (second == CandidateCount || choices[second]->rate < 0.94 * choices[first]->rate)
        return first;
    const bool probe = config.runtime_enabled && amortizes_probe(request.b1, batch, choices[first]->rate);
    if (!probe && config.tune_file.empty())
        return first;
    const unsigned finalists[] = {first, second};
    std::array<Plan, 2> plans;
    try {
        for (unsigned i = 0; i < 2; ++i)
            plans[i] = describe_dispatch(device, p, batch, choices[finalists[i]]->options, window,
                                         size_t(request.options.execution.naf_memory_mb) * ecm_edwards_memory::mb);
    } catch (const BudgetError&) {
        return first;
    } catch (const std::invalid_argument&) {
        return first;
    }
    const auto scope = "paired-v1/" + std::to_string(p) + "/" + std::to_string(uint64_t(request.b1)) + "/" +
                       std::to_string(window) + "/" + std::to_string(batch);
    const auto key_a = paired_key(plans[0]), key_b = paired_key(plans[1]);
    const auto keys = std::minmax(key_a, key_b);
    const auto search = std::string(ecm_program::version) + "/" + keys.first + ":" + keys.second;
    using ecm_stage2::tune::uint;
    for (const auto& row : db.stage1_ntt) {
        if (!pt::stage1_paired(row) || pt::text(row, "batch_scope") != scope || !row.count("batch_search") ||
            pt::text(row, "batch_search") != search || !fits_recorded_memory(row, device, request))
            continue;
        const auto& condition = db.conditions.at(uint(row, "condition"));
        if (!pt::device_matches(condition, device.uuid))
            continue;
        for (unsigned i = 0; i < 2; ++i) {
            if (!same_dispatch(row, plans[i]))
                continue;
            source = "paired_cache";
            return finalists[i];
        }
    }
    if (!probe)
        return first;
    const double started = now_s();
    std::array<Fields, 2> rows;
    // Limit the pilot block on slow plans. Calibration rounds down to
    // a balanced block, or one addition cycle for the smallest sample.
    const unsigned steps = unsigned(std::clamp(0.05 * choices[second]->rate / batch, 1., 64.));
    double rates[2][2]{};
    for (unsigned round = 0; round < 4; ++round) {
        const unsigned i = round == 1 || round == 2;
        SampleReport report;
        Fields row;
        const auto sample = matrix.sample(choices[finalists[i]]->options, batch, SamplePhase::Coarse, &row, 100,
                                          true, &report, steps);
        if (!(sample.rate > 0) || !same_dispatch(row, plans[i]))
            return first;
        rates[i][round / 2] = sample.rate;
        // Keep one real group as evidence, not a fictitious averaged block.
        if (round < 2 || sample.rate < rates[i][0])
            rows[i] = std::move(row);
    }
    const auto mean = [&](unsigned i) { return 2 / (1 / rates[i][0] + 1 / rates[i][1]); };
    const unsigned win = rates[1][0] > rates[0][0] && rates[1][1] > rates[0][1] && mean(1) > mean(0) * 1.01;
    auto& row = rows[win];
    row["batch_scope"] = pt::quoted(scope);
    row["batch_search"] = pt::quoted(search);
    try {
        save_measurements(config.tune_file, device, {std::move(row)}, scope);
    } catch (const std::exception& e) {
        ecm_ts_fprintf(stderr, "Stage1 NTT paired write: %s\n", e.what());
    }
    ecm_ts_fprintf(stdout,
                   "stage1_ntt_paired: p=%u batch=%u naf=%u a=%u b=%u abba_iter_s=%.3f,%.3f,%.3f,%.3f "
                   "winner=%u elapsed_ms=%.3f\n",
                   p, batch, window, plans[0].length, plans[1].length, rates[0][0], rates[1][0], rates[1][1],
                   rates[0][1], plans[win].length, 1000 * (now_s() - started));
    source = "paired";
    return finalists[win];
}

} // namespace ecm_mersenne_ntt::tuning

namespace ecm_mersenne_ntt {
using namespace tuning;

Pm1BatchPlan select_pm1_batch(int index, const std::vector<unsigned>& exponents, const Stage1NttOptions& base,
                              bool select_tuned_type, bool report_selection) {
    const auto weighted = pm1_options(base);
    pt::Profile db;
    try {
        db = load_profile(base.tune_file);
    } catch (const std::exception& e) {
        ecm_ts_fprintf(stderr, "P-1 tune read: %s\n", e.what());
    }
    std::optional<Device> device;
    if (!db.pm1_stage1.empty())
        device = device_info(index, base.memory_mib);
    if (base.type_pm1 == pm1_goldilocks_m61 || is_pm1_crt32_type(base.type_pm1)) {
        if (auto selected =
                select_pm1_crt_batch(index, exponents, base, db, device ? &*device : nullptr, base.type_pm1))
            return std::move(*selected);
        throw std::invalid_argument("selected P-1 CRT type does not support this exponent or length");
    }
    auto choice = choose_ntt_batch({}, weighted);
    const auto prpll = [&]() -> std::optional<Pm1BatchPlan> {
        if (device)
            return tuned_pm1_prpll_batch(*device, exponents, weighted, db, select_tuned_type, choice, {}, 0,
                                         report_selection);
        return {};
    };
    if (is_prpll_type(base.type_pm1)) {
        if (auto tuned = prpll())
            return std::move(*tuned);
        const auto plan = pm1_prpll_plan(index, exponents.front(), weighted);
        unsigned batch = 1;
        unsigned available = 1;
        const unsigned limit =
            weighted.max_batch ? std::min<unsigned>(unsigned(exponents.size()), weighted.max_batch) : 1u;
        if (limit > 1) {
            size_t free = 0, total = 0;
            if (cudaSetDevice(index) == cudaSuccess && cudaMemGetInfo(&free, &total) == cudaSuccess) {
                const auto budget = memory_budget(free, base.memory_mib);
                const size_t per_lane = plan.buffer_bytes > plan.shared_bytes
                                            ? (plan.buffer_bytes - plan.shared_bytes)
                                            : plan.buffer_bytes;
                const size_t shared = plan.shared_bytes;
                unsigned compatible = 1;
                for (size_t i = 1; i < exponents.size() && compatible < limit; ++i) {
                    if (!prpll_recipe_accepts(base.type_pm1, exponents[i], plan.fft, weighted.bpw))
                        break;
                    const size_t needed = shared + size_t(compatible + 1) * per_lane;
                    if (needed > budget)
                        break;
                    ++compatible;
                }
                batch = available = compatible;
            }
        }
        Pm1BatchPlan selected{batch, available, weighted, {}};
        selected.ntt.length = plan.length;
        selected.ntt.prpll_fft = plan.fft;
        selected.ntt.prpll_uses = plan.uses;
        selected.ntt.prpll_plan = batch == 1 ? plan.id : std::string{};
        selected.selection = choice.details(weighted);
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
        auto gold = select_pm1_goldilocks_batch(index, exponents, weighted, db, device ? &*device : nullptr,
                                                select_tuned_type);
        if (best_crt && best_crt_rate > 0) {
            // Compare against tuned Goldilocks rate (if any).
            double gold_rate = 0;
            if (device) {
                for (const auto& row : db.pm1_stage1) {
                    if (pt::optional_uint(row, "pm1_type", 1) != gold.ntt.type_pm1 || !pt::tested_fine(row) ||
                        ecm_stage2::tune::uint(row, "length") != gold.ntt.length ||
                        ecm_stage2::tune::uint(row, "batch") != gold.batch)
                        continue;
                    const auto& cond = db.conditions.at(ecm_stage2::tune::uint(row, "condition"));
                    if (pt::device_matches(cond, device->uuid))
                        gold_rate = std::max(gold_rate, ecm_stage2::tune::real(row, "iter_per_s"));
                }
            }
            if (best_crt_rate > gold_rate)
                return std::move(*best_crt);
        }
        return gold;
    } catch (const std::invalid_argument&) {
        if (best_crt)
            return std::move(*best_crt);
        if (select_tuned_type)
            if (auto tuned = prpll())
                return std::move(*tuned);
        throw;
    }
}

bool stage1_ntt_supports_edwards(unsigned p, const Stage1NttOptions& options) {
    if (allows_auto_crt(p, options))
        return true;
    const auto shapes = tune_shapes(p, options, true);
    return std::any_of(shapes.begin(), shapes.end(), [](const auto& shape) { return bool(shape); });
}

// Production dispatch
Stage1NttOptions select_tuned_plan(const ecm_stage1::Stage1Request& request, unsigned p, unsigned batch,
                                   const Stage1NttOptions& options, unsigned window, bool require_capacity,
                                   BatchMemory& memory, unsigned preferred_batch,
                                   const std::vector<int16_t>* resume_naf) {
    const auto type = options.edwards_crt_type();
    const auto device = device_info(request.options.execution.device_index, options.memory_mib);
    const bool compare_crt = window && allows_auto_crt(p, options);
    auto candidates = type          ? Candidates{}
                      : compare_crt ? tune_shapes(p, options, true)
                                    : production_shapes(p, options, window != 0);
    const auto capacities = production_capacity(request, device, p, window, candidates);
    const bool any_fits = std::any_of(capacities.begin(), capacities.end(), [batch](const BatchMemory& capacity) {
        return capacity.max_curves >= batch;
    });
    if (any_fits || (require_capacity && batch > 1)) {
        for (unsigned mode = 0; mode < CandidateCount; ++mode)
            if (capacities[mode].max_curves < batch)
                candidates[mode].reset();
    }
    if (!type && !compare_crt &&
        std::none_of(candidates.begin(), candidates.end(), [](const auto& plan) { return plan.has_value(); }))
        throw BudgetError("no Stage1 NTT plan fits the batch memory budget");
    std::array<std::optional<CachedPlan>, CandidateCount> choices;
    std::array<unsigned, CandidateCount> quality{};
    const bool resume_probe =
        resume_naf && !compare_crt && options.automatic() && options.runtime_enabled && !options.tune_file.empty();
    std::array<std::optional<CachedPlan>, CandidateCount> resume_hints;
    std::array<unsigned, CandidateCount> resume_distances{};
    pt::Profile db;
    try {
        db = load_profile(options.tune_file);
    } catch (const std::exception& e) {
        ecm_ts_fprintf(stderr, "Stage1 NTT tune read: %s\n", e.what());
    }
    using ecm_stage2::tune::uint;
    for (const auto& row : db.stage1_ntt) {
        if (pt::stage1_paired(row))
            continue;
        if (pt::edwards_crt_type(row))
            continue;
        if (compare_crt && options.runtime_enabled && (!pt::is_stratified_naf(row) || uint(row, "batch") != batch))
            continue;
        const auto measured_batch = unsigned(uint(row, "batch"));
        const bool shrinking = measured_batch > batch && measured_batch == preferred_batch;
        const bool resume_hint = resume_probe && measured_batch != batch;
        if (measured_batch != batch && !shrinking && !resume_hint)
            continue;
        // A larger measurement provides a shape hint. Admission uses the
        // current capacity and dispatch at the actual, smaller batch below.
        if (!shrinking && !resume_hint && !fits_recorded_memory(row, device, request))
            continue;
        if (p > pt::optional_uint(row, "max_exp"))
            continue;
        const bool current = compatible_workload(row, request, window) ||
                             (pt::is_runtime_stage1_ntt(row) && pt::text(row, "curve") == curve_name(request) &&
                              uint(row, "naf_window") == window);
        if (!current && (shrinking || resume_hint || row.count("benchmark_kind") || window))
            continue;
        const auto& condition = db.conditions.at(uint(row, "condition"));
        if (!pt::device_matches(condition, device.uuid))
            continue;
        const bool weighted = pt::text(row, "ntt_type") == pt::weighted_ntt_type;
        for (unsigned mode = 0; mode < CandidateCount; ++mode) {
            const auto& plan = candidates[mode];
            if (!plan || plan->options.weighted() != weighted ||
                ((shrinking || resume_hint) && capacities[mode].max_curves < batch))
                continue;
            auto sample = decode_plan(row, plan->shape, p, measured_batch, plan->options);
            if (!sample)
                continue;
            if (measured_batch != batch)
                sample->options.uses = {};
            if (resume_hint) {
                if (choices[mode])
                    continue;
                const unsigned distance = std::max(batch, measured_batch) - std::min(batch, measured_batch);
                if (resume_hints[mode] &&
                    (distance > resume_distances[mode] ||
                     (distance == resume_distances[mode] && sample->rate <= resume_hints[mode]->rate)))
                    continue;
                if (!production_quality(row, device, p, batch, sample->options, window, TuneMatch::LayoutHint))
                    continue;
                resume_hints[mode] = std::move(sample);
                resume_distances[mode] = distance;
                continue;
            }
            const bool same_resume_exponent = resume_probe && pt::optional_uint(row, "reference_bits") == p;
            const unsigned preference = unsigned(shrinking || same_resume_exponent);
            const unsigned possible_quality = current ? 3 + preference : 0;
            if (choices[mode] && (quality[mode] > possible_quality ||
                                  (quality[mode] == possible_quality && choices[mode]->rate >= sample->rate)))
                continue;
            unsigned q =
                current ? production_quality(row, device, p, batch, sample->options, window, TuneMatch::LayoutHint)
                        : 0;
            if (current && !q)
                continue;
            q += preference;
            if (!choices[mode] || q > quality[mode] ||
                (q == quality[mode] && sample->rate > choices[mode]->rate)) {
                choices[mode] = std::move(sample);
                quality[mode] = q;
            }
        }
    }
    const char* source = "tune";
    if (!options.automatic() && !type) {
        for (unsigned mode = 0; mode < CandidateCount; ++mode) {
            if (!candidates[mode])
                continue;
            memory = capacities[mode];
            return choices[mode] ? choices[mode]->options : options;
        }
    }
    bool compare_resume = false;
    for (unsigned mode = 0; mode < CandidateCount; ++mode)
        compare_resume |= resume_hints[mode] && !choices[mode];

    ecm_stage1::NttTuneGrid grid;
    if (compare_resume)
        grid.group_ms = 100;
    TuneNafSamples naf_samples{uint64_t(request.b1),
                               (compare_resume || compare_crt || type) ? resume_naf : nullptr,
                               request.options.persistence.exponent_cache_dir, compare_resume};
    TuneMatrix matrix(device, request, p, window, db, naf_samples, grid, 0, compare_crt);
    const bool covered = std::any_of(quality.begin(), quality.end(), [](unsigned q) { return q != 0; });
    if (compare_resume) {
        ecm_log_accent(EcmLogAccent::Subtitle, "stage1_ntt_resume_probe: p=%u naf=%u batch=%u target_ms=%u\n", p,
                       window, batch, grid.group_ms);
        std::array<std::optional<CachedPlan>, CandidateCount> measured;
        for (unsigned mode = 0; mode < CandidateCount; ++mode) {
            if (capacities[mode].max_curves < batch)
                continue;
            const auto& candidate = choices[mode] ? choices[mode] : resume_hints[mode];
            if (!candidate)
                continue;
            const auto score = matrix.sample(candidate->options, batch, SamplePhase::Coarse, nullptr, 0, true);
            if (score.rate)
                measured[mode] = CachedPlan{fixed_plan(candidate->options, score.plan), score.rate};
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
        if (choice)
            reference_rate = std::max(reference_rate, choice->rate);
    for (unsigned mode = 0; mode < CandidateCount; ++mode) {
        if (measured_resume || !options.runtime_enabled || !candidates[mode])
            continue;
        if (covered && choices[mode])
            continue;
        if (covered && (mode >= Adjacent || (!compare_crt && mode != Cubic))) {
            // A frontier length can occupy an existing binary or radix-5 slot.
            if (!candidates[mode]->tier_candidate || resume_naf ||
                !amortizes_probe(request.b1, batch, reference_rate))
                continue;
        }
        const auto plan = choices[mode] ? choices[mode]->options : candidates[mode]->options;
        choices[mode].reset();
        auto row = matrix.sample(plan, batch, SamplePhase::Coarse);
        if (!row.rate)
            continue;
        choices[mode] = CachedPlan{fixed_plan(plan, row.plan), row.rate};
        quality[mode] = 3;
        source = "short_tune";
    }
    BatchMemory crt_memory{};
    bool crt_measured = false;
    const auto crt = type || compare_crt ? best_crt_plan(request, device, db, matrix, p, batch, window, options,
                                                         crt_memory, crt_measured)
                                         : std::nullopt;
    try {
        matrix.flush();
    } catch (const std::exception& e) {
        ecm_ts_fprintf(stderr, "Stage1 NTT tune write: %s\n", e.what());
    }
    unsigned winner_mode = CandidateCount;
    for (unsigned mode = 0; mode < CandidateCount; ++mode)
        if (choices[mode] &&
            (winner_mode == CandidateCount || quality[mode] > quality[winner_mode] ||
             (quality[mode] == quality[winner_mode] && choices[mode]->rate > choices[winner_mode]->rate)))
            winner_mode = mode;
    if (crt && (winner_mode == CandidateCount || crt->rate > choices[winner_mode]->rate)) {
        memory = crt_memory;
        ecm_ts_fprintf(stdout, "stage1_ntt_selection: source=%s p=%u batch=%u type=%u length=%u fusion=%u\n",
                       crt_measured ? "short_tune" : "tune", p, batch, crt->options.edwards_crt_type(),
                       crt->options.length,
                       unsigned(crt->options.crt_fusion == Stage1NttOptions::CrtFusion::FourWay));
        return crt->options;
    }
    if (type) {
        memory = edwards_crt_capacity(device.index, p, window, request.options.execution.naf_memory_mb, options);
        if (memory.max_curves < batch)
            throw BudgetError("Edwards CRT NTT exceeds its batch memory budget");
        return options;
    }
    if (winner_mode == CandidateCount && !options.runtime_enabled) {
        constexpr unsigned fallback[] = {Mixed, Weighted, Linear, Cubic};
        for (unsigned i = 0; i < CandidateCount; ++i) {
            const auto mode = i < Adjacent ? fallback[i] : i;
            if (!candidates[mode])
                continue;
            memory = capacities[mode];
            return candidates[mode]->options;
        }
    }
    if (winner_mode == CandidateCount)
        throw BudgetError("no safe Stage1 NTT auto plan under the current VRAM budget");
    if (!resume_naf)
        winner_mode =
            paired_selection(request, device, db, matrix, p, batch, window, choices, quality, winner_mode, source);
    const auto& winner = *choices[winner_mode];
    memory = capacities[winner_mode];
    const unsigned reference_batch = quality[winner_mode] > 3 && preferred_batch > batch ? preferred_batch : batch;
    ecm_ts_fprintf(stdout,
                   "stage1_ntt_selection: source=%s p=%u batch=%u convolution=%s length=%u reference_batch=%u\n",
                   source, p, batch, modes[winner.options.weighted()], winner.options.length, reference_batch);
    return winner.options;
}

bool reuse_tuned_plan(const ecm_stage1::Stage1Request& request, unsigned p, unsigned batch, unsigned window,
                      const Stage1NttOptions& options, BatchMemory& memory) {
    if (options.edwards_crt_type()) {
        memory = edwards_crt_capacity(request.options.execution.device_index, p, window,
                                      request.options.execution.naf_memory_mb, options);
        return memory.max_curves >= batch;
    }
    const auto device = device_info(request.options.execution.device_index, options.memory_mib);
    // The fixed packing was already checked at this exponent. Only recheck
    // the live budgets of its one transform before entering the allocator.
    Candidates shapes;
    shapes[0] = Candidate{options, Packing{options.length}};
    memory = production_capacity(request, device, p, window, shapes)[0];
    return memory.max_curves >= batch;
}

unsigned production_window(const ecm_stage1::Stage1Request& request, unsigned p, bool fixed_batch) {
    using namespace ecm_stage1;
    using ecm_stage2::tune::uint;
    const auto& exec = request.options.execution;
    const unsigned configured = naf_window(request);
    const bool edwards = exec.selection.curve == CurveModel::Edwards;
    const bool crt = exec.ntt.edwards_crt_type() || (edwards && allows_auto_crt(p, exec.ntt));
    if (crt && configured)
        return configured;
    if (exec.ntt.edwards_prpll_type()) {
        if (configured)
            return configured;
        if (!exec.ntt.tune_file.empty()) {
            const auto profile = load_edwards_prpll_runtime(exec.ntt.tune_file);
            const auto device = device_info(exec.device_index, exec.ntt.memory_mib);
            const size_t budget = size_t(exec.naf_memory_mb) * ecm_edwards_memory::mb;
            const auto rows = edwards_prpll_rows(profile, device, p, 0, exec.ntt, budget);
            const unsigned limit = std::min(request.curves, exec.ntt.max_batch);
            const unsigned batch = fixed_batch ? limit : edwards_prpll_batch(rows, limit, exec.ntt).batch;
            if (const auto row = rows.find(batch); row != rows.end())
                return unsigned(uint(*row->second, "naf_window"));
        }
        return 6;
    }
    if (exec.ntt.tune_file.empty())
        return crt ? 6 : configured;
    const auto device = device_info(exec.device_index, exec.ntt.memory_mib);
    const unsigned limit = std::min(request.curves, exec.ntt.max_batch);
    auto best_window = [&](const pt::Profile& db) -> std::optional<unsigned> {
        std::optional<unsigned> best;
        std::tuple<bool, unsigned, double> fastest{};
        NttBatchRates rates;
        std::map<unsigned, unsigned> windows;
        const auto consider = [&](unsigned batch, unsigned w, double rate) {
            if (fixed_batch || exec.ntt.batch_policy.legacy() || batch > limit)
                return;
            if (!rates.rows.count(batch) || rate > rates.rows.at(batch)) {
                rates.add(batch, rate);
                windows[batch] = w;
            }
        };
        std::map<unsigned, std::array<BatchMemory, CandidateCount>> capacities;
        std::map<unsigned, Candidates> shapes;
        for (const auto& row : db.stage1_ntt) {
            if (pt::stage1_paired(row))
                continue;
            const auto crt_row = pt::edwards_crt_type(row);
            if (!crt_row && !fits_recorded_memory(row, device, request))
                continue;
            const bool runtime = pt::is_runtime_stage1_ntt(row);
            if (!runtime && !row.count("sample_target_ms") && !row.count("quality"))
                continue;
            const auto w = unsigned(uint(row, "naf_window")), batch = unsigned(uint(row, "batch"));
            if ((configured && w != configured) || (!edwards && w) || (edwards && !w && !configured) ||
                (fixed_batch && batch != limit))
                continue;
            if (p > pt::optional_uint(row, "max_exp") || pt::text(row, "curve") != curve_name(request))
                continue;
            const auto& condition = db.conditions.at(uint(row, "condition"));
            if (!pt::device_matches(condition, device.uuid))
                continue;
            if (crt_row) {
                // The queue can run a measured sub-batch at this window.
                if (!crt || batch > limit)
                    continue;
                const auto plan = decode_crt(row, exec.ntt, p, batch, w, !fixed_batch);
                if (!plan)
                    continue;
                const auto score = std::make_tuple(true, 3u, plan->rate);
                if ((score > fastest || !exec.ntt.batch_policy.legacy()) &&
                    reusable_crt_memory(row, device, p, batch, w, exec.naf_memory_mb, plan->options)) {
                    consider(batch, w, plan->rate);
                    if (score <= fastest)
                        continue;
                    fastest = score;
                    best = w;
                }
                continue;
            }
            if (exec.ntt.edwards_crt_type())
                continue;

            if (!shapes.count(w)) {
                shapes[w] = production_shapes(p, exec.ntt, w != 0);
                capacities[w] = production_capacity(request, device, p, w, shapes.at(w));
            }
            for (unsigned mode = 0; mode < CandidateCount; ++mode) {
                const auto& candidate = shapes.at(w)[mode];
                if (!candidate || batch > capacities.at(w)[mode].max_curves ||
                    candidate->options.weighted() != (pt::text(row, "ntt_type") == pt::weighted_ntt_type))
                    continue;
                auto decoded = decode_plan(row, candidate->shape, p, batch, candidate->options);
                if (!decoded)
                    continue;
                const unsigned quality =
                    production_quality(row, device, p, batch, decoded->options, w, TuneMatch::LayoutHint);
                // Larger batches can supply a window when there is no
                // usable sample at or below the request.
                const auto score =
                    std::make_tuple(batch <= limit, quality, ecm_stage2::tune::real(row, "iter_per_s"));
                if (quality)
                    consider(batch, w, decoded->rate);
                if (!quality || score <= fastest)
                    continue;
                fastest = score;
                best = w;
            }
        }
        if (!rates.rows.empty()) {
            const auto choice = choose_ntt_batch(rates, exec.ntt, limit);
            if (choice.rate)
                return windows.at(choice.batch);
        }
        return best;
    };
    pt::Profile db;
    try {
        db = load_profile(exec.ntt.tune_file);
    } catch (const std::exception& e) {
        ecm_ts_fprintf(stderr, "Stage1 NTT tune read: %s\n", e.what());
        return configured;
    }
    auto best = best_window(db);
    if (!best && exec.ntt.runtime_enabled && !crt && request.b1 >= 2) {
        TuneNafSamples naf_samples{uint64_t(request.b1)};
        NttTuneGrid grid;
        grid.batch = {fixed_batch ? limit : 1u, limit};
        grid.batch_explicit = fixed_batch;
        std::vector<unsigned> windows{configured};
        if (edwards && !configured)
            windows = {6, 8, 10, 12};
        ecm_ts_fprintf(stdout, "stage1_ntt_runtime_tune: p=%u batch=%u-%u\n", p, grid.batch.first, limit);
        try {
            for (const auto& shape : tune_shapes(p, exec.ntt, edwards)) {
                if (!shape)
                    continue;
                Candidates one{};
                const unsigned mode = candidate_mode(shape->options.weighted(), shape->shape.length);
                one[mode] = shape;
                tune_windows(device, request, p, one, grid, naf_samples, windows, windows.size() > 1, false, 0);
            }
        } catch (const Cancelled&) {
            return configured;
        }
        best = best_window(load_profile(exec.ntt.tune_file));
    }
    const unsigned selected = best.value_or(crt ? 6 : configured);
    if (edwards && !configured)
        ecm_ts_fprintf(stdout, "stage1_ntt_naf_selection: p=%u naf=%u source=%s\n", p, selected,
                       best ? "tune" : "default");
    return selected;
}

Stage1NttOptions select_edwards_prpll_plan(int index, unsigned p, unsigned window, unsigned batch,
                                           const Stage1NttOptions& base, size_t naf_budget) {
    if (base.tune_file.empty())
        return base;
    const auto device = device_info(index, base.memory_mib);
    const auto profile = load_edwards_prpll_runtime(base.tune_file);
    const auto find = [&](unsigned wanted_window) -> const Fields* {
        const auto rows = edwards_prpll_rows(profile, device, p, wanted_window, base, naf_budget);
        if (rows.count(batch))
            return rows.at(batch);
        return rows.empty() ? nullptr : rows.begin()->second;
    };
    const auto* row = find(window);
    if (!row && window)
        row = find(0);
    if (!row)
        return base;
    using ecm_stage2::tune::uint;
    auto options = base;
    options.prpll_fft = pt::text(*row, "fft");
    options.prpll_uses = row->count("prpll_uses") ? pt::text(*row, "prpll_uses") : "";
    if (base.window < 0)
        options.window = int(uint(*row, "graph_bits"));
    options.prpll_l2 = uint(*row, "l2_persist") != 0;
    return options;
}

bool production_batch_fits(const ecm_stage1::Stage1Request& request, unsigned p, unsigned window) {
    const auto& exec = request.options.execution;
    if (exec.ntt.edwards_prpll_type()) {
        const auto device = device_info(exec.device_index, exec.ntt.memory_mib);
        const size_t budget = size_t(exec.naf_memory_mb) * ecm_edwards_memory::mb;
        const auto options =
            select_edwards_prpll_plan(exec.device_index, p, window, request.curves, exec.ntt, budget);
        const auto cap = edwards_prpll_capacity(exec.device_index, p, window, 2 * uint64_t(request.b1) + 32,
                                                budget, device.budget, options);
        return request.curves <= cap;
    }
    const auto crt_capacity = crt_batch_capacity(request, p, window);
    if (crt_capacity >= request.curves)
        return true;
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
    if (!remaining)
        return 0;
    const auto& exec = request.options.execution;
    const auto p = ecm_stage1::ntt_arithmetic_bits(request.modulus, request.options);
    const auto window = naf_window(request);
    const auto device = device_info(exec.device_index, exec.ntt.memory_mib);
    if (exec.ntt.edwards_prpll_type()) {
        const unsigned w = production_window(request, p, false);
        const size_t budget = size_t(exec.naf_memory_mb) * ecm_edwards_memory::mb;
        const auto options = select_edwards_prpll_plan(device.index, p, w, remaining, exec.ntt, budget);
        const auto cap =
            std::min(remaining, edwards_prpll_capacity(device.index, p, w, 2 * uint64_t(request.b1) + 32, budget,
                                                       device.budget, options));
        if (!cap)
            throw BudgetError("no Edwards PRPLL curve fits the NTT or NAF device memory budget");
        auto profile = load_edwards_prpll_runtime(exec.ntt.tune_file);
        auto rows = edwards_prpll_rows(profile, device, p, w, exec.ntt, budget);
        bool measured = false;
        if (cap > 1 && exec.ntt.runtime_enabled && !exec.ntt.tune_file.empty() &&
            (rows.empty() || (remaining == cap && !rows.count(cap)))) {
            auto task = request.options;
            task.execution.naf_w = int(w);
            ecm_stage1::NttTuneGrid grid;
            grid.exp = {p, p};
            grid.naf = {w, w};
            grid.batch = rows.empty() ? ecm_stage1::TuneRange{1, cap} : ecm_stage1::TuneRange{cap, cap};
            grid.batch_explicit = !rows.empty();
            grid.coarse_repeats = grid.fine_repeats = 1;
            ecm_ts_fprintf(stdout, "stage1_ntt_runtime_tune: p=%u naf=%u type=%u batch=%u-%u\n", p, w,
                           exec.ntt.edwards_prpll_type(), grid.batch.first, cap);
            try {
                measured = tune_edwards_prpll(task, uint64_t(request.b1), grid, 0, true);
                if (measured) {
                    profile = load_edwards_prpll_runtime(exec.ntt.tune_file);
                    rows = edwards_prpll_rows(profile, device, p, w, exec.ntt, budget);
                }
            } catch (const Cancelled&) {
                return cap;
            } catch (const std::exception& error) {
                ecm_ts_fprintf(stderr, "Stage1 PRPLL runtime tune: %s\n", error.what());
            }
        }
        const auto choice = edwards_prpll_batch(rows, cap, exec.ntt);
        const auto selected = choice.batch ? choice.batch : cap;
        ecm_ts_fprintf(
            stdout,
            "stage1_ntt_batch_selection: source=%s p=%u remaining=%u batch=%u capacity=%u type=%u ms=%.3f%s\n",
            choice.rate ? (measured ? "request_probe" : "tune") : "default", p, remaining, selected, cap,
            exec.ntt.edwards_prpll_type(), 1000 * (now_s() - started), choice.details(exec.ntt).c_str());
        log_batch_span("select_batch", span_started);
        return selected;
    }
    const auto crt_cap = crt_batch_capacity(request, p, window);
    const auto shapes = exec.ntt.edwards_crt_type() ? Candidates{} : tune_shapes(p, exec.ntt, window != 0);
    if (!crt_cap && std::none_of(shapes.begin(), shapes.end(), [](const auto& plan) { return plan.has_value(); }))
        throw std::invalid_argument("no legal Stage1 NTT packing for the requested parameters");
    const auto capacities = production_capacity(request, device, p, window, shapes);
    const auto linear_cap = capacities[Linear].max_curves;
    unsigned weighted_cap = 0;
    for (unsigned mode = Weighted; mode < CandidateCount; ++mode)
        weighted_cap = std::max(weighted_cap, capacities[mode].max_curves);
    const auto cap = std::min(remaining, std::max({1u, linear_cap, weighted_cap, crt_cap}));
    std::map<unsigned, BatchRate> eligible;
    std::map<unsigned, bool> runtime_winner;
    std::array<std::optional<CachedPlan>, CandidateCount> probe_hints;
    unsigned best_batch = 0;
    double best_rate = 0;
    pt::Profile db;
    using ecm_stage2::tune::uint;
    using ecm_stage2::tune::real;
    try {
        db = load_profile(exec.ntt.tune_file);
        for (const auto& row : db.stage1_ntt) {
            if (pt::stage1_paired(row))
                continue;
            const auto crt = pt::edwards_crt_type(row);
            if (!crt && !fits_recorded_memory(row, device, request))
                continue;
            const auto& condition = db.conditions.at(uint(row, "condition"));
            const auto batch = unsigned(uint(row, "batch"));
            if (!pt::device_matches(condition, device.uuid))
                continue;
            if (crt && !crt_cap)
                continue;
            const bool weighted = pt::text(row, "ntt_type") == pt::weighted_ntt_type;
            if (p > pt::optional_uint(row, "max_exp"))
                continue;
            const bool modern = row.count("sample_target_ms") || row.count("quality");
            if (modern && !compatible_workload(row, request, window))
                continue;
            if (!modern && window && !pt::is_runtime_stage1_ntt(row))
                continue;
            const bool runtime = pt::is_runtime_stage1_ntt(row);
            if (runtime && (uint(row, "naf_window") != window || pt::text(row, "curve") != curve_name(request)))
                continue;
            const auto rate = real(row, "iter_per_s");
            const auto incumbent = eligible.find(batch);
            bool usable = false;
            if (crt) {
                const auto plan = decode_crt(row, exec.ntt, p, batch, window, true);
                usable =
                    plan && reusable_crt_memory(row, device, p, batch, window, exec.naf_memory_mb, plan->options);
            }
            for (unsigned mode = 0; !crt && mode < CandidateCount; ++mode) {
                const auto& shape = shapes[mode];
                if (!shape || batch > capacities[mode].max_curves || shape->options.weighted() != weighted)
                    continue;
                auto& hint_options = probe_hints[mode];
                const bool better_hint = remaining > 1 && remaining <= capacities[mode].max_curves &&
                                         (!hint_options || rate > hint_options->rate);
                if (!better_hint && rate <= best_rate &&
                    (batch > cap || (incumbent != eligible.end() && rate <= incumbent->second.rate)))
                    continue;
                const auto match = modern || runtime ? TuneMatch::LayoutHint : TuneMatch::Exact;
                auto decoded = decode_plan(row, shape->shape, p, batch, shape->options);
                if (!decoded ||
                    (modern && !production_quality(row, device, p, batch, decoded->options, window, match)))
                    continue;
                usable = true;
                if (better_hint) {
                    if (batch != remaining)
                        decoded->options.uses = {};
                    hint_options = std::move(decoded);
                }
            }
            if (!usable)
                continue;
            if (rate > best_rate) {
                best_batch = batch;
                best_rate = rate;
            }
            if (batch > cap)
                continue;
            auto& value = eligible[batch];
            if (rate > value.rate) {
                value = {rate, 1};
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
        const bool probe =
            exact == eligible.end() && exec.ntt.runtime_enabled && !exec.ntt.tune_file.empty() &&
            std::any_of(probe_hints.begin(), probe_hints.end(), [](const auto& hint) { return hint.has_value(); });
        if (probe) {
            const ecm_stage1::NttTuneGrid grid;
            ecm_log_accent(EcmLogAccent::Subtitle,
                           "stage1_ntt_batch_probe: p=%u naf=%u batch=%u best_batch=%u target_ms=%u\n", p, window,
                           remaining, best_batch, grid.group_ms);
            TuneNafSamples naf_samples{uint64_t(request.b1), nullptr,
                                       request.options.persistence.exponent_cache_dir};
            TuneMatrix matrix(device, request, p, window, db, naf_samples, grid);
            try {
                for (const auto& hint : probe_hints) {
                    if (!hint)
                        continue;
                    rate = std::max(
                        rate, matrix.sample(hint->options, remaining, SamplePhase::Coarse, nullptr, 0, true).rate);
                }
            } catch (const Cancelled&) {
                return std::min(cap, 64u);
            }
            try {
                matrix.flush();
            } catch (const std::exception& e) {
                ecm_ts_fprintf(stderr, "Stage1 NTT tune write: %s\n", e.what());
            }
            if (rate > 0) {
                eligible[remaining] = {rate, 1};
                runtime_winner[remaining] = false;
                probed = remaining;
            }
            if (legacy)
                ecm_ts_fprintf(stdout,
                               "stage1_ntt_batch_probe_done: batch=%u iter_per_s=%.3f best_iter_per_s=%.3f "
                               "target_iter_per_s=%.3f status=%s\n",
                               remaining, rate, best_rate, target,
                               rate >= target ? "accepted"
                               : rate > 0     ? "below_target"
                                              : "unavailable");
            else
                ecm_ts_fprintf(stdout, "stage1_ntt_batch_probe_done: batch=%u iter_per_s=%.3f status=%s\n",
                               remaining, rate, rate > 0 ? "measured" : "unavailable");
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
    const auto choice = choose_ntt_batch(batch_rates(eligible), exec.ntt, full);
    if (!selected) {
        const unsigned tuned = choice.batch;
        const unsigned wave = ntt_wave_unit(device, exec.ntt, exec.ntt.length, false);
        const unsigned fallback_snapped = exec.ntt.edwards_crt_type()
                                              ? ecm_stage1::snap_batch_to_wave(fallback_cap, wave)
                                              : std::min(fallback_cap, 64u);
        selected = tuned ? tuned : fallback_snapped;
        if (choice.rate)
            source = tuned == probed ? "request_probe" : runtime_winner.at(tuned) ? "production" : "tune";
        if (!tuned && exec.ntt.runtime_enabled && !exec.ntt.tune_file.empty() && remaining > cap) {
            selected = exec.ntt.edwards_crt_type() ? ecm_stage1::snap_batch_to_wave(cap, wave) : cap;
            source = "production_trial";
        }
    }
    ecm_ts_fprintf(stdout,
                   "stage1_ntt_batch_selection: source=%s p=%u remaining=%u batch=%u capacity=%u "
                   "linear_capacity=%u weighted_capacity=%u ms=%.3f%s\n",
                   source, p, remaining, selected, cap, linear_cap, weighted_cap, 1000 * (now_s() - started),
                   choice.details(exec.ntt).c_str());
    log_batch_span("select_batch", span_started);
    return selected;
}

void record_production_sample(const ecm_stage1::Stage1Request& request, const Plan& plan, const Run& run,
                              unsigned valid, unsigned batch, double compute_seconds) {
    const auto& exec = request.options.execution;
    if (!exec.ntt.runtime_enabled || !exec.ntt.observe_batch || exec.ntt.tune_file.empty() || !valid ||
        !run.completed_bits || run.device_ms.empty() || !(run.device_ms.front() > 0) || !(compute_seconds > 0) ||
        request.b1 < 2)
        return;
    const auto p = ecm_stage1::ntt_arithmetic_bits(request.modulus, request.options);
    if (plan.edwards_crt_type == 21 &&
        (!(plan.dataflow & Edwards2XYFrequency) ||
         !ecm_stage1::edwards_crt21_tune_eligible(unsigned(p), plan.length, exec.ntt.bpw)))
        return;
    try {
        // Device identity is queried by the normal selector as well. Read the
        // recorded budget from the observed run rather than its teardown state.
        const auto device = device_info(exec.device_index, exec.ntt.memory_mib);
        const double rate = double(valid) * run.completed_bits * 1000 / run.device_ms.front();
        const double compute_rate = valid / compute_seconds;
        auto row = encode_measurement(Measurement{batch, plan, run.device_ms, run.owned_bytes, run.observed_bytes,
                                                  run.budget_bytes,
                                                  run.dictionary_spectra_bytes + run.dictionary_workspace_bytes},
                                      run.completed_bits);
        row["benchmark_kind"] = pt::quoted(pt::stage1_runtime_ntt_kind);
        row["curve"] = pt::quoted(curve_name(request));
        row["reference_bits"] = std::to_string(p);
        row["b1"] = std::to_string(uint64_t(std::floor(request.b1 + 0.0001)));
        row["naf_window"] = std::to_string(naf_window(request));
        row["iter_per_s"] = pt::numeric(rate);
        row["curves_per_s"] = pt::numeric(compute_rate);
        const auto store_span = std::chrono::steady_clock::now();
        const double store_started = now_s();
        save_measurements(exec.ntt.tune_file, device, {std::move(row)}, {}, false, true);
        log_batch_span("tune_write", store_span);
        ecm_ts_fprintf(stdout,
                       "stage1_ntt_production_sample: batch=%u valid_curves=%u iter_per_s=%.3f "
                       "curves_per_s=%.6f compute_seconds=%.6f persist_ms=%.3f\n",
                       batch, valid, rate, compute_rate, compute_seconds, 1000 * (now_s() - store_started));
    } catch (const std::exception& e) {
        ecm_ts_fprintf(stderr, "Stage1 NTT production tune write: %s\n", e.what());
    }
}

} // namespace ecm_mersenne_ntt
