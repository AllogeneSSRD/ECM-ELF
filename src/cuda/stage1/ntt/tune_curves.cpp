// Window and batch searches for curve workloads, including Edwards CRT and PRPLL.
#include "tune_internal.h"
#include "tune_prpll.h"
#include "common/stage1/execution.h"
#include "common/stage1/ntt/adaptive_tune.h"
#include "common/stage1/ntt/batch_timing.h"
#include "common/stage1/ntt/naf_tune.h"
#include "common/stage1/ntt/dictionary.h"
#include "common/stage1/edwards/memory.h"
#include "crt_edwards.h"
#include "dictionary_layout.h"
#include "edwards_tune_store.h"
#include "pm1_prpll.h"
#include "profiles.h"
#include "prpll_cache.h"
#include "ecm/stage1/ntt_target.h"
#include "ecm/stage1/scalar.h"
#include "ecm/stage1/prpll_uses.h"
#include "io/tune_file.h"
#include "common/stage2/planning/tune_portable.h"
#include "cuda/ntt/runtime.h"
#include "ecm/stage1/ntt_sizes.h"
#include "ecm/platform/logging.h"
#include "ecm/platform/stop.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace ecm_mersenne_ntt::tuning {

// Graph and batch searches
static void scan_ntt_graph(TuneMatrix& matrix, const Stage1NttOptions& base, unsigned p, unsigned window,
                           Score& winner) {
    auto options = fixed_plan(base, winner.plan);
    ecm_log_accent(EcmLogAccent::Subtitle, "stage1_ntt_graph_scan: p=%u naf=%u batch=%u length=%u\n", p, window,
                   winner.batch, winner.plan.length);
    matrix.header_pending = true;
    const int measured_window = int(winner.plan.window);
    const auto compare_graph = [&](int steps) {
        if (steps == measured_window)
            return;
        options.window = steps;
        const auto score = matrix.sample(options, winner.batch, SamplePhase::Fine);
        if (score.rate > winner.rate)
            winner = score;
    };
    for (const int steps : {0, 8, 32})
        compare_graph(steps);
    if (winner.plan.window == 8)
        compare_graph(4);
    if (winner.plan.window == 32)
        compare_graph(64);
}

template <class Measure>
Score search_ntt_batch(TuneMatrix& matrix, unsigned p, unsigned window, unsigned percent, unsigned first,
                       Score& best, Score selected, const Measure& measure) {
    ecm_log_accent(EcmLogAccent::Subtitle, "stage1_ntt_find: p=%u naf=%u target=%u best_batch=%u graph=%u\n", p,
                   window, percent, best.batch, best.plan.window);
    matrix.header_pending = true;
    const double fraction = percent / 100.0;
    // A qualifying endpoint bounds the search. If a midpoint raises the peak,
    // it also qualifies, and earlier failures still miss the higher target.
    while (first < selected.batch) {
        const auto batch = first + (selected.batch - first) / 2;
        const auto score = measure(batch);
        if (score.rate > best.rate)
            best = score;
        if (score.rate > fraction * best.rate)
            selected = score;
        else
            first = batch + 1;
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
        if (!score.rate)
            return;
        if (score.batch == 1 && score.rate > single.rate)
            single = score;
        if (score.rate > peak.rate)
            peak = score;
        if (score.rate > best[score.batch].rate)
            best[score.batch] = score;
    }

    bool coarse(TuneMatrix& matrix, unsigned first) {
        // Bisect from the last measured batch if actual admission falls short.
        for (auto batch : std::set<unsigned>{first, std::max(first, matrix.interior(options, cap)), cap}) {
            const auto score = matrix.sample(options, batch, SamplePhase::Coarse);
            keep(score);
            if (score.rate)
                continue;
            unsigned lo = best.empty() ? first - 1 : best.rbegin()->first, hi = batch;
            while (hi > lo + 1) {
                const unsigned mid = lo + (hi - lo) / 2;
                const auto test = matrix.sample(options, mid, SamplePhase::Coarse);
                keep(test);
                if (test.rate)
                    lo = mid;
                else
                    hi = mid;
            }
            cap = lo;
            return false;
        }
        return true;
    }
};

static void refine_batch(TuneMatrix& matrix, Family& f, unsigned batch, std::map<unsigned, Score>& finals,
                         bool explore) {
    if (f.best.count(batch))
        return;
    auto best = matrix.sample(f.options, batch, SamplePhase::Fine);
    if (!best.rate)
        return;
    const auto base = best.plan;
    std::vector<Stage1NttOptions> trials;
    const auto& o = f.options;
    if (explore) {
        if (auto previous = matrix.previous_plan(o, batch, base)) {
            previous->mixed_layout = o.mixed_layout;
            previous->window = o.window;
            trials.push_back(*previous);
        }
    }
    if (explore && !o.profile && !o.tile && base.tile >= 5) {
        auto alt = o;
        alt.tile = base.tile - 2;
        trials.push_back(alt);
        if (batch == 1 && base.weighted && base.length == 16384 && base.tile == 12 && !o.outer_max) {
            alt.outer_max = 2;
            trials.push_back(alt);
        }
    }
    if (explore && !o.profile && !o.outer_max && tile_log(base.length) > base.tile) {
        auto alt = o;
        alt.outer_max = base.outer_max == 2 ? 4 : 2;
        trials.push_back(alt);
    }
    for (const auto& alt : trials) {
        const auto pilot = matrix.sample(alt, batch, SamplePhase::Coarse);
        if (pilot.rate < 0.90 * best.rate)
            continue;
        auto score = matrix.sample(alt, batch, SamplePhase::Fine);
        if (score.rate > best.rate)
            best = score;
    }
    f.keep(best);
    if (best.rate > finals[batch].rate)
        finals[batch] = best;
}

static void scan_ntt_uses(TuneMatrix& matrix, const Stage1NttOptions& layout, Score& winner, unsigned p,
                          unsigned w) {
    using ecm_stage1::NttUse;
    using ecm_stage1::NttUses;
    const bool crt_shared = winner.plan.edwards_crt_type == 20 &&
                            ecm_stage1::edwards_crt_double_shared_eligible(p, winner.plan.length, layout.bpw);
    const bool crt_dual_stream = winner.plan.edwards_crt_type == 20 && winner.batch > 1;
    const int graph_mode = w <= ecm_stage1::crt_signed_graph_max_window ? 1 : 2;
    const bool signed_graph = winner.plan.edwards_crt_type == 20 &&
                              ecm_stage1::crt_signed_graph_available(w, winner.plan.window, graph_mode);
    if (winner.plan.uses.empty() && !crt_shared && !crt_dual_stream && !signed_graph)
        return;
    ecm_log_accent(
        EcmLogAccent::Subtitle,
        "stage1_ntt_use_scan: p=%u naf=%u batch=%u length=%u graph=%u baseline_iter_per_s=%.3f uses=\"%s\"\n", p,
        w, winner.batch, winner.plan.length, winner.plan.window, winner.rate, winner.plan.uses.text().c_str());
    constexpr int option_width = 29;
    if (winner.plan.edwards_crt_type == 20) {
        // Host submission and GPU overlap change with the number of kernels per
        // signed column. Compare all stream modes, even if synchronous dual lost.
        const auto baseline = winner;
        const bool mixed = baseline.plan.uses[NttUse::MixedThree] != NttUses::automatic;
        const auto modes = crt_dual_stream ? 3 : 1;
        std::array<Score, 3> stream_best{};
        const auto option_name = [](const NttUses& uses) {
            std::string name = uses[NttUse::MixedThree] == 1 ? "3spec" : "4spec";
            if (uses[NttUse::CrtDoubleShared] == 1)
                name += "+shared";
            if (uses[NttUse::CrtSignedGraph] == 1)
                name += "+signed";
            if (uses[NttUse::CrtSignedGraph] == 2)
                name += "+parts";
            name += uses[NttUse::CrtDualStream] != 1        ? "+single"
                    : uses[NttUse::CrtDualStreamAsync] == 1 ? "+async"
                                                            : "+dual";
            return name;
        };
        ecm_log_accent(EcmLogAccent::Subtitle,
                       "stage1_ntt_crt_joint: mixed_choices=%d double_choices=%d stream_choices=%d\n",
                       mixed ? 2 : 1, crt_shared ? 2 : 1, modes);
        use_table_header("Uses", option_width, true);
        for (int three = mixed ? 1 : 0; three >= 0; --three)
            for (int shared = 0; shared <= int(crt_shared); ++shared)
                for (int mode = 0; mode < modes; ++mode) {
                    auto options = fixed_plan(layout, baseline.plan);
                    auto& uses = options.uses;
                    if (mixed)
                        uses[NttUse::MixedThree] = three;
                    if (shared)
                        uses[NttUse::CrtDoubleShared] = 1;
                    if (mode) {
                        uses[NttUse::CrtDualStream] = 1;
                        uses[NttUse::CrtDualStreamAsync] = mode - 1;
                    }
                    const auto name = option_name(uses);
                    SampleReport report;
                    const bool original = uses.values == baseline.plan.uses.values;
                    const auto score = original ? baseline
                                                : matrix.sample(options, baseline.batch, SamplePhase::Fine,
                                                                nullptr, 0, false, &report);
                    auto details = uses.text();
                    if (!report.skip_reason.empty())
                        details += " (" + report.skip_reason + ')';
                    use_table_row(name.c_str(), score.rate, score.group_ms,
                                  !score.rate                 ? "skipped"
                                  : original || report.reused ? "reused"
                                                              : "measured",
                                  details, option_width, baseline.rate);
                    if (score.rate > stream_best[mode].rate)
                        stream_best[mode] = score;
                    if (score.rate > winner.rate)
                        winner = score;
                }
        // Replaying signed columns changes the host work per stream. Give
        // each stream mode one extra measurement, even if it lost above.
        if (signed_graph) {
            const auto direct = winner.rate;
            ecm_log_accent(EcmLogAccent::Subtitle,
                           "stage1_ntt_crt_graph: mode=%s base=%s baseline_iter_per_s=%.3f\n",
                           graph_mode == 1 ? "signed" : "parts", option_name(winner.plan.uses).c_str(), direct);
            use_table_header("Uses", option_width, true);
            for (int mode = 0; mode < modes; ++mode) {
                const auto& best = stream_best[mode];
                if (!best.rate)
                    continue;
                auto options = fixed_plan(layout, best.plan);
                options.uses[NttUse::CrtSignedGraph] = graph_mode;
                SampleReport report;
                const auto score =
                    matrix.sample(options, best.batch, SamplePhase::Fine, nullptr, 0, false, &report);
                const auto name = option_name(options.uses);
                auto details = options.uses.text();
                if (!report.skip_reason.empty())
                    details += " (" + report.skip_reason + ')';
                use_table_row(name.c_str(), score.rate, score.group_ms,
                              !score.rate     ? "skipped"
                              : report.reused ? "reused"
                                              : "measured",
                              details, option_width, direct);
                if (score.rate > direct * signed_graph_min_gain && score.rate > winner.rate)
                    winner = score;
            }
        }
    } else {
        NttUses locked;
        for (const auto& spec : ecm_stage1::ntt_use_specs) {
            const auto baseline = winner;
            const int fallback = NttUses::automatic;
            const int current = baseline.plan.uses.value_or(spec.use, fallback);
            if (current == NttUses::automatic)
                continue;
            const auto key = std::string(spec.key);
            const auto option_name = [&](int value) { return key + '=' + std::to_string(value); };
            ecm_log_accent(EcmLogAccent::Subtitle,
                           "stage1_ntt_use_axis: key=%s fixed=\"%s\" baseline_iter_per_s=%.3f use=\"%s\"\n",
                           key.c_str(), locked.text().c_str(), baseline.rate, baseline.plan.uses.text().c_str());
            use_table_header("Uses", option_width, true);
            auto options = fixed_plan(layout, baseline.plan);
            for (const int choice : spec.choices) {
                if (!ecm_stage1::ntt_use_value_supported(spec.use, baseline.plan.length, choice))
                    continue;
                const auto option = option_name(choice);
                if (choice == current) {
                    use_table_row(option.c_str(), baseline.rate, baseline.group_ms, "reused",
                                  baseline.plan.uses.text(), option_width, baseline.rate);
                    continue;
                }
                options.uses = baseline.plan.uses;
                options.uses[spec.use] = choice;
                if (spec.use == NttUse::BlockCarry && choice == 2) {
                    // A single CTA owns the inverse tile and its carry scratch.
                    if (baseline.plan.passes != 1 || !(baseline.plan.dataflow & InverseWarpInput))
                        continue;
                    for (auto use : {NttUse::SharedInverse, NttUse::InverseThreads, NttUse::ReuseCarryScratch})
                        options.uses[use] = NttUses::automatic;
                }
                // Scratch belongs to block carry and is only available while it is on.
                if (spec.use == NttUse::BlockCarry && choice == 0)
                    options.uses[NttUse::ReuseCarryScratch] = NttUses::automatic;
                SampleReport report;
                const auto score =
                    matrix.sample(options, baseline.batch, SamplePhase::Fine, nullptr, 0, false, &report);
                auto uses = score.rate > 0 ? score.plan.uses.text() : options.uses.text();
                if (!report.skip_reason.empty())
                    uses += " (" + report.skip_reason + ')';
                use_table_row(option.c_str(), score.rate, score.group_ms,
                              score.rate > 0 ? (report.reused ? "reused" : "measured") : "skipped", uses,
                              option_width, baseline.rate);
                if (score.rate > winner.rate)
                    winner = score;
            }
            locked[spec.use] = winner.plan.uses.value_or(spec.use, fallback);
            ecm_log_accent(EcmLogAccent::Report,
                           "stage1_ntt_use_axis_best: option=%s iter_per_s=%.3f uses=\"%s\"\n",
                           option_name(locked[spec.use]).c_str(), winner.rate, winner.plan.uses.text().c_str());
        }
    }
    ecm_log_accent(EcmLogAccent::Report, "stage1_ntt_use_best: batch=%u length=%u iter_per_s=%.3f uses=\"%s\"\n",
                   winner.batch, winner.plan.length, winner.rate, winner.plan.uses.text().c_str());
}

// Window competition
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
    std::map<BatchRole, Score> cached, found, tuned_batches;
    std::map<unsigned, Score> finals;

    WindowSearch(const Device& device, const ecm_stage1::Stage1Request& request, unsigned p, unsigned w,
                 const Candidates& shapes, const ecm_stage1::NttTuneGrid& grid, TuneNafSamples& naf_samples,
                 const pt::Profile& db, bool exhaustive, double deadline)
        : device(device), w(w), p(p), grid(grid), matrix(device, request, p, w, db, naf_samples, grid, deadline),
          scan_graph(!request.options.execution.ntt.profile && request.options.execution.ntt.window < 0),
          diagnostics(request.options.execution.ntt_diagnostics) {
        using Layout = Stage1NttOptions::MixedLayout;
        const auto& options = request.options.execution.ntt;
        const auto caps = production_capacity(request, device, p, w, shapes);
        for (unsigned mode = 0; mode < CandidateCount; ++mode) {
            if (!shapes[mode])
                continue;
            const auto& shape = *shapes[mode];
            const unsigned cap = std::min(caps[mode].max_curves, grid.batch.last);
            ecm_log_accent(EcmLogAccent::Subtitle, "stage1_ntt_plan: p=%u length=%u bpw=%u naf=%u capacity=%u%s\n",
                           p, shape.shape.length, shape.shape.bpw, w, cap, cap ? "" : " reason=memory_budget");
            if (cap < grid.batch.first)
                continue;
            auto base = shape.options;
            if (ecm_stage1::stage1_ntt_radix5(shape.shape.length))
                base.mixed_layout = Layout::Coalesced;
            families.push_back({base, cap});
        }
        // Hold Graph size constant while comparing windows, layouts and batches.
        if (scan_graph)
            for (auto& family : families)
                family.options.window = 16;
        if (families.empty())
            return;
        if (grid.batch_explicit) {
            std::map<unsigned, Score> historical;
            restore_fine_scores(historical, FineHistory::Snapshot);
            if (!historical.empty()) {
                const auto best =
                    std::max_element(historical.begin(), historical.end(),
                                     [](const auto& a, const auto& b) { return a.second.rate < b.second.rate; });
                old95 = std::find_if(historical.begin(), historical.end(), [&](const auto& item) {
                            return item.second.rate >= near_peak * best->second.rate;
                        })->second;
            }
        }
        scope << curve_name(request) << '/' << w << '/' << options.profile << '/' << options.tile << '/'
              << options.outer_max << '/' << options.window << '/' << options.warp_tail;
        if (!options.batch_policy.legacy())
            search << "frontier/";
        search << exhaustive << '/' << grid.batch.first << "/final-graph/repeat=" << grid.coarse_repeats << ':'
               << grid.fine_repeats;
        for (const auto& shape : shapes) {
            if (!shape)
                continue;
            auto identity = shape->options;
            identity.memory_mib = 0;
            scope << ':' << identity.weighted() << '/' << identity.length << '/' << int(identity.mixed_layout);
            try {
                const auto base = describe_dispatch(device, p, 1, identity, w);
                scope << '/' << base.bpw << '/' << base.dataflow;
                if (w && identity.weighted() && identity.tight_weighted_bound)
                    scope << "/max=" << base.max_exp << "/" << ecm_stage1::edwards_ntt_terms(p, identity.length);
            } catch (const BudgetError&) {
                scope << "/unavailable/" << p;
            }
        }
        for (const auto& f : families) {
            // Completed searches at different admission limits remain usable
            // when a worker returns to an earlier memory budget.
            scope << ":cap=" << f.cap;
            search << ':' << f.options.weighted() << '/' << f.options.length << '/' << int(f.options.mixed_layout)
                   << '/' << f.cap;
        }
        select_uses = w && std::any_of(families.begin(), families.end(),
                                       [](const Family& f) { return f.options.weighted(); });
        if (select_uses) {
            search << "/uses-v7";
            if (grid.find_percent)
                search << "/find=" << grid.find_percent;
        }
        if (grid.batch_explicit)
            scope << ":explicit";
        matrix.open_checkpoint(scope.str(), search.str());
        cached_fine = matrix.restore_batches(scope.str(), search.str(), cached, capacity);
        if (cached_fine)
            old95 = cached.at(Economical);
        else
            matrix.restore_batches(scope.str(), search.str() + "/screen", cached, capacity);
    }

    void coarse() {
        for (auto& f : families) {
            if (!f.coarse(matrix, grid.batch.first))
                reached_caps = false;
            if (f.best.count(grid.batch.first))
                f.single = f.best.at(grid.batch.first);
            if (!f.best.empty()) {
                const auto& endpoint = f.best.rbegin()->second;
                if (endpoint.batch > capacity.batch ||
                    (endpoint.batch == capacity.batch && endpoint.rate > capacity.rate))
                    capacity = endpoint;
            }
            single = std::max(single, f.single.rate);
            peak = std::max(peak, f.peak.rate);
        }
    }

    void adaptive(bool warm) {
        const auto& settings = families.front().options;
        if (settings.batch_policy.legacy())
            return;
        const unsigned wave = ntt_wave_unit(device, settings, settings.length, false);
        ecm_stage1::NttBatchSearch searcher(wave);
        NttBatchRates rates;
        for (const auto& [batch, score] : finals)
            rates.add(batch, score.rate);
        while (const auto batch = searcher.next(rates, settings)) {
            ecm_ts_fprintf(stdout, "stage1_ntt_adaptive: p=%u naf=%u batch=%u cached=%u\n", p, w, batch,
                           unsigned(warm));
            for (auto& f : families)
                if (batch <= f.cap && (warm || !f.best.empty()))
                    refine_batch(matrix, f, batch, finals, false);
            const auto it = finals.find(batch);
            if (it != finals.end())
                rates.add(batch, it->second.rate);
        }
    }

    bool refine(bool exhaustive) {
        if (cached_fine) {
            if (!exhaustive && !families.front().options.batch_policy.legacy()) {
                finals = matrix.fine_scores();
                std::set<unsigned> known;
                for (const auto& [batch, score] : finals)
                    known.insert(batch);
                adaptive(true);
                if (finals.size() > known.size()) {
                    if (select_uses) {
                        NttBatchRates rates;
                        for (const auto& [b, s] : finals)
                            rates.add(b, s.rate);
                        const auto pick = choose_ntt_batch(rates, families.front().options);
                        if (pick.rate && !known.count(pick.batch) && !finals.at(pick.batch).plan.uses.empty())
                            scan_ntt_uses(matrix, families.front().options, finals.at(pick.batch), p, w);
                    }
                    cached = refined_batches();
                }
            }
            return true;
        }
        if (!cached.empty())
            coarse(); // Rebuild per-family anchors if a screened window now advances.
        std::map<unsigned, std::vector<Family*>> rounds;
        for (auto& f : families) {
            if (!f.cap || !f.peak.rate)
                continue;
            const auto close = [](const Score& s, double top) {
                return s.rate >= top * (1 - std::clamp(2 * s.relative_sd, 0.05, 0.20));
            };
            const auto endpoint = f.best.find(capacity.batch);
            const bool covers_capacity = endpoint != f.best.end() && endpoint->second.rate == capacity.rate;
            if (!exhaustive && !covers_capacity && !close(f.single, single) && !close(f.peak, peak)) {
                f.best.clear();
                continue;
            }
            const unsigned wave = ntt_wave_unit(device, f.options, f.options.length, false);
            std::set<unsigned> batches =
                ecm_stage1::build_wave_batch_anchors(grid.batch.first, f.cap, wave, exhaustive);
            if (f.peak.batch >= grid.batch.first && f.peak.batch <= f.cap)
                batches.insert(f.peak.batch);
            for (auto batch : batches)
                rounds[batch].push_back(&f);
            f.coarse_peak_batch = f.peak.batch;
            f.best.clear();
            f.peak = {};
            f.single = {};
        }
        // Adjacent measurements compare competing layouts at the same batch.
        // Alternate their order across batches to distribute clock drift.
        bool reverse = false;
        for (auto& [batch, contenders] : rounds) {
            if (reverse)
                std::reverse(contenders.begin(), contenders.end());
            for (auto* f : contenders) {
                const bool explore =
                    exhaustive || batch == grid.batch.first || batch == f->coarse_peak_batch || batch == f->cap;
                refine_batch(matrix, *f, batch, finals, explore);
            }
            reverse = !reverse;
        }
        if (!exhaustive) {
            adaptive(false);
            const auto& settings = families.front().options;
            NttBatchRates ratings;
            if (!settings.batch_policy.legacy())
                for (const auto& [batch, score] : finals)
                    ratings.add(batch, score.rate);
            const auto choice = choose_ntt_batch(ratings, settings);
            for (auto& f : families) {
                if (f.best.empty() || !f.peak.batch)
                    continue;
                const unsigned wave = ntt_wave_unit(device, f.options, f.options.length, false);
                // A latency cap can put the optimum well below saturation.
                const auto around = [&](unsigned center) {
                    const unsigned step = (wave > 1 && center >= wave && center % wave == 0) ? wave : 1u;
                    for (unsigned b : {center > step ? center - step : 0u, center + step})
                        if (b >= grid.batch.first && b <= f.cap)
                            refine_batch(matrix, f, b, finals, false);
                };
                around(f.peak.batch);
                if (choice.rate)
                    around(choice.batch);
            }
        }
        if (finals.empty())
            return false;
        const auto best = std::max_element(finals.begin(), finals.end(), [](const auto& a, const auto& b) {
            return a.second.rate < b.second.rate;
        });
        auto& winner = best->second;
        if (ecm_stage1::stage1_ntt_radix5(winner.plan.length)) {
            using Layout = Stage1NttOptions::MixedLayout;
            auto options = fixed_plan(families.front().options, winner.plan);
            ecm_log_accent(EcmLogAccent::Subtitle,
                           "stage1_ntt_pfa_scan: p=%u naf=%u batch=%u length=%u graph=%u\n", p, w, winner.batch,
                           winner.plan.length, winner.plan.window);
            matrix.header_pending = true;
            options.fused_radix5_forward = false;
            for (const auto layout : {Layout::Twiddle, Layout::Pfa, Layout::Coalesced}) {
                options.mixed_layout = layout;
                const auto score = matrix.sample(options, winner.batch, SamplePhase::Fine);
                if (score.rate > winner.rate)
                    winner = score;
            }
            if (w && winner.plan.passes > 2 && (winner.plan.dataflow & ForwardTileInput)) {
                options.mixed_layout = Layout::Coalesced;
                options.fused_radix5_forward = true;
                const auto score = matrix.sample(options, winner.batch, SamplePhase::Fine);
                if (score.rate > winner.rate)
                    winner = score;
            }
            if (p / winner.plan.length >= radix5_limb_min_digit_bits) {
                options = fixed_plan(families.front().options, winner.plan);
                options.fused_radix5_inverse = !options.fused_radix5_inverse;
                const auto score = matrix.sample(options, winner.batch, SamplePhase::Fine);
                if (score.rate > winner.rate)
                    winner = score;
            }
        }
        if (scan_graph)
            scan_ntt_graph(matrix, families.front().options, p, w, winner);
        return true;
    }

    void restore_fine_scores(std::map<unsigned, Score>& scores, FineHistory mode) {
        for (const auto& f : families) {
            auto base = f.options;
            if (scan_graph)
                base.window = -1;
            base.mixed_layout = Stage1NttOptions::MixedLayout::Automatic;
            matrix.restore_finals(base, f.cap, scores, mode);
        }
    }

    void find_target() {
        if (grid.batch_explicit)
            restore_fine_scores(finals, FineHistory::All);
        const auto peak = cached_fine
                              ? cached.at(Fastest)
                              : std::max_element(finals.begin(), finals.end(), [](const auto& a, const auto& b) {
                                    return a.second.rate < b.second.rate;
                                })->second;
        const auto single_plan = cached_fine && cached.count(Single) ? cached.at(Single).plan
                                 : finals.count(1)                   ? finals.at(1).plan
                                                                     : peak.plan;
        const auto fine_capacity = finals.find(capacity.batch);
        const auto max_plan = cached_fine                     ? cached.at(Capacity)
                              : fine_capacity != finals.end() ? fine_capacity->second
                                                              : capacity;
        const auto measure_anchor = [&](unsigned batch, const Plan& plan) {
            return matrix.sample(fixed_plan(families.front().options, plan), batch, SamplePhase::Fine, nullptr, 0,
                                 true);
        };
        round_header(p, w, "find_anchors");
        matrix.header_pending = true;
        const auto single = measure_anchor(1, peak.batch == 1 ? peak.plan : single_plan);
        const auto remeasured_peak = peak.batch == 1 ? single : measure_anchor(peak.batch, peak.plan);
        const auto maximum =
            max_plan.batch == peak.batch ? remeasured_peak : measure_anchor(max_plan.batch, max_plan.plan);
        if (!single.rate || !remeasured_peak.rate || !maximum.rate)
            throw BudgetError("could not remeasure Stage1 NTT find anchors");
        auto best = maximum.rate > remeasured_peak.rate ? maximum : remeasured_peak;
        auto first = grid.batch.first;
        if (first == 1 && single.rate > best.rate)
            best = single;
        auto options = fixed_plan(families.front().options, best.plan);
        options.uses = {};
        const double fraction = grid.find_percent / 100.0;
        auto selected = remeasured_peak.batch < best.batch && remeasured_peak.rate > fraction * best.rate
                            ? remeasured_peak
                            : best;
        if (first == 1) {
            if (single.rate > fraction * best.rate)
                selected = single;
            else
                ++first;
        }
        selected = search_ntt_batch(matrix, p, w, grid.find_percent, first, best, selected, [&](unsigned batch) {
            return matrix.sample(options, batch, SamplePhase::Fine);
        });
        found = {{Single, single}, {Capacity, maximum}, {Fastest, best}, {Economical, selected}};
    }

    std::map<BatchRole, Score> refined_batches() const {
        const auto best = std::max_element(finals.begin(), finals.end(), [](const auto& a, const auto& b) {
            return a.second.rate < b.second.rate;
        });
        const auto economical = std::find_if(finals.begin(), finals.end(), [&](const auto& item) {
            return item.second.rate >= near_peak * best->second.rate;
        });
        std::map<BatchRole, Score> scores{
            {Capacity, finals.count(capacity.batch) ? finals.at(capacity.batch) : capacity},
            {Fastest, best->second},
            {Economical, economical->second}};
        if (finals.count(1))
            scores[Single] = finals.at(1);
        return scores;
    }

    void tune_selected_uses() {
        if (!select_uses || (cached_fine && found.empty()))
            return;
        auto scores = found.empty() ? refined_batches() : found;
        std::map<unsigned, Score> scanned;
        for (auto role : {Single, Fastest, Economical}) {
            const auto at = scores.find(role);
            if (at == scores.end() || at->second.plan.uses.empty())
                continue;
            auto [entry, inserted] = scanned.try_emplace(at->second.batch, at->second);
            if (inserted)
                scan_ntt_uses(matrix, families.front().options, entry->second, p, w);
        }
        const auto& settings = families.front().options;
        if (!settings.batch_policy.legacy()) {
            NttBatchRates rates;
            for (const auto& [batch, score] : finals)
                rates.add(batch, score.rate);
            const auto pick = choose_ntt_batch(rates, settings);
            if (pick.rate && !scanned.count(pick.batch) && !finals.at(pick.batch).plan.uses.empty())
                scan_ntt_uses(matrix, settings, finals.at(pick.batch), p, w);
        }
        if (scanned.empty())
            return;
        for (auto& item : scores) {
            const auto at = scanned.find(item.second.batch);
            if (at != scanned.end())
                item.second = at->second;
        }
        tuned_batches = std::move(scores);
    }

    void report(bool repeat) {
        if (!tuned_batches.empty()) {
            if (repeat && grid.batch_explicit) {
                auto& best = tuned_batches.at(Fastest);
                matrix.recheck(best, {}, {});
                for (auto& item : tuned_batches)
                    if (item.second.batch == best.batch)
                        item.second = best;
            }
            if (found.empty())
                report_batches(tuned_batches, old95, matrix.measured95(), p, w, diagnostics);
            else
                report_batches(tuned_batches, {}, {}, p, w, diagnostics, grid.find_percent);
            return;
        }
        if (!found.empty()) {
            report_batches(found, {}, {}, p, w, diagnostics, grid.find_percent);
            return;
        }
        if (cached_fine) {
            if (repeat) {
                auto& best = cached.at(Fastest);
                const double previous = best.rate;
                matrix.recheck(best, scope.str(), search.str(), select_uses);
                if (best.rate != previous)
                    matrix.restore_batches(scope.str(), search.str(), cached, capacity);
            }
            report_batches(cached, old95, matrix.measured95(), p, w, diagnostics);
            return;
        }
        if (repeat && grid.batch_explicit)
            matrix.recheck(finals.at(refined_batches().at(Fastest).batch), {}, {});
        report_batches(refined_batches(), old95, matrix.measured95(), p, w, diagnostics);
    }

    void save(bool complete, bool refined) {
        const auto id = search.str() + (reached_caps ? "" : "/recheck") + (refined ? "" : "/screen");
        BatchSelection selection;
        if (!tuned_batches.empty()) {
            selection.best = tuned_batches.at(Fastest).batch;
            selection.economical = tuned_batches.at(Economical).batch;
        } else if (!found.empty())
            selection.find_target = found.at(Economical).batch;
        matrix.save_batches(scope.str(), id, complete, selection);
    }
};

bool tune_windows(const Device& device, const ecm_stage1::Stage1Request& request, unsigned p,
                  const Candidates& shapes, const ecm_stage1::NttTuneGrid& grid, TuneNafSamples& naf_samples,
                  const std::vector<unsigned>& windows, bool compete, bool exhaustive, double deadline,
                  bool recheck_cached) {
    const auto& path = request.options.execution.ntt.tune_file;
    const auto db =
        grid.force ? pt::Profile{}
                   : (!windows.empty() && windows.front() ? edwards_store::history(path) : load_profile(path));
    std::deque<WindowSearch> searches;
    std::map<unsigned, WindowSearch*> leaders;
    bool finished = false;
    try {
        for (unsigned w : windows) {
            if (ecm_stage1_stop_requested())
                throw Cancelled();
            if (deadline && now_s() >= deadline)
                throw TimeLimit{};
            const double started = now_s();
            round_header(p, w, "coarse");
            auto& trial =
                searches.emplace_back(device, request, p, w, shapes, grid, naf_samples, db, exhaustive, deadline);
            if (trial.families.empty())
                continue;
            if (trial.cached.empty())
                trial.coarse();
            if (windows.size() > 1)
                trial.matrix.release_calibration();
            trial.seconds = now_s() - started;
            if (!trial.capacity.rate)
                continue;
            auto& leader = leaders[trial.capacity.batch];
            if (!leader || trial.capacity.rate > leader->capacity.rate)
                leader = &trial;
        }
        for (auto& trial : searches) {
            if (!trial.capacity.rate)
                continue;
            const double started = now_s();
            const bool advance = !compete || leaders.at(trial.capacity.batch) == &trial;
            if (advance) {
                round_header(p, trial.w, "fine");
                trial.matrix.header_pending = true;
            }
            if (compete)
                ecm_log_accent(EcmLogAccent::Subtitle,
                               "stage1_ntt_naf_screen: p=%u naf=%u capacity=%u iter_per_s=%.0f refine=%u\n", p,
                               trial.w, trial.capacity.batch, trial.capacity.rate, unsigned(advance));
            const bool refined = advance && trial.refine(exhaustive);
            finished |= refined;
            if (refined && grid.find_percent)
                trial.find_target();
            if (refined)
                trial.tune_selected_uses();
            if (trial.cached.empty() ||
                (refined && (!trial.cached_fine || grid.find_percent || trial.matrix.measured)))
                trial.save(!advance || refined, refined);
            else
                trial.matrix.finish_checkpoint();
            trial.persisted = true;
            if (refined)
                trial.report(recheck_cached && !grid.find_percent && !trial.matrix.measured);
            if (refined)
                trial.matrix.report_selection();
            trial.matrix.release_calibration();
            trial.matrix.report_lengths();
            ecm_log_accent(
                EcmLogAccent::Report, "stage1_ntt_tune: p=%u measured=%u reused=%zu seconds=%.3f naf=%u\n", p,
                trial.matrix.measured, trial.matrix.reused(), trial.seconds + now_s() - started, trial.w);
            ecm_ts_fprintf(stdout, "============================================================\n");
        }
    } catch (...) {
        for (auto& trial : searches)
            if (!trial.persisted && trial.matrix.measured)
                trial.save(false, false);
        throw;
    }
    return finished;
}

// Edwards PRPLL
pt::Profile load_edwards_prpll_runtime(const std::string& path) {
    try {
        return load_profile(path);
    } catch (const std::exception& error) {
        ecm_ts_fprintf(stderr, "Stage1 PRPLL tune read: %s\n", error.what());
        return {};
    }
}

EdwardsPrpllRows edwards_prpll_rows(const pt::Profile& db, const Device& device, unsigned p, unsigned window,
                                    const Stage1NttOptions& options, size_t naf_budget, bool exact) {
    using ecm_stage2::tune::uint;
    const auto distance = [&](const Fields& row) {
        const auto measured = uint(row, "reference_bits");
        return measured > p ? measured - p : p - measured;
    };
    EdwardsPrpllRows rows;
    for (const auto& row : db.edwards_prpll) {
        const auto& condition = db.conditions.at(uint(row, "condition"));
        const auto length = unsigned(uint(row, "length"));
        const auto batch = unsigned(uint(row, "batch"));
        if (pt::edwards_prpll_type(row) != options.edwards_prpll_type() ||
            !pt::device_matches(condition, device.uuid) || (exact && distance(row)) ||
            (window && uint(row, "naf_window") != window) || batch > options.max_batch ||
            p > uint(row, "max_exp") || (options.length && length != options.length) ||
            !prpll_recipe_accepts(options.edwards_prpll_type(), p, pt::text(row, "fft"), options.bpw) ||
            (naf_budget && pt::optional_uint(row, "naf_memory_bytes") > naf_budget) ||
            uint(row, "ntt_memory_bytes") > device.budget)
            continue;
        auto& best = rows[batch];
        const auto score = [&](const Fields& candidate) {
            return std::pair{distance(candidate), -ecm_stage2::tune::real(candidate, "iter_per_s")};
        };
        if (!best || score(row) < score(*best))
            best = &row;
    }
    return rows;
}

NttBatchDecision edwards_prpll_batch(const EdwardsPrpllRows& rows, unsigned limit, const Stage1NttOptions& ntt) {
    NttBatchRates rates;
    for (const auto& [batch, row] : rows) {
        if (batch > limit)
            break;
        rates.add(batch, ecm_stage2::tune::real(*row, "iter_per_s"));
    }
    return choose_ntt_batch(rates, ntt, limit);
}

bool tune_edwards_prpll(const ecm_stage1::Stage1Options& task, uint64_t b1, const ecm_stage1::NttTuneGrid& grid,
                        double deadline, bool runtime_probe) {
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
    const auto db = load_profile(configured.tune_file);
    std::set<unsigned> exponents;
    const auto add_exp = [&](unsigned p) {
        if (p >= prpll_short_carry_min_exponent && grid.exp.contains(p))
            exponents.insert(p);
    };
    if (grid.exp.first) {
        add_exp(grid.exp.first);
        add_exp(grid.exp.last);
    }
    for (const auto& row : db.edwards_prpll)
        if (grid.length.contains(unsigned(ecm_stage2::tune::uint(row, "length"))))
            add_exp(unsigned(ecm_stage2::tune::uint(row, "reference_bits")));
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
    const unsigned w = grid.naf.first ? std::clamp(default_window, grid.naf.first, grid.naf.last) : default_window;
    std::set<unsigned> windows;
    if (grid.naf.first) {
        for (unsigned window = grid.naf.first; window <= grid.naf.last; ++window)
            windows.insert(window);
    } else {
        windows = {6, 7, 8, w};
    }
    bool published = false;
    for (const unsigned p : exponents) {
        ecm_edwards::Integer modulus, value, gcd;
        mpz_setbit(modulus.v, p);
        mpz_sub_ui(modulus.v, modulus.v, 1);
        const unsigned words = (p + 31) / 32;
        std::vector<uint32_t> seed(3ull * words), initial(3ull * words);
        // The order-four calibration point has a valid device dictionary over
        // every admitted target. A dense unit scales the neutral accumulator.
        seed.front() = 1;
        seed[2ull * words] = 2;
        std::mt19937 random(0x1f83d9abu);
        auto* unit = initial.data() + words;
        do {
            std::generate_n(unit, words, [&] { return random(); });
            if (p % 32)
                unit[words - 1] &= (1u << (p % 32)) - 1;
            mpz_import(value.v, words, -1, sizeof(uint32_t), 0, 0, unit);
            mpz_gcd(gcd.v, value.v, modulus.v);
        } while (mpz_cmp_ui(gcd.v, 1) != 0);
        std::copy_n(unit, words, unit + words);

        {
            if (ecm_stage1_stop_requested())
                throw Cancelled();
            if (deadline && now_s() >= deadline)
                throw TimeLimit();
            const size_t dict_budget = size_t(task.execution.naf_memory_mb) * ecm_edwards_memory::mb;

            std::vector<PrpllRecipe> candidates;
            std::set<std::pair<std::string, std::string>> seen;
            const auto add = [&](PrpllRecipe candidate) {
                const auto length = prpll_recipe_length(candidate.fft);
                if (!length || !grid.length.contains(length) || (configured.length && configured.length != length))
                    return;
                if (seen.emplace(candidate.fft, candidate.uses).second)
                    candidates.push_back(std::move(candidate));
            };
            const auto saved = edwards_prpll_rows(db, device, p, w, configured, dict_budget, true);
            const auto* old = saved.empty() ? nullptr : saved.begin()->second;
            const bool recheck = old && !grid.force && old->count("benchmark_kind") &&
                                 pt::text(*old, "benchmark_kind") == prpll_use_benchmark &&
                                 ecm_stage2::tune::uint(*old, "b1") == b1 &&
                                 grid.length.contains(unsigned(ecm_stage2::tune::uint(*old, "length")));
            if (old)
                add({pt::text(*old, "fft"), old->count("prpll_uses") ? pt::text(*old, "prpll_uses") : ""});
            const auto add_screen_candidates = [&] {
                std::set<unsigned> lengths;
                for (auto recipe : prpll_recipes(type, p, configured.length, configured.bpw)) {
                    const auto length = prpll_recipe_length(recipe.fft);
                    if (!grid.length.contains(length))
                        continue;
                    if (!grid.length.first && lengths.size() >= 2 && !lengths.count(length))
                        break;
                    lengths.insert(length);
                    add(std::move(recipe));
                    if (runtime_probe)
                        break;
                }
            };

            struct Score {
                PrpllRecipe choice;
                Stage1NttOptions options;
                Measurement sample;

                double rate() const { return sample.throughput() * sample.steps; }
            };

            std::map<unsigned, std::vector<uint32_t>> references;
            const auto measure = [&](const PrpllRecipe& candidate, int graph, bool l2, unsigned repeats,
                                     unsigned window = 0, unsigned batch = 1) -> std::optional<Score> {
                if (deadline && now_s() >= deadline)
                    throw TimeLimit();
                if (ecm_stage1_stop_requested())
                    throw Cancelled();
                if (!window)
                    window = w;
                const auto& naf_sample = samples.get(window);
                const auto& block = ntt_tune::prpll_block(naf_sample.blocks);
                const auto& digits = block.digits.empty() ? naf_sample.digits : block.digits;
                const EdwardsNaf naf{window, digits, seed, dict_budget, true};
                auto options = configured;
                options.length = prpll_recipe_length(candidate.fft);
                options.window = graph;
                options.prpll_l2 = l2;
                options.prpll_fft = candidate.fft;
                options.prpll_uses = candidate.uses;
                try {
                    const auto path =
                        cache_prpll_recipe(device.index, p, candidate, options, PrpllPlanKind::Edwards);
                    options.prpll_plan = path.filename().u8string();
                } catch (const std::exception& error) {
                    ecm_ts_fprintf(stderr, "stage1_ntt_prpll_skip: p=%u fft=%s use=\"%s\" %s\n", p,
                                   candidate.fft.c_str(), candidate.uses.c_str(), error.what());
                    return {};
                }
                Measurement m;
                m.batch = batch;
                Control control;
                control.describe = [&](const Plan& plan) { m.plan = plan; };
                control.poll = [](unsigned) { return Control::Action{false, ecm_stage1_stop_requested()}; };
                control.sample_target_ms = grid.group_ms;
                Run run;
                const auto skipped = [&](const char* reason) {
                    ecm_ts_fprintf(stderr, "stage1_ntt_prpll_skip: p=%u naf=%u batch=%u fft=%s use=\"%s\" %s\n", p,
                                   window, batch, candidate.fft.c_str(), candidate.uses.c_str(), reason);
                };
                try {
                    run = edwards_prpll_naf(device.index, p, batch, initial, naf, options, control, repeats);
                } catch (const BudgetError& error) {
                    skipped(error.what());
                    if (batch > 1)
                        throw;
                    return {};
                } catch (const std::exception& error) {
                    skipped(error.what());
                    return {};
                }
                if (run.stopped)
                    throw Cancelled();
                if (run.device_ms.empty() ||
                    std::any_of(run.dictionary_status.begin(), run.dictionary_status.end(),
                                [](auto status) { return status != 0; })) {
                    skipped("calibration dictionary rejected");
                    return {};
                }
                auto& reference = references[window];
                if (reference.empty() && batch == 1)
                    reference = std::move(run.points);
                else {
                    for (unsigned coordinate = 0; coordinate < 3; ++coordinate) {
                        const auto* expected = reference.data() + size_t(coordinate) * words;
                        for (unsigned lane = 0; lane < batch; ++lane) {
                            if (std::equal(expected, expected + words,
                                           run.points.data() + (size_t(coordinate) * batch + lane) * words))
                                continue;
                            skipped("calibration residue mismatch");
                            return {};
                        }
                    }
                }
                m.steps = unsigned(digits.size()) * run.blocks_per_sample;
                m.blocks = run.blocks_per_sample;
                m.ms = std::move(run.device_ms);
                m.owned = run.owned_bytes;
                m.naf_memory = run.dictionary_workspace_bytes +
                               std::max(run.dictionary_spectra_bytes, size_t(batch) * (1u << (window - 2)) * 4 *
                                                                          options.length * sizeof(uint64_t));
                m.observed = run.observed_bytes;
                m.budget = run.budget_bytes;
                return Score{candidate, std::move(options), std::move(m)};
            };
            const auto faster = [](const Score& a, const Score& b) {
                return a.rate() > b.rate() || (a.rate() == b.rate() && a.sample.owned < b.sample.owned);
            };
            std::optional<Score> best;
            const auto accept = [&](std::optional<Score> item) {
                if (!item)
                    return false;
                if (!best || faster(*item, *best))
                    best = std::move(item);
                return true;
            };
            const int graph = configured.window == 0 ? 0 : 1;
            if ((recheck || runtime_probe) && !candidates.empty()) {
                ecm_log_accent(EcmLogAccent::Subtitle, "stage1_ntt_prpll_recheck: p=%u naf=%u target_ms=%u\n", p,
                               w, grid.group_ms);
                const int cached_graph =
                    configured.window < 0 ? int(ecm_stage2::tune::uint(*old, "graph_bits")) : graph;
                for (bool l2 : {false, true}) {
                    if (l2 && !cached_graph)
                        break;
                    auto tested = measure(candidates.front(), cached_graph, l2, grid.fine_repeats);
                    if (tested)
                        ecm_ts_fprintf(stdout, "  Graph %d L2 %u %12.3f iter/s %9.3f ms\n", cached_graph,
                                       unsigned(l2), tested->rate(), tested->sample.group_ms());
                    accept(std::move(tested));
                }
            }
            if (!best) {
                add_screen_candidates();
                std::map<unsigned, Score> length_winners;
                for (const auto& candidate : candidates) {
                    if (auto tested = measure(candidate, graph, graph != 0, grid.coarse_repeats)) {
                        const auto length = tested->options.length;
                        ecm_ts_fprintf(
                            stdout,
                            "stage1_ntt_prpll_screen: p=%u naf=%u length=%u fft=%s iter_per_s=%.3f use=\"%s\"\n",
                            p, w, length, candidate.fft.c_str(), tested->rate(), candidate.uses.c_str());
                        const auto winner = length_winners.find(length);
                        if (winner == length_winners.end() || faster(*tested, winner->second))
                            length_winners.insert_or_assign(length, std::move(*tested));
                    }
                }
                std::vector<Score> screen;
                for (auto& [length, winner] : length_winners) {
                    ecm_log_accent(
                        EcmLogAccent::Report,
                        "stage1_ntt_prpll_length: p=%u naf=%u length=%u fft=%s coarse_iter_per_s=%.3f target_ms=%u\n",
                        p, w, length, winner.choice.fft.c_str(), winner.rate(), grid.group_ms);
                    screen.push_back(std::move(winner));
                }
                std::stable_sort(screen.begin(), screen.end(), faster);
                const auto admitted = (screen.size() + 4) / 5;
                for (size_t i = 0; i < admitted; ++i) {
                    const auto& candidate = screen[i].choice;
                    const auto tune_runtime = [&](const PrpllRecipe& recipe, const Stage1NttOptions* previous) {
                        ecm_log_accent(EcmLogAccent::Subtitle,
                                       "stage1_ntt_prpll_graph_scan: p=%u naf=%u fft=%s phase=%s use=\"%s\"\n", p,
                                       w, recipe.fft.c_str(), previous ? "final" : "initial", recipe.uses.c_str());
                        for (int run_graph : {graph, 0}) {
                            if (run_graph == 0 && graph && configured.window >= 0)
                                continue;
                            for (bool l2 : {false, true}) {
                                if ((!run_graph && l2) ||
                                    (previous && previous->window == run_graph && previous->prpll_l2 == l2))
                                    continue;
                                auto tested = measure(recipe, run_graph, l2, grid.fine_repeats);
                                if (tested)
                                    ecm_ts_fprintf(stdout, "  Graph %d L2 %u %12.3f iter/s %9.3f ms\n", run_graph,
                                                   unsigned(l2), tested->rate(), tested->sample.group_ms());
                                accept(std::move(tested));
                            }
                            if (!graph)
                                break;
                        }
                    };
                    // Keep each admitted shape's best runtime and use recipe together.
                    auto previous_shape = std::move(best);
                    best.reset();
                    tune_runtime(candidate, nullptr);
                    if (best) {
                        const auto runtime = best->options;
                        if (!runtime_probe)
                            tune_prpll_uses(
                                device, p, deadline, runtime, PrpllPlanKind::Edwards,
                                [&] { return std::pair{best->choice.uses, prpll_use_timing(best->sample)}; },
                                [&](std::string uses) -> std::optional<PrpllUseTiming> {
                                    auto tested = measure({candidate.fft, std::move(uses)}, runtime.window,
                                                          runtime.prpll_l2, grid.fine_repeats);
                                    if (!tested)
                                        return {};
                                    const auto timing = prpll_use_timing(tested->sample);
                                    accept(std::move(tested));
                                    return timing;
                                });
                        const auto winner = best->choice;
                        if (!runtime_probe)
                            tune_runtime(winner, &runtime);
                    }
                    accept(std::move(previous_shape));
                }
            }
            if (!best)
                continue;
            const auto publish = [&](unsigned window, const Score& pick) {
                const unsigned batch = pick.sample.batch;
                if (!configured.tune_file.empty()) {
                    const auto path = std::filesystem::path(configured.tune_file);
                    ecm_io::TuneFileWriter writer(path);
                    auto profile = load_profile(path, &writer);
                    const auto condition = profile.condition({{"uuid_hex", pt::quoted(device.uuid)}});
                    Fields row{
                        {"condition", std::to_string(condition)},
                        {"ntt_type", std::to_string(type)},
                        {"curve", pt::quoted("edwards")},
                        {"length", std::to_string(pick.options.length)},
                        {"batch", std::to_string(batch)},
                        {"max_exp", std::to_string(pick.sample.plan.max_exp)},
                        {"reference_bits", std::to_string(p)},
                        {"bpw", std::to_string(pick.sample.plan.bpw)},
                        {"naf_window", std::to_string(window)},
                        {"b1", std::to_string(b1)},
                        {"fft", pt::quoted(pick.options.prpll_fft)},
                        {"prpll_uses", pt::quoted(pick.options.prpll_uses)},
                        {"prpll_build_kernel", pt::quoted(pick.options.prpll_plan)},
                        {"l2_persist", pick.options.prpll_l2 ? "1" : "0"},
                        {"graph_bits", std::to_string(pick.options.window)},
                        {"iter_per_s", pt::numeric(pick.rate())},
                        {"timed_steps", std::to_string(uint64_t(pick.sample.steps) * batch)},
                        {"median_ms", pt::numeric(pick.sample.time())},
                        {"sample_target_ms", std::to_string(grid.group_ms)},
                        {"benchmark_kind", pt::quoted(runtime_probe ? "prpll-runtime-v1" : prpll_use_benchmark)},
                        {"repeats", std::to_string(pick.sample.ms.size())},
                        {"ntt_memory_bytes", std::to_string(pick.sample.owned)},
                        {"naf_memory_bytes", std::to_string(pick.sample.naf_memory)}};
                    pt::stamp_provenance(row);
                    profile.update_edwards_prpll(std::move(row));
                    writer.write(profile.production_bytes(true));
                }
                ecm_log_accent(
                    EcmLogAccent::Report,
                    "stage1_ntt_prpll_best: p=%u naf=%u type=%u length=%u fft=%s use=\"%s\" graph=%d l2=%u iter_per_s=%.3f actual_ms=%.3f target_ms=%u batch=%u\n",
                    p, window, type, pick.options.length, pick.options.prpll_fft.c_str(),
                    pick.options.prpll_uses.c_str(), pick.options.window, unsigned(pick.options.prpll_l2),
                    pick.rate(), pick.sample.time(), grid.group_ms, batch);
                published = true;
            };
            if (grid.batch.contains(1))
                publish(w, *best);
            if (windows.size() == 1 && last_batch == 1) {
                NttBatchRates measured;
                measured.add(1, best->rate());
                report_batch_policy(p, w, measured, configured);
                continue;
            }
            ecm_log_accent(EcmLogAccent::Subtitle,
                           "stage1_ntt_prpll_naf_batch_scan: p=%u fft=%s anchor_naf=%u windows=%zu batch=%u-%u\n",
                           p, best->choice.fft.c_str(), w, windows.size(), grid.batch.first, last_batch);
            const auto replay = [&](unsigned window, unsigned batch) {
                return measure(best->choice, best->options.window, best->options.prpll_l2, grid.fine_repeats,
                               window, batch);
            };
            std::map<unsigned, double> single_rates;
            for (unsigned window : windows) {
                const auto single = window == w ? best : replay(window, 1);
                if (!single)
                    continue;
                if (window != w && grid.batch.contains(1))
                    publish(window, *single);
                single_rates.emplace(window, single->rate());
            }
            for (const auto& [window, single_rate] : single_rates) {
                const unsigned start_batch = std::max(2u, grid.batch.first);
                double peak = single_rate;
                unsigned peak_batch = 1, lower_batch = 1;
                std::map<unsigned, double> rates{{1, peak}};
                for (unsigned batch = start_batch; batch <= last_batch;) {
                    std::optional<Score> sample;
                    try {
                        sample = replay(window, batch);
                    } catch (const BudgetError&) {
                        break;
                    }
                    if (!sample) {
                        if (!grid.batch_explicit)
                            break;
                    } else {
                        publish(window, *sample);
                        rates.emplace(batch, sample->rate());
                        if (sample->rate() > peak) {
                            peak = sample->rate();
                            peak_batch = batch;
                        } else if (!grid.batch_explicit)
                            break;
                    }
                    if (batch == last_batch)
                        break;
                    batch = grid.batch_explicit ? batch + 1 : std::min(last_batch, batch * 2);
                }
                if (!grid.batch_explicit) {
                    NttBatchRates ratings;
                    for (const auto& [b, r] : rates)
                        if (grid.batch.contains(b))
                            ratings.add(b, r);
                    ecm_stage1::NttBatchSearch search;
                    while (const auto b = search.next(ratings, configured)) {
                        try {
                            if (const auto point = replay(window, b)) {
                                publish(window, *point);
                                ratings.add(b, point->rate());
                                rates.emplace(b, point->rate());
                                if (point->rate() > peak) {
                                    peak = point->rate();
                                    peak_batch = b;
                                }
                            }
                        } catch (const BudgetError&) {}
                    }
                }
                const auto recommend = [&] {
                    NttBatchRates measured;
                    for (const auto& [batch, rate] : rates)
                        if (grid.batch.contains(batch))
                            measured.add(batch, rate);
                    auto settings = configured;
                    if (grid.find_percent)
                        settings.batch_target_percent = grid.find_percent;
                    if (!measured.rows.empty())
                        report_batch_policy(p, window, measured, settings);
                };
                if (!grid.find_percent || grid.batch_explicit) {
                    recommend();
                    continue;
                }
                const auto fraction = double(grid.find_percent) / 100.;
                auto upper_batch = peak_batch;
                for (const auto& [batch, rate] : rates) {
                    if (batch >= upper_batch || rate >= peak * fraction) {
                        upper_batch = batch;
                        break;
                    }
                    lower_batch = batch;
                }
                while (lower_batch + 1 < upper_batch) {
                    const auto batch = lower_batch + (upper_batch - lower_batch) / 2;
                    std::optional<Score> sample;
                    try {
                        sample = replay(window, batch);
                    } catch (const BudgetError&) {
                        break;
                    }
                    if (sample) {
                        publish(window, *sample);
                        rates.emplace(batch, sample->rate());
                        peak = std::max(peak, sample->rate());
                    }
                    if (sample && sample->rate() >= peak * fraction)
                        upper_batch = batch;
                    else
                        lower_batch = batch;
                }
                recommend();
            }
        }
    }
    return published;
}

// Edwards CRT
struct CrtWindowSearch {
    const Device& device;
    unsigned window, last;
    TuneMatrix matrix;
    std::string scope, search;
    std::map<BatchRole, Score> cached;
    Score endpoint;
    bool cached_fine = false, cached_screen = false, persisted = false;

    CrtWindowSearch(const Device& device, const ecm_stage1::Stage1Request& request,
                    const ecm_stage1::NttTuneGrid& grid, TuneNafSamples& naf_samples, const pt::Profile& db,
                    unsigned p, unsigned w, const Stage1NttOptions& candidate, unsigned cap, double deadline)
        : device(device), window(w), last(cap),
          matrix(device, request, p, w, db, naf_samples, grid, deadline, true) {
        const bool auto_graph = !candidate.profile && candidate.window < 0;
        const int graph_key = auto_graph ? -1 : candidate.window < 0 ? 16 : candidate.window;
        std::ostringstream key, settings;
        key << "crt/" << candidate.edwards_crt_type() << '/' << p << '/' << uint64_t(request.b1) << '/' << w << '/'
            << candidate.length << '/' << candidate.bpw << '/' << graph_key << '/' << grid.batch_explicit << '/'
            << grid.batch.first << '/' << cap;
        settings << (candidate.edwards_crt_type() == 20 ? "fusion-roles-v8/" : "fusion-roles-v2/")
                 << grid.fine_repeats << '/' << grid.group_ms << '/' << grid.find_percent;
        if (!candidate.batch_policy.legacy())
            settings << "/frontier";
        scope = key.str();
        search = settings.str();
        cached_fine =
            matrix.restore_batches(scope, search, cached, endpoint, &candidate, /*coarse_only=*/false, cap);
        if (!cached_fine)
            matrix.open_checkpoint(scope, search);
    }
};

static bool tune_crt_batches(CrtWindowSearch& trial, const ecm_stage1::Stage1Request& request,
                             const ecm_stage1::NttTuneGrid& grid, unsigned p, const Stage1NttOptions& candidate,
                             Score* comparison_best) {
    using Fusion = Stage1NttOptions::CrtFusion;
    using BatchScores = std::map<unsigned, Score>;
    const unsigned type = candidate.edwards_crt_type();
    const unsigned window = trial.window, last = trial.last;
    auto& matrix = trial.matrix;
    const unsigned percent = grid.find_percent ? grid.find_percent : unsigned(100 * near_peak);
    const bool auto_graph = !candidate.profile && candidate.window < 0;
    const auto report = [&](const std::map<BatchRole, Score>& roles) {
        if (comparison_best && roles.at(Fastest).rate > comparison_best->rate)
            *comparison_best = roles.at(Fastest);
        report_batches(roles, {}, {}, p, window, request.options.execution.ntt_diagnostics, percent);
        matrix.report_selection();
        matrix.report_lengths();
        ecm_ts_fprintf(
            stdout, "stage1_ntt_crt_find: type=%u p=%u naf=%u length=%u target=%u batch=%u peak_batch=%u\n", type,
            p, window, candidate.length, percent, roles.at(Economical).batch, roles.at(Fastest).batch);
    };
    if (trial.cached_fine) {
        ecm_ts_fprintf(stdout, "stage1_ntt_reuse: type=%u p=%u naf=%u length=%u capacity=%u\n", type, p, window,
                       candidate.length, trial.endpoint.batch);
        if (grid.batch_explicit || candidate.batch_policy.legacy()) {
            report(trial.cached);
            return true;
        }
    }
    const auto fastest = [](const BatchScores& scores) {
        return std::max_element(scores.begin(), scores.end(),
                                [](const auto& a, const auto& b) { return a.second.rate < b.second.rate; });
    };
    const auto find_batch = [percent, &grid](const BatchScores& scores, double peak) {
        const auto target = (percent / 100.0) * peak;
        return std::find_if(scores.begin(), scores.end(),
                            [&](const auto& sample) {
                                return grid.find_percent ? sample.second.rate > target
                                                         : sample.second.rate >= target;
                            })
            ->second;
    };
    BatchSelection selection;
    selection.crt_batch_first = grid.batch.first;
    try {
        round_header(p, window, "fine");
        BatchScores baseline;
        const auto sample_batch = [&](unsigned batch, const Stage1NttOptions& options) {
            const auto score = matrix.sample(options, batch, SamplePhase::Fine);
            auto at = baseline.find(batch);
            if (score.rate) {
                if (at == baseline.end())
                    at = baseline.emplace(batch, score).first;
                else if (score.rate > at->second.rate)
                    at->second = score;
            }
            return at == baseline.end() ? Score{} : at->second;
        };
        const unsigned wave = ntt_wave_unit(trial.device, candidate, candidate.length, false);
        if (trial.cached_fine)
            baseline = matrix.fine_scores();
        else {
            const auto anchors =
                ecm_stage1::build_wave_batch_anchors(grid.batch.first, last, wave, grid.batch_explicit);
            for (const unsigned batch : anchors)
                sample_batch(batch, candidate);
        }
        if (!grid.batch_explicit) {
            NttBatchRates rates;
            for (const auto& [batch, score] : baseline)
                rates.add(batch, score.rate);
            ecm_stage1::NttBatchSearch search(wave);
            const auto count = baseline.size();
            while (const auto batch = search.next(rates, candidate)) {
                const auto score = sample_batch(batch, candidate);
                rates.add(batch, score.rate);
            }
            if (trial.cached_fine && count == baseline.size()) {
                report(trial.cached);
                return true;
            }
        }
        if (baseline.empty())
            return false;

        auto peak = fastest(baseline)->second;
        const unsigned minimum = baseline.begin()->first;
        const unsigned maximum = baseline.rbegin()->first;
        const auto base_graph = peak.plan.window;
        if (auto_graph)
            scan_ntt_graph(matrix, candidate, p, window, peak);
        baseline[peak.batch] = peak;
        const auto options = fixed_plan(candidate, peak.plan);
        if (peak.plan.window != base_graph) {
            round_header(p, window, "graph_anchors");
            matrix.header_pending = true;
            for (unsigned batch : std::set<unsigned>{minimum, maximum, find_batch(baseline, peak.rate).batch})
                if (batch != peak.batch)
                    sample_batch(batch, options);
        }
        peak = fastest(baseline)->second;
        auto found = find_batch(baseline, peak.rate);
        if (grid.find_percent)
            found = search_ntt_batch(matrix, p, window, percent, minimum, peak, found,
                                     [&](unsigned batch) { return sample_batch(batch, options); });

        BatchScores roles;
        for (unsigned batch : {minimum, maximum, peak.batch, found.batch})
            roles.try_emplace(batch, baseline.at(batch));
        if (!candidate.batch_policy.legacy()) {
            NttBatchRates rates;
            for (const auto& [batch, score] : baseline)
                rates.add(batch, score.rate);
            const auto pick = choose_ntt_batch(rates, candidate);
            if (pick.rate)
                roles.try_emplace(pick.batch, baseline.at(pick.batch));
        }
        if (candidate.crt_fusion == Fusion::FourWay && type != 21) {
            ecm_log_accent(
                EcmLogAccent::Subtitle,
                "stage1_ntt_crt_fusion_scan: type=%u p=%u naf=%u length=%u min=%u max=%u best=%u find=%u\n", type,
                p, window, candidate.length, minimum, maximum, peak.batch, found.batch);
            matrix.header_pending = true;
            for (auto& [batch, winner] : roles) {
                auto separate = fixed_plan(candidate, winner.plan);
                separate.crt_fusion = Fusion::Separate;
                const auto score = matrix.sample(separate, batch, SamplePhase::Fine);
                if (score.rate > winner.rate)
                    winner = score;
            }
        }
        const auto winner = fastest(roles);
        selection.best = winner->first;
        selection.economical = find_batch(roles, winner->second.rate).batch;
        if (type == 20)
            for (auto& [batch, score] : roles)
                scan_ntt_uses(matrix, candidate, score, p, window);
        matrix.save_batches(trial.scope, trial.search, true, selection);
        report({{Single, roles.at(minimum)},
                {Capacity, roles.at(maximum)},
                {Fastest, roles.at(selection.best)},
                {Economical, roles.at(selection.economical)}});
        return true;
    } catch (const Cancelled&) {
        matrix.save_batches(trial.scope, trial.search, false, selection);
        trial.persisted = true;
        throw;
    } catch (const TimeLimit&) {
        matrix.save_batches(trial.scope, trial.search, false, selection);
        trial.persisted = true;
        throw;
    }
}

bool tune_crt_windows(const Device& device, const ecm_stage1::Stage1Request& request,
                      const ecm_stage1::NttTuneGrid& grid, TuneNafSamples& naf_samples, const pt::Profile& db,
                      unsigned p, const Stage1NttOptions& candidate, const std::vector<unsigned>& windows,
                      bool compete, double deadline, Score* comparison_best) {
    std::deque<CrtWindowSearch> searches;
    std::map<unsigned, unsigned> leaders;
    BatchSelection selection;
    selection.crt_batch_first = grid.batch.first;
    try {
        for (unsigned w : windows) {
            const auto memory =
                edwards_crt_capacity(device.index, p, w, request.options.execution.naf_memory_mb, candidate);
            const unsigned cap = std::min(grid.batch.last, memory.max_curves);
            if (cap < grid.batch.first)
                continue;
            auto& trial =
                searches.emplace_back(device, request, grid, naf_samples, db, p, w, candidate, cap, deadline);
            if (!compete)
                continue;
            if (!trial.cached_fine) {
                trial.cached_screen =
                    trial.matrix.restore_batches(trial.scope + "/screen", trial.search, trial.cached,
                                                 trial.endpoint, &candidate, /*coarse_only=*/true, cap);
                if (!trial.cached_screen) {
                    round_header(p, w, "coarse");
                    Family family{candidate, cap};
                    family.coarse(trial.matrix, grid.batch.first);
                    if (family.best.empty())
                        continue;
                    trial.endpoint = family.best.rbegin()->second;
                }
            }
            trial.last = trial.endpoint.batch;
            auto& winner = leaders[trial.last];
            winner = std::max(winner, w);
        }
        bool measured = false;
        for (auto& trial : searches) {
            if (compete && !trial.endpoint.rate)
                continue;
            const bool advance = !compete || leaders.at(trial.last) == trial.window;
            if (compete)
                ecm_log_accent(
                    EcmLogAccent::Subtitle,
                    "stage1_ntt_naf_screen: p=%u naf=%u capacity=%u iter_per_s=%.0f refine=%u type=%u length=%u\n",
                    p, trial.window, trial.last, trial.endpoint.rate, unsigned(advance),
                    candidate.edwards_crt_type(), candidate.length);
            if (advance) {
                trial.matrix.header_pending = true;
                measured |= tune_crt_batches(trial, request, grid, p, candidate, comparison_best);
            } else {
                if (!trial.cached_fine && !trial.cached_screen)
                    trial.matrix.save_batches(trial.scope + "/screen", trial.search, true, selection);
                if (!trial.cached_fine)
                    trial.matrix.report_lengths();
            }
            trial.persisted = true;
            trial.matrix.release_calibration();
        }
        return measured;
    } catch (...) {
        for (auto& trial : searches)
            if (!trial.persisted && trial.matrix.measured)
                trial.matrix.save_batches(trial.scope, trial.search, false, selection);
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
        auto cap = edwards_crt_max_exp(type, options.length, base.bpw, options.crt_fusion == Fusion::FourWay);
        if (type == 20 && p <= crt20_mixed_max_exp(options.length, base.bpw))
            cap = std::min(cap, crt20_mixed_max_exp(options.length, base.bpw));
        if (std::none_of(plan.begin(), plan.end(), [&](const auto& entry) {
                return entry.crt && entry.reference_bits == p && entry.crt->length == options.length &&
                       entry.crt->edwards_crt_type() == type;
            }))
            plan.push_back({cap, p, {}, std::move(options)});
        if (type == 21)
            type21_exponents.insert(p);
    };
    for (unsigned type : {13u, 20u, 21u}) {
        if ((requested && requested != type) || !grid.accepts_type(type))
            continue;
        for (unsigned length : crt_lengths(type)) {
            if (!grid.length.contains(length) || (base.length && base.length != length))
                continue;
            const auto limit = edwards_crt_max_exp(type, length, base.bpw, type == 21);
            if (!limit || grid.exp.first > limit)
                continue;
            const unsigned p = grid.exp.last ? std::min(grid.exp.last, limit) : limit;
            const auto add_at = [&](unsigned bits) {
                for (auto& options : crt_candidates(bits, base, type, {length, length}))
                    add(bits, std::move(options));
            };
            add_at(p);
            if (type == 20) {
                const auto mixed = crt20_mixed_max_exp(length, base.bpw);
                if (mixed < p && grid.exp.contains(mixed))
                    add_at(mixed);
            }
            const auto fused_limit = edwards_crt_max_exp(type, length, base.bpw, true);
            if (fused_limit && fused_limit < p && grid.exp.contains(fused_limit))
                add_at(fused_limit);
        }
    }
    // Compare at the candidate's actual exponent, even when type 20's usual
    // representative exponent or its first fused length is outside the grid.
    for (const auto p : type21_exponents)
        for (auto& options : short_crt_candidates(p, base, 20, false))
            add(p, std::move(options));
}

void append_prpll_tune_lengths(std::vector<TuneSize>& plan, const Stage1NttOptions& base,
                               const ecm_stage1::NttTuneGrid& grid, unsigned type) {
    using namespace ecm_stage1;
    for (unsigned units : prpll_units) {
        const auto length = prpll_min_length * units;
        if (!grid.length.contains(length) || (base.length && base.length != length))
            continue;
        const auto bounds = prpll_bounds(type, length, base.bpw);
        const auto limit = bounds.max;
        const auto p = std::min(limit, grid.exp.last ? grid.exp.last : prpll_sample(length));
        if (p >= bounds.min && grid.exp.contains(p) && !prpll_recipes(type, p, length, base.bpw).empty())
            plan.push_back({limit, p, {}, std::nullopt, length, type});
    }
}

} // namespace ecm_mersenne_ntt::tuning
