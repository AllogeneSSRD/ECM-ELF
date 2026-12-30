// P-1 measurements and searches. Production plan selection lives in selection.cpp.
#include "tune_internal.h"
#include "tune_prpll.h"
#include "common/stage1/ntt/adaptive_tune.h"
#include "common/stage1/ntt/pm1_replay.h"
#include "common/stage1/ntt/batch_timing.h"
#include "pm1_crt.h"
#include "pm1_crt32.h"
#include "pm1_prpll.h"
#include "pm1_probe.h"
#include "profiles.h"
#include "prpll_cache.h"
#include "ecm/stage1/ntt_target.h"
#include "ecm/stage1/scalar.h"
#include "io/tune_file.h"
#include "common/stage2/planning/tune_portable.h"
#include "cuda/ntt/runtime.h"
#include "ecm/stage1/ntt_sizes.h"
#include "ecm/platform/logging.h"
#include "ecm/platform/stop.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ecm_mersenne_ntt::tuning {

// A common GPU timestamp makes overlapping streams one batch measurement.
// A lane that fails during setup must release peers already at the barrier.
class Pm1TimingGroup {
  public:
    explicit Pm1TimingGroup(unsigned lanes) : elapsed(lanes) { CK(cudaEventCreate(&start)); }

    ~Pm1TimingGroup() { cudaEventDestroy(start); }

    void cancel(std::exception_ptr failure) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!error)
            error = failure;
        ready.notify_all();
    }

    std::vector<double> times;
    unsigned steps = 8;
    size_t peak_bytes = 0;

    void measure(unsigned lane, cudaStream_t stream, const Pm1Advance& step, unsigned group_bits, unsigned repeats,
                 unsigned target_ms, size_t initial_free, const std::vector<uint8_t>& exponent_bits,
                 unsigned chunk) {
        cudaEvent_t end;
        CK(cudaEventCreate(&end));

        struct EndEvent {
            cudaEvent_t value;

            ~EndEvent() { cudaEventDestroy(value); }
        } cleanup{end};

        size_t cursor = size_t(lane) * exponent_bits.size() / elapsed.size();
        const auto iterate = [&](unsigned count) {
            while (count) {
                const auto length = std::min(count, chunk);
                pm1_detail::advance_bits(
                    length, group_bits,
                    [&](unsigned) {
                        const auto bit = exponent_bits[cursor];
                        if (++cursor == exponent_bits.size())
                            cursor = 0;
                        return bit;
                    },
                    step);
                count -= length;
            }
        };
        iterate(8);
        CK(cudaStreamSynchronize(stream));
        for (unsigned group = 0;; ++group) {
            rendezvous([&] {
                if (!group) {
                    size_t free, total;
                    CK(cudaMemGetInfo(&free, &total));
                    peak_bytes = initial_free > free ? initial_free - free : 0;
                }
                CK(cudaEventRecord(start, stream));
            });
            CK(cudaStreamWaitEvent(stream, start, 0));
            iterate(steps);
            CK(cudaEventRecord(end, stream));
            CK(cudaEventSynchronize(end));
            CK(cudaEventElapsedTime(&elapsed[lane], start, end));
            rendezvous([&] {
                const auto ms = *std::max_element(elapsed.begin(), elapsed.end());
                if (!(ms > 0))
                    throw std::runtime_error("invalid P-1 device timing");
                // A cold pilot and even the first sample can include launch
                // latency. Check the first three samples together before keeping
                // a short run. Never mix different step counts in one result.
                const auto calibrate = [&](double duration) {
                    steps = unsigned(
                        std::clamp(std::ceil(steps * double(target_ms) / duration), 1., double(UINT32_MAX)));
                };
                if (!group) {
                    calibrate(ms);
                    return;
                }
                times.push_back(ms);
                if (times.size() != std::min(3u, repeats) || refinements >= 2 || steps == UINT32_MAX)
                    return;
                auto sample = times;
                std::sort(sample.begin(), sample.end());
                const double median = 0.5 * (sample[(sample.size() - 1) / 2] + sample[sample.size() / 2]);
                if (median < 0.9 * target_ms) {
                    ++refinements;
                    calibrate(median);
                    times.clear();
                }
            });
            // No lane can change times again before the next start barrier.
            if (times.size() == repeats)
                break;
        }
    }

  private:
    std::vector<float> elapsed;
    cudaEvent_t start{};
    std::mutex mutex;
    std::condition_variable ready;
    unsigned waiting = 0, generation = 0, refinements = 0;
    std::exception_ptr error;

    template <class F> void rendezvous(F last) {
        std::unique_lock<std::mutex> lock(mutex);
        const auto phase = generation;
        if (!error && ++waiting == elapsed.size()) {
            last();
            waiting = 0;
            ++generation;
            ready.notify_all();
        } else
            ready.wait(lock, [&] { return error || phase != generation; });
        if (error)
            std::rethrow_exception(error);
    }
};

// P-1 sample preparation
struct Pm1Sample {
    std::vector<uint8_t> bits;
    unsigned chunk;
    // One workload (p, B1) at a time. Resize before starting the lanes,
    // which each populate only their own entry. Bound the host cache at 64 MiB.
    using References = std::vector<std::vector<uint32_t>>;
    std::array<References, pm1_max_graph_bits> checks{};
};

static Measurement measure_pm1(const Device& device, unsigned p, const Stage1NttOptions& options, unsigned batch,
                               unsigned repeats, unsigned target_ms, Pm1Sample& sample) {
    Measurement m;
    m.batch = batch;
    m.budget = device.budget;
    auto probe_options = options;
    probe_options.max_batch = batch;
    if (is_pm1_crt32_type(options.type_pm1)) {
        const auto dry = pm1_crt32_probe(device.index, p, probe_options, m.plan, {});
        if (dry.owned_bytes > device.budget / batch)
            throw BudgetError("P-1 batch exceeds VRAM budget");
        auto batched =
            pm1_crt32_probe_batch(device.index, p, probe_options, batch, repeats, target_ms, sample.bits);
        m.plan = std::move(batched.plan);
        m.owned = batched.owned_bytes;
        m.observed = batched.peak_bytes;
        if (std::max(m.owned, m.observed) > device.budget)
            throw BudgetError("P-1 batch exceeds measured VRAM budget");
        m.steps = batched.steps;
        m.ms = std::move(batched.times_ms);
        return m;
    }
    Pm1Sample::References* references = nullptr;
    const auto probe_lane = [&](Plan& plan, const Pm1Probe& probe, unsigned lane) {
        if (is_prpll_type(options.type_pm1)) {
            auto* check = references && lane < references->size() ? &(*references)[lane] : nullptr;
            return pm1_prpll_probe(device.index, p, probe_options, plan, probe, lane, check);
        }
        if (options.type_pm1 == pm1_goldilocks_m61)
            return pm1_crt_probe(device.index, p, probe_options, plan, probe, lane == 0);
        return pm1_probe_lane(device.index, p, options, plan, probe, lane == 0);
    };
    const auto dry = probe_lane(m.plan, {}, 0);
    if (is_prpll_type(options.type_pm1)) {
        references = &sample.checks.at(std::max(1u, m.plan.window) - 1);
        constexpr size_t budget = (64u << 20) / pm1_max_graph_bits;
        const auto count = std::min<size_t>(batch, budget / (((p + 31) / 32) * sizeof(uint32_t)));
        if (references->size() < count)
            references->resize(count);
    }
    if (dry.owned_bytes > device.budget / batch)
        throw BudgetError("P-1 batch exceeds VRAM budget");
    size_t initial_free, total;
    CK(cudaMemGetInfo(&initial_free, &total));
    Pm1TimingGroup group(batch);
    std::vector<std::future<Run>> lanes;
    try {
        for (unsigned lane = 0; lane < batch; ++lane) {
            lanes.push_back(std::async(std::launch::async, [&, lane] {
                try {
                    Plan plan;
                    return probe_lane(
                        plan,
                        [&](auto stream, const auto& step) {
                            group.measure(lane, stream, step, std::max(1u, plan.window), repeats, target_ms,
                                          initial_free, sample.bits,
                                          options.type_pm1 == prpll_323161 ? sample.chunk : UINT_MAX);
                        },
                        lane);
                } catch (...) {
                    group.cancel(std::current_exception());
                    throw;
                }
            }));
        }
        for (auto& lane : lanes)
            m.owned += lane.get().owned_bytes;
    } catch (...) {
        group.cancel(std::current_exception());
        throw;
    }
    m.observed = group.peak_bytes;
    if (std::max(m.owned, m.observed) > device.budget)
        throw BudgetError("P-1 batch exceeds measured VRAM budget");
    m.steps = group.steps;
    m.ms = std::move(group.times);
    return m;
}

static Pm1Sample pm1_sample_bits(mpz_srcptr lcm, unsigned p) {
    ecm_edwards::Integer exponent;
    mpz_mul_ui(exponent.v, lcm, 2ul * p);
    const auto count = mpz_sizeinbase(exponent.v, 2) - 1;
    std::vector<uint8_t> bits(std::min<size_t>(count, 512));
    for (size_t i = 0; i < bits.size(); ++i) {
        const auto bit = count - 1 - uint64_t(i) * count / bits.size();
        bits[i] = uint8_t((mpz_getlimbn(exponent.v, mp_size_t(bit / GMP_NUMB_BITS)) >> (bit % GMP_NUMB_BITS)) & 1);
    }
    return {std::move(bits), pm1_detail::chunk_length(count + 1)};
}

// Local transforms
static bool tune_pm1_local(const ecm_stage1::Stage1Options& task, uint64_t b1, const ecm_stage1::NttTuneGrid& grid,
                           bool exhaustive, double deadline, const Device& device, mpz_srcptr lcm,
                           const TuneSize& entry) {
    using ecm_stage2::tune::uint;
    using ecm_stage2::tune::real;
    const auto base = pm1_options(task.execution.ntt);
    auto db = grid.force ? pt::Profile{} : load_profile(base.tune_file);
    const auto identity = Fields{{"uuid_hex", pt::quoted(device.uuid)}};
    const auto id = db.condition(identity);
    const auto shape =
        std::find_if(entry.shapes.begin(), entry.shapes.end(), [](const auto& c) { return bool(c); });
    if (shape == entry.shapes.end())
        return false;
    const auto p = entry.reference_bits;
    auto bits = pm1_sample_bits(lcm, p);
    auto options = shape->value().options;
    options.window = base.window < 0 ? 1 : base.window;
    Plan plan;
    const auto dry = pm1_probe_lane(device.index, p, options, plan, {});
    const unsigned cap =
        unsigned(std::min<size_t>({base.max_batch, grid.batch.last, device.budget / dry.owned_bytes}));
    std::map<unsigned, BatchRate> rates;
    std::set<unsigned> failed;
    const unsigned wave = ntt_wave_unit(device, options, plan.length, true);
    std::set<unsigned> anchors =
        ecm_stage1::build_wave_batch_anchors(grid.batch.first, cap, wave, exhaustive || grid.batch_explicit);
    ecm_log_accent(EcmLogAccent::Subtitle, "pm1_stage1_plan: p=%u B1=%llu length=%u capacity=%u wave=%u\n", p,
                   (unsigned long long)b1, plan.length, cap, wave);
    if (anchors.empty())
        return false;
    // Keep this search's cache independent of the peak retained on disk
    // for a different reference workload with the same execution plan.
    db.pm1_stage1.erase(std::remove_if(db.pm1_stage1.begin(), db.pm1_stage1.end(),
                                       [&](const Fields& row) {
                                           return pt::optional_uint(row, "pm1_type", 1) == base.type_pm1 &&
                                                  uint(row, "length") == plan.length &&
                                                  (uint(row, "b1") != b1 || uint(row, "reference_bits") != p ||
                                                   uint(row, "peak_bytes") > device.budget);
                                       }),
                        db.pm1_stage1.end());
    enum class Round { Graph, Coarse, Fine, Recheck };
    unsigned last_batch = 0, measured_count = 0, reused_count = 0;
    Round last_round = Round::Graph;
    std::map<unsigned, Score> fine_scores;
    std::map<unsigned, Stage1NttOptions> cached_fine;
    std::ostringstream search;
    const bool fixed_layout = base.profile || base.tile || base.outer_max || base.window >= 0 ||
                              base.warp_tail >= 0 || base.bpw || !base.tight_weighted_bound;
    search << (fixed_layout ? "pm1-fixed/1/" : "pm1-layout-1/") << base.profile << '/' << base.tile << '/'
           << base.outer_max << '/' << base.window << '/' << base.warp_tail << '/' << base.bpw << '/'
           << base.tight_weighted_bound;
    const auto scope = search.str();
    const auto enough = [&](const Fields& row, unsigned phase, unsigned repeats) {
        if (phase == 2 && uint(row, "sample_phase") != 2)
            return false;
        const auto coverage = pt::group_coverage(row);
        return std::any_of(coverage.begin(), coverage.end(), [&](const auto& tested) {
            return tested.first.first == phase && tested.first.second >= repeats && tested.second >= grid.group_ms;
        });
    };
    const auto sample = [&](unsigned batch, const Stage1NttOptions& candidate, Round round) -> Score {
        if (ecm_stage1_stop_requested() || (deadline && now_s() >= deadline))
            throw TimeLimit{};
        const unsigned phase = (round == Round::Graph || round == Round::Coarse) ? 1 : 2;
        const unsigned repeats = phase == 1 ? grid.coarse_repeats : grid.fine_repeats;
        Plan expected;
        const auto lane = pm1_probe_lane(device.index, p, candidate, expected, {});
        if (round != Round::Recheck)
            for (const auto& row : db.pm1_stage1) {
                if (pt::optional_uint(row, "pm1_type", 1) != base.type_pm1 || uint(row, "condition") != id ||
                    uint(row, "batch") != batch || uint(row, "max_exp") != expected.max_exp ||
                    uint(row, "ntt_memory_bytes") != batch * lane.owned_bytes ||
                    uint(row, "peak_bytes") > device.budget || !same_dispatch(row, expected, true))
                    continue;
                if (!enough(row, phase, repeats))
                    continue;
                ++reused_count;
                if (round == Round::Fine)
                    cached_fine.emplace(batch, candidate);
                return {batch, expected, real(row, "iter_per_s")};
            }
        if (batch != last_batch || round != last_round) {
            const char* label = round == Round::Graph    ? "graph"
                                : round == Round::Coarse ? "coarse"
                                : round == Round::Fine   ? "fine"
                                                         : "recheck";
            ecm_log_accent(EcmLogAccent::Subtitle, "pm1_stage1_round: length=%u batch=%u phase=%s\n", plan.length,
                           batch, label);
            table_header(task.execution.ntt_diagnostics);
            last_batch = batch;
            last_round = round;
        }
        const auto measure = [&] {
            return measure_pm1(device, p, candidate, batch, repeats, grid.group_ms, bits);
        };
        auto m = measure();
        if (phase == 2)
            measured_count += ecm_stage1::stabilize_ntt_sample(
                m, batch, base.batch_policy, {repeats, pt::deviation(m.ms) / m.group_ms()}, measure,
                [](const Measurement& run) { return run.throughput() * run.steps; },
                [&] { return ecm_stage1_stop_requested() || (deadline && now_s() >= deadline); });
        if (round == Round::Fine)
            cached_fine.erase(batch);
        ++measured_count;
        print_measurement(m, task.execution.ntt_diagnostics, "");
        const double rate = m.throughput() * m.steps;
        auto row = encode_measurement(m, m.steps);
        row.erase("naf_memory_bytes");
        row["condition"] = std::to_string(id);
        if (base.type_pm1 == 0)
            row["pm1_type"] = "0";
        row["reference_bits"] = std::to_string(p);
        row["b1"] = std::to_string(b1);
        row["sample_phase"] = std::to_string(phase);
        row["sample_target_ms"] = std::to_string(grid.group_ms);
        row["timed_steps"] = std::to_string(m.steps);
        row["median_ms"] = pt::numeric(m.time());
        row["stddev_seconds"] = pt::numeric(pt::deviation(m.ms) / 1000);
        double previous = 0;
        const auto& local = db.update_pm1(std::move(row), &previous);
        if (previous > 0 && round == Round::Recheck) {
            const bool accepted =
                rate == real(local, "iter_per_s") && uint(local, "peak_bytes") == std::max(m.owned, m.observed);
            const char* status = accepted ? (rate > previous ? "updated" : "retained") : "kept";
            ecm_log_accent(accepted ? EcmLogAccent::Improved : EcmLogAccent::Retained,
                           "pm1_stage1_recheck: length=%u batch=%u %.9g vs %.9g (old)  %s, status=%s\n",
                           plan.length, batch, rate, previous, throughput_change(rate, previous).c_str(), status);
        }
        return {batch, m.plan, round == Round::Fine ? real(local, "iter_per_s") : rate};
    };
    const auto fits = [&](const auto& run) {
        try {
            run();
            return true;
        } catch (const BudgetError&) {
            return false;
        } catch (const std::runtime_error& error) {
            if (std::string_view(error.what()) != cudaGetErrorString(cudaErrorMemoryAllocation))
                throw;
            return false;
        }
    };
    const auto probe_batch = *anchors.begin();
    const bool auto_graph = base.window < 0;
    const bool rescan_graph = auto_graph && plan.length >= pm1_grouped_graph_min_length;
    const bool scan_tile = !base.profile && ((!base.tile && plan.tile >= 5) ||
                                             (!base.outer_max && tile_log(plan.length) > plan.tile));
    for (const auto& row : db.pm1_stage1) {
        const auto batch = unsigned(uint(row, "batch"));
        if (pt::optional_uint(row, "pm1_type", 1) != base.type_pm1 || uint(row, "condition") != id ||
            uint(row, "length") != plan.length || batch < probe_batch || batch > cap ||
            uint(row, "graph_bits") > pm1_max_graph_bits || !row.count("batch_scope") ||
            pt::text(row, "batch_scope") != scope || !enough(row, 2, grid.fine_repeats))
            continue;
        const auto cached = decode_plan(row, shape->value().shape, p, batch, base);
        if (!cached)
            continue;
        fits([&] {
            Plan actual;
            const auto lane = pm1_probe_lane(device.index, p, cached->options, actual, {});
            if (!same_dispatch(row, actual, true) || uint(row, "ntt_memory_bytes") != batch * lane.owned_bytes ||
                cached->rate <= rates[batch].rate)
                return;
            rates[batch] = {cached->rate, grid.fine_repeats};
            fine_scores.insert_or_assign(batch, Score{batch, actual, cached->rate});
            cached_fine.insert_or_assign(batch, cached->options);
        });
    }
    const bool restored =
        std::all_of(anchors.begin(), anchors.end(), [&](unsigned batch) { return fine_scores.count(batch) != 0; });
    if (restored) {
        options = cached_fine.at(probe_batch);
        reused_count = unsigned(fine_scores.size());
    } else {
        rates.clear();
        fine_scores.clear();
        cached_fine.clear();
    }
    if (!restored && auto_graph) {
        double best_rate = 0;
        for (const int window : {0, 1, 2, int(pm1_max_graph_bits)}) {
            auto candidate = options;
            candidate.window = window;
            fits([&] {
                const auto score = sample(probe_batch, candidate, Round::Graph);
                if (score.rate > best_rate) {
                    best_rate = score.rate;
                    options.window = window;
                }
            });
        }
        if (!best_rate)
            return false;
    }
    ecm_log_accent(EcmLogAccent::Report, "pm1_stage1_graph: length=%u batch=%u graph_bits=%d mode=%s\n",
                   plan.length, probe_batch, options.window,
                   restored     ? "cached"
                   : auto_graph ? "tuned"
                                : "fixed");
    const auto scan = [&](unsigned batch, bool explore_layout) {
        if (!fits([&] {
                auto best = options;
                if (const auto prior = fine_scores.find(batch); prior != fine_scores.end())
                    best = fixed_plan(options, prior->second.plan);
                double rate = explore_layout ? sample(batch, best, Round::Coarse).rate : 0;
                auto compare = [&](Stage1NttOptions other) {
                    const auto measured = sample(batch, other, Round::Coarse).rate;
                    if (measured > rate) {
                        rate = measured;
                        best = other;
                    }
                };
                if (explore_layout && !base.tile && !base.profile && plan.tile >= 5) {
                    auto alt = best;
                    const bool wide_cubic =
                        plan.length >= pm1_wide_cubic_min_length && ecm_stage1::stage1_ntt_radix3(plan.length);
                    alt.tile = best.tile && best.tile != plan.tile ? plan.tile : wide_cubic ? 12 : plan.tile - 2;
                    compare(alt);
                }
                if (explore_layout && !base.outer_max && !base.profile &&
                    tile_log(plan.length) > (best.tile ? best.tile : plan.tile)) {
                    auto alt = best;
                    alt.outer_max = (best.outer_max ? best.outer_max : plan.outer_max) == 2 ? 4 : 2;
                    compare(alt);
                }
                if (explore_layout && !fine_scores.count(batch) && ecm_stage1::stage1_ntt_radix5(plan.length)) {
                    using Layout = Stage1NttOptions::MixedLayout;
                    for (const auto layout : {Layout::Twiddle, Layout::Pfa, Layout::Coalesced}) {
                        if (layout == best.mixed_layout ||
                            (layout == Layout::Coalesced && best.mixed_layout == Layout::Automatic))
                            continue;
                        auto alt = best;
                        alt.mixed_layout = layout;
                        compare(alt);
                    }
                    if (p / plan.length >= radix5_limb_min_digit_bits) {
                        auto alt = best;
                        alt.fused_radix5_inverse = true;
                        compare(alt);
                    }
                }
                if (explore_layout && batch != probe_batch && rescan_graph) {
                    for (const int graph : {0, 1, 2, int(pm1_max_graph_bits)}) {
                        if (graph == best.window)
                            continue;
                        auto alt = best;
                        alt.window = graph;
                        compare(alt);
                    }
                }
                const auto fine = sample(batch, best, Round::Fine);
                if (fine.rate >= rates[batch].rate) {
                    rates[batch] = {fine.rate, grid.fine_repeats};
                    fine_scores.insert_or_assign(batch, fine);
                }
            }) &&
            !fine_scores.count(batch))
            failed.insert(batch);
    };
    auto fastest = [&] {
        return std::max_element(fine_scores.begin(), fine_scores.end(),
                                [](const auto& a, const auto& b) { return a.second.rate < b.second.rate; });
    };
    if (!restored) {
        double peak_anchor = 0;
        for (auto b : anchors) {
            scan(b, b == probe_batch);
            if (failed.count(b))
                break;
            if (b == probe_batch)
                options = fixed_plan(options, fine_scores.at(b).plan);
            const double rate = rates.count(b) ? rates.at(b).rate : 0;
            const bool aligned_stop = (wave <= 1) ? (b >= 32) : (b >= 2 * wave && b % wave == 0);
            if (!exhaustive && !grid.batch_explicit && aligned_stop && peak_anchor > 0 &&
                rate < peak_anchor * 0.90)
                break;
            if (wave <= 1 || b % wave == 0 || b < wave)
                peak_anchor = std::max(peak_anchor, rate);
        }
        if ((scan_tile || rescan_graph) && !fine_scores.empty() && fastest()->first != probe_batch)
            scan(fastest()->first, true);
    }
    if (rates.empty())
        return false;
    if (!exhaustive && !grid.batch_explicit) {
        ecm_stage1::NttBatchSearch search(wave);
        while (const auto batch = search.next(batch_rates(rates), base))
            scan(batch, false);
    }
    const auto percent = grid.find_percent ? grid.find_percent : base.batch_target_percent;
    if (grid.find_percent) {
        unsigned high = recommended_batch(rates, percent), low = grid.batch.first;
        while (low < high) {
            const unsigned mid = low + (high - low) / 2;
            if (!rates.count(mid) && !failed.count(mid))
                scan(mid, false);
            if (!failed.count(mid) && recommended_batch(rates, percent) <= mid)
                high = mid;
            else
                low = mid + 1;
        }
    }
    auto best = fastest();
    while (restored && best != fine_scores.end() && cached_fine.count(best->first)) {
        const unsigned batch = best->first;
        if (fits([&] {
                const auto check = sample(batch, cached_fine.at(batch), Round::Recheck);
                if (check.rate > best->second.rate)
                    best->second = check;
                rates[batch].rate = best->second.rate;
            }))
            break;
        rates.erase(batch);
        fine_scores.erase(best);
        best = fastest();
    }
    if (best == fine_scores.end())
        return false;
    if (!base.tune_file.empty()) {
        const auto path = std::filesystem::path(base.tune_file);
        ecm_io::TuneFileWriter writer(path);
        auto latest = load_profile(path, &writer);
        const auto condition = std::to_string(latest.condition(identity));
        for (const auto& [batch, score] : fine_scores) {
            const auto winner = std::find_if(db.pm1_stage1.begin(), db.pm1_stage1.end(), [&](const Fields& row) {
                return pt::optional_uint(row, "pm1_type", 1) == base.type_pm1 && uint(row, "condition") == id &&
                       uint(row, "batch") == batch && uint(row, "b1") == b1 && uint(row, "reference_bits") == p &&
                       pt::tested_fine(row) && real(row, "iter_per_s") == score.rate &&
                       same_dispatch(row, score.plan, true);
            });
            if (winner == db.pm1_stage1.end())
                continue;
            auto row = *winner;
            row["condition"] = condition;
            row["batch_scope"] = pt::quoted(scope);
            latest.update_pm1(std::move(row));
        }
        writer.write(latest.production_bytes(true));
    }
    const auto selected = recommended_batch(rates, percent);
    ecm_log_accent(EcmLogAccent::Report,
                   "pm1_stage1_length_done: p=%u length=%u phase=fine batch=%u graph=%u iter_per_s=%.9g\n", p,
                   plan.length, best->first, best->second.plan.window, best->second.rate);
    std::map<BatchRole, Score> roles{
        {Capacity, fine_scores.rbegin()->second}, {Fastest, best->second}, {Economical, fine_scores.at(selected)}};
    if (fine_scores.count(1))
        roles.emplace(Single, fine_scores.at(1));
    report_batch_rows(roles, percent, "", task.execution.ntt_diagnostics);
    auto settings = base;
    settings.batch_target_percent = percent;
    auto measured_rates = batch_rates(rates);
    for (const auto& row : db.pm1_stage1) {
        const auto batch = unsigned(uint(row, "batch"));
        if (!fine_scores.count(batch) || real(row, "iter_per_s") != fine_scores.at(batch).rate ||
            !same_dispatch(row, fine_scores.at(batch).plan, true) || uint(row, "condition") != id)
            continue;
        measured_rates.timings[batch] = {
            unsigned(uint(row, "repeats")),
            row.count("stddev_seconds") ? real(row, "stddev_seconds") * 1000 / real(row, "median_ms") : -1};
    }
    report_batch_policy(p, 0, measured_rates, settings);
    ecm_log_accent(EcmLogAccent::Report, "pm1_stage1_tune: length=%u target=%u%% batch=%u measured=%u reused=%u\n",
                   plan.length, percent, selected, measured_count, reused_count);
    ecm_ts_fprintf(stdout, "============================================================\n");
    return true;
}

struct Pm1ScreenCandidate {
    Stage1NttOptions options;
    std::optional<TuneSize> local;
    double rate = 0;
};

// PRPLL
static bool tune_pm1_prpll(const Device& device, unsigned p, uint64_t b1, const ecm_stage1::NttTuneGrid& grid,
                           double deadline, Pm1Sample& bits, const Pm1ScreenCandidate& screen, bool diagnostics,
                           bool exhaustive) {
    using ecm_stage2::tune::uint;
    constexpr auto batch_benchmark = "prpll-native-batch-v1";
    const auto& configured = screen.options;
    auto anchor = configured;
    std::map<unsigned, PrpllRecipe> recipes;
    if (!grid.force && !configured.tune_file.empty()) {
        const auto db = load_profile(configured.tune_file);
        for (const auto& row : db.pm1_stage1) {
            if (pt::optional_uint(row, "pm1_type", 1) != configured.type_pm1 || uint(row, "reference_bits") != p ||
                uint(row, "length") != configured.length || uint(row, "b1") != b1 ||
                (configured.window >= 0 && uint(row, "graph_bits") != unsigned(configured.window)))
                continue;
            const auto& condition = db.conditions.at(uint(row, "condition"));
            const auto benchmark = row.count("benchmark_kind") ? pt::text(row, "benchmark_kind") : "";
            if (!pt::device_matches(condition, device.uuid) ||
                (benchmark != batch_benchmark && benchmark != prpll_use_benchmark))
                continue;
            const auto fft = pt::text(row, "fft");
            if (!prpll_recipe_accepts(configured.type_pm1, p, fft, configured.bpw))
                continue;
            const auto batch = unsigned(uint(row, "batch"));
            recipes.emplace(batch, PrpllRecipe{fft, row.count("prpll_uses") ? pt::text(row, "prpll_uses") : ""});
        }
    }
    const bool reuse = !recipes.empty();
    if (reuse)
        ecm_log_accent(EcmLogAccent::Subtitle, "pm1_stage1_prpll_recheck: p=%u type=%u recipes=%zu b1=%llu\n", p,
                       anchor.type_pm1, recipes.size(), static_cast<unsigned long long>(b1));
    // Rechecks may mix memory footprints. measure_pm1 checks the actual
    // plan against the budget before launching any lanes.
    auto cap = std::min(configured.max_batch, grid.batch.last);
    if (!reuse) {
        const auto initial = pm1_prpll_plan(device.index, p, anchor);
        cap = unsigned(std::min<size_t>(cap, device.budget / initial.buffer_bytes));
    }

    struct Sample {
        Stage1NttOptions options;
        Measurement measurement;

        double rate() const { return prpll_use_timing(measurement).rate; }
    };

    std::map<unsigned, Sample> samples;
    const auto sample = [&](unsigned batch, const Stage1NttOptions& candidate,
                            bool report_runtime) -> std::optional<PrpllUseTiming> {
        check_tune_deadline(deadline);
        try {
            const auto measure = [&] {
                return measure_pm1(device, p, candidate, batch, grid.fine_repeats, grid.group_ms, bits);
            };
            auto measurement = measure();
            ecm_stage1::stabilize_ntt_sample(
                measurement, batch, configured.batch_policy,
                {grid.fine_repeats, pt::deviation(measurement.ms) / measurement.group_ms()}, measure,
                [](const Measurement& run) { return prpll_use_timing(run).rate; },
                [&] { return ecm_stage1_stop_requested() || (deadline && now_s() >= deadline); });
            const auto timing = prpll_use_timing(measurement);
            if (report_runtime)
                ecm_ts_fprintf(stdout, "  Batch %u Graph %d L2 %u %12.3f iter/s %9.3f ms\n", batch,
                               candidate.window, unsigned(candidate.prpll_l2), timing.rate, timing.ms);
            if (diagnostics)
                print_measurement(measurement, true, "");
            const auto old = samples.find(batch);
            if (old == samples.end() || timing.rate > old->second.rate())
                samples.insert_or_assign(batch, Sample{candidate, std::move(measurement)});
            return timing;
        } catch (const std::exception& error) {
            ecm_ts_fprintf(stderr,
                           "pm1_stage1_prpll_skip: p=%u type=%u fft=%s batch=%u graph=%d l2=%u use=\"%s\" (%s)\n",
                           p, candidate.type_pm1, candidate.prpll_fft.c_str(), batch, candidate.window,
                           unsigned(candidate.prpll_l2), candidate.prpll_uses.c_str(), error.what());
            return {};
        }
    };
    const auto scan_runtime = [&](unsigned batch, const Stage1NttOptions& recipe, bool final) {
        ecm_log_accent(EcmLogAccent::Subtitle,
                       "pm1_stage1_prpll_graph_scan: p=%u type=%u fft=%s batch=%u phase=%s use=\"%s\"\n", p,
                       recipe.type_pm1, recipe.prpll_fft.c_str(), batch, final ? "final" : "initial",
                       recipe.prpll_uses.c_str());
        const auto windows = configured.window >= 0 ? std::vector<int>{configured.window}
                                                    : std::vector<int>{0, 1, 2, int(pm1_max_graph_bits)};
        for (const int window : windows) {
            for (const bool l2 : {false, true}) {
                if ((!window && l2) || (final && window == recipe.window && l2 == recipe.prpll_l2))
                    continue;
                auto candidate = recipe;
                candidate.window = window;
                candidate.prpll_l2 = l2;
                sample(batch, candidate, true);
            }
        }
    };
    const auto percent = grid.find_percent ? grid.find_percent : configured.batch_target_percent;
    auto settings = configured;
    settings.batch_target_percent = percent;
    const auto measured_rates = [&] {
        NttBatchRates rates;
        for (const auto& [batch, entry] : samples)
            rates.add(batch, entry.rate(),
                      {unsigned(entry.measurement.ms.size()),
                       pt::deviation(entry.measurement.ms) / entry.measurement.group_ms()});
        return rates;
    };
    const auto choose = [&] {
        const auto choice = choose_ntt_batch(measured_rates(), settings);
        return choice.rate ? choice.batch : samples.begin()->first;
    };

    const bool every_batch = grid.batch_explicit || exhaustive;
    double peak = 0;
    // Include the intermediate widths around the Ada saturation point before
    // expanding to larger batches. Explicit ranges are always measured in full.
    for (unsigned batch = grid.batch.first; batch <= cap;) {
        if (reuse) {
            // Preserve each batch's own FFT and compiled options. Only missing
            // batches borrow the closest recipe, preferring the smaller on ties.
            auto source = recipes.lower_bound(batch);
            if (source == recipes.end() ||
                (source != recipes.begin() && batch - std::prev(source)->first <= source->first - batch))
                --source;
            auto candidate = configured;
            candidate.prpll_fft = source->second.fft;
            candidate.prpll_uses = source->second.uses;
            ecm_ts_fprintf(stdout, "pm1_stage1_recipe: batch=%u source_batch=%u\n", batch, source->first);
            scan_runtime(batch, candidate, false);
            if (!samples.count(batch) &&
                (candidate.prpll_fft != configured.prpll_fft || candidate.prpll_uses != configured.prpll_uses))
                scan_runtime(batch, configured, false);
        } else
            scan_runtime(batch, anchor, false);
        const auto measured = samples.find(batch);
        if (measured == samples.end()) {
            if (!every_batch)
                break;
        } else {
            const auto rate = measured->second.rate();
            if (!every_batch && batch >= 4 && rate < peak * .95)
                break;
            peak = std::max(peak, rate);
        }
        if (batch == cap)
            break;
        const bool dense = every_batch || batch < 4 || (configured.type_pm1 == prpll_323161 && batch < 6);
        const unsigned next = dense ? batch + 1 : batch < 8 ? batch + 2 : batch * 2;
        batch = std::min(cap, next);
    }
    if (samples.empty())
        return false;

    if (!reuse) {
        const auto batch = choose();
        const auto tune_uses = [&] {
            const auto runtime = samples.at(batch).options;
            tune_prpll_uses(
                device, p, deadline, runtime, PrpllPlanKind::Pm1,
                [&] {
                    const auto& current = samples.at(batch);
                    return std::pair{current.options.prpll_uses, prpll_use_timing(current.measurement)};
                },
                [&](std::string uses) {
                    auto candidate = runtime;
                    candidate.prpll_uses = std::move(uses);
                    return sample(batch, candidate, false);
                });
            const auto winner = samples.at(batch).options;
            scan_runtime(batch, winner, true);
        };
        const int fused_min = configured.type_pm1 == prpll_323161 ? 1 : 2;
        const bool started_fused = samples.at(batch).options.window >= fused_min;
        tune_uses();
        if (!started_fused && samples.at(batch).options.window >= fused_min)
            tune_uses();
        const auto settled = samples.at(batch).options;
        if (settled.prpll_uses != anchor.prpll_uses) {
            for (const auto& [other, entry] : samples)
                if (other != batch)
                    scan_runtime(other, settled, false);
        }
        anchor = settled;
    }

    if (!every_batch) {
        ecm_stage1::NttBatchSearch search;
        while (const auto batch = search.next(measured_rates(), settings))
            scan_runtime(batch, anchor, false);
    }
    if (grid.find_percent && !every_batch) {
        auto target_settings = settings;
        target_settings.batch_policy = {};
        unsigned lower = grid.batch.first, upper = choose_ntt_batch(measured_rates(), target_settings).batch;
        while (lower < upper) {
            const unsigned middle = lower + (upper - lower) / 2;
            if (!samples.count(middle))
                scan_runtime(middle, anchor, false);
            if (samples.count(middle) && choose_ntt_batch(measured_rates(), target_settings).batch <= middle)
                upper = middle;
            else
                lower = middle + 1;
        }
    }
    if (!configured.tune_file.empty()) {
        const auto path = std::filesystem::path(configured.tune_file);
        ecm_io::TuneFileWriter writer(path);
        auto db = load_profile(path, &writer);
        const auto id = db.condition({{"uuid_hex", pt::quoted(device.uuid)}});
        for (const auto& [batch, entry] : samples) {
            const auto& options = entry.options;
            const auto& measurement = entry.measurement;
            const auto plan = pm1_prpll_plan(device.index, p, options);
            Fields row{{"condition", std::to_string(id)},
                       {"pm1_type", std::to_string(options.type_pm1)},
                       {"ntt_type", pt::quoted(pt::weighted_ntt_type)},
                       {"length", std::to_string(plan.length)},
                       {"max_exp", std::to_string(plan.max_exp)},
                       {"reference_bits", std::to_string(p)},
                       {"batch", std::to_string(batch)},
                       {"b1", std::to_string(b1)},
                       {"prpll_build_kernel", pt::quoted(plan.id)},
                       {"graph_bits", std::to_string(measurement.plan.window)},
                       {"l2_persist", options.prpll_l2 ? "1" : "0"},
                       {"iter_per_s", pt::numeric(entry.rate())},
                       {"peak_bytes", std::to_string(std::max(measurement.owned, measurement.observed))},
                       {"ntt_memory_bytes", std::to_string(measurement.owned)},
                       {"timed_steps", std::to_string(measurement.steps)},
                       {"median_ms", pt::numeric(measurement.time())},
                       {"sample_target_ms", std::to_string(grid.group_ms)},
                       {"repeats", std::to_string(measurement.ms.size())},
                       {"fft", pt::quoted(plan.fft)},
                       {"prpll_uses", pt::quoted(plan.uses)},
                       {"benchmark_kind", pt::quoted(batch_benchmark)}};
            pt::stamp_provenance(row);
            db.update_pm1(std::move(row));
        }
        writer.write(db.production_bytes(true));
    }
    report_batch_policy(p, 0, measured_rates(), settings);
    const auto batch = choose();
    const auto& entry = samples.at(batch);
    const auto& options = entry.options;
    const auto selected = pm1_prpll_plan(device.index, p, options);
    ecm_log_accent(
        EcmLogAccent::Report,
        "pm1_stage1_length_done: p=%u length=%u phase=fine batch=%u graph=%u iter_per_s=%.9g type=%u plan=%s l2=%u fft=%s use=\"%s\"\n",
        p, selected.length, batch, entry.measurement.plan.window, entry.rate(), options.type_pm1,
        selected.id.c_str(), unsigned(options.prpll_l2), selected.fft.c_str(), selected.uses.c_str());
    return true;
}

// CRT
static bool tune_pm1_crt(const Device& device, unsigned p, uint64_t b1, const ecm_stage1::NttTuneGrid& grid,
                         double deadline, Pm1Sample& bits, const Pm1ScreenCandidate& screen, bool diagnostics,
                         bool exhaustive) {
    using ecm_stage2::tune::uint;
    using ecm_stage2::tune::real;
    const auto base = screen.options;
    const unsigned type = base.type_pm1;
    const bool crt32 = is_pm1_crt32_type(type);
    Plan plan;
    const auto dry =
        crt32 ? pm1_crt32_probe(device.index, p, base, plan, {}) : pm1_crt_probe(device.index, p, base, plan, {});
    const unsigned cap =
        unsigned(std::min<size_t>({base.max_batch, grid.batch.last,
                                   dry.owned_bytes ? device.budget / dry.owned_bytes : size_t(base.max_batch)}));
    std::map<unsigned, BatchRate> rates;
    std::map<unsigned, Score> fine_scores;
    std::set<unsigned> failed;
    const unsigned wave = ntt_wave_unit(device, base, plan.length, true);
    std::set<unsigned> anchors =
        ecm_stage1::build_wave_batch_anchors(grid.batch.first, cap, wave, exhaustive || grid.batch_explicit);
    ecm_log_accent(EcmLogAccent::Subtitle, "pm1_stage1_plan: p=%u B1=%llu type=%u length=%u capacity=%u wave=%u\n",
                   p, (unsigned long long)b1, type, plan.length, cap, wave);
    if (anchors.empty())
        return false;

    auto db = grid.force ? pt::Profile{} : load_profile(base.tune_file);
    const auto identity = Fields{{"uuid_hex", pt::quoted(device.uuid)}};
    const auto id = db.condition(identity);
    unsigned measured_count = 0;

    auto options = base;
    const auto sample = [&](unsigned batch, const Stage1NttOptions& candidate, unsigned phase) -> Score {
        check_tune_deadline(deadline);
        const unsigned repeats = phase == 1 ? grid.coarse_repeats : grid.fine_repeats;
        const char* label = phase == 1 ? "coarse" : "fine";
        ecm_log_accent(EcmLogAccent::Subtitle, "pm1_stage1_round: length=%u batch=%u phase=%s\n", plan.length,
                       batch, label);
        table_header(diagnostics);
        const auto measure = [&] {
            return measure_pm1(device, p, candidate, batch, repeats, grid.group_ms, bits);
        };
        auto m = measure();
        if (phase == 2)
            measured_count += ecm_stage1::stabilize_ntt_sample(
                m, batch, base.batch_policy, {repeats, pt::deviation(m.ms) / m.group_ms()}, measure,
                [](const Measurement& run) { return run.throughput() * run.steps; },
                [&] { return ecm_stage1_stop_requested() || (deadline && now_s() >= deadline); });
        ++measured_count;
        print_measurement(m, diagnostics, "");
        const double rate = m.throughput() * m.steps;
        auto row = encode_measurement(m, m.steps);
        row.erase("naf_memory_bytes");
        row["condition"] = std::to_string(id);
        row["pm1_type"] = std::to_string(type);
        row["ntt_type"] = pt::quoted(type == 20   ? pt::crt20_ntt_type
                                     : type == 21 ? pt::crt21_ntt_type
                                                  : pt::weighted_ntt_type);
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
        try {
            run();
            return true;
        } catch (const BudgetError&) {
            return false;
        } catch (const std::runtime_error& error) {
            if (std::string_view(error.what()) != cudaGetErrorString(cudaErrorMemoryAllocation))
                throw;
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
                if (s.rate > best_rate) {
                    best_rate = s.rate;
                    options.window = w;
                }
            });
        }
        if (!best_rate)
            return false;
    }
    const auto scan = [&](unsigned batch) {
        if (!fits([&] {
                const auto fine = sample(batch, options, 2);
                if (fine.rate >= rates[batch].rate) {
                    rates[batch] = {fine.rate, grid.fine_repeats};
                    fine_scores.insert_or_assign(batch, fine);
                }
            }) &&
            !fine_scores.count(batch))
            failed.insert(batch);
    };
    double peak_anchor = 0;
    for (auto b : anchors) {
        scan(b);
        if (failed.count(b))
            break;
        const double rate = rates.count(b) ? rates.at(b).rate : 0;
        const bool aligned_stop = (wave <= 1) ? (b >= 32) : (b >= 2 * wave && b % wave == 0);
        if (!exhaustive && !grid.batch_explicit && aligned_stop && peak_anchor > 0 && rate < peak_anchor * 0.90)
            break;
        if (wave <= 1 || b % wave == 0 || b < wave)
            peak_anchor = std::max(peak_anchor, rate);
    }
    if (rates.empty())
        return false;
    if (!exhaustive && !grid.batch_explicit) {
        ecm_stage1::NttBatchSearch search(wave);
        while (const auto batch = search.next(batch_rates(rates), base))
            scan(batch);
    }
    const auto percent = grid.find_percent ? grid.find_percent : base.batch_target_percent;
    if (grid.find_percent) {
        unsigned high = recommended_batch(rates, percent), low = grid.batch.first;
        while (low < high) {
            const unsigned mid = low + (high - low) / 2;
            if (!rates.count(mid) && !failed.count(mid))
                scan(mid);
            if (!failed.count(mid) && recommended_batch(rates, percent) <= mid)
                high = mid;
            else
                low = mid + 1;
        }
    }
    auto best = std::max_element(fine_scores.begin(), fine_scores.end(),
                                 [](const auto& a, const auto& b) { return a.second.rate < b.second.rate; });
    if (best == fine_scores.end())
        return false;
    if (!base.tune_file.empty()) {
        const auto path = std::filesystem::path(base.tune_file);
        ecm_io::TuneFileWriter writer(path);
        auto latest = load_profile(path, &writer);
        const auto condition = std::to_string(latest.condition(identity));
        for (const auto& [batch, score] : fine_scores) {
            const auto winner = std::find_if(db.pm1_stage1.begin(), db.pm1_stage1.end(), [&](const Fields& row) {
                return pt::optional_uint(row, "pm1_type", 1) == type && uint(row, "condition") == id &&
                       uint(row, "batch") == batch && uint(row, "length") == plan.length &&
                       uint(row, "b1") == b1 && uint(row, "reference_bits") == p &&
                       pt::optional_uint(row, "sample_phase", 2) == 2 && real(row, "iter_per_s") == score.rate;
            });
            if (winner == db.pm1_stage1.end())
                continue;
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
    std::map<BatchRole, Score> roles{
        {Capacity, fine_scores.rbegin()->second}, {Fastest, best->second}, {Economical, fine_scores.at(selected)}};
    if (fine_scores.count(1))
        roles.emplace(Single, fine_scores.at(1));
    report_batch_rows(roles, percent, "", diagnostics);
    auto settings = base;
    settings.batch_target_percent = percent;
    report_batch_policy(p, 0, batch_rates(rates), settings);
    ecm_log_accent(EcmLogAccent::Report,
                   "pm1_stage1_tune: type=%u length=%u target=%u%% batch=%u measured=%u reused=0\n", type,
                   plan.length, percent, selected, measured_count);
    ecm_ts_fprintf(stdout, "============================================================\n");
    return true;
}

// P-1 search entry
int tune_pm1(const ecm_stage1::Stage1Options& task, uint64_t b1, const ecm_stage1::NttTuneGrid& grid,
             bool exhaustive, unsigned seconds) {
    if (grid.naf.first)
        throw std::invalid_argument("P-1 tune has no NAF window");
    auto base = pm1_options(task.execution.ntt);
    if (grid.prpll_type)
        base.type_pm1 = grid.prpll_type;
    const auto accepts_type = [&](unsigned t) {
        if (!grid.types.empty())
            return grid.accepts_type(t);
        if (grid.prpll_type)
            return grid.prpll_type == t;
        return true;
    };
    const bool prpll_only =
        (!grid.types.empty() && std::all_of(grid.types.begin(), grid.types.end(), is_prpll_type)) ||
        (grid.types.empty() && is_prpll_type(base.type_pm1));
    if (grid.batch.first > base.max_batch)
        throw std::invalid_argument(
            "requested batch exceeds the effective P-1 limit (ntt_max_batch_pm1 or ntt_max_batch)");
    const auto device = device_info(task.execution.device_index, base.memory_mib);
    const auto deadline = seconds ? now_s() + seconds : 0;
    ecm_edwards::Integer lcm;
    if (!ecm_build_lcm_exponent(lcm.v, b1, 1))
        throw std::runtime_error("cannot build P-1 tuning exponent");

    // Compare speeds only with the same exponent and B1. Each type/length
    // has a default candidate and, for PRPLL, possibly alternate FFT shapes.
    using Group = std::vector<Pm1ScreenCandidate>;
    using Groups = std::map<std::pair<unsigned, unsigned>, Group>;
    std::map<unsigned, Groups> workloads;
    std::map<unsigned, unsigned> reference_lengths;
    if (grid.exp.first) {
        workloads[grid.exp.first];
        workloads[grid.exp.last];
    }
    auto native = base;
    native.type_pm1 = base.type_pm1 == 0 ? 0 : 1;
    native = pm1_options(native);
    if (!prpll_only && (accepts_type(0) || accepts_type(1)) &&
        (!grid.exp.first || grid.exp.first != grid.exp.last)) {
        for (const auto& reference : plan_tune_lengths(native, grid, true)) {
            if (!grid.exp.contains(reference.reference_bits))
                continue;
            workloads[reference.reference_bits];
            for (const auto& shape : reference.shapes)
                if (shape) {
                    reference_lengths[reference.reference_bits] = shape->shape.length;
                    break;
                }
        }
    }
    if (!prpll_only && (accepts_type(20) || accepts_type(21)) &&
        (!grid.exp.first || grid.exp.first != grid.exp.last)) {
        for (const unsigned crt_type : {20u, 21u}) {
            if (!accepts_type(crt_type))
                continue;
            for (const unsigned len : pm1_crt32_lengths) {
                if ((base.length && base.length != len) || !grid.length.contains(len))
                    continue;
                const unsigned max_e = pm1_crt32_max_exp(crt_type, len, base.bpw);
                if (!max_e)
                    continue;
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
                if ((base.length && base.length != len) || !grid.length.contains(len))
                    continue;
                const unsigned max_e = pm1_crt_max_exp(len, base.bpw);
                if (max_e >= 128 && grid.exp.contains(max_e))
                    workloads[max_e];
            }
        }
    }
    if (!grid.exp.first && (accepts_type(prpll_3161) || accepts_type(prpll_323161))) {
        for (unsigned units : ecm_stage1::prpll_units) {
            const auto length = ecm_stage1::prpll_min_length * units;
            if (!grid.length.contains(length) || (base.length && base.length != length))
                continue;
            const auto same_length = [&](const auto& reference) { return reference.second == length; };
            if (std::any_of(reference_lengths.begin(), reference_lengths.end(), same_length))
                continue;
            // Use a mixed-width PRPLL workload near 22 bits per word.
            workloads[ecm_stage1::prpll_sample(length)];
        }
    }

    bool found = false;
    for (auto& [p, groups] : workloads) {
        check_tune_deadline(deadline);
        auto bits = pm1_sample_bits(lcm.v, p);
        if (!prpll_only && p <= ecm_stage1::pm1_ntt_max_exponent)
            for (const unsigned type : {0u, 1u}) {
                if (!accepts_type(type))
                    continue;
                auto options = base;
                options.type_pm1 = type;
                options = pm1_options(options);
                if (!options.length && !grid.exp.first) {
                    if (const auto it = reference_lengths.find(p); it != reference_lengths.end())
                        options.length = it->second;
                }
                const auto shape = make_candidate(p, options, true, WeightedBound::Pm1);
                if (!shape || !grid.length.contains(shape->shape.length))
                    continue;
                const auto length = shape->shape.length;
                TuneSize local{ecm_stage1::ntt_max_exp(length, type == 1, true, true), p, {}};
                local.shapes[candidate_mode(type == 1, length)] = shape;
                groups[{type, length}].push_back({shape->options, std::move(local)});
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

        if (!prpll_only)
            for (const unsigned crt_type : {20u, 21u}) {
                if (!accepts_type(crt_type))
                    continue;
                auto options = task.execution.ntt;
                options.type_pm1 = crt_type;
                options.max_batch = options.pm1_batch_limit();
                const auto lengths = pm1_crt32_supported_lengths(device.index, crt_type, p, options);
                for (const unsigned length : lengths) {
                    if (!grid.length.contains(length))
                        continue;
                    auto cand = options;
                    cand.length = length;
                    groups[{crt_type, length}].push_back({std::move(cand), {}});
                    if (!base.length && !grid.length.first)
                        break;
                }
            }

        for (const unsigned type : {prpll_3161, prpll_323161}) {
            if (!accepts_type(type))
                continue;
            if (prpll_only && grid.prpll_type && type != grid.prpll_type)
                continue;
            std::set<unsigned> lengths;
            for (const auto& recipe : prpll_recipes(type, p, base.length, base.bpw)) {
                const auto length = prpll_recipe_length(recipe.fft);
                if (!grid.length.contains(length))
                    continue;
                if (!base.length && !grid.length.first && lengths.size() >= 2 && !lengths.count(length))
                    break;
                lengths.insert(length);
                auto options = base;
                options.type_pm1 = type;
                options.length = length;
                options.prpll_fft = recipe.fft;
                options.prpll_uses = recipe.uses;
                groups[{type, length}].push_back({std::move(options), {}});
            }
        }

        const auto screen_batch_for = [&](const Stage1NttOptions& opts) -> unsigned {
            if (grid.batch_explicit)
                return grid.batch.first;
            unsigned target = 8u;
            if (is_pm1_crt32_type(opts.type_pm1)) {
                target = std::max(8u, pm1_crt32_wave_unit(device.index));
            } else if (is_prpll_type(opts.type_pm1)) {
                target = 4u;
            } else {
                const unsigned wave = ntt_wave_unit(device, opts, opts.length, true);
                if (wave > 1)
                    target = std::max(8u, wave);
            }
            const unsigned lim = opts.max_batch ? opts.max_batch : base.max_batch;
            return std::min({lim, grid.batch.last, std::max(grid.batch.first, target)});
        };
        const auto screen = [&](Pm1ScreenCandidate& item, const char* phase) {
            check_tune_deadline(deadline);
            auto options = item.options;
            if (options.window < 0 && !is_pm1_crt32_type(options.type_pm1))
                options.window = int(pm1_default_window(options.length));
            try {
                unsigned try_batch = screen_batch_for(options);
                Measurement measured;
                try {
                    measured =
                        measure_pm1(device, p, options, try_batch, grid.coarse_repeats, grid.group_ms, bits);
                } catch (const BudgetError&) {
                    if (try_batch == grid.batch.first)
                        throw;
                    try_batch = grid.batch.first;
                    measured =
                        measure_pm1(device, p, options, try_batch, grid.coarse_repeats, grid.group_ms, bits);
                }
                item.rate = measured.throughput() * measured.steps;
                ecm_log_accent(
                    EcmLogAccent::Subtitle,
                    "pm1_stage1_screen: p=%u type=%u length=%u batch=%u phase=%s fft=%s plan=%s iter_per_s=%.9g actual_ms=%.3f target_ms=%u\n",
                    p, options.type_pm1, options.length, try_batch, phase,
                    options.prpll_fft.empty() ? "-" : options.prpll_fft.c_str(),
                    options.prpll_plan.empty() ? "-" : options.prpll_plan.c_str(), item.rate, measured.group_ms(),
                    grid.group_ms);
            } catch (const std::exception& error) {
                ecm_ts_fprintf(stderr, "pm1_stage1_screen_skip: p=%u type=%u length=%u plan=%s (%s)\n", p,
                               options.type_pm1, options.length, options.prpll_plan.c_str(), error.what());
            }
        };
        for (auto& [key, group] : groups)
            screen(group.front(), "default");
        std::vector<const Pm1ScreenCandidate*> ranked;
        for (auto& [key, group] : groups) {
            for (auto it = group.begin() + 1; it != group.end(); ++it)
                screen(*it, "fft");
            const auto best = std::max_element(group.begin(), group.end(),
                                               [](const auto& a, const auto& b) { return a.rate < b.rate; });
            if (best->rate > 0)
                ranked.push_back(&*best);
        }
        std::stable_sort(ranked.begin(), ranked.end(),
                         [](const auto* a, const auto* b) { return a->rate > b->rate; });
        const auto keep = !grid.types.empty()
                              ? ranked.size()
                              : std::min(ranked.size(), std::max<size_t>(2, (ranked.size() + 4) / 5));
        ecm_log_accent(EcmLogAccent::Report, "pm1_stage1_screen_done: p=%u eligible=%zu admitted=%zu\n", p,
                       ranked.size(), keep);
        ranked.resize(keep);
        for (const auto* winner : ranked) {
            if (winner->local) {
                auto scoped = task;
                scoped.execution.ntt = winner->options;
                found |= tune_pm1_local(scoped, b1, grid, exhaustive, deadline, device, lcm.v, *winner->local);
            } else if (is_pm1_crt32_type(winner->options.type_pm1) ||
                       winner->options.type_pm1 == pm1_goldilocks_m61) {
                found |= tune_pm1_crt(device, p, b1, grid, deadline, bits, *winner, task.execution.ntt_diagnostics,
                                      exhaustive);
            } else {
                found |= tune_pm1_prpll(device, p, b1, grid, deadline, bits, *winner,
                                        task.execution.ntt_diagnostics, exhaustive);
            }
        }
    }
    if (!found)
        throw BudgetError("no P-1 NTT length or batch fits the grid and memory budget");
    return 0;
}

} // namespace ecm_mersenne_ntt::tuning
