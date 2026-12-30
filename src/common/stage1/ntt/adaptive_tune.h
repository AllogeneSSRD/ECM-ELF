#pragma once

#include "batch_policy.h"
#include <algorithm>
#include <array>
#include <iterator>
#include <numeric>
#include <set>
#include <utility>

namespace ecm_stage1 {

// Compute the batch quantization unit (lanes per full GPU wave) for kernels
// whose per-lane grid size is smaller than the device's full-wave capacity.
// Returns 1 when a single lane already saturates a full wave.
inline unsigned wave_batch_unit(unsigned sm_count, unsigned blocks_per_sm, unsigned blocks_per_lane) {
    if (!sm_count || !blocks_per_lane) return 1;
    const unsigned wave_blocks = sm_count * std::max(1u, blocks_per_sm);
    if (blocks_per_lane >= wave_blocks) return 1;
    return std::max(1u, wave_blocks / std::gcd(wave_blocks, blocks_per_lane));
}

// Snap a batch count down to the previous full wave multiple when the trailing
// partial wave fills less than min_tail_fill of a wave (e.g. 25 on a 24-SM GPU
// drops sharply vs 24). Counts <= wave_unit are never snapped down.
inline unsigned snap_batch_to_wave(unsigned count, unsigned wave_unit, double min_tail_fill = 0.75) {
    if (wave_unit <= 1 || count <= wave_unit) return count;
    const unsigned rem = count % wave_unit;
    if (!rem || double(rem) / double(wave_unit) >= min_tail_fill) return count;
    return count - rem;
}

// Build batch tune anchors that hit GPU wave peaks (k * wave_unit) instead of
// landing in power-of-two tail-wave troughs (e.g. 32/64/128 on 24-SM or 60-SM GPUs).
inline std::set<unsigned> build_wave_batch_anchors(unsigned first, unsigned cap,
                                                   unsigned wave_unit, bool exhaustive) {
    std::set<unsigned> anchors;
    if (first > cap || !cap) return anchors;
    if (exhaustive) {
        for (unsigned b = first; b <= cap; ++b) anchors.insert(b);
        return anchors;
    }
    if (wave_unit <= 1) {
        for (unsigned b = first; b <= cap; b = b * 2) {
            anchors.insert(b);
            if (b > cap / 2) break;
        }
        anchors.insert(cap);
        return anchors;
    }
    // Sub-wave ramp for latency/low-batch curve.
    for (unsigned b = first; b < wave_unit && b <= cap; b = b * 2) {
        anchors.insert(b);
        if (b > cap / 2) break;
    }
    // Full-wave peaks: 1W, 2W, 3W, 4W, then 6W, 8W, 12W, 16W, ...
    const auto add_wave = [&](unsigned k) {
        if (!k || k > cap / wave_unit) return;
        const unsigned b = k * wave_unit;
        if (b >= first && b <= cap) anchors.insert(b);
    };
    for (unsigned k = 1; k <= 4; ++k) add_wave(k);
    for (unsigned k = 6; k <= cap / wave_unit; ) {
        add_wave(k);
        const unsigned step = (k % 4 == 0) ? (k / 2) : (k / 3);
        if (step == 0 || k > cap / wave_unit - step) break;
        k += step;
    }
    const unsigned max_full = (cap / wave_unit) * wave_unit;
    if (max_full >= first && max_full > 0) anchors.insert(max_full);
    if (cap < wave_unit || cap % wave_unit == 0 ||
        double(cap % wave_unit) / double(wave_unit) >= 0.75) {
        anchors.insert(cap);
    }
    if (anchors.empty()) anchors.insert(first);
    return anchors;
}

// Compare complete, independently calibrated runs. Their step counts can differ.
// Never pool their durations or keep just the fastest of the three.
template<class Sample, class Measure, class Rate, class Stop>
unsigned stabilize_ntt_sample(Sample& sample, unsigned batch, const NttBatchPolicy& policy,
                              NttTiming timing, Measure measure, Rate rate, Stop stopped,
                              double* spread = nullptr) {
    if (policy.legacy() || timing.groups < 2) return 0;
    // An uncapped tune can later be reused with a cap. Protect its denominator too.
    if (batch != 1 && !timing.noisy()) return 0;
    if (stopped()) return 0;
    auto second = measure();
    if (stopped()) return 1;
    auto third = measure();
    std::array<Sample*,3> runs{&sample,&second,&third};
    std::stable_sort(runs.begin(),runs.end(),[&](auto a, auto b){ return rate(*a) < rate(*b); });
    if (spread) *spread = (rate(*runs[2])-rate(*runs[0]))/rate(*runs[1]);
    if (runs[1] != &sample) sample = std::move(*runs[1]);
    return 2;
}

// Each call sees the updated measurements, including skipped-over cache hits.
// Split all observed latency crossings before zooming in on the score winner.
// Unavailable widths are attempted once. The budget is per tune subproblem.
class NttBatchSearch {
    std::set<unsigned> attempted_;
    unsigned wave_unit_ = 1;
public:
    static constexpr unsigned max_probes = 12;
    explicit NttBatchSearch(unsigned wave_unit = 1) : wave_unit_(std::max(1u, wave_unit)) {}
    unsigned next(const NttBatchRates& rates, const Stage1NttOptions& settings) {
        if (settings.batch_policy.legacy() || attempted_.size() >= max_probes || rates.rows.size() < 2) return 0;
        const auto winner = choose_ntt_batch(rates,settings);
        if (!winner.rate) return 0;
        unsigned probe = 0, priority = 0, width = 0;
        const double cap = settings.batch_policy.max_latency_factor;
        const auto eligible = [&](const auto& row) {
            return !cap || row.first * winner.single / row.second <= cap;
        };
        const auto competitive = [&](const auto& row) {
            return eligible(row) && ntt_batch_score(settings.batch_policy,row.first,row.second) >= 0.95*winner.score;
        };
        auto left = rates.rows.begin();
        for (auto right = std::next(left); right != rates.rows.end(); ++left, ++right) {
            const auto span = right->first - left->first;
            if (span < 2) continue;
            const bool adjacent = left->first == winner.batch || right->first == winner.batch;
            const bool crossing = eligible(*left) != eligible(*right);
            // Adjacent widths may both hit the same occupancy plateau. Sample
            // wide competitive gaps before spending the budget on +/-1.
            const bool broad = span >= std::max(16u, wave_unit_ > 1 ? wave_unit_ : 16u) &&
                (competitive(*left) || competitive(*right));
            // At small batches a gap of only two lanes may still double
            // concurrency. Check such gaps if both endpoints are competitive.
            const bool relative_gap = span * 4 >= left->first &&
                competitive(*left) && competitive(*right);
            if (!crossing && !adjacent && !broad && !relative_gap) continue;
            unsigned mid = left->first + span/2;
            if (wave_unit_ > 1 && !crossing && right->first > wave_unit_) {
                // Snap interior probes to full wave multiples to avoid wasting
                // probe budget in sawtooth tail-wave troughs.
                const unsigned snapped = ((mid + wave_unit_ / 2) / wave_unit_) * wave_unit_;
                if (snapped > left->first && snapped < right->first) mid = snapped;
                else if (broad && !crossing) continue;
            } else if (broad && !crossing) {
                mid = ((mid + 4)/8)*8;
            }
            if (attempted_.count(mid)) continue;
            const unsigned rank = crossing ? 4u + unsigned(adjacent) : broad ? 3u : adjacent ? 2u : 1u;
            if (rank > priority || (rank == priority && span > width)) {
                probe = mid;
                priority = rank;
                width = span;
            }
        }
        if (probe) attempted_.insert(probe);
        return probe;
    }
};

} // namespace ecm_stage1
