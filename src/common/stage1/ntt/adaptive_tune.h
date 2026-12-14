#pragma once

#include "batch_policy.h"
#include <array>
#include <iterator>
#include <set>
#include <utility>

namespace ecm_stage1 {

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
public:
    static constexpr unsigned max_probes = 12;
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
            const bool broad = span >= 16 && (competitive(*left) || competitive(*right));
            // At small batches a gap of only two lanes may still double
            // concurrency. Check such gaps if both endpoints are competitive.
            const bool relative_gap = span * 4 >= left->first &&
                competitive(*left) && competitive(*right);
            if (!crossing && !adjacent && !broad && !relative_gap) continue;
            unsigned mid = left->first + span/2;
            if (broad && !crossing) mid = ((mid + 4)/8)*8;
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
