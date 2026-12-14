#pragma once

#include "ecm/stage1/ntt_options.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <locale>
#include <map>
#include <sstream>

namespace ecm_stage1 {

// Rates already include all lanes. Callers must check compatibility and memory
// before admitting a sample, and retain the matching recipe for each width.
struct NttBatchRates {
    std::map<unsigned,double> rows;
    void add(unsigned batch, double rate) {
        if (batch && std::isfinite(rate) && rate > 0)
            rows[batch] = std::max(rows[batch],rate);
    }
    double single() const {
        const auto it = rows.find(1);
        return it == rows.end() ? 0 : it->second;
    }
};

struct NttBatchDecision {
    unsigned batch = 0;
    double rate = 0, single = 0, peak = 0, score = 0;
    unsigned rejected = 0;
    const char* reason = "no_samples";

    std::string details(const Stage1NttOptions& ntt) const {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        const auto& policy = ntt.batch_policy;
        out << " policy=" << policy.name() << " reason=" << reason;
        if (policy.mode == NttBatchPolicy::Target) out << " threshold_pct=" << ntt.batch_target_percent;
        if (policy.mode == NttBatchPolicy::Balanced) out << " penalty=" << policy.penalty;
        if (policy.max_latency_factor)
            out << " max_latency_factor=" << policy.max_latency_factor << " rejected=" << rejected;
        if (rate) {
            out << std::setprecision(7) << " iter_per_s=" << rate << " peak_pct=" << 100*(rate/peak)
                << " step_us=" << 1e6*batch/rate;
            if (policy.mode == NttBatchPolicy::Balanced) out << " score=" << score;
            if (single) {
                const double speedup = rate/single;
                out << " single_iter_per_s=" << single << " effective_lanes=" << speedup
                    << " efficiency_pct=" << 100*speedup/batch << " latency_factor=" << batch/speedup;
            } else out << " latency_factor=na";
        }
        return out.str();
    }
};

// A full-batch preference is meaningful only for the target policy in production.
inline NttBatchDecision choose_ntt_batch(const NttBatchRates& rates, const Stage1NttOptions& ntt,
                                         unsigned full = 0) {
    const auto& policy = ntt.batch_policy;
    NttBatchDecision result;
    result.single = rates.single();
    if (policy.max_latency_factor && !result.single) {
        result.batch = 1;
        result.reason = "missing_single";
        result.rejected = unsigned(rates.rows.size());
        return result;
    }
    const auto allowed = [&](unsigned batch, double rate) {
        return !policy.max_latency_factor || batch * result.single / rate <= policy.max_latency_factor;
    };
    double eligible_peak = 0;
    for (const auto& [batch,rate] : rates.rows) {
        result.peak = std::max(result.peak,rate);
        if (allowed(batch,rate)) eligible_peak = std::max(eligible_peak,rate);
        else ++result.rejected;
    }
    if (!eligible_peak) return result;
    for (const auto& [batch,rate] : rates.rows) {
        if (!allowed(batch,rate)) continue;
        double score = rate;
        if (policy.mode == NttBatchPolicy::Target) {
            if (rate < eligible_peak * (ntt.batch_target_percent/100.0)) continue;
            if (result.batch && batch != full) continue;
        } else {
            if (policy.mode == NttBatchPolicy::Latency) score /= batch;
            if (policy.mode == NttBatchPolicy::Balanced) score /= std::pow(double(batch),policy.penalty);
            // Equal latency favors more work. Equal throughput favors fewer lanes.
            if (result.batch && (score < result.score || (score == result.score && rate <= result.rate))) continue;
        }
        result.batch = batch;
        result.rate = rate;
        result.score = score;
        result.reason = policy.mode == NttBatchPolicy::Target
            ? (batch == full ? "full" : "threshold") : "optimum";
    }
    return result;
}

} // namespace ecm_stage1
