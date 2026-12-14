#pragma once

#include "ecm/stage1/ntt_options.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <locale>
#include <map>
#include <sstream>

namespace ecm_stage1 {

// Dispersion of the timed groups, relative to the time used for throughput.
// A single observation or an old row without dispersion cannot prove stability.
struct NttTiming {
    unsigned groups = 0;
    double relative_sd = -1;
    double run_spread = -1;
    bool noisy() const { return groups >= 2 && (relative_sd > 0.05 || run_spread > 0.10); }
    const char* confidence() const {
        if (groups == 1) return "single";
        if (!groups || !(relative_sd >= 0) || !std::isfinite(relative_sd)) return "unknown";
        if (noisy()) return "noisy";
        return groups < 3 ? "limited" : "stable";
    }
};

// Rates already include all lanes. Callers must check compatibility and memory
// before admitting a sample, and retain the matching recipe for each width.
struct NttBatchRates {
    std::map<unsigned,double> rows;
    std::map<unsigned,NttTiming> timings;
    void add(unsigned batch, double rate, NttTiming timing = {}) {
        if (batch && std::isfinite(rate) && rate > 0 && rate > rows[batch]) {
            rows[batch] = rate;
            if (timing.groups) timings[batch] = timing;
            else timings.erase(batch);
        }
    }
    std::string evidence(unsigned batch) const {
        if (!batch || timings.empty()) return {};
        std::ostringstream out;
        out.imbue(std::locale::classic());
        const auto append = [&](unsigned b, const char* prefix) {
            const auto it = timings.find(b);
            if (it == timings.end()) return;
            const auto& t = it->second;
            out << " " << prefix << "groups=" << t.groups << " " << prefix << "confidence=" << t.confidence();
            if (t.groups > 1 && t.relative_sd >= 0)
                out << " " << prefix << "rel_sd_pct=" << 100*t.relative_sd;
            if (t.run_spread >= 0) out << " " << prefix << "run_spread_pct=" << 100*t.run_spread;
        };
        append(batch,"");
        if (batch != 1) append(1,"single_");
        return out.str();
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

inline double ntt_batch_score(const NttBatchPolicy& policy, unsigned batch, double rate) {
    if (policy.mode == NttBatchPolicy::Latency) return rate / batch;
    if (policy.mode == NttBatchPolicy::Balanced) return rate / std::pow(double(batch),policy.penalty);
    return rate;
}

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
        const auto score = ntt_batch_score(policy,batch,rate);
        if (policy.mode == NttBatchPolicy::Target) {
            if (rate < eligible_peak * (ntt.batch_target_percent/100.0)) continue;
            if (result.batch && batch != full) continue;
        } else {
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
