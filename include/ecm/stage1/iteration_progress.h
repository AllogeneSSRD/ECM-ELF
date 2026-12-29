// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "ecm/platform/log_scan.h"
#include "ecm/stage1/progress.h"
#include <optional>

namespace ecm_log {
inline bool read_segment(Row& row, IterationSegment& s) {
    if (row.empty()) return true; // Older workers.
    unsigned stage=0;
    if (!row.read("stage",stage) || !pair(row.value("segment"),s.index,s.count) ||
        !s.index || s.index>s.count || !pair(row.value("segment_B1"),s.from,s.to) ||
        !row.read("full_B1",s.target) || s.from>=s.to || s.to>s.target ||
        stage!=(s.from ? 1u : 0u) || (s.index==s.count)!=(s.to==s.target) ||
        !row.read("overall_pct",s.percent) || s.percent<0 || s.percent>100) return false;
    auto eta=row.value("overall_ETA");
    if (eta!="--") {
        if (eta.empty() || eta.back()!='s') return false;
        eta.remove_suffix(1);
        if (!number(eta,s.eta) || s.eta<0) return false;
    }
    return row.empty();
}

struct IterationProgress {
    bool prp = false, first_known = false;
    uint64_t done = 0, total = 0, first = 0, old_b1 = 0, target_b1 = 0;
    unsigned batch = 0, p = 0, lane = 0;
    double rate = 0, elapsed = 0, eta = -1, throughput = 0, seconds_per_curve = 0;
    View phase; // Borrows the input line until the GUI copies the phase.
    IterationSegment segment;
};

inline bool seconds(View text, double& value, bool allow_unit) {
    if (allow_unit && !text.empty() && text.back() == 's') text.remove_suffix(1);
    return number(text, value);
}

inline std::optional<IterationProgress> iteration_progress(View line) {
    Row row(line);
    IterationProgress v;
    const auto type = row.take();
    v.prp = type == "prp_progress:";
    if (!v.prp && type != "pm1_stage1_progress:") return {};
    if (!pair(row.value("iter"), v.done, v.total) || v.done > v.total || (v.prp && !v.total)) return {};
    if (!v.prp && !row.empty() && row.peek().back() == '%') {
        auto text = row.take();
        text.remove_suffix(1);
        double percent = 0;
        if (!number(text, percent) || percent < 0 || percent > 100) return {};
    }
    if (!row.read("iter_per_s", v.rate) || v.rate < 0) return {};
    if (v.prp || row.has("elapsed")) {
        if (!seconds(row.value("elapsed"), v.elapsed, !v.prp) || v.elapsed < 0) return {};
    }
    const auto eta = row.value("ETA");
    if ((v.prp || eta != "--") && (!seconds(eta, v.eta, !v.prp) || !valid_eta(v.eta))) return {};

    if (!v.prp) {
        v.first_known = row.has("first_iter");
        if (!row.optional("first_iter", v.first) || !row.optional("old_B1", v.old_b1) ||
            !row.optional("target_B1", v.target_b1)) return {};
        if (row.has("phase")) {
            v.phase = row.value("phase");
            if (v.phase.empty() || v.phase.size() > 32) return {};
        }
        if (!row.optional("s_per_curve", v.seconds_per_curve) || v.seconds_per_curve < 0) return {};
    }
    if (row.empty()) return v; // Single-task logs before lane IDs.
    if (!row.read("batch", v.batch) || !v.batch || v.batch > 512 ||
        !row.read("p", v.p) || v.p < 3 || v.p > INT32_MAX) return {};
    if (v.prp && row.has("lane_iter")) {
        // The legacy rate and iter pair describe the batch. Only lane_iter belongs to p.
        if (!row.read("lane_iter", v.done) || v.done > v.p || !row.empty()) return {};
        v.total = v.p;
        v.throughput = v.rate;
        v.rate /= v.batch;
        return v;
    }
    if (!row.read("lane", v.lane) || !v.lane || v.lane > v.batch || (v.prp && v.total != v.p) ||
        !row.optional("throughput", v.throughput) || v.throughput < 0) return {};
    if (v.prp && (!row.optional("s_per_curve", v.seconds_per_curve) || v.seconds_per_curve < 0)) return {};
    if (!v.prp && (!read_segment(row,v.segment) ||
        (v.segment.count && v.segment.target!=v.target_b1))) return {};
    if (!row.empty()) return {};
    return v;
}
}
