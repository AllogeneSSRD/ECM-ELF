#pragma once

#include "tune_portable.h"

namespace ecm_stage2::tune::portable {

inline constexpr Word default_auto_b2_max=100000000000000ull;

struct Stage1Throughput {
    double seconds = 0;
    Word batch = 0;
    const char *source = "";
    Word source_bits = 0, source_b1 = 0;
};

// Stage1 iter_per_s already counts all the curves in the measured batch.
// Estimate the ladder work from log2(lcm(1,...,B1)) ~ B1/log(2).
inline double auto_stage1_scalar_steps(Word b1, Word multiplier) {
    double bits=std::log2(double(multiplier));
    if (b1 > 20000) return double(b1)/std::log(2.)+bits;
    for (unsigned p:probability::small_primes()) {
        if (p>b1) break;
        for (Word power=p; power<=b1;) {
            bits+=std::log2(double(p));
            if (power>b1/p) break;
            power*=p;
        }
    }
    return std::max(1.,std::floor(bits+1e-10));
}

inline double auto_stage1_ladder_steps(Word b1,bool times12) {
    return auto_stage1_scalar_steps(b1,times12?12:1);
}

inline Stage1Throughput auto_stage1_cost(const Profile &profile, std::string_view uuid,
                                         Word bits, Word b1, bool times12, Word max_batch,
                                         Word memory_bytes, bool edwards=false, bool project=false) {
    Stage1Throughput selected;
    int selected_quality=-1;
    const Word scalar=edwards?48:times12?12:1;
    const double steps=auto_stage1_scalar_steps(b1,scalar);
    for (const auto &row:profile.stage1_ntt) {
        const auto &condition=profile.conditions.at(uint(row,"condition"));
        const auto batch=uint(row,"batch");
        const auto reference=optional_uint(row,"reference_bits");
        if (!condition.count("uuid_hex") || text(condition,"uuid_hex")!=uuid ||
            !row.count("curve") || text(row,"curve")!=(edwards?"edwards":"mont0") ||
            (!edwards && optional_uint(row,"naf_window")) ||
            row.count("history_candidate") || batch>max_batch || optional_uint(row,"min_exp")>bits ||
            (memory_bytes && optional_uint(row,"peak_bytes",optional_uint(row,"ntt_memory_bytes"))>memory_bytes)) continue;
        if(reference!=bits) {
            // Only down-project nearby, wider measurements in the same carry segment
            // regime. The measured packing and memory then cover the target.
            if(!edwards || !project || reference<bits || reference-bits>bits/4 ||
               (reference+8191)/8192!=(bits+8191)/8192 || optional_uint(row,"max_exp")<bits)continue;
            const auto crt=edwards_crt_type(row);
            if(crt) {
                const auto packing=ecm_stage1::edwards_crt_packing(crt,unsigned(bits),unsigned(uint(row,"length")));
                if(!packing || (optional_uint(row,"dataflow") && !packing->fused))continue;
            }
        }

        const bool complete=is_runtime_stage1_ntt(row);
        const auto source_b1=optional_uint(row,"b1");
        const bool exact=reference==bits && source_b1==b1;
        if (complete && (optional_uint(row,"lcm_multiplier",edwards?48:1)!=scalar ||
            (!(edwards && project) && source_b1!=b1) || !row.count("curves_per_s"))) continue;
        if (!complete) {
            if (!row.count("benchmark_kind"))continue;
            if (edwards ? (!is_stratified_naf(row) || (!project && source_b1!=b1) || !optional_uint(row,"naf_columns")) :
                text(row,"benchmark_kind")!=stage1_graph_ntt_kind)continue;
        }
        const auto rate=real(row,"iter_per_s");
        double seconds=complete?1./real(row,"curves_per_s"):steps/rate;
        const char *source=complete?"stage1_production_tune":"stage1_ntt_throughput";
        if(edwards && !exact) {
            if(source_b1<2)continue;
            const auto source_steps=auto_stage1_scalar_steps(source_b1,scalar);
            if(complete) {
                seconds=steps/rate+std::max(0.,seconds-source_steps/rate);
                source="stage1_edwards_production_projection";
            } else {
                seconds=uint(row,"naf_columns")*(steps/source_steps)/rate;
                source="stage1_edwards_tune_projection";
            }
        } else if(edwards && !complete)seconds=uint(row,"naf_columns")/rate;
        if (!(seconds>0) || !std::isfinite(seconds)) continue;
        const int quality=complete?(exact?3:2):exact?1:0;
        if (quality>selected_quality || (quality==selected_quality && seconds<selected.seconds)) {
            selected={seconds,batch,source,reference,source_b1};
            selected_quality=quality;
        }
    }
    return selected;
}

inline Stage1Throughput auto_stage1_probe_cost(const Profile &profile, std::string_view uuid,
                                               Word bits, Word b1, bool times12, Word max_batch, unsigned param=0) {
    Stage1Throughput best;
    for (const auto &row:profile.stage1_probes) {
        const auto &condition=profile.conditions.at(uint(row,"condition"));
        const auto batch=uint(row,"batch");
        if (!condition.count("uuid_hex") || text(condition,"uuid_hex")!=uuid ||
            uint(row,"operand_bits")!=bits || batch>max_batch ||
            optional_uint(row,"montgomery_param")!=param ||
            uint(row,"scalar_multiplier")!=(times12?12:1)) continue;
        const double seconds=auto_stage1_ladder_steps(b1,times12)/real(row,"iter_per_s");
        if (seconds>0 && std::isfinite(seconds) && (!best.batch || seconds<best.seconds))
            best={seconds,batch,"stage1_cgbn_short_tune"};
    }
    return best;
}

struct AutoTimeRange {
    double stage1_seconds = 0, minimum = 0, maximum = 0;

    double violation(double seconds, double guarded) const {
        const double below=minimum>0?std::max(0.,1.-seconds/(stage1_seconds*minimum)):0.;
        const double above=maximum>0?std::max(0.,guarded/(stage1_seconds*maximum)-1.):0.;
        return below+above;
    }
};

} // namespace ecm_stage2::tune::portable
