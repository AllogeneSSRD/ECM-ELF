#pragma once

// Both curve and P-1 searches instantiate this scan with their own measurement callback.
#include "tune_internal.h"
#include "pm1_prpll.h"
#include "prpll_cache.h"
#include "cuda/ntt/runtime.h"
#include "ecm/platform/stop.h"
#include "ecm/platform/logging.h"
#include "ecm/stage1/prpll_uses.h"

namespace ecm_mersenne_ntt::tuning {
inline void check_tune_deadline(double deadline) {
    if (ecm_stage1_stop_requested() || (deadline && now_s() >= deadline))
        throw TimeLimit{};
}

inline constexpr auto prpll_use_benchmark = "prpll-native-use-v3";

struct PrpllUseTiming {
    double rate;
    double ms;
};

inline PrpllUseTiming prpll_use_timing(const Measurement& sample) {
    return {sample.throughput() * sample.steps, sample.group_ms()};
}

template <class Current, class Measure>
void tune_prpll_uses(const Device& device, unsigned p, double deadline, const Stage1NttOptions& runtime,
                     PrpllPlanKind kind, Current current, Measure measure) {
    const bool edwards = kind == PrpllPlanKind::Edwards;
    const auto type = prpll_plan_type(runtime, kind);
    const bool fused_carry = !edwards && (runtime.window > 1 || (type == prpll_323161 && runtime.window == 1));
    std::map<std::string, std::optional<PrpllUseTiming>> measurements;
    bool measured = false;
    const auto scan = [&](const PrpllUseAxis& axis) {
        check_tune_deadline(deadline);
        const auto& [key, label, place, values, paired_key, paired_values] = axis;
        const auto [base, timing] = current();
        const int packed = prpll_use_value(base, key).value_or(0);
        const int paired_packed = paired_key ? prpll_use_value(base, paired_key).value_or(0) : 0;
        const auto option_name = [&](int value, int paired_value) {
            auto name = std::string(label) + (place ? "" : "=") + std::to_string(value);
            if (paired_key)
                name += '/' + std::to_string(paired_value);
            return name;
        };
        const auto replace = [&](int setting, int value) {
            return place ? setting + (value - setting / place % 10) * place : value;
        };
        const auto digit = [&](int setting) { return place ? setting / place % 10 : setting; };
        ecm_log_accent(EcmLogAccent::Subtitle,
                       "prpll_use_scan: axis=%s key=%s graph=%d l2=%u baseline_iter_per_s=%.3f use=\"%s\"\n",
                       label, key, runtime.window, unsigned(runtime.prpll_l2), timing.rate, base.c_str());
        use_table_header("Compiled value");
        for (size_t i = 0; i < values.size(); ++i) {
            const int value = values[i];
            const int paired_value = paired_key ? paired_values[i] : 0;
            const int encoded = replace(packed, value);
            auto candidate = prpll_set_use(base, key, encoded);
            auto compiled = std::string(key) + '=' + std::to_string(encoded);
            if (paired_key) {
                const int paired_encoded = replace(paired_packed, paired_value);
                candidate = prpll_set_use(candidate, paired_key, paired_encoded);
                compiled += ' ' + std::string(paired_key) + '=' + std::to_string(paired_encoded);
            }
            const auto found = measurements.find(candidate);
            const bool reused = candidate == base || found != measurements.end();
            const auto tested = candidate == base             ? std::optional{timing}
                                : found != measurements.end() ? found->second
                                                              : measure(candidate);
            if (!reused)
                measurements.emplace(std::move(candidate), tested);
            const auto option = option_name(value, paired_value);
            if (tested) {
                use_table_row(option.c_str(), tested->rate, tested->ms, reused ? "reused" : "measured", compiled);
                measured |= !reused;
            } else {
                use_table_row(option.c_str(), 0, 0, "skipped", compiled);
            }
        }
        const auto [winner, result] = current();
        const auto encoded = prpll_use_value(winner, key);
        const auto second = paired_key ? prpll_use_value(winner, paired_key) : std::optional<int>{};
        const auto option =
            encoded || second ? option_name(digit(encoded.value_or(0)), digit(second.value_or(0))) : "default";
        ecm_log_accent(EcmLogAccent::Report, "prpll_use_best: axis=%s option=%s iter_per_s=%.3f use=\"%s\"\n",
                       label, option.c_str(), result.rate, winner.c_str());
    };
    for (const auto& axis : prpll_use_axes(type, runtime.prpll_fft, fused_carry))
        scan(axis);
    check_tune_deadline(deadline);
    auto settled = runtime;
    settled.prpll_uses = current().first;
    const auto swizzle = prpll_lds_swizzle_axes(device.index, {settled.prpll_fft, settled.prpll_uses});
    if (swizzle & 1)
        scan({"LDSSWIZ_W", "LDSSWIZ_W", 0, {0, 1}});
    if (swizzle & 2)
        scan({"LDSSWIZ_H", "LDSSWIZ_H", 0, {0, 1}});
    settled.prpll_uses = current().first;
    const bool edwards_fused = edwards && type == prpll_3161;
    for (const auto& axis : prpll_register_axes(device.index, p, settled, fused_carry || edwards_fused, kind))
        scan(axis);
    if (!measured)
        throw std::runtime_error("no native PRPLL -use variant passed tuning");
}
} // namespace ecm_mersenne_ntt::tuning
