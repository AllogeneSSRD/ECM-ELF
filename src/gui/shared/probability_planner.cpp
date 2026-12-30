#include "probability_planner.h"
#include "bound_display.h"
#include "task_display.h"
#include "worktodo_gen.h"
#include "ecm/platform/log_scan.h"
#include "ecm/stage2/probability.h"
#include "../../io/config_format.h"
#include "../../io/pm1_assignment.h"
#include "../../io/worktodo_selection.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>

namespace ecmgui::probability_ui {

double ProbabilityPlan::display_level(double bits, bool digits, bool increase) {
    if (!digits || bits == 0) return bits;
    return increase ? bits / std::log2(10.) : size_from_bits(bits, true);
}

double ProbabilityPlan::input_level(double value, bool digits, bool increase) {
    if (!digits || value == 0) return value;
    return increase ? value * std::log2(10.) : bits_from_size(value, true);
}

namespace {
bool tf_only(const ProbabilityPlan& plan) {
    return plan.mode != ProbabilityPlan::Mode::Batch && plan.goal == ProbabilityPlan::Goal::Trial;
}

bool valid_batch_tail(std::string_view row, const GenTask& input) {
    const auto quote = row.find('"');
    if (quote != row.npos) {
        if (row.back() != '"' || row.find('"', quote + 1) != row.size() - 1) return false;
        const auto factors = row.substr(quote + 1, row.size() - quote - 2);
        if (!valid_factors(factors)) return false;
        const auto comma = row.substr(0, quote).find_last_not_of(" \t");
        if (comma == row.npos || row[comma] != ',') return false;
        row = row.substr(0, comma);
    }
    const auto equals = row.find('=');
    if (equals == row.npos) return false;
    const auto first = equals + 1;
    const auto end = row.find(',', first);
    if (end == row.npos) return false;
    const bool aid_slot = !input.aid.empty() || row.substr(first, end - first).find_first_not_of(" \t") == row.npos;
    const size_t fields = 6u + unsigned(aid_slot) + unsigned(!input.fft_hint.empty());
    for (size_t i = 0; i < fields; ++i) {
        const auto comma = row.find(',');
        if (comma == row.npos) return false;
        row.remove_prefix(comma + 1);
    }
    const auto comma = row.find(',');
    uint32_t count = 0;
    if (!ecm_log::number(ecm_config::trim(std::string(row.substr(0, comma))), count) ||
        !count || count != input.curves) return false;
    if (comma == row.npos) return true;
    row.remove_prefix(comma + 1);
    const auto extra = row.find(',');
    if (extra != row.npos && row.find_first_not_of(", \t", extra) != row.npos) return false;
    const auto sigma = ecm_config::trim(std::string(row.substr(0, extra)));
    uint64_t value = 0;
    return sigma.empty() || ecm_log::number(sigma, value);
}

double log2_decimal(std::string_view token) {
    const auto first = token.find_first_not_of('0');
    if (first == token.npos) return 0;
    token.remove_prefix(first);
    constexpr size_t prefix = 15;
    const size_t take = std::min(token.size(), prefix);
    double mantissa = 0;
    for (size_t i = 0; i < take; ++i) mantissa = mantissa * 10.0 + double(token[i] - '0');
    return std::log2(mantissa) + double(token.size() - take) * std::log2(10.0);
}

double sum_log2_factors(std::string_view list) {
    double total = 0;
    while (!list.empty()) {
        const auto end = list.find(',');
        auto token = list.substr(0, end);
        const auto first = token.find_first_not_of(" \t");
        if (first != token.npos) {
            token = token.substr(first, token.find_last_not_of(" \t") - first + 1);
            total += log2_decimal(token);
        }
        if (end == list.npos) break;
        list.remove_prefix(end + 1);
    }
    return total;
}

void fill_poisson(AnyFactorEstimate& out, double lambda) {
    lambda = std::max(0.0, lambda);
    out.expected_count = lambda;
    const double p0 = std::exp(-lambda);
    out.at_least_one = -std::expm1(-lambda);
    out.exact_one = lambda * p0;
    out.two_or_more = lambda < 1e-4
        ? lambda * lambda * (0.5 - lambda / 3.0 + lambda * lambda / 8.0)
        : std::max(0.0, 1.0 - p0 * (1.0 + lambda));
}

double safe_curve_hazard(const Parameters& batch, double bits) {
    const double p = ecm_stage2::probability::success(
        batch.b1, effective_b2(batch), bits, std::log(batch.effective_divisor));
    if (p >= 1.0) return std::numeric_limits<double>::infinity();
    if (p <= 0.0) return 0.0;
    return -std::log1p(-p);
}

double safe_batch_hazard(const Parameters& batch, double bits) {
    if (!(batch.curves > 0)) return 0.0;
    const double h = safe_curve_hazard(batch, bits);
    return std::isinf(h) ? h : batch.curves * h;
}

AnyFactorEstimate estimate_any_factor(const ProbabilityPlan& plan, const ProbabilityOutput& out) {
    AnyFactorEstimate result;
    unsigned exponent = 0;
    const bool has_p = !plan.exponent.empty() && ecm_log::number(std::string_view(plan.exponent), exponent) && exponent >= 2;
    const double b_p = has_p ? std::log2(2.0 * double(exponent) + 1.0) : 0.0;
    double b_cofactor = 2048.0;
    if (has_p) {
        const double cofactor_bits = double(exponent) - sum_log2_factors(plan.factors);
        if (!std::isfinite(cofactor_bits) || cofactor_bits < 0.0) {
            result.reason = "probability.any_factor.bad_cofactor";
            return result;
        }
        b_cofactor = 0.5 * cofactor_bits;
    }

    double b_min = 0.0;
    const bool tf_unknown = plan.trial == ProbabilityPlan::Trial::Unknown;
    if (tf_unknown && tf_only(plan)) {
        result.reason = "probability.any_factor.need_tf";
        return result;
    }
    if (plan.trial == ProbabilityPlan::Trial::None) {
        if (!has_p) {
            result.reason = "probability.any_factor.need_exponent";
            return result;
        }
        b_min = b_p;
        result.lower_clamped_by_p = true;
    } else if (plan.trial == ProbabilityPlan::Trial::Known) {
        b_min = plan.tf_depth;
        if (has_p && b_p > b_min) {
            b_min = b_p;
            result.lower_clamped_by_p = true;
        }
    } else if (has_p) {
        b_min = b_p;
        result.lower_clamped_by_p = true;
    }
    if (!tf_unknown && has_p && std::exp(ecm_stage2::probability::euler) * b_min / double(exponent) >= 0.01) {
        result.composite_note = true;
    }

    if (tf_only(plan)) {
        result.method = AnyFactorEstimate::Method::TrialRange;
        if (!out.planned_tf) return result;
        double b_max = *out.planned_tf;
        if (has_p && b_cofactor < b_max) {
            b_max = b_cofactor;
            result.cofactor_capped = true;
        }
        result.lower_bits = b_min;
        result.effective_lower_bits = b_min;
        result.upper_bits = b_max;
        if (b_max <= b_min) {
            result.status = AnyFactorEstimate::Status::Zero;
            return result;
        }
        fill_poisson(result, std::log(b_max / b_min));
        result.reference_bits = b_min;
        result.marker_bits = b_max;
        result.has_marker = true;
        double t_hi = b_min + std::max(10.0, (b_max - b_min) * 1.5);
        if (has_p) t_hi = std::min(t_hi, b_cofactor);
        t_hi = std::max(t_hi, b_max);
        if (t_hi > b_min) {
            constexpr int chart_steps = 64;
            result.curve.reserve(chart_steps + 1);
            for (int k = 0; k <= chart_steps; ++k) {
                const double t = b_min + (t_hi - b_min) * double(k) / double(chart_steps);
                const double prob = -std::expm1(-std::log(t / b_min));
                result.curve.push_back({t, prob, std::numeric_limits<double>::quiet_NaN()});
            }
        }
        result.status = AnyFactorEstimate::Status::Available;
        return result;
    }

    result.method = AnyFactorEstimate::Method::EcmIntegral;
    if (!out.t_level_ready || !out.t_level_result.error.empty()) return result;

    const auto& level_req = out.t_level_result.request;
    const bool use_estimate = level_req.starting_level > 0;
    const bool has_prior_ecm = use_estimate ||
        std::any_of(level_req.history.begin(), level_req.history.end(),
                    [](const Parameters& prev) { return prev.curves > 0; });
    if (tf_unknown) {
        if (!has_prior_ecm) {
            result.reason = "probability.any_factor.need_tf_or_ecm";
            return result;
        }
        result.tf_unknown_used_ecm = true;
        if (has_p && out.t_level_result.previous_level &&
            std::exp(ecm_stage2::probability::euler) * std::max(b_min, *out.t_level_result.previous_level) / double(exponent) >= 0.01) {
            result.composite_note = true;
        }
    }

    if (out.t_level_result.already_sufficient || !(out.t_level_result.batch.curves > 0)) {
        result.status = AnyFactorEstimate::Status::Zero;
        result.already_sufficient = out.t_level_result.already_sufficient;
        result.lower_bits = std::max(b_min, 2.0);
        result.effective_lower_bits = result.lower_bits;
        result.upper_bits = result.lower_bits;
        return result;
    }
    if (!out.probability_ready || !out.probability_result.error.empty()) return result;

    b_min = std::max(b_min, 2.0);
    const auto& batch = out.probability_result.parameters;
    const double b_cutoff = (10.0 * std::log(batch.b1) + std::log(effective_b2(batch)) +
                             std::log(batch.effective_divisor)) / std::log(2.0) + 1.5;
    double b_max = std::min(2048.0, std::max(b_min, b_cutoff));
    if (has_p && b_cofactor < b_max) {
        b_max = b_cofactor;
        result.cofactor_capped = true;
    }
    result.lower_bits = b_min;
    result.effective_lower_bits = b_min;
    result.upper_bits = b_max;
    if (b_max <= b_min) {
        result.status = AnyFactorEstimate::Status::Zero;
        return result;
    }

    const double reference = use_estimate ? safe_curve_hazard(level_req.batch, level_req.starting_level) : 0.0;
    if (use_estimate && !(reference > 0 && std::isfinite(reference))) return result;
    const auto prev_hazard = [&](double bits) {
        if (use_estimate) return safe_curve_hazard(level_req.batch, bits) / reference;
        double total = 0.0;
        for (const auto& prev : level_req.history) {
            const double h = safe_batch_hazard(prev, bits);
            if (std::isinf(h)) return h;
            total += h;
        }
        return total;
    };

    double b_eff_min = b_min;
    if (has_prior_ecm && prev_hazard(b_min) > 40.0) {
        double lo = b_min, hi = b_max;
        if (prev_hazard(hi) <= 40.0) {
            for (int iter = 0; iter < 32; ++iter) {
                const double mid = 0.5 * (lo + hi);
                if (prev_hazard(mid) > 40.0) lo = mid;
                else hi = mid;
            }
            b_eff_min = lo;
        }
    }
    result.effective_lower_bits = b_eff_min;

    const double u0 = std::log(b_eff_min);
    const double u1 = std::log(b_max);
    if (u1 - u0 < 1e-12) {
        result.status = AnyFactorEstimate::Status::Zero;
        return result;
    }
    constexpr int steps = 256;
    const double h = (u1 - u0) / double(steps);
    double sum = 0.0;
    for (int i = 0; i <= steps; ++i) {
        const double b = std::exp(u0 + h * double(i));
        const double hp = prev_hazard(b);
        double integrand = 0.0;
        if (!std::isinf(hp) && hp <= 700.0) {
            const double hb = safe_batch_hazard(batch, b);
            const double detect = std::isinf(hb) ? 1.0 : -std::expm1(-hb);
            integrand = std::exp(-hp) * detect;
        }
        const double weight = (i == 0 || i == steps) ? 1.0 : (i % 2 == 1 ? 4.0 : 2.0);
        sum += weight * integrand;
    }
    fill_poisson(result, sum * h / 3.0);

    const auto& t_prev = out.t_level_result.previous_level;
    const auto& t_total = out.t_level_result.total_level;
    const double t_start = t_prev ? std::max(b_min, *t_prev) : b_min;
    double t_end = t_total && *t_total > t_start
        ? t_start + std::max(20.0, (*t_total - t_start) * 1.6)
        : t_start + 30.0;
    t_end = std::min(t_end, has_p ? std::min(2048.0, b_cofactor) : 2048.0);
    result.reference_bits = t_start;
    if (t_total && *t_total >= t_start && *t_total <= t_end) {
        result.marker_bits = *t_total;
        result.has_marker = true;
    }
    if (t_end > t_start) {
        double grid_max = std::min(2048.0, std::max(b_max, t_end + 30.0));
        if (has_p) grid_max = std::min(grid_max, b_cofactor);
        if (grid_max > b_eff_min) {
            constexpr int grid_steps = 128;
            const double gu0 = std::log(b_eff_min);
            const double gu1 = std::log(grid_max);
            const double gh = (gu1 - gu0) / double(grid_steps);
            std::vector<double> prev_surv(grid_steps + 1, 0.0);
            std::vector<double> unit_h(grid_steps + 1, 0.0);
            for (int j = 0; j <= grid_steps; ++j) {
                const double b = std::exp(gu0 + gh * double(j));
                const double hp = prev_hazard(b);
                if (!std::isinf(hp) && hp <= 700.0) {
                    prev_surv[j] = std::exp(-hp);
                    unit_h[j] = safe_curve_hazard(batch, b);
                }
            }
            constexpr int chart_steps = 64;
            result.curve.reserve(chart_steps + 1);
            for (int k = 0; k <= chart_steps; ++k) {
                const double t = t_start + (t_end - t_start) * double(k) / double(chart_steps);
                const double hp_t = prev_hazard(t);
                const double h1_t = safe_curve_hazard(batch, t);
                double prob = 0.0;
                if (hp_t < 1.0 && h1_t > 0.0) {
                    const double c_t = std::isinf(h1_t) ? 0.0 : (1.0 - hp_t) / h1_t;
                    double csum = 0.0;
                    for (int j = 0; j <= grid_steps; ++j) {
                        if (prev_surv[j] == 0.0) continue;
                        const double det = std::isinf(unit_h[j])
                            ? (c_t > 0.0 ? 1.0 : 0.0)
                            : -std::expm1(-c_t * unit_h[j]);
                        const double w = (j == 0 || j == grid_steps) ? 1.0 : (j % 2 == 1 ? 4.0 : 2.0);
                        csum += w * prev_surv[j] * det;
                    }
                    prob = -std::expm1(-(csum * gh / 3.0));
                }
                const double approx = -std::expm1(-std::log(t / t_start));
                result.curve.push_back({t, prob, approx});
            }
        }
    }
    result.status = AnyFactorEstimate::Status::Available;
    return result;
}

std::optional<double> compute_specified_total(const Parameters& p, const TLevelResult& level_result) {
    if (p.stage2 && p.scope != Scope::Combined) return std::nullopt;
    if (!level_result.error.empty()) return std::nullopt;
    const auto& level_req = level_result.request;
    const bool use_estimate = level_req.starting_level > 0;
    double hp = 0.0;
    if (use_estimate) {
        const double reference = safe_curve_hazard(level_req.batch, level_req.starting_level);
        if (!(reference > 0.0 && std::isfinite(reference))) return std::nullopt;
        hp = safe_curve_hazard(level_req.batch, p.factor_bits) / reference;
    } else {
        for (const auto& prev : level_req.history) {
            const double h = safe_batch_hazard(prev, p.factor_bits);
            if (std::isinf(h)) { hp = h; break; }
            hp += h;
        }
    }
    const double hb = safe_batch_hazard(p, p.factor_bits);
    const double total_h = (std::isinf(hp) || std::isinf(hb))
        ? std::numeric_limits<double>::infinity()
        : (hp + hb);
    if (std::isinf(total_h)) return 1.0;
    if (total_h <= 0.0) return 0.0;
    return std::clamp(-std::expm1(-total_h), 0.0, 1.0);
}
} // namespace

bool valid_factors(std::string_view list) {
    if (list.empty()) return true;
    for (;;) {
        const auto end = list.find(',');
        auto factor = list.substr(0, end);
        const auto first = factor.find_first_not_of(" \t");
        if (first == factor.npos) return false;
        factor = factor.substr(first, factor.find_last_not_of(" \t") - first + 1);
        if (factor.find_first_not_of("0123456789") != factor.npos) return false;
        const auto nonzero = factor.find_first_not_of('0');
        if (nonzero == factor.npos || factor.substr(nonzero) == "1") return false;
        if (end == list.npos) return true;
        list.remove_prefix(end + 1);
    }
}

const char* validate_context(const ProbabilityPlan& plan) {
    unsigned exponent = 0;
    if (!plan.exponent.empty() && (!ecm_log::number(std::string_view(plan.exponent), exponent) || exponent < 2))
        return "probability.bad_exponent";
    if (!valid_factors(plan.factors)) return "probability.bad_factors";
    if (plan.trial == ProbabilityPlan::Trial::Known && (!std::isfinite(plan.tf_depth) || plan.tf_depth <= 0))
        return "probability.bad_depth";
    return nullptr;
}

bool read_batch(const std::string& row, ProbabilityTask& task) {
    if (row.size() > 16384 || row.find('\0') != row.npos) return false;
    const bool saved = row.compare(0, 10, "ECMSTAGE1=") == 0;
    if (!saved && row.compare(0, 5, "ECM2=") && row.compare(0, 4, "ECM=")) return false;
    const auto display = task_display(row);
    if (!display.valid || !display.curves || display.curves > UINT32_MAX ||
        display.mersenne_bits < 2 || display.mersenne_bits > UINT32_MAX) return false;
    std::string normalized = row;
    if (saved) {
        const auto start = row.find('"');
        if (start == row.npos || !start || row[start - 1] != ',') return false;
        const auto end = row.find('"', start + 1);
        if (end == row.npos || end < start + 7 || row.compare(end - 5, 6, ".save\"") || row.substr(end + 1, 1) != ",") return false;
        const auto suffix = row.rfind('_', end);
        if (suffix == row.npos || suffix <= start || suffix + 1 >= end - 5) return false;
        const auto save = row.substr(start + 1, end - start - 1);
        const auto name = ecm_prpcf::upper(save.substr(save.find_last_of("/\\") + 1));
        if (name.rfind("E_", 0) == 0 || name.rfind("ED_", 0) == 0) task.profile = 1;
        else if (name.rfind("M0_", 0) == 0) task.profile = 0;
        else if (name.rfind("M2_", 0) == 0) task.profile = 5;
        else if (name.rfind("M3_", 0) == 0) task.profile = 4;
        const auto skip = row.find(',', end + 2);
        if (skip == row.npos) return false;
        const auto count = row.find(',', skip + 1);
        uint64_t ignored = 0;
        if (count == row.npos || !ecm_log::number(row.substr(skip + 1, count - skip - 1), ignored)) return false;
        normalized = "ECM2=" + row.substr(10, start - 10) + row.substr(suffix + 1, end - 5 - suffix - 1) +
                     row.substr(end + 1, skip - end - 1) + row.substr(count);
    }
    GenTask input;
    std::string error;
    if (!parse_assignment(normalized, 0, input, error) || input.k != "1" || input.b != "2" || input.c != "-1" ||
        input.n != static_cast<long long>(display.mersenne_bits) || input.curves != static_cast<long long>(display.curves))
        return false;
    if (!valid_batch_tail(normalized, input)) return false;
    if (!ecm_log::number(input.b1, task.b1) || !ecm_log::number(input.b2, task.b2) ||
        task.b1 < 2 || task.b1 > 1e18 || std::floor(task.b1) != task.b1 || task.b2 > 1e18 ||
        (task.b2 != 0 && task.b2 < task.b1) || std::floor(task.b2) != task.b2) return false;
    task.exponent = static_cast<unsigned>(input.n);
    task.curves = static_cast<unsigned>(input.curves);
    for (const auto& factor : input.factors) {
        if (!task.factors.empty()) task.factors += ',';
        task.factors += factor;
    }
    return task.factors.size() < 4096 && valid_factors(task.factors);
}

std::vector<ProbabilityTask> read_probability_tasks(const std::vector<WorkerView>& workers, bool& incomplete) {
    std::vector<ProbabilityTask> tasks;
    incomplete = false;
    std::map<std::string, std::map<int, const WorkerView*>> files;
    for (const auto& w : workers)
        if (!w.worktodo.empty()) files[w.worktodo][w.index] = &w;
    size_t budget = 8 * 1024 * 1024;
    for (const auto& [path, map] : files) {
        if (!budget) { incomplete = true; break; }
        std::ifstream file(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
        if (!file) { incomplete = true; continue; }
        const std::streamoff length = file.tellg();
        if (length < 0) { incomplete = true; continue; }
        std::string bytes(static_cast<size_t>(std::min<std::streamoff>(length, budget)), '\0');
        file.seekg(0);
        file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        budget -= static_cast<size_t>(file.gcount());
        if (!file) { incomplete = true; continue; }
        if (file.peek() != std::char_traits<char>::eof()) {
            incomplete = true;
            const auto newline = bytes.rfind('\n');
            if (newline == bytes.npos) continue;
            bytes.resize(newline + 1);
        }
        file.close();
        std::istringstream lines(bytes);
        std::string line;
        size_t number = 0;
        int section = 1;
        while (std::getline(lines, line)) {
            ++number;
            if (line.size() > 16384) { incomplete = true; continue; }
            if (ecm_queue::classify_line(line, &section, nullptr) != ecm_queue::LineKind::Task) continue;
            const auto found = map.find(section);
            if (found == map.end()) continue;
            ProbabilityTask task;
            const auto& w = *found->second;
            task.worker = section;
            task.line = number;
            task.profile = w.curve_model == "ed" ? 1 : w.gpu_param == 3 ? 4 : w.gpu_param == 2 ? 5 : w.gpu_param == 1 ? 3 : 0;
            if (!read_batch(ecm_queue::task_text(line), task)) continue;
            if (tasks.size() >= 4096) { incomplete = true; return tasks; }
            tasks.push_back(std::move(task));
        }
    }
    return tasks;
}

void calculate_snapshot(const ProbabilityPlan& plan, Request factor, TLevelRequest level, ProbabilityOutput& out) {
    if (const auto error = validate_context(plan)) { out.error = error; return; }
    if (tf_only(plan)) {
        const bool increase = plan.mode == ProbabilityPlan::Mode::Increase;
        if (increase && plan.trial == ProbabilityPlan::Trial::Unknown) { out.error = "probability.need_tf"; return; }
        const double start = plan.trial == ProbabilityPlan::Trial::Known ? plan.tf_depth : 0;
        const double target = increase ? start + plan.tf_increase : plan.tf_target;
        if (!std::isfinite(target) || target < start || target <= 0 || (increase && plan.tf_increase <= 0)) {
            out.error = "probability.bad_target"; return;
        }
        out.planned_tf = target;
        out.any_factor = estimate_any_factor(plan, out);
        return;
    }
    if (plan.history != ProbabilityPlan::History::Batches) level.history.clear();
    if (plan.history != ProbabilityPlan::History::Level) level.starting_level = 0;
    else if (level.starting_level == 0) { out.error = "t_level.error.invalid_starting_level"; return; }
    level.batch = factor.parameters;
    level.relative_target = plan.mode == ProbabilityPlan::Mode::Increase;
    if (level.relative_target) level.target = plan.level_increase;
    level.solve = plan.mode == ProbabilityPlan::Mode::Batch ? TLevelSolve::Forward : plan.solve;

    if (level.solve != TLevelSolve::Forward) {
        out.t_level_result = calculate_t_level(level);
        out.t_level_ready = true;
        if (!out.t_level_result.error.empty()) return;
        if (out.t_level_result.already_sufficient) {
            out.any_factor = estimate_any_factor(plan, out);
            return;
        }
        factor.solve = Solve::Forward;
        factor.parameters = out.t_level_result.batch;
    }
    out.probability_result = calculate(factor);
    out.probability_ready = true;
    if (level.solve == TLevelSolve::Forward) {
        if (factor.solve != Solve::Forward) {
            if (!out.probability_result.error.empty()) return;
            level.batch = out.probability_result.parameters;
        }
        out.t_level_result = calculate_t_level(level);
        out.t_level_ready = true;
    }
    if (out.probability_ready && out.t_level_ready &&
        out.probability_result.error.empty() && out.t_level_result.error.empty()) {
        out.specified_total = compute_specified_total(out.probability_result.parameters, out.t_level_result);
    }
    out.any_factor = estimate_any_factor(plan, out);
}

namespace {

double pm1_rho(double x) {
    if (x <= 1.0) return 1.0;
    if (x >= 10.0) return 0.0;
    return ecm_stage2::probability::table().rho(x);
}

double pm1_miu(double alpha, double beta) {
    if (alpha <= 1.0) return 1.0;
    double p = pm1_rho(alpha);
    if (!(beta > 1.0)) return p;
    const double lo = alpha - beta;
    const double hi = alpha - 1.0;
    const double width = hi - lo;
    if (!(width > 0.0)) return p;
    constexpr int steps = 32;
    const double step = width / double(steps);
    double sum = 0.0;
    for (int i = 0; i < steps; ++i) {
        const double t = lo + (double(i) + 0.5) * step;
        const double denom = alpha - t;
        if (denom > 0.0) sum += pm1_rho(t) / denom;
    }
    return std::min(1.0, p + sum * step);
}

struct Pm1Integral {
    double lambda_s1 = 0;
    double lambda_s12 = 0;
    double prob_s1 = 0;
    double prob_s12 = 0;
    double eff_lower = 0;
    double upper = 0;
};

Pm1Integral evaluate_pm1_integral(double take_away, double b_min, double b_max,
                                  double b1, double b2, bool stage2,
                                  bool use_ecm, double ecm_t_bits,
                                  std::vector<Pm1SizePoint>* curve_out) {
    Pm1Integral res;
    res.eff_lower = b_min;
    res.upper = b_min;
    if (!(b1 >= 2.0) || !(b_max > b_min)) return res;

    const double bits_b1 = std::log2(b1);
    const double eff_b2 = (stage2 && b2 > b1) ? b2 : b1;
    const double bits_b2 = std::log2(eff_b2);
    const double beta = bits_b2 / bits_b1;

    Parameters ecm_ref;
    ecm_ref.b1 = 110e6;
    ecm_ref.b2 = 11e9;
    ecm_ref.ratio_mode = false;
    ecm_ref.stage2 = true;
    const double ref_hazard = (use_ecm && ecm_t_bits > 0.0) ? safe_curve_hazard(ecm_ref, ecm_t_bits) : 0.0;
    const bool apply_ecm = (use_ecm && ecm_t_bits > 0.0 && ref_hazard > 0.0 && std::isfinite(ref_hazard));

    constexpr double slice_width = 0.25;
    const double mid_shift = std::log2(1.0 + std::exp2(slice_width)) - 1.0;
    constexpr double eps = 1e-8;

    double lambda_s1 = 0.0, lambda_s12 = 0.0;
    double eff_lo = b_min;
    bool saw_eff_lo = false;
    double last_b = b_min;

    struct RawSlice { double b, s1, s12, w_s12; };
    std::vector<RawSlice> raw;
    if (curve_out) raw.reserve(512);

    const int max_slices = static_cast<int>(std::ceil((b_max - b_min) / slice_width));
    for (int idx = 0; idx < max_slices; ++idx) {
        const double b = b_min + double(idx) * slice_width;
        if (b >= b_max) break;
        const double b_mid = b + mid_shift;
        const double n_slice = b / slice_width + 0.5;
        const double alpha = (b_mid - take_away) / bits_b1;
        const double p_s1 = pm1_rho(alpha);
        const double p_s12 = (stage2 && eff_b2 > b1) ? pm1_miu(alpha, beta) : p_s1;
        double surv = 1.0;
        if (apply_ecm) {
            const double h = safe_curve_hazard(ecm_ref, b_mid) / ref_hazard;
            surv = std::isinf(h) ? 0.0 : std::exp(-h);
        }
        const double dp_s1 = surv * p_s1 / n_slice;
        const double dp_s12 = surv * p_s12 / n_slice;
        lambda_s1 += dp_s1;
        lambda_s12 += dp_s12;
        if (!saw_eff_lo && surv >= 1e-3) {
            eff_lo = b;
            saw_eff_lo = true;
        }
        last_b = b + slice_width;
        if (curve_out) raw.push_back({b_mid, p_s1, p_s12, surv * p_s12});
        if (p_s12 / n_slice < eps && (!apply_ecm || b_mid > ecm_t_bits)) break;
    }

    res.lambda_s1 = lambda_s1;
    res.lambda_s12 = lambda_s12;
    res.prob_s1 = -std::expm1(-lambda_s1);
    res.prob_s12 = -std::expm1(-lambda_s12);
    res.eff_lower = saw_eff_lo ? eff_lo : b_min;
    res.upper = std::min(b_max, last_b);

    if (curve_out && !raw.empty()) {
        curve_out->clear();
        const size_t target_pts = 96;
        const size_t stride = std::max<size_t>(1, raw.size() / target_pts);
        for (size_t i = 0; i < raw.size(); i += stride) {
            curve_out->push_back({raw[i].b, raw[i].s1, raw[i].s12, raw[i].w_s12});
        }
        if (curve_out->back().bits != raw.back().b) {
            curve_out->push_back({raw.back().b, raw.back().s1, raw.back().s12, raw.back().w_s12});
        }
    }
    return res;
}

} // namespace

std::vector<Pm1Task> read_pm1_tasks(const std::vector<WorkerView>& workers, bool& incomplete) {
    std::vector<Pm1Task> tasks;
    incomplete = false;
    std::map<std::string, std::map<int, const WorkerView*>> files;
    for (const auto& w : workers)
        if (!w.worktodo.empty()) files[w.worktodo][w.index] = &w;
    size_t budget = 8 * 1024 * 1024;
    for (const auto& [path, map] : files) {
        if (!budget) { incomplete = true; break; }
        std::ifstream file(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
        if (!file) { incomplete = true; continue; }
        const std::streamoff length = file.tellg();
        if (length < 0) { incomplete = true; continue; }
        std::string bytes(static_cast<size_t>(std::min<std::streamoff>(length, budget)), '\0');
        file.seekg(0);
        file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        budget -= static_cast<size_t>(file.gcount());
        if (!file) { incomplete = true; continue; }
        if (file.peek() != std::char_traits<char>::eof()) {
            incomplete = true;
            const auto newline = bytes.rfind('\n');
            if (newline == bytes.npos) continue;
            bytes.resize(newline + 1);
        }
        file.close();
        std::istringstream lines(bytes);
        std::string line;
        size_t number = 0;
        int section = 1;
        while (std::getline(lines, line)) {
            ++number;
            if (line.size() > 16384) { incomplete = true; continue; }
            if (ecm_queue::classify_line(line, &section, nullptr) != ecm_queue::LineKind::Task) continue;
            if (map.find(section) == map.end()) continue;
            const auto text = ecm_queue::task_text(line);
            if (!ecm_pm1::is_assignment(text)) continue;
            try {
                const auto row = ecm_pm1::parse(text);
                Pm1Task task;
                task.worker = section;
                task.line = number;
                task.pfactor = row.pfactor;
                if (!ecm_log::number(row.n, task.exponent) || task.exponent < 2) continue;
                try { task.k = std::stoll(row.k); } catch (...) { continue; }
                try { task.base = std::stoi(row.b); } catch (...) { continue; }
                try { task.c = std::stoll(row.c); } catch (...) { continue; }
                if (!row.b1.empty()) {
                    try { task.b1 = std::stod(row.b1); } catch (...) { task.b1 = 0; }
                }
                if (!row.b2.empty()) {
                    try { task.b2 = std::stod(row.b2); } catch (...) { task.b2 = 0; }
                }
                if (!row.depth.empty()) {
                    try { task.tf_bits = std::stod(row.depth); } catch (...) { task.tf_bits = 0; }
                }
                for (const auto& f : row.factors) {
                    if (!task.factors.empty()) task.factors += ',';
                    task.factors += f;
                }
                if (tasks.size() >= 4096) { incomplete = true; return tasks; }
                tasks.push_back(std::move(task));
            } catch (...) {
                continue;
            }
        }
    }
    return tasks;
}

Pm1Result calculate_pm1(const Pm1Request& request) {
    Pm1Result out;
    out.request = request;

    if (!valid_factors(request.factors)) {
        out.error = "probability.bad_factors";
        return out;
    }
    uint64_t exponent = 0;
    const bool has_exp = !request.exponent.empty();
    if (has_exp) {
        if (!ecm_log::number(std::string_view(request.exponent), exponent) || exponent < 2 || exponent > 9999999967ull) {
            out.error = "probability.bad_exponent";
            return out;
        }
    }
    if (request.base < 2 || request.base > 1000 || request.k <= 0 || request.c == 0) {
        out.error = "probability.pm1.invalid_form";
        return out;
    }
    if (!request.use_tf && !request.use_ecm_t_level) {
        out.error = "probability.pm1.need_prior";
        return out;
    }
    if (request.use_tf && (!std::isfinite(request.tf_bits) || request.tf_bits < 10.0 || request.tf_bits > 1024.0)) {
        out.error = "probability.bad_depth";
        return out;
    }
    if (request.use_ecm_t_level && (!std::isfinite(request.ecm_t_level_bits) || request.ecm_t_level_bits <= 0.0 || request.ecm_t_level_bits > 1024.0)) {
        out.error = "t_level.error.invalid_starting_level";
        return out;
    }

    const bool is_mersenne = has_exp && request.k == 1 && request.base == 2 && request.c == -1;
    const bool is_fermat_like = has_exp && request.k == 1 && request.base == 2 && request.c == 1;
    double take_away = 1.0;
    if (is_mersenne) {
        // Mersenne factors satisfy q = 2*k*p + 1 and q == +-1 (mod 8);
        // log2(2*p) + 0.585 matches Prime95/mersenne.ca P-1 probability tables.
        take_away = std::log2(2.0 * double(exponent)) + 0.585;
    } else if (is_fermat_like) {
        take_away = std::log2(2.0 * double(exponent));
    } else if (has_exp && request.k == 1 && std::abs(request.c) == 1) {
        take_away = std::log2(2.0 * double(exponent));
    }
    out.take_away_bits = take_away;

    double b_cofactor = 2048.0;
    if (has_exp) {
        const double total_bits = double(exponent) * std::log2(double(request.base)) + std::log2(double(request.k));
        const double cofactor_bits = total_bits - sum_log2_factors(request.factors);
        if (!std::isfinite(cofactor_bits) || cofactor_bits <= 0.0) {
            out.error = "probability.any_factor.bad_cofactor";
            return out;
        }
        b_cofactor = std::min(2048.0, 0.5 * cofactor_bits);
    }

    const double b_p = is_mersenne ? std::log2(2.0 * double(exponent) + 1.0) : 2.0;
    double b_min = request.use_tf ? request.tf_bits : std::max(20.0, b_p);
    if (is_mersenne && b_p > b_min) {
        b_min = b_p;
        out.lower_clamped_by_p = true;
    }
    out.lower_bits = b_min;
    if (b_cofactor <= b_min) {
        out.cofactor_capped = true;
        out.upper_bits = b_min;
        return out;
    }

    double b1 = request.b1;
    double b2 = request.stage2 ? (request.ratio_mode ? request.b1 * request.b2_ratio : request.b2) : request.b1;
    const bool stage2 = request.stage2;

    if (request.solve == Pm1Solve::Forward) {
        if (!std::isfinite(b1) || b1 < 2.0) {
            out.error = "probability.pm1.invalid_bounds";
            return out;
        }
        if (stage2 && (!std::isfinite(b2) || b2 < b1)) {
            b2 = b1;
        }
    } else {
        if (!std::isfinite(request.target_probability) ||
            request.target_probability <= 0.0 || request.target_probability >= 0.9999) {
            out.error = "probability.pm1.invalid_target";
            return out;
        }
        if (request.solve == Pm1Solve::B1) {
            const double ratio = (stage2 && request.ratio_mode && std::isfinite(request.b2_ratio) && request.b2_ratio >= 1.0)
                ? request.b2_ratio : 1.0;
            auto eval_b1 = [&](double cand_b1) {
                const double cand_b2 = stage2 ? (request.ratio_mode ? cand_b1 * ratio : std::max(cand_b1, request.b2)) : cand_b1;
                return evaluate_pm1_integral(take_away, b_min, b_cofactor, cand_b1, cand_b2,
                                             stage2, request.use_ecm_t_level, request.ecm_t_level_bits, nullptr).prob_s12;
            };
            double lo = 100.0, hi = 1e14;
            if (eval_b1(lo) >= request.target_probability) {
                b1 = lo;
                out.lower_bound_sufficient = true;
            } else if (eval_b1(hi) < request.target_probability) {
                b1 = hi;
            } else {
                for (int it = 0; it < 60; ++it) {
                    const double mid = std::sqrt(lo * hi);
                    if (eval_b1(mid) < request.target_probability) lo = mid;
                    else hi = mid;
                }
                b1 = std::round(std::sqrt(lo * hi));
            }
            b2 = stage2 ? (request.ratio_mode ? b1 * ratio : std::max(b1, request.b2)) : b1;
            out.solved_value = b1;
        } else if (request.solve == Pm1Solve::B2) {
            if (!std::isfinite(b1) || b1 < 2.0) {
                out.error = "probability.pm1.invalid_bounds";
                return out;
            }
            auto eval_b2 = [&](double cand_b2) {
                return evaluate_pm1_integral(take_away, b_min, b_cofactor, b1, cand_b2,
                                             true, request.use_ecm_t_level, request.ecm_t_level_bits, nullptr).prob_s12;
            };
            double lo = b1, hi = std::max(b1 * 1e6, 1e17);
            if (eval_b2(lo) >= request.target_probability) {
                b2 = lo;
                out.lower_bound_sufficient = true;
            } else if (eval_b2(hi) < request.target_probability) {
                b2 = hi;
            } else {
                for (int it = 0; it < 60; ++it) {
                    const double mid = std::sqrt(lo * hi);
                    if (eval_b2(mid) < request.target_probability) lo = mid;
                    else hi = mid;
                }
                b2 = std::round(std::sqrt(lo * hi));
            }
            out.solved_value = b2;
        }
    }

    const auto integ = evaluate_pm1_integral(
        take_away, b_min, b_cofactor, b1, b2, stage2 || request.solve == Pm1Solve::B2,
        request.use_ecm_t_level, request.ecm_t_level_bits, &out.by_size);

    out.resolved_b1 = b1;
    out.resolved_b2 = (stage2 || request.solve == Pm1Solve::B2) ? std::max(b1, b2) : b1;
    out.effective_lower_bits = integ.eff_lower;
    out.upper_bits = integ.upper;
    out.cofactor_capped = has_exp && (integ.upper >= b_cofactor - 0.3);
    out.expected_count_s1 = integ.lambda_s1;
    out.expected_count = integ.lambda_s12;
    out.prob_stage1 = integ.prob_s1;
    out.prob_combined = integ.prob_s12;
    out.prob_stage2_gain = std::max(0.0, integ.prob_s12 - integ.prob_s1);
    out.prob_stage2_conditional = (1.0 - integ.prob_s1) > 1e-12
        ? std::max(0.0, (integ.prob_s12 - integ.prob_s1) / (1.0 - integ.prob_s1))
        : 0.0;
    const double p0 = std::exp(-integ.lambda_s12);
    out.exact_one = integ.lambda_s12 * p0;
    out.two_or_more = integ.lambda_s12 < 1e-4
        ? integ.lambda_s12 * integ.lambda_s12 * (0.5 - integ.lambda_s12 / 3.0)
        : std::max(0.0, 1.0 - p0 * (1.0 + integ.lambda_s12));
    if (request.solve != Pm1Solve::Forward) {
        out.residual = std::abs(out.prob_combined - request.target_probability);
    }

    // Sweep B2/B1 ratio (log-spaced from 1x to max(10000x, 2x current ratio))
    const double cur_ratio = std::max(1.0, out.resolved_b2 / std::max(1.0, out.resolved_b1));
    const double max_ratio = std::min(1e8, std::max(10000.0, cur_ratio * 2.5));
    constexpr int sweep_steps = 40;
    out.sweep.reserve(sweep_steps + 1);
    for (int i = 0; i <= sweep_steps; ++i) {
        const double r = std::pow(max_ratio, double(i) / double(sweep_steps));
        const auto s = evaluate_pm1_integral(
            take_away, b_min, b_cofactor, b1, b1 * r, r > 1.0,
            request.use_ecm_t_level, request.ecm_t_level_bits, nullptr);
        out.sweep.push_back({std::log10(r), s.prob_s1, s.prob_s12});
    }

    std::ostringstream csv;
    csv.imbue(std::locale::classic());
    csv << "factor_bits,pm1_stage1,pm1_combined,ecm_weighted_combined\n";
    for (const auto& pt : out.by_size) {
        csv << std::fixed << std::setprecision(3) << pt.bits << ','
            << std::setprecision(8) << pt.stage1 << ','
            << pt.combined << ',' << pt.weighted_combined << '\n';
    }
    out.csv = csv.str();
    return out;
}

} // namespace ecmgui::probability_ui
