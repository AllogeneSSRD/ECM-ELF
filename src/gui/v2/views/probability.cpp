#include "../app.h"
#include "../../shared/bound_display.h"
#include "../../shared/task_display.h"
#include "../../../io/worktodo_selection.h"
#include "../ui/curve_selector.h"
#include "../ui/presentation.h"
#include "ecm/platform/log_scan.h"
#include "ecm/stage2/probability.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <sstream>
#include <string_view>
#include <tuple>

namespace ecmgui_v2 {
double App::ProbabilityPlan::display_level(double bits,bool digits,bool increase) {
    if(!digits||bits==0)return bits;
    // Differences cancel the midpoint offset used for absolute factor sizes.
    return increase?bits/std::log2(10.):ecmgui::probability_ui::size_from_bits(bits,true);
}

double App::ProbabilityPlan::input_level(double value,bool digits,bool increase) {
    if(!digits||value==0)return value;
    return increase?value*std::log2(10.):ecmgui::probability_ui::bits_from_size(value,true);
}

namespace {
using namespace ecmgui::probability_ui;
using Plan = App::ProbabilityPlan;

void draw_t_level_batch(const ecmgui::probability_ui::Parameters& batch,bool zh) {
    ImGui::TextWrapped(ui::text("t_level.batch_formatted",zh),batch.curves,
        ecmgui::format_rounded_bound(batch.b1).c_str(),
        ecmgui::format_rounded_bound(ecmgui::probability_ui::effective_b2(batch)).c_str(),batch.effective_divisor);
}

void level_summary(const TLevelResult& r,bool zh,bool digits) {
    if(r.request.starting_level>0)ImGui::TextWrapped("%s",ui::text("t_level.estimated",zh));
    const auto format=[digits](const std::optional<double>& level) {
        char value[32]="--";
        if(level)std::snprintf(value,sizeof(value),"%.2f",Plan::display_level(*level,digits));
        return std::string(value);
    };
    ImGui::TextWrapped(ui::text(digits?"t_level.summary_digits":"t_level.summary",zh),
        format(r.previous_level).c_str(),format(r.batch_level).c_str(),format(r.total_level).c_str());
    if(r.previous_level&&r.total_level)ImGui::TextWrapped(ui::text(digits?"t_level.gain_digits":"t_level.gain",zh),
        Plan::display_level(*r.total_level-*r.previous_level,digits,true));
    if(!r.already_sufficient)draw_t_level_batch(r.batch,zh);
    if(r.request.solve!=TLevelSolve::Forward)ImGui::TextWrapped(ui::text(digits?"t_level.target_summary_digits":"t_level.target_summary",zh),
        Plan::display_level(r.target_level,digits));
    if(r.already_sufficient)ImGui::TextWrapped("%s",ui::text("t_level.already_sufficient",zh));
}

void show_size_units(double value,bool digits,bool zh) {
    const auto bits=bits_from_size(value,digits);
    ImGui::Text(ui::text("probability.dual_units",zh),size_from_bits(bits,true),bits);
}

void level_chart(const TLevelResult& r,bool zh,bool digits) {
    const auto colors=ui::palette(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg).x>.5f);
    std::vector<ui::ChartSeries> lines{
        {ui::text("t_level.prior_miss",zh),colors.stage1,{}},
        {ui::text("t_level.total_miss",zh),colors.stage2,{}}
    };
    for(const auto& point:r.points){
        const double x=Plan::display_level(point.bits,digits);
        lines[0].points.push_back({x,ui::percent(point.previous_miss)});
        lines[1].points.push_back({x,ui::percent(point.total_miss)});
    }
    if(r.total_level)lines[1].vertical_marker_x=Plan::display_level(*r.total_level,digits);
    ui::ChartFormat fmt{true,true,"%.2f","%.2f%%"};
    fmt.draw_x_tooltip=[=](double x){show_size_units(x,digits,zh);};
    ui::chart("t-level-miss",lines,ui::text(digits?"factor_digits":"factor_bits",zh),ui::text("t_level.miss_axis",zh),zh,100,200,fmt);
}

void factor_summary(const Result& r,bool zh) {
    ImGui::TextWrapped(ui::text(r.request.decimal_digits?"probability.snapshot_digits":"probability.snapshot_parameters_formatted",zh),
        ecmgui::format_rounded_bound(r.parameters.b1).c_str(),ecmgui::format_rounded_bound(effective_b2(r.parameters)).c_str(),
        r.parameters.curves,size_from_bits(r.parameters.factor_bits,r.request.decimal_digits));
    ImGui::TextWrapped(ecmgui_v2::ui::text("probability.stage_summary",zh),ui::percent(r.probability.stage1),ui::percent(r.probability.combined),ui::percent(r.probability.conditional));
    ImGui::TextWrapped(ecmgui_v2::ui::text("probability.selected_summary",zh),ui::percent(r.probability.selected),ui::percent(cumulative(r.probability.selected,r.parameters.curves)));
}

void show_solution(const Result& r,bool zh) {
    if(r.request.solve!=Solve::Forward){
        const bool solved_bound=r.request.solve==Solve::B1||r.request.solve==Solve::B2;
        char value[64];std::snprintf(value,sizeof(value),r.request.solve==Solve::Curves?"%.0f":"%.12g",r.solved_value);
        const auto shown=solved_bound?ecmgui::format_rounded_bound(r.solved_value):std::string(value);
        ImGui::TextWrapped(ui::text("probability.solution_summary",zh),shown.c_str(),ui::percent(r.residual),r.lower_bound_sufficient?ui::text("lower_bound_sufficient",zh):"");}
}

void factor_chart(const Result& r,bool zh,int& i) {
    const std::vector<Point>* series[]{&r.sizes,&r.size_totals,&r.curve_counts};
    const char* labels[]{ecmgui_v2::ui::text("per_curve_probability_size",zh),ecmgui_v2::ui::text("cumulative_probability_size",zh),ecmgui_v2::ui::text("cumulative_probability_curves",zh)};
    if(ImGui::BeginCombo("##series",labels[i])){
        for(int k=0;k<3;++k)if(ImGui::Selectable(labels[k],i==k))i=k;
        ImGui::EndCombo();
    }
    const auto colors=ui::palette(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg).x>.5f);
    {ImGui::PushID(i);
        std::vector<ui::ChartSeries> lines{{"S1",colors.stage1,{}},{"S1+S2",colors.stage2,{}},{ecmgui_v2::ui::text("probability.stage2_given_stage1_missed",zh),colors.warning,{}}};
        for(const auto& v:*series[i]){lines[0].points.push_back({v.x,ui::percent(v.stage1)});lines[1].points.push_back({v.x,ui::percent(v.combined)});lines[2].points.push_back({v.x,ui::percent(v.conditional)});}
        ui::ChartFormat fmt{true,true,"%.0f","%.6g%%"};
        fmt.draw_x_tooltip=[i,zh,digits=r.request.decimal_digits,bits=r.parameters.factor_bits](double x){
            if(i==2){
                ImGui::Text("%s  %.0f",ui::text("curves",zh),x);
                show_size_units(bits,false,zh);
            }else show_size_units(x,digits,zh);
        };
        ui::chart("probability",lines,i==2?ui::text("curves",zh):ui::text(r.request.decimal_digits?"factor_digits":"factor_bits",zh),
                  ui::text("probability.axis_percent",zh),zh,100,180,fmt);
        ImGui::PopID();}
}

bool tf_only(const Plan& plan) {
    return plan.mode!=Plan::Mode::Batch && plan.goal==Plan::Goal::Trial;
}

bool valid_factors(std::string_view list) {
    if(list.empty())return true;
    for(;;){
        const auto end=list.find(',');
        auto factor=list.substr(0,end);
        const auto first=factor.find_first_not_of(" \t");
        if(first==factor.npos)return false;
        factor=factor.substr(first,factor.find_last_not_of(" \t")-first+1);
        if(factor.find_first_not_of("0123456789")!=factor.npos)return false;
        const auto nonzero=factor.find_first_not_of('0');
        if(nonzero==factor.npos||factor.substr(nonzero)=="1")return false;
        if(end==list.npos)return true;
        list.remove_prefix(end+1);
    }
}

const char* validate_context(const Plan& plan) {
    unsigned exponent=0;
    if(*plan.exponent && (!ecm_log::number(std::string_view(plan.exponent),exponent)||exponent<2))
        return "probability.bad_exponent";
    if(!valid_factors(plan.factors))return "probability.bad_factors";
    if(plan.trial==Plan::Trial::Known && (!std::isfinite(plan.tf_depth)||plan.tf_depth<=0))
        return "probability.bad_depth";
    return nullptr;
}

// The generator accepts incomplete templates. Queue previews require an explicit
// count and must not silently ignore malformed sigma or known-factor fields.
bool valid_batch_tail(std::string_view row,const ecmgui::GenTask& input) {
    const auto quote=row.find('"');
    if(quote!=row.npos){
        if(row.back()!='"'||row.find('"',quote+1)!=row.size()-1)return false;
        const auto factors=row.substr(quote+1,row.size()-quote-2);
        if(!valid_factors(factors))return false;
        const auto comma=row.substr(0,quote).find_last_not_of(" \t");
        if(comma==row.npos||row[comma]!=',')return false;
        row=row.substr(0,comma);
    }
    const auto equals=row.find('=');
    if(equals==row.npos)return false;
    const auto first=equals+1;
    const auto end=row.find(',',first);
    if(end==row.npos)return false;
    const bool aid_slot=!input.aid.empty()||row.substr(first,end-first).find_first_not_of(" \t")==row.npos;
    const size_t fields=6u+unsigned(aid_slot)+unsigned(!input.fft_hint.empty());
    for(size_t i=0;i<fields;++i){
        const auto comma=row.find(',');
        if(comma==row.npos)return false;
        row.remove_prefix(comma+1);
    }
    const auto comma=row.find(',');
    uint32_t count=0;
    if(!ecm_log::number(ecm_config::trim(std::string(row.substr(0,comma))),count)||
       !count||count!=input.curves)return false;
    if(comma==row.npos)return true;
    row.remove_prefix(comma+1);
    const auto extra=row.find(',');
    if(extra!=row.npos&&row.find_first_not_of(", \t",extra)!=row.npos)return false;
    const auto sigma=ecm_config::trim(std::string(row.substr(0,extra)));
    uint64_t value=0;
    return sigma.empty()||ecm_log::number(sigma,value);
}

// Read only explicit Mersenne batches. Never import an AID or open a save file.
bool read_batch(const std::string& row,App::ProbabilityTask& task) {
    if(row.size()>16384||row.find('\0')!=row.npos)return false;
    const bool saved=row.compare(0,10,"ECMSTAGE1=")==0;
    if(!saved&&row.compare(0,5,"ECM2=")&&row.compare(0,4,"ECM="))return false;
    const auto display=ecmgui::task_display(row);
    if(!display.valid||!display.curves||display.curves>UINT32_MAX||
       display.mersenne_bits<2||display.mersenne_bits>UINT32_MAX)return false;
    std::string normalized=row;
    if(saved){
        // The generator writes "..._<B1>.save",B2,skip,count. Normalize that
        // representation for the existing GUI assignment reader.
        const auto start=row.find('"');
        if(start==row.npos||!start||row[start-1]!=',')return false;
        const auto end=row.find('"',start+1);
        if(end==row.npos||end<start+7||row.compare(end-5,6,".save\"")||row.substr(end+1,1)!=",")return false;
        const auto suffix=row.rfind('_',end);
        if(suffix==row.npos||suffix<=start||suffix+1>=end-5)return false;
        const auto save=row.substr(start+1,end-start-1);
        const auto name=ecm_prpcf::upper(save.substr(save.find_last_of("/\\")+1));
        if(name.rfind("E_",0)==0||name.rfind("ED_",0)==0)task.profile=1;
        else if(name.rfind("M0_",0)==0)task.profile=0;
        else if(name.rfind("M2_",0)==0)task.profile=5;
        else if(name.rfind("M3_",0)==0)task.profile=4;
        const auto skip=row.find(',',end+2);
        if(skip==row.npos)return false;
        const auto count=row.find(',',skip+1);
        uint64_t ignored=0;
        if(count==row.npos||!ecm_log::number(row.substr(skip+1,count-skip-1),ignored))return false;
        normalized="ECM2="+row.substr(10,start-10)+row.substr(suffix+1,end-5-suffix-1)+
                   row.substr(end+1,skip-end-1)+row.substr(count);
    }
    ecmgui::GenTask input;
    std::string error;
    if(!ecmgui::parse_assignment(normalized,0,input,error)||input.k!="1"||input.b!="2"||input.c!="-1"||
       input.n!=static_cast<long long>(display.mersenne_bits)||input.curves!=static_cast<long long>(display.curves))
        return false;
    if(!valid_batch_tail(normalized,input))return false;
    if(!ecm_log::number(input.b1,task.b1)||!ecm_log::number(input.b2,task.b2)||
       task.b1<2||task.b1>1e18||std::floor(task.b1)!=task.b1||task.b2>1e18||
       (task.b2!=0&&task.b2<task.b1)||std::floor(task.b2)!=task.b2)return false;
    task.exponent=static_cast<unsigned>(input.n);
    task.curves=static_cast<unsigned>(input.curves);
    for(const auto& factor:input.factors){
        if(!task.factors.empty())task.factors+=',';
        task.factors+=factor;
    }
    return task.factors.size()<sizeof(Plan::factors)&&valid_factors(task.factors);
}

using AnyFactor = App::AnyFactorEstimate;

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

void fill_poisson(AnyFactor& out, double lambda) {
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

AnyFactor estimate_any_factor(const Plan& plan, const App::ProbabilityOutput& out) {
    AnyFactor result;
    unsigned exponent = 0;
    const bool has_p = *plan.exponent != '\0' && ecm_log::number(std::string_view(plan.exponent), exponent) && exponent >= 2;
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
    const bool tf_unknown = plan.trial == Plan::Trial::Unknown;
    if (tf_unknown && tf_only(plan)) {
        result.reason = "probability.any_factor.need_tf";
        return result;
    }
    if (plan.trial == Plan::Trial::None) {
        if (!has_p) {
            result.reason = "probability.any_factor.need_exponent";
            return result;
        }
        b_min = b_p;
        result.lower_clamped_by_p = true;
    } else if (plan.trial == Plan::Trial::Known) {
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
        result.method = AnyFactor::Method::TrialRange;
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
            result.status = AnyFactor::Status::Zero;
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
        result.status = AnyFactor::Status::Available;
        return result;
    }

    result.method = AnyFactor::Method::EcmIntegral;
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
        result.status = AnyFactor::Status::Zero;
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
        result.status = AnyFactor::Status::Zero;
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

    // Trim the dead lower tail where prior ECM survival exp(-hp) < exp(-40) ~ 4e-18.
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

    // Change variable u = ln(b), so db / b = du over [ln(b_eff_min), ln(b_max)].
    const double u0 = std::log(b_eff_min);
    const double u1 = std::log(b_max);
    if (u1 - u0 < 1e-12) {
        result.status = AnyFactor::Status::Zero;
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

    // Build t-level -> P(any new factor) curve using the planned batch's curve shape.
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
    result.status = AnyFactor::Status::Available;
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
            if (std::isinf(h)) {
                hp = h;
                break;
            }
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

// The existing models describe a specified factor size and ECM coverage.
// TF and target annotations are independent of both model requests.
void calculate_snapshot(const Plan& plan,Request factor,TLevelRequest level,App::ProbabilityOutput& out) {
    if(const auto error=validate_context(plan)){out.error=error;return;}
    if(tf_only(plan)){
        const bool increase=plan.mode==Plan::Mode::Increase;
        if(increase && plan.trial==Plan::Trial::Unknown){out.error="probability.need_tf";return;}
        const double start=plan.trial==Plan::Trial::Known?plan.tf_depth:0;
        const double target=increase?start+plan.tf_increase:plan.tf_target;
        if(!std::isfinite(target)||target<start||target<=0||(increase&&plan.tf_increase<=0)){
            out.error="probability.bad_target";return;
        }
        out.planned_tf=target;
        out.any_factor=estimate_any_factor(plan,out);
        return;
    }
    if(plan.history!=Plan::History::Batches)level.history.clear();
    if(plan.history!=Plan::History::Level)level.starting_level=0;
    else if(level.starting_level==0){out.error="t_level.error.invalid_starting_level";return;}
    level.batch=factor.parameters;
    level.relative_target=plan.mode==Plan::Mode::Increase;
    if(level.relative_target)level.target=plan.level_increase;
    level.solve=plan.mode==Plan::Mode::Batch?TLevelSolve::Forward:plan.solve;

    // Only one solver owns the batch. Keep the editable inputs intact.
    if(level.solve!=TLevelSolve::Forward){
        out.t_level_result=calculate_t_level(level);
        out.t_level_ready=true;
        if(!out.t_level_result.error.empty())return;
        if(out.t_level_result.already_sufficient){
            out.any_factor=estimate_any_factor(plan,out);
            return;
        }
        factor.solve=Solve::Forward;
        factor.parameters=out.t_level_result.batch;
    }
    out.probability_result=calculate(factor);
    out.probability_ready=true;
    if(level.solve==TLevelSolve::Forward){
        if(factor.solve!=Solve::Forward){
            if(!out.probability_result.error.empty())return;
            level.batch=out.probability_result.parameters;
        }
        out.t_level_result=calculate_t_level(level);
        out.t_level_ready=true;
    }
    if(out.probability_ready&&out.t_level_ready&&
       out.probability_result.error.empty()&&out.t_level_result.error.empty()){
        out.specified_total=compute_specified_total(out.probability_result.parameters,out.t_level_result);
    }
    out.any_factor=estimate_any_factor(plan,out);
}

// Match the current form, never rendered strings or rounded labels. Only active
// drafts belong in a view's identity, so switching methods is reversible.
std::string snapshot_key(const App& app) {
    const auto& plan=app.probability_plan;
    const auto& factor=app.probability_request;
    const auto& level=app.t_level_request;
    std::ostringstream key;
    key.imbue(std::locale::classic());
    key<<std::hexfloat;
    const auto fields=[&](const auto&... values){((key<<values<<' '),...);};
    const auto batch=[&](const Parameters& p){
        fields(p.factor_bits,p.b1,p.b2,p.b2_ratio,p.curves,p.effective_divisor,
               p.stage2,p.ratio_mode,int(p.scope));
    };
    fields(std::quoted(plan.exponent),std::quoted(plan.factors),int(plan.trial),int(plan.history),int(plan.mode));
    if(plan.trial==Plan::Trial::Known)fields(plan.tf_depth);
    if(plan.history==Plan::History::Level)fields(level.starting_level);
    if(plan.history==Plan::History::Batches){
        fields(level.history.size());
        for(const auto& item:level.history)batch(item);
    }
    if(plan.mode!=Plan::Mode::Batch){
        fields(int(plan.goal));
        const bool relative=plan.mode==Plan::Mode::Increase;
        if(tf_only(plan)){
            fields(relative?plan.tf_increase:plan.tf_target);
            return key.str();
        }
        fields(int(plan.solve),relative?plan.level_increase:level.target);
    }else{
        fields(int(factor.solve),factor.target,factor.cumulative_target);
    }
    batch(factor.parameters);
    fields(factor.decimal_digits,factor.auto_curves_range,factor.size_min,factor.size_max,factor.curves_max);
    return key.str();
}

void publish_snapshot(App& app,App::ProbabilityOutput out,bool cached) {
    auto& plan=app.probability_plan;
    app.probability_ready=out.probability_ready;
    app.t_level_ready=out.t_level_ready;
    app.probability_result=std::move(out.probability_result);
    app.t_level_result=std::move(out.t_level_result);
    plan.error=std::move(out.error);
    plan.planned_tf=out.planned_tf;
    plan.specified_total=out.specified_total;
    plan.any_factor=std::move(out.any_factor);
    plan.dirty=false;
    app.probability_cached=cached;
}

struct Page {
    App& app;
    bool zh;
    Plan& plan;
    Request& request;
    Parameters& params;
    TLevelRequest& level;
    bool force=false;

    Page(App& a,bool chinese): app(a),zh(chinese),plan(a.probability_plan),
        request(a.probability_request),params(request.parameters),level(a.t_level_request) {}

    const char* tr(const char* key) const { return ui::text(key,zh); }
    const char* size_unit(bool digits) const { return digits?tr("probability.result_digits"):" bit"; }
    bool level_digits() const { return app.state.ui_probability_t_level_digits; }
    const char* error_text(const std::string& key) const {
        if(level_digits()&&key=="t_level.error.invalid_starting_level")return tr("t_level.error.invalid_starting_level_digits");
        if(level_digits()&&key=="t_level.error.invalid_t_level_target")return tr("t_level.error.invalid_t_level_target_digits");
        return tr(key.c_str());
    }

    // Wrap each group within the available docking region.
    template<class T>
    void choices(const char* id,T& value,std::initializer_list<const char*> labels,int offset=0) {
        ImGui::PushID(id);
        const float right=ImGui::GetCursorScreenPos().x+ImGui::GetContentRegionAvail().x;
        int index=offset;
        for(const auto label:labels){
            const float width=ImGui::CalcTextSize(label).x+2*ImGui::GetStyle().FramePadding.x;
            if(index>offset && ImGui::GetItemRectMax().x+ImGui::GetStyle().ItemSpacing.x+width<=right)
                ImGui::SameLine();
            const bool active=static_cast<int>(value)==index;
            if(active)ImGui::PushStyleColor(ImGuiCol_Button,ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
            if(ImGui::Button(label)&&!active){value=static_cast<T>(index);plan.change();}
            if(active)ImGui::PopStyleColor();
            ++index;
        }
        ImGui::PopID();
    }

    void number(const char* label,double& value,const char* format="%.2f") {
        if(ImGui::InputDouble(label,&value,0,0,format))plan.change();
    }
    void compact_number(const char* label,double& value) {
        ImGui::SetNextItemWidth(std::min(ImGui::GetContentRegionAvail().x*.45f,ImGui::GetFontSize()*9));
        number(label,value);
    }
    void level_input(const char* label,double& bits,bool increase=false) {
        double value=Plan::display_level(bits,level_digits(),increase);
        ImGui::SetNextItemWidth(std::min(ImGui::GetContentRegionAvail().x*.45f,ImGui::GetFontSize()*9));
        if(ImGui::InputDouble(tr(label),&value,0,0,"%.4f")){
            bits=Plan::input_level(value,level_digits(),increase);
            plan.change();
        }
    }
    void target_context() {
        if(ImGui::CollapsingHeader(tr("probability.context"))){
            const std::string old_exponent=plan.exponent, old_factors=plan.factors;
            ui::CompactFormAudit audit;
            {
                ui::CompactForm form("target-context",audit);
                form.field("p",tr("probability.exponent"),[&]{
                    ImGui::InputTextWithHint("##p",tr("probability.exponent_hint"),plan.exponent,sizeof(plan.exponent));
                });
                form.field("factors",tr("worker.known_factors"),[&]{
                    ImGui::InputTextWithHint("##factors","q1, q2, ...",plan.factors,sizeof(plan.factors));
                });
            }
            app.switch_probability_history(old_exponent,old_factors);
            ImGui::TextWrapped("%s",tr("probability.input_hint"));
            if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",tr("probability.context_hint"));
        }
    }

    void completed_work() {
        ImGui::SeparatorText(tr("probability.completed"));
        choices("tf-history",plan.trial,{tr("probability.tf_unknown"),tr("probability.tf_none"),tr("probability.tf_known")});
        if(plan.trial==Plan::Trial::Known)compact_number(tr("probability.tf_depth"),plan.tf_depth);
        choices("history",plan.history,{tr("probability.no_ecm"),tr("t_level.known"),tr("t_level.history")});
        if(plan.history==Plan::History::Level){
            level_input(level_digits()?"t_level.starting_digits":"t_level.starting_level",level.starting_level);
            ImGui::TextWrapped("%s",tr("t_level.estimate_hint"));
        }
        if(plan.history==Plan::History::Batches)history();
    }

    void imports() {
        if(ImGui::Button(tr("probability.import"))){
            app.read_probability_tasks();
            ImGui::OpenPopup("queue-preview");
        }
        const auto area=ImGui::GetWindowViewport()->WorkSize;
        ImGui::SetNextWindowSizeConstraints({0,0},{area.x*.94f,area.y*.72f});
        if(!ImGui::BeginPopup("queue-preview",ImGuiWindowFlags_HorizontalScrollbar))return;
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX()+ImGui::GetFontSize()*31);
        ImGui::TextUnformatted(tr("probability.import_hint"));
        if(app.probability_incomplete)ImGui::TextUnformatted(tr("probability.partial_list"));
        if(app.probability_tasks.empty())ImGui::TextUnformatted(tr("probability.no_tasks"));
        ImGui::PopTextWrapPos();
        ImGuiListClipper clipper;
        clipper.Begin(static_cast<int>(app.probability_tasks.size()));
        while(clipper.Step())for(int i=clipper.DisplayStart;i<clipper.DisplayEnd;++i){
            const auto& task=app.probability_tasks[i];
            ImGui::PushID(&task);
            const auto label="#"+std::to_string(task.worker)+"   M"+std::to_string(task.exponent)+
                "   B1 "+ecmgui::format_rounded_bound(task.b1)+"   B2 "+
                (task.b2?ecmgui::format_rounded_bound(task.b2):tr("probability.unresolved"))+
                "   × "+std::to_string(task.curves)+"   "+ecmgui::curve_presets[task.profile].label;
            if(ImGui::Selectable(label.c_str()))app.import_probability_task(task);
            if(ImGui::IsItemHovered())ImGui::SetTooltip(tr("probability.source_line"),task.line);
            ImGui::PopID();
        }
        ImGui::EndPopup();
    }

    void history() {
        auto& rows=level.history;
        const float right=ImGui::GetCursorScreenPos().x+ImGui::GetContentRegionAvail().x;
        const auto next=[&](const char* label){
            if(ImGui::GetItemRectMax().x+ImGui::GetStyle().ItemSpacing.x+
               ImGui::CalcTextSize(label).x+2*ImGui::GetStyle().FramePadding.x<=right)
                ImGui::SameLine();
            return ImGui::SmallButton(label);
        };
        if(rows.empty())ImGui::TextWrapped("%s",tr("probability.history_empty"));
        std::optional<size_t> removed;
        for(size_t i=0;i<rows.size();++i){
            ImGui::PushID(static_cast<int>(i));
            ImGui::TextDisabled("#%zu",i+1);
            ImGui::SameLine();
            ImGui::BeginDisabled(tf_only(plan));
            if(ImGui::SmallButton(tr("probability.load_batch"))){
                // Load only the batch controls, preserving the factor analysis settings.
                auto copy=rows[i];
                copy.factor_bits=params.factor_bits;
                copy.scope=copy.stage2?params.scope:Scope::Stage1;
                params=copy;
                app.probability_profile=ecmgui::custom_curve_profile;
                plan.change();
            }
            if(next(tr("probability.replace_batch"))){rows[i]=params;plan.change();}
            ImGui::EndDisabled();
            if(next(tr("t_level.remove_history")))removed=i;
            ImGui::PopID();
            draw_t_level_batch(rows[i],zh);
        }
        // Keep IDs unique until the frame ends, including keyboard activation.
        if(removed){
            rows.erase(rows.begin()+*removed);
            plan.change();
        }
    }

    std::optional<double> history_depth() const {
        if(plan.goal==Plan::Goal::Trial){
            if(plan.trial==Plan::Trial::None)return 0.;
            if(plan.trial==Plan::Trial::Known&&plan.tf_depth>0)return plan.tf_depth;
            return std::nullopt;
        }
        if(plan.history==Plan::History::Level&&level.starting_level>0)return level.starting_level;
        // A result may belong to a previous edit. Only use a baseline for
        // exactly the completed rows that are still selected.
        const auto& r=app.t_level_result;
        if(plan.history!=Plan::History::Batches||level.history.empty()||
           !app.t_level_ready||!r.error.empty()||!r.previous_level)return std::nullopt;
        const auto fields=[](const Parameters& p){
            return std::tie(p.factor_bits,p.b1,p.b2,p.b2_ratio,p.curves,p.effective_divisor,p.stage2,p.ratio_mode,p.scope);
        };
        if(!std::equal(level.history.begin(),level.history.end(),r.request.history.begin(),r.request.history.end(),
                       [&](const auto& a,const auto& b){return fields(a)==fields(b);}))return std::nullopt;
        return r.previous_level;
    }

    void switch_target_input(bool relative) {
        if(const auto start=history_depth();start&&std::isfinite(*start)){
            const bool tf=plan.goal==Plan::Goal::Trial;
            auto& target=tf?plan.tf_target:level.target;
            auto& increase=tf?plan.tf_increase:plan.level_increase;
            // Both drafts are in bits. Absolute and relative display units
            // already have their respective conversions in level_input.
            if(relative){
                if(target!=0)increase=target-*start;
            }else if(target-*start!=increase)target=*start+increase;
        }
        plan.change();
    }

    void targets() {
        ImGui::SeparatorText(tr("probability.planned"));
        bool target=plan.mode!=Plan::Mode::Batch;
        if(target)app.probability_relative=plan.mode==Plan::Mode::Increase;
        choices("mode",target,{tr("probability.run"),tr("probability.depth")});
        if(!target){
            plan.mode=Plan::Mode::Batch;
            return;
        }
        const float right=ImGui::GetCursorScreenPos().x+ImGui::GetContentRegionAvail().x;
        choices("goal",plan.goal,{"t-level",tr("probability.tf_depth")});
        const auto label=tr("probability.relative");
        if(ImGui::GetItemRectMax().x+ImGui::GetStyle().ItemSpacing.x+ui::checkbox_width(label)<=right)
            ImGui::SameLine();
        if(ui::checkbox(label,&app.probability_relative))switch_target_input(app.probability_relative);
        const bool relative=app.probability_relative;
        plan.mode=relative?Plan::Mode::Increase:Plan::Mode::Target;
        if(tf_only(plan)){
            compact_number(relative?tr("t_level.increase"):tr("probability.tf_target"),relative?plan.tf_increase:plan.tf_target);
            ImGui::TextWrapped("%s",tr("probability.tf_hint"));
            return;
        }
        if(relative)level_input(level_digits()?"t_level.increase_digits":"t_level.increase",plan.level_increase,true);
        else level_input(level_digits()?"t_level.target_digits":"t_level.target",level.target);
        ImGui::TextDisabled("%s",tr("probability.solve"));
        choices("level-solve",plan.solve,{tr("curves"),"B1","B2",tr("t_level.recommend")},1);
    }


    bool curve_picker(){
        if(ImGui::GetContentRegionAvail().x>=22*ImGui::GetFontSize())
            return ui::curve_buttons("curve-profile",app.probability_profile,false,zh,app.probability_curve_controls);
        app.probability_curve_controls.clear();
        const auto label=[&](int index){
            if(index==ecmgui::custom_curve_profile)return std::string("D_eff = ")+std::to_string(params.effective_divisor);
            const auto& preset=ecmgui::curve_presets[index];
            return std::string(preset.edwards?"Edwards  ":"Montgomery  ")+preset.label;
        };
        ImGui::SetNextItemWidth(-1);
        bool changed=false;
        if(ImGui::BeginCombo("##profile",label(app.probability_profile).c_str())){
            for(int i:{1,2,6,7,0,3,5,4})
                if(ImGui::Selectable(label(i).c_str(),app.probability_profile==i)){
                    app.probability_profile=i;
                    changed=true;
                }
            ImGui::EndCombo();
        }
        return changed;
    }

    void batch() {
        if(curve_picker()){
            params.effective_divisor=ecmgui::curve_divisor(app.probability_profile,app.probability_empirical);
            plan.change();
        }
        {
            const bool narrow=ImGui::GetContentRegionAvail().x<22*ImGui::GetFontSize();
            const auto stage2_label=narrow?"Stage 2":tr("probability.stage2_enabled");
            const auto ratio_label=tr(narrow?"probability.ratio_short":"use_b2_b1_ratio");
            const auto decimal_label=tr(narrow?"probability.digits_short":"decimal_digits");
            const auto size_label=tr(narrow?"factor_size":request.decimal_digits?"factor_digits":"factor_bits");
            ui::CompactForm form("probability-fields",app.probability_form);
            form.field("curves",tr("curves"),[&]{number("##count",params.curves,"%.0f");});
            form.field("b1","B1",[&]{number("##bound",params.b1,"%.0f");},stage2_label,[&]{
                if(ui::checkbox(stage2_label,&params.stage2)){
                    if(!params.stage2)params.scope=Scope::Stage1;
                    else params.scope=Scope::Combined;
                    plan.change();
                }
            });
            if(params.stage2)form.field("b2",params.ratio_mode?"B2/B1":"B2",[&]{
                if(params.ratio_mode)number("##ratio",params.b2_ratio,"%.8g");
                else number("##absolute",params.b2,"%.0f");
            },ratio_label,[&]{
                const double previous=effective_b2(params);
                if(ui::checkbox(ratio_label,&params.ratio_mode)){
                    app.state.ui_probability_ratio=params.ratio_mode;
                    if(std::isfinite(previous)&&params.b1>0){
                        if(params.ratio_mode)params.b2_ratio=previous/params.b1;
                        else params.b2=std::round(previous);
                    }
                    plan.change();
                }
            });
            form.field("size",size_label,[&]{
                double size=size_from_bits(params.factor_bits,request.decimal_digits);
                if(ImGui::InputDouble("##size",&size,0,0,"%.6g")){
                    params.factor_bits=bits_from_size(size,request.decimal_digits);
                    plan.change();
                }
            },decimal_label,[&]{
                bool digits=request.decimal_digits;
                if(ui::checkbox(decimal_label,&digits))app.set_factor_digits(digits);
            });
        }
        if(!params.stage2&&params.b2==0)
            ImGui::TextWrapped("%s",tr("probability.pending_b2"));
        if(params.stage2&&params.ratio_mode)
            ImGui::TextDisabled("B2 = %s",ecmgui::format_rounded_bound(effective_b2(params)).c_str());
        if(plan.history==Plan::History::Batches){
            ImGui::BeginDisabled(level.history.size()>=max_t_level_batches||!(params.curves>0));
            if(ImGui::Button(tr("t_level.add_history"))){level.history.push_back(params);plan.change();}
            ImGui::EndDisabled();
            ImGui::TextWrapped("%s",tr("probability.history_hint"));
        }
    }

    void advanced() {
        if(plan.mode==Plan::Mode::Batch && request.solve!=Solve::Forward)
            ImGui::TextWrapped("%s",tr("probability.inverse_active"));
        if(!ImGui::CollapsingHeader(tr("probability.advanced")))return;
        {
            ui::CompactFormAudit audit;
            ui::CompactForm form("divisor",audit,false);
            form.field("divisor","D_eff",[&]{
                if(ImGui::InputDouble("##custom",&params.effective_divisor,0,0,"%.8g")){
                    app.probability_profile=ecmgui::custom_curve_profile;
                    plan.change();
                }
            },tr("use_stage1_empirical_calibration"),[&]{
                if(ui::checkbox(tr("use_stage1_empirical_calibration"),&app.probability_empirical)
                   &&app.probability_profile<ecmgui::custom_curve_profile){
                    params.effective_divisor=ecmgui::curve_divisor(app.probability_profile,app.probability_empirical);
                    plan.change();
                }
            });
        }
        ImGui::TextWrapped("%s",tr("probability.edwards_divisor_note"));
        if(params.stage2)
            choices("scope",params.scope,{"Stage 1",tr("combined"),tr("probability.stage2_conditional")});
        if(plan.mode==Plan::Mode::Batch){
            choices("factor-solve",request.solve,{tr("forward"),tr("curves"),tr("factor_size"),"B1","B2","D_eff"});
            if(request.solve!=Solve::Forward){
                ui::CompactFormAudit audit;
                ui::CompactForm form("factor-target",audit,false);
                form.field("target",tr("probability.target_percent"),[&]{
                    double target=ui::percent(request.target);
                    if(ImGui::InputDouble("##target",&target,0,0,"%.6g%%")){
                        request.target=ui::probability(target);
                        plan.change();
                    }
                },tr("cumulative_target"),[&]{
                    if(ui::checkbox(tr("cumulative_target"),&request.cumulative_target))plan.change();
                });
            }
        }
        if(ImGui::TreeNode(tr("plot_range"))){
            ui::CompactFormAudit audit;
            {
                ui::CompactForm form("probability-range",audit);
                form.field("min",tr("size_min"),[&]{number("##min",request.size_min,"%.8g");});
                form.field("max",tr("size_max"),[&]{number("##max",request.size_max,"%.8g");});
                form.field("curves-max",tr("curves_max"),[&]{
                    ImGui::BeginDisabled(request.auto_curves_range);
                    number("##limit",request.curves_max,"%.0f");
                    ImGui::EndDisabled();
                },
                    tr("auto_curves_range"),[&]{
                        if(ui::checkbox(tr("auto_curves_range"),&request.auto_curves_range))plan.change();
                    });
            }
            ImGui::TreePop();
        }
    }

    struct DetectionReadout {
        std::string batch;
        std::string total;
        const char* hint;
    };

    // The card, tooltip and clipboard share the same snapshot and percent formatting.
    DetectionReadout detection_readout() const {
        const auto& factor=app.probability_result;
        const auto& level_result=app.t_level_result;
        const auto& p=factor.parameters;
        const auto percent=[](double value,int precision){
            std::ostringstream text;
            text.imbue(std::locale::classic());
            text<<std::setprecision(precision)<<value<<'%';
            return text.str();
        };
        const auto batch=percent(ui::percent(cumulative(factor.probability.selected,p.curves)),6);
        const auto display=[&](const std::string& total,const char* hint){
            return DetectionReadout{batch+tr("probability.batch_suffix"),total+tr("probability.total_suffix"),tr(hint)};
        };
        if(plan.history==Plan::History::None)
            return display(batch,"probability.no_previous");
        if(p.stage2&&p.scope!=Scope::Combined)
            return display("—","probability.total_scope");
        if(!app.t_level_ready||!level_result.error.empty()||level_result.already_sufficient)
            return display("—","probability.total_missing");
        if(!plan.specified_total.has_value()||!std::isfinite(*plan.specified_total))
            return display("—","probability.total_missing");
        return display(percent(ui::percent(*plan.specified_total),6),"probability.total_sample");
    }

    std::string summary() const {
        std::ostringstream text;
        text.imbue(std::locale::classic());
        text<<std::setprecision(8);
        if(*plan.exponent)text<<'M'<<plan.exponent<<'\n';
        if(plan.trial==Plan::Trial::Known)text<<"TF "<<plan.tf_depth<<" bit\n";
        if(plan.planned_tf)text<<tr("probability.tf_target")<<"  "<<*plan.planned_tf<<'\n';
        if(app.t_level_ready&&app.t_level_result.error.empty()){
            const auto& r=app.t_level_result;
            const auto unit=size_unit(level_digits());
            text<<"t-level  ";
            if(r.previous_level)text<<Plan::display_level(*r.previous_level,level_digits())<<unit<<" -> ";
            if(r.total_level)text<<Plan::display_level(*r.total_level,level_digits())<<unit;
            else text<<"—";
            text<<'\n';
            if(r.request.starting_level>0)text<<tr("t_level.estimated")<<'\n';
        }
        if(app.probability_ready&&app.probability_result.error.empty()){
            const auto& r=app.probability_result;
            const auto& p=r.parameters;
            text<<"B1="<<ecmgui::format_rounded_bound(p.b1);
            if(p.stage2)text<<"  B2="<<ecmgui::format_rounded_bound(effective_b2(p));
            text<<"  "<<tr("curves")<<"="<<p.curves<<"  D_eff="<<p.effective_divisor<<'\n';
            const auto detection=detection_readout();
            text<<tr("probability.factor_detection")<<" ("<<scope_label(p.scope)<<", "
                <<size_from_bits(p.factor_bits,r.request.decimal_digits)<<size_unit(r.request.decimal_digits)<<")  "
                <<detection.batch<<"  "<<detection.total<<'\n';
        }
        if(plan.any_factor.status==AnyFactor::Status::Available){
            text<<tr("probability.any_factor.summary_label")<<"  "
                <<ui::percent(plan.any_factor.at_least_one)<<"%  (E[N]="
                <<plan.any_factor.expected_count<<", "<<plan.any_factor.lower_bits
                <<" -> "<<plan.any_factor.upper_bits<<" bit)\n";
        }else if(plan.any_factor.status==AnyFactor::Status::Zero){
            text<<tr("probability.any_factor.summary_label")<<"  0%\n";
        }
        return text.str();
    }

    void any_factor_chart(const AnyFactor& est) const {
        const auto colors=ui::palette(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg).x>.5f);
        const bool is_tf=est.method==AnyFactor::Method::TrialRange;
        const bool digits=level_digits();
        std::vector<ui::ChartSeries> lines;
        lines.push_back({tr(is_tf?"probability.any_factor.series_tf":"probability.any_factor.series_ecm"),colors.stage2,{}});
        if(!is_tf)lines.push_back({tr("probability.any_factor.series_approx"),colors.stage1,{}});
        for(const auto& point:est.curve){
            const double x=Plan::display_level(point.bits,digits);
            lines[0].points.push_back({x,ui::percent(point.probability)});
            if(!is_tf&&std::isfinite(point.approximation))
                lines[1].points.push_back({x,ui::percent(point.approximation)});
        }
        if(est.has_marker)lines[0].vertical_marker_x=Plan::display_level(est.marker_bits,digits);
        ui::ChartFormat fmt{true,true,"%.2f","%.2f%%"};
        fmt.auto_y=true;
        fmt.draw_x_tooltip=[digits,chinese=zh](double x){show_size_units(x,digits,chinese);};
        ui::chart("any-factor-t-level",lines,
            tr(digits?"probability.any_factor.axis_digits":"probability.any_factor.axis_bits"),
            tr("probability.axis_percent"),zh,0,200,fmt);
    }

    void estimate_details(const AnyFactor& est) const {
        ImGui::TextWrapped(tr("probability.any_factor.breakdown"),
            est.expected_count,ui::percent(est.exact_one),ui::percent(est.two_or_more));
        ImGui::Separator();
        if(est.method==AnyFactor::Method::TrialRange)
            ImGui::TextWrapped(tr("probability.any_factor.range_tf"),est.lower_bits,est.upper_bits);
        else
            ImGui::TextWrapped(tr("probability.any_factor.range_ecm"),est.effective_lower_bits,est.upper_bits);
        if(est.tf_unknown_used_ecm)ImGui::TextWrapped("%s",tr("probability.any_factor.tf_unknown_used_ecm"));
        if(est.lower_clamped_by_p)ImGui::TextWrapped("%s",tr("probability.any_factor.lower_clamped"));
        if(est.cofactor_capped)ImGui::TextWrapped("%s",tr("probability.any_factor.cofactor_capped"));
        if(est.composite_note)ImGui::TextWrapped("%s",tr("probability.any_factor.composite_note"));
        ImGui::Separator();
        ImGui::TextWrapped("%s",tr("probability.any_factor.model_note"));
    }

    template<class Draw>
    static void hover_details(Draw draw) {
        if(!ImGui::BeginItemTooltip())return;
        const float width=std::min(32*ImGui::GetFontSize(),ImGui::GetWindowViewport()->WorkSize.x*.8f);
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX()+width);
        draw();
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
    }

    // A single row on wide panels, one label/value pair per row on narrow ones.
    // The entire group is a hover target, including the value and its unit.
    void result_strip(bool level_ok,bool factor_ok) const {
        const auto& est=plan.any_factor;
        const auto& level_result=app.t_level_result;
        const auto& factor=app.probability_result;
        const auto colors=ui::palette(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg).x>.5f);
        const int count=1+int(level_ok)+int(factor_ok)+int(plan.planned_tf.has_value());
        const float font=ImGui::GetFontSize();
        const bool wide=ImGui::GetContentRegionAvail().x>=count*16.f*font;
        ImGui::PushStyleVar(ImGuiStyleVar_CellPadding,{font*.65f,font*.45f});
        if(ImGui::BeginTable("snapshot-metrics",wide?count:1,
            ImGuiTableFlags_SizingStretchSame|ImGuiTableFlags_PadOuterX|(wide?ImGuiTableFlags_BordersInnerV:ImGuiTableFlags_BordersInnerH))){
            const auto metric=[&](const char* label,const std::string& value,const std::string& note,bool primary=false){
                ImGui::TableNextColumn();
                ImGui::TableSetBgColor(ImGuiTableBgTarget_CellBg,ImGui::GetColorU32(colors.surface));
                ImGui::PushTextWrapPos(0);
                ImGui::BeginGroup();
                const auto available=ImGui::GetContentRegionAvail().x;
                const float value_width=ImGui::CalcTextSize(value.c_str()).x;
                const bool inline_value=!wide&&ImGui::CalcTextSize(label).x+value_width+font<available;
                ImGui::TextColored(colors.muted,"%s",label);
                if(inline_value){
                    // The wrap boundary is exclusive. Keep a fitting number
                    // together with its trailing percent sign or unit.
                    ImGui::SameLine(ImGui::GetCursorPosX()+available-value_width-1.f);
                    ImGui::PushTextWrapPos(-1.f);
                }
                if(wide)ImGui::PushFont(ImGui::GetFont(),ImGui::GetStyle().FontSizeBase*1.25f);
                ImGui::TextColored(primary?colors.info:colors.fg,"%s",value.c_str());
                if(wide)ImGui::PopFont();
                if(inline_value)ImGui::PopTextWrapPos();
                if(!note.empty())ImGui::TextColored(colors.muted,"%s",note.c_str());
                ImGui::EndGroup();
                ImGui::PopTextWrapPos();
            };
            const auto number=[](double value,const char* fmt){
                char buffer[64];
                const auto n=std::snprintf(buffer,sizeof(buffer),fmt,value);
                return n>0&&static_cast<size_t>(n)<sizeof(buffer)?std::string(buffer):std::string("—");
            };
            const bool available=est.status==AnyFactor::Status::Available;
            std::string note;
            if(available){
                if(est.tf_unknown_used_ecm)note=tr("probability.unknown_tf_note");
                if(est.lower_clamped_by_p||est.cofactor_capped||est.composite_note){
                    if(!note.empty())note+=" · ";
                    note+=tr("probability.limited_note");
                }
            }
            metric(tr("probability.new_estimate"),available?number(ui::percent(est.at_least_one),"%.5g%%"):
                   est.status==AnyFactor::Status::Zero?"0%":"—",note,available);
            if(available)hover_details([&]{estimate_details(est);});

            if(factor_ok){
                const bool digits=factor.request.decimal_digits;
                const auto size=number(size_from_bits(factor.parameters.factor_bits,digits),"%.6g")+size_unit(digits);
                const auto detection=detection_readout();
                metric(tr("probability.factor_detection"),detection.batch,detection.total);
                hover_details([&]{
                    ImGui::TextWrapped("%s · %s",size.c_str(),scope_label(factor.parameters.scope));
                    ImGui::TextWrapped("%s    %s",detection.batch.c_str(),detection.total.c_str());
                    ImGui::TextWrapped("%s",detection.hint);
                    ImGui::Separator();
                    factor_summary(factor,zh);
                });
            }
            if(level_ok){
                const auto& r=level_result;
                const bool digits=level_digits();
                const auto value=r.total_level?number(Plan::display_level(*r.total_level,digits),"%.2f")+size_unit(digits):"—";
                std::string change;
                if(r.previous_level&&r.total_level)
                    change=number(Plan::display_level(*r.total_level-*r.previous_level,digits,true),"%+.2f")+size_unit(digits);
                if(r.request.starting_level>0){
                    if(!change.empty())change+=" · ";
                    change+=tr("probability.history_estimated");
                }
                metric(tr("probability.total_level"),value,change);
                hover_details([&]{level_summary(r,zh,digits);});
            }
            if(plan.planned_tf){
                std::string change;
                if(plan.trial!=Plan::Trial::Unknown){
                    const double from=plan.trial==Plan::Trial::Known?plan.tf_depth:0;
                    change=number(from,"%.2f")+" bit  ("+number(*plan.planned_tf-from,"%+.2f")+" bit)";
                }
                metric(tr("probability.tf_target"),number(*plan.planned_tf,"%.2f"),change);
            }
            ImGui::EndTable();
        }
        ImGui::PopStyleVar();
    }

    const char* scope_label(Scope scope) const {
        return scope==Scope::Stage1?"Stage 1":
            scope==Scope::Combined?tr("combined"):tr("probability.stage2_conditional");
    }

    void copy_menu() {
        const bool level_ok=app.t_level_ready&&app.t_level_result.error.empty();
        const bool factor_ok=app.probability_ready&&app.probability_result.error.empty();
        if(plan.dirty||(!level_ok&&!factor_ok&&!plan.planned_tf))return;
        if(ImGui::Button(tr("probability.copy_summary"))){
            ImGui::SetClipboardText(summary().c_str());
            app.toast(tr("probability.copied"));
        }
        if(!level_ok&&!factor_ok)return;
        if(ImGui::GetContentRegionAvail().x>ImGui::GetItemRectSize().x+ImGui::CalcTextSize(tr("copy_snapshot_csv")).x+40)
            ImGui::SameLine();
        if(ImGui::Button(tr("copy_snapshot_csv")))ImGui::OpenPopup("csv");
        if(ImGui::BeginPopup("csv")){
            const bool coverage=ImGui::MenuItem("t-level",nullptr,false,level_ok);
            const bool factor=ImGui::MenuItem(tr("probability.specified"),nullptr,false,factor_ok);
            if(coverage||factor){
                const auto csv=coverage?t_level_csv(app.t_level_result):curve_csv(app.probability_result);
                ImGui::SetClipboardText(csv.c_str());
                app.toast(tr("snapshot_csv_copied"));
            }
            ImGui::EndPopup();
        }
    }

    const char* snapshot_status() const {
        if(app.probability_job.valid()&&!app.probability_discard)return tr("probability.busy");
        if(app.probability_force)return tr("probability.queued");
        if(plan.dirty&&app.state.ui_probability_auto)return tr("probability.waiting");
        if(!app.t_level_ready&&!app.probability_ready&&!plan.planned_tf&&plan.error.empty())
            return tr("probability.prompt");
        if(plan.dirty)return tr("probability.recalculate");
        if(!plan.error.empty())return error_text(plan.error);
        return nullptr;
    }

    std::string headline() const {
        if(const auto* status=snapshot_status())return status;
        if(app.t_level_ready&&!app.t_level_result.error.empty())
            return error_text("t_level.error."+app.t_level_result.error);
        if(app.probability_ready&&!app.probability_result.error.empty())
            return app.probability_result.error;
        std::ostringstream line;
        line.imbue(std::locale::classic());
        if(plan.any_factor.status==AnyFactor::Status::Available||plan.any_factor.status==AnyFactor::Status::Zero)
            line<<tr("probability.short_chance")<<" "<<std::setprecision(5)
                <<ui::percent(plan.any_factor.at_least_one)<<"%    ";
        if(plan.planned_tf)line<<"TF  "<<*plan.planned_tf<<" bit    ";
        if(app.t_level_ready&&app.t_level_result.total_level)
            line<<"t-level  "<<std::fixed<<std::setprecision(2)
                <<Plan::display_level(*app.t_level_result.total_level,level_digits())
                <<size_unit(level_digits())<<"    ";
        if(plan.any_factor.status==AnyFactor::Status::Unavailable&&app.probability_ready)
            line<<tr("curves")<<"  "<<std::fixed<<std::setprecision(0)<<app.probability_result.parameters.curves<<"    ";
        if(*plan.exponent)line<<"M"<<plan.exponent<<"    ";
        if(app.probability_cached)line<<tr("probability.cached");
        return line.str();
    }

    void results() {
        ImGui::SeparatorText(tr("probability.results"));
        if(const auto* status=snapshot_status()){
            ImGui::TextWrapped("%s",status);
            return;
        }
        const auto& r=app.t_level_result;
        const auto& factor=app.probability_result;
        const bool level_ok=app.t_level_ready&&r.error.empty();
        const bool factor_ok=app.probability_ready&&factor.error.empty();
        if(app.t_level_ready&&!level_ok){
            const std::string key="t_level.error."+r.error;
            const std::string label=error_text(key);
            ImGui::TextWrapped("t-level   %s",label==key?r.error.c_str():label.c_str());
        }
        if(app.probability_ready&&!factor_ok)
            ImGui::TextWrapped("%s   %s",tr("probability.specified"),factor.error.c_str());
        if(!level_ok&&!factor_ok&&!plan.planned_tf)return;

        result_strip(level_ok,factor_ok);
        const auto& est=plan.any_factor;
        if(est.status==AnyFactor::Status::Unavailable)
            ImGui::TextWrapped("%s",tr(est.reason?est.reason:"probability.unavailable"));
        if(level_ok&&r.already_sufficient)
            ImGui::TextWrapped("%s",tr("t_level.already_sufficient"));
        else if(est.status==AnyFactor::Status::Zero)
            ImGui::TextWrapped("%s",tr(est.already_sufficient?"t_level.already_sufficient":"probability.no_gain"));

        const auto right=ImGui::GetCursorScreenPos().x+ImGui::GetContentRegionAvail().x;
        bool first=true;
        const auto field=[&](const std::string& value){
            const float gap=ImGui::GetFontSize();
            if(!first&&ImGui::GetItemRectMax().x+gap+ImGui::CalcTextSize(value.c_str()).x<=right)
                ImGui::SameLine(0,gap);
            ImGui::TextWrapped("%s",value.c_str());
            first=false;
        };
        if(*plan.exponent)field(std::string("M")+plan.exponent);
        if(*plan.factors){
            const std::string_view list(plan.factors);
            field(std::string(tr("worker.known_factors"))+" × "+std::to_string(1+std::count(list.begin(),list.end(),',')));
            hover_details([&]{ImGui::TextWrapped("%s   %s",tr("worker.known_factors"),plan.factors);});
        }
        if(level_ok&&!r.already_sufficient){
            field(std::string(tr("curves"))+" "+ecmgui::format_rounded_bound(r.batch.curves));
            field("B1 "+ecmgui::format_rounded_bound(r.batch.b1));
            if(r.batch.stage2)field("B2 "+ecmgui::format_rounded_bound(effective_b2(r.batch)));
        }
        if(factor_ok)show_solution(factor,zh);
        copy_menu();
        const auto hint=tr("probability.hover_hint");
        if(ImGui::GetItemRectMax().x+ImGui::GetStyle().ItemSpacing.x+ImGui::CalcTextSize(hint).x<right){
            ImGui::SameLine();
            ImGui::TextDisabled("%s",hint);
        }
        if(plan.any_factor.status==AnyFactor::Status::Available&&!plan.any_factor.curve.empty()&&
           ImGui::CollapsingHeader(tr("probability.any_factor.chart"),ImGuiTreeNodeFlags_DefaultOpen))
            any_factor_chart(plan.any_factor);
        if(level_ok&&ImGui::CollapsingHeader(tr("probability.level_chart"),ImGuiTreeNodeFlags_DefaultOpen))
            level_chart(app.t_level_result,zh,level_digits());
        if(factor_ok&&ImGui::CollapsingHeader(tr("probability.factor_chart"),ImGuiTreeNodeFlags_DefaultOpen))
            factor_chart(app.probability_result,zh,app.state.ui_probability_chart);
    }

    void inputs() {
        completed_work();
        targets();
        if(!tf_only(plan))batch();
        else {
            app.probability_form={};
            app.probability_curve_controls.clear();
        }
        ImGui::SeparatorText(tr("probability.advanced_group"));
        target_context();
        if(!tf_only(plan))advanced();
        app.poll_probability(ImGui::GetTime(),force);
    }

    void toolbar(){
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(tr("ecm_probability"));
        const float right=ImGui::GetCursorScreenPos().x+ImGui::GetContentRegionAvail().x;
        const auto wrap=[&](float width){
            if(ImGui::GetItemRectMax().x+ImGui::GetStyle().ItemSpacing.x+width<right)ImGui::SameLine();
        };
        wrap(ImGui::CalcTextSize(tr("probability.import")).x+2*ImGui::GetStyle().FramePadding.x);
        imports();
        wrap(ImGui::CalcTextSize(tr("calculate_snapshot")).x*1.2f+2*ImGui::GetStyle().FramePadding.x);
        const auto colors=ui::palette(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg).x>.5f);
        force=ui::button("calculate-snapshot",tr("calculate_snapshot"),ui::ButtonKind::Primary,colors,ImGui::GetStyle().FontScaleDpi);
        const auto lo=ImGui::GetItemRectMin(),hi=ImGui::GetItemRectMax();
        app.calculate_control={(lo.x+hi.x)*.5f,(lo.y+hi.y)*.5f};
        wrap(ui::checkbox_width(tr("probability.auto")));
        ui::checkbox(tr("probability.auto"),&app.state.ui_probability_auto);
        wrap(ui::checkbox_width(tr("t_level.digits")));
        ui::checkbox(tr("t_level.digits"),&app.state.ui_probability_t_level_digits);
    }

    void draw() {
        const auto font=ImGui::GetFontSize();
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,{font*.45f,font*.4f});
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,{font*.5f,font*.25f});
        toolbar();
        const bool to_inputs=ImGui::Button(tr("probability.jump_inputs"));
        ImGui::SameLine();
        const bool to_results=ImGui::Button(tr("probability.jump_results"));
        if(ImGui::GetContentRegionAvail().x-ImGui::GetItemRectSize().x*2>20*font)
            ImGui::SameLine();
        const float width=std::max(1.f,ImGui::GetContentRegionAvail().x);
        ImGui::Dummy({width,ImGui::GetFrameHeight()});
        const auto origin=ImGui::GetItemRectMin();
        const bool hovered=ImGui::IsItemHovered();
        ImGui::Separator();

        // Only the body scrolls. Reserve the headline above, but render it after
        // polling so an edit cannot leave the previous snapshot visible for a frame.
        if(ImGui::BeginChild("probability-body")){
            ImGui::PushTextWrapPos(0);
            if(to_inputs)ImGui::SetScrollY(0);
            inputs();
            ImGui::Spacing();
            if(to_results)ImGui::SetScrollY(ImGui::GetCursorPosY());
            results();
            ImGui::PopTextWrapPos();
        }else app.poll_probability(ImGui::GetTime(),force);
        ImGui::EndChild();
        const auto full=headline();
        const auto shown=ui::fitted_label(full.c_str(),width);
        ImGui::GetWindowDrawList()->AddText({origin.x,origin.y+ImGui::GetStyle().FramePadding.y},
            ImGui::GetColorU32(ImGuiCol_Text),shown.c_str());
        if(hovered&&shown!=full)ImGui::SetTooltip("%s",full.c_str());
        ImGui::PopStyleVar(2);
    }
};
} // namespace

void App::read_probability_tasks() {
    probability_tasks.clear();
    probability_incomplete=false;
    std::map<std::string,std::map<int,const ecmgui::WorkerView*>> files;
    for(const auto& w:controller.workers())
        if(!w.worktodo.empty())files[w.worktodo][w.index]=&w;
    size_t budget=8*1024*1024;
    for(const auto& [path,workers]:files){
        if(!budget){probability_incomplete=true;break;}
        std::ifstream file(std::filesystem::u8path(path),std::ios::binary|std::ios::ate);
        if(!file){probability_incomplete=true;continue;}
        // Bound both I/O and parsing. A cut line must not become a different task.
        const std::streamoff length=file.tellg();
        if(length<0){probability_incomplete=true;continue;}
        std::string bytes(static_cast<size_t>(std::min<std::streamoff>(length,budget)),'\0');
        file.seekg(0);
        file.read(bytes.data(),static_cast<std::streamsize>(bytes.size()));
        budget-=static_cast<size_t>(file.gcount());
        if(!file){probability_incomplete=true;continue;}
        if(file.peek()!=std::char_traits<char>::eof()){
            probability_incomplete=true;
            const auto newline=bytes.rfind('\n');
            if(newline==bytes.npos)continue;
            bytes.resize(newline+1);
        }
        // Do not hold a Windows file handle while parsing a potentially long
        // preview. Workers replace the queue atomically.
        file.close();
        std::istringstream lines(bytes);
        std::string line;
        size_t number=0;
        int section=1;
        while(std::getline(lines,line)){
            ++number;
            if(line.size()>16384){probability_incomplete=true;continue;}
            if(ecm_queue::classify_line(line,&section,nullptr)!=ecm_queue::LineKind::Task)continue;
            const auto found=workers.find(section);
            if(found==workers.end())continue;
            ProbabilityTask task;
            const auto& w=*found->second;
            task.worker=section;
            task.line=number;
            task.profile=w.curve_model=="ed"?1:w.gpu_param==3?4:w.gpu_param==2?5:w.gpu_param==1?3:0;
            if(!read_batch(ecm_queue::task_text(line),task))continue;
            if(probability_tasks.size()>=4096){probability_incomplete=true;return;}
            probability_tasks.push_back(std::move(task));
        }
    }
}

void App::switch_probability_history(std::string_view old_exponent,std::string_view old_factors) {
    auto& plan=probability_plan;
    if(old_exponent==plan.exponent&&old_factors==plan.factors)return;

    // Keep a small workflow-local cache. Intermediate keystrokes with no history
    // must not displace a draft. Restoring values never selects them automatically.
    auto& drafts=probability_history_drafts;
    auto& level=t_level_request;
    if(plan.tf_depth!=Plan::default_tf_depth||level.starting_level!=0||!level.history.empty()){
        drafts.push_front({std::string(old_exponent),std::string(old_factors),
                           plan.tf_depth,level.starting_level,std::move(level.history)});
    }
    plan.history=Plan::History::None;
    plan.trial=Plan::Trial::Unknown;
    plan.tf_depth=Plan::default_tf_depth;
    level.starting_level=0;
    level.history.clear();
    const auto it=std::find_if(drafts.begin(),drafts.end(),[&](const auto& draft){
        return draft.exponent==plan.exponent&&draft.factors==plan.factors;
    });
    if(it!=drafts.end()){
        plan.tf_depth=it->tf_depth;
        level.starting_level=it->starting_level;
        level.history=std::move(it->batches);
        drafts.erase(it);
    }
    constexpr size_t max_drafts=8;
    if(drafts.size()>max_drafts)drafts.pop_back();
    plan.change();
}

void App::set_factor_digits(bool digits) {
    auto& request=probability_request;
    if(request.decimal_digits==digits)return;
    // The chart endpoints use the selected unit. The factor input itself stores bits.
    for(double* endpoint:{&request.size_min,&request.size_max})
        *endpoint=digits?size_from_bits(*endpoint,true):bits_from_size(*endpoint,true);
    request.decimal_digits=digits;
    probability_plan.change();
}

void App::import_probability_task(const ProbabilityTask& task) {
    auto& plan=probability_plan;
    if(task.factors.size()>=sizeof(plan.factors)||task.factors.find('\0')!=std::string::npos||
       task.profile<0||task.profile>=ecmgui::custom_curve_profile)return;
    const std::string old_exponent=plan.exponent, old_factors=plan.factors;
    const auto exponent=std::to_string(task.exponent);
    std::copy_n(exponent.c_str(),exponent.size()+1,plan.exponent);
    std::copy_n(task.factors.c_str(),task.factors.size()+1,plan.factors);
    switch_probability_history(old_exponent,old_factors);
    plan.mode=Plan::Mode::Batch;
    probability_request.solve=Solve::Forward;
    auto& batch=probability_request.parameters;
    batch.b1=task.b1;
    batch.b2=task.b2;
    batch.stage2=task.b2>0;
    batch.ratio_mode=false;
    batch.scope=batch.stage2?Scope::Combined:Scope::Stage1;
    batch.curves=task.curves;
    probability_profile=task.profile;
    batch.effective_divisor=ecmgui::curve_divisor(task.profile,probability_empirical);
    plan.change();
}

void App::restore_probability() {
    probability_tasks.clear();
    probability_incomplete=false;
    probability_history_drafts.clear();
    probability_cache.clear();
    probability_cached=false;
    probability_plan={};
    probability_request={};
    t_level_request={};
    probability_discard=probability_job.valid();
    probability_force=false;
    probability_ready=t_level_ready=false;
    probability_plan.mode=static_cast<Plan::Mode>(state.ui_probability_mode);
    probability_relative=probability_plan.mode==Plan::Mode::Increase;
    set_factor_digits(state.ui_probability_digits);
    probability_request.parameters.ratio_mode=state.ui_probability_ratio;
    probability_profile=state.ui_probability_profile;
    probability_empirical=false;
    probability_request.parameters.effective_divisor=ecmgui::curve_divisor(probability_profile);
}

void App::poll_probability(double now,bool force) {
    auto& plan=probability_plan;
    const bool edited=plan.edited;
    if(plan.edited){
        plan.edited=false;
        probability_discard=probability_job.valid();
        probability_force=false;
        probability_due=now+0.4;
        state.ui_probability_mode=int(plan.mode);
        state.ui_probability_digits=probability_request.decimal_digits;
        if(probability_profile<ecmgui::custom_curve_profile)state.ui_probability_profile=probability_profile;
    }
    if(force && (!probability_job.valid()||probability_discard))probability_force=true;
    try {
        if(edited||force){
            probability_cached=false;
            const auto key=snapshot_key(*this);
            const auto hit=std::find_if(probability_cache.begin(),probability_cache.end(),
                [&](const auto& entry){return entry.first==key;});
            if(hit!=probability_cache.end()){
                if(force)probability_cache.erase(hit);
                else{
                    std::rotate(probability_cache.begin(),hit,std::next(hit));
                    publish_snapshot(*this,probability_cache.front().second,true);
                }
            }
        }
        // Only the GUI thread publishes results. Coalesce edits while a snapshot is in flight.
        if(probability_job.valid()){
            if(probability_job.wait_for(std::chrono::seconds(0))!=std::future_status::ready)return;
            if(probability_discard){
                probability_job={};
                probability_discard=false;
            }else{
                auto out=probability_job.get();
                if(out.error.empty()&&out.probability_result.error.empty()&&out.t_level_result.error.empty()
                   &&(out.planned_tf||out.probability_ready||out.t_level_ready)){
                    probability_cache.emplace_front(snapshot_key(*this),out);
                    if(probability_cache.size()>probability_cache_limit)probability_cache.pop_back();
                }
                publish_snapshot(*this,std::move(out),false);
            }
        }
        if(!probability_force&&(!state.ui_probability_auto||!plan.dirty||now<probability_due))return;
        probability_force=false;
        probability_job=std::async(std::launch::async,[plan,factor=probability_request,level=t_level_request]() mutable {
            ProbabilityOutput out;
            calculate_snapshot(plan,std::move(factor),std::move(level),out);
            return out;
        });
    }catch(const std::exception&){
        probability_ready=t_level_ready=false;
        plan.planned_tf.reset();
        plan.specified_total.reset();
        plan.any_factor={};
        plan.error="probability.failed";
        plan.dirty=false;
    }
}
void App::draw_probability(bool zh) { Page(*this,zh).draw(); }
} // namespace ecmgui_v2
