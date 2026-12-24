#include "i18n.h"
#pragma once
#include "../../shared/bound_display.h"
#include "../../shared/worker_controller.h"
#include "../../shared/task_display.h"
#include "stage2_progress.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <iterator>
namespace ecmgui_v2::ui {
inline std::string backend_prefix(const std::string& backend) {
    return backend.empty()?std::string{}:backend+"  |  ";
}

inline std::string worker_backend_prefix(const ecmgui::WorkerView& worker) {
    return backend_prefix(worker.stage2?worker.stage2_status.backend:worker.stage1_execution.backend);
}

struct WorkerProgress {float fraction=0;std::string label="--",speed="--",iterations="--",eta="--",eta_detail="--";};
struct Stage2Batch {bool visible=false;float fraction=0;std::string label,remaining;};
inline Stage2Batch stage2_batch(const ecmgui::Stage2Curve& s,bool zh) {
    Stage2Batch out;if(!s.valid||!s.batches)return out;out.visible=true;
    out.fraction=static_cast<float>(std::clamp(double(s.batch)/double(s.batches),0.,1.));
    const bool giant=s.phase.find("Giant")!=s.phase.npos||s.phase.find("giant")!=s.phase.npos;
    out.label=std::string(giant?(ecmgui_v2::ui::text("giant_batch",zh)):(ecmgui_v2::ui::text("batch",zh)))+" "+std::to_string(s.batch)+" / "+std::to_string(s.batches);
    char text[96];if(std::isfinite(s.batch_left)&&s.batch_left>=0)std::snprintf(text,sizeof(text),ecmgui_v2::ui::text("worker.phase_remaining_seconds",zh),s.batch_left);
    else std::snprintf(text,sizeof(text),"%s",ecmgui_v2::ui::text("worker.phase_remaining_unknown",zh));
    out.remaining=text;return out;
}
inline std::string eta_text(double seconds,bool detail=false) {
    if(!std::isfinite(seconds)||seconds<0)return "--";
    char text[160];const double rounded=std::round(seconds);
    std::snprintf(text,sizeof(text),"%.0f s",rounded);std::string result=text;
    if(detail&&rounded>=60){
        if(rounded<3600)std::snprintf(text,sizeof(text)," (%.0f m %.0f s)",std::floor(rounded/60),std::fmod(rounded,60));
        else if(rounded<86400)std::snprintf(text,sizeof(text)," (%.0f h %.0f m %.0f s)",std::floor(rounded/3600),std::floor(std::fmod(rounded,3600)/60),std::fmod(rounded,60));
        else std::snprintf(text,sizeof(text)," (%.0f d %.0f h %.0f m %.0f s)",std::floor(rounded/86400),std::floor(std::fmod(rounded,86400)/3600),std::floor(std::fmod(rounded,3600)/60),std::fmod(rounded,60));
        result+=text;
    }
    return result;
}
inline Stage2Batch stage1_curve_batch(const std::string& curves,double fraction,double eta) {
    Stage2Batch out;
    out.visible=true;
    out.fraction=static_cast<float>(fraction);
    char pct[32];
    std::snprintf(pct,sizeof(pct),"  %.1f%%",100.*fraction);
    out.label="curve "+curves+pct;
    if(std::isfinite(eta)&&eta>=0)out.label+="  ETA "+eta_text(eta);
    return out;
}
inline Stage2Batch stage1_ntt_batch(const ecmgui::Stage1NttStatus& s) {
    if(!s.valid||!s.curves)return {};
    return stage1_curve_batch(std::to_string(s.first+1)+"–"+std::to_string(s.first+s.curves),
                              s.batch_fraction(),s.batch_eta_s);
}
inline const char* proof_phase_name(const std::string& phase, bool zh) {
    if (phase=="prepare") return text("prp.prepare",zh);
    if (phase=="fold") return text("prp.fold",zh);
    if (phase=="verify") return text("prp.verify",zh);
    return text("prp.complete",zh);
}
inline std::string proof_label(const ecmgui::ProgressInfo& p, bool zh) {
    std::string label=proof_phase_name(p.proof_phase,zh);
    if (p.proof_level) {
        label+="  "+std::string(text("prp.level",zh))+" "+std::to_string(p.proof_level)+"/"+std::to_string(p.proof_power);
        label+=" ("+std::to_string(p.level_done)+"/"+std::to_string(p.level_total)+")";
        if (p.resumed_levels) label+="  "+std::string(text("prp.resumed",zh))+" "+std::to_string(p.resumed_levels);
    }
    return label;
}
inline Stage2Batch pm1_batch(const ecmgui::WorkerView& worker,bool zh=false) {
    Stage2Batch out;
    const auto& progress=worker.progress;
    if ((!progress.pm1 && !progress.prp) || !worker.iteration_lanes.empty()) return out;
    const auto count=worker.stage1_execution.details.find("batch");
    const auto active=worker.stage1_execution.details.find("active");
    out.visible=true;
    out.fraction=static_cast<float>(std::clamp(progress.pct/100.,0.,1.));
    if (!progress.proof_phase.empty()) {
        out.label="M"+std::to_string(progress.proof_exponent)+"  "+proof_label(progress,zh);
        if (progress.proof_phase!="prepare" || progress.factor_bits)
            out.label+="  "+std::to_string(progress.pm1_done)+" / "+std::to_string(progress.pm1_total);
        return out;
    }
    out.label="Pminus1 1";
    if (active!=worker.stage1_execution.details.end() && count!=worker.stage1_execution.details.end() && count->second!="1")
        out.label="Pminus1 "+active->second+" / "+count->second;
    else if (count!=worker.stage1_execution.details.end() && count->second!="1")
        out.label+="–"+count->second;
    if (progress.prp) out.label=ecmgui::task_display(worker.task).prp_name();
    out.label+="  "+std::to_string(progress.pm1_done)+" / "+std::to_string(progress.pm1_total)+" iter";
    return out;
}
inline Stage2Batch cpu_batch_bar(const ecmgui::CpuBatchProgress& batch) {
    const auto& ids=batch.curves;
    std::string ranges;
    for(size_t i=0;i<ids.size();++i){
        if(i)ranges+=",";
        const auto first=ids[i];
        ranges+=std::to_string(first);
        while(i+1<ids.size() && ids[i+1]-ids[i]==1)++i;
        if(ids[i]!=first)ranges+="–"+std::to_string(ids[i]);
    }
    return stage1_curve_batch(ranges,batch.pct/100.,batch.eta);
}
inline Stage2Batch worker_stage1_batch(const ecmgui::WorkerView& worker, bool zh=false) {
    const auto& progress=worker.progress;
    if(progress.pm1 || progress.prp)return pm1_batch(worker,zh);
    if(worker.stage1_execution.backend!="cpu" || progress.cpu_active.curves.empty())
        return stage1_ntt_batch(worker.stage1_ntt);
    return cpu_batch_bar(progress.cpu_active);
}
inline bool has_cpu_batches(const ecmgui::WorkerView& worker) {
    return !worker.stage2 && worker.stage1_execution.backend=="cpu" &&
           !worker.progress.pm1 && !worker.progress.prp && worker.progress.cpu_batches.size()>1;
}
inline std::string task_eta(const ecmgui::ProgressInfo& p, bool detail=false, bool zh=false) {
    if (p.proof_phase=="fold" && p.eta_s<0 && p.fold_eta>0)
        return (p.fold_eta<1 ? std::string("<1 s") : eta_text(p.fold_eta,detail))+" ("+text("prp.fold_only",zh)+")";
    const auto eta=p.proof_phase=="prepare" && p.prepare_eta>=0 ? p.prepare_eta : p.eta_s;
    if (eta>0 && eta<1) return "<1 s";
    return eta_text(eta,detail);
}

inline std::string iteration_detail(const ecmgui::ProgressInfo& p,bool zh) {
    std::string line=p.pm1?"P−1":p.prp_cf?"PRP-CF":"PRP";
    if (p.prp_dc) line+=" DC";
    line+=" M"+std::to_string(p.proof_exponent);
    if (!p.valid) return line+"  |  "+text("waiting_for_progress",zh)+"  |  ETA --";
    if (p.pm1 && p.pm1_target_b1) {
        line+="  B1=";
        if (p.pm1_old_b1) line+=ecmgui::format_bound(p.pm1_old_b1)+" → ";
        line+=ecmgui::format_bound(p.pm1_target_b1);
        if (p.pm1_old_b1) line+="  |  "+std::string(text(p.pm1_phase=="finish_old"?"pm1.finish_old":"pm1.extend",zh));
    }
    if (!p.proof_phase.empty()) line+="  |  "+proof_label(p,zh);
    if (p.proof_phase!="prepare" || p.factor_bits) {
        char counts[112];
        const auto unit=p.proof_phase=="prepare"?" bit":p.proof_phase=="fold"?"":" iter";
        std::snprintf(counts,sizeof(counts),"  |  %llu / %llu%s  %.1f%%",p.pm1_done,p.pm1_total,unit,p.pct);
        line+=counts;
    }
    if (p.proof_phase.empty() && std::isfinite(p.iter_per_s) && p.iter_per_s>0) {
        char rate[64];
        std::snprintf(rate,sizeof(rate),"  |  %.0f iter/s",p.iter_per_s);
        line+=rate;
    }
    return line+"  |  ETA "+task_eta(p,true,zh);
}

inline std::string iteration_details(const ecmgui::WorkerView& worker,bool zh,bool all) {
    std::string lines;
    for (const auto& row:worker.iteration_lanes) {
        if (!lines.empty()) lines+='\n';
        lines+=iteration_detail(row,zh);
        if (!all) break;
    }
    return lines;
}

inline WorkerProgress worker_progress(const ecmgui::WorkerView& worker,bool zh) {
    WorkerProgress out;const auto p=worker.stage2?worker.stage2_status.progress(false):worker.stage1_ntt.valid?worker.stage1_ntt.progress():worker.progress;
    char text[128];
    const auto rate=worker.iteration_lanes.empty()?p.iter_per_s:p.throughput;
    if(!worker.stage2&&std::isfinite(rate)&&rate>0){std::snprintf(text,sizeof(text),"%.0f",rate);out.iterations=text;}
    if(p.valid&&std::isfinite(p.pct)) {
        const double pct=std::clamp(p.pct,0.,100.);out.fraction=static_cast<float>(pct/100.);
        if(p.curves_total&&(worker.stage2||!worker.stage1_ntt.valid))std::snprintf(text,sizeof(text),"%llu / %llu  (%.1f%%)",p.curves_done,p.curves_total,pct);
        else std::snprintf(text,sizeof(text),"%.1f%%",pct);
        out.label=text;
        if(!p.proof_phase.empty()) {
            out.label=proof_label(p,zh);
            if(p.proof_phase!="prepare" || p.factor_bits)out.label+=std::string(" ")+text;
        }
        if(std::isfinite(p.s_per_curve)&&p.s_per_curve>0){
            std::snprintf(text,sizeof(text),"%.2f",p.s_per_curve);out.speed=(p.pm1||p.prp)&&p.s_per_curve<.01?"<0.01":text;
        }
        if ((p.prp || p.pm1) && !worker.stage2) {
            out.eta=task_eta(p,false,zh);
            out.eta_detail=task_eta(p,true,zh);
        } else if ((worker.stage2&&worker.stage2_status.queue_events?!worker.stop_requested:(p.s_per_curve>0 || p.equivalent_curves>=0))&&
                   std::isfinite(p.eta_s)&&p.eta_s>=0) {
            out.eta=eta_text(p.eta_s);out.eta_detail=eta_text(p.eta_s,true);
        }
    } else if(std::isfinite(worker.resume_pct)&&worker.resume_pct>=0) {
        const double pct=std::clamp(worker.resume_pct,0.,100.);out.fraction=static_cast<float>(pct/100.);
        std::snprintf(text,sizeof(text),ecmgui_v2::ui::text("worker.resumed_percent",zh),pct);out.label=text;
    } else if(worker.running()||worker.state()==ecmgui::WorkerRunState::Restarting)out.label=ecmgui_v2::ui::text("waiting_for_progress",zh);
    if(!worker.iteration_lanes.empty()) {
        const auto& rows=worker.iteration_lanes;
        out.label=std::to_string(rows.size())+" / "+std::to_string(rows.front().batch)+" "+
                  ecmgui_v2::ui::text("worker.lanes_active",zh);
        // A proof may occupy the oldest slot while sibling chains still run.
        for (const auto& row:rows) if (row.s_per_curve>0 && row.pm1_done<row.pm1_total) {
            std::snprintf(text,sizeof(text),"%.2f",row.s_per_curve);
            out.speed=row.s_per_curve<.01?"<0.01":text;
            break;
        }
    }
    return out;
}

inline std::string worker_device_name(const ecmgui::WorkerView& worker) {
    const auto device=worker.execution_target=="cpu"?std::string("CPU"):
        worker.execution_target=="gpu"?"GPU "+std::to_string(worker.device):std::string("Auto");
    return device+": "+worker.name;
}

struct WorkerCpuThreads {
    std::string pe,smt;
    bool smt_active=false;
};

inline WorkerCpuThreads worker_cpu_threads(const ecmgui::WorkerView& worker) {
    if(!worker.cpu_layout || worker.cpu_layout->stage2!=worker.stage2 ||
       (worker.stage2 ? worker.execution_target=="gpu" : worker.stage1_execution.backend!="cpu"))return {};
    const auto& layout=*worker.cpu_layout;
    const auto pair=[](unsigned p,unsigned e){return "["+std::to_string(p)+","+std::to_string(e)+"]";};
    return {" | P/E="+pair(layout.p,layout.e),"SMT="+pair(layout.smt_p,layout.smt_e),layout.smt_p||layout.smt_e};
}

inline std::string worker_task(const ecmgui::WorkerView& worker,bool zh) {
    const auto task=ecmgui::task_display(worker.task);
    if(!task.valid)return text("worker.no_task",zh);
    std::string line=task.prp?task.prp_name()+" "+task.number:task.pm1?"P-1 "+task.number:task.number;
    if(task.from_save)line+=" (Stage1 save)";
    if(task.has_factors)line+=" / "+std::string(text("worker.known_factors",zh));
    if(task.prp) return line;
    if(task.pm1) {
        const auto b2=worker.stage1_execution.details.find("B2");
        const auto bound2=ecmgui::format_bound(b2==worker.stage1_execution.details.end()?task.b2:b2->second);
        if (const auto& progress=worker.progress; progress.pm1_old_b1 && progress.pm1_target_b1) {
            const char* phase=progress.pm1_phase=="finish_old"?"pm1.finish_old":"pm1.extend";
            return line+"  B1="+ecmgui::format_bound(progress.pm1_old_b1)+" → "+
                ecmgui::format_bound(progress.pm1_target_b1)+"  B2="+bound2+"  |  "+text(phase,zh);
        }
        return line+"  B1="+ecmgui::format_bound(task.b1)+"  B2="+bound2;
    }
    const auto curves=worker.stage2&&worker.stage2_status.valid?worker.stage2_status.total:
        worker.stage1_ntt.valid?worker.stage1_ntt.total:task.curves;
    line+="  curves = "+(curves?std::to_string(curves):std::string("--"));
    return line;
}

inline std::string ntt_length_text(const std::string& length) {
    unsigned long long n=0;
    const auto parsed=std::from_chars(length.data(),length.data()+length.size(),n);
    if(parsed.ec==std::errc{} && parsed.ptr==length.data()+length.size() && n>=1024 && n%1024==0)
        return std::to_string(n/1024)+"K";
    return length;
}

inline const char* ntt_platform(const ecmgui::Stage1Execution& execution) {
    const auto platform=execution.details.find("platform");
    if (platform!=execution.details.end() && platform->second=="opencl") return "OpenCL/NTT";
    return execution.curve.empty() && execution.details.count("selection_policy") &&
           !execution.details.count("method") ? "NTT" : "CUDA/NTT";
}

inline std::string stage1_execution_title(const ecmgui::Stage1Execution& execution, bool zh, bool details) {
    const bool compact = !details && (execution.backend=="ntt" || execution.backend=="cpu");
    std::string line = std::string(compact ? "Stage1" : text("worker.stage1_execution", zh)) + " ";
    if (execution.curve.empty() && execution.backend=="ntt") return line+ntt_platform(execution);
    line += text(execution.curve == "ed" ? "worker.curve_edwards" : "worker.curve_montgomery", zh);
    if (execution.curve == "mont")
        line += " PARAM" + execution.param.substr(1);
    const auto& backend = execution.backend;
    line += " | ";
    line += backend == "cgbn" ? "CUDA/CGBN" : backend == "ntt" ? ntt_platform(execution) :
        backend == "cuda-thread" ? "CUDA/thread" :
        backend == "cpu" ? "CPU" : backend == "opencl" ? "OpenCL" : backend;
    return line;
}

inline std::string stage1_execution(const ecmgui::Stage1Execution& execution, bool zh, bool details = false,
                                    const ecmgui::ProgressInfo* progress = nullptr) {
    if (!execution.valid())
        return {};
    if (execution.details.count("method") && execution.details.at("method")=="pm1") {
        std::string line=std::string("Stage1 ")+ntt_platform(execution);
        if (progress && progress->pm1_first_known && progress->batch<=1)
            line+=" | iter="+std::to_string(progress->pm1_first_total);
        line+=" | length="+ntt_length_text(execution.details.at("length"));
        for (const auto* key:{"bpw","shape","graph"}) {
            const auto field=execution.details.find(key);
            if (field!=execution.details.end()) line+=" | "+field->first+"="+field->second;
        }
        return line;
    }
    auto line = stage1_execution_title(execution, zh, details);
    const auto& backend = execution.backend;
    const auto field = [&](const char* key) -> std::string {
        const auto found = execution.details.find(key);
        return found == execution.details.end() ? std::string{} : found->second;
    };
    const auto append = [&](const std::string& value) { line += " | " + value; };
    const auto append_field = [&](const char* key, const char* label) {
        if (const auto value = field(key); !value.empty())
            append(std::string(label) + "=" + value);
    };
    if (backend=="cpu") {
        const auto impl=field("cpu_impl");
        if (impl=="simd_ibdwt") line+="/IBDWT";
        else if (impl=="ifma") line+="/IFMA";
        else if (impl=="scalar") line+="/GMP";
        else if (impl=="gwnum") line+="/GWNUM";
        else if (!impl.empty()) line+="/"+impl;
        if (const auto bits=field("modulus_bits"); !bits.empty()) line+=" "+bits+" bits";
        if (const auto b1=field("B1"); !b1.empty()) append("B1="+ecmgui::format_bound(b1));
        append_field("iter_total","iter");
        append_field("prac_entries",text("worker.stage1_prac_entries",zh));
        if(details)append_field("threads",text("worker.stage1_threads",zh));
        if (const auto isa=field("ibdwt_isa"); !isa.empty()) append(isa);
        if(details)append_field(impl=="simd_ibdwt"?"ibdwt_lanes":"simd_lanes",text("worker.stage1_lanes",zh));
        const auto chain=field("chain");
        if (!field("naf").empty()) append_field("naf","NAF");
        else if (!field("prac").empty()) append_field("prac","PRAC");
        else if (chain=="binary") append(text("worker.stage1_binary",zh));
        else if (!chain.empty()) append(chain);
        if (details) {
            static constexpr std::string_view displayed[]={
                "cpu_impl","modulus_bits","B1","iter_total","prac_entries","threads",
                "ibdwt_isa","ibdwt_lanes","simd_lanes","chain","naf","prac"
            };
            for (const auto& [key,value]:execution.details)
                if (std::find(std::begin(displayed),std::end(displayed),key)==std::end(displayed))
                    append(key+"="+(key=="B2"?ecmgui::format_bound(value):value));
        }
        return line;
    }
    if(!details && backend=="ntt"){
        if(const auto bits=field("ntt_bits");!bits.empty())line+=" "+bits+" bits";
        if(const auto b1=field("B1");!b1.empty())append("B1="+ecmgui::format_bound(b1));
        append_field("iter_total","iter");
        if(const auto length=field("ntt_length");!length.empty())append("NTT: "+ntt_length_text(length));
        if(const auto shape=field("ntt_shape");!shape.empty())line+=" "+shape;
        if(const auto naf=field("naf");!naf.empty())line+=" NAF="+naf;
        append_field("ntt_graph_bits", "Graph");
        return line;
    }
    if (backend == "cgbn" || backend == "opencl" || backend == "cuda-thread") {
        const auto weight = field("kernel_weight"), tpi = field("tpi");
        if (!weight.empty() && !tpi.empty())
            line += "＜" + weight + ", " + tpi + "＞";
        else {
            append_field("kernel_weight", text("worker.stage1_kernel_bits", zh));
            append_field("tpi", "TPI");
        }
        if (!details && backend == "opencl" && field("algorithm") == "param3") {
            append_field("field_mul", "mul");
            append_field("field_sqr", "sqr");
            append_field("workgroup", "WG");
            append_field("iter_total", "iter");
        }
        if (backend == "cuda-thread")
            append_field("tpb", "TPB");
    } else if (backend == "ntt") {
        if (const auto bits = field("ntt_bits"); !bits.empty())
            line += " " + bits + " bits";
        if(const auto length=field("ntt_length");!length.empty())append("L="+ntt_length_text(length));
        append_field("ntt_bpw", "bpw");
        if (const auto shape = field("ntt_shape"); !shape.empty())
            append(std::string(text("worker.stage1_ntt_shape", zh)) + "=" + shape);
        else
            append_field("ntt_type", text("worker.stage1_ntt_type", zh));
        append_field("ntt_graph_bits", "Graph");
    }
    const auto naf = field("naf"), algorithm = field("algorithm"), chain = field("chain");
    const auto prac = field("prac");
    if (!naf.empty() && naf != "0")
        append(std::string(text("worker.stage1_naf_window", zh)) + "=" + naf);
    else if (algorithm == "binary")
        append(text("worker.stage1_binary", zh));
    else if (chain == "x-only" || (backend == "ntt" && execution.curve == "ed" && naf == "0"))
        append(text("worker.stage1_x_only", zh));
    if (!prac.empty())
        append(std::string(text("worker.stage1_prac_level", zh)) + "=" + prac);
    if (!chain.empty() && chain != "x-only" && chain != "naf" && (chain != "prac" || prac.empty()))
        append("chain=" + chain);

    static constexpr std::string_view shown[] = {
        "cpu_impl", "kernel_weight", "tpi", "ntt_type", "ntt_bits", "ntt_length", "ntt_bpw", "ntt_shape",
        "ntt_graph_bits", "ntt_max_radix_bits",
        "naf", "algorithm", "chain", "prac", "ntt_memory_per_curve_bytes", "ntt_memory_config_mib",
        "ntt_memory_device_bytes", "ntt_naf_memory_mb", "max_curves_in_memory"
    };
    if (details)
        for (const auto& [key, value] : execution.details)
            if (std::find(std::begin(shown), std::end(shown), key) == std::end(shown))
                append(key + "=" + (key=="B1"||key=="B2"?ecmgui::format_bound(value):value));
    if (details && backend == "ntt") {
        const auto number = [&](const char* key, unsigned long long& value) {
            const auto s = field(key);
            const auto parsed = std::from_chars(s.data(), s.data() + s.size(), value);
            return parsed.ec == std::errc{} && parsed.ptr == s.data() + s.size();
        };
        unsigned long long per_curve = 0, configured = 0, device = 0, capacity = 0, naf_mb = 0;
        if (number("ntt_memory_per_curve_bytes", per_curve) && number("ntt_memory_config_mib", configured) &&
            number("ntt_memory_device_bytes", device) && number("max_curves_in_memory", capacity)) {
            constexpr double mib = 1024. * 1024.;
            const auto config = configured ? std::to_string(configured) + " MiB" : text("worker.stage1_ntt_memory_auto", zh);
            char summary[256];
            std::snprintf(summary, sizeof(summary), text("worker.stage1_ntt_memory", zh),
                          per_curve / mib, config.c_str(), device / mib, capacity);
            line += "\n";
            line += summary;
            if (number("ntt_naf_memory_mb", naf_mb) && naf_mb)
                line += " | NAF " + std::to_string(naf_mb) + " MB";
        }
    }
    return line;
}

inline std::string stage1_log_execution(const ecmgui::Stage1Execution& execution, bool zh,
                                        const ecmgui::ProgressInfo* progress = nullptr) {
    if (!execution.valid()) return {};
    const bool param3 = execution.details.count("algorithm") && execution.details.at("algorithm") == "param3";
    if (!param3 && execution.backend != "ntt") return stage1_execution(execution, zh, true, progress);

    const bool pm1 = execution.details.count("method") && execution.details.at("method") == "pm1";
    auto line = param3 ? stage1_execution(execution, zh, true, progress) :
        pm1 ? stage1_execution(execution, zh, false, progress) : stage1_execution_title(execution, zh, true);
    const auto append = [&](const char* key, const char* prefix, const char* suffix = "") {
        const auto field = execution.details.find(key);
        if (field == execution.details.end() || field->second.empty()) return false;
        line += " | " + std::string(prefix) + field->second + suffix;
        return true;
    };
    if (append("selection_policy",text("worker.batch_policy",zh))) {
        append("selection_batch",text("worker.batch_selected",zh));
        append("selection_threshold_pct",text("worker.batch_target",zh),"%");
        append("selection_penalty",text("worker.batch_penalty",zh));
        append("selection_max_latency_factor",text("worker.batch_limit",zh),"x");
        append("selection_rejected",text("worker.batch_rejected",zh));
        append("selection_iter_per_s",""," iter/s");
        append("selection_peak_pct",text("worker.batch_peak",zh),"%");
        append("selection_step_us",""," us/step");
        append("selection_latency_factor",text("worker.batch_latency",zh));
        append("selection_effective_lanes",text("worker.batch_effective",zh));
        append("selection_efficiency_pct",text("worker.batch_efficiency",zh),"%");
        append("selection_score",text("worker.batch_score",zh));
        append("selection_reason",text("worker.batch_reason",zh));
    }
    if (param3) return line;
    if (!pm1) {
        append("device", "device=");
        append("ntt_resume", "ntt_resume=");
        append("iter_total", "iter_total=");
        append("ntt_bits", "", " bits");
        append("carrier_exponent", "carrier_exponent=");
        append("target_bits", "targetbits=");
        append("ntt_fused_max_exp", "ntt_fused_max_exp=");
        append("ntt_max_exp", "ntt_max_exp=");
        append("ntt_bpw_avg", "ntt_bpw_avg=");
        append("ntt_bpw_max", "ntt_bpw_max=");
        append("ntt_q", "ntt_q=");
        append("ntt_u", "ntt_u=");
    }
    const bool has_uses = append("uses", "uses=");
    const bool has_prpll_uses = append("prpll_uses", "prpll_uses=");
    if (!has_uses && !has_prpll_uses) line += " | use=--";
    return line;
}

inline std::string stage1_handoff(const ecmgui::Stage1HandoffPlan& plan,
                                  const ecmgui::Stage1Execution& execution, bool zh, bool details = false) {
    std::string line = "Stage2 → ";
    if (!plan.prime95 && !plan.local)
        return line + text("worker.stage1_handoff_off", zh);
    bool local = plan.local, prime95 = plan.prime95, local_fallback = plan.local_fallback;
    bool fallback_selected = false;
    if (!plan.legacy && execution.valid()) {
        const bool prime95_compatible = execution.param == "m0" || execution.param == "m3";
        fallback_selected = prime95 && !prime95_compatible && local_fallback;
        local = local || fallback_selected;
        prime95 = prime95 && prime95_compatible;
        local_fallback = prime95 && local_fallback;
        if (!local && !prime95)
            return line + text("worker.stage1_handoff_incompatible", zh);
    }
    const auto append_workers = [&](const std::string& workers) {
        if (!workers.empty())
            line += " (" + std::string(text("worker.stage1_handoff_workers", zh)) +
                (workers == "auto" ? " " : "") + workers + ")";
    };
    if (prime95) {
        line += "Prime95";
        append_workers(plan.prime95_workers);
        if (!local && !local_fallback)
            line += " (" + std::string(text("worker.stage1_handoff_keep_unsupported", zh)) + ")";
    }
    if (local || local_fallback) {
        if (prime95)
            line += local_fallback ? " → " : " / ";
        line += "ECM-ELF";
        if (local_fallback || fallback_selected)
            line += " (" + std::string(text("worker.stage1_handoff_fallback", zh)) + ")";
        if (plan.edwards_only)
            line += " (" + std::string(text("worker.stage1_handoff_edwards_only", zh)) + ")";
        if (!stage2_worker_slices(plan.local_workers)) {
            append_workers(plan.local_workers);
        } else if (!plan.local_candidates.empty()) {
            std::string workers;
            for (std::size_t i = 0; i < (std::min)(std::size_t{8}, plan.local_candidates.size()); ++i) {
                if (i) workers += ", ";
                workers += std::to_string(plan.local_candidates[i]);
            }
            if (plan.local_candidates.size() > 8) workers += ", …";
            append_workers(workers);
        } else {
            const char* key = plan.local_worker_rules.empty() ? "worker.stage1_handoff_invalid_workers" :
                plan.local_status.bits ? "worker.stage1_handoff_no_worker" : "worker.stage1_handoff_waiting_width";
            line += " (" + std::string(text(key, zh)) + ")";
        }
    }
    if (details) {
        if (prime95) {
            line += "\n" + std::string(text("worker.stage1_handoff_prime95_queue", zh)) + "  " +
                (plan.prime95_queue.empty() ? text("worker.stage1_handoff_missing", zh) : plan.prime95_queue);
            line += "\n" + std::string(text("worker.stage1_handoff_prime95_save", zh)) + "  " +
                (plan.prime95_save_dir.empty() ? text("worker.stage1_handoff_missing", zh) : plan.prime95_save_dir);
        }
        if ((local || local_fallback) && !plan.local_queue.empty())
            line += "\n" + std::string(text("worker.stage1_handoff_local_queue", zh)) + "  " + plan.local_queue;
        if ((local || local_fallback) && stage2_worker_slices(plan.local_workers))
            line += "\nhandoff_workers = " + plan.local_workers;
    }
    return line;
}

inline std::string worker_handoff(const ecmgui::WorkerView& worker,bool zh,bool details=false) {
    if(ecmgui::task_display(worker.task).prp) return {};
    if(ecmgui::task_display(worker.task).pm1)
        return std::string("Stage2 → ")+(worker.stage1_handoff.pm1_prime95?"Prime95":text("worker.stage1_handoff_off",zh));
    return stage1_handoff(worker.stage1_handoff,worker.stage1_execution,zh,details);
}
inline std::string stage2_memory_text(const ecmgui::Stage2Memory& memory,bool zh) {
    using Scope=ecmgui::Stage2Memory::Scope;
    if(memory.scope==Scope::None || (!memory.used_bytes && !memory.budget_bytes))return {};
    const auto key=memory.scope==Scope::Ram?"worker.memory_commit":
        memory.scope==Scope::CudaArena?"worker.memory_cuda_arena":"worker.memory_opencl_buffers";
    const auto mib=[](unsigned long long bytes){
        char buffer[32];std::snprintf(buffer,sizeof(buffer),"%.0f",bytes/1048576.0);
        return std::string(buffer);
    };
    const auto used=memory.used_bytes?mib(*memory.used_bytes):"--";
    const auto budget=memory.budget_bytes?(*memory.budget_bytes?mib(*memory.budget_bytes):"∞"):"--";
    return "  |  "+std::string(text(key,zh))+" "+used+" / "+budget+" MiB";
}
inline std::string stage2_estimate_line(const ecmgui::Stage2Curve& curve,bool zh) {
    return ecmgui::format_stage2_estimate(curve)+stage2_memory_text(curve.memory,zh);
}
inline std::string stage2_bounds(const ecmgui::Stage2Curve& curve) {
    const auto bound=[](unsigned long long n){return n?ecmgui::format_bound(n):std::string("--");};
    std::string ratio="--";
    if(curve.b1 && curve.b2) {
        if(curve.b2%curve.b1==0)ratio=std::to_string(curve.b2/curve.b1);
        else {
            char value[32];
            std::snprintf(value,sizeof(value),"%.2f",static_cast<double>(curve.b2)/curve.b1);
            ratio=value;
        }
    }
    return "B1="+bound(curve.b1)+"  B2="+ratio+"*B1="+bound(curve.b2);
}
inline std::string stage2_shape(const ecmgui::Stage2Curve& s) {
    if(!s.valid)return {};
    const auto value=[](unsigned long long n){return n?std::to_string(n):std::string("--");};
    return stage2_bounds(s)+"  S="+value(s.bits)+" bits  D="+value(s.d)+"  P="+value(s.p);
}
inline std::string worker_shape(const ecmgui::WorkerView& worker) {
    return worker.stage2?stage2_shape(worker.stage2_status):std::string{};
}
inline std::string stage2_phase_name(const ecmgui::Stage2Curve& s,bool zh){
    if(s.phase=="Build EDS home window")return zh?"建立 EDS 基点窗口":s.phase;
    if(s.phase=="EDS giant steps")return zh?"EDS 巨步":s.phase;
    if(s.phase=="EDS final GCD")return zh?"EDS 最终 GCD":s.phase;
    const int phase=stage2_phase_index(s.phase);
    if(phase>=0){const auto key=std::string("stage2.phase.")+stage2_phase_keys[phase];return text(key.c_str(),zh);}
    if(s.phase=="curve_done")return text("stage2.phase.curve_done",zh);
    if(s.phase=="task_done")return text("stage2.phase.task_done",zh);
    if(s.phase=="complete")return text("stage2.phase.ended",zh);
    return s.phase.empty()?std::string(text("waiting_for_progress",zh)):s.phase;
}
inline std::string stage2_construction(const ecmgui::Stage2Curve& s,bool zh){
    const bool mont=s.curve_model=="mont"||s.curve_model=="montgomery";
    const bool ed=s.curve_model=="ed"||s.curve_model=="edwards";
    std::string line=!s.valid?text("worker.curve_unknown",zh):mont?text("worker.curve_montgomery",zh):ed?text("worker.curve_edwards",zh):s.curve_model;
    if(s.valid&&mont&&s.param>=0)line+=" param="+std::to_string(s.param);
    const auto value=[](unsigned long long n){return n?std::to_string(n):std::string("--");};
    line+="  "+stage2_bounds(s)+"  sigma="+value(s.sigma)+"  D="+value(s.d)+"  P="+value(s.p);
    return line;
}
inline std::string stage2_curve_label(const ecmgui::Stage2Curve& s,bool zh) {
    char label[100];std::snprintf(label,sizeof(label),text("stage2.curve_identity",zh),s.current,s.total);
    return label;
}
inline std::string worker_phase(const ecmgui::WorkerView& worker,bool zh) {
    if(!worker.stage2||!worker.stage2_status.valid)return {};
    const auto& s=worker.stage2_status;char text[256];
    std::snprintf(text,sizeof(text),ecmgui_v2::ui::text("worker.stage2_phase_details_formatted",zh),s.phase.c_str(),s.current,s.total,s.batch,s.batches,
                  ecmgui::format_bound(s.b1).c_str(),ecmgui::format_bound(s.b2).c_str());
    std::string result=text;
    if(s.sigma){result+=" | "+s.curve_model;if(s.curve_model!="ed"&&s.curve_model!="edwards")result+=" param="+std::to_string(s.param);result+=" sigma="+std::to_string(s.sigma);}
    return result;
}
}
