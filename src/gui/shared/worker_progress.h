#pragma once
#include "worker_controller.h"
#include "task_display.h"
#include "bound_display.h"
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace ecmgui::ui {
struct ProgressLanguage {
    const char* (*translate)(const char*,bool);
    bool chinese;
    const char* operator()(const char* key) const { return translate(key,chinese); }
};
struct WorkerProgress {float fraction=0;std::string label="--",speed="--",iterations="--",eta="--",eta_detail="--";bool known=false;};
struct Stage2Batch {bool visible=false;float fraction=0;std::string label,remaining;};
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
inline const char* proof_phase_name(const std::string& phase, ProgressLanguage lang) {
    if (phase=="prepare") return lang("prp.prepare");
    if (phase=="fold") return lang("prp.fold");
    if (phase=="verify") return lang("prp.verify");
    return lang("prp.complete");
}
inline std::string proof_label(const ecmgui::ProgressInfo& p, ProgressLanguage lang) {
    std::string label=proof_phase_name(p.proof_phase,lang);
    if (p.proof_level) {
        label+="  "+std::string(lang("prp.level"))+" "+std::to_string(p.proof_level)+"/"+std::to_string(p.proof_power);
        label+=" ("+std::to_string(p.level_done)+"/"+std::to_string(p.level_total)+")";
        if (p.resumed_levels) label+="  "+std::string(lang("prp.resumed"))+" "+std::to_string(p.resumed_levels);
    }
    return label;
}
inline Stage2Batch pm1_batch(const ecmgui::WorkerView& worker,ProgressLanguage lang) {
    Stage2Batch out;
    const auto& progress=worker.progress;
    if ((!progress.pm1 && !progress.prp) || !worker.iteration_lanes.empty()) return out;
    const auto count=worker.stage1_execution.details.find("batch");
    const auto active=worker.stage1_execution.details.find("active");
    out.visible=true;
    out.fraction=static_cast<float>(std::clamp(progress.pct/100.,0.,1.));
    if (progress.pm1_phase=="b1") {
        out.label="Pminus1  "+std::string(lang("pm1.build_b1"));
        if (progress.pm1_target_b1) {
            out.label+="  B1=";
            if (progress.pm1_old_b1) out.label+=ecmgui::format_bound(progress.pm1_old_b1)+" → ";
            else out.label+="1 → ";
            out.label+=ecmgui::format_bound(progress.pm1_target_b1);
        }
        char pct[32];
        std::snprintf(pct,sizeof(pct),"  %.1f%%",progress.pct);
        out.label+=pct;
        return out;
    }
    if (!progress.proof_phase.empty()) {
        out.label="M"+std::to_string(progress.proof_exponent)+"  "+proof_label(progress,lang);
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
inline std::string curve_ranges(const std::vector<unsigned>& ids) {
    std::string ranges;
    for(size_t i=0;i<ids.size();++i){
        if(i)ranges+=",";
        const auto first=ids[i];
        ranges+=std::to_string(first);
        while(i+1<ids.size() && ids[i+1]-ids[i]==1)++i;
        if(ids[i]!=first)ranges+="–"+std::to_string(ids[i]);
    }
    return ranges;
}
inline Stage2Batch cpu_batch_bar(const ecmgui::CpuBatchProgress& batch) {
    return stage1_curve_batch(curve_ranges(batch.curves),batch.pct/100.,batch.eta);
}
inline Stage2Batch worker_stage1_batch(const ecmgui::WorkerView& worker, ProgressLanguage lang) {
    const auto& progress=worker.progress;
    if(progress.pm1 || progress.prp)return pm1_batch(worker,lang);
    if(worker.stage1_execution.backend!="cpu" || progress.cpu_active.curves.empty())
        return stage1_ntt_batch(worker.stage1_ntt);
    return cpu_batch_bar(progress.cpu_active);
}
inline bool has_cpu_batches(const ecmgui::WorkerView& worker) {
    return !worker.stage2 && worker.stage1_execution.backend=="cpu" &&
           !worker.progress.pm1 && !worker.progress.prp && worker.progress.cpu_batches.size()>1;
}
inline std::string task_eta(const ecmgui::ProgressInfo& p, bool detail, ProgressLanguage lang) {
    if (p.proof_phase=="fold" && p.eta_s<0 && p.fold_eta>0)
        return (p.fold_eta<1 ? std::string("<1 s") : eta_text(p.fold_eta,detail))+" ("+lang("prp.fold_only")+")";
    const auto eta=p.proof_phase=="prepare" && p.prepare_eta>=0 ? p.prepare_eta : p.eta_s;
    if (eta>0 && eta<1) return "<1 s";
    return eta_text(eta,detail);
}

inline std::string iteration_detail(const ecmgui::ProgressInfo& p,ProgressLanguage lang) {
    std::string line=p.pm1?"P−1":p.prp_cf?"PRP-CF":"PRP";
    if (p.prp_dc) line+=" DC";
    line+=" M"+std::to_string(p.proof_exponent);
    if (!p.valid) return line+"  |  "+lang("waiting_for_progress")+"  |  ETA --";
    if (const auto& s=p.pm1_segment; s.count) {
        line+=std::string(s.from?"  Stage1 ":"  Stage0 ")+std::to_string(s.index)+"/"+std::to_string(s.count)+
            "  B1="+ecmgui::format_bound(s.from)+" → "+ecmgui::format_bound(s.to);
        if (p.pm1_phase=="b1") line+="  "+std::string(lang("pm1.build_b1"));
        else line+="  "+std::to_string(p.pm1_done)+"/"+std::to_string(p.pm1_total)+" iter";
        char reading[64];
        std::snprintf(reading,sizeof(reading),"  %.2f%%",p.pm1_total?100.*p.pm1_done/p.pm1_total:100.);
        line+=reading+std::string("  ETA ")+eta_text(p.pm1_segment_eta,true);
        std::snprintf(reading,sizeof(reading),"  %.2f%%",p.pct);
        return line+"  |  B1="+ecmgui::format_bound(s.target)+reading+"  ETA "+task_eta(p,true,lang);
    }
    if (p.pm1 && p.pm1_phase=="b1") {
        line+="  B1=";
        if (p.pm1_old_b1) line+=ecmgui::format_bound(p.pm1_old_b1)+" → ";
        else line+="1 → ";
        if (p.pm1_target_b1) line+=ecmgui::format_bound(p.pm1_target_b1);
        char pct[64];
        std::snprintf(pct,sizeof(pct),"  |  %s  %.1f%%",lang("pm1.build_b1"),p.pct);
        return line+pct+"  |  ETA "+task_eta(p,true,lang);
    }
    if (p.pm1 && p.pm1_target_b1) {
        line+="  B1=";
        if (p.pm1_old_b1) line+=ecmgui::format_bound(p.pm1_old_b1)+" → ";
        line+=ecmgui::format_bound(p.pm1_target_b1);
        if (p.pm1_old_b1) line+="  |  "+std::string(lang(p.pm1_phase=="finish_old"?"pm1.finish_old":"pm1.extend"));
    }
    if (!p.proof_phase.empty()) line+="  |  "+proof_label(p,lang);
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
    return line+"  |  ETA "+task_eta(p,true,lang);
}

inline std::string iteration_details(const ecmgui::WorkerView& worker,ProgressLanguage lang,bool all) {
    std::string lines;
    for (const auto& row:worker.iteration_lanes) {
        if (!lines.empty()) lines+='\n';
        lines+=iteration_detail(row,lang);
        if (!all) break;
    }
    return lines;
}

inline WorkerProgress worker_progress(const ecmgui::WorkerView& worker,ProgressLanguage lang) {
    WorkerProgress out;const auto p=worker.stage2?worker.stage2_status.progress(false):worker.stage1_ntt.valid?worker.stage1_ntt.progress():worker.progress;
    char text[128];
    const auto rate=worker.iteration_lanes.empty()?p.iter_per_s:p.throughput;
    if(!worker.stage2&&std::isfinite(rate)&&rate>0){std::snprintf(text,sizeof(text),"%.0f",rate);out.iterations=text;}
    if(p.valid&&std::isfinite(p.pct)) {
        out.known=true;
        const double pct=std::clamp(p.pct,0.,100.);out.fraction=static_cast<float>(pct/100.);
        if(p.curves_total&&(worker.stage2||!worker.stage1_ntt.valid))std::snprintf(text,sizeof(text),"%llu / %llu  (%.1f%%)",p.curves_done,p.curves_total,pct);
        else std::snprintf(text,sizeof(text),"%.1f%%",pct);
        out.label=text;
        if (p.pm1_phase=="b1") out.label=std::string(lang("pm1.build_b1"))+" "+text;
        if(!p.proof_phase.empty()) {
            out.label=proof_label(p,lang);
            if(p.proof_phase!="prepare" || p.factor_bits)out.label+=std::string(" ")+text;
        }
        if(std::isfinite(p.s_per_curve)&&p.s_per_curve>0){
            std::snprintf(text,sizeof(text),"%.2f",p.s_per_curve);out.speed=(p.pm1||p.prp)&&p.s_per_curve<.01?"<0.01":text;
        }
        if ((p.prp || p.pm1) && !worker.stage2) {
            out.eta=task_eta(p,false,lang);
            out.eta_detail=task_eta(p,true,lang);
        } else if ((worker.stage2&&worker.stage2_status.queue_events?!worker.stop_requested:(p.s_per_curve>0 || p.equivalent_curves>=0))&&
                   std::isfinite(p.eta_s)&&p.eta_s>=0) {
            out.eta=eta_text(p.eta_s);out.eta_detail=eta_text(p.eta_s,true);
        }
    } else if(std::isfinite(worker.resume_pct)&&worker.resume_pct>=0) {
        out.known=true;
        const double pct=std::clamp(worker.resume_pct,0.,100.);out.fraction=static_cast<float>(pct/100.);
        std::snprintf(text,sizeof(text),lang("worker.resumed_percent"),pct);out.label=text;
    } else if(worker.running()||worker.state()==ecmgui::WorkerRunState::Restarting)out.label=lang("waiting_for_progress");
    if(!worker.iteration_lanes.empty()) {
        const auto& rows=worker.iteration_lanes;
        out.label=std::to_string(rows.size())+" / "+std::to_string(rows.front().batch)+" "+
                  lang("worker.lanes_active");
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

} // namespace ecmgui::ui
