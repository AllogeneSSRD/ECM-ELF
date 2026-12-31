#pragma once

#include "task_display.h"
#include "worker_controller.h"
#include "stage2_progress.h"
#include "io/json.h"
#include <algorithm>
#include <cmath>
#include <deque>
#include <map>

// Presentation fields only. Never send the raw assignment, console output,
// effective configuration, file names, hardware UUIDs or a command line.
namespace ecmgui::web_snapshot {
using Value = ecm_results::json::Value;
inline Value flag(bool enabled) {
    Value out;
    out.type='b';
    out.scalar=enabled?"true":"false";
    return out;
}
template<typename T> inline Value number(T value) {
    return Value::number(std::to_string(value));
}

// A suspended tab can miss a transition entirely. Keep only typed, bounded
// notifications for this service epoch, never console text or factor values.
class RecentAlerts {
    struct State {
        long long hits=0;
        bool failed=false, empty_notified=false;
        long long completed=0;
        unsigned long long last_sample_ms=0;
    };
    std::map<int,State> previous_;
    std::deque<Value> entries_;
    unsigned long long sequence_=0;
    std::map<unsigned long long,std::string> local_errors_;
public:
    void observe(int id, long long hits, bool failed, bool empty, long long time_ms, const std::string& reason = {},
                 bool watching=false, long long completed=0, unsigned long long last_sample_ms=0) {
        const auto add=[&](const char* kind,long long count) {
            Value row;
            row.type='o';
            row.set("id",number(++sequence_));
            row.set("worker",number(id));
            row.set("kind",Value::string(kind));
            row.set("count",number(count));
            row.set("time_ms",number(time_ms));
            if(entries_.size()==96) {
                local_errors_.erase(sequence_-96);
                entries_.pop_front();
            }
            if(std::string_view(kind)=="error" && !reason.empty()) local_errors_[sequence_]=reason;
            entries_.push_back(std::move(row));
        };
        const auto [it,first]=previous_.try_emplace(id);
        auto& last=it->second;
        if(!first&&hits>last.hits)add("hit",hits-last.hits);
        if(failed&&!last.failed)add("error",1);
        // Empty Stage2 probes emit a queue summary counted in progress_lines.
        // Only a valid task sample, completion or hit rearms an empty alert.
        // A fresh probe resets the sample clock to zero; keep its high-water mark.
        const bool activity=completed>last.completed || last_sample_ms>last.last_sample_ms || hits>last.hits;
        const bool same_queue=last.empty_notified && !activity;
        if(empty&&!same_queue)add("empty",1);
        last={hits,failed,empty||(watching&&same_queue),completed,std::max(last_sample_ms,last.last_sample_ms)};
    }
    // Native desktop only. Never include diagnostics in the HTTP snapshot.
    Value local_errors() const {
        Value details; details.type='o';
        for(const auto& entry:local_errors_)
            details.set(std::to_string(entry.first),Value::string(entry.second));
        return details;
    }
    Value snapshot() const {
        Value rows;
        rows.type='a';
        rows.items.assign(entries_.begin(),entries_.end());
        return rows;
    }
};

inline void stage2_fields(Value& fields, const ecmgui::Stage2Curve& curve) {
    if (!curve.valid) return;
    // Preserve all digits through JSON.parse, even above Number.MAX_SAFE_INTEGER.
    const auto add=[&](const char* name, unsigned long long value) {
        if (value) fields.set(name,Value::string(std::to_string(value)));
    };
    if (!curve.curve_model.empty()) fields.set("curve",Value::string(curve.curve_model));
    if ((curve.curve_model=="mont"||curve.curve_model=="montgomery")&&curve.param>=0)
        fields.set("param",Value::string(std::to_string(curve.param)));
    if (!curve.backend.empty()) fields.set("backend",Value::string(curve.backend));
    if (!curve.phase.empty()) {
        fields.set("phase",Value::string(curve.phase));
        const int phase=ui::stage2_phase_index(curve.phase);
        if (phase>=0) fields.set("phase_key",Value::string(ui::stage2_phase_keys[phase]));
    }
    if (curve.batches && std::isfinite(curve.batch_left) && curve.batch_left>=0)
        fields.set("phase_eta_s",number(curve.batch_left));
    if (std::isfinite(curve.elapsed) && curve.elapsed>0)
        fields.set("curve_elapsed_s",number(curve.elapsed));
    add("sigma",curve.sigma);
    add("B1",curve.b1); add("B2",curve.b2);
    add("D",curve.d); add("P",curve.p);
    add("fft_length",curve.fft_length); add("ntt_length",curve.ntt_length);
    if (!curve.fft_description.empty()) fields.set("fft_description",Value::string(curve.fft_description));
    if (!curve.polymult_isa.empty()) fields.set("polymult_isa",Value::string(curve.polymult_isa));
    add("record",curve.record);
    add("current",curve.current);
    add("batch",curve.batch); add("batches",curve.batches);
    add("bits",curve.bits);
    using Scope=ecmgui::Stage2Memory::Scope;
    if (curve.memory.scope!=Scope::None) {
        fields.set("memory_scope",Value::string(curve.memory.scope==Scope::Ram?"RAM":
            curve.memory.scope==Scope::CudaArena?"CUDA":"OpenCL"));
        if (curve.memory.used_bytes) fields.set("used_bytes",Value::string(std::to_string(*curve.memory.used_bytes)));
        if (curve.memory.budget_bytes) fields.set("budget_bytes",Value::string(std::to_string(*curve.memory.budget_bytes)));
    }
}

// The native progress bar already owns these segment widths. Keep its
// fallback widths distinct from measured and profile-based durations.
inline Value phase_segments(const ecmgui::Stage2Curve& curve, const ui::Stage2Timing& timing) {
    const auto weights=timing.fractions(curve);
    Value segments; segments.type='a';
    for (size_t i=0;i<weights.size();++i) {
        Value section; section.type='o';
        section.set("key",Value::string(ui::stage2_phase_keys[i]));
        if (std::isfinite(weights[i])) section.set("weight",number(weights[i]));
        if (std::isfinite(timing.seconds[i]) && timing.seconds[i]>=0 && timing.sources[i]) {
            section.set("seconds",number(timing.seconds[i]));
            section.set("source",Value::string(timing.sources[i]==1?"previous":"tune"));
        }
        segments.items.push_back(std::move(section));
    }
    return segments;
}

// The old labels remain available to classic clients. V3 does not parse
// translated labels for counts, completion state or the scope of an ETA.
inline Value iteration_fields(const ProgressInfo& p) {
    Value item; item.type='o';
    item.set("valid",flag(p.valid));
    if (p.lane) item.set("lane",number(p.lane));
    if (p.proof_exponent) item.set("number",Value::string("M"+std::to_string(p.proof_exponent)));
    item.set("type",Value::string(p.pm1?"P-1":std::string(p.prp_cf?"PRP-CF":"PRP")+(p.prp_dc?" DC":"")));
    if (!p.valid) return item;
    const auto count=[&](const char* key,unsigned long long value) {
        item.set(key,Value::string(std::to_string(value)));
    };
    if (p.pm1_old_b1) count("old_b1",p.pm1_old_b1);
    if (p.pm1_target_b1) count("target_b1",p.pm1_target_b1);
    if (const auto& segment=p.pm1_segment; segment.count) {
        count("segment",segment.index);
        count("segments",segment.count);
        count("segment_from",segment.from);
        count("segment_to",segment.to);
        item.set("segment_fraction",number(p.pm1_total ? double(p.pm1_done)/double(p.pm1_total) : 1.));
        if (p.pm1_segment_eta>=0) item.set("segment_eta_s",number(p.pm1_segment_eta));
    }
    if (p.pm1_first_known) count("first_total",p.pm1_first_total);
    if (!p.pm1_phase.empty()) item.set("pm1_phase",Value::string(p.pm1_phase));
    if (!p.proof_phase.empty()) {
        item.set("proof_phase",Value::string(p.proof_phase));
        if (p.proof_level) {
            item.set("level",number(p.proof_level));
            item.set("power",number(p.proof_power));
            item.set("level_done",number(p.level_done));
            item.set("level_total",number(p.level_total));
        }
        if (p.resumed_levels) item.set("resumed_levels",number(p.resumed_levels));
        if (p.factor_bits) item.set("factor_bits",number(p.factor_bits));
    } else if (std::isfinite(p.iter_per_s) && p.iter_per_s>0) item.set("iter_s",number(p.iter_per_s));
    if (p.proof_phase!="prepare" || p.factor_bits) {
        count("done",p.pm1_done);
        count("total",p.pm1_total);
    }
    if (std::isfinite(p.pct) && p.pct>=0 && p.pct<=100) item.set("fraction",number(p.pct/100.));
    if (p.proof_phase=="prepare" && std::isfinite(p.prepare_eta) && p.prepare_eta>=0)
        item.set("prepare_eta_s",number(p.prepare_eta));
    else if (std::isfinite(p.eta_s) && p.eta_s>=0) item.set("eta_s",number(p.eta_s));
    else if (p.proof_phase=="fold" && std::isfinite(p.fold_eta) && p.fold_eta>0)
        item.set("fold_eta_s",number(p.fold_eta));
    return item;
}

inline void handoff_fields(Value& fields,const WorkerView& worker,const TaskDisplay& task) {
    if (worker.stage2 || task.prp) return;
    const auto& plan=worker.stage1_handoff;
    if (task.pm1) {
        fields.set("handoff",Value::string(plan.pm1_local?"ecm_elf":plan.pm1_prime95?"prime95":"off"));
        return;
    }
    bool local=plan.local,prime=plan.prime95,fallback=plan.local_fallback;
    const auto& stage=worker.stage1_execution;
    if (!plan.legacy && prime && !stage.param.empty() && stage.param!="m0" && stage.param!="m3") {
        prime=false;
        local=local || fallback;
        if (!local) {
            fields.set("handoff",Value::string("incompatible"));
            return;
        }
    }
    fields.set("handoff",Value::string(prime?(local?"both":fallback?"fallback":"prime95"):local?"ecm_elf":"off"));
    if (!local && !fallback) return;
    if (plan.edwards_only) fields.set("edwards_only",flag(true));
    Value candidates;candidates.type='a';
    for (const auto id:plan.local_candidates)
        if (id>0 && id<=64 && candidates.items.size()<64)candidates.items.push_back(number(id));
    if (!candidates.items.empty()) fields.set("receivers",std::move(candidates));
    else fields.set("receiver_state",Value::string(plan.local_worker_rules.empty()?"invalid":
        plan.local_status.bits?"unmatched":"waiting_width"));
}

inline Value details(const ecmgui::WorkerView& worker, const ecmgui::TaskDisplay& task) {
    Value fields;
    fields.type='o';
    if(const auto& s=worker.pm1_stage2;s.exponent){
        const auto digits=[&](const char* key,unsigned long long value){
            fields.set(key,Value::string(std::to_string(value)));
        };
        const auto id="M"+std::to_string(s.exponent);
        fields.set("number",Value::string(id));
        fields.set("type",Value::string("P-1"));
        fields.set("pm1_stage2",flag(true));
        fields.set("backend",Value::string("gwnum"));
        fields.set("phase",Value::string(s.phase));
        if(!worker.application_version.empty())fields.set("version",Value::string(worker.application_version));
        if(task.pm1 && task.number==id){
            if(task.has_factors)fields.set("has_factors",flag(true));
            if(!s.b1)fields.set("B1",Value::string(task.b1));
            if(!s.b2)fields.set("B2",Value::string(task.b2));
        }
        if(s.b1)digits("B1",s.b1);
        if(s.b2)digits("B2",s.b2);
        if(s.start_b2)digits("start_b2",s.start_b2);
        if(s.current_b2)digits("current_b2",s.current_b2);
        if(s.d)digits("D",s.d);
        if(s.poly1 && s.poly2){digits("poly1",s.poly1);digits("poly2",s.poly2);}
        if(s.fft)digits("fft_length",s.fft);
        if(!s.fft_description.empty())fields.set("fft_description",Value::string(s.fft_description));
        if(!s.polymult_isa.empty())fields.set("polymult_isa",Value::string(s.polymult_isa));
        if(s.threads)fields.set("threads",number(s.threads));
        if(s.memory>0)fields.set("estimated_mib",number(s.memory));
        if(s.budget)digits("budget_mib",s.budget);
        if(s.total){digits("completed",s.done);digits("total",s.total);}
        if(s.checkpoint)digits("checkpoint_done",s.checkpoint_done);
        if(s.elapsed>0)fields.set("elapsed_s",number(s.elapsed));
        if(s.eta>=0)fields.set("phase_eta_s",number(s.eta));
        if(!s.result.empty()){
            fields.set("result",Value::string(s.result));
            fields.set("init_s",number(s.init_s));
            fields.set("main_s",number(s.main_s));
            fields.set("gcd_s",number(s.gcd_s));
            fields.set("maxerr",number(s.maxerr));
        }
        return fields;
    }
    if (task.valid) {
        fields.set("number",Value::string(task.number));
        fields.set("type",Value::string(task.prp?task.prp_name():task.pm1?"P-1":"ECM"));
        if (task.has_factors) fields.set("has_factors",flag(true));
        if (task.curves) fields.set("requested",Value::string(std::to_string(task.curves)));
        if (task.from_save) fields.set("source",Value::string("saved_n"));
        else if (task.stage2_save) fields.set("source",Value::string(task.partial_save?"part":"saved"));
        if (!task.b1.empty()) fields.set("B1",Value::string(task.b1));
        if (!task.b2.empty()) fields.set("B2",Value::string(task.b2));
    }
    if (!worker.application_version.empty()) fields.set("version",Value::string(worker.application_version));
    if (worker.cpu_layout && worker.cpu_layout->stage2==worker.stage2) {
        const auto& layout=*worker.cpu_layout;
        fields.set("threads",number(layout.p+layout.e+layout.smt_p+layout.smt_e));
        fields.set("performance_cores",number(layout.p));
        fields.set("efficiency_cores",number(layout.e));
        fields.set("smt",number(layout.smt_p+layout.smt_e));
    }
    if (worker.stage2) {
        const auto& status=worker.stage2_status;
        stage2_fields(fields,status);
        if (status.valid && status.workers>1) {
            fields.set("curve_workers",number(status.workers));
            if (status.threads_per_curve)
                fields.set("threads_per_curve",number(status.threads_per_curve));
        }
        if (status.valid && status.total) {
            fields.set("completed",Value::string(std::to_string(status.done)));
            fields.set("total",Value::string(std::to_string(status.total)));
        }
    } else {
        const auto& stage=worker.stage1_execution;
        handoff_fields(fields,worker,task);
        if (const auto bytes=worker.working_set_bytes())
            fields.set("working_set_bytes",Value::string(std::to_string(*bytes)));
        if (worker.iteration_lanes.empty()) {
            if (worker.progress.pm1 || worker.progress.prp)
                fields.set("iteration",iteration_fields(worker.progress));
        } else {
            Value lanes; lanes.type='a';
            for (const auto& lane:worker.iteration_lanes) lanes.items.push_back(iteration_fields(lane));
            fields.set("iterations",std::move(lanes));
        }
        if (!stage.backend.empty()) fields.set("backend",Value::string(stage.backend));
        if (!stage.curve.empty()) fields.set("curve",Value::string(stage.curve));
        if (stage.curve=="mont" && stage.param.size()>1) fields.set("param",Value::string(stage.param.substr(1)));
        // Only forward known display fields. Execution metadata can also contain local paths.
        for (const char* key:{"B1","B2","sigma","D","P","cpu_impl","modulus_bits","threads","ibdwt_isa",
                             "ibdwt_lanes","ibdwt_p","simd_lanes","naf","prac","prac_entries","ntt_memory_per_curve_bytes",
                             "fft_length","fft_len","fft","fft_shape",
                             "fft_description","ntt_length","ntt_shape",
                             "ntt_type","ntt_bits","platform","batch","active","length","shape","bpw","iter_total",
                             "kernel_weight","tpi","tpb","chain","algorithm","ntt_graph_bits","ntt_bpw",
                             "ntt_memory_config_mib","ntt_memory_device_bytes","max_curves_in_memory","ntt_naf_memory_mb",
                             "owned_bytes","observed_bytes","budget_bytes","target_bits"}) {
            const auto it=stage.details.find(key);
            if (it==stage.details.end() || it->second.empty() || it->second.size()>(std::string_view(key)=="fft_description"?255u:96u)) continue;
            fields.set(key,Value::string(it->second));
        }
        if (worker.stage1_ntt.valid && worker.stage1_ntt.total) {
            fields.set("completed",Value::string(std::to_string(worker.stage1_ntt.completed)));
            fields.set("total",Value::string(std::to_string(worker.stage1_ntt.total)));
        } else if (worker.progress.valid && worker.progress.curves_total) {
            fields.set("completed",Value::string(std::to_string(worker.progress.curves_done)));
            fields.set("total",Value::string(std::to_string(worker.progress.curves_total)));
        } else if (task.curves) fields.set("total",Value::string(std::to_string(task.curves)));
        // The controller reports in-flight CPU work independently of its
        // completed records. A missing report must not become a zero.
        const auto& p=worker.progress;
        if (p.valid && !worker.stage1_ntt.valid && !p.pm1 && !p.prp && !p.gpu && p.curves_total &&
            std::isfinite(p.equivalent_curves) && p.equivalent_curves>=static_cast<double>(p.curves_done) &&
            p.equivalent_curves<=static_cast<double>(p.curves_total)) {
            Value cpu;
            cpu.type='o';
            cpu.set("equivalent_curves",number(p.equivalent_curves));
            cpu.set("active_curves",number(p.cpu_active.curves.size()));
            cpu.set("active_batches",number(p.cpu_batches.size()));
            if (!p.cpu_active.curves.empty() && std::isfinite(p.cpu_active.eta) && p.cpu_active.eta>=0)
                cpu.set("active_eta_s",number(p.cpu_active.eta));
            if (std::isfinite(p.s_per_curve) && p.s_per_curve>0)
                cpu.set("s_per_curve",number(p.s_per_curve));
            fields.set("cpu_work",std::move(cpu));
        }
    }
    const auto elapsed=!worker.stage2 && worker.stage1_ntt.valid
        ? worker.stage1_ntt.progress().elapsed_s : worker.progress.valid?worker.progress.elapsed_s:0.;
    if (std::isfinite(elapsed) && elapsed>0) fields.set("elapsed_s",number(elapsed));
    if (worker.resume_pct>=0 && std::isfinite(worker.resume_pct)) fields.set("resume_pct",number(worker.resume_pct));
    return fields;
}

inline void describe(Value& row, const ecmgui::WorkerView& worker, const ecmgui::TaskDisplay& task,
                     unsigned long long now, bool scheduled_pause) {
    using State=ecmgui::WorkerRunState;
    const auto state=worker.state();
    const auto code=worker.stop_requested?"stopping":state==State::Error?"error":
        state==State::Restarting?"restarting":state==State::Starting?"starting":
        state==State::Running?"running":scheduled_pause?"paused":state==State::QueueEmpty?"empty":"stopped";
    row.set("state_code",Value::string(code));
    row.set("name",Value::string(worker.name));
    row.set("target",Value::string(worker.pm1_stage2.exponent?"cpu":worker.execution_target));
    if (!worker.pm1_stage2.exponent && worker.execution_target=="gpu") {
        row.set("device_index",number(worker.device));
        row.set("gpu_backend",Value::string(worker.gpu_backend));
    }
    row.set("restarts",number(worker.restarts()));
    row.set("breaker",flag(worker.breaker_tripped()));
    if(worker.settings_pending())row.set("settings_pending",flag(true));
    row.set("duplicate_device",flag(worker.duplicate_device));
    row.set("old_driver",flag(worker.old_driver));
    row.set("scheduled_pause",flag(scheduled_pause));
    row.set("progress_lines",number(worker.progress_lines));
    if (worker.last_sample_ms && now>=worker.last_sample_ms)
        row.set("sample_age_ms",number(now-worker.last_sample_ms));
    row.set("details",details(worker,task));
}
} // namespace ecmgui::web_snapshot
