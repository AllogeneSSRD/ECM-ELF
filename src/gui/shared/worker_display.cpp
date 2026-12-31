#include "worker_display.h"
#include <chrono>

namespace ecmgui {
bool dispatch(Workflow& workflow,const WorkerWeb::Command& command){
    if(!workflow.active())return false;
    using Action=WorkerWeb::Action;
    switch(command.action){
    case Action::Start: return workflow.start(command.worker);
    case Action::Stop: workflow.stop_worker(command.worker);break;
    case Action::StartAll: workflow.start_all();break;
    case Action::StopAll: workflow.stop_all();break;
    case Action::WatchOn: if(!workflow.task_watch_enabled())workflow.set_task_watch(true);break;
    case Action::WatchOff: if(workflow.task_watch_enabled())workflow.set_task_watch(false);break;
    }
    return true;
}

void WorkerDisplay::tick(const Workflow& workflow,unsigned long long now,const DeviceId& id,
                         const std::string& source,const std::string& tune_file){
    const auto& config_path=workflow.config_path;
    const auto& config=workflow.config;
    const auto& controller=workflow.controller;
    if(path_!=config_path){
        path_=config_path;
        stage2_views_.clear();devices_.clear();tunes.clear();stage2_engine_ids_.clear();
        stage2_tune_poll_=0;
    }
    source_=source;tune_file_=tune_file;
    auto timing_file=std::filesystem::u8path(config_path);
    if(!timing_file.empty())timing_file+=".stage2-timing.json";
    history.load(timing_file);
    const bool poll_tune=now>=stage2_tune_poll_;if(poll_tune)stage2_tune_poll_=now+1000;
    for(const auto& worker:controller.workers())if(worker.stage2 && !worker.pm1_stage2.exponent){
        const auto device=devices_[worker.index]=id(worker.device);
        history.observe(worker,device);
        const auto& stage2_status=worker.stage2_status;
        auto& views=stage2_views_[worker.index];
        for(auto it=views.begin();it!=views.end();)
            if(it->first&&it->first!=stage2_status.current&&!stage2_status.curves.count(it->first))it=views.erase(it);else ++it;
        for(const auto* stage:stage2_status.visible_curves()){
            auto& view=views[stage2_status.queue_events?stage->current:0];
            const auto curve=stage->save+"|"+std::to_string(stage->current)+"|"+std::to_string(stage->record)+"|"+std::to_string(stage->sigma);
            if(view.clock_curve!=curve||view.phase!=stage->phase){view.clock_curve=curve;view.phase=stage->phase;view.phase_at=view.batch_at=now;view.batch=stage->batch;}
            if(view.batch!=stage->batch){view.batch=stage->batch;view.batch_at=now;}
        }
        if(poll_tune){
            const auto base=std::filesystem::u8path(config_path).parent_path();
            auto file=tune_file_;
            const bool shared_tune = config.config_version() >= 3;
            if(file.empty() && shared_tune) {
                file=config.get("workers."+std::to_string(worker.index)+".shared","shared_tune_file",
                    config.get("shared","shared_tune_file",ecm_config::defaults::stage2_shared_tune_file));
            } else if(file.empty()) file=config.get("workers."+std::to_string(worker.index)+".stage2","stage2_tune_profile",config.get("stage2","stage2_tune_profile"));
            std::filesystem::path path;
            if(!file.empty()){path=std::filesystem::u8path(file);if(path.is_relative())path=base/path;}
            else if(!shared_tune)for(const auto& dir:{base,std::filesystem::u8path(worker.exe).parent_path()})for(const char* name:{"tune.toml","stage2_ecm_tune.toml"}){
                std::error_code error;const auto candidate=dir/name;if(path.empty()&&std::filesystem::is_regular_file(candidate,error))path=candidate;
            }
            std::error_code error;const auto stamp=std::filesystem::last_write_time(std::filesystem::u8path(worker.exe),error);
            stage2_engine_ids_[worker.index]=error?"unknown":std::to_string(stamp.time_since_epoch().count());
            tunes[worker.index].refresh(path);
        }
    }
}

const WorkerDisplay::PhaseView& WorkerDisplay::visual(const ecmgui::WorkerView& worker,const ecmgui::Stage2Curve& s){
    auto& view=stage2_views_[worker.index][worker.stage2_status.queue_events?s.current:0];
    const auto now=GetTickCount64();
    const auto engine=stage2_engine_ids_.find(worker.index);
    const auto scope=ui::stage2_scope(worker,s,devices_[worker.index],engine==stage2_engine_ids_.end()?"unknown":engine->second);
    const auto tune=tunes.find(worker.index);
    const auto identity=scope+"|"+std::to_string(s.current)+"|"+std::to_string(s.record)+"|"+std::to_string(s.sigma)+"|"+source_+"|"+tune_file_+"|"+std::to_string(tune==tunes.end()?0:tune->second.revision);
    if(view.identity!=identity){
        const auto phase_at=view.phase_at,batch_at=view.batch_at,batch=view.batch;const auto clock_curve=view.clock_curve;
        view=PhaseView{};view.identity=identity;view.phase=s.phase;view.clock_curve=clock_curve;
        view.phase_at=phase_at?phase_at:now;view.batch_at=batch_at?batch_at:now;view.batch=batch;
        const int mode=source_=="previous"?1:source_=="tune"?2:0;
        view.timing=ui::stage2_timing(history.lookup(scope),
            ui::stage2_uses_eds(s) || tune==tunes.end()?ui::no_phase_seconds():
            tune->second.value.lookup(s,devices_[worker.index]),mode);
    }
    if(view.phase!=s.phase){view.phase=s.phase;view.phase_at=view.batch_at=now;view.batch=0;}
    if(view.batch!=s.batch){view.batch=s.batch;view.batch_at=now;}
    const int phase=ui::stage2_phase_index(s.phase);const auto weights=view.timing.fractions(s);double fraction=0;
    if(phase>=0){
        for(int i=0;i<phase;++i)fraction+=weights[i];double local=0;
        if(s.batches){
            local=std::clamp(double(s.batch)/double(s.batches),0.,1.);
            if(worker.running()&&s.batch_left>0&&std::isfinite(s.batch_left))local=std::min(.99,local+(1-local)*double(now-view.batch_at)/1000/s.batch_left);
        }else if(worker.running()&&view.timing.seconds[phase]>0)local=std::min(.95,double(now-view.phase_at)/1000/view.timing.seconds[phase]);
        fraction+=weights[phase]*local;
    }
    const bool completed=s.phase=="complete"&&s.current>0&&worker.stage2_status.done>=s.current;
    view.high_water=std::max(view.high_water,ui::stage2_bounded_fraction(s,fraction,completed));
    return view;
}

void WorkerSnapshots::reset() {
    epoch=std::to_string(std::chrono::system_clock::now().time_since_epoch().count());
    revision=0;
    alerts={};
}

web_snapshot::Value WorkerSnapshots::build(const Workflow& workflow,WorkerDisplay& display,
                                          unsigned long long now,ui::ProgressLanguage language,
                                          const Label& state_label,const Label& task_label){
    using web_snapshot::Value;
    const auto& controller=workflow.controller;
    const bool active=workflow.active();
    Value snapshot; snapshot.type='o';
    Value workers; workers.type='a';
    using web_snapshot::flag;
    snapshot.set("schema",web_snapshot::number(3));
    snapshot.set("epoch",Value::string(epoch));
    snapshot.set("performance_history",flag(true));
    snapshot.set("revision",web_snapshot::number(++revision));
    const auto sample_ms=std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    snapshot.set("sample_ms",web_snapshot::number(sample_ms));
    for(const auto& worker:controller.workers()){
        Value row;row.type='o';
        const auto& pm=worker.pm1_stage2;
        const bool sections=pm.exponent!=0;
        auto progress=sections?ui::WorkerProgress{}:ui::worker_progress(worker,language);
        if(sections){
            progress.known=pm.total || pm.phase=="complete";
            if(pm.total){
                progress.fraction=static_cast<float>(double(pm.done)/pm.total);
                progress.label=std::to_string(pm.done)+" / "+std::to_string(pm.total);
            }else if(pm.phase=="complete"){
                progress.fraction=1;progress.label="100%";
            }
            if(pm.seconds_per_section>0)progress.speed=std::to_string(pm.seconds_per_section);
            if(pm.eta>=0)progress.eta=ui::eta_text(pm.eta);
        }
        const auto run_state=worker.state();
        alerts.observe(worker.index,worker.hits,
            run_state==ecmgui::WorkerRunState::Error,
            run_state==ecmgui::WorkerRunState::QueueEmpty&&!worker.stop_requested,sample_ms,worker.state_text(),
            workflow.task_watch_enabled(),worker.tasks_done,worker.last_sample_ms);
        const auto task=ecmgui::task_display(worker.task);
        const bool iteration=!sections && !worker.stage2 && (task.iterations() || worker.progress.pm1 || worker.progress.prp ||
            !worker.iteration_lanes.empty());
        web_snapshot::describe(row,worker,task,now,workflow.paused(worker.index));
        if (run_state==ecmgui::WorkerRunState::QueueEmpty && worker.tasks_done>0) {
            const auto& log=controller.task_log();
            for (auto it=log.rbegin();it!=log.rend();++it) {
                if (it->worker!=worker.index) continue;
                if (it->completed>0 && !it->task.empty())
                    row.set("last_completed",Value::string(it->task));
                break;
            }
        }
        const bool busy=worker.running()||run_state==ecmgui::WorkerRunState::Restarting||run_state==ecmgui::WorkerRunState::Starting;
        row.set("id",Value::number(std::to_string(worker.index)));
        row.set("device",Value::string(ui::worker_device_name(worker)));
        row.set("state",Value::string(state_label(worker)));
        row.set("task",Value::string(sections?"P-1 Stage2 M"+std::to_string(pm.exponent):
                                     worker.iteration_lanes.empty()?task_label(worker):
                                     ui::iteration_details(worker,language,false)));
        Value lanes;lanes.type='a';
        if(!sections)for (const auto& lane:worker.iteration_lanes)
            lanes.items.push_back(Value::string(ui::iteration_detail(lane,language)));
        row.set("lanes",std::move(lanes));
        row.set("progress",Value::string(progress.label));
        row.set("fraction",Value::number(std::to_string(progress.fraction)));
        row.set("speed",Value::string(progress.speed));
        row.set("iterations",Value::string(progress.iterations));
        row.set("progress_known",flag(progress.known));
        row.set("rate",Value::string(iteration?progress.iterations:progress.speed));
        row.set("rate_unit",Value::string(sections?"s/section":iteration?"iter/s":"s/curve"));
        row.set("stage",Value::string(sections||worker.stage2?"stage2":"stage1"));
        row.set("state_mark",Value::string(run_state==ecmgui::WorkerRunState::Error?"error":
            worker.stop_requested||run_state==ecmgui::WorkerRunState::Restarting?"pending":worker.running()?"active":"idle"));
        row.set("eta",Value::string(progress.eta));
        row.set("done",Value::number(std::to_string(worker.tasks_done)));
        row.set("hits",Value::number(std::to_string(worker.hits)));
        row.set("can_start",flag(active&&!busy&&!worker.stop_requested&&!workflow.config.dirty()&&
            workflow.schedule_valid()&&!workflow.paused(worker.index)));
        row.set("can_stop",flag(active&&busy&&!worker.stop_requested));
        Value batches;batches.type='a';
        const auto add_batch=[&](std::string label,float fraction)->Value&{
            auto& item=batches.items.emplace_back();item.type='o';
            item.set("label",Value::string(std::move(label)));
            if(std::isfinite(fraction))item.set("fraction",web_snapshot::number(std::clamp(fraction,0.f,1.f)));
            return item;
        };
        if(!sections&&worker.stage2&&worker.running()){
            const auto visible=worker.stage2_status.visible_curves();
            if(visible.size()>1 && worker.stage2_status.workers>1){
                // Multi-curve Stage2 parallel execution uses the same aggregated batch + expandable parts template
                // as CPU Stage1 multi-batch execution.
                std::vector<unsigned> active_ordinals;
                active_ordinals.reserve(visible.size());
                double frac_sum=0;
                Value parts;parts.type='a';
                for(const auto* curve:visible){
                    const auto& view=display.visual(worker,*curve);
                    active_ordinals.push_back(static_cast<unsigned>(curve->current));
                    frac_sum+=std::clamp(static_cast<double>(view.high_water),0.,1.);
                    Value part;part.type='o';
                    part.set("label",Value::string("#"+std::to_string(curve->current)));
                    part.set("curves",Value::string(std::to_string(curve->current)));
                    part.set("fraction",web_snapshot::number(std::clamp(view.high_water,0.f,1.f)));
                    if(curve->batches&&curve->batch_left>=0&&std::isfinite(curve->batch_left))
                        part.set("eta_s",web_snapshot::number(curve->batch_left));
                    // The group fraction is a summary. Each progress bar needs its
                    // own stage, phase boundaries and timing, including the first.
                    Value fields;fields.type='o';
                    web_snapshot::stage2_fields(fields,*curve);
                    part.set("details",std::move(fields));
                    part.set("phases",web_snapshot::phase_segments(*curve,view.timing));
                    parts.items.push_back(std::move(part));
                }
                const float avg_frac=static_cast<float>(frac_sum/static_cast<double>(visible.size()));
                std::string mode_label=worker.stage2_status.schedule_mode;
                if(mode_label.empty()){
                    mode_label=std::to_string(worker.stage2_status.workers)+"x";
                    if(worker.stage2_status.threads_per_curve)
                        mode_label+=std::to_string(worker.stage2_status.threads_per_curve)+"T";
                }
                const auto* lead=visible.front();
                const auto& lead_view=display.visual(worker,*lead);
                Value details;details.type='o';
                web_snapshot::stage2_fields(details,*lead);
                auto& item=add_batch(mode_label,avg_frac);
                item.set("curves",Value::string(ui::curve_ranges(active_ordinals)));
                item.set("details",std::move(details));
                item.set("phases",web_snapshot::phase_segments(*lead,lead_view.timing));
                if(worker.stage2_status.queue_eta>=0&&std::isfinite(worker.stage2_status.queue_eta))
                    item.set("eta_s",web_snapshot::number(worker.stage2_status.queue_eta));
                item.set("parts",std::move(parts));
            } else {
                for(const auto* curve:visible){
                    const auto& view=display.visual(worker,*curve);
                    Value details;details.type='o';
                    web_snapshot::stage2_fields(details,*curve);
                    auto& item=add_batch("#"+std::to_string(curve->current),view.high_water);
                    item.set("details",std::move(details));
                    item.set("phases",web_snapshot::phase_segments(*curve,view.timing));
                }
            }
        }else if(!sections&&!worker.stage2){
            const auto batch=ui::worker_stage1_batch(worker,language);
            if(batch.visible){
                auto& item=add_batch(batch.label,batch.fraction);
                const auto& ntt=worker.stage1_ntt;
                const auto& cpu_active=worker.progress.cpu_active;
                if (!iteration && ntt.valid && ntt.curves) {
                    item.set("first",Value::string(std::to_string(ntt.first+1)));
                    item.set("count",Value::string(std::to_string(ntt.curves)));
                    item.set("active",flag(ntt.active));
                    if (std::isfinite(ntt.batch_eta_s) && ntt.batch_eta_s>=0)
                        item.set("eta_s",web_snapshot::number(ntt.batch_eta_s));
                } else if (!iteration && !cpu_active.curves.empty()) {
                    item.set("curves",Value::string(ui::curve_ranges(cpu_active.curves)));
                    if (std::isfinite(cpu_active.eta) && cpu_active.eta>=0)
                        item.set("eta_s",web_snapshot::number(cpu_active.eta));
                }
                if(ui::has_cpu_batches(worker)){
                    Value parts;parts.type='a';
                    for(const auto& cpu:worker.progress.cpu_batches){
                        const auto bar=ui::cpu_batch_bar(cpu);
                        Value part;part.type='o';
                        part.set("label",Value::string(bar.label));
                        part.set("curves",Value::string(ui::curve_ranges(cpu.curves)));
                        if(std::isfinite(bar.fraction))
                            part.set("fraction",web_snapshot::number(std::clamp(bar.fraction,0.f,1.f)));
                        if(std::isfinite(cpu.eta)&&cpu.eta>=0)part.set("eta_s",web_snapshot::number(cpu.eta));
                        parts.items.push_back(std::move(part));
                    }
                    item.set("parts",std::move(parts));
                }
            }
        }
        row.set("batches",std::move(batches));
        const auto& samples=sections?pm.history:iteration?worker.pm1_iter_history:worker.hist_s_per_curve;
        Value history;history.type='a';
        constexpr size_t max_web_samples=180;
        const auto first=samples.size()-std::min(samples.size(),max_web_samples);
        for(size_t i=first;i<samples.size();++i){
            const float sample=samples[i];
            history.items.push_back(std::isfinite(sample)&&sample>0?Value::number(std::to_string(sample)):Value{});
        }
        row.set("history",std::move(history));
        workers.items.push_back(std::move(row));
    }
    snapshot.set("workers",std::move(workers));
    snapshot.set("alerts",alerts.snapshot());
    // Only safe, structured events from this workflow. Do not serialize the raw log.
    Value events; events.type='a';
    const auto& tasks=controller.task_log();
    for(size_t i=tasks.size()-std::min<size_t>(tasks.size(),32);i<tasks.size();++i){
        const auto& entry=tasks[i];
        Value event;event.type='o';
        event.set("worker",web_snapshot::number(entry.worker));
        event.set("time",Value::string(entry.timestamp));
        event.set("number",Value::string(ecmgui::task_display(entry.task).number));
        event.set("completed",web_snapshot::number(entry.completed));
        events.items.push_back(std::move(event));
    }
    snapshot.set("events",std::move(events));
    snapshot.set("control",flag(active));
    snapshot.set("task_watch",flag(workflow.task_watch_enabled()));
    return snapshot;
}
} // namespace ecmgui
