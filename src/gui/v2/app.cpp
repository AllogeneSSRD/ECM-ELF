#include "app.h"
#include "version.h"
#include "ui/navigation.h"
#include "ui/i18n.h"
#include "ui/chart.h"
#include "ui/checkbox.h"
#include "ui/worker_presentation.h"
#include "ui/log_presentation.h"
#include "ui/group_order_presentation.h"
#include "../shared/task_display.h"
#include "ecm/platform/gpu_worker.h"
#include "imgui_internal.h" // DockBuilder is kept in the v2 layout module.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <thread>
#include <cstring>

namespace ecmgui_v2 {
namespace {
std::string executable_path(const std::string& input, const std::string& base) {
    if (input.empty()) return {};
    auto path = std::filesystem::u8path(input);
    if (!path.is_absolute()) {
        auto candidate = std::filesystem::u8path(base) / path;
        path = std::filesystem::exists(candidate) ? candidate : std::filesystem::u8path(ecmgui::exe_dir()) / path;
    }
    return std::filesystem::weakly_canonical(path).u8string();
}
}
App::App(UiState& value, FILE* log) : state(value), controller(config), log_(log) {
    gen_options.curve_type = "e";
    restore_probability();
    if(state.ui_language_file.empty())state.ui_language_file=state.ui_language=="zh"?"chineseSimplified.xml":"english.xml";
    if(ui::language_directory().empty()){std::string error;ui::load_languages(ecmgui::exe_dir()+"/localization/v2",error,state.ui_language_file);if(!error.empty())trace("localization: "+error);}
    // Settings opens outside the dock workspace.
    if(state.ui_page==5){state.ui_page=0;open_settings();}
    if(state.ui_right_pages&(1<<5)){state.ui_right_pages&=~(1<<5);reset_layout=true;}
    if((state.ui_right_pages&479)==479){state.ui_right_pages&=~1;reset_layout=true;}
    if(state.ui_right_page==5)for(int i:{4,3,2,1,0,6,7,8})if(ui::pinned(state.ui_right_pages,i)){state.ui_right_page=i;break;}
    if(state.ui_right_pages){
        if(!state.ui_right_visible||state.layout().find("v2.tools")!=std::string::npos)reset_layout=true;
        state.ui_right_visible=true;
    }
    if(ui::pinned(state.ui_right_pages,state.ui_page))for(int i=0;i<9;++i)if(i!=5&&!ui::pinned(state.ui_right_pages,i)){state.ui_page=i;break;}
    tab_known_=state.dock_tab_saved;
    const bool hidden[]{state.ui_nav_hide_tab_bar,state.ui_workspace_hide_tab_bar,state.ui_right_hide_tab_bar};
    for(int i=0;i<3;++i)tab_known_[i]=tab_known_[i]||hidden[i];
    logs_visible=state.ui_logs&&(state.ui_page==0||state.ui_logs_keep_visible||(ui::pinned(state.ui_right_pages,0)&&state.ui_right_page==0));
    controller.set_sinks([this](const std::string& text) { trace(text); }, [this](const ecmgui::WorkerNotice& notice) {
        if (notices.size() == 32) notices.erase(notices.begin()); notices.push_back(notice);
        if (!notice.text.empty()) {status = notice.text;toast(notice.text,notice.kind==ecmgui::WorkerNotice::Kind::Error);}
    });
}
App::~App() { stop_primenet(true);worker_web_.stop();shutdown_workers(); }
void App::toast(const std::string& text,bool error,bool repeat) {
    if(text.empty())return;
    if(!repeat&&!toasts.empty()&&toasts.back().text==text){toasts.back().until=GetTickCount64()+4000;toasts.back().error|=error;return;}
    if(toasts.size()==4)toasts.pop_front();toasts.push_back({text,GetTickCount64()+4000,error});
}
void App::notify_group_order(){
    const bool zh=state.ui_language=="zh";
    group_order_success=ui::order_succeeded(group_order_job.result,group_order_job.error);
    ++group_order_completions;
    std::string message=ui::text(group_order_success?"go.finished":"go.failed",zh);
    if(!group_order_success){
        const auto result_status=group_order_job.result.get("status").text();
        if(!result_status.empty())message+=" · "+std::string(ui::text(("go.status."+result_status).c_str(),zh));
        else if(!group_order_job.error.empty())message+=" · "+group_order_job.error;
    }
    toast(message,!group_order_success,true);
}
void App::trace(const std::string& text) {
    if (messages.size() == 4000) messages.pop_front(); messages.push_back(text);
    std::fprintf(log_, "app: %s\n", text.c_str()); std::fflush(log_);
}
void App::initialize(const std::string& path, bool disable_nvml, bool load_preferences) {
    no_nvml = disable_nvml;
    if (!path.empty()) load_config(path,load_preferences); else status = "Open a workflow TOML to manage workers.";
    if (!no_nvml) {
        if(!gpu.start(500))trace("GPU monitor unavailable: " + gpu.reason());
        else {gpu_details.start(gpu.nvml_source(),gpu.devices());gpu_clocks.start(gpu.nvml_source(),system_clock_query_tool());}
    }
}
bool App::load_config(const std::string& input, bool load_preferences) {
    if (controller.busy()) { status = "Stop all workers before changing workflow."; return false; }
    std::snprintf(config_input,sizeof(config_input),"%s",input.c_str());
    try {
        const auto path = std::filesystem::weakly_canonical(std::filesystem::absolute(std::filesystem::u8path(input))).u8string();
        ecmgui::FileStamp loaded_stamp;
        ecmgui::stamp_file(path, loaded_stamp);
        std::string error; ecm_config::TomlFile candidate;
        if (!candidate.load(path, error)) throw std::runtime_error(error);
        const int worker_count = ecm_config::configured_workflow_worker_count(candidate.lines(), path);
        const auto pause_rows=ecm_config::toml_string_array(candidate.get("gui","pause_schedule","[]"));
        PauseSchedule schedule;
        PauseScheduleError schedule_error;
        schedule.parse(pause_rows,schedule_error);
        group_order_job.cancel();
        group_order_loaded=false;
        if(config_path!=path) {
            primenet_resumable_.clear();
            set_task_watch(false);
            scheduled_paused_.clear();
            scheduled_resume_.clear();
            scheduled_autostart_.clear();
        }
        if(load_preferences) {
            if(!state.load(candidate))trace(state.notice);
            else {
                const auto language_file=state.ui_language_file.empty()?
                    (state.ui_language=="zh"?"chineseSimplified.xml":"english.xml"):state.ui_language_file;
                if(language_file!=ui::selected_language_file())select_language_file(language_file);
            }
        }
        if(config_path!=path || (primenet.loaded && (config.get("primenet","enabled")!=candidate.get("primenet","enabled")||
            config.get("primenet","transport")!=candidate.get("primenet","transport")||
            config.get("primenet","keep_running")!=candidate.get("primenet","keep_running")))){
            stop_primenet(false);primenet={};
        }
        if(config_path!=path || load_preferences)restore_probability();
        if (primenet.loaded && !primenet.step)
            primenet.manual = candidate.get("primenet", "communication_mode") == "manual";
        config = std::move(candidate); config_path = path; workflow_worker_count = worker_count;
        config_stamp = loaded_stamp;
        workflow_source_ = config.workflow_source();
        leases_.clear();log_views_.clear();log_last_worker_=-1;
        saved_clock_profiles.clear();saved_clock_automatic.clear();clock_drafts.clear();
        clock_profiles_valid=parse_clock_profiles(config.get("gui","gpu_clock_ranges"),saved_clock_profiles,&saved_clock_automatic);
        // Loading a different workflow does not replay startup commands. The
        // first valid workflow seeds per-GPU policies once for this process.
        if(!clock_policies_seeded){
            clock_policies_seeded=true;
            for(const auto& entry:saved_clock_profiles)if(!clock_auto_policies.count(entry.first)){
                auto& policy=clock_auto_policies[entry.first];policy.range=entry.second;policy.enabled=saved_clock_automatic.count(entry.first)!=0;
            }
        }
        if(!clock_profiles_valid)trace("Invalid gui.gpu_clock_ranges; clock profile saving disabled until corrected and reloaded.");
        std::snprintf(config_input, sizeof(config_input), "%s", path.c_str());
        configure_workers(); ready = true;
        gen_valid = false;
        gen_preview = {};
        gen_batches.clear();
        gen_workers.clear();
        for (const auto& worker : controller.workers())
            if (worker.accepts_stage1) gen_workers.insert(worker.index);
        if (!gen_workers.count(gen_worker)) gen_worker = gen_workers.empty() ? 0 : *gen_workers.begin();
        gen_split = false;
        selected_results.clear(); result_filter=ecmgui::ResultFilter{};result_view_dirty=true;
        autostart_pending = true;
        results.set_paths(ecmgui::result_paths(config.lines(), config_path, static_cast<int>(controller.workers().size())));
        result_copies.load(std::filesystem::u8path(config_path),{},config.get("gui","results_last_copy_utc"));
        workflow_load_error.clear();status = "Workflow opened."; trace("config=" + path);
        install_pause_schedule(std::move(schedule),schedule_error,pause_rows);
        SYSTEMTIME local_time{};
        GetLocalTime(&local_time);
        update_pause_schedule(local_time);
        configure_worker_web();
        return true;
    } catch (const std::exception& error) { workflow_load_error=status=error.what();trace(status);return false; }
}
// Merge metadata only after comparing the unedited disk baseline. Reapplying local
// edits before this comparison would hide external edits to the same field.
bool App::refresh_workflow() {
    ecmgui::FileStamp before, after;
    const auto changed = [&] {
        status = ui::text("message.workflow_changed_externally", state.ui_language == "zh");
        return false;
    };
    if (!ecmgui::stamp_file(config_path, before)) return changed();
    if (before.size == config_stamp.size && before.hash == config_stamp.hash) {
        config_stamp = before;
        return true;
    }
    ecm_config::TomlFile disk;
    std::string error;
    if (!disk.load(config_path, error)) { status = error; return false; }
    if (disk.workflow_source() != workflow_source_ ||
        !ecmgui::stamp_file(config_path, after) || before.hash != after.hash || before.size != after.size)
        return changed();
    config.replay_edits(disk);
    config = std::move(disk);
    config_stamp = after;
    return true;
}

// After saving one GUI-owned field, keep other pending edits out of the disk baseline.
void App::adopt_workflow(ecm_config::TomlFile disk) {
    workflow_source_ = disk.workflow_source();
    config.replay_edits(disk);
    config = std::move(disk);
    // Verify the next disk image before trusting its stamp, even if another
    // writer managed to replace the file just after the save lock was released.
    config_stamp = {};
}

bool App::reload_workflow(bool discard) {
    const bool zh = state.ui_language == "zh";
    if (!ready) return false;
    if (controller.busy()) {
        // Metadata-only refresh never resets a running worker or its leases.
        if (!refresh_workflow()) { status = ui::text("workflow.stop_reload", zh); return false; }
        status = ui::text("workflow.current", zh);
        return true;
    }
    if (!discard) {
        confirm_reload_ = true;
        return false;
    }
    confirm_reload_ = false;
    const auto targets = gen_workers;
    const int single = gen_worker;
    const bool split = gen_split;
    const auto path = config_path;
    if (!load_config(path, false)) return false;
    autostart_pending = false;
    gen_split = split;
    gen_worker = gen_workers.count(single) ? single : 0;
    for (auto it = gen_workers.begin(); it != gen_workers.end(); )
        if (!targets.count(*it)) it = gen_workers.erase(it);
        else ++it;
    reload_primenet_settings();
    status = ui::text("workflow.reloaded", zh);
    return true;
}

void App::configure_workers() {
    auto settings = ecm_config::read_gui(ecm_config::section_entries(config.lines(), "gui"));
    ecmgui::WorkerSettings workers;
    workers.stage2_average=false;
    workers.live_handoff_preview=true;
    workers.ini_path = config_path;
    workers.num_workers = std::max(1,workflow_worker_count);
    const auto base = ecmgui::path_dir(config_path);
    auto first = settings.exe;
    auto installed = [&](const char* cuda, const char* opencl) {
        if (ecmgui::file_exists(executable_path(cuda, base))) return cuda;
        return ecmgui::file_exists(executable_path(opencl, base)) ? opencl : cuda;
    };
    if (first.empty()) {
        const auto unified = executable_path("ecm.exe", base);
        first = ecm_gpu::combined_stage2_worker(std::filesystem::u8path(unified)) ?
            unified : installed("ecm_cuda.exe", "ecm.exe");
    }
    workers.worker_exe = executable_path(first, base);
    workers.stage2_exe = settings.stage2_exe.empty() ? ecmgui::adjacent_stage2_exe(base) : executable_path(settings.stage2_exe, base);
    workers.priority = settings.priority; workers.exit_confirm = settings.exit_confirm;
    workers.graceful_stop_ms = static_cast<unsigned long long>(settings.graceful_stop_ms);
    controller.configure(workers);
    worker_names_waiting_.clear();
    save_missing_worker_names();
    controller.suppress_autostart();
    task_watch_next_scan_=0;
    pause_schedule_.reset_selection();
    last_pause_minute_=-1;
    std::snprintf(stage1_input, sizeof(stage1_input), "%s", workers.worker_exe.c_str());
    std::snprintf(stage2_input, sizeof(stage2_input), "%s", workers.stage2_exe.c_str());
    worker_count_input = workers.num_workers;
}
bool App::start(int index,ecmgui::WorkerStart origin) {
    if (!ready || controller.exit_phase() != ecmgui::WorkerController::ExitPhase::Idle) return false;
    if (pause_schedule_error_.group != PauseScheduleError::None || scheduled_paused_.count(index)) {
        const bool zh=state.ui_language=="zh";
        status=pause_schedule_error_.group!=PauseScheduleError::None?pause_schedule_error_text(pause_schedule_error_,zh):ui::text("worker.pause_blocked",zh);
        return false;
    }
    if (config.dirty()) { status="Save or reload workflow changes before starting workers."; return false; }
    try {
        for (const auto& worker : controller.workers()) if (worker.index == index) {
            if (worker.running()) return true;
            if (origin==ecmgui::WorkerStart::Automatic && worker.breaker_tripped()) return false;
            // Worker binaries are assumed to implement ownership. Keep the real
            // GUI control lease and worker-lock collision check before dispatch.
            auto lease = std::make_unique<ecm_queue::OwnerLease>(worker.worktodo, index, ".gui-control.lock");
            { ecm_queue::OwnerLease probe(worker.worktodo, index); }
            if (!controller.start(index,true,origin)) return false;
            if(origin==ecmgui::WorkerStart::Manual) task_watch_paused_workers_.erase(index);
            if(worker.autostart) primenet_resumable_.insert(index);
            leases_[index] = std::move(lease); toast((ecmgui_v2::ui::text("worker_started",state.ui_language=="zh"))+std::to_string(index)); return true;
        }
    } catch (const std::exception& error) { status = error.what(); trace(status); }
    return false;
}
void App::start_all() {
    for(const auto& worker:controller.workers())
        if(!start(worker.index))toast(status,true);
}
void App::stop_all() {
    primenet_resumable_.clear();
    set_task_watch(false);
    autostart_pending=false;
    scheduled_autostart_.clear();
    scheduled_resume_.clear();
    controller.stop_all();
}
void App::stop_worker(int index) {
    primenet_resumable_.erase(index);
    if(task_watch_enabled_) task_watch_paused_workers_.insert(index);
    scheduled_autostart_.erase(index);
    scheduled_resume_.erase(index);
    controller.request_stop(index);
}
void App::configure_worker_web(){
    worker_web_url_.clear();worker_web_error_.clear();worker_web_next_snapshot_=0;
    worker_web_lan_.clear();worker_web_next_lan_scan_=0;
    const auto settings=ecm_config::read_gui(ecm_config::section_entries(config.lines(),"gui"));
    if(!settings.web_autostart){worker_web_.stop();return;}
    const auto& bind=settings.web_bind;
    std::string token=settings.web_token;
    if(token.empty())save_worker_web_token(token,worker_web_error_);
    if(worker_web_error_.empty()&&!WorkerWeb::valid_token(token))
        worker_web_error_=ui::text("web.invalid_token",state.ui_language=="zh");
    if(worker_web_error_.empty()){
        std::optional<WorkerWeb::TlsFiles> tls;
        if(settings.web_https){
            const auto directory=std::filesystem::u8path(config_path).parent_path();
            tls=WorkerWeb::TlsFiles{(directory/std::filesystem::u8path(settings.web_tls_cert)).u8string(),
                (directory/std::filesystem::u8path(settings.web_tls_key)).u8string()};
        }
        worker_web_.configure(bind,settings.web_port,token,tls,worker_web_error_);
    }
    if(!worker_web_error_.empty()){
        worker_web_.stop();
        trace(worker_web_error_);toast(worker_web_error_,true);return;
    }
    worker_web_bind_=bind;worker_web_port_=settings.web_port;
    const std::string host=bind=="0.0.0.0"?"127.0.0.1":bind=="::"?"[::1]":
        bind.find(':')!=bind.npos?"["+bind+"]":bind;
    worker_web_scheme_=settings.web_https?"https://":"http://";
    worker_web_url_=worker_web_scheme_+host+":"+std::to_string(settings.web_port)+"/";
    trace("Worker web listening on "+bind+" port "+std::to_string(settings.web_port)+" ("+worker_web_url_+")");
}

void App::tick_worker_web(unsigned long long now){
    if(!worker_web_.running())return;
    const auto commands=worker_web_.take_commands();
    const bool active=ready&&controller.exit_phase()==ecmgui::WorkerController::ExitPhase::Idle;
    if(active)for(const auto& command:commands){
        using Action=WorkerWeb::Action;
        switch(command.action){
        case Action::Start: if(!start(command.worker))toast(status,true);break;
        case Action::Stop: stop_worker(command.worker);break;
        case Action::StartAll: start_all();break;
        case Action::StopAll: stop_all();break;
        case Action::WatchOn: if(!task_watch_enabled())set_task_watch(true);break;
        case Action::WatchOff: if(task_watch_enabled())set_task_watch(false);break;
        }
    }
    if(commands.empty()&&now<worker_web_next_snapshot_)return;
    worker_web_next_snapshot_=now+500;
    using Value=ecm_results::json::Value;
    Value snapshot; snapshot.type='o';
    Value workers; workers.type='a';
    const auto flag=[](bool enabled){Value value;value.type='b';value.scalar=enabled?"true":"false";return value;};
    const bool zh=state.ui_language=="zh";
    for(const auto& worker:controller.workers()){
        Value row;row.type='o';
        const auto progress=ui::worker_progress(worker,zh);
        const auto run_state=worker.state();
        const bool pm1=ecmgui::task_display(worker.task).iterations();
        const bool busy=worker.running()||run_state==ecmgui::WorkerRunState::Restarting||run_state==ecmgui::WorkerRunState::Starting;
        row.set("id",Value::number(std::to_string(worker.index)));
        row.set("device",Value::string(ui::worker_device_name(worker)));
        row.set("state",Value::string(worker.stop_requested?ui::text("status.stopping",zh):ui::message(ecmgui::state_name(run_state),zh)));
        row.set("task",Value::string(worker.iteration_lanes.empty()?worker_summary(worker,zh):
                                     ui::iteration_details(worker,zh,false)));
        Value lanes;lanes.type='a';
        for (const auto& lane:worker.iteration_lanes)
            lanes.items.push_back(Value::string(ui::iteration_detail(lane,zh)));
        row.set("lanes",std::move(lanes));
        row.set("progress",Value::string(progress.label));
        row.set("fraction",Value::number(std::to_string(progress.fraction)));
        row.set("speed",Value::string(progress.speed));
        row.set("rate",Value::string(pm1?progress.iterations:progress.speed));
        row.set("rate_unit",Value::string(pm1?"iter/s":"s/curve"));
        row.set("stage",Value::string(worker.stage2?"stage2":"stage1"));
        row.set("state_mark",Value::string(run_state==ecmgui::WorkerRunState::Error?"error":
            worker.stop_requested||run_state==ecmgui::WorkerRunState::Restarting?"pending":worker.running()?"active":"idle"));
        row.set("eta",Value::string(progress.eta));
        row.set("done",Value::number(std::to_string(worker.tasks_done)));
        row.set("hits",Value::number(std::to_string(worker.hits)));
        row.set("can_start",flag(active&&!busy&&!worker.stop_requested&&!config.dirty()&&
            pause_schedule_error_.group==PauseScheduleError::None&&!scheduled_paused_.count(worker.index)));
        row.set("can_stop",flag(active&&busy&&!worker.stop_requested));
        Value batches;batches.type='a';
        const auto add_batch=[&](std::string label,float fraction){
            Value item;item.type='o';
            item.set("label",Value::string(std::move(label)));
            item.set("fraction",Value::number(std::to_string(fraction)));
            batches.items.push_back(std::move(item));
        };
        if(worker.stage2&&worker.running()){
            for(const auto* curve:worker.stage2_status.visible_curves())
                add_batch("#"+std::to_string(curve->current),stage2_visual(worker,*curve).high_water);
        }else if(!worker.stage2){
            const auto batch=ui::worker_stage1_batch(worker,zh);
            if(batch.visible)add_batch(batch.label,batch.fraction);
        }
        row.set("batches",std::move(batches));
        const auto& samples=pm1?worker.pm1_iter_history:worker.hist_s_per_curve;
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
    snapshot.set("control",flag(active));
    snapshot.set("task_watch",flag(task_watch_enabled()));
    worker_web_.publish(snapshot.dump());
}
void App::set_task_watch(bool enabled) {
    task_watch_enabled_=enabled;
    worker_web_next_snapshot_=0;
    task_watch_next_poll_=task_watch_next_scan_=0;
    task_watch_files_.clear();
    task_watch_paused_workers_.clear();
}
void App::poll_task_watch(unsigned long long now) {
    if(!task_watch_enabled_ || !ready || config.dirty() || pause_schedule_error_.group!=PauseScheduleError::None ||
        controller.exit_phase()!=ecmgui::WorkerController::ExitPhase::Idle || now<task_watch_next_poll_) return;

    constexpr unsigned long long poll_ms=1000, scan_ms=5*60*1000;
    task_watch_next_poll_=now+poll_ms;
    const bool scan_all=now>=task_watch_next_scan_;
    if(scan_all) task_watch_next_scan_=now+scan_ms;

    // Shared worktodo paths are sampled once. Only read queue contents when dispatching.
    decltype(task_watch_files_) current;
    std::set<std::string> seen,changed;
    for(const auto& worker:controller.workers()){
        if(!seen.insert(worker.worktodo).second) continue;
        const auto path=std::filesystem::u8path(worker.worktodo);
        std::error_code error;
        const auto modified=std::filesystem::last_write_time(path,error);
        if(error) continue;
        const auto size=std::filesystem::file_size(path,error);
        if(error) continue;
        const auto stamp=std::make_pair(modified,size);
        const auto old=task_watch_files_.find(worker.worktodo);
        if(old==task_watch_files_.end() || old->second!=stamp) changed.insert(worker.worktodo);
        current.emplace(worker.worktodo,stamp);
    }
    task_watch_files_.swap(current);

    for(const auto& worker:controller.workers()){
        if(!scan_all && !changed.count(worker.worktodo)) continue;
        if(worker.running() || worker.stop_requested || worker.breaker_tripped() || task_watch_paused_workers_.count(worker.index) || scheduled_paused_.count(worker.index)) continue;
        if(worker.state()==ecmgui::WorkerRunState::Starting || worker.state()==ecmgui::WorkerRunState::Restarting) continue;
        if(controller.has_queued_task(worker)) start(worker.index,ecmgui::WorkerStart::Automatic);
    }
}
void App::install_pause_schedule(PauseSchedule schedule,PauseScheduleError error,const std::vector<std::string>& rows) {
    pause_schedule_=std::move(schedule);
    pause_schedule_error_=error;
    pause_schedule_draft_.clear();
    for(const auto& row:rows){
        if(!pause_schedule_draft_.empty()) pause_schedule_draft_+='\n';
        pause_schedule_draft_+=ecm_config::trim(row).empty()?",,":row;
    }
    last_pause_minute_=-1;
    if(error.group!=PauseScheduleError::None){
        status=pause_schedule_error_text(error,state.ui_language=="zh");
        trace(status);
        toast(status,true);
    }
}
void App::update_pause_schedule(const SYSTEMTIME& local_time) {
    if(!ready || pause_schedule_error_.group!=PauseScheduleError::None ||
        controller.exit_phase()!=ecmgui::WorkerController::ExitPhase::Idle) return;
    const int weekday=(local_time.wDayOfWeek+6)%7, minute=local_time.wHour*60+local_time.wMinute;
    const int minute_of_week=weekday*24*60+minute;
    const bool minute_changed=last_pause_minute_!=minute_of_week;
    const bool needs_applications=pause_schedule_.needs_applications(weekday,minute);
    const auto now=GetTickCount64();
    const bool poll=needs_applications&&(minute_changed||now>=next_pause_application_poll_);
    if(!minute_changed&&!poll) return;
    last_pause_minute_=minute_of_week;
    if(poll){
        next_pause_application_poll_=now+1000;
        if(auto paths=running_application_paths()) pause_application_paths_=std::move(*paths);
    }else if(!needs_applications) pause_application_paths_.clear();
    std::vector<PauseWorker> workers;
    for(const auto& worker:controller.workers())
        workers.push_back({worker.index,!worker.stop_requested && (worker.running() || worker.state()==ecmgui::WorkerRunState::Restarting)});
    auto paused=pause_schedule_.paused_workers(weekday,minute,workers,pause_application_paths_);
    if(paused==scheduled_paused_) return;

    bool started=false, ended=false;
    for(const auto& worker:workers){
        if(paused.count(worker.index) && !scheduled_paused_.count(worker.index)){
            started=true;
            if(worker.active){
                scheduled_resume_.insert(worker.index);
                controller.request_stop(worker.index);
            }
        }
        if(!paused.count(worker.index) && scheduled_paused_.count(worker.index)) ended=true;
    }
    scheduled_paused_.swap(paused);
    if(ended) task_watch_next_poll_=task_watch_next_scan_=0;
    const bool zh=state.ui_language=="zh";
    if(started) toast(ui::text("worker.pause_started",zh));
    if(ended) toast(ui::text("worker.pause_ended",zh));
}
void App::resume_scheduled_workers() {
    if((scheduled_resume_.empty() && scheduled_autostart_.empty()) || config.dirty() ||
        pause_schedule_error_.group!=PauseScheduleError::None || controller.exit_phase()!=ecmgui::WorkerController::ExitPhase::Idle) return;
    for(const auto& worker:controller.workers()){
        if(worker.stop_requested || scheduled_paused_.count(worker.index)) continue;
        const bool resume=scheduled_resume_.erase(worker.index)!=0;
        const bool autostart=scheduled_autostart_.erase(worker.index)!=0;
        if((resume || autostart) && controller.has_queued_task(worker)) start(worker.index,ecmgui::WorkerStart::Automatic);
    }
}
void App::tick() {
    SYSTEMTIME local_time{};
    GetLocalTime(&local_time);
    tick(local_time);
}
void App::tick(const SYSTEMTIME& local_time) {
    tick_gpu_clocks();
    if(group_order_job.poll())notify_group_order();
    update_pause_schedule(local_time);
    if (autostart_pending) {
        autostart_pending = false;
        for (const auto& worker : controller.workers()) if(worker.autostart) {
            if(scheduled_paused_.count(worker.index) || pause_schedule_error_.group!=PauseScheduleError::None) scheduled_autostart_.insert(worker.index);
            else start(worker.index,ecmgui::WorkerStart::Automatic);
        }
    }
    controller.tick();
    if(!worker_names_waiting_.empty() && !config.dirty() &&
       std::any_of(controller.workers().begin(),controller.workers().end(),[&](const auto& worker){
           return worker_names_waiting_.count(worker.index) && worker.execution_target!="auto";
       }))save_missing_worker_names();
    for (const auto& worker : controller.workers())
        if (!worker.running() && worker.state() != ecmgui::WorkerRunState::Restarting && worker.state() != ecmgui::WorkerRunState::Starting) leases_.erase(worker.index);
    resume_scheduled_workers();
    const auto now = GetTickCount64();
    poll_task_watch(now);
    auto timing_file=std::filesystem::u8path(config_path);
    if(!timing_file.empty())timing_file+=".stage2-timing.json";
    stage2_history_.load(timing_file);
    const bool poll_tune=now>=stage2_tune_poll_;if(poll_tune)stage2_tune_poll_=now+1000;
    for(const auto& worker:controller.workers())if(worker.stage2){
        const auto device=gpu_details.get(worker.device).uuid;
        stage2_history_.observe(worker,device);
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
            auto file=state.ui_stage2_tune_file;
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
            stage2_tunes_[worker.index].refresh(path);
        }
    }
    if ((state.ui_page == 1 || ui::pinned(state.ui_right_pages,1)) && now - last_results >= 500) {
        last_results = now; if (results.refresh()) {
            result_view_dirty=true;
            std::set<std::string> present; for (const auto& row : results.rows()) present.insert(row.id);
            for (auto it = selected_results.begin(); it != selected_results.end();) if (!present.count(*it)) it = selected_results.erase(it); else ++it;
        }
    }
    tick_worker_web(now);
    tick_primenet(now);
}
int App::running_count() const { int count = 0; for (const auto& worker : controller.workers()) count += worker.running(); return count; }
const ecmgui::WorkerView* App::selected() const {
    for (const auto& worker : controller.workers()) if (worker.index == state.ui_worker) return &worker;
    return controller.workers().empty() ? nullptr : &controller.workers().front();
}
bool App::request_close() {
    if(controller.exit_phase()!=ecmgui::WorkerController::ExitPhase::Idle)return false;
    return controller.request_close();
}
void App::begin_exit() {
    worker_web_.stop();
    if(controller.exit_phase()!=ecmgui::WorkerController::ExitPhase::Stopping)controller.begin_graceful_exit();
}
void App::shutdown_workers() noexcept {
    try {
        if (controller.busy()) {
            begin_exit(); const auto end = controller.exit_deadline() + 1000;
            while (controller.busy() && GetTickCount64() < end) { controller.tick(); Sleep(20); }
        }
        controller.force_close(); leases_.clear();
    } catch (...) { controller.force_close(); }
}
float App::navigation_width(float scale)const {
    if(state.ui_nav_collapsed)return (16+36*std::max(15,state.ui_font_size)/15.f)*scale;
    if(state.ui_nav_expanded_width>0)return state.ui_nav_expanded_width*scale;
    const float width=ImGui::GetMainViewport()->WorkSize.x;
    return std::clamp(170*scale,width*.16f,width*.35f);
}
void App::apply_navigation_width(float scale){
    if(!state.ui_nav_collapsed&&!nav_restore_width_)return;
    const auto* window=ImGui::FindWindowByName("###v2.navigation");
    auto* nav=window?window->DockNode:nullptr;
    if(!nav||!nav->ParentNode)return;
    auto* parent=nav->ParentNode;
    // Only resize the dedicated left leaf. A shared dock can contain other pages.
    if(parent->SplitAxis!=ImGuiAxis_X||parent->ChildNodes[0]!=nav||nav->Windows.Size>1)return;
    constexpr auto rail_flags=ImGuiDockNodeFlags_NoResizeX|ImGuiDockNodeFlags_NoTabBar;
    const auto flags=state.ui_nav_collapsed?nav->LocalFlags|rail_flags:nav->LocalFlags&~rail_flags;
    const auto& style=ImGui::GetStyle();
    const float limit=parent->Size.x-style.DockingSeparatorSize-style.WindowMinSize.x;
    if(limit<style.WindowMinSize.x)return;
    const float width=std::clamp(std::round(navigation_width(scale)),style.WindowMinSize.x,limit);
    if(nav->LocalFlags!=flags||std::abs(nav->Size.x-width)>.5f||std::abs(nav->SizeRef.x-width)>.5f){
        nav->SetLocalFlags(flags);
        nav->Size.x=nav->SizeRef.x=width;
        nav->WantLockSizeOnce=true;
        ImGui::MarkIniSettingsDirty();
    }
    nav_restore_width_=false;
}
void App::build_layout(unsigned dock, float scale) {
    sync_dock_tabs();tab_nodes_={};
    ++layout_build_count;
    const auto viewport = ImGui::GetMainViewport();
    ImGui::DockBuilderRemoveNode(dock); ImGui::DockBuilderAddNode(dock, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodeSize(dock, viewport->WorkSize);
    ImGuiID center = dock, nav = 0, inspector = 0, logs = 0;
    const bool wide = viewport->WorkSize.x >= 1100 * scale;
    const float initial_nav=state.ui_nav_collapsed?navigation_width(scale):
        std::clamp(170*scale,viewport->WorkSize.x*.16f,viewport->WorkSize.x*.35f);
    ImGui::DockBuilderSplitNode(center, ImGuiDir_Left, initial_nav/viewport->WorkSize.x, &nav, &center);
    if ((wide && state.ui_inspector)||state.ui_right_pages) ImGui::DockBuilderSplitNode(center, ImGuiDir_Right, wide?.34f:.43f, &inspector, &center);
    if (logs_visible) ImGui::DockBuilderSplitNode(center, ImGuiDir_Down, .28f, &logs, &center);
    if(state.ui_nav_hide_tab_bar)ImGui::DockBuilderGetNode(nav)->SetLocalFlags(ImGuiDockNodeFlags_HiddenTabBar);
    if(state.ui_workspace_hide_tab_bar){
        auto* workspace=ImGui::DockBuilderGetNode(center);
        workspace->SetLocalFlags(workspace->LocalFlags|ImGuiDockNodeFlags_HiddenTabBar);
    }
    ImGui::DockBuilderDockWindow("Navigation###v2.navigation", nav);
    ImGui::DockBuilderDockWindow("Workspace###v2.workspace", center);
    if (inspector) ImGui::DockBuilderDockWindow("Inspector###v2.inspector", inspector);
    if(inspector)for(char id:state.ui_nav_order){const int page=id-'0';if(ui::pinned(state.ui_right_pages,page))ImGui::DockBuilderDockWindow(ui::right_window(page,false).c_str(),inspector);}
    log_dock_=logs;
    if (logs){
        ImGui::DockBuilderDockWindow("Manager###v2.logs", logs);
        for(const auto& w:controller.workers())ImGui::DockBuilderDockWindow(("Worker###v2.log.worker."+std::to_string(w.index)).c_str(),logs);
    }
    ImGui::DockBuilderFinish(dock);
    if(state.ui_right_pages)focus_right_=true;
}
bool App::begin_window(const char* name, bool* open, const ui::Settings& active,ImGuiWindowFlags flags) {
    auto found = window_dpi_.find(name);
    const float dpi = state.ui_scale > 0 || found == window_dpi_.end() ? active.scale : found->second;
    const float ratio = dpi / active.scale;
    const auto& style = ImGui::GetStyle();
    const auto scaled = [ratio](ImVec2 v) { return ImVec2(v.x*ratio,v.y*ratio); };
    const bool navigation=std::strstr(name,"###v2.navigation")!=nullptr;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,navigation?ImVec2{8*dpi,style.WindowPadding.y*ratio}:scaled(style.WindowPadding));
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,scaled(style.FramePadding));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,scaled(style.ItemSpacing));
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding,scaled(style.CellPadding));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding,style.FrameRounding*ratio);
    ImGui::PushStyleVar(ImGuiStyleVar_ScrollbarSize,style.ScrollbarSize*ratio);
    if(navigation)ImGui::SetNextWindowScroll({0,0});
    const bool visible=ImGui::Begin(name,open,flags|(navigation?ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoScrollWithMouse:0)); window_dpi_[name] = ImGui::GetWindowViewport()->DpiScale;return visible;
}
void App::end_window() { ImGui::End(); ImGui::PopStyleVar(6); }
bool App::save_preferences(const char* success_key) {
    try {
        sync_dock_tabs();
        size_t length=0;const auto* layout=ImGui::SaveIniSettingsToMemory(&length);state.layout(std::string(layout,length));
        const auto* viewport=ImGui::GetMainViewport();
        const auto hwnd=static_cast<HWND>(viewport->PlatformHandleRaw?viewport->PlatformHandleRaw:viewport->PlatformHandle);
        if(hwnd&&!IsIconic(hwnd)){
            state.window_maximized=IsZoomed(hwnd)!=FALSE;
            if(!state.window_maximized){RECT rect{};if(GetWindowRect(hwnd,&rect)){state.window_x=rect.left;state.window_y=rect.top;state.window_width=rect.right-rect.left;state.window_height=rect.bottom-rect.top;}}
        }
        const bool saved=persist_preferences();
        if(saved)status=ui::text(success_key,state.ui_language!="en");
        toast(status,!saved);return saved;
    }catch(const std::exception& error){status=error.what();toast(status,true);return false;}
}
bool App::save_layout_config(){
    if(!state.writable){status=state.notice;toast(status,true);return false;}
    if(config.dirty()&&!save_business()){toast(status,true);return false;}
    const bool saved=save_preferences("message.layout_config_saved");if(saved)++view_save_count;return saved;
}
void App::apply_logs_visibility(bool visible){
    if(visible==logs_visible)return;
    std::vector<std::string> names{"Manager###v2.logs"};
    for(const auto& worker:controller.workers())names.push_back("Worker###v2.log.worker."+std::to_string(worker.index));
    const auto dock_id=[](const std::string& name,unsigned& id){
        if(const auto* window=ImGui::FindWindowByName(name.c_str())){id=window->DockId;return true;}
        if(const auto* settings=ImGui::FindWindowSettingsByID(ImHashStr(name.c_str()))){id=settings->DockId;return true;}return false;
    };
    if(!visible){
        hidden_log_docks_.clear();
        for(const auto& name:names){unsigned id=0;if(dock_id(name,id))hidden_log_docks_[name]=id;}
        if(const auto* manager=ImGui::FindWindowByName(names.front().c_str()))if(const auto* node=manager->DockNode)
            if(node->ParentNode&&node->ParentNode->SplitAxis==ImGuiAxis_Y&&node->ParentNode->Size.y>0)
                log_height_ratio_=std::clamp(node->Size.y/node->ParentNode->Size.y,.1f,.75f);
    }else{
        ImGuiID fallback=0,root=0;
        for(const auto& name:names){
            unsigned id=0;const auto found=hidden_log_docks_.find(name);
            const bool known=found!=hidden_log_docks_.end()?(id=found->second,true):dock_id(name,id);
            if(known&&!id)continue; // A floating log window keeps its existing geometry.
            if(!id||!ImGui::DockBuilderGetNode(id)){
                if(!fallback)if(const auto* workspace=ImGui::FindWindowByName("Workspace###v2.workspace"))if(workspace->DockId){
                    ImGuiID center=workspace->DockId;ImGui::DockBuilderSplitNode(center,ImGuiDir_Down,log_height_ratio_,&fallback,&center);
                }
                id=fallback;
            }
            if(id){ImGui::DockBuilderDockWindow(name.c_str(),id);root=ImGui::DockNodeGetRootNode(ImGui::DockBuilderGetNode(id))->ID;if(name==names.front())log_dock_=id;}
        }
        if(root)ImGui::DockBuilderFinish(root);hidden_log_docks_.clear();
    }
    logs_visible=visible;
}
bool App::workers_view_visible()const{
    const auto shown=[](const char* name){const auto* w=ImGui::FindWindowByName(name);return !w||!w->DockNode||!w->DockNode->VisibleWindow||w->DockNode->VisibleWindow==w;};
    if(state.ui_page==0&&shown("Workspace###v2.workspace"))return true;
    if(!ui::pinned(state.ui_right_pages,0))return false;
    const auto name=ui::right_window(0,false);return ImGui::FindWindowByName(name.c_str())?shown(name.c_str()):state.ui_right_page==0;
}
void App::set_logs_visible(bool visible){
    log_visibility_.change_view(log_context());
    if(workers_view_visible()||state.ui_logs_keep_visible){state.ui_logs=visible;log_visibility_.manual=false;}
    else log_visibility_.manual=visible;
    update_logs_visibility();
}
void App::update_logs_visibility(){
    log_visibility_.change_view(log_context());
    apply_logs_visibility(log_visibility_.visible(state.ui_logs,state.ui_logs_keep_visible,workers_view_visible()));
}
void App::sync_dock_tabs(){
    std::array<ImGuiWindow*,3> windows{ImGui::FindWindowByName("Navigation###v2.navigation"),ImGui::FindWindowByName("Workspace###v2.workspace"),nullptr};
    if(state.ui_right_pages){windows[2]=ImGui::FindWindowByName(ui::right_window(state.ui_right_page,false).c_str());
        if(!windows[2])for(int page=0;page<9;++page)if(ui::pinned(state.ui_right_pages,page)){windows[2]=ImGui::FindWindowByName(ui::right_window(page,false).c_str());if(windows[2])break;}}
    bool* preferences[]{&state.ui_nav_hide_tab_bar,&state.ui_workspace_hide_tab_bar,&state.ui_right_hide_tab_bar};
    for(int i=0;i<3;++i){
        auto* node=windows[i]?windows[i]->DockNode:nullptr;
        dock_roles[i]=node?node->ID:0;dock_hidden[i]=node&&node->IsHiddenTabBar();
        dock_menu_controls[i]=node?ImVec2{node->Pos.x+ImGui::GetStyle().WindowBorderSize+ImGui::GetStyle().FramePadding.x+ImGui::GetFontSize()*.5f,node->Pos.y+ImGui::GetStyle().FramePadding.y+ImGui::GetFontSize()*.5f}:ImVec2{};
        if(!node||node->Windows.Size!=1){tab_nodes_[i]=0;continue;}
        if(tab_nodes_[i]!=node->ID){
            if(!tab_known_[i])*preferences[i]=node->IsHiddenTabBar();
            else {node->SetLocalFlags(*preferences[i]?node->LocalFlags|ImGuiDockNodeFlags_HiddenTabBar:node->LocalFlags&~ImGuiDockNodeFlags_HiddenTabBar);ImGui::MarkIniSettingsDirty();}
            tab_known_[i]=true;tab_nodes_[i]=node->ID;
        }else if(!node->WantHiddenTabBarToggle)*preferences[i]=node->IsHiddenTabBar();
    }
}
bool App::select_language_file(const std::string& file){
    std::string error;const auto directory=ui::language_directory();
    if(!ui::load_languages(directory,error,file)){toast(error,true);trace(error);return false;}
    state.ui_language_file=file;state.ui_language=file=="english.xml"?"en":"zh";
    if(!error.empty()){toast(error,true);trace(error);}return true;
}
void App::reload_language_file(){
    const bool ok=select_language_file(state.ui_language_file);
    if(ok)toast(ui::text("localization_reloaded",state.ui_language=="zh"));
}
bool App::move_page(int page,bool right) {
    if(!ui::move_page(state.ui_right_pages,state.ui_page,state.ui_right_page,page,right)){toast(ecmgui_v2::ui::text("keep_at_least_one_central_page",state.ui_language=="zh"));return false;}
    if(right){
        state.ui_right_visible=true;focus_right_=true;
        ImGuiID target=0;
        for(const auto& tab:right_docks)if(tab.second&&ImGui::DockBuilderGetNode(tab.second)){target=tab.second;break;}
        if(!target&&state.ui_inspector)if(const auto* inspector=ImGui::FindWindowByName("Inspector###v2.inspector"))target=inspector->DockId;
        if(!target)if(const auto* workspace=ImGui::FindWindowByName("Workspace###v2.workspace"))if(workspace->DockId){
            ImGuiID center=workspace->DockId;ImGui::DockBuilderSplitNode(center,ImGuiDir_Right,.34f,&target,&center);
        }
        if(target){ImGui::DockBuilderDockWindow(ui::right_window(page,false).c_str(),target);if(auto* node=ImGui::DockBuilderGetNode(target))ImGui::DockBuilderFinish(ImGui::DockNodeGetRootNode(node)->ID);}
    }
    toast(ui::text(right?"moved_right":"moved_left",state.ui_language=="zh"));return true;
}
void App::draw(ui::Settings& pending, const ui::Settings& active, const ui::Fonts& fonts) {
    npu_page_drawn_ = false;
    npu_charts = 0;
    if(state.ui_page==5){state.ui_page=drawn_center_page_>=0&&drawn_center_page_!=5?drawn_center_page_:0;open_settings();}
    if(ImGui::GetIO().KeyCtrl&&ImGui::IsKeyPressed(ImGuiKey_Comma,false))open_settings();
    navigation_icon_count=0;
    view_control=view_logs_control=view_keep_logs_control=view_save_control={};view_menu_open=view_save_separator=false;
    dock_hide_control={};
    view_item_keys.clear();
    language_control={};language_items[0]=language_items[1]={};language_file_controls.clear();
    worker_speed_samples=workspace_chart_count=0;worker_speed_min=worker_speed_max={};
    worker_chart_rects.clear();worker_chart_metrics.clear();worker_chart_toggle=worker_chart_auto_control={};
    for(auto& control:exit_controls)control={};
    if(status!=last_status){last_status=status;toast(status);}
    while(!toasts.empty()&&toasts.front().until<GetTickCount64())toasts.pop_front();
    const bool zh = fonts.chinese;
    if (ImGui::BeginMainMenuBar()) {
        const float menu_y=ImGui::GetCursorPosY();
        ImGui::SetCursorPosY(menu_y+2*active.scale);
        ImGui::Text("ECM-ELF %s", version); ImGui::Separator();
        view_menu_open=ImGui::BeginMenu(ecmgui_v2::ui::text("menu.view",zh));
        view_control={(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};
        if(view_menu_open){
            const auto menu_item=[&](const char* key,bool selected=false){view_item_keys.push_back(key);return ImGui::MenuItem(ui::text(key,zh),nullptr,selected);};
            if(menu_item("menu.inspector",state.ui_inspector)){state.ui_inspector=!state.ui_inspector;reset_layout=true;}
            if(menu_item("menu.logs",logs_visible))set_logs_visible(!logs_visible);
            view_logs_control={(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};
            if(menu_item("menu.keep_logs_visible",state.ui_logs_keep_visible)){
                state.ui_logs_keep_visible=!state.ui_logs_keep_visible;log_visibility_.manual=false;
                if(state.ui_logs_keep_visible)state.ui_logs=true;update_logs_visibility();
            }
            view_keep_logs_control={(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};
            if(menu_item("menu.title_bar",state.window_title_bar))state.window_title_bar=!state.window_title_bar;
            ImGui::Separator();view_save_separator=true;
            if(menu_item("menu.save_layout_config"))save_layout_config();
            view_save_control={(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};
            ImGui::BeginDisabled(!ready);
            if (menu_item("menu.reload_workflow") && !reload_workflow() && !confirm_reload_) toast(status,true);
            ImGui::EndDisabled();
            ImGui::EndMenu();
        }
        if(ImGui::BeginMenu(ecmgui_v2::ui::text("menu.language",zh))){
            if(ImGui::IsWindowAppearing())ui::refresh_language_files();
            const auto files=ui::language_files();
            for(const auto& file:files){const auto label=ui::language_label(file)+"###language."+file;if(ImGui::MenuItem(label.c_str(),nullptr,state.ui_language_file==file))select_language_file(file);}
            if(ImGui::MenuItem(ui::text("reload_localization",zh)))reload_language_file();
            ImGui::EndMenu();
        }
        if(ImGui::MenuItem(ui::text("settings",zh)))open_settings();
        if (ImGui::MenuItem(ecmgui_v2::ui::text("menu.notices",zh))) ImGui::OpenPopup("Notices###v2.notices");
        if (ImGui::BeginPopup("Notices###v2.notices")) {
            ImGui::PushTextWrapPos(ImGui::GetFontSize()*34);
            const auto begin = messages.size() > 20 ? messages.size()-20 : 0;
            for (size_t i=begin;i<messages.size();++i) ImGui::TextUnformatted(messages[i].c_str());
            ImGui::PopTextWrapPos(); ImGui::EndPopup();
        }
        // Restore the horizontal line origin too: caption controls stay put.
        ImGui::SetCursorPosY(menu_y);
        ImGui::GetCurrentWindow()->DC.CursorPosPrevLine.y=ImGui::GetCursorScreenPos().y;
        title_drag_min=title_drag_max={};
        if(state.window_title_bar){
            if(ImGui::GetMainViewport()->WorkSize.x>=1000*active.scale)ImGui::TextDisabled("%s",ui::message(status,zh).c_str());
        }else{
            const float h=ImGui::GetFrameHeight()+2*active.scale,width=h+12*active.scale;
            const float spacing=active.scale; // Widen the hit areas, not the gaps between them.
            const float right=ImGui::GetWindowWidth()-3*width-3*spacing;
            ImGui::InvisibleButton("window-drag",{std::max(4.f,right-ImGui::GetCursorPosX()),h});title_drag_min=ImGui::GetItemRectMin();title_drag_max=ImGui::GetItemRectMax();
            const auto viewport=ImGui::GetMainViewport();const auto hwnd=static_cast<HWND>(viewport->PlatformHandleRaw?viewport->PlatformHandleRaw:viewport->PlatformHandle);
            const char* labels[]{"##window-min","##window-max","##window-close"};
            const char* tips[]{ecmgui_v2::ui::text("window.minimize",zh),ecmgui_v2::ui::text("window.maximize_restore",zh),ecmgui_v2::ui::text("window.close",zh)};
            ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize,0.f);
            ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding,0.f);
            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,ImVec2{spacing,ImGui::GetStyle().ItemSpacing.y});
            ImGui::PushStyleColor(ImGuiCol_Button,ImVec4{0,0,0,0});
            for(int i=0;i<3;++i){ImGui::SameLine();if(i==2){
                    const auto danger=ui::palette(active.light).danger;
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered,danger);
                    ImGui::PushStyleColor(ImGuiCol_ButtonActive,ImVec4{danger.x*.85f,danger.y*.85f,danger.z*.85f,danger.w});
                }
                if(ImGui::Button(labels[i],{width,h}))PostMessageW(hwnd,i==2?WM_CLOSE:WM_SYSCOMMAND,i==0?SC_MINIMIZE:i==1?(IsZoomed(hwnd)?SC_RESTORE:SC_MAXIMIZE):0,0);
                title_controls[i]={(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};
                const auto center=title_controls[i];const float r=4.5f*active.scale;auto draw=ImGui::GetWindowDrawList();
                const auto ink=i==2&&(ImGui::IsItemHovered()||ImGui::IsItemActive())?IM_COL32(255,255,255,255):ImGui::GetColorU32(ImGuiCol_Text);
                if(i==0)draw->AddLine({center.x-r,center.y},{center.x+r,center.y},ink,active.scale);
                else if(i==1)draw->AddRect({center.x-r,center.y-r},{center.x+r,center.y+r},ink,0,0,active.scale);
                else{draw->AddLine({center.x-r,center.y-r},{center.x+r,center.y+r},ink,active.scale);draw->AddLine({center.x-r,center.y+r},{center.x+r,center.y-r},ink,active.scale);}
                if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",tips[i]);if(i==2)ImGui::PopStyleColor(2);
            }
            ImGui::PopStyleColor();ImGui::PopStyleVar(3);
        }
        ImGui::EndMainMenuBar();
    }
    const auto reload = ui::text("menu.reload_workflow",zh);
    if (confirm_reload_) {
        confirm_reload_ = false;
        ImGui::OpenPopup(reload);
    }
    if (ImGui::BeginPopupModal(reload,nullptr,ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings)) {
        ImGui::PushTextWrapPos(ImGui::GetFontSize()*28);
        ImGui::TextWrapped("%s",ui::text("workflow.confirm_reload",zh));
        ImGui::TextWrapped("%s",config_path.c_str());
        ImGui::PopTextWrapPos();
        if (ImGui::Button(ui::text("exit.cancel",zh)) || ImGui::IsKeyPressed(ImGuiKey_Escape))
            ImGui::CloseCurrentPopup();
        ImGui::SameLine();
        if (ImGui::Button(reload)) {
            if (!reload_workflow(true)) toast(status,true);
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }
    // Reserve a seamless strip between the full top bar and docked content.
    // Viewport work insets keep every docked pane below it without rebuilding layout.
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,ImVec2{0,0});
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize,0.f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg,ImGui::GetStyleColorVec4(ImGuiCol_MenuBarBg));
    ImGui::BeginViewportSideBar("##v2.top-spacer",ImGui::GetMainViewport(),ImGuiDir_Up,8*active.scale,
        ImGuiWindowFlags_NoInputs|ImGuiWindowFlags_NoScrollbar|ImGuiWindowFlags_NoSavedSettings|ImGuiWindowFlags_NoFocusOnAppearing);
    ImGui::End();
    ImGui::PopStyleColor();ImGui::PopStyleVar(2);
    sync_dock_tabs();update_logs_visibility();apply_navigation_width(active.scale);
    const auto dock = ImGui::DockSpaceOverViewport(ImGui::GetID("v2.dock"), ImGui::GetMainViewport());
    const bool wide = ImGui::GetMainViewport()->WorkSize.x >= 1100 * active.scale;
    const auto node = ImGui::DockBuilderGetNode(dock);
    if (reset_layout || (!layout_ready_ && (!node || !node->ChildNodes[0])) || (layout_ready_ && layout_wide_ != wide)) {
        build_layout(dock, active.scale); reset_layout = false;
    }
    layout_ready_ = true; layout_wide_ = wide;
    const bool collapsed=state.ui_nav_collapsed;
    if(const auto* nav=ImGui::FindWindowByName("###v2.navigation");nav&&!nav->DockId&&(collapsed||nav_restore_width_)){
        ImGui::SetNextWindowSize({navigation_width(active.scale),nav->SizeFull.y});
        nav_restore_width_=false;
    }
    begin_window(collapsed?"###v2.navigation":ui::text("navigation.title",zh),nullptr,active);fonts.push(ui::FontRole::Body);
    const bool compact=collapsed||ImGui::GetContentRegionAvail().x<110*active.scale;
    const auto item_center=[](){return ImVec2{(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};};
    for(auto& pos:nav_items)pos={};for(auto& pos:right_items)pos={};
    nav_drag_page=-1;nav_return={};
    const auto nav_palette=ui::palette(active.light);const float nav_scale=ImGui::GetFontSize()/15.f;
    const float toggle_width=ImGui::GetFrameHeight(),remaining=ImGui::GetContentRegionAvail().x;
    ImGui::SetCursorPosX(ImGui::GetCursorPosX()+std::max(0.f,(remaining-toggle_width)*(collapsed?.5f:1.f)));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding,0.f);
    const bool toggle=ImGui::InvisibleButton("##navigation-toggle",{toggle_width,toggle_width},ImGuiButtonFlags_EnableNav);
    ImGui::PopStyleVar();
    if(toggle){
        if(!collapsed)state.ui_nav_expanded_width=std::clamp(int(std::round(ImGui::GetWindowWidth()/active.scale)),1,16384);
        state.ui_nav_collapsed=!collapsed;nav_restore_width_=collapsed;
    }
    nav_toggle=item_center();
    const float direction=collapsed?1.f:-1.f;
    const ImVec2 chevron[]{
        {nav_toggle.x-direction*2.5f*nav_scale,nav_toggle.y-4*nav_scale},
        {nav_toggle.x+direction*2.5f*nav_scale,nav_toggle.y},
        {nav_toggle.x-direction*2.5f*nav_scale,nav_toggle.y+4*nav_scale},
    };
    const bool hovered=ImGui::IsItemHovered();
    const auto color=ImGui::IsItemActive()?nav_palette.focus:hovered?nav_palette.fg:nav_palette.muted;
    auto* nav_draw=ImGui::GetWindowDrawList();
    nav_draw->AddPolyline(chevron,3,ImGui::GetColorU32(color),ImDrawFlags_None,1.5f*nav_scale);
    const float separator_y=ImGui::GetItemRectMax().y+2*nav_scale;
    nav_draw->AddLine({nav_toggle.x-8*nav_scale,separator_y},{nav_toggle.x+8*nav_scale,separator_y},ImGui::GetColorU32(nav_palette.strong));
    if(hovered)ImGui::SetTooltip("%s",ui::text(collapsed?"navigation.expand":"navigation.collapse",zh));
    nav_rounding=8*nav_scale;nav_item_height=std::max(40*nav_scale,ImGui::GetTextLineHeight()+16*nav_scale);nav_item_gap=8*nav_scale;
    size_t nav_count=1;for(int i=0;i<9;++i)if(i!=5&&!ui::pinned(state.ui_right_pages,i))++nav_count;
    const float nav_top=ImGui::GetCursorPosY(),nav_bottom=ImGui::GetWindowSize().y-ImGui::GetStyle().WindowPadding.y;
    const float available_height=nav_bottom-nav_top,drop_height=ImGui::GetFrameHeight()+8*nav_scale,row_count=static_cast<float>(nav_count);
    const bool short_nav=available_height<row_count*(nav_item_height+nav_item_gap)+drop_height+60*nav_scale;
    if(short_nav){nav_item_gap=4*nav_scale;nav_item_height=std::max(ImGui::GetTextLineHeight()+4*nav_scale,std::min(nav_item_height,(available_height-drop_height)/row_count-nav_item_gap));}
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding,nav_rounding);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize,0);
    ImGui::PushStyleVar(ImGuiStyleVar_ButtonTextAlign,{0,.5f});
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,{12*nav_scale,8*nav_scale});
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,{ImGui::GetStyle().ItemSpacing.x,nav_item_gap});
    const auto order=state.ui_nav_order;
    for(char id:order){const int i=id-'0';
        if(i==5||ui::pinned(state.ui_right_pages,i))continue;
        ImGui::PushID(i);
        if(ui::navigation_button("##page",ui::page_name(i,zh),ui::page_icon(i),state.ui_page==i,nav_palette,nav_scale,nav_item_height,collapsed))state.ui_page=i;
        ++navigation_icon_count;nav_items[i]=item_center();
        const auto lo=ImGui::GetItemRectMin(),hi=ImGui::GetItemRectMax();
        if(ImGui::IsItemActive()&&ImGui::GetIO().MouseDownDuration[0]>=.32f&&ImGui::BeginDragDropSource()){
            nav_drag_page=i;ImGui::SetDragDropPayload("V2_PAGE",&i,sizeof(i));ImGui::TextUnformatted(ui::page_name(i,zh));ImGui::EndDragDropSource();}
        if(ImGui::BeginDragDropTarget()){
            if(const auto* payload=ImGui::AcceptDragDropPayload("V2_PAGE",ImGuiDragDropFlags_AcceptBeforeDelivery))if(payload->DataSize==sizeof(int)){
                const bool after=ImGui::GetIO().MousePos.y>nav_items[i].y;const float y=after?hi.y:lo.y;
                ImGui::GetWindowDrawList()->AddLine({lo.x,y},{hi.x,y},ImGui::GetColorU32(nav_palette.focus),2*nav_scale);
                if(payload->IsDelivery())ui::reorder_page(state.ui_nav_order,*static_cast<const int*>(payload->Data),i,after);
            }ImGui::EndDragDropTarget();}
        if(ImGui::BeginPopupContextItem("location")){if(ImGui::MenuItem(ecmgui_v2::ui::text("move_to_right_tabs",zh)))move_page(i,true);ImGui::EndPopup();}
        ImGui::PopID();
    }
    ImGui::PopStyleVar(5);
    ImGui::Separator();
    if(collapsed)ui::navigation_button("###right-drop","",ui::Icon::Layout,false,nav_palette,nav_scale,ImGui::GetFrameHeight(),true);
    else ImGui::Button(compact?">###right-drop":ui::text("navigation.right_tabs",zh),{-1,0});
    nav_drop=item_center();
    if(ImGui::BeginDragDropTarget()){if(const auto* payload=ImGui::AcceptDragDropPayload("V2_PAGE"))if(payload->DataSize==sizeof(int))move_page(*static_cast<const int*>(payload->Data),true);ImGui::EndDragDropTarget();}
    if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",ecmgui_v2::ui::text("navigation.move_right_hint",zh));
    if(!compact&&!short_nav)ui::secondary_text(ecmgui_v2::ui::text("navigation.reorder_hint",zh));
    const float settings_y=ImGui::GetWindowSize().y-ImGui::GetStyle().WindowPadding.y-nav_item_height;
    ImGui::SetCursorPosY(std::max(nav_top,settings_y));
    if(ui::navigation_button("##open-settings",ui::page_name(5,zh),ui::Icon::Settings,settings_open,nav_palette,nav_scale,nav_item_height,collapsed))open_settings();
    settings_entry=nav_items[5]=item_center();++navigation_icon_count;
    if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",ui::text("settings_shortcut",zh));
    nav_padding=ImGui::GetStyle().WindowPadding.x;nav_scroll={ImGui::GetScrollX(),ImGui::GetScrollY()};nav_size=ImGui::GetWindowSize();
    nav_scrollbars={ImGui::GetCurrentWindow()->ScrollbarX?1.f:0.f,ImGui::GetCurrentWindow()->ScrollbarY?1.f:0.f};
    ImGui::PopFont(); end_window();
    update_logs_visibility();
    begin_window(ecmgui_v2::ui::text("workspace.title",zh),nullptr,active);
    workspace_docked=ImGui::IsWindowDocked();
    if(drawn_center_page_!=state.ui_page){ImGui::SetScrollY(0);drawn_center_page_=state.ui_page;}
    fonts.push(ui::FontRole::Body);
    ImGui::PushTextWrapPos(0); draw_page(active, fonts); ImGui::PopTextWrapPos(); ImGui::PopFont(); end_window();
    if (state.ui_inspector && wide) { begin_window(ecmgui_v2::ui::text("inspector.title",zh), &state.ui_inspector,active); draw_inspector(fonts); end_window(); }
    draw_log_windows(active,fonts);
    right_close_controls.clear();right_docks.clear();right_container_present=false;
    const auto right_order=state.ui_nav_order;std::vector<int> closed_pages;
    for(char id:right_order){const int page=id-'0';if(!ui::pinned(state.ui_right_pages,page))continue;
        if((focus_right_&&state.ui_right_page==page)||(page==7&&pending_group_order_result_))ImGui::SetNextWindowFocus();
        bool open=true;const auto name=ui::right_window(page,zh);
        const bool visible=begin_window(name.c_str(),&open,active);
        if(visible&&open){
            if(ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows))state.ui_right_page=page;
            fonts.push(ui::FontRole::Body);ImGui::PushTextWrapPos(0);draw_page(active,fonts,page);ImGui::PopTextWrapPos();ImGui::PopFont();
        }
        // Audit actual native dock tab positions; there is no nested Tools shell.
        const auto window=ImGui::GetCurrentWindow();
        right_docks[page]=window->DockId;
        if(window->DockNode&&window->DockNode->TabBar){
            const auto bar=window->DockNode->TabBar;
            if(const auto tab=ImGui::TabBarFindTabByID(bar,window->TabId)){
                const float x=bar->BarRect.Min.x+tab->Offset-bar->ScrollingAnim;
                right_items[page]={x+tab->Width*.4f,(bar->BarRect.Min.y+bar->BarRect.Max.y)*.5f};
                right_close_controls[page]={x+tab->Width-bar->FramePadding.x-ImGui::GetFontSize()*.5f,bar->BarRect.Min.y+bar->FramePadding.y+ImGui::GetFontSize()*.5f};
            }
        }
        end_window();if(!open)closed_pages.push_back(page);
    }
    focus_right_=false;
    for(int page:closed_pages)move_page(page,false);
    npu.set_active(npu_page_drawn_);
    sync_dock_tabs();
    if(const auto old=ImGui::FindWindowByName("Tools###v2.tools"))right_container_present=old->Active;
    if (test_float) {
        ImGui::SetNextWindowPos({ImGui::GetMainViewport()->Pos.x + ImGui::GetMainViewport()->Size.x + 30, ImGui::GetMainViewport()->Pos.y + 30}, ImGuiCond_FirstUseEver);
        begin_window("Detached lifecycle probe###v2.float", &test_float,active);
        probe_dpi = ImGui::GetWindowViewport()->DpiScale; probe_font = ImGui::GetFontSize(); probe_padding = ImGui::GetStyle().FramePadding.y;
        ImGui::TextUnformatted("Platform viewport probe"); end_window();
    }
    draw_settings_window(active,fonts);
    draw_exit(active,fonts);
    const auto viewport=ImGui::GetMainViewport();float toast_bottom=viewport->WorkPos.y+viewport->WorkSize.y-14*active.scale;
    int toast_index=0;
    for(auto it=toasts.rbegin();it!=toasts.rend();++it){
        if(!state.ui_toasts&&!it->error)continue;
        ImGui::SetNextWindowViewport(viewport->ID);ImGui::SetNextWindowPos({viewport->WorkPos.x+viewport->WorkSize.x-14*active.scale,toast_bottom},ImGuiCond_Always,{1,1});
        ImGui::SetNextWindowSize({std::min(400*active.scale,viewport->WorkSize.x-28*active.scale),0});
        ImGui::SetNextWindowBgAlpha(.96f);const auto name="Notice###v2.toast"+std::to_string(toast_index++);
        ImGui::Begin(name.c_str(),nullptr,ImGuiWindowFlags_NoDecoration|ImGuiWindowFlags_NoDocking|ImGuiWindowFlags_NoSavedSettings|ImGuiWindowFlags_NoFocusOnAppearing|ImGuiWindowFlags_NoNav|ImGuiWindowFlags_NoInputs|ImGuiWindowFlags_AlwaysAutoResize);
        if(it->error)ImGui::PushStyleColor(ImGuiCol_Text,ui::palette(active.light).danger);
        ImGui::TextWrapped("%s",ui::message(it->text,zh).c_str());if(it->error)ImGui::PopStyleColor();toast_bottom-=ImGui::GetWindowSize().y+8*active.scale;ImGui::End();
    }
    {
        // Preferences are applied by the host at the next frame boundary.
        pending.light = state.ui_theme == "light"; pending.chinese = state.ui_language == "zh";
        pending.font_size=static_cast<float>(state.ui_font_size);
        pending.primary_offset=state.ui_primary_font_offset;pending.secondary_offset=state.ui_secondary_font_offset;
        if (state.ui_scale > 0) pending.scale = state.ui_scale;
    }
}
static void draw_worker_detail_text(ImDrawList* draw,ImVec2 pos,float wrap,const std::string& detail,
                                    bool smt_active,const ui::Palette& colors) {
    auto* font=ImGui::GetFont();
    const auto size=ImGui::GetFontSize();
    const auto white=ImGui::GetColorU32(colors.fg);
    const auto line_end=detail.find('\n');
    const auto smt=smt_active?detail.rfind(" SMT=[",line_end):detail.npos;
    if(smt==detail.npos) {
        draw->AddText(font,size,pos,white,detail.c_str(),nullptr,wrap);
        return;
    }
    const auto* first_end=detail.data()+std::min(line_end,detail.size());
    const auto* red_start=detail.data()+smt+1;
    const auto red=ImGui::GetColorU32(colors.danger);
    for(auto* start=detail.data();start<first_end;) {
        const auto* end=font->CalcWordWrapPosition(size,start,first_end,wrap);
        const auto* split=std::clamp(red_start,start,end);
        if(start<split)draw->AddText(font,size,pos,white,start,split);
        if(split<end) {
            const auto width=ImGui::CalcTextSize(start,split).x;
            draw->AddText(font,size,{pos.x+width,pos.y},red,split,end);
        }
        start=end;
        while(start<first_end && (*start==' '||*start=='\t'))++start;
        pos.y+=ImGui::GetTextLineHeight();
    }
    if(line_end!=detail.npos)draw->AddText(font,size,pos,white,first_end+1,nullptr,wrap);
}

std::string App::worker_summary(const ecmgui::WorkerView& worker,bool zh)const {
    if (!worker.iteration_lanes.empty())
        return ui::iteration_details(worker,zh,expanded_iterations.count(worker.index)!=0);
    const auto task=ui::worker_task(worker,zh);
    std::string summary=std::string(ui::text("worker.task_label",zh))+task;
    if(worker.stage2){
        const auto threads=ui::worker_cpu_threads(worker);
        if(!threads.pe.empty())summary+=threads.pe+" "+threads.smt;
        for(const auto* curve:worker.stage2_status.visible_curves()){
            summary+="\n"+ui::stage2_construction(*curve,zh);
            summary+="\n"+ui::stage2_estimate_line(*curve,zh);
        }
    } else {
        const auto handoff=ui::worker_handoff(worker,zh);
        if (!handoff.empty()) summary += "  |  " + handoff;
        const auto threads=ui::worker_cpu_threads(worker);
        if(!threads.pe.empty())summary+=threads.pe+" "+threads.smt;
        const auto execution = ui::stage1_execution(worker.stage1_execution, zh, false, &worker.progress);
        if (!execution.empty())
            summary += "\n" + execution;
    }
    return summary;
}
void App::draw_workers(const ui::Settings& active, const ui::Fonts& fonts) {
    body_font_height=ImGui::GetFontSize();const auto* body_glyph=ImGui::GetFontBaked()->FindGlyph('M');body_glyph_height=body_glyph->Y1-body_glyph->Y0;
    const bool zh=fonts.chinese;
    const auto p = ui::palette(active.light);
    const float toolbar_top=ImGui::GetCursorScreenPos().y;
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,{8*active.scale,4*active.scale});
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,{6*active.scale,6*active.scale});
    fonts.push(ui::FontRole::Primary);ImGui::AlignTextToFramePadding();ImGui::TextUnformatted(ecmgui_v2::ui::text("worker.title",zh));ImGui::PopFont();
    if(ImGui::IsItemHovered()&&!config_path.empty())ImGui::SetTooltip("%s",config_path.c_str());
    if(!ready){
        if(!workflow_load_error.empty())ImGui::TextWrapped("%s",workflow_load_error.c_str());
        ui::secondary_text(ecmgui_v2::ui::text("worker.open_workflow_hint",zh));
        if(ImGui::Button(ui::text("settings",zh)))open_settings(4);
        ImGui::PopStyleVar(2);return;
    }
    const auto title_end=ImGui::GetItemRectMax();
    const char* start_label=ui::text("action.start_all",zh);const char* stop_label=ui::text("action.stop_safely",zh);
    const float stop_width=ImGui::CalcTextSize(stop_label).x+ImGui::GetFontSize()*19/15,stop_height=ImGui::GetFontSize();
    fonts.push(ui::FontRole::Primary);
    const float button_width=std::max(stop_width,ImGui::CalcTextSize(start_label).x+ImGui::GetFontSize()*19/15)+16*active.scale;
    const float button_height=std::max(24*active.scale,std::max(stop_height,ImGui::GetFontSize())+8*active.scale);ImGui::PopFont();
    const float toolbar_right=ImGui::GetCursorScreenPos().x+ImGui::GetContentRegionAvail().x,gap=ImGui::GetStyle().ItemSpacing.x;
    if(title_end.x+2*button_width+2*gap<=toolbar_right)ImGui::SameLine();
    if (ui::button("start-all", start_label, ui::ButtonKind::Primary, p, active.scale,false,&primary_font_height,true,button_width,button_height,ui::Icon::Play))
        start_all();
    start_control=ImVec2((ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f);
    start_button_size=ImGui::GetItemRectSize();
    if(ImGui::GetItemRectMax().x+gap+button_width<=toolbar_right)ImGui::SameLine();
    if (ui::button("stop-all", stop_label, ui::ButtonKind::Secondary, p, active.scale,false,&secondary_button_font_height,true,button_width,button_height,ui::Icon::Stop)) {stop_all();toast(ui::text("worker.safe_stop_requested",zh));}
    stop_control=ImVec2((ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f);
    stop_button_size=ImGui::GetItemRectSize();
    const char* watch_label=ui::text("worker.task_watch",zh);
    const float watch_width=ui::checkbox_width(watch_label);
    if(ImGui::GetItemRectMax().x+gap+watch_width<=toolbar_right) ImGui::SameLine();
    bool watching=task_watch_enabled();
    if(ui::checkbox(watch_label,&watching)) set_task_watch(watching);
    if(ImGui::IsItemHovered()) ImGui::SetTooltip("%s",ui::text("worker.task_watch_hint",zh));
    if(pause_schedule_error_.group!=PauseScheduleError::None)
        ImGui::TextWrapped("%s",pause_schedule_error_text(pause_schedule_error_,zh).c_str());
    else if(!scheduled_paused_.empty()){
        std::string workers=ui::text("worker.pause_active",zh);
        for(int index:scheduled_paused_) workers+=" #"+std::to_string(index);
        ImGui::TextWrapped("%s",workers.c_str());
    }
    worker_toolbar_height=ImGui::GetCursorScreenPos().y-toolbar_top;ImGui::PopStyleVar(2);
    for (const auto& worker : controller.workers()) if (worker.p95.valid) {
        const bool pending = worker.p95.level == ecmgui::P95Notice::Level::Pending;
        ImGui::TextColored(pending ? ImVec4(1,.35f,.4f,1) : ImVec4(.8f,.65f,.35f,1), "Prime95 %s: %s %s", worker.name.c_str(),worker.p95.error.c_str(),worker.p95.note.c_str());
    }
    worker_select_controls.clear();worker_number_controls.clear();worker_action_controls.clear();worker_table_rows=0;
    const float scale=ImGui::GetFontSize()/15.f;
    const auto left=ImGui::GetCursorScreenPos();const float visible_width=ImGui::GetContentRegionAvail().x;
    const float cell_pad=(visible_width>=800*scale?8.f:3.f)*scale;
    ImGui::PushStyleVar(ImGuiStyleVar_CellPadding,{cell_pad,4*scale});
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,{8*scale,4*scale});
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,{6*scale,2*scale});
    const float control_height=std::max(24*scale,ImGui::GetTextLineHeight()+8*scale);
    // Proportional columns retain one information row at every width.
    // Text elides within its cell; the full value remains available on hover.
    float widths[]{28,72,170,80,150,72,64,76,76};
    for(const auto& worker:controller.workers()){
        const auto progress=ui::worker_progress(worker,zh);
        const auto label=ui::message(worker.stop_requested?"Stopping":ecmgui::state_name(worker.state()),zh);
        widths[0]=std::max(widths[0],ImGui::CalcTextSize(std::to_string(worker.index).c_str()).x/scale);
        widths[3]=std::max(widths[3],ImGui::CalcTextSize(label.c_str()).x/scale+26);
        widths[6]=std::max(widths[6],ImGui::CalcTextSize(progress.speed.c_str()).x/scale);
        widths[7]=std::max(widths[7],ImGui::CalcTextSize(progress.eta.c_str()).x/scale);
    }
    float preferred_width=18*cell_pad;for(float width:widths)preferred_width+=width*scale;
    const bool compress_columns=visible_width<preferred_width;
    worker_table_scroll_max_x=0;worker_field_overflow=0;worker_table_columns=0;
    worker_summary_rects.clear();worker_summary_texts.clear();iteration_toggle_controls.clear();
    const float arrow_width=ImGui::GetFrameHeight()+2*cell_pad+6*scale;
    const auto summary_height=[&](const ecmgui::WorkerView& worker,const std::string& summary,float width){
        const bool toggle=worker.iteration_lanes.size()>1 || ui::has_cpu_batches(worker);
        return std::max(toggle?ImGui::GetFrameHeight():0.f,ImGui::CalcTextSize(summary.c_str(),nullptr,false,
                        std::max(1.f,width-(toggle?arrow_width:0.f))).y);
    };
    const float curve_bar_pitch=std::max(8*scale,ImGui::GetTextLineHeight());
    const auto show_curve_bars=[](const ecmgui::WorkerView& worker){
        return worker.stage2&&worker.stage2_status.workers==2&&worker.running()&&!worker.stage2_status.curves.empty();
    };
    const auto ntt_bar=[zh](const ecmgui::WorkerView& worker){return !worker.stage2?ui::worker_stage1_batch(worker,zh):ui::Stage2Batch{};};
    const float padding=ImGui::GetStyle().CellPadding.y*2;float content_height=ImGui::GetTextLineHeight()+padding+4*scale;
    for(const auto& worker:controller.workers()){
        const auto summary=worker_summary(worker,zh);
        // Selectable's baseline follows the button's FramePadding.y in each row.
        content_height+=control_height+padding+ImGui::GetStyle().FramePadding.y;
        content_height+=summary_height(worker,summary,visible_width-24*scale)+padding;
        if(show_curve_bars(worker))content_height+=curve_bar_pitch*worker.stage2_status.visible_curves().size();
        if(show_batches(worker))content_height+=curve_bar_pitch*worker.progress.cpu_batches.size();
        else if(ntt_bar(worker).visible)content_height+=curve_bar_pitch;
    }
    // Reserve child viewport padding so every row remains visible.
    content_height+=ImGui::GetStyle().ScrollbarSize;
    // Keep every worker row in the table. Only the surrounding workspace scrolls
    // vertically; the same elastic columns are used on narrow surfaces.
    const float table_height=content_height;
    // New column order gets a fresh table identity instead of reusing old widths.
    if (ImGui::BeginTable("workers-elastic-v6",9,ImGuiTableFlags_RowBg|ImGuiTableFlags_BordersInnerH|ImGuiTableFlags_BordersOuterH|ImGuiTableFlags_ScrollY|ImGuiTableFlags_PadOuterX|ImGuiTableFlags_SizingStretchProp|ImGuiTableFlags_NoSavedSettings,{0,table_height})) {
        worker_table_scroll_max_x=ImGui::GetScrollMaxX();
        worker_table_scroll_max_y=ImGui::GetScrollMaxY();worker_table_height=ImGui::GetWindowSize().y;worker_table_content_height=ImGui::GetCurrentWindow()->ContentSize.y;
        const auto table_origin=ImGui::GetWindowPos();worker_table_data_height=ImGui::GetCurrentWindow()->InnerRect.GetHeight();
        struct SummaryRow {ImVec2 min,max,pos;float wrap,text_height;std::string text;std::vector<std::pair<std::string,float>> curves;bool stage2,smt_active;};
        std::vector<SummaryRow> summaries;auto* table_draw=ImGui::GetWindowDrawList();
        const auto table_clip_min=ImGui::GetWindowDrawList()->GetClipRectMin(),table_clip_max=ImGui::GetWindowDrawList()->GetClipRectMax();
        float body_top=table_clip_min.y;
        const bool has_pm1=std::any_of(controller.workers().begin(),controller.workers().end(),
            [](const auto& worker){return ecmgui::task_display(worker.task).iterations();});
        const char* labels[]{"#",ecmgui_v2::ui::text("worker.action",zh),ecmgui_v2::ui::text("worker.device",zh),ecmgui_v2::ui::text("worker.state",zh),ecmgui_v2::ui::text("worker.progress",zh),has_pm1?"iter/s":ecmgui_v2::ui::text("metrics.iterations_per_second",zh),ecmgui_v2::ui::text("metrics.seconds_per_curve",zh),"ETA",ecmgui_v2::ui::text("worker.completed_hits",zh)};
        for(int i=0;i<9;++i){const bool stretch=i!=0&&(compress_columns||i==4);
            ImGui::TableSetupColumn(labels[i],stretch?ImGuiTableColumnFlags_WidthStretch:ImGuiTableColumnFlags_WidthFixed,stretch?widths[i]:widths[i]*scale);}
        ImGui::TableHeadersRow();
        for(int i=0;i<9;++i)if(ImGui::TableGetColumnFlags(i)&ImGuiTableColumnFlags_IsVisible)++worker_table_columns;
        const auto center=[](){return ImVec2{(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};};
        for (const auto& worker : controller.workers()) {
            ++worker_table_rows;
            ImGui::PushID(worker.index);ImGui::TableNextRow(0,control_height+padding);
            const auto st=worker.state();const auto progress=ui::worker_progress(worker,zh);
            const auto value_cell=[&](const std::string& value,const ImVec4& color,bool selectable=false){
                const auto pos=ImGui::GetCursorScreenPos();const float width=std::max(1.f,ImGui::GetContentRegionAvail().x);
                const auto shown=ui::fitted_label(value.c_str(),width);
                if(selectable){
                    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,{0,ImGui::GetStyle().ItemSpacing.y});
                    if(ImGui::Selectable("##worker",state.ui_worker==worker.index,0,{width,control_height})){state.ui_worker=worker.index;log_active_worker=worker.index;log_last_worker_=-1;}
                    ImGui::PopStyleVar();
                }
                else ImGui::Dummy({width,control_height});
                if(ImGui::IsItemHovered()&&(selectable||shown!=value))ImGui::SetTooltip("%s",value.c_str());
                auto* draw=ImGui::GetWindowDrawList();draw->PushClipRect(pos,{pos.x+width,pos.y+control_height},true);
                draw->AddText({pos.x,pos.y+(control_height-ImGui::GetFontSize())*.5f},ImGui::GetColorU32(color),shown.c_str());draw->PopClipRect();
                worker_field_overflow=std::max(worker_field_overflow,ImGui::GetItemRectMax().x-pos.x-width);
            };
            ImGui::TableSetColumnIndex(0);
            if(summaries.empty())body_top=std::max(body_top,ImGui::GetCursorScreenPos().y-ImGui::GetStyle().CellPadding.y);
            const float main_row_top=ImGui::GetCursorScreenPos().y;
            value_cell(std::to_string(worker.index),p.muted);worker_number_controls[worker.index]=center();
            ImGui::TableSetColumnIndex(1);
    const auto show_batches=[this](const ecmgui::WorkerView& worker) {
        return ui::has_cpu_batches(worker) && expanded_iterations.count(worker.index);
    };
            const bool busy=worker.running()||st==ecmgui::WorkerRunState::Restarting;
            const auto action_label=worker.stop_requested?ui::text("status.stopping",zh):busy?ui::text("action.stop",zh):ui::text("action.start",zh);
            const float action_width=std::max(1.f,std::min(ImGui::GetContentRegionAvail().x,ImGui::CalcTextSize(action_label).x+35*scale));
            const auto action_shown=ui::fitted_label(action_label,action_width-8*scale);
            if(ui::button("worker-action",action_shown.c_str(),busy?ui::ButtonKind::Danger:ui::ButtonKind::Secondary,p,scale,worker.stop_requested,nullptr,true,action_width,0,busy||worker.stop_requested?ui::Icon::Stop:ui::Icon::Play)){
                if(busy){stop_worker(worker.index);toast("Safe stop requested: "+worker.name);}else if(!start(worker.index))toast(status,true);
            }
            if(ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)&&action_shown!=action_label)ImGui::SetTooltip("%s",action_label);
            worker_action_controls[worker.index]=center();worker_button_height=ImGui::GetItemRectSize().y;
            ImGui::TableSetColumnIndex(2);
            value_cell(ui::worker_device_name(worker),worker.stage2?p.stage2:p.stage1,true);worker_select_controls[worker.index]=center();
            ImGui::TableSetColumnIndex(3);
            const auto state_kind=st==ecmgui::WorkerRunState::Error?ui::Status::Danger:worker.stop_requested||st==ecmgui::WorkerRunState::Restarting?ui::Status::Warning:worker.running()?ui::Status::Success:ui::Status::Info;
            const auto state_label=worker.stop_requested?std::string(ui::text("status.stopping",zh)):ui::message(ecmgui::state_name(st),zh);
            ui::status_badge(state_label.c_str(),state_kind,p,scale,std::max(1.f,ImGui::GetContentRegionAvail().x));
            if(ImGui::IsItemHovered()){
                ImGui::BeginTooltip();
                ImGui::TextUnformatted(state_label.c_str());
                ImGui::TextUnformatted(worker.state_text().c_str());
                if(worker.breaker_tripped())ImGui::TextUnformatted(ui::text("worker.retry_paused",zh));
                ImGui::EndTooltip();
            }
            ImGui::TableSetColumnIndex(4);
            if (!worker.iteration_lanes.empty()) value_cell(progress.label,p.stage1);
            else {
                ImGui::PushStyleColor(ImGuiCol_PlotHistogram,worker.stage2?p.stage2:p.stage1);
                const auto progress_shown=ui::fitted_label(progress.label.c_str(),ImGui::GetContentRegionAvail().x-8*scale);
                ImGui::ProgressBar(progress.fraction,{-1,control_height},progress_shown.c_str());ImGui::PopStyleColor();
                if(ImGui::IsItemHovered()) {
                    const auto& stats=worker.progress;
                    if (!worker.stage2 && stats.equivalent_curves>=0)
                        ImGui::SetTooltip("%s\n%s: %.4f / %llu\n%s: %zu (%zu)",
                            progress.label.c_str(),ui::text("worker.equivalent",zh),stats.equivalent_curves,
                            stats.curves_total,ui::text("worker.active_curves",zh),
                            stats.cpu_active.curves.size(),stats.cpu_batches.size());
                    else ImGui::SetTooltip("%s",progress.label.c_str());
                }
            }
            ImGui::TableSetColumnIndex(5);
            value_cell(has_pm1 && !ecmgui::task_display(worker.task).iterations() && progress.iterations!="--" ?
                       progress.iterations+" /c" : progress.iterations,p.fg);
            ImGui::TableSetColumnIndex(6);value_cell(progress.speed,p.fg);
            if (!worker.iteration_lanes.empty() && ImGui::IsItemHovered())
                ImGui::SetTooltip("%s",ui::text("worker.lanes_speed",zh));
            ImGui::TableSetColumnIndex(7);value_cell(progress.eta,p.fg);
            ImGui::TableSetColumnIndex(8);value_cell(std::to_string(worker.tasks_done)+" / "+std::to_string(worker.hits),p.fg);
            if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",ui::text("worker.completed_hits_hint",zh));
            const auto summary=worker_summary(worker,zh);worker_summary_texts[worker.index]=summary;
            ImGui::TableNextRow();ImGui::TableSetColumnIndex(0);
            const auto row=ImGui::GetCursorScreenPos();worker_row_height=row.y-main_row_top;
            const ImVec2 pos{std::max(left.x+12*scale,row.x),row.y};const float right=left.x+visible_width-12*scale;
            const bool toggle=worker.iteration_lanes.size()>1 || ui::has_cpu_batches(worker);
            const float wrap=std::max(1.f,right-pos.x-(toggle?arrow_width:0.f));
            const float text_height=summary_height(worker,summary,right-pos.x);
            std::vector<std::pair<std::string,float>> curves;
            if(show_curve_bars(worker))
                for(const auto* curve:worker.stage2_status.visible_curves())curves.emplace_back("#"+std::to_string(curve->current),stage2_visual(worker,*curve).high_water);
            if(show_batches(worker)) {
                for(const auto& item:worker.progress.cpu_batches) {
                    const auto bar=ui::cpu_batch_bar(item);
                    curves.emplace_back(bar.label,bar.fraction);
                }
            } else if(const auto batch=ntt_bar(worker);batch.visible)curves.emplace_back(batch.label,batch.fraction);
            const float height=text_height+curve_bar_pitch*curves.size();
            ImGui::Dummy({1,height});
            float paint_right=table_clip_max.x;
            if (toggle) {
                ImGui::TableSetColumnIndex(8);
                ImGui::SetCursorPosX(ImGui::GetCursorPosX()+std::max(0.f,ImGui::GetContentRegionAvail().x-ImGui::GetFrameHeight()));
                paint_right=ImGui::GetCursorScreenPos().x-cell_pad;
                iteration_toggle(worker,zh);
                iteration_toggle_controls[worker.index]=center();
            }
            summaries.push_back({{table_clip_min.x,row.y-ImGui::GetStyle().CellPadding.y},{paint_right,row.y+height+ImGui::GetStyle().CellPadding.y},pos,wrap,text_height,summary,std::move(curves),worker.stage2,ui::worker_cpu_threads(worker).smt_active});
            if(worker.iteration_lanes.empty()&&ImGui::IsWindowHovered()&&ImGui::IsMouseHoveringRect(pos,{right,pos.y+height})&&!worker.task.empty())ImGui::SetTooltip("%s",worker.task.c_str());
            ImGui::PopID();
        }
        worker_table_required_height=summaries.empty()?0:summaries.back().max.y-table_origin.y;
        ImGui::EndTable();
        // The table adds resize borders at EndTable. Paint spanning rows only after
        // its channels merge, in the same child draw list and body clip rectangle.
        table_draw->PushClipRect({table_clip_min.x,body_top},table_clip_max,true);
        worker_summary_rects.clear();
        if(!summaries.empty())summaries.back().max.y=std::max(summaries.back().max.y,table_clip_max.y);
        for(const auto& row:summaries){
            table_draw->AddRectFilled(row.min,row.max,ImGui::GetColorU32(p.surface));
            draw_worker_detail_text(table_draw,row.pos,row.wrap,row.text,row.smt_active,p);
            float top=row.pos.y+row.text_height,label_width=0;
            for(const auto& curve:row.curves)label_width=std::max(label_width,ImGui::CalcTextSize(curve.first.c_str()).x);
            label_width=std::min(label_width,row.wrap*.65f);
            for(const auto& [full_label,fraction]:row.curves){
                const auto label=ui::fitted_label(full_label.c_str(),label_width);
                table_draw->AddText({row.pos.x,top},ImGui::GetColorU32(p.fg),label.c_str());
                const float bar_top=top+(curve_bar_pitch-5*scale)*.5f;
                const ImVec2 hi{row.pos.x+row.wrap,bar_top+5*scale};
                const ImVec2 lo{std::min(hi.x,row.pos.x+label_width+8*scale),bar_top};
                table_draw->AddRectFilled(lo,hi,ImGui::GetColorU32(ImGuiCol_FrameBg),2*scale);
                if(fraction>0)table_draw->AddRectFilled(lo,{lo.x+(hi.x-lo.x)*fraction,hi.y},ImGui::GetColorU32(row.stage2?p.stage2:p.stage1),2*scale);
                top+=curve_bar_pitch;
            }
            worker_summary_rects.push_back({row.min,row.max});
        }
        table_draw->PopClipRect();
    }
            if (!worker.stage2 && worker.progress.equivalent_curves>=0 &&
                worker.progress.s_per_curve>0 && ImGui::IsItemHovered())
                ImGui::SetTooltip("%s: %.3f s/c\n%.2f %s",ui::text("worker.cpu_rate",zh),
                    worker.progress.s_per_curve,3600./worker.progress.s_per_curve,ui::text("worker.curves_hour",zh));
    ImGui::PopStyleVar(3);
            if (!worker.stage2 && worker.progress.equivalent_curves>=0 && ImGui::IsItemHovered()) {
                const auto& active_batch=worker.progress.cpu_active;
                ImGui::SetTooltip("%s: %s\n%s: %s",ui::text("worker.task_eta",zh),progress.eta_detail.c_str(),
                    ui::text("worker.active_eta",zh),active_batch.eta>=0?ui::eta_text(active_batch.eta,true).c_str():"--");
            }
    draw_worker_speed(fonts);
}

void App::draw_worker_speed(const ui::Fonts& fonts) {
    const bool zh=fonts.chinese;
    const auto p=ui::palette(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg).x>.5f);
    const float scale=ImGui::GetFontSize()/15.f;
    worker_speed_min=ImGui::GetCursorScreenPos();
    const float right=worker_speed_min.x+ImGui::GetContentRegionAvail().x;
    ImGui::AlignTextToFramePadding();ImGui::TextUnformatted(ui::text("worker.curve_time",zh));
    ImGui::SameLine(std::max(ImGui::GetCursorPosX(),right-ImGui::GetWindowPos().x-60*scale-ImGui::GetStyle().ItemSpacing.x));
    if(ui::icon_button("##worker-chart-layout",state.ui_worker_chart_columns==1?ui::Icon::Grid:ui::Icon::List,p,scale))
        state.ui_worker_chart_columns=state.ui_worker_chart_columns==1?2:1;
    worker_chart_toggle={(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};
    if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",ui::text(state.ui_worker_chart_columns==1?"worker_charts_two_columns":"worker_charts_list",zh));
    ImGui::SameLine();const bool auto_selected=state.ui_worker_chart_auto_y;if(auto_selected)ImGui::PushStyleColor(ImGuiCol_Button,p.active);
    if(ui::icon_button("##worker-chart-auto-y",ui::Icon::Sliders,p,scale))state.ui_worker_chart_auto_y=!state.ui_worker_chart_auto_y;
    worker_chart_auto_control={(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};
    if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",ui::text("worker_charts_auto_y",zh));
    if(auto_selected)ImGui::PopStyleColor();
    // Keep each chart above the shared chart widget's minimum width. Restore
    // the saved two-column choice automatically when the workspace grows.
    worker_chart_columns=state.ui_worker_chart_columns==2&&ImGui::GetContentRegionAvail().x>=360*scale?2:1;
    const auto draw_chart=[&](const auto& worker){
        ImGui::PushID(worker.index);++workspace_chart_count;
        ImGui::BeginGroup();const auto top=ImGui::GetCursorScreenPos();
        const auto title=worker.name+" / "+(worker.stage2?"Stage2":"Stage1");
        const auto shown=ui::fitted_label(title.c_str(),ImGui::GetContentRegionAvail().x);
        ImGui::TextUnformatted(shown.c_str());if(ImGui::IsItemHovered())ImGui::SetTooltip("#%d %s",worker.index,title.c_str());
        const bool pm1=ecmgui::task_display(worker.task).iterations();
        const auto& samples=pm1?worker.pm1_iter_history:worker.hist_s_per_curve;
        worker_speed_samples+=samples.size();ui::ChartMetrics metrics;
        if(!samples.empty()){
            const char* unit=pm1?"iter/s":"s/curve";
            std::vector<ui::ChartSeries> series{{pm1?unit:ecmgui_v2::ui::text("metrics.seconds_per_curve",zh),worker.stage2?p.stage2:p.stage1,{}}};
            for(size_t i=0;i<samples.size();++i)series[0].points.push_back({static_cast<double>(i+1),samples[i]});
            const auto progress=ui::worker_progress(worker,zh);
            const auto value=(pm1?progress.iterations:progress.speed)+" "+unit;
            ui::ChartFormat format;format.legend_controls=false;format.show_y_ticks=false;format.show_axis_titles=false;
            format.auto_y=state.ui_worker_chart_auto_y;format.integer_x=true;format.corner_text=value.c_str();format.y_format=pm1?"%.0f iter/s":"%.2f s/curve";format.x_format="%.0f";format.metrics=&metrics;
            ui::chart("workspace-speed",series,ecmgui_v2::ui::text("chart.sample",zh),unit,zh,0,88,format);
        }else {ImGui::PushTextWrapPos(0);ImGui::TextDisabled("%s",ecmgui_v2::ui::text(pm1?"waiting_for_progress":"worker.waiting_curve_time",zh));ImGui::PopTextWrapPos();}
        ImGui::EndGroup();worker_chart_rects.push_back({top,ImGui::GetItemRectMax()});worker_chart_metrics.push_back(metrics);ImGui::PopID();
    };
    if(worker_chart_columns==2){
        ImGui::PushStyleVar(ImGuiStyleVar_CellPadding,{6*scale,4*scale});
        if(ImGui::BeginTable("worker-speed-grid",2,ImGuiTableFlags_SizingStretchSame|ImGuiTableFlags_NoSavedSettings)){
            for(const auto& worker:controller.workers()){ImGui::TableNextColumn();draw_chart(worker);}
            ImGui::EndTable();
        }
        ImGui::PopStyleVar();
    }else{
        for(const auto& worker:controller.workers())draw_chart(worker);
    }
    worker_speed_max={right,ImGui::GetCursorScreenPos().y};
}

void App::draw_exit(const ui::Settings& active,const ui::Fonts& fonts) {
    using Phase=ecmgui::WorkerController::ExitPhase;
    const auto phase=controller.exit_phase();if(phase==Phase::Idle)return;
    const bool zh=fonts.chinese;
    const auto p=ui::palette(active.light);const auto* vp=ImGui::GetMainViewport();
    const float width=std::max(240.f,std::min(600*active.scale,vp->WorkSize.x-24*active.scale));
    bool stage1=false,stage2=false;
    for(const auto& w:controller.workers())if(w.running()){stage1|=!w.stage2;stage2|=w.stage2;}
    const auto explain=stage1&&stage2?ecmgui_v2::ui::text("exit.mixed_stage_stop_hint",zh):
        stage2?ecmgui_v2::ui::text("exit.stage2_stop_hint",zh):
        ecmgui_v2::ui::text("exit.stage1_stop_hint",zh);
    const auto center=[](){return ImVec2{(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};};
    fonts.push(ui::FontRole::Body);
    const char* popup=ecmgui_v2::ui::text("exit.confirm_title",zh);
    if(phase==Phase::Confirm){
        if(!ImGui::IsPopupOpen(popup))ImGui::OpenPopup(popup);
        ImGui::SetNextWindowViewport(vp->ID);ImGui::SetNextWindowPos(vp->GetCenter(),ImGuiCond_Always,{.5f,.5f});
        ImGui::SetNextWindowSize({width,0});
        if(ImGui::BeginPopupModal(popup,nullptr,ImGuiWindowFlags_AlwaysAutoResize|ImGuiWindowFlags_NoSavedSettings|ImGuiWindowFlags_NoMove)){
            ImGui::PushTextWrapPos(0);
            ImGui::Text(ecmgui_v2::ui::text("exit.running_workers_prompt",zh),running_count());
            ImGui::TextWrapped("%s",explain);ImGui::Separator();
            const bool keyboard=!ImGui::IsWindowAppearing()&&ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows);
            const bool accept=ui::button("exit-stop",ecmgui_v2::ui::text("exit.stop_and_exit",zh),ui::ButtonKind::Primary,p,active.scale);
            exit_controls[0]=center();
            const bool cancel=ui::button("exit-cancel",ecmgui_v2::ui::text("exit.cancel",zh),ui::ButtonKind::Secondary,p,active.scale);
            exit_controls[1]=center();
            if(cancel||(keyboard&&ImGui::IsKeyPressed(ImGuiKey_Escape))){controller.cancel_close();ImGui::CloseCurrentPopup();}
            else if(accept||(keyboard&&(ImGui::IsKeyPressed(ImGuiKey_Enter)||ImGui::IsKeyPressed(ImGuiKey_KeypadEnter)))){begin_exit();ImGui::CloseCurrentPopup();}
            ImGui::PopTextWrapPos();ImGui::EndPopup();
        }
    }
    if(controller.exit_phase()==Phase::Stopping){
        const auto now=GetTickCount64(),deadline=controller.exit_deadline();const double left=deadline>now?(deadline-now)/1000.:0;
        ImGui::SetNextWindowViewport(vp->ID);ImGui::SetNextWindowPos(vp->GetCenter(),ImGuiCond_Always,{.5f,.5f});ImGui::SetNextWindowSize({width,0});
        ImGui::Begin(ecmgui_v2::ui::text("exit.stopping_title",zh),nullptr,ImGuiWindowFlags_AlwaysAutoResize|ImGuiWindowFlags_NoCollapse|ImGuiWindowFlags_NoDocking|ImGuiWindowFlags_NoSavedSettings);
        ImGui::PushTextWrapPos(0);
        ImGui::TextWrapped("%s",explain);ImGui::Text(ecmgui_v2::ui::text("exit.remaining_seconds",zh),left);
        ImGui::TextColored(p.warning,"%s",ecmgui_v2::ui::text("exit.deadline_hint",zh));
        ImGui::Separator();
        for(const auto& w:controller.workers()){
            ImGui::TextColored(w.running()?p.warning:p.success,"#%d %s | %s | %s",w.index,w.name.c_str(),w.stage2?"Stage2":"Stage1",w.running()?(w.stage2?ecmgui_v2::ui::text("exit.finishing_curve",zh):ecmgui_v2::ui::text("exit.waiting_checkpoint",zh)):ecmgui_v2::ui::text("status.stopped",zh));
        }
        ImGui::Separator();
        const bool force=ui::button("exit-force",ecmgui_v2::ui::text("exit.force_exit",zh),ui::ButtonKind::Danger,p,active.scale);exit_controls[2]=center();
        if(force||(ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows)&&ImGui::IsKeyPressed(ImGuiKey_Escape))){trace("exit: forced by user without waiting for a fresh checkpoint");controller.force_close();}
        ImGui::PopTextWrapPos();ImGui::End();
    }
    ImGui::PopFont();
}

void App::draw_inspector(const ui::Fonts& fonts) {
    const bool zh=fonts.chinese;
    fonts.push(ui::FontRole::Body);
    if (const auto worker = selected()) {
        const auto threads=ui::worker_cpu_threads(*worker);
        auto heading=worker->name+" / "+ui::message(ecmgui::state_name(worker->state()),zh);
        if(!threads.pe.empty()) {
            heading+=threads.pe+" "+threads.smt;
            const auto wrap=std::max(1.f,ImGui::GetContentRegionAvail().x);
            draw_worker_detail_text(ImGui::GetWindowDrawList(),ImGui::GetCursorScreenPos(),wrap,heading,
                                    threads.smt_active,ui::palette(state.ui_theme=="light"));
            ImGui::Dummy(ImGui::CalcTextSize(heading.c_str(),nullptr,false,wrap));
        } else ImGui::TextUnformatted(heading.c_str());
        const auto task=worker->stage2?worker->task:ui::worker_backend_prefix(*worker)+worker->task;
        ImGui::TextWrapped("%s",task.c_str());
        if(worker->stage2 && !worker->stage2_status.valid)
            ImGui::TextWrapped("%s",ui::stage2_estimate_line(worker->stage2_status,zh).c_str());
        ImGui::Separator();
        if (worker->stage2 && worker->stage2_status.valid) {
            const auto& s=worker->stage2_status;
            ImGui::Text(ecmgui_v2::ui::text("worker.task_curves",zh),s.done,s.total);
            const auto p=ui::palette(state.ui_theme=="light");
            for(const auto* curve:s.visible_curves()){
                if(s.workers==2)ImGui::TextUnformatted(ui::stage2_curve_label(*curve,zh).c_str());
                ImGui::TextWrapped("%s",ui::stage2_construction(*curve,zh).c_str());
                ImGui::TextWrapped("%s",ui::stage2_estimate_line(*curve,zh).c_str());
                const auto phase=ui::stage2_phase_name(*curve,zh);
                ImGui::Text(ecmgui_v2::ui::text("worker.phase_batch",zh),phase.c_str(),curve->batch,curve->batches);
                draw_stage2_progress(*worker,*curve,p,zh,s.workers==2);
            }
        } else if (!worker->stage2) {
            const auto execution = ui::stage1_execution(worker->stage1_execution, zh, true);
            if (!execution.empty())
                ImGui::TextWrapped("%s", execution.c_str());
            ImGui::TextWrapped("%s", ui::worker_handoff(*worker, zh, true).c_str());
        }
        if (ImGui::Button(ecmgui_v2::ui::text("open_worker_folder",zh))) ecmgui::open_in_explorer(worker->working_dir);
        ImGui::TextWrapped("%s", worker->effective_config.c_str());
        ImGui::TextWrapped(ecmgui_v2::ui::text("worker.version",zh), worker->application_version.empty() ? ecmgui_v2::ui::text("unknown",zh) : worker->application_version.c_str());
        if (ImGui::Button(ecmgui_v2::ui::text("copy_command",zh))) ImGui::SetClipboardText(worker->command_line().c_str());
        ImGui::TextWrapped("%s", worker->command_line().c_str());
    } else ImGui::TextUnformatted(ecmgui_v2::ui::text("no_worker_selected",zh));
    ImGui::PopFont();
}
void App::draw_log_windows(const ui::Settings& active,const ui::Fonts& fonts){
    log_tab_controls.clear();log_docks.clear();log_raw_control=log_follow_control={};
    log_stage2_fraction=log_stage2_width=0;log_stage2_phase=-1;log_stage2_sources.clear();
    if(!logs_visible)return;
    const bool request=log_last_worker_!=state.ui_worker||log_active_worker<0;
    if(request){log_active_worker=selected()?selected()->index:0;log_last_worker_=state.ui_worker;}
    const int requested=log_active_worker;
    for(size_t i=0;i<=controller.workers().size();++i){
        const auto* worker=i?&controller.workers()[i-1]:nullptr;const int id=worker?worker->index:0;
        const auto label=worker?"#"+std::to_string(id)+" "+worker->name+"###v2.log.worker."+std::to_string(id):std::string(ui::text("logs.title",fonts.chinese));
        if(worker&&log_dock_)ImGui::SetNextWindowDockID(log_dock_,ImGuiCond_FirstUseEver);
        if(request&&id==requested)ImGui::SetNextWindowFocus();
        const bool visible=begin_window(label.c_str(),nullptr,active,ImGuiWindowFlags_NoFocusOnAppearing);auto* window=ImGui::GetCurrentWindow();
        if(!worker&&window->DockId)log_dock_=window->DockId;
        log_docks[id]=window->DockId;
        if(window->DockNode&&window->DockNode->TabBar){
            auto* bar=window->DockNode->TabBar;
            if(const auto* tab=ImGui::TabBarFindTabByID(bar,window->TabId)){
                const float x=bar->BarRect.Min.x+tab->Offset-bar->ScrollingAnim;
                log_tab_controls[id]={x+tab->Width*.5f,(bar->BarRect.Min.y+bar->BarRect.Max.y)*.5f};
            }
        }
        if(visible){
            if(ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows)){
                log_active_worker=id;if(worker)state.ui_worker=id;log_last_worker_=state.ui_worker;
            }
            draw_logs(fonts,worker);
        }
        end_window();
    }
}
App::PhaseView& App::stage2_visual(const ecmgui::WorkerView& worker,const ecmgui::Stage2Curve& s){
    auto& view=stage2_views_[worker.index][worker.stage2_status.queue_events?s.current:0];
    const auto now=GetTickCount64();
    const auto engine=stage2_engine_ids_.find(worker.index);
    const auto scope=ui::stage2_scope(worker,s,gpu_details.get(worker.device).uuid,engine==stage2_engine_ids_.end()?"unknown":engine->second);
    const auto tune=stage2_tunes_.find(worker.index);
    const auto identity=scope+"|"+std::to_string(s.current)+"|"+std::to_string(s.record)+"|"+std::to_string(s.sigma)+"|"+state.ui_stage2_timing_source+"|"+state.ui_stage2_tune_file+"|"+std::to_string(tune==stage2_tunes_.end()?0:tune->second.revision);
    if(view.identity!=identity){
        const auto phase_at=view.phase_at,batch_at=view.batch_at,batch=view.batch;const auto clock_curve=view.clock_curve;
        view=PhaseView{};view.identity=identity;view.phase=s.phase;view.clock_curve=clock_curve;
        view.phase_at=phase_at?phase_at:now;view.batch_at=batch_at?batch_at:now;view.batch=batch;
        const int mode=state.ui_stage2_timing_source=="previous"?1:state.ui_stage2_timing_source=="tune"?2:0;
        view.timing=ui::stage2_timing(stage2_history_.lookup(scope),
            ui::stage2_uses_eds(s) || tune==stage2_tunes_.end()?ui::no_phase_seconds():
            tune->second.value.lookup(s,gpu_details.get(worker.device).uuid),mode);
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
void App::draw_stage2_progress(const ecmgui::WorkerView& worker,const ecmgui::Stage2Curve& s,const ui::Palette& p,bool zh,bool compact){
    const auto& view=stage2_visual(worker,s);
    const auto weights=view.timing.fractions(s);
    const auto tune=stage2_tunes_.find(worker.index);
    char overlay[128];std::snprintf(overlay,sizeof(overlay),ui::text("stage2.curve_progress",zh),100.*view.high_water);
    const auto height=compact?ImGui::GetTextLineHeight()+2:ImGui::GetFrameHeight();
    ImGui::PushStyleColor(ImGuiCol_PlotHistogram,p.stage2);ImGui::ProgressBar(view.high_water,{-1,height},overlay);ImGui::PopStyleColor();
    const auto lo=ImGui::GetItemRectMin(),hi=ImGui::GetItemRectMax();auto* draw=ImGui::GetWindowDrawList();double boundary=0;
    for(size_t i=0;i<weights.size()-1;++i){boundary+=weights[i];if(boundary>0&&boundary<1){const float x=lo.x+float(boundary)*(hi.x-lo.x);draw->AddLine({x,lo.y+2},{x,hi.y-2},ImGui::GetColorU32(p.border));}}
    if(ImGui::IsItemHovered()){
        ImGui::BeginTooltip();
        if(!view.timing.any())ImGui::TextUnformatted(ui::text("stage2.source.placeholder",zh));
        else for(size_t i=0;i<weights.size();++i){const auto key=std::string("stage2.phase.")+ui::stage2_phase_keys[i];
            const auto source=ui::text(view.timing.sources[i]==1?"stage2.source.previous":view.timing.sources[i]==2?"stage2.source.tune":"stage2.source.unknown",zh);
            if(view.timing.seconds[i]>=0)ImGui::Text("%s | %.3f s | %.1f%% | %s",ui::text(key.c_str(),zh),view.timing.seconds[i],weights[i]*100,source);
            else ImGui::Text("%s | -- | %s",ui::text(key.c_str(),zh),source);
        }
        if(tune!=stage2_tunes_.end()&&!tune->second.value.notice.empty())ImGui::TextUnformatted(tune->second.value.notice.c_str());
        if(!stage2_history_.notice.empty())ImGui::TextUnformatted(stage2_history_.notice.c_str());ImGui::EndTooltip();
    }
    log_stage2_fraction=view.high_water;log_stage2_width=hi.x-lo.x;log_stage2_phase=ui::stage2_phase_index(s.phase);log_stage2_sources.clear();
    for(int source:view.timing.sources)log_stage2_sources+=char('0'+source);
}
void App::iteration_toggle(const ecmgui::WorkerView& worker,bool zh) {
    const bool open=expanded_iterations.count(worker.index)!=0;
    if (ImGui::ArrowButton("##iteration-tasks",open?ImGuiDir_Up:ImGuiDir_Down)) {
        if (open) expanded_iterations.erase(worker.index);
        else expanded_iterations.insert(worker.index);
    }
    if (ImGui::IsItemHovered()) {
        const auto key=ui::has_cpu_batches(worker) ? (open?"worker.batches_hide":"worker.batches_show")
                                                  : (open?"worker.lanes_hide":"worker.lanes_show");
        ImGui::SetTooltip("%s",ui::text(key,zh));
    }
}

void App::draw_logs(const ui::Fonts& fonts,const ecmgui::WorkerView* active_worker) {
    const bool zh=fonts.chinese;
    const auto p=ui::palette(ImGui::GetStyleColorVec4(ImGuiCol_WindowBg).x>.5f);const float scale=ImGui::GetFontSize()/15.f;
    fonts.push(ui::FontRole::Body);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,{ImGui::GetStyle().ItemSpacing.x,4*scale});
    const int log_id=active_worker?active_worker->index:0;
    if(active_worker){
        const auto progress=ui::worker_progress(*active_worker,zh);
        const auto task=ui::worker_task(*active_worker,zh);
        const auto displayed=ecmgui::task_display(active_worker->task);
        const bool pm1=displayed.iterations();
        ImGui::PushTextWrapPos(0);
        const bool parallel=!active_worker->iteration_lanes.empty();
        if (parallel) {
            const bool toggle=active_worker->iteration_lanes.size()>1;
            const float right=ImGui::GetCursorPosX()+ImGui::GetContentRegionAvail().x-ImGui::GetFrameHeight();
            if (toggle) ImGui::PushTextWrapPos(right-ImGui::GetStyle().ItemSpacing.x);
            ImGui::TextColored(p.stage1,"%s",worker_summary(*active_worker,zh).c_str());
            if (toggle) {
                ImGui::PopTextWrapPos();
                ImGui::SameLine(right);
                iteration_toggle(*active_worker,zh);
            }
        } else if (!active_worker->progress.proof_phase.empty()) {
            ImGui::TextColored(p.stage1,"M%u | %s | ETA %s",active_worker->progress.proof_exponent,
                progress.label.c_str(),progress.eta_detail.c_str());
        } else if (displayed.prp) {
            ImGui::TextColored(p.stage1,"%s | %s | %s iter/s | ETA %s",task.c_str(),
                progress.label.c_str(),progress.iterations.c_str(),progress.eta_detail.c_str());
        } else if (pm1) {
            ImGui::TextColored(p.stage1,"Stage 1 | %s | %s | %s iter/s | %s s/curve | ETA %s | %s %lld / %lld",
                task.c_str(),progress.label.c_str(),progress.iterations.c_str(),progress.speed.c_str(),
                progress.eta_detail.c_str(),ui::text("worker.completed_hits",zh),active_worker->tasks_done,active_worker->hits);
        } else {
            ImGui::TextColored(active_worker->stage2?p.stage2:p.stage1,ui::text("logs.worker_summary",zh),
                active_worker->stage2?"Stage 2":"Stage 1",task.c_str(),progress.label.c_str(),
                progress.speed.c_str(),progress.eta_detail.c_str());
        }
        ImGui::PopTextWrapPos();
        if(!parallel && ImGui::IsItemHovered())ImGui::SetTooltip("%s\n%s",active_worker->task.c_str(),ui::worker_phase(*active_worker,zh).c_str());
        if(active_worker->stage2){
            const auto& stage2_status=active_worker->stage2_status;
            const bool paired=stage2_status.workers==2;
            if(paired)ImGui::TextDisabled("%s",ui::text("stage2.paired",zh));
            for(const auto* curve:stage2_status.visible_curves()){
                const auto shape=ui::stage2_shape(*curve);
                if(!paired){
                    if(!shape.empty()){
                        ImGui::TextColored(p.stage2,"%s",shape.c_str());
                        if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",shape.c_str());
                    }else ImGui::Dummy({0,ImGui::GetTextLineHeight()});
                }
                ImGui::TextWrapped("%s",ui::stage2_estimate_line(*curve,zh).c_str());
                const auto name=ui::stage2_phase_name(*curve,zh);
                char phase_line[512];std::snprintf(phase_line,sizeof(phase_line),ui::text("logs.phase_only",zh),name.c_str());
                std::string label=paired?ui::stage2_curve_label(*curve,zh)+" | "+phase_line:phase_line;
                const auto batch=ui::stage2_batch(*curve,zh);
                if(batch.visible)label+=" | "+batch.label+" | "+batch.remaining;
                ImGui::TextColored(p.stage2,"%s",label.c_str());
                if(ImGui::IsItemHovered())ImGui::SetTooltip("%s\n%s",label.c_str(),shape.c_str());
                draw_stage2_progress(*active_worker,*curve,p,zh,paired);
            }
            if(active_worker->stop_requested)ImGui::TextColored(p.warning,"%s",ui::text(paired?"stage2.stop_active":"stop_after_the_current_stage2_curve",zh));
        } else {
            const auto execution = ui::stage1_log_execution(active_worker->stage1_execution, zh,
                                                             &active_worker->progress);
            if (!execution.empty())
                ImGui::TextWrapped("%s", execution.c_str());
            if (!parallel && (pm1 || active_worker->stage1_execution.backend=="cpu")) {
                const auto batch=ui::worker_stage1_batch(*active_worker,zh);
                if (batch.visible) ImGui::ProgressBar(batch.fraction,{-1,0},batch.label.c_str());
            }
            const auto handoff=ui::worker_handoff(*active_worker,zh,true);
            if (!handoff.empty()) ImGui::TextWrapped("%s",handoff.c_str());
        }
    }
    auto found=log_views_.find(log_id);if(found==log_views_.end())found=log_views_.emplace(log_id,LogView{state.ui_raw_log,state.ui_follow_log,true}).first;
    auto& view=found->second;ImGui::PushID(log_id);
    if (active_worker) {
        if (ui::button("raw",ui::text("raw_output",zh),view.raw?ui::ButtonKind::Selected:ui::ButtonKind::Secondary,p,scale)) {
            view.raw=!view.raw;state.ui_raw_log=view.raw;view.jump=true;
        }
        log_raw_control={(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};
        ImGui::SameLine();
    }
    if(ui::button("follow",ecmgui_v2::ui::text("follow",zh),view.follow?ui::ButtonKind::Selected:ui::ButtonKind::Secondary,p,scale)){view.follow=!view.follow;state.ui_follow_log=view.follow;view.jump=view.follow;}
    log_follow_control={(ImGui::GetItemRectMin().x+ImGui::GetItemRectMax().x)*.5f,(ImGui::GetItemRectMin().y+ImGui::GetItemRectMax().y)*.5f};
    if(active_worker){
        ImGui::SameLine();if(ui::button("log-folder",ecmgui_v2::ui::text("open_log_folder",zh),ui::ButtonKind::Secondary,p,scale))ecmgui::open_in_explorer(ecmgui::path_dir(active_worker->log_file));
        if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",active_worker->log_file.c_str());
        if(ImGui::GetContentRegionAvail().x>ImGui::CalcTextSize(ecmgui::file_name(active_worker->log_file).c_str()).x+16*scale){ImGui::SameLine();ImGui::TextDisabled("%s",ecmgui::file_name(active_worker->log_file).c_str());if(ImGui::IsItemHovered())ImGui::SetTooltip("%s",active_worker->log_file.c_str());}
    }
    log_current_raw=active_worker && view.raw;log_current_follow=view.follow;
    log_speed_samples=0;
    ImGui::BeginChild(log_current_raw?"raw-output":"event-output",{0,0},false,ImGuiWindowFlags_HorizontalScrollbar);
    log_view_height=ImGui::GetWindowSize().y;
    const bool follow=view.follow&&(view.jump||ImGui::GetScrollY()>=ImGui::GetScrollMaxY()-1.f);
    fonts.push(ui::FontRole::Body);
    log_uses_body=ImGui::GetFont()==fonts.body;const auto* log_glyph=ImGui::GetFontBaked()->FindGlyph('M');log_glyph_height=log_glyph->Y1-log_glyph->Y0;
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,{ImGui::GetStyle().ItemSpacing.x,2*scale});
    log_font_height=ImGui::GetTextLineHeight();log_line_pitch=ImGui::GetTextLineHeightWithSpacing();
    const auto* lines=active_worker?(view.raw?&active_worker->raw:&active_worker->events):nullptr;
    const auto& tasks=controller.task_log();
    const size_t count=lines?lines->size():tasks.size();
    if(!count)ImGui::TextDisabled("%s",ecmgui_v2::ui::text("no_output_yet",zh));
    ImGuiListClipper clip;clip.Begin(static_cast<int>(count),log_line_pitch);
    while(clip.Step())for(int i=clip.DisplayStart;i<clip.DisplayEnd;++i){
        if (lines) {
            ui::log_line((*lines)[static_cast<size_t>(i)],p);
            continue;
        }
        const auto& entry=tasks[static_cast<size_t>(i)];
        if (!entry.timestamp.empty()) {
            ImGui::TextColored(p.muted,"[%s]",entry.timestamp.c_str());
            ImGui::SameLine();
        }
        ImGui::TextColored(entry.completed?p.success:p.info,"#%d  %s",entry.worker,
                           ui::text(entry.completed?"logs.task_done":"logs.task_start",zh));
        if (!entry.task.empty()) {
            ImGui::SameLine();
            ImGui::TextUnformatted(entry.task.c_str());
        } else if (entry.completed>1) {
            ImGui::SameLine();
            ImGui::Text("×%lld",entry.completed);
        }
                if (ui::has_cpu_batches(*active_worker)) {
                    iteration_toggle(*active_worker,zh);
                    ImGui::SameLine();
                }
    }
                if (ui::has_cpu_batches(*active_worker) && expanded_iterations.count(active_worker->index)) {
                    for (const auto& item:active_worker->progress.cpu_batches) {
                        const auto bar=ui::cpu_batch_bar(item);
                        ImGui::ProgressBar(bar.fraction,{-1,0},bar.label.c_str());
                    }
                }
    if(follow)ImGui::SetScrollHereY(1);view.jump=false;log_scroll=ImGui::GetScrollY();
    ImGui::PopStyleVar();ImGui::PopFont();ImGui::EndChild();
    ImGui::PopID();ImGui::PopStyleVar();ImGui::PopFont();
}

void App::draw_page(const ui::Settings& active, const ui::Fonts& fonts,int page) {
    switch (page<0?state.ui_page:page) {
    case 0: draw_workers(active, fonts); break;
    case 1: draw_results(fonts.chinese); break;
    case 2: draw_generator(fonts); break;
    case 3: draw_probability(fonts.chinese); break;
    case 4: draw_gpu(fonts.chinese); break;
    case 5: open_settings(); break;
    case 7: draw_group_order(fonts.chinese); break;
    case 8: draw_primenet(fonts.chinese); break;
    case 6: ui::state_strip(ui::palette(active.light),active.scale,fonts.chinese); break;
    }
}
}
