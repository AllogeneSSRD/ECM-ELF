#include "workflow.h"
#include "worker_web.h"
#include "ecm/platform/gpu_worker.h"
#include <algorithm>
#include <stdexcept>

namespace ecmgui {
namespace {
// Accept a changed stamp only for the exact bytes read and atomically
// published by this load. A concurrent edit still requires a fresh open.
bool matches_load(const FileStamp& before, const FileStamp& after, const ecm_config::TomlUpgrade& upgrade) {
    const auto matches = [](const FileStamp& stamp, const std::string& bytes) {
        return stamp.size == static_cast<long long>(bytes.size()) &&
               stamp.hash == stamp_hash_bytes(14695981039346656037ull, bytes.data(), bytes.size());
    };
    return matches(before, upgrade.original) &&
           matches(after, upgrade.updated.empty() ? upgrade.original : upgrade.updated);
}

std::string executable_path(const std::string& input, const std::string& base) {
    if (input.empty()) return {};
    auto path = std::filesystem::u8path(input);
    if (!path.is_absolute()) {
        auto candidate = std::filesystem::u8path(base) / path;
        path = std::filesystem::exists(candidate) ? candidate : std::filesystem::u8path(exe_dir()) / path;
    }
    return std::filesystem::weakly_canonical(path).u8string();
}
}

Workflow::~Workflow() {
    if(controller.busy()||!leases_.empty())shutdown_workers();
}

Workflow::Prepared Workflow::prepare_workflow(const std::string& input) const {
    if(controller.busy())throw std::runtime_error("Stop all workers before changing workflow.");
    if(input.empty())throw std::runtime_error("Choose a workflow TOML.");
    Prepared out;
    auto& path=out.path;
    path=std::filesystem::weakly_canonical(std::filesystem::absolute(std::filesystem::u8path(input))).u8string();
    std::string error;
    auto& file=out.file;
    FileStamp after;
    if(!stamp_file(path,out.stamp))throw std::runtime_error("Cannot open workflow TOML.");
    ecm_config::TomlUpgrade upgrade;
    if(!file.load(path,error,&upgrade))throw std::runtime_error(error);
    if(!stamp_file(path,after)||!matches_load(out.stamp,after,upgrade))
        throw std::runtime_error("Workflow changed while opening. Please retry.");
    out.stamp=after;
    out.pause_rows=ecm_config::toml_string_array(file.get("gui","pause_schedule","[]"));
    out.schedule.parse(out.pause_rows,out.schedule_error);
    out.settings=worker_settings(file,path);
    out.results.set_paths(result_paths(file.lines(),path,out.settings.num_workers));
    return out;
}

WorkerSettings Workflow::worker_settings(const ecm_config::TomlFile& file,const std::string& path) {
    const int worker_count=ecm_config::configured_workflow_worker_count(file.lines(),path);
    auto settings = ecm_config::read_gui(ecm_config::section_entries(file.lines(), "gui"));
    WorkerSettings workers;
    workers.stage2_average=false;
    workers.live_handoff_preview=true;
    workers.ini_path = path;
    workers.num_workers = std::max(1,worker_count);
    // Validate bindings before either replacing the workflow or staging a new launch.
    for(int n=1;n<=workers.num_workers;++n)
        ecm_config::read_worker(ecm_config::section_entries(file.lines(),"workers."+std::to_string(n)));
    const auto base = path_dir(path);
    auto first = settings.exe;
    auto installed = [&](const char* cuda, const char* opencl) {
        if (file_exists(executable_path(cuda, base))) return cuda;
        return file_exists(executable_path(opencl, base)) ? opencl : cuda;
    };
    if (first.empty()) {
        const auto unified = executable_path("ecm.exe", base);
        first = ecm_gpu::combined_stage2_worker(std::filesystem::u8path(unified)) ?
            unified : installed("ecm_cuda.exe", "ecm.exe");
    }
    workers.worker_exe = executable_path(first, base);
    workers.stage2_exe = settings.stage2_exe.empty() ? adjacent_stage2_exe(base) : executable_path(settings.stage2_exe, base);
    workers.priority = settings.priority; workers.exit_confirm = settings.exit_confirm;
    workers.graceful_stop_ms = static_cast<unsigned long long>(settings.graceful_stop_ms);
    return workers;
}

void Workflow::activate_workflow(Prepared prepared,bool autostart) {
    if(controller.busy())throw std::runtime_error("Stop all workers before changing workflow.");
    if(config_path!=prepared.path){
        set_task_watch(false);
        scheduled_paused_.clear();
        scheduled_resume_.clear();
        scheduled_autostart_.clear();
    }
    config=std::move(prepared.file);
    config_path=std::move(prepared.path);
    config_stamp=prepared.stamp;
    workflow_source_=config.workflow_source();
    workflow_worker_count=prepared.settings.num_workers;
    leases_.clear();
    controller.configure(prepared.settings);
    controller.suppress_autostart();
    results=std::move(prepared.results);
    task_watch_next_scan_=0;
    ready=true;
    autostart_pending=autostart;
    status="Workflow opened.";
    install_pause_schedule(std::move(prepared.schedule),prepared.schedule_error,prepared.pause_rows);
    SYSTEMTIME local_time{};
    GetLocalTime(&local_time);
    update_pause_schedule(local_time);
}

bool Workflow::read_changed_workflow(ecm_config::TomlFile& disk,FileStamp& after) {
    FileStamp before;
    if(!stamp_file(config_path,before))throw std::runtime_error("Cannot read workflow TOML.");
    if(config_stamp.exists && before.size==config_stamp.size && before.hash==config_stamp.hash){
        config_stamp=before;
        return false;
    }
    std::string error;
    ecm_config::TomlUpgrade upgrade;
    if(!disk.load(config_path,error,&upgrade))throw std::runtime_error(error);
    if(!stamp_file(config_path,after)||!matches_load(before,after,upgrade))
        throw std::runtime_error("Workflow changed while reading. Please retry.");
    return true;
}

// Merge metadata only after comparing the unedited disk baseline.
bool Workflow::refresh_workflow() {
    FileStamp after;
    ecm_config::TomlFile disk;
    try {
        if(!read_changed_workflow(disk,after))return true;
    } catch(const std::exception& e) { status=e.what();return false; }
    if(disk.workflow_source()!=workflow_source_){
        status = "Workflow changed externally. Reload before saving.";
        workflow_event(Event::DiskChanged);
        return false;
    }
    config.replay_edits(disk);
    config = std::move(disk);
    config_stamp = after;
    return true;
}

// After saving one GUI-owned field, keep other pending edits out of the disk baseline.
void Workflow::adopt_workflow(ecm_config::TomlFile disk) {
    workflow_source_ = disk.workflow_source();
    config.replay_edits(disk);
    config = std::move(disk);
    // Verify the next disk image before trusting its stamp, even if another
    // writer managed to replace the file just after the save lock was released.
    config_stamp = {};
}

bool Workflow::save_worker_web_token(std::string& token,std::string& error){
    if(!ready||!refresh_workflow()){
        error=status;return false;
    }
    try {
        ecm_config::TomlFile disk;
        if(!disk.load(config_path,error))return false;
        const auto generated=WorkerWeb::generate_token();
        disk.set("gui","web_token",generated);
        if(!disk.save(error,&workflow_source_))return false;
        adopt_workflow(std::move(disk));
        token=generated;error.clear();return true;
    }catch(const std::exception& failure){error=failure.what();return false;}
}

bool Workflow::start(int index,WorkerStart origin) {
    if (!ready || controller.exit_phase() != WorkerController::ExitPhase::Idle) return false;
    if (pause_schedule_error_.group != PauseScheduleError::None || scheduled_paused_.count(index)) {
        status="Worker blocked by the pause schedule.";
        workflow_event(Event::PauseBlocked,index);
        return false;
    }
    if (config.dirty()) { status="Save or reload workflow changes before starting workers."; return false; }
    try {
        for (const auto& worker : controller.workers()) if (worker.index == index) {
            if (worker.running()) return true;
            if (origin==WorkerStart::Automatic && worker.breaker_tripped()) return false;
            // Refresh before acquiring the lease: an idle workflow can change its queue path.
            controller.prepare_launch(index);
            // Worker binaries are assumed to implement ownership. Keep the real
            // GUI control lease and worker-lock collision check before dispatch.
            auto lease = std::make_unique<ecm_queue::OwnerLease>(worker.worktodo, index, ".gui-control.lock");
            { ecm_queue::OwnerLease probe(worker.worktodo, index); }
            if (!controller.start(index,true,origin)) return false;
            if(origin==WorkerStart::Manual) task_watch_paused_workers_.erase(index);
            leases_[index] = std::move(lease);
            workflow_event(Event::Started,index);
            return true;
        }
    } catch (const std::exception& error) { status = error.what(); workflow_event(Event::StartFailed,index); }
    return false;
}
void Workflow::start_all() {
    for(const auto& worker:controller.workers())
        if(!start(worker.index))workflow_event(Event::StartAllError,worker.index);
}
void Workflow::stop_all() {
    workflow_event(Event::StoppedAll);
    set_task_watch(false);
    autostart_pending=false;
    scheduled_autostart_.clear();
    scheduled_resume_.clear();
    controller.stop_all();
}
void Workflow::stop_worker(int index) {
    workflow_event(Event::Stopped,index);
    if(task_watch_enabled_) task_watch_paused_workers_.insert(index);
    scheduled_autostart_.erase(index);
    scheduled_resume_.erase(index);
    controller.request_stop(index);
}
void Workflow::set_task_watch(bool enabled) {
    task_watch_enabled_=enabled;
    workflow_event(Event::WatchChanged);
    task_watch_next_poll_=task_watch_next_scan_=0;
    task_watch_files_.clear();
    task_watch_paused_workers_.clear();
}
void Workflow::poll_task_watch(unsigned long long now) {
    if(!task_watch_enabled_ || !ready || config.dirty() || pause_schedule_error_.group!=PauseScheduleError::None ||
        controller.exit_phase()!=WorkerController::ExitPhase::Idle || now<task_watch_next_poll_) return;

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
        if(worker.state()==WorkerRunState::Starting || worker.state()==WorkerRunState::Restarting) continue;
        if(controller.has_queued_task(worker)) start(worker.index,WorkerStart::Automatic);
    }
}
void Workflow::install_pause_schedule(PauseSchedule schedule,PauseScheduleError error,const std::vector<std::string>& rows) {
    pause_schedule_=std::move(schedule);
    pause_schedule_error_=error;
    pause_schedule_draft_.clear();
    for(const auto& row:rows){
        if(!pause_schedule_draft_.empty()) pause_schedule_draft_+='\n';
        pause_schedule_draft_+=ecm_config::trim(row).empty()?",,":row;
    }
    last_pause_minute_=-1;
    if(error.group!=PauseScheduleError::None){
        status="Invalid pause schedule at row "+std::to_string(error.item);
        workflow_event(Event::PauseError);
    }
}
void Workflow::update_pause_schedule(const SYSTEMTIME& local_time) {
    if(!ready || pause_schedule_error_.group!=PauseScheduleError::None ||
        controller.exit_phase()!=WorkerController::ExitPhase::Idle) return;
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
        workers.push_back({worker.index,!worker.stop_requested && (worker.running() || worker.state()==WorkerRunState::Restarting)});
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
    if(started)workflow_event(Event::PauseStarted);
    if(ended)workflow_event(Event::PauseEnded);
}
void Workflow::resume_scheduled_workers() {
    if((scheduled_resume_.empty() && scheduled_autostart_.empty()) || config.dirty() ||
        pause_schedule_error_.group!=PauseScheduleError::None || controller.exit_phase()!=WorkerController::ExitPhase::Idle) return;
    for(const auto& worker:controller.workers()){
        if(worker.stop_requested || scheduled_paused_.count(worker.index)) continue;
        const bool resume=scheduled_resume_.erase(worker.index)!=0;
        const bool autostart=scheduled_autostart_.erase(worker.index)!=0;
        if((resume || autostart) && controller.has_queued_task(worker)) start(worker.index,WorkerStart::Automatic);
    }
}
void Workflow::tick_workflow(const SYSTEMTIME& local_time) {
    update_pause_schedule(local_time);
    if (autostart_pending) {
        autostart_pending = false;
        for (const auto& worker : controller.workers()) if(worker.autostart) {
            if(scheduled_paused_.count(worker.index) || pause_schedule_error_.group!=PauseScheduleError::None) scheduled_autostart_.insert(worker.index);
            else start(worker.index,WorkerStart::Automatic);
        }
    }
    controller.tick();
    for (const auto& worker : controller.workers())
        if (!worker.running() && worker.state() != WorkerRunState::Restarting && worker.state() != WorkerRunState::Starting) leases_.erase(worker.index);
    resume_scheduled_workers();
    const auto now = GetTickCount64();
    poll_task_watch(now);
}
int Workflow::running_count() const { int count = 0; for (const auto& worker : controller.workers()) count += worker.running(); return count; }
void Workflow::shutdown_workers() noexcept {
    try {
        if (controller.busy()) {
            if(controller.exit_phase()!=WorkerController::ExitPhase::Stopping)controller.begin_graceful_exit();
            const auto end = controller.exit_deadline() + 1000;
            while (controller.busy() && GetTickCount64() < end) { controller.tick(); Sleep(20); }
        }
        controller.force_close(); leases_.clear();
    } catch (...) { controller.force_close(); }
}
} // namespace ecmgui
