#include "config_preview.h"
#include "worker_controller.h"
#include "worker_proc.h"
#include "task_display.h"
#include "ecm/platform/gpu_worker.h"
#include "io/toml_file.h"
#include "../../io/generated/ecm_config_generated.h"
#include "io/worktodo_selection.h"
#include "sync/handoff_balance.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
namespace ecmgui {
static std::string worker_name(const ecm_config::TomlFile& config,int index) {
    const auto name=config.get("workers."+std::to_string(index),"name");
    if(!ecm_config::trim(name).empty())return name;
    std::string fallback=ecm_config::defaults::worker_name;
    const auto token=fallback.find("{N}");
    if(token!=fallback.npos)fallback.replace(token,3,std::to_string(index));
    return fallback;
}
static Stage1HandoffPlan make_stage1_handoff(const ecm_config::TomlFile& config, const WorkerView& worker,
                                             const ecm_config::Stage1Values& stage1) {
    Stage1HandoffPlan handoff;
    handoff.pm1_prime95 = stage1.handoff_mode_pm1 == "prime95";
    handoff.pm1_local = stage1.handoff_mode_pm1 == "ecm-elf";
    handoff.legacy = config.config_version() < 3;
    if (!handoff.legacy) {
        handoff.local = stage1.handoff_mode == "ecm-elf";
        handoff.prime95 = stage1.handoff_mode == "prime95";
        handoff.local_fallback = handoff.prime95 && stage1.handoff_unsupported == "ecm-elf";
    } else {
        handoff.local = stage1.auto_stage2 || stage1.edwards_stage2_transfer;
        handoff.edwards_only = handoff.local && !stage1.auto_stage2;
        handoff.prime95 = !stage1.p95_worktodo_path.empty();
    }
    if (handoff.local || handoff.local_fallback) {
        const int receiver = handoff.edwards_only && stage1.edwards_stage2_worker > 0 ?
            stage1.edwards_stage2_worker : worker.index;
        const auto base = path_dir(config.path());
        if (handoff.edwards_only) {
            const auto receiver_config = preview_stage2(ecm_config::preview_entries(config.lines(), receiver));
            handoff.local_queue = path_resolve(base, receiver_config.worktodo);
        } else {
            const auto& queue = stage1.auto_stage2_worktodo.empty() ? stage1.worktodo : stage1.auto_stage2_worktodo;
            handoff.local_queue = path_resolve(base, queue);
        }
        handoff.local_workers = handoff.edwards_only ? "" : ecm_config::trim(stage1.auto_stage2_workers);
        if (handoff.local_workers.empty())
            handoff.local_workers = std::to_string(receiver);
        if (stage2_worker_slices(handoff.local_workers)) {
            if (!parse_stage2_worker_slices(handoff.local_workers, handoff.local_worker_rules))
                handoff.local_worker_rules.clear();
        } else if (!parse_stage2_worker_ids(handoff.local_workers, handoff.local_candidates)) {
            // Display only validated numeric candidates, never a raw selector.
            handoff.local_candidates.clear();
        }
    }
    if (handoff.prime95) {
        if (!stage1.p95_worktodo_path.empty())
            handoff.prime95_queue = path_resolve(worker.working_dir, stage1.p95_worktodo_path);
        if (!stage1.p95_sync_dir.empty())
            handoff.prime95_save_dir = path_resolve(worker.working_dir, stage1.p95_sync_dir);
        handoff.prime95_workers = ecm_config::trim(stage1.p95_add_workers);
    }
    return handoff;
}

static void update_local_handoff(WorkerView& worker, Stage1HandoffStatus status = {}) {
    auto& plan = worker.stage1_handoff;
    if (!status.bits) {
        const auto task = task_display(worker.task);
        if (!task.has_factors && task.mersenne_bits <= (std::numeric_limits<std::size_t>::max)())
            status.bits = static_cast<std::size_t>(task.mersenne_bits);
    }
    plan.local_status = status;
    if (plan.local_worker_rules.empty()) return;
    const bool unrestricted = std::all_of(plan.local_worker_rules.begin(), plan.local_worker_rules.end(),
        [](const auto& rule) { return rule.first_bit == 1 && !rule.end_bit; });
    plan.local_candidates = plan.use_reported_worker && status.worker ? std::vector<int>{status.worker} :
        stage2_workers_for_bits(plan.local_worker_rules, unrestricted && !status.bits ? 1 : status.bits);
}

bool is_stage2_exe(std::string name) {
    name=file_name(name);for(char &c:name)c=static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return name.find("stage2")!=name.npos;
}
std::string resolve_gui_exe(const std::string &value) {
    const auto local=path_resolve(exe_dir(),value);
    return file_exists(local) || value.find_first_of("\\/")!=value.npos?local:value;
}
std::string adjacent_stage2_exe(const std::string &config_dir) {
    const char *names[]={"ecm_stage2.exe","ecm_cuda_stage2.exe","ecm_cpu_stage2.exe","ecm_opencl_stage2.exe"};
    std::vector<std::string> roots;
    if(!config_dir.empty())roots.push_back(config_dir);
    if(config_dir!=exe_dir())roots.push_back(exe_dir());
    for(const auto &root:roots) {
        const auto unified=path_join(root,"ecm.exe");
        if(ecm_gpu::combined_stage2_worker(std::filesystem::u8path(unified)))return unified;
        for(const auto *name:names) {
            const auto path=path_join(root,name);
            if(file_exists(path))return path;
        }
    }
    for(const auto &root:roots) {
        std::vector<std::string> candidates;
        std::error_code error;
        for(const auto &item:std::filesystem::directory_iterator(std::filesystem::u8path(root),error)) {
            const auto dir=item.path().filename().u8string();
            if(dir.rfind("cuda-stage2",0) && dir.rfind("cpu-stage2",0) && dir.rfind("opencl-stage2",0))continue;
            for(const auto *name:names) {
                const auto path=(item.path()/name).u8string();
                if(file_exists(path)){candidates.push_back(path);break;}
            }
        }
        if(candidates.size()==1)return candidates.front();
        if(candidates.size()>1)break;
    }
    return names[0];
}
std::string queue_task(const std::string &path,int worker,ecm_config::QueueOrder priority={},int skip=0) {
    std::ifstream in(std::filesystem::u8path(path));
    std::string task;
    if (in)
        ecm_queue::read_next_task(in, worker, {priority, skip}, WorktodoStage::Any, task);
    return task;
}

namespace {
bool reserved_worker_arg(std::string_view arg) {
    const auto option = arg.substr(0, arg.find('='));
    static constexpr std::string_view reserved[] = {
        "--config", "--worker", "--worktodo", "--stage1-stop-handle", "--stage2-stop-handle",
        "--stop-handle", "--gui-queue-protocol", "-h", "--help", "/?", "--version", "--gpu-info", "--showkernel",
        "-tune", "--tune", "--save", "-save", "-savea", "--curve-worker", "--ecm-tune-worker",
        "--cost-device-info", "--check-stage1-tune-profile", "--plan-only", "--dry-run",
        "--fixed-queue-route", "--publication-task"
    };
    return std::find(std::begin(reserved), std::end(reserved), option) != std::end(reserved) ||
        option.substr(0, 8) == "--queue-" || option.substr(0, 9) == "--record-";
}

void append_worker_args(WorkerSpawn& spawn, std::string_view field, const std::string& text) {
    if (!spawn.argument_error.empty())
        return;
    const std::string prefix = "[worker." + std::to_string(spawn.worker_index) + "]." + std::string(field);
    std::string arg;
    bool quoted = false, present = false;
    const auto finish_arg = [&] {
        if (!present)
            return;
        if (reserved_worker_arg(arg))
            spawn.argument_error = prefix + ": " + arg.substr(0, arg.find('=')) + " is reserved for worker dispatch";
        else
            spawn.extra_args.push_back(std::move(arg));
        arg.clear();
        present = false;
    };
    for (char c : text) {
        if (c == '"') {
            quoted = !quoted;
            present = true;
        } else if (!quoted && (c == ' ' || c == '\t')) {
            finish_arg();
            if (!spawn.argument_error.empty())
                return;
        } else {
            arg.push_back(c);
            present = true;
        }
    }
    if (quoted || text.find('\0') != text.npos)
        spawn.argument_error = prefix + ": invalid argument quoting";
    else
        finish_arg();
}
} // namespace
bool parse_resume_pct(const std::string &line, double &pct) {
    const char *kResume = "Resuming from checkpoint:";
    const char *kLoaded = "Checkpoint loaded:";
    const std::size_t r = line.find(kResume);
    if (r != std::string::npos) {
        try {
            pct = std::stod(line.substr(r + std::strlen(kResume)));
            return pct >= 0.0 && pct <= 100.0;
        } catch (...) {
            return false;
        }
    }
    const std::size_t l = line.find(kLoaded);
    if (l != std::string::npos) {
        // "(23.8%)" -- take the number before the percent sign after the ratio.
        const std::size_t pctPos = line.find('%', l);
        if (pctPos == std::string::npos || pctPos == 0) return false;
        const std::size_t open = line.rfind('(', pctPos);
        if (open == std::string::npos) return false;
        try {
            pct = std::stod(line.substr(open + 1));
            return pct >= 0.0 && pct <= 100.0;
        } catch (...) {
            return false;
        }
    }
    return false;
}
const char *state_name(WorkerRunState s) {
    switch (s) {
        case WorkerRunState::Stopped: return "Stopped";
        case WorkerRunState::Starting: return "Starting";
        case WorkerRunState::Running: return "Running";
        case WorkerRunState::Restarting: return "Restarting";
        case WorkerRunState::Error: return "Error";
        case WorkerRunState::QueueEmpty: return "QueueEmpty";
    }
    return "?";
}
const char *state_key(WorkerRunState s) {
    switch (s) {
        case WorkerRunState::Stopped: return "state_stopped";
        case WorkerRunState::Starting: return "state_starting";
        case WorkerRunState::Running: return "state_running";
        case WorkerRunState::Restarting: return "state_restarting";
        case WorkerRunState::Error: return "state_error";
        case WorkerRunState::QueueEmpty: return "state_queue_empty";
    }
    return "state_stopped";
}
const WorkerRunState *all_worker_states(int *count) {
    static const WorkerRunState kStates[] = {
        WorkerRunState::Stopped,  WorkerRunState::Starting, WorkerRunState::Running,
        WorkerRunState::Restarting, WorkerRunState::Error,  WorkerRunState::QueueEmpty,
    };
    if (count != nullptr) *count = static_cast<int>(sizeof(kStates) / sizeof(kStates[0]));
    return kStates;
}
WorkerView::WorkerView()=default;
WorkerView::~WorkerView()=default;
WorkerView::WorkerView(WorkerView &&)noexcept=default;
WorkerView &WorkerView::operator=(WorkerView &&)noexcept=default;
bool WorkerView::has_process()const{return bool(proc);}
bool WorkerView::running()const{return proc && proc->running();}
std::optional<unsigned long long> WorkerView::working_set_bytes() const {
    return proc ? proc->working_set_bytes() : std::nullopt;
}
WorkerRunState WorkerView::state()const{return proc?proc->state():WorkerRunState::Stopped;}
const std::string &WorkerView::state_text()const{static const std::string empty;return proc?proc->state_text():empty;}
std::string WorkerView::command_line()const{return proc?proc->command_line():"-";}
int WorkerView::restarts()const{return proc?proc->restarts():0;}
bool WorkerView::breaker_tripped()const{return proc&&proc->breaker_tripped();}
void WorkerController::set_sinks(std::function<void(const std::string &)> trace,std::function<void(const WorkerNotice &)> notice) {
    trace_=std::move(trace);notice_=std::move(notice);
}
bool WorkerController::busy()const {
    for(const auto &w:workers_)if(w.proc && (w.proc->running() || w.proc->state()==WorkerRunState::Restarting))return true;
    return false;
}
void WorkerController::configure(const WorkerSettings &settings) {
    if(busy())throw std::runtime_error("cannot reconfigure running or restarting workers");
    ini_path_=settings.ini_path;num_workers_=settings.num_workers;
    exit_confirm_=settings.exit_confirm;stage2_average_=settings.stage2_average;
    live_handoff_preview_=settings.live_handoff_preview;
    workers_.clear();task_log_.clear();
    stage_launch_settings(settings,{});
    for(int i=1;i<=num_workers_;++i)workers_.push_back(make_worker(i));
    refresh_device_warnings();
}
void WorkerController::stage_launch_settings(const WorkerSettings& settings,const std::set<int>& scopes) {
    if (settings.ini_path!=ini_path_ || settings.num_workers!=num_workers_)
        throw std::runtime_error("Cannot change the active workflow or worker count.");
    worker_exe_=settings.worker_exe;stage2_exe_=settings.stage2_exe;resolved_stage2_exe_.clear();
    priority_=settings.priority;graceful_stop_ms_=settings.graceful_stop_ms;
    for (auto& worker:workers_) if (scopes.count(0) || scopes.count(worker.index))
        worker.launch_settings_pending=true;
}
void WorkerController::refresh_names() {
    for(auto& worker:workers_)worker.name=worker_name(ini_,worker.index);
}
void WorkerController::refresh_stage1_handoffs() {
    if(!live_handoff_preview_)return;
    ecm_config::TomlFile disk;
    std::string error;
    if(!disk.load(ini_path_,error))return;
    for(auto& worker:workers_) {
        if(worker.stage2 || worker.launch_settings_pending)continue;
        const auto stage1=preview_stage1(ecm_config::preview_entries(disk.lines(),worker.index,true));
        auto handoff=make_stage1_handoff(disk,worker,stage1);
        const auto& previous=worker.stage1_handoff;
        const auto reported=previous.local_status;
        // A running Stage1 process may still report the receiver from its startup configuration.
        handoff.use_reported_worker=previous.use_reported_worker &&
            handoff.local==previous.local && handoff.local_fallback==previous.local_fallback &&
            handoff.local_queue==previous.local_queue && handoff.local_workers==previous.local_workers;
        worker.stage1_handoff=std::move(handoff);
        update_local_handoff(worker,reported);
    }
}
void WorkerController::cancel_close(){exit_phase_=ExitPhase::Idle;}
void WorkerController::force_close(){
    stop_all_quietly();for(auto &w:workers_)w.stop_requested=false;
    exit_phase_=ExitPhase::Idle;quit_requested_=true;
}
void WorkerController::prepare_launch(int index) {
    if(!launch_sync_)return;
    launch_sync_();
    for(auto& w:workers_)if(w.index==index && w.launch_settings_pending)
        refresh_worker_for_queue(w);
}
bool WorkerController::start(int index,bool detailed_trace,WorkerStart origin) {
    for(auto &w:workers_)if(w.index==index) {
        if(origin==WorkerStart::Automatic && w.breaker_tripped())return false;
        std::string err;refresh_worker_for_queue(w);
        refresh_stage1_handoffs();
        if(w.proc && w.proc->start(err,origin)) {
            w.stage1_execution = {};
            w.cpu_layout.reset();
            w.stage1_handoff.use_reported_worker=true;
            update_local_handoff(w);
            w.stage1_ntt={};w.progress={};w.iteration_lanes.clear();w.resume_pct=-1;w.last_traced_pct=-1;
            trace("worker "+std::to_string(w.index)+": started pid="+std::to_string(w.proc->pid())+
                  (detailed_trace?" cmd="+w.proc->command_line():""));return true;
        }
        if(detailed_trace)trace("worker "+std::to_string(w.index)+": start failed: "+err);
        notify({WorkerNotice::Kind::Error,w.index,"worker "+std::to_string(w.index)+": "+err,0});return false;
    }
    return false;
}
std::string WorkerController::resolve_stage1_exe() const {
    if (!worker_exe_.empty() && !is_stage2_exe(worker_exe_)) {
        // Relative paths resolve against the GUI's own directory.
        if (worker_exe_.find('\\') == std::string::npos &&
            worker_exe_.find('/') == std::string::npos) {
            const std::string local = path_join(exe_dir(), worker_exe_);
            if (file_exists(local)) return local;
        }
        return resolve_gui_exe(worker_exe_);
    }
    const auto unified=path_join(exe_dir(),"ecm.exe");
    if(ecm_gpu::combined_stage2_worker(std::filesystem::u8path(unified)))return unified;
    for (const char *name : {"ecm_cuda.exe", "ecm.exe"}) {
        const std::string local = path_join(exe_dir(), name);
        if (file_exists(local)) return local;
    }
    return "ecm_cuda.exe";                 // last resort: PATH lookup
}
bool WorkerController::stage2_mode() const {
    return worker_stage2(1);
}
std::string WorkerController::resolve_stage2_exe() const {
    if(resolved_stage2_exe_.empty())resolved_stage2_exe_=!stage2_exe_.empty()?resolve_gui_exe(stage2_exe_):
        is_stage2_exe(worker_exe_)?resolve_gui_exe(worker_exe_):adjacent_stage2_exe(path_dir(ini_path_));
    return resolved_stage2_exe_;
}
bool WorkerController::worker_stage2(int worker_index) const {
    const auto cfg=ecmgui::preview_stage1(ecm_config::preview_entries(ini_.lines(),worker_index,true));
    const auto path=path_resolve(path_dir(ini_path_),cfg.worktodo);
    const auto task=queue_task(path,worker_index,cfg.worktodo_priority,cfg.worktodo_skip);
    if (!task.empty()) return ecm_queue::task_stage(task) == WorktodoStage::Stage2;
    // Route an empty receiver to the Stage2 queue consumer. Keep w.task empty
    // until the worker reports START for the row it actually acquired.
    return ecm_balance::may_pull(ini_.lines(),ini_path_,path,worker_index,cfg.worktodo_skip);
}
bool WorkerController::has_queued_task(const WorkerView& worker) const {
    const auto cfg=ecmgui::preview_stage1(ecm_config::preview_entries(ini_.lines(),worker.index,true));
    return !queue_task(worker.worktodo,worker.index,cfg.worktodo_priority,cfg.worktodo_skip).empty() ||
           ecm_balance::may_pull(ini_.lines(),ini_path_,worker.worktodo,worker.index,cfg.worktodo_skip);
}
std::string WorkerController::resolve_worker_exe(int worker_index) const {
    return (worker_index>0?worker_stage2(worker_index):stage2_mode())?resolve_stage2_exe():resolve_stage1_exe();
}
WorkerView WorkerController::make_worker(int index) const {
    const std::string section="workers."+std::to_string(index);
    auto gui_entries=ecm_config::section_entries(ini_.lines(),section);
    const auto worker=ecm_config::read_worker(gui_entries);
    WorkerView w;
    w.index=index;
    w.name=worker_name(ini_,index);
    const auto entries=ecm_config::preview_entries(ini_.lines(),index,true);
    const auto stage1=ecmgui::preview_stage1(entries);
    w.device=stage1.device;w.stage1_device=stage1.device;
    w.curve_model=stage1.curve_model.empty()?"ed":stage1.curve_model;
    w.execution_target=stage1.execution_target;w.gpu_backend=stage1.gpu_backend;
    w.stage1_target=stage1.execution_target;w.gpu_param=stage1.gpu_param;
    w.gpucurves=worker.gpucurves;
    w.worktodo=path_resolve(path_dir(ini_path_),stage1.worktodo);
    w.accepts_stage1=stage1.worktodo_skip!=1;
    w.task=queue_task(w.worktodo,index,stage1.worktodo_priority,stage1.worktodo_skip);
    w.stage2=ecm_queue::task_stage(w.task) == WorktodoStage::Stage2 ||
        (w.task.empty() && ecm_balance::may_pull(ini_.lines(),ini_path_,w.worktodo,index,stage1.worktodo_skip));
    w.exe=w.stage2?resolve_stage2_exe():resolve_stage1_exe();
    w.working_dir=w.stage2?path_dir(ini_path_):path_dir(w.exe);
    if(w.working_dir.empty())w.working_dir=exe_dir();
    const bool shared_log=ini_.config_version()>=3;
    if(shared_log) {
        if(stage1.param!="auto")
            w.curve_model=stage1.param=="e"?"ed":"mont";
        w.gpu_param=stage1.param.size()==2?stage1.param[1]-'0':stage1.execution_target=="cpu"?0:3;
        if(!stage1.shared_log_file.empty())
            w.log_file=path_resolve(path_dir(ini_path_),stage1.shared_log_file);
    } else {
        const auto log=index>1 && !stage1.log_file_explicit && stage1.log_file==ecm_config::defaults::stage1_log_file?
            ecm_config::worker_file(stage1.log_file,index):stage1.log_file;
        w.log_file=path_resolve(w.working_dir,log);
    }
    if(w.stage2) {
        const auto stage2=ecmgui::preview_stage2(entries);
        const auto image=std::filesystem::u8path(w.exe);
        w.execution_target=stage2.execution_device=="cpu" || ecm_gpu::cpu_stage2_worker(image) ? "cpu"
            : ecm_gpu::combined_stage2_worker(image) ? stage2.execution_device : "gpu";
        w.gpu_backend=stage2.gpu_backend;
        if(w.execution_target!="cpu" && stage2.device>=0)w.device=stage2.device;
        if(!shared_log)
            w.log_file=stage2.has_log?path_resolve(path_dir(ini_path_),stage2.log):
                path_resolve(path_dir(ini_path_),ecm_config::worker_file(ecm_config::defaults::stage2_stage2_log_file,index));
    } else {
        w.stage1_handoff=make_stage1_handoff(ini_,w,stage1);
        update_local_handoff(w);
    }
    w.autostart=worker.autostart!=0;
    w.effective_config=effective_config_text(w);
    WorkerSpawn spawn;
    spawn.exe=w.exe;spawn.ini=ini_path_;spawn.working_dir=w.working_dir;
    spawn.worker_index=index;spawn.priority=priority_;spawn.stage2=w.stage2;
    spawn.stage_cli=ecm_gpu::has_worker_marker(std::filesystem::u8path(w.exe),"ecm_stage_cli_worker");
    if(w.stage2)spawn.extra_args={"--gui-events","--log-level","batches"};
    append_worker_args(spawn, "extra_args", worker.extra_args);
    if (w.stage2)
        append_worker_args(spawn, "stage2_extra_args", worker.stage2_extra_args);
    else
        append_worker_args(spawn, "stage1_extra_args", worker.stage1_extra_args);
    w.proc.reset(new WorkerProc());w.proc->configure(spawn,WorkerLimits{});
    w.proc->set_autostart(w.autostart);
    return w;
}
void WorkerController::refresh_worker_for_queue(WorkerView &w) {
    if (!w.proc || w.proc->running()) return;
    if (!w.launch_settings_pending && (w.proc->state()==WorkerRunState::Restarting ||
        worker_stage2(w.index)==w.stage2)) return;
    auto replacement=make_worker(w.index);
    const bool stage_changed=replacement.stage2!=w.stage2;
    replacement.events=std::move(w.events);
    replacement.raw=std::move(w.raw);
    replacement.hits=w.hits;
    replacement.tasks_done=w.tasks_done;
    replacement.progress_lines=w.progress_lines;
    replacement.p95=w.p95;
    if (!stage_changed) {
        replacement.hist_s_per_curve=std::move(w.hist_s_per_curve);
        replacement.pm1_iter_history=std::move(w.pm1_iter_history);
    }
    if (w.launch_settings_pending) {
        // Preserve the backoff deadline, crash history and circuit breaker when a save
        // coincides with a retry. Reconfigure only after the old process has exited.
        w.proc->configure(replacement.proc->spawn(),WorkerLimits{});
        w.proc->set_autostart(replacement.autostart);
        replacement.proc=std::move(w.proc);
    } else w.proc->stop();
    w=std::move(replacement);
    refresh_device_warnings();
    if (stage_changed) {
        trace("worker "+std::to_string(w.index)+": dispatch "+(w.stage2?"ECMSTAGE2":"ECMSTAGE1"));
        notify({WorkerNotice::Kind::StageChanged,w.index,{},0});
    }
}
void WorkerController::refresh_device_warnings() {
    std::map<int,int> seen;
    for(const auto &w:workers_)if(w.execution_target=="gpu")++seen[w.device];
    for(auto &w:workers_)w.duplicate_device=w.execution_target=="gpu" && seen[w.device]>1;
}
void WorkerController::start_all() {
    for(const auto &w:workers_)if(w.proc && !w.proc->running())start(w.index,true);
}
void WorkerController::stop_all() {
    // The explicit "Stop all" button keeps its meaning (stop everything now) but still asks
    // for a checkpoint first: dropping up to one checkpoint interval of GPU work for a
    // button labelled "Stop" surprised the user (2026-09-28).
    refresh_stage1_handoffs();
    for (WorkerView &w : workers_) {
        if (w.proc == nullptr) continue;
        if (w.proc->running() || w.proc->state()==WorkerRunState::Restarting) request_stop(w);
    }
}
void WorkerController::stop_all_quietly() {
    // Exit path (docs/usage/GUI.md 5.6). Requirements from the user: closing the GUI
    // must terminate the workers silently -- no restart, no "Error" state, no crash
    // accounting, nothing in the status line, and no waiting around.
    int running = 0;
    for (WorkerView &w : workers_) {
        if (w.proc == nullptr) continue;
        if (w.proc->running()) ++running;
        // WorkerProc::stop() is an immediate Job-object termination (TerminateJobObject),
        // so it kills the worker and any grandchildren right here and returns without
        // waiting for the driver to do anything. It also sets the state to Stopped and
        // clears the state text, so nothing downstream can turn this into a crash.
        w.proc->stop();
    }
    if (running > 0) {
        // One line only: this is what a test asserts on (nothing else may appear between
        // it and the process exit -- no Restarting/Error/restart lines).
        trace("shutdown: terminated " + std::to_string(running) + " running worker(s)");
    }
}
void WorkerController::tick() {
    const unsigned long long now = mono_ms();
    last_tick_ms_ = now;
    tick_graceful_stops(now);
    bool worker_exited=false;
    for (WorkerView &w : workers_) {
        if (w.proc == nullptr) continue;
        // Read the state BEFORE the autostart attempt, so the transition to Running
        // is observed below and reaches the trace/UI like any other transition.
        const WorkerRunState before = w.proc->state();
        const auto sync_launch=[&](bool retry){
            if(!launch_sync_)return true;
            try {
                // Keep the exiting stage intact until after the dispatch decision.
                if(retry)prepare_launch(w.index);
                else launch_sync_();
                return true;
            } catch(const std::exception& error) {
                w.proc->reject_launch(error.what());
                notify({WorkerNotice::Kind::Error,w.index,error.what(),now});
                return false;
            }
        };
        if (w.proc->restart_due(now) && !sync_launch(true))continue;
        if (before==WorkerRunState::Restarting && w.launch_settings_pending && !launch_sync_)
            refresh_worker_for_queue(w);
        const bool was_running=w.proc->running();
        const int restarts_before = w.proc->restarts();
        if (exit_phase_ == ExitPhase::Idle && !quit_requested_ && w.proc->autostart() && !w.proc->running() && before == WorkerRunState::Stopped &&
            !w.proc->breaker_tripped() && !autostart_done_) {
            std::string err;
            if (w.proc->start(err)) {
                w.stage1_execution = {};
                trace("worker " + std::to_string(w.index) + ": autostart pid=" +
                      std::to_string(w.proc->pid()) + " cmd=" + w.proc->command_line());
            } else {
                trace("worker " + std::to_string(w.index) + ": autostart failed: " + err);
            }
        }
        w.proc->poll(now);
        if(w.proc->running() && !was_running) {
            refresh_stage1_handoffs();
            w.stage1_handoff.use_reported_worker=true;
        }
        worker_exited |= was_running && !w.proc->running();
        if(w.proc->running() && w.version_pid!=w.proc->pid()) {
            w.version_pid=w.proc->pid();
            w.last_sample_ms=0;
            w.application_version.clear();
            w.pm1_stage2={};
            w.stage1_execution = {};
            w.cpu_layout.reset();
            update_local_handoff(w);
            w.stage1_ntt={};w.progress={};w.iteration_lanes.clear();w.resume_pct=-1;w.last_traced_pct=-1;
        }
        WorkerProc::DrainedOutput d;
        w.proc->drain(d);
        for (auto& entry : d.task_events) {
            if (task_log_.size() == 4000) task_log_.pop_front();
            task_log_.push_back(std::move(entry));
        }
        if(d.cpu_layout)w.cpu_layout=d.cpu_layout;
        for(const auto& event:d.pm1_stage2)w.pm1_stage2.apply(event);
        if(w.stage2) for(const auto& line:d.raw) {
            const auto target = parse_stage2_device(line);
            if (!target || (target->backend.empty() && w.execution_target != "auto")) continue;
            w.execution_target = target->device < 0 ? "cpu" : "gpu";
            if (target->device >= 0) {
                w.device = target->device;
                if (!target->backend.empty()) w.gpu_backend = target->backend;
            }
            refresh_device_warnings();
        }
        if(!d.application_version.empty())w.application_version=d.application_version;
        w.progress_lines += d.progress_lines;
        if(d.stage1_task_started) {
            w.last_sample_ms=0;
            w.progress={};w.iteration_lanes.clear();w.resume_pct=-1;w.last_traced_pct=-1;
            w.hist_s_per_curve.clear();w.pm1_iter_history.clear();w.stage1_ntt={};
        }
        if(!d.pm1_stage2.empty() && w.pm1_stage2.exponent)w.last_sample_ms=now;
        if(d.stage1_ntt.valid)w.stage1_ntt=d.stage1_ntt;
        for (const auto& event:d.iteration_events) apply_iteration_event(w.iteration_lanes,event);
        const bool retired_batch=!d.iteration_events.empty() && w.iteration_lanes.empty();
        if (!d.iteration_events.empty())
            w.progress=retired_batch?ProgressInfo{}:w.iteration_lanes.front();
        if (d.last_progress.valid && !retired_batch) {
            w.last_sample_ms=now;
            if (w.iteration_lanes.empty())
                w.progress = !stage2_average_&&w.stage2&&d.stage2.valid?d.stage2.progress(false):d.last_progress;
            // Sample for the chart. The driver emits progress lines at a decaying rate, so
            // every line is worth keeping when it carries new information. The series holds
            // SECONDS PER CURVE (see WorkerView::hist_s_per_curve).
            if(w.stage2){
                for(const auto& sample:d.stage2_speed_samples) {
                    const auto speed=stage2_average_?sample.second:sample.first;
                    if(speed>0.0)w.hist_s_per_curve.push_back(static_cast<float>(speed));
                }
            }else if(w.progress.s_per_curve>0.0&&
                     (!d.stage1_ntt.sampled_s_per_curve||d.stage1_ntt_curve_time_sample)){
                w.hist_s_per_curve.push_back(static_cast<float>(w.progress.s_per_curve));
            }
            const std::size_t cap = 600;
            const auto rate=d.last_progress.throughput>0 ? d.last_progress.throughput : d.last_progress.iter_per_s;
            if((w.progress.pm1 || w.progress.prp) && rate>0) {
                w.pm1_iter_history.push_back(static_cast<float>(rate));
                if(w.pm1_iter_history.size()>cap) w.pm1_iter_history.erase(w.pm1_iter_history.begin());
            }
            if (w.hist_s_per_curve.size() > cap) {
                w.hist_s_per_curve.erase(
                    w.hist_s_per_curve.begin(),
                    w.hist_s_per_curve.begin() +
                        static_cast<std::ptrdiff_t>(w.hist_s_per_curve.size() - cap));
            }
            // Trace one sample per 1% step at most: a script must be able to check the
            // parsed numbers without the log growing by thousands of lines.
            if (w.progress.pct - w.last_traced_pct >= 1.0 || w.last_traced_pct < 0.0) {
                w.last_traced_pct = w.progress.pct;
                char buf[220];
                if(w.progress.pm1 || w.progress.prp)
                    std::snprintf(buf,sizeof(buf),"%s progress pct=%.1f iter=%llu/%llu iter_per_s=%.3f eta=%.1f s_per_curve=%.3f",
                                  w.progress.prp?"PRP":"P-1",w.progress.pct,w.progress.pm1_done,w.progress.pm1_total,w.progress.iter_per_s,w.progress.eta_s,
                                  w.progress.s_per_curve);
                else std::snprintf(buf, sizeof(buf),
                              "progress pct=%.1f s_per_curve=%.3f eta=%.1f done=%llu total=%llu bits=%llu gpu=%d",
                              w.progress.pct, w.progress.s_per_curve, w.progress.eta_s,
                              w.progress.curves_done, w.progress.curves_total, w.progress.bits,
                              w.progress.gpu ? 1 : 0);
                trace("worker " + std::to_string(w.index) + ": " + buf);
            }
        }
        if (!d.last_start_line.empty()) {
            w.task = d.last_start_line;
            if (!w.launch_settings_pending) w.effective_config=effective_config_text(w);
            trace("worker " + std::to_string(w.index) + ": task " + w.task);
        }
        if (!w.stage2 && (d.handoff.bits || !d.last_start_line.empty()))
            update_local_handoff(w, d.handoff);
        if (!w.stage2) {
            if (d.stage1_replace) {
                w.stage1_execution = std::move(d.stage1);
                // Older CPU workers report the implementation but omit the bound.
                auto& execution=w.stage1_execution;
                if (execution.backend=="cpu" && !execution.details.count("B1")) {
                    const auto task=task_display(w.task);
                    if (!task.iterations() && !task.b1.empty()) execution.details.emplace("B1",task.b1);
                }
            } else if (d.stage1.valid()) {
                w.stage1_execution.backend = std::move(d.stage1.backend);
                for (const auto& [key,value]:d.stage1.details)
                    w.stage1_execution.details[key]=value;
            }
        }
        if(d.stage2.valid) {
            w.stage2_status=d.stage2;
            if(d.last_start_line.empty() && (d.stage2_task_started || w.task.empty())) {
                const auto cfg=ecmgui::preview_stage1(ecm_config::preview_entries(ini_.lines(),w.index,true));
                w.task=queue_task(w.worktodo,w.index,cfg.worktodo_priority,cfg.worktodo_skip);
            }
        }
        // "Resuming from checkpoint: 23.8% complete" / "Checkpoint loaded: … (23.8%)" tells
        // the GUI where the task already stands. That matters because the driver's redirected
        // progress lines are gated on the (restored) batch counter, so the first one after a
        // resume can be a long way off -- without this the bar sat empty and the panel said
        // "waiting for the first progress line" for the whole session (measured 2026-09-29).
        if (w.resume_pct < 0.0) {
            for (const std::string &ev : d.events) {
                double pct = 0.0;
                if (parse_resume_pct(ev, pct)) {
                    w.resume_pct = pct;
                    w.progress.pct = pct;          // the bar starts where the work is
                    w.progress.valid = false;      // but no speed/ETA numbers yet
                    char buf[128];
                    std::snprintf(buf, sizeof(buf), "progress seed=%.1f (from checkpoint)", pct);
                    trace("worker " + std::to_string(w.index) + ": " + buf);
                    break;
                }
            }
        }
        w.hits += static_cast<long long>(d.hits.size());
        w.tasks_done += d.tasks_done;
        if (d.tasks_done || !d.hits.empty())
            trace("worker " + std::to_string(w.index) + ": done=" + std::to_string(w.tasks_done) +
                  " hits=" + std::to_string(w.hits));
        for (const HitInfo &h : d.hits) {
            notify({WorkerNotice::Kind::Hit,w.index,h.factor,now});   // highlight the row for 5 s
        }
        w.events.insert(w.events.end(), d.events.begin(), d.events.end());
        w.raw.insert(w.raw.end(), d.raw.begin(), d.raw.end());
        // Prime95 handoff notices (docs/usage/GUI.md 18): keep the newest one per worker
        // plus a trace line, so a script can prove what the strip shows.
        for (const P95Notice &notice : d.p95) {
            w.p95 = notice;
            notify({WorkerNotice::Kind::P95,w.index,{},now});
            const char *lvl = notice.level == P95Notice::Level::Ok ? "ok"
                            : notice.level == P95Notice::Level::Warn ? "warn"
                            : notice.level == P95Notice::Level::Pending ? "pending" : "ready";
            trace("worker " + std::to_string(w.index) + ": p95 " + lvl + " worker=" +
                  std::to_string(notice.worker) + " added=" + std::to_string(notice.added) +
                  " pending=" + std::to_string(notice.pending_at_start + notice.lines) +
                  (notice.note.empty() ? "" : " note=" + notice.note) +
                  (notice.error.empty() ? "" : " error=" + notice.error));
        }
        // "No input number on stdin" means the worker exe never entered queue mode: it is
        // an ecm_cuda built before the D1/D2 changes, which treats `--worker N` as task
        // arguments. Say so once (status line + trace) instead of letting the user watch
        // the worker restart until the breaker trips.
        if (d.old_driver && !w.old_driver) {
            w.old_driver = true;
            notify({WorkerNotice::Kind::OldDriver,w.index,kOldDriverHint,now});
            trace("worker " + std::to_string(w.index) + ": DIAGNOSIS: " + std::string(kOldDriverHint));
        }
        // Keep the panes bounded (the supervisor already caps the pipe buffer).
        if (w.events.size() > 4000) {
            w.events.erase(w.events.begin(),
                           w.events.begin() + static_cast<std::ptrdiff_t>(w.events.size() - 4000));
        }
        if (w.raw.size() > 4000) {
            w.raw.erase(w.raw.begin(),
                        w.raw.begin() + static_cast<std::ptrdiff_t>(w.raw.size() - 4000));
        }
        if (w.proc->state() != before) {
            trace("worker " + std::to_string(w.index) + ": state " +
                  state_name(w.proc->state()) +
                  (w.proc->state_text().empty() ? "" : " (" + w.proc->state_text() + ")"));
        }
        if (w.proc->restarts() != restarts_before) {
            trace("worker " + std::to_string(w.index) + ": restart #" +
                  std::to_string(w.proc->restarts()));
        }
        if(before!=WorkerRunState::QueueEmpty && w.proc->state()==WorkerRunState::QueueEmpty &&
           !w.stop_requested && exit_phase_==ExitPhase::Idle && !quit_requested_) {
            if(!sync_launch(false))continue;
            const auto cfg=ecmgui::preview_stage1(ecm_config::preview_entries(ini_.lines(),w.index,true));
            const auto next=queue_task(w.worktodo,w.index,cfg.worktodo_priority,cfg.worktodo_skip);
            const bool pull=next.empty() && !w.stage2 &&
                ecm_balance::may_pull(ini_.lines(),ini_path_,w.worktodo,w.index,cfg.worktodo_skip);
            if(pull || (!next.empty() && (ecm_queue::task_stage(next) == WorktodoStage::Stage2)!=w.stage2)) {
                refresh_worker_for_queue(w);
                std::string err;
                if(w.proc->start(err)) {
                    refresh_stage1_handoffs();
                    w.stage1_handoff.use_reported_worker=true;
                    trace("worker "+std::to_string(w.index)+": dispatched pid="+
                          std::to_string(w.proc->pid())+" cmd="+w.proc->command_line());
                }
                else notify({WorkerNotice::Kind::Error,w.index,"worker "+std::to_string(w.index)+": "+err,now});
            }
        }
    }
    if(worker_exited && exit_phase_==ExitPhase::Idle && !quit_requested_)refresh_stage1_handoffs();
    autostart_done_ = true;
}
std::string WorkerController::effective_config_text(const WorkerView& worker) const {
    const int worker_index=worker.index;
    const auto section="workers."+std::to_string(worker_index);
    std::ostringstream out;
    out<<"next task = "<<(worker.stage2?"ECMSTAGE2":task_display(worker.task).prp?"PRP":task_display(worker.task).pm1?"Pminus1":"ECMSTAGE1")<<"\n"
       <<"exe = "<<worker.exe<<"\n";
    std::set<std::string> keys;
    for(const auto &binding:ecm_config::stage1_bindings)keys.insert(binding.key);
    for(const auto &binding:ecm_config::stage2_bindings)keys.insert(binding.key);
    const auto entries=ecm_config::preview_entries(ini_.lines(),worker_index,true);
    for(const auto &entry:entries)if(keys.count(entry.first)) {
        bool overridden=false;
        for(const auto &line:ini_.lines())if(line.kind==ecm_config::TomlFile::Line::Kind::KeyValue &&
            line.worker_scope==worker_index && ecm_config::lower(line.key)==entry.first)overridden=true;
        out<<entry.first<<" = "<<entry.second<<(overridden?"   ["+section+"]":"   [global]")<<"\n";
    }
    return out.str();
}
std::string WorkerController::worker_dir(int worker_index) const {
    if(worker_index>0)for(const auto &w:workers_)if(w.index==worker_index)return w.working_dir;
    const auto directory=path_dir(resolve_stage1_exe());
    return directory.empty()?exe_dir():directory;
}
bool WorkerController::request_close() {
    // Called from WM_CLOSE and from File -> Quit (main_win32.cpp). Returns true when the
    // window may close NOW.
    int running = 0;
    for (const WorkerView &w : workers_) {
        if (w.proc != nullptr && w.proc->running()) ++running;
    }
    if (running == 0) {
        quit_requested_ = true;
        return true;
    }
    if (exit_confirm_ == "kill") {
        // Explicit opt-out ([gui] exit_confirm = kill): terminate immediately.
        trace("exit: " + std::to_string(running) + " worker(s) running, exit_confirm=kill");
        stop_all_quietly();
        quit_requested_ = true;
        return true;
    }
    if (exit_confirm_ == "stop") {
        // Scripted/unattended: no modal, but still checkpoint before terminating.
        trace("exit: " + std::to_string(running) + " worker(s) running, exit_confirm=stop");
        begin_graceful_exit();
        return false;                       // the modal-free stopping phase is drawn below
    }
    // ask (default): open the confirmation modal; the window stays open.
    if (exit_phase_ == ExitPhase::Idle) {
        exit_phase_ = ExitPhase::Confirm;
        trace("exit: confirmation requested (" + std::to_string(running) + " worker(s) running)");
    }
    return false;
}
void WorkerController::request_stop(int worker_index) {
    for (WorkerView &w : workers_) {
        if (w.index != worker_index) continue;
        refresh_stage1_handoffs();
        request_stop(w);
        return;
    }
}
void WorkerController::request_stop(WorkerView &w) {
    if (w.proc == nullptr || w.stop_requested) return;
    if(!w.proc->running()) {if(w.proc->state()==WorkerRunState::Restarting)w.proc->stop();return;}
    w.stop_requested = true;
    w.ckpt_seen = false;
    w.ckpt_baseline = w.stage2?0:newest_checkpoint_mtime(worker_dir(w.index), nullptr);
    w.stop_deadline_ms = mono_ms() + graceful_stop_ms_;
    w.proc->request_checkpoint_stop();
    trace("worker " + std::to_string(w.index) +
          (w.stage2?": stop requested (finishing current Stage2 curve, max ":": stop requested (waiting for a checkpoint, max ") +
          std::to_string(graceful_stop_ms_ / 1000) + " s)");
}
void WorkerController::begin_graceful_exit() {
    if (exit_phase_ == ExitPhase::Stopping || quit_requested_) return;
    exit_phase_ = ExitPhase::Stopping;
    exit_deadline_ms_ = mono_ms() + graceful_stop_ms_;
    for (WorkerView &w : workers_) {
        if (!w.proc) continue;
        // A backoff has no live process, but poll() can launch it again.
        if (!w.proc->running()) {
            if (w.proc->state() == WorkerRunState::Restarting) w.proc->stop();
            continue;
        }
        // Closing during an existing safe stop must not restart its timeout.
        if (w.stop_requested) continue;
        w.stop_requested = true;
        w.ckpt_seen = false;
        w.stop_deadline_ms = exit_deadline_ms_;
        w.proc->request_checkpoint_stop();
        trace("worker " + std::to_string(w.index) +
              (w.stage2?": graceful stop requested (finishing current Stage2 curve, max ":": graceful stop requested (waiting for a checkpoint, max ") +
              std::to_string(graceful_stop_ms_ / 1000) + " s)");
    }
}
void WorkerController::tick_graceful_stops(unsigned long long now) {
    for (WorkerView &w : workers_) {
        if (w.proc == nullptr || !w.stop_requested) continue;
        if (!w.proc->running()) {
            // It exited on its own (finished its queue, or the driver honours a stop
            // request) -- nothing left to wait for.
            w.stop_requested = false;
            continue;
        }
        // Checkpoint discovery is informational only. Avoid repeated directory
        // scans on the exit path, where only process completion matters.
        if (exit_phase_ != ExitPhase::Stopping && !w.stage2 && !w.ckpt_seen) {
            std::string name;
            const long long m = newest_checkpoint_mtime(worker_dir(w.index), &name);
            if (m != 0 && m > w.ckpt_baseline) {
                w.ckpt_seen = true;
                trace("worker " + std::to_string(w.index) + ": checkpoint file updated (" + name +
                      "); waiting for worker exit");
            }
        }
        // The child exits after writing its checkpoint. Never terminate it merely
        // because a file appeared: rotation can publish a backup before the new
        // primary is committed, and another worker may share this directory.
        if (now >= w.stop_deadline_ms) {
            char buf[160];
            std::snprintf(buf, sizeof(buf), "worker %d: stop timeout; terminating worker",
                          w.index);
            trace(buf);
            w.proc->stop();
            w.stop_requested = false;
            w.ckpt_seen = false;
        }
    }
    if (exit_phase_ != ExitPhase::Stopping) return;
    // All workers done? Then the window may close.
    bool any_running = false;
    for (const WorkerView &w : workers_) {
        if (w.proc != nullptr && (w.proc->running() || w.stop_requested)) any_running = true;
    }
    if (!any_running) {
        trace("exit: all workers stopped, closing");
        exit_phase_ = ExitPhase::Idle;
        quit_requested_ = true;
    } else if (now >= exit_deadline_ms_) {
        // Deadline reached: the remaining workers never checkpointed. Terminate them (the
        // modal tells the user this is happening) instead of hanging forever.
        trace("exit: deadline reached, terminating without a fresh checkpoint");
        stop_all_quietly();
        for (WorkerView &w : workers_) w.stop_requested = false;
        exit_phase_ = ExitPhase::Idle;
        quit_requested_ = true;
    }
}
}
