#pragma once

#include "pause_schedule.h"
#include "file_stamp.h"
#include "results.h"
#include "worker_controller.h"
#include "io/files.h"
#include "io/toml_file.h"
#include <windows.h>
#include <map>
#include <set>

namespace ecmgui {
// Owned by a single GUI thread. No window, listener or UI preferences are
// needed to read a workflow and run its workers. Each instance owns its leases.
class Workflow {
public:
    Workflow() : controller(config) {}
    Workflow(const Workflow&) = delete;
    Workflow& operator=(const Workflow&) = delete;
    virtual ~Workflow();

    struct Prepared {
        std::string path;
        FileStamp stamp;
        ecm_config::TomlFile file;
        WorkerSettings settings;
        ResultStore results;
        std::vector<std::string> pause_rows;
        PauseSchedule schedule;
        PauseScheduleError schedule_error;
    };
    Prepared prepare_workflow(const std::string& input) const;
    void activate_workflow(Prepared prepared, bool autostart);
    bool refresh_workflow();
    bool save_worker_web_token(std::string& token,std::string& error);

    bool start(int index,WorkerStart origin=WorkerStart::Manual);
    void start_all();
    void stop_all();
    void stop_worker(int index);
    void set_task_watch(bool enabled);
    bool task_watch_enabled() const { return task_watch_enabled_; }
    void poll_task_watch(unsigned long long now);
    void tick_workflow(const SYSTEMTIME& local_time);
    void shutdown_workers() noexcept;
    int running_count() const;
    bool paused(int index) const { return scheduled_paused_.count(index)!=0; }
    bool schedule_valid() const { return pause_schedule_error_.group==PauseScheduleError::None; }
    bool active() const { return ready && controller.exit_phase()==WorkerController::ExitPhase::Idle; }

    ecm_config::TomlFile config;
    WorkerController controller;
    ResultStore results;
    FileStamp config_stamp;
    std::string status, config_path;
    int workflow_worker_count = 0;
    bool autostart_pending = false, ready = false;

protected:
    enum class Event { Started, StartFailed, StartAllError, Stopped, StoppedAll, WatchChanged,
                       PauseError, PauseBlocked, PauseStarted, PauseEnded, DiskChanged };
    virtual void workflow_event(Event, int = 0) {}
    static WorkerSettings worker_settings(const ecm_config::TomlFile& file,const std::string& path);
    // Returns false for an unchanged file. A failed or unstable read throws.
    bool read_changed_workflow(ecm_config::TomlFile& disk, FileStamp& stamp);
    bool owns_worker_queues() const { return !leases_.empty(); }
    void adopt_workflow(ecm_config::TomlFile disk);
    void install_pause_schedule(PauseSchedule schedule, PauseScheduleError error, const std::vector<std::string>& rows);
    void update_pause_schedule(const SYSTEMTIME& local_time);
    std::string workflow_source_;
    PauseScheduleError pause_schedule_error_;
    std::string pause_schedule_draft_;
    std::set<int> scheduled_paused_;
private:
    void resume_scheduled_workers();
    std::map<int,std::unique_ptr<ecm_queue::OwnerLease>> leases_;
    bool task_watch_enabled_=false;
    unsigned long long task_watch_next_poll_=0,task_watch_next_scan_=0;
    std::map<std::string,std::pair<std::filesystem::file_time_type,std::uintmax_t>> task_watch_files_;
    std::set<int> task_watch_paused_workers_;
    PauseSchedule pause_schedule_;
    int last_pause_minute_=-1;
    unsigned long long next_pause_application_poll_=0;
    std::vector<std::wstring> pause_application_paths_;
    std::set<int> scheduled_resume_, scheduled_autostart_;
};
} // namespace ecmgui
