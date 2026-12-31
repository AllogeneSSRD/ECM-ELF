#pragma once

// Worker process supervision (milestone M2, docs/usage/GUI.md).
//
// One worker == one `ecm_cuda.exe --config ecm.toml --worker N` process:
//   * CreateProcessW with CREATE_NO_WINDOW, never through cmd.exe;
//   * stdout AND stderr point at the SAME pipe write end, so one reader thread
//     sees the real write order (no cross-pipe reordering);
//   * the child runs inside a Job object with KILL_ON_JOB_CLOSE: closing the GUI
//     (or crashing) never leaves an orphan holding the GPU;
//   * priority class from [GUI] priority=;
//   * non-"queue empty" exit -> restart after 5 s; 3 crashes inside 5 minutes ->
//     breaker trips, the worker stops and is flagged red.
//
// Threading: start()/stop()/poll() are called from the UI thread; the pipe reader
// runs on its own thread and hands complete lines to an internal queue guarded by
// a mutex. poll() never blocks.

#include "log_parse.h"
#include "platform.h"

#include <atomic>
#include <ctime>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <set>

namespace ecmgui {

struct WorkerLimits {
    int restart_delay_s = 5;         // wait before restarting a crashed worker
    int breaker_crashes = 3;         // this many crashes ...
    int breaker_window_s = 300;      // ... inside this window trips the breaker
    std::size_t max_lines = 4000;    // ring buffer per worker (raw + events)
};

class WorkerProc {
public:
    WorkerProc();
    ~WorkerProc();

    WorkerProc(const WorkerProc &) = delete;
    WorkerProc &operator=(const WorkerProc &) = delete;

    void configure(const WorkerSpawn &spawn, const WorkerLimits &limits);

    // A successful manual start begins a new retry budget.
    bool start(std::string &err, WorkerStart origin = WorkerStart::Automatic);
    // Terminates the whole job (children included). Safe to call when stopped.
    void stop();
    // Stage1 saves at its next safe boundary; Stage2 finishes the current curve.
    bool request_checkpoint_stop();
    // Autostart helper: start when the config says so and the worker is stopped.
    void set_autostart(bool on) { autostart_ = on; }
    bool autostart() const { return autostart_; }

    // UI-thread tick: drains captured output and applies the restart/breaker rules.
    // `now_ms` is a monotonic millisecond clock supplied by the caller.
    void poll(unsigned long long now_ms);
    bool restart_due(unsigned long long now) const {
        return want_running_ && !running_ && !breaker_tripped_ &&
               state_==WorkerRunState::Restarting && now>=restart_at_ms_;
    }
    void reject_launch(const std::string& reason);

    WorkerRunState state() const { return state_; }
    const std::string &state_text() const { return state_text_; }
    unsigned long exit_code() const { return exit_code_; }
    int restarts() const { return restarts_; }
    bool breaker_tripped() const { return breaker_tripped_; }
    unsigned long pid() const { return pid_; }
    bool running() const { return running_; }
    // Owner thread only. Resident host pages, not GPU allocation or a peak.
    std::optional<unsigned long long> working_set_bytes() const;

    // Output: moves the newly captured lines into the two views and reports what the
    // UI needs from them (last progress values, current task line, hit count).
    struct DrainedOutput {
        std::vector<std::string> events;   // event layer (timestamped, ANSI-free)
        std::vector<std::string> raw;      // unclassified lines, ANSI-free
        std::vector<TaskLogEntry> task_events;
        long long progress_lines = 0;
        long long tasks_done = 0;          // Newly confirmed queue rows, excluding queue-summary duplicates.
        ProgressInfo last_progress;
        std::vector<ProgressInfo> iteration_events;
        std::string last_start_line;       // newest START or P-1 pipeline focus
        std::string application_version;    // version reported by the running executable
        std::vector<HitInfo> hits;         // New distinct factors within the current task.
        // Every `p95_add:` notice seen in this batch (Prime95 handoff, docs 13).
        std::vector<P95Notice> p95;
        // The worker printed "No input number on stdin": its executable predates the
        // --worker support (D1/D2) and never entered queue mode. See kOldDriverHint.
        bool old_driver = false;
        Stage1Execution stage1;
        bool stage1_replace = false; // A task start or full execution record supersedes prior metadata.
        Stage1HandoffStatus handoff;
        Stage1NttStatus stage1_ntt;
        bool stage1_ntt_curve_time_sample=false;
        bool stage1_task_started=false;
        Stage2Status stage2;
        std::vector<Pm1Stage2Event> pm1_stage2;
        std::optional<CpuThreadLayout> cpu_layout;
        std::vector<std::pair<double,double>> stage2_speed_samples; // v2 queue speed, legacy mean
        bool stage2_task_started=false;
    };
    void drain(DrainedOutput &out);
    std::size_t pending_lines() const;

    const WorkerSpawn &spawn() const { return spawn_; }

    // Test/introspection hook: the command line that would be run.
    std::string command_line() const;

private:
    void reader_main();
    bool spawn_locked(std::string &err);
    void close_handles();

    WorkerSpawn spawn_;
    WorkerLimits limits_;

    std::thread reader_;
    std::mutex mu_;
    struct PendingLine {
        std::string text;
        std::time_t received;
    };
    std::deque<PendingLine> lines_;      // complete lines waiting for the UI
    std::atomic<bool> reader_stop_{false};
    std::atomic<bool> running_{false};

    void *job_ = nullptr;                // HANDLE
    void *process_ = nullptr;            // HANDLE
    void *thread_ = nullptr;             // HANDLE
    void *pipe_read_ = nullptr;          // HANDLE
    void *pipe_write_ = nullptr;         // HANDLE
    void *stop_event_ = nullptr;          // inherited manual-reset event
    unsigned long pid_ = 0;

    WorkerRunState state_ = WorkerRunState::Stopped;
    std::string state_text_;
    std::string diagnostic_;
    bool input_block_ = false;
    void remember_diagnostic(const ParsedLine& line);
    unsigned long exit_code_ = 0;
    int restarts_ = 0;
    bool breaker_tripped_ = false;
    bool autostart_ = false;
    bool want_running_ = false;
    bool saw_queue_done_ = false;
    long long completed_tasks_=0;
    std::string task_label_;
    bool start_reported_=false;
    std::set<std::string> task_factors_;
    std::set<std::string> pm1_hits_;
    Stage2Status stage2_status_;
    Stage1NttStatus stage1_ntt_status_;
    std::map<std::string,std::string> batch_selection_;
    unsigned long long restart_at_ms_ = 0;
    std::vector<unsigned long long> crash_times_ms_;
};

// Monotonic milliseconds (GetTickCount64 on Windows).
unsigned long long mono_ms();

} // namespace ecmgui
