#include "worker_proc.h"
#include "task_display.h"
#include "ecm/platform/calendar_time.h"

#include <cstdio>
#include <algorithm>
#include <cstdint>
#include <cstring>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

namespace ecmgui {

std::optional<unsigned long long> WorkerProc::working_set_bytes() const {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS sample{};
    sample.cb = sizeof(sample);
    if (running_ && process_ && GetProcessMemoryInfo(static_cast<HANDLE>(process_), &sample, sample.cb))
        return sample.WorkingSetSize;
#endif
    return std::nullopt;
}

unsigned long long mono_ms() {
#ifdef _WIN32
    return static_cast<unsigned long long>(GetTickCount64());
#else
    return 0;
#endif
}

namespace {

std::string task_timestamp(const ParsedLine& line, std::time_t received) {
    if (!line.timestamp.empty()) return line.timestamp;
    // Some workers emit plain START/task_done records. Only manager history
    // needs a fallback, so progress lines never incur calendar formatting.
    std::tm local{};
    char stamp[20];
    if (!ecm_platform::local_time(received, local) ||
        std::strftime(stamp, sizeof stamp, "%Y-%m-%d %H:%M:%S", &local) != 19) return {};
    return stamp;
}

#ifdef _WIN32
DWORD priority_class_from_name(const std::string &name) {
    std::string n;
    for (char c : name) n.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (n == "idle") return IDLE_PRIORITY_CLASS;
    if (n == "high") return HIGH_PRIORITY_CLASS;
    if (n == "above_normal" || n == "abovenormal") return ABOVE_NORMAL_PRIORITY_CLASS;
    if (n == "normal") return NORMAL_PRIORITY_CLASS;
    return BELOW_NORMAL_PRIORITY_CLASS;      // default: stay out of the UI's way
}

// Quotes one argument for CreateProcessW's command line (the child parses it with
// the standard rules; paths here routinely contain spaces).
std::wstring widen(const std::string &s) {
    if (s.empty()) return std::wstring();
    const int need = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()),
                                         nullptr, 0);
    std::wstring out(static_cast<std::size_t>(need), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), &out[0], need);
    return out;
}

void append_quoted(std::wstring &cmd, const std::wstring &arg, bool first) {
    if (!first) cmd.push_back(L' ');
    const bool need_quotes = arg.empty() || arg.find_first_of(L" \t\"") != std::wstring::npos;
    if (!need_quotes) {
        cmd += arg;
        return;
    }
    cmd.push_back(L'"');
    std::size_t backslashes = 0;
    for (wchar_t c : arg) {
        if (c == L'\\') {
            ++backslashes;
            continue;
        }
        cmd.append(c == L'"' ? 2 * backslashes + 1 : backslashes, L'\\');
        backslashes = 0;
        cmd.push_back(c);
    }
    cmd.append(2 * backslashes, L'\\');
    cmd.push_back(L'"');
}

std::string narrow(const std::wstring &s) {
    if (s.empty()) return std::string();
    const int need = WideCharToMultiByte(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()),
                                         nullptr, 0, nullptr, nullptr);
    std::string out(static_cast<std::size_t>(need), '\0');
    WideCharToMultiByte(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), &out[0], need,
                        nullptr, nullptr);
    return out;
}
#endif

} // namespace

WorkerProc::WorkerProc() {
#ifdef _WIN32
    // One job per worker: KILL_ON_JOB_CLOSE ties the whole child tree (and any
    // grandchildren, e.g. a stage-2 helper) to this process's lifetime.
    HANDLE job = CreateJobObjectW(nullptr, nullptr);
    if (job != nullptr) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info, sizeof(info));
        job_ = job;
    }
#endif
}

WorkerProc::~WorkerProc() {
    stop();
    if (reader_.joinable()) reader_.join();
    if (job_ != nullptr) {
#ifdef _WIN32
        CloseHandle(static_cast<HANDLE>(job_));
#endif
        job_ = nullptr;
    }
}

void WorkerProc::configure(const WorkerSpawn &spawn, const WorkerLimits &limits) {
    spawn_ = spawn;
    limits_ = limits;
}

std::string WorkerProc::command_line() const {
    std::string cmd = spawn_.exe;
    if (spawn_.stage_cli) cmd += spawn_.stage2 ? " stage2" : " stage1";
    if (!spawn_.ini.empty()) {
        cmd += " --config " + spawn_.ini;
    }
    cmd += " --worker " + std::to_string(spawn_.worker_index);
    for (const std::string &a : spawn_.extra_args) {
        cmd += " " + a;
    }
    return cmd;
}

bool WorkerProc::start(std::string &err, WorkerStart origin) {
    err.clear();
    if (running_) return true;
    if (breaker_tripped_ && origin == WorkerStart::Automatic) {
        err = "breaker tripped";
        return false;
    }
#ifdef _WIN32
    if (!spawn_locked(err)) {
        want_running_ = false;
        state_ = WorkerRunState::Error;
        state_text_ = err;
        return false;
    }
    if (origin == WorkerStart::Manual) {
        breaker_tripped_ = false;
        crash_times_ms_.clear();
        restart_at_ms_ = 0;
        restarts_ = 0;
    }
    want_running_ = true;
    state_ = WorkerRunState::Running;
    state_text_.clear();
    return true;
#else
    err = "worker processes are Windows-only for now";
    return false;
#endif
}

#ifdef _WIN32
bool WorkerProc::spawn_locked(std::string &err) {
    if (!spawn_.argument_error.empty()) {
        err = spawn_.argument_error;
        return false;
    }
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) {
        err = "CreatePipe failed";
        return false;
    }
    // The read end must not be inherited by the child, or the pipe never closes.
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdOutput = wr;      // stdout and stderr SHARE one write end: the reader
    si.hStdError = wr;       // thread then sees the driver's real write order.
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                             OPEN_EXISTING, 0, nullptr);
    si.hStdInput = nul;

    std::wstring cmd;
    append_quoted(cmd, widen(spawn_.exe), true);
    if (spawn_.stage_cli) append_quoted(cmd, spawn_.stage2 ? L"stage2" : L"stage1", false);
    if (!spawn_.ini.empty()) {
        append_quoted(cmd, spawn_.stage2?L"--config":L"--config", false);
        append_quoted(cmd, widen(spawn_.ini), false);
    }
    append_quoted(cmd, L"--worker", false);
    append_quoted(cmd, widen(std::to_string(spawn_.worker_index)), false);
    for (const std::string &a : spawn_.extra_args) {
        append_quoted(cmd, widen(a), false);
    }
    HANDLE stop_event = CreateEventW(&sa, TRUE, FALSE, nullptr);
    if (stop_event == nullptr) {
        CloseHandle(rd);
        CloseHandle(wr);
        if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
        err = "CreateEventW failed (" + std::to_string(GetLastError()) + ")";
        return false;
    }
    append_quoted(cmd, spawn_.stage2?L"--stage2-stop-handle":L"--stage1-stop-handle", false);
    append_quoted(cmd, std::to_wstring(reinterpret_cast<uintptr_t>(stop_event)), false);
    std::vector<wchar_t> mutable_cmd(cmd.begin(), cmd.end());
    mutable_cmd.push_back(L'\0');

    const std::wstring cwd = widen(spawn_.working_dir);
    PROCESS_INFORMATION pi{};
    const DWORD flags = CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT |
                        CREATE_SUSPENDED;   // assign to the job before it can run
    const BOOL ok = CreateProcessW(nullptr, mutable_cmd.data(), nullptr, nullptr, TRUE, flags,
                                   nullptr, cwd.empty() ? nullptr : cwd.c_str(), &si, &pi);
    const DWORD spawn_error = ok ? ERROR_SUCCESS : GetLastError();
    CloseHandle(wr);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) {
        CloseHandle(rd);
        CloseHandle(stop_event);
        err = "CreateProcessW failed (" + std::to_string(spawn_error) + "): " + spawn_.exe;
        return false;
    }

    if (job_ != nullptr) {
        if (!AssignProcessToJobObject(static_cast<HANDLE>(job_), pi.hProcess)) {
            // Not fatal (a parent job may already own us), but say so.
            std::fprintf(stderr, "ecm_gui: AssignProcessToJobObject failed (%lu)\n",
                         GetLastError());
            // stop() must target this process if the job does not own it.
            CloseHandle(static_cast<HANDLE>(job_));
            job_ = nullptr;
        }
    }
    SetPriorityClass(pi.hProcess, priority_class_from_name(spawn_.priority));

    close_handles();
    process_ = pi.hProcess;
    thread_ = pi.hThread;
    pid_ = pi.dwProcessId;
    pipe_read_ = rd;
    stop_event_ = stop_event;
    running_ = true;
    saw_queue_done_ = false;
    diagnostic_.clear();
    input_block_ = false;
    completed_tasks_=0;
    task_label_.clear();
    start_reported_=false;
    task_factors_.clear();
    stage2_status_=Stage2Status{};
    stage1_ntt_status_={};
    batch_selection_.clear();
    reader_stop_ = false;
    reader_ = std::thread(&WorkerProc::reader_main, this);
    ResumeThread(pi.hThread);
    return true;
}
#endif

void WorkerProc::close_handles() {
#ifdef _WIN32
    if (thread_ != nullptr) { CloseHandle(static_cast<HANDLE>(thread_)); thread_ = nullptr; }
    if (process_ != nullptr) { CloseHandle(static_cast<HANDLE>(process_)); process_ = nullptr; }
    if (pipe_read_ != nullptr) { CloseHandle(static_cast<HANDLE>(pipe_read_)); pipe_read_ = nullptr; }
    if (stop_event_ != nullptr) { CloseHandle(static_cast<HANDLE>(stop_event_)); stop_event_ = nullptr; }
#endif
}

void WorkerProc::reader_main() {
#ifdef _WIN32
    HANDLE rd = static_cast<HANDLE>(pipe_read_);
    if (rd == nullptr) return;
    LineSplitter splitter;
    char buf[4096];
    DWORD got = 0;
    // EOF is not a process-lifetime signal. A helper may still own a copy
    // of stdout after the worker exits. Only this thread consumes the pipe.
    const HANDLE process = static_cast<HANDLE>(process_);
    bool draining = false;
    DWORD remaining = 0;
    while (!reader_stop_.load()) {
        if (!draining) {
            draining = WaitForSingleObject(process, 0) == WAIT_OBJECT_0;
            if (!PeekNamedPipe(rd, nullptr, 0, nullptr, &remaining, nullptr)) break;
            if (!remaining && !draining) {
                if (WaitForSingleObject(process, 25) == WAIT_FAILED) break;
                continue;
            }
        }
        // After exit, drain exactly the buffered tail, including the final
        // queue marker. Late writes by unrelated holders cannot extend it.
        if (!remaining) break;
        const DWORD chunk = (std::min)(remaining, static_cast<DWORD>(sizeof(buf)));
        if (!ReadFile(rd, buf, chunk, &got, nullptr) || got == 0) break;
        remaining -= got;
        splitter.push(buf, got);
        std::string line;
        std::vector<std::string> batch;
        while (splitter.next(line)) batch.push_back(line);
        if (!batch.empty()) {
            const auto received = std::time(nullptr);
            std::lock_guard<std::mutex> lk(mu_);
            for (std::string &l : batch) {
                lines_.push_back({std::move(l), received});
                while (lines_.size() > limits_.max_lines) lines_.pop_front();
            }
        }
    }
    if (splitter.pending()) {
        splitter.push("\n", 1);
        std::string tail;
        std::lock_guard<std::mutex> guard(mu_);
        while (splitter.next(tail)) lines_.push_back({std::move(tail), std::time(nullptr)});
    }
#endif
}

void WorkerProc::stop() {
#ifdef _WIN32
    if (!running_ && !want_running_) return;
    want_running_ = false;
    if (job_ != nullptr) {
        // Kills the child and any grandchildren it started.
        TerminateJobObject(static_cast<HANDLE>(job_), 0);
    } else if (process_ != nullptr) {
        TerminateProcess(static_cast<HANDLE>(process_), 0);
    }
    reader_stop_ = true;
    if (reader_.joinable()) reader_.join();
    close_handles();
    running_ = false;
    state_ = WorkerRunState::Stopped;
    state_text_.clear();
#endif
}

bool WorkerProc::request_checkpoint_stop() {
#ifdef _WIN32
    if (!running_ || stop_event_ == nullptr ||
        !SetEvent(static_cast<HANDLE>(stop_event_))) return false;
    want_running_ = false;
    return true;
#else
    return false;
#endif
}

std::size_t WorkerProc::pending_lines() const {
    std::lock_guard<std::mutex> lk(const_cast<std::mutex &>(mu_));
    return lines_.size();
}

void WorkerProc::drain(DrainedOutput &out) {
    std::deque<PendingLine> local;
    {
        std::lock_guard<std::mutex> lk(mu_);
        local.swap(lines_);
    }
    bool stage2_received=false;
    bool stage1_ntt_received=false;
    for (const auto& line : local) {
        // Both views are ANSI-free: the raw view keeps UNCLASSIFIED lines, not escape
        // codes (the driver writes colour into pipes; rendering escape sequences in a
        // GUI window is just noise). Events keep the timestamp, raw does not (the
        // timestamp column is drawn by the UI).
        const ParsedLine pl = parse_line(line.text);
        if (running_) remember_diagnostic(pl);
        // Preserve every task boundary in pipe order, even when one UI tick
        // drains several tasks. Progress and factor hits are not completions.
        const auto record_task = [&](const std::string& label, long long completed = 0) {
            out.task_events.push_back({spawn_.worker_index, task_timestamp(pl, line.received), label, completed});
        };
        if(!pl.start_line.empty() || pl.stage2.kind==Stage2Event::Kind::Plan)
            out.pm1_stage2.assign(1,Pm1Stage2Event{});
        if(pl.pm1_stage2.exponent){
            out.pm1_stage2.push_back(pl.pm1_stage2);
            if(pl.pm1_stage2.phase=="read" || pl.pm1_stage2.phase=="plan"){
                task_label_="P-1 Stage2 M"+std::to_string(pl.pm1_stage2.exponent);
                if(!start_reported_)record_task(task_label_);
                start_reported_=true;
            }
        }
        if (!pl.start_line.empty()) {
            const auto task = task_display(pl.start_line);
            task_label_ = task.prp ? task.prp_name() : task.pm1 ? "P-1" : spawn_.stage2 ? "ECM Stage2" : "ECM Stage1";
            if (!task.number.empty()) task_label_ += " " + task.number;
            record_task(task_label_);
            start_reported_ = true;
        } else if (pl.stage2.kind == Stage2Event::Kind::Plan && spawn_.stage2) {
            if (!start_reported_) {
                task_label_ = "ECM Stage2";
                record_task(task_label_);
            }
            start_reported_ = false;
        } else if (pl.progress.lane && pl.plain.rfind("iteration_lane:", 0) == 0 && !pl.progress.retired) {
            // START covers the first lane. Refills, including reuse of lane 1,
            // get their own start. Parallel tasks can finish out of order.
            if (!start_reported_ || pl.progress.lane != 1) {
                const auto& lane = pl.progress;
                std::string label = lane.pm1 ? "P-1" : lane.prp_cf ? "PRP-CF" : "PRP";
                if (lane.prp_dc) label += " DC";
                record_task(label + " M" + std::to_string(lane.proof_exponent));
            }
            start_reported_ = false;
            if (pl.progress.batch > 1) task_label_.clear();
        }
        if(!pl.start_line.empty() || pl.stage2.kind==Stage2Event::Kind::Plan) task_factors_.clear();
        if(pl.task_completed || (pl.queue_done && pl.tasks_processed>=0)) {
            const auto completed=pl.tasks_processed>=0?pl.tasks_processed:completed_tasks_+1;
            if (completed > completed_tasks_) {
                const auto delta = completed - completed_tasks_;
                record_task(delta == 1 ? task_label_ : "", delta);
                out.tasks_done += delta;
                completed_tasks_ = completed;
                task_label_.clear();
                start_reported_ = false;
            }
        }
        if(!pl.application_version.empty())out.application_version=pl.application_version;
        if(pl.cpu_layout && pl.cpu_layout->stage2==spawn_.stage2)out.cpu_layout=pl.cpu_layout;
        if (!spawn_.stage2) {
            if (!pl.start_line.empty()) {
                out.stage1 = {};
                out.stage1_replace = true;
                out.handoff = {};
                batch_selection_.clear();
                stage1_ntt_status_.start(task_display(pl.start_line).curves);
                out.stage1_ntt_curve_time_sample=false;
                stage1_ntt_received=true;out.stage1_task_started=true;out.last_progress={};
                out.iteration_events.clear();
            }
            if (pl.progress.batch>1 && pl.progress.proof_exponent)
                out.iteration_events.push_back(pl.progress);
            if (pl.plain.rfind("pm1_stage1_ntt:",0)==0 || pl.stage1.details.count("active") ||
                (pl.stage1.curve.empty() && (pl.stage1.details.count("owned_bytes") ||
                                             pl.stage1.details.count("fft_length")))) {
                for (const auto& [key,value]:pl.stage1.details)
                    out.stage1.details[key]=value;
                out.stage1.backend=pl.stage1.backend;
            } else if (pl.stage1.valid()) {
                out.stage1 = pl.stage1;
                if (pl.stage1.details.count("selection_policy")) {
                    batch_selection_.clear();
                    for (const auto& [key,value] : pl.stage1.details)
                        if (key.rfind("selection_",0)==0) batch_selection_[key]=value;
                } else if (pl.stage1.backend=="ntt" ||
                           (pl.stage1.details.count("algorithm") && pl.stage1.details.at("algorithm")=="param3")) {
                    out.stage1.details.insert(batch_selection_.begin(),batch_selection_.end());
                }
                out.stage1_replace = true;
            }
            if (pl.handoff.bits)
                out.handoff = pl.handoff;
            if(pl.stage1_ntt.kind!=Stage1NttEvent::Kind::None) {
                out.stage1_ntt_curve_time_sample |= stage1_ntt_status_.apply(pl.stage1_ntt,double(mono_ms())/1000.);
                stage1_ntt_received=true;out.last_progress=stage1_ntt_status_.progress();
                if(pl.kind!=LogKind::Progress)++out.progress_lines;
            }
        }
        if(pl.stage2.kind!=Stage2Event::Kind::None && spawn_.stage2) {
            stage2_status_.apply(pl.stage2);
            stage2_received=true;
            if(pl.stage2.kind==Stage2Event::Kind::Plan)out.stage2_task_started=true;
            out.last_progress=stage2_status_.progress();++out.progress_lines;
            if(pl.stage2.kind==Stage2Event::Kind::CurveDone)
                out.stage2_speed_samples.emplace_back(stage2_status_.last_curve_seconds,
                    stage2_status_.last_curve_seconds>0?out.last_progress.s_per_curve:0);
            for(const auto &factor:pl.stage2.factors) {
                if(task_factors_.insert(factor).second)
                    out.hits.push_back(stage2_status_.curve_for(pl.stage2.curve).factor_hit(factor));
            }
        }
        out.raw.push_back(pl.plain);
        if (pl.old_driver) out.old_driver = true;
        switch (pl.kind) {
            case LogKind::Progress:
                ++out.progress_lines;
                if(pl.progress.valid)out.last_progress = pl.progress;
                break;
            case LogKind::Event:
            case LogKind::Error:
            case LogKind::QueueDone:
                out.events.push_back(pl.text);       // timestamped, ANSI-free
                if (pl.queue_done) saw_queue_done_ = true;
                if (!pl.start_line.empty()) out.last_start_line = pl.start_line;
                if (!spawn_.stage2 && !pl.pm1_focus.empty()) out.last_start_line = pl.pm1_focus;
                if (!pl.hit.factor.empty() && (pl.hit.curve_model=="P-1"
                        ? pm1_hits_.insert(pl.hit.task_key + ' ' + pl.hit.factor).second
                        : task_factors_.insert(pl.hit.factor).second))
                    out.hits.push_back(pl.hit);
                if (pl.p95.valid) out.p95.push_back(pl.p95);
                break;
            case LogKind::Raw:
            default:
                break;                           // only in the raw view
        }
    }
    if(stage2_received)out.stage2=stage2_status_;
    if(stage1_ntt_received)out.stage1_ntt=stage1_ntt_status_;
}

// INPUT[config] can span multiple pipe reads and UI ticks.
void WorkerProc::remember_diagnostic(const ParsedLine& line) {
    const auto& text = line.plain;
    if (text.empty()) return;
    const bool input = text.compare(0, 6, "INPUT[") == 0;
    if (input || (!input_block_ && line.kind == LogKind::Error)) {
        diagnostic_.clear();
        input_block_ = input;
    } else if (!input_block_) return;
    if (diagnostic_.size() + text.size() + 1 > 16384) {
        diagnostic_ += "\n...";
        input_block_ = false;
        return;
    }
    if (!diagnostic_.empty()) diagnostic_ += '\n';
    diagnostic_ += text;
    if (text.compare(0, 9, "expected ") == 0) input_block_ = false;
}

void WorkerProc::reject_launch(const std::string& reason) {
    if(running_)return;
    want_running_=false;
    state_=WorkerRunState::Error;
    state_text_=reason;
}

void WorkerProc::poll(unsigned long long now_ms) {
#ifdef _WIN32
    if (running_) {
        // Has the process left? A zombie handle still answers WAIT_TIMEOUT until it
        // is really gone, so wait with a zero timeout.
        HANDLE p = static_cast<HANDLE>(process_);
        if (p != nullptr && WaitForSingleObject(p, 0) == WAIT_OBJECT_0) {
            DWORD code = 0;
            GetExitCodeProcess(p, &code);
            exit_code_ = code;
            // Finish reading the final result/queue marker before deciding the
            // state. A surviving descendant must not keep the output pipe open.
            if(job_!=nullptr)TerminateJobObject(static_cast<HANDLE>(job_),code);
            if (reader_.joinable()) reader_.join();
            reader_stop_ = true;
            // The final marker can still be in the pipe queue when exit arrives.
            {
                std::lock_guard<std::mutex> guard(mu_);
                for (const auto& line : lines_) {
                    const auto parsed = parse_line(line.text);
                    remember_diagnostic(parsed);
                    if (parsed.queue_done) saw_queue_done_ = true;
                }
            }
            close_handles();
            running_ = false;
            if (!want_running_) {
                state_ = WorkerRunState::Stopped;
                state_text_ = code == 0 ? "stopped" : "stopped; check worker log";
                return;
            }

            // "Queue empty" is the healthy end: the driver's queue manager ran out
            // of lines and exited 0 (it may also exit 0 after a hit, so the text
            // marker decides -- exit codes cannot tell a hit from a finished queue).
            const bool clean = (code == 0);
            if (clean || saw_queue_done_) {
                state_ = WorkerRunState::QueueEmpty;
                state_text_ = "queue done";
                return;
            }
            // Any other exit is treated as a crash: restart with a backoff, unless
            // the breaker has seen too many of them recently.
            crash_times_ms_.push_back(now_ms);
            const unsigned long long window = static_cast<unsigned long long>(limits_.breaker_window_s) * 1000ull;
            while (!crash_times_ms_.empty() && now_ms - crash_times_ms_.front() > window) {
                crash_times_ms_.erase(crash_times_ms_.begin());
            }
            if (static_cast<int>(crash_times_ms_.size()) >= limits_.breaker_crashes) {
                breaker_tripped_ = true;
                want_running_ = false;
                state_ = WorkerRunState::Error;
                char buf[160];
                std::snprintf(buf, sizeof(buf),
                              "crashed %d times in %d s - stopped (exit code %lu)",
                              static_cast<int>(crash_times_ms_.size()), limits_.breaker_window_s,
                              static_cast<unsigned long>(code));
                state_text_ = buf;
                if (!diagnostic_.empty()) state_text_ += "\n" + diagnostic_;
                return;
            }
            restart_at_ms_ = now_ms + static_cast<unsigned long long>(limits_.restart_delay_s) * 1000ull;
            state_ = WorkerRunState::Restarting;
            char buf[96];
            std::snprintf(buf, sizeof(buf), "exit code %lu; restart in %d s",
                          static_cast<unsigned long>(code), limits_.restart_delay_s);
            state_text_ = buf;
            if (!diagnostic_.empty()) state_text_ += "\n" + diagnostic_;
            return;
        }
    }

    if (restart_due(now_ms)) {
        ++restarts_;
        std::string err;
        if (!spawn_locked(err)) {
            state_ = WorkerRunState::Error;
            state_text_ = err;
            return;
        }
        state_ = WorkerRunState::Running;
        char buf[64];
        std::snprintf(buf, sizeof(buf), "restart #%d", restarts_);
        state_text_ = buf;
    }
#endif
}

} // namespace ecmgui
