#pragma once

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

namespace ecm_platform {
namespace worker_process_detail {
inline BOOL WINAPI awaiting_worker(DWORD event) {
    return event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT;
}

class ParentConsoleHandler {
    const BOOL installed_;

public:
    explicit ParentConsoleHandler(bool ignore_stop) :
        installed_(ignore_stop && SetConsoleCtrlHandler(awaiting_worker, TRUE)) {}

    ~ParentConsoleHandler() {
        if (installed_) SetConsoleCtrlHandler(awaiting_worker, FALSE);
    }
};
}

inline int run_sibling_worker(const std::filesystem::path& executable, std::wstring command,
                              bool supervise = false, bool (*stop_requested)() = nullptr) {
    using Handle = std::unique_ptr<void, decltype(&CloseHandle)>;
    const auto failure = [&](const char* operation, DWORD error) {
        return std::runtime_error(std::string(operation) + " " + executable.u8string() +
                                  ": " + std::to_string(error));
    };

    Handle job(nullptr, CloseHandle);
    if (supervise) {
        job.reset(CreateJobObjectW(nullptr, nullptr));
        if (!job) throw failure("Cannot create job for worker", GetLastError());
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!SetInformationJobObject(job.get(), JobObjectExtendedLimitInformation, &limits, sizeof(limits)))
            throw failure("Cannot configure job for worker", GetLastError());
    }

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESTDHANDLES;
    startup.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    startup.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    startup.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    PROCESS_INFORMATION process{};
    // The same console delivers Ctrl+C to the worker. Only the waiting parent
    // handles the event here. Keep the caller's job and inheritable stop handle.
    const worker_process_detail::ParentConsoleHandler console(!stop_requested);
    const DWORD flags = supervise ? CREATE_SUSPENDED : 0;
    if (!CreateProcessW(executable.c_str(), command.data(), nullptr, nullptr, TRUE, flags, nullptr,
                        nullptr, &startup, &process))
        throw failure(supervise ? "Cannot start worker" : "Cannot start GPU worker", GetLastError());

    Handle worker(process.hProcess, CloseHandle);
    Handle thread(process.hThread, CloseHandle);
    if (supervise) {
        if (!AssignProcessToJobObject(job.get(), worker.get())) {
            const auto error = GetLastError();
            TerminateProcess(worker.get(), 2);
            throw failure("Cannot assign job to worker", error);
        }
        if (ResumeThread(thread.get()) == static_cast<DWORD>(-1))
            throw failure("Cannot resume worker", GetLastError());
    }
    thread.reset();

    DWORD wait;
    do {
        if (stop_requested && stop_requested()) {
            const BOOL terminated = job ? TerminateJobObject(job.get(), 130) : TerminateProcess(worker.get(), 130);
            if (!terminated && WaitForSingleObject(worker.get(), 0) != WAIT_OBJECT_0)
                throw failure("Cannot stop worker", GetLastError());
            if (WaitForSingleObject(worker.get(), INFINITE) != WAIT_OBJECT_0)
                throw failure("Cannot wait for stopped worker", GetLastError());
            return 130;
        }
        wait = WaitForSingleObject(worker.get(), stop_requested ? 50 : INFINITE);
    } while (wait == WAIT_TIMEOUT);
    DWORD code = 2;
    if (wait != WAIT_OBJECT_0 || !GetExitCodeProcess(worker.get(), &code))
        throw failure("Cannot obtain worker exit status for", GetLastError());
    return static_cast<int>(code);
}
}
#endif
