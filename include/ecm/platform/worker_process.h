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
    const BOOL installed_ = SetConsoleCtrlHandler(awaiting_worker, TRUE);

public:
    ~ParentConsoleHandler() {
        if (installed_) SetConsoleCtrlHandler(awaiting_worker, FALSE);
    }
};
}

inline int run_sibling_worker(const std::filesystem::path& executable, std::wstring command,
                              bool supervise = false) {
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
    const worker_process_detail::ParentConsoleHandler console;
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

    DWORD code = 2;
    if (WaitForSingleObject(worker.get(), INFINITE) != WAIT_OBJECT_0 || !GetExitCodeProcess(worker.get(), &code))
        throw failure("Cannot obtain worker exit status for", GetLastError());
    return static_cast<int>(code);
}
}
#endif
