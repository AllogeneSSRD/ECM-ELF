#pragma once

#include "ecm/platform/worker_process.h"
#include <filesystem>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <memory>
#include <shellapi.h>
#else
#include <cerrno>
#include <system_error>
#include <unistd.h>
#endif

namespace ecm_cli {
inline std::filesystem::path executable_directory() {
#ifdef _WIN32
    std::wstring image(32768, L'\0');
    const DWORD length = GetModuleFileNameW(nullptr, image.data(), static_cast<DWORD>(image.size()));
    if (!length || length >= image.size())
        throw std::runtime_error("Cannot locate the ECM executable");
    image.resize(length);
    return std::filesystem::path(image).parent_path();
#else
    return std::filesystem::read_symlink("/proc/self/exe").parent_path();
#endif
}

#ifdef _WIN32
inline void append_argument(std::wstring& command, std::wstring_view argument) {
    if (!command.empty()) command += L' ';
    command += L'"';
    size_t backslashes = 0;
    for (wchar_t ch : argument) {
        if (ch == L'\\') {
            ++backslashes;
            continue;
        }
        command.append(ch == L'"' ? backslashes * 2 + 1 : backslashes, L'\\');
        command += ch;
        backslashes = 0;
    }
    command.append(backslashes * 2, L'\\');
    command += L'"';
}

// Use the wide arguments for the child even if the current main() uses the ANSI
// runtime argv. Keeping argv[0] also supports dispatch to an older Stage1 peer.
inline std::wstring command_without_stage(std::wstring_view executable = {}) {
    int count = 0;
    std::unique_ptr<wchar_t*, decltype(&LocalFree)> args(
        CommandLineToArgvW(GetCommandLineW(), &count), LocalFree);
    if (!args || count < 2) throw std::runtime_error("Cannot read the ECM command line");
    const auto values = args.get();
    std::wstring command;
    append_argument(command, executable.empty() ? std::wstring_view(values[0]) : executable);
    for (int i = 2; i < count; ++i) append_argument(command, values[i]);
    return command;
}
#else
[[noreturn]] inline void replace_worker(const std::filesystem::path& executable, std::vector<char*> args) {
    auto name = executable.native();
    args.insert(args.begin(), name.data());
    args.push_back(nullptr);
    execv(executable.c_str(), args.data());
    throw std::system_error(errno, std::generic_category(), "Cannot start " + executable.string());
}

inline void route_stage1(bool current_cuda, const std::string& backend, int argc, char** argv) {
    if (backend == "auto" || (backend == "cuda") == current_cuda) return;
    const auto peer = executable_directory() / (backend == "cuda" ? "ecm_cuda" : "ecm");
    std::vector<char*> args(argv + 1, argv + argc);
    char flag[] = "--gpu-backend";
    auto pinned = backend;
    if (std::find_if(args.begin(), args.end(), [](const char* arg) {
            return std::string_view(arg) == "--gpu-backend";
        }) == args.end()) {
        args.push_back(flag);
        args.push_back(pinned.data());
    }
    replace_worker(peer, std::move(args));
}
#endif

inline int run_stage2(int argc, char** argv) {
    const auto directory = executable_directory();
#ifdef _WIN32
    (void)argc;
    (void)argv;
    const wchar_t* workers[] = {L"ecm_stage2.exe", L"ecm_cuda_stage2.exe", L"ecm_cpu_stage2.exe",
                                L"ecm_opencl_stage2.exe"};
#else
    const char* workers[] = {"ecm_stage2", "ecm_cpu_stage2"};
#endif
    for (const auto name : workers) {
        const auto worker = directory / name;
        if (!std::filesystem::is_regular_file(worker)) continue;
#ifdef _WIN32
        return ecm_platform::run_sibling_worker(worker, command_without_stage(worker.native()), true);
#else
        replace_worker(worker, std::vector<char*>(argv + 2, argv + argc));
#endif
    }
    throw std::runtime_error("No Stage2 worker installed beside ECM in " + directory.u8string());
}
} // namespace ecm_cli
