#pragma once
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#ifdef _WIN32
#include "ecm/platform/worker_process.h"
#include <utility>
#endif

namespace ecm_gpu {
#ifdef _WIN32
inline bool has_worker_marker(const std::filesystem::path &exe, const char* marker) {
    // Image mapping is sufficient to inspect this executable's exported marker.
    HMODULE image=LoadLibraryExW(exe.c_str(),nullptr,DONT_RESOLVE_DLL_REFERENCES);
    if(!image)return false;
    const bool found=GetProcAddress(image,marker)!=nullptr;
    FreeLibrary(image);
    return found;
}

inline bool cpu_stage2_worker(const std::filesystem::path &exe) {
    return has_worker_marker(exe,"ecm_cpu_stage2_worker");
}

inline bool combined_stage2_worker(const std::filesystem::path &exe) {
    return has_worker_marker(exe,"ecm_combined_stage2_worker");
}

inline std::filesystem::path backend_module_path(const std::filesystem::path& directory,
                                                 const char* filename) {
    const auto adjacent = directory / filename;
    std::error_code error;
    if (std::filesystem::is_regular_file(adjacent, error)) return adjacent;
    const auto legacy = directory / "backends" / filename;
    if (std::filesystem::is_regular_file(legacy, error)) return legacy;
    return adjacent;
}

// Driver enumeration only. No context allocation on either adapter.
inline bool cuda_visible(int index) {
    const auto dll = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!dll) return false;
    const auto init = reinterpret_cast<int (WINAPI*)(unsigned)>(GetProcAddress(dll, "cuInit"));
    const auto get = reinterpret_cast<int (WINAPI*)(int*, int)>(GetProcAddress(dll, "cuDeviceGet"));
    int device;
    const bool ok = init && get && init(0) == 0 && get(&device, index) == 0;
    FreeLibrary(dll);
    return ok;
}

#endif

// The selected binary owns the queue, results, stop event and all curve children.
// Pin the handoff so a config edit or driver change cannot bounce it back.
inline std::optional<int> route(const std::filesystem::path& directory, bool stage2,
                                bool current_cuda, const std::string& mode, int index,
                                const std::wstring& dispatch_args = {},
                                const std::wstring& command_override = {}) {
#ifdef _WIN32
    auto peer = directory / (current_cuda
        ? (stage2 ? L"ecm_opencl_stage2.exe" : L"ecm.exe")
        : (stage2 ? L"ecm_stage2.exe" : L"ecm_cuda.exe"));
    if(stage2 && !current_cuda && (!std::filesystem::is_regular_file(peer) || cpu_stage2_worker(peer)))
        peer=directory/L"ecm_cuda_stage2.exe"; // Legacy CUDA bundle.
    if (mode == "auto" && !std::filesystem::is_regular_file(peer)) return {};
    const bool cuda = mode == "auto" ? cuda_visible(index) : mode == "cuda";
    if (cuda == current_cuda) return {};
    if (!std::filesystem::is_regular_file(peer))
        throw std::runtime_error("GPU worker is not installed: " + peer.u8string());
    std::wstring command = command_override.empty() ? GetCommandLineW() : command_override;
    command += dispatch_args;
    command += cuda ? L" --gpu-backend cuda" : L" --gpu-backend opencl";
    return ecm_platform::run_sibling_worker(peer, std::move(command));
#else
    if (mode != "auto" && (mode == "cuda") != current_cuda)
        throw std::runtime_error("Requested GPU backend is not linked into this worker");
    return {};
#endif
}
} // namespace ecm_gpu
