#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__APPLE__)
#include <mach/mach.h>
#elif defined(__unix__)
#include <unistd.h>
#endif

namespace ecm_platform {

constexpr uint64_t kHostMemMiB = 1024ull * 1024ull;

inline std::optional<uint64_t> host_free_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX state{};
    state.dwLength = sizeof(state);
    if (GlobalMemoryStatusEx(&state))
        return (std::min)(state.ullAvailPhys, state.ullAvailPageFile);
#elif defined(__linux__)
    std::ifstream status("/proc/meminfo");
    std::string line;
    while (std::getline(status, line)) {
        constexpr std::string_view label = "MemAvailable:";
        if (line.compare(0, label.size(), label) == 0) {
            const auto first = line.find_first_not_of(" \t", label.size());
            uint64_t kib = 0;
            if (first != std::string::npos &&
                std::from_chars(line.data() + first, line.data() + line.size(), kib).ec == std::errc{})
                return kib * 1024ull;
            break;
        }
    }
#endif
#if defined(_SC_AVPHYS_PAGES) && defined(_SC_PAGESIZE)
    const long pages = sysconf(_SC_AVPHYS_PAGES), page_size = sysconf(_SC_PAGESIZE);
    if (pages >= 0 && page_size > 0)
        return uint64_t(pages) * uint64_t(page_size);
#elif defined(__APPLE__)
    vm_statistics64_data_t stats{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const auto host = mach_host_self();
    vm_size_t page_size = 0;
    const auto rc = host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&stats), &count);
    const auto page_rc = host_page_size(host, &page_size);
    mach_port_deallocate(mach_task_self(), host);
    if (rc == KERN_SUCCESS && page_rc == KERN_SUCCESS)
        return (uint64_t(stats.free_count) + stats.inactive_count) * page_size;
#endif
    return std::nullopt;
}

inline uint64_t usable_host_bytes(uint64_t free_bytes, uint64_t minimum_reserve = 64ull * kHostMemMiB) {
    const auto reserve = (std::max)(minimum_reserve, free_bytes / 5);
    return free_bytes > reserve ? free_bytes - reserve : 0;
}

inline std::optional<uint64_t> usable_host_memory_bytes(uint64_t minimum_reserve = 64ull * kHostMemMiB) {
    if (const auto available = host_free_bytes())
        return usable_host_bytes(*available, minimum_reserve);
    return std::nullopt;
}

} // namespace ecm_platform
