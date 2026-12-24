#include "cpu_inventory.h"
#include "ecm/platform/cpu_isa.h"
#include <algorithm>
#include <charconv>
#include <fstream>
#include <set>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <cstddef>
#include <cstring>
#include <vector>
#else
#include <utility>
#include <unistd.h>
#endif

namespace ecm_platform {
namespace {
#ifdef _WIN32
void windows_topology(CpuInventory &cpu) {
    using Record = SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
    DWORD bytes = 0;
    if (GetLogicalProcessorInformationEx(RelationAll, nullptr, &bytes) ||
        GetLastError() != ERROR_INSUFFICIENT_BUFFER || !bytes)
        return;
    std::vector<unsigned char> data(bytes);
    if (!GetLogicalProcessorInformationEx(RelationAll, reinterpret_cast<Record *>(data.data()), &bytes))
        return;

    // Records span all processor groups. Count each cache once even when shared by several cores.
    unsigned cores = 0;
    decltype(cpu.caches) caches{};
    for (size_t pos = 0; pos < bytes;) {
        Record row{};
        const size_t left = bytes - pos;
        if (left < offsetof(Record, Cache))
            return;
        std::memcpy(&row, data.data() + pos, std::min(left, sizeof(row)));
        if (row.Size < offsetof(Record, Cache) || row.Size > left)
            return;
        if (row.Relationship == RelationProcessorCore)
            ++cores;
        if (row.Relationship == RelationCache && row.Size >= offsetof(Record, Cache) + sizeof(row.Cache)) {
            const auto &c = row.Cache;
            if ((c.Type == CacheData || c.Type == CacheUnified) && c.Level >= 1 && c.Level <= caches.size())
                caches[c.Level - 1].add(c.CacheSize / 1024);
        }
        pos += row.Size;
    }
    cpu.cores = cores;
    cpu.caches = caches;
    if (const auto threads = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS))
        cpu.threads = threads;
}
#endif
} // namespace

void read_sysfs_cpu_caches(CpuInventory &cpu, const std::filesystem::path &cpu_root) {
    namespace fs = std::filesystem;
    // sysfs repeats shared caches under every logical processor that uses them.
    std::array<std::set<std::string>, 3> seen;
    std::error_code ec;
    for (fs::directory_iterator it(cpu_root, ec), end; !ec && it != end; it.increment(ec)) {
        const auto name = it->path().filename().string();
        if (name.size() < 4 || name.compare(0, 3, "cpu") || name.find_first_not_of("0123456789", 3) != name.npos)
            continue;
        std::error_code error;
        for (fs::directory_iterator entry(it->path() / "cache", error); !error && entry != end; entry.increment(error)) {
            const auto &path = entry->path();
            if (path.filename().string().compare(0, 5, "index"))
                continue;
            unsigned level = 0;
            std::string type, shared, size;
            if (!(std::ifstream(path / "level") >> level) || level < 1 || level > 3 ||
                !(std::ifstream(path / "type") >> type) || (type != "Data" && type != "Unified") ||
                !(std::ifstream(path / "shared_cpu_list") >> shared) || seen[level - 1].count(shared) ||
                !(std::ifstream(path / "size") >> size) || size.empty() || size.back() != 'K')
                continue;
            uint32_t kib = 0;
            const auto last = size.data() + size.size() - 1;
            const auto parsed = std::from_chars(size.data(), last, kib);
            if (parsed.ec == std::errc{} && parsed.ptr == last && kib) {
                seen[level - 1].insert(shared);
                cpu.caches[level - 1].add(kib);
            }
        }
    }
}

CpuInventory detect_cpu_inventory() {
    CpuInventory cpu;
    cpu.threads = std::max(1u, std::thread::hardware_concurrency());
    // Report OS-usable host features, independent of an individual worker's ISA policy.
    cpu.isa = detect_host_cpu_isa_mask();
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] >= 1) {
        __cpuid(regs, 1);
        cpu.sse = (regs[3] & (1 << 25)) != 0;
        cpu.sse41 = (regs[2] & (1 << 19)) != 0;
    }
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    unsigned eax, ebx, ecx, edx;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        cpu.sse = (edx & (1u << 25)) != 0;
        cpu.sse41 = (ecx & (1u << 19)) != 0;
    }
#endif
#ifdef _WIN32
    constexpr auto key = L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0";
    wchar_t model[256]{};
    DWORD bytes = sizeof(model);
    if (RegGetValueW(HKEY_LOCAL_MACHINE, key, L"ProcessorNameString", RRF_RT_REG_SZ, nullptr, model,
                     &bytes) == ERROR_SUCCESS)
        for (const auto ch : model) {
            if (!ch)
                break;
            cpu.name += ch < 128 ? char(ch) : ' ';
        }
    bytes = sizeof(cpu.mhz);
    RegGetValueW(HKEY_LOCAL_MACHINE, key, L"~MHz", RRF_RT_REG_DWORD | RRF_ZEROONFAILURE, nullptr, &cpu.mhz, &bytes);
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (GlobalMemoryStatusEx(&memory))
        cpu.ram_mib = memory.ullTotalPhys >> 20;
    windows_topology(cpu);
#else
#ifdef _SC_PHYS_PAGES
    const auto pages = sysconf(_SC_PHYS_PAGES), size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && size > 0)
        cpu.ram_mib = uint64_t(pages) * size >> 20;
#endif
#ifdef __linux__
    read_sysfs_cpu_caches(cpu, "/sys/devices/system/cpu");
#endif
#ifdef _SC_LEVEL1_DCACHE_SIZE
    const int levels[] = {_SC_LEVEL1_DCACHE_SIZE, _SC_LEVEL2_CACHE_SIZE, _SC_LEVEL3_CACHE_SIZE};
    for (size_t i = 0; i < cpu.caches.size(); ++i)
        if (!cpu.caches[i].instances)
            cpu.caches[i].add(std::max(0L, sysconf(levels[i])) / 1024);
#endif
    std::ifstream input("/proc/cpuinfo");
    std::string line, package;
    std::set<std::pair<std::string, std::string>> cores;
    while (std::getline(input, line)) {
        const auto sep = line.find(':');
        if (sep == line.npos)
            continue;
        const auto key = detail::trim_ascii(std::string_view(line).substr(0, sep));
        const auto value = detail::trim_ascii(std::string_view(line).substr(sep + 1));
        if (key == "model name" && cpu.name.empty())
            cpu.name = value;
        if (key == "physical id")
            package = value;
        if (key == "core id")
            cores.emplace(package, value);
        if (key == "cpu MHz" && !cpu.mhz) {
            const auto whole = value.substr(0, value.find('.'));
            unsigned mhz = 0;
            const auto parsed = std::from_chars(whole.data(), whole.data() + whole.size(), mhz);
            if (parsed.ec == std::errc{} && parsed.ptr == whole.data() + whole.size())
                cpu.mhz = mhz;
        }
    }
    cpu.cores = static_cast<unsigned>(cores.size());
#endif
    if (!cpu.cores)
        cpu.cores = cpu.threads;
    return cpu;
}
} // namespace ecm_platform
