#pragma once

#include "io/config_format.h"
#include <algorithm>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

namespace ecm_platform {

// std::async can reuse threads. Restore their incoming mask on every exit.
class ScopedBatchAffinity {
#if defined(_WIN32)
    GROUP_AFFINITY previous_{};
#elif defined(__linux__)
    cpu_set_t previous_{};
#endif
    bool bound_ = false;
public:
    ScopedBatchAffinity(const ScopedBatchAffinity&) = delete;
    ScopedBatchAffinity& operator=(const ScopedBatchAffinity&) = delete;
    ScopedBatchAffinity(const std::vector<unsigned>& cpus, unsigned thread) {
        if (cpus.empty()) return;
        const auto cpu = cpus[thread % cpus.size()];
#if defined(_WIN32)
        GROUP_AFFINITY selected{};
        selected.Group = static_cast<WORD>(cpu / 64);
        if (cpu % 64 < sizeof(KAFFINITY) * 8 && cpu / 64 < GetActiveProcessorGroupCount()) {
            selected.Mask = KAFFINITY(1) << (cpu % 64);
            bound_ = SetThreadGroupAffinity(GetCurrentThread(), &selected, &previous_) != 0;
        }
#elif defined(__linux__)
        cpu_set_t mask;
        CPU_ZERO(&mask);
        if (cpu < CPU_SETSIZE && !sched_getaffinity(0, sizeof(previous_), &previous_)) {
            CPU_SET(cpu, &mask);
            bound_ = sched_setaffinity(0, sizeof(mask), &mask) == 0;
        }
#endif
        if (!bound_) throw std::runtime_error("Cannot bind Stage1 thread " +
            std::to_string(thread) + " to logical CPU " + std::to_string(cpu));
        std::cerr << "stage1_cpu_binding: thread=" + std::to_string(thread) +
            " cpu=" + std::to_string(cpu) + "\n";
    }
    ~ScopedBatchAffinity() {
        if (!bound_) return;
#if defined(_WIN32)
        if (!SetThreadGroupAffinity(GetCurrentThread(), &previous_, nullptr))
            std::cerr << "Failed to restore Stage1 thread affinity\n";
#elif defined(__linux__)
        if (sched_setaffinity(0, sizeof(previous_), &previous_))
            std::cerr << "Failed to restore Stage1 thread affinity\n";
#endif
    }
};

struct CpuPoolLayout {
    unsigned threads[2]{}, smt_extra[2]{};
};

// Describe the already bound pool, without selecting or rebinding any CPUs.
// Use the highest system-wide efficiency class as P, as in CPU Stage2.
inline std::optional<CpuPoolLayout> cpu_pool_layout(const std::vector<unsigned>& ids) {
#if defined(_WIN32)
    if (ids.empty()) return std::nullopt;
    ULONG bytes = 0;
    GetSystemCpuSetInformation(nullptr, 0, &bytes, GetCurrentProcess(), 0);
    std::vector<unsigned char> storage(bytes);
    if (!bytes || !GetSystemCpuSetInformation(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(storage.data()),
            bytes, &bytes, GetCurrentProcess(), 0)) return std::nullopt;
    std::set<unsigned> remaining(ids.begin(), ids.end());
    std::vector<std::pair<unsigned,unsigned>> selected;
    unsigned highest = 0;
    for (ULONG at = 0; at < bytes;) {
        if (bytes-at < sizeof(ULONG)*2) return std::nullopt;
        const auto& item = *reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(storage.data()+at);
        if (item.Size < sizeof(ULONG)*2 || item.Size > bytes-at) return std::nullopt;
        at += item.Size;
        if (item.Type != CpuSetInformation) continue;
        if (item.Size < sizeof(item)) return std::nullopt;
        const auto& cpu = item.CpuSet;
        highest = (std::max)(highest, unsigned(cpu.EfficiencyClass));
        if (remaining.erase(unsigned(cpu.Group)*64+cpu.LogicalProcessorIndex))
            selected.emplace_back(unsigned(cpu.Group)*256+cpu.CoreIndex, cpu.EfficiencyClass);
    }
    if (!remaining.empty()) return std::nullopt;
    CpuPoolLayout layout;
    std::set<unsigned> cores;
    for (const auto& [core, efficiency] : selected) {
        const unsigned slot = efficiency == highest ? 0 : 1;
        ++layout.threads[slot];
        if (!cores.insert(core).second) ++layout.smt_extra[slot];
    }
    return layout;
#else
    (void)ids;
    return std::nullopt;
#endif
}

// Apply the worker's CPU pool before creating computation threads. Legacy
// Stage1 per-thread affinity uses its own ordering and is resolved separately.
inline unsigned apply_worker_cpu_affinity(const std::string& spec, bool log = true) {
    auto cpus = ecm_config::affinity_indices(spec);
    if (cpus.empty()) return 0;
    std::sort(cpus.begin(), cpus.end());
    cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
    const auto unavailable = [](unsigned cpu) {
        return std::runtime_error("shared.cpu_affinity: logical CPU " + std::to_string(cpu) +
                                  " is unavailable to this worker");
    };
    const char* method;
#if defined(_WIN32)
    const auto process = GetCurrentProcess();
    if (GetActiveProcessorGroupCount() == 1) {
        DWORD_PTR allowed = 0, active = 0, mask = 0;
        if (!GetProcessAffinityMask(process, &allowed, &active))
            throw std::runtime_error("shared.cpu_affinity: cannot query process affinity");
        for (const auto cpu : cpus) {
            if (cpu >= sizeof(mask) * 8 || !(allowed & (DWORD_PTR{1} << cpu)))
                throw unavailable(cpu);
            mask |= DWORD_PTR{1} << cpu;
        }
        if (!SetProcessAffinityMask(process, mask))
            throw std::runtime_error("shared.cpu_affinity: cannot set process affinity (Windows error " +
                                     std::to_string(GetLastError()) + ")");
        method = "process_mask";
    } else {
        // CPU indices are group*64 + processor index. CPU Set IDs are separate
        // Windows identifiers and must be discovered before setting the pool.
        ULONG bytes = 0;
        GetSystemCpuSetInformation(nullptr, 0, &bytes, process, 0);
        std::vector<unsigned char> storage(bytes);
        if (!bytes || !GetSystemCpuSetInformation(
                reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(storage.data()), bytes, &bytes, process, 0))
            throw std::runtime_error("shared.cpu_affinity: cannot enumerate Windows CPU Sets");
        std::map<unsigned, ULONG> ids;
        for (ULONG at = 0; at < bytes;) {
            const auto& item = *reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(storage.data() + at);
            if (!item.Size || item.Size > bytes - at)
                throw std::runtime_error("shared.cpu_affinity: invalid Windows CPU Set record");
            if (item.Type == CpuSetInformation && (!item.CpuSet.Allocated || item.CpuSet.AllocatedToTargetProcess))
                ids.emplace(unsigned(item.CpuSet.Group) * 64 + item.CpuSet.LogicalProcessorIndex, item.CpuSet.Id);
            at += item.Size;
        }
        std::vector<ULONG> selected;
        for (const auto cpu : cpus) {
            const auto id = ids.find(cpu);
            if (id == ids.end()) throw unavailable(cpu);
            selected.push_back(id->second);
        }
        if (!SetProcessDefaultCpuSets(process, selected.data(), static_cast<ULONG>(selected.size())))
            throw std::runtime_error("shared.cpu_affinity: cannot set default CPU Sets (Windows error " +
                                     std::to_string(GetLastError()) + ")");
        method = "process_default_cpu_sets";
    }
#elif defined(__linux__)
    cpu_set_t allowed, mask;
    if (sched_getaffinity(0, sizeof(allowed), &allowed))
        throw std::runtime_error("shared.cpu_affinity: cannot query scheduler affinity");
    CPU_ZERO(&mask);
    for (const auto cpu : cpus) {
        if (cpu >= CPU_SETSIZE || !CPU_ISSET(cpu, &allowed)) throw unavailable(cpu);
        CPU_SET(cpu, &mask);
    }
    if (sched_setaffinity(0, sizeof(mask), &mask))
        throw std::runtime_error("shared.cpu_affinity: cannot set scheduler affinity");
    method = "inherited_thread_mask";
#else
    throw std::runtime_error("shared.cpu_affinity is unavailable on this platform");
#endif
    if (log) {
        std::cout << "worker_cpu_affinity: method=" << method << " logical_cpus=";
        for (size_t i = 0; i < cpus.size(); ++i) std::cout << (i ? "," : "") << cpus[i];
        std::cout << std::endl;
    }
    return static_cast<unsigned>(cpus.size());
}

} // namespace ecm_platform
