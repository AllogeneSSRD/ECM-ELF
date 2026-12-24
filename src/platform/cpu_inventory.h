#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>

namespace ecm_platform {

struct CpuInventory {
    struct Cache {
        uint64_t total_kib = 0;
        unsigned instances = 0;
        void add(uint64_t kib) {
            if (kib) {
                total_kib += kib;
                ++instances;
            }
        }
        uint64_t mean_kib() const { return instances ? total_kib / instances : 0; }
    };
    std::array<Cache, 3> caches{};
    std::string name;
    unsigned cores = 0, threads = 0, mhz = 0;
    uint64_t ram_mib = 0;
    uint32_t isa = 0;
    bool sse = false, sse41 = false;
};

CpuInventory detect_cpu_inventory();
void read_sysfs_cpu_caches(CpuInventory &cpu, const std::filesystem::path &cpu_root);

} // namespace ecm_platform
