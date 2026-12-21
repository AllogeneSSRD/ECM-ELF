#include "client.h"
#include "ecm/platform/fingerprint.h"
#include "ecm/platform/program_version.h"
#include <fstream>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace primenet {
namespace {
struct Machine {
    std::string name, features;
    unsigned cores = 0, threads = std::max(1u, std::thread::hardware_concurrency()), mhz = 0;
    uint64_t ram = 0, cache[3]{};
    Machine() {
#ifdef _WIN32
        constexpr auto key = L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0";
        wchar_t model[256]{};
        DWORD bytes = sizeof(model);
        if (RegGetValueW(HKEY_LOCAL_MACHINE, key, L"ProcessorNameString", RRF_RT_REG_SZ, nullptr, model,
                         &bytes) == ERROR_SUCCESS)
            for (auto ch : model) {
                if (!ch)
                    break;
                name += ch < 128 ? char(ch) : ' ';
            }
        bytes = sizeof(mhz);
        RegGetValueW(HKEY_LOCAL_MACHINE, key, L"~MHz", RRF_RT_REG_DWORD, nullptr, &mhz, &bytes);
        MEMORYSTATUSEX memory{};
        memory.dwLength = sizeof(memory);
        if (GlobalMemoryStatusEx(&memory))
            ram = memory.ullTotalPhys >> 20;
        bytes = 0;
        GetLogicalProcessorInformation(nullptr, &bytes);
        std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> records(
            bytes / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
        if (bytes && GetLogicalProcessorInformation(records.data(), &bytes)) {
            for (const auto &row : records) {
                if (row.Relationship == RelationProcessorCore)
                    ++cores;
                if (row.Relationship == RelationCache && row.Cache.Level >= 1 && row.Cache.Level <= 3 &&
                    row.Cache.Type != CacheInstruction) {
                    auto &size = cache[row.Cache.Level - 1];
                    size = std::max<uint64_t>(size, row.Cache.Size / 1024);
                }
            }
        }
        if (IsProcessorFeaturePresent(PF_XMMI64_INSTRUCTIONS_AVAILABLE))
            features = "SSE2";
#ifdef PF_AVX_INSTRUCTIONS_AVAILABLE
        if (IsProcessorFeaturePresent(PF_AVX_INSTRUCTIONS_AVAILABLE))
            features += ",AVX";
        if (IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE))
            features += ",AVX2";
#endif
#else
#ifdef _SC_PHYS_PAGES
        const auto pages = sysconf(_SC_PHYS_PAGES), size = sysconf(_SC_PAGESIZE);
        if (pages > 0 && size > 0)
            ram = uint64_t(pages) * size >> 20;
#endif
#ifdef _SC_LEVEL1_DCACHE_SIZE
        cache[0] = std::max(0L, sysconf(_SC_LEVEL1_DCACHE_SIZE)) / 1024;
        cache[1] = std::max(0L, sysconf(_SC_LEVEL2_CACHE_SIZE)) / 1024;
        cache[2] = std::max(0L, sysconf(_SC_LEVEL3_CACHE_SIZE)) / 1024;
#endif
        std::ifstream cpu("/proc/cpuinfo");
        std::string line, package, core;
        std::set<std::pair<std::string, std::string>> ids;
        while (std::getline(cpu, line)) {
            auto sep = line.find(':');
            if (sep == line.npos)
                continue;
            auto key = trim(line.substr(0, sep)), value = trim(line.substr(sep + 1));
            if (key == "model name" && name.empty())
                name = value;
            if (key == "physical id")
                package = value;
            if (key == "core id")
                ids.emplace(package, value);
            if (key == "cpu MHz" && !mhz)
                std::istringstream(value) >> mhz;
            if (key == "flags" && features.empty()) {
                std::istringstream flags(value);
                for (std::string flag; flags >> flag;)
                    if (flag == "sse2" || flag == "avx" || flag == "avx2" || flag == "avx512f")
                        features += (features.empty() ? "" : ",") + ecm_prpcf::upper(flag);
            }
        }
        cores = static_cast<unsigned>(ids.size());
#endif
        if (!cores)
            cores = threads;
        for (auto &ch : name)
            if (std::string_view(
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-@+,./:()<>=! ")
                    .find(ch) == std::string_view::npos)
                ch = ' ';
        name = trim(name.substr(0, 64));
        if (name.size() < 8)
            name = std::string("CPU architecture ") + ecm_program::host_arch;
    }
};
} // namespace
Fields registration(const Config &c, Json &state) {
    static const Machine cpu;
    const std::string platform = std::string(ecm_program::host_os) + (sizeof(void *) == 8 ? "64" : "");
    const auto app = platform + "," + ecm_program::name + ",v" + ecm_program::version + ",build 1";
    // Persist the initial hardware hashes. Salt them per installation to avoid
    // sending serial numbers, OS product keys, MAC addresses or account SIDs.
    auto identity = [&](const std::string &field, const std::string &description) {
        if (!state.has(field)) {
            auto value = ecm_stage2::sha256_text(field + "|" + state.get("guid").text() + "|" + description);
            state.set(field, str(value.substr(0, 32)));
        }
        auto value = state.get(field).text();
        require(hex(value, 32), "invalid local PrimeNet computer identifier");
        return value;
    };
    auto hardware = cpu.name + "|" + std::to_string(cpu.cores) + "|" + std::to_string(cpu.ram);
    Fields p = {{"t", "uc"},
                {"a", app},
                {"c", cpu.name},
                {"f", cpu.features},
                {"hg", identity("hg", hardware)},
                {"u", c.login_id()},
                {"cn", c.computer},
                {"np", std::to_string(cpu.cores)},
                {"hp", std::to_string(cpu.threads > cpu.cores ? cpu.threads / cpu.cores : 0)},
                {"L1", std::to_string(cpu.cache[0])},
                {"L2", std::to_string(cpu.cache[1])},
                {"s", std::to_string(cpu.mhz)},
                {"m", std::to_string(cpu.ram)},
                {"h", "24"},
                {"r", "0"}};
    if (cpu.cache[2])
        p["L3"] = std::to_string(cpu.cache[2]);
#ifdef _WIN32
    p["wg"] = identity("wg", platform + "|" + ecm_program::host_arch + "|" + hardware);
#endif
    return p;
}
} // namespace primenet
