#include "client.h"
#include "ecm/platform/fingerprint.h"
#include "ecm/platform/program_version.h"
#include "ecm/platform/cpu_isa.h"
#include "platform/cpu_inventory.h"

namespace primenet {
Fields computer_fields(const ecm_platform::CpuInventory &cpu) {
    using namespace ecm_platform;
    auto name = cpu.name;
    for (auto &ch : name)
        if (std::string_view("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-@+,./:()<>=! ")
                .find(ch) == std::string_view::npos)
            ch = ' ';
    name = trim(name.substr(0, 64));
    if (name.size() < 8)
        name = std::string("CPU architecture ") + ecm_program::host_arch;

    // Prime95 uses Prefetch for SSE PREFETCHT1 and SSE4 for SSE4.1.
    std::string features;
    const auto add = [&](bool supported, const char *label) {
        if (!supported)
            return;
        if (!features.empty())
            features += ',';
        features += label;
    };
    add(cpu.sse, "Prefetch");
    add(cpu.sse, "SSE");
    add(cpu.isa & kCpuIsaSse2, "SSE2");
    add(cpu.sse41, "SSE4");
    add(cpu.isa & kCpuIsaAvx, "AVX");
    add(cpu.isa & kCpuIsaAvx2, "AVX2");
    add(cpu.isa & kCpuIsaFma, "FMA");
    add(cpu.isa & kCpuIsaAvx512F, "AVX512F");

    // PrimeNet has one threads-per-core field even on mixed SMT/non-SMT systems.
    const auto threads = std::max(1u, cpu.threads);
    const auto cores = cpu.cores ? cpu.cores : threads;
    const auto hp = 1 + (threads - 1) / cores;
    Fields fields{{"c", name},
                  {"f", features},
                  {"np", std::to_string(cores)},
                  {"hp", std::to_string(hp)},
                  {"L1", std::to_string(cpu.caches[0].mean_kib())},
                  {"L2", std::to_string(cpu.caches[1].mean_kib())},
                  {"s", std::to_string(cpu.mhz)},
                  {"m", std::to_string(cpu.ram_mib)}};
    // Report aggregate L3 across distinct cache instances, including asymmetric chiplets.
    if (cpu.caches[2].total_kib)
        fields["L3"] = std::to_string(cpu.caches[2].total_kib);
    return fields;
}

Fields registration(const Config &c, Json &state) {
    static const auto cpu = ecm_platform::detect_cpu_inventory();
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
    Fields p = computer_fields(cpu);
    const auto hardware = p.at("c") + "|" + p.at("np") + "|" + p.at("m");
    p["t"] = "uc";
    p["a"] = app;
    p["hg"] = identity("hg", hardware);
    p["u"] = c.login_id();
    p["cn"] = c.computer;
    p["h"] = "24";
    p["r"] = "0";
#ifdef _WIN32
    p["wg"] = identity("wg", platform + "|" + ecm_program::host_arch + "|" + hardware);
#endif
    return p;
}
} // namespace primenet
