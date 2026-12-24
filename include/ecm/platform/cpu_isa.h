#pragma once

#include <atomic>
#include <cctype>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#endif

// C ABI symbol exported by gwnum.dll to synchronize the active CPU ISA policy
// across the DLL boundary. Returns the effective (host & allowed) ISA bitmask.
#define ECM_GWNUM_SET_CPU_ISA_MASK_SYMBOL "ecm_gwnum_set_cpu_isa_mask_v1"

namespace ecm_platform {

enum CpuIsaBit : uint32_t {
    kCpuIsaNone       = 0u,
    kCpuIsaSse2       = 1u << 0,
    kCpuIsaAvx        = 1u << 1,
    kCpuIsaFma        = 1u << 2,
    kCpuIsaAvx2       = 1u << 3,
    kCpuIsaAvx512F    = 1u << 4,
    kCpuIsaAvx512Dq   = 1u << 5,
    kCpuIsaAvx512Vl   = 1u << 6,
    kCpuIsaAvx512Ifma = 1u << 7,
    kCpuIsaAvx512Group = kCpuIsaAvx512F | kCpuIsaAvx512Dq | kCpuIsaAvx512Vl | kCpuIsaAvx512Ifma,
    kCpuIsaKnownMask   = kCpuIsaSse2 | kCpuIsaAvx | kCpuIsaFma | kCpuIsaAvx2 | kCpuIsaAvx512Group,
    kCpuIsaAll         = 0xFFFFFFFFu,
};

using CpuIsaObserver = void (*)(uint32_t allowed_mask);

struct CpuIsaPolicy {
    uint32_t allowed_mask = kCpuIsaAll;
    uint32_t requested_enable_mask = kCpuIsaNone;
    bool is_default = true;
};

namespace detail {

inline std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

inline std::string lower_ascii_copy(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

struct IsaFeatureSpec {
    uint32_t enable_closure = 0u;
    uint32_t disable_closure = 0u;
    uint32_t required_host_bit = 0u;
};

inline bool lookup_cpu_isa_feature(std::string_view name, IsaFeatureSpec& out) noexcept {
    if (name == "sse2") {
        out = {kCpuIsaSse2, kCpuIsaAll, kCpuIsaSse2};
        return true;
    }
    if (name == "avx") {
        out = {kCpuIsaSse2 | kCpuIsaAvx,
               kCpuIsaAvx | kCpuIsaFma | kCpuIsaAvx2 | kCpuIsaAvx512Group,
               kCpuIsaAvx};
        return true;
    }
    if (name == "fma" || name == "fma3") {
        out = {kCpuIsaSse2 | kCpuIsaAvx | kCpuIsaFma,
               kCpuIsaFma,
               kCpuIsaFma};
        return true;
    }
    if (name == "avx2") {
        out = {kCpuIsaSse2 | kCpuIsaAvx | kCpuIsaFma | kCpuIsaAvx2,
               kCpuIsaAvx2 | kCpuIsaAvx512Group,
               kCpuIsaAvx2};
        return true;
    }
    if (name == "avx512" || name == "avx-512") {
        out = {kCpuIsaSse2 | kCpuIsaAvx | kCpuIsaFma | kCpuIsaAvx2 | kCpuIsaAvx512Group,
               kCpuIsaAvx512Group,
               kCpuIsaAvx512F};
        return true;
    }
    if (name == "avx512f" || name == "avx-512f" || name == "avx512_f") {
        out = {kCpuIsaSse2 | kCpuIsaAvx | kCpuIsaFma | kCpuIsaAvx2 | kCpuIsaAvx512F,
               kCpuIsaAvx512Group,
               kCpuIsaAvx512F};
        return true;
    }
    if (name == "avx512dq" || name == "avx-512dq" || name == "avx512_dq") {
        out = {kCpuIsaSse2 | kCpuIsaAvx | kCpuIsaFma | kCpuIsaAvx2 | kCpuIsaAvx512F | kCpuIsaAvx512Dq,
               kCpuIsaAvx512Dq | kCpuIsaAvx512Ifma,
               kCpuIsaAvx512Dq};
        return true;
    }
    if (name == "avx512vl" || name == "avx-512vl" || name == "avx512_vl") {
        out = {kCpuIsaSse2 | kCpuIsaAvx | kCpuIsaFma | kCpuIsaAvx2 | kCpuIsaAvx512F | kCpuIsaAvx512Vl,
               kCpuIsaAvx512Vl,
               kCpuIsaAvx512Vl};
        return true;
    }
    if (name == "avx512ifma" || name == "avx-512ifma" || name == "avx512_ifma" || name == "ifma") {
        out = {kCpuIsaSse2 | kCpuIsaAvx | kCpuIsaFma | kCpuIsaAvx2 | kCpuIsaAvx512F | kCpuIsaAvx512Dq |
                   kCpuIsaAvx512Ifma,
               kCpuIsaAvx512Ifma,
               kCpuIsaAvx512Ifma};
        return true;
    }
    return false;
}

inline uint32_t query_host_cpu_isa_mask() noexcept {
    uint32_t mask = kCpuIsaNone;
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int info[4] = {0, 0, 0, 0};
    __cpuid(info, 0);
    const int max_leaf = info[0];
    if (max_leaf < 1) return mask;

    __cpuid(info, 1);
    if ((info[3] & (1 << 26)) != 0) mask |= kCpuIsaSse2;

    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    const bool fma = (info[2] & (1 << 12)) != 0;
    if (!osxsave || !avx) return mask;

    const unsigned long long xcr0 = _xgetbv(0);
    const bool os_ymm = (xcr0 & 0x6ull) == 0x6ull;
    const bool os_zmm = (xcr0 & 0xE6ull) == 0xE6ull;
    if (!os_ymm) return mask;

    mask |= kCpuIsaAvx;
    if (fma) mask |= kCpuIsaFma;

    if (max_leaf >= 7) {
        __cpuidex(info, 7, 0);
        if ((info[1] & (1 << 5)) != 0) mask |= kCpuIsaAvx2;
        if (os_zmm) {
            if ((info[1] & (1 << 16)) != 0) mask |= kCpuIsaAvx512F;
            if ((info[1] & (1 << 17)) != 0) mask |= kCpuIsaAvx512Dq;
            if ((info[1] & (1 << 31)) != 0) mask |= kCpuIsaAvx512Vl;
            if ((info[1] & (1 << 21)) != 0) mask |= kCpuIsaAvx512Ifma;
        }
    }
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    const unsigned max_leaf = __get_cpuid_max(0, nullptr);
    if (max_leaf < 1) return mask;

    __cpuid(1, eax, ebx, ecx, edx);
    if ((edx & (1u << 26)) != 0) mask |= kCpuIsaSse2;

    const bool osxsave = (ecx & (1u << 27)) != 0;
    const bool avx = (ecx & (1u << 28)) != 0;
    const bool fma = (ecx & (1u << 12)) != 0;
    if (!osxsave || !avx) return mask;

    unsigned xcr0_lo = 0, xcr0_hi = 0;
    __asm__ __volatile__("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    const bool os_ymm = (xcr0_lo & 0x6u) == 0x6u;
    const bool os_zmm = (xcr0_lo & 0xE6u) == 0xE6u;
    if (!os_ymm) return mask;

    mask |= kCpuIsaAvx;
    if (fma) mask |= kCpuIsaFma;

    if (max_leaf >= 7) {
        __cpuid_count(7, 0, eax, ebx, ecx, edx);
        if ((ebx & (1u << 5)) != 0) mask |= kCpuIsaAvx2;
        if (os_zmm) {
            if ((ebx & (1u << 16)) != 0) mask |= kCpuIsaAvx512F;
            if ((ebx & (1u << 17)) != 0) mask |= kCpuIsaAvx512Dq;
            if ((ebx & (1u << 31)) != 0) mask |= kCpuIsaAvx512Vl;
            if ((ebx & (1u << 21)) != 0) mask |= kCpuIsaAvx512Ifma;
        }
    }
#endif
    return mask;
}

struct CpuIsaRuntimeState {
    std::atomic<uint32_t> allowed_mask{kCpuIsaAll};
    std::mutex observer_mutex;
    std::vector<CpuIsaObserver> observers;
};

inline CpuIsaRuntimeState& cpu_isa_state() noexcept {
    static CpuIsaRuntimeState state;
    return state;
}

} // namespace detail

inline uint32_t detect_host_cpu_isa_mask() noexcept {
    static const uint32_t mask = detail::query_host_cpu_isa_mask();
    return mask;
}

inline std::string format_cpu_isa_mask(uint32_t mask) {
    struct Entry {
        uint32_t bit;
        const char* name;
    };
    static constexpr Entry kEntries[] = {
        {kCpuIsaSse2, "sse2"},
        {kCpuIsaAvx, "avx"},
        {kCpuIsaFma, "fma"},
        {kCpuIsaAvx2, "avx2"},
        {kCpuIsaAvx512F, "avx512f"},
        {kCpuIsaAvx512Dq, "avx512dq"},
        {kCpuIsaAvx512Vl, "avx512vl"},
        {kCpuIsaAvx512Ifma, "avx512ifma"},
    };
    std::string out;
    for (const auto& entry : kEntries) {
        if ((mask & entry.bit) != 0u) {
            if (!out.empty()) out += ',';
            out += entry.name;
        }
    }
    return out.empty() ? std::string("none") : out;
}

inline CpuIsaPolicy parse_cpu_isa_policy(std::string_view spec) {
    const auto trimmed = detail::trim_ascii(spec);
    if (trimmed.empty()) return CpuIsaPolicy{};

    CpuIsaPolicy policy{};
    policy.is_default = false;
    bool first = true;
    size_t pos = 0;

    while (pos <= trimmed.size()) {
        const size_t comma = trimmed.find(',', pos);
        const auto raw_token = detail::trim_ascii(
            trimmed.substr(pos, comma == std::string_view::npos ? std::string_view::npos : comma - pos));
        if (raw_token.empty()) {
            throw std::runtime_error("empty token in cpu_isa specification '" + std::string(spec) + "'");
        }
        const std::string token = detail::lower_ascii_copy(raw_token);

        if (token == "auto" || token == "all") {
            policy.allowed_mask = kCpuIsaAll;
            policy.requested_enable_mask = kCpuIsaNone;
            if (first && comma == std::string_view::npos) policy.is_default = (token == "auto");
        } else if (token == "none" || token == "off" || token == "scalar") {
            policy.allowed_mask = kCpuIsaNone;
            policy.requested_enable_mask = kCpuIsaNone;
        } else {
            bool enable = true;
            std::string_view feature = token;
            const size_t eq = token.find('=');
            if (eq != std::string::npos) {
                feature = detail::trim_ascii(std::string_view(token).substr(0, eq));
                const auto rhs = detail::trim_ascii(std::string_view(token).substr(eq + 1));
                if (rhs == "on" || rhs == "1" || rhs == "true" || rhs == "enable" || rhs == "enabled") {
                    enable = true;
                } else if (rhs == "off" || rhs == "0" || rhs == "false" || rhs == "disable" || rhs == "disabled") {
                    enable = false;
                } else {
                    throw std::runtime_error("invalid cpu_isa state '" + std::string(rhs) + "' for '" +
                                             std::string(feature) + "' (expected on|off|1|0|true|false)");
                }
            } else if (feature.front() == '+') {
                enable = true;
                feature.remove_prefix(1);
            } else if (feature.front() == '-' || feature.front() == '!') {
                enable = false;
                feature.remove_prefix(1);
            } else if (feature.rfind("no-", 0) == 0 || feature.rfind("no_", 0) == 0) {
                enable = false;
                feature.remove_prefix(3);
            }
            feature = detail::trim_ascii(feature);

            detail::IsaFeatureSpec fs{};
            if (!detail::lookup_cpu_isa_feature(feature, fs)) {
                throw std::runtime_error("unknown CPU ISA '" + std::string(raw_token) +
                                         "' (supported: auto, none, scalar, sse2, avx, fma, avx2, "
                                         "avx512, avx512f, avx512dq, avx512vl, avx512ifma, ifma)");
            }
            if (first) policy.allowed_mask = enable ? kCpuIsaNone : kCpuIsaAll;
            if (enable) {
                policy.allowed_mask |= fs.enable_closure;
                policy.requested_enable_mask |= fs.required_host_bit;
            } else {
                policy.allowed_mask &= ~fs.disable_closure;
                policy.requested_enable_mask &= ~fs.disable_closure;
            }
        }

        first = false;
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }

    return policy;
}

inline void validate_cpu_isa_spec(std::string_view spec) {
    (void)parse_cpu_isa_policy(spec);
}

inline uint32_t current_cpu_isa_allowed_mask() noexcept {
    return detail::cpu_isa_state().allowed_mask.load(std::memory_order_acquire);
}

inline uint32_t effective_cpu_isa_mask() noexcept {
    return detect_host_cpu_isa_mask() & current_cpu_isa_allowed_mask();
}

inline bool cpu_isa_allows(uint32_t required_bits) noexcept {
    return (current_cpu_isa_allowed_mask() & required_bits) == required_bits;
}

inline void register_cpu_isa_observer(CpuIsaObserver observer) {
    if (!observer) return;
    auto& state = detail::cpu_isa_state();
    uint32_t current = kCpuIsaAll;
    {
        std::lock_guard<std::mutex> lock(state.observer_mutex);
        for (const auto existing : state.observers) {
            if (existing == observer) return;
        }
        state.observers.push_back(observer);
        current = state.allowed_mask.load(std::memory_order_acquire);
    }
    observer(current);
}

inline uint32_t set_cpu_isa_allowed_mask(uint32_t allowed_mask) {
    auto& state = detail::cpu_isa_state();
    state.allowed_mask.store(allowed_mask, std::memory_order_release);
    std::vector<CpuIsaObserver> snapshot;
    {
        std::lock_guard<std::mutex> lock(state.observer_mutex);
        snapshot = state.observers;
    }
    for (const auto observer : snapshot) observer(allowed_mask);
    return detect_host_cpu_isa_mask() & allowed_mask;
}

inline uint32_t apply_worker_cpu_isa(std::string_view spec, bool log = true) {
    const CpuIsaPolicy policy = parse_cpu_isa_policy(spec);
    const uint32_t host = detect_host_cpu_isa_mask();
    const uint32_t effective = set_cpu_isa_allowed_mask(policy.allowed_mask);
    const uint32_t unsupported = policy.requested_enable_mask & ~host;
    if (unsupported != 0u) {
        std::cerr << "WARNING: shared.cpu_isa requested ISA(s) unsupported by this CPU ("
                  << format_cpu_isa_mask(unsupported) << "); clamped to host capabilities ("
                  << format_cpu_isa_mask(effective) << ")\n";
    }
    if (log && !policy.is_default) {
        std::cout << "worker_cpu_isa: spec=" << detail::trim_ascii(spec)
                  << " active=" << format_cpu_isa_mask(effective)
                  << " host=" << format_cpu_isa_mask(host) << std::endl;
    }
    return effective;
}

} // namespace ecm_platform
