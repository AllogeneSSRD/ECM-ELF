#pragma once

#include "platform/host_memory.h"
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string_view>

namespace ecm_edwards_memory {
constexpr uint64_t mib = 1024 * 1024;
constexpr uint64_t mb = 1000 * 1000;

inline uint64_t configured_budget(uint64_t available, unsigned limit_mb) {
    return limit_mb ? (std::min)(available, uint64_t(limit_mb) * mb) : available;
}

inline uint64_t configured_budget_mib(uint64_t available, uint64_t limit_mib) {
    return limit_mib ? (std::min)(available, limit_mib * mib) : available;
}

inline uint64_t scalar_preparation_bytes(uint64_t bound) {
    // Budget the GMP product tree, multiplication scratch and cache I/O before
    // the exact bit count is known. Stage1 supports B1 up to 5e9.
    return 4 * mib + 2 * bound;
}

inline uint64_t batch_host_bytes(uint32_t curves, size_t modulus_bits) {
    // Curve outcomes and serialized checkpoint/result buffers can coexist.
    return 2 * mib + uint64_t(curves) * (512 + 16 * ((uint64_t(modulus_bits) + 7) / 8));
}

inline std::optional<uint64_t> host_free_bytes() {
    return ecm_platform::host_free_bytes();
}

inline uint64_t usable_bytes(uint64_t free_bytes, uint64_t minimum_reserve) {
    return ecm_platform::usable_host_bytes(free_bytes, minimum_reserve);
}

// Limits are optional upper bounds for reproducing memory pressure without allocating it.
inline uint64_t cap_budget(uint64_t budget, const char* limit_name) {
    const char* text = std::getenv(limit_name);
    if (!text || !*text)
        return budget;
    const std::string_view value(text);
    uint64_t limit = 0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, limit);
    if (parsed.ec != std::errc{} || parsed.ptr != end || limit > std::numeric_limits<uint64_t>::max() / mib)
        return budget;
    return (std::min)(budget, limit * mib);
}
inline uint64_t ntt_host_budget() {
    const auto free = host_free_bytes();
    return cap_budget(free ? usable_bytes(*free, 64 * mib) : UINT64_MAX, "ECM_EDWARDS_NTT_HOST_LIMIT_MIB");
}
} // namespace ecm_edwards_memory
