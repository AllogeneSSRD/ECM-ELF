#pragma once

#include <algorithm>
#include <cstdint>

namespace ecm_opencl_stage1::param3 {

// One safe point per dispatch. Start with a short probe and limit growth while
// the device changes clocks. Very slow kernels may shrink to a single bit.
inline uint64_t next_batch_bits(uint64_t bits, double ms, unsigned long checkpoint_ms) {
    constexpr uint64_t max_bits = 65536;
    const double target = checkpoint_ms ? std::min(50.0, double(checkpoint_ms)) : 50.0;
    if (ms >= target * 0.8 && ms <= target * 1.2) return bits;
    const double ratio = std::min(4.0, target / std::max(0.001, ms));
    return std::clamp<uint64_t>(static_cast<uint64_t>(bits * ratio + 0.5), 1, max_bits);
}
} // namespace ecm_opencl_stage1::param3
