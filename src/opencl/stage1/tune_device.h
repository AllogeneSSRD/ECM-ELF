#pragma once

#include "opencl/ntt/runtime.h"
#include <charconv>
#include <string>
#include <string_view>

namespace ecm_opencl_stage1 {
inline ecm_opencl::ntt::Word tune_identity_hash(std::string_view identity) {
    ecm_opencl::ntt::Word hash = 14695981039346656037ULL;
    for (const unsigned char c : identity) {
        hash ^= c;
        hash *= 1099511628211ULL;
    }
    return hash;
}

inline std::string tune_device_key(const ecm_opencl::ntt::DeviceInfo& device) {
    const auto normalize = [](std::string_view text) {
        std::string label;
        bool space = false;
        for (const char c : text) {
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                space = !label.empty();
                continue;
            }
            if (space)
                label += ' ';
            label += c >= 'A' && c <= 'Z' ? char(c - 'A' + 'a') : c;
            space = false;
        }
        return label;
    };
    // Timing records travel with the GPU model. Re-enumerating plans under
    // the current driver and memory limits decides which plans can run.
    const auto vendor =
        device.vendor_id ? std::to_string(device.vendor_id) : normalize(device.vendor);
    const auto hash =
        tune_identity_hash("opencl-stage1-device-v1\n" + vendor + '\n' + normalize(device.name) +
                           '\n' + std::to_string(device.compute_units));
    char hex[16];
    const auto end = std::to_chars(hex, hex + sizeof(hex), hash, 16).ptr;
    return {hex, end};
}
} // namespace ecm_opencl_stage1
