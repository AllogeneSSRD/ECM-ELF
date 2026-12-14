#pragma once

#include <string>
#include <string_view>

namespace cgbn::opencl {
struct ProgramCachePaths {
    std::string named;
    std::string legacy;
};

// The tag is descriptive only. Keep the complete existing device/source/options hash.
inline ProgramCachePaths program_cache_paths(std::string dir, std::string_view tag,
                                             const std::string& hash) {
    if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir += '/';
    std::string name;
    for (const char c : tag.substr(0, 64)) {
        const bool safe = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                          (c >= '0' && c <= '9') || c == '_' || c == '-';
        name += safe ? c : '_';
    }
    if (name.empty()) name = "opencl";
    return {dir + name + "-" + hash + ".bin", dir + "opencl_" + hash + ".bin"};
}
} // namespace cgbn::opencl
