// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include "io/stage1_binary.h"
#include <filesystem>
#include <fstream>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#include <nmmintrin.h>
#endif

namespace ecm_prpcf {
inline std::string point_name(unsigned i) { return "X-" + std::to_string(i) + ".bin"; }

// Bind the file name (point index or proof power), exponent and base to
// the payload CRC. The final point is X_p, before modular division by 9.
inline std::string cache_header(unsigned p, const std::string& name) {
    return "ECM-PRPCF/1 M" + std::to_string(p) + " base=3 " + name + "\n";
}

// Large proof caches are scanned on restart and read again in tree order.
// Keep the exact Stage1 CRC32C format even on CPUs without SSE4.2.
inline uint32_t cache_crc(std::string_view bytes) {
#if defined(_MSC_VER) && defined(_M_X64)
    static const bool hardware = [] {
        int regs[4]{};
        __cpuid(regs, 1);
        return (regs[2] & (1 << 20)) != 0;
    }();
    if (hardware) {
        uint32_t crc = ~0u;
        while (bytes.size() >= 8) {
            uint64_t word;
            std::memcpy(&word, bytes.data(), sizeof(word));
            crc = uint32_t(_mm_crc32_u64(crc, word));
            bytes.remove_prefix(sizeof(word));
        }
        for (unsigned char b : bytes)
            crc = _mm_crc32_u8(crc, b);
        return ~crc;
    }
#endif
    return ecm_stage1_binary::crc32c(bytes);
}

inline std::string read_record(const std::filesystem::path& dir, unsigned p, const std::string& name,
                               size_t size) {
    const auto file = dir / name;
    if (!std::filesystem::exists(file)) return {};
    const auto prefix = cache_header(p, name);
    const auto length = prefix.size() + size + 4;
    if (std::filesystem::file_size(file) == length) {
        std::ifstream in(file, std::ios::binary);
        std::string bytes(length, '\0');
        if (!in.read(bytes.data(), std::streamsize(length)) || in.peek() != std::char_traits<char>::eof() ||
            in.bad())
            throw std::runtime_error("incomplete PRP cache read: " + file.u8string());
        ecm_stage1_binary::Reader r(bytes);
        if (r.take(prefix.size()) == prefix && r.left() == size + 4) {
            r.take(size);
            if (r.u32() == cache_crc(std::string_view(bytes).substr(0, bytes.size() - 4))) {
                bytes.erase(0, prefix.size());
                bytes.resize(size);
                return bytes;
            }
        }
    }
    return {};
}
} // namespace ecm_prpcf
