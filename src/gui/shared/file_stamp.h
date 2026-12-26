#pragma once
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

namespace ecmgui {
// Compare the full file, including changes with equal size and modification time.
struct FileStamp {
    bool exists = false;
    long long size = 0;
    long long mtime = 0;
    std::uint64_t hash = 0;
};
inline std::uint64_t stamp_hash_bytes(std::uint64_t hash, const char *data, std::size_t size) {
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= static_cast<unsigned char>(data[i]);
        hash *= 1099511628211ull;
    }
    return hash;
}

inline bool stamp_file(const std::string &path, FileStamp &out) {
    out = FileStamp();
    const auto native=std::filesystem::u8path(path);
    std::error_code error;
    out.exists=std::filesystem::exists(native,error);
    if(!out.exists||error)return false;
    const auto bytes=std::filesystem::file_size(native,error);
    if(error)return false;
    const auto modified=std::filesystem::last_write_time(native,error);
    if(error)return false;
    out.size=static_cast<long long>(bytes);
    out.mtime=static_cast<long long>(modified.time_since_epoch().count());
    std::ifstream in(native, std::ios::binary);
    if (!in) return false;
    std::uint64_t hash = 14695981039346656037ull;
    long long size = 0;
    char buffer[8192];
    while (in.read(buffer, sizeof(buffer)) || in.gcount() > 0) {
        const std::streamsize count = in.gcount();
        size += count;
        hash = stamp_hash_bytes(hash, buffer, static_cast<std::size_t>(count));
    }
    if (in.bad() || size != out.size) return false;
    out.hash = hash;
    return true;
}

 } // namespace ecmgui
