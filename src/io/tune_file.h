#pragma once

#include "io/files.h"
#include <optional>

namespace ecm_io {
inline constexpr size_t tune_file_limit = 64 * 1024 * 1024;

// Readers open one snapshot and allow atomic replacement while reading it.
// Only a missing file is represented by nullopt.
std::optional<std::string> read_tune_file(const std::filesystem::path& path);

// Keep the writer alive from the reload through the atomic replacement.
// Measurement and other slow work belong outside this scope.
class TuneFileWriter {
    std::filesystem::path path_;
    FileLock lock_;

public:
    explicit TuneFileWriter(const std::filesystem::path& path);
    std::optional<std::string> read() const { return read_tune_file(path_); }
    void write(const std::string& bytes) const;
};
} // namespace ecm_io
