#pragma once
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>

namespace ecm_results {
// The owning task persists this cursor and the exact batch before writing output.
struct AppendCheckpoint {
    static constexpr uint64_t anchor_bytes = 256;
    bool pending = false;
    uint64_t offset = 0;
    std::string anchor;

    bool valid() const {
        return pending ? anchor.size() == (offset < anchor_bytes ? offset : anchor_bytes)
                       : !offset && anchor.empty();
    }
};

void append_checkpointed(const std::filesystem::path&, const std::string& batch,
                         AppendCheckpoint&, const std::function<void()>& save,
                         const std::function<void()>& acknowledge, bool adopt = false,
                         const std::function<bool()>& still_pending = {});
} // namespace ecm_results
