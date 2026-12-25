#pragma once
#include <filesystem>

namespace ecm_io {
// A task owns its whole resource. Unlike queue workers, two tasks never
// share one carrier. The carrier path and POSIX lock family must match
// the original writer, including during an upgrade.
class ExclusiveLease {
    struct State;
    State* state_ = nullptr;
    std::string checkpoint_;
    enum class Kind { Task, Checkpoint };
    bool try_open(std::filesystem::path marker, Kind);

  public:
    ExclusiveLease() = default;
    explicit ExclusiveLease(const std::filesystem::path& resource) { acquire(resource); }
    ExclusiveLease(const ExclusiveLease&) = delete;
    ExclusiveLease& operator=(const ExclusiveLease&) = delete;
    ~ExclusiveLease() { release(); }

    // Task ownership uses <resource>.owner.lock, including maintenance.
    void acquire(const std::filesystem::path& resource);
    // Legacy direct and Stage1 batch checkpoints use <checkpoint>.lock.
    bool try_checkpoint(const std::filesystem::path& checkpoint, bool fail_on_error = false);
    const std::string& checkpoint() const { return checkpoint_; }
    void release() noexcept;
};
} // namespace ecm_io
