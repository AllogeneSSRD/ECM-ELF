#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

namespace ecmgui { class GpuMonitor; }

namespace ecmgui {
class NpuMonitor;

struct TelemetryCursor {
    std::uint64_t after;
    bool background;
};
// Both the WebView bridge and WorkerWeb accept the same suffix after "?after=".
std::optional<TelemetryCursor> parse_telemetry_cursor(std::string_view text);

// Shared by all tabs of a WorkerWeb instance. The first read starts sampling.
// Do not keep querying system counters after the last subscriber has left.
class WorkerTelemetry {
public:
    WorkerTelemetry(const ecmgui::GpuMonitor& gpu, const NpuMonitor& npu) : gpu_(gpu), npu_(npu) {}
    ~WorkerTelemetry();
    std::string read(std::optional<std::uint64_t> after=std::nullopt, bool background=false);
    // The desktop can keep collecting while its WebView is suspended.
    void keep_alive(std::chrono::seconds interval);
    bool watching() const;
private:
    using Clock = std::chrono::steady_clock;
    void renew_locked(std::chrono::seconds duration);
    void run();

    const ecmgui::GpuMonitor& gpu_;
    const NpuMonitor& npu_;
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    std::thread sampler_;
    Clock::time_point until_{};
    bool stopping_ = false;
    struct Sample { std::uint64_t sequence; std::string json; };
    std::deque<Sample> history_;
    std::size_t retained_bytes_=0;
    std::uint64_t sequence_=0;
};
} // namespace ecmgui
