#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace ecmgui {

struct NpuInfo {
    std::string name;
    std::optional<unsigned> total_columns;
};

struct NpuSample {
    std::uint64_t ts_ms = 0;
    std::optional<double> utilization;
    std::optional<double> power_w;
    std::optional<std::uint64_t> resident_memory_bytes;
};

class NpuMonitor {
public:
    ~NpuMonitor();
    void start();
    void set_active(bool active);
    NpuInfo info() const;
    std::optional<NpuSample> latest() const;
    std::vector<NpuSample> history() const;

private:
    void run();

    mutable std::mutex mutex_;
    std::condition_variable wake_;
    NpuInfo info_;
    std::deque<NpuSample> history_;
    std::thread thread_;
    bool active_ = false;
    bool stopping_ = false;
};

} // namespace ecmgui
