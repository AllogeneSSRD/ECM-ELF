#include "npu_monitor.h"
#include "platform.h"

#include <windows.h>
#include <sdkddkver.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <locale>
#include <sstream>
#include <string>
#include <utility>

#if defined(NTDDI_WIN11_GE)
#include <winternl.h>
#include <dxcore.h>
#include <d3dkmthk.h>
#include <wrl/client.h>
#endif

namespace ecmgui_v2 {

NpuMonitor::~NpuMonitor() {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    wake_.notify_one();
    if (thread_.joinable()) thread_.join();
}

void NpuMonitor::start() {
    std::lock_guard lock(mutex_);
    if (!thread_.joinable()) thread_ = std::thread(&NpuMonitor::run, this);
}

void NpuMonitor::set_active(bool active) {
    std::lock_guard lock(mutex_);
    if (active == active_) return;
    active_ = active;
    wake_.notify_one();
}

NpuInfo NpuMonitor::info() const {
    std::lock_guard lock(mutex_);
    return info_;
}

std::vector<NpuSample> NpuMonitor::history() const {
    std::lock_guard lock(mutex_);
    return {history_.begin(), history_.end()};
}

#if defined(NTDDI_WIN11_GE)
namespace {
using Microsoft::WRL::ComPtr;
using Clock = std::chrono::steady_clock;
constexpr auto sample_interval = std::chrono::seconds(1);
// The longest chart covers 120 seconds.
constexpr std::size_t history_capacity = 122;

struct DxCoreModule {
    HMODULE handle = LoadLibraryExW(L"dxcore.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    ~DxCoreModule() { if (handle) FreeLibrary(handle); }
};

ComPtr<IDXCoreAdapter1> find_strix_npu(HMODULE dxcore) {
    if (!dxcore) return {};
    auto create_factory = reinterpret_cast<HRESULT (WINAPI*)(REFIID, void**)>(
        GetProcAddress(dxcore, "DXCoreCreateAdapterFactory"));
    auto enumerate = reinterpret_cast<PFND3DKMT_ENUMADAPTERS3>(
        GetProcAddress(GetModuleHandleW(L"gdi32.dll"), "D3DKMTEnumAdapters3"));
    ComPtr<IDXCoreAdapterFactory> factory;
    if (!create_factory || !enumerate || FAILED(create_factory(IID_PPV_ARGS(factory.GetAddressOf())))) return {};

    // The AMD MCDM NPU need not appear in the DXCore ML workload list.
    D3DKMT_ENUMADAPTERS3 request{};
    request.Filter.IncludeComputeOnly = true;
    if (enumerate(&request) < 0 || !request.NumAdapters) return {};
    std::vector<D3DKMT_ADAPTERINFO> adapters(request.NumAdapters);
    request.pAdapters = adapters.data();
    if (enumerate(&request) < 0) return {};
    adapters.resize(request.NumAdapters);

    ComPtr<IDXCoreAdapter1> found;
    unsigned matches = 0;
    for (const auto& entry : adapters) {
        D3DKMT_CLOSEADAPTER close{entry.hAdapter};
        D3DKMTCloseAdapter(&close);

        ComPtr<IDXCoreAdapter1> adapter;
        if (FAILED(factory->GetAdapterByLuid(entry.AdapterLuid, adapter.GetAddressOf()))) continue;
        DXCoreHardwareID id{};
        if (FAILED(adapter->GetProperty(DXCoreAdapterProperty::HardwareID, &id)) ||
            id.vendorID != 0x1022 || id.deviceID != 0x17f0) continue;
        ++matches;
        const std::uint32_t physical_index = 0;
        std::uint32_t engine_count = 0;
        if (SUCCEEDED(adapter->GetPropertyWithInput(DXCoreAdapterProperty::AdapterEngineCount,
                                                    &physical_index, &engine_count)) && engine_count == 1) {
            found = std::move(adapter);
        }
    }
    // A platform estimate can only be paired with an unambiguous local NPU.
    return matches == 1 ? found : ComPtr<IDXCoreAdapter1>{};
}

std::optional<std::uint64_t> running_time(IDXCoreAdapter1& adapter) {
    const DXCoreEngineQueryInput input{{0, 0}, 0};
    DXCoreEngineQueryOutput data{};
    if (FAILED(adapter.QueryState(DXCoreAdapterState::AdapterEngineRunningTimeMicroseconds, &input, &data)))
        return std::nullopt;
    return data.runningTime;
}

std::string xrt_platform_command() {
    char system_directory[MAX_PATH];
    const auto length = GetSystemDirectoryA(system_directory, MAX_PATH);
    if (!length || length >= MAX_PATH) return {};
    const auto path = std::string(system_directory, length) + "\\AMD\\xrt-smi.exe";
    const auto attributes = GetFileAttributesA(path.c_str());
    if (attributes == INVALID_FILE_ATTRIBUTES || (attributes & FILE_ATTRIBUTE_DIRECTORY)) return {};
    return '"' + path + "\" examine --batch --report platform";
}

bool read_xrt_report(const std::string& command, NpuSample& sample, NpuInfo* info = nullptr) {
    if (command.empty()) return false;
    std::string output;
    int exit_code = -1;
    if (!ecmgui::run_capture(command, output, exit_code, 1000) || exit_code != 0) return false;
    std::istringstream report(output);
    std::string line;
    unsigned platforms = 0, partitions = 0;
    enum class Section { other, platform, partitions } section = Section::other;
    while (std::getline(report, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == "Platform") {
            ++platforms;
            section = Section::platform;
        } else if (line == "AIE Partitions") {
            ++partitions;
            section = Section::partitions;
        } else if (line.compare(0, 3, "---") == 0) {
            section = Section::other;
        }
        const auto first = line.find_first_not_of(" \t");
        const auto colon = line.find(':');
        if (first == line.npos || colon == line.npos || first >= colon) continue;
        const auto last = line.find_last_not_of(" \t", colon - 1);
        const auto key = line.substr(first, last - first + 1);
        const auto value_start = line.find_first_not_of(" \t", colon + 1);
        if (value_start == line.npos) continue;
        const auto value = line.substr(value_start, line.find_last_not_of(" \t") - value_start + 1);
        std::istringstream field(value);
        field.imbue(std::locale::classic());
        std::string unit, remainder;
        if (section == Section::platform && key == "Estimated Power") {
            double watts;
            if (field >> watts >> unit && unit == "Watts" && !(field >> remainder) &&
                std::isfinite(watts) && watts >= 0) sample.power_w = watts;
        } else if (section == Section::platform && info && key == "Name") {
            info->name = value;
        } else if (section == Section::platform && info && key == "Total Columns") {
            int columns;
            if (field >> columns && columns > 0 && !(field >> remainder)) info->total_columns = columns;
        } else if (section == Section::partitions && key == "Total Memory Usage") {
            double amount;
            if (field >> amount >> unit && !(field >> remainder) && std::isfinite(amount) && amount >= 0 &&
                (unit == "B" || unit == "KB" || unit == "MB" || unit == "GB")) sample.memory_usage = value;
        }
    }
    if (partitions != 1) sample.memory_usage.clear();
    if (platforms == 1) return true;
    sample.power_w.reset();
    sample.memory_usage.clear();
    if (info) *info = {};
    return false;
}
} // namespace
#endif

void NpuMonitor::run() {
#if defined(NTDDI_WIN11_GE)
    const DxCoreModule dxcore;
    auto adapter = find_strix_npu(dxcore.handle);
    if (!adapter) return;
    const auto command = xrt_platform_command();
    const auto telemetry = command.empty() ? std::string{} : command + " aie-partitions";
    NpuInfo info;
    NpuSample startup;
    read_xrt_report(command, startup, &info);

    std::unique_lock lock(mutex_);
    info_ = std::move(info);
    while (!stopping_) {
        wake_.wait(lock, [this] { return active_ || stopping_; });
        if (stopping_) break;

        std::optional<std::uint64_t> previous;
        Clock::time_point previous_at{};
        do {
            lock.unlock();
            const auto now = Clock::now();
            const auto elapsed = std::chrono::duration<double, std::micro>(now - previous_at).count();
            const auto current = running_time(*adapter.Get());
            NpuSample sample;
            sample.ts_ms = GetTickCount64();
            if (current && previous && *current >= *previous && elapsed > 0) {
                sample.utilization = std::min(100.0, 100.0 * (*current - *previous) / elapsed);
            }
            previous = current;
            previous_at = now;
            if (!read_xrt_report(telemetry, sample)) read_xrt_report(command, sample);
            lock.lock();

            if (stopping_ || !active_) break;
            if (!history_.empty() && sample.ts_ms - history_.back().ts_ms > 2000) {
                history_.push_back({sample.ts_ms - 1000, std::nullopt, std::nullopt});
            }
            history_.push_back(sample);
            while (history_.size() > history_capacity) history_.pop_front();
        } while (!wake_.wait_until(lock, previous_at + sample_interval, [this] { return stopping_ || !active_; }));
    }
#endif
}

} // namespace ecmgui_v2
