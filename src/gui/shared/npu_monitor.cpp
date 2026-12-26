#include "npu_monitor.h"

#include <windows.h>
#include <sdkddkver.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <string>
#include <utility>

#if defined(NTDDI_WIN11_GE)
#include <winternl.h>
#include <dxcore.h>
#include <d3dkmthk.h>
#include <wrl/client.h>
#endif

#if defined(NTDDI_WIN11_GE) && defined(ECM_GUI_HAS_XRT)
// XRT's Windows header defines NOMINMAX itself.
#undef NOMINMAX
#include <xrt/xrt_device.h>
#include <xrt/experimental/xrt_system.h>
#include <delayimp.h>
#include <charconv>
#include <cmath>
#include <cstring>

#include "io/json.h"

namespace {
constexpr char xrt_dll[] = "xrt_coreutil.dll";

HMODULE system_xrt_module() {
    // The delay imports share this module for the lifetime of the process.
    static const HMODULE module = LoadLibraryExW(L"xrt_coreutil.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    return module;
}

FARPROC WINAPI xrt_delay_hook(unsigned event, PDelayLoadInfo info) {
    if (event == dliNotePreLoadLibrary && std::strcmp(info->szDll, xrt_dll) == 0)
        return reinterpret_cast<FARPROC>(system_xrt_module());
    return nullptr;
}

bool resolve_xrt_imports() {
    if (!system_xrt_module()) return false;
    __try {
        return SUCCEEDED(__HrLoadAllImportsForDll(xrt_dll));
    } __except (GetExceptionCode() == VcppException(ERROR_SEVERITY_ERROR, ERROR_MOD_NOT_FOUND) ||
                GetExceptionCode() == VcppException(ERROR_SEVERITY_ERROR, ERROR_PROC_NOT_FOUND)
                ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
}
} // namespace

extern "C" const PfnDliHook __pfnDliNotifyHook2 = xrt_delay_hook;
#endif

namespace ecmgui {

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

std::optional<NpuSample> NpuMonitor::latest() const {
    std::lock_guard lock(mutex_);
    if (history_.empty()) return std::nullopt;
    return history_.back();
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

std::optional<std::uint64_t> resident_memory_bytes(IDXCoreAdapter1& adapter) {
    const auto state = DXCoreAdapterState::AdapterMemoryUsageBytes;
    const DXCoreMemoryQueryInput dedicated{0, DXCoreMemoryType::Dedicated};
    const DXCoreMemoryQueryInput shared{0, DXCoreMemoryType::Shared};
    DXCoreMemoryUsage local{}, system{};
    if (FAILED(adapter.QueryState(state, &dedicated, &local)) ||
        FAILED(adapter.QueryState(state, &shared, &system)) ||
        local.resident > std::numeric_limits<std::uint64_t>::max() - system.resident) return std::nullopt;
    return local.resident + system.resident;
}

#if defined(ECM_GUI_HAS_XRT)
ecm_results::json::Value xrt_platform(const xrt::device& device) {
    const auto report = ecm_results::json::parse(device.get_info<xrt::info::device::platform>());
    const auto& platforms = report.get("platforms").items;
    if (platforms.size() != 1) return {};
    return platforms.front();
}

std::optional<xrt::device> open_xrt_device(NpuInfo& info) {
    if (!resolve_xrt_imports()) return std::nullopt;
    try {
        // Pair XRT telemetry with the single Strix adapter selected by DXCore.
        if (xrt::system::enumerate_devices() != 1) return std::nullopt;
        xrt::device device{0u};
        const auto platform = xrt_platform(device);
        const auto& region = platform.get("static_region");
        const auto name = region.get("name").text();
        if (name != "NPU Strix") return std::nullopt;
        info.name = name;

        const auto text = region.get("total_columns").text();
        unsigned columns = 0;
        const auto end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, columns);
        if (result.ec == std::errc{} && result.ptr == end && columns > 0) info.total_columns = columns;
        return device;
    } catch (const std::exception&) {
        return std::nullopt;
    }
}

std::optional<double> xrt_power(const xrt::device& device) {
    try {
        const auto platform = xrt_platform(device);
        const auto text = platform.get("electrical").get("power_consumption_watts").text();
        double watts = 0;
        const auto end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, watts);
        if (result.ec == std::errc{} && result.ptr == end && std::isfinite(watts) && watts >= 0) return watts;
    } catch (const std::exception&) {
        // DXCore usage remains available if an XRT query fails.
    }
    return std::nullopt;
}
#endif
} // namespace
#endif

void NpuMonitor::run() {
#if defined(NTDDI_WIN11_GE)
    const DxCoreModule dxcore;
    auto adapter = find_strix_npu(dxcore.handle);
    if (!adapter) return;
    NpuInfo info;
#if defined(ECM_GUI_HAS_XRT)
    const auto xrt_device = open_xrt_device(info);
#endif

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
            sample.resident_memory_bytes = resident_memory_bytes(*adapter.Get());
            if (current && previous && *current >= *previous && elapsed > 0) {
                sample.utilization = std::min(100.0, 100.0 * (*current - *previous) / elapsed);
            }
            previous = current;
            previous_at = now;
#if defined(ECM_GUI_HAS_XRT)
            if (xrt_device) sample.power_w = xrt_power(*xrt_device);
#endif
            lock.lock();

            if (stopping_ || !active_) break;
            if (!history_.empty() && sample.ts_ms - history_.back().ts_ms > 2000) {
                history_.push_back({sample.ts_ms - 1000});
            }
            history_.push_back(sample);
            while (history_.size() > history_capacity) history_.pop_front();
        } while (!wake_.wait_until(lock, previous_at + sample_interval, [this] { return stopping_ || !active_; }));
    }
#endif
}

} // namespace ecmgui
