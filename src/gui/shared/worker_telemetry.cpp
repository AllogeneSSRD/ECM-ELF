#include "worker_telemetry.h"
#include "npu_monitor.h"
#include "gpu_monitor.h"
#include "io/json.h"
#include "platform/cpu_inventory.h"

#include <windows.h>
#include <psapi.h>
#include <pdh.h>
#include <pdhmsg.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

namespace ecmgui {
namespace {
using Json = ecm_results::json::Value;
using namespace std::chrono_literals;

Json number(double value) {
    return std::isfinite(value) ? Json::number(std::to_string(value)) : Json{};
}
template<typename T> Json integer(T value) {
    return Json::number(std::to_string(value));
}
Json device(const std::string& id, const std::string& kind, const std::string& name) {
    Json out;
    out.type = 'o';
    out.set("id", Json::string(id));
    out.set("kind", Json::string(kind));
    out.set("name", Json::string(name));
    return out;
}

struct Times {
    unsigned long long total, idle;
    static std::optional<Times> sample() {
        FILETIME idle{}, kernel{}, user{};
        // On multi-group hosts this API covers only the caller's primary group.
        if (GetActiveProcessorGroupCount() != 1 || !GetSystemTimes(&idle, &kernel, &user)) return {};
        const auto ticks = [](FILETIME v) {
            return (static_cast<unsigned long long>(v.dwHighDateTime) << 32) | v.dwLowDateTime;
        };
        return Times{ticks(kernel) + ticks(user), ticks(idle)};
    }
};

// Processor Information uses group,logical-index instance names. Retain these
// names so hybrid CPUs and multi-group machines never get fictitious core IDs.
class ProcessorLoad {
public:
    ProcessorLoad() {
        if (PdhOpenQueryW(nullptr, 0, &query_) == ERROR_SUCCESS &&
            PdhAddEnglishCounterW(query_, L"\\Processor Information(*)\\% Processor Time", 0, &counter_) != ERROR_SUCCESS)
            counter_ = nullptr;
    }
    ~ProcessorLoad() { if (query_) PdhCloseQuery(query_); }
    ProcessorLoad(const ProcessorLoad&) = delete;
    ProcessorLoad& operator=(const ProcessorLoad&) = delete;

    void sample(Json& cpu) {
        auto next = Times::sample();
        if (next && last_ && next->total > last_->total && next->idle >= last_->idle) {
            const auto elapsed = next->total - last_->total, idle = next->idle - last_->idle;
            if (elapsed >= idle) cpu.set("load", number(100.0 * static_cast<double>(elapsed-idle) / static_cast<double>(elapsed)));
        }
        last_ = next;
        if (!counter_ || PdhCollectQueryData(query_) != ERROR_SUCCESS) return;
        DWORD bytes=0, count=0;
        if (PdhGetFormattedCounterArrayW(counter_, PDH_FMT_DOUBLE, &bytes, &count, nullptr) != PDH_MORE_DATA ||
            !bytes || bytes > 1024 * 1024) return;
        values_.resize((bytes + sizeof(Item) - 1) / sizeof(Item));
        if (PdhGetFormattedCounterArrayW(counter_, PDH_FMT_DOUBLE, &bytes, &count, values_.data()) != ERROR_SUCCESS ||
            count > values_.size()) return;
        Json lanes;
        lanes.type = 'o';
        for (DWORD i=0; i<count; ++i) {
            const auto& item=values_[i];
            const auto& v=item.FmtValue;
            if (!item.szName || (v.CStatus != PDH_CSTATUS_VALID_DATA && v.CStatus != PDH_CSTATUS_NEW_DATA) ||
                !std::isfinite(v.doubleValue)) continue;
            const std::wstring_view name(item.szName);
            const double usage=std::clamp(v.doubleValue, 0., 100.);
            if (name==L"_Total") cpu.set("load", number(usage));
            else if (!name.empty() && name.find_first_not_of(L"0123456789,")==name.npos) {
                std::string label;
                for (auto ch : name) label.push_back(static_cast<char>(ch));
                lanes.set(label, integer(std::lround(usage)));
            }
        }
        if (!lanes.members.empty()) cpu.set("logical_load", std::move(lanes));
    }
private:
    using Item=PDH_FMT_COUNTERVALUE_ITEM_W;
    PDH_HQUERY query_ = nullptr;
    PDH_HCOUNTER counter_ = nullptr;
    std::vector<Item> values_;
    std::optional<Times> last_;
};

Json memory_sample() {
    auto memory=device("ram","memory","RAM");
    MEMORYSTATUSEX info{};
    info.dwLength=sizeof(info);
    if (GlobalMemoryStatusEx(&info) && info.ullTotalPhys && info.ullTotalPhys >= info.ullAvailPhys) {
        const auto used=info.ullTotalPhys-info.ullAvailPhys;
        memory.set("total_mib",integer(info.ullTotalPhys >> 20));
        memory.set("used_mib",integer(used >> 20));
        memory.set("available_mib",integer(info.ullAvailPhys >> 20));
        memory.set("load",number(100. * static_cast<double>(used) / static_cast<double>(info.ullTotalPhys)));
    }
    PERFORMANCE_INFORMATION perf{};
    if (GetPerformanceInfo(&perf,sizeof(perf)) && perf.PageSize) {
        const auto mib=[&](SIZE_T pages) {
            return integer((static_cast<unsigned long long>(pages)*perf.PageSize)>>20);
        };
        memory.set("commit_mib",mib(perf.CommitTotal));
        memory.set("commit_limit_mib",mib(perf.CommitLimit));
        memory.set("commit_peak_mib",mib(perf.CommitPeak));
        memory.set("cache_mib",mib(perf.SystemCache));
        memory.set("kernel_mib",mib(perf.KernelTotal));
    }
    return memory;
}

bool recent(Json& row, unsigned long long at) {
    const auto now=GetTickCount64();
    const auto age=now>at?now-at:0;
    row.set("age_ms",integer(age));
    return at && age <= 3500;
}

void accelerators(Json& list, const ecmgui::GpuMonitor& gpu, const NpuMonitor& npu) {
    for (const auto& info : gpu.devices()) {
        auto row=device("gpu"+std::to_string(info.index),"gpu",info.name);
        row.set("index",integer(info.index));
        if (info.cores > 0) row.set("cores",integer(info.cores));
        if (info.mem_total_mb) row.set("total_mib",integer(info.mem_total_mb));
        ecmgui::GpuSample sample;
        if (gpu.latest(info.index,sample) && sample.valid && recent(row,sample.ts_ms)) {
            if (sample.has_util) {
                row.set("load",integer(sample.util_gpu));
                row.set("memory_busy",integer(sample.util_mem));
            }
            if (sample.has_sm) row.set("clock_mhz",integer(sample.clock_sm_mhz));
            if (sample.has_mem_clock) row.set("memory_clock_mhz",integer(sample.clock_mem_mhz));
            if (sample.has_power) row.set("power_w",number(sample.power_w));
            if (sample.has_limit) row.set("limit_w",number(sample.power_limit_w));
            if (sample.has_temp) row.set("temp_c",integer(sample.temp_c));
            if (sample.has_memory) row.set("used_mib",integer(sample.mem_used_mb));
            if (sample.has_throttle) row.set("throttle",Json::string(gpu.throttle_text(sample.throttle_reasons)));
        }
        list.items.push_back(std::move(row));
    }
    if (const auto sample=npu.latest()) {
        const auto info=npu.info();
        auto row=device("npu0","npu",info.name.empty()?"NPU":info.name);
        if (info.total_columns) row.set("columns",integer(*info.total_columns));
        if (recent(row,sample->ts_ms)) {
            if (sample->utilization) row.set("load",number(*sample->utilization));
            if (sample->power_w) row.set("power_w",number(*sample->power_w));
            if (sample->resident_memory_bytes) row.set("used_mib",integer(*sample->resident_memory_bytes >> 20));
        }
        list.items.push_back(std::move(row));
    }
}
} // namespace

WorkerTelemetry::~WorkerTelemetry() {
    {
        std::lock_guard lock(mutex_);
        stopping_=true;
    }
    wake_.notify_one();
    if (sampler_.joinable()) sampler_.join();
}

std::optional<TelemetryCursor> parse_telemetry_cursor(std::string_view text) {
    constexpr std::string_view suffix="&background=1";
    const bool background=text.size()>=suffix.size() && text.substr(text.size()-suffix.size())==suffix;
    if (background) text.remove_suffix(suffix.size());
    if (text.empty() || text.size()>20) return std::nullopt;
    std::uint64_t after=0;
    const auto parsed=std::from_chars(text.data(),text.data()+text.size(),after);
    if (parsed.ec!=std::errc{} || parsed.ptr!=text.data()+text.size()) return std::nullopt;
    return TelemetryCursor{after,background};
}

void WorkerTelemetry::renew_locked(std::chrono::seconds duration) {
    if (!sampler_.joinable()) sampler_=std::thread(&WorkerTelemetry::run,this);
    const auto now=Clock::now();
    if (now>=until_) {
        history_.clear();
        retained_bytes_=0;
    }
    // A foreground tab must not shorten another viewer's lease.
    if (now + duration > until_) until_=now+duration;
    wake_.notify_one();
}

void WorkerTelemetry::keep_alive(std::chrono::seconds interval) {
    std::lock_guard lock(mutex_);
    renew_locked(interval + 5s);
}

std::string WorkerTelemetry::read(std::optional<std::uint64_t> after, bool background) {
    std::lock_guard lock(mutex_);
    // Hidden browser timers can be batched at one minute. Keep the bounded
    // sample ring available until the next read, even with that delay.
    renew_locked(background ? 75s : 10s);
    if (!after) return history_.empty()?R"({"schema":3,"waiting":true,"devices":[]})":history_.back().json;
    if (history_.empty()) return R"({"schema":3,"waiting":true,"samples":[]})";
    // A late client gets the same coordinates as an existing viewer. On a
    // reconnect to a fresh sampler an older cursor can exceed its sequence.
    const auto last=history_.back().sequence;
    const auto cursor=*after>last?0:*after;
    std::string response=R"({"schema":3,"sequence":)"+std::to_string(last)+R"(,"samples":[)";
    for (const auto& sample : history_) {
        if (sample.sequence<=cursor) continue;
        if (response.back()!= '[') response+=',';
        response+=sample.json;
    }
    return response+"]}";
}

bool WorkerTelemetry::watching() const {
    std::lock_guard lock(mutex_);
    return Clock::now()<until_;
}

void WorkerTelemetry::run() {
    const auto info=ecm_platform::detect_cpu_inventory();
    std::unique_lock lock(mutex_);
    while (!stopping_) {
        wake_.wait(lock,[&]{return stopping_ || Clock::now()<until_;});
        if (stopping_) break;
        lock.unlock();
        ProcessorLoad load;
        lock.lock();
        while (!stopping_ && Clock::now()<until_) {
            const auto start=Clock::now();
            lock.unlock();
            auto cpu=device("cpu","cpu",info.name.empty()?"CPU":info.name);
            if (info.cores) cpu.set("cores",integer(info.cores));
            if (info.threads) cpu.set("threads",integer(info.threads));
            if (info.mhz) cpu.set("nominal_mhz",integer(info.mhz));
            for (size_t i=0;i<info.caches.size();++i) {
                if (info.caches[i].total_kib)
                    cpu.set("l"+std::to_string(i+1)+"_kib",integer(info.caches[i].total_kib));
            }
            load.sample(cpu);
            Json list; list.type='a';
            list.items.push_back(std::move(cpu));
            list.items.push_back(memory_sample());
            accelerators(list,gpu_,npu_);
            const auto epoch=std::chrono::system_clock::now().time_since_epoch();
            Json sample; sample.type='o';
            sample.set("schema",integer(3));
            sample.set("sample_ms",integer(std::chrono::duration_cast<std::chrono::milliseconds>(epoch).count()));
            sample.set("devices",std::move(list));
            std::string snapshot=sample.dump();
            lock.lock();
            retained_bytes_+=snapshot.size();
            history_.push_back({++sequence_,std::move(snapshot)});
            while (history_.size()>180 || (history_.size()>1 && retained_bytes_>1024*1024)) {
                retained_bytes_-=history_.front().json.size();
                history_.pop_front();
            }
            wake_.wait_until(lock,start+1s,[&]{return stopping_;});
        }
    }
}
} // namespace ecmgui
