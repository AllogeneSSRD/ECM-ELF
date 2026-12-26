#pragma once
#include "io/json.h"
#include <windows.h>
#include <string>
#include <vector>

namespace ecmgui {
namespace go_json = ecm_results::json;
inline constexpr int elkies_backend = 3;
inline constexpr ULONGLONG elkies_deadline_ms = 180000;
struct OrderInput { std::string factor, sigma, gp; int profile = 0, backend = 0; };
inline unsigned order_sigma_minimum(int profile) { return profile == 0 ? 6u : 1u; }
bool valid_order_input(const OrderInput&, std::string& error);
std::string find_order_gp();
std::string order_executable();
struct OrderRecord { OrderInput input; std::string label, source; size_t line = 0; };
std::vector<OrderRecord> read_order_result(const std::string& raw, const std::string& source, size_t line, size_t& skipped);
std::vector<OrderRecord> read_order_records(const std::string& path, std::string& error);
std::vector<std::string> discover_order_files(const std::string& directory, const std::vector<std::string>& configured = {});

class GroupOrderJob {
public:
    GroupOrderJob() = default;
    GroupOrderJob(const GroupOrderJob&) = delete;
    GroupOrderJob& operator=(const GroupOrderJob&) = delete;
    ~GroupOrderJob() { cancel(); }
    bool start(const OrderInput&, const std::string& helper);
    bool poll();
    void cancel();
    bool busy() const { return process_ != nullptr; }
    DWORD pid() const { return process_ ? GetProcessId(process_) : 0; }
    std::string error, signature;
    go_json::Value result;
    OrderInput snapshot;
    double input_digits = 0, input_bits = 0;
private:
    HANDLE process_ = nullptr, job_ = nullptr;
    std::wstring request_, output_;
    unsigned long long started_ = 0, phase_started_ = 0;
    bool gp_phase_ = false;
    std::string helper_, fallback_;
    void cleanup();
    void stop();
    void launch(bool gp);
    bool gp_failed(const std::string& reason);
    bool native_interrupted(const std::string& reason);
};
std::string order_signature(const OrderInput&);
} // namespace ecmgui
