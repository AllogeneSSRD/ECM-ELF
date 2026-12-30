#pragma once

#include "../shared/worker_display.h"
#include "../shared/worker_telemetry.h"
#include "../shared/npu_monitor.h"
#include "../shared/gpu_monitor.h"
#include "../shared/gpu_clocks.h"
#include "../shared/gpu_clock_automation.h"
#include "../shared/gpu_details.h"
#include "../shared/worktodo_gen.h"
#include "../shared/probability_planner.h"
#include "../shared/group_order_job.h"
#include "../shared/primenet_manager.h"
#include <map>
#include <optional>
#include <set>

namespace ecmgui_v3 {
using Value = ecm_results::json::Value;
struct Options {
    bool smoke = false, preview = false, monitor = false, no_web = false, no_autostart = false, no_sensors = false;
    bool no_elevate = false, elevated = false;
    DWORD elevation_error = 0;
    int port = 0;
    std::string workflow;
    std::filesystem::path profile;
};

ecmgui::WorkerWeb::Asset asset(std::string_view path);
bool is_project_link(std::wstring_view uri);

struct WindowSettings {
    int x = CW_USEDEFAULT, y = CW_USEDEFAULT;
    int width = 1280, height = 850;
    bool maximized = false;
};

class Station final : public ecmgui::Workflow {
public:
    using DraftConflict = std::string (*)(HWND);
    explicit Station(Options options, DraftConflict drafts = nullptr);
    ~Station() override;
    std::wstring caption(const std::string& key) const;
    std::wstring result_filter(bool executable = false) const;
    void tick();
    void keep_monitoring(unsigned seconds);
    bool minimize_on_close() const;
    void remember_window(const WindowSettings& window);
    void begin_exit();
    void cancel_exit();
    // Called exclusively by the trusted embedded document, on the Win32 thread.
    std::string message(HWND owner, const std::string& input, DraftConflict conflict = nullptr);
    const Options& options() const { return options_; }
    const std::string& url() const { return url_; }
    std::optional<WindowSettings> take_window_settings() {
        auto settings = pending_window_;
        pending_window_.reset();
        return settings;
    }
private:
    std::map<std::string, std::wstring> captions_;
    struct Reply {
        int code;
        std::string body = "null";
    };
    Reply request(HWND owner, const std::string& method, const std::string& path, const Value& payload,
                  DraftConflict conflict);
    Reply web_tool_request(const std::string& method, const std::string& path, const Value& payload);
    Reply queue_file(int worker);
    Reply report_file(const Value& payload);
    void workflow_event(Event event, int index) override;
    void sync_launch_settings(DraftConflict drafts);
    unsigned long long external_revision_ = 0;
    void load(const std::string& path, bool start, bool apply_window = true);
    static WindowSettings window_settings(const ecm_config::TomlFile& file);
    std::optional<WindowSettings> pending_window_;
    Value saved_window_;
    void remember() const;
    void configure_web(bool enabled);
    void publish(unsigned long long now);
    Value local_state() const;
    Value settings(int worker) const;
    void save_settings(const Value& draft, const std::string& destination = {});
    void create_workflow(const ecm_config::TomlFile& file, const std::string& destination);
    void refresh_archive(bool force);
    Reply task_board(const Value& payload);
    Reply history(const Value& payload, bool local);
    // Row positions are valid only within one source revision.
    struct HistoryIndex {
        unsigned long long revision = 0;
        std::map<std::string, std::vector<size_t>> targets;
    } history_workflow_, history_imports_;
    std::string archive(const ecmgui::ResultStore& store, bool local) const;
    void post_notice(const std::string& text);

    // GPU clocks + auto policy
    Reply clock_request(const Value& payload);
    void tick_gpu_clocks();
    void clock_failure(int index, const char* action, int error, const std::string& detail,
                       ecmgui::ClockRange range = {});
    Value clock_failures_;
    unsigned long long clock_event_id_ = 0;
    bool save_gpu_clock_range(const std::string& uuid, ecmgui::ClockRange range, bool automatic, std::string& error);
    void reload_clock_profiles();

    // Worktodo generator
    Reply generator_request(const std::string& method, const std::string& path, const Value& payload);

    // ECM probability & t-level
    Reply probability_request(const std::string& method, const std::string& path, const Value& payload);

    // Group order analysis
    Reply group_order_request(HWND owner, const std::string& method, const std::string& path, const Value& payload, bool remote = false);
    void tick_group_order();
    Value group_order_state(bool remote = false) const;

    // PrimeNet full management
    Reply primenet_request(const std::string& method, const std::string& path, const Value& payload);
    Value primenet_state() const;

    ecmgui::ResultStore imported_;
    unsigned long long result_revision_ = 0, import_revision_ = 0;

    Options options_;
    Value recent_;
    std::string last_path_, close_mode_ = "busy", url_, web_error_, load_error_, notice_;
    unsigned long long next_snapshot_ = 0, next_results_ = 0, notice_id_ = 0;
    ecmgui::WorkerDisplay display_;
    ecmgui::WorkerSnapshots snapshots_;
    ecmgui::GpuMonitor gpu_;
    ecmgui::GpuDetailsCache gpu_details_;
    ecmgui::GpuClocks clocks_;
    ecmgui::ClockProfiles saved_clock_profiles_;
    std::set<std::string> saved_clock_automatic_;
    std::map<std::string, ecmgui::ClockAutoPolicy> clock_auto_policies_;
    struct ClockPending {
        ecmgui::ClockRange range;
        bool automatic = false;
        ecmgui::ClockAutoReason reason = ecmgui::ClockAutoReason::None;
    };
    std::map<int, ClockPending> clock_pending_;
    std::map<int, unsigned> clock_completions_;
    struct ClockApplication {
        std::string reason;
        long long at_ms;
    };
    std::map<std::string, ClockApplication> clock_last_apply_;
    bool clock_profiles_valid_ = true, clock_policies_seeded_ = false;

    // Worktodo generator session preview
    ecmgui::GenResult gen_preview_;
    std::vector<ecmgui::QueueBatch> gen_batches_;
    std::string gen_token_;

    // Group order session
    ecmgui::GroupOrderJob group_order_job_;
    std::string group_order_gp_;
    unsigned group_order_completions_ = 0;

    // PrimeNet manager
    ecmgui::PrimeNetManager primenet_;
    std::set<int> primenet_resumable_;

    ecmgui::NpuMonitor npu_;
    std::shared_ptr<ecmgui::WorkerTelemetry> telemetry_;
    ecmgui::WorkerWeb web_{asset};
    std::string snapshot_, archive_;
    bool closing_ = false;
};
} // namespace ecmgui_v3
