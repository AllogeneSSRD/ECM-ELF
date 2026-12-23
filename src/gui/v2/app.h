#pragma once
#include "ui_state.h"
#include "primenet_panel.h"
#include "group_order_job.h"
#include "gpu_details.h"
#include "gpu_clocks.h"
#include "gpu_clock_automation.h"
#include "npu_monitor.h"
#include "pause_schedule.h"
#include "worker_web.h"
#include "ui/widgets.h"
#include "ui/chart.h"
#include "ui/compact_form.h"
#include "ui/stage2_progress.h"
#include "ui/result_copies.h"
#include "../shared/worker_controller.h"
#include "io/toml_file.h"
#include "../shared/results.h"
#include "../shared/worktodo_gen.h"
#include "../shared/gen_input_text.h"
#include "../shared/probability_model.h"
#include "../shared/gpu_monitor.h"
#include "io/files.h"
#include <map>
#include <memory>
#include <deque>
#include <future>
#include <set>
#include <optional>

namespace ecmgui_v2::ui {
// Manual visibility on a non-worker view lasts only until that view changes.
struct LogVisibility {
    int context=-1;
    bool manual=false;
    void change_view(int current){if(context!=current){context=current;manual=false;}}
    bool visible(bool enabled,bool keep,bool workers)const{return manual||(enabled&&(keep||workers));}
};
struct RangeSliderAudit {ImVec2 min{},max{},low{},high{};};
}

namespace ecmgui_v2 {
class App {
public:
    explicit App(UiState& state, FILE* log);
    ~App();
    void initialize(const std::string& config, bool no_nvml, bool load_preferences = true);
    bool load_config(const std::string& config, bool load_preferences = true);
    void configure_workers();
    bool start(int worker,ecmgui::WorkerStart origin=ecmgui::WorkerStart::Manual);
    void start_all();
    void stop_all();
    void stop_worker(int worker);
    std::string worker_web_token() const { return worker_web_.token(); }
    bool regenerate_worker_web_token();
    void set_task_watch(bool enabled);
    bool task_watch_enabled() const { return task_watch_enabled_; }
    void poll_task_watch(unsigned long long now);
    void tick();
    void tick(const SYSTEMTIME& local_time);
    bool save_pause_schedule(const std::vector<std::string>& rows);
    bool request_close();
    void begin_exit();
    bool done() const { return controller.quit_requested(); }
    void draw(ui::Settings& pending, const ui::Settings& active, const ui::Fonts& fonts);
    void draw_page(const ui::Settings& active, const ui::Fonts& fonts, int page=-1);
    bool move_page(int page,bool right);
    void open_settings(int category=-1);
    bool save_preferences(const char* success_key="message.ui_saved");
    bool persist_preferences();
    bool save_layout_config();
    void set_logs_visible(bool visible);
    void update_logs_visibility();
    bool workers_view_visible() const;
    void sync_dock_tabs();
    bool logs_visible=true;
    std::array<unsigned,3> dock_roles{};
    std::array<bool,3> dock_hidden{};
    std::array<ImVec2,3> dock_menu_controls{};
    ImVec2 dock_hide_control{};
    const ecmgui::WorkerView* selected() const;
    void trace(const std::string& text);
    void toast(const std::string& text,bool error=false,bool repeat=false);
    struct Toast {std::string text; unsigned long long until; bool error;};
    std::deque<Toast> toasts;
    std::string last_status;
    int running_count() const;
    UiState& state;
    ecm_config::TomlFile config;
    ecmgui::WorkerController controller;
    ecmgui::ResultStore results;
    ecmgui::GpuMonitor gpu;
    NpuMonitor npu;
    unsigned npu_charts = 0;
    GpuDetailsCache gpu_details;
    GpuClocks gpu_clocks;
    struct ClockDraft {ClockRange range;bool initialized=false,automatic=false;std::string message_key;};
    ClockProfiles saved_clock_profiles;
    std::set<std::string> saved_clock_automatic;
    std::map<std::string,ClockAutoPolicy> clock_auto_policies;
    struct ClockPending {ClockRange range;bool automatic=false;ClockAutoReason reason=ClockAutoReason::None;};
    std::map<int,ClockPending> clock_pending;
    std::map<std::string,ClockDraft> clock_drafts;
    std::map<int,unsigned> clock_completions;
    bool clock_profiles_valid=true,clock_policies_seeded=false;
    bool save_gpu_clock_range(const std::string& uuid,ClockRange range,bool automatic=false);
    void tick_gpu_clocks();
    void draw_gpu_clock_control(int index,const std::string& uuid,bool zh);
    ImVec2 gpu_range_controls[4]{};
    struct GpuPresentation {
        ImVec2 header{};
        size_t charts=0;
        bool hovered=false;
        std::string tooltip,basic,usage,power,clocks;
        ui::ChartMetrics chart_metrics[3];
        float height=0;
        ImVec2 gear{},popover_min{},popover_max{},apply{},reset{},save{},refresh{},input_low{},input_high{},automatic{};
        ui::RangeSliderAudit range_slider;
        bool popover=false;
        ClockRange supported,draft;
    };
    std::map<int,GpuPresentation> gpu_presentations;
    std::string status, config_path, workflow_load_error;
    int workflow_worker_count = 0;
    std::deque<std::string> messages;
    std::vector<ecmgui::WorkerNotice> notices;
    bool ready = false, no_nvml = false, reset_layout = false;
    unsigned long long last_results = 0;
    ecmgui::ResultFilter result_filter;
    std::set<std::string> selected_results;
    std::vector<size_t> result_indices;
    std::set<std::string> visible_result_ids;
    std::string result_view_signature;
    bool result_view_dirty=true;
    int result_sort_column=-1;
    bool result_sort_descending=false;
    ui::ResultCopies result_copies;
    std::vector<std::string> result_copy_keys;
    size_t result_uncopied_count=0;
    ImVec2 result_copy_controls[2]{};
    ImVec2 result_order_control{};
    ImVec2 result_chips[5]{},result_wheel{},start_control{},stop_control{};
    ImVec2 nav_items[9]{},right_items[9]{},nav_drop{},nav_return{},language_items[2]{},save_ui_control{},calculate_control{};
    ImVec2 nav_toggle{};
    ImVec2 language_control{};
    ImVec2 view_control{},view_logs_control{},view_keep_logs_control{},view_save_control{};
    bool view_menu_open=false,view_save_separator=false;
    std::vector<std::string> view_item_keys;
    unsigned layout_build_count=0,view_save_count=0;
    ui::CompactFormAudit generator_form,probability_form;
    std::map<int,std::pair<ImVec2,ImVec2>> generator_curve_controls,probability_curve_controls;
    std::map<std::string,ImVec2> language_file_controls;
    int nav_drag_page=-1;
    float nav_rounding=0,nav_item_height=0,nav_item_gap=0;
    float nav_padding=0;
    ImVec2 nav_scroll{},nav_scrollbars{},nav_size{};
    std::map<int,ImVec2> right_close_controls;
    std::map<int,unsigned> right_docks;
    std::map<int,unsigned> log_docks;
    bool log_nested_tabs=false;
    float log_stage2_fraction=0,log_stage2_width=0;
    int log_stage2_phase=-1;
    std::string log_stage2_sources;
    bool right_container_present=false;
    ImVec2 settings_search_control{};
    ImVec2 font_size_control{},exit_controls[3]{},worker_speed_min{},worker_speed_max{};
    ImVec2 primary_offset_control{},secondary_offset_control{};
    float primary_font_height=0,secondary_button_font_height=0,secondary_text_font_height=0;
    size_t worker_speed_samples=0,workspace_chart_count=0;
    ImVec2 start_button_size{},stop_button_size{},worker_chart_toggle{},worker_chart_auto_control{};
    int worker_chart_columns=1;
    std::vector<std::pair<ImVec2,ImVec2>> worker_chart_rects;
    std::vector<ui::ChartMetrics> worker_chart_metrics;
    std::map<int,ImVec2> worker_number_controls;
    ImVec2 pet_skin_controls[4]{};
    std::map<int,ImVec2> worker_select_controls,worker_action_controls,log_tab_controls;
    ImVec2 log_raw_control{},log_follow_control{},title_drag_min{},title_drag_max{},title_controls[3]{};
    int log_active_worker=-1;
    bool log_current_raw=false,log_current_follow=true;
    float log_scroll=0;
    std::vector<std::pair<ImVec2,ImVec2>> worker_summary_rects;
    std::map<int,std::string> worker_summary_texts;
    std::set<int> expanded_iterations;
    std::map<int,ImVec2> iteration_toggle_controls;
    float log_line_pitch=0,log_font_height=0,log_view_height=0;
    float worker_table_scroll_max_y=0,worker_table_height=0,worker_table_content_height=0;
    float worker_table_required_height=0,worker_table_data_height=0;
    float worker_toolbar_height=0,worker_row_height=0,worker_button_height=0;
    float worker_table_scroll_max_x=0,worker_field_overflow=0;
    unsigned worker_table_columns=0;
    size_t worker_table_rows=0;
    float body_font_height=0,body_glyph_height=0,log_glyph_height=0;
    bool log_uses_body=false;
    size_t log_speed_samples=0;
    int settings_matches=0;
    bool settings_open=false,settings_maximized=false;
    int settings_category=0;
    ImVec2 settings_entry{},settings_close{},settings_expand{},settings_categories[6]{},theme_controls[2]{};
    ImVec2 settings_min{},settings_max{};
    ImVec2 settings_content_min{},settings_content_max{};
    bool settings_sidebar_stacked=false;
    int navigation_icon_count=0;
    float result_scroll=0;
    char result_search[256]{}, config_input[4096]{}, stage1_input[4096]{}, stage2_input[4096]{};
    int worker_count_input = 1;
    ecmgui::GenOptions gen_options;
    ecmgui::Pm1Options gen_pm1;
    ecmgui::GenInput gen_info;
    ecmgui::GenResult gen_preview;
    std::vector<ecmgui::QueueBatch> gen_batches;
    ecmgui::GenInputText gen_input;
    float gen_text_zoom_px = 0; // logical pixels, zero follows the current body size
    float generator_text_size(float body_size) const;
    std::size_t gen_inspected = 0;
    std::string gen_signature;
    bool gen_valid = false, gen_split = false;
    int gen_worker = 1;
    std::set<int> gen_workers;
    int gen_input_tasks = 0;
    char gen_b1[64]{}, gen_pattern[512] = "{curve}_{target}_{b1}.save";
    char edit_table[128] = "stage1", edit_key[128]{}, edit_value[4096]{};
    char settings_search[256]{};
    int settings_group=0;
    bool settings_bool=false;
    ecmgui::FileStamp config_stamp;
    bool autostart_pending = false;
    bool read_generator_ratio(ecmgui::B2Override& setting);
    bool refresh_workflow();
    bool reload_workflow(bool discard = false);
    bool preview_generator();
    bool apply_generator();
    bool edit_business(const std::string& table, const std::string& key, const std::string& value);
    bool save_business();
    std::string generator_signature() const;
    ecmgui::probability_ui::Request probability_request;
    ecmgui::probability_ui::Result probability_result;
    ecmgui::probability_ui::TLevelRequest t_level_request;
    ecmgui::probability_ui::TLevelResult t_level_result;
    bool t_level_ready=false;
    struct AnyFactorPoint {
        double bits=0;
        double probability=0;
        double approximation=0;
    };
    struct AnyFactorEstimate {
        enum class Status { Unavailable, Available, Zero };
        enum class Method { None, TrialRange, EcmIntegral };
        Status status=Status::Unavailable;
        Method method=Method::None;
        const char* reason=nullptr;
        double lower_bits=0,upper_bits=0;
        double effective_lower_bits=0;
        double reference_bits=0,marker_bits=0;
        double expected_count=0;
        double at_least_one=0,exact_one=0,two_or_more=0;
        bool cofactor_capped=false;
        bool lower_clamped_by_p=false;
        bool tf_unknown_used_ecm=false;
        bool composite_note=false;
        bool already_sufficient=false;
        bool has_marker=false;
        std::vector<AnyFactorPoint> curve;
    };
    struct ProbabilityPlan {
        enum class Mode { Batch, Target, Increase } mode=Mode::Batch;
        enum class History { None, Level, Batches } history=History::None;
        enum class Trial { Unknown, None, Known } trial=Trial::Unknown;
        enum class Goal { Level, Trial } goal=Goal::Level;
        char exponent[16]{}, factors[4096]{};
        static constexpr double default_tf_depth=68;
        double tf_depth=default_tf_depth,tf_target=0,tf_increase=0,level_increase=5;
        // Model and draft values stay in bits, regardless of the display preference.
        static double display_level(double bits,bool digits,bool increase=false);
        static double input_level(double value,bool digits,bool increase=false);
        ecmgui::probability_ui::TLevelSolve solve=ecmgui::probability_ui::TLevelSolve::Curves;
        bool dirty=true,edited=true;
        void change(){dirty=edited=true;}
        std::string error;
        std::optional<double> planned_tf;
        std::optional<double> specified_total;
        AnyFactorEstimate any_factor;
    } probability_plan;
    struct ProbabilityHistoryDraft {
        std::string exponent, factors;
        double tf_depth=ProbabilityPlan::default_tf_depth, starting_level=0;
        std::vector<ecmgui::probability_ui::Parameters> batches;
    };
    std::deque<ProbabilityHistoryDraft> probability_history_drafts;
    void switch_probability_history(std::string_view old_exponent,std::string_view old_factors);
    void set_factor_digits(bool digits);
    struct ProbabilityOutput {
        ecmgui::probability_ui::Result probability_result;
        ecmgui::probability_ui::TLevelResult t_level_result;
        bool probability_ready=false,t_level_ready=false;
        std::string error;
        std::optional<double> planned_tf;
        std::optional<double> specified_total;
        AnyFactorEstimate any_factor;
    };
    // Only the UI thread owns the workflow's recent display snapshots.
    static constexpr size_t probability_cache_limit=8;
    std::deque<std::pair<std::string,ProbabilityOutput>> probability_cache;
    bool probability_relative=false,probability_cached=false;
    std::future<ProbabilityOutput> probability_job;
    double probability_due=0;
    bool probability_discard=false,probability_force=false;
    struct ProbabilityTask {
        int worker=0,profile=0;
        size_t line=0;
        unsigned exponent=0,curves=0;
        double b1=0,b2=0;
        std::string factors;
    };
    std::vector<ProbabilityTask> probability_tasks;
    bool probability_incomplete=false;
    void read_probability_tasks();
    void import_probability_task(const ProbabilityTask& task);
    void restore_probability();
    void poll_probability(double now,bool force=false);
    bool probability_ready = false;
    int probability_profile=0;
    bool probability_empirical=false;
    OrderInput group_order_input;
    GroupOrderJob group_order_job;
    std::vector<std::string> group_order_files;
    std::vector<OrderRecord> group_order_records;
    int group_order_file=-1;
    std::string group_order_file_error,group_order_base;
    bool group_order_loaded=false;
    ui::CompactFormAudit group_order_form;
    std::map<int,std::pair<ImVec2,ImVec2>> group_order_curve_controls;
    std::map<std::string,ImVec2> group_order_controls;
    ImVec2 group_order_calculate{},group_order_save{},group_order_cancel{};
    unsigned group_order_completions=0;
    bool group_order_success=false;
    std::string group_order_copy;
    ImVec2 group_order_output_min{},group_order_output_max{};
    int group_order_selection=0;
    void notify_group_order();
    void draw_group_order(bool zh);
    bool save_group_order_gp();
    ui::Showcase showcase;
    bool test_float = false;
    bool workspace_docked=false;
    int pet_test_mood = -1;
    float probe_dpi = 0, probe_font = 0, probe_padding = 0;
private:
    void draw_generator_bounds(bool pm1, bool zh, ecmgui::B2Override& b2);
    void save_missing_worker_names();
    bool confirm_reload_ = false;
    std::string workflow_source_;
    void adopt_workflow(ecm_config::TomlFile disk);
    void reload_primenet_settings();
    std::set<int> worker_names_waiting_;
    FILE* log_;
    std::map<int,std::unique_ptr<ecm_queue::OwnerLease>> leases_;
    bool task_watch_enabled_=false;
    unsigned long long task_watch_next_poll_=0,task_watch_next_scan_=0;
    std::map<std::string,std::pair<std::filesystem::file_time_type,std::uintmax_t>> task_watch_files_;
    std::set<int> task_watch_paused_workers_;
    std::set<int> primenet_resumable_;
    PauseSchedule pause_schedule_;
    PauseScheduleError pause_schedule_error_;
    std::string pause_schedule_draft_;
    int last_pause_minute_=-1;
    unsigned long long next_pause_application_poll_=0;
    std::vector<std::wstring> pause_application_paths_;
    std::set<int> scheduled_paused_, scheduled_resume_, scheduled_autostart_;
    std::string pause_schedule_error_text(PauseScheduleError error, bool zh) const;
    void install_pause_schedule(PauseSchedule schedule, PauseScheduleError error, const std::vector<std::string>& rows);
    void update_pause_schedule(const SYSTEMTIME& local_time);
    void resume_scheduled_workers();
    bool layout_ready_ = false, layout_wide_ = false;
    bool nav_restore_width_ = false;
    float navigation_width(float scale) const;
    void apply_navigation_width(float scale);
    bool focus_right_ = true;
    bool focus_settings_=false,place_settings_=true;
    ImVec2 settings_restore_pos_{},settings_restore_size_{};
    float settings_geometry_scale_=0;
    struct LogView {bool raw=false,follow=true,jump=true;};
    std::map<int,LogView> log_views_;
    ui::Stage2TimingHistory stage2_history_;
    std::map<int,ui::AsyncStage2Tune> stage2_tunes_;
    std::map<int,std::string> stage2_engine_ids_;
    unsigned long long stage2_tune_poll_=0;
    struct PhaseView {std::string identity,phase,clock_curve;unsigned long long phase_at=0,batch_at=0,batch=0;ui::Stage2Timing timing;float high_water=0;};
    std::map<int,std::map<unsigned long long,PhaseView>> stage2_views_;
    ui::LogVisibility log_visibility_;
    std::array<unsigned,3> tab_nodes_{};
    std::array<bool,3> tab_known_{};
    void apply_logs_visibility(bool visible);
    int log_context()const{return state.ui_page*16+(state.ui_right_pages?state.ui_right_page+1:0);}
    unsigned log_dock_=0;
    std::map<std::string,unsigned> hidden_log_docks_;
    float log_height_ratio_=.28f;
    int log_last_worker_=-1;
    int drawn_center_page_=-1;
    bool npu_page_drawn_ = false;
    std::string result_order_selection_;
    std::optional<size_t> result_order_index_;
    std::map<size_t,std::vector<OrderRecord>> result_order_records_;
    std::optional<OrderInput> pending_group_order_result_;
    std::map<std::string,float> window_dpi_;
    bool begin_window(const char* name, bool* open, const ui::Settings& active,ImGuiWindowFlags flags=0);
    void end_window();
    void shutdown_workers() noexcept;
    void draw_workers(const ui::Settings& active, const ui::Fonts& fonts);
    void draw_worker_speed(const ui::Fonts& fonts);
    std::string worker_summary(const ecmgui::WorkerView& worker,bool zh)const;
    void iteration_toggle(const ecmgui::WorkerView& worker,bool zh);
    bool select_language_file(const std::string& file);
    void reload_language_file();
    void draw_exit(const ui::Settings& active,const ui::Fonts& fonts);
    void draw_results(bool zh);
    PrimeNetPanel primenet;
    PrimeNetShutdown primenet_shutdown_;
    void draw_primenet(bool zh);
    void tick_primenet(unsigned long long now);
    void stop_primenet(bool exiting);
    void start_primenet(const std::string& action);
    void draw_generator(const ui::Fonts& fonts);
    void draw_probability(bool zh);
    void draw_gpu(bool zh);
    void draw_npu(bool zh);
    void draw_settings(bool zh);
    void configure_worker_web();
    bool save_worker_web_token(std::string& token,std::string& error);
    void tick_worker_web(unsigned long long now);
    WorkerWeb worker_web_;
    std::string worker_web_url_,worker_web_error_,worker_web_bind_,worker_web_scheme_;
    int worker_web_port_=0;
    std::vector<WorkerWeb::LanAddress> worker_web_lan_;
    unsigned long long worker_web_next_lan_scan_=0;
    unsigned long long worker_web_next_snapshot_=0;
    void draw_settings_window(const ui::Settings& active,const ui::Fonts& fonts);
    void draw_log_windows(const ui::Settings& active,const ui::Fonts& fonts);
    void draw_logs(const ui::Fonts& fonts,const ecmgui::WorkerView* worker);
    PhaseView& stage2_visual(const ecmgui::WorkerView& worker,const ecmgui::Stage2Curve& curve);
    void draw_stage2_progress(const ecmgui::WorkerView& worker,const ecmgui::Stage2Curve& curve,
                              const ui::Palette& palette,bool zh,bool compact=false);
    void draw_inspector(const ui::Fonts& fonts);
    void build_layout(unsigned dock, float scale);
};
}
