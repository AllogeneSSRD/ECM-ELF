#include "station.h"
#include "../shared/config_preview.h"
#include "../shared/task_display.h"
#include "io/worktodo_selection.h"
#include <sstream>
#include "primenet/registration.h"
#include <algorithm>
#include <charconv>
#include <commdlg.h>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>

namespace ecmgui_v3 {
namespace fs = std::filesystem;
using ecmgui::web_snapshot::flag;
using ecmgui::web_snapshot::number;
using ecmgui::WorkerWeb;

namespace {
std::string window_defaults(const WindowSettings& w) {
    return std::to_string(w.x) + "," + std::to_string(w.y) + "," + std::to_string(w.width) + "," +
        std::to_string(w.height) + "," + (w.maximized ? "1" : "0");
}

int integer(std::string_view text, int lo, int hi) {
    int value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || value < lo || value > hi)
        throw std::runtime_error("Invalid numeric value.");
    return value;
}

std::optional<WindowSettings> restored_window(const Value& saved, const WindowSettings& defaults) {
    if (saved.get("defaults").text() != window_defaults(defaults)) return {};
    try {
        const auto coordinate = [&](const char* key) {
            return integer(saved.get(key).text(), (std::numeric_limits<int>::min)() + 1,
                           (std::numeric_limits<int>::max)());
        };
        return WindowSettings{coordinate("x"), coordinate("y"),
            integer(saved.get("width").text(), 480, 16384), integer(saved.get("height").text(), 360, 16384),
            integer(saved.get("maximized").text(), 0, 1) != 0};
    } catch (const std::runtime_error&) {
        return {}; // A corrupt local rectangle must not prevent loading the workflow.
    }
}
// Read only files associated with the loaded workflow, never an arbitrary
// browser-supplied path. Refuse partial snapshots and binary files.
std::string inspect_text(const fs::path& path) {
    constexpr size_t limit = 4 * 1024 * 1024;
    if (!fs::is_regular_file(path)) throw std::runtime_error("File not found.");
    const auto length = fs::file_size(path);
    if (length > limit) throw std::runtime_error("File exceeds 4 MiB.");
    std::ifstream input(path, std::ios::binary);
    std::string data(static_cast<size_t>(length), '\0');
    if (!input.read(data.data(), static_cast<std::streamsize>(length)) || input.peek() != EOF || input.bad())
        throw std::runtime_error("File changed or unreadable. Refresh to retry.");
    if (data.compare(0, 3, "\xef\xbb\xbf") == 0) data.erase(0, 3);
    if (data.find('\0') != std::string::npos || (!data.empty() && !MultiByteToWideChar(
            CP_UTF8, MB_ERR_INVALID_CHARS, data.data(), static_cast<int>(data.size()), nullptr, 0)))
        throw std::runtime_error("Expected UTF-8 text.");
    return data;
}
bool valid_mode(const std::string& mode) {
    return mode == "busy" || mode == "tray" || mode == "exit";
}
const char* label(const char* key, bool) {
    static const std::map<std::string_view, const char*> labels{
        {"worker.resumed_percent", "Resumed %.1f%%"}, {"worker.lanes_active", "active"},
        {"waiting_for_progress", "Waiting for progress"}, {"prp.prepare", "Prepare"},
        {"prp.fold", "Fold"}, {"prp.verify", "Verify"}, {"prp.complete", "Complete"},
        {"prp.level", "Level"}, {"prp.resumed", "Resumed"}, {"prp.fold_only", "fold only"},
        {"pm1.finish_old", "Finish previous"}, {"pm1.extend", "Extend"}
    };
    const auto it = labels.find(key);
    return it == labels.end() ? "" : it->second;
}
std::string choose_file(const Station& gui, HWND owner, bool saving = false, bool importing = false) {
    std::vector<wchar_t> file(32768);
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.hwndOwner = owner;
    ofn.lpstrFile = file.data();
    ofn.nMaxFile = static_cast<DWORD>(file.size());
    const auto title = gui.caption(importing ? "native.import" : saving ? "native.save" : "native.open");
    const auto filter = importing ? gui.result_filter() :
        gui.caption("native.workflow") + L" (*.toml)" + L'\0' + L"*.toml" + L'\0';
    ofn.lpstrTitle = title.c_str();
    ofn.lpstrFilter = filter.c_str();
    ofn.lpstrDefExt = saving ? L"toml" : nullptr;
    ofn.Flags = OFN_EXPLORER | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | OFN_DONTADDTORECENT;
    if (!saving) ofn.Flags |= OFN_FILEMUSTEXIST;
    if (!(saving ? GetSaveFileNameW(&ofn) : GetOpenFileNameW(&ofn))) {
        if (CommDlgExtendedError()) throw std::runtime_error("Cannot show the workflow picker.");
        return {};
    }
    return fs::path(file.data()).u8string();
}
} // namespace

std::wstring Station::caption(const std::string& key) const {
    const auto found = captions_.find(key);
    return found == captions_.end() ? std::wstring(key.begin(), key.end()) : found->second;
}

// OPENFILENAME uses NUL-separated labels and patterns. Only labels are translated.
std::wstring Station::result_filter(bool executable) const {
    auto filter = executable ? std::wstring(L"PARI/GP (gp.exe)") + L'\0' + L"*.exe" :
        caption("native.results") + L" (*.jsonl, *.json, *.txt)" + L'\0' + L"*.jsonl;*.json;*.txt";
    return filter + L'\0' + caption("native.files") + L'\0' + L"*.*" + L'\0';
}

Station::Station(Options options,DraftConflict drafts) : options_(std::move(options)) {
    snapshots_.reset();
    if (!options_.preview && !options_.no_sensors) {
        if (gpu_.start(500)) {
            gpu_details_.start(gpu_.nvml_source(), gpu_.devices());
            clocks_.start(gpu_.nvml_source(), ecmgui::system_clock_query_tool());
        }
        npu_.start();
    }
    telemetry_ = std::make_shared<ecmgui::WorkerTelemetry>(gpu_, npu_);
    if (options_.preview || options_.monitor) {
        snapshot_ = options_.preview ? R"({"preview":true,"workers":[]})"
                                     : R"({"schema":3,"monitor":true,"performance_history":true,"workers":[],"control":false})";
        if (options_.port) {
            if (!web_.configure("127.0.0.1", options_.port, WorkerWeb::generate_token(), std::nullopt, web_error_))
                throw std::runtime_error(web_error_);
            url_ = "http://127.0.0.1:" + std::to_string(options_.port) + "/";
            web_.publish(snapshot_);
            if (options_.monitor) web_.attach_telemetry(telemetry_);
            // The preview/monitor browser launcher only works with an explicit port.
            auto local = ecm_results::json::parse(snapshot_);
            local.set("browser_available", flag(true));
            snapshot_ = local.dump();
        }
        return;
    }

    controller.set_launch_sync([this,drafts]{sync_launch_settings(drafts);});
    controller.set_sinks([](const std::string&) {}, [this](const ecmgui::WorkerNotice& item) {
        if (!item.text.empty()) status = item.text;
        if (item.kind == ecmgui::WorkerNotice::Kind::Error) post_notice(item.text);
    });
    recent_.type = 'a';
    const auto profile = options_.profile / "station.json";
    std::error_code ec;
    if (fs::file_size(profile, ec) < 65536 && !ec) {
        std::ifstream in(profile, std::ios::binary);
        try {
            const std::string bytes{std::istreambuf_iterator<char>(in), {}};
            const auto prefs = ecm_results::json::parse(bytes);
            const auto mode = prefs.get("close").text();
            if (valid_mode(mode)) close_mode_ = mode;
            last_path_ = prefs.get("last").text();
            saved_window_ = prefs.get("window");
            for (const auto& entry : prefs.get("recent").items) {
                const auto path = entry.text();
                if (path.empty() || path.size() > 2048 || path.find('\0') != std::string::npos) continue;
                recent_.items.push_back(Value::string(path));
                if (recent_.items.size() == 8) break;
            }
        } catch (const std::exception&) { /* Corrupt preferences cannot invalidate ecm.toml. */ }
    }
    // Never silently start a different workflow after an explicit path failed.
    if (!options_.workflow.empty()) {
        try { load(options_.workflow, true); }
        catch (const std::exception& e) { load_error_ = e.what(); }
    } else {
        for (const auto& candidate : {last_path_, ecmgui::default_toml_path()}) {
            if (candidate.empty() || !ecmgui::file_exists(candidate)) continue;
            try { load(candidate, true); break; }
            catch (const std::exception& e) { load_error_ = e.what(); }
        }
    }
    if (!ready && last_path_.empty()) pending_window_ = restored_window(saved_window_, WindowSettings{});
    publish(GetTickCount64());
}

Station::~Station() {
    group_order_job_.cancel();
    primenet_.stop(config, true);
    web_.stop();
    shutdown_workers();
}

void Station::post_notice(const std::string& text) {
    if (text.empty()) return;
    notice_ = text;
    ++notice_id_;
}

void Station::remember() const {
    const auto file = options_.profile / "station.json";
    const auto temp = options_.profile / ("station-" + std::to_string(GetCurrentProcessId()) + ".tmp");
    Value prefs; prefs.type = 'o';
    prefs.set("last", Value::string(last_path_));
    prefs.set("recent", recent_);
    prefs.set("close", Value::string(close_mode_));
    if (saved_window_.type == 'o') prefs.set("window", saved_window_);
    std::ofstream out(temp, std::ios::binary | std::ios::trunc);
    out << prefs.dump();
    out.close();
    if (!out || !MoveFileExW(temp.c_str(), file.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        throw std::runtime_error("Cannot save local GUI preferences.");
}

void Station::remember_window(const WindowSettings& window) {
    if (options_.smoke || options_.preview || options_.monitor || (!ready && !last_path_.empty())) return;
    try {
        Value saved; saved.type = 'o';
        saved.set("defaults", Value::string(window_defaults(ready ? window_settings(config) : WindowSettings{})));
        saved.set("x", number(window.x));
        saved.set("y", number(window.y));
        saved.set("width", number(window.width));
        saved.set("height", number(window.height));
        saved.set("maximized", number(window.maximized ? 1 : 0));
        saved_window_ = std::move(saved);
        remember();
    } catch (const std::exception& e) { post_notice(e.what()); }
}

WindowSettings Station::window_settings(const ecm_config::TomlFile& file) {
    WindowSettings window;
    const auto read = [&](const char* key, auto& value) {
        if (file.has("gui", key))
            ecm_config::assign_value(value, file.get("gui", key));
    };
    read("window_width", window.width);
    read("window_height", window.height);
    read("window_x", window.x);
    read("window_y", window.y);
    read("window_maximized", window.maximized);
    if (window.width < 480 || window.width > 16384 || window.height < 360 || window.height > 16384)
        throw std::runtime_error("Invalid [gui] window_width or window_height.");
    return window;
}

void Station::load(const std::string& path, bool start, bool apply_window) {
    auto prepared = prepare_workflow(path);
    const auto window = apply_window ? window_settings(prepared.file) : WindowSettings{};
    const auto gui = ecm_config::read_gui(ecm_config::section_entries(prepared.file.lines(), "gui"));
    // A manual service switch lasts for this workflow. Ordinary saves
    // must not turn a stopped listener back on or close a running one.
    const bool same = !start && ready && prepared.path == config_path;
    const bool retain = same && gui.web_autostart == ecm_config::read_gui(
        ecm_config::section_entries(config.lines(), "gui")).web_autostart;
    const bool listen = retain ? web_.running() : gui.web_autostart;
    const bool primenet_changed = config_path != prepared.path ||
        (primenet_.loaded && (config.get("primenet", "enabled") != prepared.file.get("primenet", "enabled") ||
            config.get("primenet", "transport") != prepared.file.get("primenet", "transport") ||
            config.get("primenet", "keep_running") != prepared.file.get("primenet", "keep_running")));
    if (config_path != prepared.path) primenet_resumable_.clear();
    if (primenet_changed) {
        primenet_.stop(config, false);
        primenet_.reset();
    }
    group_order_job_.cancel();
    gen_preview_ = {};
    gen_batches_.clear();
    gen_token_.clear();
    activate_workflow(std::move(prepared), start && !options_.no_autostart);
    // Only the last workflow may inherit the main window, and only on launch.
    if (config_path != last_path_ || (apply_window && !start)) saved_window_ = {};
    if (apply_window) pending_window_ = restored_window(saved_window_, window).value_or(window);
    last_path_ = config_path;
    if (config_path.size() <= 2048) {
        auto& files = recent_.items;
        files.erase(std::remove_if(files.begin(), files.end(), [&](const Value& entry) {
            return entry.text() == config_path;
        }), files.end());
        files.insert(files.begin(), Value::string(config_path));
        if (files.size() > 8) files.resize(8);
    }
    notice_.clear(); load_error_.clear();
    try { remember(); } catch (const std::exception& e) { post_notice(e.what()); }
    reload_clock_profiles();
    group_order_gp_ = config.get("gui", "group_order_gp");
    if (group_order_gp_.empty()) group_order_gp_ = ecmgui::find_order_gp();
    if (primenet_.loaded) primenet_.load(config, false);
    snapshots_.reset();
    next_snapshot_ = next_results_ = 0;
    archive_.clear(); imported_.set_paths({}); ++import_revision_;
    configure_web(listen && !options_.no_web);
    if (!web_error_.empty()) post_notice(web_error_);
}

void Station::configure_web(bool enabled) {
    url_.clear(); web_error_.clear();
    if (!enabled) { web_.stop(); return; }
    if (options_.no_web || !ready) throw std::runtime_error("Browser service is disabled.");
    const auto gui = ecm_config::read_gui(ecm_config::section_entries(config.lines(), "gui"));
    const auto& bind = gui.web_bind;
    std::string token = gui.web_token;
    if (token.empty() && !save_worker_web_token(token, web_error_)) { web_.stop(); return; }
    std::optional<WorkerWeb::TlsFiles> tls;
    if (gui.web_https) {
        const auto dir = fs::u8path(config_path).parent_path();
        tls = WorkerWeb::TlsFiles{(dir / fs::u8path(gui.web_tls_cert)).u8string(),
                                  (dir / fs::u8path(gui.web_tls_key)).u8string()};
    }
    if (!web_.configure(bind, gui.web_port, token, tls, web_error_)) return;
    web_.attach_telemetry(telemetry_);
    web_.enable_tools(true);
    const std::string host = bind == "0.0.0.0" ? "127.0.0.1" : bind == "::" ? "[::1]"
                           : bind.find(':') != bind.npos ? "[" + bind + "]" : bind;
    url_ = (gui.web_https ? "https://" : "http://") + host + ":" + std::to_string(gui.web_port) + "/";
    web_.publish_archive(archive_.empty() ? R"({"waiting":true})" : archive_);
    next_snapshot_ = 0;
}

bool Station::minimize_on_close() const {
    return !closing_ && (close_mode_ == "tray" || (close_mode_ == "busy" && controller.busy()));
}

void Station::begin_exit() {
    if (closing_) return;
    closing_ = true;
    autostart_pending = false;
    set_task_watch(false);
    controller.begin_graceful_exit();
    // Keep the listener and its sessions alive. On Windows an exclusive
    // socket may not be immediately reusable if the user cancels the exit.
    web_.suspend_control(true);
    next_snapshot_ = 0;
}

void Station::cancel_exit() {
    if (!closing_) return;
    // A stop already sent to a process cannot be revoked. Keep its original
    // deadline and clear pending automatic resumes just like "Stop all".
    stop_all();
    controller.cancel_close();
    closing_ = false;
    next_snapshot_ = 0;
    web_.suspend_control(false);
}

void Station::workflow_event(Event event, int index) {
    next_snapshot_ = 0;
    if (event == Event::Started) {
        for (const auto& worker : controller.workers())
            if (worker.index == index && worker.autostart) primenet_resumable_.insert(index);
    } else if (event == Event::Stopped) {
        primenet_resumable_.erase(index);
    } else if (event == Event::StoppedAll) {
        primenet_resumable_.clear();
    } else if (event == Event::StartFailed || event == Event::StartAllError || event == Event::PauseError) {
        post_notice(status);
    }
}

void Station::keep_monitoring(unsigned seconds) {
    if (!options_.preview && !options_.no_sensors)
        telemetry_->keep_alive(std::chrono::seconds(seconds));
}

void Station::tick() {
    if (!options_.preview && !options_.no_sensors) {
        npu_.set_active(telemetry_->watching());
        if (!closing_) tick_gpu_clocks();
    }
    if (closing_) {
        controller.tick();
        const auto now = GetTickCount64();
        if (!controller.quit_requested() && now >= next_snapshot_) publish(now);
        return;
    }
    if (options_.preview || options_.monitor) return;
    tick_group_order();
    const auto now = GetTickCount64();
    if (ready) {
        SYSTEMTIME local{};
        GetLocalTime(&local);
        tick_workflow(local);
        primenet_.tick(now, *this, primenet_resumable_);
        for (const auto& command : web_.take_commands()) {
            ecmgui::dispatch(*this, command);
            next_snapshot_ = 0;
        }
        for (auto& rpc : web_.take_rpc_calls()) {
            Reply reply{400};
            try {
                Value payload;
                payload.type = 'o';
                if (!rpc->body.empty()) payload = ecm_results::json::parse(rpc->body);
                reply = web_tool_request(rpc->method, rpc->path, payload);
            } catch (const std::exception& e) {
                reply = {400, Value::string(e.what()).dump()};
            }
            try { rpc->reply.set_value({reply.code, std::move(reply.body)}); } catch (...) {}
            next_snapshot_ = 0;
        }
    }
    if (now >= next_snapshot_) publish(now);
    if (ready && now >= next_results_ && web_.watching_archive()) refresh_archive(false);
}

void Station::publish(unsigned long long now) {
    next_snapshot_ = now + 500;
    if (ready) display_.tick(*this, now, [this](int index) { return gpu_details_.get(index).uuid; },
        config.get("gui", "stage2_timing_source"), config.get("gui", "stage2_timing_profile"));
    auto data = snapshots_.build(*this, display_, now, {label, false},
        [](const auto& w) { return w.stop_requested ? "Stopping" : ecmgui::state_name(w.state()); },
        [](const auto& w) { return ecmgui::task_display(w.task).number; });
    data.set("workflow", flag(ready));
    data.set("external_revision", number(external_revision_));
    data.set("busy", flag(controller.busy()));
    data.set("schedule_valid", flag(schedule_valid()));
    data.set("archive", flag(ready));
    data.set("tools_api", flag(ready && !closing_));
    if (web_.running()) web_.publish(data.dump());
    // Local paths and diagnostics do not enter the HTTP snapshot.
    data.set("local", local_state());
    snapshot_ = data.dump();
}

Value Station::local_state() const {
    Value item; item.type = 'o';
    Value failures; failures.type = 'o';
    for (const auto& worker : controller.workers()) {
        if (worker.state() == ecmgui::WorkerRunState::Error ||
            worker.state() == ecmgui::WorkerRunState::Restarting)
            failures.set(std::to_string(worker.index), Value::string(worker.state_text()));
    }
    item.set("worker_errors", std::move(failures));
    item.set("alert_errors", snapshots_.alerts.local_errors());
    item.set("path", Value::string(config_path));
    item.set("recent", recent_);
    item.set("close", Value::string(close_mode_));
    item.set("load_error", Value::string(load_error_));
    item.set("web_error", Value::string(web_error_));
    item.set("url", Value::string(url_));
    item.set("no_web", flag(options_.no_web));
    item.set("no_autostart", flag(options_.no_autostart));
    item.set("elevated", flag(options_.elevated));
    item.set("elevation_error", number(options_.elevation_error));
    if (!clock_failures_.items.empty()) item.set("clock_failures", clock_failures_);
    item.set("notice", Value::string(notice_));
    item.set("notice_id", number(notice_id_));
    item.set("primenet_enabled", flag(primenet_.loaded && primenet_.settings.enabled));
    item.set("primenet_running", flag(primenet_.runner != nullptr));
    item.set("group_order_busy", flag(group_order_job_.busy()));
    return item;
}

void Station::refresh_archive(bool force) {
    next_results_ = GetTickCount64() + 2000;
    if (results.refresh(force) || archive_.empty()) {
        ++result_revision_;
        archive_ = archive(results, false);
        web_.publish_archive(archive_);
    }
}

// Only structured labels from the controller and display-safe queue fields
// cross the bridge. File order is not the scheduler's execution order.
Station::Reply Station::queue_file(int worker) {
    const auto file = fs::u8path(controller.workers().at(worker - 1).worktodo);
    Value out; out.type = 'o';
    out.set("name", Value::string(file.filename().u8string()));
    out.set("text", Value::string(inspect_text(file)));
    return {200, out.dump()};
}

// Only workflow-owned files are accessible. The caller selects a role, never a path.
Station::Reply Station::report_file(const Value& payload) {
    const int worker = integer(payload.get("worker").text(), 1, workflow_worker_count);
    const auto kind = payload.get("kind").text();
    fs::path file;
    if (kind == "log") {
        file = fs::u8path(controller.workers().at(worker - 1).log_file);
    } else {
        const auto entries = ecm_config::preview_entries(config.lines(), worker);
        std::string name;
        if (kind == "stage1" || kind == "submit1") {
            const auto first = ecmgui::preview_stage1(entries);
            if (kind == "stage1")
                name = first.has_results ? first.results : ecm_config::worker_file(first.results, worker);
            else
                name = first.has_submission ? first.submission : ecm_config::worker_file(first.submission, worker);
        } else if (kind == "stage2" || kind == "submit2") {
            const auto second = ecmgui::preview_stage2(entries);
            if (kind == "stage2") name = second.results;
            else name = second.has_submission ? second.submission : ecm_config::worker_file(second.submission, worker);
        } else return {400};
        if (!name.empty()) file = fs::u8path(config_path).parent_path() / fs::u8path(name);
    }
    if (file.empty()) return {200, R"({"error":"unset"})"};
    Value out; out.type = 'o';
    out.set("name", Value::string(file.filename().u8string()));
    auto fail = [&](const char* code) {
        out.set("error", Value::string(code));
        return Reply{200, out.dump()};
    };
    std::error_code ec;
    if (!fs::is_regular_file(file, ec)) return fail("missing");
    // Open a fresh, shareable handle per poll. Never pin a rotated log.
    const HANDLE handle = CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE |
        FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) return fail("missing");
    std::unique_ptr<void, decltype(&CloseHandle)> guard(handle, &CloseHandle);
    BY_HANDLE_FILE_INFORMATION info{};
    if (GetFileType(handle) != FILE_TYPE_DISK || !GetFileInformationByHandle(handle, &info)) return fail("missing");
    const auto pair64 = [](DWORD hi, DWORD lo) { return (std::uint64_t(hi) << 32) | lo; };
    const auto length = pair64(info.nFileSizeHigh, info.nFileSizeLow);
    const auto identity = std::to_string(pair64(info.nFileIndexHigh, info.nFileIndexLow)) + "-" +
        std::to_string(pair64(info.ftCreationTime.dwHighDateTime, info.ftCreationTime.dwLowDateTime));
    const auto modified = std::to_string(pair64(info.ftLastWriteTime.dwHighDateTime, info.ftLastWriteTime.dwLowDateTime));
    const auto position = [&](const char* key, std::uintmax_t fallback) {
        if (!payload.has(key)) return fallback;
        const auto text = payload.get(key).text();
        std::uintmax_t n = 0;
        const auto end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, n);
        if (result.ec != std::errc{} || result.ptr != end) throw std::runtime_error("Invalid report offset.");
        return n;
    };
    // Freeze the end at the first read. Appending new log lines never extends
    // an in-flight import. Stop if the file shrinks underneath it.
    const auto size = position("size", length), offset = position("offset", 0);
    if (size > length || offset > size || (payload.has("identity") && payload.get("identity").text() != identity) ||
        (offset == length && payload.has("modified") && payload.get("modified").text() != modified))
        return fail("changed");
    // Check the last bytes of the old range as well: copy/truncate can regrow
    // beyond the cursor without changing the file ID between polls.
    constexpr size_t chunk = 512 * 1024, overlap = 128;
    const auto prefix = static_cast<size_t>(std::min<std::uintmax_t>(offset, overlap));
    LARGE_INTEGER pos{};
    pos.QuadPart = static_cast<LONGLONG>(offset - prefix);
    if (!SetFilePointerEx(handle, pos, nullptr, FILE_BEGIN)) return fail("changed");
    std::string data(prefix + static_cast<size_t>(std::min<std::uintmax_t>(chunk, size - offset)), '\0');
    DWORD read = 0;
    if (!ReadFile(handle, data.data(), static_cast<DWORD>(data.size()), &read, nullptr) || read != data.size())
        return fail("changed");
    const auto marker = [&](size_t end) {
        const auto count = std::min(end, overlap);
        return std::to_string(std::hash<std::string_view>{}(std::string_view(data).substr(end - count, count)));
    };
    if (payload.has("marker") && marker(prefix) != payload.get("marker").text()) return fail("changed");
    // Leave an unfinished UTF-8 sequence for the next block or poll.
    auto end = data.size();
    if (end > prefix) {
        size_t lead = end - 1;
        while (lead > prefix && (data[lead] & 0xc0) == 0x80) --lead;
        const auto c = static_cast<unsigned char>(data[lead]);
        const unsigned needed = c >= 0xf0 && c <= 0xf4 ? 4 : c >= 0xe0 && c < 0xf0 ? 3 : c >= 0xc2 && c < 0xe0 ? 2 : 1;
        if (end - lead < needed) end = lead;
    }
    const auto next = offset + end - prefix;
    const auto snapshot = offset + data.size() - prefix == size ? next : size;
    out.set("identity", Value::string(identity));
    out.set("modified", Value::string(modified));
    out.set("marker", Value::string(marker(end)));
    data.resize(end);
    data.erase(0, prefix);
    if (data.find('\0') != std::string::npos || (!data.empty() && !MultiByteToWideChar(
            CP_UTF8, MB_ERR_INVALID_CHARS, data.data(), static_cast<int>(data.size()), nullptr, 0)))
        return fail("encoding");
    out.set("size", Value::string(std::to_string(snapshot)));
    out.set("next", Value::string(std::to_string(next)));
    out.set("text", Value::string(data));
    return {200, out.dump()};
}

Station::Reply Station::task_board(const Value& payload) {
    const auto mode = payload.get("mode").text();
    Value rows; rows.type = 'a';
    if (mode == "history") {
        for (const auto& item : controller.task_log()) {
            Value row; row.type = 'o';
            row.set("worker", number(item.worker));
            row.set("time", Value::string(item.timestamp));
            row.set("label", Value::string(item.task));
            row.set("completed", number(item.completed));
            rows.items.push_back(std::move(row));
        }
    } else if (mode == "queue") {
        const auto index = integer(payload.get("worker").text(), 1, workflow_worker_count);
        const auto& w = controller.workers().at(index - 1);
        std::istringstream input(inspect_text(fs::u8path(w.worktodo)));
        std::string raw;
        int section = 1;
        size_t line = 0;
        bool matched = false;
        while (std::getline(input, raw)) {
            ++line;
            if (ecm_queue::classify_line(raw, &section, nullptr) != ecm_queue::LineKind::Task ||
                !ecm_queue::worker_matches(section, index)) continue;
            const auto text = ecm_queue::task_text(raw);
            const auto d = ecmgui::task_display(text);
            const bool current = !matched && w.running() && text == ecm_queue::task_text(w.task);
            matched = matched || current;
            Value row; row.type = 'o';
            row.set("worker", number(index));
            row.set("line", number(line));
            row.set("current", flag(current));
            row.set("label", Value::string(d.valid ? d.number : ""));
            row.set("kind", Value::string(d.prp ? d.prp_name() :
                d.pm1 ? (current && w.pm1_stage2.exponent ? "P-1 S2" : "P-1") :
                ecm_queue::task_stage(text) == WorktodoStage::Stage2 ? "S2" : d.valid ? "S1" : "?"));
            row.set("B1", Value::string(d.b1));
            row.set("B2", Value::string(d.b2));
            row.set("curves", Value::string(d.curves ? std::to_string(d.curves) : ""));
            rows.items.push_back(std::move(row));
        }
    } else return {400};
    return {200, rows.dump()};
}

static Value history_row(const ecmgui::ResultRecord& r, size_t index) {
    Value row; row.type = 'o';
    row.set("id", number(index));
    row.set("stage", number(r.stage));
    row.set("source", number(r.source + 1));
    row.set("line", number(r.line));
    row.set("status", Value::string(r.status));
    row.set("target", Value::string(r.target));
    row.set("B1", Value::string(r.b1));
    row.set("B2", Value::string(r.b2));
    row.set("curves", Value::string(r.curves));
    row.set("model", Value::string(r.model));
    row.set("timestamp", Value::string(r.timestamp));
    row.set("factors", Value::string(r.factors));
    return row;
}

Station::Reply Station::history(const Value& payload, bool local) {
    const auto source = payload.get("source").text();
    const bool imports = source == "imports";
    if (source != "workflow" && !(local && imports)) return {400};
    const auto target = payload.get("target").text();
    const auto factor = payload.get("factor").text();
    const auto status_filter = payload.get("status").text();
    if (target.size() > 256 || factor.size() > 4096 || factor.find_first_not_of("0123456789") != std::string::npos ||
        !(status_filter.empty() || status_filter == "F" || status_filter == "NF" ||
          status_filter == "P" || status_filter == "C")) return {400};
    int file, stage, page;
    try {
        file = integer(payload.get("file").text(), 0, 1000000);
        stage = integer(payload.get("stage").text(), 0, 2);
        page = integer(payload.get("page").text(), 0, 100000000);
    } catch (const std::runtime_error&) { return {400}; }
    if (imports) {
        if (imported_.refresh(false)) ++import_revision_;
    } else if (GetTickCount64() >= next_results_ || archive_.empty()) refresh_archive(false);
    const auto& store = imports ? imported_ : results;
    const auto& rows = store.rows();
    const auto revision = imports ? import_revision_ : result_revision_;
    auto& index = imports ? history_imports_ : history_workflow_;
    if (index.revision != revision || (index.targets.empty() && !rows.empty())) {
        HistoryIndex next;
        for (size_t i = 0; i < rows.size(); ++i) next.targets[rows[i].target].push_back(i);
        next.revision = revision;
        index = std::move(next);
    }
    constexpr size_t page_size = 80;
    const size_t start = static_cast<size_t>(page) * page_size;
    size_t count = 0, hits = 0;
    Value items; items.type = 'a';
    auto visit = [&](size_t i) {
        const auto& r = rows[i];
        if ((file && r.source + 1 != static_cast<size_t>(file)) || (stage && r.stage != stage) ||
            (!status_filter.empty() && r.status != status_filter) ||
            (!factor.empty() && r.factors.find(factor) == std::string::npos)) return;
        if (count >= start && count - start < page_size) items.items.push_back(history_row(r, i));
        ++count;
        if (r.status == "F") ++hits;
    };
    if (target.empty()) {
        for (size_t i = rows.size(); i > 0; --i) visit(i - 1);
    } else if (const auto it = index.targets.find(target); it != index.targets.end()) {
        for (auto i = it->second.rbegin(); i != it->second.rend(); ++i) visit(*i);
    }
    Value out; out.type = 'o';
    out.set("rows", std::move(items));
    out.set("total", number(count));
    out.set("hits", number(hits));
    out.set("files", number(store.files().size()));
    out.set("revision", number(revision));
    return {200, out.dump()};
}

std::string Station::archive(const ecmgui::ResultStore& store, bool local) const {
    Value records; records.type = 'a';
    const auto& rows = store.rows();
    constexpr size_t limit = 2000;
    size_t hits = 0;
    for (size_t i = rows.size(); i > 0; --i) {
        const auto& r = rows[i - 1];
        const bool hit = r.status == "F";
        if (hit) ++hits;
        if (rows.size() - i >= limit && (!hit || hits > limit)) continue;
        records.items.push_back(history_row(r, i - 1));
    }
    Value out; out.type = 'o';
    size_t invalid = 0, pending = 0, errors = 0;
    Value sources; sources.type = 'a';
    for (const auto& file : store.files()) {
        if (local) {
            Value entry; entry.type = 'o';
            entry.set("path", Value::string(file.path));
            entry.set("error", Value::string(file.error));
            entry.set("exists", flag(file.exists));
            sources.items.push_back(std::move(entry));
        }
        invalid += file.invalid_lines;
        pending += file.pending_lines;
        errors += !file.error.empty();
    }
    out.set("epoch", Value::string(snapshots_.epoch));
    out.set("total", number(rows.size()));
    out.set("hits", number(hits));
    out.set("files", number(store.files().size()));
    if (local) out.set("sources", std::move(sources));
    out.set("revision", number(&store == &results ? result_revision_ : import_revision_));
    out.set("invalid", number(invalid));
    out.set("pending", number(pending));
    out.set("errors", number(errors));
    out.set("rows", std::move(records));
    return out.dump();
}

Station::Reply Station::request(HWND owner, const std::string& method, const std::string& path, const Value& payload,
                                DraftConflict conflict) {
    // Some read-only views carry structured filters in the POST body.
    if (closing_ && method != "GET" && path != "/local/task-board" && path != "/local/history" &&
        path != "/local/original" && path != "/local/language" &&
        !(path == "/local/clocks" && payload.get("action").text() == "list")) return {503};
    if (path == "/local/language" && method == "POST") {
        const auto& labels = payload.get("strings");
        if (labels.type != 'o' || labels.members.empty() || labels.members.size() > 64) return {400};
        decltype(captions_) updated;
        for (const auto& [key, item] : labels.members) {
            if (key.size() > 80 || key.rfind("native.", 0) || item.type != 's') return {400};
            const auto& value = item.scalar;
            if (value.empty() || value.size() > 2048 || value.find('\0') != std::string::npos) return {400};
            std::wstring label(value.size(), L'\0');
            const int size = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(),
                static_cast<int>(value.size()), label.data(), static_cast<int>(label.size()));
            if (!size) return {400};
            label.resize(static_cast<size_t>(size));
            updated.emplace(key, std::move(label));
        }
        captions_ = std::move(updated);
        return {200};
    }
    if (method == "GET") {
        if (path == "/api/workers") return {200, snapshot_};
        if (path == "/api/session") return {204};
        if (path == "/api/performance") return {200, telemetry_->read()};
        constexpr std::string_view samples = "/api/performance?after=";
        if (path.compare(0, samples.size(), samples) == 0) {
            const auto cursor = ecmgui::parse_telemetry_cursor(std::string_view(path).substr(samples.size()));
            if (!cursor) return {400};
            return {200, telemetry_->read(cursor->after, cursor->background)};
        }
        if (path.rfind("/local/group-order/", 0) == 0)
            return group_order_request(owner, method, path, payload);
        if (path.rfind("/local/probability/", 0) == 0)
            return probability_request(method, path, payload);
        if (!ready) return {404};
        if (path == "/api/archive") {
            if (payload.get("source").text() == "imports") {
                if (imported_.refresh(false)) ++import_revision_;
                return {200, archive(imported_, true)};
            }
            if (GetTickCount64() >= next_results_ || archive_.empty()) refresh_archive(false);
            return {200, archive(results, true)};
        }
        if (path.rfind("/local/generator/", 0) == 0)
            return generator_request(method, path, payload);
        if (path.rfind("/local/primenet/", 0) == 0)
            return primenet_request(method, path, payload);
        if (path == "/local/queue-file" || path == "/local/primenet-status") {
            if (payload.get("epoch").text() != snapshots_.epoch) return {409};
            if (path == "/local/queue-file")
                return queue_file(integer(payload.get("worker").text(), 1, workflow_worker_count));
            Value out; out.type = 'o';
            {
                const bool live = config.get("primenet", "transport") == "https";
                const auto file = primenet::state_dir(config_path, live) / "status.json";
                out.set("transport", Value::string(live ? "HTTPS" : "SIMULATION"));
                out.set("enabled", flag(config.get("primenet", "enabled") == "1" || config.get("primenet", "enabled") == "true"));
                out.set("exists", flag(fs::exists(file)));
                if (fs::exists(file)) {
                    const auto report = ecm_results::json::parse(inspect_text(file));
                    if (report.type != 'o' || report.get("jobs").type != 'a')
                        throw std::runtime_error("Invalid PrimeNet report.");
                    for (const auto key : {"registered", "communication_mode", "invalid", "excluded"})
                        out.set(key, Value::string(report.get(key).text()));
                    out.set("time", Value::string(report.get("summary").get("time").text()));
                    out.set("issues", number(report.get("issues").items.size()));
                    Value jobs; jobs.type = 'a';
                    for (const auto& job : report.get("jobs").items) {
                        Value item; item.type = 'o';
                        for (const auto key : {"worker", "queue_worker", "phase", "exponent", "reported_percent", "reported_eta", "reason", "in_queue"})
                            item.set(key, Value::string(job.get(key).text()));
                        item.set("failed", flag(job.has("error")));
                        jobs.items.push_back(std::move(item));
                    }
                    out.set("jobs", std::move(jobs));
                    Value counts; counts.type = 'o';
                    for (const auto key : {"accepted", "ready", "pending", "rejected"})
                        counts.set(key, Value::string(report.get("outbox").get(key).text("0")));
                    out.set("outbox", std::move(counts));
                }
            }
            return {200, out.dump()};
        }
        if (path == "/local/settings") return {200, settings(integer(payload.get("worker").text("0"), 0, workflow_worker_count)).dump()};
        if (path == "/local/token") return {200, Value::string(web_.token()).dump()};
        if (path == "/local/log") {
            const auto index = integer(payload.get("worker").text(), 1, workflow_worker_count);
            const auto& worker = controller.workers().at(index - 1);
            Value lines; lines.type = 'a';
            const auto mode = payload.get("mode").text();
            if (mode == "tasks") {
                for (const auto& item : controller.task_log()) {
                    if (payload.get("all").text() != "1" && item.worker != index) continue;
                    lines.items.push_back(Value::string(item.timestamp + "  W" + std::to_string(item.worker) + "  " +
                        (item.completed > 0 ? "DONE × " + std::to_string(item.completed) : "START") + "  " + item.task));
                }
                return {200, lines.dump()};
            }
            if (mode == "info") {
                for (const auto& text : {"EXE   " + worker.exe, "CWD   " + worker.working_dir, "QUEUE " + worker.worktodo,
                                         "LOG   " + worker.log_file, worker.effective_config})
                    lines.items.push_back(Value::string(text));
                return {200, lines.dump()};
            }
            const auto& log = mode == "events" ? worker.events : worker.raw;
            for (auto i = log.size() - std::min<size_t>(log.size(), 4000); i < log.size(); ++i)
                lines.items.push_back(Value::string(log[i]));
            return {200, lines.dump()};
        }
        return {404};
    }
    if (method != "POST" || options_.preview || options_.monitor) return {405};
    if (payload.get("epoch").text() != snapshots_.epoch) return {409};
    if (conflict && (path == "/local/open" || path == "/local/reload" || path == "/local/new" ||
                     path == "/local/duplicate" || path == "/local/save")) {
        const auto error = conflict(owner);
        if (!error.empty()) return {409, Value::string(error).dump()};
    }
    if (const auto command = WorkerWeb::command_for(path)) {
        if (!ready || command->worker > workflow_worker_count) return {400};
        if (!ecmgui::dispatch(*this, *command)) return {409, Value::string(status).dump()};
        next_snapshot_ = 0;
        return {202};
    }
    if (path == "/local/task-board" && ready) return task_board(payload);
    if (path == "/local/history" && ready) return history(payload, true);
    if (path == "/local/report-file" && ready) return report_file(payload);
    if (path == "/local/clocks") return clock_request(payload);
    if (path.rfind("/local/probability/", 0) == 0) return probability_request(method, path, payload);
    if (path.rfind("/local/group-order/", 0) == 0) return group_order_request(owner, method, path, payload);
    if (path == "/local/pick") {
        const bool importing = payload.get("kind").text() == "import";
        const auto picked = choose_file(*this, owner, !importing, importing);
        return {200, Value::string(picked).dump()};
    }
    if (path == "/local/import" || path == "/local/new" || path == "/local/duplicate") {
        const auto name = payload.get("file").text();
        if (name.empty() || name.size() > 32767 || name.find_first_of("\r\n\0", 0, 3) != std::string::npos)
            throw std::runtime_error("Invalid file path.");
        auto file = fs::u8path(name);
        if (!file.is_absolute()) throw std::runtime_error("Choose an absolute file path.");
        if (path == "/local/import") {
            if (!ready || !fs::is_regular_file(file)) throw std::runtime_error("Choose an existing result file.");
            if (imported_.files().size() >= 32) throw std::runtime_error("Clear imports before adding more files.");
            imported_.add_path(file.u8string());
            if (imported_.refresh(true)) ++import_revision_;
            return {200, archive(imported_, true)};
        }
        if (controller.busy()) throw std::runtime_error("Stop workers before switching workflows.");
        if (path == "/local/duplicate") {
            if (!ready) return {409};
            save_settings(payload, name);
        } else {
            ecm_config::TomlFile blank;
            blank.reset(name);
            blank.set("shared", "workflow_worker_count", "1");
            blank.set("gui", "web_autostart", "0");
            blank.set("gui", "web_bind", "127.0.0.1");
            blank.set("workers.1", "autostart", "0");
            create_workflow(blank, name);
        }
    } else if (path == "/local/clear-imports") {
        imported_.set_paths({}); ++import_revision_;
        return {204};
    } else if (path == "/local/original") {
        if (!ready) return {409};
        const bool imports = payload.get("source").text() == "imports";
        if (imports) { if (imported_.refresh(false)) ++import_revision_; }
        else refresh_archive(false);
        const auto& store = imports ? imported_ : results;
        if (payload.get("revision").text() != std::to_string(imports ? import_revision_ : result_revision_))
            throw std::runtime_error("Results changed. Refresh and select the rows again.");
        const auto& ids = payload.get("ids");
        if (ids.type != 'a' || ids.items.empty() || ids.items.size() > 4000 || store.rows().empty()) return {400};
        std::vector<size_t> selected;
        for (const auto& id : ids.items)
            selected.push_back(integer(id.text(), 0, static_cast<int>(std::min<size_t>(INT_MAX, store.rows().size() - 1))));
        return {200, Value::string(store.copy_text(selected)).dump()};
    } else if (path == "/local/close") {
        const auto mode = payload.get("mode").text();
        if (!valid_mode(mode)) return {400};
        const auto previous = close_mode_;
        close_mode_ = mode;
        try { remember(); } catch (...) { close_mode_ = previous; throw; }
    } else if (path == "/local/open" || path == "/local/reload") {
        if (controller.busy()) throw std::runtime_error("Stop workers before switching workflows.");
        // The native host owns the list. Never accept a new path from a menu URL.
        std::string file = config_path;
        if (path == "/local/open") {
            const auto recent = payload.get("recent").text();
            if (recent.empty()) file = choose_file(*this, owner);
            else {
                const auto index = integer(recent, 0, 7);
                if (static_cast<size_t>(index) >= recent_.items.size()) return {409};
                file = recent_.items[index].text();
            }
        }
        if (file.empty()) return {204};
        // The picker pumps the UI thread. Recheck the active profile and edits.
        if (payload.get("epoch").text() != snapshots_.epoch || controller.busy()) return {409};
        if (conflict && path == "/local/open") {
            const auto error = conflict(owner);
            if (!error.empty()) return {409, Value::string(error).dump()};
        }
        load(file, path == "/local/open");
    } else if (!ready) return {409};
    else if (path.rfind("/local/generator/", 0) == 0) return generator_request(method, path, payload);
    else if (path.rfind("/local/primenet/", 0) == 0) return primenet_request(method, path, payload);
    else if (path == "/local/save") save_settings(payload);
    else if (path == "/local/web/on" || path == "/local/web/off") configure_web(path == "/local/web/on");
    else if (path == "/local/token/reset") {
        std::string token, error;
        if (!save_worker_web_token(token, error)) throw std::runtime_error(error);
        configure_web(web_.running());
    } else return {404};
    publish(GetTickCount64());
    return {200, local_state().dump()};
}

std::string Station::message(HWND owner, const std::string& input, DraftConflict conflict) {
    int id = 0;
    Reply response{400};
    try {
        const auto call = ecm_results::json::parse(input);
        id = integer(call.get("id").text(), 1, 2147483647);
        const auto method = call.get("method").text();
        const auto path = call.get("path").text();
        if (path.size() > 128) throw std::runtime_error("Unknown command.");
        response = request(owner, method, path, call.get("body"), conflict);
    } catch (const std::exception& e) {
        response = {400, Value::string(e.what()).dump()};
    }
    return "{\"id\":" + std::to_string(id) + ",\"status\":" + std::to_string(response.code) + ",\"data\":" + response.body + "}";
}
} // namespace ecmgui_v3
