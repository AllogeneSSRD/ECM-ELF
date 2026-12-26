#include "primenet_manager.h"
#include "platform.h"
#include "workflow.h"
#include "io/files.h"
#include "primenet/registration.h"
#include "primenet/work_preference.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <windows.h>

namespace ecmgui {
namespace fs = std::filesystem;
namespace {
bool truth(const std::string& value) { return value == "true" || value == "1"; }
void close_handle(void*& h) {
    if (h) CloseHandle(h);
    h = nullptr;
}
std::wstring quoted_path(const fs::path& path) { return L"\"" + path.wstring() + L"\""; }
} // namespace

const std::vector<std::pair<std::string, std::string>>& PrimeNetManager::default_options() {
    static const ecm_config::PrimeNetValues initial;
    static const std::vector<std::pair<std::string, std::string>> defs = {
        {"work_preference", std::to_string(initial.work_preference)},
        {"assignment_guard", initial.assignment_guard},
        {"min_exponent", std::to_string(initial.min_exponent)},
        {"max_exponent", std::to_string(initial.max_exponent)},
        {"ecm_bounds_multiplier", std::to_string(initial.ecm_bounds_multiplier)},
        {"ecm_b1_map", initial.ecm_b1_map},
        {"ecm_b1_levels", initial.ecm_b1_levels},
        {"ecm_b1_min_ratio", std::to_string(initial.ecm_b1_min_ratio)},
        {"ecm_b1_max_ratio", std::to_string(initial.ecm_b1_max_ratio)},
        {"ecm_b1_fallback", initial.ecm_b1_fallback},
        {"ecm_min_curves", std::to_string(initial.ecm_min_curves)},
        {"ecm_max_curves", std::to_string(initial.ecm_max_curves)},
        {"max_assignments", std::to_string(initial.max_assignments)},
        {"work_cache_hours", std::to_string(initial.work_cache_hours)},
        {"stage2_backlog_guard", initial.stage2_backlog_guard},
        {"stage2_backlog_hours", std::to_string(initial.stage2_backlog_hours)},
        {"proof_chunk_mib", std::to_string(initial.proof_chunk_mib)},
        {"prp_checkin_minutes", std::to_string(initial.prp_checkin_minutes)},
        {"computer_update_hours", std::to_string(initial.computer_update_hours)},
        {"checkin_hours", std::to_string(initial.checkin_hours)},
    };
    return defs;
}

std::string PrimeNetManager::compact_time(uint64_t seconds) {
    if (!seconds) return "0s";
    constexpr struct { uint64_t scale; char suffix; } units[] = {
        {86400, 'd'}, {3600, 'h'}, {60, 'm'}, {1, 's'}
    };
    std::string eta;
    for (const auto& unit : units) {
        const auto value = seconds / unit.scale;
        if (!eta.empty()) {
            if (value) eta += " " + std::to_string(value) + unit.suffix;
            break;
        }
        if (value) {
            eta = std::to_string(value) + unit.suffix;
            seconds %= unit.scale;
        }
    }
    return eta;
}

std::string PrimeNetManager::worker_eta(const ecm_results::json::Value& row) {
    const auto state = row.get("duration_state").text();
    uint64_t seconds = 0;
    if (state == "unknown" || !ecm_log::number(row.get("seconds").text(), seconds)) return "—";
    if (!seconds) return state == "empty" ? "0s" : "—";
    return compact_time(seconds) + (state == "partial" ? "*" : "");
}

PrimeNetSettings PrimeNetManager::read_settings(const ecm_config::TomlFile& file) {
    static const ecm_config::PrimeNetValues initial;
    PrimeNetSettings s;
    s.live = file.get("primenet", "transport") == "https";
    s.user = file.get("shared", "user");
    s.user_id = file.get("primenet", "user_id");
    s.computer = file.get("shared", "computer");
    s.enabled = truth(file.get("primenet", "enabled"));
    s.manual = file.get("primenet", "communication_mode") == "manual";
    s.keep = truth(file.get("primenet", "keep_running"));
    s.proofs = truth(file.get("primenet", "auto_upload_proofs", initial.auto_upload_proofs ? "true" : "false"));
    s.upload = truth(file.get("primenet", "auto_upload", initial.auto_upload ? "true" : "false"));
    s.options["auto_fetch"] = file.get("primenet", "auto_fetch", initial.auto_fetch ? "true" : "false");
    for (const auto& [name, def] : default_options())
        s.options[name] = file.get("primenet", name, def);
    if (!file.has("primenet", "ecm_b1_map") && s.options["ecm_b1_levels"] != "[]")
        s.options["ecm_b1_map"] = "custom";
    const auto list = ecm_config::toml_string_array(
        file.get("primenet", "upload_types", initial.upload_types));
    for (size_t i = 0; i < 4; ++i)
        s.types[i] = std::find(list.begin(), list.end(), upload_types[i]) != list.end();
    return s;
}

void PrimeNetManager::apply_settings(const PrimeNetSettings& s, ecm_config::TomlFile& file) {
    if (file.dirty()) throw std::runtime_error("Save or discard workflow edits first.");
    file.set("shared", "user", ecm_config::trim(s.user));
    file.set("primenet", "user_id", ecm_config::trim(s.user_id));
    file.set("shared", "computer", ecm_config::trim(s.computer));
    if (s.live != (file.get("primenet", "transport") == "https"))
        file.set("primenet", "last_sync_utc", "");
    file.set("primenet", "transport", s.live ? "https" : "simulation");
    ::primenet::check_registration(file);
    file.set("primenet", "enabled", "true");
    file.set("primenet", "communication_mode", s.manual ? "manual" : "auto");
    file.set("primenet", "keep_running", s.keep ? "true" : "false");
    file.set("primenet", "auto_upload_proofs", s.proofs ? "true" : "false");
    file.set("primenet", "auto_upload", s.upload ? "true" : "false");
    std::vector<std::string> selected;
    for (size_t i = 0; i < 4; ++i)
        if (s.types[i]) selected.emplace_back(upload_types[i]);
    file.set("primenet", "upload_types", ecm_config::encode_toml_string_array(selected));
    ecm_config::PrimeNetValues checked;
    const auto& defs = default_options();
    for (const auto& [name, value] : s.options) {
        if (name != "ecm_b1_map" && !file.has("primenet", name) &&
            std::any_of(defs.begin(), defs.end(),
                        [&](const auto& entry) { return name == entry.first && value == entry.second; }))
            continue;
        file.set("primenet", name, value);
        ecm_config::apply(checked, {{name, file.get("primenet", name)}}, ecm_config::primenet_bindings);
    }
    if ((checked.max_exponent && checked.min_exponent >= checked.max_exponent) ||
        (checked.ecm_max_curves && checked.ecm_min_curves > checked.ecm_max_curves) ||
        (checked.ecm_b1_map == "custom" && checked.ecm_b1_levels == "[]"))
        throw std::runtime_error("Invalid PrimeNet numeric limits or custom B1 list.");
    for (double v : {checked.ecm_bounds_multiplier, checked.ecm_b1_min_ratio, checked.ecm_b1_max_ratio})
        if (!std::isfinite(v) || std::abs(v * 1000 - std::round(v * 1000)) > 1e-7)
            throw std::runtime_error("Multipliers support up to 3 decimal places.");
    uint64_t last = 0;
    for (const auto& level : ecm_config::toml_string_array(checked.ecm_b1_levels, true)) {
        auto next = std::stoull(level);
        if (next <= last || next > 9007199254740991ull)
            throw std::runtime_error("Custom B1 levels must be strictly ascending integers.");
        last = next;
    }
}

bool PrimeNetShutdown::poll() {
    if (!process) return true;
    if (WaitForSingleObject(process, 0) != WAIT_TIMEOUT) {
        close_handle(process);
        pid = 0;
        return true;
    }
    if (pid) {
        const auto name = L"Local\\ECM_ELF_PrimeNet_" + std::to_wstring(pid);
        if (auto event = OpenEventW(EVENT_MODIFY_STATE, FALSE, name.c_str())) {
            if (SetEvent(event)) pid = 0;
            CloseHandle(event);
        }
    }
    return false;
}

void PrimeNetShutdown::finish() {
    for (int i = 0; i < 20 && !poll() && pid; ++i) Sleep(10);
    if (process) WaitForSingleObject(process, 1500);
    close_handle(process);
}

void PrimeNetManager::reset() {
    settings = {};
    loaded = false;
    restart_pending = false;
    preview_queue = false;
    action.clear(); error.clear(); reply.clear();
    confirmed_from.clear(); confirmed_to.clear(); token.clear();
    status = {}; plans = {}; selection = {}; summary = {};
    refresh = 0;
}

void PrimeNetManager::load(const ecm_config::TomlFile& file, bool clear_state) {
    if (clear_state) {
        error.clear();
        confirmed_from.clear(); confirmed_to.clear(); token.clear();
        plans = {}; selection = {}; status = {}; summary = {};
        refresh = 0;
    }
    settings = read_settings(file);
    loaded = true;
}

void PrimeNetManager::start_action(const std::string& act, const std::string& config_path,
                                   const ecm_config::TomlFile& config,
                                   const std::string& actions_csv,
                                   int worker, const std::string& preview_text,
                                   const std::string& from, const std::string& to,
                                   const std::string& confirm_token) {
    const bool background = act == "run";
    if ((background ? runner : command) || config_path.empty()) return;
    if (background) {
        restart_pending = !shutdown.poll();
        if (restart_pending) return;
    }
    error.clear();
    const bool live = config.get("primenet", "transport") == "https";
    const auto dir = ::primenet::state_dir(config_path, live);
    fs::path exe = fs::u8path(exe_dir()) / "ecm.exe";
    if (!fs::is_regular_file(exe)) {
        // Also check next to the workflow TOML if GUI v3 is deployed standalone.
        const auto beside = fs::u8path(config_path).parent_path() / "ecm.exe";
        if (fs::is_regular_file(beside)) exe = beside;
        else {
            const auto stage1 = config.get("gui", "exe");
            if (!stage1.empty()) {
                const auto resolved = fs::u8path(stage1).is_absolute()
                    ? fs::u8path(stage1) : fs::u8path(config_path).parent_path() / fs::u8path(stage1);
                if (fs::is_regular_file(resolved)) exe = resolved;
            }
        }
    }
    if (!fs::is_regular_file(exe))
        throw std::runtime_error("Cannot find ecm.exe beside the GUI or workflow.");
    fs::create_directories(dir);
    const auto suffix = std::to_string(GetCurrentProcessId());
    const auto verb = act == "confirm" ? "history" : act == "preview_queue" ? "preview" : act;
    std::wstring args = quoted_path(exe) + L" primenet " + fs::u8path(verb).wstring() +
                        L" --config " + quoted_path(fs::u8path(config_path));
    args += live ? L" --transport https" : L" --transport simulation";
    if (act == "communicate") args += L" --actions " + fs::u8path(actions_csv).wstring();
    if (background) {
        if (!truth(config.get("primenet", "keep_running")))
            args += L" --parent-pid " + std::to_wstring(GetCurrentProcessId());
    } else {
        auto out_file = dir / ("gui-" + suffix + "-" + std::to_string(GetTickCount64()) + ".json");
        reply = out_file.u8string();
        args += L" --output " + quoted_path(out_file);
        if (verb == "preview") {
            plans = {};
            preview_queue = act == "preview_queue";
            args += L" --worker " + std::to_wstring(worker);
            if (preview_queue) args += L" --source worktodo";
            else {
                auto path = fs::path(out_file).replace_extension(".txt");
                ecm_io::write_atomic(path, preview_text);
                args += L" --input " + quoted_path(path);
            }
        }
        if (act == "history" || act == "confirm") {
            const bool confirm = act == "confirm";
            const auto& f = confirm ? confirmed_from : from;
            const auto& t = confirm ? confirmed_to : to;
            for (const auto& value : {f, t})
                if (value.size() != 20 || value.find_first_not_of("0123456789-T:Z") != value.npos)
                    throw std::runtime_error("Invalid UTC timestamp range (expected YYYY-MM-DDTHH:MM:SSZ).");
            if (f > t) throw std::runtime_error("Start timestamp must precede end timestamp.");
            args += L" --from " + fs::u8path(f).wstring() + L" --to " + fs::u8path(t).wstring();
            if (confirm) {
                const auto& tok = confirm_token.empty() ? token : confirm_token;
                if (tok.empty() || tok.find_first_not_of("0123456789") != tok.npos)
                    throw std::runtime_error("Invalid confirmation token.");
                args += L" --confirm " + fs::u8path(tok).wstring();
            } else {
                selection = {};
                token.clear();
                confirmed_from = f;
                confirmed_to = t;
            }
        }
    }
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION child{};
    if (!CreateProcessW(exe.c_str(), args.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr,
                        dir.c_str(), &startup, &child))
        throw std::runtime_error("Cannot start PrimeNet helper: " + exe.u8string());
    CloseHandle(child.hThread);
    if (background) {
        runner = child.hProcess;
        pid = child.dwProcessId;
    } else {
        action = act;
        command = child.hProcess;
    }
}

void PrimeNetManager::stop(const ecm_config::TomlFile& config, bool exiting) {
    restart_pending = false;
    if (runner && !(exiting && truth(config.get("primenet", "keep_running")))) {
        shutdown = {runner, pid};
        runner = nullptr;
        shutdown.poll();
    }
    if (exiting) shutdown.finish();
    close_handle(runner);
    close_handle(command);
}

void PrimeNetManager::tick(unsigned long long now, Workflow& workflow, std::set<int>& resumable) {
    const bool stopped = shutdown.poll();
    if (workflow.config_path.empty() || !workflow.ready) return;
    try {
        if (!loaded) {
            load(workflow.config, false);
            if (settings.enabled) start_action("run", workflow.config_path, workflow.config);
        }
        if (restart_pending && settings.enabled && stopped)
            start_action("run", workflow.config_path, workflow.config);
        if (runner && WaitForSingleObject(runner, 0) != WAIT_TIMEOUT) {
            close_handle(runner);
            error = "PrimeNet background runner exited unexpectedly.";
        }
        if (command && WaitForSingleObject(command, 0) != WAIT_TIMEOUT) {
            close_handle(command);
            refresh = 0;
            auto path = fs::u8path(reply);
            std::error_code ignored;
            if (action == "preview") fs::remove(fs::path(path).replace_extension(".txt"), ignored);
            auto data = ecm_results::json::parse(ecm_io::read_file(path));
            fs::remove(path, ignored);
            if (data.has("error")) {
                error = data.get("error").text();
            } else {
                if (data.has("summary")) summary = data.get("summary");
                if (action == "preview" || action == "preview_queue") plans = std::move(data);
                else if (action == "history") {
                    selection = std::move(data);
                    token = selection.get("count").text() == "0" ? "" : selection.get("token").text();
                } else if (action == "confirm") {
                    selection = {};
                    token.clear();
                    confirmed_from.clear();
                    confirmed_to.clear();
                }
            }
        }
        if (now >= refresh) {
            refresh = now + 2000;
            const auto path = ::primenet::state_dir(
                workflow.config_path, workflow.config.get("primenet", "transport") == "https") / "status.json";
            if (fs::exists(path)) {
                status = ecm_results::json::parse(ecm_io::read_file(path));
                if (runner && settings.enabled && !workflow.config.dirty() && !workflow.task_watch_enabled()) {
                    for (const auto& w : workflow.controller.workers()) {
                        if (!w.autostart || !resumable.count(w.index) || w.stop_requested ||
                            w.state() != WorkerRunState::QueueEmpty || w.breaker_tripped() ||
                            workflow.paused(w.index))
                            continue;
                        const auto& jobs = status.get("jobs").items;
                        const bool queued = std::any_of(jobs.begin(), jobs.end(), [&](const auto& job) {
                            return job.get("worker").text() == std::to_string(w.index) &&
                                   job.get("phase").text() == "queued" && job.get("in_queue").text() == "1";
                        });
                        if (queued && workflow.controller.has_queued_task(w))
                            workflow.start(w.index, WorkerStart::Automatic);
                    }
                }
            } else {
                status = {};
            }
        }
    } catch (const std::exception& e) {
        error = e.what();
    }
}

} // namespace ecmgui
