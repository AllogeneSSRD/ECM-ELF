#include "../app.h"
#include "primenet/registration.h"
#include "primenet/work_preference.h"
#include "../ui/i18n.h"
#include "../ui/presentation.h"
#include "../ui/worker_presentation.h"
#include <filesystem>
#include <cmath>
#include <stdexcept>
#include <windows.h>

namespace ecmgui_v2 {
namespace {
namespace fs = std::filesystem;
using Json = ecm_results::json::Value;
const char *types[] = {"F", "NF", "PRP", "S1-NF"};
const ecm_config::PrimeNetValues initial;
const std::pair<const char *, std::string> defaults[] = {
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
    {"checkin_hours", std::to_string(initial.checkin_hours)}};
bool truth(const std::string &value) { return value == "true" || value == "1"; }
void read_settings(PrimeNetPanel &p, const ecm_config::TomlFile &file) {
    p.loaded = true;
    p.live = file.get("primenet", "transport") == "https";
    p.acknowledged = false;
    p.user = file.get("shared", "user");
    p.user_id = file.get("primenet", "user_id");
    p.computer = file.get("shared", "computer");
    p.enabled = truth(file.get("primenet", "enabled"));
    p.manual = file.get("primenet", "communication_mode") == "manual";
    p.keep = truth(file.get("primenet", "keep_running"));
    p.proofs =
        truth(file.get("primenet", "auto_upload_proofs", initial.auto_upload_proofs ? "true" : "false"));
    p.upload = truth(file.get("primenet", "auto_upload", initial.auto_upload ? "true" : "false"));
    p.options["auto_fetch"] = file.get("primenet", "auto_fetch", initial.auto_fetch ? "true" : "false");
    for (auto &[name, def] : defaults)
        p.options[name] = file.get("primenet", name, def);
    if (!file.has("primenet", "ecm_b1_map") && p.options["ecm_b1_levels"] != "[]")
        p.options["ecm_b1_map"] = "custom";
    auto list = ecm_config::toml_string_array(
        file.get("primenet", "upload_types", ecm_config::PrimeNetValues{}.upload_types));
    for (size_t i = 0; i < std::size(types); ++i)
        p.types[i] = std::find(list.begin(), list.end(), types[i]) != list.end();
}

std::vector<std::string> selected_types(const PrimeNetPanel &p) {
    std::vector<std::string> list;
    for (size_t i = 0; i < std::size(types); ++i)
        if (p.types[i])
            list.emplace_back(types[i]);
    return list;
}

void settings(PrimeNetPanel &p, ecm_config::TomlFile &file, bool zh) {
    auto text = [&](const char *key) { return ui::text(key, zh); };
    if (file.dirty())
        throw std::runtime_error(text("pn.busy"));
    file.set("shared", "user", ecm_config::trim(p.user));
    file.set("primenet", "user_id", ecm_config::trim(p.user_id));
    file.set("shared", "computer", ecm_config::trim(p.computer));
    if (p.live != (file.get("primenet", "transport") == "https"))
        file.set("primenet", "last_sync_utc", "");
    file.set("primenet", "transport", p.live ? "https" : "simulation");
    ::primenet::check_registration(file);
    file.set("primenet", "enabled", "true");
    file.set("primenet", "communication_mode", p.manual ? "manual" : "auto");
    file.set("primenet", "keep_running", p.keep ? "true" : "false");
    file.set("primenet", "auto_upload_proofs", p.proofs ? "true" : "false");
    file.set("primenet", "auto_upload", p.upload ? "true" : "false");
    file.set("primenet", "upload_types", ecm_config::encode_toml_string_array(selected_types(p)));
    ecm_config::PrimeNetValues checked;
    for (auto &[name, value] : p.options) {
        if (name != "ecm_b1_map" && !file.has("primenet", name) &&
            std::any_of(std::begin(defaults), std::end(defaults),
                        [&](auto &entry) { return name == entry.first && value == entry.second; }))
            continue;
        file.set("primenet", name, value);
        ecm_config::apply(checked, {{name, file.get("primenet", name)}}, ecm_config::primenet_bindings);
    }
    if ((checked.max_exponent && checked.min_exponent >= checked.max_exponent) ||
        (checked.ecm_max_curves && checked.ecm_min_curves > checked.ecm_max_curves) ||
        (checked.ecm_b1_map == "custom" && checked.ecm_b1_levels == "[]"))
        throw std::runtime_error(text("pn.invalid_settings"));
    for (double v : {checked.ecm_bounds_multiplier, checked.ecm_b1_min_ratio, checked.ecm_b1_max_ratio})
        if (!std::isfinite(v) || std::abs(v * 1000 - std::round(v * 1000)) > 1e-7)
            throw std::runtime_error(text("pn.decimals"));
    uint64_t last = 0;
    for (auto &level : ecm_config::toml_string_array(checked.ecm_b1_levels, true)) {
        auto next = std::stoull(level);
        if (next <= last || next > 9007199254740991ull)
            throw std::runtime_error(text("pn.invalid_settings"));
        last = next;
    }
}

bool edit(const char *name, std::string &value, const char *hint = nullptr, ImGuiInputTextFlags flags = 0) {
    std::vector<char> buf(std::max(size_t(2048), value.size() + 1));
    std::copy(value.begin(), value.end(), buf.begin());
    if (!ImGui::InputTextWithHint(name, hint ? hint : "", buf.data(), buf.size(), flags))
        return false;
    value = buf.data();
    return true;
}
void close_handle(void *&h) {
    if (h)
        CloseHandle(h);
    h = nullptr;
}
std::wstring quoted_path(const fs::path &path) { return L"\"" + path.wstring() + L"\""; }

void proof_list(PrimeNetPanel &p, bool zh) {
    const auto &proofs = p.status.get("proofs").items;
    if (proofs.empty()) return;
    auto tr = [zh](const char *key) { return ui::text(key, zh); };
    const size_t uploaded = std::count_if(proofs.begin(), proofs.end(), [](const auto &v) {
        return v.get("state").text() == "uploaded";
    });
    const auto title = std::string(tr("pn.proofs")) + "   ·   " + tr("pn.pending_proofs") + " " +
                       std::to_string(proofs.size() - uploaded) + "   ·   " + tr("pn.proof_uploaded") +
                       " " + std::to_string(uploaded) + "###pn.proof_list";
    if (!ImGui::CollapsingHeader(title.c_str())) return;
    if (uploaded) ui::checkbox(tr("pn.show_uploaded"), &p.show_uploaded);
    const size_t visible = p.show_uploaded ? proofs.size() : proofs.size() - uploaded;
    if (!visible) {
        ImGui::TextDisabled("%s", tr("pn.proofs_done"));
        return;
    }
    const float height = ImGui::GetTextLineHeightWithSpacing() * std::min<size_t>(visible + 1, 7);
    if (ImGui::BeginChild("##pn.proof_rows", {-1, height})) {
        for (const auto &item : proofs) {
            const auto state = item.get("state").text();
            if (!p.show_uploaded && state == "uploaded") continue;
            uint64_t bytes = 0, received = 0;
            ecm_log::number(item.get("bytes").text(), bytes);
            ecm_log::number(item.get("received").text(), received);
            ImGui::TextWrapped("M%s  •  %s   %.2f / %.2f MiB", item.get("exponent").text().c_str(),
                               tr(("pn.proof_" + state).c_str()), double(received) / 1048576, double(bytes) / 1048576);
            if (!item.get("error").text().empty()) ImGui::TextWrapped("%s", item.get("error").text().c_str());
        }
    }
    ImGui::EndChild();
}

// All dates are UTC, including custom ranges. Limit the day after changing
// year or month so February and leap years cannot produce invalid timestamps.
bool date_picker(const char *label, HistoryDate &date, int current_year) {
    ImGui::PushID(label);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(label);
    ImGui::SameLine();
    bool changed = false;
    auto pick = [&](const char *id, int &value, int low, int high) {
        ImGui::PushID(id);
        const auto format = [](int n) { return (n < 10 ? "0" : "") + std::to_string(n); };
        ImGui::SetNextItemWidth(ImGui::CalcTextSize(high > 99 ? "0000" : "00").x +
                                ImGui::GetFrameHeight() + 2 * ImGui::GetStyle().FramePadding.x);
        if (ImGui::BeginCombo("##value", format(value).c_str())) {
            for (int i = low; i <= high; ++i) {
                if (ImGui::Selectable(format(i).c_str(), i == value)) {
                    value = i;
                    changed = true;
                }
                if (i == value) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
        ImGui::PopID();
    };
    auto separator = [](const char *value) {
        ImGui::SameLine(0, 2);
        ImGui::TextDisabled("%s", value);
        ImGui::SameLine(0, 2);
    };
    pick("year", date.year, 1970, current_year);
    separator("-");
    pick("month", date.month, 1, 12);
    separator("-");
    date.day = std::min(date.day, date.days());
    pick("day", date.day, 1, date.days());
    if (ImGui::GetContentRegionAvail().x > ImGui::GetFontSize() * 25) ImGui::SameLine();
    pick("hour", date.hour, 0, 23);
    separator(":");
    pick("minute", date.minute, 0, 59);
    separator(":");
    pick("second", date.second, 0, 59);
    ImGui::PopID();
    return changed;
}

void preview_results(PrimeNetPanel &p, bool zh) {
    if (p.plans.type != 'a') return;
    const auto tr = [zh](const char *key) { return ui::text(key, zh); };
    const auto &rows = p.plans.items;
    const auto errors = std::count_if(rows.begin(), rows.end(), [](const auto &v) { return v.has("error"); });
    ImGui::Text("%s  ·  %s %zu   %s %zu", tr(p.preview_queue ? "pn.queue_source" : "pn.input_source"),
                tr("pn.valid_rows"), rows.size() - errors, tr("pn.bad_rows"), size_t(errors));
    if (rows.empty()) return;
    if (p.selected_plan < 0 || size_t(p.selected_plan) >= rows.size()) p.selected_plan = 0;
    const float height = ImGui::GetTextLineHeightWithSpacing() * std::min<size_t>(rows.size() + 2, 9);
    if (ImGui::BeginTable("##pn.preview_table", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
                          ImGuiTableFlags_Resizable | ImGuiTableFlags_BordersInnerV, {-1, height})) {
        ImGui::TableSetupScrollFreeze(0, 1);
        for (const auto key : {"pn.line_no", "pn.worker", "pn.task_kind", "pn.target"})
            ImGui::TableSetupColumn(tr(key), ImGuiTableColumnFlags_WidthFixed);
        ImGui::TableSetupColumn(tr("pn.parameters"), ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableHeadersRow();
        ImGuiListClipper clip;
        clip.Begin(int(rows.size()));
        while (clip.Step()) for (int i = clip.DisplayStart; i < clip.DisplayEnd; ++i) {
            const auto &v = rows[i];
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::PushID(i);
            if (ImGui::Selectable(v.get("row").text("—").c_str(), i == p.selected_plan,
                                  ImGuiSelectableFlags_SpanAllColumns)) p.selected_plan = i;
            ImGui::PopID();
            for (auto key : {"worker", "kind", "target"}) {
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(v.get(key).text("—").c_str());
            }
            ImGui::TableNextColumn();
            if (v.has("error")) ImGui::TextUnformatted(v.get("error").text().c_str());
            else if (v.has("original_b1"))
                ImGui::Text("B1 %s → %s   × %s", v.get("original_b1").text().c_str(),
                            v.get("b1").text().c_str(), v.get("curves").text().c_str());
            else if (v.has("save")) {
                auto curves = v.get("curves").text();
                if (curves == "0") curves = tr("pn.remaining_curves");
                ImGui::Text("B2 %s   %s %s   %s %s   %s", v.get("b2").text().c_str(),
                            tr("pn.skip_curves"), v.get("skip").text().c_str(), tr("pn.curves"), curves.c_str(),
                            v.get("save").text().c_str());
            } else if (v.has("tests_saved"))
                ImGui::Text("TF %s   tests_saved %s", v.get("depth").text().c_str(), v.get("tests_saved").text().c_str());
            else if (v.has("b1"))
                ImGui::Text("B1 %s   B2 %s", v.get("b1").text().c_str(), v.get("b2").text().c_str());
            else ImGui::TextUnformatted(v.get("aid").text().c_str());
        }
        ImGui::EndTable();
    }
    const auto &v = rows[p.selected_plan];
    if (v.has("error")) {
        ImGui::TextWrapped("%s", v.get("error").text().c_str());
        return;
    }
    if (v.has("original_b1")) {
        ImGui::TextWrapped("B1 %s → %s → %s (%s)   B2 0", v.get("original_b1").text().c_str(),
                           v.get("scaled").text().c_str(), v.get("b1").text().c_str(), v.get("source").text().c_str());
        ImGui::TextWrapped("%s ×%s    %s ×%s", tr("pn.map_ratio"), v.get("mapping_ratio").text().c_str(),
                           tr("pn.overall_ratio"), v.get("total_ratio").text().c_str());
    }
    if (v.get("kind").text() == "Pfactor") ImGui::TextWrapped("%s", tr("pn.pfactor_note"));
    if (ImGui::Button(tr("pn.copy_row"))) ImGui::SetClipboardText(v.get("line").text().c_str());
    if (ImGui::BeginChild("##pn.preview_line", {-1, ImGui::GetTextLineHeightWithSpacing() * 3}))
        ImGui::TextWrapped("%s", v.get("line").text().c_str());
    ImGui::EndChild();
}

void history_window(PrimeNetPanel &p, bool zh) {
    auto tr = [zh](const char *key) { return ui::text(key, zh); };
    const auto now = std::time(nullptr);
    if (p.from.empty()) p.set_window(p.period, now);
    const char *keys[]{"pn.day", "pn.week", "pn.month", "pn.today", "pn.all_time", "pn.custom_range"};
    for (int i = 0; i < int(std::size(keys)); ++i) {
        const auto choice = static_cast<HistoryWindow>(i);
        const auto label = tr(keys[i]);
        if (i && ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x +
                     ImGui::CalcTextSize(label).x + 2 * ImGui::GetStyle().FramePadding.x <=
                     ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x)
            ImGui::SameLine();
        const bool active = p.period == choice;
        if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_HeaderActive));
        if (ImGui::Button(label)) p.set_window(choice, now);
        if (active) ImGui::PopStyleColor();
    }
    if (p.period == HistoryWindow::Custom) {
        const auto year = HistoryDate::utc(now).year;
        bool changed = date_picker(tr("pn.from"), p.first, year);
        changed |= date_picker(tr("pn.to"), p.last, year);
        if (ImGui::Button(tr("pn.full_days"))) {
            p.first.hour = p.first.minute = p.first.second = 0;
            p.last.hour = 23;
            p.last.minute = p.last.second = 59;
            changed = true;
        }
        if (changed) p.set_window(p.period, now);
    } else if (p.selection.has("count")) {
        ImGui::TextWrapped("%s  —  %s", p.confirmed_from.c_str(), p.confirmed_to.c_str());
    }
}
} // namespace

void App::start_primenet(const std::string &action) {
    auto &p = primenet;
    bool background = action == "run";
    if ((background ? p.runner : p.command) || config_path.empty())
        return;
    if (background) {
        p.restart_pending = !primenet_shutdown_.poll();
        if (p.restart_pending)
            return;
    }
    p.error.clear();
    const bool zh = state.ui_language == "zh";
    try {
        const bool live = config.get("primenet", "transport") == "https";
        const auto dir = ::primenet::state_dir(config_path, live),
                   exe = fs::u8path(ecmgui::exe_dir()) / "ecm.exe";
        if (!fs::is_regular_file(exe))
            throw std::runtime_error(ui::text("pn.exe", zh));
        fs::create_directories(dir);
        const auto suffix = std::to_string(GetCurrentProcessId());
        const auto verb = action == "confirm" ? "history" : action == "preview_queue" ? "preview" : action;
        std::wstring args = quoted_path(exe) + L" primenet " +
                            fs::u8path(verb).wstring() + L" --config " +
                            quoted_path(fs::u8path(config_path));
        args += live ? L" --transport https" : L" --transport simulation";
        if (action == "communicate")
            args += L" --actions " + fs::u8path(p.actions()).wstring();
        if (background) {
            if (!truth(config.get("primenet", "keep_running")))
                args += L" --parent-pid " + std::to_wstring(GetCurrentProcessId());
        } else {
            auto reply = dir / ("gui-" + suffix + "-" + std::to_string(GetTickCount64()) + ".json");
            p.reply = reply.u8string();
            args += L" --output " + quoted_path(reply);
            if (verb == "preview") {
                p.plans = {};
                p.selected_plan = -1;
                p.preview_queue = action == "preview_queue";
                args += L" --worker " + std::to_wstring(p.worker);
                if (p.preview_queue)
                    args += L" --source worktodo";
                else {
                    auto path = fs::path(reply).replace_extension(".txt");
                    ecm_io::write_atomic(path, p.preview.text());
                    args += L" --input " + quoted_path(path);
                }
            }
            if (action == "history" || action == "confirm") {
                bool confirm = action == "confirm";
                if (!confirm) p.set_window(p.period, std::time(nullptr));
                const auto &from = confirm ? p.confirmed_from : p.from;
                const auto &to = confirm ? p.confirmed_to : p.to;
                for (auto &value : {from, to})
                    if (value.size() != 20 || value.find_first_not_of("0123456789-T:Z") != value.npos)
                        throw std::runtime_error(ui::text("pn.range_error", zh));
                args += L" --from " + fs::u8path(from).wstring() + L" --to " + fs::u8path(to).wstring();
                if (confirm) {
                    if (p.token.empty() || p.token.find_first_not_of("0123456789") != p.token.npos)
                        return;
                    args += L" --confirm " + fs::u8path(p.token).wstring();
                } else {
                    p.selection = {};
                    p.token.clear();
                    p.confirmed_from = from;
                    p.confirmed_to = to;
                }
            }
        }
        STARTUPINFOW startup{};
        startup.cb = sizeof(startup);
        PROCESS_INFORMATION child{};
        if (!CreateProcessW(exe.c_str(), args.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr,
                            dir.c_str(), &startup, &child))
            throw std::runtime_error(ui::text("pn.exe", zh));
        CloseHandle(child.hThread);
        if (background) {
            p.runner = child.hProcess;
            p.pid = child.dwProcessId;
        } else {
            p.action = action;
            p.command = child.hProcess;
        }
    } catch (const std::exception &e) {
        p.error = e.what();
    }
}
bool PrimeNetShutdown::poll() {
    if (!process)
        return true;
    if (WaitForSingleObject(process, 0) != WAIT_TIMEOUT) {
        close_handle(process);
        pid = 0;
        return true;
    }
    // The child may not have created its event yet. Retry on the next tick.
    if (pid) {
        const auto name = L"Local\\ECM_ELF_PrimeNet_" + std::to_wstring(pid);
        if (auto event = OpenEventW(EVENT_MODIFY_STATE, FALSE, name.c_str())) {
            if (SetEvent(event))
                pid = 0;
            CloseHandle(event);
        }
    }
    return false;
}

void PrimeNetShutdown::finish() {
    for (int i = 0; i < 20 && !poll() && pid; ++i)
        Sleep(10);
    if (process)
        WaitForSingleObject(process, 1500);
    close_handle(process);
}

void App::reload_primenet_settings() {
    if (!primenet.loaded) return;
    primenet.step = 0;
    read_settings(primenet, config);
}

void App::stop_primenet(bool exiting) {
    auto &p = primenet;
    p.restart_pending = false;
    if (p.runner && !(exiting && truth(config.get("primenet", "keep_running")))) {
        primenet_shutdown_ = {p.runner, p.pid};
        p.runner = nullptr;
        primenet_shutdown_.poll();
    }
    if (exiting)
        primenet_shutdown_.finish();
    close_handle(p.runner);
    close_handle(p.command);
}
void App::tick_primenet(unsigned long long now) {
    auto &p = primenet;
    const bool stopped = primenet_shutdown_.poll();
    if (config_path.empty())
        return;
    try {
        if (!p.loaded) {
            read_settings(p, config);
            if (p.enabled)
                start_primenet("run");
        }
        if (p.restart_pending && p.enabled && stopped)
            start_primenet("run");
        if (p.runner && WaitForSingleObject(p.runner, 0) != WAIT_TIMEOUT) {
            close_handle(p.runner);
            p.error = ui::text("pn.failed", state.ui_language == "zh");
        }
        if (p.command && WaitForSingleObject(p.command, 0) != WAIT_TIMEOUT) {
            close_handle(p.command);
            p.refresh = 0;
            auto path = fs::u8path(p.reply);
            std::error_code ignored;
            if (p.action == "preview")
                fs::remove(fs::path(path).replace_extension(".txt"), ignored);
            auto data = ecm_results::json::parse(ecm_io::read_file(path));
            fs::remove(path, ignored);
            p.accept_reply(std::move(data));
        }
        if (now >= p.refresh && p.enabled) {
            p.refresh = now + 2000;
            auto path = ::primenet::state_dir(config_path, config.get("primenet", "transport") == "https") /
                        "status.json";
            if (fs::exists(path)) {
                p.status = ecm_results::json::parse(ecm_io::read_file(path));
                // A ga can arrive after the worker has already exited with an
                // empty queue. Only resume workers armed at successful startup.
                if (p.runner && !config.dirty() && !task_watch_enabled()) {
                    for (const auto &w : controller.workers()) {
                        if (!w.autostart || !primenet_resumable_.count(w.index) || w.stop_requested ||
                            w.state() != ecmgui::WorkerRunState::QueueEmpty || w.breaker_tripped() ||
                            scheduled_paused_.count(w.index))
                            continue;
                        const auto &jobs = p.status.get("jobs").items;
                        const bool queued = std::any_of(jobs.begin(), jobs.end(), [&](const auto &job) {
                            return job.get("worker").text() == std::to_string(w.index) &&
                                   job.get("phase").text() == "queued" && job.get("in_queue").text() == "1";
                        });
                        if (queued && controller.has_queued_task(w))
                            start(w.index, ecmgui::WorkerStart::Automatic);
                    }
                }
            }
        }
    } catch (const std::exception &e) {
        p.error = e.what();
    }
}

void PrimeNetPanel::draw_worker_table(bool zh) const {
    const auto tr = [zh](const char *key) { return ui::text(key, zh); };
    const auto &workers = status.get("workers").items;
    // Keep fitting headers and live rows after the initial, often empty, status snapshot.
    constexpr auto flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerV |
                           ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_NoSavedSettings |
                           ImGuiTableFlags_ScrollX | ImGuiTableFlags_ScrollY;
    const float height = ImGui::GetTextLineHeightWithSpacing() * std::min(10, int(workers.size() + 2));
    if (ImGui::BeginTable("##pn.workers", 7, flags, {0, height})) {
        ImGui::TableSetupScrollFreeze(1, 1);
        for (auto col : {"pn.worker", "pn.local_pref", "pn.last_pref", "pn.pref_status",
                         "pn.worktodo_tasks", "pn.duration", "pn.state"})
            ImGui::TableSetupColumn(tr(col));
        ImGui::TableHeadersRow();
        for (const auto &w : workers) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(w.get("worker").text().c_str());
            for (auto key : {"work_preference", "last_preference"}) {
                ImGui::TableNextColumn();
                const auto pref = w.get(key).text();
                ImGui::TextUnformatted(pref.empty() ? "—" : tr(("pn.pref" + pref).c_str()));
                if (std::string_view(key) == "work_preference" && w.has("assignment_guard"))
                    ImGui::SetItemTooltip("%s   %s", tr("pn.assignment_guard"),
                        tr(("pn.guard_" + w.get("assignment_guard").text()).c_str()));
            }
            ImGui::TableNextColumn();
            const auto pref_status = w.get("preference_status").text();
            ImGui::TextUnformatted(pref_status.empty() ? "—" : tr(("pn.pref_" + pref_status).c_str()));
            ImGui::SetItemTooltip("%s", tr("pn.pref_status_hint"));
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(w.get("worktodo_tasks").text("—").c_str());
            ImGui::SetItemTooltip("%s", tr("pn.worktodo_tasks_hint"));
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(PrimeNetPanel::worker_eta(w).c_str());
            if (w.has("timing_wait"))
                ImGui::SetItemTooltip("%s\n%s", tr("pn.duration_hint"),
                                      tr(("pn.wait_" + w.get("timing_wait").text()).c_str()));
            else
                ImGui::SetItemTooltip("%s", tr("pn.duration_hint"));
            ImGui::TableNextColumn();
            auto reason = w.get("status").text();
            if (reason == "unknown_duration" && w.has("timing_wait"))
                reason = "wait_" + w.get("timing_wait").text();
            ImGui::TextUnformatted(
                tr(("pn." + (reason == "review" ? std::string("review_job") : reason)).c_str()));
            if (w.has("stage2_backlog_guard") && ImGui::BeginItemTooltip()) {
                ImGui::Text("%s  %s", tr("pn.stage2_backlog_guard"),
                            tr(("pn.backlog_" + w.get("stage2_backlog_guard").text()).c_str()));
                for (const auto &r : w.get("backlog_receivers").items) {
                    auto duration = [&](const char *key) {
                        uint64_t seconds = 0;
                        return ecm_log::number(r.get(key).text(), seconds)
                            ? PrimeNetPanel::compact_time(seconds) : std::string("—");
                    };
                    ImGui::Separator();
                    ImGui::Text("Worker %s  %s", r.get("worker").text().c_str(),
                                tr(("pn." + r.get("reason").text()).c_str()));
                    ImGui::Text("%s  %s   %s  %s", tr("pn.backlog_actual"), duration("queued").c_str(),
                                tr("pn.backlog_incoming"), duration("incoming").c_str());
                    if (w.get("stage2_backlog_guard").text() == "strict")
                        ImGui::Text("%s  %s", tr("pn.backlog_peak"), duration("peak").c_str());
                    ImGui::Text("%s  %s / %s", tr("pn.backlog_limits"), duration("limit").c_str(),
                                duration("resume").c_str());
                }
                ImGui::EndTooltip();
            }
        }
        ImGui::EndTable();
    }
}

void App::draw_primenet(bool zh) {
    auto &p = primenet;
    auto tr = [&](const char *name) { return ui::text(name, zh); };
    auto note = [&](const char *msg) { ImGui::TextWrapped("%s", tr(msg)); };
    auto button = [&](const char *msg) { return ImGui::Button(tr(msg)); };
    ImGui::SeparatorText("PrimeNet");
    note(p.live ? "pn.online" : "pn.intro");
    if (config_path.empty()) {
        note("pn.open");
        return;
    }
    if (!p.loaded)
        return;
    ImGui::PushID("primenet");
    struct PopId {
        ~PopId() { ImGui::PopID(); }
    } pop;
    if (!p.error.empty())
        ImGui::TextWrapped("%s", p.error.c_str());
    auto save = [&](bool enable) {
        try {
            if (!refresh_workflow()) throw std::runtime_error(status);
            auto next = config;
            if (enable)
                settings(p, next, zh);
            else {
                if (next.dirty())
                    throw std::runtime_error(tr("pn.busy"));
                next.set("primenet", "enabled", "false");
            }
            std::string error;
            if (!next.save(error, &workflow_source_))
                throw std::runtime_error(error);
            stop_primenet(false);
            adopt_workflow(std::move(next));
            p.step = 0;
            p.refresh = 0;
            p.error.clear();
            p.clear_history();
            p.plans = {};
            p.status = {};
            p.summary = {};
            read_settings(p, config);
            if (enable)
                start_primenet("run");
            toast(tr("pn.saved"));
        } catch (const std::exception &e) {
            p.error = e.what();
        }
    };
    auto first = [&]() {
        ImGui::SeparatorText(tr("pn.identity"));
        note("pn.identity_help");
        ImGui::BeginDisabled(p.enabled);
        edit(tr("pn.user"), p.user);
        edit(tr("pn.user_id"), p.user_id, nullptr, ImGuiInputTextFlags_Password);
        edit(tr("pn.computer"), p.computer);
        ImGui::EndDisabled();
    };
    auto options = [&]() {
        ImGui::SeparatorText(tr("pn.settings"));
        if (!p.enabled) {
            if (ui::checkbox(tr("pn.https"), &p.live))
                p.acknowledged = false;
        }
        if (p.live)
            note("pn.disclosure");
        bool fetch = truth(p.options["auto_fetch"]);
        if (ui::checkbox(tr("pn.fetch"), &fetch))
            p.options["auto_fetch"] = fetch ? "true" : "false";
        ui::checkbox(tr("pn.submit"), &p.upload);
        ui::checkbox(tr("pn.stay"), &p.keep);
        ui::checkbox(tr("pn.manual_only"), &p.manual);
        ImGui::TextUnformatted(tr("pn.scope"));
        for (size_t i = 0; i < std::size(types); ++i) {
            if (i && ImGui::GetContentRegionAvail().x > 420)
                ImGui::SameLine();
            ui::checkbox(types[i], &p.types[i]);
        }
        note("pn.normal");
        ImGui::BeginDisabled(!p.upload || !p.types[2]);
        ui::checkbox(tr("pn.upload_proofs"), &p.proofs);
        ImGui::EndDisabled();
        if (ImGui::CollapsingHeader(tr("pn.advanced"))) {
            note("pn.limits_help");
            note("pn.advanced_hint");
            for (auto &[key, _] : defaults) {
                auto &value = p.options[key];
                auto label = tr((std::string("pn.") + key).c_str());
                ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x * 0.48f);
                const std::string_view name = key;
                const bool backlog = name == "stage2_backlog_guard";
                const bool guard = backlog || name == "assignment_guard";
                if (name == "ecm_b1_map" || name == "ecm_b1_fallback" ||
                    name == "work_preference" || guard) {
                    auto caption = [&](const char *choice) {
                        if (name == "work_preference")
                            return tr((std::string("pn.pref") + choice).c_str());
                        if (guard)
                            return tr((std::string(backlog ? "pn.backlog_" : "pn.guard_") + choice).c_str());
                        return choice;
                    };
                    if (ImGui::BeginCombo(label, caption(value.c_str()))) {
                        auto select = [&](const std::string &choice) {
                            if (ImGui::Selectable(caption(choice.c_str()), value == choice))
                                value = choice;
                        };
                        if (name == "work_preference") {
                            for (const auto &entry : ::primenet::work_preferences)
                                select(std::to_string(entry.code));
                        } else if (guard) {
                            for (const auto *mode : {"off", "normal", "strict"})
                                select(mode);
                        } else {
                            select("builtin");
                            if (name == "ecm_b1_map") {
                                select("custom");
                                select("off");
                            } else
                                select("keep");
                        }
                        ImGui::EndCombo();
                    }
                    if (guard)
                        ImGui::SetItemTooltip("%s", tr(backlog ? "pn.backlog_hint" : "pn.guard_hint"));
                } else
                    edit(label, value);
            }
        }
    };
    if (p.step) {
        if (p.step == 1)
            first();
        if (p.step == 2)
            options();
        if (p.step == 3) {
            ImGui::SeparatorText(tr("pn.review"));
            ImGui::TextWrapped("%s  /  %s", p.user.c_str(), p.computer.c_str());
            auto summary = ecm_config::encode_toml_string_array(selected_types(p));
            ImGui::TextWrapped("%s   %s", tr("pn.scope"), summary.c_str());
            ImGui::TextWrapped("%s   %s   |   %s   %s", tr("pn.fetch"), p.options["auto_fetch"].c_str(),
                               tr("pn.submit"), p.upload ? "true" : "false");
            ImGui::TextWrapped("%s   %s", tr("pn.assignment_guard"),
                               tr(("pn.guard_" + p.options["assignment_guard"]).c_str()));
            if (p.upload && p.types[2] && p.proofs)
                note("pn.upload_proofs");
            note("pn.plan");
            if (!p.enabled)
                note("pn.startup");
            if (p.live) {
                note("pn.disclosure");
                ui::checkbox(tr("pn.consent"), &p.acknowledged);
            }
        }
        ImGui::Spacing();
        if (button("pn.cancel")) {
            p.step = 0;
            read_settings(p, config);
            p.error.clear();
        }
        if (p.step > 1) {
            ImGui::SameLine();
            if (button("pn.back")) {
                p.acknowledged = false;
                --p.step;
                return;
            }
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(ecm_config::trim(p.user).empty() || ecm_config::trim(p.computer).empty() ||
                             (p.step == 3 && p.live && !p.acknowledged));
        if (p.step == 3) {
            if (button(p.enabled ? "pn.save" : !p.live ? "pn.activate" : p.manual ? "pn.save_mode" : "pn.connect"))
                save(true);
        } else if (p.step && button("pn.next")) {
            try {
                if (p.step == 2) {
                    auto copy = config;
                    settings(p, copy, zh);
                }
                ++p.step;
                p.error.clear();
            } catch (const std::exception &e) {
                p.error = e.what();
            }
        }
        ImGui::EndDisabled();
        return;
    }
    if (!p.enabled) {
        ImGui::Spacing();
        note("pn.startup");
        if (button("pn.onboard"))
            p.step = 1;
    } else {
        const auto *runner_state = p.restart_pending ? "pn.restarting" : p.runner ? "pn.running" : "pn.idle";
        ImGui::TextWrapped("%s  •  %s / %s", tr(runner_state), p.user.c_str(), p.computer.c_str());
        ImGui::TextWrapped("%s   %s", tr("pn.last"), p.status.get("last_sync_utc").text("—").c_str());
        constexpr auto zero = "0";
        const auto &activity = p.status.get("activity");
        ImGui::TextWrapped("%s   •   %s", tr(p.manual ? "pn.manual_only" : "pn.automatic"),
                           tr(p.status.get("registered").text() == "1" ? "pn.registered" : "pn.unconfirmed"));
        ImGui::TextWrapped("%s   %s", tr("pn.last_computer_update_utc"),
                           activity.get("last_computer_update_utc").text("—").c_str());
        if (ImGui::CollapsingHeader(tr("pn.timestamps"))) {
            for (const auto key : {"last_contact_utc", "last_preferences_utc", "last_progress_utc", "last_result_utc",
                                   "last_proof_upload_utc", "last_reconcile_utc"})
                ImGui::TextWrapped("%s   %s", tr((std::string("pn.") + key).c_str()),
                                   activity.get(key).text("—").c_str());
        }
        if (p.command)
            note("pn.inflight");
        const auto &latest = activity.get("latest");
        const auto &summary = p.summary.get("time").text() >= latest.get("time").text() ? p.summary : latest;
        if (summary.has("time")) {
            ImGui::TextWrapped("%s   %s", tr("pn.summary"), summary.get("time").text().c_str());
            if (summary.has("error") && !p.status.has("error") && p.error.empty())
                ImGui::TextWrapped("%s", summary.get("error").text().c_str());
            if (!summary.has("error") && summary.get("contacted").text() == "0")
                note("pn.no_contact");
            for (const auto key : {"computer", "preferences", "preferences_sent", "unconfirmed_preferences",
                                   "moved", "unconfirmed_moves", "progress", "results", "proofs", "fetched",
                                   "matched", "recovered", "blocked", "skipped"}) {
                if (!summary.has(key) || summary.get(key).text() == "0")
                    continue;
                ImGui::TextWrapped("  %s   %s", tr((std::string("pn.count_") + key).c_str()),
                                   summary.get(key).text().c_str());
            }
        }
        if (p.status.has("worker_count_unconfirmed"))
            note("pn.worker_count_unconfirmed");
        if (p.status.has("preference_error"))
            ImGui::TextWrapped("%s", p.status.get("preference_error").text().c_str());
        if (p.status.has("error"))
            ImGui::TextWrapped("%s", p.status.get("error").text().c_str());
        ImGui::BeginDisabled(p.command || p.restart_pending);
        if (!p.runner && !p.restart_pending) {
            if (button("pn.start"))
                start_primenet("run");
            ImGui::SameLine();
        }
        if (button("pn.sync"))
            start_primenet("sync");
        ImGui::SetItemTooltip("%s", tr("pn.sync_hint"));
        auto open = [&](bool reconcile) {
            p.draft_manual = p.manual;
            p.contact = true;
            p.routine = !reconcile;
            p.reconcile = reconcile;
            p.computer_update = p.update_preferences = p.force_progress = false;
            ImGui::OpenPopup(tr("pn.communication"));
        };
        ImGui::SameLine(0, 1);
        if (ImGui::ArrowButton("##communication", ImGuiDir_Down))
            open(false);
        ImGui::SetItemTooltip("%s", tr("pn.communication"));
        ImGui::SameLine();
        if (button("pn.recover"))
            open(true);
        ImGui::SetItemTooltip("%s", tr("pn.reconcile_hint"));
        if (p.upload && p.types[2] && p.proofs &&
            std::any_of(p.status.get("proofs").items.begin(), p.status.get("proofs").items.end(),
                        [](const auto &item) { return item.get("state").text() != "uploaded"; })) {
            ImGui::SameLine();
            if (button("pn.retry_proofs"))
                start_primenet("proofs");
        }
        if (ImGui::GetContentRegionAvail().x > 540)
            ImGui::SameLine();
        if (button("pn.edit"))
            p.step = 2;
        ImGui::SameLine();
        if (button("pn.disable"))
            save(false);
        ImGui::EndDisabled();
        const float width = std::min(ImGui::GetFontSize() * 32.f, ImGui::GetIO().DisplaySize.x * 0.94f);
        ImGui::SetNextWindowSize(ImVec2(width, 0), ImGuiCond_Always);
        ImGui::SetNextWindowSizeConstraints(ImVec2(0, 0), ImVec2(width, ImGui::GetIO().DisplaySize.y * 0.94f));
        if (ImGui::BeginPopupModal(tr("pn.communication"), nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::SeparatorText(tr("pn.policy"));
            if (ImGui::RadioButton(tr("pn.automatic"), !p.draft_manual))
                p.draft_manual = false;
            ImGui::SameLine();
            if (ImGui::RadioButton(tr("pn.manual_only"), p.draft_manual))
                p.draft_manual = true;
            note("pn.manual_help");
            ImGui::SeparatorText(tr("pn.once"));
            ui::checkbox(tr("pn.contact"), &p.contact);
            ImGui::BeginDisabled(!p.contact);
            ImGui::Indent();
            ui::checkbox(tr("pn.routine"), &p.routine);
            bool computer = p.computer_update || p.force_progress;
            ImGui::BeginDisabled(p.force_progress);
            if (ui::checkbox(tr("pn.update_computer"), &computer))
                p.computer_update = computer;
            ImGui::EndDisabled();
            ui::checkbox(tr("pn.update_preferences"), &p.update_preferences);
            ImGui::SetItemTooltip("%s", tr("pn.preferences_hint"));
            ui::checkbox(tr("pn.send_progress"), &p.force_progress);
            ui::checkbox(tr("pn.recover"), &p.reconcile);
            ImGui::Unindent();
            ImGui::EndDisabled();
            ImGui::Separator();
            if (p.live)
                note("pn.online");
            else
                note("pn.intro");
            const auto &proofs = p.status.get("proofs").items;
            const auto pending = std::count_if(proofs.begin(), proofs.end(), [](const auto &item) {
                return item.get("state").text() != "uploaded";
            });
            ImGui::TextWrapped("%s %s    %s %d    %s %d", tr("pn.pending_results"),
                               p.status.get("outbox").get("ready").text(zero).c_str(),
                               tr("pn.pending_proofs"), int(pending), tr("pn.assigned"),
                               int(p.status.get("jobs").items.size()));
            if (p.contact && p.routine) {
                ImGui::TextWrapped("%s %s   %s %s", tr("pn.fetch"), p.options["auto_fetch"].c_str(),
                                   tr("pn.submit"), p.upload ? "true" : "false");
            }
            if (p.contact && p.reconcile)
                note("pn.reconcile_hint");
            if (!p.error.empty())
                ImGui::TextWrapped("%s", p.error.c_str());
            if (button("pn.cancel"))
                ImGui::CloseCurrentPopup();
            ImGui::SameLine();
            ImGui::BeginDisabled(p.command || (p.contact && p.actions().empty()));
            if (button(p.contact ? "pn.send_now" : "pn.save_mode")) {
                try {
                    if (p.draft_manual != p.manual) {
                        if (config.dirty())
                            throw std::runtime_error(tr("pn.busy"));
                        if (!refresh_workflow()) throw std::runtime_error(status);
                        auto next = config;
                        next.set("primenet", "communication_mode", p.draft_manual ? "manual" : "auto");
                        std::string error;
                        if (!next.save(error, &workflow_source_))
                            throw std::runtime_error(error);
                        adopt_workflow(std::move(next));
                        p.manual = p.draft_manual;
                        p.error.clear();
                        toast(tr("pn.saved"));
                    }
                    if (p.contact)
                        start_primenet("communicate");
                    ImGui::CloseCurrentPopup();
                } catch (const std::exception &e) {
                    p.error = e.what();
                }
            }
            ImGui::EndDisabled();
            ImGui::EndPopup();
        }
        ImGui::SeparatorText(tr("pn.workers"));
        p.draw_worker_table(zh);
        if (!p.status.get("jobs").items.empty() &&
            ImGui::CollapsingHeader(tr("pn.jobs"), ImGuiTreeNodeFlags_DefaultOpen)) {
            for (auto &row : p.status.get("jobs").items) {
                auto v = [&](const char *k) { return row.get(k).text("-"); };
                const auto job_phase = v("phase");
                const auto *job_label = job_phase == "new" ? tr("pn.job_new")
                                  : job_phase == "confirmed" ? tr("pn.job_confirmed")
                                  : tr("pn.job_queued");
                if (job_phase == "blocked" || row.has("reason")) {
                    const auto target = row.has("exponent") ? "M" + v("exponent") : "";
                    ImGui::TextWrapped("#%s  %s  •  %s", v("worker").c_str(), target.c_str(), tr("pn.review_job"));
                } else if (row.has("prp")) {
                    ImGui::TextWrapped("#%s  M%s  •  %s  •  %s   %.4f%%", v("worker").c_str(),
                                       v("exponent").c_str(), v("prp").c_str(), job_label,
                                       std::atof(v("percent").c_str()));
                    if (row.has("queue_worker"))
                        ImGui::TextWrapped("%s  #%s", tr("pn.move_pending"), v("queue_worker").c_str());
                    const auto eta = std::atoll(v("eta").c_str());
                    if (row.has("proof_phase")) {
                        const auto phase = v("proof_phase");
                        const auto done = std::atoll(v("proof_done").c_str());
                        const auto total = std::atoll(v("proof_total").c_str());
                        const auto label = ui::proof_phase_name(phase, zh);
                        if (row.has("proof_level")) {
                            ImGui::TextWrapped("%s %s/%s  (%s/%s)", tr("prp.level"),
                                v("proof_level").c_str(), v("proof_power").c_str(),
                                v("level_done").c_str(), v("level_total").c_str());
                            if (v("resumed_levels") != "0")
                                ImGui::TextDisabled("%s %s", tr("prp.resumed"), v("resumed_levels").c_str());
                        }
                        if (phase == "prepare" && row.has("factor_bits") && v("factor_bits")!="0") {
                            ImGui::TextWrapped("%s    %lld / %lld bit",label,done,total);
                            const double remaining = std::atof(v("prepare_ms").c_str()) / 1000.;
                            if (remaining > 0) ImGui::TextDisabled("%s  %.2f s", label,remaining);
                        } else if (phase == "prepare" || total <= 0)
                            ImGui::TextUnformatted(label);
                        else
                            ImGui::TextWrapped("%s    %lld / %lld    %.1f%%", label, done, total, 100. * done / total);
                        if (eta > 0)
                            ImGui::TextWrapped("%s %lld:%02lld:%02lld", tr("pn.eta"), eta / 3600, eta / 60 % 60, eta % 60);
                        else
                            ImGui::TextDisabled("%s", tr("pn.prp_sampling"));
                    } else if (eta > 0)
                        ImGui::TextWrapped("%s %lld:%02lld:%02lld    %.1f iter/s    %s", tr("pn.eta"),
                                           eta / 3600, eta / 60 % 60, eta % 60,
                                           std::atof(v("iter_per_s").c_str()), v("rate_source").c_str());
                    else if (!row.has("error"))
                        ImGui::TextDisabled("%s", tr("pn.prp_sampling"));
                } else if (job_phase == "factored")
                    ImGui::TextWrapped("#%s  M%s  •  %s", v("worker").c_str(), v("exponent").c_str(),
                                       tr("pn.factored"));
                else
                    ImGui::TextWrapped("#%s  M%s  •  B1 %s  •  S1 %s/%s    S2 %s/%s  •  %s",
                                       v("worker").c_str(), v("exponent").c_str(), v("b1").c_str(),
                                       v("stage1").c_str(), v("curves").c_str(), v("stage2").c_str(),
                                       v("curves").c_str(), job_label);
                ImGui::TextDisabled("%s", v("aid").c_str());
                if (row.has("received_type"))
                    ImGui::TextWrapped("%s   %s    %s   %s", tr("pn.work_preference"),
                                       tr(("pn.pref" + v("requested_preference")).c_str()),
                                       tr("pn.received_type"), v("received_type").c_str());
                if (row.has("reason"))
                    note(("pn.reason_" + v("reason")).c_str());
                else if (row.has("error"))
                    ImGui::TextWrapped("%s", v("error").c_str());
            }
        }
        ImGui::SeparatorText(tr("pn.results"));
        auto &counts = p.status.get("outbox");
        ImGui::TextWrapped("%s %s    %s %s    %s %s    %s %s", tr("pn.accepted"),
                           counts.get("accepted").text(zero).c_str(), tr("pn.pending_results"),
                           counts.get("ready").text(zero).c_str(), tr("pn.excluded"),
                           p.status.get("excluded").text(zero).c_str(), tr("pn.invalid"),
                           p.status.get("invalid").text(zero).c_str());
        proof_list(p, zh);
        for (const auto &issue : p.status.get("issues").items) {
            const auto tag = issue.get("state").text();
            const auto *label = tag == "unknown" ? tr("pn.receipt_unknown")
                                : tag == "denied" ? tr("pn.receipt_denied")
                                                  : tr("pn.issues");
            const auto target = issue.has("exponent") ? "M" + issue.get("exponent").text() : "";
            ImGui::TextWrapped("%s  •  %s  %s", label, issue.get("kind").text().c_str(), target.c_str());
            const auto aid = issue.get("aid").text();
            ImGui::TextDisabled("%s  %s", aid.empty() ? "ID" : "AID",
                                aid.empty() ? issue.get("id").text().c_str() : aid.c_str());
            if (issue.has("reason"))
                note(("pn.reason_" + issue.get("reason").text()).c_str());
            else if (issue.has("error"))
                ImGui::TextWrapped("%s  %s", issue.get("error").text().c_str(), issue.get("detail").text().c_str());
        }
    }
    if (p.command)
        note("pn.pending");
    if (ImGui::CollapsingHeader(tr("pn.preview"))) {
        note("pn.preview_help");
        ImGui::BeginDisabled(p.command != nullptr);
        p.worker = std::clamp(p.worker, 1, std::max(1, workflow_worker_count));
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * 8);
        if (ImGui::BeginCombo("##preview_worker", ("Worker " + std::to_string(p.worker)).c_str())) {
            for (int i = 1; i <= workflow_worker_count; ++i)
                if (ImGui::Selectable(("Worker " + std::to_string(i)).c_str(), i == p.worker)) {
                    p.worker = i;
                    p.plans = {};
                }
            ImGui::EndCombo();
        }
        ImGui::SameLine();
        if (button("pn.preview_queue")) start_primenet("preview_queue");
        auto &buffer = p.preview.buffer();
        if (ImGui::InputTextMultiline("##pn.in", buffer.data(), buffer.size(),
                                      {-1, ImGui::GetTextLineHeightWithSpacing() * 5},
                                      ImGuiInputTextFlags_CallbackResize, [](ImGuiInputTextCallbackData *data) {
                auto &input = *static_cast<ecmgui::GenInputText *>(data->UserData);
                input.resize_buffer(static_cast<size_t>(data->BufSize));
                data->Buf = input.buffer().data();
                return 0;
            }, &p.preview)) {
            p.preview.accept_edit();
            p.plans = {};
        }
        ImGui::BeginDisabled(p.preview.text().empty());
        if (button("pn.calculate")) start_primenet("preview");
        ImGui::EndDisabled();
        ImGui::SameLine();
        if (button("pn.paste_preview")) {
            if (const char *text = ImGui::GetClipboardText(); text && *text) {
                p.preview.set_text(text);
                start_primenet("preview");
            }
        }
        ImGui::SameLine();
        if (button("pn.clear_preview")) {
            p.preview.set_text({});
            p.plans = {};
        }
        ImGui::EndDisabled();
        preview_results(p, zh);
    }
    if (p.enabled && ImGui::CollapsingHeader(tr("pn.history"))) {
        note("pn.warning");
        ImGui::BeginDisabled(p.command != nullptr);
        history_window(p, zh);
        const bool reversed = p.from > p.to;
        if (reversed) note("pn.range_error");
        ImGui::BeginDisabled(reversed);
        if (button("pn.preview_range")) start_primenet("history");
        ImGui::EndDisabled();
        if (p.selection.has("count")) {
            ImGui::Text("%s  %s", tr("pn.selected"), p.selection.get("count").text().c_str());
            if (ImGui::BeginChild("##pn.selection", ImVec2(-1, ImGui::GetTextLineHeightWithSpacing() * 6))) {
                for (auto &row : p.selection.get("rows").items)
                    ImGui::Text("%s   %s   M%s   %s", row.get("time").text().c_str(),
                                row.get("kind").text().c_str(), row.get("exponent").text().c_str(),
                                row.get("aid").text().c_str());
            }
            ImGui::EndChild();
            if (!p.token.empty() && button("pn.proceed"))
                ImGui::OpenPopup(tr("pn.confirm"));
        }
        ImGui::EndDisabled();
        if (ImGui::BeginPopupModal(tr("pn.confirm"), nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::PushTextWrapPos(460);
            ImGui::TextUnformatted(tr("pn.warning"));
            if (p.live)
                note("pn.online");
            ImGui::PopTextWrapPos();
            ImGui::Text("%s  —  %s", p.confirmed_from.c_str(), p.confirmed_to.c_str());
            ImGui::Text("%s  %s", tr("pn.selected"), p.selection.get("count").text().c_str());
            if (button("pn.cancel"))
                ImGui::CloseCurrentPopup();
            ImGui::SameLine();
            if (button(p.live ? "pn.send_online" : "pn.send")) {
                start_primenet("confirm");
                ImGui::CloseCurrentPopup();
            }
            ImGui::EndPopup();
        }
    }
}
} // namespace ecmgui_v2
