#pragma once
#include "io/json.h"
#include "ecm/platform/log_scan.h"
#include "ecm/platform/calendar_time.h"
#include "../shared/gen_input_text.h"
#include <cstdio>
#include <map>
namespace ecmgui_v2 {
struct HistoryDate {
    int year = 1970, month = 1, day = 1, hour = 0, minute = 0, second = 0;
    int days() const {
        constexpr int lengths[]{31,28,31,30,31,30,31,31,30,31,30,31};
        return lengths[month - 1] + (month == 2 && year % 4 == 0 && (year % 100 != 0 || year % 400 == 0));
    }
    static HistoryDate utc(std::time_t t) {
        std::tm value{};
        if (!ecm_platform::utc_time(t, value)) return {};
        return {value.tm_year + 1900, value.tm_mon + 1, value.tm_mday,
                value.tm_hour, value.tm_min, value.tm_sec};
    }
    std::string stamp() const {
        char out[21]{};
        if (std::snprintf(out, sizeof(out), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                          year, month, day, hour, minute, second) != 20) return {};
        return out;
    }
};

enum class HistoryWindow { Day, Week, Month, Today, All, Custom };
// Kept outside the panel so changing the open workflow cannot discard an
// in-flight shutdown while the old process still owns the runner lock.
struct PrimeNetShutdown {
    void *process = nullptr;
    unsigned long pid = 0;
    bool poll();
    void finish();
};

struct PrimeNetPanel {
    void draw_worker_table(bool zh) const;
    static std::string worker_eta(const ecm_results::json::Value &row) {
        const auto state = row.get("duration_state").text();
        uint64_t seconds = 0;
        if (state == "unknown" || !ecm_log::number(row.get("seconds").text(), seconds))
            return "—";
        // Older snapshots used zero for both missing samples and an empty queue.
        if (!seconds) return state == "empty" ? "0s" : "—";
        return compact_time(seconds) + (state == "partial" ? "*" : "");
    }
    static std::string compact_time(uint64_t seconds) {
        if (!seconds) return "0s";
        // Show at most two adjacent units, dropping smaller remainders.
        constexpr struct { uint64_t scale; char suffix; } units[] = {
            {86400, 'd'}, {3600, 'h'}, {60, 'm'}, {1, 's'}
        };
        std::string eta;
        for (const auto &unit : units) {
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
    void *runner = nullptr, *command = nullptr;
    unsigned long pid = 0;
    unsigned long long refresh = 0;
    bool loaded = false, enabled = false, keep = false, upload = false, proofs = false, types[4]{};
    bool live = false, acknowledged = false, restart_pending = false;
    bool manual = false, draft_manual = false, contact = true, routine = true;
    bool computer_update = false, update_preferences = false, force_progress = false, reconcile = false;
    std::string actions() const {
        std::string list;
        auto append = [&](const char *item) {
            if (!list.empty())
                list += ',';
            list += item;
        };
        if (contact) {
            if (routine) append("sync");
            if (computer_update || force_progress) append("computer");
            if (update_preferences) append("preferences");
            if (force_progress) append("progress");
            if (reconcile) append("reconcile");
        }
        return list;
    }
    int step = 0, worker = 1;
    std::string user, user_id, computer, action, error, reply, from, to, token, confirmed_from, confirmed_to;
    std::map<std::string, std::string> options;
    ecmgui::GenInputText preview;
    bool show_uploaded = false, preview_queue = false;
    int selected_plan = -1;
    HistoryWindow period = HistoryWindow::Day;
    HistoryDate first, last;
    void clear_history() {
        selection = {};
        token.clear();
        confirmed_from.clear();
        confirmed_to.clear();
    }
    void set_window(HistoryWindow window, std::time_t now) {
        clear_history();
        period = window;
        if (period != HistoryWindow::Custom) {
            last = HistoryDate::utc(now);
            const int days = period == HistoryWindow::Week ? 7 : period == HistoryWindow::Month ? 30 : 1;
            first = HistoryDate::utc(now - days * 86400);
            if (period == HistoryWindow::All) first = {};
            if (period == HistoryWindow::Today) {
                first = last;
                first.hour = first.minute = first.second = 0;
            }
        }
        from = first.stamp();
        to = last.stamp();
    }
    ecm_results::json::Value status, plans, selection, summary;
    void accept_reply(ecm_results::json::Value data) {
        if (data.has("error")) {
            error = data.get("error").text();
            return;
        }
        if (data.has("summary"))
            summary = data.get("summary");
        if (action == "preview" || action == "preview_queue")
            plans = std::move(data);
        else if (action == "history") {
            selection = std::move(data);
            token = selection.get("count").text() == "0" ? "" : selection.get("token").text();
        } else if (action == "confirm") {
            clear_history();
        }
    }
};
} // namespace ecmgui_v2
