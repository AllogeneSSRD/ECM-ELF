#pragma once
#include "io/json.h"
#include "ecm/platform/log_scan.h"
#include <cstdio>
#include <map>
namespace ecmgui_v2 {
// Kept outside the panel so changing the open workflow cannot discard an
// in-flight shutdown while the old process still owns the runner lock.
struct PrimeNetShutdown {
    void *process = nullptr;
    unsigned long pid = 0;
    bool poll();
    void finish();
};

struct PrimeNetPanel {
    static std::string duration_hours(const ecm_results::json::Value &row) {
        const auto state = row.get("duration_state").text();
        uint64_t seconds = 0;
        if (state == "unknown" || !ecm_log::number(row.get("seconds").text(), seconds))
            return "—";
        // Older snapshots used zero for both missing samples and an empty queue.
        if (!seconds) return state == "empty" ? "0.00" : "—";
        char hours[40]{};
        const int length = std::snprintf(hours, sizeof(hours), "%.2f", double(seconds) / 3600.);
        if (length <= 0 || size_t(length) >= sizeof(hours)) return "—";
        return std::string(seconds < 36 ? "<0.01" : hours) + (state == "partial" ? "*" : "");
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
    char preview[4096]{};
    ecm_results::json::Value status, plans, selection, summary;
    void accept_reply(ecm_results::json::Value data) {
        if (data.has("error")) {
            error = data.get("error").text();
            return;
        }
        if (data.has("summary"))
            summary = data.get("summary");
        if (action == "preview")
            plans = std::move(data);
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
};
} // namespace ecmgui_v2
