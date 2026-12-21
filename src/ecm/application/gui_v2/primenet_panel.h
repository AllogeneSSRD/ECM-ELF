#pragma once
#include "io/json.h"
#include <map>
namespace ecmgui_v2 {
struct PrimeNetPanel {
    void *runner = nullptr, *command = nullptr;
    unsigned long pid = 0;
    unsigned long long refresh = 0;
    bool loaded = false, enabled = false, keep = false, upload = false, proofs = false, types[4]{};
    bool live = false, acknowledged = false;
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
};
} // namespace ecmgui_v2
