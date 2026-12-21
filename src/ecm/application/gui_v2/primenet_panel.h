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
    int step = 0, worker = 1;
    std::string user, user_id, computer, action, error, reply, from, to, token, confirmed_from, confirmed_to;
    std::map<std::string, std::string> options;
    char preview[4096]{};
    ecm_results::json::Value status, plans, selection;
};
} // namespace ecmgui_v2
