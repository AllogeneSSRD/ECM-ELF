#pragma once
#include "io/json.h"
#include "io/toml_file.h"
#include "ecm/platform/calendar_time.h"
#include "ecm/platform/log_scan.h"
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ecmgui {
class Workflow;

struct PrimeNetHistoryDate {
    int year = 1970, month = 1, day = 1, hour = 0, minute = 0, second = 0;
    int days() const {
        constexpr int lengths[]{31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
        return lengths[month - 1] + (month == 2 && year % 4 == 0 && (year % 100 != 0 || year % 400 == 0));
    }
    static PrimeNetHistoryDate utc(std::time_t t) {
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

struct PrimeNetShutdown {
    void* process = nullptr;
    unsigned long pid = 0;
    bool poll();
    void finish();
};

struct PrimeNetSettings {
    bool live = false;
    std::string user, user_id, computer;
    bool enabled = false, manual = false, keep = false, proofs = false, upload = false;
    bool types[4]{}; // F, NF, PRP, S1-NF
    std::map<std::string, std::string> options;
};

struct PrimeNetManager {
    static constexpr const char* upload_types[4] = {"F", "NF", "PRP", "S1-NF"};
    static const std::vector<std::pair<std::string, std::string>>& default_options();
    static std::string worker_eta(const ecm_results::json::Value& row);
    static std::string compact_time(uint64_t seconds);

    static PrimeNetSettings read_settings(const ecm_config::TomlFile& file);
    static void apply_settings(const PrimeNetSettings& s, ecm_config::TomlFile& file);

    void reset();
    void load(const ecm_config::TomlFile& file, bool clear_state);
    void start_action(const std::string& action, const std::string& config_path,
                      const ecm_config::TomlFile& config,
                      const std::string& actions_csv = {},
                      int worker = 1, const std::string& preview_text = {},
                      const std::string& from = {}, const std::string& to = {},
                      const std::string& confirm_token = {});
    void stop(const ecm_config::TomlFile& config, bool exiting);
    void tick(unsigned long long now, Workflow& workflow, std::set<int>& resumable);

    PrimeNetSettings settings;
    PrimeNetShutdown shutdown;
    void* runner = nullptr;
    void* command = nullptr;
    unsigned long pid = 0;
    unsigned long long refresh = 0;
    bool loaded = false, restart_pending = false, preview_queue = false;
    std::string action, error, reply, confirmed_from, confirmed_to, token;
    ecm_results::json::Value status, plans, selection, summary;
};

} // namespace ecmgui
