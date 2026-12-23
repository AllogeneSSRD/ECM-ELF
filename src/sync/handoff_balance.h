#pragma once

#include "stage2_worker_policy.h"
#include "io/generated/ecm_config_generated.h"
#include "io/worktodo_selection.h"
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

// Shared read-only routing for the GUI wake-up hint and the queue consumer.
// Only the consumer can validate saved records and commit a transfer.
namespace ecm_balance {
namespace fs = std::filesystem;

struct Route {
    std::vector<Stage2WorkerRule> rules;
    bool enabled = false;
    bool contains(int worker, size_t bits = 0) const {
        for (const auto& r : rules)
            if ((!bits || (bits >= r.first_bit && (!r.end_bit || bits < *r.end_bit))) &&
                std::find(r.workers.begin(), r.workers.end(), worker) != r.workers.end())
                return true;
        return false;
    }
    bool same_range(const Route& other) const {
        if (rules.size() != other.rules.size()) return false;
        for (size_t i = 0; i < rules.size(); ++i) {
            const auto& a = rules[i];
            const auto& b = other.rules[i];
            if (a.first_bit != b.first_bit || a.end_bit != b.end_bit || a.workers != b.workers) return false;
        }
        return true;
    }
};

struct Plan {
    std::map<int, Route> sources;
    std::map<int, fs::path> saves;
    bool permits(int from, int to, size_t bits = 0) const {
        const auto it = sources.find(from);
        return from != to && it != sources.end() && it->second.enabled &&
               it->second.contains(from, bits) && it->second.contains(to, bits);
    }
};

inline bool configured(const std::vector<ecm_config::TomlLine>& lines) {
    return std::any_of(lines.begin(), lines.end(), [](const auto& l) {
        return l.recognized && l.key == "handoff_rebalance" && (l.value == "true" || l.value == "1");
    });
}

struct Snapshot {
    std::set<int> workers{1};
    std::map<int, std::vector<std::string>> tasks;
    std::map<std::string, size_t> copies;
    bool occupied = false;
    Snapshot(std::istream& in, int target, int skip) {
        int section = 1;
        std::string raw;
        while (std::getline(in, raw)) {
            const auto kind = ecm_queue::classify_line(raw, &section, nullptr);
            if (kind == ecm_queue::LineKind::Header) workers.insert(section);
            if (kind != ecm_queue::LineKind::Task) continue;
            const auto task = ecm_queue::task_text(raw);
            const auto stage = ecm_queue::task_stage(task);
            if (section == target && static_cast<int>(stage) != skip) occupied = true;
            if (stage == WorktodoStage::Stage2) {
                tasks[section].push_back(task);
                ++copies[task];
            }
        }
        if (in.bad()) throw std::runtime_error("cannot read handoff queue");
    }
};

inline Plan plan(const std::vector<ecm_config::TomlLine>& lines, const fs::path& ini,
                 const fs::path& queue, const std::set<int>& sections) {
    Plan result;
    const int count = ecm_config::configured_workflow_worker_count(lines, ini.u8string());
    auto workers = sections;
    if (count) {
        workers.clear();
        for (int i = 1; i <= count; ++i) workers.insert(i);
    } else {
        for (const auto& l : lines) if (l.worker_scope > 0) workers.insert(l.worker_scope);
    }
    const auto base = ini.parent_path();
    const auto same_queue = [&](const std::string& path) {
        return fs::equivalent(base / fs::u8path(path), queue);
    };
    std::vector<int> receivers;
    std::vector<std::pair<int, ecm_config::Stage1Values>> origins;
    for (int id : workers) {
        const auto entries = ecm_config::selected_entries(lines, id,
            {"worktodo","skip","tmp_dir","stage2_save_dir","handoff_mode","auto_stage2_workers",
             "auto_stage2_worktodo","handoff_rebalance"}, ini.u8string());
        auto cfg = ecm_config::read_stage1(entries);
        std::error_code ec;
        if (!fs::exists(base / fs::u8path(cfg.worktodo), ec) || !same_queue(cfg.worktodo)) continue;
        if (cfg.worktodo_skip != 2) {
            receivers.push_back(id);
            const auto s = ecm_config::read_stage2(entries);
            result.saves[id] = base / fs::u8path(s.save_dir.empty() ? cfg.tmp_dir : s.save_dir);
        }
        if (cfg.worktodo_skip == 1 || cfg.handoff_mode != "ecm-elf") continue;
        if (!cfg.auto_stage2_worktodo.empty() &&
            (!fs::exists(base / fs::u8path(cfg.auto_stage2_worktodo)) || !same_queue(cfg.auto_stage2_worktodo))) continue;
        origins.emplace_back(id, std::move(cfg));
    }
    for (const auto& [id, cfg] : origins) {
        Route route;
        const auto spec = ecm_config::trim(cfg.auto_stage2_workers);
        route.enabled = cfg.handoff_rebalance;
        if (stage2_worker_slices(spec)) {
            if (!parse_stage2_worker_slices(spec, route.rules)) return {};
        } else {
            std::vector<int> ids;
            if (spec.empty()) ids.push_back(id);
            else if (ecm_config::lower(spec) == "auto") ids = receivers;
            else if (!parse_stage2_worker_ids(spec, ids)) return {};
            route.rules.push_back({std::move(ids), 1, {}});
        }
        for (auto& r : route.rules) std::sort(r.workers.begin(), r.workers.end());
        for (int from : receivers) {
            if (!route.contains(from)) continue;
            auto [it, inserted] = result.sources.emplace(from, route);
            // A queue row doesn't encode its producer. Never infer it from the
            // requested destination, even if both ranges allow that destination.
            if (!inserted && (!route.enabled || !it->second.same_range(route)))
                it->second.enabled = false;
        }
    }
    return result;
}

inline bool may_pull(const std::vector<ecm_config::TomlLine>& lines, const std::string& ini,
                     const std::string& queue, int target, int skip) {
    if (skip == 2 || !configured(lines)) return false;
    try {
        std::ifstream in(fs::u8path(queue));
        if (!in) return false;
        const Snapshot snapshot(in, target, skip);
        if (snapshot.occupied) return false;
        const auto p = plan(lines, fs::u8path(ini), fs::u8path(queue), snapshot.workers);
        if (!p.saves.count(target)) return false;
        for (const auto& [from, tasks] : snapshot.tasks)
            if (tasks.size() >= 2 && p.permits(from, target)) return true;
    } catch (const std::exception&) {
        // A preview must never prevent ordinary queue dispatch.
    }
    return false;
}
} // namespace ecm_balance
