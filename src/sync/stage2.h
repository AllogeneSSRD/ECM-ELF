#pragma once

#include "stage2_worker_policy.h"
#include "io/worktodo_selection.h"
#include <iomanip>
#include <sstream>
#include <cstddef>
#include <functional>
#include <string>
#include <map>
#include <vector>

struct Stage2TransferConfig {
    std::string worktodo;
    std::string finished;
    std::string pending;
    int worker = 1;
    std::vector<int> workers;
    bool auto_workers = false;
    int configured_workers = 1;
    std::function<bool(int)> auto_worker_eligible;
    std::map<int, std::string> finished_by_worker;
    std::vector<Stage2WorkerRule> worker_rules;
};

struct Stage2Pending {
    std::string worktodo, finished, line;
    int worker = 0;

    bool decode(const std::string& raw) {
        std::istringstream in(raw);
        in >> std::quoted(worktodo) >> std::quoted(finished) >> worker >> std::quoted(line);
        in >> std::ws;
        return !in.fail() && in.eof() && worker > 0 && !worktodo.empty() && !finished.empty() &&
               ecm_queue::task_stage(line) == WorktodoStage::Stage2;
    }
};

bool ecm_stage2_transfer_parse_workers(const std::string& spec, Stage2TransferConfig& config);

// Park an already-published Stage1 save assignment before advancing its queue.
bool ecm_stage2_transfer_park(const Stage2TransferConfig& config, const std::string& line,
                              std::string& error, int* receiver = nullptr, std::size_t modulus_bits = 0);

// Read the current transfer journal without delivering or consuming its entries.
std::vector<std::string> ecm_stage2_pending_lines(const std::string& pending);

// Retry every pending handoff. Successful entries are removed from the outbox;
// active/finished Stage2 entries count as successful during crash recovery.
bool ecm_stage2_transfer_flush(const std::string& pending, size_t& remaining, std::string& error);
