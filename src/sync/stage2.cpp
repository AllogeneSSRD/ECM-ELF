#include "sync/stage2.h"
#include "io/worktodo.h"
#include "io/files.h"
#include <algorithm>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <vector>

namespace {
struct Pending {
    std::string worktodo, finished, line;
    int worker = 0;
};

std::string encode(const Pending& p) {
    std::ostringstream out;
    out << std::quoted(p.worktodo) << ' ' << std::quoted(p.finished) << ' ' << p.worker << ' '
        << std::quoted(p.line);
    return out.str();
}

bool decode(const std::string& raw, Pending& p) {
    std::istringstream in(raw);
    in >> std::quoted(p.worktodo) >> std::quoted(p.finished) >> p.worker >> std::quoted(p.line);
    in >> std::ws;
    return !in.fail() && in.eof() && p.worker > 0 && !p.worktodo.empty() && !p.finished.empty() &&
           ecm_queue::task_stage(p.line) == WorktodoStage::Stage2;
}

std::string read_pending(const std::string& path) {
    const auto file = std::filesystem::u8path(path);
    return std::filesystem::exists(file) ? ecm_io::read_file(file) : std::string{};
}

std::vector<Pending> parse_pending(const std::string& bytes, const std::string& path) {
    std::vector<Pending> entries;
    std::istringstream input(bytes);
    std::string line;
    while (std::getline(input, line)) {
        Pending item;
        if (!decode(line, item))
            throw std::runtime_error("invalid Stage2 pending entry; retained: " + path);
        entries.push_back(std::move(item));
    }
    return entries;
}
} // namespace

std::vector<std::string> ecm_stage2_pending_lines(const std::string& pending) {
    std::vector<std::string> lines;
    for (auto& entry : parse_pending(read_pending(pending), pending))
        lines.push_back(std::move(entry.line));
    return lines;
}

bool ecm_stage2_transfer_parse_workers(const std::string& spec, Stage2TransferConfig& cfg) {
    std::vector<int> workers;
    std::vector<Stage2WorkerRule> rules;
    const bool valid = stage2_worker_slices(spec) ? parse_stage2_worker_slices(spec, rules) :
                                                    parse_stage2_worker_ids(spec, workers);
    if (valid) {
        cfg.workers = std::move(workers);
        cfg.worker_rules = std::move(rules);
    }
    return valid;
}

bool ecm_stage2_transfer_park(const Stage2TransferConfig& cfg, const std::string& line,
                              std::string& error, int* receiver, std::size_t modulus_bits) {
    error.clear();
    if (cfg.worktodo.empty() || cfg.finished.empty() || cfg.pending.empty() || cfg.worker < 1 ||
        cfg.worker > 1000000 || ecm_queue::task_stage(line) != WorktodoStage::Stage2 ||
        line.find_first_of("\r\n") != std::string::npos) {
        error = "invalid Stage2 transfer";
        return false;
    }
    try {
        auto workers = cfg.workers;
        if (!cfg.worker_rules.empty()) {
            workers = stage2_workers_for_bits(cfg.worker_rules, modulus_bits);
            if (workers.empty()) {
                error = "handoff_workers found no Stage2 receiver for " + std::to_string(modulus_bits) + " bits";
                return false;
            }
        }
        const auto file = std::filesystem::u8path(cfg.pending);
        if (!file.parent_path().empty())
            std::filesystem::create_directories(file.parent_path());
        // Park and flush share the outbox lock. Take it before choosing a receiver
        // so outstanding assignments participate in the same load snapshot.
        ecm_io::FileLock lock(cfg.pending);
        auto bytes = read_pending(cfg.pending);
        const auto entries = parse_pending(bytes, cfg.pending);
        int selected = cfg.worker;
        if (cfg.auto_workers || !workers.empty()) {
            std::map<int, size_t> loads;
            std::string load_error;
            // An unavailable target still permits parking; retry will deliver later.
            (void)ecm_worktodo_worker_loads(cfg.worktodo, loads, load_error);
            if (cfg.auto_workers) {
                workers.clear();
                for (const auto& load : loads)
                    workers.push_back(load.first);
                if (cfg.configured_workers < 1 || cfg.configured_workers > 1000000) {
                    error = "invalid configured Stage2 worker count";
                    return false;
                }
                if (workers.empty())
                    for (int i = 1; i <= cfg.configured_workers; ++i)
                        workers.push_back(i);
                if (cfg.auto_worker_eligible)
                    workers.erase(std::remove_if(workers.begin(), workers.end(), [&](int candidate) {
                        return !cfg.auto_worker_eligible(candidate);
                    }), workers.end());
                if (workers.empty()) {
                    error = "automatic Stage2 handoff found no eligible worker for the destination queue";
                    return false;
                }
            }
            std::sort(workers.begin(), workers.end());
            workers.erase(std::unique(workers.begin(), workers.end()), workers.end());
            if (workers.empty() || workers.front() < 1 || workers.back() > 1000000) {
                error = "invalid Stage2 receiver worker list";
                return false;
            }
            // Include this source's undelivered assignments in the load snapshot.
            for (const auto& old : entries)
                if (old.worktodo == cfg.worktodo)
                    ++loads[old.worker];
            const auto best = std::min_element(workers.begin(), workers.end(),
                                               [&](int a, int b) { return loads[a] < loads[b]; });
            selected = *best;
        }
        const auto finished = cfg.finished_by_worker.find(selected);
        const auto& finished_path =
            finished == cfg.finished_by_worker.end() ? cfg.finished : finished->second;
        if (finished_path.empty()) {
            error = "empty Stage2 receiver finished path";
            return false;
        }
        const std::string entry = encode({cfg.worktodo, finished_path, line, selected});
        if (!bytes.empty() && bytes.back() != '\n')
            bytes += '\n';
        bytes += entry + '\n';
        // The source queue may advance only after its handoff responsibility is
        // durable, rather than merely flushed from the C++ stream buffer.
        ecm_io::write_atomic(file, bytes);
        if (receiver)
            *receiver = selected;
        return true;
    } catch (const std::exception& failure) {
        error = "cannot park Stage2 transfer (" + cfg.pending + "): " + failure.what();
        return false;
    }
}

bool ecm_stage2_transfer_flush(const std::string& pending, size_t& remaining, std::string& error) {
    remaining = 0;
    error.clear();
    try {
        const auto file = std::filesystem::u8path(pending);
        // A missing parent cannot contain an outbox or its lock yet.
        if (!file.parent_path().empty() && !std::filesystem::exists(file.parent_path()))
            return true;
        // Lock order: outbox, then the target's short queue edit lock. Neither
        // is held while computing a Stage1 batch.
        ecm_io::FileLock lock(pending);
        const auto entries = parse_pending(read_pending(pending), pending);
        remaining = entries.size();
        size_t consumed = 0;
        for (; consumed < entries.size(); ++consumed) {
            const auto& entry = entries[consumed];
            if (!ecm_worktodo_append_unique(entry.worktodo, entry.finished, entry.worker,
                                            entry.line, error))
                break;
        }
        if (consumed == 0)
            return remaining == 0;
        std::string bytes;
        for (size_t i = consumed; i < entries.size(); ++i)
            bytes += encode(entries[i]) + '\n';
        // If acknowledgement fails, leave all original entries for idempotent
        // replay against the target's active/finished task checks.
        ecm_io::write_atomic(file, bytes);
        remaining -= consumed;
        return remaining == 0;
    } catch (const std::exception& failure) {
        error = "cannot flush Stage2 transfer (" + pending + "): " + failure.what();
        return false;
    }
}
