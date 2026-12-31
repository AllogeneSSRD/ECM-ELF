#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "driver.h"
#include "arguments.h"
#include "normalize.h"
#include "common/prpcf/prpcf.h"
#include "common/stage1/execution.h"
#include "common/stage1/sigma.h"
#include "common/group_order/backends.h"
#include "ecm/io/results.h"
#include "ecm/io/save.h"
#include "ecm/platform/log_file.h"
#include "ecm/platform/logging.h"
#include "ecm/platform/stop.h"
#include "ecm/platform/program_version.h"
#include "ecm/stage1/progress.h"
#include "ecm/stage1/prpll_length.h"
#include "ecm/stage1/gpu_backend.h"
#include "io/files.h"
#include "io/prp_assignment.h"
#include "io/stage1_checkpoint.h"
#include "io/worktodo.h"
#include "sync/backup.h"
#include "sync/p95.h"
#include "sync/stage2.h"

#if ECM_HAS_CUDA_STAGE1
#include "cuda/stage1/ntt/tune.h"
#endif
#if ECM_HAS_CUDA_STAGE1 || defined(ECM_HAS_OPENCL_STAGE1_NTT)
#include "pm1_workflow.h"
#include "io/pm1_saves.h"
#endif
#if defined(ECM_STAGE1_DLL_PILOT)
#include "application/stage2/pm1_driver.h"
#endif
#if defined(ECM_HAS_OPENCL_STAGE1_NTT)
#include "opencl/stage1/ntt/pm1.h"
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <future>
#include <iomanip>
#include <set>
#include <map>
#include <mutex>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <gmp.h>

using ecm_save::prefixed_name;

namespace ecm_stage1_app {
using namespace ecm_stage1;

struct QueuePaths {
    std::string worktodo, finished, exe_dir, sync1, sync2;
    int worker = 1;
    bool full_sync = false;
    bool prp_cf_auto = false;
    std::filesystem::path prp_cache, prp_output;
    bool prp_keep_points = false;
    uint64_t pm1_ratio = 0;
};

struct QueueItem : WorktodoStage1Task {
    std::unique_ptr<ecm_io::ExclusiveLease> lease;
    bool sigma_conflict = false;
    long long marker = 0;
    std::string auto_stage2_line;
    bool append_stage2 = false;
    bool after_factored = false;
    bool partial_handoff = false;
    const P95TransferConfig* p95 = nullptr;
    const Stage2TransferConfig* stage2 = nullptr;
};
// MarkError advances only the original ticket; Error preserves it and stops.
enum class QueueReadStatus { Ready, Completed, Empty, Error, MarkError };

static int handoff_param(const Selection& selection) {
    if (selection.curve == CurveModel::Edwards)
        return -1;
    return selection.target == ExecutionTarget::Cpu ? 0 : selection.gpu_param;
}

static const char* prime95_unsupported(const NormalizedStage1Task& task) {
    const int param = handoff_param(task.options.execution.selection);
    if (param != 0 && param != 3)
        return "Prime95 supports Montgomery PARAM0/3 saves";
    const auto& identity = task.options.identity;
    if (identity.sigma_fixed &&
        !sigma_batch_fits(identity.fixed_sigma64, task.curves, 1, INT64_MAX))
        return "Prime95 requires sigma in 1..2^63-1";
    return nullptr;
}

// The filename selects a physical slot, never a worker or a permanent task ID.
static std::string numbered(const std::string& path, unsigned slot) {
    if (slot == 1) return path;
    const std::filesystem::path p(path);
    auto base = p;
    base.replace_extension();
    return base.string() + "." + std::to_string(slot) + p.extension().string();
}

struct QueueBinding {
    int worker = 0;
    unsigned curves = 0;
    std::string queue, aid, parameters, save;
};

static QueueBinding read_binding(const std::string& path) {
    QueueBinding b;
    std::string version;
    if (std::filesystem::file_size(path) > 1024 * 1024) throw std::runtime_error("oversized " + path);
    std::istringstream in(ecm_io::read_file(path));
    if (!(in >> version >> b.worker >> b.curves >> std::quoted(b.queue) >> std::quoted(b.aid)
             >> std::quoted(b.parameters) >> std::quoted(b.save)) || version != "QUEUE1" ||
        b.worker < 1 || !b.curves || b.queue.empty() || b.save.empty() || !(in >> std::ws).eof())
        throw std::runtime_error("invalid Stage1 queue binding: " + path);
    return b;
}

static QueueBinding binding_for(const QueuePaths& paths, const WorktodoStage1Task& item) {
    const auto& input = item.input;
    const auto& id = input.options.identity;
    std::ostringstream key;
    key << input.expression << '|';
    if (item.save_assignment) {
        EcmStage2Task saved;
        std::string error;
        if (!ecm_parse_stage1_line(item.ticket,saved,error)) throw std::runtime_error(error);
        key << "explicit:" << saved.b2_text;
    } else key << "auto:" << std::setprecision(17) << input.b2;
    key << '|' << (id.sigma_fixed ? std::to_string(id.fixed_sigma64) : "auto");
    return {paths.worker, input.curves, paths.worktodo, ecm_config::lower(id.result_aid),
            key.str(), input.save_file};
}

static void reserve_checkpoint(QueueItem& item, const QueuePaths& paths) {
    namespace fs = std::filesystem;
    const auto base = checkpoint_path(item.input.request());
    if (base.empty()) {
        std::string error;
        if (!validate_stage1_task(item.input,error)) throw std::runtime_error(error);
        return;
    }
    const fs::path path(base);
    fs::create_directories(path.parent_path());
    // Serialize only discovery and reservation. The selected .lock stays with
    // the queue item through completion, publication and receipt cleanup.
    const ecm_io::FileLock gate(path.u8string() + ".queue");
    const auto desired = binding_for(paths, item);
    const auto prefix = path.stem().string() + ".";
    std::set<unsigned> slots{1};
    for (const auto& entry : fs::directory_iterator(path.parent_path())) {
        auto name = entry.path().filename().string();
        if (name.compare(0, prefix.size(), prefix)) continue;
        const auto end = name.find('.', prefix.size());
        if (end == name.npos) continue;
        const auto n = ecm_queue::checkpoint_slot(std::string_view(name).substr(prefix.size(),end-prefix.size()));
        if (n && (name.compare(end,5,".ckpt")==0 || name.compare(end,4,".bak")==0)) slots.insert(n);
    }
    unsigned selected = 0;
    enum Priority { None, Empty, Legacy, AnonymousPeer, AidEdit, OriginalWorker, Identified };
    Priority best = None;
    bool ambiguous = false;
    auto claim = [&](unsigned n) {
        const auto file = numbered(base,n);
        const auto save = item.save_assignment ? desired.save : numbered(desired.save,n);
        auto lease = std::make_unique<ecm_io::ExclusiveLease>();
        const bool free = lease->try_checkpoint(file, true);
        const auto note = file + ".queue";
        const bool tagged = fs::exists(note);
        const auto old = tagged ? read_binding(note) : QueueBinding{};
        const bool same_aid = tagged && !desired.aid.empty() && desired.aid == old.aid;
        const bool same_save = tagged && ecm_io::same_file_resource(save, old.save);
        const bool explicit_collision = same_save && item.save_assignment;
        if (!free) {
            if (same_aid || explicit_collision || (!tagged && item.save_assignment))
                throw std::runtime_error("another worker owns this batch checkpoint: " + file);
            return;
        }
        const bool receipt = tagged && fs::exists(fs::u8path(old.queue + ".stage1_completed_worker" +
                                                   std::to_string(old.worker)));
        bool history = fs::exists(file) || fs::exists(ecm_results::stage1_publication_checkpoint(file));
        for (unsigned i=1; !history && i<=item.input.options.persistence.ckpt_backups; ++i)
            history = fs::exists(ecm_stage1_backup_path(file,i));
        if (!history) {
            for (unsigned i=item.input.options.persistence.ckpt_backups+1; i<=ECM_STAGE1_MAX_BACKUPS; ++i)
                if (fs::exists(ecm_stage1_backup_path(file,i)))
                    throw std::runtime_error("Stage1 backup outside configured recovery depth: " + file);
        }
        Priority score = Empty;
        bool sigma_conflict = false;
        if (receipt) {
            if (same_aid || explicit_collision || (old.queue == desired.queue && old.worker == paths.worker))
                throw std::runtime_error("pending Stage1 completion receipt: " + file);
            return;
        }
        if (history) {
            if (!tagged) {
                score = Legacy; // Legacy files still undergo full native validation.
            } else {
                const bool local = old.queue == desired.queue && old.worker == paths.worker;
                const bool anon = old.aid.empty() && desired.aid.empty();
                const bool compatible = old.parameters == desired.parameters && same_save;
                // Preserve the existing skip repair before rejecting a changed fixed sigma.
                sigma_conflict = local && same_save && old.aid == desired.aid && !compatible &&
                    old.parameters.substr(0,old.parameters.rfind('|')) ==
                    desired.parameters.substr(0,desired.parameters.rfind('|'));
                if ((!compatible && !sigma_conflict) ||
                    (!same_aid && !anon && !(local && (old.aid.empty() || desired.aid.empty())))) {
                    if (same_aid || explicit_collision || (local && old.aid == desired.aid && same_save))
                        throw std::runtime_error("Stage1 checkpoint parameters or ownership changed: " + file);
                    return;
                }
                if (!local && anon && old.curves != desired.curves && !explicit_collision) return;
                score = same_aid || explicit_collision ? Identified :
                        local && anon ? OriginalWorker : local ? AidEdit : AnonymousPeer;
            }
        } else if (n > 1 && !item.save_assignment && fs::exists(save)) {
            return; // A retained save may still be referenced by Stage2.
        }
        if (score > best) {
            best = score;
            ambiguous = false;
            selected = n;
            item.sigma_conflict = sigma_conflict;
            item.lease = std::move(lease);
        } else if (score == best && (score == Identified || score == AidEdit || score == Legacy)) {
            ambiguous = true;
        }
    };
    for (auto n : slots) claim(n);
    if (ambiguous) throw std::runtime_error("ambiguous Stage1 checkpoints for " + base);
    for (unsigned n=2; !selected; ++n) {
        if (!n) throw std::runtime_error("no available Stage1 checkpoint slot");
        if (!slots.count(n)) claim(n);
    }
    item.input.checkpoint_owner = item.lease.get();
    if (!item.save_assignment && selected != 1) {
        item.input.save_file = numbered(desired.save,selected);
        std::string error, rewritten;
        if (!ecm_rewrite_stage2_save(item.stage2_line,item.input.save_file,rewritten,error))
            throw std::runtime_error(error);
        item.stage2_line = rewritten;
        item.published_line = rewritten.replace(0,10,"ECMSTAGE1=");
    }
    std::string error;
    if (!validate_stage1_task(item.input, error)) throw std::runtime_error(error);
    if (item.sigma_conflict) return;
    std::ostringstream out;
    out << "QUEUE1 " << paths.worker << ' ' << desired.curves << ' ' << std::quoted(desired.queue)
        << ' ' << std::quoted(desired.aid) << ' ' << std::quoted(desired.parameters)
        << ' ' << std::quoted(item.input.save_file) << '\n';
    ecm_io::write_atomic(item.lease->checkpoint()+".queue",out.str());
    ecm_ts_fprintf(stdout,"Stage1 queue slot %u: checkpoint=%s save=%s\n",selected,
                   item.lease->checkpoint().c_str(), item.input.save_file.c_str());
}

// Report dormant records once when the worker drains its queue. A file is
// never a request: this check does not enqueue or delete anything.
static void report_unassigned(const QueuePaths& paths, const std::string& dir) try {
    namespace fs = std::filesystem;
    if (dir.empty() || !fs::is_directory(dir)) return;
    std::set<std::string> checkpoints;
    for (const auto& entry : fs::directory_iterator(dir)) {
        auto leaf = entry.path().filename().u8string();
        if (leaf.empty() || leaf.front() != '.' || leaf.find("_s1_") == leaf.npos ||
            entry.path().extension() != ".ckpt" || leaf.find(".publish.") != leaf.npos) continue;
        const auto bak = leaf.rfind(".bak");
        if (bak != leaf.npos) {
            const auto number = leaf.substr(bak+4,leaf.size()-bak-9);
            if (!number.empty() && !ecm_queue::checkpoint_slot(number)) continue;
            leaf.erase(bak,leaf.size()-bak-5);
        }
        checkpoints.insert((fs::path(dir)/fs::u8path(leaf)).string());
    }
    if (checkpoints.empty()) return;
    // A different worker may still have a queued assignment for this family.
    std::ifstream source(fs::u8path(paths.worktodo));
    if (!source) return;
    std::multimap<std::string,std::string> queued;
    std::string raw, error;
    while (std::getline(source,raw)) {
        const auto line = ecm_queue::task_text(raw);
        Ecm2Task task;
        EcmStage2Task saved;
        if (ecm_parse_ecm2_line(line,task,error) && task.B1 > 0 && task.B1 < 0x1p64) {
            queued.emplace("_s1_m"+std::to_string(task.n)+"_"+std::to_string(uint64_t(task.B1)),
                           ecm_config::lower(task.aid));
        } else if (ecm_parse_stage1_line(line,saved,error)) {
            double b1 = 0;
            if (ecm_extract_b1_from_save_name(saved.save_name,&b1,error) && b1 < 0x1p64)
                queued.emplace("_s1_m"+std::to_string(saved.n)+"_"+std::to_string(uint64_t(b1)),
                               ecm_config::lower(saved.aid));
        }
    }
    if (!source.eof()) return;
    for (const auto& file : checkpoints) {
        const auto leaf = fs::path(file).filename().string();
        const auto at = leaf.find("_s1_");
        const auto key = leaf.substr(at,leaf.find_first_of("._",at+5)-at);
        // Do not let this read-only probe look like a competing writer.
        auto family = fs::path(file);
        auto stem = family.stem();
        const auto suffix = stem.extension().u8string();
        if (!suffix.empty() && ecm_queue::checkpoint_slot(std::string_view(suffix).substr(1)))
            family = family.parent_path() / (stem.stem().string() + ".ckpt");
        const ecm_io::FileLock gate(family.u8string() + ".queue");
        ecm_io::ExclusiveLease probe;
        if (!probe.try_checkpoint(file)) continue;
        QueueBinding old;
        if (fs::exists(file+".queue")) {
            old = read_binding(file+".queue");
            if (old.queue != paths.worktodo || fs::exists(fs::u8path(old.queue+".stage1_completed_worker"+
                                                                  std::to_string(old.worker)))) continue;
        }
        const auto rows = queued.equal_range(key);
        auto match = std::find_if(rows.first,rows.second,[&](const auto& row) {
            return row.second == old.aid || !old.worker;
        });
        if (match != rows.second) queued.erase(match);
        else ecm_ts_fprintf(stdout,"WARNING: unassigned Stage1 checkpoint preserved: %s\n",file.c_str());
    }
} catch (const std::exception& e) {
    ecm_ts_fprintf(stderr,"WARNING: Stage1 checkpoint discovery: %s\n",e.what());
}

static std::string completion_receipt(const QueuePaths& paths) {
    return paths.worktodo + ".stage1_completed_worker" + std::to_string(paths.worker);
}

static bool finish_record(const QueuePaths& paths, const std::string& receipt,
                          bool* superseded, bool& queue_uncertain, bool* removed = nullptr) {
    if (!std::filesystem::exists(receipt))
        return true;
    CompletedWorktodo completed;
    std::string error;
    const bool record_only = queue_uncertain;
    if (!ecm_worktodo_commit_completion(receipt, paths.worktodo, paths.worker, completed, error,
                                        record_only, paths.pm1_ratio)) {
        queue_uncertain |= completed.queue_advance_started;
        ecm_ts_fprintf(stderr, "FATAL: %s\n", error.c_str());
        return false;
    }
    if (!completed.pm1_notice.empty() && !record_only)
        ecm_ts_fprintf(stdout, "%s\n", completed.pm1_notice.c_str());
    if (removed) *removed = completed.pm1_removed;
    if (completed.pm1_superseded) {
        if (superseded) *superseded = true;
    } else if (record_only) {
        return true;
    }
    // Also runs on replay of a durable receipt. Never discard points while
    // delivery, the finished record or the queue edit is still pending.
    if (!completed.prp_json.empty() && !paths.prp_keep_points)
        ecm_prpcf::cleanup_delivered(paths.prp_cache, paths.prp_output, completed.prp_json);
    if (!completed.checkpoint.empty()) {
        ecm_stage1_checkpoint::Context cleanup;
        cleanup.remove(completed.checkpoint);
        std::filesystem::remove(completed.checkpoint + ".queue");
        std::error_code publication_cleanup;
        std::filesystem::remove(ecm_results::stage1_publication_checkpoint(completed.checkpoint),
                                publication_cleanup);
        if (publication_cleanup) {
            ecm_ts_fprintf(stderr, "FATAL: cannot remove Stage1 publication checkpoint: %s\n",
                           publication_cleanup.message().c_str());
            return false;
        }
    }
    std::error_code ec;
    std::filesystem::remove(receipt, ec);
    if (ec) {
        queue_uncertain |= completed.queue_advance_started;
        ecm_ts_fprintf(stderr, "FATAL: cannot acknowledge completion: %s\n", ec.message().c_str());
        return false;
    }
    return true;
}

static bool finish_record(const QueuePaths& paths) {
    bool queue_uncertain = false;
    return finish_record(paths, completion_receipt(paths), nullptr, queue_uncertain);
}

static bool recover_completion_receipts(const QueuePaths& paths) try {
    namespace fs = std::filesystem;
    const auto base = fs::u8path(completion_receipt(paths));
    const auto is_lane_receipt = [&](const std::string& name, const char* kind) {
        const auto prefix = base.filename().u8string() + kind;
        return name.size() > prefix.size() && name.compare(0, prefix.size(), prefix) == 0 &&
               name.find_first_not_of("0123456789", prefix.size()) == name.npos;
    };
    std::vector<std::pair<bool, std::string>> receipts;
    const auto collect = [&](const fs::path& receipt) {
        auto path = receipt.u8string();
        // Resolve a previously attempted queue write before processing other receipts.
        const bool uncommitted = !ecm_worktodo_receipt_has_advance(path);
        receipts.emplace_back(uncommitted, std::move(path));
    };
    if (fs::exists(base)) collect(base);
    for (const auto& entry : fs::directory_iterator(base.parent_path())) {
        const auto name = entry.path().filename().u8string();
        if ((is_lane_receipt(name, ".pm1-") || is_lane_receipt(name, ".prp-")) &&
            fs::is_regular_file(entry.symlink_status()))
            collect(entry.path());
    }
    std::sort(receipts.begin(), receipts.end());
    bool ok = true, queue_uncertain = false;
    for (const auto& entry : receipts)
        if (!finish_record(paths, entry.second, nullptr, queue_uncertain)) ok = false;
    return ok;
} catch (const std::exception& e) {
    ecm_ts_fprintf(stderr, "FATAL: cannot recover Stage1 completion receipts: %s\n", e.what());
    return false;
}

// Error reporting must not throw again while counting unreadable responsibility
// files. Keep the original flush failure and report an unknown count explicitly.
static void report_p95_pending(const P95TransferConfig& cfg, int worker, const std::string& error) {
    std::string count = "unknown";
    try {
        count = std::to_string(ecm_sync::pending_p95_count(cfg));
    } catch (const std::exception&) {
    }
    const auto path = cfg.worktodo_path.empty() ? cfg.pending_path + ".handoff"
                                               : p95_transfer_add_path(cfg.worktodo_path);
    ecm_ts_fprintf(stderr, "p95_add: pending worker=%d lines=%s file=\"%s\" error=\"%s\"\n", worker,
                   count.c_str(), p95_transfer_quote(path).c_str(), p95_transfer_quote(error).c_str());
}

static bool run_one(const QueuePaths& paths, const QueueItem& item, int* processed) {
    const auto N = item.input.modulus;
    const double B1 = item.input.b1, B2 = item.input.b2;
    const auto curves = item.input.curves;
    const auto &save_name = item.input.save_file, &n_expr = item.input.expression,
               &aid = item.input.options.identity.result_aid;
    auto line = item.ticket;
    const auto& opt = item.input.options;
    auto published_line = item.published_line, stage2_line = item.stage2_line,
         auto_stage2_line = item.auto_stage2_line;
    const auto* p95 = item.p95;
    const auto* stage2 = item.stage2;
    const auto &worktodo_path = paths.worktodo, &finished_path = paths.finished;
    const auto &exe_dir = paths.exe_dir, &sync1 = paths.sync1, &sync2 = paths.sync2;
    const auto worker = paths.worker;
    const auto full_sync = paths.full_sync;
    const auto marker = item.marker;
    auto handoff_bits = mpz_sizeinbase(N, 2);
    const bool sliced_handoff = stage2 && !stage2->worker_rules.empty();
    if (sliced_handoff) {
        ecm_ts_fprintf(stdout, "stage1_handoff: bits=%zu worker=0\n", handoff_bits);
        std::fflush(stdout);
    }
    // An operator can withdraw an AID while the worker runs. Accept only
    // that edit in the same section. Do not reassign an in-flight result.
    const auto refresh_assignment = [&] {
        if (aid.empty() || line != item.ticket) return;
        const auto eq = line.find('=');
        const auto comma = line.find(',',eq);
        if (comma == line.npos || ecm_config::trim(line.substr(eq+1,comma-eq-1)) != aid) return;
        const auto prefix = line.substr(0,eq+1);
        const auto tail = line.substr(comma+1);
        std::ifstream in(std::filesystem::u8path(paths.worktodo));
        std::string raw, match;
        int section = 1;
        while (std::getline(in,raw)) {
            if (ecm_queue::classify_line(raw,&section,nullptr) != ecm_queue::LineKind::Task ||
                !ecm_queue::worker_matches(section,worker)) continue;
            const auto row = ecm_queue::task_text(raw);
            if (row == line) return;
            if (row == prefix + tail || row == prefix + "N/A," + tail) {
                if (!match.empty()) throw std::runtime_error("ambiguous Stage1 AID removal");
                match = row;
            }
        }
        if (!in.eof() || match.empty())
            throw std::runtime_error("Stage1 assignment changed or unavailable; verify worktodo");
        line = match;
        for (auto* row : {&published_line,&stage2_line,&auto_stage2_line}) {
            const auto start = row->find('=');
            if (start != row->npos && row->compare(start+1,aid.size()+1,aid+",") == 0)
                row->erase(start+1,aid.size()+1);
        }
        ecm_ts_fprintf(stdout,"Stage1 AID removed: remaining handoff uses the current queue row\n");
    };
    const auto send_partial = [&](const std::string& assignment) {
        std::string error;
        if (stage2) {
            int receiver = 0;
            if (!ecm_stage2_transfer_park(*stage2, assignment, error, &receiver, handoff_bits))
                throw std::runtime_error(error);
            size_t remaining = 0;
            if (!ecm_stage2_transfer_flush(stage2->pending, remaining, error))
                ecm_ts_fprintf(stderr, "Stage2 partial transfer pending: %s\n", error.c_str());
        } else if (!ecm_worktodo_append_unique(worktodo_path, finished_path, worker, assignment, error)) {
            throw std::runtime_error(error);
        }
    };
    // Stage1 may repair the skip column when claiming a resumed, already appended save.
    PartialHandoff partial{worktodo_path + '|' + std::to_string(worker) + '|' + aid, item.partial_handoff,
        [&](uint64_t skip, uint32_t count) {
            std::string assignment, error;
            refresh_assignment();
            if (!ecm_rewrite_stage2_range(stage2_line, skip, count, assignment, error))
                throw std::runtime_error(error);
            send_partial(ecm_stage2_part_line(assignment));
            ecm_ts_fprintf(stdout, "stage1_handoff_part: skip=%llu curves=%u\n",
                           static_cast<unsigned long long>(skip), count);
        }};
    auto result = run_stage1_task(item.input.request(), stage1_tasks(opt),
                                 !p95 && (stage2 || !auto_stage2_line.empty()) ? &partial : nullptr);

    const bool has_factors = result.has_factors();

    if (result.failure_source() == FailureSource::Preparation ||
        result.failure_source() == FailureSource::Publication ||
        result.failure_source() == FailureSource::Persistence ||
        result.failure_source() == FailureSource::Device) {
        ecm_ts_fprintf(stderr, "FATAL: %s; worktodo unchanged.\n",
                       result.failure_source() == FailureSource::Device
                           ? "Stage1 device execution failed"
                       : result.failure_source() == FailureSource::Persistence
                           ? "Stage1 checkpoint commit failed"
                       : result.failure_source() == FailureSource::Publication
                           ? "Stage1 save/result publication failed"
                           : "backend prepare failed");
        return false;
    }

    bool found_factor = false;
    std::vector<std::string> prp_factors;
    /* D3 (docs/usage/GUI.md): the hit line carries everything a consumer needs to
       build a results record, because each back-end prints its own, mutually
       incompatible hit line ("curve i sigma=M -> factor found" from the CPU paths,
       "GPU: factor ... with curve c (sigma p:s)" from the GPU ones). Fields: the
       factor, the curve index inside this batch, the EXACT per-curve sigma
       (result.sigma(), when the path knows it), the parametrization, which engine ran,
       and the save-file name (generated for GPU ECM=/ECM2= tasks). */
    const char* curve_token = ecm_stage1::curve_model_name(opt.execution.selection.curve);
    const char* target_token = ecm_stage1::execution_target_name(opt.execution.selection.target);
    if (has_factors) {
        for (uint32_t i = 0; i < result.curves(); ++i) {
            if (result.found(i) != ECM_NO_FACTOR_FOUND) {
                char* fs = mpz_get_str(nullptr, 10, result.factor(i));
                std::cout << "factor[" << i << "]=" << (fs ? fs : "?") << " curve=" << i;
                if (result.has_sigmas()) {
                    std::cout << " sigma=" << result.sigma(i);
                }
                if (opt.execution.selection.curve == ecm_stage1::CurveModel::Montgomery)
                    std::cout << " param="
                              << (opt.execution.selection.target != ecm_stage1::ExecutionTarget::Cpu
                                      ? opt.execution.selection.gpu_param
                                      : 0);
                std::cout << " curve_model=" << curve_token << " execution_target=" << target_token
                          << " save=" << save_name << "\n";
                if (paths.prp_cf_auto && fs) prp_factors.emplace_back(fs);
                free(fs);
                found_factor = true;
            }
        }
    }
    if (found_factor) {
        ecm_ts_fprintf(stdout, "FACTOR FOUND aid=%s task=%s\n", aid.empty() ? "N/A" : aid.c_str(),
                       line.c_str());
    }

    if (result.status() == TaskStatus::Stopped) {
        ecm_ts_fprintf(stdout, "STOP: Stage1 interrupted; worktodo unchanged: %s\n", line.c_str());
        return false;
    }

    if (result.status() == TaskStatus::Failed) {
        ecm_ts_fprintf(stderr, "ERROR: Stage1 execution failed; worktodo retained: %s\n", line.c_str());
        return false;
    }

    const auto& id = opt.identity;
    if (!prp_factors.empty() && id.target_kbnc && id.handoff_k_str=="1" &&
        id.handoff_b==2 && id.handoff_c==-1) {
        std::vector<std::string> known;
        std::string error;
        if ((id.handoff_factors.empty() || ecm_prpcf::split_factors(id.handoff_factors,known)) &&
            !ecm_queue_prpcf(worktodo_path,finished_path,worker,id.handoff_n,known,prp_factors,error)) {
            ecm_ts_fprintf(stderr,"PRP-CF queue: %s\n",error.c_str());
            return false;
        }
    }
    bool deliver_stage2 = !found_factor;
    try {
        refresh_assignment();
        const auto& range = result.save_range();
        uint64_t total = 0;
        (void)ecm_save::verified_snapshot(
            range, &total); // Force a fresh disk check after save publication.
        if (range.records.size() > UINT32_MAX)
            throw std::runtime_error("published curve count exceeds uint32");
        const auto count = static_cast<uint32_t>(range.records.size());
        std::string error, rewritten;
        if (!count) {
            stage2 = nullptr;
            p95 = nullptr;
            stage2_line.clear();
            auto_stage2_line.clear();
            ecm_ts_fprintf(stdout, "Stage1 completed without saved points; no Stage2 handoff\n");
        }
        if (published_line.empty()) {
            published_line = stage2_line;
            published_line.replace(0, 10, "ECMSTAGE1=");
        }
        if (published_line.compare(0, 10, "ECMSTAGE1=") == 0) {
            if (!ecm_rewrite_stage2_range(published_line, range.skip, count, rewritten, error))
                throw std::runtime_error(error);
            published_line = rewritten;
        }
        for (auto* handoff : {&stage2_line, &auto_stage2_line})
            if (!handoff->empty()) {
                if (!ecm_rewrite_stage2_range(*handoff, range.skip, count, rewritten, error))
                    throw std::runtime_error(error);
                *handoff = rewritten;
            }
        const bool edwards = opt.execution.selection.curve == CurveModel::Edwards;
        // A hit closes the full positive save range. The checkpoint tells
        // Stage2 to suppress NF, including when the very first batch hit.
        if (result.partial_handoff() && found_factor && count)
            send_partial(stage2_line);
        if (found_factor && edwards && item.after_factored && (stage2 || !auto_stage2_line.empty())) {
            const auto projection = ecm_edwards::cofactor_batch(range.records);
            if (projection.modulus_bits) {
                EcmStage2Task assignment;
                if (!ecm_parse_stage2_line(stage2_line, assignment, error))
                    throw std::runtime_error(error);
                stage2_line = ecm_stage2_cofactor_line(assignment, range.path, range.skip,
                                                      count, projection.factors);
                handoff_bits = projection.modulus_bits;
                if (!auto_stage2_line.empty()) auto_stage2_line = stage2_line;
                deliver_stage2 = true;
                ecm_ts_fprintf(stdout, "Stage2 cofactor handoff: skip=%llu curves=%u save=%s\n",
                               static_cast<unsigned long long>(range.skip), count, range.path.c_str());
            } else ecm_ts_fprintf(stdout, "Stage2 cofactor handoff: no usable Edwards endpoint\n");
        } else if (edwards && !found_factor && std::all_of(range.records.begin(), range.records.end(),
                       [](const auto& row) { return row.find("; STATUS=IDENTITY;") != row.npos; })) {
            deliver_stage2 = false;
            if (count) ecm_ts_fprintf(stdout, "Stage1 completed without usable saved points; no Stage2 handoff\n");
        }
        if (p95 && !p95->worktodo_path.empty() && !found_factor) {
            if (stage2_line.empty())
                throw std::runtime_error("P95 handoff lacks a normalized ECMSTAGE2 assignment");
            if (!ecm_sync::park_p95(*p95, stage2_line, range, error))
                throw std::runtime_error(error);
        }
        ecm_ts_fprintf(stdout, "Stage1 save range: skip=%llu curves=%u total=%llu\n",
                       static_cast<unsigned long long>(range.skip), count,
                       static_cast<unsigned long long>(total));
    } catch (const std::exception& e) {
        ecm_ts_fprintf(stderr, "FATAL: cannot finalize Stage1 save: %s; worktodo retained\n",
                       e.what());
        return false;
    }
    const auto& completed_line = published_line.empty() ? line : published_line;
    int stage2_receiver = stage2 ? stage2->worker : worker;
    if (stage2 != nullptr && deliver_stage2) {
        std::string transfer_error;
        if (!ecm_stage2_transfer_park(*stage2, stage2_line, transfer_error, &stage2_receiver, handoff_bits)) {
            if (sliced_handoff)
                ecm_ts_fprintf(stdout, "stage1_handoff: bits=%zu worker=0\n", handoff_bits);
            ecm_ts_fprintf(stderr, "FATAL: %s; worktodo unchanged\n", transfer_error.c_str());
            return false;
        }
        if (sliced_handoff)
            ecm_ts_fprintf(stdout, "stage1_handoff: bits=%zu worker=%d\n", handoff_bits, stage2_receiver);
    }
    const auto receipt = paths.worktodo + ".stage1_completed_worker" + std::to_string(worker);
    std::string completion_error;
    if (!ecm_worktodo_store_completion(receipt,
                                       {line, completed_line,
                                        (deliver_stage2 ? auto_stage2_line : std::string{}),
                                        finished_path, result.completed_checkpoint(),
                                        item.append_stage2 && deliver_stage2 && !auto_stage2_line.empty()},
                                       completion_error)) {
        ecm_ts_fprintf(stderr, "FATAL: %s; worktodo retained\n", completion_error.c_str());
        return false;
    }
    if (!finish_record(paths))
        return false;

    ecm_sync::backup_saves(exe_dir, sync1, sync2, full_sync, marker);
    if (!opt.persistence.tmp_dir.empty() && opt.persistence.tmp_dir != exe_dir)
        ecm_sync::backup_saves(opt.persistence.tmp_dir, sync1, sync2, full_sync, marker);

    if (stage2 != nullptr && deliver_stage2) {
        size_t remaining = 0;
        std::string transfer_error;
        const bool delivered =
            ecm_stage2_transfer_flush(stage2->pending, remaining, transfer_error);
        if (delivered)
            ecm_ts_fprintf(stdout, "stage2_transfer: ok worker=%d file=\"%s\"\n", stage2_receiver,
                           stage2->worktodo.c_str());
        else
            ecm_ts_fprintf(
                stdout, "stage2_transfer: pending worker=%d lines=%zu file=\"%s\" error=\"%s\"\n",
                stage2_receiver, remaining, stage2->worktodo.c_str(),
                p95_transfer_quote(transfer_error).c_str());
    }

    if (p95 && !p95->worktodo_path.empty() && !found_factor) {
        std::string error;
        if (!ecm_sync::flush_p95(*p95, error))
            report_p95_pending(*p95, worker, error);
    }

    if (processed) {
        (*processed)++;
        ecm_ts_fprintf(stdout, "stage1_task_done: processed=%d\n", *processed);
    }
    return true;
}

static long long current_epoch_seconds() { return static_cast<long long>(std::time(nullptr)); }

static std::string p95_dir_of(const std::string& path) {
    const size_t s = path.find_last_of("\\/");
    if (s == std::string::npos)
        return std::string(".");
    if (s == 0)
        return path.substr(0, 1);
    return path.substr(0, s);
}

static std::string p95_join_path(const std::string& dir, const std::string& name) {
    if (dir.empty())
        return name;
    const char last = dir[dir.size() - 1];
    return (last == '\\' || last == '/') ? (dir + name) : (dir + "\\" + name);
}

int run_worktodo(const ParsedCli& input, Stage1Settings& settings,
                 const ParsedConfig& parsed_config, const InputPaths& input_paths,
                 const std::string& ini) {
    const int worker = input.worker_index;
    const auto& exe_dir = input_paths.exe;
    auto& cfg = settings.config;
    const bool shared_output = cfg.config_version >= 3;
    const auto& ini_dir = input_paths.config_directory;
    const std::string worktodo_path = resolve_rel_local(ini_dir, cfg.worktodo);
    const std::string finished_path = shared_output ? resolve_rel_local(ini_dir, cfg.shared_finished_file)
                                                   : resolve_rel_local(exe_dir, cfg.finished);
    // Several workers appending to one screen.log interleave their lines, so workers
    // 2..N get their own default log unless the ini set log_file explicitly.
    if (!shared_output && worker > 1 && !cfg.log_file_explicit &&
        cfg.log_file == ecm_config::defaults::stage1_log_file) {
        cfg.log_file = ecm_config::worker_file(ecm_config::defaults::stage1_log_file, worker);
        ecm_ts_fprintf(stdout,
                       "note: log_file not set in %s; worker %d logs to %s instead of "
                       "screen.log (per-worker default)\n",
                       ini.c_str(), worker, cfg.log_file.c_str());
    }

    ecm_io::set_work_dir(exe_dir.c_str());

    ecm_log_set_progress_color(cfg.progress_color.c_str());
    /* Progress cadence for the log FILE only (ini progress_log_seconds): a task running for
       hours would otherwise write a progress line into screen.log every 200 ms. The pipe
       keeps its cadence, and the 100% line always lands in the file. */
    ecm_log_set_progress_log_seconds(cfg.progress_log_seconds);

    const auto& log_name = shared_output ? cfg.shared_log_file : cfg.log_file;
    const auto logpath = resolve_rel_local(shared_output ? ini_dir : exe_dir, log_name);
    if (shared_output) {
        try {
            const auto same = ecm_io::same_file_resource;
            const auto& output = settings.options.persistence;
            const std::string private_paths[]{ini, worktodo_path,
                worktodo_path + ".stage2_pending_worker" + std::to_string(worker)};
            for (const auto& path : private_paths)
                if (same(logpath, path) || same(finished_path, path))
                    throw std::runtime_error("shared log or finished file conflicts with a configuration or queue path");
            if (finished_path.empty() || same(logpath, finished_path) ||
                same(logpath, output.results_file) || same(logpath, output.submission_file) ||
                same(finished_path, output.results_file) || same(finished_path, output.submission_file) ||
                same(logpath, settings.options.execution.ntt.tune_file) ||
                same(finished_path, settings.options.execution.ntt.tune_file))
                throw std::runtime_error("shared log, finished file and result paths must be distinct");
        } catch (const std::exception& e) {
            ecm_ts_fprintf(stderr, "FATAL: %s\n", e.what());
            return 1;
        }
    }
    EcmLogMirror log;
    if (!log_name.empty()) {
        if (!log.open(logpath, worker, shared_output ? cfg.log_file_max_kb : 0)) {
            ecm_ts_fprintf(stderr, "FATAL: cannot open log file %s\n", logpath.c_str());
            return 1;
        }
    }

    ecm_queue::OwnerLease owner;
    try {
        owner.acquire(worktodo_path, worker);
    } catch (const std::exception& e) {
        ecm_ts_fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
    const std::string sync1 = resolve_rel_local(exe_dir, cfg.save_sync_dir_1);
    const std::string sync2 = resolve_rel_local(exe_dir, cfg.save_sync_dir_2);

    const std::string stage2_pending =
        worktodo_path + ".stage2_pending_worker" + std::to_string(worker);
    const auto same_path = ecm_io::same_file_resource;
    const bool legacy_handoff = cfg.handoff_mode.empty();
    const auto& persistence = settings.options.persistence;
    const std::string reserved_handoff_paths[]{
        ini, logpath, finished_path, stage2_pending,
        worktodo_path + ".stage1_completed_worker" + std::to_string(worker),
        persistence.results_file, persistence.submission_file};
    const auto conflicts_with_output = [&](const std::string& path) {
        return std::any_of(std::begin(reserved_handoff_paths), std::end(reserved_handoff_paths),
                           [&](const auto& reserved) { return same_path(path, reserved); });
    };
    const bool can_fallback = cfg.handoff_mode == "prime95" &&
                              cfg.handoff_unsupported == "ecm-elf";
    const auto auto_worktodo = resolve_rel_local(
        ini_dir, cfg.auto_stage2_worktodo.empty() ? cfg.worktodo : cfg.auto_stage2_worktodo);
    const auto auto_workers = ecm_workers::trim(cfg.auto_stage2_workers);
    Stage2TransferConfig stage2cfg;
    const auto local_route_is_external = [&] {
        return !auto_workers.empty() || !same_path(auto_worktodo, worktodo_path);
    };
    const auto stage2_receiver_config = [&](bool all_curves) -> const Stage2TransferConfig* {
        if (!stage2cfg.worktodo.empty())
            return &stage2cfg;
        const int receiver = all_curves || cfg.edwards_stage2_worker == 0
                                 ? worker : cfg.edwards_stage2_worker;
        if (receiver < 1 || receiver > 1000000)
            throw std::runtime_error("Stage2 receiver worker must be 1..1000000");
        const auto& lines = parsed_config.lines;
        const auto selected_stage2 = [&](int who) {
            return ecm_config::read_stage2(ecm_config::selected_entries(
                lines, who, {"worktodo", "stage2_finished"}, ini));
        };
        stage2cfg.worktodo = all_curves
                                 ? auto_worktodo
                                 : resolve_rel_local(ini_dir, selected_stage2(receiver).worktodo);
        stage2cfg.finished =
            shared_output ? finished_path : resolve_rel_local(ini_dir, selected_stage2(receiver).finished);
        stage2cfg.pending = stage2_pending;
        stage2cfg.worker = receiver;
        if (all_curves) {
            stage2cfg.auto_workers = ecm_stage1::lower_ascii(auto_workers) == "auto";
            if (!stage2cfg.auto_workers && !auto_workers.empty() &&
                !ecm_stage2_transfer_parse_workers(auto_workers, stage2cfg))
                throw std::runtime_error("handoff_workers expects worker IDs or ranges in 1..1000000 "
                                         "with optional bit slices, or auto");
            if (stage2cfg.auto_workers) {
                const int configured = ecm_config::configured_workflow_worker_count(lines, ini);
                if (configured > 0)
                    stage2cfg.configured_workers = configured;
                if (shared_output && same_path(stage2cfg.worktodo, worktodo_path)) {
                    const auto eligible = [&, queue = stage2cfg.worktodo](int candidate) {
                        try {
                            const auto receiver = ecm_config::read_stage2(ecm_config::selected_entries(
                                parsed_config.lines, candidate, {"worktodo", "skip"}, ini));
                            return receiver.worktodo_skip != 2 &&
                                   same_path(queue, resolve_rel_local(ini_dir, receiver.worktodo));
                        } catch (const std::runtime_error& error) {
                            ecm_ts_fprintf(stderr, "Stage2 auto handoff: skipping worker %d: %s\n",
                                           candidate, error.what());
                            return false;
                        }
                    };
                    if (configured > 0) {
                        for (int candidate = 1; candidate <= configured; ++candidate)
                            if (eligible(candidate))
                                stage2cfg.workers.push_back(candidate);
                        if (stage2cfg.workers.empty())
                            throw std::runtime_error("automatic Stage2 handoff found no eligible worker for the destination queue");
                        stage2cfg.auto_workers = false;
                    } else {
                        stage2cfg.auto_worker_eligible = eligible;
                    }
                }
            }
            if (!shared_output) {
                stage2cfg.finished = resolve_rel_local(ini_dir, selected_stage2(0).finished);
                for (const auto& entry : lines)
                    if (entry.worker_scope > 0 &&
                        !stage2cfg.finished_by_worker.count(entry.worker_scope))
                        stage2cfg.finished_by_worker[entry.worker_scope] = resolve_rel_local(
                            ini_dir, selected_stage2(entry.worker_scope).finished);
            }
        }
        const auto valid_finished = [&](const std::string& finished) {
            return !finished.empty() && !same_path(stage2cfg.worktodo, finished) &&
                   !same_path(finished, worktodo_path) &&
                   (shared_output || !same_path(finished, finished_path)) &&
                   !same_path(finished, stage2_pending);
        };
        bool valid = !stage2cfg.worktodo.empty() && !same_path(stage2cfg.worktodo, finished_path) &&
                     !same_path(stage2cfg.worktodo, stage2_pending) &&
                     (!shared_output || !conflicts_with_output(stage2cfg.worktodo)) &&
                     valid_finished(stage2cfg.finished);
        for (const auto& item : stage2cfg.finished_by_worker)
            valid = valid && valid_finished(item.second);
        if (!valid)
            throw std::runtime_error("Stage2 transfer queue/finished paths conflict with Stage1 output");
        ecm_ts_fprintf(
            stdout, "stage2_transfer: ready source_worker=%d receiver=%s file=\"%s\"\n", worker,
            all_curves && !auto_workers.empty() ? auto_workers.c_str()
                                                : std::to_string(receiver).c_str(),
            stage2cfg.worktodo.c_str());
        return &stage2cfg;
    };
    const bool xdna_target = settings.options.execution.selection.target == ecm_stage1::ExecutionTarget::Npu;
    const bool legacy_auto_routed = !xdna_target && legacy_handoff && cfg.auto_stage2 && local_route_is_external();
    try {
        if (legacy_auto_routed || (!xdna_target && legacy_handoff && !cfg.auto_stage2 && cfg.edwards_stage2_transfer))
            stage2_receiver_config(cfg.auto_stage2);
    } catch (const std::exception& e) {
        ecm_ts_fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
    {
        size_t remaining = 0;
        std::string transfer_error;
        if (!ecm_stage2_transfer_flush(stage2_pending, remaining, transfer_error))
            ecm_ts_fprintf(stdout, "stage2_transfer: pending worker=%d lines=%zu error=\"%s\"\n",
                           worker, remaining, p95_transfer_quote(transfer_error).c_str());
    }

    // Initialize handoff only for an eligible actual task. A typed save may override
    // the TOML curve, and unsupported constructions must not touch transfer paths.
    P95TransferConfig p95cfg;
    bool p95_initialized = false, p95_ignore_reported = false;
    auto prime95_receiver_config = [&]() -> const P95TransferConfig* {
        if (p95_initialized)
            return &p95cfg;
        if (!legacy_handoff && cfg.p95_worktodo_path.empty())
            throw std::runtime_error(ecm_config::config_diagnostic(
                ini, 0, worker, "prime95.worktodo_file", "\"\"", "missing Prime95 queue",
                "configure prime95.worktodo_file for Prime95 handoff"));
        if (!cfg.p95_worktodo_path.empty() && cfg.p95_sync_dir.empty())
            throw std::runtime_error(ecm_config::config_diagnostic(
                ini, 0, worker, "prime95.save_dir (v1: p95_sync_dir)", "\"\"", "missing Prime95 save destination",
                "save destination directory for supported Prime95 handoff; configure "
                "prime95.save_dir (v1: p95_sync_dir)"));
        p95_initialized = true;
        p95cfg.worktodo_path = resolve_rel_local(exe_dir, cfg.p95_worktodo_path);
        p95cfg.sync_dir = resolve_rel_local(exe_dir, cfg.p95_sync_dir);
        p95cfg.add_workers = cfg.p95_add_workers;
        p95cfg.pending_path = p95_transfer_pending_path(exe_dir);
        p95cfg.keep_aid = cfg.p95_keep_aid;
        p95cfg.recover_lost = cfg.p95_recover_lost;
        p95cfg.sent_ledger_path = p95_transfer_ledger_path(exe_dir);
        if (!p95cfg.worktodo_path.empty()) {
            const std::string add_path = p95_transfer_add_path(p95cfg.worktodo_path);
            const std::string p95_dir = p95_dir_of(p95cfg.worktodo_path);
            if (!legacy_handoff &&
                (conflicts_with_output(add_path) || conflicts_with_output(p95cfg.worktodo_path) ||
                 same_path(add_path, p95cfg.worktodo_path) ||
                 same_path(add_path, worktodo_path) || same_path(p95cfg.worktodo_path, worktodo_path)))
                throw std::runtime_error("Prime95 worktodo/add paths conflict with Stage1 input/output");
            /* Prime95's own logs tell us which assignment keys PrimeNet has rejected: a line
               delivered with such a key is DELETED by Prime95 (commonc.c:6567), so those keys
               must not be attached any more and the work has to be re-delivered without them. */
            p95cfg.prime_log_path = p95_join_path(p95_dir, "prime.log");
            p95cfg.results_txt_path = p95_join_path(p95_dir, "results.txt");
            const size_t parked = p95_transfer_pending_count(p95cfg.pending_path);
            const std::vector<std::string> rejected =
                p95_rejected_aids(p95cfg.prime_log_path, p95cfg.results_txt_path);
            ecm_ts_fprintf(stdout,
                           "p95_add: ready workers=\"%s\" file=\"%s\" pending=%zu keep_aid=%d "
                           "rejected_aids=%zu\n",
                           p95_transfer_quote(cfg.p95_add_workers).c_str(),
                           p95_transfer_quote(add_path).c_str(), parked, cfg.p95_keep_aid ? 1 : 0,
                           rejected.size());
            for (const std::string& aid : rejected) {
                /* One line per rejected key: the GUI shows them in the log pane, and the
                   driver's own recovery (below) uses the same set. */
                ecm_ts_fprintf(stdout, "p95_add: aid_rejected aid=\"%s\"\n", aid.c_str());
            }
            if (parked > 0) {
                /* Lines from a previous run are still waiting: the GUI must show red
                   until a delivery succeeds and clears them. */
                ecm_ts_fprintf(stdout,
                               "p95_add: pending worker=0 lines=%zu file=\"%s\" "
                               "error=\"%zu line(s) from an earlier run are still waiting\"\n",
                               parked, p95_transfer_quote(add_path).c_str(), parked);
            }
            /* Work Prime95 threw away because of a rejected key is re-delivered right away
               (without the key), so a restart is enough to recover it. */
            if (cfg.p95_recover_lost) {
                size_t rejected_count = 0;
                const std::vector<std::string> lost =
                    p95_transfer_recover_lines(p95cfg, &rejected_count);
                if (!lost.empty()) {
                    ecm_ts_fprintf(stdout,
                                   "p95_add: recovered worker=0 lines=%zu file=\"%s\" "
                                   "note=\"%zu line(s) Prime95 dropped (rejected AID) will be "
                                   "re-delivered without the AID\"\n",
                                   lost.size(), p95_transfer_quote(add_path).c_str(), lost.size());
                }
            }
        }
        std::string retry_error;
        if (!p95cfg.worktodo_path.empty() && !ecm_sync::flush_p95(p95cfg, retry_error))
            report_p95_pending(p95cfg, 0, retry_error);
        return &p95cfg;
    };
    const auto legacy_prime95_for = [&](const Stage1Options& actual) -> const P95TransferConfig* {
        const int param = handoff_param(actual.execution.selection);
        if (param == 0 || param == 3)
            return prime95_receiver_config();
        if (!cfg.p95_worktodo_path.empty() && !p95_ignore_reported) {
            ecm_ts_fprintf(stdout, "Prime95 transfer path ignored for this curve construction; "
                                   "Stage1 saves remain local\n");
            p95_ignore_reported = true;
        }
        return nullptr;
    };

    // Modern P95 intents freeze their destination, so old work can be recovered
    // before selecting any route under the current v3 settings.
    if (!legacy_handoff) {
        P95TransferConfig recovery;
        recovery.pending_path = p95_transfer_pending_path(exe_dir);
        std::string error;
        if (!ecm_sync::flush_p95(recovery, error))
            report_p95_pending(recovery, worker, error);
    }

    auto opt = settings.options;
    opt.persistence.retain_completed_checkpoint = true;
    opt.identity.sigma_worker = static_cast<uint32_t>(worker);
    const auto handoff_settings = ecm_config::read_stage2(ecm_config::selected_entries(
        parsed_config.lines, worker, {"stage2_after_factored", "b2_ratio"}, ini));
    const bool after_factored = handoff_settings.after_factored;
    // Validate semantic combinations per task, after applying any save prefix.
    /* ---- [handoff] ----------------------------------------------------------- */
    if (!cfg.p95_dir.empty()) {
        ecm_ts_fprintf(stdout,
                       "note: legacy Prime95 directory %s is informational; configure "
                       "prime95.worktodo_file and prime95.save_dir for Prime95 handoff\n",
                       cfg.p95_dir.c_str());
    }

    ecm_ts_fprintf(stdout, "%s %s (Stage1)\n", ecm_program::name, ecm_program::version);
    ecm_ts_fprintf(stdout, "===== ECM queue manager =====\n");
    ecm_ts_fprintf(stdout, "config : %s\n", ini.c_str());
    ecm_ts_fprintf(stdout, "worker : %d (TOML v%d; worktodo [Worker #%d])\n",
                   worker, parsed_config.config_version, worker);
    ecm_ts_fprintf(stdout, "worktodo : %s\n", worktodo_path.c_str());
    ecm_ts_fprintf(stdout, "finished : %s\n", finished_path.c_str());
    ecm_ts_fprintf(stdout, "log_file : %s\n", logpath.c_str());
    ecm_ts_fprintf(stdout, "saves : %s\n", opt.persistence.tmp_dir.c_str());
    ecm_ts_fprintf(stdout, "curve model : %s\n",
                   ecm_stage1::curve_model_name(opt.execution.selection.curve));
    ecm_ts_fprintf(stdout, "execution target : %s\n",
                   ecm_stage1::execution_target_name(opt.execution.selection.target));
    if (opt.execution.selection.target == ecm_stage1::ExecutionTarget::Gpu) {
        /* The GPU implementation is chosen at LINK time (ecm.exe = OpenCL glue,
           ecm_cuda.exe = CUDA backend), so ask the backend instead of hardcoding
           "OpenCL" -- the CUDA build used to print "gpu (OpenCL)" here. */
        if (!opt.execution.selection.gpu_algorithm_rules.empty())
            ecm_ts_fprintf(stdout, "gpu backend : %s, Stage1 algorithm policy, device %d\n",
                           ecm_backend_name(), opt.execution.device_index);
        else if (opt.execution.selection.gpu_algorithm == ecm_stage1::GpuAlgorithm::Ntt)
            ecm_ts_fprintf(stdout, "gpu backend : %s/NTT, %s, device %d\n", ecm_backend_name(),
                           opt.execution.selection.curve == ecm_stage1::CurveModel::Edwards
                               ? "Edwards Atkin-Morain" : "Montgomery param0",
                           opt.execution.device_index);
        else if (opt.execution.selection.gpu_algorithm == ecm_stage1::GpuAlgorithm::Thread)
            ecm_ts_fprintf(stdout, "gpu backend : CUDA/thread, Edwards Atkin-Morain, device %d\n",
                           opt.execution.device_index);
        else if (opt.execution.selection.curve == ecm_stage1::CurveModel::Edwards)
            ecm_ts_fprintf(stdout, "gpu backend : %s, Edwards Atkin-Morain, device %d\n",
                           ecm_backend_name(), opt.execution.device_index);
        else
            ecm_ts_fprintf(stdout, "gpu backend : %s, param%d, device %d\n", ecm_backend_name(),
                           opt.execution.selection.gpu_param, opt.execution.device_index);
    }

    // Startup full sync (matches the old work_manager.ps1 behaviour).
    ecm_sync::backup_saves(exe_dir, sync1, sync2, /*full=*/true, 0);
    if (!opt.persistence.tmp_dir.empty() && opt.persistence.tmp_dir != exe_dir)
        ecm_sync::backup_saves(opt.persistence.tmp_dir, sync1, sync2, /*full=*/true, 0);

    const auto prp_root = [&](const std::string& path) {
        return path.empty() ? std::filesystem::path{} :
               std::filesystem::u8path(resolve_rel_local(path == "prpcf" ? exe_dir : ini_dir, path));
    };
    const auto prp_output = prp_root(cfg.prp_cf_output);
    const auto receipt_paths = QueuePaths{worktodo_path, finished_path, exe_dir, sync1, sync2,
        worker, cfg.sync_mode == "full", cfg.prp_cf_auto,
        cfg.config_keys.count("prp_cf_cache") ? prp_root(cfg.prp_cf_cache) : prp_output,
        prp_output, cfg.prp_cf_keep_points, handoff_settings.b2_ratio};
    if (!recover_completion_receipts(receipt_paths))
        return 1;

    bool saw_task = false;
    int processed = 0;
    const QueuePaths& paths = receipt_paths;
    const auto read_task = [&](QueueItem& item) -> QueueReadStatus {
        std::string line;
        std::string read_error;
        size_t source_line = 0;
        const WorktodoReadResult read = ecm_worktodo_read_next_line(
            worktodo_path, worker, {cfg.worktodo_priority, cfg.worktodo_skip},
            WorktodoStage::Stage1, line, read_error, &source_line);
        if (read == WorktodoReadResult::Error) {
            ecm_ts_fprintf(stderr, "ERROR: %s\n", read_error.c_str());
            return QueueReadStatus::Error;
        }
        if (read == WorktodoReadResult::Empty) {
            if (!saw_task && legacy_handoff)
                legacy_prime95_for(opt);
            if (!saw_task && !legacy_handoff && cfg.handoff_mode == "prime95" &&
                !cfg.p95_worktodo_path.empty() && !cfg.p95_sync_dir.empty())
                prime95_receiver_config(); // Legacy pending and rejected-AID recovery.
            return QueueReadStatus::Empty;
        }
        saw_task = true;
        item.ticket = line;
        item.origin =
            worktodo_path + ":" + std::to_string(source_line) + " worker=" + std::to_string(worker);

        ecm_ts_fprintf(stdout, "START: %s\n", line.c_str());
        const auto input_error = [&](const std::string& error) {
            ecm_ts_fprintf(stderr, "INPUT[worktodo] %s:%zu worker=%d %s; value=\"%s\"\n",
                           worktodo_path.c_str(), source_line, worker, error.c_str(), line.c_str());
        };

        std::string error;
        if (ecm_prpcf::is_assignment(line)) {
            namespace fs = std::filesystem;
            using Clock = std::chrono::steady_clock;
            struct Lane {
                std::string ticket, summary;
                ecm_prpcf::Assignment task;
                unsigned current = 0;
                double elapsed = 0;
                ecm_stage1_gpu_progress::SpeedWindow speed{};
                bool started = false;
            };
            std::vector<Lane> lanes(1);
            lanes.front().ticket = line;
            if (!ecm_prpcf::parse_assignment(line, lanes.front().task, error)) {
                input_error(error);
                return QueueReadStatus::Error;
            }
            if (cfg.prp_cf_cache.empty() || cfg.prp_cf_output.empty())
                throw std::invalid_argument("PRP cache and output directories must be nonempty");
            const auto& output = paths.prp_output;
            const auto& cache = paths.prp_cache;
            const auto destination = fs::u8path(opt.persistence.submission_file);
            if (cfg.submission.empty() || destination.empty())
                throw std::invalid_argument("PRP requires a Stage1 submission file");
            for (const auto& path : {ini, worktodo_path, finished_path, logpath, stage2_pending,
                                     completion_receipt(paths), opt.persistence.results_file}) {
                if (!path.empty() && same_path(destination, fs::u8path(path)))
                    throw std::invalid_argument("PRP submission conflicts with another workflow file");
            }

            const auto cpu_task = [&](unsigned p) {
                return opt.execution.selection.target != ecm_stage1::ExecutionTarget::Gpu ||
                       p < ecm_stage1::prpll_short_carry_min_exponent;
            };
            const auto& ntt = opt.execution.ntt;
            const bool cpu = cpu_task(lanes.front().task.p);
            auto limit = ntt.pm1_batch_limit();
            const bool explicit_limit = ntt.max_batch_pm1 || cfg.config_keys.count("ntt_max_batch");
            if (cpu) limit = explicit_limit ? std::min(limit, std::max(1u, std::thread::hardware_concurrency())) : 1u;

            // A completed chain should not require any device plan to be usable.
            const auto cached = [&](unsigned p) {
                return fs::is_regular_file(cache / ecm_prpcf::directory(p) / ("X-" + std::to_string(p) + ".bin"));
            };
            std::vector<unsigned> exponents{lanes.front().task.p};
            if (limit > 1 && (cpu || !cached(exponents.front()))) {
                std::ifstream in(fs::u8path(worktodo_path));
                std::string raw;
                int section = 1;
                for (size_t n = 0; n < source_line && std::getline(in, raw); ++n)
                    ecm_queue::classify_line(raw, &section, nullptr);
                if (in && ecm_queue::worker_matches(section, worker) && ecm_queue::task_text(raw) == line) {
                    while (lanes.size() < limit && std::getline(in, raw)) {
                        const auto kind = ecm_queue::classify_line(raw, nullptr, nullptr);
                        if (kind == ecm_queue::LineKind::Comment) continue;
                        if (kind != ecm_queue::LineKind::Task) break;
                        Lane next;
                        next.ticket = ecm_queue::task_text(raw);
                        std::string detail;
                        if (!ecm_prpcf::is_assignment(next.ticket) ||
                            !ecm_prpcf::parse_assignment(next.ticket, next.task, detail)) break;
                        if (cfg.worktodo_priority.rank(ecm_queue::task_kind(next.ticket)) !=
                            cfg.worktodo_priority.rank(ecm_queue::task_kind(line))) break;
                        const unsigned p = next.task.p;
                        if (cpu_task(p) != cpu || (!cpu && cached(p)) ||
                            std::find(exponents.begin(), exponents.end(), p) != exponents.end()) break;
                        exponents.push_back(p);
                        lanes.push_back(std::move(next));
                    }
                }
                if (in.bad()) throw std::runtime_error("cannot read PRP queue prefix");
            }

            ecm_prpcf::GpuOptions gpu;
            gpu.device = opt.execution.device_index;
            gpu.type = cfg.ntt_type_pm1 == 71 || cfg.ntt_type_pm1 == 74 ? unsigned(cfg.ntt_type_pm1) : 0;
            // A small fixed length may belong to the worker's ECM/Goldilocks
            // jobs. Inherit only lengths explicitly targeting PRPLL.
            if (gpu.type || ntt.length > ecm_stage1::pm1_ntt_max_length)
                gpu.ntt.length = ntt.length;
            gpu.ntt.tune_file = ntt.tune_file;
            gpu.ntt.memory_mib = ntt.memory_mib;
            gpu.ntt.prpll_cache_dir = ntt.prpll_cache_dir;
            gpu.ntt.max_batch = ntt.max_batch;
            // Keep the inherited ceiling for measured batches. Only an
            // explicit cap enables a parallel fallback without measurements.
            gpu.ntt.max_batch_pm1 = explicit_limit ? limit : 0;
            gpu.ntt.batch_policy = ntt.batch_policy;
            gpu.ntt.batch_target_percent = ntt.batch_target_percent;
            gpu.timings = opt.execution.ntt_diagnostics;
#if ECM_HAS_CUDA_STAGE1 || defined(ECM_HAS_OPENCL_STAGE1_NTT)
            if (!cpu && lanes.size() > 1) {
                try { ecm_prpcf::select_gpu_batch(gpu, exponents); }
                catch (const std::exception& e) {
                    ecm_ts_fprintf(stderr, "PRP batch unavailable, trying head only: %s\n", e.what());
                    gpu.batch = 1;
                }
                lanes.resize(gpu.batch);
            }
#endif
            const auto count = lanes.size();
            const auto base = completion_receipt(paths);
            std::vector<ecm_prpcf::Options> jobs(count);
            std::vector<std::string> receipts(count, base);
            for (size_t i = 0; i < count; ++i) {
                const auto& task = lanes[i].task;
                auto& job = jobs[i];
                job.p = task.p;
                job.aid = task.aid;
                job.user = opt.identity.result_user;
                job.computer = opt.identity.result_computer;
                job.factors = task.factors;
                job.cpu = cpu;
                job.gpu = gpu;
                job.gpu.batch = unsigned(count);
                job.checkpoint_ms = opt.persistence.ckpt_ms;
                job.stopped = ecm_stage1_stop_requested;
                if (cfg.prp_cf_proof) {
                    job.power = ecm_prpcf::proof_power(job.p, cfg.prp_cf_power, true);
                    job.cert = cfg.prp_cf_cert;
                }
                job.cache = cache;
                job.out = output / ecm_prpcf::directory(job.p);
                if (count > 1) {
                    receipts[i] += ".prp-" + std::to_string(job.p);
                    if (conflicts_with_output(receipts[i]) || same_path(destination, fs::u8path(receipts[i])))
                        throw std::invalid_argument("PRP completion receipt conflicts with an output path");
                }
                for (const auto suffix : {".json", ".proof", ".cert"}) {
                    if (same_path(destination, job.out / ("M"+std::to_string(job.p)+suffix)))
                        throw std::invalid_argument("PRP submission conflicts with a local artifact");
                }
            }

            ecm_ts_fprintf(stdout, "prp_batch: batch=%zu available=%zu limit=%u\n", count, exponents.size(), limit);
            for (size_t i = 0; i < count; ++i)
                ecm_ts_fprintf(stdout, "iteration_lane: start lane=%zu batch=%zu p=%u kind=%s cf=%u\n",
                               i + 1, count, jobs[i].p, lanes[i].task.dc ? "prpdc" : "prp",
                               unsigned(!jobs[i].factors.empty()));
            std::mutex progress_lock;
            const auto start = Clock::now();
            const auto compute = [&](size_t index) -> std::optional<CompletedWorktodo> {
                auto& job = jobs[index];
                auto& lane = lanes[index];
                ecm_ts_fprintf(stdout, "PRP M%u base=3 type=%u proof=%u output=%s\n",
                               job.p, lane.task.residue_type, job.power, job.out.u8string().c_str());
                job.progress = [&](unsigned position) {
                    std::lock_guard<std::mutex> lock(progress_lock);
                    const double seconds = std::chrono::duration<double>(Clock::now()-start).count();
                    if (lane.started && position > lane.current)
                        lane.speed.add(position - lane.current, 1000. * (seconds - lane.elapsed));
                    lane.current = position;
                    lane.started = true;
                    lane.elapsed = seconds;
                    const double rate = 1000. * lane.speed.speed();
                    double throughput = 0;
                    for (size_t i = 0; i < count; ++i)
                        if (i == index || lanes[i].current < jobs[i].p)
                            throughput += 1000. * lanes[i].speed.speed();
                    const double eta = position == job.p ? 0. : rate > 0 ? (job.p-position)/rate : -1.;
                    ecm_ts_fprintf(stdout,"prp_progress: iter=%u/%u iter_per_s=%.3f elapsed=%.3f ETA=%.3f "
                        "batch=%zu p=%u lane=%zu throughput=%.3f s_per_curve=%.6f\n",
                        position, job.p, rate, seconds, eta, count, job.p, index+1, throughput,
                        throughput > 0 ? job.p/throughput : 0.);
                    std::fflush(stdout);
                    return true;
                };
                CompletedWorktodo done;
                if (ecm_prpcf::run(job, &lane.summary, &done.prp_json)) return {};
                done.prp_submission = fs::absolute(destination).u8string();
                done.ticket = lane.ticket;
                done.finished = finished_path;
                done.record = lane.ticket + " # PRP " + lane.summary;
                return done;
            };
            // Only this thread publishes results and advances the queue. A
            // failed lane cannot discard an already completed sibling.
            std::vector<std::future<std::optional<CompletedWorktodo>>> pending;
            for (size_t i = 0; i < count; ++i)
                pending.push_back(std::async(count == 1 ? std::launch::deferred : std::launch::async, compute, i));
            bool failed = false, queue_uncertain = false;
            for (size_t left = count; left;) {
                bool advanced = false;
                for (size_t i = 0; i < count; ++i) {
                    auto& future = pending[i];
                    if (!future.valid() || future.wait_for(std::chrono::milliseconds(0)) == std::future_status::timeout)
                        continue;
                    --left;
                    advanced = true;
                    ecm_ts_fprintf(stdout, "iteration_lane: end lane=%zu batch=%zu p=%u\n", i + 1, count, jobs[i].p);
                    {
                        std::lock_guard<std::mutex> lock(progress_lock);
                        lanes[i].current = jobs[i].p;
                    }
                    try {
                        auto done = future.get();
                        if (!done) { failed = true; continue; }
                        if (!ecm_worktodo_store_completion(receipts[i], *done, error)) throw std::runtime_error(error);
                        if (!finish_record(paths, receipts[i], nullptr, queue_uncertain) || queue_uncertain) {
                            failed = true;
                            continue;
                        }
                        ecm_ts_fprintf(stdout,"PRP M%u %s\n", jobs[i].p, lanes[i].summary.c_str());
                        ecm_ts_fprintf(stdout,"stage1_task_done: processed=%d\n", ++processed);
                    } catch (const std::exception& e) {
                        ecm_ts_fprintf(stderr,"PRP M%u failed: %s\n",jobs[i].p,e.what());
                        failed = true;
                    } catch (const char* message) {
                        ecm_ts_fprintf(stderr,"PRP M%u failed: %s\n",jobs[i].p,message);
                        failed = true;
                    }
                }
                if (!advanced) std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            return failed || ecm_stage1_stop_requested() ? QueueReadStatus::Error : QueueReadStatus::Completed;
        }
        if (ecm_is_pm1_line(line)) {
#if defined(ECM_STAGE1_DLL_PILOT)
#if ECM_HAS_CUDA_STAGE1 || defined(ECM_HAS_OPENCL_STAGE1_NTT)
            constexpr bool has_gpu_pm1 = true;
#else
            constexpr bool has_gpu_pm1 = false;
#endif
            const bool cpu_pm1_stage2 =
                cfg.handoff_mode_pm1 == "ecm-elf" &&
                (!has_gpu_pm1 || opt.execution.selection.target == ecm_stage1::ExecutionTarget::Cpu);
            if (cpu_pm1_stage2) {
                namespace fs = std::filesystem;
                const auto s2 = ecm_config::read_stage2(
                    ecm_config::cli_entries(parsed_config.lines, worker, true));
                const auto submission_file = s2.has_submission
                    ? s2.submission
                    : ecm_config::worker_file(s2.submission, worker);
                ecm_pm1_stage2::QueueTaskRequest req;
                req.raw_line = line;
                req.ini_dir = fs::u8path(ini_dir);
                req.saves_dir = fs::u8path(resolve_rel_local(ini_dir, s2.save_dir.empty() ? cfg.tmp_dir : s2.save_dir));
                req.sync_dir = cfg.p95_sync_dir.empty() ? fs::path{} : fs::u8path(resolve_rel_local(exe_dir, cfg.p95_sync_dir));
                req.worktodo = fs::u8path(worktodo_path);
                req.finished = fs::u8path(finished_path);
                req.submission = fs::u8path(ini_dir) / fs::u8path(submission_file);
                req.worker = worker;
                req.threads = static_cast<unsigned>(s2.cpu_threads ? s2.cpu_threads : 1);
                req.memory_mib = s2.cpu_memory_mib ? s2.cpu_memory_mib : 4096;
                req.b2_ratio = s2.b2_ratio ? s2.b2_ratio : paths.pm1_ratio;
                req.checkpoint_seconds = opt.persistence.ckpt_ms
                    ? std::max<uint32_t>(1, static_cast<uint32_t>(opt.persistence.ckpt_ms / 1000))
                    : 600u;
                req.prp_cf_auto = cfg.prp_cf_auto;
                req.user = cfg.result_user;
                req.computer = cfg.result_computer;
                req.stop = []() -> int { return ecm_stage1_stop_requested() ? 1 : 0; };
                const auto status = ecm_pm1_stage2::run_pm1_queue_task(req);
                if (status == ecm_pm1_stage2::QueueTaskStatus::Completed) {
                    ecm_ts_fprintf(stdout, "stage1_task_done: processed=%d\n", ++processed);
                    return QueueReadStatus::Completed;
                }
                if (status == ecm_pm1_stage2::QueueTaskStatus::Invalid)
                    return QueueReadStatus::MarkError;
                return QueueReadStatus::Error;
            }
#endif
#if ECM_HAS_CUDA_STAGE1 || defined(ECM_HAS_OPENCL_STAGE1_NTT)
            Pm1Task task;
            if (!ecm_parse_pm1_line(line, task, error)) {
                input_error(error);
                return QueueReadStatus::MarkError;
            }
            namespace fs = std::filesystem;
            auto options = opt;
            if (task.p > ecm_stage1::pm1_ntt_max_exponent && !cfg.config_keys.count("ntt_type_pm1"))
                options.execution.ntt.type_pm1 = 71;
            auto prefix_ntt = options.execution.ntt;
            if (prefix_ntt.pm1_stage_group_batch) {
                const unsigned lim = prefix_ntt.pm1_batch_limit();
                if (lim > 1) {
                    const unsigned lookahead = std::min(std::max(lim * 4u, lim), 256u);
                    if (prefix_ntt.max_batch_pm1)
                        prefix_ntt.max_batch_pm1 = lookahead;
                    else
                        prefix_ntt.max_batch = std::max(prefix_ntt.max_batch, lookahead);
                }
            }
            auto tasks = ecm_pm1::batch_prefix(worktodo_path, source_line, std::move(task), prefix_ntt);
            if (options.execution.ntt.pm1_stage_group_batch && tasks.size() > 1 &&
                options.execution.ntt.pm1_stage0_max_b1 > 0) {
                const uint64_t stage0_cap = options.execution.ntt.pm1_stage0_max_b1;
                const auto receiver = fs::u8path(resolve_rel_local(exe_dir, cfg.p95_worktodo_path));
                const auto save_dir_base = !cfg.p95_sync_dir.empty()
                                               ? fs::u8path(resolve_rel_local(exe_dir, cfg.p95_sync_dir))
                                               : fs::path{};
                const auto starts_in_stage1 = [&](const Pm1Task& item) -> bool {
                    if (item.b1 <= stage0_cap)
                        return false;
                    const auto root = fs::u8path(ini_dir) / "pm1" /
                                      ("M" + std::to_string(item.p) + "-B1-" + std::to_string(item.b1));
                    std::error_code ec;
                    if (fs::exists(root / "extension.progress", ec))
                        return true;
                    const auto save_dir = !save_dir_base.empty()
                                              ? save_dir_base
                                              : (receiver.empty() ? root : receiver.parent_path());
                    const auto name = ecm_pm1::prime95_name(item.p);
                    if (const auto saved = ecm_pm1::load_prime95(save_dir / name, item.p)) {
                        if (saved->b1 >= stage0_cap)
                            return true;
                    }
                    if (save_dir != root) {
                        if (const auto saved = ecm_pm1::load_prime95(root / name, item.p)) {
                            if (saved->b1 >= stage0_cap)
                                return true;
                        }
                    }
                    const auto pm1_dir = fs::u8path(ini_dir) / "pm1";
                    const auto prefix = "M" + std::to_string(item.p) + "-B1-";
                    if (fs::exists(pm1_dir, ec)) {
                        for (const auto& entry : fs::directory_iterator(pm1_dir, ec)) {
                            if (!entry.is_directory(ec))
                                continue;
                            const auto fname = entry.path().filename().u8string();
                            if (fname.rfind(prefix, 0) != 0)
                                continue;
                            if (const auto saved = ecm_pm1::load_prime95(entry.path() / name, item.p)) {
                                if (saved->b1 >= stage0_cap)
                                    return true;
                            }
                        }
                    }
                    return false;
                };
                const bool first_s1 = starts_in_stage1(tasks.front());
                std::stable_partition(tasks.begin() + 1, tasks.end(),
                                      [&](const Pm1Task& item) { return starts_in_stage1(item) == first_s1; });
            }
            std::vector<unsigned> exponents;
            for (const auto& lane : tasks) exponents.push_back(lane.p);
#if ECM_HAS_CUDA_STAGE1
            auto plan = ecm_mersenne_ntt::select_pm1_batch(opt.execution.device_index, exponents, options.execution.ntt,
                                                           !cfg.config_keys.count("ntt_type_pm1"));
#else
            auto plan = ecm_opencl_stage1::select_opencl_pm1_batch(options, exponents, tasks.front().b1,
                                                                  !cfg.config_keys.count("ntt_type_pm1"));
#endif
            const auto initial = std::min(plan.batch, plan.available);
            tasks.resize(plan.batch);
            options.execution.ntt = plan.ntt;
            options.execution.ntt.max_batch = plan.batch;
            const auto effective_b2 = [&](const Pm1Task& lane) {
                return pm1_effective_b2(lane, paths.pm1_ratio);
            };
            const auto target = plan.ntt.batch_policy.mode == ecm_stage1::NttBatchPolicy::Target
                ? " target=" + std::to_string(plan.ntt.batch_target_percent) + "%" : std::string{};
            ecm_ts_fprintf(stdout,"pm1_stage1_batch: length=%u batch=%u available=%u%s B2=%llu%s\n",
                           plan.ntt.length,plan.batch,plan.available,target.c_str(),
                           (unsigned long long)effective_b2(tasks.front()),plan.selection.c_str());
            ecm_pm1::BatchProgress progress(tasks.size());
            std::vector<std::string> prp_hits(tasks.size());
            std::vector<std::string> ecm_pm1_handoff_lines(tasks.size());
            std::vector<std::string> ecm_pm1_save_paths(tasks.size());
            std::string ecm_pm1_dest_queue = worktodo_path;
            int ecm_pm1_dest_worker = 0;
            if (cfg.handoff_mode_pm1 == "ecm-elf") {
                if (local_route_is_external()) {
                    const auto* target_cfg = stage2_receiver_config(true);
                    if (target_cfg && !target_cfg->worktodo.empty()) {
                        ecm_pm1_dest_queue = target_cfg->worktodo;
                        for (int candidate : target_cfg->workers) {
                            if (!same_path(ecm_pm1_dest_queue, worktodo_path) || candidate != worker) {
                                ecm_pm1_dest_worker = candidate;
                                break;
                            }
                        }
                        if (!ecm_pm1_dest_worker &&
                            (!same_path(ecm_pm1_dest_queue, worktodo_path) || target_cfg->worker != worker))
                            ecm_pm1_dest_worker = target_cfg->worker;
                    }
                }
                if (!ecm_pm1_dest_worker && same_path(ecm_pm1_dest_queue, worktodo_path)) {
                    const int total_workers = ecm_config::configured_workflow_worker_count(parsed_config.lines, ini);
                    for (int candidate = 1; candidate <= total_workers; ++candidate) {
                        if (candidate == worker) continue;
                        try {
                            const auto cand_s2 = ecm_config::read_stage2(ecm_config::selected_entries(
                                parsed_config.lines, candidate, {"worktodo", "skip", "stage2_execution_device"}, ini));
                            if (cand_s2.worktodo_skip != 2 &&
                                same_path(worktodo_path, resolve_rel_local(ini_dir, cand_s2.worktodo))) {
                                ecm_pm1_dest_worker = candidate;
                                if (cand_s2.execution_device == "cpu") break;
                            }
                        } catch (const std::exception&) {}
                    }
                }
            }
            const auto compute = [&](size_t lane, uint64_t b2) -> std::optional<CompletedWorktodo> {
                const auto& task=tasks[lane];
                ecm_pm1_handoff_lines[lane].clear();
                ecm_pm1_save_paths[lane].clear();
                const auto root = fs::u8path(ini_dir) / "pm1" /
                    ("M" + std::to_string(task.p) + "-B1-" + std::to_string(task.b1));
                const auto receiver = fs::u8path(resolve_rel_local(exe_dir, cfg.p95_worktodo_path));
                const auto save_dir = !cfg.p95_sync_dir.empty()
                    ? fs::u8path(resolve_rel_local(exe_dir, cfg.p95_sync_dir))
                    : receiver.empty() ? root : receiver.parent_path();
                auto add = receiver.empty() ? save_dir / "worktodo.txt" : receiver;
                add.replace_extension(".add");
                const auto save = save_dir / ecm_pm1::prime95_name(task.p);
                for (const auto& endpoint : {save, root / save.filename()}) {
                    if (conflicts_with_output(endpoint.u8string()) || same_path(endpoint.u8string(), worktodo_path) ||
                        same_path(endpoint.u8string(), receiver.u8string()))
                        throw std::runtime_error("Prime95 save conflicts with an input or output path");
                }
                const auto outcome = ecm_pm1::run(task, b2, options, root, save_dir,progress,lane);
                if (!outcome.completed)
                    return {};
                prp_hits[lane] = outcome.whole_target ? std::string{} : outcome.factor;
                CompletedWorktodo done;
                done.ticket = task.raw_line;
                done.finished = finished_path;
                done.record = task.raw_line + " # P-1 Stage1 " + (outcome.whole_target ? "gcd=target" :
                    outcome.factor.empty() ? std::string("no factor") : "factor=" + outcome.factor);
                if (cfg.handoff_mode_pm1 == "prime95" && (outcome.factor.empty() || after_factored)) {
                    if (!receiver.empty() && (!receiver.has_extension() || same_path(receiver.u8string(), add.u8string())))
                        throw std::runtime_error("Prime95 receiver needs a queue filename distinct from .add");
                    for (const auto& path : {receiver, add}) {
                        if (!path.empty() && (conflicts_with_output(path.u8string()) ||
                                              same_path(path.u8string(), worktodo_path)))
                            throw std::runtime_error("Pminus1 handoff conflicts with an input or output path");
                    }
                    done.pm1_add_file = add.u8string();
                    done.pm1_line = pm1_handoff_line(task, b2);
                    done.pm1_save_path = save.u8string();
                    done.pm1_save_hash = outcome.save_hash;
                } else if (cfg.handoff_mode_pm1 == "ecm-elf" && (outcome.factor.empty() || after_factored)) {
                    ecm_pm1_handoff_lines[lane] = pm1_handoff_line(task, b2);
                    ecm_pm1_save_paths[lane] = save.u8string();
                }
                return done;
            };
            std::vector<std::future<std::optional<CompletedWorktodo>>> pending(tasks.size());
            std::vector<size_t> admitted(tasks.size());
            std::vector<uint64_t> bounds(tasks.size());
            size_t running=0, serial=0, focused=0;
            const auto prepare_lane = [&](size_t lane) {
                bounds[lane]=effective_b2(tasks[lane]);
                progress.admit(lane, tasks[lane].p);
                admitted[lane]=++serial;
                ++running;
            };
            const auto announce_pool = [&] {
                size_t head=0, first=0;
                for (size_t lane=0;lane<admitted.size();++lane)
                    if (admitted[lane] && (!first || admitted[lane]<first)) {
                        first=admitted[lane];
                        head=lane;
                    }
                progress.pool(running,head,first && first!=focused ? &tasks[head] : nullptr,bounds[head]);
                focused=first;
            };
            const auto start_lane = [&](size_t lane) {
                pending[lane]=std::async(tasks.size()==1 ? std::launch::deferred : std::launch::async,
                                         compute,lane,bounds[lane]);
            };
            for (size_t lane=0;lane<initial;++lane) prepare_lane(lane);
            announce_pool();
            for (size_t lane=0;lane<initial;++lane) start_lane(lane);
            const auto base = completion_receipt(paths);
            bool failed = false, queue_uncertain = false, refill_blocked = false;
            const auto complete_lane = [&](size_t lane) {
                auto done = pending[lane].get();
                if (!done) {
                    failed = true;
                    return;
                }
                const auto receipt = tasks.size() == 1 ? base : base + ".pm1-" + std::to_string(tasks[lane].p);
                if (tasks.size() > 1 && conflicts_with_output(receipt))
                    throw std::runtime_error("P-1 completion receipt conflicts with an output path");
                if (cfg.prp_cf_auto && !prp_hits[lane].empty() &&
                    !ecm_queue_prpcf(worktodo_path,finished_path,worker,tasks[lane].p,
                                      tasks[lane].factors,{prp_hits[lane]},error))
                    throw std::runtime_error("PRP-CF queue: "+error);
                if (!ecm_worktodo_store_completion(receipt, *done, error)) throw std::runtime_error(error);
                bool superseded = false, removed = false;
                if (!finish_record(paths, receipt, &superseded, queue_uncertain, &removed)) {
                    failed = true;
                    return;
                }
                if (superseded || queue_uncertain) {
                    refill_blocked = true;
                    return;
                }
                bool handed_off_ecm = false;
                if (!ecm_pm1_handoff_lines[lane].empty()) {
                    if (ecm_pm1_dest_worker > 0) {
                        std::string append_err;
                        if (!ecm_worktodo_append_unique(ecm_pm1_dest_queue, finished_path, ecm_pm1_dest_worker,
                                                        ecm_pm1_handoff_lines[lane], append_err))
                            throw std::runtime_error("Pminus1 ECM-ELF Stage2 handoff failed: " + append_err);
                        handed_off_ecm = true;
                        ecm_ts_fprintf(stdout, "P-1 Stage1 handoff M%u -> ECM-ELF Worker #%d (%s): %s\n",
                                       tasks[lane].p, ecm_pm1_dest_worker, ecm_pm1_dest_queue.c_str(),
                                       ecm_pm1_handoff_lines[lane].c_str());
                    } else {
                        ecm_ts_fprintf(stdout, "P-1 Stage1 handoff M%u: save written to %s (configure a CPU Stage2 worker or handoff_workers to auto-enqueue Pminus1=)\n",
                                       tasks[lane].p, ecm_pm1_save_paths[lane].c_str());
                    }
                }
                if (!removed)
                    ecm_ts_fprintf(stdout,"P-1 Stage1 handoff M%u B1=%llu %s\n",tasks[lane].p,
                                   (unsigned long long)tasks[lane].b1,
                                   handed_off_ecm ? "handed off to ECM-ELF" :
                                   done->pm1_line.empty() ? "save only" : "published to Prime95");
                ecm_ts_fprintf(stdout,"stage1_task_done: processed=%d\n",++processed);
            };
            using Clock = std::chrono::steady_clock;
            using FileStamp = std::pair<fs::file_time_type,uintmax_t>;
            const auto queue_file=fs::u8path(worktodo_path);
            auto inspect_at=Clock::now();
            auto scan_at=inspect_at;
            std::optional<FileStamp> last_stamp;
            const auto should_refill = [&](bool completed) {
                const auto now=Clock::now();
                if (!completed && now<inspect_at) return false;
                inspect_at=now+std::chrono::seconds(1);
                const bool periodic=now>=scan_at;
                if (periodic) scan_at=now+std::chrono::minutes(5);
                std::optional<FileStamp> stamp;
                std::error_code error;
                const auto modified=fs::last_write_time(queue_file,error);
                if (!error) {
                    const auto size=fs::file_size(queue_file,error);
                    if (!error) stamp=std::make_pair(modified,size);
                }
                if (!completed && !periodic && stamp==last_stamp) return false;
                last_stamp=stamp;
                return true;
            };
            while (running) {
                bool changed=false;
                for (size_t lane = 0; lane < pending.size(); ++lane) {
                    auto& future = pending[lane];
                    if (!future.valid() || future.wait_for(std::chrono::seconds(0)) == std::future_status::timeout)
                        continue;
                    try {
                        complete_lane(lane);
                    } catch (const std::exception& e) {
                        failed = true;
                        ecm_ts_fprintf(stderr, "FATAL: P-1 M%u: %s\n", tasks[lane].p, e.what());
                    }
                    admitted[lane]=0;
                    progress.retire(lane);
                    --running;
                    changed=true;
                }
                if (changed) announce_pool();
                if (running && running<tasks.size() && !failed && !refill_blocked && !queue_uncertain &&
                    !ecm_stage1_stop_requested() && should_refill(changed)) {
                    std::vector<const Pm1Task*> active;
                    for (size_t lane=0;lane<tasks.size();++lane)
                        if (admitted[lane]) active.push_back(&tasks[lane]);
                    try {
                        auto refill=ecm_pm1::refill_prefix(worktodo_path,worker,
                            {cfg.worktodo_priority,cfg.worktodo_skip},active,tasks.size()-running,plan.accepts);
                        size_t lane=0;
                        for (auto& next:refill) {
                            if (ecm_stage1_stop_requested()) break;
                            while (admitted[lane]) ++lane;
                            tasks[lane]=std::move(next);
                            prepare_lane(lane);
                            try { start_lane(lane); }
                            catch (...) {
                                admitted[lane]=0;
                                progress.retire(lane);
                                --running;
                                throw;
                            }
                            changed=true;
                            ecm_ts_fprintf(stdout,"P-1 Stage1 refill M%u B1=%llu lane=%zu active=%zu/%u\n",
                                           tasks[lane].p,(unsigned long long)tasks[lane].b1,lane+1,running,plan.batch);
                        }
                        if (!refill.empty()) announce_pool();
                    } catch (const std::exception& e) {
                        failed=true;
                        ecm_ts_fprintf(stderr,"FATAL: P-1 refill: %s\n",e.what());
                        announce_pool();
                    }
                }
                if (running && !changed) std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            return failed ? QueueReadStatus::Error : QueueReadStatus::Completed;
#else
            input_error("Pminus1 requires ecm_cuda (or set handoff_mode_pm1 = \"ecm-elf\" on a CPU worker to continue Stage2 from existing Stage1 saves); worktodo retained");
            return QueueReadStatus::Error;
#endif
        }
        const auto normalized = normalize_worktodo(line, opt, exe_dir, item, error);
        if (normalized != WorktodoNormalization::Ready) {
            input_error(error);
            if (normalized == WorktodoNormalization::InvalidTask)
                return QueueReadStatus::MarkError;
            ecm_ts_fprintf(stderr, "FATAL: current Stage1 configuration cannot run the selected task; worktodo retained\n");
            return QueueReadStatus::Error;
        }
        reserve_checkpoint(item, paths);
        if (shared_output && (same_path(logpath, item.input.save_file) ||
                              same_path(finished_path, item.input.save_file))) {
            input_error("Stage1 save conflicts with the shared log or finished file");
            return QueueReadStatus::Error;
        }
        // Resolve delivery only after the actual typed construction.
        const bool local_stage2_supported = item.input.options.execution.selection.target !=
                                           ecm_stage1::ExecutionTarget::Npu;
        if (legacy_handoff) {
            item.p95 = legacy_prime95_for(item.input.options);
            if (legacy_auto_routed ||
                (!cfg.auto_stage2 && cfg.edwards_stage2_transfer &&
                 item.input.options.execution.selection.curve == CurveModel::Edwards))
                item.stage2 = &stage2cfg;
            else if (cfg.auto_stage2 && local_stage2_supported)
                item.auto_stage2_line = item.stage2_line;
            item.partial_handoff = cfg.handoff_partial && !item.p95 &&
                                   (item.stage2 || !item.auto_stage2_line.empty());
        } else {
            bool use_local = local_stage2_supported && cfg.handoff_mode == "ecm-elf";
            if (cfg.handoff_mode == "prime95") {
                if (const char* reason = prime95_unsupported(item.input)) {
                    use_local = can_fallback && local_stage2_supported;
                    ecm_ts_fprintf(stdout, "Stage2 handoff: %s; %s\n", reason,
                                   use_local ? "routing to the ECM-ELF Stage2 queue" : "retaining Stage1 save");
                } else {
                    item.p95 = prime95_receiver_config();
                }
            }
            if (use_local) {
                item.partial_handoff = cfg.handoff_partial;
                if (local_route_is_external())
                    item.stage2 = stage2_receiver_config(true);
                else {
                    item.auto_stage2_line = item.stage2_line;
                    item.append_stage2 = true;
                }
            }
            if (item.stage2 && same_path(item.stage2->worktodo, item.input.save_file))
                throw std::runtime_error("Stage2 receiver queue conflicts with the Stage1 save");
            if (item.p95) {
                const auto target = p95_join_path(item.p95->sync_dir,
                    std::filesystem::path(item.input.save_file).filename().string());
                const auto add = p95_transfer_add_path(item.p95->worktodo_path);
                if (conflicts_with_output(target) || same_path(target, worktodo_path) ||
                    same_path(target, item.p95->worktodo_path) ||
                    same_path(target, add) || same_path(item.input.save_file, add) ||
                    same_path(item.input.save_file, item.p95->worktodo_path))
                    throw std::runtime_error("Prime95 save destination conflicts with a queue or Stage1 output");
            }
        }
        if (!local_stage2_supported && ((legacy_handoff && cfg.auto_stage2) || cfg.handoff_mode == "ecm-elf"))
            ecm_ts_fprintf(stdout, "Stage2 handoff: ECM-ELF Stage2 requires PARAM0 for Montgomery; retaining XDNA PARAM3 save\n");
        item.after_factored = after_factored;
        item.marker = current_epoch_seconds();
        if (item.save_assignment) {
            const auto& legacy = item.input.options.persistence.legacy_save_source;
            const auto& save = item.input.save_file;
            const auto source =
                ((!std::filesystem::exists(save) || std::filesystem::file_size(save) == 0) &&
                 !legacy.empty() && std::filesystem::exists(legacy))
                    ? legacy
                    : save;
            const auto baseline = ecm_save::record_count(source);
            std::string repaired;
            if (!ecm_rewrite_stage2_range(line, baseline, item.input.curves, repaired, error))
                throw std::runtime_error(error);
            if (repaired != line) {
                if (!ecm_worktodo_advance(worktodo_path, worker, line, WorktodoAction::Replace,
                                          repaired))
                    throw std::runtime_error("task row changed before claim");
                item.ticket = repaired;
            }
            if (!ecm_rewrite_stage2_range(item.published_line, baseline, item.input.curves,
                                          repaired, error))
                throw std::runtime_error(error);
            item.published_line = repaired;
        }
        if (item.sigma_conflict) throw std::runtime_error("batch checkpoint sigma differs from requested sigma");
        return QueueReadStatus::Ready;
    };
    for (;;) {
        if (ecm_stage1_stop_requested())
            return 1;
        QueueItem item;
        QueueReadStatus read;
        try {
            read = read_task(item);
        } catch (const std::exception& e) {
            ecm_ts_fprintf(stderr, "FATAL: %s; worktodo retained\n", e.what());
            return 1;
        }
        if (read == QueueReadStatus::Error)
            return 1;
        if (read == QueueReadStatus::Empty)
            break;
        if (read == QueueReadStatus::Completed) {
            continue;
        }
        if (read == QueueReadStatus::MarkError) {
            if (!ecm_worktodo_advance(worktodo_path, worker, item.ticket,
                                      WorktodoAction::MarkError))
                return 1;
            continue;
        }
        if (!run_one(paths, item, &processed))
            return 1;
    }
    report_unassigned(paths, opt.persistence.tmp_dir);
    ecm_ts_fprintf(stdout, "===== queue done, %d task(s) processed =====\n", processed);
    return 0;
}
} // namespace ecm_stage1_app
