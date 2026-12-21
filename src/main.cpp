#include "application/cli/stages.h"
#if defined(ECM_STAGE1_DLL_PILOT)
#include "application/cli/backend_module.h"
#endif
#if defined(ECM_STAGE1_MODULE_WORKER)
#include "ecm/platform/fingerprint.h"
#include "ecm/platform/windows_image.h"
#include "ecm/stage1/module_abi.h"
#if !defined(ECM_HAS_CUDA_STAGE1)
#include "opencl/runtime/cgbn_opencl.h"
#endif
#endif
#include "ecm/platform/gpu_worker.h"
#include "common/group_order/backends.h"
#include "ecm/io/results.h"
#include "ecm/io/save.h"
#include "ecm/platform/log_file.h"
#include "io/cli.h"
#include "io/prp_assignment.h"
#include "ecm/stage1/prpll_length.h"
#include "common/prpcf/prpcf.h"
#include "io/files.h"
#include "io/normalize.h"
#include "platform/cpu_affinity.h"
#include "cpu/gwnum/gwnum_fft_tune.h"
#include "cpu/stage2/polymult_tune.h"
#include "cpu/gwnum/stage1_tune.h"
#include "sync/backup.h"
#include "sync/p95.h"
using ecm_stage1_app::get_exe_dir_local;
using ecm_stage1_app::normalize_path_local;
using ecm_stage1_app::resolve_rel_local;
using ecm_stage1_app::stage1_result_settings;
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
#include <mutex>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <io.h>
#include <windows.h>
#define access _access
#else
#include <unistd.h>
#endif

#include <gmp.h>

#include "ecm/application/configuration/runtime.h"
#include "ecm/stage1/selection.h"
#include "ecm/stage1/progress.h"
#include "ecm/platform/logging.h"
#include "ecm/platform/program_version.h"
#include "ecm/stage1/gpu_backend.h" /* GPU backend seam (OpenCL or CUDA glue) */
#include "common/stage1/execution.h"
#include "cpu/stage1/cpu_runtime.h"
#include "common/stage1/sigma.h"
#include "io/config.h"
#include "io/stage1_checkpoint.h"
#include "io/stage2_handoff.h"
#include "io/worktodo.h"
#include "sync/p95.h" /* finished task -> Prime95 worktodo.add (D4/§13) */
#include "sync/stage2.h"
#ifndef ECM_BUILD_ID
#define ECM_BUILD_ID "development"
#endif
#ifndef ECM_HAS_CUDA_STAGE1
#define ECM_HAS_CUDA_STAGE1 0
#endif
#if ECM_HAS_CUDA_STAGE1
#include "cuda/stage1/ntt/tune.h"
#endif
#if ECM_HAS_CUDA_STAGE1 || defined(ECM_HAS_OPENCL_STAGE1_NTT)
#include "cuda/stage1/pm1_workflow.h"
#include "io/pm1_saves.h"
#endif
#if defined(ECM_HAS_OPENCL_STAGE1_NTT)
#include "opencl/stage1/ntt/pm1.h"
#include "opencl/stage1/ntt/tune.h"
#include "opencl/stage1/montgomery/tune.h"
#endif
// Application assembly still selects the CPU default NAF window.
#include "cpu/stage1/edwards/ecm_edwards_cpu.h"

#include "common/stage1/execution.h"
using ecm_save::prefixed_name;
using ecm_stage1::save_naming;

using ecm_stage1::FailureSource;
using ecm_stage1::run_stage1_task;
using ecm_stage1::Stage1Options;
using ecm_stage1::TaskStatus;

#include "io/files.h"
#include "io/stage1_checkpoint.h"

static void trim(std::string& s) {
    while (!s.empty() && isspace((unsigned char)s.back()))
        s.pop_back();
    while (!s.empty() && isspace((unsigned char)s.front()))
        s.erase(s.begin());
}

static const std::string& stage1_build_identity() {
#if defined(ECM_STAGE1_MODULE_WORKER)
    static const int anchor = 0;
#if ECM_HAS_CUDA_STAGE1
    constexpr const char* prefix = "cuda-dll.";
#else
    constexpr const char* prefix = "ocl-dll.";
#endif
    static const auto identity = prefix + ecm_stage2::sha256_file(ecm_platform::windows_image_path(&anchor));
#else
    static const std::string identity = [] {
        std::ifstream in(std::filesystem::path(get_exe_dir_local()) /
                         "ecm_stage1_build_identity.txt");
        std::string value;
        std::getline(in, value);
        return value.size() <= 128 && !value.empty() &&
                       value.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyz.-") ==
                           value.npos
                   ? value
                   : std::string(ECM_BUILD_ID);
    }();
#endif
    return identity;
}

// Selection is application composition; task invokes the selected entry directly.
static ecm_stage1::TaskDependencies stage1_tasks(const Stage1Options& options) {
    return {ecm_stage1::select_stage1_entry(options.execution.selection), stage1_build_identity,
            edwards_get_naf_w, ecm_stage1::defer_gpu_checkpoint_validation,
            ecm_cpu_stage1::freeze_cpu_implementation_policy};
}

// Rebuild the original N expression for the save-file N= field.

/* A value for the machine-readable `p95_add:` notice lines. The GUI parses them, so a
   free-text reason (or a path with spaces) is quoted; the only escape is `\"` for a quote
   that belongs to the text, plus newlines become spaces -- so a Windows path stays
   readable in the log pane. A value must never end with a lone backslash (it would make
   the closing quote ambiguous), hence the final doubling. Documented in
   src/gui/log_parse.{h,cpp}, which unescapes exactly this way. */
/* Directory part / join for the Prime95 paths. The driver has its own resolve helper for
   ini values, but these two are about Prime95's own directory (prime.log, results.txt). */

/* ── D4: --gpu-info ───────────────────────────────────────────────────────────────
   Reports what the linked backend would do, as machine-readable `key=value` text:

     gpu_info=1               (or gpu_info=not_applicable on the OpenCL build)
     backend=<name>  device=<i>  name=<gpu>  sm_count=<n>  cc=<major>.<minor>
     curve_model=<mont|ed>  gpu_param=<0|2|3|-1>  fold=<0|1>
     carry_bits=<n>  picked=<0|1>  tier_count=<n>
     ini=<path|->  worker=<n>
     tier bits=<n> tpb=<n> tpi=<n> ipb=<n> blocks_per_sm=<n> blocks_min=<n>
          curves_min=<n> blocks_wave=<n> curves_wave=<n>
          [fold_blocks_min=<n> fold_curves_min=<n>]

   The leading `tier` token (the only token without an '=') is what marks a tier line,
   and `curves_wave` is the number the run path itself names when it suggests a
   `gpucurves` that keeps whole waves: blocks_per_sm * sm_count * (tpb / tpi).

   Zero side effects: no kernel launch, no checkpoint, no log file, no ini creation --
   it is safe to ask while another worker is computing. Exit code 0 for the
   "not applicable" answer too (asking is not an error); 1 only for a real failure
   (unknown -d, --bits too large for any tier, bad --gpu-param). */
static int print_gpu_info(const char* ini_used, int worker, int device_index, int gpu_param,
                          bool edwards, uint32_t want_bits) {
    ecm_backend_gpu_info info;
    const char* err = nullptr;
    const int rc =
        ecm_backend_query_gpu(device_index, gpu_param, edwards ? 1 : 0, want_bits, &info, &err);

    if (rc == ECM_BACKEND_QUERY_NOT_APPLICABLE) {
        fprintf(stdout, "gpu_info=not_applicable\nbackend=%s\nreason=%s\n", ecm_backend_name(),
                (err != nullptr) ? err : "not applicable");
        fflush(stdout);
        return 0;
    }
    if (rc != ECM_BACKEND_QUERY_OK) {
        fprintf(stderr, "gpu_info=error\ngpu_info_error=%s\n",
                (err != nullptr) ? err : "unknown error");
        fflush(stderr);
        return 1;
    }

    fprintf(stdout, "gpu_info=1\n");
    fprintf(stdout, "backend=%s\n", ecm_backend_name());
    fprintf(stdout, "device=%d\n", info.device_index);
    fprintf(stdout, "name=%s\n", info.name);
    fprintf(stdout, "sm_count=%d\n", info.sm_count);
    fprintf(stdout, "cc=%d.%d\n", info.cc_major, info.cc_minor);
    fprintf(stdout, "curve_model=%s\n", info.edwards ? "ed" : "mont");
    fprintf(stdout, "gpu_param=%d\n", info.gpu_param);
    fprintf(stdout, "fold=%d\n", info.fold);
    fprintf(stdout, "carry_bits=%u\n", info.carry_bits);
    fprintf(stdout, "picked=%d\n", info.picked);
    fprintf(stdout, "tier_count=%d\n", info.tier_count);
    fprintf(stdout, "ini=%s\n", (ini_used != nullptr && ini_used[0] != '\0') ? ini_used : "-");
    fprintf(stdout, "worker=%d\n", worker);

    for (int i = 0; i < info.tier_count; ++i) {
        const ecm_backend_tier& t = info.tiers[i];
        fprintf(stdout,
                "tier bits=%u tpb=%u tpi=%u ipb=%u blocks_per_sm=%u blocks_min=%u "
                "curves_min=%llu blocks_wave=%u curves_wave=%llu",
                t.bits, t.tpb, t.tpi, t.ipb, t.blocks_per_sm, t.blocks_min,
                (unsigned long long)t.curves_min, t.blocks_wave, (unsigned long long)t.curves_wave);
        if (info.fold != 0) {
            fprintf(stdout, " fold_blocks_min=%u fold_curves_min=%llu", t.fold_blocks_min,
                    (unsigned long long)t.fold_curves_min);
        }
        fprintf(stdout, "\n");
    }
    fflush(stdout);
    return 0;
}

#include "ecm/platform/cuda_loading.h"

static void print_parts(const std::vector<ecm_group_order::PrimePower>&parts,double bound=-1) {
    std::cout<<"[ ";bool first=true;
    for(const auto &part:parts){
        if(bound>=0 && mpz_cmp_d(part.prime.v,bound)>0)continue;
        if(!first)std::cout<<", ";first=false;
        std::cout<<'<'<<part.prime.str()<<", "<<part.exponent<<'>';
    }
    std::cout<<" ]";
}
static void print_group_order_factor(const ecm_stage1::TaskResult &result,uint32_t i,int param,
                              ecm_diagnostics::Session &session,double B1,uint32_t multiplier,ecm_group_order::Family family) {
    try {
        ecm_group_order::CurveRequest request;
        mpz_set(request.prime.v,result.factor(i));request.family=family;
        request.parameter=family==ecm_group_order::Family::Montgomery?param:-1;
        request.sigma=result.has_sigmas()?result.sigma(i):uint64_t(result.first_sigma())+i;
        auto diagnosis=session.group(request);const auto &value=diagnosis.value;
        std::cout<<"  go_status["<<i<<"]: backend="<<diagnosis.backend<<" status="<<ecm_group_order::name(value.status)
            <<" all_proven="<<(value.all_proven?1:0)<<" reason="<<ecm_diagnostics::quote(value.reason)
            <<" pari_failure="<<ecm_diagnostics::quote(diagnosis.pari_failure)<<" gp_failure="<<ecm_diagnostics::quote(diagnosis.gp_failure)<<'\n';
        if(value.group_order_computed){
            std::cout<<"  go["<<i<<"]="<<value.group_order.str()<<'\n';
            std::cout<<"  go_factor["<<i<<"]=";print_parts(value.multiple_factorization.factors,B1);std::cout<<'\n';
            if(value.multiple_factorization.status==ecm_group_order::Status::Complete)
            {
                const auto bounds=ecm_group_order::group_bounds(value.multiple_factorization.factors);
                std::cout<<"  go_min_bounds["<<i<<"]: param="<<request.parameter
                    <<" largest_prime="<<bounds.prime.str()<<" min_b1_stage1="<<bounds.stage1.str()
                    <<" min_b1_stage2="<<bounds.stage2_b1.str()<<" min_b2_stage2="<<bounds.prime.str()
                    <<" largest_exponent="<<bounds.exponent<<'\n';
            }
        }
        if(value.status==ecm_group_order::Status::Complete && value.point_minimality_checked){
            std::cout<<"  go_point_order["<<i<<"]="<<value.point_order.str()<<'\n';
            std::cout<<"  go_point_factor["<<i<<"]=";print_parts(value.point_factorization);std::cout<<'\n';
            const auto bounds=ecm_group_order::point_bounds(value.point_factorization,multiplier);
            std::cout<<"  go_point_bounds["<<i<<"]: scalar="<<multiplier<<"LCM min_b1_stage1="
                     <<bounds.stage1.str()<<" frontier=[ ";
            bool first=true;
            for(const auto &[b1,b2]:bounds.frontier) {
                if(!first)std::cout<<", ";
                first=false;
                std::cout<<'<'<<b1.str()<<", "<<b2.str()<<'>';
            }
            std::cout<<" ]\n";
        }
    }catch(const std::exception &error){
        std::cerr<<"  go_status["<<i<<"]: status=unresolved reason="<<ecm_diagnostics::quote(error.what())<<'\n';
    }
}

namespace ecm_stage1_app {
using namespace ecm_stage1;

struct QueuePaths {
    std::string worktodo, finished, exe_dir, sync1, sync2;
    int worker = 1;
    bool full_sync = false;
    bool prp_cf_auto = false;
    std::filesystem::path prp_cache, prp_output;
    bool prp_keep_points = false;
};

struct QueueItem : WorktodoStage1Task {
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

static std::string completion_receipt(const QueuePaths& paths) {
    return paths.worktodo + ".stage1_completed_worker" + std::to_string(paths.worker);
}

static bool finish_record(const QueuePaths& paths, const std::string& receipt,
                          bool* superseded, bool& queue_uncertain) {
    if (!std::filesystem::exists(receipt))
        return true;
    CompletedWorktodo completed;
    std::string error;
    const bool record_only = queue_uncertain;
    if (!ecm_worktodo_commit_completion(receipt, paths.worktodo, paths.worker, completed, error,
                                        record_only)) {
        queue_uncertain |= completed.queue_advance_started;
        ecm_ts_fprintf(stderr, "FATAL: %s\n", error.c_str());
        return false;
    }
    if (completed.pm1_superseded) {
        if (superseded) *superseded = true;
        ecm_ts_fprintf(stdout, "P-1 Stage1 B1 increased in worktodo; saved endpoint ready for extension\n");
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
               &aid = item.input.options.identity.result_aid, &line = item.ticket;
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
        [&](const std::string& group, uint64_t skip, uint32_t count) {
            std::string assignment, error;
            if (!ecm_rewrite_stage2_range(stage2_line, skip, count, assignment, error))
                throw std::runtime_error(error);
            send_partial(ecm_stage2_handoff_line(assignment, {}, true));
            ecm_ts_fprintf(stdout, "stage1_handoff_part: skip=%llu curves=%u group=%s\n",
                           static_cast<unsigned long long>(skip), count, group.c_str());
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
        if (!result.handoff_group().empty()) {
            if (found_factor) {
                const auto ledger = ecm_handoff::Ledger::read(ecm_handoff::checkpoint_path(std::filesystem::u8path(range.path)));
                const auto& group = ledger.producers.at(result.handoff_group());
                if (!ecm_rewrite_stage2_range(stage2_line, range.skip, group.prefix_count, rewritten, error))
                    throw std::runtime_error(error);
                send_partial(ecm_stage2_handoff_line(rewritten, result.handoff_group(), false));
            } else {
                stage2_line = ecm_stage2_handoff_line(stage2_line, result.handoff_group(), false);
                if (!auto_stage2_line.empty()) auto_stage2_line = stage2_line;
            }
        }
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

static int run_worktodo(const ParsedCli& input, Stage1Settings& settings,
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
    const bool after_factored = ecm_config::read_stage2(ecm_config::selected_entries(
        parsed_config.lines, worker, {"stage2_after_factored"}, ini)).after_factored;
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
        prp_output, cfg.prp_cf_keep_points};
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
#if ECM_HAS_CUDA_STAGE1 || defined(ECM_HAS_OPENCL_STAGE1_NTT)
            Pm1Task task;
            if (!ecm_parse_pm1_line(line, task, error)) {
                input_error(error);
                return QueueReadStatus::MarkError;
            }
            namespace fs = std::filesystem;
            auto options = opt;
            auto tasks = ecm_pm1::batch_prefix(worktodo_path, source_line, std::move(task), options.execution.ntt);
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
            std::optional<uint64_t> ratio;
            const auto effective_b2 = [&](const Pm1Task& lane) {
                if (!lane.b2 && !ratio)
                    ratio=ecm_config::read_stage2(ecm_config::selected_entries(
                        parsed_config.lines, worker, {"b2_ratio"}, ini)).b2_ratio;
                return pm1_effective_b2(lane,ratio.value_or(0));
            };
            const auto target = plan.ntt.batch_policy.mode == ecm_stage1::NttBatchPolicy::Target
                ? " target=" + std::to_string(plan.ntt.batch_target_percent) + "%" : std::string{};
            ecm_ts_fprintf(stdout,"pm1_stage1_batch: length=%u batch=%u available=%u%s B2=%llu%s\n",
                           plan.ntt.length,plan.batch,plan.available,target.c_str(),
                           (unsigned long long)effective_b2(tasks.front()),plan.selection.c_str());
            ecm_pm1::BatchProgress progress(tasks.size());
            std::vector<std::string> prp_hits(tasks.size());
            const auto compute = [&](size_t lane, uint64_t b2) -> std::optional<CompletedWorktodo> {
                const auto& task=tasks[lane];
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
                bool superseded = false;
                if (!finish_record(paths, receipt, &superseded, queue_uncertain)) {
                    failed = true;
                    return;
                }
                if (superseded || queue_uncertain) {
                    refill_blocked = true;
                    return;
                }
                ecm_ts_fprintf(stdout,"P-1 Stage1 handoff M%u B1=%llu %s\n",tasks[lane].p,
                               (unsigned long long)tasks[lane].b1,done->pm1_line.empty() ? "save only" : "published to Prime95");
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
            input_error("Pminus1 requires ecm_cuda; worktodo retained");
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
    ecm_ts_fprintf(stdout, "===== queue done, %d task(s) processed =====\n", processed);
    return 0;
}
} // namespace ecm_stage1_app

#if defined(_WIN32) && !defined(ECM_STAGE1_MODULE_WORKER)
extern "C" __declspec(dllexport) void ecm_stage_cli_worker() {}
#if defined(ECM_STAGE1_DLL_PILOT)
extern "C" __declspec(dllexport) void ecm_combined_stage2_worker() {}
#endif
#endif

#if defined(ECM_STAGE1_MODULE_WORKER)
int ecm_stage1_worker(int argc, char** argv, const ecm_stage1_module_request& request) {
#else
int main(int argc, char** argv) {
#ifdef ECM_PRIMENET
    if (argc > 1 && std::string_view(argv[1]) == "primenet") {
        extern int ecm_primenet_main(int, char**, const std::string&);
        return ecm_primenet_main(argc, argv, get_exe_dir_local());
    }
#endif
    ecm_gw_fft_tune::CommandLine tune_arguments(argc, argv);
    const std::string_view stage = argc > 1 ? argv[1] : "";
    const bool refresh = argc > 2 && (stage == "-tune" || stage == "--tune") &&
                         std::string_view(argv[2]) == "refresh";
    if (stage == "stage2" || refresh) {
        try {
#if defined(ECM_STAGE1_DLL_PILOT)
            if (refresh) return ecm_stage2_module::run(argc, argv);
            argv[1] = argv[0];
            return ecm_stage2_module::run(argc - 1, argv + 1);
#else
            return ecm_cli::run_stage2(argc, argv);
#endif
        } catch (const std::exception& failure) {
            std::cerr << "ecm stage2: " << failure.what() << '\n';
            return 1;
        }
    }
    if (stage == "stage1") {
        argv[1] = argv[0];
        ++argv;
        --argc;
    }
#endif
#if ECM_HAS_CUDA_STAGE1
    ecm_cuda_default_module_loading();
#endif
    if (argc > 1 && std::string_view(argv[1]) == "prpcf") try {
        const std::string_view mode = argc > 2 ? argv[2] : "";
        const auto root = std::filesystem::u8path(get_exe_dir_local()) / "prpcf";
        if (mode == "--cleanup") return ecm_prpcf::cleanup_command(argc-3, argv+3, root);
        if (mode == "--help" || mode == "-h") {
            std::cout << "ecm prpcf p factor [factor ...] [--cache dir] [--out dir] [--power auto|0..10|+N|-N] [--cert]\n"
                         "           [--gpu-backend cuda|opencl|auto] [--device n] [--type auto|71|74] [--tune-file path] [--tune] [--timings]\n"
                         "           [--stop-after n] [--stop-after-level n] [--import-proof file] [--keep-points]\n"
                         "ecm prpcf --cleanup [--cache root] [--out root] [--exponent p]... [--apply]\n"
                         "           Preview completed proof points. Use --apply to remove them.\n"
                         "ecm prpcf --check [worktodo.txt] [--power auto|0..10|+N|-N]  Validate rows (default stdin).\n"
                         "Default: automatic proof power, no Cert export. Use --power 0 to disable proof.\n";
            return 0;
        }
        if (mode == "--check") {
            std::string_view power = "auto";
            if (argc >= 5 && std::string_view(argv[argc-2]) == "--power") {
                power = argv[argc-1];
                argc -= 2;
            }
            if (argc == 3) return ecm_prpcf::check_assignments(std::cin, power);
            if (argc != 4 || std::string_view(argv[3]).substr(0,2) == "--")
                throw std::invalid_argument("--check accepts one worktodo path and optional --power");
            std::ifstream rows(std::filesystem::u8path(argv[3]));
            if (!rows) throw std::runtime_error("cannot open PRP worktodo file");
            return ecm_prpcf::check_assignments(rows, power);
        }
        auto job = ecm_prpcf::parse(argc-1,argv+1);
        if (job.cache.empty()) job.cache = root;
        if (job.out.empty()) job.out = root / ecm_prpcf::directory(job.p);
#if defined(ECM_STAGE1_DLL_PILOT)
        if (!job.cpu)
            return ecm_stage1_module::run(job.backend,static_cast<int>(job.gpu.device),argc,argv,nullptr);
#elif !defined(ECM_STAGE1_MODULE_WORKER)
#ifndef _WIN32
        if (!job.cpu) ecm_cli::route_stage1(ECM_HAS_CUDA_STAGE1 != 0,job.backend,argc,argv);
#else
        if (!job.cpu && job.backend != "auto" && (job.backend=="cuda") != (ECM_HAS_CUDA_STAGE1 != 0))
            throw std::invalid_argument("requested PRP backend unavailable in this worker");
#endif
#endif
        ecm_stage1_install_stop_handler();
        job.stopped = ecm_stage1_stop_requested;
        return ecm_prpcf::run(job);
    } catch (const std::exception& e) {
        std::cerr << "PRP-CF: " << e.what() << '\n';
        return 1;
    } catch (const char* e) {
        std::cerr << "PRP-CF: " << e << '\n';
        return 1;
    }
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--gui-queue-protocol") {
            std::puts("ECM_QUEUE_OWNER=1");
            return 0;
        }
    if (ecm_stage1_app::wants_usage(argc, argv)) {
        ecm_stage1_app::print_usage(argv[0]);
        std::cout << "\nStage commands: ecm stage1 [options] | ecm stage2 [options] | ecm prpcf --help\n";
#ifdef ECM_PRIMENET
        std::cout << "PrimeNet: ecm primenet --help\n";
#endif
        return 0;
    }

    // Timestamped-stream install is deferred until after argv parsing / config fill,
    // so --no-log-timestamp takes effect.
    ecm_stage1_app::ParsedCli input;
    if (ecm_stage1_app::parse_cli(argc, argv, input))
        return 1;
    if (input.version) {
        std::cout << ecm_program::name << ' ' << ecm_program::version << std::endl;
        return 0;
    }
    std::string error;
    if (!ecm_stage1_app::validate_cli_mode(input, error)) {
        std::cerr << error << "\n";
        return 1;
    }
    // Kernel listing needs no configuration or task. Install its explicit runtime once.
    if (input.show_kernels) {
#if defined(ECM_STAGE1_DLL_PILOT)
        try { return ecm_stage1_module::run(input.gpu_backend, input.gpu_device_index, argc, argv, nullptr); }
        catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
#endif
        ecm_runtime_config() = input.runtime;
        ecm_install_timestamped_iostreams();
        ecm_enable_console_ansi();
        ecm_backend_print_kernels(stdout);
        return 0;
    }
    const auto raw_exe = get_exe_dir_local();
    const auto exe = raw_exe.empty() ? std::string(".") : raw_exe;
    const auto ini = input.ini_path.empty() ? resolve_rel_local(exe, "ecm.toml")
                                            : resolve_rel_local(exe, input.ini_path);
    const ecm_stage1_app::InputPaths paths{exe, std::filesystem::path(ini).parent_path().string(),
                                           std::filesystem::current_path().string()};
    const bool queue = input.pos.empty() && !input.show_gpu_info && !input.tune_gpu && input.gwnum_tune.empty();
    ParsedConfig parsed;
    parsed.path = ini;
#if defined(ECM_STAGE1_MODULE_WORKER)
    const bool config_used = request.config_path != nullptr;
    if (config_used) {
        std::istringstream snapshot(std::string(request.config_toml, static_cast<size_t>(request.config_size)));
        if (!read_config(snapshot, request.config_path, parsed, input.worker_index)) return 1;
    }
#else
    bool config_used = std::filesystem::exists(ini);
    if (!config_used && queue) {
        if (!ecm_queue_config_write_default(ini)) {
            std::cerr << "FATAL: cannot create default config " << ini << "\n";
            return 1;
        }
        std::cout << "Created default config: " << ini << "\n";
        config_used = true;
    }
    if (config_used) {
        if (!read_config(ini, parsed, input.worker_index))
            return 1;
    } else if (!input.ini_path.empty() && !input.show_gpu_info) {
        std::cerr << "INPUT[config] cannot read explicit configuration " << ini << "\n";
        return 1;
    }
#endif
    if (!input.gwnum_tune.empty()) {
        EcmQueueConfig config;
        project_stage1_config(parsed, input.worker_index, config);
        const bool pm_tune = ecm_pm_tune::is_command(input.gwnum_tune);
        const bool loop_tune = input.gwnum_tune.rfind("cpu_stage1", 0) == 0;
        if ((loop_tune || pm_tune) && input.has("--tune-file")) {
            const auto out = std::filesystem::u8path(paths.cwd) / std::filesystem::u8path(input.tune_file);
            if (ecm_config::lower(out.extension().string()) != ".toml") {
                std::cerr << "--tune-file requires a .toml file\n";
                return 1;
            }
            config.shared_tune_file = out.u8string();
        }
        if ((loop_tune || pm_tune) && input.has("--affinity")) {
            config.shared_cpu_affinity.clear();
            for (auto id : input.affinity_cpus)
                config.shared_cpu_affinity += (config.shared_cpu_affinity.empty() ? "" : ",") + std::to_string(id);
        }
        if (config.shared_tune_file.empty()) {
            std::cerr << "CPU tune requires shared.tune_file\n";
            return 1;
        }
        const auto path = std::filesystem::u8path(paths.config_directory) / std::filesystem::u8path(config.shared_tune_file);
        try {
            for (const auto& input_path : {std::filesystem::u8path(ini), std::filesystem::u8path(argv[0]),
                                          std::filesystem::u8path(exe) / "gwnum.dll"})
                if (ecm_io::same_file_resource(path,input_path)) throw std::runtime_error("CPU tune path conflicts with an input file");
        } catch (const std::exception& failure) { std::cerr << failure.what() << '\n'; return 1; }
        if (pm_tune)
            return ecm_pm_tune::run(input.gwnum_tune, std::filesystem::u8path(exe), path, config.shared_cpu_affinity);
        if (loop_tune)
            return ecm_cpu_loop::run(input.gwnum_tune, path, config.shared_cpu_affinity);
        return ecm_gw_fft_tune::run(input.gwnum_tune, std::filesystem::u8path(exe), path, config.shared_cpu_affinity);
    }
    ecm_stage1_app::Stage1Settings settings;
    if (!ecm_stage1_app::normalize_settings(parsed, input, paths, settings, error)) {
        std::cerr << error << "\n";
        return 1;
    }
    const bool requires_opencl = !input.param3_tune.empty() ||
        (!input.tune_gpu && settings.options.execution.selection.target == ecm_stage1::ExecutionTarget::Gpu &&
         settings.options.execution.selection.gpu_algorithm == ecm_stage1::GpuAlgorithm::Param3);
    if (requires_opencl && (input.gpu_backend.empty() ? settings.config.gpu_backend : input.gpu_backend) == "cuda") {
        std::cerr << "Stage1 param3 requires the OpenCL backend\n";
        return 1;
    }
#if defined(ECM_STAGE1_DLL_PILOT)
    if (input.tune_gpu || input.show_gpu_info ||
        settings.options.execution.selection.target == ecm_stage1::ExecutionTarget::Gpu) {
        try {
            auto backend = input.gpu_backend.empty() ? settings.config.gpu_backend : input.gpu_backend;
            if (requires_opencl) backend = "opencl";
            const auto algorithm = settings.options.execution.selection.gpu_algorithm;
            if (!requires_opencl && algorithm == ecm_stage1::GpuAlgorithm::Thread) {
                if (backend == "opencl") throw std::invalid_argument("The requested Stage1 mode requires CUDA");
                backend = "cuda";
            }
            return ecm_stage1_module::run(backend, settings.options.execution.device_index,
                                          argc, argv, config_used ? &parsed : nullptr);
        } catch (const std::exception& e) {
            if (input.show_gpu_info) std::cerr << "gpu_info=error\ngpu_info_error=";
            std::cerr << e.what() << '\n';
            return 1;
        }
    }
#endif
    try {
        settings.options.execution.worker_cpu_count =
            ecm_platform::apply_worker_cpu_affinity(settings.config.shared_cpu_affinity);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
#if !defined(ECM_STAGE1_DLL_PILOT) && !defined(ECM_STAGE1_MODULE_WORKER)
    if (input.tune_gpu || settings.options.execution.selection.target == ecm_stage1::ExecutionTarget::Gpu) {
        try {
            auto backend = input.gpu_backend.empty() ? settings.config.gpu_backend : input.gpu_backend;
            if (requires_opencl) backend = "opencl";
#ifndef _WIN32
            if (stage == "stage1")
                ecm_cli::route_stage1(ECM_HAS_CUDA_STAGE1 != 0, backend, argc, argv);
#endif
            std::wstring command;
#ifdef _WIN32
            if (stage == "stage1")
                command = ecm_cli::command_without_stage();
#endif
            const auto routed = ecm_gpu::route(exe, false, ECM_HAS_CUDA_STAGE1 != 0, backend,
                settings.options.execution.device_index, {}, command);
            if (routed) return *routed;
        } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
    }
#endif
    ecm_runtime_config() = settings.runtime;
#if defined(ECM_STAGE1_MODULE_WORKER) && !ECM_HAS_CUDA_STAGE1
    if (!settings.runtime.kernel_root.empty())
        cgbn::opencl::set_stage1_module_resource_root(settings.runtime.kernel_root);
#endif
    ecm_install_timestamped_iostreams();
    ecm_enable_console_ansi();
    if (input.show_gpu_info) {
        const auto& selection = settings.options.execution.selection;
        return print_gpu_info(config_used ? ini.c_str() : nullptr, input.worker_index,
                              settings.options.execution.device_index, selection.gpu_param,
                              selection.curve == ecm_stage1::CurveModel::Edwards,
                              input.gpu_info_bits);
    }
    const auto stop_handle = input.stop_handle;
    if (stop_handle && !ecm_stage1_set_stop_handle(stop_handle)) {
        std::cerr << "Invalid inherited Stage1 stop handle" << std::endl;
        return 1;
    }
    ecm_stage1_install_stop_handler();

    EcmLogMirror direct_log;
    const bool shared_output = settings.config.config_version >= 3;
    const auto& log_name = shared_output ? settings.config.shared_log_file : settings.config.log_file;
    const auto log_path = resolve_rel_local(shared_output ? paths.config_directory : exe, log_name);
    const auto open_direct_log = [&](const std::vector<std::string>& protected_paths) {
        if (log_path.empty()) return true;
        try {
            if (shared_output && (ecm_io::same_file_resource(log_path, ini) ||
                std::any_of(protected_paths.begin(), protected_paths.end(), [&](const auto& path) {
                    return ecm_io::same_file_resource(log_path, path);
                }))) throw std::runtime_error("shared log conflicts with a Stage1 input or output path");
            if (direct_log.open(log_path, input.worker_index, shared_output ? settings.config.log_file_max_kb : 0))
                return true;
        } catch (const std::exception& error) {
            ecm_ts_fprintf(stderr, "FATAL: %s\n", error.what());
            return false;
        }
        ecm_ts_fprintf(stderr, "FATAL: cannot open Stage1 log file %s\n", log_path.c_str());
        return false;
    };
    if (input.tune_gpu) {
        if (!open_direct_log({settings.options.execution.ntt.tune_file})) return 1;
        if (!input.param3_tune.empty()) {
#if defined(ECM_HAS_OPENCL_STAGE1_NTT)
            return ecm_opencl_stage1::param3::tune(settings.options, input.param3_tune,
                input.gpu_info_bits, input.pos.empty() ? 2000 : input.b1);
#else
            std::cerr << "PARAM3 tune requires the OpenCL worker\n";
            return 1;
#endif
        }
        auto grid = input.tune_grid;
        settings.options.execution.ntt.batch_policy.apply(grid);
        if (input.has("--naf-w") && input.naf_w) grid.naf = {unsigned(input.naf_w), unsigned(input.naf_w)};
        if (input.gpu_info_bits) grid.exp = {input.gpu_info_bits, input.gpu_info_bits};
#if ECM_HAS_CUDA_STAGE1
        return ecm_mersenne_ntt::tune_command(settings.options, input.pos.empty() ? 128 : input.b1,
            grid, input.tune_exhaustive, input.tune_seconds);
#elif defined(ECM_HAS_OPENCL_STAGE1_NTT)
        settings.options.execution.ntt.opencl_pm1_auto =
            grid.pm1 && !settings.config.config_keys.count("ntt_type_pm1");
        return ecm_opencl_stage1::tune_ntt(settings.options, input.pos.empty() ? 128 : input.b1,
            grid, input.tune_exhaustive, input.tune_seconds);
#else
        std::cerr << "Stage1 NTT tune requires a GPU worker\n";
        return 1;
#endif
    }
    ecm_stage1_gpu_progress::set_average_seconds(settings.config.progress_average_seconds);
    if (queue) {
        // No positional B1/B2 → queue-manager mode (reads ecm.toml + worktodo).
        return ecm_stage1_app::run_worktodo(input, settings, parsed, paths, ini);
    }

    ecm_ts_fprintf(stdout, "%s %s (Stage1)\n", ecm_program::name, ecm_program::version);

    // Diagnosis follows durable task publication; GP availability is not admission.
    auto go_settings = input.go_settings;
    go_settings.gp = ecm_diagnostics::resolve_gp_path(go_settings.gp);
    ecm_diagnostics::Session go_session(go_settings);
    const auto& execution = settings.options.execution;
    std::cout << "ecm driver starting\n  curve_model: "
              << ecm_stage1::curve_model_name(execution.selection.curve) << ", execution_target: "
              << ecm_stage1::execution_target_name(execution.selection.target)
              << ", gpucurves=" << input.gpucurves
              << ", ckpt=" << settings.options.persistence.ckpt_ms / 1000.0
              << "s, device=" << execution.device_index
              << ", group_order=" << (input.print_group_order ? "on" : "off") << std::endl;

    // read N from stdin
    std::string nline;
    {
        std::ostringstream oss;
        std::string line;
        while (std::getline(std::cin, line)) {
            oss << line;
        }
        nline = oss.str();
        trim(nline);
    }
    if (nline.empty()) {
        std::cerr << "No input number on stdin" << std::endl;
        return 1;
    }

    ecm_stage1_app::NormalizedStage1Task task;
    std::string input_error;
    if (!ecm_stage1_app::normalize_direct(input, settings.options, nline, task, input_error)) {
        std::cerr << input_error << std::endl;
        return 1;
    }
    const auto& opt = task.options;
    if ((shared_output || opt.execution.selection.gpu_algorithm == ecm_stage1::GpuAlgorithm::Ntt) &&
        !open_direct_log({task.save_file, opt.persistence.results_file, opt.persistence.submission_file,
                          opt.execution.ntt.tune_file}))
        return 1;
    const auto B1 = task.b1;
    if (!input.p95_dir_ignored.empty())
        std::cout
            << "Prime95 transfer path ignored: --p95-dir is obsolete; use TOML prime95_worktodo_file."
            << std::endl;
    auto result = run_stage1_task(task.request(), stage1_tasks(opt));
    const int rc1 = result.task_return();

    // Failed/stopped tasks may have no result arrays or only a partial owned
    // payload. Inspect factors only after successful execution; the owner
    // releases every allocation on all exits, including group-order errors.
    const bool cli_has_factors =
        (result.legacy_return() != ECM_ERROR && result.has_factors() && result.has_found());

    // Numeric Montgomery parameter used by the group-order helper. CPU Suyama
    // uses PARAM0; accelerator Montgomery uses its selected family. Edwards hit metadata
    // identifies the curve model and carries no Montgomery PARAM.
    const int go_param = opt.execution.selection.target != ecm_stage1::ExecutionTarget::Cpu
                             ? opt.execution.selection.gpu_param
                             : 0;

    if (cli_has_factors) {
        /* Same D3 fields as the queue path (docs/usage/GUI.md): a consumer must not
           have to guess which of the three back-end hit lines it is looking at. */
        const char* curve_token = ecm_stage1::curve_model_name(opt.execution.selection.curve);
        const char* target_token =
            ecm_stage1::execution_target_name(opt.execution.selection.target);
        for (uint32_t i = 0; i < result.curves(); i++) {
            if (result.found(i) != ECM_NO_FACTOR_FOUND) {
                char* s = mpz_get_str(NULL, 10, result.factor(i));
                std::cout << "factor[" << i << "]=" << (s ? s : "?") << " curve=" << i;
                if (result.has_sigmas()) {
                    std::cout << " sigma=" << result.sigma(i);
                }
                if (opt.execution.selection.curve == ecm_stage1::CurveModel::Montgomery)
                    std::cout << " param=" << go_param;
                std::cout << " curve_model=" << curve_token << " execution_target=" << target_token
                          << " save=" << task.save_file << "\n";
                free(s);
                if (input.print_group_order)
                    print_group_order_factor(
                        result, i, go_param, go_session, B1,
                        opt.execution.selection.curve == ecm_stage1::CurveModel::Edwards ? 48
                        : opt.execution.selection.scalar_construction ==
                                ecm_stage1::ScalarConstruction::PrimePowerLcmTimes12
                            ? 12
                            : 1,
                        opt.execution.selection.curve == ecm_stage1::CurveModel::Montgomery
                            ? ecm_group_order::Family::Montgomery
                            : ecm_group_order::Family::Edwards);
            }
        }
    }
    /* 让调用方 (脚本/Prime95 前端) 能看到失败, 而不是把 0 当成"跑完了没因子"。 */
    return (rc1 == ECM_ERROR || result.legacy_return() == ECM_ERROR) ? 1 : 0;
}
