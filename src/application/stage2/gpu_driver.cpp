// Shared CUDA and OpenCL Stage2 driver. Completed curve receipts commit queue
// progress; invalid input tasks are commented out. Each child owns engine state.
#define NOMINMAX
#include <windows.h>
#include "common/stage2/gpu_engine.h"
#include "gpu_backend.h"
#include "ecm/platform/cpu_isa.h"
#include "ecm/platform/gpu_worker.h"
#include "platform/cpu_affinity.h"
#ifdef ECM_STAGE2_OPENCL
#include "opencl/stage2/engine.h"
#endif
#include "common/stage2/modulus.h"
#include "io/config.h"
#include "io/json.h"
#include "io/worktodo.h"
#include "io/stage2_bounds.h"
#include "ecm/platform/program_version.h"
#include "ecm/platform/fingerprint.h"
#include "gpu_planning.h"
#include "common/stage2/planning/preplan.h"
#include "queue_paths.h"
#include "launch.h"
#include "common/stage2/input.h"
#include "process.h"
#include "gpu_policy.h"
#include "common/stage2/planning/cost_profile.h"
#include "io/files.h"
#include "common/stage2/planning/tune_format.h"
#include "common/stage2/planning/tune_ecm.h"
#include "common/stage2/planning/tune_prediction.h"
#include "common/stage2/planning/tune_auto.h"
#include "common/stage2/planning/tune_components.h"
#include "common/stage2/planning/tune_ntt_profile.h"
#include "common/stage2/planning/stage1_tune_profile.h"
#include "common/stage2/planning/portable_model.h"
#include "common/stage2/planning/width_prediction.h"
#include "common/stage2/planning/runtime_tune.h"
#include "common/stage2/geometry.h"
#include "platform/compute_log.h"
#include "ecm/io/save.h"
#include "ecm/io/results.h"
#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <iomanip>
#include <sstream>
#include <random>

#ifndef NTT_GL_ADD_SUB_MASK
#define NTT_GL_ADD_SUB_MASK 0
#endif

namespace s2prod {
namespace fs = std::filesystem;

// Exact decimal/scientific input: no double rounding for sigma or B2.

double positive(const std::string &s,const char *name) {
    return ecm_config::positive(s,name);
}
Options arguments(int argc, char **argv) {
    Options o;
    // MSVC counts each else-if as another nested block. Split dispatch without
    // changing the order in which options consume argv or update the same Options.
    const auto parse_execution_option = [&o](const std::string &a, const auto &value, const auto &num) {
        if (a == "--help" || a == "-h") o.help = true;
        else if (a == "--hardware" || a == "--target") {
            const auto target=ecm_config::lower(value());
            if(target=="npu")throw std::runtime_error("NPU hardware is available for Stage1 only");
            if(target!="gpu" && target!="auto")
                throw std::runtime_error("This GPU worker requires --hardware gpu or auto");
        }
        else if (a == "--gpu-backend") {
            o.gpu_backend=value();
            if(o.gpu_backend!="auto" && o.gpu_backend!="cuda" && o.gpu_backend!="opencl")
                throw std::runtime_error("--gpu-backend requires auto|cuda|opencl");
        }
        else if (a == "--gpu-algorithm") {
            const auto alg = ecm_config::lower(value());
            if (alg == "auto") o.gpu_algorithm = EcmStage2GpuAlgorithm::Auto;
            else if (alg == "poly") o.gpu_algorithm = EcmStage2GpuAlgorithm::Poly;
            else if (alg == "eds") o.gpu_algorithm = EcmStage2GpuAlgorithm::Eds;
            else throw std::runtime_error("--gpu-algorithm requires auto|poly|eds");
            o.portable_cli.insert(a);
        }
        else if (a == "--config") o.ini = value();
        else if (a == "--save") o.save = value();
        else if (a == "--worktodo") o.worktodo = value();
        else if (a == "--results") o.results = value();
        else if (a == "--submission") {
            if(o.frozen_publication)throw std::runtime_error("submission path already set by Stage2 curve snapshot");
            o.submission=value();
            o.portable_cli.insert(a);
        }
        else if (a == "--curve-publication") {
            if(o.frozen_publication || !o.submission.empty())
                throw std::runtime_error("duplicate Stage2 curve publication settings");
            auto publication=parse_curve_publication(value());
            o.submission=std::move(publication.path);
            o.result_user=std::move(publication.user);
            o.result_computer=std::move(publication.computer);
            o.frozen_publication=true;
        }
        else if (a == "--exponent") o.submission_exponent=num();
        else if (a == "--known-factor") o.submission_known.push_back(value());
        else if (a == "--aid") o.submission_aid=value();
        else if (a == "--log") o.log = value();
        else if (a == "--log-level") o.log_level = stage2_log::parse(value());
        else if (a == "--debug-log-file") { o.debug_file=value(); o.debug_log=true; }
        else if (a == "--queue-receipt") o.receipt=value();
        else if (a == "--checkpoint-outcome") o.checkpoint_outcome=true;
        else if (a == "--stage2-stop-handle") o.stop_handle=num();
        else if (a == "--stage2-dispatch-row") o.dispatch_row=num();
        else if (a == "--gui-events") o.gui_events=true;
        else if (a == "--b2") {
            const auto bounds=ecm_stage2::parse_bounds(value(),"--b2");
            o.b2=bounds.upper;o.b2_min=bounds.lower;
        }
        else if (a == "--giant-chain") {o.giant_chain=value();o.portable_cli.insert(a);}
        else if (a == "--baby-backend") {o.baby_backend=value();o.portable_cli.insert(a);}
        else if (a == "--seed-backend") {o.seed_backend=value();o.portable_cli.insert(a);}
        else if (a == "--reduce-backend") {o.reduce_backend=value();o.portable_cli.insert(a);}
        else if (a == "--reduce-threads") {const auto n=num();if(n>128)throw std::runtime_error("invalid S4 threads");o.reduce_threads=unsigned(n);o.portable_cli.insert(a);}
        else if (a == "--reduce-kernel") {const auto n=num();if(n>4)throw std::runtime_error("invalid S4 kernel");o.reduce_kernel=unsigned(n);o.portable_cli.insert(a);}
        else if (a == "--giant-backend") {o.giant_backend=value();o.portable_cli.insert(a);}
        else if (a == "--giant-tail-balance") {const auto n=num();if(n>1)throw std::runtime_error("giant-tail-balance must be 0 or 1");o.giant_tail_balance=n!=0;o.portable_cli.insert(a);}
        else if (a == "--b2-round-chain") {const auto n=num();if(n>1)throw std::runtime_error("b2-round-chain must be 0 or 1");o.b2_round_chain=n!=0;o.portable_cli.insert(a);}
        else if (a == "--groot-layout") {
            auto mode=value();if(mode=="0")mode="false";else if(mode=="1")mode="true";
            o.groot_layout=ecm_config::automatic_boolean(mode,"groot-layout");o.portable_cli.insert(a);
        }
        else if (a == "--d") { o.d = num(); o.has_d = true; }
        else if (a == "--carrier-exponent") {
            const auto p=num();
            if(p && (p<2 || p>stage2_backend::input_max_bits))
                throw std::runtime_error("carrier-exponent must be 0 or 2.."+std::to_string(stage2_backend::input_max_bits));
            o.carrier_exponent=static_cast<unsigned>(p);
            o.has_carrier=true;
        }
        else if (a == "--auto-carrier") {const auto n=num();if(n>1)throw std::runtime_error("auto-carrier must be 0 or 1");o.auto_carrier=n!=0;o.portable_cli.insert(a);}
        else if (a == "--prediction-policy") {o.prediction_policy=value();o.portable_cli.insert(a);}
        else if (a == "--tune-arithmetic") {o.tune_arithmetic=value();o.portable_cli.insert(a);}
        else if (a == "--skip-curves" || a == "--skip") { o.skip = num(); o.selection = true; }
        else if (a == "--curves") { o.curves = num(); o.selection = true; }
        else if (a == "--batch-mb") { o.batch = num(); o.has_batch = true; }
        else if (a == "--gpu-workspace-mib" || a == "--arena-mb") { o.arena = num(); o.has_arena = true; }
        else if (a == "--device" || a == "--worker") {
            const auto n = num();
            if (n > INT_MAX || (a == "--worker" && !n)) throw std::runtime_error("invalid " + a);
            if (a == "--device") o.device = static_cast<int>(n); else o.worker = static_cast<int>(n);
        }
        else if (a == "--dry-run") o.dry = true;
        else if (a == "--plan-only") o.plan_only = true;
        else if (a == "--preplan") o.preplan = true;
        else if (a == "--param") {
            o.preplan_param=ecm_stage2::preplan::curve_param(value());
            o.portable_cli.insert(a);
        }
        else if (a == "--mersenne") {
            o.preplan_mersenne = ecm_stage2::preplan::mersenne_exponent(num());
        }
        else if (a == "--number") o.preplan_number = value();
        else if (a == "--b1") o.preplan_b1 = num();
        else if (a == "--target-factor-digits") o.preplan_digits = ecm_stage2::preplan::tier_size(value(),true);
        else if (a == "--factorize-hits") o.factorize_hits = true;
        else if (a == "--factor-only") o.factor_only = true;
        else if (a == "--auto-b2") o.auto_b2=true;
        else if (a == "--tune-profile") {o.tune_profile=value();o.portable_cli.insert(a);}
        else if (a == "--tune-runtime") {const auto n=num();if(n>1)throw std::runtime_error("tune-runtime must be 0 or 1");o.tune_runtime=n!=0;o.portable_cli.insert(a);}
        else if (a == "--parallel") {
            const auto setting=value();
            if(setting=="auto" || setting=="0")o.parallel=ParallelMode::automatic;
            else if(setting=="1")o.parallel=ParallelMode::serial;
            else if(setting=="2")o.parallel=ParallelMode::paired;
            else throw std::runtime_error("--parallel requires auto, 0, 1 or 2");
            o.portable_cli.insert(a);
        }
        else if (a == "--fixed-queue-route") o.fixed_queue_route=true;
        else if (a == "--cpu-isa") {
            const auto spec = value();
            ecm_platform::validate_cpu_isa_spec(spec);
            o.cli_cpu_isa = spec;
        }
        else if (a == "--queue-cpu-affinity") o.worker_cpu_affinity=value();
        else if (a == "--queue-cpu-isa") {
            const auto spec = value();
            ecm_platform::validate_cpu_isa_spec(spec);
            o.worker_cpu_isa = spec;
        }
        else if (a == "--queue-requested-b2") o.queue_requested_b2=num();
        else if (a == "--queue-gpu-start") o.queue_gpu_start=num();
        else if (a == "--queue-gpu-done") o.queue_gpu_done=num();
        else if (a == "--queue-gpu-input") o.queue_gpu_input=num();
        else if (a == "--queue-phase-gate") o.queue_phase_gate=value();
        else if (a == "--queue-workspace-lease") {
            const auto mode=num();
            if(mode!=2)throw std::runtime_error("invalid Stage2 queue workspace lease");
            o.queue_workspace_lease=unsigned(mode);
        }
        else return false;
        return true;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (++i >= argc) throw std::runtime_error("missing value for " + a);
            return argv[i];
        };
        auto num = [&]() { return u64(value(), a.c_str()); };
        if (parse_execution_option(a, value, num)) continue;

        if (a == "--tune-min-repeats") {o.tune_min_repeats=num();if(!o.tune_min_repeats || o.tune_min_repeats>1000)throw std::runtime_error("tune-min-repeats must be 1..1000");o.portable_cli.insert(a);}
        else if (a == "--tune-runtime-samples") {o.runtime_samples=num();if(o.runtime_samples<1 || o.runtime_samples>1000)throw std::runtime_error("tune-runtime-samples must be 1..1000");o.portable_cli.insert(a);}
        else if (a == "--runtime-remaining-curves") {o.runtime_remaining=num();}
        else if (a == "--runtime-prepare-cache") {const auto n=num();if(n>1)throw std::runtime_error("runtime-prepare-cache must be 0 or 1");o.runtime_prepare_cache=n!=0;}
        else if (a == "--runtime-prepare-hints") {ecm_stage2::tune::portable::RuntimePauseHints hints;hints.assign(value());o.runtime_prepare_hints=hints.text();}
        else if (a == "--runtime-route-hints") {const auto text=value();ecm_stage2::tune::portable::RuntimeRouteHints hints;if(open_runtime_routes(text,hints))o.runtime_route_hints=text;}
        else if (a == "--short-ntt-batch-tune") {const auto n=num();if(n>1)throw std::runtime_error("short-ntt-batch-tune must be 0 or 1");o.short_batch_tune=n!=0;o.portable_cli.insert(a);}
        else if (a == "--ntt-counts") {const auto n=num();if(n>1)throw std::runtime_error("ntt-counts must be 0 or 1");o.ntt_counts=n!=0;o.portable_cli.insert(a);}
        else if (a == "--relocation") {const auto n=num();if(n>1)throw std::runtime_error("relocation must be 0 or 1");o.relocation=n!=0;o.portable_cli.insert(a);}
        else if (a == "--weighted-ntt") {const auto n=num();if(n>1)throw std::runtime_error("weighted-ntt must be 0 or 1");o.weighted_ntt=n!=0;o.portable_cli.insert(a);}
        else if (a == "--two-axis-ntt") {const auto n=num();if(n>1)throw std::runtime_error("two-axis-ntt must be 0 or 1");o.ntt_two_axis=n!=0;o.portable_cli.insert(a);}
        else if (a == "--groot-subtree") {
            o.groot_subtree=value();
            o.groot_subtree_rules=ecm_stage2::parse_groot_subtree_policy(o.groot_subtree);
            o.portable_cli.insert(a);
        }
        else if (a == "--pack-zero") {const auto n=num();if(n>1)throw std::runtime_error("pack-zero must be 0 or 1");o.pack_zero=n!=0;o.portable_cli.insert(a);}
        else if (a == "--low-cpu-wait") {const auto n=num();if(n>1)throw std::runtime_error("low-cpu-wait must be 0 or 1");o.low_cpu_wait=n!=0;o.portable_cli.insert(a);}
        else if (a == "--tune-ignore") {o.tune_ignore=value();o.portable_cli.insert(a);ecm_stage2::tune::portable::Ignore::parse(o.tune_ignore);}
        else if (a == "--tune-condition-tag") {o.condition_tag=value();o.portable_cli.insert(a);}
        else if (a == "--short-calibration") {const auto n=num();if(n>1)throw std::runtime_error("short-calibration must be 0 or 1");o.short_calibration=n!=0;o.portable_cli.insert(a);}
        else if (a == "--tune-warmup") {const auto n=num();if(n>1)throw std::runtime_error("tune-warmup must be 0 or 1");o.tune_warmup=n!=0;o.portable_cli.insert(a);}
        else if (a == "--inferred-carrier-exponent") {const auto n=num();if(n>stage2_backend::input_max_bits)throw std::runtime_error("invalid inferred carrier");o.inferred_carrier=unsigned(n);}
        else if (a == "--tune-budget-seconds" || a == "--short-calibration-seconds" || a == "--target-factor-bits") {
            const auto n=num();o.portable_cli.insert(a);
            if(a=="--tune-budget-seconds"){if(!n||n>86400)throw std::runtime_error("tune budget must be 1..86400");o.tune_budget=n;}
            else if(a=="--short-calibration-seconds"){if(!n||n>600)throw std::runtime_error("short budget must be 1..600");o.short_budget=n;}
            else {if(n==1||n>16384)throw std::runtime_error("factor bits must be 0 or 2..16384");o.factor_bits=n;}
        }
        else if (a == "--tune-error-limit") {o.tune_error=positive(value(),"tune error limit");if(o.tune_error>1)throw std::runtime_error("tune error limit must be <=1");o.portable_cli.insert(a);}
        else if (a == "--cost-device-info") o.cost_device_info=true;
        else if (a == "--auto-min-b2") o.auto_min=num();
        else if (a == "--auto-max-b2") o.auto_max=num();
        else if (a == "--owner-budget-mb") {o.owner_mb=num();o.has_owner=true;if(o.owner_mb>ecm_config::limits::stage2_stage2_fold_mb_maximum)throw std::runtime_error("invalid owner budget");}
        else if (a == "--check-stage1-tune-profile") o.check_stage1_profile=value();
        else if (a == "--lcm") {
            const auto construction=value();o.has_stage1_exponent=true;
            if(construction=="1")o.stage1_exponent="lcm";
            else if(construction=="12")o.stage1_exponent="choose12";
            else throw std::runtime_error("lcm must be 1 or 12");
        }
        else if (a == "--stage1-tune-file") {o.stage1_tune_file=value();o.portable_cli.insert(a);}
        else if (a == "--stage1-auto-config") o.stage1_tune_config=value();
        else if (a == "--stage1-auto-device") o.stage1_tune_device=int(num());
        else if (a == "--stage1-auto-batch") o.stage1_tune_max_batch=unsigned(num());
        else if (a == "--stage1-auto-memory-mib") o.stage1_tune_memory_mib=unsigned(num());
        else if (a == "--ecm-stage2-time-ratio-min" || a == "--ecm-stage2-time-ratio-max") {
            const auto v=value();size_t end=0;const double ratio=std::stod(v,&end);
            if(end!=v.size() || !std::isfinite(ratio) || ratio<0)throw std::runtime_error("invalid Auto B2 time ratio");
            (a=="--ecm-stage2-time-ratio-min"?o.auto_ratio_min:o.auto_ratio_max)=ratio;o.portable_cli.insert(a);
        }
        else if (a == "--ecm-stage2-adjust-ratio") {o.ratio_adjust=positive(value(),"Stage2 ratio adjust");o.has_ratio=true;}
        else if (a == "--stage2-worker-adjust") {
            const auto flag=num();if(flag>1)throw std::runtime_error("invalid Stage2 worker adjustment");
            o.adjust_enabled=flag!=0;o.portable_cli.insert(a);
        }
        else if (a == "--stage2-worker-learned-ratio") {
            o.learned_ratio_adjust=positive(value(),"Stage2 runtime adjustment");
            o.portable_cli.insert(a);
        }
        else if (a == "--gp") { o.gp = value(); o.has_gp = true; }
        else if (a == "--factor-timeout") {
            const auto seconds = num();
            if (!seconds || seconds > ecm_config::limits::stage2_stage2_factor_timeout_maximum) throw std::runtime_error("factor-timeout must be 1..600 seconds");
            o.factor_timeout = static_cast<unsigned>(seconds);
            o.has_factor_timeout = true;
        }
        else if (a == "--tune") o.tune = value();
        else if (a == "--ecm-tune-worker") o.tune_child=true;
        else if (a == "--tune-save") {o.tune_save=value();o.tune_options=true;}
        else if (a == "--tune-worktodo") {o.tune_worktodo=value();o.tune_options=true;}
        else if (a == "--tune-merge") {o.tune_merge.push_back(value());o.tune_options=true;}
        else if (a == "--tune-ntt-profile") {o.tune_ntt_profiles.push_back(value());o.tune_options=true;}
        else if (a == "--tune-max-batches") {
            o.tune_max_batches=num();if(o.tune_max_batches>1048576)throw std::runtime_error("tune-max-batches must be 0..1048576");
            o.has_tune_max_batches=true;o.tune_options=true;
        }
        else if (a == "--tune-tail-samples") {
            const auto n=num();if(n>16)throw std::runtime_error("tune-tail-samples must be 0..16");
            o.tune_tail_samples=static_cast<unsigned>(n);o.has_tune_tail_samples=true;o.tune_options=true;
        }
        else if (a == "--tune-carrier-exponent") {
            const auto p=num();if(p<2 || p>16384)throw std::runtime_error("tune-carrier-exponent must be 2..16384");
            o.tune_carrier=static_cast<unsigned>(p);o.tune_options=true;
        }
        else if (a == "--tune-d" || a == "--tune-b2" || a == "--tune-exponents" || a=="--tune-slices") {
            const auto text=value();std::vector<uint64_t> values;size_t start=0;
            for(;;) {const auto end=text.find(',',start);values.push_back(u64(text.substr(start,end==text.npos?end:end-start),a.c_str()));
                if(end==text.npos)break;start=end+1;}
            if(values.size()>64 || std::set<uint64_t>(values.begin(),values.end()).size()!=values.size())throw std::runtime_error("tune grid must contain 1..64 distinct values");
            if(a=="--tune-d"){for(auto d:values)if(d<6 || d%2 || d>200000000)throw std::runtime_error("tune-d must be even, 6..200000000");o.tune_ds=values;}
            else if(a=="--tune-b2"){for(auto b:values)if(b<3 || b>(uint64_t)INT64_MAX-8192)throw std::runtime_error("invalid tune-b2");o.tune_b2s=values;}
            else if(a=="--tune-slices"){for(auto b:values)if(!b || b>65535)throw std::runtime_error("tune-slices must be 1..65535");o.tune_slices=values;o.has_tune_slices=true;}
            else {for(auto p:values)if(p<2 || p>16384)throw std::runtime_error("invalid tune exponent");o.tune_exponents=values;}
            o.tune_options=true;
        }
        else if (a == "--tune-level") {
            const auto level=num();if(level<1 || level>10)throw std::runtime_error("tune-level must be 1..10");
            o.tune_level=static_cast<int>(level);o.tune_options=true;
        }
        else if (a == "--tune-file") { o.tune_file = value(); o.tune_options = true; }
        else if (a == "--length-log2") {
            o.tune_options = true;
            const auto range = value();
            const auto colon = range.find(':');
            const auto first = u64(range.substr(0, colon), "length-log2");
            const auto last = colon == range.npos ? first : u64(range.substr(colon + 1), "length-log2");
            if (first < 3 || last > 27 || first > last)
                throw std::runtime_error("length-log2 must be 3..27 or FIRST:LAST");
            o.tune_first = static_cast<int>(first); o.tune_last = static_cast<int>(last);o.has_tune_lengths=true;
        }
        else if (a == "--tune-repeats") {
            o.tune_options = true; const auto n = num();
            if (!n || n > 1000) throw std::runtime_error("tune-repeats must be 1..1000");
            o.tune_repeats = static_cast<int>(n);o.has_tune_repeats=true;
        }
        else if (a == "--tune-memory-mb") {
            o.has_tune_memory=true;
            o.tune_options = true; o.tune_memory_mb = num();
            if (!o.tune_memory_mb || o.tune_memory_mb > 1048576)
                throw std::runtime_error("invalid tune memory budget in MiB");
        }
        else if (a == "--once") o.once = true;
        else if (a == "--curve-worker") o.child = true;
        else if (a == "--record-offset") o.offset = num();
        else if (a == "--record-hash") o.hash = num();
        else if (a == "--record-index") o.index = num();
        else if (a == "--projection-target") o.projection_target = value();
        else throw std::runtime_error("unknown option: " + a);
    }
    if(!o.child && !o.projection_target.empty())throw std::runtime_error("projection-target is internal to the curve worker");
    if(o.prediction_policy!="model" && o.prediction_policy!="paired")throw std::runtime_error("prediction-policy must be model or paired");
    if(o.tune_arithmetic!="both" && o.tune_arithmetic!="generic" && o.tune_arithmetic!="mersenne")throw std::runtime_error("tune-arithmetic must be both, generic or mersenne");
    return o;
}
using Settings=ecm_config::Stage2Values;

static void freeze_publication(Options &o,const Settings &settings,const fs::path &config) {
    if(settings.has_submission && settings.submission.empty())throw std::runtime_error("empty submission path");
    const auto path=o.submission.empty()
        ? config.parent_path()/fs::u8path(settings.has_submission?settings.submission:
              ecm_config::worker_file(settings.submission,o.worker))
        : fs::absolute(fs::path(o.submission));
    o.submission=path.lexically_normal().u8string();
    o.result_user=settings.result_user;
    o.result_computer=settings.result_computer;
}

// Optional diagnostic for the calling process's CUDA context. Use the same
// linked runtime as the CUDA translation unit.
// The schedule bits affect CPU waits, not kernel ordering or arithmetic.

void help() {
    std::cout<<"GPU worker: --gpu-backend auto|cuda|opencl (TOML: stage2_gpu_backend)\n"
               "  --cpu-isa SPEC  Override [shared] cpu_isa for CPU instructions (e.g. auto, -avx512).\n";
#ifdef ECM_STAGE2_OPENCL
    std::cout<<"ecm_opencl_stage2 - native OpenCL Stage2 using the production save/queue driver\n"
        "  --list-devices (OpenCL indices; not CUDA indices or UUIDs)\n"
        "  --save FILE --b2 [B2min-]B2 [--d D] [--curves N] [--skip-curves N]\n"
        "  --config ecm.toml [--worktodo FILE] [--worker N] [--once]\n"
        "  --hardware gpu|auto --device N --gpu-workspace-mib MiB --batch-mb MB --carrier-exponent P\n"
        "  --plan-only --dry-run --results FILE --submission FILE --ntt-counts 0|1\n"
        "  --tune-runtime 0|1 --tune-min-repeats N --tune-runtime-samples N\n"
        "  TOML: opencl_point_plan=auto|device|chain|cpu, opencl_tune_file\n"
        "D=0 uses the OpenCL basic model and hard owned-payload budget.\n"
        "Queue receipts/checkpoints, curve limits, result validation and stop policy are shared.\n"
        "Explicit B2 required; CUDA tune/Auto B2/relocation/Graph policies are not consumed.\n"
        "CPU batch normalization/GCD; guarded wide AMD points use CPU with OpenCL polynomials.\n";
#else
    std::cout << "ecm_stage2 - resume normalized Montgomery PARAM=0/3 or ECM-EDWARDS-AM Stage1 text saves\n"
        "  ecm_stage2 --save FILE --b2 B2 [--curves N] [--skip-curves N]\n"
        "  ecm_stage2 [--config ecm.toml] [--worktodo FILE] [--worker N] [--once]\n"
        "Options: --hardware gpu|auto --device N --d D --batch-mb MB --gpu-workspace-mib MiB --results INTERNAL.jsonl\n"
        "         --submission results.json.txt --exponent P --known-factor F (repeatable)\n"
        "         --ntt-counts 0|1 (per-curve NTT length table; TOML ntt_length_counts)\n"
        "         --relocation 0|1 (optional conservative suffix, original-range replay on hits/nonunits)\n"
        "         --gpu-algorithm auto|poly|eds (CUDA Stage2 algorithm: auto, polynomial tree, or EDS-BGS)\n"
        "         --carrier-exponent p (experimental: arithmetic modulo 2^p-1, factors still target saved N; 0=off)\n"
        "         --giant-tail-balance 0|1 --b2-round-chain 0|1 --giant-chain 64|32|auto\n"
        "         --groot-layout auto|true|false (numeric aliases: 0|1)\n"
        "         --auto-carrier 0|1 (override stage2_auto_carrier; verified worktodo candidates, tune selection required)\n"
        "Tune: --tune ntt|ecm --tune-level 1..10 --tune-file FILE.toml --tune-repeats N\n"
        "      ECM: configured worktodo by default; --tune-worktodo FILE or --tune-exponents bits,...\n"
        "           --tune-save FILE [--tune-carrier-exponent p]; verified tasks pair ordinary/carrier modes.\n"
        "           --tune-budget-seconds 1800 --tune-error-limit 0.08; incremental final summaries.\n"
        "           --tune-d D,... --tune-b2 B2,...; --tune-warmup 0|1 (default 0); separate ECM processes.\n"
        "           --tune-arithmetic both|generic|mersenne: arithmetic families for explicit width grids.\n"
        "           Per width/B2: start at default D; follow measured improvements through adjacent D.\n"
        "           TOML format 7: matrices with column names in the first row; regenerate older files.\n"
        "           --tune-max-batches N limits G trees per curve; 0 removes the effort limit.\n"
        "      Merge: --tune ecm --tune-merge A.toml --tune-merge B.toml --tune-file combined.toml\n"
        "             Preserve conditions; merge independent measurements using counts, means and sample variance.\n"
        "Selection: --tune-profile FILE.toml --tune-ignore gpu,driver,cuda,backend,environment\n"
        "           B1 never gates reuse; unmeasured widths/B2 retain estimate/uncertainty labels.\n"
        "           --prediction-policy model|paired (default model); model supplies a no-tune basic prior.\n"
        "           --tune-runtime 0|1 (default 1): accumulate checked NF curves and test legal carriers first.\n"
        "           --tune-min-repeats N (1..1000): overrides cpu_tune_repeat_min.\n"
        "           --tune-runtime-samples N (1..1000): overrides cpu_tune_repeat_max.\n"
        "           --short-calibration 0|1 --short-calibration-seconds 10\n"
        "           --short-ntt-batch-tune 0|1: experimental batch selection for lengths <=2^19 (default 0).\n"
        "           --weighted-ntt 0|1: fuse the first NTT stage into CUDA packing (weighted_ntt in TOML).\n"
        "           --two-axis-ntt 0|1: enable eligible two-axis CUDA products across Stage2 (ntt_two_axis in TOML).\n"
        "           --groot-subtree auto|-1|0|1|slices: select CUDA G-tree subtrees.\n"
        "           --pack-zero 0|1: fuse Stage2 input packing and zero padding (pack_zero in TOML).\n"
        "           --baby-backend auto|scalar|coop32 --giant-backend auto|scalar|coop16|coop32\n"
        "           --seed-backend auto|scalar|coop32 (paired seeds and GPU [D]Q, >8192 bits)\n"
        "           --reduce-backend auto|scalar|coop32 (ordinary S4, >8192 bits; paired auto)\n"
        "           --low-cpu-wait 0|1: reduce host busy waits, possibly at the cost of elapsed time.\n"
        "           --target-factor-bits N\n"
        "           Explicit nonzero D locks D; explicit carrier-exponent (including 0) locks arithmetic.\n"
        "           --tune-ntt-profile FILE (repeatable): attach checked NTT summaries to ECM tune/merge.\n"
        "         --log FILE --log-level quiet|curve|phases|batches|debug (0..4)\n"
        "         Production console default: phases; readable file: batches. --dry-run --help\n"
        "         --factorize-hits [--gp gp.exe] [--factor-timeout 30]\n"
        "         --factor-only (skip optional prime-witness naming; raw factors may be composite)\n"
        "         --parallel auto|0|1|2 (measured auto, serial (default), or two in-flight CUDA curves)\n"
        "         Offline validation: --check-stage1-tune-profile FILE.toml\n"
        "Auto B2: --auto-b2 [--tune-profile FILE.toml] [--stage1-tune-file FILE.toml] [--lcm 1|12]\n"
        "         [--ecm-stage2-time-ratio-min R --ecm-stage2-time-ratio-max R]\n"
        "         [--auto-min-b2 B2 --auto-max-b2 B2] [--owner-budget-mb MB]\n"
        "         Ratio 0 disables that bound. The upper bound uses guarded estimated time.\n"
        "         --plan-only (does not consume tasks; may run startup calibration unless --short-calibration 0)\n"
        "Preplan: --preplan (--mersenne P | --number N) [--b1 B1] [--factor-digits LIST | --factor-bits LIST]\n"
        "         [--param auto|e|m0|m1|m2|m3]\n"
        "         [--target-factor-digits N | --target-factor-bits N] [--eds-gpu-tune-file FILE.jsonl]\n"
        "Tune: --tune ntt --device N [--tune-level 1..10] [--length-log2 3:27] [--tune-slices 1,4,16] [--tune-repeats 5]\n"
        "      [--tune-memory-mb 1024] [--tune-file stage2_tune.toml]\n"
        "      Requires a fixed Goldilocks backend; measures field convolution only.\n"
        "Queue: ECMSTAGE2=[AID,]k,b,n,c,save[,B2-or-zero][,skip][,count][,\"factors\"]\n"
        "       ECMSTAGE2N=[AID,]save[,B2-or-zero][,skip][,count][,\"factors\"]\n"
        "TOML v4: [shared] worktodo_file, finished_file, log_file;\n"
        "     [stage2] hardware, stage2_gpu_device, stage2_save_dir, checkpoint_dir, b2, d,\n"
        "     stage2_gpu_memory_mib, stage2_gpu_curve_workers, pack_zero, stage2_results_file, log_level.\n"
        "     debug_log=true enables separate diagnostics (debug_log_file).\n"
        "D=0 chooses automatically; count/curves=0 means all remaining; shortages are clamped.\n"
        "Queue only: resumes completed curves. Ctrl+C finishes current curve; twice stops now.\n"
        "Missing implicit TOML uses defaults. Worker overrides use the same keys in [worker.N].\n";
#endif
}

// Access known scalar fields in the engine's trusted structured output. Nested
// records are sliced first; keys are never obtained from external profile text.

static void bind_engine_options(Options &o) {
#ifdef ECM_STAGE2_OPENCL
    if(!o.tune.empty() || o.auto_b2 || !o.tune_profile.empty() || o.short_batch_tune || o.relocation ||
       (o.portable_cli.count("--auto-carrier")&&o.auto_carrier))
        throw std::runtime_error("OpenCL supports explicit B2, D or its basic planner; CUDA tune/Auto B2/relocation profiles are not applicable");
    if(o.portable_cli.count("--parallel") && o.parallel==ParallelMode::paired)
        throw std::runtime_error("OpenCL Stage2 does not support --parallel 2 (dual-slot CUDA mode)");
    if(o.child)o.tune_runtime=false; // CUDA profile machinery is disabled in the child.
    o.auto_carrier=false;
#endif
}

static int print_preplan(Options &o) {
    const ecm_stage2::preplan::Target target{o.preplan_mersenne,o.preplan_number};
    Big n;
    target.load(n.z);
    const unsigned bits = unsigned(mpz_sizeinbase(n.z,2));
    if(bits>ecm_stage2::max_input_bits)
        throw std::invalid_argument("CUDA Stage2 supports at most " + std::to_string(ecm_stage2::max_input_bits) +
                                    " bits; use the unified ecm stage2 --preplan for CPU planning");
    Record request;
    request.n.resize(mpz_sizeinbase(n.z,16) + 1);
    mpz_get_str(request.n.data(),16,n.z);
    request.n.pop_back();
    request.b1 = o.preplan_b1;
    request.edwards = o.preplan_param==ecm_stage2::preplan::edwards_param;
    if(o.preplan_digits && ecm_stage2::preplan::Tier{o.preplan_digits,true}.log2_factor()>=bits)
        throw std::invalid_argument("target factor must be smaller than the modulus width");
    // Native admission only uses the modulus and geometry. No saved point is constructed.
    const auto curve=request.edwards?std::string("Edwards AM"):
        "Montgomery PARAM"+std::to_string(o.preplan_param);
    std::cout << "ECM-ELF preplan | " << target.label(bits) << " | CUDA device " << o.device
              << " | " << curve << '\n' << std::flush;
    PreplanEstimate plan;
    std::string failure;
    try {select_auto(o,request,&plan);}
    catch(const std::exception& error) {failure=error.what();}
    const bool projection=plan.stage1_source=="stage1_edwards_production_projection" ||
        plan.stage1_source=="stage1_edwards_tune_projection";
    const auto source = plan.stage1_source == "stage1_production_tune" ? "NTT production tune" :
        plan.stage1_source == "stage1_ntt_throughput" ? "NTT tune" :
        plan.stage1_source == "stage1_edwards_production_projection" ? "Edwards NTT production projection" :
        plan.stage1_source == "stage1_edwards_tune_projection" ? "Edwards NAF tune projection" : "CGBN short tune";
    const auto model = plan.stage2_model == "auto_runtime_shape_mean" ? "matched runtime measurements" :
        plan.stage2_model == "auto_runtime_nearby_b2" ? "nearby runtime measurements, scaled" : plan.stage2_model.c_str();
    auto fixed = [](double value, int precision) {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::fixed << std::setprecision(precision) << value;
        return out.str();
    };
    auto seconds = [&](double value) { return fixed(value,value < .01 ? 6 : 2); };
    auto limit = [&](double value) {
        if(value==0)return std::string("off");
        if(value>=.01)return fixed(value,2)+'x';
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << std::setprecision(3) << value << 'x';
        return out.str();
    };
    constexpr double gib = 1073741824.;
    const bool selected=failure.empty() && o.b2!=0;
    const auto factor=o.preplan_digits?std::to_string(o.preplan_digits)+"-digit":
        fixed(plan.factor_bits?plan.factor_bits:o.factor_bits?o.factor_bits:
            ecm_stage2::probability::recommended_factor_bits(double(request.b1),bits),0)+"-bit";
    const auto stage1_device=o.stage1_tune_device<0?o.device:o.stage1_tune_device;
    const auto bound_text=ecm_stage2::preplan::bound_text;
    std::cout << "Using B1=" << bound_text(request.b1,2) << ", B2=" << (selected?bound_text(o.b2,3)+" (effective)":"-")
              << ", D=" << (selected?std::to_string(o.d):"-") << '\n';
    if(selected && !(plan.stage1_seconds>0))
        std::cout << "Provisional plan for a " << factor << " factor  [Stage 2 only]\n\n";
    else if(selected && plan.outside_ratio)
        std::cout << "Closest plan for a " << factor << " factor  [outside allowed ratio]\n\n";
    else
        std::cout << (selected?"Optimized for a ":"Target: ") << factor << " factor\n\n";
    std::cout << "Stage 1      ";
    if(plan.stage1_seconds>0) {
        std::cout << seconds(plan.stage1_seconds) << " s/curve  [" << source << ", CUDA device " << stage1_device
                  << ", batch " << plan.stage1_batch;
        if(projection)std::cout << ", source " << plan.stage1_source_bits << " bits / B1=" << bound_text(plan.stage1_source_b1,2);
        std::cout << ", amortized]\n";
    } else
        std::cout << "-  [CUDA device " << stage1_device << ": "
                  << (plan.stage1_unavailable.empty()?"throughput unavailable":plan.stage1_unavailable) << "]\n";
    std::cout << "Stage 2      ";
    if(selected && plan.stage2_seconds>0)std::cout << seconds(plan.stage2_seconds) << " s/curve  [" << model << "]\n";
    else std::cout << "-\n";
    std::cout << "Stage 2/1    ";
    if(plan.stage1_seconds>0 && plan.stage2_seconds>0)
        std::cout << limit(plan.stage2_seconds/plan.stage1_seconds) << "  [guarded " << limit(plan.stage2_guard/plan.stage1_seconds) << ", ";
    else
        std::cout << "-  [unverified, ";
    std::cout << "allowed " << limit(o.auto_ratio_min) << " - " << limit(o.auto_ratio_max) << "]\nStage 2 VRAM ";
    if(selected)std::cout << fixed(plan.required_free_bytes/gib,2) << " GiB required / " << fixed(plan.free_bytes/gib,2)
                          << " GiB available  [arena cap " << fixed(plan.arena_bytes/gib,2) << " GiB]\n";
    else std::cout << "-\n";
    if(o.preplan_param>0)
        std::cout << "Stage 2 compatibility: CUDA model only; PARAM" << o.preplan_param << " saves require a compatible executor.\n";
    if(!selected)std::cout << "Plan unavailable: " << (failure.empty()?"no admitted CUDA route":failure) << '\n';
    return selected && !plan.outside_ratio?0:2;
}

int driver(Options o, const ecm_stage2::LaunchConfig* launch) {
    if (o.help) { help(); return 0; }
    if (o.child) {
        if(o.frozen_publication && !o.ini.empty())
            throw std::runtime_error("Stage2 curve worker cannot combine a publication snapshot with --config");
        if(!o.frozen_publication) {
            // Direct diagnostic probes can invoke the internal worker without
            // its parent. Freeze their config before any curve work, too.
            const auto child_config=ecm_stage2::read_launch_config(o.ini,o.worker,executable());
            const auto settings = ecm_config::read_stage2(ecm_config::cli_entries(child_config.lines,o.worker,true));
            freeze_publication(o,settings,child_config.path);
            if (o.worker_cpu_affinity.empty()) o.worker_cpu_affinity = settings.shared_cpu_affinity;
            if (o.worker_cpu_isa.empty())
                o.worker_cpu_isa = o.cli_cpu_isa.empty() ? settings.shared_cpu_isa : o.cli_cpu_isa;
            if(!o.portable_cli.count("--groot-subtree")) {
                o.groot_subtree=settings.groot_subtree;
                o.groot_subtree_rules=ecm_stage2::parse_groot_subtree_policy(o.groot_subtree);
            }
        } else if (!o.cli_cpu_isa.empty()) {
            o.worker_cpu_isa = o.cli_cpu_isa;
        }
        ecm_platform::apply_worker_cpu_affinity(o.worker_cpu_affinity, !o.frozen_publication);
        ecm_platform::apply_worker_cpu_isa(o.worker_cpu_isa, !o.frozen_publication);
        bind_engine_options(o);
        if(o.queue_requested_b2 && (!o.fixed_queue_route || o.queue_requested_b2>o.b2))
            throw std::runtime_error("invalid requested B2 for fixed Stage2 queue route");
        if(!o.queue_phase_gate.empty() && (!o.fixed_queue_route ||
           _putenv_s("ECM_STAGE2_PHASE_GATE",o.queue_phase_gate.c_str())))
            throw std::runtime_error("cannot configure Stage2 queue phase gate");
        if((o.queue_workspace_lease && o.queue_phase_gate.empty()) ||
           _putenv_s("ECM_STAGE2_FTREE_LEASE",o.queue_workspace_lease?"1":""))
            throw std::runtime_error("cannot configure Stage2 queue workspace lease");
        configure_phase_experiment(o);
        return curve_worker(o);
    }
    if(o.frozen_publication || o.checkpoint_outcome || o.fixed_queue_route || o.queue_requested_b2 || !o.queue_phase_gate.empty() || o.queue_workspace_lease ||
       o.queue_gpu_start || o.queue_gpu_done || o.queue_gpu_input || !o.worker_cpu_affinity.empty() ||
       !o.worker_cpu_isa.empty() ||
       o.portable_cli.count("--stage2-worker-adjust") || o.portable_cli.count("--stage2-worker-learned-ratio"))
        throw std::runtime_error("Stage2 queue route arguments are internal to curve workers");
    if(o.stop_handle) {
        inherited_stop_event=reinterpret_cast<HANDLE>(static_cast<uintptr_t>(o.stop_handle));
        if(WaitForSingleObject(inherited_stop_event,0)==WAIT_FAILED)throw std::runtime_error("invalid inherited Stage2 stop event");
    }
    if(!o.check_stage1_profile.empty()) {
        if(!o.save.empty() || !o.worktodo.empty() || !o.tune.empty() || o.auto_b2 || o.plan_only || o.dry ||
           o.b2 || o.has_carrier || !o.tune_profile.empty())
            throw std::runtime_error("Stage1 profile validation is independent of curve/queue options");
        const auto p=ecm_stage2::tune::Stage1Profile::load(absolute_from(fs::current_path(),o.check_stage1_profile));
        std::cout<<"{\"type\":\"stage1_profile_checked\",\"samples\":"<<p.samples.size()<<",\"valid\":true}"<<std::endl;
        return 0;
    }
    if(o.tune_child)throw std::runtime_error("ecm-tune-worker requires the internal curve-worker mode");
    if(o.preplan) {
        if(stage2_backend::opencl || o.gpu_backend=="opencl")throw std::invalid_argument("preplan requires CUDA");
        if(!o.save.empty() || !o.worktodo.empty() || !o.tune.empty() || o.plan_only || o.dry || o.once ||
           !o.results.empty() || o.cost_device_info || o.b2 || o.b2_min || o.relocation)
            throw std::invalid_argument("preplan requires a target and Auto B2 only, without queue or curve options");
        if((o.preplan_mersenne!=0)==!o.preplan_number.empty() || o.preplan_b1<2 || (o.preplan_digits && o.factor_bits))
            throw std::invalid_argument("preplan requires --mersenne or --number, B1 >= 2 and one target factor unit");
        o.auto_b2=true;
    } else if(o.preplan_mersenne || !o.preplan_number.empty() || o.preplan_b1 || o.preplan_digits || o.portable_cli.count("--param"))
        throw std::invalid_argument("target and B1 options require --preplan");
    if(o.auto_ratio_max && o.auto_ratio_min>o.auto_ratio_max)
        throw std::runtime_error("Auto B2 time ratio minimum exceeds maximum");
    if(!o.stage1_tune_config.empty() || o.stage1_tune_device>=0)
        throw std::runtime_error("internal Stage1 tune options require the curve worker");
    if(o.auto_b2&&o.b2)throw std::runtime_error("explicit --auto-b2 conflicts with nonzero --b2");
    const fs::path cwd = fs::current_path();
    ecm_stage2::LaunchConfig standalone;
    if (!launch) {
        standalone=ecm_stage2::read_launch_config(o.ini,o.worker,executable());
        launch=&standalone;
    }
    const auto& ini=launch->path;
    const auto& lines=launch->lines;
    const auto s=ecm_config::read_stage2(ecm_config::cli_entries(lines,o.worker,true));
    o.worker_cpu_affinity = s.shared_cpu_affinity;
    o.worker_cpu_isa = o.cli_cpu_isa.empty() ? s.shared_cpu_isa : o.cli_cpu_isa;
    // The unified preplan runs CPU forecasting in this process after CUDA.
    // Leave the inherited CPU pool available for that worker's own binding.
    if(!o.preplan)ecm_platform::apply_worker_cpu_affinity(o.worker_cpu_affinity);
    ecm_platform::apply_worker_cpu_isa(o.worker_cpu_isa);
    const bool shared_output=ecm_config::toml_document_version(lines)>=3;
    std::vector<const char*> inherited;
    if(o.save.empty())inherited.push_back("finished"); // Queue collision protection.
    if(o.device<0 && s.device<0)inherited.push_back("device");
    if(s.save_dir.empty())inherited.push_back("tmp_dir");
    if(o.log_level<0 && s.log_level<0)inherited.push_back("verbose");
    if(!o.has_stage1_exponent)inherited.push_back("lcm");
    EcmQueueConfig cfg;
    ecm_queue_config_project(lines,ini.u8string(),o.worker,cfg,inherited);
    const int selected_device=o.device<0?(s.device<0?cfg.device:s.device):o.device;
#if !defined(ECM_STAGE2_MODULE)
    const auto dispatch_args=o.dispatch_row?
        L" --stage2-dispatch-row "+std::to_wstring(*o.dispatch_row):std::wstring{};
    if (auto routed=ecm_gpu::route(executable().parent_path(),true,!stage2_backend::opencl,
                                  o.gpu_backend.empty()?s.gpu_backend:o.gpu_backend,selected_device,dispatch_args))
        return *routed;
#endif
    bind_engine_options(o);
    if(o.cost_device_info) {
        if(!o.save.empty()||!o.worktodo.empty()||!o.tune.empty()||o.auto_b2||o.plan_only||o.dry||o.b2||o.has_carrier||!o.tune_profile.empty())
            throw std::runtime_error("--cost-device-info is independent of curve/queue options");
        EcmStage2DeviceInfo info;if(ecm_gpu_stage2_device_info(selected_device,&info))throw std::runtime_error("cannot query cost-profile device");
        std::cout<<"{\"type\":\"cost_device\",\"uuid_hex\":\""<<info.uuid_hex<<"\",\"major\":"<<info.major<<",\"minor\":"<<info.minor
            <<",\"runtime\":"<<info.runtime<<",\"driver\":"<<info.driver<<",\"fixed_mode\":"<<info.fixed_mode<<",\"outer_unroll_u\":"<<info.outer_unroll_u
            <<",\"free_bytes\":"<<info.free_bytes<<",\"total_bytes\":"<<info.total_bytes<<"}"<<std::endl;return 0;
    }
    if (o.tune.empty() && o.tune_options) throw std::runtime_error("tune options require --tune ntt|ecm");
    if (!o.tune.empty() && ((o.tune != "ntt" && o.tune!="ecm") || !o.save.empty() || !o.worktodo.empty() ||
        o.b2 || o.has_d || o.selection || o.dry || o.plan_only || o.once || o.auto_b2 || !o.tune_profile.empty() || o.has_carrier))
        throw std::runtime_error("--tune ntt|ecm is independent of save/queue/curve planning options; ECM accepts --tune-save");
    if(o.tune=="ntt" && (!o.tune_save.empty() || !o.tune_worktodo.empty() || o.tune_carrier || !o.tune_ds.empty() || !o.tune_b2s.empty() || !o.tune_exponents.empty() || o.has_tune_max_batches || o.has_tune_tail_samples || !o.tune_merge.empty() || !o.tune_ntt_profiles.empty()))throw std::runtime_error("ECM tune grid/merge options require --tune ecm");
    if(o.tune=="ecm" && o.has_tune_lengths)throw std::runtime_error("length-log2 requires --tune ntt");
    if(o.tune=="ecm" && o.has_tune_slices)throw std::runtime_error("tune-slices requires --tune ntt");
    if(o.tune=="ecm" && o.has_tune_memory)throw std::runtime_error("ECM tune uses batch/arena/owner budgets; tune-memory-mb requires --tune ntt");
    if (o.plan_only && o.dry) throw std::runtime_error("choose --plan-only or --dry-run");
    const PackZeroDefaults pack_defaults{s.has_pack_zero,s.pack_zero};
    configure_pack_zero(o,&pack_defaults);
    const HostWaitDefaults wait_defaults{s.has_low_cpu_wait,s.low_cpu_wait};
    configure_host_wait(o,&wait_defaults);
    const fs::path base = ini.parent_path();
    const PointBackendDefaults point_defaults{s.has_baby_backend,s.has_giant_backend,s.baby_backend,s.giant_backend,s.has_seed_backend,s.seed_backend};
    configure_s4_backend(o,s.has_reduce_backend,s.reduce_backend);
    configure_point_backends(o,&point_defaults);
#ifndef ECM_STAGE2_OPENCL
    if(s.has_type20_products && _putenv_s("NTT_STAGE2_TYPE20",s.type20_products?"1":"0"))
        throw std::runtime_error("cannot configure type20_products");
    if(s.has_type20_ladder && _putenv_s("NTT_STAGE2_TYPE20_LADDER",s.type20_ladder?"1":"0"))
        throw std::runtime_error("cannot configure type20_ladder");
#endif
    if(!o.portable_cli.count("--auto-carrier"))o.auto_carrier=s.auto_carrier;
    if(!o.portable_cli.count("--prediction-policy"))o.prediction_policy=s.prediction_policy;
    if(!o.portable_cli.count("--tune-arithmetic"))o.tune_arithmetic=s.tune_arithmetic;
    if(!o.portable_cli.count("--tune-runtime"))o.tune_runtime=s.tune_runtime;
    if(!o.portable_cli.count("--parallel"))o.parallel=ParallelMode(s.parallel);
    o.parallel_workspace=unsigned(s.parallel_workspace);
    o.parallel_tune_curves=s.parallel_tune_curves;
    if(!o.portable_cli.count("--tune-runtime-samples"))o.runtime_samples=s.cpu_tune_repeat_max;
    if(!o.portable_cli.count("--tune-min-repeats"))o.tune_min_repeats=s.cpu_tune_repeat_min;
    if(o.tune_min_repeats>o.runtime_samples)throw std::runtime_error("cpu_tune_repeat_min must not exceed cpu_tune_repeat_max");
    if(o.prediction_policy!="model" && o.prediction_policy!="paired")throw std::runtime_error("prediction-policy must be model or paired");
    if(o.tune_arithmetic!="both" && o.tune_arithmetic!="generic" && o.tune_arithmetic!="mersenne")throw std::runtime_error("tune-arithmetic must be both, generic or mersenne");
    if(!o.portable_cli.count("--tune-ignore"))o.tune_ignore=s.tune_ignore;
    if(!o.portable_cli.count("--tune-budget-seconds"))o.tune_budget=s.tune_budget;
    if(!o.portable_cli.count("--tune-warmup"))o.tune_warmup=s.tune_warmup;
    if(!o.portable_cli.count("--short-calibration-seconds"))o.short_budget=s.short_budget;
    if(!o.portable_cli.count("--short-calibration"))o.short_calibration=!o.preplan && s.short_calibration;
    if(!o.portable_cli.count("--short-ntt-batch-tune"))o.short_batch_tune=s.short_batch_tune;
    configure_phase_experiment(o);
    if(!o.portable_cli.count("--ntt-counts"))o.ntt_counts=s.ntt_counts;
#ifndef ECM_STAGE2_OPENCL
    if(!o.portable_cli.count("--relocation"))o.relocation=s.relocation;
    if(!o.portable_cli.count("--giant-chain"))o.giant_chain=s.giant_chain;
    if(!o.portable_cli.count("--giant-tail-balance"))o.giant_tail_balance=s.giant_tail_balance;
    if(!o.portable_cli.count("--groot-layout"))o.groot_layout=ecm_config::automatic_boolean(s.groot_balanced,"stage2_groot_balanced");
    if(!o.portable_cli.count("--b2-round-chain")) {
        o.b2_round_chain=s.b2_round_chain && (s.has_b2_round_chain || (!o.relocation && o.tune!="ecm" && !o.tune_child));
        if(s.has_b2_round_chain)o.portable_cli.insert("--b2-round-chain");
    }
#endif
    configure_giant_policy(o);
    if(o.b2_round_chain && (o.tune=="ecm" || o.tune_child))throw std::runtime_error("B2 rounding is not an ECM calibration grid; disable --b2-round-chain for tune");
    if(o.relocation && (o.tune=="ecm" || o.tune_child))throw std::runtime_error("relocation does not collect legacy ECM tune samples; use --relocation 0 for --tune ecm");
    if(!o.portable_cli.count("--tune-error-limit"))o.tune_error=s.tune_error;
    if(!o.preplan_digits && !o.portable_cli.count("--target-factor-bits"))o.factor_bits=s.factor_bits;
    if(!o.portable_cli.count("--tune-condition-tag"))o.condition_tag=s.condition_tag;
    ecm_stage2::tune::portable::Ignore::parse(o.tune_ignore);
    if(o.tune_error>1 || o.factor_bits==1)throw std::runtime_error("invalid portable tune error/factor size");
    if(o.log_level<0)o.log_level=s.log_level<0?(ecm_gpu_stage2_default_log_level()==stage2_log::debug ? stage2_log::debug : (cfg.verbose?stage2_log::phases:stage2_log::curve)):s.log_level;
    o.debug_log=o.debug_log||s.debug_log||o.log_level==stage2_log::debug;
    if(ecm_gpu_stage2_default_log_level()!=stage2_log::debug)o.log_level=std::min(o.log_level,static_cast<int>(stage2_log::batches));
    if(ecm_gpu_stage2_set_log_level(o.log_level))throw std::runtime_error("engine rejected log level (development requires debug)");
    stage2_log::level=o.log_level;
    if(ecm_gpu_stage2_check_configuration())throw std::runtime_error("Stage2 engine configuration rejected");
    if(s.factorize_hits)o.factorize_hits=true;
    if(s.factor_only)o.factor_only=true;
    if(o.factor_only && _putenv_s("NTT_NAME_HITS","0"))throw std::runtime_error("cannot disable optional prime-witness naming");
    o.auto_b2=o.preplan || ((o.auto_b2||s.auto_b2) && !cfg.b2_ratio);
    if(!o.auto_min)o.auto_min=s.auto_min;if(!o.auto_max)o.auto_max=s.auto_max;
    if(!o.has_owner){if(s.has_owner)o.owner_mb=s.owner_mb;else if(const char *v=std::getenv("NTT_FOLD_DEVICE_MAX_MB"))o.owner_mb=ecm_stage2::cost::integer(v);}
    if(o.owner_mb>ecm_config::limits::stage2_stage2_fold_mb_maximum)throw std::runtime_error("invalid owner budget");
    if(!o.has_stage1_exponent)o.stage1_exponent=cfg.scalar_construction=="12"?"choose12":"lcm";
    if(!o.has_ratio)o.ratio_adjust=s.ratio_adjust;
    o.adjust_enabled=s.adjust_enabled;
    if(!o.portable_cli.count("--ecm-stage2-time-ratio-min"))o.auto_ratio_min=s.auto_ratio_min;
    if(!o.portable_cli.count("--ecm-stage2-time-ratio-max"))o.auto_ratio_max=s.auto_ratio_max;
    if(o.auto_ratio_max && o.auto_ratio_min>o.auto_ratio_max)
        throw std::runtime_error("Auto B2 time ratio minimum exceeds maximum");
    if(!o.has_gp && !s.gp.empty())o.gp=s.gp;
    if(!o.has_factor_timeout)o.factor_timeout=static_cast<unsigned>(s.factor_timeout);
    freeze_publication(o,s,ini);
    if(!stage2_backend::opencl && !o.portable_cli.count("--weighted-ntt"))o.weighted_ntt=s.weighted_ntt;
    configure_weighted_ntt(o);
    if(!o.portable_cli.count("--two-axis-ntt"))o.ntt_two_axis=s.ntt_two_axis;
    if(!o.portable_cli.count("--groot-subtree")) {
        o.groot_subtree=s.groot_subtree;
        o.groot_subtree_rules=ecm_stage2::parse_groot_subtree_policy(o.groot_subtree);
    }
    configure_two_axis_ntt(o);
    if(!o.tune_profile.empty())o.tune_profile=absolute_from(cwd,o.tune_profile).string();
    else if(shared_output) {
        if(!s.shared_tune_file.empty())o.tune_profile=absolute_from(base,s.shared_tune_file).string();
        else if(!stage2_backend::opencl)o.tune_runtime=false;
    }
    else if(!s.tune_profile.empty())o.tune_profile=absolute_from(base,s.tune_profile).string();
    else {
        const auto shared=absolute_from(base,"tune.toml"), legacy=absolute_from(base,"stage2_ecm_tune.toml");
        o.tune_profile=(fs::is_regular_file(shared) || !fs::is_regular_file(legacy)?shared:legacy).string();
    }
#ifdef ECM_STAGE2_OPENCL
    // Shared TOML may contain CUDA tuning defaults. Never consume or overwrite
    // those profiles under a different engine identity.
    // Set these only in the actual OpenCL queue owner. Its isolated children
    // inherit the chosen worker's settings, including explicit CLI tune flags.
    auto point_env=[](const char* name,const std::string& value){
        if(_putenv_s(name,value.c_str()))throw std::runtime_error(std::string("cannot configure ")+name);
    };
    point_env("ECM_OPENCL_CONFIG_PLAN",s.opencl_point_plan);
    if(s.opencl_point_chunk)point_env("ECM_OPENCL_POINT_CHUNK",std::to_string(s.opencl_point_chunk));
    if(s.opencl_point_group)point_env("ECM_OPENCL_POINT_GROUP",std::to_string(s.opencl_point_group));
    if(s.opencl_point_window)point_env("ECM_OPENCL_POINT_WINDOW",std::to_string(s.opencl_point_window));
    if(!s.opencl_short_point_batch)point_env("ECM_OPENCL_SHORT_POINT_BATCH","0");
    fs::path native_profile;
    if(o.tune_runtime && !s.opencl_tune_profile.empty() && s.opencl_point_plan=="auto"){
        native_profile=absolute_from(base,s.opencl_tune_profile);
        if(native_profile.extension()!=".toml" ||
           ecm_io::same_file_resource(native_profile,ini) ||
           (shared_output && !s.shared_tune_file.empty() &&
            ecm_io::same_file_resource(native_profile,absolute_from(base,s.shared_tune_file))) ||
           (!o.tune_profile.empty() && ecm_io::same_file_resource(native_profile,fs::path(o.tune_profile))))
            throw std::runtime_error("OpenCL tune requires its own .toml profile");
    }
    if(_wputenv_s(L"ECM_OPENCL_RUNTIME_PROFILE",native_profile.c_str()))throw std::runtime_error("cannot configure OpenCL tune profile");
    point_env("ECM_OPENCL_RUNTIME_REPEATS",std::to_string(o.tune_min_repeats));
    point_env("ECM_OPENCL_RUNTIME_BUDGET",std::to_string(o.runtime_samples));
    o.relocation=false;
    o.tune_profile.clear();o.tune_runtime=false;o.short_batch_tune=false;o.auto_carrier=false;o.auto_b2=false;
    o.parallel=ParallelMode::serial;
#endif
    if(!o.stage1_tune_file.empty())o.stage1_tune_file=absolute_from(cwd,o.stage1_tune_file).string();
    else if(!s.stage1_tune_file.empty())o.stage1_tune_file=absolute_from(base,s.stage1_tune_file).string();
    else o.stage1_tune_file=o.tune_profile;
    if(o.auto_b2) {
        if(fs::is_regular_file(ini)) {
            // The Stage2 launch snapshot defers Stage1-only values.
            std::vector<ecm_config::TomlLine> stage1_lines;
            if(!ecm_config::read_toml(ini.string(),stage1_lines,ecm_config::TomlReadMode::Stage1,
                nullptr,nullptr,o.worker))throw std::runtime_error("cannot read Stage1 tune configuration");
            const auto stage1=ecm_config::read_stage1(ecm_config::cli_entries(stage1_lines,o.worker));
            o.stage1_tune_config=ini.string();
            o.stage1_tune_device=stage1.device;
            if(o.preplan && o.preplan_param==ecm_stage2::preplan::automatic_param)
                o.preplan_param=ecm_stage2::preplan::curve_param(stage1.param);
            o.stage1_tune_max_batch=unsigned(stage1.ntt_max_batch);
            o.stage1_tune_memory_mib=unsigned(stage1.ntt_memory_mib);
            if(!o.has_stage1_exponent)o.stage1_exponent=stage1.scalar_construction=="12"?"choose12":"lcm";
        }
        if(!o.stage1_tune_file.empty() && (upper(fs::path(o.stage1_tune_file).extension().string())!=".TOML" ||
            ecm_io::same_file_resource(fs::path(o.stage1_tune_file),ini)))
            throw std::runtime_error("Auto B2 requires a Stage1 tune .toml distinct from the configuration");
    }
    if(o.preplan && o.preplan_param==ecm_stage2::preplan::automatic_param)o.preplan_param=0;
    const int device = selected_device;
    const uint64_t d = o.has_d ? o.d : s.d;
    o.device=device;o.d=d;o.has_d=d!=0;
    validate_groot_layout(o);
    if (device < 0 || (d && (d < 6 || d % 2))) throw std::runtime_error("device must be >=0; D must be even and >=6");
    const uint64_t batch = o.has_batch ? o.batch : s.batch, arena = o.has_arena ? o.arena : s.arena;
    o.arena=arena;
    o.batch=batch;
    if (batch < ecm_config::limits::stage2_stage2_batch_mb_minimum || batch > ecm_config::limits::stage2_stage2_batch_mb_maximum || arena > ecm_config::limits::stage2_stage2_arena_mb_maximum) throw std::runtime_error("invalid Stage2 memory budget in MB");
    _putenv_s("NTT_FOLD_DEVICE_MAX_MB",std::to_string(o.owner_mb).c_str());
    _putenv_s("NTT_S4_BATCH_MB", std::to_string(batch).c_str());
    _putenv_s("NTT_S4_SHORT_BATCH_TUNE",o.short_batch_tune?"1":"");
    if (arena) _putenv_s("NTT_ARENA_CAP_KB", std::to_string(arena * 1024).c_str());
    if (o.preplan) return print_preplan(o);
    const auto paths=task_paths(o,cwd,ini,s,cfg,shared_output);
    const auto &worktodo=paths.worktodo,&tmp=paths.tmp,&finished=paths.finished,&results=paths.results,
               &log=paths.log,&legacy_progress=paths.legacy_progress,&progress_dir=paths.progress_dir;
    if (!o.tune.empty()) {
        if(o.tune_level && o.tune=="ntt") {
            const auto effort=ecm_stage2::tune::effort(o.tune_level);
            if(!o.has_tune_lengths){o.tune_first=effort.first;o.tune_last=effort.last;}
            if(!o.has_tune_repeats)o.tune_repeats=effort.repeats;
            if(!o.has_tune_slices)o.tune_slices.assign(effort.slices.begin(),effort.slices.end());
        }
        const fs::path destination = o.tune_file.empty()
            ? (o.tune_profile.empty()?absolute_from(base,"tune.toml"):fs::path(o.tune_profile))
            : absolute_from(cwd,o.tune_file);
        auto same_path = [&](const fs::path &other) {
            std::error_code error;
            if (fs::equivalent(destination, other, error) && !error) return true;
            return upper(destination.lexically_normal().string()) == upper(other.lexically_normal().string());
        };
        const bool toml=upper(destination.extension().string())==".TOML";
        if (!toml && upper(destination.extension().string()) != ".JSONL")
            throw std::runtime_error("tune-file must use the .toml or .jsonl extension");
        if (same_path(executable()) || same_path(engine_image()) || same_path(ini) || same_path(worktodo) || same_path(finished) ||
            same_path(results) || same_path(legacy_progress) || (!log.empty() && same_path(log)) ||
            (!o.debug_file.empty() && same_path(fs::path(o.debug_file))) || (!o.tune_save.empty() && same_path(absolute_from(cwd,o.tune_save))) ||
            (!o.tune_worktodo.empty() && same_path(absolute_from(cwd,o.tune_worktodo))) ||
             (!toml && !o.tune_profile.empty() && same_path(fs::path(o.tune_profile))))
            throw std::runtime_error("tune-file must differ from executable, config, queue and result files");
        for(const auto &input:o.tune_merge)if(same_path(absolute_from(cwd,input)))
            throw std::runtime_error("tune-file must differ from merge inputs");
        for(const auto &input:o.tune_ntt_profiles)if(same_path(absolute_from(cwd,input)))
            throw std::runtime_error("tune-file must differ from NTT inputs");
        if(o.tune=="ecm") {
            if(!toml)throw std::runtime_error("ECM tune requires a .toml profile");
            if(!o.tune_merge.empty()){merge_portable_tune(o,destination);return 0;}
            run_portable_tune(o,TaskDefaults{s.b2,s.arena,s.owner_mb},destination,worktodo,tmp);return 0;
        }
        if(toml){run_portable_ntt(o,destination);return 0;}
        if (!destination.parent_path().empty()) fs::create_directories(destination.parent_path());
        const fs::path partial(destination.string() + ".partial." + std::to_string(GetCurrentProcessId()));
        std::ofstream output(partial, std::ios::binary | std::ios::trunc);
        if (!output) throw std::runtime_error("cannot write tune-file: " + partial.string());
        const auto binary_hash = ecm_stage2::sha256_file(engine_image());
        const auto manifest = engine_image().parent_path() / "build_manifest.json";
        const auto manifest_hash = fs::is_regular_file(manifest) ? ecm_stage2::sha256_file(manifest) : "";
        if(toml)output << "# ECM Stage2 tuning data. Times in seconds; capacities in bytes.\n"
            << "[profile]\nformat = 2\nunit = \"field_convolution\"\nmin_log2 = " << o.tune_first
            << "\nmax_log2 = " << o.tune_last << "\nrepeats = " << o.tune_repeats << "\neffort_level = " << o.tune_level << '\n';
        else output << "{\"type\":\"profile\",\"schema\":2,\"unit\":\"field_convolution\""
               << ",\"min_log2\":" << o.tune_first << ",\"max_log2\":" << o.tune_last
               << ",\"repeats\":" << o.tune_repeats << ",\"effort_level\":" << o.tune_level << "}\n";
        const auto env=tune_environment();
        if(toml) {
            output<<"slices = [";for(size_t i=0;i<o.tune_slices.size();++i){if(i)output<<", ";output<<o.tune_slices[i];}output<<"]\n";
            output<<"\n[policy]\naccounting = \"cuda_events_two_forward_product_inverse_v1\"\n\n[policy.environment]\n";
            for(const auto &entry:env)output<<entry.first<<" = "<<entry.second<<'\n';
        } else {
            output<<"{\"type\":\"policy\",\"accounting\":\"cuda_events_two_forward_product_inverse_v1\",\"slices\":[";
            for(size_t i=0;i<o.tune_slices.size();++i){if(i)output<<',';output<<o.tune_slices[i];}
            output<<"],\"environment\":{";size_t i=0;for(const auto &entry:env){if(i++)output<<',';output<<ecm_results::json::quote(entry.first)<<':'<<entry.second;}output<<"}}\n";
        }
        struct TuneOutput {std::ofstream &file;bool toml;};
        TuneOutput tune_output{output,toml};
        auto sink = [](const char *json, void *ctx) {
            auto &writer = *static_cast<TuneOutput *>(ctx);
            auto &out=writer.file;
            out << (writer.toml ? ecm_stage2::tune::table(json,true) : std::string(json)+"\n"); out.flush();
            if (!out) throw std::runtime_error("tune profile write failed");
            std::cout << json << std::endl;
        };
        const int code = ecm_gpu_stage2_tune_ntt_batches(device, o.tune_first, o.tune_last, o.tune_repeats,
            o.tune_memory_mb * 1048576,o.tune_slices.data(),o.tune_slices.size(),sink,&tune_output,o.tune_warmup);
        if (code) throw std::runtime_error("tune failed or measured no shapes; partial profile retained: " + partial.string());
        if (binary_hash != ecm_stage2::sha256_file(engine_image()) ||
            (!manifest_hash.empty() && manifest_hash != ecm_stage2::sha256_file(manifest)))
            throw std::runtime_error("tune binary/build manifest changed; partial profile retained");
        output.flush(); if (!output) throw std::runtime_error("tune profile flush failed");
        output.close(); if (!output) throw std::runtime_error("tune profile close failed");
        if (!MoveFileExW(partial.c_str(), destination.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            throw std::runtime_error("cannot publish tune profile; partial profile retained: " + partial.string());
        std::cout << "tune_complete: profile=" << destination.string() << std::endl;
        return 0;
    }
    return run_tasks(std::move(o),paths,
                     {cfg.b2_ratio,cfg.worktodo_priority,cfg.worktodo_skip,cfg.finished,shared_output,s.prp_cf_auto,&lines},
                     {s.b2,s.arena,s.owner_mb});
}

} // namespace s2prod

#include "ecm/platform/cuda_loading.h"
int ecm_stage2::run_gpu_stage2(int argc, char **argv, const ecm_stage2::LaunchConfig* launch) {
#ifndef ECM_STAGE2_OPENCL
    ecm_cuda_default_module_loading();
#else
    for(int i=1;i<argc;++i)if(std::string(argv[i])=="--list-devices")return ecm_opencl_stage2_list_devices();
#endif
    for (int i=1;i<argc;++i) if (std::string(argv[i])=="--version") {
        std::cout<<ecm_program::name<<' '<<ecm_program::version<<std::endl;return 0;
    }
    for (int i=1;i<argc;++i) if (std::string(argv[i])=="--gui-queue-protocol") {
        std::puts("ECM_QUEUE_OWNER=1"); return 0;
    }
    try { return s2prod::driver(s2prod::arguments(argc, argv),launch); }
    catch (const std::exception &e) {
        const std::string message=std::string(stage2_backend::executable)+": "+e.what();
        std::cerr<<message<<std::endl;
        const auto preplan=std::any_of(argv+1,argv+argc,[](const char* arg){return std::string_view(arg)=="--preplan";});
        if(!preplan)try {s2prod::append_fatal_log(message);}catch(...){}
        return 2;
    }
}

#if !defined(ECM_STAGE2_MODULE)
#ifdef ECM_STAGE2_COMBINED
extern "C" __declspec(dllexport) void ecm_combined_stage2_worker() {}
#endif

int main(int argc, char **argv) {
#ifdef ECM_STAGE2_COMBINED
    return ecm_stage2::run_combined_stage2(argc,argv,ecm_stage2::run_gpu_stage2);
#else
    return ecm_stage2::run_gpu_stage2(argc,argv,nullptr);
#endif
}
#endif
