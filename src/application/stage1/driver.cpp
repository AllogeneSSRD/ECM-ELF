#include "driver.h"
#include "application/worker_dispatch.h"
#if defined(ECM_STAGE1_DLL_PILOT)
#include "application/backend_module.h"
#endif
#if defined(ECM_STAGE1_MODULE_WORKER)
#include "ecm/platform/fingerprint.h"
#include "ecm/platform/windows_image.h"
#include "ecm/stage1/module_abi.h"
#if !defined(ECM_HAS_CUDA_STAGE1)
#include "opencl/runtime/cgbn_opencl.h"
#endif
#endif
#include "ecm/platform/cuda_loading.h"
#include "ecm/platform/gpu_worker.h"
#include "common/group_order/backends.h"
#include "ecm/io/results.h"
#include "ecm/io/save.h"
#include "ecm/platform/log_file.h"
#include "arguments.h"
#include "io/files.h"
#include "normalize.h"
#include "platform/cpu_affinity.h"
#include "ecm/platform/cpu_isa.h"
#include "cpu/gwnum/gwnum_fft_tune.h"
#include "cpu/stage2/polymult_tune.h"
#include "cpu/gwnum/stage1_tune.h"
#include "sync/p95.h"
#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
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
#include "io/worktodo.h"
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

#include "xdna/stage1/montgomery/workflow.h"
#if ECM_HAS_CUDA_STAGE1
#include "cuda/stage1/ntt/workflow.h"
#elif !defined(ECM_STAGE1_DLL_PILOT)
#include "opencl/stage1/edwards/workflow.h"
#include "opencl/stage1/montgomery/workflow.h"
#if ECM_HAS_OPENCL_STAGE1_NTT
#include "opencl/stage1/ntt/workflow.h"
#endif
#endif

using ecm_stage1_app::get_exe_dir_local;
using ecm_stage1_app::resolve_rel_local;
using ecm_stage1::run_stage1_task;
using ecm_stage1::Stage1Options;

namespace ecm_stage1 {

Stage1Entry select_stage1_entry(const Selection& selection) {
    if (selection.target == ExecutionTarget::Npu)
        return ecm_xdna_stage1::run_param3;
    if (selection.target == ExecutionTarget::Cpu)
        return selection.curve == CurveModel::Edwards ? ecm_cpu_stage1::run_edwards_stage1
                                                      : ecm_cpu_stage1::run_mont_stage1;
#if ECM_HAS_CUDA_STAGE1
    if (selection.gpu_algorithm == GpuAlgorithm::Ntt)
        return ecm_cuda_stage1::run_ntt_stage1;
#if !defined(ECM_CUDA_STAGE1_NTT_ONLY)
    if (selection.gpu_algorithm == GpuAlgorithm::Thread)
        return ecm_cuda_stage1::run_edwards_thread_stage1;
#endif
#if defined(ECM_CUDA_STAGE1_NO_CGBN)
    return nullptr; // The selection validator rejects unbuilt backends.
#else
    return selection.curve == CurveModel::Edwards ? ecm_cuda_stage1::run_edwards_stage1
                                                  : ecm_cuda_stage1::run_mont_stage1;
#endif
#elif defined(ECM_STAGE1_DLL_PILOT)
    return nullptr; // The loaded backend owns the GPU command.
#else
#if ECM_HAS_OPENCL_STAGE1_NTT
    if (selection.gpu_algorithm == GpuAlgorithm::Ntt)
        return ecm_opencl_stage1::run_ntt_stage1;
#endif
    return selection.curve == CurveModel::Edwards ? ecm_opencl_stage1::run_edwards_stage1
                                                  : ecm_opencl_stage1::run_mont_stage1;
#endif
}
} // namespace ecm_stage1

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
ecm_stage1::TaskDependencies ecm_stage1_app::stage1_tasks(const Stage1Options& options) {
    return {ecm_stage1::select_stage1_entry(options.execution.selection), stage1_build_identity,
            edwards_get_naf_w, ecm_stage1::defer_gpu_checkpoint_validation,
            ecm_cpu_stage1::freeze_cpu_implementation_policy};
}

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

#if defined(ECM_STAGE1_MODULE_WORKER)
int ecm_stage1_app::run(int argc, char** argv, const ecm_stage1_module_request& request) {
#else
int ecm_stage1_app::run(int argc, char** argv, [[maybe_unused]] bool explicit_stage1) {
#endif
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
        if (input.has("--cpu-isa")) config.shared_cpu_isa = input.cpu_isa;
        try {
            ecm_platform::apply_worker_cpu_isa(config.shared_cpu_isa);
        } catch (const std::exception& failure) {
            std::cerr << failure.what() << '\n';
            return 1;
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
        if (settings.options.execution.worker_cpu_count) {
            auto cpus = ecm_config::affinity_indices(settings.config.shared_cpu_affinity);
            const auto layout = ecm_platform::cpu_pool_layout(cpus);
            if (settings.options.execution.selection.target == ecm_stage1::ExecutionTarget::Cpu) {
                auto& ordered = settings.options.execution.affinity_cpus;
                ordered.clear();
                for (auto cpu : cpus)
                    if (std::find(ordered.begin(), ordered.end(), cpu) == ordered.end())
                        ordered.push_back(cpu);
            }
            if (layout)
                std::cout << "CPU Stage1: P/E threads=[" << layout->threads[0] << ',' << layout->threads[1]
                          << "] SMT extra=[" << layout->smt_extra[0] << ',' << layout->smt_extra[1] << "]" << std::endl;
        }
        ecm_platform::apply_worker_cpu_isa(settings.config.shared_cpu_isa);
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
            if (explicit_stage1)
                ecm_cli::route_stage1(ECM_HAS_CUDA_STAGE1 != 0, backend, argc, argv);
#endif
            std::wstring command;
#ifdef _WIN32
            if (explicit_stage1)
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
    const auto& execution = opt.execution;
    std::cout << "ecm driver starting\n  curve_model: "
              << ecm_stage1::curve_model_name(execution.selection.curve) << ", execution_target: "
              << ecm_stage1::execution_target_name(execution.selection.target)
              << ", gpucurves=" << task.curves
              << ", ckpt=" << opt.persistence.ckpt_ms / 1000.0
              << "s, device=" << execution.device_index
              << ", group_order=" << (input.print_group_order ? "on" : "off") << std::endl;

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
