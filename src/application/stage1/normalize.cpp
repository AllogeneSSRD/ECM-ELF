#include "application/stage1/normalize.h"
#include "io/expression.h"
#include "io/files.h"
#include "ecm/stage1/gpu_backend.h"
#include "common/stage1/sigma.h"
#include "ecm/stage1/ntt_target.h"
#include "ecm/io/save.h"
#include "application/stage1/arguments.h"
#include "io/config.h"
#include "io/stage1_checkpoint.h"
#include "io/worktodo.h"
#include "xdna/stage1/montgomery/workflow.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <regex>
#include <sstream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif
#ifndef ECM_HAS_CUDA_STAGE1
#define ECM_HAS_CUDA_STAGE1 0
#endif
#if ECM_HAS_CUDA_STAGE1
#include "cuda/stage1/edwards/api.h"
#include "cuda/stage1/ntt/tune.h"
#include "cuda/stage1/montgomery/api.h"
#else
#include "opencl/stage1/edwards/workflow.h"
#if ECM_HAS_OPENCL_STAGE1_NTT
#include "opencl/ntt/mersenne.h"
#endif
#endif
namespace ecm_stage1_app {


static std::filesystem::path stage1_checkout_root(std::filesystem::path path) {
    for (; !path.empty(); path = path.parent_path()) {
        std::error_code error;
        if (std::filesystem::exists(path / ".git", error) &&
            std::filesystem::is_regular_file(path / "config/ecm_options.json", error))
            return path;
        if (path == path.root_path())
            break;
    }
    return {};
}

// Resolve once, before execution. A disabled cache keeps the empty path.
static std::string normalized_cache_dir(const std::string& value, const std::string& exe,
                                        const std::string& cwd) {
    if (value == "off" || value == "none" || value == "0" || value == "-")
        return {};
    const auto working = std::filesystem::u8path(cwd);
    if (value.empty()) {
        const auto executable = exe.empty() ? working : std::filesystem::u8path(exe);
        auto root = stage1_checkout_root(working);
        if (root.empty())
            root = stage1_checkout_root(executable);
        return ((root.empty() ? executable : root) / "cache").lexically_normal().u8string();
    }
    // absolute also resolves Windows drive-relative spellings such as D:cache.
    return std::filesystem::absolute(working / std::filesystem::u8path(value))
        .lexically_normal()
        .u8string();
}

void normalize_assignment(Ecm2Task& task) {
    if (!task.has_curves)
        task.curves_to_run = 100; // Prime95 ECM/ECM2 grammar default.
    if (!task.has_b2) {
        task.B2 = 0;
        task.b2_text = "0";
    }
}

template <class Task> static void target_identity(const Task& task, NormalizedStage1Task& out) {
    auto& id = out.options.identity;
    id.target_kbnc = true;
    id.handoff_k_str = task.k;
    id.handoff_k = std::strtod(task.k.c_str(), nullptr);
    id.handoff_b = static_cast<uint32_t>(ecm_config::bounded_integer(task.b, "b", 2, UINT32_MAX));
    id.handoff_n = static_cast<uint32_t>(task.n);
    id.handoff_c = ecm_config::signed_integer(task.c, "c", INT32_MIN, INT32_MAX);
    id.handoff_factors.clear();
    for (const auto& factor : task.factors) {
        if (!id.handoff_factors.empty())
            id.handoff_factors += ',';
        id.handoff_factors += factor;
    }
    out.expression = "(" + task.k + "*" + task.b + "^" + std::to_string(task.n) +
                     (task.c.empty() || task.c[0] != '-' ? "+" : "") + task.c + ")";
    if (!task.factors.empty()) {
        out.expression += "/(";
        for (size_t i = 0; i < task.factors.size(); ++i) {
            if (i)
                out.expression += '*';
            out.expression += task.factors[i];
        }
        out.expression += ')';
    }
    id.result_aid = task.aid;
    out.curves = task.curves_to_run;
}

template <class Task>
static std::string saved_stage2_line(const Task& task, const std::string& save) {
    std::string quoted = "\"";
    for (char c : save) {
        quoted += c;
        if (c == '"')
            quoted += '"';
    }
    quoted += '"';
    std::ostringstream out;
    out << "ECMSTAGE2=";
    if (!task.aid.empty())
        out << task.aid << ',';
    if (!task.fft_hint.empty()) out << task.fft_hint << ',';
    out << task.k << ',' << task.b << ',' << task.n << ',' << task.c << ',' << quoted << ','
        << task.b2_text << ",0," << task.curves_to_run;
    if (!task.factors.empty()) {
        out << ",\"";
        for (size_t i = 0; i < task.factors.size(); ++i) {
            if (i)
                out << ',';
            out << task.factors[i];
        }
        out << '"';
    }
    return out.str();
}

static void apply_curve_preferences(ecm_stage1::Stage1Options& options) {
    auto& selection = options.execution.selection;
    if (selection.curve == ecm_stage1::CurveModel::Edwards)
        selection.cpu_montgomery_chain = ecm_stage1::CpuMontgomeryChain::Ladder;
}

WorktodoNormalization normalize_worktodo(const std::string& line,
                                         const ecm_stage1::Stage1Options& defaults,
                                         const std::string& exe, WorktodoStage1Task& queue,
                                         std::string& error) {
    auto& out = queue.input;
    auto failure = WorktodoNormalization::InvalidTask;
    try {
        out.options = defaults;
        out.append_save = true;
        queue.ticket = line;
        if (line.compare(0, 4, "ECM=") == 0 || line.compare(0, 5, "ECM2=") == 0) {
            Ecm2Task task;
            if (!ecm_parse_ecm2_line(line, task, error))
                return failure;
            normalize_assignment(task);
            if (!ecm_compute_ecm2_n(task, out.modulus, error))
                return failure;
            target_identity(task, out);
            out.b1 = task.B1;
            out.b2 = task.B2;
            if (task.has_sigma) {
                out.options.identity.sigma_fixed = true;
                out.options.identity.fixed_sigma64 = task.sigma;
            }
            (void)ecm_config::unsigned_integer(task.b2_text,
                                               "B2 (integer >=0 for saved Stage2 handoff)");
            if (task.has_sigma && !ecm_stage1::sigma_batch_fits(task.sigma, out.curves)) {
                error = "assignment sigma + curve index exceeds 2^64-1";
                return failure;
            }
            failure = WorktodoNormalization::Blocked;
            out.save_file = resolve_rel_local(
                out.options.persistence.tmp_dir,
                ecm_save::format_name(out.options.persistence.save_name_pattern,
                                                  out.modulus, out.b1, ecm_stage1::save_naming(out.options)));
            queue.stage2_line = saved_stage2_line(task, out.save_file);
            queue.published_line = queue.stage2_line;
            queue.published_line.replace(0, 10, "ECMSTAGE1=");
        } else {
            EcmStage2Task task;
            if (!ecm_parse_stage1_line(line, task, error))
                return failure;
            if (!ecm_extract_b1_from_save_name(task.save_name, &out.b1, error) ||
                !ecm_compute_stage2_n(task, out.modulus, error))
                return failure;
            target_identity(task, out);
            failure = WorktodoNormalization::Blocked;
            queue.save_assignment = true;
            if (!stage1_save_construction(task.save_name, out.options, error))
                return failure;
            out.save_file = resolve_rel_local(
                exe, ecm_save::prefixed_name(task.save_name,
                                                      ecm_stage1::save_naming(out.options).curve));
            const auto original = resolve_rel_local(exe, task.save_name);
            if (out.save_file != original)
                out.options.persistence.legacy_save_source = original;
            if (!ecm_rewrite_stage2_save(line, out.save_file, queue.published_line, error))
                return failure;
            queue.stage2_line = queue.published_line;
            queue.stage2_line.replace(0, 10, "ECMSTAGE2=");
        }
        apply_curve_preferences(out.options);
        // Queue validation follows checkpoint selection so GPU policy sees the selected file.
        return WorktodoNormalization::Ready;
    } catch (const std::exception& e) {
        error = e.what();
        return failure;
    }
}

bool normalize_direct(const ParsedCli& input, const ecm_stage1::Stage1Options& defaults,
                      const std::string& expression, NormalizedStage1Task& out,
                      std::string& error) {
    try {
        if (input.pos.empty())
            throw std::runtime_error("missing B1");
        out.b1 = input.b1;
        out.b2 = input.b2;
        out.curves = input.gpucurves;
        out.expression = expression;
        if (expression.empty())
            throw std::runtime_error("No input number on stdin");
        if (!ecm_parse_expression(expression, out.modulus, &error))
            throw std::runtime_error("key=N value='" + expression + "'; " + error);
        out.options = defaults;
        auto& opt = out.options;
        const auto& selection = opt.execution.selection;
        if (!out.curves)
            out.curves = selection.target == ecm_stage1::ExecutionTarget::Npu
                             ? ecm_xdna_stage1::default_curves : 1u;
        if (selection.curve == ecm_stage1::CurveModel::Edwards && input.has("--cpu-mont-chain") &&
            selection.cpu_montgomery_chain == ecm_stage1::CpuMontgomeryChain::Prac)
            throw std::runtime_error("--cpu-mont-chain prac requires Montgomery");
        apply_curve_preferences(opt);
        out.save_file = input.savefilename;
        out.append_save = input.saveappend;
        // Keep exact k*b^n+c metadata when the direct expression supplies it.
        std::smatch match;
        const std::regex form(
            R"(^\s*\(?\s*(?:(\d+)\s*\*\s*)?(\d+)\s*\^\s*(\d+)\s*([+-])\s*(\d+)\s*\)?\s*$)");
        if (std::regex_match(expression, match, form)) {
            const auto b = std::stoull(match[2]), n = std::stoull(match[3]);
            const auto c = std::stoll(match[5]) * (match[4] == "-" ? -1 : 1);
            if (b <= UINT32_MAX && n <= UINT32_MAX && c >= INT32_MIN && c <= INT32_MAX) {
                auto& id = opt.identity;
                id.target_kbnc = true;
                id.handoff_k_str = match[1].matched ? match[1].str() : "1";
                id.handoff_b = uint32_t(b);
                id.handoff_n = uint32_t(n);
                id.handoff_c = int32_t(c);
            }
        }
        if (!validate_stage1_task(out, error))
            return false;
        return true;
    } catch (const std::exception& e) {
        error = "INPUT[direct] " + std::string(e.what());
        return false;
    }
}

static ecm_stage1::Stage1Options normalize_options(const EcmQueueConfig& cfg,
                                                   const std::string& exe, const std::string& base,
                                                   const std::string& cwd, int worker) {
    ecm_stage1::Stage1Options opt;
    opt.execution.selection = cfg.selection;
    opt.execution.affinity_cpus = cfg.affinity_cpus;
    opt.execution.stage1_threads = cfg.cpu_compute_threads;
    opt.execution.gpu_init_threads = cfg.gpu_init_threads;
    opt.execution.curve_prefetch = cfg.curve_prefetch;
    opt.execution.naf_w = cfg.naf_w;
    if (cfg.config_keys.count("edwards_doubling"))
        opt.execution.edwards_doubling = cfg.edwards_doubling;
    opt.execution.naf_memory_mb = unsigned(cfg.naf_memory_mb);
    opt.execution.cpu_memory_mib = cfg.stage1_cpu_memory_mib;
    opt.execution.has_explicit_cpu_memory_mib = cfg.config_keys.count("stage1_cpu_memory_mib") != 0;
    opt.execution.cpu_curve_memory_mib = cfg.stage1_cpu_curve_memory_mib;
    opt.execution.gpu_memory_mib = uint64_t(cfg.ntt_memory_mib);
    if (cfg.selection.target != ecm_stage1::ExecutionTarget::Cpu &&
        cfg.selection.gpu_algorithm != ecm_stage1::GpuAlgorithm::Ntt &&
        opt.execution.gpu_memory_mib > 0 && opt.execution.naf_memory_mb == 0) {
        const uint64_t bytes = opt.execution.gpu_memory_mib * (1024ull * 1024ull);
        opt.execution.naf_memory_mb = static_cast<unsigned>(
            (std::min)(uint64_t{1048576}, (bytes + 999999ull) / 1000000ull));
    }
    if (cfg.config_keys.count("cuda_montgomery_chain"))
        opt.execution.cuda_montgomery_chain = cfg.cuda_montgomery_chain;
    opt.execution.cuda_prac_search = unsigned(cfg.cuda_prac_search);
    opt.execution.cpu_prac_search = unsigned(cfg.cpu_prac_search);
    if (cfg.config_keys.count("cuda_slice_depth"))
        opt.execution.cuda_slice_depth = unsigned(cfg.cuda_slice_depth);
    opt.execution.cuda_low_cpu = cfg.cuda_low_cpu;
    opt.execution.cuda_thread_block_size = unsigned(cfg.cuda_thread_block_size);
    opt.execution.verbose = cfg.verbose;
    opt.execution.device_index = cfg.device;
    auto& ntt = opt.execution.ntt;
    ntt.length = unsigned(cfg.ntt_length);
    ntt.bpw = unsigned(cfg.ntt_bpw);
    ntt.tile = unsigned(cfg.ntt_tile);
    ntt.outer_max = unsigned(cfg.ntt_outer_max);
    ntt.profile = unsigned(cfg.ntt_profile);
    ntt.window = cfg.ntt_window;
    ntt.warp_tail = cfg.ntt_warp_tail == "auto" ? -1 : int(cfg.ntt_warp_tail == "true" || cfg.ntt_warp_tail == "1");
    ntt.convolution = parse_ntt_convolution(cfg.ntt_convolution).value();
    if (!ecm_stage1::parse_ntt_curve_init_policy(cfg.ntt_curve_init, ntt))
        throw std::invalid_argument("invalid ntt_curve_init policy");
    ntt.memory_mib = unsigned(cfg.ntt_memory_mib);
    ntt.tune_file = resolve_rel_local(base, cfg.ntt_tune_file);
    ntt.tight_weighted_bound = cfg.ntt_tight_weighted_bound;
    ntt.runtime_enabled = cfg.ntt_tune_runtime;
    ntt.naf_gpu_min_bits = unsigned(cfg.ntt_naf_gpu_min_bits);
    ntt.batch_target_percent = unsigned(cfg.ntt_batch_target_percent);
    ntt.batch_policy = {ecm_stage1::NttBatchPolicy::parse(cfg.ntt_batch_policy).value(),
                        cfg.ntt_batch_penalty, cfg.ntt_batch_max_latency_factor};
    ntt.max_batch = unsigned(cfg.ntt_max_batch);
    ntt.max_batch_pm1 = unsigned(cfg.ntt_max_batch_pm1);
    ntt.type_pm1 = unsigned(cfg.ntt_type_pm1);
    ntt.prpll_cache_dir = (std::filesystem::u8path(normalized_cache_dir({},exe,cwd)) / "kernel").u8string();
    ntt.pad_batch = cfg.ntt_pad_batch != 0;
    ntt.allow_known_factors = cfg.ntt_allow_known_factors != 0;
    opt.execution.gpu_mul_path = cfg.kernel_mul;
    opt.execution.gpu_sqr_path = cfg.kernel_sqr;
    opt.execution.gpu_add_path = cfg.kernel_add;
    opt.execution.gpu_sub_path = cfg.kernel_sub;
    opt.execution.gpu_special_mult_path = cfg.kernel_special_mult;
    opt.persistence.save_name_pattern = cfg.save_name_pattern;
    opt.persistence.exponent_cache_dir = normalized_cache_dir(cfg.exp_cache, exe, cwd);
    const auto ms = cfg.ckpt_seconds * 1000.0;
    opt.persistence.ckpt_ms = ms <= 0 ? 0
                              : ms >= double(ULONG_MAX)
                                  ? ULONG_MAX
                                  : static_cast<unsigned long>(std::llround(ms));
    opt.persistence.ckpt_backups = static_cast<unsigned>(cfg.ckpt_backups);
    opt.persistence.tmp_dir = resolve_rel_local(exe, cfg.tmp_dir);
    opt.identity.sigma_fixed = cfg.sigma != 0;
    opt.identity.fixed_sigma64 = cfg.sigma;
    opt.identity.random_sigma = cfg.random_sigma;
    stage1_result_settings(opt, cfg, base, worker);
    return opt;
}

bool validate_cli_mode(const ParsedCli& input, std::string& error) {
    if (!input.gwnum_tune.empty()) {
        if (!input.pos.empty() || input.show_gpu_info || input.show_kernels || input.has("--bits") ||
            input.has("-save") || input.has("-savea") || input.tune_exhaustive || input.tune_seconds) {
            error = "CPU tuning is a separate mode. Specify workload and timing in the tune argument";
            return false;
        }
        return true;
    }
    const bool queue = input.pos.empty() && !input.show_gpu_info && !input.show_kernels && !input.tune_gpu;
    if (!input.param3_tune.empty() && ((input.has("--param") && input.param != "m3" && input.param != "auto") ||
        (input.has("--gpu-param") && input.gpu_param_cli != 3) || input.gpu_backend == "cuda" ||
        input.has("-sigma") || (input.has("--curve") && input.selection.curve != ecm_stage1::CurveModel::Montgomery) ||
        input.has("--sliced") || input.has("--sliced-t16"))) {
        error = "PARAM3 tune requires OpenCL Montgomery PARAM3 and generates its own sigma sequence";
        return false;
    }
    if (!input.param3_tune.empty() && (input.tune_exhaustive || input.tune_seconds ||
        input.tune_grid.exact_width || input.has("--naf-w") ||
        input.has("--wg") || input.has("--local") || input.has("--force-normalize") ||
        input.has("--mul") || input.has("--sqr") || input.has("--add") || input.has("--sub") ||
        input.has("--special-mult"))) {
        error = "PARAM3 tune selects its own operators and ladder. Use wg= inside the tune specification.";
        return false;
    }
    if (input.tune_gpu && input.has("--bits") && (input.tune_grid.exp.first || input.tune_grid.length.first)) {
        error = "tune conflict: --bits and exp/length";
        return false;
    }
    if (input.tune_grid.exact_width && (!input.tune_gpu || !input.gpu_info_bits)) {
        error = "--tune-exact-width requires --tune ntt and a nonzero --bits";
        return false;
    }
    if (input.tune_grid.naf.first && input.has("--naf-w")) {
        error = "tune conflict: naf and --naf-w";
        return false;
    }
    if (((input.tune_exhaustive || input.tune_seconds || input.has("--tune-file")) && !input.tune_gpu) ||
        (input.tune_gpu && (input.pos.size() > 1 || input.show_gpu_info || input.show_kernels ||
                           input.has("-gpucurves") || input.has("-save") || input.has("-savea")))) {
        error = "GPU tune is a separate mode; use --bits to select a width";
        return false;
    }
    const std::vector<std::string> forbidden = {
        "--curve", "--param", "--gpu-param", "--lcm",        "-gpucurves",      "-save",
        "-savea",  "--go",        "--go-backend", "--go-gp-timeout", "--bits"};
    for (const auto& key : forbidden)
        if (queue && input.explicit_options.count(key)) {
            const auto& at = input.explicit_options.at(key);
            error = "INPUT[conflict] argv[" + std::to_string(at.argument) + "] key=" + key +
                    " value='" + at.value +
                    "'; task fields belong to worktodo in queue mode. Remove this "
                    "CLI option and "
                    "edit the task/config instead.";
            return false;
        }
    if (queue && input.sigma_param_claim >= 0) {
        error = "INPUT[conflict] key=sigma; queue mode accepts an unprefixed sigma "
                "only; "
                "curve/param belong to the task";
        return false;
    }
    return true;
}

static bool execution_preferences_error(const ecm_stage1::Selection& s, std::string& error) {
    if (s.target != ecm_stage1::ExecutionTarget::Cpu)
        return false;
    const bool policy = !s.cpu_implementation_rules.empty();
    if (s.cpu_montgomery_chain == ecm_stage1::CpuMontgomeryChain::Prac &&
        !policy && s.cpu_implementation != ecm_stage1::CpuImplementation::IfmaSimd) {
        error = "Stage1 CPU Montgomery PRAC requires target=cpu, curve=mont, impl=simd";
        return true;
    }
    if (!policy && s.simd_reduction != ecm_stage1::SimdReduction::Auto &&
        s.cpu_implementation != ecm_stage1::CpuImplementation::IfmaSimd) {
        error = "keys=impl,reduction; explicit --reduction requires --impl simd";
        return true;
    }
    return false;
}

bool normalize_settings(const ParsedConfig& parsed, const ParsedCli& input, const InputPaths& paths,
                        Stage1Settings& out, std::string& error) {
    if (!validate_cli_mode(input, error))
        return false;
    try {
        auto& cfg = out.config;
        project_stage1_config(parsed, input.worker_index, cfg);
        const bool direct = !input.pos.empty() && !input.show_gpu_info;
        // Typed CLI values overlay configuration once. Presence belongs to the
        // source; no effective value is written back into ParsedCli.
        if (input.has("-v"))
            cfg.verbose = input.verbose;
        else if (direct && !cfg.config_keys.count("verbose"))
            cfg.verbose = false;
        if (input.has("--tune-file")) {
            const auto destination = std::filesystem::u8path(resolve_rel_local(paths.cwd, input.tune_file));
            auto extension=destination.extension().string();
            std::transform(extension.begin(),extension.end(),extension.begin(),
                [](unsigned char c){return char(std::tolower(c));});
            if(extension!=".toml" || ecm_io::same_file_resource(destination,std::filesystem::u8path(parsed.path)))
                throw std::invalid_argument("--tune-file requires a .toml file distinct from the configuration");
            cfg.ntt_tune_file=destination.u8string();
        }
        if (input.has("-d"))
            cfg.device = input.gpu_device_index;
        if (input.has("--stage1-threads")) {
            cfg.cpu_compute_threads = input.stage1_threads;
            cfg.gpu_init_threads = input.stage1_threads;
        }
        if (input.has("--cpu-threads")) cfg.cpu_compute_threads = input.cpu_threads;
        if (input.has("--gpu-init-threads")) cfg.gpu_init_threads = input.gpu_init_threads;
        if (input.has("--stage1-cpu-memory-mib")) {
            cfg.stage1_cpu_memory_mib = input.stage1_cpu_memory_mib;
            cfg.config_keys.insert("stage1_cpu_memory_mib");
        }
        if (input.has("--stage1-cpu-curve-memory-mib")) {
            cfg.stage1_cpu_curve_memory_mib = input.stage1_cpu_curve_memory_mib;
            cfg.config_keys.insert("stage1_cpu_curve_memory_mib");
        }
        if (input.has("--stage1-gpu-memory-mib")) {
            cfg.ntt_memory_mib = int(input.stage1_gpu_memory_mib);
            cfg.config_keys.insert("ntt_memory_mib");
        }
        if (input.has("--naf-w"))
            cfg.naf_w = input.naf_w;
        if (input.has("--affinity")) {
            cfg.shared_cpu_affinity.clear();
            cfg.affinity_cpus = input.affinity_cpus;
        }
        if (input.has("--cpu-isa"))
            cfg.shared_cpu_isa = input.cpu_isa;
        if (input.has("--ckpt"))
            cfg.ckpt_seconds = input.ckpt_seconds;
        if (input.has("--exp-cache"))
            cfg.exp_cache = input.exp_cache;
        if (input.has("--mul"))
            cfg.kernel_mul = input.gpu_mul_path;
        if (input.has("--sqr"))
            cfg.kernel_sqr = input.gpu_sqr_path;
        if (input.has("--add"))
            cfg.kernel_add = input.gpu_add_path;
        if (input.has("--sub"))
            cfg.kernel_sub = input.gpu_sub_path;
        if (input.has("--special-mult"))
            cfg.kernel_special_mult = input.gpu_special_mult_path;
        if (input.has("--tpi"))
            cfg.tpi = input.runtime.tpi;
        if (input.has("--wg"))
            cfg.wg_size = input.runtime.wg_size;
        if (input.has("-sigma"))
            cfg.sigma = input.fixed_sigma64;
        auto& s = cfg.selection;
        if (input.has("--gpu-algorithm")) {
            s.gpu_algorithm = input.selection.gpu_algorithm;
            s.gpu_algorithm_rules = input.selection.gpu_algorithm_rules;
        }
        if (!input.param3_tune.empty() && input.has("--gpu-algorithm") &&
            (!s.gpu_algorithm_rules.empty() || (s.gpu_algorithm != ecm_stage1::GpuAlgorithm::Param3 &&
                                               s.gpu_algorithm != ecm_stage1::GpuAlgorithm::Cgbn)))
            throw std::runtime_error("PARAM3 tune requires the OpenCL PARAM3 algorithm");
        if (input.has("--wg"))
            cfg.cuda_thread_block_size = cfg.wg_size ? cfg.wg_size : 128;
        if (input.has("--hardware"))
            s.target = input.selection.target;
#if defined(ECM_CUDA_STAGE1_NTT_ONLY)
        if (!input.has("--gpu-algorithm") && !cfg.config_keys.count("gpu_algorithm")) {
            s.gpu_algorithm = ecm_stage1::GpuAlgorithm::Ntt;
            s.gpu_algorithm_rules.clear();
        }
#endif
        if (input.has("--param") && (input.has("--curve") || input.has("--gpu-param")))
            throw std::runtime_error("--param conflicts with --curve or --gpu-param");
        const auto param = input.has("--param") ? input.param : cfg.param;
        if (cfg.config_version >= 3 || input.has("--param")) {
            s.strict_param = param != "auto";
            if (s.strict_param || !cfg.config_keys.count("curve"))
                s.curve = param == "e" ? ecm_stage1::CurveModel::Edwards : ecm_stage1::CurveModel::Montgomery;
            s.gpu_param = param.size() == 2 ? static_cast<unsigned>(param[1] - '0') :
                          s.target == ecm_stage1::ExecutionTarget::Cpu ? 0u : 3u;
#if defined(ECM_CUDA_STAGE1_NTT_ONLY)
            if (param == "auto" && s.target == ecm_stage1::ExecutionTarget::Gpu)
                s.gpu_param = 0;
#endif
        }
        const bool queue = input.pos.empty() && !input.show_gpu_info && !input.show_kernels && !input.tune_gpu;
        const bool configured_curve = cfg.config_keys.count("curve") && !cfg.curve_model.empty();
        if ((queue || input.tune_gpu) && !s.strict_param && !configured_curve &&
            s.target != ecm_stage1::ExecutionTarget::Npu)
            s.curve = ecm_stage1::CurveModel::Edwards;
        if (input.has("--curve"))
            s.curve = input.selection.curve;
        if (input.has("--impl")) {
            s.cpu_implementation = input.selection.cpu_implementation;
            s.cpu_implementation_rules.clear();
        }
        if (input.has("--reduction"))
            s.simd_reduction = input.selection.simd_reduction;
        if (input.has("--cpu-mont-chain"))
            s.cpu_montgomery_chain = input.selection.cpu_montgomery_chain;
        if (input.has("--lcm"))
            s.scalar_construction = input.selection.scalar_construction;
        if (input.has("--gpu-param"))
            s.gpu_param = input.gpu_param_cli;
        if (s.target == ecm_stage1::ExecutionTarget::Npu) {
            if (input.tune_gpu || input.show_gpu_info || input.show_kernels || input.has("--gpu-algorithm") ||
                (input.has("--gpu-backend") && input.gpu_backend != "auto"))
                throw std::runtime_error("GPU tuning, introspection and backend options require target=gpu");
            s.gpu_algorithm = ecm_stage1::GpuAlgorithm::Cgbn;
            s.gpu_algorithm_rules.clear();
        }
        if (direct) {
            const bool prefixed = input.sigma_param_claim >= 0;
            if (prefixed && param != "auto" && (param == "e" || input.sigma_param_claim != int(s.gpu_param)))
                throw std::runtime_error("conflict between -sigma parametrization and param");
            if (s.curve == ecm_stage1::CurveModel::Edwards &&
                s.target == ecm_stage1::ExecutionTarget::Gpu &&
                (input.has("--gpu-param") || prefixed || input.print_group_order))
                throw std::runtime_error("GPU Edwards uses an unprefixed sigma; "
                                         "--gpu-param and --go do not apply");
            if (s.target == ecm_stage1::ExecutionTarget::Cpu && input.has("--gpu-param"))
                throw std::runtime_error("--gpu-param requires --target gpu");
            if (s.target == ecm_stage1::ExecutionTarget::Cpu && prefixed &&
                (s.curve != ecm_stage1::CurveModel::Montgomery || input.sigma_param_claim != 0))
                throw std::runtime_error(
                    "CPU accepts a parameterized sigma only for Montgomery PARAM0");
            if (prefixed && !ecm_stage1::resolve_gpu_param(s.gpu_param, input.has("--gpu-param"),
                                                           input.sigma_param_claim, s.gpu_param))
                throw std::runtime_error("conflict between -sigma parametrization and --gpu-param");
        }
        if (!input.show_gpu_info && !input.show_kernels && !input.tune_gpu) {
            if (s.target == ecm_stage1::ExecutionTarget::Cpu) {
                if (cfg.config_keys.count("stage1_cpu_memory_mib") &&
                    cfg.config_keys.count("naf_memory_mb") && cfg.naf_memory_mb > 0 &&
                    !input.has("--stage1-cpu-memory-mib"))
                    throw std::runtime_error(
                        "conflicting CPU Stage1 memory keys: stage1_cpu_memory_mib cannot be set together with nonzero naf_memory_mb");
                if (input.has("--gpu-algorithm"))
                    throw std::runtime_error("--gpu-algorithm requires --target gpu");
                if (input.has("--gpu-backend") && input.gpu_backend != "auto")
                    throw std::runtime_error("--gpu-backend requires --target gpu");
                s.gpu_algorithm = ecm_stage1::GpuAlgorithm::Cgbn;
                s.gpu_algorithm_rules.clear();
            } else {
                if ((input.has("--impl") && s.cpu_implementation != ecm_stage1::CpuImplementation::Auto) ||
                    (input.has("--reduction") && s.simd_reduction != ecm_stage1::SimdReduction::Auto))
                    throw std::runtime_error("keys=target,impl,reduction; --impl and --reduction require --target cpu");
                if (input.has("--cpu-mont-chain") && s.cpu_montgomery_chain != ecm_stage1::CpuMontgomeryChain::Ladder)
                    throw std::runtime_error("--cpu-mont-chain requires --target cpu");
                s.cpu_implementation = ecm_stage1::CpuImplementation::Auto;
                s.cpu_implementation_rules.clear();
                s.simd_reduction = ecm_stage1::SimdReduction::Auto;
                s.cpu_montgomery_chain = ecm_stage1::CpuMontgomeryChain::Ladder;
            }
        }
        out.options = normalize_options(cfg, paths.exe, paths.config_directory, paths.cwd,
                                        input.worker_index);
        out.options.execution.ntt_diagnostics = input.ntt_diagnostics;
        if (input.has("--tmp-dir"))
            out.options.persistence.tmp_dir =
                resolve_rel_local(direct ? paths.cwd : paths.exe,
                                  direct && input.tmp_dir.empty() ? "." : input.tmp_dir);
        else if (direct && !cfg.config_keys.count("tmp_dir"))
            out.options.persistence.tmp_dir = paths.cwd;
        if (direct && out.options.persistence.tmp_dir.empty())
            out.options.persistence.tmp_dir = paths.cwd;
        out.runtime = input.runtime;
        out.runtime.device_index = out.options.execution.device_index;
        out.runtime.tpi = cfg.tpi;
        out.runtime.wg_size = cfg.wg_size;
        return true;
    } catch (const std::exception& e) {
        error = "INPUT[normalize] " + parsed.path +
                " worker=" + std::to_string(input.worker_index) + " " + e.what();
        return false;
    }
}

using Stage1Options = ecm_stage1::Stage1Options;

static bool is_absolute_path_local(const std::string& p) {
#ifdef _WIN32
    if (p.size() >= 2 && std::isalpha((unsigned char)p[0]) && p[1] == ':')
        return true;
    if (p.size() >= 1 && (p[0] == '\\' || p[0] == '/'))
        return true;
    return false;
#else
    return !p.empty() && p[0] == '/';
#endif
}

std::string normalize_path_local(std::filesystem::path path) {
    if (path.empty())
        return {};
    path = path.lexically_normal();
    // A directory's trailing separator is unnecessary, except at a root.
    if (path.filename().empty() && path != path.root_path())
        path = path.parent_path();
    return path.make_preferred().string();
}

std::string resolve_rel_local(const std::string& base, const std::string& p) {
    if (p.empty())
        return {};
    return normalize_path_local(is_absolute_path_local(p) ? std::filesystem::path(p)
                                                          : std::filesystem::path(base) / p);
}

std::string get_exe_dir_local() {
#ifdef _WIN32
    char buf[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        std::string p(buf, n);
        const std::size_t slash = p.find_last_of("\\/");
        if (slash != std::string::npos)
            return p.substr(0, slash);
    }
    return "";
#else
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) {
        buf[n] = '\0';
        std::string p(buf);
        const std::size_t slash = p.find_last_of('/');
        if (slash != std::string::npos)
            return p.substr(0, slash);
    }
    return "";
#endif
}

bool stage1_save_construction(const std::string& name, Stage1Options& opt, std::string& error) {
    const auto leaf = ecm_stage1::lower_ascii(std::filesystem::path(name).filename().string());
    const auto prefix = leaf.substr(0, leaf.find('_'));
    if (prefix == "e" || prefix == "ed") {
        opt.execution.selection.curve = ecm_stage1::CurveModel::Edwards;
        opt.execution.selection.scalar_construction = ecm_stage1::ScalarConstruction::PrimePowerLcm;
    } else if (prefix == "m0" || prefix == "m2" || prefix == "m3") {
        opt.execution.selection.curve = ecm_stage1::CurveModel::Montgomery;
        opt.execution.selection.gpu_param = static_cast<unsigned>(prefix[1] - '0');
        if (opt.execution.selection.target == ecm_stage1::ExecutionTarget::Cpu &&
            opt.execution.selection.gpu_param != 0) {
            error = "save prefix selects Montgomery PARAM" + prefix.substr(1) +
                    ", which requires target=gpu";
            return false;
        }
    }
    return true;
}

bool stage1_selection_error(const ecm_stage1::Selection& selection, std::string& error) {
    if (selection.target == ecm_stage1::ExecutionTarget::Npu) {
        if (ecm_stage1::valid_route(selection))
            return false;
        error = "XDNA Stage1 requires Montgomery PARAM3 (--param m3)";
        return true;
    }
#if defined(ECM_CUDA_STAGE1_NTT_ONLY)
    if (selection.target == ecm_stage1::ExecutionTarget::Gpu &&
        selection.gpu_algorithm != ecm_stage1::GpuAlgorithm::Ntt) {
        error = std::string("CUDA Stage1 backend '") + gpu_algorithm_name(selection.gpu_algorithm) +
                "' was not built; this worker supports GPU algorithm ntt";
        return true;
    }
#endif
#if defined(ECM_STAGE1_DLL_PILOT)
    constexpr bool cuda_thread_supported = true;
#else
    constexpr bool cuda_thread_supported = ECM_HAS_CUDA_STAGE1 != 0;
#endif
    if (selection.gpu_algorithm == ecm_stage1::GpuAlgorithm::Param3) {
        if (selection.target != ecm_stage1::ExecutionTarget::Gpu ||
            selection.curve != ecm_stage1::CurveModel::Montgomery || selection.gpu_param != 3 ||
            ECM_HAS_CUDA_STAGE1) {
            error = "Stage1 param3 requires OpenCL GPU Montgomery --param m3";
            return true;
        }
    }
    if (selection.gpu_algorithm == ecm_stage1::GpuAlgorithm::Thread &&
        (!cuda_thread_supported || selection.target != ecm_stage1::ExecutionTarget::Gpu ||
         selection.curve != ecm_stage1::CurveModel::Edwards)) {
        error = "Stage1 thread requires the CUDA GPU Edwards worker";
        return true;
    }
    if (selection.strict_param && selection.target == ecm_stage1::ExecutionTarget::Cpu &&
        selection.curve == ecm_stage1::CurveModel::Montgomery && selection.gpu_param != 0) {
        error = "CPU Montgomery requires param m0";
        return true;
    }
    if (selection.gpu_algorithm == ecm_stage1::GpuAlgorithm::Ntt) {
#if !ECM_HAS_CUDA_STAGE1 && !ECM_HAS_OPENCL_STAGE1_NTT && !defined(ECM_STAGE1_DLL_PILOT)
        error = "Stage1 NTT was not built for this worker";
        return true;
#endif
        if (selection.target != ecm_stage1::ExecutionTarget::Gpu ||
            (selection.curve == ecm_stage1::CurveModel::Montgomery && selection.gpu_param != 0)) {
            error = "Stage1 NTT requires GPU Edwards or Montgomery param0";
            return true;
        }
    }
    if (selection.curve == ecm_stage1::CurveModel::Edwards &&
        selection.scalar_construction != ecm_stage1::ScalarConstruction::PrimePowerLcm) {
        error = "Edwards uses its fixed 48*lcm(1..B1) scalar; --lcm 12 is unsupported";
        return true;
    }
    if (execution_preferences_error(selection, error))
        return true;
    if (selection.gpu_algorithm == ecm_stage1::GpuAlgorithm::Ntt)
        return false;
    if (selection.target != ecm_stage1::ExecutionTarget::Gpu ||
        selection.curve == ecm_stage1::CurveModel::Edwards)
        return false;
    if (!ecm_stage1::valid_gpu_param(selection.gpu_param)) {
        error = "invalid gpu_param (expected 0, 2 or 3)";
        return true;
    }
    if (const char* reason = ecm_backend_stage1_param_error(selection.gpu_param)) {
        error = std::string(ecm_backend_name()) + ": " + reason;
        return true;
    }
    return false;
}

bool stage1_task_error(const Stage1Options& opt, uint32_t curves, std::string& error,
                       mpz_srcptr modulus) {
    if (opt.execution.selection.target == ecm_stage1::ExecutionTarget::Npu) {
        if (!curves) {
            error = "XDNA Stage1 requires a positive curve count";
            return true;
        }
        if (opt.execution.device_index != 0) {
            error = "XDNA Stage1 currently uses the first device (-d 0)";
            return true;
        }
        if (modulus && (mpz_cmp_ui(modulus, 3) < 0 || mpz_even_p(modulus) ||
                        mpz_sizeinbase(modulus, 2) > ecm_xdna_stage1::max_bits)) {
            error = "XDNA Stage1 requires an odd modulus of 3 or more and at most 2048 bits";
            return true;
        }
        if (opt.identity.sigma_fixed && !ecm_stage1::montgomery_sigma_batch_fits(
                opt.identity.fixed_sigma64, curves, 3)) {
            error = "XDNA PARAM3 requires a consecutive nonzero 32-bit sigma range";
            return true;
        }
        return false;
    }
    if (opt.execution.selection.gpu_algorithm == ecm_stage1::GpuAlgorithm::Thread) {
        const auto block = opt.execution.cuda_thread_block_size;
        if (block != 32 && block != 64 && block != 128 && block != 256) {
            error = "CUDA Edwards thread block size must be 32, 64, 128 or 256";
            return true;
        }
        if (modulus && mpz_sizeinbase(modulus, 2) > 1024) {
            error = "CUDA Edwards thread Stage1 supports up to 1024-bit moduli";
            return true;
        }
    }
#if !ECM_HAS_CUDA_STAGE1
    if (opt.execution.selection.target == ecm_stage1::ExecutionTarget::Gpu &&
        opt.execution.selection.gpu_algorithm != ecm_stage1::GpuAlgorithm::Ntt &&
        opt.execution.selection.curve == ecm_stage1::CurveModel::Edwards && modulus &&
        mpz_sizeinbase(modulus, 2) > ecm_opencl_stage1::edwards_max_bits) {
        error = "OpenCL Edwards Stage1 supports up to 1024-bit moduli";
        return true;
    }
#endif
    if (opt.execution.selection.gpu_algorithm == ecm_stage1::GpuAlgorithm::Ntt) {
        const auto prpll = opt.execution.ntt.edwards_prpll_type();
        const auto crt_type = opt.execution.ntt.edwards_crt_type();
        const auto length = opt.execution.ntt.length;
        if ((length == 192 || length == 384) && !ecm_stage1::is_edwards_weighted_crt(crt_type)) {
            error = "Stage1 NTT lengths 192 and 384 require type 20 or 21";
            return true;
        }
        if (crt_type && opt.execution.selection.curve != ecm_stage1::CurveModel::Edwards) {
            error = "Stage1 CRT NTT requires Edwards NAF";
            return true;
        }
        if (prpll && opt.execution.selection.curve != ecm_stage1::CurveModel::Edwards) {
            error = "Stage1 PRPLL type " + std::to_string(prpll) + " requires Edwards";
            return true;
        }
        if (opt.execution.selection.curve == ecm_stage1::CurveModel::Edwards && opt.execution.naf_w &&
            (opt.execution.naf_w < 2 || opt.execution.naf_w > 12)) {
            error = "Edwards Stage1 NTT requires a NAF window from 2 to 12 or 0 for x-only";
            return true;
        }
        if (modulus) {
            if (!ecm_stage1::ntt_arithmetic_bits(modulus, opt)) {
                if (crt_type) {
                    const auto& ntt = opt.execution.ntt;
                    const auto max = ecm_stage1::edwards_crt_max_exp(crt_type,ntt.length,ntt.bpw);
                    error = "Stage1 Edwards CRT NTT requires a Mersenne carrier and legal packing for type " +
                            std::to_string(crt_type) + " (length=" + std::to_string(ntt.length) +
                            ", max_exp=" + std::to_string(max) + ")";
                    return true;
                }
                error = "Stage1 NTT requires a full 2^p-1 or an enabled known-factor Mersenne carrier with " +
                        std::to_string(prpll ? ecm_stage1::prpll_short_carry_min_exponent :
                                              ecm_stage1::stage1_ntt_min_exponent) + " <= p <= " +
                        std::to_string(prpll ? ecm_stage1::prpll_max_exponent :
                                              ecm_stage1::stage1_ntt_max_exponent);
                return true;
            }
        }
    }
    if (opt.execution.selection.target == ecm_stage1::ExecutionTarget::Cpu &&
        opt.execution.selection.curve == ecm_stage1::CurveModel::Edwards &&
        opt.execution.naf_w != 0 && (opt.execution.naf_w < 3 || opt.execution.naf_w > 12)) {
        error = "key=naf_w value='" + std::to_string(opt.execution.naf_w) +
                "'; CPU requires 0 (auto) or [3,12]";
        return true;
    }
    if (opt.identity.sigma_fixed && curves != 0 &&
        !ecm_stage1::sigma_batch_fits(opt.identity.fixed_sigma64, curves)) {
        error = "sigma + curve index exceeds 2^64-1";
        return true;
    }
    if (opt.execution.selection.target != ecm_stage1::ExecutionTarget::Gpu ||
        opt.execution.selection.curve == ecm_stage1::CurveModel::Edwards ||
        opt.execution.selection.gpu_param == 0 || !opt.identity.sigma_fixed)
        return false;
    if (opt.identity.fixed_sigma64 > 0xFFFFFFFFull) {
        error = "GPU batch sigma exceeds 2^32-1";
        return true;
    }
    const uint64_t minimum = opt.execution.selection.gpu_param == 2 ? 2 : 1;
    if (opt.identity.fixed_sigma64 < minimum) {
        error = "GPU batch sigma must be >= " + std::to_string(minimum);
        return true;
    }
    if (curves != 0 && !ecm_stage1::montgomery_sigma_batch_fits(
                           opt.identity.fixed_sigma64, curves,
                           opt.execution.selection.gpu_param)) {
        error = "GPU batch sigma + curves must be <= 2^32";
        return true;
    }
    return false;
}

#if ECM_HAS_CUDA_STAGE1 && !defined(ECM_CUDA_STAGE1_NTT_ONLY)
static const char* cuda_cgbn_policy_error(const ecm_stage1::Selection& selection, mpz_srcptr modulus,
                                          std::size_t bits) {
    if (selection.curve == ecm_stage1::CurveModel::Edwards) {
        uint32_t container, tpi;
        return ecm_cuda_edwards_tier(bits, container, tpi) ? nullptr : "no compiled Edwards CGBN tier fits";
    }
    ecm_cuda_tier tier{};
    if (bits > UINT32_MAX ||
        ecm_cuda_tier_list(selection.gpu_param == 0, selection.gpu_param == 2,
                          uint32_t(bits), &tier, 1, nullptr) <= 0 || bits > tier.bits)
        return "no compiled Montgomery CGBN tier fits";
    if (ecm_cuda_fold_build() && (mpz_sgn(modulus) <= 0 || mpz_scan0(modulus, 0) != bits))
        return "this CGBN fold build requires a full 2^p-1";
    return nullptr;
}
#endif

#if ECM_HAS_OPENCL_STAGE1_NTT
static bool supports_opencl_goldilocks_stage1(unsigned exponent, const ecm_stage1::Stage1NttOptions& ntt) {
    ecm_opencl::ntt::MersenneOptions options;
    options.exponent = exponent;
    options.length = ntt.length;
    options.digit_bits = ntt.bpw;
    options.tight_weighted_bound = ntt.tight_weighted_bound;
    for (const auto type : {0u, 1u}) {
        options.type = type;
        try {
            (void)ecm_opencl::ntt::mersenne_shape(options);
            return true;
        } catch (const std::invalid_argument&) {
            continue;
        }
    }
    return false;
}
#endif

bool validate_stage1_task(NormalizedStage1Task& task, std::string& error) {
    using namespace ecm_stage1;
    auto& selection = task.options.execution.selection;
#if ECM_HAS_CUDA_STAGE1 || ECM_HAS_OPENCL_STAGE1_NTT
    auto& ntt = task.options.execution.ntt;
    const auto convolution = ntt.convolution;
#endif
    const auto validate = [&] {
#if ECM_HAS_CUDA_STAGE1 || ECM_HAS_OPENCL_STAGE1_NTT
        ntt.convolution = convolution;
        if (selection.target == ExecutionTarget::Gpu && selection.gpu_algorithm == GpuAlgorithm::Ntt &&
            selection.curve == CurveModel::Edwards && ntt.automatic()) {
            const auto& identity = task.options.identity;
            const auto bits = mpz_sizeinbase(task.modulus, 2);
            const auto p = identity.handoff_factors.empty() ? bits : identity.handoff_n;
#if ECM_HAS_CUDA_STAGE1
            const auto supports = ecm_mersenne_ntt::stage1_ntt_supports_edwards;
#else
            const auto supports = supports_opencl_goldilocks_stage1;
#endif
            if (prpll_width_supported(prpll_3161, p, ntt.length, ntt.bpw) &&
                (p > stage1_ntt_max_exponent || ntt.length > stage1_ntt_max_length ||
                 ((ntt.length || ntt.bpw) && !supports(unsigned(p), ntt))))
                ntt.convolution = NttConvolution::Prpll3161;
        }
#endif
        return !stage1_selection_error(selection, error) &&
               !stage1_task_error(task.options, task.curves, error, task.modulus);
    };
    bool use_policy = selection.target == ExecutionTarget::Gpu && !selection.gpu_algorithm_rules.empty();
#if ECM_HAS_CUDA_STAGE1 || ECM_HAS_OPENCL_STAGE1_NTT
    if (use_policy) {
        if (const auto saved = stage1_checkpoint_gpu_algorithm(task.request())) {
            selection.gpu_algorithm = *saved;
            use_policy = false;
        }
    }
#endif
    if (use_policy) {
        const auto bits = mpz_sizeinbase(task.modulus, 2);
        std::string decisions;
        bool found = false;
        for (const auto& rule : selection.gpu_algorithm_rules) {
            if (bits < rule.first_bit || (rule.end_bit && bits >= *rule.end_bit))
                continue;
            selection.gpu_algorithm = rule.algorithm;
            if (validate()) {
                const char* unavailable = nullptr;
#if ECM_HAS_CUDA_STAGE1 && !defined(ECM_CUDA_STAGE1_NTT_ONLY)
                if (rule.algorithm == GpuAlgorithm::Cgbn)
                    unavailable = cuda_cgbn_policy_error(selection, task.modulus, bits);
#endif
                if (!unavailable) {
                    found = true;
                    break;
                }
                error = unavailable;
            }
            if (!decisions.empty()) decisions += ", ";
            decisions += std::string(gpu_algorithm_name(rule.algorithm)) + ": " + error;
        }
        if (!found) {
            error = "gpu_algorithm policy has no eligible backend for " + std::to_string(bits) + " bits";
            if (!decisions.empty()) error += " (" + decisions + ")";
            return false;
        }
        error.clear();
    } else if (!validate()) return false;
    if (!task.curves && selection.target == ExecutionTarget::Gpu &&
        selection.gpu_algorithm == GpuAlgorithm::Ntt)
        task.curves = 1;
    return true;
}

void stage1_result_settings(Stage1Options& opt, const EcmQueueConfig& cfg, const std::string& base,
                            int worker) {
    opt.identity.result_user = cfg.result_user;
    opt.identity.result_computer = cfg.result_computer;
    opt.persistence.results_file =
        (std::filesystem::path(base) /
         (cfg.has_results ? cfg.results : ecm_config::worker_file(cfg.results, worker)))
            .string();
    opt.persistence.submission_file =
        (std::filesystem::path(base) /
         (cfg.has_submission ? cfg.submission : ecm_config::worker_file(cfg.submission, worker)))
            .string();
}
} // namespace ecm_stage1_app
