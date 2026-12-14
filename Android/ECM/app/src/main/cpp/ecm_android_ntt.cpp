#include "ecm_android_run.h"
#include "common/stage1/ntt/tune_spec.h"
#include <stdexcept>

#ifndef ECM_HAVE_GMP
std::string run_edwards_ntt_android(const EcmAndroidRunRequest&) {
    return "RESULT: ERROR\nEdwards NTT requires an APK built with GMP.\n";
}
std::string run_edwards_tune_android(const EcmAndroidTuneRequest&) {
    return "RESULT: ERROR\nEdwards NTT tune requires an APK built with GMP.\n";
}
std::optional<std::size_t> android_tune_profile(const std::string&) {
    throw std::runtime_error("Edwards NTT tune requires an APK built with GMP.");
}
#else
#include "ecm_log_android.h"
#include "kernel_assets.h"
#include "opencl_android_shim.h"
#include "ecm/application/configuration/runtime.h"
#include "ecm/integer.h"
#include "ecm/platform/logging.h"
#include "ecm/platform/program_version.h"
#include "ecm/platform/stop.h"
#include "ecm/stage1/ntt_target.h"
#include "common/stage1/execution.h"
#include "common/stage1/sigma.h"
#include "io/expression.h"
#include "io/files.h"
#include "io/tune_file.h"
#include "io/worktodo.h"
#include "opencl/stage1/ntt/tune.h"
#include "opencl/stage1/ntt/workflow.h"

#include <charconv>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace {
using namespace ecm_stage1;
namespace fs = std::filesystem;

class OpenClSession {
    OpenCLApi api_;
    bool owns_library_ = false;

public:
    OpenClSession() {
        std::ostringstream log;
        if (!load_opencl_api(api_, owns_library_, log))
            throw std::runtime_error(log.str());
        if (!load_opencl_ntt_api(api_, log)) {
            unload_opencl_api(api_, owns_library_);
            throw std::runtime_error(log.str());
        }
        android_ecm_bind_opencl_api(&api_);
    }
    ~OpenClSession() {
        android_ecm_unbind_opencl_api();
        unload_opencl_api(api_, owns_library_);
    }
};

class AndroidStream : public std::streambuf {
    std::mutex mutex_;
    std::string pending_;
    std::streambuf* cout_ = std::cout.rdbuf(this);
    std::streambuf* cerr_ = std::cerr.rdbuf(this);

    int overflow(int ch) override {
        if (ch == traits_type::eof()) return traits_type::not_eof(ch);
        const std::lock_guard<std::mutex> lock(mutex_);
        pending_.push_back(static_cast<char>(ch));
        if (ch == '\n') flush_pending();
        return ch;
    }

    int sync() override {
        const std::lock_guard<std::mutex> lock(mutex_);
        flush_pending();
        return 0;
    }

    void flush_pending() {
        if (!pending_.empty()) {
            ecm_ts_fprintf(stdout, "%s", pending_.c_str());
            pending_.clear();
        }
    }

public:
    ~AndroidStream() override {
        sync();
        std::cerr.rdbuf(cerr_);
        std::cout.rdbuf(cout_);
    }
};

const std::string& build_identity() {
    static const auto value = std::string("android-") + ecm_program::version;
    return value;
}

int naf_window() { return 6; }

NttConvolution convolution(int type) {
    switch (type) {
        case -1: return NttConvolution::Automatic;
        case 0: return NttConvolution::Linear;
        case 1: return NttConvolution::Weighted;
        case 20: return NttConvolution::Crt20;
        case 71: return NttConvolution::Prpll3161;
        case 74: return NttConvolution::Prpll323161;
        default: throw std::invalid_argument("Unknown Android NTT type");
    }
}

std::string tune_profile_path() {
    return ecm_io::resolve_data_path("tune.toml");
}

void configure_ntt(Stage1ExecutionPreferences& execution, int device, int type) {
    execution.selection.curve = CurveModel::Edwards;
    execution.selection.gpu_algorithm = GpuAlgorithm::Ntt;
    execution.selection.gpu_param = 0;
    execution.device_index = device;
    execution.ntt.convolution = convolution(type);
    execution.ntt.runtime_enabled = false;
    execution.ntt.tune_file = tune_profile_path();
}

template <class T> T parse_integer(const std::string& text) {
    T value{};
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size())
        throw std::invalid_argument("Invalid worktodo target field: " + text);
    return value;
}

template <class Task>
void set_target(const Task& task, Stage1Identity& id, std::string& expression) {
    id.target_kbnc = true;
    id.handoff_k_str = task.k;
    id.handoff_k = std::stod(task.k);
    id.handoff_b = parse_integer<uint32_t>(task.b);
    id.handoff_n = parse_integer<uint32_t>(std::to_string(task.n));
    id.handoff_c = parse_integer<int32_t>(task.c);
    id.result_aid = task.aid;
    expression = "(" + task.k + "*" + task.b + "^" + std::to_string(task.n) +
        (id.handoff_c >= 0 ? "+" : "") + std::to_string(id.handoff_c) + ")";
    if (task.factors.empty()) return;
    expression += "/(";
    for (const auto& factor : task.factors) {
        if (!id.handoff_factors.empty()) {
            id.handoff_factors += ',';
            expression += '*';
        }
        id.handoff_factors += factor;
        expression += factor;
    }
    expression += ')';
}

std::string data_filename(std::string name) {
    // Desktop worktodo rows may include an absolute Windows save path.
    const auto separator = name.find_last_of("/\\");
    if (separator != std::string::npos) name.erase(0, separator + 1);
    if (name.empty() || name == "." || name == "..")
        throw std::invalid_argument("Invalid save filename");
    return name;
}

struct InvalidWorktodo : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

void read_task(EcmAndroidRunRequest& req, mpz_ptr n, Stage1Identity& identity) {
    std::string error;
    if (req.worktodo.empty()) {
        if (!ecm_parse_expression(req.n_expr, n, &error))
            throw std::invalid_argument(error);
        return;
    }
    req.save_append = true;
    if (req.worktodo.rfind("ECMSTAGE1=", 0) == 0) {
        EcmStage2Task task;
        if (!ecm_parse_stage1_line(req.worktodo, task, error) ||
            !ecm_extract_b1_from_save_name(task.save_name, &req.b1, error) ||
            !ecm_compute_stage2_n(task, n, error))
            throw InvalidWorktodo(error);
        const auto leaf = data_filename(task.save_name);
        const auto prefix = lower_ascii(leaf.substr(0, leaf.find('_')));
        if (prefix == "m0" || prefix == "m2" || prefix == "m3")
            throw std::invalid_argument("This worktodo row selects Montgomery via its save name");
        req.b2 = std::stod(task.b2_text);
        req.gpu_curves = task.curves_to_run;
        req.save_file = ecm_save::prefixed_name(leaf, "e");
        set_target(task, identity, req.n_expr);
        return;
    }
    Ecm2Task task;
    if (!ecm_parse_ecm2_line(req.worktodo, task, error) || !ecm_compute_ecm2_n(task, n, error))
        throw InvalidWorktodo(error);
    req.b1 = task.B1;
    req.b2 = task.B2;
    req.gpu_curves = task.has_curves ? task.curves_to_run : 100;
    req.sigma_fixed = task.has_sigma;
    req.sigma = task.sigma;
    set_target(task, identity, req.n_expr);
}

std::string run_task(EcmAndroidRunRequest req) {
    Stage1Options options;
    ecm_edwards::Integer modulus;
    try {
        read_task(req, modulus.v, options.identity);
    } catch (const InvalidWorktodo& error) {
        ecm_ts_fprintf(stderr, "Invalid Worktodo: %s\n", error.what());
        return "RESULT: INVALID WORKTODO\n";
    }
    if (!std::isfinite(req.b1) || req.b1 < 2 || req.b1 > 5000000000. || std::floor(req.b1) != req.b1 ||
        !std::isfinite(req.b2) || req.b2 < 0 || req.b2 >= 0x1p64 || std::floor(req.b2) != req.b2 ||
        !req.gpu_curves || req.device_index < 0 ||
        !std::isfinite(req.gpu_ckpt_sec) || req.gpu_ckpt_sec < 0 ||
        req.gpu_ckpt_sec > double(UINT32_MAX) / 1000)
        throw std::invalid_argument("Invalid Edwards Stage1 bounds, curve count, device or checkpoint interval");
    if (req.sigma_fixed && !sigma_batch_fits(req.sigma, req.gpu_curves))
        throw std::invalid_argument("Edwards sigma range exceeds 64 bits");

    auto& execution = options.execution;
    configure_ntt(execution, req.device_index, req.ntt_type);
    NttTuneGrid policy;
    parse_ntt_tune_spec(req.batch_options, policy);
    execution.ntt.batch_policy.apply(policy);
    execution.verbose = req.verbose;
    execution.ntt_diagnostics = req.verbose;
    execution.ntt_report_selection = true;
    if (execution.ntt.edwards_prpll_type()) {
        execution.ntt.curve_init = NttCurveInit::Gmp;
        execution.ntt.naf_gpu_min_bits = UINT32_MAX;
    }
    options.identity.sigma_fixed = req.sigma_fixed;
    options.identity.fixed_sigma64 = req.sigma;
    options.identity.random_sigma = !req.sigma_fixed;
    const auto exponent = ntt_arithmetic_bits(modulus.v, options);
    if (!exponent)
        throw std::invalid_argument("Selected NTT type does not support this Mersenne exponent or cofactor");

    const auto root = fs::u8path(ecm_io::work_dir());
    options.persistence.tmp_dir = root.u8string();
    options.persistence.results_file = (root / "stage1_results.jsonl").u8string();
    options.persistence.submission_file = (root / "results.json.txt").u8string();
    options.persistence.ckpt_ms = static_cast<unsigned long>(std::llround(req.gpu_ckpt_sec * 1000));
    execution.ntt.prpll_cache_dir = (root / "opencl_cache" / "prpll").u8string();
    if (!req.save_file.empty()) {
        req.save_file = data_filename(req.save_file);
        if (lower_ascii(fs::u8path(req.save_file).extension().u8string()) != ".save")
            throw std::invalid_argument("Edwards output filename must end in .save");
    }

    ecm_runtime_config().kernel_root = materialize_ntt_kernel_assets(root / "opencl_resources");
    OpenClSession opencl;

    ecm_ts_fprintf(stdout, "Edwards NTT N=%s p=%u B1=%.0f curves=%u type=%d\n",
                   req.n_expr.c_str(), exponent, req.b1, req.gpu_curves, req.ntt_type);
    const Stage1Request request{modulus.v, req.b1, req.b2, req.gpu_curves, req.save_file,
                                req.save_append, req.n_expr, options};
    const TaskDependencies deps{ecm_opencl_stage1::run_ntt_stage1, build_identity, naf_window};
    const auto result = run_stage1_task(request, deps);
    if (result.status() == TaskStatus::Stopped) return "RESULT: STOPPED\n";
    if (result.status() != TaskStatus::Completed) return "RESULT: ERROR\n";
    bool found_factor = false;
    if (result.has_factors() && result.has_found()) {
        for (uint32_t i = 0; i < result.curves(); ++i) {
            if (result.found(i) != ECM_FACTOR_FOUND_STEP1) continue;
            found_factor = true;
            std::string factor(mpz_sizeinbase(result.factor(i), 10) + 2, '\0');
            mpz_get_str(factor.data(), 10, result.factor(i));
            ecm_ts_fprintf(stdout, "factor[%u]=%s\n", i, factor.c_str());
        }
    }
    const auto& range = result.save_range();
    if (!found_factor && req.b2 > req.b1 && range.valid && !range.records.empty()) {
        auto leaf = fs::u8path(range.path).filename().u8string();
        for (size_t pos = 0; (pos = leaf.find('"', pos)) != std::string::npos; pos += 2)
            leaf.insert(pos, 1, '"');
        std::ostringstream handoff;
        handoff << "ECMSTAGE2N=\"" << leaf << "\"," << std::fixed << std::setprecision(0) << req.b2
                << ',' << range.skip << ',' << range.records.size();
        const auto line = handoff.str();
        ecm_ts_fprintf(stdout, "%s\n", line.c_str());
        const auto queue = root / "worktodo.stage2.txt";
        try {
            const ecm_io::FileLock lock(queue.u8string());
            ecm_io::append_durable_line(queue, line);
        } catch (const std::exception& e) {
            ecm_ts_fprintf(stderr, "Could not export worktodo.stage2.txt: %s\n", e.what());
        }
    }
    return "RESULT: OK\n";
}
template<class Work>
std::string capture_ntt(Work work) {
    std::string log;
    const bool live_log = android_ecm_log_listener_active();
    android_ecm_log_begin(live_log ? nullptr : &log);
    std::string status;
    try {
        AndroidStream stream;
        status = work();
    } catch (const std::exception& e) {
        ecm_ts_fprintf(stderr, "%s\n", e.what());
        status = "RESULT: ERROR\n";
    } catch (const char* error) {
        ecm_ts_fprintf(stderr, "%s\n", error);
        status = "RESULT: ERROR\n";
    } catch (const std::string& error) {
        ecm_ts_fprintf(stderr, "%s\n", error.c_str());
        status = "RESULT: ERROR\n";
    }
    android_ecm_log_end();
    return live_log ? status : log + status;
}
} // namespace

std::string run_edwards_ntt_android(const EcmAndroidRunRequest& req) {
    return capture_ntt([&] { return run_task(req); });
}

std::string run_edwards_tune_android(const EcmAndroidTuneRequest& req) {
    return capture_ntt([&]() -> std::string {
        if (!std::isfinite(req.b1) || req.b1 < 2 || req.b1 > 5000000000. || std::floor(req.b1) != req.b1 ||
            req.device_index < 0)
            throw std::invalid_argument("Invalid Edwards NTT tune parameters");

        NttTuneGrid grid;
        parse_ntt_tune_spec(req.spec, grid);
        if (grid.pm1) throw std::invalid_argument("The Android Tune page runs Edwards NTT");
        if (grid.types.empty()) grid.types = {0, 1, 20, 71, 74};

        Stage1Options options;
        configure_ntt(options.execution, req.device_index, -1);
        options.execution.ntt.batch_policy.apply(grid);
        ecm_ts_fprintf(stdout, "-tune \"%s\" %.0f  (OpenCL device %d)\n",
                       req.spec.c_str(), req.b1, req.device_index);
        const auto root = fs::u8path(ecm_io::work_dir());
        options.execution.ntt.prpll_cache_dir = (root / "opencl_cache" / "prpll").u8string();
        ecm_runtime_config().kernel_root = materialize_ntt_kernel_assets(root / "opencl_resources");

        OpenClSession opencl;
        const int status = ecm_opencl_stage1::tune_ntt(options, req.b1, grid, false, 0,
            [](const std::string& progress) {
                if (android_ecm_log_listener_active()) ecm_ts_fprintf(stdout, "\r%s\n", progress.c_str());
            });
        if (ecm_stage1_stop_requested()) return "RESULT: STOPPED\n";
        return status == 0 ? "RESULT: OK\n" : "RESULT: ERROR\n";
    });
}

std::optional<std::size_t> android_tune_profile(const std::string& source) {
    const auto destination = fs::u8path(tune_profile_path());
    const auto bytes = ecm_io::read_tune_file(source.empty() ? destination : fs::u8path(source));
    if (!bytes) {
        if (source.empty()) return std::nullopt;
        throw std::runtime_error("Tune profile file is missing");
    }
    const auto rows = ecm_opencl_stage1::count_ntt_tune_rows(*bytes);
    if (!source.empty()) {
        ecm_io::TuneFileWriter writer(destination);
        writer.write(*bytes);
    }
    return rows;
}
#endif
