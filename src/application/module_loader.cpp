#include "module_loader.h"
#include "worker_dispatch.h"
#include "ecm/platform/cuda_loading.h"
#include "ecm/platform/gpu_worker.h"
#include "ecm/stage1/gpu_backend.h"
#include "ecm/stage1/module_abi.h"
#include "application/stage2/launch.h"
#include "ecm/stage2/module_abi.h"
#include "io/generated/ecm_config_generated.h"
#include "io/config.h"

#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Backend {
    uint32_t kind;
    const char* name;
    const char* file;
};

constexpr Backend opencl{ECM_STAGE1_MODULE_OPENCL, "OpenCL", "ecm_opencl.dll"};
constexpr Backend cuda{ECM_STAGE1_MODULE_CUDA, "CUDA", "ecm_cuda.dll"};

auto module_path(const Backend& backend) {
    return ecm_gpu::backend_module_path(ecm_cli::executable_directory(), backend.file);
}

struct Module {
    HMODULE image = nullptr;
    std::string failure;

    explicit Module(const Backend& backend) {
        try {
            const auto path = module_path(backend);
            if (!std::filesystem::is_regular_file(path)) {
                failure = "module not installed: " + path.u8string();
                return;
            }
            image = LoadLibraryExW(path.c_str(), nullptr,
                                   LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
                                       LOAD_LIBRARY_SEARCH_APPLICATION_DIR |
                                       LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (!image) {
                const auto error = GetLastError();
                failure = "module or dependency could not load (Win32 " + std::to_string(error) +
                          "): " + path.u8string();
            }
        } catch (const std::exception& e) {
            failure = e.what();
        }
    }

    // Keep the module mapped until process exit, including its CRT state.
};

bool available(std::string_view name, int device) {
    const auto& backend = name == "cuda" ? cuda : opencl;
    return std::filesystem::is_regular_file(module_path(backend)) &&
           (&backend != &cuda || ecm_gpu::cuda_visible(device));
}

const Backend& select_backend(std::string_view mode, int device) {
    if (mode.empty() || mode == "auto")
        return available("cuda", device) ? cuda : opencl;
    if (mode == "cuda")
        return cuda;
    if (mode == "opencl")
        return opencl;
    throw std::invalid_argument("--gpu-backend must be auto, cuda or opencl");
}

std::string serialize_snapshot(const std::vector<ecm_config::TomlLine>& lines) {
    std::string snapshot;
    for (const auto& line : lines) {
        snapshot += line.raw;
        snapshot += '\n';
    }
    return snapshot;
}

const Module& module_for(const Backend& backend) {
    if (&backend == &cuda) {
        static const Module value(cuda);
        return value;
    }
    static const Module value(opencl);
    return value;
}

} // namespace

namespace ecm_stage1_module {
int run(std::string_view mode, int device, int argc, char** argv, const ParsedConfig* config) {
    const auto& backend = select_backend(mode, device);
    if (&backend == &cuda)
        ecm_cuda_default_module_loading();

    const auto& module = module_for(backend);
    const auto name = std::string(backend.name) + " Stage1 ";
    if (!module.image)
        throw std::runtime_error(name + module.failure);

    const auto query =
        reinterpret_cast<ecm_stage1_module_query>(GetProcAddress(module.image, "ecm_stage1_query"));
    const auto* api = query ? query(ECM_STAGE1_MODULE_ABI) : nullptr;
    if (!api || api->abi != ECM_STAGE1_MODULE_ABI || api->size < sizeof(*api) ||
        api->backend != backend.kind || !api->run)
        throw std::runtime_error(name + "module ABI incompatible or unavailable");

    const std::string snapshot = config ? serialize_snapshot(config->lines) : std::string{};
    const ecm_stage1_module_request request{sizeof(request),
                                            static_cast<uint32_t>(argc),
                                            argv,
                                            config ? config->path.c_str() : nullptr,
                                            snapshot.data(),
                                            snapshot.size()};
    return api->run(&request);
}
} // namespace ecm_stage1_module

namespace ecm_stage2_module {
namespace {
int run_gpu(int argc, char** argv, const ecm_stage2::LaunchConfig* launch) {
    std::string mode;
    int device = -1;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option = argv[i];
        if (option != "--gpu-backend" && option != "--device")
            continue;
        if (++i == argc)
            throw std::invalid_argument("missing value for " + std::string(option));
        if (option == "--gpu-backend")
            mode = argv[i];
        else
            device = std::stoi(argv[i]);
    }
    if (launch) {
        const auto settings =
            ecm_config::read_stage2(ecm_config::cli_entries(launch->lines, launch->worker, true));
        if (mode.empty())
            mode = settings.gpu_backend;
        if (device < 0)
            device = settings.device;
        if (device < 0) {
            EcmQueueConfig shared;
            ecm_queue_config_project(launch->lines, launch->path.u8string(), launch->worker, shared,
                                     {"device"});
            device = shared.device;
        }
    }
    const auto& backend = select_backend(mode, device < 0 ? 0 : device);
    const auto& module = module_for(backend);
    if (!module.image)
        throw std::runtime_error(std::string(backend.name) + " Stage2 " + module.failure);
    const auto query =
        reinterpret_cast<ecm_stage2_module_query>(GetProcAddress(module.image, "ecm_stage2_query"));
    const auto* api = query ? query(ECM_STAGE2_MODULE_ABI) : nullptr;
    if (!api || api->abi != ECM_STAGE2_MODULE_ABI || api->size < sizeof(*api) ||
        api->backend != backend.kind || !api->run)
        throw std::runtime_error(std::string(backend.name) +
                                 " Stage2 module ABI incompatible or unavailable");

    const std::string path = launch ? launch->path.u8string() : std::string{};
    const std::string snapshot = launch ? serialize_snapshot(launch->lines) : std::string{};
    // The host already rejected empty or invalid TOML files. No lines means
    // the optional default file was absent, so there is no snapshot to parse.
    const ecm_stage2_module_request request{sizeof(request),
                                            static_cast<uint32_t>(argc),
                                            argv,
                                            snapshot.empty() ? nullptr : path.c_str(),
                                            snapshot.data(),
                                            snapshot.size(),
                                            launch ? launch->worker : 0};
    return api->run(&request);
}
} // namespace

int run(int argc, char** argv) {
    return ecm_stage2::run_combined_stage2(argc, argv, run_gpu, available);
}
} // namespace ecm_stage2_module

extern "C" const char* ecm_backend_name() {
    return "GPU DLL";
}

extern "C" const char* ecm_backend_stage1_param_error(int) {
    return "a GPU module must own Stage1 GPU execution";
}

extern "C" void ecm_backend_print_kernels(FILE* out) {
    std::fputs("Select an installed GPU module with --gpu-backend cuda or opencl\n", out);
}

extern "C" int ecm_backend_query_gpu(int, int, int, uint32_t, ecm_backend_gpu_info*,
                                     const char** error) {
    *error = "a GPU module must own Stage1 GPU information";
    return ECM_BACKEND_QUERY_FAILED;
}
