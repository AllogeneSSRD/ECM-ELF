#include "ecm/platform/resources.h"
#include "ecm/stage1/module_abi.h"
#include "ecm/stage2/module_abi.h"
#include "application/stage2/launch.h"

#if defined(ECM_STAGE2_OPENCL)
#include "ecm/platform/windows_image.h"
#include "opencl/runtime/cgbn_opencl.h"
#endif

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

int ecm_stage1_worker(int argc, char** argv, const ecm_stage1_module_request&);

namespace {
#if defined(ECM_STAGE2_OPENCL)
constexpr auto backend = ECM_STAGE1_MODULE_OPENCL;
#else
constexpr auto backend = ECM_STAGE1_MODULE_CUDA;
#endif

template <class Request> bool valid_request(const Request* request) {
    return request && request->size >= sizeof(*request) && request->argv && request->argc &&
           request->argc <= INT32_MAX && request->config_size <= SIZE_MAX &&
           (!request->config_path || request->config_toml) &&
           std::all_of(request->argv, request->argv + request->argc,
                       [](const char* arg) { return arg != nullptr; });
}

// The DLL borrows the host arguments. Keep the writable strings alive for the synchronous call.
std::vector<char*> mutable_argv(std::vector<std::string>& storage) {
    std::vector<char*> args;
    args.reserve(storage.size() + 1);
    for (auto& arg : storage)
        args.push_back(arg.data());
    args.push_back(nullptr);
    return args;
}

int32_t run_stage1(const ecm_stage1_module_request* request) noexcept {
    try {
        if (!valid_request(request))
            throw std::invalid_argument("invalid Stage1 module request");

#if defined(ECM_STAGE2_OPENCL)
        static const int anchor = 0;
        cgbn::opencl::set_stage1_module_resource_root(
            ecm_resources::opencl(ecm_platform::windows_image_path(&anchor).parent_path(), true)
                .u8string());
#endif
        std::vector<std::string> storage(request->argv, request->argv + request->argc);
        auto args = mutable_argv(storage);
        return ecm_stage1_worker(static_cast<int>(storage.size()), args.data(), *request);
    } catch (const std::exception& error) {
        std::cerr << "Stage1 module: " << error.what() << '\n';
    } catch (...) {
        std::cerr << "Stage1 module: unexpected failure\n";
    }
    return 1;
}

int32_t run_stage2(const ecm_stage2_module_request* request) noexcept {
    try {
        if (!valid_request(request) || (request->config_path && request->worker < 1))
            throw std::invalid_argument("invalid Stage2 module request");
        std::vector<std::string> storage(request->argv, request->argv + request->argc);
        auto args = mutable_argv(storage);
        ecm_stage2::LaunchConfig launch;
        if (request->config_path) {
            launch.path = std::filesystem::u8path(request->config_path);
            launch.worker = request->worker;
            std::istringstream toml(
                std::string(request->config_toml, static_cast<size_t>(request->config_size)));
            if (!ecm_config::read_toml(toml, launch.path.u8string(), launch.lines,
                                       ecm_config::TomlReadMode::Stage2, nullptr, nullptr,
                                       launch.worker))
                throw std::runtime_error("cannot read Stage2 module configuration snapshot");
        }
        return ecm_stage2::run_gpu_stage2(static_cast<int>(storage.size()), args.data(),
                                          request->config_path ? &launch : nullptr);
    } catch (const std::exception& error) {
        std::cerr << "Stage2 module: " << error.what() << '\n';
    } catch (...) {
        std::cerr << "Stage2 module: unexpected failure\n";
    }
    return 2;
}
} // namespace

extern "C" __declspec(dllexport) const ecm_stage1_module_api*
ecm_stage1_query(uint32_t abi) noexcept {
    static const ecm_stage1_module_api api{ECM_STAGE1_MODULE_ABI, sizeof(api), backend, run_stage1};
    return abi == api.abi ? &api : nullptr;
}

extern "C" __declspec(dllexport) const ecm_stage2_module_api*
ecm_stage2_query(uint32_t abi) noexcept {
    static const ecm_stage2_module_api api{ECM_STAGE2_MODULE_ABI, sizeof(api), backend, run_stage2};
    return abi == api.abi ? &api : nullptr;
}
