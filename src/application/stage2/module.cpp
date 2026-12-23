#include "ecm/stage1/module_abi.h"
#include "ecm/stage2/module_abi.h"
#include "application/stage2/launch.h"

#include <iostream>
#include <sstream>
#include <vector>

namespace {
int32_t run(const ecm_stage2_module_request* request) noexcept {
    try {
        if (!request || request->size < sizeof(*request) || !request->argv || !request->argc ||
            request->argc > INT32_MAX || request->config_size > SIZE_MAX ||
            (request->config_path && (!request->config_toml || request->worker < 1)))
            throw std::invalid_argument("invalid Stage2 module request");
        std::vector<std::string> storage(request->argv, request->argv + request->argc);
        std::vector<char*> args;
        args.reserve(storage.size() + 1);
        for (auto& arg : storage) args.push_back(arg.data());
        args.push_back(nullptr);
        ecm_stage2::LaunchConfig launch;
        if (request->config_path) {
            launch.path = std::filesystem::u8path(request->config_path);
            launch.worker = request->worker;
            std::istringstream toml(std::string(request->config_toml, static_cast<size_t>(request->config_size)));
            if (!ecm_config::read_toml(toml, launch.path.u8string(), launch.lines, ecm_config::TomlReadMode::Stage2,
                                      nullptr, nullptr, launch.worker))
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
}

extern "C" __declspec(dllexport) const ecm_stage2_module_api* ecm_stage2_query(uint32_t abi) noexcept {
#if defined(ECM_STAGE2_OPENCL)
    constexpr auto backend = ECM_STAGE1_MODULE_OPENCL;
#else
    constexpr auto backend = ECM_STAGE1_MODULE_CUDA;
#endif
    static const ecm_stage2_module_api api{ECM_STAGE2_MODULE_ABI, sizeof(api), backend, run};
    return abi == api.abi ? &api : nullptr;
}
