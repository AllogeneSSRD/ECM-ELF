#include "ecm/platform/resources.h"
#include "ecm/stage1/module_abi.h"

#if defined(ECM_STAGE2_OPENCL)
#include "ecm/platform/windows_image.h"
#include "opencl/runtime/cgbn_opencl.h"
#endif

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int ecm_stage1_worker(int argc, char** argv, const ecm_stage1_module_request&);

namespace {
int32_t run(const ecm_stage1_module_request* request) noexcept {
    try {
        if (!request || request->size < sizeof(*request) || !request->argv || !request->argc ||
            request->argc > INT32_MAX || request->config_size > SIZE_MAX ||
            (request->config_path && !request->config_toml))
            throw std::invalid_argument("invalid Stage1 module request");

#if defined(ECM_STAGE2_OPENCL)
        static const int anchor = 0;
        cgbn::opencl::set_stage1_module_resource_root(
            ecm_resources::opencl(ecm_platform::windows_image_path(&anchor).parent_path(), true).u8string());
#endif
        std::vector<std::string> storage(request->argv, request->argv + request->argc);
        std::vector<char*> args;
        args.reserve(storage.size() + 1);
        for (auto& arg : storage) args.push_back(arg.data());
        args.push_back(nullptr);
        return ecm_stage1_worker(static_cast<int>(storage.size()), args.data(), *request);
    } catch (const std::exception& error) {
        std::cerr << "Stage1 module: " << error.what() << '\n';
    } catch (...) {
        std::cerr << "Stage1 module: unexpected failure\n";
    }
    return 1;
}
}

extern "C" __declspec(dllexport) const ecm_stage1_module_api* ecm_stage1_query(uint32_t abi) noexcept {
#if defined(ECM_STAGE2_OPENCL)
    constexpr auto backend = ECM_STAGE1_MODULE_OPENCL;
#else
    constexpr auto backend = ECM_STAGE1_MODULE_CUDA;
#endif
    static const ecm_stage1_module_api api{ECM_STAGE1_MODULE_ABI, sizeof(api), backend, run};
    return abi == api.abi ? &api : nullptr;
}
