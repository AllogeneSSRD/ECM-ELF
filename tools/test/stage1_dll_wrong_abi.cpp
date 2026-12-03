#include "ecm/stage1/module_abi.h"

extern "C" __declspec(dllexport) const ecm_stage1_module_api* ecm_stage1_query(uint32_t) {
    static const ecm_stage1_module_api api{ECM_STAGE1_MODULE_ABI + 1, sizeof(api),
                                          ECM_STAGE1_MODULE_OPENCL, nullptr};
    return &api;
}
