#ifndef ECM_STAGE1_MODULE_ABI_H
#define ECM_STAGE1_MODULE_ABI_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ECM_STAGE1_MODULE_ABI 3u
#define ECM_STAGE1_MODULE_OPENCL 1u
#define ECM_STAGE1_MODULE_CUDA 2u

/* The module runs the complete Stage1 command synchronously. The optional
   configuration snapshot is borrowed for the duration of the call. */
typedef struct {
    uint32_t size, argc;
    const char *const *argv;
    const char *config_path, *config_toml;
    uint64_t config_size;
} ecm_stage1_module_request;

typedef struct {
    uint32_t abi, size, backend;
    int32_t (*run)(const ecm_stage1_module_request *);
} ecm_stage1_module_api;

typedef const ecm_stage1_module_api *(*ecm_stage1_module_query)(uint32_t);

#ifdef __cplusplus
}
#endif
#endif
