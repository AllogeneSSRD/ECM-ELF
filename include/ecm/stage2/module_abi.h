#ifndef ECM_STAGE2_MODULE_ABI_H
#define ECM_STAGE2_MODULE_ABI_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ECM_STAGE2_MODULE_ABI 1u

/* The caller owns all data for the synchronous call. The CLI result is the
   original process exit code. Paths and the TOML snapshot use UTF-8. */
typedef struct {
    uint32_t size, argc;
    const char *const *argv;
    const char *config_path;
    const char *config_toml;
    uint64_t config_size;
    int32_t worker;
} ecm_stage2_module_request;

typedef struct {
    uint32_t abi, size, backend;
    int32_t (*run)(const ecm_stage2_module_request *);
} ecm_stage2_module_api;

typedef const ecm_stage2_module_api *(*ecm_stage2_module_query)(uint32_t);

#ifdef __cplusplus
}
#endif
#endif
