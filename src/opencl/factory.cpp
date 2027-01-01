/* opencl_backend_glue.cpp — OpenCL implementation of the ECM backend seam.

   Linked only into the `ecm` executable. Each hook forwards to the pre-existing
   OpenCL host functions, so the shared driver behaves exactly as before.
*/

#include "../../include/ecm/stage1/gpu_backend.h"
#include "../common/stage1/libecm_compat.h"                    /* ECM_ERROR */

#include "stage1/montgomery/api.h"            /* gpu_prepare_opencl */
#include "runtime/device.h"              /* ecm_opencl::configure_device_index */
#include "../common/stage1/sigma.h"
#include "arithmetic/path_registry.h" /* opencl_ecm_print_available_kernels */
#include "../../include/ecm/platform/logging.h"         /* ecm_ts_fprintf */

#include <string.h>                 /* memset */

extern "C" const char *ecm_backend_name(void) {
    return "OpenCL";
}

extern "C" const char *ecm_backend_stage1_param_error(int gpu_param) {
    if (gpu_param == 3) return nullptr;
    if (gpu_param == 0 || gpu_param == 2)
        return "PARAM0 and PARAM2 are not implemented for the OpenCL backend; use PARAM3 or ecm_cuda";
    return "unknown GPU parametrization (expected 0, 2 or 3)";
}

extern "C" void ecm_backend_print_kernels(FILE *out) {
    opencl_ecm_print_available_kernels(out);
}

extern "C" int ecm_backend_prepare(size_t n_log2, int verbose, int device_index,
                                   const char *gpu_mul_path, const char *gpu_sqr_path,
                                   const char *gpu_add_path, const char *gpu_sub_path,
                                   const char *gpu_special_mult_path) {
    if (!ecm_opencl::configure_device_index(device_index, true)) {
        return 1;
    }
    return gpu_prepare_opencl(n_log2, verbose, gpu_mul_path, gpu_sqr_path,
                              gpu_add_path, gpu_sub_path, gpu_special_mult_path);
}

/* --gpu-info is a CUDA-only report (it describes CGBN container tiers and the occupancy
   of the cubin the CUDA backend would launch; the OpenCL .cl kernels have neither).
   Say so plainly and let the driver exit 0 -- asking a question this build cannot answer
   is not a failure. */
extern "C" int ecm_backend_query_gpu(int device_index, int gpu_param, int edwards, uint32_t want_bits,
                                     ecm_backend_gpu_info *out, const char **err) {
    (void)device_index; (void)gpu_param; (void)edwards; (void)want_bits;
    /* Zero it so a caller that ignores the return value cannot read garbage. */
    if (out != nullptr) memset(out, 0, sizeof(*out));
    if (err != nullptr) *err = "not applicable to the OpenCL backend";
    return ECM_BACKEND_QUERY_NOT_APPLICABLE;
}

extern "C" int ecm_backend_stage1(void* checkpoint_context, mpz_t *factors, int *array_found,
                                  const mpz_t N, const mpz_t s,
                                  uint32_t curves, uint64_t *sigma,
                                  unsigned long checkpoint_interval_ms,
                                  float *gputime, int verbose, int gpu_param,
                                  uint64_t B1, uint32_t torsion,
                                  const char *gpu_mul_path, const char *gpu_sqr_path,
                                  const char *gpu_add_path, const char *gpu_sub_path,
                                  const char *gpu_special_mult_path) {
    if (!checkpoint_context) return -1;

    /* gpu_param = 0 (Suyama param0) and 2 (param2 batch-2 / 6-torsion) exist for the
       CUDA/CGBN kernels only: the OpenCL .cl kernels still bake in the batch
       parametrization's fixed shape (P = (2:1), difference x = 2, a24 = the 32-bit d).
       Refuse loudly instead of silently running a different curve family than the user
       asked for -- docs §20.5. */
    (void)B1; (void)torsion;
    if (const auto* reason = ecm_backend_stage1_param_error(gpu_param)) {
        ecm_ts_fprintf(stderr, "ERROR: %s\n", reason);
        return ECM_ERROR;
    }
    /* The batch parametrization carries d = sigma/2^32 as a 32-bit kernel value. */
    if (sigma == nullptr || !ecm_stage1::montgomery_sigma_batch_fits(*sigma, curves, 3)) {
        ecm_ts_fprintf(stderr,
                       "ERROR: the OpenCL batch path needs sigma + curves <= 2^32.\n");
        return ECM_ERROR;
    }
    uint32_t sigma32 = (uint32_t)*sigma;
    const int rc = opencl_ecm_stage1(checkpoint_context, factors, array_found, N, s, curves, &sigma32,
                                     checkpoint_interval_ms, gputime, verbose,
                                     gpu_mul_path, gpu_sqr_path, gpu_add_path,
                                     gpu_sub_path, gpu_special_mult_path);
    *sigma = sigma32;               /* the backend may override it from a checkpoint */
    return rc;
}
