// GMP-ECM verbosity, logging and return codes used by the Montgomery driver.
// The logging adapters are defined in src/cuda/factory.cpp.
#pragma once

/* Project return codes: ECM_NO_FACTOR_FOUND, ECM_FACTOR_FOUND_STEP1,
   ECM_ERROR, ECM_PARAM_BATCH_32BITS_D, ... */
#include "../../common/stage1/libecm_compat.h"

/* ── GMP-ECM verbosity levels (values must match GMP-ECM semantics) ────────
   outputf(level, ...) prints when the active verbose threshold >= level.
   OUTPUT_ERROR is special: always emitted (to stderr). */
#define OUTPUT_ERROR      (-1)
#define OUTPUT_ALWAYS       0
#define OUTPUT_NORMAL       1
#define OUTPUT_VERBOSE      2
#define OUTPUT_RESVERBOSE   3
#define OUTPUT_DEVVERBOSE   4
#define OUTPUT_TRACE        5

/* ── CGBN GPU limits (from GMP-ECM ecm-gpu.h) ───────────────────────────── */
#ifndef ECM_GPU_CGBN_MAX_BITS
#define ECM_GPU_CGBN_MAX_BITS (32 * 1024)
#endif
#ifndef ECM_GPU_CURVES_BY_BLOCK
#define ECM_GPU_CURVES_BY_BLOCK 32
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Logging shims (defined in src/cuda/factory.cpp). */
void outputf(int verbosity, const char *format, ...);
int  test_verbose(int level);

/* Sets the active verbose threshold used by outputf/test_verbose. Called by the
   CUDA backend before entering cgbn_ecm_stage1. */
void ecm_cuda_set_verbose(int level);

#ifdef __cplusplus
}

// The Montgomery runtime passes an instantiated kernel to the diagnostics in factory.cpp.
void ecm_cuda_print_ptx_version(const void* kernel);
#endif
