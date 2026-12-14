#pragma once

#include "../runtime/cgbn_opencl.h"

#include <gmp.h>

#include <cstdint>

int opencl_ecm_selftest_montgomery(const mpz_t N, uint32_t bits);
// The caller owns the returned kernel and must retain its context and limb width.
cl_kernel opencl_build_mont_check(cgbn::opencl::context_t& ctx, uint32_t limbs);
bool opencl_check_mont_mul(cgbn::opencl::context_t& ctx, cl_kernel kernel, mpz_srcptr n,
                           uint32_t limbs, uint32_t np0);
