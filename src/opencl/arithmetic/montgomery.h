#pragma once

#include <gmp.h>

#include <cstdint>

#ifndef OPENCL_ECM_MAX_LIMBS
#define OPENCL_ECM_MAX_LIMBS 320
#endif

void ecm_from_mpz(const mpz_t s, uint32_t *x, uint32_t count);
void ecm_to_mpz(mpz_t r, const uint32_t *x, uint32_t count);
uint32_t ecm_find_np0(const mpz_t N);
void ecm_to_montgomery(uint32_t *out, const mpz_t bn, const mpz_t N, uint32_t bits,
                       uint32_t limbs);
void ecm_from_montgomery(mpz_t out, const mpz_t mont, const mpz_t N, uint32_t np0,
                         uint32_t limbs);
void ecm_curves_from_montgomery(uint32_t *data, uint32_t curves, uint32_t limbs, const mpz_t N,
                                uint32_t np0);
