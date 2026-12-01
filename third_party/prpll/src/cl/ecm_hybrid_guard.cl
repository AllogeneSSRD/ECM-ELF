// SPDX-License-Identifier: GPL-3.0-only
// Include within PRPLL's FFT323161 branch, before its carry reconstruction.
#ifndef ECM_PRPLL_HYBRID_GUARD
#define ECM_PRPLL_HYBRID_GUARD
extern "C" { __device__ unsigned int ecm_prpll_hybrid_error = 0; }

static __device__ __forceinline__ void ecmPrpllCheckQuotient(float value, float rounded, float bias) {
  constexpr float inverseModulus = 2.0194839183061857038255724444152e-28f;
  constexpr int digitBits = EXP / NWORDS;
#if MUL3
  constexpr int carryBits = digitBits - 31;
#else
  constexpr int carryBits = digitBits - 30;
#endif
  constexpr int quotientBits = carryBits < 3 ? 3 : carryBits > 20 ? 20 : carryBits;
  constexpr float limit = 0.875f * (1u << quotientBits);
  float scaled = value * inverseModulus;
  float distance = fabs(fma(value, inverseModulus, bias - rounded));
  // Allow headroom for the signed 22-bit quotient, the residual CRT term,
  // and the 64-bit carry after shifting by the smallest digit width.
  if (!(fabs(scaled) < limit && distance <= 0.375f)) {
    atomicOr(&ecm_prpll_hybrid_error, 1u);
  }
}
#endif
