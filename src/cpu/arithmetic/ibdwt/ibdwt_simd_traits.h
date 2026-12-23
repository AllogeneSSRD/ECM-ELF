#pragma once

// Include ONLY from ISA-specialized translation units (ibdwt_avx2.cpp / ibdwt_avx512.cpp).
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

#if defined(_MSC_VER)
#define IBDWT_FORCEINLINE __forceinline
#define IBDWT_NOINLINE __declspec(noinline)
#define IBDWT_RESTRICT __restrict
#else
#define IBDWT_FORCEINLINE __attribute__((always_inline)) inline
#define IBDWT_NOINLINE __attribute__((noinline))
#define IBDWT_RESTRICT __restrict__
#endif

namespace ecm_cpu::ibdwt {

#if defined(__AVX2__)
struct Avx2F64 {
    using Vec = __m256d;
    static constexpr size_t kLanes = 4;
    static constexpr size_t kAlign = 32;

    static IBDWT_FORCEINLINE Vec zero() noexcept { return _mm256_setzero_pd(); }
    static IBDWT_FORCEINLINE Vec splat(double v) noexcept { return _mm256_set1_pd(v); }
    static IBDWT_FORCEINLINE Vec load(const double* p) noexcept { return _mm256_load_pd(p); }
    static IBDWT_FORCEINLINE void store(double* p, Vec v) noexcept { _mm256_store_pd(p, v); }
    static IBDWT_FORCEINLINE Vec loadu(const double* p) noexcept { return _mm256_loadu_pd(p); }
    static IBDWT_FORCEINLINE void storeu(double* p, Vec v) noexcept { _mm256_storeu_pd(p, v); }
    static IBDWT_FORCEINLINE Vec add(Vec a, Vec b) noexcept { return _mm256_add_pd(a, b); }
    static IBDWT_FORCEINLINE Vec sub(Vec a, Vec b) noexcept { return _mm256_sub_pd(a, b); }
    static IBDWT_FORCEINLINE Vec mul(Vec a, Vec b) noexcept { return _mm256_mul_pd(a, b); }
    static IBDWT_FORCEINLINE Vec fmadd(Vec a, Vec b, Vec c) noexcept { return _mm256_fmadd_pd(a, b, c); }
    static IBDWT_FORCEINLINE Vec fmsub(Vec a, Vec b, Vec c) noexcept { return _mm256_fmsub_pd(a, b, c); }
    static IBDWT_FORCEINLINE Vec fnmadd(Vec a, Vec b, Vec c) noexcept { return _mm256_fnmadd_pd(a, b, c); }
    static IBDWT_FORCEINLINE Vec round_nearest(Vec a) noexcept {
        return _mm256_round_pd(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    }
    static IBDWT_FORCEINLINE Vec abs(Vec a) noexcept {
        return _mm256_andnot_pd(_mm256_set1_pd(-0.0), a);
    }
    static IBDWT_FORCEINLINE Vec vmax(Vec a, Vec b) noexcept { return _mm256_max_pd(a, b); }
    static IBDWT_FORCEINLINE bool all_eq(Vec a, Vec b) noexcept {
        return _mm256_movemask_pd(_mm256_cmp_pd(a, b, _CMP_EQ_OQ)) == 0x0F;
    }
    static IBDWT_FORCEINLINE bool all_lt_and_finite(Vec err, Vec limit, Vec carry_sum) noexcept {
        const Vec finite_cmp = _mm256_cmp_pd(_mm256_sub_pd(carry_sum, carry_sum), zero(), _CMP_EQ_OQ);
        const Vec lt_cmp = _mm256_cmp_pd(err, limit, _CMP_LT_OQ);
        return _mm256_movemask_pd(_mm256_and_pd(finite_cmp, lt_cmp)) == 0x0F;
    }
    static IBDWT_FORCEINLINE bool all_finite(Vec carry_sum) noexcept {
        return _mm256_movemask_pd(_mm256_cmp_pd(_mm256_sub_pd(carry_sum, carry_sum), zero(), _CMP_EQ_OQ)) == 0x0F;
    }
};
#endif

#if defined(__AVX512F__) && defined(__AVX512DQ__)
struct Avx512F64 {
    using Vec = __m512d;
    static constexpr size_t kLanes = 8;
    static constexpr size_t kAlign = 64;

    static IBDWT_FORCEINLINE Vec zero() noexcept { return _mm512_setzero_pd(); }
    static IBDWT_FORCEINLINE Vec splat(double v) noexcept { return _mm512_set1_pd(v); }
    static IBDWT_FORCEINLINE Vec load(const double* p) noexcept { return _mm512_load_pd(p); }
    static IBDWT_FORCEINLINE void store(double* p, Vec v) noexcept { _mm512_store_pd(p, v); }
    static IBDWT_FORCEINLINE Vec loadu(const double* p) noexcept { return _mm512_loadu_pd(p); }
    static IBDWT_FORCEINLINE void storeu(double* p, Vec v) noexcept { _mm512_storeu_pd(p, v); }
    static IBDWT_FORCEINLINE Vec add(Vec a, Vec b) noexcept { return _mm512_add_pd(a, b); }
    static IBDWT_FORCEINLINE Vec sub(Vec a, Vec b) noexcept { return _mm512_sub_pd(a, b); }
    static IBDWT_FORCEINLINE Vec mul(Vec a, Vec b) noexcept { return _mm512_mul_pd(a, b); }
    static IBDWT_FORCEINLINE Vec fmadd(Vec a, Vec b, Vec c) noexcept { return _mm512_fmadd_pd(a, b, c); }
    static IBDWT_FORCEINLINE Vec fmsub(Vec a, Vec b, Vec c) noexcept { return _mm512_fmsub_pd(a, b, c); }
    static IBDWT_FORCEINLINE Vec fnmadd(Vec a, Vec b, Vec c) noexcept { return _mm512_fnmadd_pd(a, b, c); }
    static IBDWT_FORCEINLINE Vec round_nearest(Vec a) noexcept {
        return _mm512_roundscale_pd(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    }
    static IBDWT_FORCEINLINE Vec abs(Vec a) noexcept {
        return _mm512_andnot_pd(_mm512_set1_pd(-0.0), a);
    }
    static IBDWT_FORCEINLINE Vec vmax(Vec a, Vec b) noexcept { return _mm512_max_pd(a, b); }
    static IBDWT_FORCEINLINE bool all_eq(Vec a, Vec b) noexcept {
        return _mm512_cmp_pd_mask(a, b, _CMP_EQ_OQ) == 0xFF;
    }
    static IBDWT_FORCEINLINE bool all_lt_and_finite(Vec err, Vec limit, Vec carry_sum) noexcept {
        const __mmask8 fin = _mm512_cmp_pd_mask(_mm512_sub_pd(carry_sum, carry_sum), zero(), _CMP_EQ_OQ);
        const __mmask8 lt = _mm512_cmp_pd_mask(err, limit, _CMP_LT_OQ);
        return (fin & lt) == 0xFF;
    }
    static IBDWT_FORCEINLINE bool all_finite(Vec carry_sum) noexcept {
        return _mm512_cmp_pd_mask(_mm512_sub_pd(carry_sum, carry_sum), zero(), _CMP_EQ_OQ) == 0xFF;
    }
};
#endif

} // namespace ecm_cpu::ibdwt
