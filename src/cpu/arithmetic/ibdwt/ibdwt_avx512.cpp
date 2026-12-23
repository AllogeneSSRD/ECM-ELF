// Compiled ONLY with /arch:AVX512 (MSVC) or -mavx512f -mavx512dq (GCC/Clang).
// Guarded by runtime CPUID + XCR0 checks in ibdwt_dispatch.cpp before invocation.
#include "ibdwt_simd_traits.h"
#include "ibdwt_kernel_impl.inl"

namespace ecm_cpu::ibdwt {

BatchStatus mul_mod_mersenne_avx512(const DwtScalarPlan& plan, mpz_srcptr ring_mod,
                                    const mpz_t* a, const mpz_t* b, mpz_t* out,
                                    double* max_roundoff) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    return detail::mul_mod_mersenne_impl<Avx512F64>(plan, ring_mod, a, b, out, max_roundoff);
#else
    (void)plan; (void)ring_mod; (void)a; (void)b; (void)out; (void)max_roundoff;
    return BatchStatus::InvalidArgument;
#endif
}

BatchStatus sqr_mod_mersenne_avx512(const DwtScalarPlan& plan, mpz_srcptr ring_mod,
                                    const mpz_t* a, mpz_t* out, double* max_roundoff) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    return detail::sqr_mod_mersenne_impl<Avx512F64>(plan, ring_mod, a, out, max_roundoff);
#else
    (void)plan; (void)ring_mod; (void)a; (void)out; (void)max_roundoff;
    return BatchStatus::InvalidArgument;
#endif
}

BatchStatus edwards_stage1_avx512(const EdwardsBatchRequest& req, EdwardsBatchMetrics& metrics) {
#if defined(__AVX512F__) && defined(__AVX512DQ__)
    return detail::edwards_stage1_impl<Avx512F64>(req, metrics);
#else
    (void)req; (void)metrics;
    return BatchStatus::InvalidArgument;
#endif
}

} // namespace ecm_cpu::ibdwt
