#include "common/curve/edwards_init.h"
#include "cpu/arithmetic/ibdwt/ibdwt_dispatch.h"
#include "cpu/stage1/edwards/ecm_edwards_cpu.h"
#include "cpu/stage1/edwards/ibdwt_edwards.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gmp.h>
#include <string>
#include <vector>

namespace {

using namespace ecm_cpu::ibdwt;

struct Rng {
    uint64_t state = 0x202612239e3779b9ull;
    uint64_t next() {
        uint64_t x = (state += 0x9e3779b97f4a7c15ull);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }
    void fill_mod(mpz_ptr out, mpz_srcptr mod) {
        const size_t bits = mpz_sizeinbase(mod, 2);
        const size_t words = (bits + 63) / 64;
        std::vector<uint64_t> buf(words);
        for (auto& w : buf) w = next();
        mpz_import(out, words, -1, sizeof(uint64_t), 0, 0, buf.data());
        mpz_mod(out, out, mod);
    }
};

void fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

void check_ring_arithmetic(SimdIsa isa) {
    const uint32_t lanes = isa_lanes(isa);
    const uint32_t exponents[] = {
        61, 127, 233, 461, 521, 757, 919, 1051, 1279, 1361, 1511, 1789, 2111,
        2539, 2713, 3001, 3391, 4001, 5003, 5303, 6011, 7001, 8009, 8191,
        10267, 11987, 14401, 16001, 19937, 21701, 23209
    };
    Rng rng;
    mpz_t ring, expected;
    mpz_inits(ring, expected, NULL);

    mpz_t a[8], b[8], out[8];
    for (uint32_t l = 0; l < lanes; ++l) mpz_inits(a[l], b[l], out[l], NULL);

    for (uint32_t p : exponents) {
        const auto shape = select_dwt_shape(p);
        if (!shape) fail("select_dwt_shape returned nullopt");
        const DwtScalarPlan plan = DwtScalarPlan::build(p, *shape);
        make_mersenne_modulus(p, ring);

        for (int trial = 0; trial < 4; ++trial) {
            for (uint32_t l = 0; l < lanes; ++l) {
                rng.fill_mod(a[l], ring);
                rng.fill_mod(b[l], ring);
                if (trial == 0 && l == 0) {
                    mpz_set_ui(a[l], 0);
                } else if (trial == 0 && l == 1) {
                    mpz_sub_ui(a[l], ring, 1);
                    mpz_sub_ui(b[l], ring, 1);
                }
            }
            double maxerr = 0.0;
            const BatchStatus st_mul = mul_mod_mersenne(isa, plan, ring, a, b, out, &maxerr);
            if (st_mul != BatchStatus::Ok) {
                std::fprintf(stderr, "FAIL: mul_mod_mersenne M%u (%s) status=%d err=%.6f\n",
                             p, isa_name(isa), int(st_mul), maxerr);
                std::exit(1);
            }
            for (uint32_t l = 0; l < lanes; ++l) {
                mpz_mul(expected, a[l], b[l]);
                mpz_mod(expected, expected, ring);
                if (mpz_cmp(out[l], expected) != 0) {
                    std::fprintf(stderr, "FAIL: mul mismatch M%u (%s) lane=%u\n", p, isa_name(isa), l);
                    std::exit(1);
                }
            }

            const BatchStatus st_sqr = sqr_mod_mersenne(isa, plan, ring, a, out, &maxerr);
            if (st_sqr != BatchStatus::Ok) {
                std::fprintf(stderr, "FAIL: sqr_mod_mersenne M%u (%s) status=%d err=%.6f\n",
                             p, isa_name(isa), int(st_sqr), maxerr);
                std::exit(1);
            }
            for (uint32_t l = 0; l < lanes; ++l) {
                mpz_mul(expected, a[l], a[l]);
                mpz_mod(expected, expected, ring);
                if (mpz_cmp(out[l], expected) != 0) {
                    std::fprintf(stderr, "FAIL: sqr mismatch M%u (%s) lane=%u\n", p, isa_name(isa), l);
                    std::exit(1);
                }
            }
        }
    }

    for (uint32_t l = 0; l < lanes; ++l) mpz_clears(a[l], b[l], out[l], NULL);
    mpz_clears(ring, expected, NULL);
    std::printf("[ok] ring mul/sqr (%s, %u lanes, %zu Mersenne widths 61..23209)\n",
                isa_name(isa), lanes, sizeof(exponents) / sizeof(exponents[0]));
}

void set_override_isa(const char* name) {
#ifdef _WIN32
    _putenv_s("ECM_IBDWT_ISA", name ? name : "");
#else
    if (name && *name) setenv("ECM_IBDWT_ISA", name, 1);
    else unsetenv("ECM_IBDWT_ISA");
#endif
}

struct ResumeCapture {
    size_t stop_at = 0;
    uint32_t lanes = 0;
    size_t saved_bit = 0;
    bool captured = false;
    mpz_t rx[8], ry[8], rz[8];
};

int capture_progress_cb(void* ctx, size_t bits_done, size_t /*bits_total*/,
                        const mpz_t* rx, const mpz_t* ry, const mpz_t* rz) {
    auto* cap = static_cast<ResumeCapture*>(ctx);
    if (bits_done >= cap->stop_at && bits_done > 0) {
        cap->saved_bit = bits_done;
        for (uint32_t l = 0; l < cap->lanes; ++l) {
            mpz_set(cap->rx[l], rx[l]);
            mpz_set(cap->ry[l], ry[l]);
            mpz_set(cap->rz[l], rz[l]);
        }
        cap->captured = true;
        return 1; // request stop
    }
    return 0;
}

void check_edwards_case(const char* isa_env, uint32_t p, const char* known_factor_str,
                        uint64_t b1, int window, bool test_resume) {
    set_override_isa(isa_env);
    const uint32_t lanes = ecm_cpu_stage1::ibdwt_edwards_lanes();
    if (lanes == 0) fail("ibdwt_edwards_lanes returned 0");

    mpz_t N, s, kf;
    mpz_inits(N, s, kf, NULL);
    make_mersenne_modulus(p, N);
    if (known_factor_str && *known_factor_str) {
        mpz_set_str(kf, known_factor_str, 10);
        if (!mpz_divisible_p(N, kf)) fail("invalid test known factor");
        mpz_divexact(N, N, kf);
    }

    mpz_set_ui(s, 48);
    for (unsigned long k = 2; k <= static_cast<unsigned long>(b1); ++k) {
        mpz_lcm_ui(s, s, k);
    }
    const EdwardsNafPlan naf(s, window);

    // Prepare `lanes` valid CurveSeeds via pure GMP Atkin-Morain construction.
    std::vector<ecm_edwards::CurveSeed> seeds(lanes);
    std::vector<uint64_t> sigmas(lanes);
    std::vector<const ecm_edwards::CurveSeed*> seed_ptrs(lanes);
    uint64_t next_sigma = 20260922ull + p * 17ull;
    for (uint32_t l = 0; l < lanes; ++l) {
        while (true) {
            seeds[l].status = ecm_edwards::construct(
                seeds[l].d.v, seeds[l].x.v, seeds[l].y.v, seeds[l].a24.v,
                seeds[l].factor.v, next_sigma, N);
            if (seeds[l].status == ecm_edwards::Setup::Ready) {
                sigmas[l] = next_sigma++;
                seed_ptrs[l] = &seeds[l];
                break;
            }
            ++next_sigma;
        }
    }

    mpz_t Qx[8], Qz[8], fac[8];
    for (uint32_t l = 0; l < lanes; ++l) mpz_inits(Qx[l], Qz[l], fac[l], NULL);

    ecm_cpu_stage1::IbdwtEdwardsRunInfo info{};
    const int rc = ecm_cpu_stage1::ibdwt_edwards_run_batch(
        N, p, seed_ptrs.data(), lanes, naf,
        0, nullptr, nullptr, nullptr, 16384, nullptr, nullptr,
        Qx, Qz, fac, &info);
    if (rc != 0) {
        std::fprintf(stderr, "FAIL: ibdwt_edwards_run_batch M%u (%s) rc=%d\n", p, isa_env, rc);
        std::exit(1);
    }

    // Cross-check every lane bit-for-bit against GMP scalar `edwards_stage1_curve` at the same window.
    edwards_set_naf_w(window);
    mpz_t ref_fac, ref_qx, ref_qz, inv1, inv2, aff1, aff2;
    mpz_inits(ref_fac, ref_qx, ref_qz, inv1, inv2, aff1, aff2, NULL);
    for (uint32_t l = 0; l < lanes; ++l) {
        const int rrc = edwards_stage1_curve(ref_fac, ref_qx, ref_qz, N, sigmas[l], s);
        if (rrc < 0) fail("edwards_stage1_curve failed");
        const bool ibdwt_hit = mpz_cmp_ui(fac[l], 1) > 0;
        const bool ref_hit = (rrc == 1);
        if (ibdwt_hit != ref_hit) {
            std::fprintf(stderr, "FAIL: factor hit mismatch M%u (%s) lane=%u ibdwt=%d ref=%d\n",
                         p, isa_env, l, int(ibdwt_hit), int(ref_hit));
            std::exit(1);
        }
        if (ibdwt_hit) {
            if (mpz_cmp(fac[l], ref_fac) != 0) {
                char* s1 = mpz_get_str(nullptr, 10, fac[l]);
                char* s2 = mpz_get_str(nullptr, 10, ref_fac);
                std::fprintf(stderr, "INFO: factor value differs M%u (%s) lane=%u (sigma=%llu): ibdwt=%s ref=%s\n",
                             p, isa_env, l, static_cast<unsigned long long>(sigmas[l]), s1, s2);
                std::free(s1);
                std::free(s2);
                std::exit(1);
            }
        } else {
            const int i1 = mpz_invert(inv1, Qz[l], N);
            const int i2 = mpz_invert(inv2, ref_qz, N);
            if (i1 != i2) fail("invertibility mismatch vs scalar reference");
            if (i1) {
                mpz_mul(aff1, Qx[l], inv1); mpz_mod(aff1, aff1, N);
                mpz_mul(aff2, ref_qx, inv2); mpz_mod(aff2, aff2, N);
                if (mpz_cmp(aff1, aff2) != 0) {
                    std::fprintf(stderr, "FAIL: affine endpoint mismatch M%u (%s) lane=%u\n",
                                 p, isa_env, l);
                    std::exit(1);
                }
            }
        }
    }

    if (test_resume) {
        ResumeCapture cap{};
        cap.lanes = lanes;
        cap.stop_at = naf.size() / 2;
        for (uint32_t l = 0; l < lanes; ++l) mpz_inits(cap.rx[l], cap.ry[l], cap.rz[l], NULL);

        mpz_t rQx[8], rQz[8], rfac[8];
        for (uint32_t l = 0; l < lanes; ++l) mpz_inits(rQx[l], rQz[l], rfac[l], NULL);

        const int stop_rc = ecm_cpu_stage1::ibdwt_edwards_run_batch(
            N, p, seed_ptrs.data(), lanes, naf,
            0, nullptr, nullptr, nullptr, 64, capture_progress_cb, &cap,
            rQx, rQz, rfac, nullptr);
        if (stop_rc != 1 || !cap.captured) fail("checkpoint stop callback did not trigger");

        const int res_rc = ecm_cpu_stage1::ibdwt_edwards_run_batch(
            N, p, seed_ptrs.data(), lanes, naf,
            cap.saved_bit, cap.rx, cap.ry, cap.rz, 16384, nullptr, nullptr,
            rQx, rQz, rfac, nullptr);
        if (res_rc != 0) fail("resumed ibdwt_edwards_run_batch failed");

        for (uint32_t l = 0; l < lanes; ++l) {
            if (mpz_cmp(rfac[l], fac[l]) != 0) fail("resumed factor mismatch");
            if (mpz_cmp_ui(fac[l], 1) == 0) {
                if (!mpz_invert(inv1, Qz[l], N) || !mpz_invert(inv2, rQz[l], N))
                    fail("resumed endpoint invert failed");
                mpz_mul(aff1, Qx[l], inv1); mpz_mod(aff1, aff1, N);
                mpz_mul(aff2, rQx[l], inv2); mpz_mod(aff2, aff2, N);
                if (mpz_cmp(aff1, aff2) != 0) fail("resumed affine endpoint mismatch");
            }
        }
        for (uint32_t l = 0; l < lanes; ++l) {
            mpz_clears(cap.rx[l], cap.ry[l], cap.rz[l], rQx[l], rQz[l], rfac[l], NULL);
        }
    }

    std::printf("[ok] Edwards Stage1 M%u%s (%s, %u lanes, FFT=%zu, odd_m=%zu, w=%d, maxerr=%.5f%s)\n",
                p, (known_factor_str && *known_factor_str) ? " cofactor" : "",
                info.isa, info.lanes, info.fft_len, info.odd_m, window, info.max_roundoff,
                test_resume ? ", +resume" : "");

    mpz_clears(ref_fac, ref_qx, ref_qz, inv1, inv2, aff1, aff2, NULL);
    for (uint32_t l = 0; l < lanes; ++l) mpz_clears(Qx[l], Qz[l], fac[l], NULL);
    mpz_clears(N, s, kf, NULL);
}

} // namespace

int main() {
    if (!has_avx2_fma()) {
        std::printf("[skip] CPU lacks AVX2+FMA\n");
        return 0;
    }
    check_ring_arithmetic(SimdIsa::Avx2);
    if (has_avx512_f_dq()) {
        check_ring_arithmetic(SimdIsa::Avx512);
    }

    const std::vector<const char*> isas = has_avx512_f_dq()
        ? std::vector<const char*>{"avx2", "avx512"}
        : std::vector<const char*>{"avx2"};

    for (const char* isa : isas) {
        check_edwards_case(isa, 127,   nullptr, 256, 6, false);     // FFT=8 (ODD_M=1)
        check_edwards_case(isa, 251,   "503",   256, 6, true);      // FFT=16 cofactor + resume
        check_edwards_case(isa, 461,   nullptr, 256, 6, false);     // FFT=24 (ODD_M=3)
        check_edwards_case(isa, 919,   nullptr, 256, 6, false);     // FFT=48 (ODD_M=3)
        check_edwards_case(isa, 1789,  nullptr, 256, 7, false);     // FFT=96 (ODD_M=3)
        check_edwards_case(isa, 3001,  nullptr, 256, 7, false);     // FFT=160 (ODD_M=5, pow2=16)
        check_edwards_case(isa, 3391,  nullptr, 256, 7, false);     // FFT=192 (ODD_M=3)
        check_edwards_case(isa, 4001,  nullptr, 256, 7, false);     // FFT=224 (ODD_M=7, pow2=16)
        check_edwards_case(isa, 5003,  "10007", 256, 8, true);      // FFT=256 cofactor + resume
        check_edwards_case(isa, 5303,  nullptr, 256, 7, false);     // FFT=288 (ODD_M=9, pow2=16)
        check_edwards_case(isa, 6011,  nullptr, 256, 7, false);     // FFT=320 (ODD_M=5, pow2=32)
        check_edwards_case(isa, 7001,  nullptr, 256, 8, false);     // FFT=384 (ODD_M=3)
        check_edwards_case(isa, 8009,  nullptr, 256, 7, false);     // FFT=448 (ODD_M=7, pow2=32)
        check_edwards_case(isa, 10267, nullptr, 128, 6, false);     // FFT=576 (ODD_M=9, pow2=32)
        check_edwards_case(isa, 11987, nullptr, 128, 6, false);     // FFT=640 (ODD_M=5, pow2=64)
        check_edwards_case(isa, 14401, nullptr, 128, 6, false);     // FFT=768 (ODD_M=3)
        check_edwards_case(isa, 16001, nullptr, 128, 6, false);     // FFT=896 (ODD_M=7, pow2=64)
    }

    set_override_isa("");

    // Verify multi-worker auto window soft limits (64 MiB per worker, 224 MiB total).
    if (ecm_cpu_stage1::ibdwt_edwards_auto_window(14401, 1e6, 8, 1) != 10)
        fail("expected w=10 for M14401 1-worker AVX-512");
    if (ecm_cpu_stage1::ibdwt_edwards_auto_window(14401, 1e6, 8, 4) != 10)
        fail("expected w=10 for M14401 4-worker AVX-512");
    if (ecm_cpu_stage1::ibdwt_edwards_auto_window(14401, 1e6, 8, 12) != 9)
        fail("expected w=9 for M14401 12-worker AVX-512");
    if (ecm_cpu_stage1::ibdwt_edwards_auto_window(16319, 1e6, 8, 4) != 10)
        fail("expected w=10 for M16319 4-worker AVX-512");
    if (ecm_cpu_stage1::ibdwt_edwards_auto_window(16319, 1e6, 8, 12) != 8)
        fail("expected w=8 for M16319 12-worker AVX-512");
    if (ecm_cpu_stage1::ibdwt_edwards_auto_window(19937, 1e6, 8, 4) != 10)
        fail("expected w=10 for M19937 4-worker AVX-512");
    if (ecm_cpu_stage1::ibdwt_edwards_auto_window(19937, 1e6, 8, 12) != 8)
        fail("expected w=8 for M19937 12-worker AVX-512");
    std::printf("[ok] multi-worker auto window limits (1/4/12 workers)\n");
    std::printf("ALL cpu_stage1_ibdwt_check PASSED\n");
    return 0;
}
