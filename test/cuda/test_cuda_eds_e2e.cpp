#include "../../src/cuda/stage2/eds/eds_engine.h"
#include "../../src/cpu/stage2/eds.h"

#include <cuda_runtime.h>
#include <gmp.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>

namespace {

int select_gpu_device(int requested) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return -1;
    if (requested >= 0 && requested < count) return requested;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) == cudaSuccess &&
            std::strstr(prop.name, "4060") != nullptr) {
            return i;
        }
    }
    return count > 1 ? 1 : 0;
}

void build_mersenne(mpz_ptr out, unsigned p) {
    mpz_set_ui(out, 1);
    mpz_mul_2exp(out, out, p);
    mpz_sub_ui(out, out, 1);
}

void make_mont_point(mpz_ptr u, mpz_ptr a24, mpz_srcptr n, unsigned seed) {
    mpz_t wx, wy, wa, factor;
    mpz_inits(wx, wy, wa, factor, nullptr);
    for (unsigned attempt = 0; attempt < 64; ++attempt) {
        mpz_set_ui(u, 1000003ull + (seed + attempt * 17u) * 97ull);
        mpz_set_ui(a24, 500009ull + (seed + attempt * 29u) * 131ull);
        mpz_mod(u, u, n);
        mpz_mod(a24, a24, n);
        if (ecm_eds_ref_mont_to_weierstrass(factor, wx, wy, wa, n, u, a24) == 0) {
            mpz_clears(wx, wy, wa, factor, nullptr);
            return;
        }
    }
    std::fprintf(stderr, "Failed to find non-degenerate curve\n");
    std::exit(2);
}

bool test_shift_exact(unsigned p, int64_t D, size_t n1, size_t M) {
    mpz_t n, u, a24, wx, wy, wa, factor;
    mpz_inits(n, u, a24, wx, wy, wa, factor, nullptr);
    build_mersenne(n, p);
    make_mont_point(u, a24, n, 1);
    if (ecm_eds_ref_mont_to_weierstrass(factor, wx, wy, wa, n, u, a24) != 0) return false;

    std::vector<mpz_t> T(n1), out_gpu(M), out_ref(M);
    for (size_t i = 0; i < n1; ++i) {
        mpz_init_set_ui(T[i], 1000000007ull + i * 1315423911ull);
        mpz_mod(T[i], T[i], n);
    }
    for (size_t i = 0; i < M; ++i) {
        mpz_init(out_gpu[i]);
        mpz_init(out_ref[i]);
    }

    const int64_t h = D / 2;
    const int64_t k0 = -static_cast<int64_t>(n1 / 2) + 1;
    const int64_t v0 = (2 * k0 + 1) * h;
    const int64_t w0 = (2 * (k0 + static_cast<int64_t>(n1) + 5) + 1) * h;

    if (ecm_eds_ref_shift(factor, out_ref.data(), n, wx, wy, wa, D, T.data(), n1, v0, w0, M) != 0) {
        std::fprintf(stderr, "ecm_eds_ref_shift failed for M%u\n", p);
        return false;
    }

    ecm_cuda_eds::GpuEdsContext ctx;
    if (!ctx.init(n, p, 1)) return false;
    if (ctx.setup_curves(&wx, &wy, &wa, factor) != 0) return false;

    unsigned long long* d_IF = ctx.alloc_elements(n1);
    if (ctx.compute_IF(d_IF, D, n1, factor) != 0) return false;

    unsigned long long* d_T = ctx.alloc_elements(n1);
    unsigned long long* d_out = ctx.alloc_elements(M);
    ctx.upload_mpz(d_T, T.data(), n1);

    const size_t mem_limit = 2ull << 30;
    const int st = ecm_cuda_eds::gpu_eds_shift(ctx, d_out, M, d_T, n1, n1, d_IF, n1,
                                               D, v0, w0, M, nullptr, mem_limit, factor);
    if (st != 0) {
        std::fprintf(stderr, "gpu_eds_shift failed st=%d for M%u\n", st, p);
        return false;
    }
    ctx.download_mpz(out_gpu.data(), d_out, M, true);

    bool ok = true;
    for (size_t i = 0; i < M; ++i) {
        if (mpz_cmp(out_gpu[i], out_ref[i]) != 0) {
            std::fprintf(stderr, "SHIFT MISMATCH for M%u (n1=%zu, M=%zu) at i=%zu\n", p, n1, M, i);
            gmp_fprintf(stderr, "  gpu: %Zx\n  ref: %Zx\n", out_gpu[i], out_ref[i]);
            ok = false;
            break;
        }
    }

    ctx.free_elements(d_out);
    ctx.free_elements(d_T);
    ctx.free_elements(d_IF);
    for (auto& v : T) mpz_clear(v);
    for (auto& v : out_gpu) mpz_clear(v);
    for (auto& v : out_ref) mpz_clear(v);
    mpz_clears(n, u, a24, wx, wy, wa, factor, nullptr);
    if (ok) std::printf("[PASS] gpu_eds_shift M%u (D=%lld, n1=%zu, M=%zu)\n", p, static_cast<long long>(D), n1, M);
    return ok;
}

bool test_e2e_product_match(unsigned p, uint64_t B2min, uint64_t B2, int64_t D) {
    mpz_t n, u, a24, gpu_prod, cpu_prod, gpu_fac, cpu_fac;
    mpz_inits(n, u, a24, gpu_prod, cpu_prod, gpu_fac, cpu_fac, nullptr);
    build_mersenne(n, p);
    make_mont_point(u, a24, n, 3);

    ecm_eds_stats cpu_stats{};
    const enum ecm_eds_result cpu_res =
        ecm_eds_ref_stage2_product(cpu_prod, cpu_fac, n, u, a24, B2min, B2,
                                   static_cast<uint64_t>(D), 1024, &cpu_stats);
    if (cpu_res != ECM_EDS_COMPLETE) {
        std::fprintf(stderr, "CPU ref stage2 returned %d for M%u\n", static_cast<int>(cpu_res), p);
        return false;
    }

    ecm_cuda_eds::GpuEdsStats gpu_stats{};
    const int gpu_res = ecm_cuda_eds::gpu_eds_stage2_montgomery(
        gpu_prod, gpu_fac, n, p, u, a24, B2min, B2, D, 2ull << 30, &gpu_stats);
    if (gpu_res != 0) {
        std::fprintf(stderr, "GPU stage2 returned %d for M%u\n", gpu_res, p);
        return false;
    }

    const bool ok = (mpz_cmp(gpu_prod, cpu_prod) == 0);
    if (!ok) {
        std::fprintf(stderr, "E2E PRODUCT MISMATCH for M%u (D=%lld, cpu m=%lld..%lld, gpu m=%lld..%lld)\n",
                     p, static_cast<long long>(D),
                     static_cast<long long>(cpu_stats.giant_first), static_cast<long long>(cpu_stats.giant_last),
                     static_cast<long long>(gpu_stats.m0), static_cast<long long>(gpu_stats.m1));
        gmp_fprintf(stderr, "  gpu: %Zx\n  cpu: %Zx\n", gpu_prod, cpu_prod);
    } else {
        std::printf("[PASS] E2E product M%-5u D=%-6lld B2=%-11llu  total=%7.1f ms (setup=%.1f IF=%.1f home=%.1f final=%.1f ntt=%llu)\n",
                    p, static_cast<long long>(D), static_cast<unsigned long long>(B2),
                    gpu_stats.total_ms, gpu_stats.setup_ms, gpu_stats.if_ms,
                    gpu_stats.home_ms, gpu_stats.final_ms,
                    static_cast<unsigned long long>(gpu_stats.ntt_calls));
    }

    mpz_clears(n, u, a24, gpu_prod, cpu_prod, gpu_fac, cpu_fac, nullptr);
    return ok;
}

bool test_e2e_ordinary_match(unsigned bits, uint64_t B2min, uint64_t B2, int64_t D) {
    mpz_t n, u, a24, gpu_prod, cpu_prod, gpu_fac, cpu_fac;
    mpz_inits(n, u, a24, gpu_prod, cpu_prod, gpu_fac, cpu_fac, nullptr);
    // Construct a deterministic odd composite/prime ordinary modulus of `bits` bits (not 2^p-1).
    mpz_set_ui(n, 1);
    mpz_mul_2exp(n, n, bits - 1);
    mpz_add_ui(n, n, 0x123456789abcdef1ull);
    mpz_nextprime(n, n);
    make_mont_point(u, a24, n, 11);

    ecm_eds_stats cpu_stats{};
    const int64_t eff_D = (D > 0) ? D : ecm_cuda_eds::select_gpu_eds_wheel_D(bits, B2min, B2, 2ull << 30);
    if (eff_D <= 0) {
        std::fprintf(stderr, "select_gpu_eds_wheel_D failed for ordinary %u bits\n", bits);
        mpz_clears(n, u, a24, gpu_prod, cpu_prod, gpu_fac, cpu_fac, nullptr);
        return false;
    }
    const enum ecm_eds_result cpu_res =
        ecm_eds_ref_stage2_product(cpu_prod, cpu_fac, n, u, a24, B2min, B2, eff_D, 1024, &cpu_stats);
    if (cpu_res != ECM_EDS_COMPLETE) {
        std::fprintf(stderr, "CPU ref stage2 returned %d for ordinary %u bits\n", static_cast<int>(cpu_res), bits);
        mpz_clears(n, u, a24, gpu_prod, cpu_prod, gpu_fac, cpu_fac, nullptr);
        return false;
    }

    ecm_cuda_eds::GpuEdsStats gpu_stats{};
    const int gpu_res = ecm_cuda_eds::gpu_eds_stage2_montgomery(
        gpu_prod, gpu_fac, n, 0, u, a24, B2min, B2, D, 2ull << 30, &gpu_stats);
    if (gpu_res != 0) {
        std::fprintf(stderr, "GPU ordinary stage2 returned %d for %u bits\n", gpu_res, bits);
        mpz_clears(n, u, a24, gpu_prod, cpu_prod, gpu_fac, cpu_fac, nullptr);
        return false;
    }

    const bool ok = (mpz_cmp(gpu_prod, cpu_prod) == 0);
    if (!ok) {
        std::fprintf(stderr, "ORDINARY E2E PRODUCT MISMATCH for %u bits (D=%lld, eff_D=%lld)\n",
                     bits, static_cast<long long>(D), static_cast<long long>(eff_D));
        gmp_fprintf(stderr, "  gpu: %Zx\n  cpu: %Zx\n", gpu_prod, cpu_prod);
    } else {
        std::printf("[PASS] Ordinary    %-5ub D=%-6lld(auto=%d) B2=%-11llu total=%7.1f ms (IF=%.1f home=%.1f final=%.1f ntt=%llu)\n",
                    bits, static_cast<long long>(gpu_stats.D), (D == 0 ? 1 : 0),
                    static_cast<unsigned long long>(B2),
                    gpu_stats.total_ms, gpu_stats.if_ms, gpu_stats.home_ms, gpu_stats.final_ms,
                    static_cast<unsigned long long>(gpu_stats.ntt_calls));
    }
    mpz_clears(n, u, a24, gpu_prod, cpu_prod, gpu_fac, cpu_fac, nullptr);
    return ok;
}

bool test_e2e_bench_only(unsigned p, uint64_t B2min, uint64_t B2, int64_t D) {
    mpz_t n, u, a24, gpu_prod, gpu_fac;
    mpz_inits(n, u, a24, gpu_prod, gpu_fac, nullptr);
    build_mersenne(n, p);
    make_mont_point(u, a24, n, 5);

    ecm_cuda_eds::GpuEdsStats gpu_stats{};
    const int gpu_res = ecm_cuda_eds::gpu_eds_stage2_montgomery(
        gpu_prod, gpu_fac, n, p, u, a24, B2min, B2, D, 3ull << 30, &gpu_stats);
    const bool ok = (gpu_res == 0 || gpu_res == 1);
    std::printf("[%s] BENCH       M%-5u D=%-6lld B2=%-11llu  total=%7.1f ms (IF=%.0f home=%.0f final=%.0f | psi=%.0f rec=%.0f inv=%.0f ntt=%llu)%s\n",
                ok ? "PASS" : "FAIL", p, static_cast<long long>(D),
                static_cast<unsigned long long>(B2),
                gpu_stats.total_ms, gpu_stats.if_ms,
                gpu_stats.home_ms, gpu_stats.final_ms,
                gpu_stats.psi_ms, gpu_stats.rec_ms, gpu_stats.inv_ms,
                static_cast<unsigned long long>(gpu_stats.ntt_calls),
                gpu_res == 1 ? " [FACTOR]" : "");
    mpz_clears(n, u, a24, gpu_prod, gpu_fac, nullptr);
    return ok;
}

}  // namespace

bool test_planted_factor() {
    // M257 is composite with known prime factor p = 535006138814359 (49-bit) or use
    // a smaller known composite Mersenne number M131 = 263 * ... -> even better:
    // M251 = 503 * 54217 * 178230287214063289511 * ...; divide out 503, leaving 54217 as a
    // clean Stage 2 factor (prime 54217 -> group order has small Stage 2 prime)!
    // Better yet: test N = M251 / 503 with carrier p = 251 (verifies BOTH carrier N | 2^p-1
    // AND exact factor recovery matching CPU eds.c!).
    mpz_t n, u, a24, gpu_prod, cpu_prod, gpu_fac, cpu_fac;
    mpz_inits(n, u, a24, gpu_prod, cpu_prod, gpu_fac, cpu_fac, nullptr);
    build_mersenne(n, 251);
    mpz_divexact_ui(n, n, 503);
    // Find a curve where CPU eds.c finds a Stage 2 factor in [100, 1000000]
    bool tested = false;
    for (unsigned seed = 1; seed <= 64; ++seed) {
        make_mont_point(u, a24, n, seed);
        ecm_eds_stats cs{};
        const enum ecm_eds_result cr =
            ecm_eds_ref_stage2_product(cpu_prod, cpu_fac, n, u, a24, 100, 500000ull, 210, 512, &cs);
        if (cr == ECM_EDS_FACTOR && mpz_cmp_ui(cpu_fac, 1) > 0 && mpz_cmp(cpu_fac, n) < 0) {
            ecm_cuda_eds::GpuEdsStats gs{};
            const int gr = ecm_cuda_eds::gpu_eds_stage2_montgomery(
                gpu_prod, gpu_fac, n, 251, u, a24, 100, 500000ull, 210, 1ull << 30, &gs);
            if (gr != 1 || mpz_cmp(gpu_fac, cpu_fac) != 0) {
                std::fprintf(stderr, "FACTOR MISMATCH on M251/503 (seed=%u, gr=%d)\n", seed, gr);
                gmp_fprintf(stderr, "  gpu: %Zd\n  cpu: %Zd\n", gpu_fac, cpu_fac);
                mpz_clears(n, u, a24, gpu_prod, cpu_prod, gpu_fac, cpu_fac, nullptr);
                return false;
            }
            gmp_printf("[PASS] Planted factor M251/503 (carrier=251, seed=%u): GPU == CPU == %Zd (%.1f ms)\n",
                       seed, gpu_fac, gs.total_ms);
            tested = true;
            break;
        }
    }
    mpz_clears(n, u, a24, gpu_prod, cpu_prod, gpu_fac, cpu_fac, nullptr);
    if (!tested) {
        std::fprintf(stderr, "Could not trigger Stage 2 factor in 64 seeds\n");
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    try {
        int req_dev = -1;
        for (int i = 1; i + 1 < argc; ++i) {
            if (std::strcmp(argv[i], "--device") == 0) req_dev = std::atoi(argv[i + 1]);
        }
        const int dev = select_gpu_device(req_dev);
        if (dev < 0) return 1;
        cudaSetDevice(dev);
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, dev);
        std::printf("CUDA EDS M2/M3 End-to-End Test on GPU %d: %s (SM %d.%d)\n",
                    dev, prop.name, prop.major, prop.minor);

        // 1. Exact shift verification (using two_axis Mersenne NTT!)
        if (!test_shift_exact(521, 2310, 480, 600)) return 1;
        if (!test_shift_exact(1279, 2310, 480, 800)) return 1;
        if (!test_shift_exact(4423, 2310, 480, 500)) return 1;

        // 2. End-to-end exact EDS product match vs CPU eds.c (Mersenne carrier + Ordinary S4 + auto-D)!
        if (!test_e2e_product_match(521, 1000, 10000000ull, 2310)) return 1;
        if (!test_e2e_product_match(1279, 1000, 10000000ull, 2310)) return 1;
        if (!test_e2e_product_match(4423, 1000, 100000000ull, 30030)) return 1;
        if (!test_e2e_ordinary_match(520, 1000, 10000000ull, 2310)) return 1;
        if (!test_e2e_ordinary_match(1500, 1000, 10000000ull, 0)) return 1;
        if (!test_e2e_ordinary_match(4096, 1000, 50000000ull, 2310)) return 1;

        // 3. Planted factor recovery with Mersenne carrier (N | 2^p - 1, N != M)!
        if (!test_planted_factor()) return 1;

        // 4. RTX 4060 Laptop 4K - 16K bits benchmark matrix (B2 = 1e9 and 1e10)
        // Valid squarefree EDS wheels: 30030 (phi=5760), 46410 (phi=9216), 510510 (phi=92160, blocked!)
        if (!test_e2e_bench_only(4423,  10000, 1000000000ull,  30030)) return 1;
        if (!test_e2e_bench_only(9689,  10000, 1000000000ull,  30030)) return 1;
        if (!test_e2e_bench_only(11213, 10000, 1000000000ull,  30030)) return 1;
        if (!test_e2e_bench_only(4423,  10000, 10000000000ull, 46410)) return 1;
        if (!test_e2e_bench_only(9689,  10000, 10000000000ull, 46410)) return 1;
        if (!test_e2e_bench_only(11213, 10000, 10000000000ull, 46410)) return 1;
        if (!test_e2e_bench_only(16319, 10000, 10000000000ull, 46410)) return 1;

        std::printf("ALL M2/M3 CUDA EDS END-TO-END TESTS PASSED.\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        return 1;
    }
}
