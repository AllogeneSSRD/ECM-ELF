#include "../../src/cuda/stage2/eds/device_context.h"
#include "../../src/cpu/stage2/eds.h"

#include <cuda_runtime.h>
#include <gmp.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int select_gpu_device(int requested) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::fprintf(stderr, "No CUDA devices found\n");
        return -1;
    }
    if (requested >= 0 && requested < count) return requested;
    // Prefer RTX 4060 Laptop (GPU 1) when available.
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) == cudaSuccess) {
            if (std::strstr(prop.name, "4060") != nullptr) return i;
        }
    }
    return count > 1 ? 1 : 0;
}

struct TestModulus {
    const char* name;
    unsigned mersenne_p;  // >0: construct M_p = 2^p - 1 (or cofactor if divide_small_p > 0)
    unsigned long divide_small_p;  // if >0 and divides M_p, use cofactor M_p / divide_small_p
    unsigned bits_general;         // if mersenne_p == 0, build odd composite of this bit size
};

void build_modulus(mpz_ptr out, const TestModulus& tm) {
    if (tm.mersenne_p > 0) {
        mpz_set_ui(out, 1);
        mpz_mul_2exp(out, out, tm.mersenne_p);
        mpz_sub_ui(out, out, 1);
        if (tm.divide_small_p > 0 && mpz_divisible_ui_p(out, tm.divide_small_p)) {
            mpz_divexact_ui(out, out, tm.divide_small_p);
        }
    } else {
        // Deterministic semiprime p * q of approximately bits_general bits.
        mpz_t p, q;
        mpz_inits(p, q, nullptr);
        const unsigned half = tm.bits_general / 2;
        mpz_set_ui(p, 1);
        mpz_mul_2exp(p, p, half - 1);
        mpz_add_ui(p, p, 123456789ull);
        mpz_nextprime(p, p);
        mpz_set_ui(q, 1);
        mpz_mul_2exp(q, q, tm.bits_general - half);
        mpz_add_ui(q, q, 987654321ull);
        mpz_nextprime(q, q);
        mpz_mul(out, p, q);
        mpz_clears(p, q, nullptr);
    }
}

void make_curve_point(mpz_ptr wx, mpz_ptr wy, mpz_ptr wa, mpz_srcptr n, unsigned seed) {
    mpz_t u, a24, factor;
    mpz_inits(u, a24, factor, nullptr);
    for (unsigned attempt = 0; attempt < 64; ++attempt) {
        mpz_set_ui(u, 1000003ull + (seed + attempt * 17u) * 97ull);
        mpz_set_ui(a24, 500009ull + (seed + attempt * 29u) * 131ull);
        mpz_mod(u, u, n);
        mpz_mod(a24, a24, n);
        const int st = ecm_eds_ref_mont_to_weierstrass(factor, wx, wy, wa, n, u, a24);
        if (st == 0) {
            mpz_clears(u, a24, factor, nullptr);
            return;
        }
    }
    std::fprintf(stderr, "Failed to build non-degenerate Weierstrass curve after 64 attempts\n");
    std::exit(2);
}

bool compare_mpz_vec(const char* label, const std::vector<mpz_t>& got,
                     const std::vector<mpz_t>& ref, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (mpz_cmp(got[i], ref[i]) != 0) {
            std::fprintf(stderr, "MISMATCH in %s at index %zu\n", label, i);
            gmp_fprintf(stderr, "  got: %Zx\n  ref: %Zx\n", got[i], ref[i]);
            return false;
        }
    }
    return true;
}

bool run_modulus_suite(const TestModulus& tm, bool use_carrier, uint64_t curves) {
    mpz_t n, factor;
    mpz_inits(n, factor, nullptr);
    build_modulus(n, tm);
    const unsigned carrier_p = (use_carrier && tm.mersenne_p > 0) ? tm.mersenne_p : 0;

    std::vector<mpz_t> xs(curves), ys(curves), as(curves);
    for (uint64_t c = 0; c < curves; ++c) {
        mpz_inits(xs[c], ys[c], as[c], nullptr);
        make_curve_point(xs[c], ys[c], as[c], n, static_cast<unsigned>(c + 1));
    }

    ecm_cuda_eds::GpuEdsContext ctx;
    if (!ctx.init(n, carrier_p, curves)) {
        std::fprintf(stderr, "ctx.init failed for %s (carrier=%u)\n", tm.name, carrier_p);
        return false;
    }
    if (ctx.setup_curves(xs.data(), ys.data(), as.data(), factor) != 0) {
        std::fprintf(stderr, "ctx.setup_curves failed for %s\n", tm.name);
        return false;
    }

    // 1. Verify setup (b, psi_2..psi_5, ip2)
    std::vector<mpz_t> cv_got(curves * ecm_cuda_eds::EC_COUNT);
    for (auto& v : cv_got) mpz_init(v);
    ctx.download_mpz(cv_got.data(), ctx.d_cv(), cv_got.size(), true);

    mpz_t rb, rp2, rp3, rp4, rp5, rip2;
    mpz_inits(rb, rp2, rp3, rp4, rp5, rip2, nullptr);
    for (uint64_t c = 0; c < curves; ++c) {
        if (ecm_eds_ref_setup(factor, rb, rp2, rp3, rp4, rp5, rip2, n, xs[c], ys[c], as[c]) != 0) {
            std::fprintf(stderr, "ref_setup failed for %s\n", tm.name);
            return false;
        }
        const size_t base = static_cast<size_t>(c * ecm_cuda_eds::EC_COUNT);
        if (mpz_cmp(cv_got[base + ecm_cuda_eds::EC_B], rb) != 0 ||
            mpz_cmp(cv_got[base + ecm_cuda_eds::EC_P2], rp2) != 0 ||
            mpz_cmp(cv_got[base + ecm_cuda_eds::EC_P3], rp3) != 0 ||
            mpz_cmp(cv_got[base + ecm_cuda_eds::EC_P4], rp4) != 0 ||
            mpz_cmp(cv_got[base + ecm_cuda_eds::EC_P5], rp5) != 0 ||
            mpz_cmp(cv_got[base + ecm_cuda_eds::EC_IP2], rip2) != 0) {
            std::fprintf(stderr, "MISMATCH in setup for %s (carrier=%u, curve=%llu)\n",
                         tm.name, carrier_p, static_cast<unsigned long long>(c));
            return false;
        }
    }
    mpz_clears(rb, rp2, rp3, rp4, rp5, rip2, nullptr);
    for (auto& v : cv_got) mpz_clear(v);

    // 2. Verify psi_single
    const std::vector<int64_t> ks = {0, 1, -1, 2, -2, 3, -3, 4, 5, 6, -7, 13, -19, 1000, 30030, -1234567, 510510};
    unsigned long long* d_psi = ctx.alloc_elements(curves * ks.size());
    ctx.compute_psi(ks, ecm_cuda_eds::make_opd(d_psi, ks.size(), 1));
    std::vector<mpz_t> psi_got(curves * ks.size()), psi_ref(ks.size());
    for (auto& v : psi_got) mpz_init(v);
    for (auto& v : psi_ref) mpz_init(v);
    ctx.download_mpz(psi_got.data(), d_psi, psi_got.size(), true);
    ctx.free_elements(d_psi);
    for (uint64_t c = 0; c < curves; ++c) {
        if (ecm_eds_ref_psi(factor, psi_ref.data(), n, xs[c], ys[c], as[c], ks.data(), ks.size()) != 0) {
            std::fprintf(stderr, "ref_psi failed\n");
            return false;
        }
        for (size_t j = 0; j < ks.size(); ++j) {
            if (mpz_cmp(psi_got[c * ks.size() + j], psi_ref[j]) != 0) {
                std::fprintf(stderr, "MISMATCH in psi(%lld) for %s (carrier=%u)\n",
                             static_cast<long long>(ks[j]), tm.name, carrier_p);
                return false;
            }
        }
    }
    for (auto& v : psi_got) mpz_clear(v);
    for (auto& v : psi_ref) mpz_clear(v);

    // 3. Verify progressions: short (len=4, len=7) and long chained (len=500, with inverses)
    const size_t prog_lens[] = {4, 7, 500};
    for (size_t plen : prog_lens) {
        unsigned long long* d_po = ctx.alloc_elements(curves * plen);
        unsigned long long* d_pi = ctx.alloc_elements(curves * plen);
        const int st = ctx.compute_prog(d_po, plen, d_pi, plen, 2310, 2310, plen, factor);
        if (st != 0) {
            std::fprintf(stderr, "compute_prog(len=%zu) failed st=%d for %s\n", plen, st, tm.name);
            return false;
        }
        std::vector<mpz_t> go(curves * plen), gi(curves * plen), ro(plen), ri(plen);
        for (auto& v : go) mpz_init(v);
        for (auto& v : gi) mpz_init(v);
        for (auto& v : ro) mpz_init(v);
        for (auto& v : ri) mpz_init(v);
        ctx.download_mpz(go.data(), d_po, go.size(), true);
        ctx.download_mpz(gi.data(), d_pi, gi.size(), true);
        ctx.free_elements(d_po);
        ctx.free_elements(d_pi);
        for (uint64_t c = 0; c < curves; ++c) {
            if (ecm_eds_ref_prog(factor, ro.data(), ri.data(), n, xs[c], ys[c], as[c], 2310, 2310, plen) != 0) {
                std::fprintf(stderr, "ref_prog failed\n");
                return false;
            }
            for (size_t i = 0; i < plen; ++i) {
                if (mpz_cmp(go[c * plen + i], ro[i]) != 0 || mpz_cmp(gi[c * plen + i], ri[i]) != 0) {
                    std::fprintf(stderr, "MISMATCH in prog(len=%zu) at i=%zu for %s (carrier=%u)\n",
                                 plen, i, tm.name, carrier_p);
                    return false;
                }
            }
        }
        for (auto& v : go) mpz_clear(v);
        for (auto& v : gi) mpz_clear(v);
        for (auto& v : ro) mpz_clear(v);
        for (auto& v : ri) mpz_clear(v);
    }

    // 4. Verify IF table (D=2310, nmax=480)
    {
        const int64_t D = 2310;
        const size_t nmax = 480;
        unsigned long long* d_if = ctx.alloc_elements(curves * nmax);
        if (ctx.compute_IF(d_if, D, nmax, factor) != 0) {
            std::fprintf(stderr, "compute_IF failed for %s\n", tm.name);
            return false;
        }
        std::vector<mpz_t> got(curves * nmax), ref(nmax);
        for (auto& v : got) mpz_init(v);
        for (auto& v : ref) mpz_init(v);
        ctx.download_mpz(got.data(), d_if, got.size(), true);
        ctx.free_elements(d_if);
        for (uint64_t c = 0; c < curves; ++c) {
            if (ecm_eds_ref_IF(factor, ref.data(), n, xs[c], ys[c], as[c], D, nmax) != 0) {
                std::fprintf(stderr, "ref_IF failed\n");
                return false;
            }
            for (size_t i = 0; i < nmax; ++i) {
                if (mpz_cmp(got[c * nmax + i], ref[i]) != 0) {
                    std::fprintf(stderr, "MISMATCH in IF at i=%zu for %s (carrier=%u)\n",
                                 i, tm.name, carrier_p);
                    return false;
                }
            }
        }
        for (auto& v : got) mpz_clear(v);
        for (auto& v : ref) mpz_clear(v);
    }

    // 5. Timing micro-benchmark: 4096-term progression with inverses (single curve)
    double ms = 0.0;
    const size_t bench_len = 4096;
    if (curves == 1) {
        unsigned long long* d_bo = ctx.alloc_elements(bench_len);
        unsigned long long* d_bi = ctx.alloc_elements(bench_len);
        cudaDeviceSynchronize();
        const auto t0 = std::chrono::steady_clock::now();
        const int st = ctx.compute_prog(d_bo, bench_len, d_bi, bench_len, 30030, 30030, bench_len, factor);
        cudaDeviceSynchronize();
        const auto t1 = std::chrono::steady_clock::now();
        ctx.free_elements(d_bo);
        ctx.free_elements(d_bi);
        if (st == 1) {
            // Verify it's genuinely a non-trivial divisor of N!
            mpz_t rem;
            mpz_init(rem);
            mpz_mod(rem, n, factor);
            const bool valid_factor = (mpz_cmp_ui(factor, 1) > 0 && mpz_cmp(factor, n) < 0 && mpz_sgn(rem) == 0);
            mpz_clear(rem);
            if (!valid_factor) {
                std::fprintf(stderr, "bench compute_prog returned invalid non-unit for %s\n", tm.name);
                return false;
            }
            std::printf("[PASS] %-14s bits=%5zu carrier=%5u cap=%3d curves=%llu  (found genuine factor during bench!)\n",
                        tm.name, mpz_sizeinbase(n, 2), carrier_p, ctx.cap(),
                        static_cast<unsigned long long>(curves));
            for (uint64_t c = 0; c < curves; ++c) mpz_clears(xs[c], ys[c], as[c], nullptr);
            mpz_clears(n, factor, nullptr);
            return true;
        }
        if (st != 0) {
            std::fprintf(stderr, "bench compute_prog failed st=%d\n", st);
            return false;
        }
        ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    std::printf("[PASS] %-14s bits=%5zu carrier=%5u cap=%3d curves=%llu  prog(%zu+inv)=%7.2f ms (%.1f us/term)\n",
                tm.name, mpz_sizeinbase(n, 2), carrier_p, ctx.cap(),
                static_cast<unsigned long long>(curves), bench_len, ms,
                ms * 1000.0 / static_cast<double>(bench_len));

    for (uint64_t c = 0; c < curves; ++c) mpz_clears(xs[c], ys[c], as[c], nullptr);
    mpz_clears(n, factor, nullptr);
    return true;
}

bool test_nonunit_detection() {
    // Construct N = p * q where y = 0 mod p => psi_2 = 2y is non-invertible mod N!
    mpz_t p, q, n, x, y, a, factor;
    mpz_inits(p, q, n, x, y, a, factor, nullptr);
    mpz_set_ui(p, 1000003ull);
    mpz_set_ui(q, 1000033ull);
    mpz_mul(n, p, q);
    mpz_set_ui(x, 7);
    mpz_set(y, p);  // y = 0 mod p, y != 0 mod q
    mpz_set_ui(a, 11);

    ecm_cuda_eds::GpuEdsContext ctx;
    if (!ctx.init(n, 0, 1)) return false;
    const int st = ctx.setup_curves(&x, &y, &a, factor);
    const bool ok = (st == 1 && mpz_cmp(factor, p) == 0);
    if (ok) {
        std::printf("[PASS] nonunit_detection (recovered planted factor %lu)\n", mpz_get_ui(factor));
    } else {
        std::fprintf(stderr, "FAIL nonunit_detection: st=%d\n", st);
    }
    mpz_clears(p, q, n, x, y, a, factor, nullptr);
    return ok;
}

}  // namespace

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
    std::printf("CUDA EDS M1 Primitives Test on GPU %d: %s (SM %d.%d)\n",
                dev, prop.name, prop.major, prop.minor);

    const TestModulus cases[] = {
        {"gen_256",   0,     0,      256},   // cap=4
        {"M521",      521,   0,      0},     // cap=16 (Mersenne prime)
        {"M1279",     1279,  0,      0},     // cap=32 (Mersenne prime)
        {"M3217",     3217,  0,      0},     // cap=64 (Mersenne prime)
        {"M4423",     4423,  0,      0},     // cap=128 (Mersenne prime)
        {"M9689",     9689,  0,      0},     // cap=256 (Mersenne prime)
        {"M11213",    11213, 0,      0},     // cap=256 (Mersenne prime)
        {"gen_16000", 0,     0,      16000}, // cap=256 (general semiprime)
    };

    for (const auto& tc : cases) {
        if (!run_modulus_suite(tc, false, 1)) return 1;
        if (tc.mersenne_p > 0) {
            if (!run_modulus_suite(tc, true, 1)) return 1;
        }
    }
    // Run the same M1279 case with four curves and its carrier enabled.
    if (!run_modulus_suite(cases[2], true, 4)) return 1;
    if (!test_nonunit_detection()) return 1;

    std::printf("ALL M1 CUDA EDS PRIMITIVES TESTS PASSED.\n");
    return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        return 1;
    }
}
