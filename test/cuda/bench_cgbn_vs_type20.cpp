#include "../../src/cuda/stage2/eds/device_context.h"
#include "../../src/cuda/stage2/type20_baby.h"

#include <cuda_runtime.h>
#include <gmp.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>

namespace {

int select_4060() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return -1;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) == cudaSuccess &&
            std::strstr(prop.name, "4060") != nullptr) {
            return i;
        }
    }
    return count > 1 ? 1 : 0;
}

void bench_width(unsigned p, size_t pairs, int iters) {
    mpz_t n;
    mpz_init(n);
    mpz_set_ui(n, 1);
    mpz_mul_2exp(n, n, p);
    mpz_sub_ui(n, n, 1);

    ecm_cuda_eds::GpuEdsContext ctx;
    if (!ctx.init(n, p, 1)) {
        std::printf("M%-5u: ctx.init failed\n", p);
        mpz_clear(n);
        return;
    }

    const size_t total = pairs * 2;
    std::vector<mpz_t> vals(total);
    for (size_t i = 0; i < total; ++i) {
        mpz_init_set_ui(vals[i], 1000003ull + i * 97ull);
        mpz_mul_2exp(vals[i], vals[i], p / 2);
        mpz_add_ui(vals[i], vals[i], i + 17);
        mpz_mod(vals[i], vals[i], n);
    }

    unsigned long long* d_in = ctx.alloc_elements(total);
    unsigned long long* d_a = ctx.alloc_elements(pairs);
    unsigned long long* d_b = ctx.alloc_elements(pairs);
    unsigned long long* d_out_cgbn = ctx.alloc_elements(pairs);
    unsigned long long* d_out_t20 = ctx.alloc_elements(pairs);
    ctx.upload_mpz(d_in, vals.data(), total);

    // Prepare separate A/B arrays for CGBN VO_MUL (same pairs: in[2*i] * in[2*i+1])
    const size_t nw = static_cast<size_t>(ctx.nw());
    ecm_cuda_eds::launch_eds_vop(ctx.cap(), ctx.mod_dev(), ecm_cuda_eds::VO_COPY, 1, pairs,
                                 ecm_cuda_eds::make_opd(d_a, pairs, 1),
                                 ecm_cuda_eds::make_opd(d_in, total, 2), ecm_cuda_eds::EdsOpd{});
    ecm_cuda_eds::launch_eds_vop(ctx.cap(), ctx.mod_dev(), ecm_cuda_eds::VO_COPY, 1, pairs,
                                 ecm_cuda_eds::make_opd(d_b, pairs, 1),
                                 ecm_cuda_eds::make_opd(d_in + nw, total, 2), ecm_cuda_eds::EdsOpd{});

    // Warmup & time CGBN
    ecm_cuda_eds::launch_eds_vop(ctx.cap(), ctx.mod_dev(), ecm_cuda_eds::VO_MUL, 1, pairs,
                                 ecm_cuda_eds::make_opd(d_out_cgbn, pairs, 1),
                                 ecm_cuda_eds::make_opd(d_a, pairs, 1),
                                 ecm_cuda_eds::make_opd(d_b, pairs, 1));
    cudaDeviceSynchronize();
    const auto tc0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
        ecm_cuda_eds::launch_eds_vop(ctx.cap(), ctx.mod_dev(), ecm_cuda_eds::VO_MUL, 1, pairs,
                                     ecm_cuda_eds::make_opd(d_out_cgbn, pairs, 1),
                                     ecm_cuda_eds::make_opd(d_a, pairs, 1),
                                     ecm_cuda_eds::make_opd(d_b, pairs, 1));
    }
    cudaDeviceSynchronize();
    const double cgbn_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - tc0).count() / iters;

    // Warmup & time Type 20
    auto t20 = stage2_type20::create_baby_products(p, pairs, 1ull << 30);
    double t20_ms = -1.0;
    bool exact_match = false;
    unsigned t20_len = 0;
    if (t20) {
        t20_len = stage2_type20::baby_length(*t20);
        stage2_type20::multiply_baby_pairs(*t20, d_in, total, d_out_t20);
        cudaDeviceSynchronize();
        const auto tt0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            stage2_type20::multiply_baby_pairs(*t20, d_in, total, d_out_t20);
        }
        cudaDeviceSynchronize();
        t20_ms = std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - tt0).count() / iters;

        // Verify bit-exact equivalence between CGBN and Type 20!
        std::vector<mpz_t> g1(4), g2(4);
        for (int i = 0; i < 4; ++i) { mpz_init(g1[i]); mpz_init(g2[i]); }
        ctx.download_mpz(g1.data(), d_out_cgbn, 4, true);
        ctx.download_mpz(g2.data(), d_out_t20, 4, true);
        exact_match = true;
        for (int i = 0; i < 4; ++i) {
            if (mpz_cmp(g1[i], g2[i]) != 0) exact_match = false;
            mpz_clear(g1[i]);
            mpz_clear(g2[i]);
        }
    }

    if (t20_ms > 0.0) {
        std::printf("M%-5u (nw=%3d) pairs=%4zu | CGBN=%6.3f ms (%5.2f us/mul) | Type20(L=%4u)=%6.3f ms (%5.2f us/mul) | CGBN/T20=%5.2fx | match=%s\n",
                    p, ctx.nw(), pairs,
                    cgbn_ms, cgbn_ms * 1000.0 / pairs,
                    t20_len, t20_ms, t20_ms * 1000.0 / pairs,
                    cgbn_ms / t20_ms, exact_match ? "OK" : "DIFF");
    } else {
        std::printf("M%-5u (nw=%3d) pairs=%4zu | CGBN=%6.3f ms (%5.2f us/mul) | Type20=N/A\n",
                    p, ctx.nw(), pairs, cgbn_ms, cgbn_ms * 1000.0 / pairs);
    }

    ctx.free_elements(d_in);
    ctx.free_elements(d_a);
    ctx.free_elements(d_b);
    ctx.free_elements(d_out_cgbn);
    ctx.free_elements(d_out_t20);
    for (auto& v : vals) mpz_clear(v);
    mpz_clear(n);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        const int dev = select_4060();
        if (dev < 0) return 1;
        cudaSetDevice(dev);
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, dev);
        std::printf("CGBN vs Type20 Crossover Micro-Benchmark on GPU %d: %s\n", dev, prop.name);

        const unsigned widths[] = {4423, 6011, 8011, 9689, 11213, 12511, 14401, 16319};
        for (size_t pairs : {size_t(512), size_t(2048)}) {
            std::printf("--- batch = %zu pairs ---\n", pairs);
            for (unsigned p : widths) {
                bench_width(p, pairs, 5);
            }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
