#include "eds_engine.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <vector>

namespace ecm_cuda_eds {

namespace {

struct Summand {
    int64_t s = 0;
    int f = 0;
};

int odd_primes(int64_t D, int64_t* ps) {
    int64_t d = D / 2;
    int np = 0;
    for (int64_t q = 3; q <= d / q; q += 2) {
        if (d % q == 0) {
            ps[np++] = q;
            d /= q;
            if (d % q == 0) return -1;
        }
    }
    if (d > 1) ps[np++] = d;
    return np;
}

int build_summands(int64_t D, Summand* sm) {
    if (D < 6 || D % 4 != 2) return -1;
    int64_t ps[32];
    const int np = odd_primes(D, ps);
    if (np <= 0) return -1;
    int ns = 0;
    for (int i = 0; i < np; ++i) {
        const int64_t p = ps[i];
        const int64_t s = D / p;
        int64_t m = p - 1;
        for (int64_t q = 2; q <= m / q; ++q) {
            while (m % q == 0) {
                m /= q;
                sm[ns++] = Summand{s * m, static_cast<int>(q)};
            }
        }
        if (m > 1) sm[ns++] = Summand{s, static_cast<int>(m)};
    }
    for (int i = 1; i < ns; ++i) {
        const Summand x = sm[i];
        int j = i - 1;
        while (j >= 0 && ((sm[j].f == 2 && x.f != 2) ||
                          ((sm[j].f == 2) == (x.f == 2) && sm[j].f < x.f))) {
            sm[j + 1] = sm[j];
            --j;
        }
        sm[j + 1] = x;
    }
    return ns;
}

int64_t eulerphi_D(int64_t D) {
    int64_t ps[32];
    const int np = odd_primes(D, ps);
    if (np <= 0) return -1;
    int64_t ph = 1;
    for (int i = 0; i < np; ++i) ph *= (ps[i] - 1);
    return ph;
}

int64_t zmax_D(int64_t D) {
    Summand sm[64];
    const int ns = build_summands(D, sm);
    if (ns < 0) return -1;
    int64_t z = 0;
    for (int i = 0; i < ns; ++i) z += sm[i].s * (sm[i].f - 1);
    return z;
}

int64_t home_window_k0(size_t n) {
    return (n % 2 == 0) ? -static_cast<int64_t>(n / 2) + 1 : -static_cast<int64_t>((n - 1) / 2);
}

void compute_giant_bounds(int64_t D, uint64_t B2min, uint64_t B2, int64_t& m0, int64_t& m1) {
    const int64_t h = D / 2;
    const int64_t phi = eulerphi_D(D);
    const int64_t zmax = zmax_D(D);
    const int64_t kmin = home_window_k0(static_cast<size_t>(phi));
    // Exact floor((B2min - zmax - h) / D), clamped >= window(phi)
    const int64_t lo_num = static_cast<int64_t>(B2min) - zmax - h;
    if (lo_num >= 0) {
        m0 = lo_num / D;
    } else {
        m0 = -((-lo_num + D - 1) / D);
    }
    if (m0 < kmin) m0 = kmin;
    // Exact ceil((B2 + zmax - h) / D)
    const int64_t hi_num = static_cast<int64_t>(B2) + zmax - h;
    if (hi_num >= 0) {
        m1 = (hi_num + D - 1) / D;
    } else {
        m1 = -((-hi_num) / D);
    }
    if (m1 < m0) m1 = m0;
}

// Build u[k] = T[k] * IF[k] * IF[n-1-k] * (-1)^{n-1-k} * scale (if scale != nullptr).
void build_source_u(GpuEdsContext& ctx, unsigned long long* d_u,
                    const unsigned long long* d_T, uint64_t T_sc, size_t n,
                    const unsigned long long* d_IF, uint64_t IF_sc,
                    const unsigned long long* d_scale) {
    const uint64_t curves = ctx.curves();
    // u[k] = IF[k] * IF[n-1-k] * (-1)^{n-1-k}
    // alt: negate when (n-1-k) is odd. If n is even, n-1 is odd -> negate even k (alt=2).
    // If n is odd, n-1 is even -> negate odd k (alt=1).
    const int alt = (n & 1u) ? 1 : 2;
    launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_MUL, curves, n,
                   make_opd(d_u, n, 1),
                   make_opd(const_cast<unsigned long long*>(d_IF), IF_sc, 1),
                   make_opd(const_cast<unsigned long long*>(d_IF), IF_sc, 1, 0, 0, n),
                   alt);
    // u[k] *= T[k]
    launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_MUL, curves, n,
                   make_opd(d_u, n, 1),
                   make_opd(d_u, n, 1),
                   make_opd(const_cast<unsigned long long*>(d_T), T_sc, 1));
    if (d_scale != nullptr) {
        // u[k] *= scale[c]
        launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_MUL, curves, n,
                       make_opd(d_u, n, 1),
                       make_opd(d_u, n, 1),
                       make_opd(const_cast<unsigned long long*>(d_scale), 1, 0));
    }
}

int mont_to_weierstrass_gmp(mpz_ptr factor_out, mpz_ptr wx, mpz_ptr wy, mpz_ptr wa,
                            mpz_srcptr n, mpz_srcptr u, mpz_srcptr a24) {
    // Montgomery B*y^2 = x^3 + A*x^2 + x with A = 4*a24 - 2 (mod N).
    // g = u^3 + A*u^2 + u; inv3g = (3*g)^{-1} mod N.
    // wx = (3*u + A) * inv3g, wy = 3 * inv3g = 1/g, wa = (3 - A^2) * 3 * inv3g^2.
    mpz_t A, g, t, inv3g;
    mpz_inits(A, g, t, inv3g, nullptr);
    mpz_mul_ui(A, a24, 4);
    mpz_sub_ui(A, A, 2);
    mpz_mod(A, A, n);

    // g = u * (u * (u + A) + 1) mod N
    mpz_add(g, u, A);
    mpz_mul(g, g, u);
    mpz_add_ui(g, g, 1);
    mpz_mul(g, g, u);
    mpz_mod(g, g, n);

    mpz_mul_ui(t, g, 3);
    mpz_mod(t, t, n);
    if (!mpz_invert(inv3g, t, n)) {
        if (factor_out) mpz_gcd(factor_out, t, n);
        mpz_clears(A, g, t, inv3g, nullptr);
        return 1;
    }

    // wx = (3*u + A) * inv3g mod N
    mpz_mul_ui(t, u, 3);
    mpz_add(t, t, A);
    mpz_mul(wx, t, inv3g);
    mpz_mod(wx, wx, n);

    // wy = 3 * inv3g mod N
    mpz_mul_ui(wy, inv3g, 3);
    mpz_mod(wy, wy, n);

    // wa = (3 - A^2) * 3 * inv3g^2 mod N
    mpz_mul(t, A, A);
    mpz_sub_ui(t, t, 3);
    mpz_neg(t, t);
    mpz_mul_ui(t, t, 3);
    mpz_mod(t, t, n);
    mpz_mul(wa, inv3g, inv3g);
    mpz_mod(wa, wa, n);
    mpz_mul(wa, wa, t);
    mpz_mod(wa, wa, n);

    mpz_clears(A, g, t, inv3g, nullptr);
    return 0;
}

double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct ShiftPreSt {
    const unsigned long long* st1 = nullptr;
    const unsigned long long* st2 = nullptr;
};

int gpu_eds_shift_impl(GpuEdsContext& ctx, unsigned long long* d_out, uint64_t out_sc,
                       const unsigned long long* d_T, uint64_t T_sc, size_t n1,
                       const unsigned long long* d_IF, uint64_t IF_sc,
                       int64_t D, int64_t v0, int64_t w0, size_t M,
                       EdsMiddleProduct* cached_mp, size_t mem_limit_bytes,
                       mpz_ptr factor_out, const ShiftPreSt* pre);

// out[i] = Theta_S[(2*(kstart+i)+1)*h], i < cnt, from home window H (mirrors eds.c get_home).
int gpu_eds_get_home(GpuEdsContext& ctx, unsigned long long* d_out, uint64_t out_sc,
                     const GpuEdsHomeWindow& H, const unsigned long long* d_IF, uint64_t IF_sc,
                     int64_t D, int64_t kstart, size_t cnt,
                     EdsMiddleProduct* cached_mp, size_t mem_limit_bytes, mpz_ptr factor_out,
                     const ShiftPreSt* pre = nullptr) {
    const int64_t h = D / 2;
    const int64_t rbeg = H.k0 + static_cast<int64_t>(H.n);
    const int sign = (H.n & 1u) ? -1 : 1;
    const int neg_mode = (sign < 0) ? VO_NEG : VO_COPY;
    const uint64_t curves = ctx.curves();
    const size_t nw = static_cast<size_t>(ctx.nw());

    int64_t rmax = INT64_MIN;
    for (size_t i = 0; i < cnt; ++i) {
        const int64_t k = kstart + static_cast<int64_t>(i);
        const int64_t r = (k >= H.k0) ? k : (-1 - k);
        if (r >= rbeg && r > rmax) rmax = r;
    }

    unsigned long long* d_ext = nullptr;
    size_t Mext = 0;
    if (rmax >= rbeg) {
        Mext = static_cast<size_t>(rmax - rbeg + 1);
        d_ext = ctx.alloc_elements(curves * Mext);
        const int st = gpu_eds_shift_impl(ctx, d_ext, Mext, H.d_T, H.n, H.n,
                                          d_IF, IF_sc, D, (2 * H.k0 + 1) * h, (2 * rbeg + 1) * h,
                                          Mext, cached_mp, mem_limit_bytes, factor_out, pre);
        if (st != 0) {
            ctx.free_elements(d_ext);
            return st;
        }
    }

    // Partition [kstart, kstart + cnt) into up to 4 contiguous ranges matching eds.c:
    const int64_t kend = kstart + static_cast<int64_t>(cnt);
    auto copy_range = [&](int64_t k_lo, int64_t k_hi, bool reflected) {
        if (k_lo >= k_hi) return;
        const size_t out_off = static_cast<size_t>(k_lo - kstart);
        const size_t len = static_cast<size_t>(k_hi - k_lo);
        if (!reflected) {
            // k in [H.k0, rbeg) -> H.d_T, or [rbeg, ...) -> d_ext
            if (k_lo < rbeg) {
                const size_t src_off = static_cast<size_t>(k_lo - H.k0);
                launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_COPY, curves, len,
                               make_opd(d_out + out_off * nw, out_sc, 1),
                               make_opd(H.d_T + src_off * nw, H.n, 1), EdsOpd{});
            } else {
                const size_t src_off = static_cast<size_t>(k_lo - rbeg);
                launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_COPY, curves, len,
                               make_opd(d_out + out_off * nw, out_sc, 1),
                               make_opd(d_ext + src_off * nw, Mext, 1), EdsOpd{});
            }
        } else {
            // r = -1 - k decreases from (-1 - k_lo) down to (-1 - (k_hi - 1)) = -k_hi
            const int64_t r_lo = -k_hi;
            if (r_lo < rbeg) {
                const size_t src_off = static_cast<size_t>(r_lo - H.k0);
                launch_eds_vop(ctx.cap(), ctx.mod_dev(), neg_mode, curves, len,
                               make_opd(d_out + out_off * nw, out_sc, 1),
                               make_opd(H.d_T + src_off * nw, H.n, 1, 0, 0, len), EdsOpd{});
            } else {
                const size_t src_off = static_cast<size_t>(r_lo - rbeg);
                launch_eds_vop(ctx.cap(), ctx.mod_dev(), neg_mode, curves, len,
                               make_opd(d_out + out_off * nw, out_sc, 1),
                               make_opd(d_ext + src_off * nw, Mext, 1, 0, 0, len), EdsOpd{});
            }
        }
    };

    // Split 1: reflected ext: k < H.k0 and -1 - k >= rbeg => k <= -1 - rbeg => k < -rbeg
    const int64_t split_ref_ext = std::min(H.k0, -rbeg);
    copy_range(kstart, std::min(kend, split_ref_ext), true);
    // Split 2: reflected home: k in [max(kstart, split_ref_ext), min(kend, H.k0))
    copy_range(std::max(kstart, split_ref_ext), std::min(kend, H.k0), true);
    // Split 3: direct home: k in [max(kstart, H.k0), min(kend, rbeg))
    copy_range(std::max(kstart, H.k0), std::min(kend, rbeg), false);
    // Split 4: direct ext: k in [max(kstart, rbeg), kend)
    copy_range(std::max(kstart, rbeg), kend, false);

    if (d_ext) ctx.free_elements(d_ext);
    return 0;
}

int gpu_eds_shift_impl(GpuEdsContext& ctx, unsigned long long* d_out, uint64_t out_sc,
                       const unsigned long long* d_T, uint64_t T_sc, size_t n1,
                       const unsigned long long* d_IF, uint64_t IF_sc,
                       int64_t D, int64_t v0, int64_t w0, size_t M,
                       EdsMiddleProduct* cached_mp, size_t mem_limit_bytes,
                       mpz_ptr factor_out, const ShiftPreSt* pre) {
    if (n1 == 0 || M == 0) return 0;
    const double t1 = static_cast<double>(n1) * static_cast<double>(v0);
    const double t2 = static_cast<double>(D) * (static_cast<double>(n1) * static_cast<double>(n1 - 1) / 2.0);
    if (std::fabs(t1) > 0x1p60 || std::fabs(t2) > 0x1p60 || std::fabs(t1 + t2) > static_cast<double>(INT64_MAX / 4)) {
        return -1;
    }
    const int64_t c = -(static_cast<int64_t>(n1) * v0 + D * static_cast<int64_t>(n1 * (n1 - 1) / 2));
    if (c == 0) return -1;

    const int64_t delta = w0 - v0;
    if (delta % D == 0) {
        const int64_t d0 = -delta / D;
        if (d0 >= -static_cast<int64_t>(n1 - 1) && d0 <= static_cast<int64_t>(M) - 1) {
            return -1;
        }
    }

    const uint64_t curves = ctx.curves();
    const size_t nw = static_cast<size_t>(ctx.nw());
    const size_t L = n1 + M - 1;

    unsigned long long* d_a = nullptr;
    unsigned long long* d_b = nullptr;
    unsigned long long* d_sinv = nullptr;
    unsigned long long* d_seq = nullptr;
    unsigned long long* d_bseq = nullptr;
    uint64_t a_sc = 0, b_sc = 0;

    int st = 0;
    if (c % D == 0 && (-c / D) >= 0) {
        const size_t off = static_cast<size_t>(-c / D);
        const size_t Ls = L + off;
        d_seq = ctx.alloc_elements(curves * Ls);
        d_sinv = ctx.alloc_elements(curves * Ls);
        st = ctx.compute_prog(d_seq, Ls, d_sinv, Ls,
                              delta - static_cast<int64_t>(n1 - 1) * D, D, Ls, factor_out,
                              pre ? pre->st1 : nullptr);
        if (st != 0) {
            ctx.free_elements(d_seq);
            ctx.free_elements(d_sinv);
            return st;
        }
        d_a = d_seq;
        d_b = d_seq + off * nw;
        a_sc = Ls;
        b_sc = Ls;
    } else {
        d_seq = ctx.alloc_elements(curves * L);
        d_sinv = ctx.alloc_elements(curves * L);
        d_bseq = ctx.alloc_elements(curves * L);
        st = ctx.compute_prog(d_seq, L, d_sinv, L,
                              delta - static_cast<int64_t>(n1 - 1) * D, D, L, factor_out,
                              pre ? pre->st1 : nullptr);
        if (st == 0) {
            st = ctx.compute_prog(d_bseq, L, nullptr, 0,
                                  delta - c - static_cast<int64_t>(n1 - 1) * D, D, L, factor_out,
                                  pre ? pre->st2 : nullptr);
        }
        if (st != 0) {
            ctx.free_elements(d_seq);
            ctx.free_elements(d_sinv);
            ctx.free_elements(d_bseq);
            return st;
        }
        d_a = d_seq;
        d_b = d_bseq;
        a_sc = L;
        b_sc = L;
    }

    // Prepare source u if no cached middle product is provided.
    EdsMiddleProduct local_mp;
    unsigned long long* d_local_u = nullptr;
    EdsMiddleProduct* mp = cached_mp;
    if (mp == nullptr) {
        unsigned long long* d_inv_pc = ctx.alloc_elements(curves);
        ctx.compute_psi({-c}, make_opd(d_inv_pc, 1, 1));
        st = ctx.batch_invert(d_inv_pc, curves, factor_out);
        if (st != 0) {
            ctx.free_elements(d_inv_pc);
            ctx.free_elements(d_seq);
            ctx.free_elements(d_sinv);
            ctx.free_elements(d_bseq);
            return st;
        }
        d_local_u = ctx.alloc_elements(curves * n1);
        build_source_u(ctx, d_local_u, d_T, T_sc, n1, d_IF, IF_sc, d_inv_pc);
        ctx.free_elements(d_inv_pc);
        local_mp.prepare(ctx, d_local_u, n1, M, mem_limit_bytes);
        mp = &local_mp;
    }

    // ker[i] = b[i] * sinv[i]
    unsigned long long* d_ker = ctx.alloc_elements(curves * L);
    launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_MUL, curves, L,
                   make_opd(d_ker, L, 1),
                   make_opd(d_b, b_sc, 1),
                   make_opd(d_sinv, a_sc, 1));

    // Middle product -> d_out[0..M-1]
    mp->execute(ctx, d_ker, L, d_out, out_sc, M);

    // Multiply by P_i = prod_{j<n1} a[i + n1 - 1 - j]:
    // P[0] = prod(a[0..n1-1]), P[i] = P[i-1] * a[i + n1 - 1] * sinv[i - 1] for i >= 1.
    unsigned long long* d_P = d_ker;  // reuse d_ker (L >= M)
    ctx.product_vec(d_P, make_opd(d_a, a_sc, 1), n1);
    if (M > 1) {
        // Place P_0 at curve-major stride M (d_P currently has stride 1 if curves > 1).
        if (curves > 1) {
            unsigned long long* d_p0 = ctx.alloc_elements(curves);
            launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_COPY, curves, 1,
                           make_opd(d_p0, 1, 1), make_opd(d_P, 1, 1), EdsOpd{});
            launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_COPY, curves, 1,
                           make_opd(d_P, M, 1), make_opd(d_p0, 1, 1), EdsOpd{});
            ctx.free_elements(d_p0);
        }
        launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_MUL, curves, M - 1,
                       make_opd(d_P + 1 * nw, M, 1),
                       make_opd(d_a + n1 * nw, a_sc, 1),
                       make_opd(d_sinv, a_sc, 1));
        ctx.prefix_product(make_opd(d_P, M, 1), M);
    }

    launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_MUL, curves, M,
                   make_opd(d_out, out_sc, 1),
                   make_opd(d_out, out_sc, 1),
                   make_opd(d_P, M, 1));

    ctx.free_elements(d_ker);
    ctx.free_elements(d_seq);
    ctx.free_elements(d_sinv);
    ctx.free_elements(d_bseq);
    if (d_local_u) {
        local_mp.release();
        ctx.free_elements(d_local_u);
    }
    return 0;
}

}  // namespace

int gpu_eds_shift(GpuEdsContext& ctx, unsigned long long* d_out, uint64_t out_sc,
                  const unsigned long long* d_T, uint64_t T_sc, size_t n1,
                  const unsigned long long* d_IF, uint64_t IF_sc,
                  int64_t D, int64_t v0, int64_t w0, size_t M,
                  EdsMiddleProduct* cached_mp, size_t mem_limit_bytes,
                  mpz_ptr factor_out) {
    return gpu_eds_shift_impl(ctx, d_out, out_sc, d_T, T_sc, n1, d_IF, IF_sc,
                              D, v0, w0, M, cached_mp, mem_limit_bytes, factor_out, nullptr);
}

int gpu_eds_build_home(GpuEdsContext& ctx, int64_t D,
                       const unsigned long long* d_IF, uint64_t IF_sc,
                       GpuEdsHomeWindow& home, size_t mem_limit_bytes,
                       uint64_t* ntt_calls_out, mpz_ptr factor_out) {
    Summand sm[64];
    const int ns = build_summands(D, sm);
    if (ns < 0) return -1;

    const int64_t h = D / 2;
    const uint64_t curves = ctx.curves();
    const size_t nw = static_cast<size_t>(ctx.nw());

    home.k0 = 0;
    home.n = 0;
    home.d_T = nullptr;
    size_t n = 1;

    // Pre-batch ALL summands' 1/psi_{-c} AND (for curves == 1) ALL shift/prog psi starting points
    // across the entire home-window build into ONE full-GPU compute_psi launch!
    struct HomeStepPlan {
        size_t off1 = 0, ch1 = 0;
        size_t off2 = 0, ch2 = 0;
    };
    std::vector<int64_t> all_neg_c;
    std::vector<int64_t> all_home_ks;
    std::vector<HomeStepPlan> step_plans;
    all_neg_c.reserve(static_cast<size_t>(ns));
    {
        size_t sim_n = 1;
        for (int si = 0; si < ns; ++si) {
            const int64_t s = sm[si].s;
            const int f = sm[si].f;
            const size_t sim_n2 = sim_n * static_cast<size_t>(f);
            const int64_t sim_k0n = home_window_k0(sim_n2);
            int64_t sim_k0 = 0, sim_v0 = 0, sim_c = 0;
            if (si > 0) {
                sim_k0 = home_window_k0(sim_n);
                sim_v0 = (2 * sim_k0 + 1) * h;
                sim_c = -(static_cast<int64_t>(sim_n) * sim_v0 +
                          D * static_cast<int64_t>(sim_n * (sim_n - 1) / 2));
                all_neg_c.push_back(-sim_c);
            }
            if (curves == 1) {
                auto plan_shift_ks = [&](size_t n1, int64_t v0, int64_t w0, size_t M, HomeStepPlan& hp) {
                    if (n1 == 0 || M == 0) return;
                    const int64_t c = -(static_cast<int64_t>(n1) * v0 +
                                        D * static_cast<int64_t>(n1 * (n1 - 1) / 2));
                    const int64_t delta = w0 - v0;
                    const size_t L = n1 + M - 1;
                    if (c % D == 0 && (-c / D) >= 0) {
                        const size_t Ls = L + static_cast<size_t>(-c / D);
                        hp.off1 = all_home_ks.size();
                        hp.ch1 = ctx.plan_direct_prog_starts(
                            delta - static_cast<int64_t>(n1 - 1) * D, D, Ls, all_home_ks);
                    } else {
                        hp.off1 = all_home_ks.size();
                        hp.ch1 = ctx.plan_direct_prog_starts(
                            delta - static_cast<int64_t>(n1 - 1) * D, D, L, all_home_ks);
                        hp.off2 = all_home_ks.size();
                        hp.ch2 = ctx.plan_direct_prog_starts(
                            delta - c - static_cast<int64_t>(n1 - 1) * D, D, L, all_home_ks);
                    }
                };
                for (int t = -(f - 1); t <= 0; t += 2) {
                    HomeStepPlan hp;
                    const int64_t a = -static_cast<int64_t>(t) * s;
                    if (a == 0) {
                        if (si == 0) {
                            hp.off1 = all_home_ks.size();
                            hp.ch1 = ctx.plan_direct_prog_starts(
                                (2 * sim_k0n + 1) * h, D, sim_n2, all_home_ks);
                        } else {
                            const int64_t rbeg = sim_k0 + static_cast<int64_t>(sim_n);
                            int64_t rmax = INT64_MIN;
                            for (size_t i = 0; i < sim_n2; ++i) {
                                const int64_t k = sim_k0n + static_cast<int64_t>(i);
                                const int64_t r = (k >= sim_k0) ? k : (-1 - k);
                                if (r >= rbeg && r > rmax) rmax = r;
                            }
                            if (rmax >= rbeg) {
                                const size_t Mext = static_cast<size_t>(rmax - rbeg + 1);
                                plan_shift_ks(sim_n, sim_v0, (2 * rbeg + 1) * h, Mext, hp);
                            }
                        }
                    } else {
                        const int64_t jlo = std::min<int64_t>(sim_k0n, -1 - (sim_k0n + static_cast<int64_t>(sim_n2) - 1));
                        const int64_t jhi = std::max<int64_t>(sim_k0n + static_cast<int64_t>(sim_n2) - 1, -1 - sim_k0n);
                        const size_t M = static_cast<size_t>(jhi - jlo + 1);
                        const int64_t w0 = (2 * jlo + 1) * h - a;
                        if (si == 0) {
                            hp.off1 = all_home_ks.size();
                            hp.ch1 = ctx.plan_direct_prog_starts(w0, D, M, all_home_ks);
                        } else {
                            const size_t L_sim = sim_n + M - 1;
                            const bool single_seq = (sim_c % D == 0 && (-sim_c / D) >= 0);
                            const size_t eff_L_sim = single_seq ? (L_sim + static_cast<size_t>(-sim_c / D)) : L_sim;
                            // Defer long multi-shift layers (eff_L > 4096 and >= 2 equal-length progs)
                            // to per-layer batched coarse starts; single-shift layers stay in all_home_ks.
                            const int n_nonzero_t = f / 2;
                            const int n_progs = n_nonzero_t * (single_seq ? 1 : 2);
                            if (eff_L_sim <= 4096 || n_progs < 2) {
                                plan_shift_ks(sim_n, sim_v0, w0, M, hp);
                            }
                        }
                    }
                    step_plans.push_back(hp);
                }
            }
            sim_n = sim_n2;
        }
    }
    const size_t neg_c_offset = all_home_ks.size();
    if (curves == 1 && !all_neg_c.empty()) {
        all_home_ks.insert(all_home_ks.end(), all_neg_c.begin(), all_neg_c.end());
    }
    unsigned long long* d_all_home_st = nullptr;
    unsigned long long* d_all_inv_pc = nullptr;
    if (curves == 1 && !all_home_ks.empty()) {
        d_all_home_st = ctx.alloc_elements(all_home_ks.size());
        ctx.compute_psi(all_home_ks, make_opd(d_all_home_st, all_home_ks.size(), 1));
        if (!all_neg_c.empty()) {
            d_all_inv_pc = ctx.alloc_elements(all_neg_c.size());
            cudaMemcpy(d_all_inv_pc, d_all_home_st + neg_c_offset * nw,
                       all_neg_c.size() * nw * sizeof(unsigned long long),
                       cudaMemcpyDeviceToDevice);
            const int st = ctx.batch_invert(d_all_inv_pc, all_neg_c.size(), factor_out);
            if (st != 0) {
                ctx.free_elements(d_all_inv_pc);
                ctx.free_elements(d_all_home_st);
                return st;
            }
        }
    } else if (!all_neg_c.empty()) {
        d_all_inv_pc = ctx.alloc_elements(curves * all_neg_c.size());
        ctx.compute_psi(all_neg_c, make_opd(d_all_inv_pc, all_neg_c.size(), 1));
        const int st = ctx.batch_invert(d_all_inv_pc, curves * all_neg_c.size(), factor_out);
        if (st != 0) {
            ctx.free_elements(d_all_inv_pc);
            return st;
        }
    }

    size_t step_cursor = 0;

    for (int si = 0; si < ns; ++si) {
        const int64_t s = sm[si].s;
        const int f = sm[si].f;
        const size_t n2 = n * static_cast<size_t>(f);
        const int64_t k0n = home_window_k0(n2);
        const int sign = (n & 1u) ? -1 : 1;

        unsigned long long* d_newT = ctx.alloc_elements(curves * n2);
        int first = 1;

        // Precompute u and retained spectrum for H->T if H->T != nullptr.
        unsigned long long* d_u = nullptr;
        EdsMiddleProduct source_mp;
        bool has_source_mp = false;
        if (home.d_T != nullptr) {
            const size_t pc_idx = static_cast<size_t>(si - 1);
            // For curves == 1, d_all_inv_pc + pc_idx * nw is directly the curve's 1/psi_{-c}.
            unsigned long long* d_inv_pc = nullptr;
            if (curves == 1) {
                d_inv_pc = d_all_inv_pc + pc_idx * nw;
            } else {
                d_inv_pc = ctx.alloc_elements(curves);
                launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_COPY, curves, 1,
                               make_opd(d_inv_pc, 1, 1),
                               make_opd(d_all_inv_pc + pc_idx * nw, all_neg_c.size(), 1),
                               EdsOpd{});
            }
            d_u = ctx.alloc_elements(curves * home.n);
            build_source_u(ctx, d_u, home.d_T, home.n, home.n, d_IF, IF_sc, d_inv_pc);
            if (curves > 1) ctx.free_elements(d_inv_pc);

            // Compute max M across all pairs of this summand.
            const int64_t jlo = std::min<int64_t>(k0n, -1 - (k0n + static_cast<int64_t>(n2) - 1));
            const int64_t jhi = std::max<int64_t>(k0n + static_cast<int64_t>(n2) - 1, -1 - k0n);
            const size_t max_M = static_cast<size_t>(jhi - jlo + 1);
            // Only retain the spectrum when f > 2 (multiple shifts reuse the same source).
            source_mp.prepare(ctx, d_u, home.n, max_M, mem_limit_bytes, /*retain_source=*/(f > 2));
            has_source_mp = true;
        }

        // If this summand's non-zero shifts were too long for direct psi (ch > 96, so hp.ch1 == 0),
        // batch all equal-length shift progressions in this layer into ONE coarse-chain launch!
        unsigned long long* d_layer_coarse_st = nullptr;
        uint64_t layer_coarse_ch = 0;
        size_t layer_coarse_cursor = 0;
        bool layer_coarse_dual = false;
        if (curves == 1 && home.d_T != nullptr) {
            const int64_t jlo = std::min<int64_t>(k0n, -1 - (k0n + static_cast<int64_t>(n2) - 1));
            const int64_t jhi = std::max<int64_t>(k0n + static_cast<int64_t>(n2) - 1, -1 - k0n);
            const size_t M_layer = static_cast<size_t>(jhi - jlo + 1);
            const size_t L_layer = home.n + M_layer - 1;
            const int64_t v0_layer = (2 * home.k0 + 1) * h;
            const int64_t c_layer = -(static_cast<int64_t>(home.n) * v0_layer +
                                      D * static_cast<int64_t>(home.n * (home.n - 1) / 2));
            const bool single_seq = (c_layer % D == 0 && (-c_layer / D) >= 0);
            const size_t eff_L = single_seq ? (L_layer + static_cast<size_t>(-c_layer / D)) : L_layer;
            std::vector<int64_t> layer_es;
            size_t scan_cur = step_cursor;
            for (int t = -(f - 1); t <= 0; t += 2) {
                const bool skipped_direct = (scan_cur < step_plans.size() && step_plans[scan_cur].ch1 == 0);
                ++scan_cur;
                const int64_t a = -static_cast<int64_t>(t) * s;
                if (a != 0 && skipped_direct && eff_L > 4096) {
                    const int64_t w0 = (2 * jlo + 1) * h - a;
                    const int64_t delta = w0 - v0_layer;
                    layer_es.push_back(delta - static_cast<int64_t>(home.n - 1) * D);
                    if (!single_seq) {
                        layer_es.push_back(delta - c_layer - static_cast<int64_t>(home.n - 1) * D);
                    }
                }
            }
            if (layer_es.size() >= 2) {
                d_layer_coarse_st = ctx.alloc_elements(layer_es.size() * 512u * 4u);
                const int cst = ctx.compute_batched_coarse_starts(
                    d_layer_coarse_st, layer_es, D, eff_L, layer_coarse_ch, factor_out);
                if (cst != 0) {
                    ctx.free_elements(d_layer_coarse_st);
                    source_mp.release();
                    ctx.free_elements(d_u);
                    ctx.free_elements(d_newT);
                    if (home.d_T) { ctx.free_elements(home.d_T); home.d_T = nullptr; }
                    if (d_all_inv_pc) ctx.free_elements(d_all_inv_pc);
                    if (d_all_home_st) ctx.free_elements(d_all_home_st);
                    return cst;
                }
                if (layer_coarse_ch == 0) {
                    ctx.free_elements(d_layer_coarse_st);
                    d_layer_coarse_st = nullptr;
                } else {
                    layer_coarse_dual = !single_seq;
                }
            }
        }

        for (int t = -(f - 1); t <= 0; t += 2) {
            ShiftPreSt pre_st{};
            const ShiftPreSt* pre_ptr = nullptr;
            const int64_t a = -static_cast<int64_t>(t) * s;
            if (curves == 1 && step_cursor < step_plans.size()) {
                const auto& hp = step_plans[step_cursor++];
                if (a != 0 && hp.ch1 == 0 && d_layer_coarse_st != nullptr) {
                    pre_st.st1 = d_layer_coarse_st + (layer_coarse_cursor++) * static_cast<size_t>(layer_coarse_ch * 4) * nw;
                    if (layer_coarse_dual) {
                        pre_st.st2 = d_layer_coarse_st + (layer_coarse_cursor++) * static_cast<size_t>(layer_coarse_ch * 4) * nw;
                    }
                    pre_ptr = &pre_st;
                } else if (d_all_home_st != nullptr) {
                    if (hp.ch1 > 0) pre_st.st1 = d_all_home_st + hp.off1 * nw;
                    if (hp.ch2 > 0) pre_st.st2 = d_all_home_st + hp.off2 * nw;
                    pre_ptr = &pre_st;
                }
            }
            if (a == 0) {
                unsigned long long* d_vals = ctx.alloc_elements(curves * n2);
                int st = 0;
                if (home.d_T == nullptr) {
                    st = ctx.compute_prog(d_vals, n2, nullptr, 0, (2 * k0n + 1) * h, D, n2, factor_out,
                                          pre_ptr ? pre_ptr->st1 : nullptr);
                } else {
                    st = gpu_eds_get_home(ctx, d_vals, n2, home, d_IF, IF_sc, D, k0n, n2,
                                          has_source_mp ? &source_mp : nullptr,
                                          mem_limit_bytes, factor_out, pre_ptr);
                }
                if (st != 0) {
                    ctx.free_elements(d_vals);
                    source_mp.release();
                    ctx.free_elements(d_u);
                    ctx.free_elements(d_newT);
                    if (home.d_T) {
                        ctx.free_elements(home.d_T);
                        home.d_T = nullptr;
                    }
                    if (d_layer_coarse_st) ctx.free_elements(d_layer_coarse_st);
                    if (d_all_inv_pc) ctx.free_elements(d_all_inv_pc);
                    if (d_all_home_st) ctx.free_elements(d_all_home_st);
                    return st;
                }
                if (first) {
                    launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_COPY, curves, n2,
                                   make_opd(d_newT, n2, 1), make_opd(d_vals, n2, 1), EdsOpd{});
                } else {
                    launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_MUL, curves, n2,
                                   make_opd(d_newT, n2, 1), make_opd(d_newT, n2, 1),
                                   make_opd(d_vals, n2, 1));
                }
                ctx.free_elements(d_vals);
            } else {
                const int64_t jlo = std::min<int64_t>(k0n, -1 - (k0n + static_cast<int64_t>(n2) - 1));
                const int64_t jhi = std::max<int64_t>(k0n + static_cast<int64_t>(n2) - 1, -1 - k0n);
                const size_t M = static_cast<size_t>(jhi - jlo + 1);
                const int64_t w0 = (2 * jlo + 1) * h - a;

                unsigned long long* d_vals = ctx.alloc_elements(curves * M);
                int st = 0;
                if (home.d_T == nullptr) {
                    st = ctx.compute_prog(d_vals, M, nullptr, 0, w0, D, M, factor_out,
                                          pre_ptr ? pre_ptr->st1 : nullptr);
                } else {
                    st = gpu_eds_shift_impl(ctx, d_vals, M, home.d_T, home.n, home.n,
                                            d_IF, IF_sc, D, (2 * home.k0 + 1) * h, w0, M,
                                            has_source_mp ? &source_mp : nullptr,
                                            mem_limit_bytes, factor_out, pre_ptr);
                }
                if (st != 0) {
                    ctx.free_elements(d_vals);
                    source_mp.release();
                    ctx.free_elements(d_u);
                    ctx.free_elements(d_newT);
                    if (home.d_T) {
                        ctx.free_elements(home.d_T);
                        home.d_T = nullptr;
                    }
                    if (d_layer_coarse_st) ctx.free_elements(d_layer_coarse_st);
                    if (d_all_inv_pc) ctx.free_elements(d_all_inv_pc);
                    if (d_all_home_st) ctx.free_elements(d_all_home_st);
                    return st;
                }

                // For ii in [0, n2): k = k0n + ii;
                //   lo = vals[k - jlo]         -> offset (k0n - jlo) + ii
                //   hi = vals[-1 - k - jlo]    -> offset (-1 - k0n - jlo) - ii
                // Notice: if we define reversed slice starting at (-1 - (k0n + n2 - 1) - jlo) of length n2,
                // then reversed[ii] = vals[start + (n2 - 1 - ii)] = vals[-1 - k0n - jlo - ii]!
                const size_t lo_off = static_cast<size_t>(k0n - jlo);
                const size_t hi_start = static_cast<size_t>(-1 - (k0n + static_cast<int64_t>(n2) - 1) - jlo);
                unsigned long long* d_pair = ctx.alloc_elements(curves * n2);
                launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_MUL, curves, n2,
                               make_opd(d_pair, n2, 1),
                               make_opd(d_vals + lo_off * nw, M, 1),
                               make_opd(d_vals + hi_start * nw, M, 1, 0, 0, n2));
                if (sign < 0) {
                    launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_NEG, curves, n2,
                                   make_opd(d_pair, n2, 1), make_opd(d_pair, n2, 1), EdsOpd{});
                }
                if (first) {
                    launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_COPY, curves, n2,
                                   make_opd(d_newT, n2, 1), make_opd(d_pair, n2, 1), EdsOpd{});
                } else {
                    launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_MUL, curves, n2,
                                   make_opd(d_newT, n2, 1), make_opd(d_newT, n2, 1),
                                   make_opd(d_pair, n2, 1));
                }
                ctx.free_elements(d_pair);
                ctx.free_elements(d_vals);
            }
            first = 0;
        }

        if (ntt_calls_out) *ntt_calls_out += source_mp.ntt_calls();
        if (d_layer_coarse_st) ctx.free_elements(d_layer_coarse_st);
        source_mp.release();
        ctx.free_elements(d_u);
        if (home.d_T) ctx.free_elements(home.d_T);
        home.d_T = d_newT;
        home.n = n2;
        home.k0 = k0n;
        n = n2;
    }
    if (d_all_inv_pc) ctx.free_elements(d_all_inv_pc);
    if (d_all_home_st) ctx.free_elements(d_all_home_st);
    return 0;
}

int gpu_eds_stage2_weierstrass(mpz_ptr out_product, mpz_ptr factor_out,
                               mpz_srcptr target_n, unsigned carrier_exponent,
                               mpz_srcptr wx, mpz_srcptr wy, mpz_srcptr wa,
                               int64_t D, int64_t m0, int64_t m1,
                               size_t memory_limit_bytes, GpuEdsStats* stats) {
    const auto t_total0 = std::chrono::steady_clock::now();
    if (factor_out) mpz_set_ui(factor_out, 0);
    if (out_product) mpz_set_ui(out_product, 0);
    if (stats) *stats = {};

    const int64_t phi = eulerphi_D(D);
    if (phi <= 0) return -1;
    if (stats) {
        stats->D = static_cast<uint64_t>(D);
        stats->phi = static_cast<uint64_t>(phi);
        stats->m0 = m0;
        stats->m1 = m1;
    }

    GpuEdsContext ctx;
    if (!ctx.init(target_n, carrier_exponent, 1)) return -1;
    if (stats) ctx.set_profiling(true);

    const auto t_setup0 = std::chrono::steady_clock::now();
    mpz_t x_arr[1], y_arr[1], a_arr[1];
    mpz_init_set(x_arr[0], wx);
    mpz_init_set(y_arr[0], wy);
    mpz_init_set(a_arr[0], wa);
    int st = ctx.setup_curves(x_arr, y_arr, a_arr, factor_out);
    mpz_clears(x_arr[0], y_arr[0], a_arr[0], nullptr);
    if (stats) stats->setup_ms = elapsed_ms(t_setup0);
    if (st != 0) return st;

    // Build R_k (IF) table of size phi.
    const auto t_if0 = std::chrono::steady_clock::now();
    unsigned long long* d_IF = ctx.alloc_elements(static_cast<uint64_t>(phi));
    st = ctx.compute_IF(d_IF, D, static_cast<size_t>(phi), factor_out);
    if (stats) stats->if_ms = elapsed_ms(t_if0);
    if (st != 0) {
        ctx.free_elements(d_IF);
        return st;
    }

    // Build Theta_Z on home window.
    const auto t_home0 = std::chrono::steady_clock::now();
    GpuEdsHomeWindow home;
    uint64_t ntt_calls = 0;
    st = gpu_eds_build_home(ctx, D, d_IF, static_cast<uint64_t>(phi), home,
                            memory_limit_bytes, &ntt_calls, factor_out);
    if (stats) stats->home_ms = elapsed_ms(t_home0);
    if (st != 0) {
        ctx.free_elements(d_IF);
        if (home.d_T) ctx.free_elements(home.d_T);
        return st;
    }

    const auto t_final0 = std::chrono::steady_clock::now();
    const size_t nw = static_cast<size_t>(ctx.nw());
    const size_t n = home.n;
    const int64_t kn = home.k0 + static_cast<int64_t>(n);

    unsigned long long* d_acc = ctx.alloc_elements(1);
    launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_SET1, 1, 1, make_opd(d_acc, 1, 1), EdsOpd{}, EdsOpd{});

    // 1. Giant steps inside the home window [m0, min(m1, kn - 1)].
    const int64_t home_last = std::min<int64_t>(m1, kn - 1);
    if (home_last >= m0) {
        const size_t cnt = static_cast<size_t>(home_last - m0 + 1);
        const size_t off = static_cast<size_t>(m0 - home.k0);
        ctx.product_vec(d_acc, make_opd(home.d_T + off * nw, n, 1), cnt);
    }

    // 2. Final shift for giant steps [ms, me) where ms = max(m0, kn), me = m1 + 1.
    const int64_t ms = std::max<int64_t>(m0, kn);
    const int64_t me = m1 + 1;
    if (ms < me) {
        // Build source u[k] = T[k] / R_k (no 1/psi_{-c} constant needed in final shift, matching eds.c).
        unsigned long long* d_u = ctx.alloc_elements(n);
        build_source_u(ctx, d_u, home.d_T, n, n, d_IF, static_cast<uint64_t>(phi), nullptr);
        ctx.free_elements(home.d_T);
        home.d_T = nullptr;
        ctx.free_elements(d_IF);
        d_IF = nullptr;

        const size_t total_steps = static_cast<size_t>(me - ms);
        EdsMiddleProduct final_mp;
        final_mp.prepare(ctx, d_u, n, total_steps, memory_limit_bytes);
        const size_t Mmax = std::min(total_steps, std::max<size_t>(1, final_mp.recommended_block_M()));

        const size_t W = Mmax + 2 * n - 1;
        unsigned long long* d_A = ctx.alloc_elements(W);
        unsigned long long* d_IA = ctx.alloc_elements(W);
        unsigned long long* d_ker = ctx.alloc_elements(Mmax + n - 1);
        unsigned long long* d_y = ctx.alloc_elements(Mmax);
        unsigned long long* d_blk_prod = ctx.alloc_elements(1);

        // Pre-batch ALL final-shift blocks' starting points!
        // Middle equal-length blocks (need == Mmax) use a single batched coarse-progression
        // recurrence (cutting psi_single calls by 8x-12x); first/tail blocks use direct psi.
        struct BlockStartPlan {
            size_t offset = 0;
            uint64_t ch = 0;
            bool in_coarse = false;
        };
        std::vector<BlockStartPlan> blk_plans;
        std::vector<int64_t> direct_final_ks;
        std::vector<int64_t> coarse_e_starts;
        std::vector<size_t> coarse_blk_indices;
        {
            size_t sim_have = 0;
            bool sim_first = true;
            size_t idx_b = 0;
            for (int64_t s0 = ms; s0 < me; s0 += static_cast<int64_t>(Mmax), ++idx_b) {
                const size_t Mb = std::min(Mmax, static_cast<size_t>(me - s0));
                const int64_t jbase = s0 - home.k0 - static_cast<int64_t>(n) + 1;
                if (!sim_first) sim_have = 2 * n - 1;
                BlockStartPlan bp;
                if (sim_have < Mb + 2 * n - 1) {
                    const size_t need = Mb + 2 * n - 1 - sim_have;
                    const int64_t e0 = (jbase + static_cast<int64_t>(sim_have)) * D;
                    if (!sim_first && need == Mmax && need > 256) {
                        bp.in_coarse = true;
                        coarse_e_starts.push_back(e0);
                        coarse_blk_indices.push_back(idx_b);
                    } else {
                        bp.offset = direct_final_ks.size();
                        bp.ch = ctx.plan_direct_prog_starts(e0, D, need, direct_final_ks);
                    }
                    sim_have += need;
                }
                blk_plans.push_back(bp);
                sim_first = false;
            }
        }
        unsigned long long* d_direct_final_st = nullptr;
        unsigned long long* d_coarse_final_st = nullptr;
        if (coarse_e_starts.size() >= 2) {
            uint64_t coarse_ch = 0;
            // Allocate up to 512 chains * 4 starts per block (actual ch <= 512).
            d_coarse_final_st = ctx.alloc_elements(coarse_e_starts.size() * 512u * 4u);
            st = ctx.compute_batched_coarse_starts(
                d_coarse_final_st, coarse_e_starts, D, Mmax, coarse_ch, factor_out);
            if (st == 0 && coarse_ch > 0) {
                for (size_t i = 0; i < coarse_blk_indices.size(); ++i) {
                    auto& bp = blk_plans[coarse_blk_indices[i]];
                    bp.offset = i * static_cast<size_t>(coarse_ch * 4);
                    bp.ch = coarse_ch;
                }
            } else {
                ctx.free_elements(d_coarse_final_st);
                d_coarse_final_st = nullptr;
            }
        } else if (coarse_e_starts.size() == 1) {
            auto& bp = blk_plans[coarse_blk_indices[0]];
            bp.in_coarse = false;
            bp.offset = direct_final_ks.size();
            bp.ch = ctx.plan_direct_prog_starts(coarse_e_starts[0], D, Mmax, direct_final_ks);
        }
        if (st == 0 && !direct_final_ks.empty()) {
            d_direct_final_st = ctx.alloc_elements(direct_final_ks.size());
            ctx.compute_psi(direct_final_ks, make_opd(d_direct_final_st, direct_final_ks.size(), 1));
        }

        size_t have = 0;
        size_t blk_idx = 0;
        bool firstblock = true;
        for (int64_t s0 = ms; s0 < me && st == 0; s0 += static_cast<int64_t>(Mmax), ++blk_idx) {
            const size_t Mb = std::min(Mmax, static_cast<size_t>(me - s0));
            const size_t L = n + Mb - 1;
            const int64_t jbase = s0 - home.k0 - static_cast<int64_t>(n) + 1;

            if (!firstblock) {
                const size_t keep = 2 * n - 1;
                const size_t off = have - keep;
                if (off >= keep) {
                    cudaMemcpy(d_A, d_A + off * nw, keep * nw * sizeof(unsigned long long),
                               cudaMemcpyDeviceToDevice);
                    cudaMemcpy(d_IA, d_IA + off * nw, keep * nw * sizeof(unsigned long long),
                               cudaMemcpyDeviceToDevice);
                } else {
                    unsigned long long* d_tmp = ctx.alloc_elements(keep);
                    cudaMemcpy(d_tmp, d_A + off * nw, keep * nw * sizeof(unsigned long long),
                               cudaMemcpyDeviceToDevice);
                    cudaMemcpy(d_A, d_tmp, keep * nw * sizeof(unsigned long long),
                               cudaMemcpyDeviceToDevice);
                    cudaMemcpy(d_tmp, d_IA + off * nw, keep * nw * sizeof(unsigned long long),
                               cudaMemcpyDeviceToDevice);
                    cudaMemcpy(d_IA, d_tmp, keep * nw * sizeof(unsigned long long),
                               cudaMemcpyDeviceToDevice);
                    ctx.free_elements(d_tmp);
                }
                have = keep;
            }

            if (have < Mb + 2 * n - 1) {
                const size_t need = Mb + 2 * n - 1 - have;
                const auto& bp = blk_plans[blk_idx];
                const unsigned long long* d_pre_st = nullptr;
                if (bp.ch > 0) {
                    d_pre_st = (bp.in_coarse ? d_coarse_final_st : d_direct_final_st) + bp.offset * nw;
                }
                st = ctx.compute_prog(d_A + have * nw, W, d_IA + have * nw, W,
                                      (jbase + static_cast<int64_t>(have)) * D, D, need,
                                      factor_out, d_pre_st);
                if (st != 0) break;
                have += need;
            }
            firstblock = false;

            // ker[i] = A[i + n] * IA[i], i < L
            launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_MUL, 1, L,
                           make_opd(d_ker, L, 1),
                           make_opd(d_A + n * nw, W, 1),
                           make_opd(d_IA, W, 1));

            // Middle product -> d_y[0..Mb-1]
            final_mp.execute(ctx, d_ker, L, d_y, Mmax, Mb);

            // Accumulate block product into d_acc
            ctx.product_vec(d_blk_prod, make_opd(d_y, Mmax, 1), Mb);
            launch_eds_vop(ctx.cap(), ctx.mod_dev(), VO_MUL, 1, 1,
                           make_opd(d_acc, 1, 1),
                           make_opd(d_acc, 1, 1),
                           make_opd(d_blk_prod, 1, 1));
        }

        ntt_calls += final_mp.ntt_calls();
        final_mp.release();
        if (d_direct_final_st) ctx.free_elements(d_direct_final_st);
        if (d_coarse_final_st) ctx.free_elements(d_coarse_final_st);
        ctx.free_elements(d_blk_prod);
        ctx.free_elements(d_y);
        ctx.free_elements(d_ker);
        ctx.free_elements(d_IA);
        ctx.free_elements(d_A);
        ctx.free_elements(d_u);
    } else {
        if (home.d_T) ctx.free_elements(home.d_T);
        if (d_IF) ctx.free_elements(d_IF);
    }

    if (stats) {
        stats->final_ms = elapsed_ms(t_final0);
        stats->ntt_calls = ntt_calls;
    }

    if (st != 0) {
        ctx.free_elements(d_acc);
        if (stats) stats->total_ms = elapsed_ms(t_total0);
        return st;
    }

    mpz_t prod, g;
    mpz_inits(prod, g, nullptr);
    ctx.download_mpz(&prod, d_acc, 1, true);
    ctx.free_elements(d_acc);

    if (out_product) mpz_set(out_product, prod);
    mpz_gcd(g, prod, target_n);
    int ret = 0;
    if (mpz_cmp_ui(g, 1) > 0) {
        if (factor_out) mpz_set(factor_out, g);
        ret = 1;
    }
    mpz_clears(prod, g, nullptr);
    if (stats) {
        stats->total_ms = elapsed_ms(t_total0);
        stats->psi_ms = ctx.profile().psi_ms;
        stats->rec_ms = ctx.profile().rec_ms;
        stats->inv_ms = ctx.profile().inv_ms;
    }
    return ret;
}

bool is_valid_eds_wheel_D(int64_t D) {
    Summand sm[64];
    return build_summands(D, sm) > 0;
}

int64_t select_gpu_eds_wheel_D(size_t arith_bits, uint64_t B2min, uint64_t B2,
                               size_t memory_limit_bytes) {
    // Candidate squarefree EDS wheels spanning small to deep B2 (2 * odd squarefree > 1).
    static constexpr int64_t kCandidates[] = {
        210, 2310, 4290, 6270, 10010, 14190, 30030, 39270, 46410,
        72930, 102102, 138567 * 2, 15015 * 14, 255255 * 2, 285285 * 2, 345345 * 2, 373065 * 2
    };
    const double bytes_per_elem = static_cast<double>((arith_bits + 63) / 64) * 8.0;
    int64_t best_D = 0;
    double best_cost = 1e300;
    for (int64_t D : kCandidates) {
        if (!is_valid_eds_wheel_D(D)) continue;
        const int64_t phi = eulerphi_D(D);
        if (phi <= 0) continue;
        int64_t m0 = 0, m1 = 0;
        compute_giant_bounds(D, B2min, B2, m0, m1);
        const int64_t kn = home_window_k0(static_cast<size_t>(phi)) + phi;
        const int64_t K = std::max<int64_t>(0, m1 + 1 - std::max<int64_t>(m0, kn));

        // Conservative single-curve working-set estimate (home + final buffers + NTT scratch).
        const double H = std::min<double>(static_cast<double>(phi), 16384.0);
        const double Mb = std::max<double>(1024.0, 32768.0 - H);
        const double est_bytes =
            bytes_per_elem * (14.0 * static_cast<double>(phi) + 8.0 * Mb) +
            192.0 * 1048576.0;
        if (memory_limit_bytes > 0 && est_bytes > static_cast<double>(memory_limit_bytes) * 0.85) {
            continue;
        }

        // Empirical GPU cost proxy calibrated on RTX 4060 Laptop (M4423..M11213, B2=1e9..1e10):
        // home cost scales ~ (phi * log(phi)), final cost scales ~ K * (1 + nbk * log(L) / Mb).
        const double nbk = std::ceil(static_cast<double>(phi) / H);
        const double home_work = 14.0 * static_cast<double>(phi) * (1.0 + 0.05 * std::log2(std::max<double>(2.0, static_cast<double>(phi))));
        const double final_work = static_cast<double>(K) * (1.0 + 1.8 * nbk * 16.0 / std::max<double>(1.0, Mb / 1024.0));
        const double cost = home_work + final_work;
        if (cost < best_cost) {
            best_cost = cost;
            best_D = D;
        }
    }
    return best_D > 0 ? best_D : 2310;
}

int gpu_eds_stage2_montgomery(mpz_ptr out_product, mpz_ptr factor_out,
                              mpz_srcptr target_n, unsigned carrier_exponent,
                              mpz_srcptr u, mpz_srcptr a24,
                              uint64_t B2min, uint64_t B2, int64_t D,
                              size_t memory_limit_bytes, GpuEdsStats* stats) {
    mpz_t wx, wy, wa;
    mpz_inits(wx, wy, wa, nullptr);
    const int cvt = mont_to_weierstrass_gmp(factor_out, wx, wy, wa, target_n, u, a24);
    if (cvt != 0) {
        mpz_clears(wx, wy, wa, nullptr);
        return cvt;
    }
    if (D <= 0) {
        const size_t bits = carrier_exponent > 0 ? static_cast<size_t>(carrier_exponent)
                                                 : mpz_sizeinbase(target_n, 2);
        D = select_gpu_eds_wheel_D(bits, B2min, B2, memory_limit_bytes);
    }
    int64_t m0 = 0, m1 = 0;
    compute_giant_bounds(D, B2min, B2, m0, m1);
    const int ret = gpu_eds_stage2_weierstrass(
        out_product, factor_out, target_n, carrier_exponent, wx, wy, wa,
        D, m0, m1, memory_limit_bytes, stats);
    mpz_clears(wx, wy, wa, nullptr);
    return ret;
}

}  // namespace ecm_cuda_eds
