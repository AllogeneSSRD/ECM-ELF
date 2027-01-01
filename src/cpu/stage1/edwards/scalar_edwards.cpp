// Scalar Edwards Stage 1. The chunked entry point supports checkpoint recovery.

#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <vector>
#include <string>
#include <gmp.h>

#include "scalar_edwards.h"
#include "ecm/integer.h"
#include "../../../common/curve/edwards_init.h"
#include "../../../cpu/arithmetic/scalar/modular_mpn.h"
#include "../../../common/curve/edwards.h"

static int g_edwards_naf_w = 12;
void edwards_set_naf_w(int w) {
    if (w >= 2) {
        g_edwards_naf_w = w;
    }
}

// ---------------------------------------------------------------------------
// 域运算 (mod N)
// ---------------------------------------------------------------------------
static void mod_mul(mpz_t r, const mpz_t a, const mpz_t b, const mpz_t N) {
    mpz_t t; mpz_init(t);
    mpz_mul(t, a, b); mpz_mod(r, t, N); mpz_clear(t);
}
static void mod_sqr(mpz_t r, const mpz_t a, const mpz_t N) {
    mpz_t t; mpz_init(t);
    mpz_mul(t, a, a); mpz_mod(r, t, N); mpz_clear(t);
}

// ---------------------------------------------------------------------------
// 扩展 Edwards 点 (X:Y:Z:T)
// ---------------------------------------------------------------------------
struct ed_point { mpz_t x, y, z, t; };
static void ed_init(ed_point &p) { mpz_inits(p.x, p.y, p.z, p.t, NULL); }
static void ed_clear(ed_point &p) { mpz_clears(p.x, p.y, p.z, p.t, NULL); }

// 统一加法 (标准 Edwards 加法律, a=1), 9M
//   曲线 x^2 + y^2 = 1 + d*x^2*y^2, 恒等点 (0,1)
//   x3 = (x1*y2 + x2*y1) / (1 + d*x1*x2*y1*y2)
//   y3 = (y1*y2 - x1*x2) / (1 - d*x1*x2*y1*y2)
static void ed_add(ed_point &r, const ed_point &p, const ed_point &q,
                   const mpz_t d, const mpz_t N) {
    mpz_t A, B, C, D, E, F, G, H, t;
    mpz_inits(A, B, C, D, E, F, G, H, t, NULL);
    mod_mul(A, p.x, q.x, N);                       // A = X1*X2
    mod_mul(B, p.y, q.y, N);                       // B = Y1*Y2
    mod_mul(C, p.t, q.t, N); mod_mul(C, C, d, N);  // C = d*T1*T2
    mod_mul(D, p.z, q.z, N);                       // D = Z1*Z2
    // E = (X1+Y1)(X2+Y2) - A - B
    mpz_add(t, p.x, p.y); mpz_add(E, q.x, q.y); mod_mul(E, t, E, N);
    mpz_sub(E, E, A); mpz_sub(E, E, B);
    while (mpz_sgn(E) < 0) mpz_add(E, E, N);
    mpz_sub(F, D, C); while (mpz_sgn(F) < 0) mpz_add(F, F, N);   // F = D - C
    mpz_add(G, D, C); if (mpz_cmp(G, N) >= 0) mpz_sub(G, G, N);  // G = D + C
    mpz_sub(H, B, A); while (mpz_sgn(H) < 0) mpz_add(H, H, N);   // H = B - A  (a=1)
    mod_mul(r.x, E, F, N);
    mod_mul(r.y, G, H, N);
    mod_mul(r.t, E, H, N);
    mod_mul(r.z, F, G, N);
    mpz_clears(A, B, C, D, E, F, G, H, t, NULL);
}

// 倍点 dbl-2008-hwcd (a=1), 4M+4S
static void ed_dbl(ed_point &r, const ed_point &p, const mpz_t N) {
    mpz_t A, B, C, D, E, F, G, H, t;
    mpz_inits(A, B, C, D, E, F, G, H, t, NULL);
    mod_sqr(A, p.x, N);
    mod_sqr(B, p.y, N);
    mod_sqr(C, p.z, N); mpz_mul_2exp(C, C, 1); if (mpz_cmp(C, N) >= 0) mpz_mod(C, C, N);
    mpz_set(D, A);  // a=1
    // E = (X1+Y1)^2 - A - B
    mpz_add(t, p.x, p.y); mod_sqr(E, t, N); mpz_sub(E, E, A); mpz_sub(E, E, B);
    if (mpz_sgn(E) < 0) { mpz_add(E, E, N); if (mpz_sgn(E) < 0) mpz_add(E, E, N); }
    mpz_add(G, D, B); if (mpz_cmp(G, N) >= 0) mpz_sub(G, G, N);
    mpz_sub(F, G, C); if (mpz_sgn(F) < 0) mpz_add(F, F, N);
    mpz_sub(H, D, B); if (mpz_sgn(H) < 0) mpz_add(H, H, N);
    mod_mul(r.x, E, F, N);
    mod_mul(r.y, G, H, N);
    mod_mul(r.t, E, H, N);
    mod_mul(r.z, F, G, N);
    mpz_clears(A, B, C, D, E, F, G, H, t, NULL);
}

namespace {
constexpr size_t naf_cache_limit = 256ull * 1024 * 1024;
std::mutex naf_cache_mutex;
uint64_t naf_cache_b1 = 0;
std::shared_ptr<const EdwardsNafPlan> naf_cache;
}

size_t edwards_naf_bytes(size_t scalar_bits, bool packed) {
    if (packed)
        return 2 * sizeof(uint32_t) * (scalar_bits / 32 + 2);
    if (scalar_bits >= (std::numeric_limits<size_t>::max)() / sizeof(int16_t))
        throw std::length_error("CPU Edwards NAF allocation is too large");
    return sizeof(int16_t) * (scalar_bits + 1);
}

size_t EdwardsNafPlan::bytes() const {
    return dense_.capacity() * sizeof(int16_t) + wide_.capacity() * sizeof(int) +
           (nonzero_.capacity() + codes_.capacity()) * sizeof(uint32_t);
}

// CPU checkpoint cursors rely on this LSB-first, Prime95-derived digit order.
EdwardsNafPlan::EdwardsNafPlan(mpz_srcptr k, int w, bool packed) : window_(w) {
    if (w < 2 || w > std::numeric_limits<int>::digits - 1)
        throw std::invalid_argument("invalid CPU Edwards NAF window");
    const size_t nbits = mpz_sizeinbase(k, 2);
    const int max_val = (1 << (w - 1)) - 1;      // 2^(w-1)-1 (w=4 → 7)
    const bool wide = w > std::numeric_limits<int16_t>::digits + 1;
    if (packed) {
        const auto words = edwards_naf_bytes(nbits, true) / (2 * sizeof(uint32_t));
        nonzero_.resize(words);
        codes_.resize(words);
    } else if (wide) {
        wide_.resize(nbits + 1);
    } else {
        dense_.resize(edwards_naf_bytes(nbits) / sizeof(int16_t));
    }
    const auto store = [&](size_t bit, int value) {
        if (packed) {
            const auto word = bit / 32;
            const auto shift = bit % 32;
            const auto magnitude = static_cast<uint32_t>(value < 0 ? -value : value);
            const auto code = magnitude / 2 | (uint32_t{value < 0} << (w - 2));
            const auto bits = uint64_t{code} << shift;
            nonzero_[word] |= uint32_t{1} << shift;
            codes_[word] |= static_cast<uint32_t>(bits);
            codes_[word + 1] |= static_cast<uint32_t>(bits >> 32);
        } else if (wide) {
            wide_[bit] = value;
        } else {
            dense_[bit] = static_cast<int16_t>(value);
        }
        size_ = bit + 1;
    };
    int value = 0;        // 正在构造的 NAF 值 (奇数)
    int addin = 1;        // 当前位权
    int carry = 0;        // 负 NAF 码的借位
    size_t start = 0;     // 当前 NAF 值起始位

    for (size_t bitnum = 0; bitnum < nbits; bitnum++) {
        int this_bit = carry + (mpz_tstbit(k, bitnum) ? 1 : 0);
        carry = this_bit >> 1;                   // 0 或 1
        this_bit &= 1;
        if (this_bit) {
            if (value == 0) start = bitnum;      // 新 NAF 值起始
            value += addin;
        }
        if (value == 0) continue;                // addin 仅在构造中翻倍
        addin <<= 1;

        bool complete;
        if (bitnum == nbits - 1) {
            complete = true;
        } else if (addin < max_val) {
            complete = false;
        } else if (value <= max_val && addin - value <= max_val) {
            complete = false;
        } else {
            complete = true;
        }
        if (!complete) continue;

        if (value <= max_val) {
            store(start, value);                // 正 NAF 码
        } else {
            store(start, value - addin);        // 负 NAF 码
            carry = 1;
        }
        value = 0;
        addin = 1;
    }
    if (carry) store(nbits, 1);
    if (!size_) size_ = 1;
}

std::shared_ptr<const EdwardsNafPlan> edwards_cached_naf(uint64_t b1, int window) {
    std::lock_guard<std::mutex> lock(naf_cache_mutex);
    if (b1 && naf_cache && naf_cache_b1 == b1 && naf_cache->window() == window)
        return naf_cache;
    return {};
}

void edwards_drop_cached_naf() {
    std::lock_guard<std::mutex> lock(naf_cache_mutex);
    naf_cache.reset();
    naf_cache_b1 = 0;
}

std::shared_ptr<const EdwardsNafPlan> edwards_prepare_naf(mpz_srcptr scalar, uint64_t b1,
                                                         int window, bool packed) {
    if (!b1) return std::make_shared<const EdwardsNafPlan>(scalar, window, packed);
    std::lock_guard<std::mutex> lock(naf_cache_mutex);
    if (naf_cache && naf_cache_b1 == b1 && naf_cache->window() == window &&
        (!packed || naf_cache->packed()))
        return naf_cache;
    naf_cache.reset();
    naf_cache_b1 = 0;
    auto plan = std::make_shared<const EdwardsNafPlan>(scalar, window, packed);
    if (plan->bytes() <= naf_cache_limit) {
        naf_cache_b1 = b1;
        naf_cache = plan;
    }
    return plan;
}

// ---------------------------------------------------------------------------
// Montgomery 域 Edwards 点运算 (mpn, 标量乘性能路径)
// ---------------------------------------------------------------------------
struct ed_point_mont { mont_t x, y, z, t; };
struct ed_affine_mont { mont_t x, y, dxy; };

static void ed_dbl_mont(ed_point_mont &r, const ed_point_mont &p, const mont_ctx_t *ctx,
                        bool extended = true) {
    mont_t A, B, C, E, F, G, H, t;
    mont_sqr(&A, &p.x, ctx);
    mont_sqr(&B, &p.y, ctx);
    mont_sqr(&C, &p.z, ctx);
    mont_add(&C, &C, &C, ctx);              // C = 2Z^2
    mont_add(&t, &p.x, &p.y, ctx);
    mont_sqr(&E, &t, ctx);
    mont_add(&G, &A, &B, ctx);              // G = A + B  (=D+B, a=1)
    mont_sub(&E, &E, &G, ctx);              // E = (X+Y)^2 - G
    mont_sub(&F, &G, &C, ctx);              // F = G - C
    mont_sub(&H, &A, &B, ctx);              // H = A - B  (=D-B)
    mont_mul(&r.x, &E, &F, ctx);
    mont_mul(&r.y, &G, &H, ctx);
    if (extended) mont_mul(&r.t, &E, &H, ctx);
    mont_mul(&r.z, &F, &G, ctx);
}

static void ed_add_mont(ed_point_mont &r, const ed_point_mont &p, const ed_point_mont &q,
                        const mont_t *d, const mont_ctx_t *ctx) {
    mont_t A, B, C, D, E, F, G, H, t;
    mont_mul(&A, &p.x, &q.x, ctx);
    mont_mul(&B, &p.y, &q.y, ctx);
    mont_mul(&C, &p.t, &q.t, ctx);
    mont_mul(&C, &C, d, ctx);               // C = d*T1*T2
    mont_mul(&D, &p.z, &q.z, ctx);
    mont_add(&t, &p.x, &p.y, ctx);
    mont_add(&E, &q.x, &q.y, ctx);
    mont_mul(&E, &t, &E, ctx);
    mont_sub(&E, &E, &A, ctx);
    mont_sub(&E, &E, &B, ctx);
    mont_sub(&F, &D, &C, ctx);
    mont_add(&G, &D, &C, ctx);
    mont_sub(&H, &B, &A, ctx);
    mont_mul(&r.x, &E, &F, ctx);
    mont_mul(&r.y, &G, &H, ctx);
    mont_mul(&r.t, &E, &H, ctx);
    mont_mul(&r.z, &F, &G, ctx);
}

static void ed_add_affine_mont(ed_point_mont &r, const ed_point_mont &p, const ed_affine_mont &q,
                               const mont_ctx_t *ctx, bool extended) {
    mont_t A, B, C, E, F, G, H, t;
    mont_mul(&A, &p.x, &q.x, ctx);
    mont_mul(&B, &p.y, &q.y, ctx);
    mont_mul(&C, &p.t, &q.dxy, ctx);
    mont_add(&t, &p.x, &p.y, ctx);
    mont_add(&E, &q.x, &q.y, ctx);
    mont_mul(&E, &t, &E, ctx);
    mont_sub(&E, &E, &A, ctx);
    mont_sub(&E, &E, &B, ctx);
    mont_sub(&F, &p.z, &C, ctx);
    mont_add(&G, &p.z, &C, ctx);
    mont_sub(&H, &B, &A, ctx);
    mont_mul(&r.x, &E, &F, ctx);
    mont_mul(&r.y, &G, &H, ctx);
    if (extended) mont_mul(&r.t, &E, &H, ctx);
    mont_mul(&r.z, &F, &G, ctx);
}

// 批量求逆 (mpz): iz[i] = z[i]^{-1} mod N, 一次 mpz_invert + O(n) 乘
static bool mpz_batch_invert(mpz_t *iz, mpz_t *z, size_t n, const mpz_t N,mpz_ptr factor) {
    if (n == 0) return true;
    ecm_edwards::Array prefix(n);
    mpz_set(prefix[0], z[0]);
    for (size_t i = 1; i < n; i++) { mpz_mul(prefix[i], prefix[i - 1], z[i]); mpz_mod(prefix[i], prefix[i], N); }
    mpz_t inv;
    mpz_init(inv);
    if(!mpz_invert(inv, prefix[n - 1], N)) {
        if(factor) {
            mpz_gcd(factor,prefix[n-1],N);
            if(mpz_cmp(factor,N)==0)for(size_t i=0;i<n;++i) {
                mpz_gcd(factor,z[i],N);
                if(mpz_cmp_ui(factor,1)>0 && mpz_cmp(factor,N)<0)break;
            }
        }
        mpz_clear(inv);
        return false;
    }
    for (size_t i = n; i-- > 0;) {
        if (i > 0) {
            mpz_mul(iz[i], inv, prefix[i - 1]); mpz_mod(iz[i], iz[i], N);
            mpz_mul(inv, inv, z[i]); mpz_mod(inv, inv, N);
        } else {
            mpz_set(iz[i], inv);
        }
    }
    mpz_clear(inv);
    return true;
}

// 归一化字典到仿射 (Z=1): 用 mpz 做那 1 次逆, 其余 mont 运算
static bool ed_to_affine_batch_mont(ed_affine_mont *aff, ed_point_mont *pts, size_t n,
                                    const mont_t *d, const mont_ctx_t *ctx,mpz_ptr factor) {
    if (n == 0) return true;
    ecm_edwards::Array z(n), iz(n);
    for (size_t i = 0; i < n; i++) mont_from(z[i], &pts[i].z, ctx);
    if (!mpz_batch_invert(iz.data(), z.data(), n, ctx->Nz, factor))
        return false;

    mont_t izm, xy;
    for (size_t i = 0; i < n; i++) {
        mont_to(&izm, iz[i], ctx);               // iz[i] 进 Montgomery 域
        mont_mul(&aff[i].x, &pts[i].x, &izm, ctx);
        mont_mul(&aff[i].y, &pts[i].y, &izm, ctx);
        mont_mul(&xy, &aff[i].x, &aff[i].y, ctx);
        mont_mul(&aff[i].dxy, &xy, d, ctx);
    }
    return true;
}

// 分块 Montgomery NAF 标量乘 (支持 checkpoint/resume).
// Returns 1=complete, 0=stopped, 2=proper dictionary factor, -1=invalid inverse.
static int ed_mul_chunked(ed_point &r, const mpz_t k, const ed_point &P, const mpz_t d,
                           const mpz_t N, uint32_t chunk_bits,
                           const edwards_checkpoint_t *resume,
                           edwards_progress_fn progress, void *pctx,
                           edwards_checkpoint_t *cur, mpz_ptr factor = nullptr,
                           const EdwardsNafPlan *naf = nullptr, int window = 0, bool replay = false) {
    const int w = window ? window : g_edwards_naf_w;
    if (w < 2 || w > std::numeric_limits<int>::digits - 1 || (naf && naf->window() != w))
        return -1;
    mont_ctx_t mc;
    if (replay || mont_init(&mc, N) != 0) {
        // Wide scalar or an unusable affine dictionary: replay without inversions.
        ed_point acc, base;
        ed_init(acc); ed_init(base);
        mpz_set_ui(acc.x, 0); mpz_set_ui(acc.y, 1); mpz_set_ui(acc.z, 1); mpz_set_ui(acc.t, 0);
        mpz_set(base.x, P.x); mpz_set(base.y, P.y); mpz_set(base.z, P.z); mpz_set(base.t, P.t);
        size_t bits = mpz_sizeinbase(k, 2);
        for (size_t i = 0; i < bits; ++i) {
            if (mpz_tstbit(k, i)) ed_add(acc, acc, base, d, N);
            ed_dbl(base, base, N);
        }
        mpz_set(r.x, acc.x); mpz_set(r.y, acc.y); mpz_set(r.z, acc.z); mpz_set(r.t, acc.t);
        ed_clear(acc); ed_clear(base);
        return true;
    }

    const size_t m = (size_t)1 << (w - 2);

    ed_point_mont Pm;
    mont_t dm;
    mont_to(&Pm.x, P.x, &mc);
    mont_to(&Pm.y, P.y, &mc);
    mont_to(&Pm.z, P.z, &mc);
    mont_to(&Pm.t, P.t, &mc);
    mont_to(&dm, d, &mc);

    std::vector<ed_point_mont> dict(m);
    mont_set(&dict[0].x, &Pm.x, &mc); mont_set(&dict[0].y, &Pm.y, &mc);
    mont_set(&dict[0].z, &Pm.z, &mc); mont_set(&dict[0].t, &Pm.t, &mc);
    ed_point_mont dblP, curpt;
    ed_dbl_mont(dblP, Pm, &mc);
    mont_set(&curpt.x, &Pm.x, &mc); mont_set(&curpt.y, &Pm.y, &mc);
    mont_set(&curpt.z, &Pm.z, &mc); mont_set(&curpt.t, &Pm.t, &mc);
    for (size_t j = 1; j < m; j++) {
        ed_add_mont(curpt, curpt, dblP, &dm, &mc);
        mont_set(&dict[j].x, &curpt.x, &mc); mont_set(&dict[j].y, &curpt.y, &mc);
        mont_set(&dict[j].z, &curpt.z, &mc); mont_set(&dict[j].t, &curpt.t, &mc);
    }

    std::vector<ed_affine_mont> aff(m);
    if(!ed_to_affine_batch_mont(aff.data(), dict.data(), m, &dm, &mc,factor)) {
        const bool hit=factor && mpz_cmp_ui(factor,1)>0 && mpz_cmp(factor,N)<0;
        mont_clear(&mc);return hit?2:-1;
    }

    std::optional<EdwardsNafPlan> owned_naf;
    if (!naf) {
        owned_naf.emplace(k, w);
        naf = &*owned_naf;
    }
    const auto& digits = *naf;
    const size_t total = digits.size();

    // 累加点初始化: 恒等点 或 resume 点
    ed_point_mont Rm;
    size_t done = 0;
    if (resume && resume->bitnum > 0) {
        mont_to(&Rm.x, resume->Rx, &mc);
        mont_to(&Rm.y, resume->Ry, &mc);
        mont_to(&Rm.z, resume->Rz, &mc);
        // T = X*Y/Z (仅 resume 时 1 次逆)
        mpz_t Zinv;
        mpz_init(Zinv);
        if(!mpz_invert(Zinv, resume->Rz, mc.Nz)) {
            if(factor)mpz_gcd(factor,resume->Rz,N);
            const bool hit=factor && mpz_cmp_ui(factor,1)>0 && mpz_cmp(factor,N)<0;
            mpz_clear(Zinv);mont_clear(&mc);return hit?2:-1;
        }
        mont_t zinvm, xy;
        mont_to(&zinvm, Zinv, &mc);
        mont_mul(&xy, &Rm.x, &Rm.y, &mc);
        mont_mul(&Rm.t, &xy, &zinvm, &mc);
        mpz_clear(Zinv);
        done = resume->bitnum;
    } else {
        mont_set_ui(&Rm.x, 0, &mc);
        mont_set_ui(&Rm.y, 1, &mc);
        mont_set_ui(&Rm.z, 1, &mc);
        mont_set_ui(&Rm.t, 0, &mc);
    }

    // 主循环 (分块; done 从 MSB 已处理位数)
    ed_affine_mont neg;
    bool aborted = false;
    const char* timing = std::getenv("ECM_EDWARDS_NAF_TIMING");
    const bool measure_loop = timing && std::strcmp(timing, "1") == 0;
    using Clock = std::chrono::steady_clock;
    const auto loop_start = measure_loop ? Clock::now() : Clock::time_point{};
    while (done < total) {
        size_t chunk_end = total;
        if (chunk_bits != 0 && done + chunk_bits < total) chunk_end = done + chunk_bits;
        for (; done < chunk_end; done++) {
            const int dgt = digits[total - 1 - done];
            // The next doubling and checkpoint only read X/Y/Z. The caller
            // also gets T when the scalar multiplication finishes.
            const bool last = done + 1 == total;
            ed_dbl_mont(Rm, Rm, &mc, dgt != 0 || last);
            if (dgt != 0) {
                const int a = dgt > 0 ? dgt : -dgt;
                const size_t idx = (size_t)(a - 1) / 2;
                if (dgt > 0) {
                    ed_add_affine_mont(Rm, Rm, aff[idx], &mc, last);
                } else {
                    mont_neg(&neg.x, &aff[idx].x, &mc);
                    mont_set(&neg.y, &aff[idx].y, &mc);
                    mont_neg(&neg.dxy, &aff[idx].dxy, &mc);
                    ed_add_affine_mont(Rm, Rm, neg, &mc, last);
                }
            }
        }
        if (done < total && progress && cur) {
            mont_from(cur->Rx, &Rm.x, &mc);
            mont_from(cur->Ry, &Rm.y, &mc);
            mont_from(cur->Rz, &Rm.z, &mc);
            cur->bitnum = (uint32_t)done;
            if (!progress(pctx, cur)) { aborted = true; break; }
        }
    }
    if (measure_loop && !aborted) {
        const double seconds = std::chrono::duration<double>(Clock::now() - loop_start).count();
        std::fprintf(stderr, "[naf-window] cpu_loop_seconds=%.9f\n", seconds);
    }

    if (!aborted) {
        mont_from(r.x, &Rm.x, &mc);
        mont_from(r.y, &Rm.y, &mc);
        mont_from(r.z, &Rm.z, &mc);
        mont_from(r.t, &Rm.t, &mc);
    }

    mont_clear(&mc);
    return !aborted;
}

// ---------------------------------------------------------------------------
// 公共入口: 单条 Edwards stage-1 曲线 (分块可恢复)
// ---------------------------------------------------------------------------
void edwards_atkin_morain(mpz_t d, mpz_t Px, mpz_t Py, uint64_t sigma, const mpz_t N) {
    ecm_edwards::Integer x,y,a24,factor;
    if(ecm_edwards::construct(d,x.v,y.v,a24.v,factor.v,sigma,N)!=ecm_edwards::Setup::Ready) {
        mpz_set_ui(d,0);mpz_set_ui(x.v,0);mpz_set_ui(y.v,0);
    }
    if(Px)mpz_set(Px,x.v);if(Py)mpz_set(Py,y.v);
}
int edwards_get_naf_w(void) { return g_edwards_naf_w; }

void edwards_checkpoint_init(edwards_checkpoint_t *c) {
    c->bitnum = 0;
    mpz_inits(c->Rx, c->Ry, c->Rz, NULL);
}
void edwards_checkpoint_clear(edwards_checkpoint_t *c) {
    mpz_clears(c->Rx, c->Ry, c->Rz, NULL);
}

int edwards_stage1_curve_progress(mpz_t factor, mpz_t Qx, mpz_t Qz,
                                  const mpz_t N, uint64_t sigma, const mpz_t s,
                                  uint32_t chunk_bits,
                                  const edwards_checkpoint_t *resume,
                                  edwards_progress_fn progress, void *ctx,
                                  const EdwardsNafPlan *naf, int window,
                                  const ecm_edwards::CurveSeed* seed, EdwardsNafEngine* engine) {
    if (engine && (!seed || !naf || !factor)) return -1;
    mpz_t d, g;
    mpz_inits(d, g, NULL);
    ed_point P, R;
    ed_init(P); ed_init(R);

    ecm_edwards::Integer a24,setup_factor;
    const auto setup = seed ? seed->status :
        ecm_edwards::construct(d,P.x,P.y,a24.v,setup_factor.v,sigma,N);
    if (seed) {
        mpz_set(d, seed->d.v);
        mpz_set(P.x, seed->x.v);
        mpz_set(P.y, seed->y.v);
        mpz_set(setup_factor.v, seed->factor.v);
    }
    if(setup!=ecm_edwards::Setup::Ready) {
        const bool hit=setup==ecm_edwards::Setup::Factor;
        const bool degenerate=ecm_edwards::construction_is_degenerate(setup,setup_factor.v,N);
        if(hit){if(factor)mpz_set(factor,setup_factor.v);if(Qx)mpz_set(Qx,setup_factor.v);if(Qz)mpz_set_ui(Qz,1);}
        ed_clear(P);ed_clear(R);mpz_clears(d,g,NULL);
        return hit ? 1 : degenerate ? edwards_curve_degenerate : -1;
    }
    mpz_set_ui(P.z,1);mod_mul(P.t,P.x,P.y,N);

    edwards_checkpoint_t cur;
    edwards_checkpoint_init(&cur);
    using Result = EdwardsNafEngine::Result;
    const auto status = engine ? engine->multiply(R.x, R.y, R.z, factor, N, *seed, *naf, chunk_bits,
                                                 resume, cur, progress, ctx) : Result::Replay;
    const int completed = status == Result::Replay
        ? ed_mul_chunked(R, s, P, d, N, chunk_bits, resume, progress, ctx, &cur, factor, naf, window,
                         engine != nullptr)
        : static_cast<int>(status);
    edwards_checkpoint_clear(&cur);

    if (completed!=1) {
        if(completed==2){if(Qx)mpz_set(Qx,factor);if(Qz)mpz_set_ui(Qz,1);}
        ed_clear(P); ed_clear(R);
        mpz_clears(d, g, NULL);
        return completed==2?1:(completed==0?2:-1);
    }

    // ed_to_Montgomery: Qx = z + y, Qz = z - y  (对齐 Prime95 ed_to_Montgomery)
    mpz_t zq, zz;
    mpz_inits(zq, zz, NULL);
    mpz_add(zq, R.z, R.y); if (mpz_cmp(zq, N) >= 0) mpz_sub(zq, zq, N);
    mpz_sub(zz, R.z, R.y); if (mpz_sgn(zz) < 0) mpz_add(zz, zz, N);
    if (Qx) mpz_set(Qx, zq);
    if (Qz) mpz_set(Qz, zz);

    // 因子判定: gcd(Qz, N)
    mpz_gcd(g, zz, N);
    int rc = 0;
    if (mpz_cmp_ui(g, 1) > 0 && mpz_cmp(g, N) < 0) {
        if (factor) mpz_set(factor, g);
        rc = 1;
    } else if (mpz_cmp(g, N) == 0) {
        rc = 0;
    }

    mpz_clears(zq, zz, g, NULL);
    ed_clear(P); ed_clear(R);
    mpz_clear(d);
    return rc;
}

int edwards_stage1_curve(mpz_t factor, mpz_t Qx, mpz_t Qz,
                         const mpz_t N, uint64_t sigma, const mpz_t s) {
    const auto rc = edwards_stage1_curve_progress(factor, Qx, Qz, N, sigma, s,
                                                  0, nullptr, nullptr, nullptr);
    return rc == edwards_curve_degenerate ? -1 : rc;
}

// ---------------------------------------------------------------------------
// 批处理 SIMD (AVX512-IFMA) 是否可用。必须在**基线 TU** 里做 CPUID 探测：
// simd_*.cpp 是用 /arch:AVX512 编的，在它内部执行任何代码（哪怕只探测）都可能
// 让编译器在探测前就发出 AVX512 指令。
#if defined(_MSC_VER)
#include <intrin.h>
int edwards_simd_available(void) {
    int regs[4] = {0,0,0,0};
    __cpuid(regs, 0);
    if (regs[0] < 7) return 0;
    __cpuidex(regs, 1, 0);
    const int osxsave = (regs[2] >> 27) & 1;      // OSXSAVE
    const int avx     = (regs[2] >> 28) & 1;      // AVX
    if (!osxsave || !avx) return 0;
    const unsigned long long xcr0 = _xgetbv(0);
    // 需要 opmask(5) + ZMM_Hi256(6) + Hi16_ZMM(7) 才能安全用 zmm
    if ((xcr0 & 0xE6ULL) != 0xE6ULL) return 0;
    __cpuidex(regs, 7, 0);
    const int f  = (regs[1] >> 16) & 1;           // AVX512F
    const int dq = (regs[1] >> 17) & 1;           // AVX512DQ (movepi64_mask 要它)
    const int ifma = (regs[1] >> 21) & 1;         // AVX512_IFMA
    return (f && dq && ifma) ? 1 : 0;
}
#else
int edwards_simd_available(void) {
#if defined(__AVX512F__) && defined(__AVX512IFMA__) && defined(__AVX512DQ__)
    return 1;   // 这个 TU 若用 -mavx512* 编过，则整机假定支持
#else
    return 0;
#endif
}
#endif
