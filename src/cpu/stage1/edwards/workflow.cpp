#include "common/stage1/cached_scalar.h"
#include "cpu/stage1/cpu_runtime.h"
#include "platform/cpu_affinity.h"
#include "common/stage1/execution.h"
#include "common/stage1/execution_details.h"
#include "ecm/stage1/bounds.h"
#include "ecm/stage1/progress.h"
#include "common/stage1/sigma.h"
#include "common/stage1/libecm_compat.h"
#include "common/curve/edwards.h"
#include "cpu/arithmetic/scalar/modular_mpn_limits.h"
#include "ecm/platform/logging.h"
#include "../../../io/stage1_checkpoint.h"
#include "io/stage1_records.h"
#include "ecm_edwards_cpu.h"
#include "../../gwnum/gwnum_curve.h"
#include "../../gwnum/stage1_profile.h"
#include "ibdwt_edwards.h"
#include "simd_edwards.h"
#include "../../../common/stage1/edwards/memory.h"
#include "../../../common/curve/edwards_init.h"
#include "../../../common/stage1/edwards/background_preparation.h"
#include "../../../io/files.h"
#include "../../../io/prime95_save.h"
#include "ecm/io/save.h"
#include "common/tune/cpu_stage1_runtime.h"
#include "cpu_info.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <future>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ecm_cpu_stage1 {
using ecm_stage1::ComputationResult;
using ecm_stage1::prepare_cached_scalar;
using ecm_stage1::CurveKind;
using ecm_stage1::CurveOutcome;
using ecm_io::ensure_dir;
using ecm_stage1::ExecutionOptions;
using ecm_stage1::CurveSigmas;
using ecm_stage1::stage1_now_ms;
using ecm_stage1::validate_stage1_factor;

static constexpr int edwards_worker_memory_error = -3;

static void skip_edwards_degenerate(CurveOutcome& out, uint32_t lane, uint64_t sigma) {
    out.sigma = sigma;
    out.kind = CurveKind::Degenerate;
    mpz_set_ui(out.value, 0);
    ecm_ts_fprintf(stdout, "CPU Edwards skipped degenerate construction: curve=%u sigma=%llu gcd=N\n",
                   lane, static_cast<unsigned long long>(sigma));
}

// Classify the computed value directly. Text exists only at checkpoint/final-save encoding.
static bool classify_edwards_outcome(CurveOutcome& out, mpz_srcptr n, uint64_t sigma, mpz_srcptr qx,
                                     mpz_srcptr qz, mpz_srcptr factor, bool hit) {
    ecm_edwards::Integer g, inv;
    out.sigma = sigma;
    if (hit) {
        if (!validate_stage1_factor(n, factor))
            return false;
        out.kind = CurveKind::Factor;
        mpz_set(out.value, factor);
        if (qx && qz && mpz_divisible_p(qz, factor))
            out.save_factor_endpoint(n, qx, qz);
    } else {
        mpz_gcd(g.v, qz, n);
        if (mpz_cmp(g.v, n) == 0) {
            ecm_ts_fprintf(stdout, "Edwards identity: sigma=%llu gcd(Qz,N)=N, no Stage2 point\n",
                           static_cast<unsigned long long>(sigma));
            out.kind = CurveKind::CompletedWithoutPoint;
            mpz_set_ui(out.value, 0);
            return true;
        }
        if (mpz_cmp_ui(g.v, 1) != 0 || !mpz_invert(inv.v, qz, n))
            return false;
        mpz_mul(out.value, qx, inv.v);
        mpz_mod(out.value, out.value, n);
        out.kind = CurveKind::Stage2Point;
    }
    return true;
}

// Local Stage1 text-save publication and batch checkpoint records.

// 创建目录 (已存在视为成功).

// 自我 checkpoint 上下文 + 进度回调 (写 STAGE1 存档)
struct EdwardsCheckpointCtx {
    BatchProgress batch;
    size_t total_steps = 0;
    uint32_t curve = 0;
    ecm_stage1_checkpoint::Context* checkpoint;
    const ExecutionOptions* opt;
    uint64_t sigma;
    uint64_t B1, B2;
    std::string save_path;
    long long interval_ms;
    long long last_ms;
    mpz_srcptr N;
    mpz_srcptr s;
    int window;
    const ecm_edwards::CurveSeed* seed = nullptr;
    bool write_failed = false;
};

static int edwards_checkpoint_progress(void* ctx, const edwards_checkpoint_t* cur) {
    EdwardsCheckpointCtx* c = (EdwardsCheckpointCtx*)ctx;
    auto& checkpoint = *c->checkpoint;
    const long long now = stage1_now_ms();
    if (c->save_path.empty())
        return ecm_stage1_stop_requested() ? 0 : 1;
    const bool due = c->interval_ms > 0 && (now - c->last_ms >= c->interval_ms);
    if (!due && !ecm_stage1_stop_requested())
        return 1; // 继续

    mpz_t d, Px, Py;
    mpz_inits(d, Px, Py, NULL);
    mpz_set(d, c->seed->d.v);
    mpz_set(Px, c->seed->x.v);
    mpz_set(Py, c->seed->y.v);

    ecm_save_common cm;
    cm.k = c->opt->identity.handoff_k;
    cm.b = c->opt->identity.handoff_b;
    cm.n = c->opt->identity.handoff_n;
    cm.c = c->opt->identity.handoff_c;
    cm.curve = 1;
    cm.B1 = c->B1;
    cm.B2 = c->B2;
    cm.sigma = c->sigma;
    const uint32_t expbuf = (uint32_t)mpz_sizeinbase(c->s, 2);
    const uint32_t dict_size = (uint32_t)1u << (c->window - 2);
    const bool written =
        ecm_edwards_write_stage1(checkpoint, c->save_path, cm, 2, expbuf, cur->bitnum, dict_size,
                                 Px, Py, cur->Rx, cur->Ry, cur->Rz);
    c->last_ms = now;
    mpz_clears(d, Px, Py, NULL);
    if (!written) {
        c->write_failed = true;
        std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
        ecm_ts_fprintf(stderr, "ERROR: cannot write stage-1 checkpoint %s\n", c->save_path.c_str());
        return 0;
    }

    if (ecm_stage1_stop_requested()) {
        std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
        ecm_ts_fprintf(stdout, "checkpoint written (stop): %s @ bitnum=%u\n", c->save_path.c_str(),
                       cur->bitnum);
        return 0; // 中止
    }
    return 1; // 继续
}

// ---------------------------------------------------------------------------
// 单条曲线的 stage-1 执行 (顺序/并行共用)
// ---------------------------------------------------------------------------
//
// 线程安全约定: N 与 s 只读共享 (GMP 允许同一 mpz_t 的并发只读访问);
// 各曲线独立写 factor_out 和 Qx、Qz，检查点由管理器合并提交。
// 返回: 1=因子, 0=无因子, -1=错误, 2=被 SIGINT 中止(已写 checkpoint).
/* 已完成曲线数 (文件作用域, 让"曲线内"的进度回调也能读到) */

/* 定义在后面 (需要 g_stage1_bar / report_progress), 这里先声明给调用点用 */
static int edwards_checkpoint_progress_bar(void* ctx, const edwards_checkpoint_t* cur);

// Write RES1 and accept legacy DONE_V1 during recovery.
static bool edwards_completed_read(ecm_stage1_checkpoint::Context& checkpoint, uint32_t curve,
                                   uint64_t sigma, mpz_srcptr n, uint64_t b1, mpz_ptr factor,
                                   int& rc, CurveOutcome& outcome) {
    std::string bytes;
    if (!checkpoint.read_blob(ecm_stage1_curve_record(curve), bytes))
        return false;
    namespace codec = ecm_stage1_checkpoint::record;
    if (std::string_view(bytes).substr(0, 4) == codec::done) {
        try {
            const auto kind = codec::result(bytes, n, outcome.value, &outcome.endpoint.x, &outcome.endpoint.z);
            outcome.sigma = sigma;
            rc = 0;
            switch (kind) {
            case codec::Result::Point: outcome.kind = CurveKind::Stage2Point; break;
            case codec::Result::Identity: outcome.kind = CurveKind::CompletedWithoutPoint; break;
            case codec::Result::Factor:
                outcome.kind = CurveKind::Factor;
                mpz_set(factor, outcome.value);
                rc = 1;
                break;
            case codec::Result::Degenerate: {
                ecm_edwards::Integer d, x, y, a24, gcd;
                const auto setup = ecm_edwards::construct(d.v, x.v, y.v, a24.v, gcd.v, sigma, n);
                if (!ecm_edwards::construction_is_degenerate(setup, gcd.v, n)) return false;
                outcome.kind = CurveKind::Degenerate;
                rc = edwards_curve_degenerate;
                break;
            }
            }
            return true;
        } catch (const std::runtime_error&) { return false; }
    }
    std::istringstream in(bytes);
    std::string tag, value, extra, line;
    uint64_t saved_sigma;
    if (!(in >> tag) || tag != "ECM_EDWARDS_DONE_V1" ||
        !(in >> saved_sigma >> rc >> value >> std::quoted(line)) || (in >> extra) ||
        saved_sigma != sigma || (rc != 0 && rc != 1 && rc != edwards_curve_degenerate) ||
        mpz_set_str(factor, value.c_str(), 16))
        return false;
    try {
        outcome.sigma = sigma;
        if (rc == edwards_curve_degenerate) {
            if (!line.empty() || mpz_sgn(factor))
                return false;
            ecm_edwards::Integer d, x, y, a24, gcd;
            const auto setup = ecm_edwards::construct(d.v, x.v, y.v, a24.v, gcd.v, sigma, n);
            if (!ecm_edwards::construction_is_degenerate(setup, gcd.v, n))
                return false;
            skip_edwards_degenerate(outcome, curve, sigma);
            rc = 0;
            return true;
        }
        if (line.empty()) {
            if (rc != 0)
                return false;
            outcome.kind = CurveKind::CompletedWithoutPoint;
            mpz_set_ui(outcome.value, 0);
            return true;
        }
        const auto saved = ecm_edwards::parse_saved_curve(line);
        if (saved.n != ecm_edwards::hex(n) || saved.sigma != sigma || saved.b1 != b1 ||
            saved.factor != (rc == 1) || mpz_set_str(outcome.value, saved.x.c_str(), 16))
            return false;
        if (rc == 1 && mpz_cmp(outcome.value, factor))
            return false;
        outcome.kind = rc ? CurveKind::Factor : CurveKind::Stage2Point;
        if (saved.identity) outcome.kind = CurveKind::CompletedWithoutPoint;
        outcome.endpoint = saved.endpoint;
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

static bool edwards_completed_write(ecm_stage1_checkpoint::Context& checkpoint, uint32_t curve,
                                    const CurveOutcome& outcome) {
    namespace codec = ecm_stage1_checkpoint::record;
    codec::Result kind;
    switch (outcome.kind) {
    case CurveKind::Stage2Point: kind = codec::Result::Point; break;
    case CurveKind::Factor: kind = codec::Result::Factor; break;
    case CurveKind::CompletedWithoutPoint: kind = codec::Result::Identity; break;
    case CurveKind::Degenerate: kind = codec::Result::Degenerate; break;
    default: return false;
    }
    return checkpoint.write_curve(curve, codec::result(kind, outcome.value, outcome.endpoint.x, outcome.endpoint.z));
}

static int edwards_run_one_curve(ecm_stage1_checkpoint::Context& checkpoint, mpz_srcptr N,
                                 mpz_srcptr s, const ExecutionOptions& opt, double B1, double B2,
                                 uint32_t idx, uint64_t sigma, uint32_t curves, mpz_t factor_out,
                                 const std::string& ckpt_path, CurveOutcome& outcome,
                                 const EdwardsNafPlan* naf, int window, GwnumEdwards* engine = nullptr) {
    mpz_t Qx, Qz;
    mpz_inits(Qx, Qz, NULL);

    int rc;
    if (!ckpt_path.empty() &&
        edwards_completed_read(checkpoint, idx, sigma, N, uint64_t(B1), factor_out, rc, outcome)) {
        complete_progress(idx, 1, true);
        mpz_clears(Qx, Qz, NULL);
        return rc;
    }
    {
        ecm_edwards::CurveSeed seed;
        auto preparation = ecm_edwards::background_preparation(opt.execution.curve_prefetch, [&] {
            if (engine) return engine->prepare(seed, N, sigma);
            ecm_edwards::GwnumInitialization gwnum(N, ecm_edwards::mersenne_exponent(N));
            seed.prepare(N, sigma, gwnum);
        });
        EdwardsCheckpointCtx ck;
        ck.curve = idx;
        ck.total_steps = naf ? naf->size() : mpz_sizeinbase(s, 2);
        ck.opt = &opt;
        ck.checkpoint = &checkpoint;
        ck.sigma = sigma;
        ck.B1 = (uint64_t)B1;
        ck.B2 = (uint64_t)B2;
        ck.save_path = ckpt_path;
        ck.interval_ms = (long long)opt.persistence.ckpt_ms;
        ck.last_ms = stage1_now_ms();
        ck.N = N;
        ck.s = s;
        ck.window = window;
        ck.seed = &seed;

        // 检测并恢复 STAGE1 checkpoint
        edwards_checkpoint_t resume;
        edwards_checkpoint_init(&resume);
        {
            ecm_save_common rcm;
            uint64_t rsp;
            uint32_t rebs, rbn, rds;
            mpz_t rdx, rdy, rex, rey, rez;
            mpz_inits(rdx, rdy, rex, rey, rez, NULL);
            if (ecm_edwards_read_stage1(checkpoint, ckpt_path, rcm, &rsp, &rebs, &rbn, &rds, rdx,
                                        rdy, rex, rey, rez)) {
                if (naf && rcm.sigma == sigma && rcm.B1 == (uint64_t)B1 && rbn > 0 &&
                    rds == (1u << (window - 2)) && rebs == mpz_sizeinbase(s, 2) &&
                    rbn < naf->size()) {
                    resume.bitnum = rbn;
                    restore_progress(idx, 1, double(rbn) / ck.total_steps);
                    mpz_set(resume.Rx, rex);
                    mpz_set(resume.Ry, rey);
                    mpz_set(resume.Rz, rez);
                    std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
                    ecm_ts_fprintf(stdout, "curve %u: resume STAGE1 checkpoint @ bitnum=%u\n",
                                   idx + 1, rbn);
                }
            }
            mpz_clears(rdx, rdy, rex, rey, rez, NULL);
        }

        // FFT blocks amortize the binary conversions at progress boundaries.
        const auto chunk_bits = edwards_chunk_bits(mpz_sizeinbase(s, 2), mpz_sizeinbase(N, 2), engine != nullptr);
        preparation.get();
        rc = edwards_stage1_curve_progress(factor_out, Qx, Qz, N, sigma, s, chunk_bits,
                                           resume.bitnum > 0 ? &resume : nullptr,
                                           edwards_checkpoint_progress_bar, &ck, naf, window, &seed, engine);
        edwards_checkpoint_clear(&resume);

        if (rc == 2) {
            mpz_clears(Qx, Qz, NULL);
            return ck.write_failed ? ECM_ERROR : 2;
        }
    }

    // Capture the canonical text-save record and retain the completed result.
    if (rc == 0 || rc == 1) {
        if (!classify_edwards_outcome(outcome, N, sigma, Qx, Qz, factor_out, rc == 1))
            rc = ECM_ERROR;
    } else if (rc == edwards_curve_degenerate) {
        skip_edwards_degenerate(outcome, idx, sigma);
        rc = 0;
    }
    if (rc >= 0 && !ckpt_path.empty() &&
        !edwards_completed_write(checkpoint, idx, outcome))
        rc = ECM_ERROR;
    mpz_clears(Qx, Qz, NULL);
    return rc;
}

// ---------------------------------------------------------------------------
// 多曲线并行 (每线程一条曲线, 动态取号)
// ---------------------------------------------------------------------------

struct EdwardsWorkerCtx {
    ecm_stage1_checkpoint::Context* checkpoint;
    mpz_srcptr N;
    mpz_srcptr s;
    const EdwardsNafPlan* naf;
    int window;
    const ExecutionOptions* opt;
    double B1, B2;
    uint32_t curves;
    const uint64_t* sigmas;
    const std::string* ckpt_paths;
    mpz_t* factors;
    int* array_found;
    CurveOutcome* outcomes;
    std::atomic<uint32_t>* next;
    std::atomic<int>* aborted;
    /* SIMD 批量 (IFMA 8 曲线/批 或 IBDWT 4/8 曲线/批) 相关 */
    bool use_simd = false;
    bool use_ibdwt = false;
    bool wide_ifma = false;
    uint32_t ibdwt_exponent = 0;
    uint32_t ibdwt_lanes = 0;
    const GwnumTarget* gw_target = nullptr;
};

// ---------------------------------------------------------------------------
// SIMD 批量 stage-1 (8 曲线/批, AVX512-IFMA)
//
// 每批构造独立字典，逐 lane 生成统一文本记录，整个任务发布后清理检查点。
// SIMD 进度回调写入各 lane 检查点；同批位号一致时可恢复。
// 构造或字典逆元异常时逐曲线检查因子，不能继续使用失效的仿射字典。
// ---------------------------------------------------------------------------

/* ---------------------------------------------------------------------------
 * stage-1 进度条 (照 opencl_ecm_stage1.cpp 的 CUDA host 写法)
 *
 * 按原曲线编号累计每个活动批次的进度，排除填充和无效通道。
 * 更新点都在 g_stage1_out_mutex 保护下, 避免多条 worker 线程同时动光标。
 * ------------------------------------------------------------------------- */

struct EdSimdProg {
    BatchProgress batch;
    ecm_stage1_checkpoint::Context* checkpoint;
    const ecm_edwards::CurveSeed* seeds;
    uint32_t batch_first, batch_count;
    size_t s_bits;
    long long t0_ms;
    const ExecutionOptions* opt;
    double B1, B2;
    const uint64_t* sigmas;
    const ifma_ctx_t* mc;
    int window;
    long long last_ms;
    long long interval_ms;
    std::array<bool, IFMA_LANES> inactive{};
    bool write_failed = false;
};

static int edwards_simd_progress(void* p, size_t bits_done, size_t bits_total, const uint64_t* Rx,
                                 const uint64_t* Ry, const uint64_t* Rz) {
    EdSimdProg* pr = (EdSimdProg*)p;
    auto& checkpoint = *pr->checkpoint;
    const ifma_ctx_t* mc = pr->mc;

    /* --- checkpoint (与标量路径同一套写入器/路径/字段) --- */
    const long long now = stage1_now_ms();
    const bool due = !pr->opt->persistence.tmp_dir.empty() &&
                     ((pr->interval_ms > 0 && now - pr->last_ms >= pr->interval_ms) ||
                      ecm_stage1_stop_requested());
    if (due && bits_done > 0) {
        if (mc) {
            mpz_t d, Px, Py, rx, ry, rz;
            mpz_inits(d, Px, Py, rx, ry, rz, NULL);
            size_t written = 0;
            for (uint32_t k = 0; k < pr->batch_count; k++) {
                if (pr->inactive[k])
                    continue;
                const uint32_t i = pr->batch_first + k;
                const std::string path = ecm_stage1_curve_record(i);
                ecm_save_common cm;
                cm.k = pr->opt->identity.handoff_k;
                cm.b = pr->opt->identity.handoff_b;
                cm.n = pr->opt->identity.handoff_n;
                cm.c = pr->opt->identity.handoff_c;
                cm.curve = 1;
                cm.B1 = (uint64_t)pr->B1;
                cm.B2 = (uint64_t)pr->B2;
                cm.sigma = pr->sigmas[i];
                mpz_set(Px, pr->seeds[k].x.v);
                mpz_set(Py, pr->seeds[k].y.v);
                ifma_to_mpz_lane(rx, Rx, k, mc);
                ifma_to_mpz_lane(ry, Ry, k, mc);
                ifma_to_mpz_lane(rz, Rz, k, mc);
                const uint32_t expbuf = (uint32_t)pr->s_bits;
                const uint32_t dict_size = (uint32_t)1u << (pr->window - 2);
                if (ecm_edwards_write_stage1(checkpoint, path, cm, 2, expbuf, (uint32_t)bits_done,
                                             dict_size, Px, Py, rx, ry, rz)) {
                    written++;
                } else {
                    pr->write_failed = true;
                    std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
                    ecm_ts_fprintf(stderr, "ERROR: cannot write stage-1 checkpoint %s\n",
                                   path.c_str());
                }
            }
            pr->last_ms = now;
            mpz_clears(d, Px, Py, rx, ry, rz, NULL);
            if (written && (ecm_stage1_stop_requested() || getenv("ED_SOA_DEBUG"))) {
                std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
                ecm_ts_fprintf(stdout,
                               "checkpoint written (simd batch %u): %zu lane(s) @ bitnum=%zu\n",
                               pr->batch_first, written, bits_done);
            }
        }
    }

    /* --- 进度条 --- */
    {
        const double frac = (bits_total > 0) ? (double)bits_done / (double)bits_total : 0.0;
        std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
        if (bits_total) pr->batch.sample(frac, pr->batch_first, pr->batch_count, pr->inactive.data());
        report_progress();
    }

    return (ecm_stage1_stop_requested() || pr->write_failed) ? 1 : 0;
}

static int edwards_ibdwt_progress(void* p, size_t bits_done, size_t bits_total, const mpz_t* Rx,
                                  const mpz_t* Ry, const mpz_t* Rz) {
    EdSimdProg* pr = (EdSimdProg*)p;
    auto& checkpoint = *pr->checkpoint;

    const long long now = stage1_now_ms();
    const bool due = !pr->opt->persistence.tmp_dir.empty() &&
                     ((pr->interval_ms > 0 && now - pr->last_ms >= pr->interval_ms) ||
                      ecm_stage1_stop_requested());
    if (due && bits_done > 0) {
        mpz_t Px, Py;
        mpz_inits(Px, Py, NULL);
        size_t written = 0;
        for (uint32_t k = 0; k < pr->batch_count; k++) {
            if (pr->inactive[k])
                continue;
            const uint32_t i = pr->batch_first + k;
            const std::string path = ecm_stage1_curve_record(i);
            ecm_save_common cm;
            cm.k = pr->opt->identity.handoff_k;
            cm.b = pr->opt->identity.handoff_b;
            cm.n = pr->opt->identity.handoff_n;
            cm.c = pr->opt->identity.handoff_c;
            cm.curve = 1;
            cm.B1 = (uint64_t)pr->B1;
            cm.B2 = (uint64_t)pr->B2;
            cm.sigma = pr->sigmas[i];
            mpz_set(Px, pr->seeds[k].x.v);
            mpz_set(Py, pr->seeds[k].y.v);
            const uint32_t expbuf = (uint32_t)pr->s_bits;
            const uint32_t dict_size = (uint32_t)1u << (pr->window - 2);
            if (ecm_edwards_write_stage1(checkpoint, path, cm, 2, expbuf, (uint32_t)bits_done,
                                         dict_size, Px, Py, Rx[k], Ry[k], Rz[k])) {
                written++;
            } else {
                pr->write_failed = true;
                std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
                ecm_ts_fprintf(stderr, "ERROR: cannot write stage-1 checkpoint %s\n",
                               path.c_str());
            }
        }
        pr->last_ms = now;
        mpz_clears(Px, Py, NULL);
        if (written && (ecm_stage1_stop_requested() || getenv("ED_SOA_DEBUG"))) {
            std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
            ecm_ts_fprintf(stdout,
                           "checkpoint written (simd_ibdwt batch %u): %zu lane(s) @ bitnum=%zu\n",
                           pr->batch_first, written, bits_done);
        }
    }

    {
        const double frac = (bits_total > 0) ? (double)bits_done / (double)bits_total : 0.0;
        std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
        if (bits_total) pr->batch.sample(frac, pr->batch_first, pr->batch_count, pr->inactive.data());
        report_progress();
    }

    return (ecm_stage1_stop_requested() || pr->write_failed) ? 1 : 0;
}

/* 标量路径的"曲线内"进度: 包一层 checkpoint 回调, 按动态分块位数更新。
   没有它的话 B1 很大时一条曲线要跑几分钟, 进度条看着就是卡死的。
   (定义在这里而不是函数旁边, 因为要用到上面的 g_stage1_bar/report_progress。) */
static int edwards_checkpoint_progress_bar(void* ctx, const edwards_checkpoint_t* cur) {
    if (ctx) {
        EdwardsCheckpointCtx* ck = (EdwardsCheckpointCtx*)ctx;
        if (ck->opt && ck->s && ck->opt->stage1_curves > 0) {
            const size_t s_bits = ck->total_steps;
            if (s_bits > 0) {
                double frac = (double)cur->bitnum / (double)s_bits;
                if (frac > 1.0)
                    frac = 1.0;
                std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
                ck->batch.sample(frac, ck->curve);
                report_progress();
            }
        }
    }
    return edwards_checkpoint_progress(ctx, cur);
}

static int edwards_run_batch_simd_impl(ecm_stage1_checkpoint::Context& checkpoint,
                                       const ExecutionOptions& opt, mpz_srcptr N, mpz_srcptr s,
                                       double B1, double B2, uint32_t first, uint32_t count,
                                       const uint64_t* sigmas, mpz_t* factors, int* array_found,
                                       CurveOutcome* outcomes,
                                       bool wide_ifma, const EdwardsNafPlan& naf, int window) {
    if (!opt.persistence.tmp_dir.empty()) {
        bool completed = true;
        std::vector<int> statuses(count);
        for (uint32_t k = 0; k < count; ++k)
            if (!edwards_completed_read(checkpoint, first + k, sigmas[first + k], N, uint64_t(B1),
                                        factors[first + k], statuses[k], outcomes[first + k])) {
                completed = false;
                break;
            }
        if (completed) {
            for (uint32_t k = 0; k < count; ++k)
                array_found[first + k] = statuses[k] ? ECM_FACTOR_FOUND_STEP1 : ECM_NO_FACTOR_FOUND;
            complete_progress(first, count, true);
            return 0;
        }
    }
    std::array<ecm_edwards::CurveSeed, IFMA_LANES> seeds;
    auto preparation = ecm_edwards::background_preparation(opt.execution.curve_prefetch, [&] {
        ecm_edwards::GwnumInitialization gwnum(N, ecm_edwards::mersenne_exponent(N));
        for (uint32_t k = 0; k < count; ++k)
            seeds[k].prepare(N, sigmas[first + k], gwnum);
    });
    // Exceptional setup lanes need scalar factor/error classification before
    // building an affine SIMD dictionary (which requires invertible inputs).
    bool exceptional = false;
    std::array<bool, IFMA_LANES> inactive{};
    uint32_t first_ready = count;
    preparation.get();
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t i = first + k;
        const auto setup = seeds[k].status;
        const auto& f = seeds[k].factor;
        if (setup == ecm_edwards::Setup::Ready) {
            if (first_ready == count)
                first_ready = k;
        } else if (wide_ifma && setup == ecm_edwards::Setup::Factor) {
            if (!classify_edwards_outcome(outcomes[i], N, sigmas[i], nullptr, nullptr, f.v, true))
                return ECM_ERROR;
            mpz_set(factors[i], f.v);
            array_found[i] = ECM_FACTOR_FOUND_STEP1;
            inactive[k] = true;
            if (!opt.persistence.tmp_dir.empty() &&
                !edwards_completed_write(checkpoint, i, outcomes[i]))
                return ECM_ERROR;
        } else if (ecm_edwards::construction_is_degenerate(setup, f.v, N)) {
            skip_edwards_degenerate(outcomes[i], i, sigmas[i]);
            inactive[k] = true;
            if (!opt.persistence.tmp_dir.empty() &&
                !edwards_completed_write(checkpoint, i, outcomes[i]))
                return ECM_ERROR;
        } else {
            exceptional = true;
        }
    }
    auto run_exceptional = [&]() {
        if (wide_ifma) {
            std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
            ecm_ts_fprintf(stderr, "ERROR: Edwards IFMA setup or dictionary failed for a "
                                   "%zu-bit modulus. Use --impl scalar to explicitly run "
                                   "Edwards GMP.\n", mpz_sizeinbase(N, 2));
            return ECM_ERROR;
        }
        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t i = first + k;
            const auto path =
                opt.persistence.tmp_dir.empty() ? std::string() : ecm_stage1_curve_record(i);
            const int rc = edwards_run_one_curve(checkpoint, N, s, opt, B1, B2, i, sigmas[i],
                                                 opt.stage1_curves, factors[i], path, outcomes[i],
                                                 &naf, window);
            if (rc == 2 || rc < 0)
                return rc;
            array_found[i] = rc == 1 ? ECM_FACTOR_FOUND_STEP1 : ECM_NO_FACTOR_FOUND;
            if (rc == 1 && !validate_stage1_factor(N, factors[i]))
                return ECM_ERROR;
            complete_progress(i, 1);
        }
        return 0;
    };
    if (exceptional)
        return run_exceptional();
    if (first_ready == count) {
        return 0;
    }
    ed_soa_ctx_t ctx;
    {
        const int rc =
            ed_soa_init_ex(&ctx, N, window, to_ifma_field_mode(opt.execution.selection.simd_reduction));
        if (rc != 0) {
            if (rc == -3)
                return edwards_worker_memory_error;
            /* 保持与原来完全相同的控制流 (先尝试建 ctx, 失败就返回 -1), 只把
               "SIMD stage-1 internal error" 这句含糊的日志换成能看出原因的话:
               reduction=mersenne-fold 要求 N = 2^k-1 (k>=64), 这是最常见的误用。 */
            bool want_mers =
                (opt.execution.selection.simd_reduction == ecm_stage1::SimdReduction::MersenneFold);
            if (want_mers) {
                mpz_t t;
                mpz_init(t);
                mpz_add_ui(t, N, 1);
                const bool is_mersenne = (mpz_popcount(t) == 1 && mpz_scan1(t, 0) >= 64);
                mpz_clear(t);
                want_mers = !is_mersenne;
            }
            std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
            if (want_mers)
                ecm_ts_fprintf(stderr,
                               "ERROR: --edwards-mersenne on was requested, but this N is not "
                               "2^k-1 with k >= 64 (N+1 is not a power of two), so the Mersenne "
                               "fold domain does not apply. Use --edwards-mersenne auto "
                               "(default) or off.\n");
            else
                ecm_ts_fprintf(stderr,
                               "ERROR: edwards SIMD context init failed (rc=%d) for a %zu-bit N "
                               "with dict w=%d.\n",
                               rc, mpz_sizeinbase(N, 2), window);
            return -1;
        }
    }

    /* 第一次成功建 ctx 时把实际选中的域打印出来 (auto 会按 N 的形状决定) */
    {
        static std::atomic<int> field_logged(0);
        if (field_logged.fetch_add(1, std::memory_order_relaxed) == 0) {
            std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
            ecm_ts_fprintf(stdout, "field           : %s\n", ed_soa_field_name(&ctx));
        }
    }

    // Inactive lanes borrow an invertible start point; pad with the last lane.
    const ecm_edwards::CurveSeed* initial[IFMA_LANES];
    for (uint32_t k = 0; k < IFMA_LANES; k++) {
        const uint32_t lane = k < count ? k : count - 1;
        initial[k] = &seeds[inactive[lane] ? first_ready : lane];
    }

    const int setup_rc = ed_soa_set_prepared_curves(&ctx, initial, 8);
    if (setup_rc != 0) {
        ed_soa_clear(&ctx);
        if (setup_rc == -3)
            return edwards_worker_memory_error;
        return setup_rc == -4 ? run_exceptional() : -1;
    }

    EdSimdProg pr;
    pr.seeds = seeds.data();
    pr.batch_first = first;
    pr.batch_count = count;
    pr.s_bits = mpz_sizeinbase(s, 2);
    pr.t0_ms = opt.stage1_t0_ms;
    pr.opt = &opt;
    pr.checkpoint = &checkpoint;
    pr.B1 = B1;
    pr.B2 = B2;
    pr.sigmas = sigmas;
    pr.last_ms = stage1_now_ms();
    pr.interval_ms = (long long)opt.persistence.ckpt_ms;
    pr.mc = &ctx.mc;
    pr.window = window;
    pr.inactive = inactive;
    /* ---- resume: 一批 8 条 lane 必须共用恢复点, 所以仅当**所有** lane 都有有效检查点
       且 bitnum 完全相同时才续跑 (这正是"整批一起被中止、一起落盘"的常态); 否则从头跑。 ---- */
    {
        std::vector<mpz_t> rxs(count), rys(count), rzs(count);
        for (uint32_t k = 0; k < count; k++)
            mpz_inits(rxs[k], rys[k], rzs[k], NULL);
        uint32_t common_bitnum = 0;
        int all_ok = (count > 0);
        for (uint32_t k = 0; k < count && all_ok; k++) {
            if (inactive[k])
                continue;
            const uint32_t i = first + k;
            const std::string path = ecm_stage1_curve_record(i);
            ecm_save_common rcm;
            uint64_t rsp;
            uint32_t rebs, rbn, rds;
            mpz_t rdx, rdy;
            mpz_inits(rdx, rdy, NULL);
            const bool ok = ecm_edwards_read_stage1(checkpoint, path, rcm, &rsp, &rebs, &rbn, &rds,
                                                    rdx, rdy, rxs[k], rys[k], rzs[k]);
            mpz_clears(rdx, rdy, NULL);
            if (!ok || rbn == 0 || rcm.sigma != sigmas[i] || rcm.B1 != (uint64_t)B1 ||
                rds != (1u << (window - 2)) || rebs != mpz_sizeinbase(s, 2) || rbn >= naf.size()) {
                all_ok = 0;
                break;
            }
            if (k == first_ready)
                common_bitnum = rbn;
            else if (rbn != common_bitnum) {
                all_ok = 0;
                break;
            }
        }
        if (all_ok && common_bitnum > 0) {
            for (uint32_t k = 0; k < count; k++) {
                if (!inactive[k])
                    continue;
                mpz_set(rxs[k], rxs[first_ready]);
                mpz_set(rys[k], rys[first_ready]);
                mpz_set(rzs[k], rzs[first_ready]);
            }
            const int rr = ed_soa_set_resume(&ctx, common_bitnum, (int)count, rxs.data(),
                                             rys.data(), rzs.data());
            if (rr == 0)
                restore_progress(first, count, double(common_bitnum) / naf.size(), inactive.data());
            std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
            ecm_ts_fprintf(stdout, "simd batch %u: resume from .ckpt @ bitnum=%u (%u lane(s))%s\n",
                           first, common_bitnum, count,
                           rr == 0 ? "" : " -- unusable, restarting from scratch");
            if (rr != 0)
                ctx.resume_digit = 0;
        }
        for (uint32_t k = 0; k < count; k++)
            mpz_clears(rxs[k], rys[k], rzs[k], NULL);
    }
    ed_soa_set_progress(&ctx, edwards_simd_progress, &pr);

    mpz_t Qx[8], Qz[8], fac[8];
    for (int k = 0; k < 8; k++)
        mpz_inits(Qx[k], Qz[k], fac[k], NULL);
    const int aborted = ed_soa_stage1_with_naf(&ctx, naf, 8, Qx, Qz, fac);
    if (aborted) { /* 中途停: 不写任何存档 */
        for (int k = 0; k < 8; k++)
            mpz_clears(Qx[k], Qz[k], fac[k], NULL);
        ed_soa_clear(&ctx);
        return aborted == -3 ? edwards_worker_memory_error :
               pr.write_failed || aborted < 0 ? ECM_ERROR : 2;
    }

    int rc = 0;
    for (uint32_t k = 0; k < count; k++) {
        if (inactive[k])
            continue;
        const uint32_t i = first + k;
        if (mpz_cmp_ui(fac[k], 1) > 0) {
            mpz_set(factors[i], fac[k]);
            array_found[i] = ECM_FACTOR_FOUND_STEP1;
            if (!validate_stage1_factor(N, factors[i]))
                rc = ECM_ERROR;
            std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
            ecm_ts_fprintf(stdout, "  curve %u sigma=%llu -> factor found\n", i,
                           (unsigned long long)sigmas[i]);
        }
        if (!classify_edwards_outcome(outcomes[i], N, sigmas[i], Qx[k], Qz[k], fac[k],
                                      array_found[i] == ECM_FACTOR_FOUND_STEP1))
            rc = ECM_ERROR;
        if (rc == 0 && !opt.persistence.tmp_dir.empty() &&
            !edwards_completed_write(checkpoint, i, outcomes[i]))
            rc = ECM_ERROR;
    }
    for (int k = 0; k < 8; k++)
        mpz_clears(Qx[k], Qz[k], fac[k], NULL);
    ed_soa_clear(&ctx);

    (void)s;
    return rc;
}

static int edwards_run_batch_ibdwt_impl(ecm_stage1_checkpoint::Context& checkpoint,
                                        const ExecutionOptions& opt, mpz_srcptr N, mpz_srcptr s,
                                        double B1, double B2, uint32_t first, uint32_t count,
                                        uint32_t exponent, uint32_t lanes,
                                        const uint64_t* sigmas, mpz_t* factors, int* array_found,
                                        CurveOutcome* outcomes,
                                        const EdwardsNafPlan& naf, int window) {
    if (!opt.persistence.tmp_dir.empty()) {
        bool completed = true;
        std::vector<int> statuses(count);
        for (uint32_t k = 0; k < count; ++k)
            if (!edwards_completed_read(checkpoint, first + k, sigmas[first + k], N, uint64_t(B1),
                                        factors[first + k], statuses[k], outcomes[first + k])) {
                completed = false;
                break;
            }
        if (completed) {
            for (uint32_t k = 0; k < count; ++k)
                array_found[first + k] = statuses[k] ? ECM_FACTOR_FOUND_STEP1 : ECM_NO_FACTOR_FOUND;
            complete_progress(first, count, true);
            return 0;
        }
    }

    std::array<ecm_edwards::CurveSeed, kIbdwtMaxLanes> seeds;
    auto preparation = ecm_edwards::background_preparation(opt.execution.curve_prefetch, [&] {
        ecm_edwards::GwnumInitialization gwnum(N, exponent);
        for (uint32_t k = 0; k < count; ++k)
            seeds[k].prepare(N, sigmas[first + k], gwnum);
    });
    bool exceptional = false;
    std::array<bool, kIbdwtMaxLanes> inactive{};
    uint32_t first_ready = count;
    preparation.get();
    for (uint32_t k = 0; k < count; ++k) {
        const uint32_t i = first + k;
        const auto setup = seeds[k].status;
        const auto& f = seeds[k].factor;
        if (setup == ecm_edwards::Setup::Ready) {
            if (first_ready == count)
                first_ready = k;
        } else if (setup == ecm_edwards::Setup::Factor) {
            if (!classify_edwards_outcome(outcomes[i], N, sigmas[i], nullptr, nullptr, f.v, true))
                return ECM_ERROR;
            mpz_set(factors[i], f.v);
            array_found[i] = ECM_FACTOR_FOUND_STEP1;
            inactive[k] = true;
            if (!opt.persistence.tmp_dir.empty() &&
                !edwards_completed_write(checkpoint, i, outcomes[i]))
                return ECM_ERROR;
        } else if (ecm_edwards::construction_is_degenerate(setup, f.v, N)) {
            skip_edwards_degenerate(outcomes[i], i, sigmas[i]);
            inactive[k] = true;
            if (!opt.persistence.tmp_dir.empty() &&
                !edwards_completed_write(checkpoint, i, outcomes[i]))
                return ECM_ERROR;
        } else {
            exceptional = true;
        }
    }
    auto run_exceptional = [&]() {
        for (uint32_t k = 0; k < count; ++k) {
            if (inactive[k]) continue;
            const uint32_t i = first + k;
            const auto path =
                opt.persistence.tmp_dir.empty() ? std::string() : ecm_stage1_curve_record(i);
            const int rc = edwards_run_one_curve(checkpoint, N, s, opt, B1, B2, i, sigmas[i],
                                                 opt.stage1_curves, factors[i], path, outcomes[i],
                                                 &naf, window);
            if (rc == 2 || rc < 0)
                return rc;
            array_found[i] = rc == 1 ? ECM_FACTOR_FOUND_STEP1 : ECM_NO_FACTOR_FOUND;
            if (rc == 1 && !validate_stage1_factor(N, factors[i]))
                return ECM_ERROR;
            complete_progress(i, 1);
        }
        return 0;
    };
    if (exceptional)
        return run_exceptional();
    if (first_ready == count) {
        return 0;
    }

    const ecm_edwards::CurveSeed* initial[kIbdwtMaxLanes];
    for (uint32_t k = 0; k < lanes; ++k) {
        const uint32_t lane = k < count ? k : count - 1;
        initial[k] = &seeds[inactive[lane] ? first_ready : lane];
    }

    // Resume only when all active lanes in the batch share an identical saved bitnum.
    mpz_t rxs[kIbdwtMaxLanes], rys[kIbdwtMaxLanes], rzs[kIbdwtMaxLanes];
    for (uint32_t k = 0; k < lanes; ++k)
        mpz_inits(rxs[k], rys[k], rzs[k], NULL);
    uint32_t common_bitnum = 0;
    bool all_resume_ok = (count > 0) && !opt.persistence.tmp_dir.empty();
    for (uint32_t k = 0; k < count && all_resume_ok; ++k) {
        if (inactive[k]) continue;
        const uint32_t i = first + k;
        const std::string path = ecm_stage1_curve_record(i);
        ecm_save_common rcm;
        uint64_t rsp = 0;
        uint32_t rebs = 0, rbn = 0, rds = 0;
        mpz_t rdx, rdy;
        mpz_inits(rdx, rdy, NULL);
        const bool ok = ecm_edwards_read_stage1(checkpoint, path, rcm, &rsp, &rebs, &rbn, &rds,
                                                rdx, rdy, rxs[k], rys[k], rzs[k]);
        mpz_clears(rdx, rdy, NULL);
        if (!ok || rbn == 0 || rcm.sigma != sigmas[i] || rcm.B1 != (uint64_t)B1 ||
            rds != (1u << (window - 2)) || rebs != mpz_sizeinbase(s, 2) || rbn >= naf.size()) {
            all_resume_ok = false;
            break;
        }
        if (k == first_ready)
            common_bitnum = rbn;
        else if (rbn != common_bitnum) {
            all_resume_ok = false;
            break;
        }
    }
    if (all_resume_ok && common_bitnum > 0) {
        for (uint32_t k = 0; k < lanes; ++k) {
            if (k < count && !inactive[k]) continue;
            mpz_set(rxs[k], rxs[first_ready]);
            mpz_set(rys[k], rys[first_ready]);
            mpz_set(rzs[k], rzs[first_ready]);
        }
        std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
        ecm_ts_fprintf(stdout, "simd_ibdwt batch %u: resume from .ckpt @ bitnum=%u (%u lane(s))\n",
                       first, common_bitnum, count);
    } else {
        common_bitnum = 0;
    }

    EdSimdProg pr;
    pr.seeds = seeds.data();
    pr.batch_first = first;
    pr.batch_count = count;
    pr.s_bits = mpz_sizeinbase(s, 2);
    pr.t0_ms = opt.stage1_t0_ms;
    pr.opt = &opt;
    pr.checkpoint = &checkpoint;
    pr.B1 = B1;
    pr.B2 = B2;
    pr.sigmas = sigmas;
    pr.last_ms = stage1_now_ms();
    pr.interval_ms = (long long)opt.persistence.ckpt_ms;
    pr.mc = nullptr;
    pr.window = window;
    pr.inactive = inactive;

    mpz_t Qx[kIbdwtMaxLanes], Qz[kIbdwtMaxLanes], fac[kIbdwtMaxLanes];
    for (uint32_t k = 0; k < lanes; ++k)
        mpz_inits(Qx[k], Qz[k], fac[k], NULL);

    if (common_bitnum)
        restore_progress(first, count, double(common_bitnum) / naf.size(), inactive.data());
    const long long batch_t0_ms = stage1_now_ms();
    IbdwtEdwardsRunInfo run_info{};
    const int run_rc = ibdwt_edwards_run_batch(
        N, exponent, initial, lanes, naf,
        common_bitnum, common_bitnum ? rxs : nullptr, common_bitnum ? rys : nullptr,
        common_bitnum ? rzs : nullptr,
        ED_SOA_PROGRESS_BITS, edwards_ibdwt_progress, &pr,
        Qx, Qz, fac, &run_info);

    for (uint32_t k = 0; k < lanes; ++k)
        mpz_clears(rxs[k], rys[k], rzs[k], NULL);

    if (run_rc != 0) {
        for (uint32_t k = 0; k < lanes; ++k)
            mpz_clears(Qx[k], Qz[k], fac[k], NULL);
        if (run_rc == -4) return run_exceptional();
        if (run_rc == -3) return edwards_worker_memory_error;
        return (pr.write_failed || run_rc < 0) ? ECM_ERROR : 2;
    }

    {
        static std::atomic<int> shape_logged(0);
        if (shape_logged.fetch_add(1, std::memory_order_relaxed) == 0) {
            std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
            ecm_ts_fprintf(stdout,
                           "ibdwt plan      : M%u FFT=%zu (odd_m=%zu) %ux(%s) maxerr=%.5f%s\n",
                           exponent, run_info.fft_len, run_info.odd_m, run_info.lanes,
                           run_info.isa, run_info.max_roundoff,
                           run_info.retries ? " [recovered]" : "");
        }
    }

    int rc = 0;
    for (uint32_t k = 0; k < count; ++k) {
        if (inactive[k]) continue;
        const uint32_t i = first + k;
        if (mpz_cmp_ui(fac[k], 1) > 0) {
            mpz_set(factors[i], fac[k]);
            array_found[i] = ECM_FACTOR_FOUND_STEP1;
            if (!validate_stage1_factor(N, factors[i]))
                rc = ECM_ERROR;
            std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
            ecm_ts_fprintf(stdout, "  curve %u sigma=%llu -> factor found\n", i,
                           (unsigned long long)sigmas[i]);
        }
        if (!classify_edwards_outcome(outcomes[i], N, sigmas[i], Qx[k], Qz[k], fac[k],
                                      array_found[i] == ECM_FACTOR_FOUND_STEP1))
            rc = ECM_ERROR;
        if (rc == 0 && !opt.persistence.tmp_dir.empty() &&
            !edwards_completed_write(checkpoint, i, outcomes[i]))
            rc = ECM_ERROR;
    }
    for (uint32_t k = 0; k < lanes; ++k)
        mpz_clears(Qx[k], Qz[k], fac[k], NULL);

    if (rc == 0 && common_bitnum == 0 && !opt.execution.ntt.tune_file.empty()) {
        uint32_t active_count = 0;
        bool all_clean = true;
        for (uint32_t k = 0; k < count; ++k) {
            if (inactive[k]) continue;
            const uint32_t i = first + k;
            ++active_count;
            if (array_found[i] != ECM_NO_FACTOR_FOUND ||
                outcomes[i].kind != CurveKind::Stage2Point) {
                all_clean = false;
                break;
            }
        }
        const double elapsed_s = double(stage1_now_ms() - batch_t0_ms) / 1000.0;
        if (all_clean && active_count > 0 && elapsed_s >= 0.05) {
            ecm_cpu_stage1_runtime::Row row;
            row.cpu = get_cpu_name();
            row.impl = "simd_ibdwt";
            row.isa = run_info.isa ? run_info.isa : ibdwt_edwards_isa_name();
            row.curve = "edwards";
            row.fft_length = run_info.fft_len;
            if (run_info.fft_len && run_info.odd_m && run_info.fft_len % run_info.odd_m == 0) {
                row.fft_shape = std::to_string(run_info.odd_m) + "x" +
                                std::to_string(run_info.fft_len / run_info.odd_m);
            }
            const auto [min_e, max_e] = ecm_cpu::ibdwt::dwt_shape_exp_range(run_info.fft_len);
            row.min_exp = min_e;
            row.max_exp = max_e;
            row.reference_bits = mpz_sizeinbase(N, 2);
            row.arithmetic_bits = exponent ? uint64_t(exponent) : row.reference_bits;
            row.b1 = uint64_t(B1);
            row.threads = 1u;
            row.lanes = run_info.lanes ? run_info.lanes : lanes;
            row.seconds_per_curve = elapsed_s / double(active_count);
            row.curves = active_count;
            try {
                ecm_cpu_stage1_runtime::record(std::filesystem::u8path(opt.execution.ntt.tune_file), row);
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
                ecm_ts_fprintf(stderr, "WARNING: failed to record cpu_stage1_runtime tune: %s\n", e.what());
            }
        }
    }

    return rc;
}

static void edwards_worker(EdwardsWorkerCtx* ctx) {
    std::optional<GwnumEdwards> engine;
    if (ctx->gw_target) engine.emplace(*ctx->gw_target, ctx->N);
    auto& checkpoint = *ctx->checkpoint;
    const bool use_simd = ctx->use_simd;
    const bool use_ibdwt = ctx->use_ibdwt;
    for (;;) {
        if (ecm_stage1_stop_requested()) {
            ctx->aborted->fetch_or(1, std::memory_order_relaxed);
            break;
        }
        uint32_t i, n;
        if (use_ibdwt) {
            const uint32_t step = ctx->ibdwt_lanes;
            i = ctx->next->fetch_add(step, std::memory_order_relaxed);
            if (i >= ctx->curves)
                break;
            n = ctx->curves - i;
            if (n > step)
                n = step;
        } else if (use_simd) { /* 静态分批: 一批 8 条 */
            i = ctx->next->fetch_add(8, std::memory_order_relaxed);
            if (i >= ctx->curves)
                break;
            n = ctx->curves - i;
            if (n > 8)
                n = 8;
        } else {
            i = ctx->next->fetch_add(1, std::memory_order_relaxed);
            if (i >= ctx->curves)
                break;
            n = 1;
        }
        if (use_ibdwt) {
            const int rc = edwards_run_batch_ibdwt_impl(
                checkpoint, *ctx->opt, ctx->N, ctx->s, ctx->B1, ctx->B2, i, n,
                ctx->ibdwt_exponent, ctx->ibdwt_lanes, ctx->sigmas,
                ctx->factors, ctx->array_found, ctx->outcomes,
                *ctx->naf, ctx->window);
            if (rc == 2) {
                ctx->aborted->fetch_or(1, std::memory_order_relaxed);
                break;
            }
            if (rc == edwards_worker_memory_error) {
                ctx->aborted->fetch_or(4, std::memory_order_relaxed);
                break;
            }
            if (rc < 0) {
                std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
                std::cerr << "  batch " << i << " -> simd_ibdwt stage-1 internal error" << std::endl;
                ctx->aborted->fetch_or(2, std::memory_order_relaxed);
                break;
            }
        } else if (use_simd && (n >= 2 || ctx->wide_ifma || ctx->curves == 1)) {
            // A narrow singleton tail can use scalar. Wide batches and a
            // single explicitly selected SIMD curve stay on IFMA.
            const int rc = edwards_run_batch_simd_impl(
                checkpoint, *ctx->opt, ctx->N, ctx->s, ctx->B1, ctx->B2, i, n, ctx->sigmas,
                ctx->factors, ctx->array_found, ctx->outcomes, ctx->wide_ifma,
                *ctx->naf, ctx->window);
            if (rc == 2) {
                ctx->aborted->fetch_or(1, std::memory_order_relaxed);
                break;
            }
            if (rc == edwards_worker_memory_error) {
                ctx->aborted->fetch_or(4, std::memory_order_relaxed);
                break;
            }
            if (rc < 0) {
                std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
                std::cerr << "  batch " << i << " -> SIMD stage-1 internal error" << std::endl;
                ctx->aborted->fetch_or(2, std::memory_order_relaxed);
                break;
            }
        } else {
            const uint64_t sigma = ctx->sigmas[i];
            const int rc = edwards_run_one_curve(checkpoint, ctx->N, ctx->s, *ctx->opt, ctx->B1,
                                                 ctx->B2, i, sigma, ctx->curves, ctx->factors[i],
                                                 ctx->ckpt_paths[i], ctx->outcomes[i], ctx->naf,
                                                 ctx->window, engine ? &*engine : nullptr);
            if (rc == 1) {
                ctx->array_found[i] = ECM_FACTOR_FOUND_STEP1;
                if (!validate_stage1_factor(ctx->N, ctx->factors[i])) {
                    ctx->aborted->store(1);
                    break;
                }
                std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
                if (ctx->opt->execution.verbose) {
                    std::cout << "  curve " << i << " sigma=" << sigma << " -> factor found"
                              << std::endl;
                } else {
                    ecm_ts_fprintf(stdout, "  curve %u sigma=%llu -> factor found\n", i,
                                   (unsigned long long)sigma);
                }
            } else if (rc < 0) {
                std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
                std::cerr << "  curve " << i << " sigma=" << sigma
                          << " -> Edwards stage-1 internal error" << std::endl;
                ctx->aborted->fetch_or(2, std::memory_order_relaxed);
                break;
            } else if (rc == 2) {
                ctx->aborted->fetch_or(1, std::memory_order_relaxed);
                break;
            }
        }
        complete_progress(i, n);
        if (ctx->opt->batch_completed && !ctx->opt->batch_completed(ctx->outcomes, i, n)) {
            ctx->aborted->fetch_or(2, std::memory_order_relaxed);
            break;
        }
    }
}

// 默认线程数: min(curves, 硬件并发数).
static uint32_t edwards_default_threads(uint32_t curves) {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0)
        hw = 1;
    uint32_t t = (uint32_t)hw;
    if (t > curves)
        t = curves;
    return t;
}

static std::optional<uint64_t> edwards_cpu_budget() {
    using namespace ecm_edwards_memory;
    if (const auto available = host_free_bytes())
        return cap_budget(usable_bytes(*available, 64 * mib), "ECM_EDWARDS_CPU_MEMORY_LIMIT_MIB");
    return std::nullopt;
}

static uint64_t edwards_cpu_curve_batch_bytes(size_t bits, bool simd, bool wide, bool gwnum,
                                              bool ibdwt, uint32_t ibdwt_exponent, uint32_t ibdwt_lanes,
                                              int window, const GwnumPlanInfo& info) {
    const uint64_t entries = uint64_t{1} << (window - 2);
    const uint64_t limb_bytes = (uint64_t(bits) + 63) / 64 * 8;
    if (gwnum) return gwnum_worker_bytes(bits, entries, info);
    const uint64_t gmp = wide ? 128 * limb_bytes
        : entries * (7 * (ecm_cpu::gmp_fixed_width_bits / 8) + 3 * (sizeof(mpz_t) + 2 * limb_bytes));
    if (ibdwt) {
        return ecm_cpu::ibdwt::estimate_edwards_worker_bytes(
            ibdwt_exponent, window, ibdwt_lanes);
    }
    const uint64_t lane_bytes = ((uint64_t(bits) + 51) / 52) * 8 * sizeof(uint64_t);
    const uint64_t ifma = (3 * entries + 128) * lane_bytes +
        (2 * IFMA_LANES + 2) * entries * (sizeof(mpz_t) + 2 * limb_bytes);
    return simd ? (std::max)(gmp, ifma) : gmp;
}

static uint64_t edwards_cpu_worker_bytes(size_t bits, bool simd, bool wide, bool gwnum,
                                         bool ibdwt, uint32_t ibdwt_exponent, uint32_t ibdwt_lanes,
                                         int window, const GwnumPlanInfo& info) {
    using ecm_edwards_memory::mib;
    const uint64_t entries = uint64_t{1} << (window - 2);
    // Include thread/allocator slack, field buffers, table slots and simultaneous
    // GMP inversion buffers. A narrow SIMD batch can fall back to GMP.
    const uint64_t limb_bytes = (uint64_t(bits) + 63) / 64 * 8;
    // Include concurrent GMP dictionary construction and a retained FFT plan
    // with three spectra per entry, allowing for general-modulus dual plans.
    if (gwnum) return gwnum_worker_bytes(bits, entries, info);
    const uint64_t gmp = wide ? 128 * limb_bytes
        : entries * (7 * (ecm_cpu::gmp_fixed_width_bits / 8) + 3 * (sizeof(mpz_t) + 2 * limb_bytes));
    if (ibdwt) {
        const uint64_t dwt = ecm_cpu::ibdwt::estimate_edwards_worker_bytes(
            ibdwt_exponent, window, ibdwt_lanes);
        return 2 * mib + (std::max)(gmp, dwt);
    }
    const uint64_t lane_bytes = ((uint64_t(bits) + 51) / 52) * 8 * sizeof(uint64_t);
    const uint64_t ifma = (3 * entries + 128) * lane_bytes +
        (2 * IFMA_LANES + 2) * entries * (sizeof(mpz_t) + 2 * limb_bytes);
    return 2 * mib + (simd ? (std::max)(gmp, ifma) : gmp);
}

struct EdwardsCpuPlan {
    int window;
    uint32_t workers;
    bool packed;
    uint64_t bytes;
};

static uint64_t effective_worker_budget(uint64_t available, const ExecutionOptions& opt) {
    return ecm_edwards_memory::configured_budget_mib(available, opt.execution.cpu_memory_mib);
}

static std::optional<EdwardsCpuPlan> choose_edwards_cpu_plan(
    uint64_t budget, uint64_t shared_bytes, size_t modulus_bits, size_t scalar_bits,
    bool simd, bool wide, bool gwnum, bool ibdwt, uint32_t ibdwt_exponent, uint32_t ibdwt_lanes,
    uint32_t workers, int window, int minimum_window,
    const EdwardsNafPlan* cached, const ExecutionOptions& opt, bool prefer_workers, const GwnumPlanInfo& info,
    uint64_t per_batch_limit) {
    if (shared_bytes > budget)
        return std::nullopt;
    const bool needs_naf = simd || gwnum || ibdwt || !wide;
    const bool prefer_packed = needs_naf && edwards_naf_bytes(scalar_bits) > 64 * ecm_edwards_memory::mib;
    for (int w = window; w >= minimum_window; --w) {
        const auto batch_workset = edwards_cpu_curve_batch_bytes(
            modulus_bits, simd, wide, gwnum, ibdwt, ibdwt_exponent, ibdwt_lanes, w, info);
        if (batch_workset > per_batch_limit)
            continue;
        const auto per_worker = edwards_cpu_worker_bytes(modulus_bits, simd, wide, gwnum,
                                                         ibdwt, ibdwt_exponent, ibdwt_lanes, w, info);
        const bool hit = cached && w == window;
        // Free memory already excludes a live cached plan. The configured cap
        // still includes that plan when it is used by this batch.
        const auto window_budget = effective_worker_budget(
            budget + (hit ? cached->bytes() : 0), opt);
        EdwardsCpuPlan best{w, 0, false, 0};
        for (bool packed : {prefer_packed, !prefer_packed}) {
            const auto bytes = shared_bytes + (hit ? cached->bytes() : needs_naf ? edwards_naf_bytes(scalar_bits, packed) : 0);
            if (bytes > window_budget)
                continue;
            const auto active = uint32_t((std::min)(uint64_t(workers), (window_budget - bytes) / per_worker));
            if (active > best.workers)
                best = {w, active, packed, bytes + active * per_worker};
        }
        // Do not sacrifice concurrency for a wider automatic GWNUM table.
        if (prefer_workers && w > 6 && w > minimum_window && best.workers < workers)
            continue;
        if (best.workers)
            return best;
    }
    return std::nullopt;
}

static std::optional<int> saved_edwards_cpu_window(ecm_stage1_checkpoint::Context& checkpoint,
                                                    uint32_t curves, uint64_t b1, size_t scalar_bits,
                                                    std::vector<uint32_t>& saved_steps) {
    int window = 0;
    for (uint32_t i = 0; i < curves; ++i) {
        uint64_t sigma = 0;
        if (!checkpoint.saved_sigma(i, sigma))
            continue;
        ecm_save_common common{};
        uint64_t first_prime = 0;
        uint32_t bits = 0, cursor = 0, entries = 0;
        ecm_edwards::Integer dx, dy, x, y, z;
        if (!ecm_edwards_read_stage1(checkpoint, ecm_stage1_curve_record(i), common, &first_prime,
                                    &bits, &cursor, &entries, dx.v, dy.v, x.v, y.v, z.v) ||
            !cursor || common.sigma != sigma || common.B1 != b1 || bits != scalar_bits)
            continue;
        int candidate = 3;
        while (candidate <= 12 && entries != (1u << (candidate - 2)))
            ++candidate;
        if (candidate > 12 || (window && window != candidate))
            return std::nullopt;
        window = candidate;
        if (saved_steps.empty()) saved_steps.resize(curves);
        saved_steps[i] = cursor;
    }
    return window;
}

// Run one Edwards (Atkin-Morain) stage-1 batch on the CPU. One curve per sigma.
//
// Scalar curves and IFMA batches are independent worker tasks.
ComputationResult run_edwards_stage1(const ecm_stage1::Stage1Request& request,
                                     ExecutionOptions& opt,
                                     ecm_stage1_checkpoint::Context& checkpoint) {
    const auto N = request.modulus;
    const auto B1 = request.b1, B2 = request.b2;
    const auto curves = request.curves;
    ComputationResult result;
    result.failure = ecm_stage1::FailureSource::Preparation;
    if (curves == 0) {
        std::cerr << "curves must be > 0" << std::endl;
        return result;
    }
    const auto modulus_bits = mpz_sizeinbase(N, 2);
    const bool wide = modulus_bits > ecm_cpu::gmp_fixed_width_bits;
    const auto resolve_cap = probe_cpu_implementation_capabilities(
        N, opt.identity, B1, opt.execution.selection.curve);
    const bool ibdwt_isa_ok = resolve_cap.has_ibdwt_isa;
    const uint32_t ibdwt_candidate_exp = resolve_cap.ibdwt_mersenne_bits;
    const uint32_t ibdwt_candidate_lanes = resolve_cap.ibdwt_lanes;
    const auto implementation = ecm_stage1::resolve_cpu_implementation(
        opt.execution.selection, modulus_bits, curves, resolve_cap);
    if (!implementation) {
        ecm_ts_fprintf(stderr, "ERROR: Edwards CPU Stage1 at %zu bits requires gwnum.dll, "
                               "AVX512-F/DQ/IFMA, or a Mersenne modulus on AVX2/AVX-512 for simd_ibdwt. "
                               "Use --impl scalar to explicitly run Edwards GMP.\n", modulus_bits);
        return result;
    }
    const bool use_simd = *implementation == ecm_stage1::CpuImplementation::IfmaSimd;
    const bool use_gwnum = *implementation == ecm_stage1::CpuImplementation::Gwnum;
    const bool use_ibdwt = *implementation == ecm_stage1::CpuImplementation::SimdIbdwt;
    uint32_t ibdwt_exponent = 0;
    uint32_t ibdwt_lanes = 0;
    if (use_ibdwt) {
        if (!ibdwt_isa_ok) {
            ecm_ts_fprintf(stderr, "ERROR: CPU Stage1 simd_ibdwt requires AVX2+FMA or AVX-512F/DQ.\n");
            return result;
        }
        ibdwt_exponent = ibdwt_candidate_exp;
        if (!ibdwt_exponent) {
            ecm_ts_fprintf(stderr, "ERROR: CPU Stage1 simd_ibdwt requires a full Mersenne modulus "
                                   "or verified Mersenne cofactor (13..65536 bits).\n");
            return result;
        }
        ibdwt_lanes = ibdwt_candidate_lanes;
    }
    if (use_gwnum) {
        if (const auto* error = edwards_stage1_gwnum_load_error()) {
            ecm_ts_fprintf(stderr, "ERROR: %s\n", error);
            return result;
        }
    }
    GwnumTarget target(N, opt.identity, use_gwnum);
    if (use_gwnum && target.modulus.empty()) {
        ecm_ts_fprintf(stderr, "ERROR: invalid GWNUM Edwards modulus\n");
        return result;
    }
    const uint32_t worker_count = use_ibdwt ? (curves - 1) / ibdwt_lanes + 1
                                : use_simd  ? (curves - 1) / IFMA_LANES + 1
                                            : curves;
    uint32_t threads = opt.execution.stage1_threads;
    if (!threads) {
        threads = edwards_default_threads(curves);
        if (opt.execution.worker_cpu_count)
            threads = (std::min)(threads, opt.execution.worker_cpu_count);
    }
    const uint32_t requested_workers = (std::min)(worker_count, threads);
    const int default_ibdwt_window = use_ibdwt
        ? ibdwt_edwards_auto_window(ibdwt_exponent, B1, ibdwt_lanes, requested_workers)
        : 0;
    const int explicit_ibdwt_window = use_ibdwt
        ? ibdwt_edwards_auto_window(ibdwt_exponent, B1, ibdwt_lanes, requested_workers,
                                    opt.execution.cpu_curve_memory_mib,
                                    opt.execution.cpu_memory_mib,
                                    opt.execution.has_explicit_cpu_memory_mib)
        : 0;
    int requested_window = opt.execution.naf_w ? opt.execution.naf_w :
                           use_ibdwt ? (std::max)(default_ibdwt_window, explicit_ibdwt_window) :
                           use_gwnum ? gwnum_auto_window(target.exponent, B1) : 12;
#ifdef _WIN64
    if (use_gwnum && !opt.execution.naf_w && std::isfinite(B1) && B1 >= 50000 && B1 <= UINT32_MAX) {
        if (const auto tuned = ecm_cpu_loop::select_plan(opt.execution.ntt.tune_file, target.exponent,
                                                         uint64_t(B1), requested_workers, opt.execution.affinity_cpus,
                                                         requested_window)) {
            requested_window = int(tuned.window);
            target.layout = tuned.layout;
            ecm_ts_fprintf(stdout, "cpu_stage1_tune: matched naf_window=%u threads=%u fft_impl=%u length=%llu\n",
                           tuned.window, requested_workers, target.layout.ordinal, (unsigned long long)target.layout.length);
        }
    }
#endif
    const bool large_table = use_gwnum && !opt.execution.naf_w && requested_window > 6;
    if (requested_window < 3 || requested_window > 12) {
        ecm_ts_fprintf(stderr, "ERROR: CPU Edwards NAF window must be 0 or 3..12\n");
        return result;
    }
    if (!std::isfinite(B1) || B1 < 0 || std::floor(B1 + 0.0001) > double(ecm_stage1::max_b1)) {
        ecm_ts_fprintf(stderr, "ERROR: invalid CPU Edwards B1\n");
        return result;
    }
    const uint64_t scalar_key = B1 < 2 ? 1 : uint64_t(std::floor(B1 + 0.0001));
    const bool needs_naf = use_simd || use_gwnum || use_ibdwt || !wide;
    auto naf = needs_naf ? edwards_cached_naf(scalar_key, requested_window) : nullptr;
    auto budget = edwards_cpu_budget();
    // The LCM product tree, GMP multiplication scratch and exponent cache I/O
    // precede the exact bit count. Use a conservative allowance at this boundary.
    const uint64_t scalar_build_bytes = ecm_edwards_memory::scalar_preparation_bytes(scalar_key);
    if (!budget || scalar_build_bytes > *budget) {
        naf.reset();
        edwards_drop_cached_naf();
        budget = edwards_cpu_budget();
    }
    if (!budget || scalar_build_bytes > *budget) {
        ecm_ts_fprintf(stderr, "ERROR: CPU Edwards memory: scalar preparation needs an estimated %llu bytes; "
                               "usable host budget=%llu bytes\n",
                       (unsigned long long)scalar_build_bytes, (unsigned long long)budget.value_or(0));
        return result;
    }

    // s = 48 * lcm(1..B1). (GPU batch uses lcm(1..B1); Edwards adds the
    // lcm(12,16)=48 torsion factor, matching Prime95 ecm_calc_exp.)
    ecm_edwards::Integer scalar;
    auto* s = scalar.v;
    if (!prepare_cached_scalar(s, B1, 1, opt.persistence.exponent_cache_dir)) {
        std::cerr << "Failed to compute Edwards stage-1 exponent" << std::endl;

        return result;
    }
    mpz_mul_ui(s, s, 48);

    const size_t scalar_bits = mpz_sizeinbase(s, 2);
    if (needs_naf && scalar_bits >= std::numeric_limits<uint32_t>::max()) {
        ecm_ts_fprintf(stderr, "ERROR: CPU Edwards NAF scalar exceeds the supported checkpoint cursor range\n");
        return result;
    }
    const auto shared_bytes = ecm_edwards_memory::batch_host_bytes(curves, modulus_bits);
    std::vector<uint32_t> saved_steps;
    int initial_window = requested_window;
    int minimum_window = needs_naf ? 3 : initial_window;
    if (needs_naf && !checkpoint.path().empty()) {
        const auto saved_window = saved_edwards_cpu_window(checkpoint, curves, uint64_t(B1), scalar_bits, saved_steps);
        if (!saved_window) {
            ecm_ts_fprintf(stderr, "ERROR: CPU Edwards partial checkpoint has an incompatible NAF window\n");
            return result;
        }
        if (*saved_window) {
            initial_window = minimum_window = *saved_window;
            if (initial_window != requested_window) {
                naf = edwards_cached_naf(scalar_key, initial_window);
                ecm_ts_fprintf(stdout, "CPU Edwards resume NAF: window=%d (requested=%d)\n",
                               initial_window, requested_window);
            }
        }
    }
    const auto native = gwnum_plan_info(target.exponent);
    auto chosen = native;
    if (target.layout.ordinal && native.operand_bytes) {
        const auto forced = gwnum_plan_info(target.exponent, target.layout);
        // Reserve enough even if the DLL has to fall back to its native plan.
        chosen.setup_bytes = (std::max)(chosen.setup_bytes, forced.setup_bytes);
        chosen.operand_bytes = (std::max)(chosen.operand_bytes, forced.operand_bytes);
    }
    const uint32_t batch_lanes = use_ibdwt ? ibdwt_lanes : use_simd ? IFMA_LANES : 1u;
    const uint64_t per_batch_limit = opt.execution.cpu_curve_memory_mib > 0.0
        ? static_cast<uint64_t>(std::floor(opt.execution.cpu_curve_memory_mib * double(batch_lanes) *
                                           double(ecm_edwards_memory::mib)))
        : UINT64_MAX;
    auto select_plan = [&] {
        budget = edwards_cpu_budget();
        return choose_edwards_cpu_plan(budget.value_or(0), shared_bytes, target.exponent ? target.exponent : modulus_bits, scalar_bits,
                                       use_simd, wide, use_gwnum, use_ibdwt, ibdwt_exponent, ibdwt_lanes,
                                       requested_workers, initial_window, minimum_window,
                                       naf.get(), opt, large_table, chosen, per_batch_limit);
    };
    auto plan = select_plan();
    // A larger FFT must not cost a worker or force a smaller dictionary.
    if (target.layout.ordinal && (!plan || plan->workers != requested_workers ||
        plan->window != requested_window || minimum_window == initial_window)) {
        target.layout = {};
        chosen = native;
        plan = select_plan();
    }
    if (!plan) {
        naf.reset();
        edwards_drop_cached_naf();
        plan = select_plan();
    }
    if (!plan) {
        ecm_ts_fprintf(stderr, "ERROR: CPU Edwards memory: smallest execution plan exceeds configured/usable host budget "
                               "(worker_budget=%llu bytes, per_curve_mib=%.3g)\n",
                       (unsigned long long)effective_worker_budget(budget.value_or(0), opt),
                       opt.execution.cpu_curve_memory_mib);
        return result;
    }
    if (needs_naf && (!naf || naf->window() != plan->window)) {
        naf = edwards_cached_naf(scalar_key, plan->window);
        if (naf && naf->bytes() > edwards_naf_bytes(scalar_bits, plan->packed))
            naf.reset();
    }
    const bool cache_hit = bool(naf);
    if (needs_naf && !cache_hit) {
        edwards_drop_cached_naf();
        try {
            naf = edwards_prepare_naf(s, scalar_key, plan->window, plan->packed);
        } catch (const std::bad_alloc&) {
            // Available memory may change after preflight. Try the compact
            // representation once before giving up without launching workers.
            edwards_drop_cached_naf();
            if (!plan->packed) {
                plan->packed = true;
                try {
                    naf = edwards_prepare_naf(s, scalar_key, plan->window, true);
                } catch (const std::bad_alloc&) {
                    naf.reset();
                }
            }
        }
        if (!naf) {
            ecm_ts_fprintf(stderr, "ERROR: CPU Edwards memory: cannot allocate shared NAF sequence\n");
            return result;
        }
    }
    const int window = plan->window;
    const uint32_t nthreads = plan->workers;
    if (nthreads != requested_workers || window != requested_window || minimum_window == initial_window)
        target.layout = {};
    if (native.operand_bytes) {
        const auto cap = effective_worker_budget(budget.value_or(0), opt);
        const auto spare = cap > plan->bytes ? (cap - plan->bytes) / nthreads : 0;
        target.recovery_budget = gwnum_worker_bytes(target.exponent, 1ull << (window - 2), chosen) + spare;
    }
    const bool forced_packed = naf && naf->packed() && edwards_naf_bytes(scalar_bits) <= 64 * ecm_edwards_memory::mib;
    const bool downgraded = window != requested_window || nthreads != requested_workers || forced_packed;
    if (opt.execution.verbose || downgraded) {
        ecm_ts_fprintf(downgraded ? stderr : stdout,
            "%sCPU Edwards memory: estimate=%llu bytes budget=%llu bytes workers=%u->%u window=%d->%d\n",
            downgraded ? "WARNING: " : "", (unsigned long long)plan->bytes,
            (unsigned long long)effective_worker_budget(budget.value_or(0), opt),
            requested_workers, nthreads, requested_window, window);
    }
    if (naf && (opt.execution.verbose || downgraded))
        ecm_ts_fprintf(stdout, "CPU Edwards NAF: bytes=%zu cache=%s representation=%s\n", naf->bytes(),
                       cache_hit ? "hit" : "miss", naf->packed() ? "packed" : "dense");

    ecm_edwards::Array factors_owner(curves);
    auto* factors = factors_owner.data();
    std::vector<int> statuses(curves, ECM_NO_FACTOR_FOUND);
    auto* array_found = statuses.data();
    result.curves.resize(curves);
    auto* outcomes = result.curves.data();

    const bool use_ckpt = !opt.persistence.tmp_dir.empty();
    if (use_ckpt) {
        if (!ensure_dir(opt.persistence.tmp_dir)) {
            std::cerr << "ERROR: cannot create tmp_dir: " << opt.persistence.tmp_dir << std::endl;

            return result;
        }
    }

    // Assign and persist sigmas before starting the construction threads.
    std::vector<uint64_t> sigmas(curves);
    CurveSigmas selection(opt.identity, ecm_stage1::CurveModel::Edwards);
    bool any_resumed = false;
    for (uint32_t i = 0; i < curves; i++) {
        uint64_t saved = 0;
        checkpoint.saved_sigma(i, saved);
        if (!saved && !opt.identity.sigma_fixed && !opt.persistence.tmp_dir.empty()) {
            const std::string cp = ecm_stage1_curve_record(i);
            ecm_save_common rcm;
            uint64_t rsp;
            uint32_t rebs, rbn, rds;
            mpz_t dx, dy, rx, ry, rz;
            mpz_inits(dx, dy, rx, ry, rz, NULL);
            if (ecm_edwards_read_stage1(checkpoint, cp, rcm, &rsp, &rebs, &rbn, &rds, dx, dy,
                                        rx, ry, rz) &&
                rbn > 0 && rcm.sigma != 0 && rcm.B1 == (uint64_t)B1) {
                saved = (uint64_t)rcm.sigma;
                any_resumed = true;
                std::lock_guard<std::mutex> lk(g_stage1_out_mutex);
                ecm_ts_fprintf(stdout,
                               "  curve %u: found .ckpt -> adopting sigma=%llu (bitnum=%u)\n",
                               i + 1, (unsigned long long)rcm.sigma, rbn);
            }
            mpz_clears(dx, dy, rx, ry, rz, NULL);
        }
        if (saved) any_resumed = true;
        sigmas[i] = selection.next(checkpoint, saved, i);
    }
    const uint64_t firstsigma = sigmas[0];

    // Curve codecs address records inside the single process-owned batch file.
    std::vector<std::string> ckpt_paths(curves);
    if (use_ckpt) {
        for (uint32_t i = 0; i < curves; i++) {
            ckpt_paths[i] = ecm_stage1_curve_record(i);
        }
    }

    std::cout << "Using B1=" << B1 << ", B2=" << B2 << " (" << curves << " Edwards curves, CPU";
    if (nthreads > 1)
        std::cout << ", " << nthreads << " threads";
    std::cout << ")";
    if (use_ckpt)
        std::cout << " [saves -> " << opt.persistence.tmp_dir << "]";
    std::cout << std::endl;

    std::string execution_details = std::string("cpu_impl=") +
        (use_ibdwt ? "simd_ibdwt" : use_simd ? "ifma" : use_gwnum ? "gwnum" : "scalar") +
        " chain=" + (naf ? "naf" : "binary") +
        " modulus_bits=" + std::to_string(modulus_bits) +
        " B1=" + std::to_string(scalar_key) +
        " iter_total=" + std::to_string(naf ? naf->size() : scalar_bits) +
        " threads=" + std::to_string(nthreads) +
        " curves=" + std::to_string(curves) +
        " ckpt_ms=" + std::to_string(use_ckpt ? opt.persistence.ckpt_ms : 0);
    if (use_simd)
        execution_details += " simd_lanes=" + std::to_string(IFMA_LANES);
    if (use_ibdwt) {
        execution_details += " ibdwt_isa=" + std::string(ibdwt_edwards_isa_name()) +
            " ibdwt_lanes=" + std::to_string(ibdwt_lanes) +
            " ibdwt_p=" + std::to_string(ibdwt_exponent);
        // Expose the initial layout before the first batch finishes. The
        // existing plan report can later describe a recovered layout.
        if (const auto shape = ecm_cpu::ibdwt::select_dwt_shape(ibdwt_exponent)) {
            execution_details += " fft_length=" + std::to_string(shape->n) +
                " fft_shape=" + std::to_string(shape->odd_m) + "x" + std::to_string(shape->n / shape->odd_m);
        }
    }
    if (naf)
        execution_details += " naf=" + std::to_string(window) +
            " naf_encoding=" + (naf->packed() ? "packed" : "dense");
    ecm_stage1::log_execution_details(opt, "cpu", execution_details);

    Stage1Progress progress;
    opt.stage1_t0_ms = stage1_now_ms();
    opt.stage1_curves = curves;
    reset_progress(curves);
    // A restart with fewer threads can leave valid saved batches waiting in
    // the queue. Credit those before sampling the first live batch. Mixed
    // groups are credited only when their execution path accepts the resume.
    if (use_ckpt && any_resumed) {
        const uint32_t width = use_ibdwt ? ibdwt_lanes : use_simd ? IFMA_LANES : 1;
        CurveOutcome scratch;
        ecm_edwards::Integer factor;
        for (uint32_t first = 0; first < curves;) {
            const auto count = (std::min)(width, curves - first);
            const auto cursor = saved_steps.empty() ? 0 : saved_steps[first];
            if (cursor && naf && cursor < naf->size()) {
                const auto begin = saved_steps.begin() + first;
                if (std::all_of(begin, begin + count, [cursor](auto value){return value == cursor;}))
                    restore_progress(first, count, double(cursor) / naf->size());
            } else {
                uint32_t k = 0;
                int status = 0;
                while (k < count && edwards_completed_read(checkpoint, first+k, sigmas[first+k],
                            N, uint64_t(B1), factor.v, status, scratch)) ++k;
                if (k == count) complete_progress(first, count, true);
            }
            first += count;
        }
    }
    std::vector<uint32_t>().swap(saved_steps);
    bool aborted = false;
    bool failed = false;
    if (curves == 1 && !use_simd && !use_gwnum && !use_ibdwt) {
        for (uint32_t i = 0; i < curves; i++) {
            const int rc = edwards_run_one_curve(checkpoint, N, s, opt, B1, B2, i, sigmas[i],
                                                 curves, factors[i], ckpt_paths[i], outcomes[i],
                                                 naf.get(), window);
            if (rc == 1) {
                array_found[i] = ECM_FACTOR_FOUND_STEP1;
                if (!validate_stage1_factor(N, factors[i])) {
                    failed = true;
                    aborted = true;
                    break;
                }
                if (opt.execution.verbose) {
                    std::cout << "  curve " << i << " sigma=" << sigmas[i] << " -> factor found"
                              << std::endl;
                }
            } else if (rc < 0) {
                failed = true;
                std::cerr << "  curve " << i << " sigma=" << sigmas[i]
                          << " -> Edwards stage-1 internal error" << std::endl;
                aborted = true;
                break;
            } else if (rc == 2) {
                aborted = true;
                break;
            }
        }
        if (!aborted) complete_progress(0, 1);
    } else {
        EdwardsWorkerCtx wctx;
        wctx.N = N;
        wctx.s = s;
        wctx.naf = naf.get();
        wctx.window = window;
        wctx.opt = &opt;
        wctx.checkpoint = &checkpoint;
        wctx.use_simd = use_simd;
        wctx.use_ibdwt = use_ibdwt;
        wctx.ibdwt_exponent = ibdwt_exponent;
        wctx.ibdwt_lanes = ibdwt_lanes;
        wctx.gw_target = use_gwnum ? &target : nullptr;
        wctx.wide_ifma = use_simd && wide;
        /* ---- backend startup information ---- */
        {
            char sbuf[160];
            if (use_ibdwt) {
                snprintf(sbuf, sizeof(sbuf),
                         "simd_ibdwt (%s: %u curves per batch, 1 thread/batch, M%u, dict w=%d)",
                         ibdwt_edwards_isa_name(), ibdwt_lanes, ibdwt_exponent, window);
            } else {
                snprintf(sbuf, sizeof(sbuf),
                         "simd (AVX512-IFMA: 8 curves per batch, 1 thread/batch, dict w=%d)",
                         window);
            }
            ecm_ts_fprintf(stdout, "CPU implementation : %s\n",
                           (use_simd || use_ibdwt) ? sbuf : use_gwnum ? "GWNUM 31.6 (Edwards NAF)"
                           : wide ? "gmp (scalar mpz, 1 curve/thread)" : "gmp (scalar mpn, 1 curve/thread)");
            ecm_ts_fprintf(stdout, "N / s           : %zu bit N, %zu bit s\n", modulus_bits,
                           mpz_sizeinbase(s, 2));
            if (use_simd || use_ibdwt) {
                const uint32_t lane_step = use_ibdwt ? ibdwt_lanes : IFMA_LANES;
                const uint32_t batches = (curves + lane_step - 1u) / lane_step;
                const uint32_t busy = batches < nthreads ? batches : nthreads;
                ecm_ts_fprintf(stdout,
                               "work split      : %u batch(es) of %u curves -> %u thread(s) busy "
                               "(%u requested)%s\n",
                               batches, lane_step, busy, nthreads,
                               busy < nthreads ? "  [raise --gpucurves for more parallelism]" : "");
            }
            if (!opt.execution.affinity_cpus.empty()) {
                std::string a;
                for (size_t i = 0; i < opt.execution.affinity_cpus.size(); i++) {
                    if (i)
                        a += ",";
                    a += std::to_string(opt.execution.affinity_cpus[i]);
                }
                ecm_ts_fprintf(stdout, "affinity        : %s (worker t -> cpu[%s][t %% %zu])\n",
                               a.c_str(), a.c_str(), opt.execution.affinity_cpus.size());
            } else {
                ecm_ts_fprintf(stdout, "affinity        : %s\n", opt.execution.worker_cpu_count ?
                               "shared worker CPU pool" : "none (OS scheduler)");
            }
            fflush(stdout);
        }
        /* 进度条: 照 CUDA stage-1 host 的样式, prefix 换成 stage1 */
        opt.stage1_t0_ms = stage1_now_ms();
        opt.stage1_curves = curves;
        wctx.B1 = B1;
        wctx.B2 = B2;
        wctx.curves = curves;
        wctx.sigmas = sigmas.data();
        wctx.ckpt_paths = ckpt_paths.data();
        wctx.factors = factors;
        wctx.array_found = array_found;
        wctx.outcomes = outcomes;
        std::atomic<uint32_t> next(0);
        std::atomic<int> aborted_flag(0);
        wctx.next = &next;
        wctx.aborted = &aborted_flag;

        std::vector<std::future<void>> pool;
        pool.reserve(nthreads);
        for (uint32_t t = 0; t < nthreads; t++)
            pool.push_back(std::async(std::launch::async, [&wctx, t]() {
                const ecm_platform::ScopedBatchAffinity binding(wctx.opt->execution.affinity_cpus, t);
                try {
                    edwards_worker(&wctx);
                } catch (const std::bad_alloc&) {
                    wctx.aborted->fetch_or(4, std::memory_order_relaxed);
                }
            }));
        for (auto& th : pool)
            th.get();
        const int stopped = aborted_flag.load(std::memory_order_relaxed);
        if (stopped & 4) {
            progress.finish();
            ecm_ts_fprintf(stderr, "ERROR: CPU Edwards memory: worker allocation failed after preflight\n");
            return result;
        }
        failed = (stopped & 2) != 0;
        aborted = stopped != 0;
    }

    if (use_gwnum) target.report_loop("e", nthreads, window);
    if (!aborted)
        report_progress();
    progress.finish();
    if (aborted) {
        ecm_ts_fprintf(stdout, "stage-1 incomplete; checkpoints retained\n");

        if (!failed)
            result.stop();
        return result;
    }

    result.completion = ComputationResult::Completion::Completed;
    result.failure = ecm_stage1::FailureSource::None;
    result.legacy_code = ECM_NO_FACTOR_FOUND;
    result.validate(N);

    if (!use_ibdwt && !any_resumed && curves > 0 && B1 >= 2 && !opt.execution.ntt.tune_file.empty()) {
        const bool all_clean = std::all_of(statuses.begin(), statuses.end(),
                                           [](int st) { return st == ECM_NO_FACTOR_FOUND; }) &&
                               std::all_of(result.curves.begin(), result.curves.end(),
                                           [](const CurveOutcome& c) { return c.kind == CurveKind::Stage2Point; });
        const double elapsed_s = double(stage1_now_ms() - opt.stage1_t0_ms) / 1000.0;
        if (all_clean && elapsed_s >= 0.05) {
            ecm_cpu_stage1_runtime::Row row;
            row.cpu = get_cpu_name();
            row.impl = use_ibdwt ? "simd_ibdwt" : use_simd ? "ifma" : use_gwnum ? "gwnum" : "scalar";
            row.isa = use_simd ? "AVX-512IFMA" : "";
            row.curve = "edwards";
            row.reference_bits = modulus_bits;
            row.arithmetic_bits = use_ibdwt ? (ibdwt_exponent ? uint64_t(ibdwt_exponent) : modulus_bits)
                                : use_gwnum ? (target.exponent ? uint64_t(target.exponent) : modulus_bits)
                                            : modulus_bits;
            row.b1 = uint64_t(B1);
            row.threads = nthreads;
            row.lanes = use_ibdwt ? ibdwt_lanes : use_simd ? uint32_t(IFMA_LANES) : 1u;
            row.seconds_per_curve = elapsed_s / double(curves);
            row.curves = curves;
            try {
                ecm_cpu_stage1_runtime::record(std::filesystem::u8path(opt.execution.ntt.tune_file), row);
            } catch (const std::exception& e) {
                ecm_ts_fprintf(stderr, "WARNING: failed to record cpu_stage1_runtime tune: %s\n", e.what());
            }
        }
    }
    return result;
}

} // namespace ecm_cpu_stage1
