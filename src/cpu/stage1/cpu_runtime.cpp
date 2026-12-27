#include "ecm/stage1/progress.h"
#include "cpu_runtime.h"
#include "ecm/stage1/task.h"
#include "../gwnum/gwnum_curve.h"
#include "edwards/ibdwt_edwards.h"
#include "cpu/arithmetic/ifma/modular_ifma.h"
#include "ecm/platform/cpu_isa.h"
#include "ecm/platform/logging.h"
#include "../../../include/indicators/indicators.hpp"
#include <chrono>
#include <map>
#include <cstdio>
#ifdef _WIN32
#include <windows.h>
#include <intrin.h>
#endif
namespace ecm_cpu_stage1 {
using ecm_stage1::stage1_now_ms;
using ecm_stage1::stdout_is_tty_local;
std::mutex g_stage1_out_mutex;


ecm_stage1::CpuImplementationCapabilities probe_cpu_implementation_capabilities(
    mpz_srcptr modulus, const ecm_stage1::Stage1Identity& identity, double b1,
    ecm_stage1::CurveModel curve) {
    const auto modulus_bits = mpz_sizeinbase(modulus, 2);
    const bool odd = mpz_cmp_ui(modulus, 1) > 0 && mpz_odd_p(modulus);
    const bool can_fold = odd && modulus_bits >= 64 && mpz_scan0(modulus, 0) == modulus_bits;
    const bool ibdwt_isa = ibdwt_edwards_available();
    return {
        driver_simd_isa_ok() != 0,
        odd,
        can_fold,
        b1 >= 2 && b1 <= UINT32_MAX,
        curve == ecm_stage1::CurveModel::Edwards ? edwards_stage1_gwnum_load_error
                                                 : mont_stage1_gwnum_load_error,
        ibdwt_isa,
        ibdwt_isa ? ibdwt_edwards_mersenne_bits(modulus, identity) : 0u,
        ibdwt_isa ? ibdwt_edwards_lanes() : 0u};
}

bool freeze_cpu_implementation_policy(const ecm_stage1::Stage1Request& request,
                                      ecm_stage1::Selection& selection) {
    const auto modulus = request.modulus;
    const auto modulus_bits = mpz_sizeinbase(modulus, 2);
    const auto capability = probe_cpu_implementation_capabilities(
        modulus, request.options.identity, request.b1, selection.curve);
    std::string decisions;
    const auto implementation = ecm_stage1::resolve_cpu_implementation_policy(
        selection, modulus_bits, request.curves, capability, decisions);
    ecm_ts_fprintf(implementation ? stdout : stderr,
                   "%sCPU Stage1 selection: curve=%s bits=%zu %s\n",
                   implementation ? "" : "ERROR: no usable ",
                   ecm_stage1::curve_model_name(selection.curve), modulus_bits, decisions.c_str());
    if (!implementation) return false;
    selection.cpu_implementation = *implementation;
    selection.cpu_implementation_rules.clear();
    return true;
}

int to_ifma_field_mode(ecm_stage1::SimdReduction reduction) {
    switch (reduction) {
    case ecm_stage1::SimdReduction::Auto:
        return IFMA_FIELD_AUTO;
    case ecm_stage1::SimdReduction::Montgomery:
        return IFMA_FIELD_MONT;
    case ecm_stage1::SimdReduction::MersenneFold:
        return IFMA_FIELD_MERS;
    }
    return IFMA_FIELD_AUTO;
}

static indicators::ProgressBar* g_stage1_bar = nullptr;

/* ---------------------------------------------------------------------------
 * 速率显示使用与 CUDA 相同的时间窗口；work 单位为曲线，可为批内进度的小数。
 * TTY 与非 TTY 两种输出: 终端里原地 \r 更新; 重定向到日志时按衰减节奏打
 *     整行 (前 3 次、之后 10/100/1000/10000 的倍数), 否则日志会被刷爆。
 * work 单位是"曲线"(可为小数, 批内按 bit 比例折算), 与总曲线数同一量纲。
 * ------------------------------------------------------------------------- */
namespace {
CurveProgress task;
ecm_stage1_gpu_progress::SpeedWindow speed;
double started_at = 0, last_sample = 0, last_work = 0, last_line = 0;
unsigned lines = 0;
bool reported_terminal = false;
}

/* 重定向到日志时的打印节奏 (与 CUDA 的 emit_progress_line 一致) */
static bool emit_progress_line(unsigned n) {
    return (n < 3u) || (n < 30u && n % 10u == 0u) || (n < 500u && n % 100u == 0u) ||
           (n < 5000u && n % 1000u == 0u) || (n % 10000u == 0u);
}

/* ASCII 进度条 (日志模式下用, 与 CUDA print_progress 的条形一致) */
static const char* progress_bar_ascii(double pct) {
    static char bar[41];
    const int width = 40;
    int filled = (int)(width * (pct / 100.0));
    if (filled < 0)
        filled = 0;
    if (filled > width)
        filled = width;
    for (int i = 0; i < width; i++)
        bar[i] = (i < filled) ? '=' : ' ';
    bar[width] = '\0';
    if (filled > 0 && filled < width)
        bar[filled - 1] = '>';
    return bar;
}

namespace {
struct VisibleBatch {
    std::string curves;
    uint32_t count = 0;
    bool updated = false;
    double fraction = 0, eta = -1;
};
std::map<uint32_t, VisibleBatch> active_batches;
}

BatchProgress::~BatchProgress() {
    if (first_id_) {
        std::lock_guard<std::mutex> lock(g_stage1_out_mutex);
        active_batches.erase(first_id_);
    }
}

void BatchProgress::sample(double fraction, uint32_t first, uint32_t count,
                           const bool* inactive, const uint32_t* indices) {
    if (!(fraction >= 0 && fraction <= 1)) return;
    const double now = double(stage1_now_ms()) / 1000.;
    // The first observation can already include work restored from a checkpoint.
    if (first_fraction_ < 0) {
        first_fraction_ = fraction;
        first_time_ = now;
    }
    std::string ids;
    uint32_t width = 0;
    const bool registering = !first_id_;
    for (uint32_t lane = 0; lane < count; ++lane) {
        if (inactive && inactive[lane]) continue;
        const auto id = indices ? indices[lane] : first + lane;
        task.advance(id, fraction);
        if (registering) {
            if (!width) first_id_ = id + 1;
            else ids += ',';
            ids += std::to_string(id + 1);
        }
        ++width;
    }
    if (!width) return;
    auto& visible_batch = active_batches[first_id_];
    if (registering) {
        visible_batch.curves = std::move(ids);
        visible_batch.count = width;
    }
    if (fraction < visible_batch.fraction) return;
    visible_batch.updated = visible_batch.updated || fraction > visible_batch.fraction;
    visible_batch.fraction = fraction;
    const double elapsed = now - first_time_;
    const double delta = fraction - first_fraction_;
    visible_batch.eta = fraction == 1 ? 0 : elapsed >= 0.05 && delta > 0
        ? elapsed * (1 - fraction) / delta : -1;
}

void reset_progress(uint32_t total) {
    task = CurveProgress(total);
    active_batches.clear();
    speed = ecm_stage1_gpu_progress::SpeedWindow();
    started_at = last_sample = double(stage1_now_ms()) / 1000.;
    last_line = -1e9;
    last_work = 0;
    lines = 0;
    reported_terminal = false;
}

void restore_progress(uint32_t first, uint32_t count, double fraction, const bool* inactive) {
    std::lock_guard<std::mutex> lock(g_stage1_out_mutex);
    for (uint32_t i = 0; i < count; ++i)
        if (!inactive || !inactive[i]) task.advance(first + i, fraction, true);
}

void complete_progress(uint32_t first, uint32_t count, bool restored, const uint32_t* indices) {
    std::lock_guard<std::mutex> lock(g_stage1_out_mutex);
    // Remove the live row and confirm all lanes in the same snapshot.
    if (!restored && count) active_batches.erase(first + 1);
    for (uint32_t i = 0; i < count; ++i) task.finish(indices ? indices[i] : first + i, restored);
    if (!restored && task.completed() < task.total()) report_progress();
}

void report_progress() {
    const auto total = task.total();
    if (!total || reported_terminal) return;
    const auto done = task.completed();
    const double now = double(stage1_now_ms()) / 1000.;
    const bool terminal = done == total;
    reported_terminal = terminal;
    const bool tty = stdout_is_tty_local();
    if (!terminal && now - last_line < (tty ? .05 : .2) && !emit_progress_line(++lines)) return;
    last_line = now;
    uint32_t active = 0;
    double longest = 0;
    bool known = true, sampled = true;
    for (const auto& entry : active_batches) {
        const auto& batch = entry.second;
        active += batch.count;
        known = known && batch.eta >= 0;
        longest = std::max(longest, batch.eta);
        sampled = sampled && batch.updated;
    }
    // Use one wall-clock interval for the whole worker. Coalesce staggered
    // callbacks before feeding the latest-sample (zero window) mode.
    const double dt = now - last_sample;
    if ((sampled || terminal) && dt >= .05 && task.earned() > last_work) {
        speed.add(task.earned() - last_work, dt * 1000);
        last_sample = now;
        last_work = task.earned();
        for (auto& entry : active_batches) entry.second.updated = false;
    }
    const double pct = 100 * task.work() / total;
    const double avg = speed.speed() * 1000;
    const double per_curve_s = avg > 0 ? 1 / avg : 0;
    const double elapsed_s = now - started_at;
    const double remaining_s = task.eta(avg, active, longest, known);
    char eta[48];
    if (remaining_s < 0) std::snprintf(eta,sizeof(eta),"--");
    else std::snprintf(eta,sizeof(eta),"%.1fs",remaining_s);

    if (!tty) {
        std::string batch;
        for (const auto& entry : active_batches) {
            if (done >= total) break;
            const auto& visible_batch = entry.second;
            batch += " batch_curves=" + visible_batch.curves +
                " batch_pct=" + std::to_string(100 * visible_batch.fraction);
            if (visible_batch.eta >= 0)
                batch += " batch_eta=" + std::to_string(visible_batch.eta);
        }
        ecm_ts_fprintf(stdout,
                       "stage1: [%s] %.1f%%  %u/%u (~%.2f s/curve)  "
                       "elapsed %.1fs  ETA %s equivalent=%.8f%s\n",
                       progress_bar_ascii(pct), pct, done, total, per_curve_s, elapsed_s,
                       eta, task.work(), batch.c_str());
        return;
    }

    if (!g_stage1_bar)
        return;
    try {
        g_stage1_bar->set_progress((float)pct);
        char postfix[200];
        snprintf(postfix, sizeof(postfix),
                 "%.1f%%  %u/%u (~%.2f s/curve)  elapsed %.1fs  ETA %s", pct, done, total,
                 per_curve_s, elapsed_s, eta);
        g_stage1_bar->set_option(indicators::option::PostfixText{postfix});
        if (done >= (double)total)
            g_stage1_bar->mark_as_completed();
    } catch (...) {
        /* 进度条永远不能影响 stage-1 的正确性 */
    }
}

/* ---------------------------------------------------------------------------
 * 进度条对象: Edwards 与 Montgomery 各跑一个 stage-1 任务, 所以做成 create/destroy
 * 一对, 由 run_*_stage1 自己持有。g_stage1_bar 只是给 worker 回调看的"当前条",
 * destroy 里必须清空 —— 否则调用方返回后它还指着已析构的局部对象。
 *
 * 只对 TTY 建条: 重定向到日志时 report_progress() 走 ASCII 整行输出, 不需要
 * 终端控制序列 (建条本身也会往 stdout 写东西, 日志里会多出垃圾)。
 * ------------------------------------------------------------------------- */
static indicators::ProgressBar* stage1_bar_create() {
    if (!stdout_is_tty_local())
        return nullptr;
    auto* bar = new indicators::ProgressBar{
        indicators::option::BarWidth{40},
        indicators::option::Start{"["},
        indicators::option::Fill{"="},
        indicators::option::Lead{">"},
        indicators::option::Remainder{" "},
        indicators::option::End{"]"},
        indicators::option::PrefixText{"stage1: "},
        indicators::option::PostfixText{""},
        indicators::option::ShowElapsedTime{true},
        indicators::option::ShowRemainingTime{true},
        indicators::option::ForegroundColor{indicators::Color::cyan},
        indicators::option::FontStyles{
            std::vector<indicators::FontStyle>{indicators::FontStyle::bold}}};
    g_stage1_bar = bar;
    return bar;
}

static void stage1_bar_destroy(indicators::ProgressBar* bar) {
    g_stage1_bar = nullptr;
    if (!bar)
        return;
    try {
        bar->mark_as_completed();
    } catch (...) {
    }
    delete bar;
}

/* 批内进度: bits 粒度, 把"已完成曲线 + 本批已跑比例 × 批大小"折算成总进度。
   同时承担 checkpoint: 每 ckpt_ms(或收到 SIGINT) 就按 lane 把当前点落盘, 存档格式
   与标量路径**完全相同**, 所以后续用标量或 SIMD 续跑都能读。 */
#if defined(_MSC_VER)
// AVX512-F + DQ + IFMA 且 OS 已启用 zmm/opmask 状态 (XCR0) 才允许进 simd_edwards。
// 必须在基线 TU 里探测: simd_*.cpp 是 /arch:AVX512 编的, 在它内部执行任何代码都可能
// 让编译器在探测前就发出 AVX512 指令。
int driver_simd_isa_ok(void) {
    constexpr uint32_t kRequired = ecm_platform::kCpuIsaAvx | ecm_platform::kCpuIsaAvx2 |
                                   ecm_platform::kCpuIsaAvx512F | ecm_platform::kCpuIsaAvx512Dq |
                                   ecm_platform::kCpuIsaAvx512Ifma;
    if (!ecm_platform::cpu_isa_allows(kRequired))
        return 0;
    int r[4] = {0, 0, 0, 0};
    __cpuid(r, 0);
    if (r[0] < 7)
        return 0;
    __cpuidex(r, 1, 0);
    if (!((r[2] >> 27) & 1) || !((r[2] >> 28) & 1))
        return 0; /* OSXSAVE, AVX */
    const unsigned long long xcr0 = _xgetbv(0);
    if ((xcr0 & 0xE6ULL) != 0xE6ULL)
        return 0; /* opmask+ZMM_Hi256+Hi16_ZMM */
    __cpuidex(r, 7, 0);
    return (((r[1] >> 16) & 1) && ((r[1] >> 17) & 1) && ((r[1] >> 21) & 1)) ? 1 : 0;
}
#else
int driver_simd_isa_ok(void) {
    return 0;
} /* 非 MSVC 由 CMake 侧保证 */
#endif

Stage1Progress::Stage1Progress() : bar_(stage1_bar_create()) {
}

Stage1Progress::~Stage1Progress() {
    finish();
}

void Stage1Progress::finish() noexcept {
    stage1_bar_destroy(bar_);
    bar_ = nullptr;
}
} // namespace ecm_cpu_stage1
