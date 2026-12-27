#include "ibdwt_edwards.h"

#include "../../../common/curve/edwards_init.h"
#include "ecm/platform/logging.h"
#include "ecm/stage1/mersenne_target.h"
#include "ecm_edwards_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace ecm_cpu_stage1 {

bool ibdwt_edwards_available() noexcept {
    return ecm_cpu::ibdwt::detect_isa() != ecm_cpu::ibdwt::SimdIsa::None;
}

ecm_cpu::ibdwt::SimdIsa ibdwt_edwards_isa() noexcept {
    return ecm_cpu::ibdwt::detect_isa();
}

uint32_t ibdwt_edwards_lanes() noexcept {
    return ecm_cpu::ibdwt::isa_lanes(ecm_cpu::ibdwt::detect_isa());
}

const char* ibdwt_edwards_isa_name() noexcept {
    return ecm_cpu::ibdwt::isa_name(ecm_cpu::ibdwt::detect_isa());
}

uint32_t ibdwt_edwards_mersenne_bits(mpz_srcptr target, const ecm_stage1::Stage1Identity& identity) {
    if (!target || mpz_cmp_ui(target, 1) <= 0) return 0;
    const size_t target_bits = mpz_sizeinbase(target, 2);
    const bool is_cofactor = !identity.handoff_factors.empty();
    const auto valid_width = [target_bits, is_cofactor](size_t p) {
        if (p < ecm_cpu::ibdwt::kMinExponent || p > ecm_cpu::ibdwt::kMaxExponent) return false;
        if (is_cofactor && p > (target_bits * 3) / 2) return false;
        return ecm_cpu::ibdwt::select_dwt_shape(static_cast<uint32_t>(p)).has_value();
    };
    return ecm_stage1::mersenne_arithmetic_bits(target, identity, /*allow_cofactor=*/true, valid_width);
}

int ibdwt_edwards_auto_window(uint32_t exponent, double b1, uint32_t lanes,
                              uint32_t workers, double curve_memory_mib,
                              uint64_t worker_memory_mib,
                              bool explicit_worker_limit) noexcept {
    int w = 10;
    if (b1 < 5000.0) w = 6;
    else if (b1 < 10000.0) w = 7;
    else if (b1 < 20000.0) w = 8;
    else if (b1 < 50000.0) w = 9;

    // Keep per-batch and aggregate TableArena footprints bounded:
    // By default (curve_memory_mib == 0), allow up to 8 MiB/curve (64 MiB for 8-lane
    // AVX-512, 32 MiB for 4-lane AVX2) and 224 MiB aggregate across workers to avoid
    // multi-core TLB/DRAM contention. Explicit user budgets override these soft caps.
    if (const auto shape = ecm_cpu::ibdwt::select_dwt_shape(exponent)) {
        const uint64_t entry_bytes = uint64_t{3} * shape->half * 2 * lanes * sizeof(double);
        const uint64_t active_workers = workers > 0 ? workers : 1;
        constexpr uint64_t kMiB = uint64_t{1024} * 1024;
        const uint64_t per_batch_limit = curve_memory_mib > 0.0
            ? static_cast<uint64_t>(std::floor(curve_memory_mib * double(lanes) * double(kMiB)))
            : uint64_t{8} * lanes * kMiB;
        const uint64_t total_limit = explicit_worker_limit
            ? (worker_memory_mib > 0 ? worker_memory_mib * kMiB : UINT64_MAX)
            : uint64_t{224} * kMiB;
        const int min_auto_w = (curve_memory_mib > 0.0 || (explicit_worker_limit && worker_memory_mib > 0)) ? 3 : 6;
        while (w > min_auto_w) {
            const uint64_t per_worker = (uint64_t{1} << (w - 2)) * entry_bytes;
            if (per_worker <= per_batch_limit &&
                (total_limit == UINT64_MAX || per_worker <= total_limit / active_workers)) {
                break;
            }
            --w;
        }
    }
    return w;
}

int ibdwt_edwards_run_batch(mpz_srcptr target_n, uint32_t exponent,
                            const ecm_edwards::CurveSeed* const* seeds, uint32_t lanes,
                            const EdwardsNafPlan& naf,
                            size_t resume_digit, const mpz_t* rx0, const mpz_t* ry0, const mpz_t* rz0,
                            size_t progress_stride, ecm_cpu::ibdwt::EdwardsProgressFn progress,
                            void* progress_ctx,
                            mpz_t* Qx, mpz_t* Qz, mpz_t* factor,
                            IbdwtEdwardsRunInfo* info_out) {
    using namespace ecm_cpu::ibdwt;
    const SimdIsa isa = detect_isa();
    if (isa == SimdIsa::None || lanes == 0 || lanes != isa_lanes(isa) || !seeds) {
        return -1;
    }

    mpz_t ring_mod;
    mpz_init(ring_mod);
    make_mersenne_modulus(exponent, ring_mod);

    mpz_t d_arr[kIbdwtMaxLanes], px_arr[kIbdwtMaxLanes], py_arr[kIbdwtMaxLanes];
    mpz_t out_rx[kIbdwtMaxLanes], out_ry[kIbdwtMaxLanes], out_rz[kIbdwtMaxLanes];
    for (uint32_t k = 0; k < lanes; ++k) {
        mpz_init_set(d_arr[k], seeds[k]->d.v);
        mpz_init_set(px_arr[k], seeds[k]->x.v);
        mpz_init_set(py_arr[k], seeds[k]->y.v);
        mpz_init(out_rx[k]);
        mpz_init(out_ry[k]);
        mpz_init(out_rz[k]);
    }

    auto cleanup = [&]() {
        for (uint32_t k = 0; k < lanes; ++k) {
            mpz_clear(d_arr[k]);
            mpz_clear(px_arr[k]);
            mpz_clear(py_arr[k]);
            mpz_clear(out_rx[k]);
            mpz_clear(out_ry[k]);
            mpz_clear(out_rz[k]);
        }
        mpz_clear(ring_mod);
    };

    constexpr uint32_t kMaxRetries = 4;
    BatchStatus status = BatchStatus::Roundoff;
    EdwardsBatchMetrics metrics{};
    SimdDwtShape used_shape{};
    uint32_t used_retry = 0;

    for (uint32_t retry = 0; retry < kMaxRetries; ++retry) {
        const auto shape = select_dwt_shape(exponent, 0.0f, retry);
        if (!shape) {
            status = BatchStatus::Roundoff;
            break;
        }
        used_shape = *shape;
        used_retry = retry;
        const DwtScalarPlan plan = DwtScalarPlan::build(exponent, *shape);

        EdwardsBatchRequest req{};
        req.plan = &plan;
        req.ring_mod = ring_mod;
        req.target_n = target_n;
        req.naf = &naf;
        req.lanes = lanes;
        req.d = d_arr;
        req.px = px_arr;
        req.py = py_arr;
        req.resume_digit = resume_digit;
        req.rx0 = rx0;
        req.ry0 = ry0;
        req.rz0 = rz0;
        req.progress_stride = progress_stride;
        req.progress = progress;
        req.progress_ctx = progress_ctx;
        req.out_rx = out_rx;
        req.out_ry = out_ry;
        req.out_rz = out_rz;

        metrics = {};
        status = (isa == SimdIsa::Avx512)
            ? edwards_stage1_avx512(req, metrics)
            : edwards_stage1_avx2(req, metrics);

        if (status != BatchStatus::Roundoff) break;
        ecm_ts_fprintf(stderr,
                       "WARNING: CPU SimdIbdwt M%u roundoff %.6f at FFT=%zu (%s); retrying larger FFT (step %u)\n",
                       exponent, metrics.failed_roundoff, shape->n, isa_name(isa), retry + 1);
    }

    if (status == BatchStatus::Stopped) {
        cleanup();
        return 1;
    }
    if (status == BatchStatus::SetupNonUnit) {
        cleanup();
        return -4;
    }
    if (status == BatchStatus::OutOfMemory) {
        cleanup();
        return -3;
    }
    if (status != BatchStatus::Ok) {
        cleanup();
        return -1;
    }

    // Map final projective Edwards point (Rx:Ry:Rz) to Montgomery (Qx:Qz) = (Rz+Ry : Rz-Ry) mod N.
    mpz_t ry_n, rz_n, g;
    mpz_inits(ry_n, rz_n, g, NULL);
    for (uint32_t k = 0; k < lanes; ++k) {
        mpz_mod(ry_n, out_ry[k], target_n);
        mpz_mod(rz_n, out_rz[k], target_n);

        mpz_add(Qx[k], rz_n, ry_n);
        mpz_mod(Qx[k], Qx[k], target_n);

        mpz_sub(Qz[k], rz_n, ry_n);
        mpz_mod(Qz[k], Qz[k], target_n);
        if (mpz_sgn(Qz[k]) < 0) mpz_add(Qz[k], Qz[k], target_n);

        mpz_gcd(g, Qz[k], target_n);
        if (mpz_cmp_ui(g, 1) > 0 && mpz_cmp(g, target_n) < 0) {
            mpz_set(factor[k], g);
        } else {
            mpz_set_ui(factor[k], 1);
        }
    }
    mpz_clears(ry_n, rz_n, g, NULL);

    if (info_out) {
        info_out->fft_len = used_shape.n;
        info_out->odd_m = used_shape.odd_m;
        info_out->lanes = lanes;
        info_out->isa = isa_name(isa);
        info_out->max_roundoff = metrics.max_roundoff;
        info_out->ffts = metrics.ffts;
        info_out->retries = used_retry;
    }

    cleanup();
    return 0;
}

} // namespace ecm_cpu_stage1
