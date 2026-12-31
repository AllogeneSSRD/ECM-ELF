// Included by src/cpu/stage2/gwpoly.cpp inside namespace ecm_gwpoly.
// Implements Prime95-compatible P-1 Stage 2 RLP-Chirp polymult evaluation.

#include "../../common/stage2/pm1_plan.h"
#include <numeric>

namespace gw_pm1_core {
using Clock = std::chrono::steady_clock;

inline double elapsed_s(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

inline int effective_isa_flags() {
    ecm_gwnum_isa::ensure_cpu_detected();
    int flags = ecm_gwnum_isa::effective_cpu_flags(CPU_FLAGS);
#ifdef ECM_GWPOLY_TEST_NO_AVX512
    flags &= ~(CPU_AVX512F | CPU_AVX512PF | CPU_AVX512DQ | CPU_AVX512VL);
#endif
    if ((flags & CPU_SSE2) == 0)
        throw std::runtime_error(ecm_gwnum_isa::kSse2DisabledMessage);
    return flags;
}

inline void format_isa(int flags, char out[16]) {
    const char* isa = (flags & CPU_AVX512F) ? "AVX-512"
                    : (flags & CPU_FMA3)    ? "FMA3"
                    : (flags & CPU_AVX)     ? "AVX"
                                            : "SSE2";
    std::snprintf(out, 16, "%s", isa);
}

inline void tune_pm1_polymult(pmhandle& pm, unsigned threads) {
    const int l2 = std::max(256, CPU_L2_CACHE_SIZE);
    const int l3 = std::max(6144, CPU_L3_CACHE_SIZE);
    polymult_default_tuning(&pm, l2, l3);
    // Align with ECM-ELF's verified FMA3/AVX2/AVX-512 cache unit fix.
    const uint64_t l2_elems = uint64_t(l2) * 1024ull / sizeof(double);
    const uint64_t l3_elems = uint64_t(l3) * 1024ull / sizeof(double);
    if (pm.two_pass_start && pm.two_pass_start > l2_elems / 4)
        pm.two_pass_start = static_cast<uint32_t>(std::max<uint64_t>(256, l2_elems / 4));
    if (pm.max_pass2_size && pm.max_pass2_size > l2_elems / 8)
        pm.max_pass2_size = static_cast<uint32_t>(std::max<uint64_t>(128, l2_elems / 8));
    if (threads > 1) {
        if (pm.mt_ffts_start > l3_elems) pm.mt_ffts_start = l3_elems;
        pm.mt_ffts_end = UINT64_MAX;
    }
}

struct GwSession {
    gwhandle gw{};
    pmhandle pm{};
    bool gw_ready = false;
    bool pm_ready = false;
    unsigned tuned_ordinal = 0;
    int available_flags = 0;

    GwSession() = default;
    GwSession(const GwSession&) = delete;
    GwSession& operator=(const GwSession&) = delete;

    void reset() {
        if (pm_ready) {
            polymult_done(&pm);
            pm_ready = false;
        }
        if (gw_ready) {
            std::lock_guard<std::mutex> lock(ecm_gwnum_isa::gw_setup_mutex());
            gwdone(&gw);
            gw_ready = false;
        }
        tuned_ordinal = 0;
    }

    ~GwSession() { reset(); }

    bool setup(uint64_t exponent, unsigned extra_steps, unsigned threads,
               const ecm_gw_fft_layout* layouts, uint32_t layout_count,
               bool info_only, bool init_pm) {
        reset();
        available_flags = effective_isa_flags();
        auto do_init = [&](unsigned extra, const ecm_gw_fft_layout* layout) -> int {
            std::lock_guard<std::mutex> lock(ecm_gwnum_isa::gw_setup_mutex());
            gwinit(&gw);
            gw_ready = true;
            gw.cpu_flags &= available_flags;
            if (info_only) gwset_information_only(&gw);
            gwset_using_polymult(&gw);
            gwset_num_threads(&gw, 1);
            gwclear_use_benchmarks(&gw);
            gwset_polymult_safety_margin(&gw, 0.0f);
            gwset_larger_fftlen_count(&gw, extra);
            gwset_will_error_check(&gw);
            if (layout) {
                gwset_minimum_fftlen(&gw, static_cast<unsigned long>(layout->length));
                gw.bench_pick_nth_fft = layout->ordinal;
            }
            return gwsetup(&gw, 1.0, 2, static_cast<unsigned long>(exponent), -1);
        };
        if (do_init(extra_steps, nullptr) != 0) {
            reset();
            return false;
        }
        if (!info_only && layouts && layout_count && !gw.ZERO_PADDED_FFT && !gw.GENERAL_MMGW_MOD) {
            for (uint32_t i = 0; i < layout_count; ++i) {
                if (layouts[i].length == gw.FFTLEN && layouts[i].ordinal && layouts[i].ordinal <= 256) {
                    const auto target_len = gw.FFTLEN;
                    reset();
                    if (do_init(0, &layouts[i]) == 0 && !gw.bench_pick_nth_fft &&
                        !gw.ZERO_PADDED_FFT && !gw.GENERAL_MMGW_MOD &&
                        gw.FFTLEN == target_len &&
                        gw_same_fft_layout(gw_fft_layout(gw, layouts[i].ordinal), layouts[i])) {
                        tuned_ordinal = layouts[i].ordinal;
                    } else {
                        reset();
                        if (do_init(extra_steps, nullptr) != 0) {
                            reset();
                            return false;
                        }
                    }
                    break;
                }
            }
        }
        if (!info_only) {
            gwerror_checking(&gw, 1);
            gwuser_init_FFT1(&gw);
        }
        if (init_pm) {
            polymult_init(&pm, &gw);
            pm_ready = true;
            polymult_set_cpu_flags(&pm, available_flags);
            polymult_set_max_num_threads(&pm, std::max(1u, threads));
            tune_pm1_polymult(pm, std::max(1u, threads));
        }
        return true;
    }

    void fill_description(char desc[256], char isa[16]) const {
        gwfft_description(const_cast<gwhandle*>(&gw), desc);
#ifdef ECM_GW_FFT_BUILD
        if (tuned_ordinal) {
            const size_t n = std::strlen(desc);
            std::snprintf(desc + n, 256 - n, ", tune_impl=%s/%u", ECM_GW_FFT_BUILD, tuned_ordinal);
        }
#endif
        const int pm_flags = pm_ready ? pm.cpu_flags
                           : ((gw.cpu_flags & CPU_AVX) && (available_flags & CPU_AVX512F) ? available_flags : gw.cpu_flags);
        format_isa(pm_flags, isa);
    }
};

inline uint64_t array_gwnum_bytes(const gwhandle& gw) {
    // Match Prime95 array_gwnum_size: gwnum_size already includes padding.
    return std::max<uint64_t>(uint64_t(gw.FFTLEN) * sizeof(double),
                              static_cast<uint64_t>(gwnum_size(const_cast<gwhandle*>(&gw))));
}

inline uint64_t max_safe_poly2(gwhandle& gw, uint64_t poly1_size, uint64_t upper_bound) {
    const uint64_t min_p2 = 2 * poly1_size + 1;
    if (upper_bound < min_p2) return 0;
    if (!gw_passes_safety_margin(&gw, polymult_safety_margin(2 * poly1_size, min_p2)))
        return 0;
    if (gw_passes_safety_margin(&gw, polymult_safety_margin(2 * poly1_size, upper_bound)))
        return upper_bound;
    uint64_t lo = min_p2, hi = upper_bound;
    while (hi - lo > 1) {
        const uint64_t mid = lo + (hi - lo) / 2;
        if (gw_passes_safety_margin(&gw, polymult_safety_margin(2 * poly1_size, mid)))
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

inline uint64_t max_memory_poly2(GwSession& sess, uint64_t poly1_size, uint64_t avail_numvals,
                                 uint32_t compress_mode, double& out_pm_mem_bytes) {
    out_pm_mem_bytes = 0.0;
    const uint64_t min_p2 = 2 * poly1_size + 1;
    if (avail_numvals <= poly1_size + min_p2 + 4) return 0;
    const uint64_t upper = max_safe_poly2(sess.gw, poly1_size, avail_numvals - poly1_size - 4);
    if (upper < min_p2) return 0;

    const double gw_bytes = static_cast<double>(array_gwnum_bytes(sess.gw));
    double compression = 1.0;
    if (compress_mode == 1)
        compression = static_cast<double>(sess.gw.FFTLEN) * sizeof(double) / gw_bytes;
    else if (compress_mode >= 2)
        compression = (static_cast<double>(sess.gw.FFTLEN) * sizeof(double) / gw_bytes) * 0.875;
    const double saved_bytes = static_cast<double>(poly1_size) * gw_bytes * (1.0 - compression);
    const int pm_opts = POLYMULT_INVEC1_MONIC_RLP | POLYMULT_CIRCULAR;

    auto fits = [&](uint64_t p2, double& pm_bytes) -> bool {
        pm_bytes = static_cast<double>(polymult_mem_required(&sess.pm, poly1_size, p2, pm_opts));
        const double extra_vals = std::floor((pm_bytes - saved_bytes) / gw_bytes + 0.5);
        return static_cast<double>(poly1_size + p2 + 4) + extra_vals <= static_cast<double>(avail_numvals);
    };

    double pm_lo = 0.0;
    if (!fits(min_p2, pm_lo)) return 0;
    uint64_t lo = min_p2, hi = upper + 1;
    out_pm_mem_bytes = pm_lo;
    while (hi - lo > 1) {
        const uint64_t mid = lo + (hi - lo) / 2;
        double pm_mid = 0.0;
        if (fits(mid, pm_mid)) {
            lo = mid;
            out_pm_mem_bytes = pm_mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

inline void validate_request(const ecm_gw_pm1_request_v1& req, bool need_buffers) {
    if (req.exponent < 3 || req.b1 < 2 || req.b2 <= req.b1)
        throw std::invalid_argument("Invalid P-1 Stage2 bounds or exponent");
    if (req.memory_mib < 16)
        throw std::invalid_argument("P-1 Stage2 requires at least 16 MiB memory budget");
    if (req.forced_d && !ecm_pm1_stage2::find_poly_d(static_cast<int32_t>(req.forced_d)))
        throw std::invalid_argument("Forced P-1 Stage2 D must be a valid Prime95 poly_D_data value");
    if (need_buffers && (!req.words || !req.x || !req.invx))
        throw std::invalid_argument("Missing P-1 Stage2 input buffers (x/invx)");
}

inline ecm_gw_pm1_plan_v1_data plan_pm1(const ecm_gw_pm1_request_v1& req) {
    validate_request(req, false);
    const unsigned threads = std::max(1u, req.threads);
    const uint64_t c_start = std::max(req.b1, std::max(req.b2_start, req.c_done));
    if (c_start >= req.b2)
        throw std::invalid_argument("P-1 Stage2 range is already covered (c_done >= B2)");

    const bool has_resume = req.resume_d > 0 && req.resume_numrels > 0 &&
                            req.resume_num_d_sections > 0 &&
                            req.resume_d_section < req.resume_num_d_sections;
    const uint64_t resume_end = has_resume
        ? req.resume_b2_start + req.resume_num_d_sections * static_cast<uint64_t>(req.resume_d)
        : 0;
    const uint64_t resume_covered = has_resume
        ? std::max(req.c_done, req.resume_b2_start + req.resume_d_section * static_cast<uint64_t>(req.resume_d))
        : req.c_done;
    const bool can_keep_resume_plan = has_resume && (!req.forced_d || req.forced_d == uint64_t(req.resume_d)) &&
                                      req.b2 <= resume_end;

    const double l2_bytes = static_cast<double>(std::max(256, CPU_L2_CACHE_SIZE)) * 1024.0;
    const double binary_reserve_bytes = 3.0 * static_cast<double>((req.exponent + 31) / 32) * 4.0 + 4.0 * 1024.0 * 1024.0;
    const double budget_bytes = static_cast<double>(req.memory_mib) * 1024.0 * 1024.0;

    ecm_gw_pm1_plan_v1_data best{};
    bool found = false;
    auto run_search = [&](bool keep_resume_only) -> bool {
        ecm_gw_pm1_plan_v1_data search_best{};
        bool search_found = false;
        uint64_t base_fftlen = 0;
        unsigned worse_streak = 0;

        for (unsigned extra = 0; extra < 6; ++extra) {
            GwSession sess;
            if (!sess.setup(req.exponent, extra, threads, req.fft_layouts, req.fft_layout_count, false, true))
                break;
            const uint64_t fftlen = gwfftlen(&sess.gw);
            if (extra == 0) base_fftlen = fftlen;
            const uint64_t gw_bytes = array_gwnum_bytes(sess.gw);
            if (budget_bytes <= binary_reserve_bytes + 20.0 * static_cast<double>(gw_bytes))
                break;
            const uint64_t avail_numvals = static_cast<uint64_t>((budget_bytes - binary_reserve_bytes) / static_cast<double>(gw_bytes));
            if (avail_numvals < 16) break;

            ecm_gw_pm1_plan_v1_data tier_best{};
            bool tier_found = false;

            auto evaluate_entry = [&](const ecm_pm1_stage2::PolyDEntry& e, bool keep_resume) {
                const uint64_t m = static_cast<uint64_t>(e.numrels);
                double pm_mem = 0.0;
                uint64_t poly2 = max_memory_poly2(sess, m, avail_numvals, req.compress_mode, pm_mem);
                if (poly2 <= 2 * m) return;
                uint64_t num_points = poly2 - 2 * m;

                // If a single convolution already covers the requested range with plenty of room,
                // shrink poly2 down to the smallest polymult FFT tier that covers the needed sections
                // so small-B2 jobs do not inflate B2_end by 100x and skew D/FFT selection.
                if (!keep_resume) {
                    const uint64_t effective_start = std::max(c_start, resume_covered);
                    const uint64_t gap_end = resume_covered > req.b1 ? resume_covered : (req.b2_start > req.b1 ? req.b2_start : 0);
                    const uint64_t D_u = static_cast<uint64_t>(e.d);
                    const uint64_t q = static_cast<uint64_t>(std::max<int32_t>(e.first_missing_prime, 2));
                    uint64_t min_start = ecm_pm1_stage2::round_up_multiple(req.b2, D_u) / q;
                    if (min_start < effective_start) min_start = effective_start;
                    if (gap_end && min_start < gap_end) min_start = gap_end;
                    min_start = ecm_pm1_stage2::round_down_multiple(min_start, D_u);
                    const uint64_t min_end = std::max(min_start + D_u, ecm_pm1_stage2::round_up_multiple(req.b2, D_u));
                    const uint64_t needed_sections = (min_end - min_start) / D_u;
                    if (needed_sections < num_points) {
                        const uint64_t min_poly2 = 2 * m + std::max<uint64_t>(1, needed_sections);
                        const uint64_t tier_fft = polymult_fft_size(min_poly2);
                        // Fill up to the same polymult FFT tier (no extra FFT cost), capped by poly2.
                        uint64_t target_poly2 = std::min(poly2, std::max(min_poly2, tier_fft > 2 * m ? tier_fft : min_poly2));
                        if (target_poly2 < poly2) {
                            poly2 = target_poly2;
                            num_points = poly2 - 2 * m;
                            pm_mem = static_cast<double>(polymult_mem_required(
                                &sess.pm, m, poly2, POLYMULT_INVEC1_MONIC_RLP | POLYMULT_CIRCULAR));
                        }
                    }
                }

                uint64_t b2_start = 0, b2_end = 0, num_sections = 0, start_section = 0, evals = 0;
                int32_t req_missing = req.required_missing;
                if (keep_resume) {
                    b2_start = req.resume_b2_start;
                    num_sections = req.resume_num_d_sections;
                    start_section = req.resume_d_section;
                    b2_end = b2_start + num_sections * static_cast<uint64_t>(e.d);
                    const uint64_t remaining = num_sections - start_section;
                    evals = std::max<uint64_t>(1, ecm_pm1_stage2::div_ceil_u64(remaining, num_points));
                    if (!req_missing && b2_start > req.b1) req_missing = e.first_missing_prime;
                } else {
                    const uint64_t effective_start = std::max(c_start, resume_covered);
                    const uint64_t gap_end = resume_covered > req.b1 ? resume_covered : (req.b2_start > req.b1 ? req.b2_start : 0);
                    const auto rng = ecm_pm1_stage2::compute_relocated_range(
                        effective_start, req.b2, gap_end, e.d, e.first_missing_prime, num_points);
                    if (!rng.num_d_sections) return;
                    b2_start = rng.b2_start;
                    b2_end = rng.b2_end;
                    num_sections = rng.num_d_sections;
                    start_section = 0;
                    evals = rng.num_polyevals;
                    if (b2_start > std::max(req.b1, resume_covered) && req_missing == 0)
                        req_missing = e.first_missing_prime;
                }

                const uint64_t work_sections = num_sections - start_section;
                const double cost = ecm_pm1_stage2::estimate_pm1_polymult_cost(
                    e.d, m, poly2, b2_start + start_section * static_cast<uint64_t>(e.d),
                    work_sections, evals, fftlen, base_fftlen, pm_mem, threads, l2_bytes);
                if (cost <= 0.0) return;
                if (!tier_found || cost < tier_best.estimated_cost) {
                    tier_found = true;
                    tier_best = {};
                    tier_best.d = e.d;
                    tier_best.numrels = e.numrels;
                    tier_best.first_missing_prime = e.first_missing_prime;
                    tier_best.required_missing = req_missing;
                    tier_best.poly1_size = m;
                    tier_best.poly2_size = poly2;
                    tier_best.outpoly_size = polymult_fft_size(poly2);
                    tier_best.num_points = num_points;
                    tier_best.b2_start = b2_start;
                    tier_best.b2_end = b2_end;
                    tier_best.num_d_sections = num_sections;
                    tier_best.start_d_section = start_section;
                    tier_best.fft_length = fftlen;
                    tier_best.fft_extra_steps = extra;
                    tier_best.resumed_same_plan = keep_resume ? 1u : 0u;
                    double compression = 1.0;
                    if (req.compress_mode == 1)
                        compression = static_cast<double>(sess.gw.FFTLEN) * sizeof(double) / static_cast<double>(gw_bytes);
                    else if (req.compress_mode >= 2)
                        compression = (static_cast<double>(sess.gw.FFTLEN) * sizeof(double) / static_cast<double>(gw_bytes)) * 0.875;
                    const double total_bytes = binary_reserve_bytes +
                        (static_cast<double>(m) * compression + static_cast<double>(poly2 + 4)) * static_cast<double>(gw_bytes) +
                        pm_mem;
                    tier_best.estimated_memory_mib = total_bytes / (1024.0 * 1024.0);
                    tier_best.estimated_cost = cost;
                    sess.fill_description(tier_best.fft_description, tier_best.polymult_isa);
                }
            };

            if (keep_resume_only) {
                if (const auto* entry = ecm_pm1_stage2::find_poly_d(req.resume_d)) {
                    evaluate_entry(*entry, true);
                }
            } else {
                for (const auto& entry : ecm_pm1_stage2::kPolyDTable) {
                    if (req.forced_d && static_cast<uint64_t>(entry.d) != req.forced_d) continue;
                    if (req.required_missing && (entry.d % req.required_missing == 0)) continue;
                    if (static_cast<uint64_t>(entry.numrels) * 3 + 8 > avail_numvals) break;
                    evaluate_entry(entry, false);
                }
            }

            if (tier_found && (!search_found || tier_best.estimated_cost < search_best.estimated_cost)) {
                search_best = tier_best;
                search_found = true;
                worse_streak = 0;
            } else if (search_found) {
                if (++worse_streak >= 2) break;
            }
            if (search_found && avail_numvals < 60) break;
        }
        if (search_found) {
            best = search_best;
            found = true;
        }
        return search_found;
    };

    if (can_keep_resume_plan) {
        run_search(true);
    }
    if (!found) {
        run_search(false);
    }

    if (!found) {
        throw std::runtime_error("Insufficient memory or safety margin for P-1 Stage2 polymult plan (M" +
                                 std::to_string(req.exponent) + ", budget=" + std::to_string(req.memory_mib) + " MiB)");
    }
    return best;
}

struct StoppedCleanly {};

inline void check_gw(gwhandle& gw, double& max_roundoff, int (*stop_fn)(), const char* where, bool allow_stop = false) {
    max_roundoff = std::max(max_roundoff, gw_get_maxerr(&gw));
    const int err = gw_test_for_error(&gw);
    if (err || max_roundoff > 0.4375) {
        throw std::runtime_error(std::string("GWNUM P-1 Stage2 arithmetic/roundoff error in ") + where +
                                 "; flags=" + std::to_string(err) +
                                 " maxerr=" + std::to_string(max_roundoff) +
                                 " fft=" + std::to_string(gwfftlen(&gw)));
    }
    if (!allow_stop && stop_fn && stop_fn())
        throw StoppedCleanly{};
}

inline void gw_pow_u64(gwhandle& gw, gwnum x, uint64_t exp, double& max_roundoff, int (*stop_fn)()) {
    // Input x must be un-FFT'd; output x is guaranteed un-FFT'd.
    if (exp == 0) {
        u64togw(&gw, 1, x);
        return;
    }
    if (exp == 1) return;
    gwnum base = gwalloc(&gw);
    if (!base) throw std::bad_alloc();
    gwcopy(&gw, x, base);
    gwfft(&gw, base, base);
    gwfft(&gw, x, x);
    unsigned msb = 63;
    while (msb > 0 && ((exp >> msb) & 1ull) == 0) --msb;
    for (unsigned bit = msb; bit-- > 0;) {
        gwsquare2(&gw, x, x, GWMUL_STARTNEXTFFT);
        if ((exp >> bit) & 1ull)
            gwmul3(&gw, x, base, x, GWMUL_STARTNEXTFFT);
        if ((bit & 15u) == 0) check_gw(gw, max_roundoff, stop_fn, "exponentiate");
    }
    gwunfft(&gw, x, x);
    gwfree(&gw, base);
    check_gw(gw, max_roundoff, stop_fn, "exponentiate");
}

inline void export_gwnum_canonical(gwhandle& gw, gwnum val, uint32_t words, uint32_t* out) {
    std::vector<uint32_t> tmp(static_cast<size_t>((gw.bit_length + 31) / 32) + 8, 0);
    gwnum un = gwalloc(&gw);
    if (!un) throw std::bad_alloc();
    gwunfft(&gw, val, un);
    const long len = gwtobinary(&gw, un, tmp.data(), static_cast<uint32_t>(tmp.size()));
    gwfree(&gw, un);
    if (len < 0) throw std::runtime_error("GWNUM binary export error in P-1 Stage2");
    // Reduce mod M_p = 2^p - 1 via GMP to guarantee canonical [0, M_p - 1].
    ecm_edwards::Integer z, mod;
    mpz_import(z.v, static_cast<size_t>(len), -1, sizeof(uint32_t), 0, 0, tmp.data());
    mpz_set_ui(mod.v, 1);
    mpz_mul_2exp(mod.v, mod.v, static_cast<mp_bitcnt_t>(gw.n));
    mpz_sub_ui(mod.v, mod.v, 1);
    mpz_mod(z.v, z.v, mod.v);
    std::fill_n(out, words, 0u);
    if (mpz_sgn(z.v) > 0) {
        size_t written = 0;
        mpz_export(out, &written, -1, sizeof(uint32_t), 0, 0, z.v);
        if (written > words) throw std::runtime_error("P-1 Stage2 residue overflowed output buffer");
    }
}

struct HelperState {
    enum Work { ComputePoly2 = 1, AccumulateGg = 2 };
    Work work = ComputePoly2;
    pmhandle* pm = nullptr;
    gwnum* poly2 = nullptr;
    gwnum* points = nullptr;
    gwnum* helper_diffs = nullptr;
    gwnum* accumulators = nullptr;
    gwnum diff1_out = nullptr;
    gwnum r_2helper2 = nullptr;
    uint64_t helper_count = 1;
    uint64_t remaining_poly2 = 0;
    uint64_t points_to_accum = 0;
};

inline void pm1_helper_cb(int /*helper_num*/, gwhandle* gwdata, void* opaque) {
    auto* st = static_cast<HelperState*>(opaque);
    if (st->work == HelperState::ComputePoly2) {
        for (;;) {
            const uint64_t h = static_cast<uint64_t>(atomic_fetch_incr(st->pm->helper_counter));
            if (h >= st->helper_count) break;
            gwnum diff = st->helper_diffs[h];
            gwnum diff2 = st->r_2helper2;
            for (uint64_t j = st->remaining_poly2 - 1 - h;; j -= st->helper_count) {
                gwmul3(gwdata, st->poly2[j + st->helper_count], diff, st->poly2[j],
                       GWMUL_STARTNEXTFFT);
                if (j == 0) {
                    // Save the exact stride-H difference used to compute poly2[0].
                    gwcopy(gwdata, diff, st->diff1_out);
                }
                if (j < st->helper_count) break;
                gwmul3(gwdata, diff, diff2, diff, GWMUL_STARTNEXTFFT);
            }
        }
    } else if (st->work == HelperState::AccumulateGg) {
        gwnum acc = nullptr;
        for (;;) {
            const uint64_t pt = static_cast<uint64_t>(atomic_fetch_incr(st->pm->helper_counter));
            if (pt >= st->points_to_accum) break;
            if (polymult_must_unfft(gwdata, st->points[pt]))
                gwunfft2(gwdata, st->points[pt], st->points[pt], GWMUL_STARTNEXTFFT);
            if (!acc) {
                acc = st->points[pt];
            } else {
                gwmul3(gwdata, st->points[pt], acc, acc, GWMUL_STARTNEXTFFT);
            }
        }
        if (acc) {
            const uint64_t slot = static_cast<uint64_t>(atomic_fetch_incr(st->pm->helper_counter));
            // Reserve helper_count slots in accumulators via sequential slot scan?
            // Use dedicated per-thread atomic index instead.
            (void)slot;
        }
    }
}

struct AccumHelperState {
    HelperState base;
    std::atomic<uint64_t> acc_slot{0};
    uint64_t acc_capacity = 0;
};

inline void pm1_helper_dispatch(int helper_num, gwhandle* gwdata, void* opaque) {
    auto* wrap = static_cast<AccumHelperState*>(opaque);
    auto* st = &wrap->base;
    if (st->work == HelperState::ComputePoly2) {
        pm1_helper_cb(helper_num, gwdata, st);
        return;
    }
    gwnum acc = nullptr;
    for (;;) {
        const uint64_t pt = static_cast<uint64_t>(atomic_fetch_incr(st->pm->helper_counter));
        if (pt >= st->points_to_accum) break;
        if (polymult_must_unfft(gwdata, st->points[pt]))
            gwunfft2(gwdata, st->points[pt], st->points[pt], GWMUL_STARTNEXTFFT);
        if (!acc)
            acc = st->points[pt];
        else
            gwmul3(gwdata, st->points[pt], acc, acc, GWMUL_STARTNEXTFFT);
    }
    if (acc) {
        const uint64_t idx = wrap->acc_slot.fetch_add(1, std::memory_order_relaxed);
        if (idx < wrap->acc_capacity) st->accumulators[idx] = acc;
    }
}

inline int run_pm1(const ecm_gw_pm1_request_v1& req, uint32_t* gg_out, ecm_gw_pm1_stats_v1& stats,
                   ecm_gw_pm1_progress_fn progress_cb, ecm_gw_pm1_checkpoint_fn checkpoint_cb, void* ctx) {
    validate_request(req, true);
    if (!gg_out) throw std::invalid_argument("Missing P-1 Stage2 gg_out buffer");
    stats = {};
    const auto total_start = Clock::now();
    const auto plan = plan_pm1(req);
    stats.plan = plan;

    const unsigned threads = std::max(1u, req.threads);
    const uint64_t D = static_cast<uint64_t>(plan.d);
    const uint64_t m = plan.poly1_size;
    const uint64_t poly2_size = plan.poly2_size;
    const uint64_t outpoly_size = plan.outpoly_size;
    const uint64_t num_points = plan.num_points;

    auto emit_progress = [&](uint32_t phase, uint64_t done_sec, bool is_ckpt) {
        if (!progress_cb) return;
        ecm_gw_pm1_progress_v1 ev{};
        ev.completed_d_sections = done_sec;
        ev.total_d_sections = plan.num_d_sections;
        ev.current_b2 = plan.b2_start + done_sec * D;
        ev.target_b2 = plan.b2_end;
        ev.d = plan.d;
        ev.required_missing = plan.required_missing;
        ev.b2_start = plan.b2_start;
        ev.poly1_size = m;
        ev.poly2_size = poly2_size;
        ev.elapsed_seconds = elapsed_s(total_start);
        ev.estimated_memory_mib = plan.estimated_memory_mib;
        ev.max_roundoff = stats.max_roundoff;
        ev.phase = phase;
        ev.is_checkpoint = is_ckpt ? 1u : 0u;
        progress_cb(ctx, &ev);
    };

    emit_progress(0, plan.start_d_section, false);

    GwSession sess;
    if (!sess.setup(req.exponent, plan.fft_extra_steps, threads, req.fft_layouts, req.fft_layout_count, false, true))
        throw std::runtime_error("Failed to initialize GWNUM session for P-1 Stage2");
    gwset_polymult_safety_margin(&sess.gw, polymult_safety_margin(2 * m, poly2_size));
    gw_clear_fft_count(&sess.gw);

    const auto init_start = Clock::now();
    gwnum x = gwalloc(&sess.gw);
    gwnum invx = gwalloc(&sess.gw);
    gwnum gg = gwalloc(&sess.gw);
    if (!x || !invx || !gg) throw std::bad_alloc();
    binarytogw(&sess.gw, req.x, req.words, x);
    binarytogw(&sess.gw, req.invx, req.words, invx);
    if (req.gg_in) {
        binarytogw(&sess.gw, req.gg_in, req.words, gg);
    } else {
        gwcopy(&sess.gw, x, gg);
        gwsmalladd(&sess.gw, -1, gg);
    }

    // Compute V1 = x + 1/x and generate poly1[0..m-1] = V(2*u) for gcd(u, D/2) == 1, 1 <= u <= D/4.
    emit_progress(1, plan.start_d_section, false);
    gwnum* poly1 = gwalloc_array(&sess.gw, m);
    if (!poly1) throw std::bad_alloc();
    struct Poly1Guard {
        gwhandle* gw = nullptr;
        gwnum* ptr = nullptr;
        ~Poly1Guard() { if (ptr) gwfree_array(gw, ptr); }
    } poly1_guard{&sess.gw, poly1};

    {
        gwnum V1 = gwalloc(&sess.gw);
        gwnum t1 = gwalloc(&sess.gw);
        gwnum t2 = gwalloc(&sess.gw);
        if (!V1 || !t1 || !t2) throw std::bad_alloc();
        gwadd3o(&sess.gw, x, invx, V1, GWADD_SQUARE_INPUT);
        gwsetaddin(&sess.gw, -2);

        auto luc_dbl = [&](gwnum s, gwnum d) {
            gwsquare2(&sess.gw, s, d, GWMUL_FFT_S1 | GWMUL_ADDINCONST | GWMUL_STARTNEXTFFT);
        };
        auto luc_add = [&](gwnum s1, gwnum s2, gwnum diff, gwnum d) {
            gwmulsub4(&sess.gw, s1, s2, diff, d, GWMUL_FFT_S12 | GWMUL_STARTNEXTFFT);
        };

        gwnum V2 = t1;
        luc_dbl(V1, V2);
        gwnum V3 = t2;
        luc_add(V2, V1, V1, V3);
        gwnum V5 = V2;
        luc_add(V3, V2, V1, V5);
        gwnum V6 = V3;
        luc_dbl(V3, V6);

        struct Pair { gwnum vi; gwnum vi_minus6; };
        Pair v1mod6{V1, V5}, v5mod6{V5, V1};
        uint64_t totrels = 0;
        const int64_t d_over_4 = static_cast<int64_t>(D / 4);
        for (int64_t i = 1, i_gap = 4;; i += i_gap, i_gap = 6 - i_gap) {
            Pair* curr = (i_gap == 4) ? &v1mod6 : &v5mod6;
            if (std::gcd(i, static_cast<int64_t>(D)) == 1) {
                gwnum v_to_dbl = curr->vi;
                for (int64_t k = 1; i * k <= d_over_4; k *= 2) {
                    luc_dbl(v_to_dbl, poly1[totrels]);
                    v_to_dbl = poly1[totrels];
                    ++totrels;
                }
                if (totrels >= m) break;
            }
            gwnum next_i = (i < 6) ? gwalloc(&sess.gw) : curr->vi_minus6;
            if (!next_i) throw std::bad_alloc();
            luc_add(curr->vi, V6, curr->vi_minus6, next_i);
            curr->vi_minus6 = curr->vi;
            curr->vi = next_i;
            if ((totrels & 255ull) == 0) check_gw(sess.gw, stats.max_roundoff, req.stop, "poly1 Lucas init");
        }
        gwsetaddin(&sess.gw, 0);
        gwfree(&sess.gw, v1mod6.vi);
        gwfree(&sess.gw, v1mod6.vi_minus6);
        gwfree(&sess.gw, v5mod6.vi);
        gwfree(&sess.gw, v5mod6.vi_minus6);
        gwfree(&sess.gw, V6);
        if (totrels != m) throw std::runtime_error("Internal P-1 poly1 relprime count mismatch");
        check_gw(sess.gw, stats.max_roundoff, req.stop, "poly1 Lucas init");
    }

    // Build monic RLP product tree in-place.
    emit_progress(2, plan.start_d_section, false);
    {
        uint64_t num_polys = m;
        uint64_t poly_size = 1;
        uint64_t last_poly_size = 1;
        while (num_polys > 1) {
            for (uint64_t i = 0; i + 1 < num_polys; i += 2) {
                const uint64_t p2sz = (i + 1 < num_polys - 1) ? poly_size : last_poly_size;
                const int opts = (poly_size == 1 ? POLYMULT_INVEC1_NEGATE : 0) |
                                 (p2sz == 1 ? POLYMULT_INVEC2_NEGATE : 0) |
                                 POLYMULT_INVEC1_MONIC_RLP | POLYMULT_INVEC2_MONIC_RLP | POLYMULT_NO_UNFFT;
                polymult(&sess.pm, &poly1[i * poly_size], poly_size,
                         &poly1[(i + 1) * poly_size], p2sz,
                         &poly1[i * poly_size], poly_size + p2sz, opts);
                ++stats.polymults;
            }
            poly_unfft_fft_coefficients(&sess.pm, poly1, m);
            if ((num_polys & 1ull) == 0) last_poly_size += poly_size;
            poly_size *= 2;
            num_polys = (num_polys + 1) / 2;
            check_gw(sess.gw, stats.max_roundoff, req.stop, "poly1 RLP tree");
        }
    }

    // Chirp pre-scaling: multiply poly1[j] by r^(m^2 - j^2) to preserve monic RLP.
    // All gw_pow_u64 inputs/outputs are un-FFT'd.
    emit_progress(3, plan.start_d_section, false);
    gwnum r = x; x = nullptr;
    gw_pow_u64(sess.gw, r, D / 2, stats.max_roundoff, req.stop);
    gwnum r_squared = gwalloc(&sess.gw);
    if (!r_squared) throw std::bad_alloc();
    gwsquare2(&sess.gw, r, r_squared, GWMUL_FFT_S1);

    gwnum invr = invx; invx = nullptr;
    gw_pow_u64(sess.gw, invr, D / 2, stats.max_roundoff, req.stop);
    {
        gwnum diff2 = gwalloc(&sess.gw);
        gwnum diff1 = gwalloc(&sess.gw);
        gwnum mult = gwalloc(&sess.gw);
        if (!diff2 || !diff1 || !mult) throw std::bad_alloc();
        gwsquare2(&sess.gw, invr, diff2, GWMUL_FFT_S1 | GWMUL_STARTNEXTFFT);
        gwcopy(&sess.gw, invr, diff1);
        gwfft(&sess.gw, diff1, diff1);
        if (m & 1ull) {
            gwcopy(&sess.gw, r, mult);
            gw_pow_u64(sess.gw, mult, m * m, stats.max_roundoff, req.stop);
        } else {
            gwcopy(&sess.gw, r_squared, mult);
            gw_pow_u64(sess.gw, mult, (m * m) / 2, stats.max_roundoff, req.stop);
        }
        gwfft(&sess.gw, mult, mult);
        // poly1[j] is already FFT'd (from poly_unfft_fft_coefficients); mult/diff1/diff2 are FFT'd.
        gwmul3(&sess.gw, poly1[0], mult, poly1[0], GWMUL_STARTNEXTFFT);
        if (m > 1) {
            gwmul3(&sess.gw, mult, diff1, mult, GWMUL_STARTNEXTFFT);
            gwmul3(&sess.gw, poly1[1], mult, poly1[1], GWMUL_STARTNEXTFFT);
            for (uint64_t j = 2; j < m; ++j) {
                gwmul3(&sess.gw, diff1, diff2, diff1, GWMUL_STARTNEXTFFT);
                gwmul3(&sess.gw, mult, diff1, mult, GWMUL_STARTNEXTFFT);
                gwmul3(&sess.gw, poly1[j], mult, poly1[j], GWMUL_STARTNEXTFFT);
                if ((j & 255ull) == 0) check_gw(sess.gw, stats.max_roundoff, req.stop, "poly1 chirp scaling");
            }
        }
        gwfree(&sess.gw, diff2);
        gwfree(&sess.gw, diff1);
        gwfree(&sess.gw, mult);
        check_gw(sess.gw, stats.max_roundoff, req.stop, "poly1 chirp scaling");
    }

    if (req.compress_mode > 0) {
        int pre_opts = POLYMULT_INVEC1_MONIC_RLP | POLYMULT_CIRCULAR;
        if (req.compress_mode >= 2) pre_opts |= POLYMULT_PRE_COMPRESS;
        gwarray prepared = polymult_preprocess(&sess.pm, poly1, m, poly2_size, outpoly_size, pre_opts);
        if (!prepared) throw std::bad_alloc();
        gwfree_array(&sess.gw, poly1);
        poly1 = prepared;
        poly1_guard.ptr = poly1;
        check_gw(sess.gw, stats.max_roundoff, req.stop, "poly1 preprocess");
    }

    // Initialize first evaluation point e = x^(cur_b2 + D/2) = r^(2*(cur_b2/D) + 1).
    const uint64_t start_b2 = plan.b2_start + plan.start_d_section * D;
    gwnum e = r; r = nullptr;
    gw_pow_u64(sess.gw, e, (start_b2 + D / 2) / (D / 2), stats.max_roundoff, req.stop);
    gw_pow_u64(sess.gw, invr, 2 * m - 1, stats.max_roundoff, req.stop);
    gwnum diff1 = e; e = nullptr;
    gwmul3(&sess.gw, diff1, invr, diff1, GWMUL_FFT_S12 | GWMUL_STARTNEXTFFT);
    gwfree(&sess.gw, invr); invr = nullptr;

    // Choose safe helper count H so every iteration has remaining >= H >= 1.
    const uint64_t helper_count = std::min<uint64_t>(
        threads, std::max<uint64_t>(1, std::min<uint64_t>(num_points, (poly2_size - 1) / 2)));
    gwnum r_2helper = r_squared;
    gwnum r_2helper2 = r_squared;
    bool owned_r_helpers = false;
    if (helper_count > 1) {
        owned_r_helpers = true;
        r_2helper = gwalloc(&sess.gw);
        r_2helper2 = gwalloc(&sess.gw);
        if (!r_2helper || !r_2helper2) throw std::bad_alloc();
        gwcopy(&sess.gw, r_squared, r_2helper);
        gw_pow_u64(sess.gw, r_2helper, helper_count, stats.max_roundoff, req.stop);
        gwcopy(&sess.gw, r_2helper, r_2helper2);
        gw_pow_u64(sess.gw, r_2helper2, helper_count, stats.max_roundoff, req.stop);
        gwfft(&sess.gw, r_2helper, r_2helper);
        gwfft(&sess.gw, r_2helper2, r_2helper2);
    }
    gwfft(&sess.gw, r_squared, r_squared);

    gwfree_internal_memory(&sess.gw);
    gwnum* poly2 = gwalloc_array(&sess.gw, poly2_size);
    if (!poly2) throw std::bad_alloc();
    struct Poly2Guard {
        gwhandle* gw = nullptr;
        gwnum* ptr = nullptr;
        ~Poly2Guard() { if (ptr) gwfree_array(gw, ptr); }
    } poly2_guard{&sess.gw, poly2};

    std::vector<gwnum> outpoly(static_cast<size_t>(outpoly_size), nullptr);
    gwnum* helper_diffs = gwalloc_array(&sess.gw, helper_count);
    if (!helper_diffs) throw std::bad_alloc();
    struct DiffGuard {
        gwhandle* gw = nullptr;
        gwnum* ptr = nullptr;
        ~DiffGuard() { if (ptr) gwfree_array(gw, ptr); }
    } diff_guard{&sess.gw, helper_diffs};
    std::vector<gwnum> accumulators(std::max<size_t>(threads, static_cast<size_t>(helper_count)) + 4, nullptr);

    // Seed top H+1 coefficients of poly2 and initial stride-H big diff1 (all FFT'd).
    gwsquare2(&sess.gw, diff1, poly2[poly2_size - 2], GWMUL_STARTNEXTFFT);
    gwcopy(&sess.gw, diff1, poly2[poly2_size - 1]);
    if (helper_count > 1) {
        gwnum small_diff1 = gwalloc(&sess.gw);
        if (!small_diff1) throw std::bad_alloc();
        gwcopy(&sess.gw, diff1, small_diff1);
        for (uint64_t j = 1; j < helper_count; ++j) {
            gwmul3(&sess.gw, small_diff1, r_squared, small_diff1, GWMUL_STARTNEXTFFT);
            gwmul3(&sess.gw, poly2[poly2_size - 1 - j], small_diff1, poly2[poly2_size - 2 - j],
                   GWMUL_STARTNEXTFFT);
            gwmul3(&sess.gw, diff1, small_diff1, diff1, GWMUL_STARTNEXTFFT);
        }
        gwfree(&sess.gw, small_diff1);
    }
    gwfree_cached(&sess.gw);
    check_gw(sess.gw, stats.max_roundoff, req.stop, "poly2 seed");
    stats.init_seconds = elapsed_s(init_start);

    // Main giant-step circular convolution loop.
    const auto main_start = Clock::now();
    auto last_ckpt = main_start;
    uint64_t done_sections = plan.start_d_section;
    uint64_t last_ckpt_sections = plan.start_d_section;
    emit_progress(4, done_sections, false);

    auto flush_checkpoint = [&]() {
        if (!checkpoint_cb || done_sections <= last_ckpt_sections || done_sections >= plan.num_d_sections)
            return false;
        export_gwnum_canonical(sess.gw, gg, req.words, gg_out);
        ecm_gw_pm1_progress_v1 ev{};
        ev.completed_d_sections = done_sections;
        ev.total_d_sections = plan.num_d_sections;
        ev.current_b2 = plan.b2_start + done_sections * D;
        ev.target_b2 = plan.b2_end;
        ev.d = plan.d;
        ev.required_missing = plan.required_missing;
        ev.b2_start = plan.b2_start;
        ev.poly1_size = m;
        ev.poly2_size = poly2_size;
        ev.elapsed_seconds = elapsed_s(total_start);
        ev.estimated_memory_mib = plan.estimated_memory_mib;
        ev.max_roundoff = stats.max_roundoff;
        ev.phase = 4;
        ev.is_checkpoint = 1;
        if (checkpoint_cb(ctx, &ev, gg_out, req.words) != 0)
            throw std::runtime_error("P-1 Stage2 checkpoint callback failed");
        last_ckpt_sections = done_sections;
        last_ckpt = Clock::now();
        return true;
    };

    AccumHelperState helper_wrap{};
    helper_wrap.base.pm = &sess.pm;
    helper_wrap.base.poly2 = poly2;
    helper_wrap.base.helper_diffs = helper_diffs;
    helper_wrap.base.accumulators = accumulators.data();
    helper_wrap.base.diff1_out = diff1;
    helper_wrap.base.r_2helper2 = r_2helper2;
    helper_wrap.base.helper_count = helper_count;
    helper_wrap.acc_capacity = accumulators.size();

    gwfft(&sess.gw, gg, gg);
    bool stopped_cleanly = false;
    for (bool first_iter = true; done_sections < plan.num_d_sections; first_iter = false) {
        const uint64_t rem_poly2 = first_iter ? (poly2_size - (helper_count + 1)) : num_points;
        // Prepare initial stride-H differences for each helper chain.
        for (uint64_t j = 0; j < helper_count; ++j) {
            if (j == 0)
                gwmul3(&sess.gw, diff1, r_2helper, helper_diffs[0], GWMUL_STARTNEXTFFT);
            else
                gwmul3(&sess.gw, helper_diffs[j - 1], r_2helper, helper_diffs[j], GWMUL_STARTNEXTFFT);
        }

        // Compute remaining poly2 coefficients in parallel.
        helper_wrap.base.work = HelperState::ComputePoly2;
        helper_wrap.base.remaining_poly2 = rem_poly2;
        sess.pm.helper_callback = &pm1_helper_dispatch;
        sess.pm.helper_callback_data = &helper_wrap;
        if (helper_count == 1) {
            atomic_set(sess.pm.helper_counter, 0);
            pm1_helper_dispatch(0, &sess.gw, &helper_wrap);
        } else {
            polymult_launch_helpers(&sess.pm);
        }

        if (req.stop && req.stop()) {
            stopped_cleanly = true;
            break;
        }

        // Map circular convolution output over the high num_points slots of poly2.
        std::fill(outpoly.begin(), outpoly.end(), nullptr);
        std::memcpy(outpoly.data() + 2 * m, poly2 + 2 * m, static_cast<size_t>(num_points) * sizeof(gwnum));

        polymult(&sess.pm, poly1, m, poly2, poly2_size, outpoly.data(), outpoly_size,
                 POLYMULT_INVEC1_MONIC_RLP | POLYMULT_CIRCULAR | POLYMULT_NO_UNFFT);
        ++stats.polymults;
        check_gw(sess.gw, stats.max_roundoff, req.stop, "stage2 polymult", true);

        const uint64_t batch_pts = std::min(num_points, plan.num_d_sections - done_sections);
        std::fill(accumulators.begin(), accumulators.end(), nullptr);
        helper_wrap.acc_slot.store(0, std::memory_order_relaxed);
        helper_wrap.base.work = HelperState::AccumulateGg;
        helper_wrap.base.points = poly2 + 2 * m;
        helper_wrap.base.points_to_accum = batch_pts;
        if (threads == 1) {
            atomic_set(sess.pm.helper_counter, 0);
            pm1_helper_dispatch(0, &sess.gw, &helper_wrap);
        } else {
            polymult_launch_helpers(&sess.pm);
        }
        const uint64_t used_acc = std::min<uint64_t>(helper_wrap.acc_slot.load(std::memory_order_relaxed),
                                                     accumulators.size());
        for (uint64_t i = 0; i < used_acc; ++i) {
            if (accumulators[i])
                gwmul3(&sess.gw, accumulators[i], gg, gg, GWMUL_STARTNEXTFFT);
        }

        done_sections += batch_pts;
        check_gw(sess.gw, stats.max_roundoff, req.stop, "gg accumulation", true);

        const bool want_stop = req.stop && req.stop();
        const bool want_ckpt = done_sections < plan.num_d_sections && checkpoint_cb &&
                               (want_stop || (req.checkpoint_seconds > 0 && elapsed_s(last_ckpt) >= double(req.checkpoint_seconds)));
        bool did_ckpt = false;
        if (want_ckpt) did_ckpt = flush_checkpoint();
        emit_progress(4, done_sections, did_ckpt);
        if (want_stop && done_sections < plan.num_d_sections) {
            stopped_cleanly = true;
            break;
        }
        if (done_sections >= plan.num_d_sections) break;

        // Rotate preserved 2*m coefficients of poly2 to the top; move consumed slots to bottom.
        std::memmove(poly2 + num_points, poly2, static_cast<size_t>(2 * m) * sizeof(gwnum));
        std::memcpy(poly2, outpoly.data() + 2 * m, static_cast<size_t>(num_points) * sizeof(gwnum));
    }

    bool final_ckpt = false;
    if (stopped_cleanly) final_ckpt = flush_checkpoint();

    stats.main_seconds = elapsed_s(main_start);
    stats.completed_d_sections = done_sections;
    stats.fft_count = gw_get_fft_count(&sess.gw);

    // Export canonical gg and release all big arrays before returning to host GCD.
    export_gwnum_canonical(sess.gw, gg, req.words, gg_out);
    if (owned_r_helpers) {
        gwfree(&sess.gw, r_2helper);
        gwfree(&sess.gw, r_2helper2);
    }
    gwfree(&sess.gw, r_squared);
    gwfree(&sess.gw, diff1);
    gwfree(&sess.gw, gg);
    emit_progress(stopped_cleanly ? 4 : 5, done_sections, final_ckpt);
    return stopped_cleanly ? 2 : 0;
}

} // namespace gw_pm1_core

namespace ecm_gwpoly {
const char* pm1_load_error() { return nullptr; }

void pm1_plan(const ecm_gw_pm1_request_v1& request, ecm_gw_pm1_plan_v1_data& plan) {
    plan = gw_pm1_core::plan_pm1(request);
}

int pm1_stage2(const ecm_gw_pm1_request_v1& request, uint32_t* gg_out, ecm_gw_pm1_stats_v1& stats,
               ecm_gw_pm1_progress_fn progress, ecm_gw_pm1_checkpoint_fn checkpoint, void* ctx) {
    try {
        return gw_pm1_core::run_pm1(request, gg_out, stats, progress, checkpoint, ctx);
    } catch (const gw_pm1_core::StoppedCleanly&) {
        stats.completed_d_sections = stats.plan.start_d_section;
        return 2;
    }
}
} // namespace ecm_gwpoly
