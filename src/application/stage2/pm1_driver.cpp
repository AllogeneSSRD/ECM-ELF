#include "pm1_driver.h"
#include "common/stage2/pm1_plan.h"
#include "cpu/stage2/gwpoly.h"
#include "ecm/integer.h"
#include "ecm/io/results.h"
#include "ecm/platform/logging.h"
#include "io/exclusive_lease.h"
#include "io/files.h"
#include "io/worktodo.h"
#include "platform/host_memory.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iomanip>
#include <iterator>
#include <sstream>
#include <stdexcept>

namespace ecm_pm1_stage2 {
namespace {
using ecm_edwards::Integer;
using Clock = std::chrono::steady_clock;

double elapsed_s(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void import_words(mpz_ptr out, const std::vector<uint32_t>& words) {
    if (words.empty()) {
        mpz_set_ui(out, 0);
        return;
    }
    mpz_import(out, words.size(), -1, sizeof(uint32_t), 0, 0, words.data());
}

std::vector<uint32_t> export_words(mpz_srcptr z, size_t limbs) {
    std::vector<uint32_t> words(limbs, 0);
    if (mpz_sgn(z) > 0) {
        size_t written = 0;
        mpz_export(words.data(), &written, -1, sizeof(uint32_t), 0, 0, z);
        if (written > limbs)
            throw std::runtime_error("P-1 integer exceeded modulus limb width");
    }
    return words;
}

std::string mpz_decimal(mpz_srcptr z) {
    std::vector<char> buf(mpz_sizeinbase(z, 10) + 2, '\0');
    mpz_get_str(buf.data(), 10, z);
    return std::string(buf.data());
}

bool compute_cofactor(unsigned p, const std::vector<std::string>& known_factors,
                      mpz_ptr mersenne, mpz_ptr target, std::string& error) {
    mpz_set_ui(mersenne, 1);
    mpz_mul_2exp(mersenne, mersenne, p);
    mpz_sub_ui(mersenne, mersenne, 1);
    mpz_set(target, mersenne);
    Integer factor, rem;
    for (const auto& text : known_factors) {
        if (mpz_set_str(factor.v, text.c_str(), 10) != 0 || mpz_cmp_ui(factor.v, 1) <= 0) {
            error = "invalid Pminus1 known factor: " + text;
            return false;
        }
        mpz_tdiv_qr(target, rem.v, target, factor.v);
        if (mpz_sgn(rem.v) != 0) {
            // Prime95 allows duplicate or already-divided factors in some lists; verify against M_p.
            mpz_tdiv_r(rem.v, mersenne, factor.v);
            if (mpz_sgn(rem.v) != 0) {
                error = "Pminus1 known factor does not divide M" + std::to_string(p) + ": " + text;
                return false;
            }
            // Restore target before rejecting/skipping duplicate factor.
            mpz_mul(target, target, factor.v);
            mpz_add(target, target, rem.v);
            mpz_set(target, mersenne);
            for (const auto& prev : known_factors) {
                Integer f2;
                mpz_set_str(f2.v, prev.c_str(), 10);
                if (mpz_divisible_p(target, f2.v)) mpz_divexact(target, target, f2.v);
            }
            break;
        }
    }
    if (mpz_cmp_ui(target, 1) <= 0) {
        error = "Pminus1 known factors leave no cofactor";
        return false;
    }
    return true;
}

uint64_t effective_memory_budget_mib(uint64_t requested_mib) {
    uint64_t budget = requested_mib ? requested_mib : 4096;
    if (const auto usable = ecm_platform::usable_host_memory_bytes()) {
        const uint64_t safe_cap = *usable / ecm_platform::kHostMemMiB;
        if (safe_cap >= 64 && budget > safe_cap) budget = safe_cap;
    }
    return std::max<uint64_t>(budget, 16);
}

bool words_nonzero(const std::vector<uint32_t>& words) {
    return std::any_of(words.begin(), words.end(), [](uint32_t w) { return w != 0; });
}

// Keep direct CLI and queue telemetry identical. The first main-loop sample
// is the baseline after setup, including any sections restored from a save.
std::string progress_line(const RunOptions& opt, const ecm_gw_pm1_progress_v1& ev,
                          const ecm_gw_pm1_plan_v1_data& plan) {
    std::ostringstream oss;
    oss << std::fixed;
    if (ev.phase == 0) {
        oss << "pm1_stage2_plan: M" << opt.p
            << " D=" << ev.d << " poly=" << ev.poly1_size << "x" << ev.poly2_size
            << " B2=" << ev.b2_start << ".." << ev.target_b2
            << " sections=" << ev.total_d_sections
            << " mem_mib=" << std::setprecision(1) << ev.estimated_memory_mib
            << " start=" << ev.completed_d_sections << " threads=" << opt.threads
            << " budget_mib=" << opt.memory_mib;
        if (plan.fft_length) {
            oss << " fft_length=" << plan.fft_length;
            const auto text = [](const auto& field) {
                const auto end = std::find(std::begin(field), std::end(field), '\0');
                return end == std::end(field) ? std::string{} : std::string(field, end);
            };
            const auto isa = text(plan.polymult_isa);
            const auto description = text(plan.fft_description);
            if (!isa.empty() && isa.find_first_of(" \t\r\n") == std::string::npos)
                oss << " polymult_isa=" << isa;
            if (!description.empty() && description.find_first_of("\r\n") == std::string::npos)
                oss << " fft_description=" << std::quoted(description);
        }
    } else if (ev.phase == 4) {
        const double pct = ev.total_d_sections
            ? 100.0 * double(ev.completed_d_sections) / double(ev.total_d_sections) : 100.0;
        oss << "pm1_stage2_progress: M" << opt.p
            << " section=" << ev.completed_d_sections << "/" << ev.total_d_sections
            << " " << std::setprecision(2) << pct << "%"
            << " B2=" << ev.current_b2 << "/" << ev.target_b2
            << " elapsed=" << ev.elapsed_seconds << "s"
            << (ev.is_checkpoint ? " checkpoint=1" : "");
    } else if (ev.phase <= 5) {
        constexpr const char* names[] = {"plan", "lucas", "tree", "chirp", "main", "gcd"};
        oss << "pm1_stage2_phase: M" << opt.p << " phase=" << names[ev.phase]
            << " elapsed=" << std::setprecision(2) << ev.elapsed_seconds << "s";
    }
    return oss.str();
}

} // namespace

RunOutcome run_pm1_stage2(const RunOptions& opt) {
    if (opt.p < 3) throw std::invalid_argument("P-1 Stage2 requires a valid Mersenne exponent");
    if (opt.b2 == 0)
        throw std::runtime_error("P-1 Stage2 requires explicit B2 > B1 (automatic B2 is not enabled)");
    if (opt.save_path.empty())
        throw std::invalid_argument("P-1 Stage2 requires a Stage1 save path");

    Integer mersenne, target;
    std::string cofactor_err;
    if (!compute_cofactor(opt.p, opt.known_factors, mersenne.v, target.v, cofactor_err))
        throw std::runtime_error(cofactor_err);

    auto loaded = ecm_pm1::load_prime95_full(opt.save_path, opt.p, true);
    if (!loaded)
        throw std::runtime_error("P-1 Stage1 save not found: " + opt.save_path.u8string());
    if (!loaded->stage2_ready())
        throw std::runtime_error("P-1 save is an unfinished Stage1 checkpoint (finish Stage1 first): " +
                                 opt.save_path.u8string());
    if (opt.b1 > 0 && loaded->b1 < opt.b1) {
        throw std::runtime_error("P-1 save B1 (" + std::to_string(loaded->b1) +
                                 ") is below requested B1 (" + std::to_string(opt.b1) +
                                 "); extend Stage1 first: " + opt.save_path.u8string());
    }

    RunOutcome out{};
    out.actual_b1 = loaded->b1;
    out.more_info_json = loaded->more_info_json;

    if (opt.b1 > 0 && loaded->b1 > opt.b1 && !opt.quiet) {
        ecm_ts_fprintf(stdout, "P-1 Stage2 M%u: using higher B1=%llu from save (requested %llu)\n",
                       opt.p, (unsigned long long)loaded->b1, (unsigned long long)opt.b1);
    }
    if (opt.b2 <= out.actual_b1)
        throw std::runtime_error("P-1 Stage2 B2 (" + std::to_string(opt.b2) +
                                 ") must exceed Stage1 B1 (" + std::to_string(out.actual_b1) + ")");

    if (loaded->state == ecm_pm1::Prime95State::Done && loaded->c_done >= opt.b2 &&
        (opt.b2_start == 0 || opt.b2_start >= opt.b2 || loaded->c_done >= opt.b2)) {
        out.completed = true;
        out.already_covered = true;
        out.actual_b2 = loaded->c_done;
        if (!opt.quiet) {
            ecm_ts_fprintf(stdout, "P-1 Stage2 M%u: save already covers B1=%llu, B2=%llu (requested %llu)\n",
                           opt.p, (unsigned long long)loaded->b1, (unsigned long long)loaded->c_done,
                           (unsigned long long)opt.b2);
        }
        return out;
    }

    const size_t limbs = (opt.p + 31) / 32;
    auto finish_with_gcd = [&](const std::vector<uint32_t>& gg_words, uint64_t final_b2,
                               bool write_gcd_ckpt) -> RunOutcome {
        if (write_gcd_ckpt && !opt.dry_run && words_nonzero(gg_words)) {
            ecm_pm1::Prime95Save gcd_save;
            gcd_save.state = ecm_pm1::Prime95State::Gcd;
            gcd_save.b1 = out.actual_b1;
            gcd_save.c_done = final_b2;
            gcd_save.stage_label = "S2";
            gcd_save.pct_complete = 1.0;
            gcd_save.residue = loaded->residue;
            gcd_save.gg = gg_words;
            gcd_save.more_info_json = loaded->more_info_json;
            ecm_pm1::write_prime95_state(opt.save_path, opt.p, gcd_save, true);
        }
        const auto gcd_start = Clock::now();
        Integer gg_int, g;
        import_words(gg_int.v, gg_words);
        mpz_gcd(g.v, gg_int.v, target.v);
        out.gcd_seconds = elapsed_s(gcd_start);
        out.actual_b2 = final_b2;
        out.completed = true;
        if (mpz_cmp(g.v, target.v) == 0) {
            out.whole_target = true;
            out.factor_stage = 2;
        } else if (mpz_cmp_ui(g.v, 1) > 0) {
            out.factor = mpz_decimal(g.v);
            out.factor_stage = 2;
        }
        if (!opt.dry_run && opt.keep_save) {
            ecm_pm1::Prime95Save done_save;
            done_save.state = ecm_pm1::Prime95State::Done;
            done_save.done = true;
            done_save.b1 = out.actual_b1;
            done_save.c_done = std::max(loaded->c_done, final_b2);
            done_save.stage_label = "S5";
            done_save.pct_complete = 1.0;
            done_save.residue = loaded->residue;
            done_save.more_info_json = loaded->more_info_json;
            ecm_pm1::write_prime95_state(opt.save_path, opt.p, done_save, true);
        }
        return out;
    };

    // Fast path: resume directly at PM1_STATE_GCD without re-running Stage 2!
    if (loaded->state == ecm_pm1::Prime95State::Gcd && !loaded->gg.empty() && !opt.dry_run) {
        if (!opt.quiet) {
            ecm_ts_fprintf(stdout, "P-1 Stage2 M%u: resuming at PM1_STATE_GCD (B1=%llu, C_done=%llu)\n",
                           opt.p, (unsigned long long)loaded->b1, (unsigned long long)loaded->c_done);
        }
        const uint64_t final_b2 = std::max(loaded->c_done, opt.b2);
        return finish_with_gcd(loaded->gg, final_b2, false);
    }

    // Prepare x, invx, and optional initial gg.
    std::vector<uint32_t> x_words = loaded->residue;
    std::vector<uint32_t> invx_words = loaded->invx;
    std::vector<uint32_t> gg_in_words = loaded->gg;

    if (!opt.dry_run && invx_words.empty()) {
        // Compute invx via GMP extended GCD (combined with Stage1 GCD unless skipped).
        Integer x_int, xm1, y, g, inv;
        import_words(x_int.v, x_words);
        mpz_sub_ui(xm1.v, x_int.v, 1);
        if (!opt.skip_stage1_gcd) {
            mpz_mul(y.v, x_int.v, xm1.v);
            mpz_mod(y.v, y.v, target.v);
            mpz_gcdext(g.v, inv.v, nullptr, y.v, target.v);
            if (mpz_cmp_ui(g.v, 1) > 0 && mpz_cmp(g.v, target.v) < 0) {
                out.completed = true;
                out.factor = mpz_decimal(g.v);
                out.factor_stage = 1;
                out.actual_b2 = out.actual_b1;
                return out;
            }
            if (mpz_cmp(g.v, target.v) == 0) {
                mpz_gcd(g.v, xm1.v, target.v);
                if (mpz_cmp_ui(g.v, 1) > 0 && mpz_cmp(g.v, target.v) < 0) {
                    out.completed = true;
                    out.factor = mpz_decimal(g.v);
                    out.factor_stage = 1;
                    out.actual_b2 = out.actual_b1;
                    return out;
                }
                out.completed = true;
                out.whole_target = true;
                out.factor_stage = 1;
                out.actual_b2 = out.actual_b1;
                return out;
            }
            if (mpz_sgn(inv.v) < 0) mpz_add(inv.v, inv.v, target.v);
            mpz_mul(inv.v, inv.v, xm1.v);
            mpz_mod(inv.v, inv.v, target.v);
        } else {
            mpz_mod(y.v, x_int.v, target.v);
            mpz_gcdext(g.v, inv.v, nullptr, y.v, target.v);
            if (mpz_cmp_ui(g.v, 1) > 0 && mpz_cmp(g.v, target.v) < 0) {
                out.completed = true;
                out.factor = mpz_decimal(g.v);
                out.factor_stage = 1;
                out.actual_b2 = out.actual_b1;
                return out;
            }
            if (mpz_cmp(g.v, target.v) == 0) {
                out.completed = true;
                out.whole_target = true;
                out.factor_stage = 1;
                out.actual_b2 = out.actual_b1;
                return out;
            }
            if (mpz_sgn(inv.v) < 0) mpz_add(inv.v, inv.v, target.v);
        }
        invx_words = export_words(inv.v, limbs);
    }

    ecm_gw_pm1_request_v1 req{};
    req.words = static_cast<uint32_t>(limbs);
    req.threads = std::max(1u, opt.threads);
    req.check = (opt.gw_check ? ECM_GW_CHECK_ARITHMETIC : 0u) | (opt.quiet ? ECM_GW_QUIET : 0u);
    req.compress_mode = opt.compress_mode;
    req.exponent = opt.p;
    req.b1 = out.actual_b1;
    req.b2 = opt.b2;
    req.b2_start = std::max(opt.b2_start, out.actual_b1);
    req.c_done = std::max(loaded->c_done, out.actual_b1);
    req.memory_mib = effective_memory_budget_mib(opt.memory_mib);
    req.forced_d = opt.forced_d;
    req.fft_layouts = opt.fft_layouts.empty() ? nullptr : opt.fft_layouts.data();
    req.fft_layout_count = static_cast<uint32_t>(opt.fft_layouts.size());
    req.checkpoint_seconds = opt.checkpoint_seconds;
    req.stop = opt.stop;

    uint64_t first_relocatable = req.b2_start;
    uint64_t last_relocatable = 0;

    if (loaded->state == ecm_pm1::Prime95State::Stage2) {
        if (loaded->stage2_type == ecm_pm1::Prime95Stage2Type::Polymult) {
            req.resume_d = loaded->d;
            req.resume_numrels = loaded->numrels;
            req.resume_b2_start = loaded->b2_start;
            req.resume_num_d_sections = loaded->num_d_sections;
            req.resume_d_section = loaded->d_section;
            req.required_missing = loaded->required_missing;
            if (loaded->version <= 7 && req.required_missing == 0 && loaded->b2_start > loaded->c_done)
                req.required_missing = first_missing_prime_for_d(loaded->d);
            first_relocatable = loaded->first_relocatable ? loaded->first_relocatable : out.actual_b1;
            last_relocatable = loaded->last_relocatable;
            // Respect Prime95 rule: if continuing an explicit higher interim_C from save, keep at least interim_C.
            if (loaded->interim_c > req.b2) req.b2 = loaded->interim_c;
        } else {
            // Prime95 pairing checkpoint: safely advance c_done and transition to polymult.
            const uint64_t max_relp = static_cast<uint64_t>(std::max<int32_t>(0, loaded->pairing_max_relp_set));
            if (loaded->d_section > max_relp) {
                const uint64_t safe_c = loaded->b2_start + (loaded->d_section - max_relp) * static_cast<uint64_t>(loaded->d);
                if (safe_c > req.c_done) req.c_done = safe_c;
            }
            first_relocatable = loaded->first_relocatable ? loaded->first_relocatable : out.actual_b1;
            last_relocatable = loaded->last_relocatable;
            if (!opt.quiet) {
                ecm_ts_fprintf(stdout, "P-1 Stage2 M%u: importing Prime95 pairing checkpoint (safe C_done=%llu) -> polymult\n",
                               opt.p, (unsigned long long)req.c_done);
            }
        }
    }
    req.first_relocatable = first_relocatable;
    req.last_relocatable = last_relocatable;

    if (opt.dry_run) {
        ecm_gwpoly::pm1_plan(req, out.stats.plan);
        out.completed = true;
        out.actual_b2 = out.stats.plan.b2_end;
        return out;
    }

    req.x = x_words.data();
    req.invx = invx_words.data();
    req.gg_in = gg_in_words.empty() ? nullptr : gg_in_words.data();

    struct CallbackContext {
        const RunOptions* opt = nullptr;
        const ecm_gw_pm1_plan_v1_data* plan = nullptr;
        const std::vector<uint32_t>* x = nullptr;
        const std::vector<uint32_t>* invx = nullptr;
        const std::string* more_info = nullptr;
        uint64_t actual_b1 = 0;
        uint64_t base_c_done = 0;
        uint64_t first_reloc = 0;
        uint64_t last_reloc = 0;
        int32_t numrels = 0;
        bool wrote_checkpoint = false;
        std::string error;
    } cb_ctx;
    cb_ctx.opt = &opt;
    // The plugin populates the caller's stats.plan before emitting phase 0.
    // Read it in the synchronous callback, without changing the v1 event ABI.
    cb_ctx.plan = &out.stats.plan;
    cb_ctx.x = &x_words;
    cb_ctx.invx = &invx_words;
    cb_ctx.more_info = &loaded->more_info_json;
    cb_ctx.actual_b1 = out.actual_b1;
    cb_ctx.base_c_done = req.c_done;
    cb_ctx.first_reloc = first_relocatable;
    cb_ctx.last_reloc = last_relocatable;

    auto progress_trampoline = [](void* opaque, const ecm_gw_pm1_progress_v1* ev) noexcept {
        auto* c = static_cast<CallbackContext*>(opaque);
        if (!ev) return;
        c->numrels = static_cast<int32_t>(ev->poly1_size);
        if (c->opt->on_progress_line) {
            try {
                const auto line = progress_line(*c->opt, *ev, *c->plan);
                if (!line.empty()) c->opt->on_progress_line(line);
            } catch (...) {}
        }
    };

    auto checkpoint_trampoline = [](void* opaque, const ecm_gw_pm1_progress_v1* ev,
                                    const uint32_t* gg_words, uint32_t words) noexcept -> int {
        auto* c = static_cast<CallbackContext*>(opaque);
        try {
            if (!ev || !gg_words || !words) return -1;
            std::vector<uint32_t> gg_vec(gg_words, gg_words + words);
            if (!words_nonzero(gg_vec)) return 0; // Defer to final GCD if gg already hit 0 mod M_p.
            ecm_pm1::Prime95Save ckpt;
            ckpt.state = ecm_pm1::Prime95State::Stage2;
            ckpt.stage2_type = ecm_pm1::Prime95Stage2Type::Polymult;
            ckpt.b1 = c->actual_b1;
            ckpt.c_done = c->base_c_done;
            ckpt.interim_c = ev->target_b2;
            ckpt.d = ev->d;
            ckpt.numrels = static_cast<int32_t>(ev->poly1_size);
            ckpt.b2_start = ev->b2_start;
            ckpt.num_d_sections = ev->total_d_sections;
            ckpt.d_section = ev->completed_d_sections;
            ckpt.first_relocatable = c->first_reloc ? c->first_reloc : c->actual_b1;
            ckpt.last_relocatable = c->last_reloc ? c->last_reloc : std::max(ev->b2_start, c->base_c_done);
            ckpt.required_missing = ev->required_missing;
            ckpt.stage_label = "S2";
            ckpt.pct_complete = ev->total_d_sections
                ? std::min(1.0, static_cast<double>(ev->completed_d_sections) / static_cast<double>(ev->total_d_sections))
                : 0.0;
            ckpt.residue = *c->x;
            ckpt.invx = *c->invx;
            ckpt.gg = std::move(gg_vec);
            ckpt.more_info_json = *c->more_info;
            ecm_pm1::write_prime95_state(c->opt->save_path, c->opt->p, ckpt, true);
            c->wrote_checkpoint = true;
            return 0;
        } catch (const std::exception& e) {
            c->error = e.what();
            return -1;
        } catch (...) {
            c->error = "unknown checkpoint write error";
            return -1;
        }
    };

    std::vector<uint32_t> gg_out(limbs, 0);
    const int rc = ecm_gwpoly::pm1_stage2(req, gg_out.data(), out.stats,
                                          progress_trampoline, checkpoint_trampoline, &cb_ctx);
    if (!cb_ctx.error.empty())
        throw std::runtime_error("P-1 Stage2 checkpoint error: " + cb_ctx.error);
    if (rc == 2) {
        out.completed = false;
        out.actual_b2 = out.stats.plan.b2_start + out.stats.completed_d_sections * static_cast<uint64_t>(out.stats.plan.d);
        return out;
    }

    const uint64_t final_b2 = out.stats.plan.b2_start + out.stats.completed_d_sections * static_cast<uint64_t>(out.stats.plan.d);
    return finish_with_gcd(gg_out, final_b2, opt.p >= 1000000u);
}

QueueTaskStatus run_pm1_queue_task(const QueueTaskRequest& req) {
    auto emit = [&](const std::string& msg, bool err = false) {
        if (req.report) req.report(msg, err);
        else ecm_ts_fprintf(err ? stderr : stdout, "%s\n", msg.c_str());
    };
    Pm1Task task;
    std::string parse_err;
    if (!ecm_parse_pm1_line(req.raw_line, task, parse_err)) {
        emit("P-1 Stage2 invalid task: " + parse_err, true);
        return QueueTaskStatus::Invalid;
    }
    uint64_t target_b2 = 0;
    try {
        target_b2 = pm1_effective_b2(task, req.b2_ratio);
    } catch (const std::exception& e) {
        emit(std::string("P-1 Stage2 B2 error: ") + e.what() + "; worktodo retained", true);
        return QueueTaskStatus::Retained;
    }
    if (target_b2 == 0) {
        emit("P-1 Stage2 M" + std::to_string(task.p) +
             ": explicit B2 > B1 (or nonzero b2_ratio) is required; automatic B2 is not enabled; worktodo retained",
             true);
        return QueueTaskStatus::Retained;
    }
    if (target_b2 <= task.b1) {
        emit("P-1 Stage2 M" + std::to_string(task.p) + ": B2=" + std::to_string(target_b2) +
             " does not exceed B1=" + std::to_string(task.b1) + "; worktodo retained", true);
        return QueueTaskStatus::Retained;
    }

    std::vector<std::string> notes;
    const auto found = ecm_pm1::discover_prime95_stage2_save(req.ini_dir, task.p, req.saves_dir, req.sync_dir, &notes);
    if (!found) {
        std::string msg = "P-1 Stage2 M" + std::to_string(task.p) +
                          ": no completed Prime95 Stage1 save found (searched " +
                          (req.ini_dir / "pm1" / ("M" + std::to_string(task.p) + "-B1-*")).u8string() +
                          ", " + req.ini_dir.u8string() + ", " + (req.ini_dir / "pm1").u8string() +
                          "); worktodo retained";
        if (!notes.empty()) msg += " [notes: " + notes.front() + "]";
        emit(msg, true);
        return QueueTaskStatus::Retained;
    }
    if (found->save.b1 < task.b1) {
        emit("P-1 Stage2 M" + std::to_string(task.p) + ": discovered save " + found->path.u8string() +
             " has B1=" + std::to_string(found->save.b1) + " < requested B1=" + std::to_string(task.b1) +
             "; run Stage1 to extend first; worktodo retained", true);
        return QueueTaskStatus::Retained;
    }

    emit("P-1 Stage2 M" + std::to_string(task.p) + ": using save " + found->path.u8string() +
         " (B1=" + std::to_string(found->save.b1) + ", C_done=" + std::to_string(found->save.c_done) +
         ", target B2=" + std::to_string(target_b2) + ")");

    ecm_io::ExclusiveLease lease(found->path.parent_path() / ("pm1-s2-" + std::to_string(task.p)));
    RunOptions opt;
    opt.p = task.p;
    opt.b1 = task.b1;
    opt.b2 = target_b2;
    opt.b2_start = task.b2_start;
    opt.known_factors = task.factors;
    opt.save_path = found->path;
    opt.threads = std::max(1u, req.threads);
    opt.memory_mib = req.memory_mib ? req.memory_mib : 4096;
    opt.checkpoint_seconds = req.checkpoint_seconds;
    opt.dry_run = req.dry_run;
    opt.fft_layouts = req.fft_layouts;
    opt.stop = req.stop;
    emit("pm1_stage2_start: M" + std::to_string(task.p) + " B1=" + std::to_string(found->save.b1) +
         " B2=" + std::to_string(target_b2) + " C_done=" + std::to_string(found->save.c_done));
    opt.on_progress_line = [&](const std::string& line) { emit(line); };

    const auto outcome = run_pm1_stage2(opt);
    if (!outcome.completed) {
        emit("pm1_stage2_stopped: M" + std::to_string(task.p) +
             " B1=" + std::to_string(outcome.actual_b1) +
             " B2_progress=" + std::to_string(outcome.actual_b2) +
             " sections=" + std::to_string(outcome.stats.completed_d_sections) + "/" +
             std::to_string(outcome.stats.plan.num_d_sections));
        return QueueTaskStatus::Stopped;
    }

    std::ostringstream summary;
    summary << "pm1_stage2_complete: M" << task.p
            << " B1=" << outcome.actual_b1 << " B2=" << outcome.actual_b2
            << " D=" << outcome.stats.plan.d
            << " poly=" << outcome.stats.plan.poly1_size << "x" << outcome.stats.plan.poly2_size
            << " fft=" << outcome.stats.plan.fft_length
            << " init_s=" << std::fixed << std::setprecision(3) << outcome.stats.init_seconds
            << " main_s=" << outcome.stats.main_seconds
            << " gcd_s=" << outcome.gcd_seconds
            << " maxerr=" << std::setprecision(6) << outcome.stats.max_roundoff
            << " result=" << (outcome.already_covered ? "already_covered"
                            : outcome.whole_target ? "gcd=target"
                            : outcome.factor.empty() ? "NF"
                            : ("factor=" + outcome.factor + " stage=" + std::to_string(outcome.factor_stage)));
    emit(summary.str());

    if (req.dry_run) return QueueTaskStatus::Completed;

    if (!req.submission.empty() && !outcome.already_covered && !outcome.whole_target) {
        ecm_results::Pm1Submission sub;
        sub.exponent = task.p;
        sub.b1 = outcome.actual_b1;
        sub.b2 = outcome.actual_b2;
        sub.d = static_cast<uint64_t>(std::max<int32_t>(0, outcome.stats.plan.d));
        sub.poly1_size = outcome.stats.plan.poly1_size;
        sub.poly2_size = outcome.stats.plan.poly2_size;
        sub.stage2_fft_length = outcome.stats.plan.fft_length;
        sub.stage = outcome.factor_stage;
        if (!outcome.factor.empty()) sub.factors.push_back(outcome.factor);
        sub.known = task.factors;
        sub.user = req.user;
        sub.computer = req.computer;
        sub.aid = task.aid;
        const std::string line = ecm_results::pm1_submission_json(sub);
        ecm_results::append_text_record(req.submission, line);
    }

    if (req.prp_cf_auto && !outcome.factor.empty() && !outcome.whole_target) {
        std::string prp_err;
        if (!ecm_queue_prpcf(req.worktodo.u8string(), req.finished.u8string(), req.worker,
                             task.p, task.factors, {outcome.factor}, prp_err))
            emit("P-1 Stage2 PRP-CF queue warning: " + prp_err, true);
    }

    if (!req.finished.empty()) {
        if (req.finished.has_parent_path()) std::filesystem::create_directories(req.finished.parent_path());
        ecm_io::FileLock fin_lock(req.finished.u8string(), ecm_io::FileLockDomain::QueueEdit);
        const std::string status_tag = outcome.already_covered ? "already_covered"
                                     : outcome.whole_target ? "gcd=target"
                                     : outcome.factor.empty() ? "NF"
                                     : ("factor=" + outcome.factor);
        ecm_io::append_durable_line(req.finished,
            task.raw_line + " # P-1 Stage2 B1=" + std::to_string(outcome.actual_b1) +
            " B2=" + std::to_string(outcome.actual_b2) + " " + status_tag);
    }
    if (!req.worktodo.empty()) {
        if (!ecm_worktodo_advance(req.worktodo.u8string(), req.worker, task.raw_line, WorktodoAction::Remove))
            throw std::runtime_error("P-1 Stage2 completed but worktodo could not be advanced");
    }
    return QueueTaskStatus::Completed;
}

} // namespace ecm_pm1_stage2
