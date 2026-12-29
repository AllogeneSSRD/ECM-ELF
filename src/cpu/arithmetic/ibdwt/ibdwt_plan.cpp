#include "ibdwt_plan.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace ecm_cpu::ibdwt {
namespace {

constexpr double kTau = 6.28318530717958647692528676655900577;

inline size_t div_ceil(size_t a, size_t b) {
    return (a + b - 1) / b;
}

inline size_t edge(size_t i, size_t p, size_t n) {
    return div_ceil(i * p, n);
}

size_t dif_row_slot(size_t k, size_t m) {
    if (m == 4 || m == 8) return k;
    const size_t q = m >> 2;
    return (k & 3u) * q + dif_row_slot(k >> 2, q);
}

inline size_t frequency_slot(size_t k, size_t odd_m, size_t pow2_m) {
    return (k % odd_m) * pow2_m + dif_row_slot(k % pow2_m, pow2_m);
}

// Check whether the worst-case balanced cyclic convolution bound stays safely below 2^52
// (actual pseudorandom ECM residues are ~sqrt(n) smaller, enforced by simd_max_bits_per_word
// and verified at runtime against the 0.25 roundoff guard).
bool balanced_cyclic_bound_ok(size_t p, size_t n) {
    size_t g = p;
    size_t rem = n;
    while (rem != 0) {
        const size_t t = g % rem;
        g = rem;
        rem = t;
    }
    const size_t exp = (2 * p) / n;
    const size_t res = (2 * p) % n;
    if (exp < 2) {
        return (2 * static_cast<uint64_t>(n)) < (uint64_t{1} << 52);
    }
    const size_t shift = (res == 0) ? (exp - 2) : (exp - 1);
    if (shift >= 52) return false;
    const uint64_t coeff = (res == 0)
        ? static_cast<uint64_t>(2 * n - g)
        : static_cast<uint64_t>(n + res - g);
    return coeff < (uint64_t{1} << (52 - shift));
}

double simd_max_bits_per_word(size_t n, float safety_margin) {
    const double margin = static_cast<double>(safety_margin > 0.0f ? safety_margin : 0.0f);
    // Empirically calibrated RMS roundoff law with Z3 = Z^2 - C^2:
    // bpw + 0.25*log2(n) <= 23.18 keeps maxerr <= ~0.15 across 5e5+ FFTs (vs 0.25 guard).
    const double raw = 23.18 - 0.25 * std::log2(static_cast<double>(n)) - margin;
    return std::clamp(raw, 13.5, 21.0);
}

bool shape_eligible(size_t p, size_t n, float safety_margin) {
    if (p < kMinExponent || n < 8 || n > p || n > kMaxDwtLen) return false;
    const size_t max_w = div_ceil(p, n);
    if (max_w > 21) return false;
    const double bpw = static_cast<double>(p) / static_cast<double>(n);
    if (bpw > simd_max_bits_per_word(n, safety_margin)) return false;
    return balanced_cyclic_bound_ok(p, n);
}

const std::vector<SimdDwtShape>& dwt_ladder() {
    static const std::vector<SimdDwtShape> ladder = []() {
        std::vector<SimdDwtShape> out;
        for (const size_t odd_m : {size_t{1}, size_t{3}, size_t{5}, size_t{7}, size_t{9}}) {
            // For odd_m >= 5, pow2_m < 16 (FFT 40/56/72/80/112/144) loses to adjacent
            // pow2_m >= 16 or power-of-2 shapes (FFT 64/128) due to column overhead.
            size_t pow2_m = (odd_m >= 5) ? size_t{16} : size_t{4};
            while (true) {
                if (odd_m > kMaxDwtLen / 2 / pow2_m) break;
                const size_t half = odd_m * pow2_m;
                const size_t n = half * 2;
                if (n > kMaxDwtLen) break;
                out.push_back(SimdDwtShape{n, half, odd_m, pow2_m});
                if (pow2_m > (SIZE_MAX >> 1)) break;
                pow2_m <<= 1;
            }
        }
        std::sort(out.begin(), out.end(), [](const SimdDwtShape& a, const SimdDwtShape& b) {
            return (a.n != b.n) ? (a.n < b.n) : (a.odd_m < b.odd_m);
        });
        out.erase(std::unique(out.begin(), out.end(),
                              [](const SimdDwtShape& a, const SimdDwtShape& b) {
                                  return a.n == b.n;
                              }),
                  out.end());
        return out;
    }();
    return ladder;
}

} // namespace

std::optional<SimdDwtShape> select_dwt_shape(uint32_t p, float safety_margin,
                                             size_t larger_fft_steps) {
    if (p < kMinExponent || p > kMaxExponent) return std::nullopt;
    size_t seen = 0;
    for (const auto& s : dwt_ladder()) {
        if (!shape_eligible(p, s.n, safety_margin)) continue;
        if (seen == larger_fft_steps) return s;
        ++seen;
    }
    return std::nullopt;
}

std::pair<uint32_t, uint32_t> dwt_shape_exp_range(size_t fft_len, float safety_margin) {
    const auto max_for = [&](size_t n) -> uint32_t {
        const uint32_t start = std::max<uint32_t>(kMinExponent, static_cast<uint32_t>(n));
        if (start > kMaxExponent || !shape_eligible(start, n, safety_margin)) return 0;
        uint32_t lo = start, hi = kMaxExponent;
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo + 1) / 2;
            if (shape_eligible(mid, n, safety_margin)) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    };
    const auto& ladder = dwt_ladder();
    const uint32_t max_exp = max_for(fft_len);
    if (!max_exp) return {0, 0};
    uint32_t min_exp = kMinExponent;
    for (size_t i = 0; i < ladder.size(); ++i) {
        if (ladder[i].n == fft_len) {
            if (i > 0) {
                const uint32_t prev_max = max_for(ladder[i - 1].n);
                if (prev_max >= kMinExponent && prev_max < max_exp) min_exp = prev_max + 1;
            }
            break;
        }
    }
    return {min_exp, max_exp};
}

uint64_t estimate_edwards_worker_bytes(uint32_t p, int window, uint32_t lanes,
                                       float safety_margin, size_t larger_fft_steps) {
    const auto shape = select_dwt_shape(p, safety_margin, larger_fft_steps);
    if (!shape || lanes == 0 || window < 2 || window > 14) return 0;
    const uint64_t npts = uint64_t{1} << (window - 2);
    const uint64_t complex_bytes = uint64_t{2} * lanes * sizeof(double);
    const uint64_t slot_bytes = shape->half * complex_bytes;
    // TableArena (3 * npts * half) + ExecState (9 * (half+1)) + build_table temp (~4 * npts * half during setup)
    // + DwtPlan & GMP scratch reserve.
    const uint64_t table_bytes = uint64_t{3} * npts * slot_bytes;
    const uint64_t setup_peak = (npts > 1 ? uint64_t{4} * (npts - 1) * slot_bytes : 0);
    const uint64_t state_bytes = uint64_t{16} * (slot_bytes + complex_bytes);
    const uint64_t plan_reserve = uint64_t{256} * 1024 + uint64_t{shape->n} * 128;
    return table_bytes + setup_peak + state_bytes + plan_reserve;
}

DwtScalarPlan DwtScalarPlan::build(uint32_t exponent, SimdDwtShape s) {
    DwtScalarPlan plan;
    plan.p = exponent;
    plan.shape = s;
    const size_t p = exponent;
    const size_t n = s.n;
    const size_t half = s.half;
    const size_t odd_m = s.odd_m;
    const size_t pow2_m = s.pow2_m;

    plan.base_w = p / n;
    plan.widths_flag.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t w = edge(i + 1, p, n) - edge(i, p, n);
        plan.widths_flag[i] = static_cast<uint8_t>(w - plan.base_w);
    }

    plan.b0 = static_cast<double>(uint64_t{1} << plan.base_w);
    plan.b1 = static_cast<double>(uint64_t{1} << (plan.base_w + 1));

    std::vector<double> weights(n);
    std::vector<double> scales(n);
    std::vector<double> scales_x2(n);
    for (size_t i = 0; i < n; ++i) {
        const double frac = static_cast<double>(edge(i, p, n) * n - i * p) / static_cast<double>(n);
        const double w = std::pow(2.0, frac);
        weights[i] = w;
        scales[i] = 1.0 / (4.0 * static_cast<double>(half) * w);
        scales_x2[i] = 2.0 / (4.0 * static_cast<double>(half) * w);
    }

    plan.weights_col.reserve(half);
    if (odd_m == 1) {
        for (size_t i = 0; i < half; ++i) {
            plan.weights_col.push_back({weights[2 * i], weights[2 * i + 1]});
        }
    } else {
        plan.col_input_idx.reserve(half);
        for (size_t col = 0; col < pow2_m; ++col) {
            for (size_t row = 0; row < odd_m; ++row) {
                const size_t idx = (pow2_m * row + odd_m * col) % half;
                plan.col_input_idx.push_back(static_cast<uint32_t>(idx));
                plan.weights_col.push_back({weights[2 * idx], weights[2 * idx + 1]});
            }
        }
        uint32_t inv_odd = 1;
        const uint32_t m32 = static_cast<uint32_t>(odd_m);
        for (int k = 0; k < 5; ++k) inv_odd = inv_odd * (2u - m32 * inv_odd);
        const uint32_t mask = static_cast<uint32_t>(pow2_m - 1);
        inv_odd &= mask;
        plan.col_inv_odd_idx.resize(pow2_m);
        for (size_t t = 0; t < pow2_m; ++t) {
            plan.col_inv_odd_idx[t] = (static_cast<uint32_t>(t) * inv_odd) & mask;
        }
    }

    const size_t num_bands = (odd_m == 1) ? size_t{4} : odd_m;
    const size_t pairs_per_band = half / num_bands;
    const double inv_b[2] = {1.0 / plan.b0, 1.0 / plan.b1};
    const double neg_b[2] = {-plan.b0, -plan.b1};
    plan.norm_scales.reserve(n);
    plan.norm_scales_x2.reserve(n);
    plan.norm_inv_neg.reserve(n);
    plan.norm_taps.reserve(half);
    plan.norm_taps_x2.reserve(half);
    for (size_t pair = 0; pair < pairs_per_band; ++pair) {
        for (size_t band = 0; band < num_bands; ++band) {
            const size_t i = pairs_per_band * band + pair;
            plan.norm_scales.push_back(scales[2 * i]);
            plan.norm_scales.push_back(scales[2 * i + 1]);
            plan.norm_scales_x2.push_back(scales_x2[2 * i]);
            plan.norm_scales_x2.push_back(scales_x2[2 * i + 1]);
            const size_t f0 = plan.widths_flag[2 * i];
            const size_t f1 = plan.widths_flag[2 * i + 1];
            plan.norm_inv_neg.push_back({inv_b[f0], neg_b[f0]});
            plan.norm_inv_neg.push_back({inv_b[f1], neg_b[f1]});
            plan.norm_taps.push_back({scales[2 * i], scales[2 * i + 1],
                                      inv_b[f0], neg_b[f0], inv_b[f1], neg_b[f1]});
            plan.norm_taps_x2.push_back({scales_x2[2 * i], scales_x2[2 * i + 1],
                                         inv_b[f0], neg_b[f0], inv_b[f1], neg_b[f1]});
        }
    }
    for (size_t band = 0; band < num_bands; ++band) {
        const size_t i = ((band + 1) * pairs_per_band) % half;
        plan.bnd_wide_flag[band] = {plan.widths_flag[2 * i], plan.widths_flag[2 * i + 1]};
    }

    plan.mid_idx = frequency_slot(half / 2, odd_m, pow2_m);
    const size_t pair_count = half / 2 - 1;
    struct RawPair {
        uint32_t lo;
        uint32_t hi;
        double neg_cos;
        double neg_sin;
    };
    std::vector<RawPair> raw_pairs;
    raw_pairs.reserve(pair_count);
    for (size_t k = 1; k < half / 2; ++k) {
        const size_t lo = frequency_slot(k, odd_m, pow2_m);
        const size_t hi = frequency_slot(half - k, odd_m, pow2_m);
        const double angle = -kTau * static_cast<double>(k) / static_cast<double>(half);
        raw_pairs.push_back({
            static_cast<uint32_t>(lo),
            static_cast<uint32_t>(hi),
            -std::cos(angle),
            -std::sin(angle),
        });
    }
    if (half > 64) {
        std::sort(raw_pairs.begin(), raw_pairs.end(),
                  [](const RawPair& a, const RawPair& b) { return a.lo < b.lo; });
    }
    plan.bin_idx.reserve(pair_count);
    plan.bin_tws.reserve(pair_count);
    for (const auto& rp : raw_pairs) {
        plan.bin_idx.push_back({rp.lo, rp.hi});
        plan.bin_tws.push_back({rp.neg_cos, rp.neg_sin});
    }

    for (size_t j = 0; j < 8; ++j) {
        const double a1 = -kTau * static_cast<double>(j) / 32.0;
        plan.tw_r4_32[j] = {{
            {std::cos(a1), std::sin(a1)},
            {std::cos(2.0 * a1), std::sin(2.0 * a1)},
            {std::cos(3.0 * a1), std::sin(3.0 * a1)},
        }};
    }

    size_t len = pow2_m;
    while (len >= 64) {
        const size_t q = len >> 2;
        std::vector<Radix4Twiddle> stage_tw(q);
        for (size_t j = 0; j < q; ++j) {
            const double a1 = -kTau * static_cast<double>(j) / static_cast<double>(len);
            stage_tw[j] = {{
                {std::cos(a1), std::sin(a1)},
                {std::cos(2.0 * a1), std::sin(2.0 * a1)},
                {std::cos(3.0 * a1), std::sin(3.0 * a1)},
            }};
        }
        plan.tw_r4_stages.push_back(std::move(stage_tw));
        len >>= 2;
    }

    return plan;
}

void make_mersenne_modulus(uint32_t p, mpz_ptr out) {
    mpz_set_ui(out, 0);
    mpz_setbit(out, p);
    mpz_sub_ui(out, out, 1);
}

void import_balanced_digits(const DwtScalarPlan& plan, mpz_srcptr value, mpz_srcptr ring_mod,
                            int64_t* out_digits) {
    mpz_t v;
    mpz_init(v);
    mpz_mod(v, value, ring_mod);
    if (mpz_sgn(v) < 0) mpz_add(v, v, ring_mod);

    const size_t n = plan.shape.n;
    int64_t carry = 0;
    for (size_t i = 0; i < n; ++i) {
        const unsigned width = static_cast<unsigned>(plan.base_w + plan.widths_flag[i]);
        const int64_t base = int64_t{1} << width;
        const uint64_t mask = static_cast<uint64_t>(base - 1);
        const uint64_t low = static_cast<uint64_t>(mpz_get_ui(v)) & mask;
        mpz_tdiv_q_2exp(v, v, width);
        const int64_t total = static_cast<int64_t>(low) + carry;
        // Arithmetic shift right for balanced rounding into [-base/2, base/2).
        carry = (total + (base >> 1)) >> width;
        out_digits[i] = total - carry * base;
    }
    while (carry != 0) {
        for (size_t i = 0; i < n; ++i) {
            const unsigned width = static_cast<unsigned>(plan.base_w + plan.widths_flag[i]);
            const int64_t base = int64_t{1} << width;
            const int64_t total = out_digits[i] + carry;
            carry = (total + (base >> 1)) >> width;
            out_digits[i] = total - carry * base;
        }
    }
    mpz_clear(v);
}

void export_balanced_digits(const DwtScalarPlan& plan, const int64_t* digits, mpz_srcptr ring_mod,
                            mpz_ptr out) {
    mpz_set_ui(out, 0);
    const size_t n = plan.shape.n;
    for (size_t i = n; i-- > 0;) {
        const unsigned width = static_cast<unsigned>(plan.base_w + plan.widths_flag[i]);
        mpz_mul_2exp(out, out, width);
        const int64_t d = digits[i];
        if (d >= 0) {
            mpz_add_ui(out, out, static_cast<unsigned long>(d));
        } else {
            mpz_sub_ui(out, out, static_cast<unsigned long>(-d));
        }
    }
    mpz_mod(out, out, ring_mod);
    if (mpz_sgn(out) < 0) mpz_add(out, out, ring_mod);
}

} // namespace ecm_cpu::ibdwt
