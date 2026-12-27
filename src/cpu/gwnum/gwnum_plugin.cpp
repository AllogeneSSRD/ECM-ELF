#include "ecm/stage1/gwnum_abi.h"

#include "gwnum_fft_layout.h"
#include "gwnum_isa_mask.h"
#include "stage1_layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

static_assert(std::string_view(GWNUM_VERSION) == "31.6", "The DLL requires GWNUM 31.6 headers");

namespace {

struct ErrorBuffer {
    char* data;
    uint32_t size;

    template<typename... Args>
    bool report(const char* format, Args... args) const noexcept {
        if (data && size)
            std::snprintf(data, size, format, args...);
        return false;
    }
};

// GWNUM 31.6 lazily initializes process-wide mutexes in gwsetup; share the
// single module-wide setup mutex with CPU Stage2.
std::mutex& setup_mutex = ecm_gwnum_isa::gw_setup_mutex();

struct Point {
    gwnum x{};
    gwnum z{};
};

// Ask Stage1 itself for admissible FFT lengths. Never apply a length from
// a file as the lower bound of the search. Called under setup_mutex.
void stage1_lengths(uint32_t exponent, GwnumPlanInfo& out) {
    ecm_gwnum_isa::ensure_cpu_detected();
    const int available_flags = ecm_gwnum_isa::effective_cpu_flags(CPU_FLAGS);
    if ((available_flags & CPU_SSE2) == 0) return;
    uint32_t minimum = 0;
    for (auto& length : out.lengths) {
        gwhandle probe{};
        gwinit(&probe);
        probe.cpu_flags &= available_flags;
        gwset_num_threads(&probe, 1);
        gwclear_use_benchmarks(&probe);
        gwset_will_error_check(&probe);
        gwset_minimum_fftlen(&probe, minimum);
        const bool valid = !gwinfo(&probe, 1.0, 2, exponent, -1) &&
                           !probe.ZERO_PADDED_FFT && !probe.GENERAL_MMGW_MOD;
        const auto actual = probe.FFTLEN;
        gwdone(&probe);
        if (!valid || !actual || actual < minimum ||
            (minimum && 2ull * actual > 3ull * out.lengths[0])) break;
        length = actual;
        if (!gwnum_medium_exponent(exponent)) break;
        minimum = actual + 1;
    }
}

struct EdwardsRules {
    bool fused, difference, direct, half, alternate;
    EdwardsRules(gwhandle* plan, unsigned exponent)
        : fused(mulmuladd_safe(plan, 0, 0, 0, 0)),
          difference(exponent && addmul_safe(plan, 0, 0, 0)),
          direct(difference && squaresquareadd_safe(plan, 0, 0, 0, 0)),
          half(difference && !direct && mulsquareadd_safe(plan, 0, 0, 0, 0)),
          alternate(difference && !direct && !half && fused &&
                    gwfftlen(plan) == 3072 && squareadd_safe(plan, 0, 0, 0)) {}
    const char* name() const {
        return direct ? "direct" : half ? "half" : alternate ? "alternate" :
               difference ? "normalized" : "explicit";
    }
};

bool spectral_ladder(gwhandle* plan) {
    return mul_safe(plan, 1, 0) && muladd_safe(plan, 0, 1, 0);
}

class Arithmetic {
protected:
    gwhandle gw{};
    std::vector<uint32_t> binary;
    const uint32_t words;
    void put(gwnum dst, const uint32_t* value) {
        binarytogw(&gw, value, words, dst);
    }

    bool get(uint32_t* out, gwnum src, ErrorBuffer error) {
        const long count = gwtobinary(&gw, src, binary.data(), static_cast<uint32_t>(binary.size()));
        if (count < 0)
            return error.report("GWNUM residue conversion failed (%ld)", count);
        if (static_cast<unsigned long>(count) > words)
            return error.report("GWNUM residue exceeds the caller's modulus width");
        std::copy_n(binary.data(), count, out);
        std::fill(out + count, out + words, 0u);
        return true;
    }

    bool ok(ErrorBuffer error) {
        const double roundoff = gw_get_maxerr(&gw);
        const int flags = gw_test_for_error(&gw);
        if (!flags && std::isfinite(roundoff) && roundoff <= 0.40)
            return true;
        return error.report("GWNUM arithmetic at FFT length %lu: flags=%d, max roundoff=%.6f",
                            gwfftlen(&gw), flags, roundoff);
    }

public:
    bool describe(uint32_t exponent, const ecm_gw_fft_layout* layout, GwnumPlanInfo& result) {
        if (!setup_arithmetic(nullptr, exponent, {nullptr, 0}, layout)) return false;
        const std::lock_guard<std::mutex> lock(setup_mutex);
        stage1_lengths(exponent, result);
        if (!result.lengths[0] || (!layout && result.lengths[0] != gw.FFTLEN) ||
            gw.ZERO_PADDED_FFT || gw.GENERAL_MMGW_MOD) return false;
        result.operand_bytes = gwnum_size(&gw);
        result.setup_bytes = gwmemused(&gw);
        result.extra_bits = gw.EXTRA_BITS;
        result.doubling = EdwardsRules(&gw, exponent).name();
        result.ladder = spectral_ladder(&gw) ? "ladder20" : "ladder21";
        return result.operand_bytes && std::isfinite(result.extra_bits);
    }

    bool retry_layout(uint32_t exponent, ecm_gw_fft_layout& result) {
        const double error = gw_get_maxerr(&gw);
        if (gw_test_for_error(&gw) || !std::isfinite(error) || error <= 0.40) return false;
        GwnumPlanInfo available{};
        {
            const std::lock_guard<std::mutex> lock(setup_mutex);
            stage1_lengths(exponent, available);
        }
        for (auto length : available.lengths) {
            if (length <= gw.FFTLEN) continue;
            Arithmetic next(words);
            gwset_minimum_fftlen(&next.gw, length);
            next.gw.bench_pick_nth_fft = 1;
            if (!next.setup_arithmetic(nullptr, exponent, {nullptr, 0}) ||
                next.gw.bench_pick_nth_fft || next.gw.ZERO_PADDED_FFT || next.gw.GENERAL_MMGW_MOD ||
                next.gw.FFTLEN != length || next.gw.EXTRA_BITS <= gw.EXTRA_BITS) return false;
            result = gw_fft_layout(next.gw, 1);
            return true;
        }
        return false;
    }

    void describe_loop(GwnumLoopDescription& result) {
        result.length = gwfftlen(&gw);
        gwfft_description(&gw, result.description);
    }

    uint32_t loop_info(double* error) {
        *error = gw_get_maxerr(&gw);
        return gwfftlen(&gw);
    }

    explicit Arithmetic(uint32_t width) : words(width) {
        // Stage1 uses CPU features, not GWNUM's clock-based time estimates.
        // Detect once before gwinit to avoid its all-core speed calibration.
        ecm_gwnum_isa::ensure_cpu_detected();
        gwinit(&gw);
        gw.cpu_flags &= ecm_gwnum_isa::effective_cpu_flags(CPU_FLAGS);
    }

    ~Arithmetic() {
        const std::lock_guard<std::mutex> lock(setup_mutex);
        gwdone(&gw);
    }
    Arithmetic(const Arithmetic&) = delete;
    Arithmetic& operator=(const Arithmetic&) = delete;

    bool setup_arithmetic(const uint32_t* modulus, uint32_t exponent, ErrorBuffer error,
                          const ecm_gw_fft_layout* layout = nullptr) {
        if ((gw.cpu_flags & CPU_SSE2) == 0)
            return error.report("%s", ecm_gwnum_isa::kSse2DisabledMessage);
        gwset_num_threads(&gw, 1);
        gwclear_use_benchmarks(&gw);
        gwset_will_error_check(&gw);
        if (layout) {
            if (!exponent || !layout->length || layout->length > UINT32_MAX ||
                !layout->ordinal || layout->ordinal > 256)
                return error.report("Invalid Stage1 FFT selection");
            const std::lock_guard<std::mutex> lock(setup_mutex);
            GwnumPlanInfo allowed{};
            stage1_lengths(exponent, allowed);
            if (std::find(std::begin(allowed.lengths), std::end(allowed.lengths), layout->length) ==
                std::end(allowed.lengths)) return error.report("Stage1 FFT length not available");
            gwset_minimum_fftlen(&gw, static_cast<unsigned long>(layout->length));
            gw.bench_pick_nth_fft = layout->ordinal;
        }

        int result;
        {
            const std::lock_guard<std::mutex> lock(setup_mutex);
            result = exponent ? gwsetup(&gw, 1.0, 2, exponent, -1)
                              : gwsetup_general_mod(&gw, modulus, words);
        }
        if (result) {
            char reason[192]{};
            gwerror_text(&gw, result, reason, sizeof(reason));
            return error.report("GWNUM setup failed (%d): %s", result, reason);
        }
        if (layout && (gw.bench_pick_nth_fft || gw.ZERO_PADDED_FFT || gw.GENERAL_MMGW_MOD ||
                       !gw_same_fft_layout(*layout, gw_fft_layout(gw, layout->ordinal))))
            return error.report("Stage1 FFT layout not available");
        gwerror_checking(&gw, 1);
        // General plans can have an internal bit length larger than the modulus.
        binary.resize(static_cast<size_t>(gw.bit_length) / 32 + 8);

        return true;
    }
};

class Ladder : public Arithmetic {
    Point points[3];
    Point* p0 = &points[0];
    Point* p1 = &points[1];
    Point* sum = &points[2];
    gwnum a24{};
    gwnum xdiff{};
    gwnum plus{};
    gwnum minus{};
    gwnum other_plus{};
    gwnum other_minus{};
    gwnum a{};
    gwnum b{};
    gwnum e{};
    int input_normalize = GWADD_FORCE_NORMALIZE;
    bool spectral_difference = false;

    void add_sub(Point p, gwnum plus_dst, gwnum minus_dst) {
        gwaddsub4o(&gw, p.x, p.z, plus_dst, minus_dst, input_normalize);
    }

    void finish_double(Point out) {
        // a = (X+Z)^2, b = (X-Z)^2, e = a-b.
        if (spectral_difference) {
            gwmul3(&gw, a, b, out.x, GWMUL_FFT_S12);
            gwsub3o(&gw, a, b, e, GWADD_DELAY_NORMALIZE);
        } else {
            gwsub3o(&gw, a, b, e, GWADD_FORCE_NORMALIZE);
            gwmul3(&gw, a, b, out.x, GWMUL_FFT_S2);
        }
        gwmuladd4(&gw, a24, e, b, a, GWMUL_PRESERVE_S1 |
                  (spectral_difference ? GWMUL_PRESERVE_S2 : GWMUL_FFT_S2));
        gwmul3(&gw, e, a, out.z, 0);
    }

    void double_point(Point out, Point p) {
        add_sub(p, plus, minus);
        gwsquare2(&gw, plus, a, 0);
        gwsquare2(&gw, minus, b, 0);
        finish_double(out);
    }

    void advance_bit(Point next, Point doubled, Point other) {
        add_sub(doubled, plus, minus);
        add_sub(other, other_plus, other_minus);

        // xADD and xDBL share the transforms of the doubled point's X±Z.
        gwmul3(&gw, plus, other_minus, a, GWMUL_FFT_S1);
        gwmul3(&gw, minus, other_plus, b, GWMUL_FFT_S1);
        gwaddsub4o(&gw, a, b, other_plus, other_minus, input_normalize);
        gwsquare2(&gw, other_plus, next.x, 0);
        gwsquare2(&gw, other_minus, e, 0);
        gwmul3(&gw, e, xdiff, next.z, GWMUL_PRESERVE_S2);

        gwsquare2(&gw, plus, a, 0);
        gwsquare2(&gw, minus, b, 0);
        finish_double(doubled);
    }

public:
    explicit Ladder(uint32_t width) : Arithmetic(width) {}

    bool setup(const uint32_t* modulus, uint32_t exponent, ErrorBuffer error,
               const ecm_gw_fft_layout* layout) {
        if (!setup_arithmetic(modulus, exponent, error, layout)) return false;
        if (square_safe(&gw, 1) && mul_safe(&gw, 1, 1))
            input_normalize = GWADD_DELAY_NORMALIZE;
        spectral_difference = spectral_ladder(&gw);
        for (gwnum* field : {&a24, &xdiff, &plus, &minus, &other_plus, &other_minus, &a, &b, &e}) {
            *field = gwalloc(&gw);
            if (!*field)
                return error.report("GWNUM scratch allocation failed");
        }
        for (auto& p : points) {
            p = {gwalloc(&gw), gwalloc(&gw)};
            if (!p.x || !p.z)
                return error.report("GWNUM point allocation failed");
        }
        return true;
    }

    bool initialize(const uint32_t* a24_value, const uint32_t* xdiff_value,
                    const uint32_t* x0, const uint32_t* z0,
                    const uint32_t* x1, const uint32_t* z1, ErrorBuffer error) {
        put(a24, a24_value);
        put(xdiff, xdiff_value);
        gwfft(&gw, a24, a24);
        gwfft(&gw, xdiff, xdiff);
        put(p0->x, x0);
        put(p0->z, z0);
        if (x1) {
            put(p1->x, x1);
            put(p1->z, z1);
        } else {
            double_point(*p1, *p0);
        }
        return ok(error);
    }

    bool advance(const uint8_t* bits, size_t count, ErrorBuffer error) {
        for (size_t i = 0; i < count; ++i) {
            Point*& doubled = bits[i] ? p1 : p0;
            Point*& other = bits[i] ? p0 : p1;
            advance_bit(*sum, *doubled, *other);
            std::swap(other, sum);
        }
        return ok(error);
    }

    bool read(uint32_t* x0, uint32_t* z0, uint32_t* x1, uint32_t* z1, ErrorBuffer error) {
        return ok(error) && get(x0, p0->x, error) && get(z0, p0->z, error) &&
               (!x1 || (get(x1, p1->x, error) && get(z1, p1->z, error))) && ok(error);
    }
};

bool is_mersenne(const uint32_t* modulus, uint32_t words, uint32_t exponent) {
    if ((exponent - 1) / 32 + 1 != words)
        return false;
    const uint32_t full_limb = std::numeric_limits<uint32_t>::max();
    const uint32_t high_limb = full_limb >> ((32 - exponent % 32) % 32);
    return modulus[words - 1] == high_limb &&
           std::all_of(modulus, modulus + words - 1, [=](uint32_t limb) { return limb == full_limb; });
}

bool is_residue(const uint32_t* value, const uint32_t* modulus, uint32_t words) {
    return std::lexicographical_compare(std::make_reverse_iterator(value + words),
                                        std::make_reverse_iterator(value),
                                        std::make_reverse_iterator(modulus + words),
                                        std::make_reverse_iterator(modulus));
}

void* create_layout(const uint32_t* modulus, uint32_t words, uint32_t mersenne_exponent,
             const uint32_t* a24, const uint32_t* xdiff, const uint32_t* x0,
             const uint32_t* z0, const uint32_t* x1, const uint32_t* z1,
             char* error_data, uint32_t error_size, const ecm_gw_fft_layout* layout) noexcept {
    const ErrorBuffer error{error_data, error_size};
    if (!modulus || !words || words > static_cast<uint32_t>(std::numeric_limits<int>::max()) / 32 ||
        modulus[words - 1] == 0 || !(modulus[0] & 1) || (words == 1 && modulus[0] < 3) ||
        !a24 || !xdiff || !x0 || !z0 || bool(x1) != bool(z1)) {
        error.report("Invalid GWNUM ladder modulus or coordinates");
        return nullptr;
    }
    if (mersenne_exponent && !is_mersenne(modulus, words, mersenne_exponent)) {
        error.report("GWNUM Mersenne exponent does not match the modulus");
        return nullptr;
    }
    for (const auto* coordinate : {a24, xdiff, x0, z0, x1, z1}) {
        if (coordinate && !is_residue(coordinate, modulus, words)) {
            error.report("GWNUM ladder residue is outside the modulus");
            return nullptr;
        }
    }
    try {
        auto ladder = std::make_unique<Ladder>(words);
        if (ladder->setup(modulus, mersenne_exponent, error, layout) &&
            ladder->initialize(a24, xdiff, x0, z0, x1, z1, error))
            return ladder.release();
    } catch (const std::exception& exception) {
        error.report("GWNUM setup failed: %s", exception.what());
    } catch (...) {
        error.report("GWNUM setup failed");
    }
    return nullptr;
}

int advance(void* context, const uint8_t* bits, size_t count,
            char* error_data, uint32_t error_size) noexcept {
    const ErrorBuffer error{error_data, error_size};
    if (!context || (!bits && count)) {
        error.report("Invalid GWNUM ladder input");
        return 1;
    }
    return static_cast<Ladder*>(context)->advance(bits, count, error) ? 0 : 1;
}

int read(void* context, uint32_t* x0, uint32_t* z0, uint32_t* x1, uint32_t* z1,
         char* error_data, uint32_t error_size) noexcept {
    const ErrorBuffer error{error_data, error_size};
    if (!context || !x0 || !z0 || bool(x1) != bool(z1)) {
        error.report("Invalid GWNUM ladder output");
        return 1;
    }
    return static_cast<Ladder*>(context)->read(x0, z0, x1, z1, error) ? 0 : 1;
}

void destroy(void* context) noexcept {
    delete static_cast<Ladder*>(context);
}

class EdwardsNaf : public Arithmetic {
    struct Affine { gwnum x, y, dxy; };
    std::vector<Affine> table;
    gwnum x{}, y{}, z{}, t{};
    gwnum a{}, b{}, c{}, e{}, f{}, g{}, h{};
    gwnum half{};
    uint32_t alternate_exponent = 0;
    Affine step{};
    gwnum step_z{}, curve_d{};
    // Keep every block's final prefix and reuse the other slots across
    // blocks. During the reverse scan the last block is already resident.
    static constexpr size_t prefix_block = 16;
    std::vector<gwnum> prefix;

    gwnum prefix_at(size_t i) const {
        const size_t offset = i % prefix_block;
        return prefix[offset == prefix_block - 1 ? offset + i / prefix_block : offset];
    }

    void extend_prefix(size_t i) {
        if (i == 0) gwcopy(&gw, table.front().dxy, prefix_at(0));
        else gwmul3(&gw, prefix_at(i - 1), table[i].dxy, prefix_at(i), GWMUL_FFT_S12);
    }

    bool prepared = false;
    bool fused = false;
    bool fused_double = false;
    bool fused_difference = false;
    int normalize = GWADD_FORCE_NORMALIZE;
    bool ready = false;
    std::vector<uint32_t> modulus_words;

    // Both formulas end with (EF, GH, FG). Only a nonzero column needs T.
    void finish(bool extended) {
        const int keep = extended ? GWMUL_FFT_S12 : GWMUL_FFT_S2;
        gwmul3(&gw, e, f, x, keep);
        gwmul3(&gw, h, g, y, keep);
        gwmul3(&gw, f, g, z, 0);
        if (extended) gwmul3(&gw, e, h, t, 0);
    }

    // On the cyclic path the non-extended double visits just x,y,z,a,e.
    // Each swap renames a dead input, keeping all FFT payloads in place.
    void twice(bool extended) {
        if (!fused_difference) {
            gwsquare2(&gw, z, c, GWMUL_MULBYCONST);
            gwsquare2(&gw, x, a, GWMUL_FFT_S1);
            gwmul3(&gw, x, y, e, GWMUL_FFT_S2 | GWMUL_MULBYCONST);
            gwsquare2(&gw, y, b, 0);
            gwaddsub4o(&gw, a, b, g, h, GWADD_FORCE_NORMALIZE);
            gwsub3o(&gw, g, c, f, normalize);
            finish(extended);
            return;
        }
        gwsquare2(&gw, z, z, GWMUL_MULBYCONST);
        gwsquare2(&gw, x, a, GWMUL_FFT_S1 | (fused_double ? GWMUL_MULBYCONST : 0));
        gwmul3(&gw, x, y, e, GWMUL_FFT_S2 | GWMUL_MULBYCONST);
        // y holds G. Overwrite a with GH unless EH still needs H.
        if (fused_double) {
            // H = 2X^2 - G. With intermediate headroom use G = Y^2 + (2X^2)/2.
            if (half) gwmulmuladd5(&gw, half, a, y, y, y, GWMUL_FFT_S2);
            else gwmulmuladd5(&gw, x, x, y, y, y, 0);
            gwsubmul4(&gw, a, y, y, extended ? x : a, extended ? GWMUL_FFT_S123 : GWMUL_FFT_S23);
            if (extended) gwsubmul4(&gw, a, y, e, t, GWMUL_FFT_S3);
        } else {
            gwsquare2(&gw, y, y, 0);
            gwaddsub4o(&gw, a, y, y, a, GWADD_FORCE_NORMALIZE);
            gwmul3(&gw, a, y, extended ? x : a, extended ? GWMUL_FFT_S12 : GWMUL_FFT_S2);
            if (extended) gwmul3(&gw, a, e, t, GWMUL_FFT_S2);
        }
        if (extended) std::swap(a, x);
        // F = G - 2Z^2. Retain the spectrum of 2Z^2 for the second product.
        gwsubmul4(&gw, y, z, y, x, GWMUL_FFT_S2);
        gwsubmul4(&gw, y, z, e, e, 0);
        std::swap(x, z);
        std::swap(y, a);
        std::swap(x, e);
    }

    // Low-headroom cyclic FFTs: Algorithm 7, with our signs on entry.
    // Store FFT(U=2X), V=Y+X, W=2Z across consecutive doubles. This pays
    // the normalized X^2 +/- Y^2 pass just once per run, on entry.
    void enter_alternate() {
        gwsquare2(&gw, z, z, GWMUL_MULBYCONST);
        gwsquare2(&gw, x, a, GWMUL_FFT_S1);
        gwmul3(&gw, x, y, e, GWMUL_FFT_S2 | GWMUL_MULBYCONST);
        gwsquare2(&gw, y, y, 0);
        gwaddsub4o(&gw, a, y, y, a, GWADD_FORCE_NORMALIZE);
        gwsubmul4(&gw, y, z, y, x, GWMUL_FFT_S12 | GWMUL_MULBYCONST);
        gwsubmul4(&gw, y, z, e, e, GWMUL_MULBYCONST);
        gwmulmuladd5(&gw, y, a, half, e, y, GWMUL_FFT_S4);
        std::swap(z, x);
        std::swap(e, x);
    }

    void twice_alternate(bool leave, bool extended) {
        // a = 2V^2, y = 2V(V-U) = -2H, x = U^2-2H = 2G.
        // z = W^2-2G = -2F on exit, twice that when staying.
        gwsquare2(&gw, y, a, GWMUL_FFT_S1 | GWMUL_MULBYCONST);
        gwsubmul4(&gw, y, x, y, y, GWMUL_MULBYCONST);
        gwmuladd4(&gw, x, x, y, x, GWMUL_FFT_S3);
        gwmulsub4(&gw, z, z, x, z, GWMUL_FFT_S3 | (leave ? 0 : GWMUL_MULBYCONST));
        gwmul3(&gw, z, x, e, GWMUL_FFT_S1);
        if (leave) {
            gwsubmul4(&gw, a, x, z, z, extended ? GWMUL_FFT_S1 : 0);
            if (extended) gwsubmul4(&gw, a, x, y, t, 0);
            gwmul3(&gw, y, x, y, 0);
            std::swap(x, z);
            std::swap(e, z);
        } else {
            gwsubmul4(&gw, a, x, z, a, 0);
            gwmulmuladd5(&gw, y, x, half, a, y, GWMUL_FFT_S4);
            std::swap(x, a);
            std::swap(z, e);
        }
    }

    // Each alternate double introduces a common factor -4. Undo the
    // accumulated signed power of two once per block, so even the raw XYZ
    // exported through the original ABI are independent of chunk boundaries.
    void remove_scale(uint32_t shift, bool negative) {
        if (!shift && !negative) return;
        const unsigned bit = shift ? alternate_exponent - shift : 0;
        if (negative) std::copy_n(modulus_words.data(), words, binary.data());
        else std::fill_n(binary.data(), words, 0u);
        binary[bit / 32] ^= uint32_t{1} << (bit % 32);
        put(b, binary.data());
        gwfft(&gw, b, b);
        for (auto coord : {x, y, z}) gwmul3(&gw, coord, b, coord, GWMUL_PRESERVE_S2);
    }

    void mixed(const Affine& q, bool negative, bool extended = false) {
        // For -Q, negate xq and d*xq*yq by reversing the product signs.
        // E = X*yq +/- Y*xq, H = Y*yq -/+ X*xq, F,G = Z -/+ T*dxy.
        gwmul3(&gw, t, q.dxy, t, GWMUL_PRESERVE_S2);
        gwaddsub4o(&gw, z, t, negative ? f : g, negative ? g : f, normalize);
        if (fused) {
            const auto cross = negative ? gwmulmulsub5 : gwmulmuladd5;
            const auto diagonal = negative ? gwmulmuladd5 : gwmulmulsub5;
            constexpr int preserve = GWMUL_PRESERVE_S2 | GWMUL_PRESERVE_S4;
            cross(&gw, x, q.y, y, q.x, e, GWMUL_FFT_S13 | preserve);
            diagonal(&gw, y, q.y, x, q.x, h, preserve);
        } else {
            gwmul3(&gw, x, q.y, a, GWMUL_FFT_S1 | GWMUL_PRESERVE_S2);
            gwmul3(&gw, y, q.x, b, GWMUL_FFT_S1 | GWMUL_PRESERVE_S2);
            if (negative) gwsub3o(&gw, a, b, e, normalize);
            else gwadd3o(&gw, a, b, e, normalize);
            gwmul3(&gw, y, q.y, a, GWMUL_PRESERVE_S2);
            gwmul3(&gw, x, q.x, b, GWMUL_PRESERVE_S2);
            if (negative) gwadd3o(&gw, a, b, h, normalize);
            else gwsub3o(&gw, a, b, h, normalize);
        }
        finish(extended);
    }

    bool load_point(const uint32_t* xyz, ErrorBuffer error) {
        for (auto slot : {x, y, z}) {
            if (!is_residue(xyz, modulus_words.data(), words))
                return error.report("GWNUM Edwards coordinate outside modulus");
            put(slot, xyz);
            xyz += words;
        }
        return true;
    }

public:
    explicit EdwardsNaf(uint32_t width) : Arithmetic(width) {}

    bool setup(const uint32_t* modulus, uint32_t exponent, uint32_t entries, ErrorBuffer error,
               const ecm_gw_fft_layout* layout) {
        if (!setup_arithmetic(modulus, exponent, error, layout)) return false;
        modulus_words.assign(modulus, modulus + words);
        gwsetmulbyconst(&gw, 2);
        const EdwardsRules rules(&gw, exponent);
        fused = rules.fused;
        fused_difference = rules.difference;
        fused_double = rules.direct || rules.half;
        if (rules.alternate) alternate_exponent = exponent;
        if (rules.alternate || rules.half) {
            half = gwalloc(&gw);
            if (!half) return error.report("GWNUM Edwards half allocation failed");
            std::vector<uint32_t> value(words);
            value.back() = uint32_t{1} << ((exponent - 1) % 32);
            put(half, value.data());
            gwfft(&gw, half, half);
        }
        if (mul_safe(&gw, 1, 1)) normalize = GWADD_DELAY_NORMALIZE;
        for (auto slot : {&x, &y, &z, &t, &a, &b, &c, &e, &f, &g, &h})
            if (!(*slot = gwalloc(&gw))) return error.report("GWNUM Edwards scratch allocation failed");
        if (exponent >= 10000) {
            step = {gwalloc(&gw), gwalloc(&gw), gwalloc(&gw)};
            step_z = gwalloc(&gw);
            curve_d = gwalloc(&gw);
            if (!step.x || !step.y || !step.dxy || !step_z || !curve_d)
                return error.report("GWNUM Edwards step allocation failed");
            prefix.resize((std::min)(size_t(entries), prefix_block - 1 + entries / prefix_block));
            for (auto& slot : prefix)
                if (!(slot = gwalloc(&gw))) return error.report("GWNUM Edwards prefix allocation failed");
        }
        table.resize(entries);
        // One allocation for a medium native dictionary. The multiplier
        // consumes dxy first, then x and y. Keep those spectra together.
        // GWNUM owns both array and individual allocations until gwdone.
        gwarray slots = nullptr;
        if (gwnum_medium_exponent(exponent) && entries >= prefix_block) {
            const auto scramble = gw.scramble_arrays;
            gw.scramble_arrays = 0;
            slots = gwalloc_array(&gw, 3ull * entries);
            gw.scramble_arrays = scramble;
        }
        for (auto& q : table) {
            if (slots) {
                q = {slots[1], slots[2], slots[0]};
                slots += 3;
            } else {
                q = {gwalloc(&gw), gwalloc(&gw), gwalloc(&gw)};
            }
            if (!q.x || !q.y || !q.dxy) return error.report("GWNUM Edwards dictionary allocation failed");
        }
        return true;
    }

    bool reset(const uint32_t* xyz, const uint32_t* values, ErrorBuffer error) {
        ready = false;
        prepared = false;
        if (!load_point(xyz, error)) return false;
        for (auto& q : table) {
            for (auto slot : {q.x, q.y, q.dxy}) {
                if (!is_residue(values, modulus_words.data(), words))
                    return error.report("GWNUM Edwards dictionary residue outside modulus");
                put(slot, values);
                gwfft(&gw, slot, slot);
                values += words;
            }
            values += words; // shared host table's x+y slot
        }
        ready = ok(error);
        return ready;
    }

    // Same odd multiples and Z product as ntt::affine_dictionary. Until the
    // reverse scan, each dxy slot holds the corresponding projective Z.
    bool prepare_dictionary(const uint32_t* xyd, uint32_t* product, ErrorBuffer error) {
        ready = prepared = false;
        if (prefix.empty()) return error.report("GWNUM Edwards dictionary requires a Mersenne plan >= 10000 bits");
        for (size_t i = 0; i < 3; ++i)
            if (!is_residue(xyd + i * words, modulus_words.data(), words))
                return error.report("GWNUM Edwards seed outside modulus");
        put(x, xyd);
        put(y, xyd + words);
        put(curve_d, xyd + 2 * words);
        dbltogw(&gw, 1.0, z);
        auto& first = table.front();
        gwcopy(&gw, x, first.x);
        gwcopy(&gw, y, first.y);
        gwcopy(&gw, z, first.dxy);
        extend_prefix(0);

        // Fixed projective step 2P. Fold d into its T and transform once.
        twice(true);
        gwfft(&gw, x, step.x);
        gwfft(&gw, y, step.y);
        gwfft(&gw, z, step_z);
        gwmul3(&gw, t, curve_d, step.dxy, GWMUL_FFT_S2);
        gwfft(&gw, step.dxy, step.dxy);
        gwcopy(&gw, first.x, x);
        gwcopy(&gw, first.y, y);
        gwcopy(&gw, first.dxy, z);
        gwmul3(&gw, x, y, t, GWMUL_FFT_S12);
        for (size_t i = 1; i < table.size(); ++i) {
            // Projective addition differs from mixed addition by Z *= Z(2P).
            gwmul3(&gw, z, step_z, z, GWMUL_PRESERVE_S2);
            mixed(step, false, true);
            auto& q = table[i];
            gwcopy(&gw, x, q.x);
            gwcopy(&gw, y, q.y);
            gwcopy(&gw, z, q.dxy);
            extend_prefix(i);
        }
        prepared = ok(error) && get(product, prefix_at(table.size() - 1), error) && ok(error);
        return prepared;
    }

    bool reset_prepared(const uint32_t* xyz, const uint32_t* inverse, ErrorBuffer error) {
        if (!prepared || !is_residue(inverse, modulus_words.data(), words))
            return error.report("Invalid GWNUM Edwards batch inverse or unprepared dictionary");
        prepared = false;
        put(a, inverse);
        for (size_t i = table.size(); i-- > 0;) {
            auto& q = table[i];
            if (i) {
                // Earlier blocks still contain their original projective Zs.
                if ((i + 1) % prefix_block == 0 && i + 1 < table.size()) {
                    for (size_t j = i + 1 - prefix_block; j < i; ++j) extend_prefix(j);
                }
                gwmul3(&gw, prefix_at(i - 1), a, b, GWMUL_FFT_S2);
                gwmul3(&gw, a, q.dxy, a, 0);
                gwmul3(&gw, q.x, b, q.x, GWMUL_FFT_S2);
                gwmul3(&gw, q.y, b, q.y, 0);
            }
            // X and Y are affine modulo the target, including on a carrier.
            gwmul3(&gw, q.x, q.y, c, GWMUL_FFT_S12);
            gwmul3(&gw, c, curve_d, q.dxy, GWMUL_PRESERVE_S2);
            gwfft(&gw, q.dxy, q.dxy);
        }
        ready = load_point(xyz, error) && ok(error);
        return ready;
    }

    bool advance(const int16_t* digits, size_t count, ErrorBuffer error) {
        if (!ready) return error.report("GWNUM Edwards point not initialized");
        const bool use_alternate = alternate_exponent && count >= 128;
        bool alternate = false, negative = false;
        uint32_t shift = 0;
        for (size_t i = 0; i < count; ++i) {
            const int digit = digits[i];
            const auto magnitude = unsigned(std::abs(digit));
            if (digit && (!(magnitude & 1) || magnitude / 2 >= table.size()))
                return error.report("Invalid Edwards NAF digit %d", digit);
            if (!use_alternate) {
                twice(digit != 0);
            } else {
                const bool stay = !digit && i + 1 < count;
                if (alternate) twice_alternate(!stay, digit != 0);
                else if (stay) enter_alternate();
                else twice(digit != 0);
                // Doubling is homogeneous of degree four, mixed addition
                // of degree two. Both discard the previous sign.
                negative = alternate && !digit;
                shift = (4 * shift + (alternate ? 2 : 0)) * (digit ? 2 : 1) % alternate_exponent;
                alternate = stay;
            }
            if (digit) mixed(table[magnitude / 2], digit < 0);
        }
        remove_scale(shift, negative);
        return ok(error);
    }

    bool read(uint32_t* xyz, ErrorBuffer error) {
        return ready && ok(error) && get(xyz, x, error) && get(xyz + words, y, error) &&
               get(xyz + 2 * words, z, error) && ok(error);
    }
};

void* create_naf_layout(const uint32_t* modulus, uint32_t words, uint32_t exponent, uint32_t entries,
                 char* message, uint32_t size, const ecm_gw_fft_layout* layout) noexcept {
    const ErrorBuffer error{message, size};
    if (!modulus || !words || words > INT32_MAX / 32 || !modulus[words - 1] ||
        !(modulus[0] & 1) || (words == 1 && modulus[0] < 3) ||
        (exponent && !is_mersenne(modulus, words, exponent)) ||
        entries < 2 || entries > 1024) {
        error.report("Invalid GWNUM Edwards modulus or dictionary size");
        return nullptr;
    }
    try {
        auto plan = std::make_unique<EdwardsNaf>(words);
        if (plan->setup(modulus, exponent, entries, error, layout)) return plan.release();
    } catch (...) {
        error.report("GWNUM Edwards setup failed");
    }
    return nullptr;
}

const ecm_gwnum_naf_api naf_api{
    sizeof(ecm_gwnum_naf_api),
    [](const uint32_t* n, uint32_t w, uint32_t p, uint32_t entries, char* msg, uint32_t size) {
        return create_naf_layout(n, w, p, entries, msg, size, nullptr);
    },
    [](void* ctx, const uint32_t* xyz, const uint32_t* table, char* msg, uint32_t size) noexcept -> int {
        return !ctx || !xyz || !table || !static_cast<EdwardsNaf*>(ctx)->reset(xyz, table, {msg, size});
    },
    [](void* ctx, const int16_t* digits, size_t count, char* msg, uint32_t size) noexcept -> int {
        return !ctx || !digits || !static_cast<EdwardsNaf*>(ctx)->advance(digits, count, {msg, size});
    },
    [](void* ctx, uint32_t* xyz, char* msg, uint32_t size) noexcept -> int {
        return !ctx || !xyz || !static_cast<EdwardsNaf*>(ctx)->read(xyz, {msg, size});
    },
    [](void* ctx) noexcept { delete static_cast<EdwardsNaf*>(ctx); },
    [](void* ctx, const uint32_t* seed, uint32_t* product, char* msg, uint32_t size) noexcept -> int {
        return !ctx || !seed || !product ||
               !static_cast<EdwardsNaf*>(ctx)->prepare_dictionary(seed, product, {msg, size});
    },
    [](void* ctx, const uint32_t* xyz, const uint32_t* inverse, char* msg, uint32_t size) noexcept -> int {
        return !ctx || !xyz || !inverse ||
               !static_cast<EdwardsNaf*>(ctx)->reset_prepared(xyz, inverse, {msg, size});
    }
};

class EdwardsAuxiliary : public Arithmetic {
    gwnum x{}, y{}, z{};
    std::array<gwnum, 7> work{};

    void set(gwnum out, uint32_t value) { binarytogw(&gw, &value, 1, out); }
    void square(gwnum out, gwnum in) { gwsquare2(&gw, in, out, 0); }
    void mul(gwnum out, gwnum left, gwnum right) { gwmul3(&gw, left, right, out, 0); }
    void add(gwnum out, gwnum left, gwnum right) {
        gwadd3o(&gw, left, right, out, GWADD_FORCE_NORMALIZE);
    }
    void sub(gwnum out, gwnum left, gwnum right) {
        gwsub3o(&gw, left, right, out, GWADD_FORCE_NORMALIZE);
    }

    void double_point() {
        const auto [a, b, c, s, m, u, v] = work;
        square(a, x);
        square(b, y);
        square(c, b);
        mul(s, x, b);
        gwsmallmul(&gw, 4, s);
        gwsmallmul(&gw, 3, a);
        square(m, z);
        square(m, m);
        gwsmallmul(&gw, 8, m);
        sub(m, a, m);
        square(u, m);
        sub(u, u, s);
        sub(u, u, s);
        sub(v, s, u);
        mul(v, m, v);
        gwsmallmul(&gw, 8, c);
        mul(z, y, z);
        add(z, z, z);
        sub(y, v, c);
        gwcopy(&gw, u, x);
    }

    void add_base() {
        // Mixed Jacobian addition with the fixed affine point (12, 40).
        const auto [h, r, hh, j, v, u, t] = work;
        square(hh, z);
        mul(r, hh, z);
        gwsmallmul(&gw, 40, r);
        gwcopy(&gw, hh, h);
        gwsmallmul(&gw, 12, h);
        sub(h, h, x);
        sub(r, r, y);
        square(hh, h);
        mul(j, hh, h);
        mul(v, x, hh);
        square(u, r);
        sub(u, u, j);
        sub(u, u, v);
        sub(u, u, v);
        sub(t, v, u);
        mul(t, r, t);
        mul(y, y, j);
        sub(y, t, y);
        mul(z, z, h);
        gwcopy(&gw, u, x);
    }

public:
    explicit EdwardsAuxiliary(uint32_t width) : Arithmetic(width) {}

    bool setup(const uint32_t* modulus, uint32_t exponent) {
        if (!setup_arithmetic(modulus, exponent, {})) return false;
        for (auto& value : work) {
            value = gwalloc(&gw);
            if (!value) return false;
        }
        x = gwalloc(&gw);
        y = gwalloc(&gw);
        z = gwalloc(&gw);
        return x && y && z;
    }

    bool point(uint64_t sigma, uint32_t* out_x, uint32_t* out_y, uint32_t* out_z) {
        gw_clear_error(&gw);
        gw_clear_maxerr(&gw);
        set(x, 12);
        set(y, 40);
        set(z, 1);
        uint64_t bit = uint64_t{1} << 63;
        while (!(bit & sigma)) bit >>= 1;
        while ((bit >>= 1)) {
            double_point();
            if (bit & sigma) add_base();
        }
        return ok({}) && get(out_x, x, {}) && get(out_y, y, {}) && get(out_z, z, {}) && ok({});
    }

    bool multiply(const uint32_t* left, const uint32_t* right, uint32_t* out) {
        gw_clear_error(&gw);
        gw_clear_maxerr(&gw);
        put(x, left);
        if (left == right) square(z, x);
        else {
            put(y, right);
            mul(z, x, y);
        }
        return ok({}) && get(out, z, {}) && ok({});
    }
};

void* create_edwards(const uint32_t* modulus, uint32_t words, uint32_t exponent) noexcept {
    if (!words || (!exponent && !modulus)) return nullptr;
    try {
        auto plan = std::make_unique<EdwardsAuxiliary>(words);
        return plan->setup(modulus, exponent) ? plan.release() : nullptr;
    } catch (...) {
        return nullptr;
    }
}

int edwards_auxiliary_point(void* context, uint64_t sigma, uint32_t* x, uint32_t* y, uint32_t* z) noexcept {
    return context && sigma && x && y && z &&
           static_cast<EdwardsAuxiliary*>(context)->point(sigma, x, y, z) ? 0 : 1;
}

void destroy_edwards(void* context) noexcept {
    delete static_cast<EdwardsAuxiliary*>(context);
}

int edwards_multiply(void* context, const uint32_t* left, const uint32_t* right, uint32_t* out) noexcept {
    return context && left && right && out &&
           static_cast<EdwardsAuxiliary*>(context)->multiply(left, right, out) ? 0 : 1;
}

const ecm_gwnum_edwards_api edwards_api{
    sizeof(ecm_gwnum_edwards_api), create_edwards, edwards_auxiliary_point, destroy_edwards, edwards_multiply
};

const ecm_gwnum_api api{
    ECM_GWNUM_ABI_VERSION,
    sizeof(ecm_gwnum_api),
    GWNUM_VERSION,
    [](const uint32_t* n, uint32_t w, uint32_t p, const uint32_t* a, const uint32_t* x,
       const uint32_t* x0, const uint32_t* z0, const uint32_t* x1, const uint32_t* z1, char* msg, uint32_t size) {
        return create_layout(n, w, p, a, x, x0, z0, x1, z1, msg, size, nullptr);
    },
    advance,
    read,
    destroy
};

}  // namespace

extern "C" __declspec(dllexport) const ecm_gwnum_api* ecm_gwnum_get_api(uint32_t abi_version) noexcept {
    return abi_version == ECM_GWNUM_ABI_VERSION ? &api : nullptr;
}

extern "C" __declspec(dllexport) const ecm_gwnum_edwards_api* ecm_gwnum_edwards_get_api(uint32_t version) noexcept {
    return version == ECM_GWNUM_EDWARDS_ABI_VERSION ? &edwards_api : nullptr;
}

extern "C" __declspec(dllexport) const ecm_gwnum_naf_api* ecm_gwnum_naf_get_api(uint32_t version) noexcept {
    return version == ECM_GWNUM_NAF_ABI_VERSION ? &naf_api : nullptr;
}

// Optional diagnostics for the worker that owns the live plan. Keep ABI 1
// unchanged so older plugins can still run ordinary Stage1 tasks.
extern "C" __declspec(dllexport) uint32_t ecm_gwnum_loop_info(
    void* plan, int edwards, double* roundoff) noexcept {
    if (!plan || !roundoff) return 0;
    return edwards ? static_cast<EdwardsNaf*>(plan)->loop_info(roundoff)
                   : static_cast<Ladder*>(plan)->loop_info(roundoff);
}

extern "C" __declspec(dllexport) int ecm_gwnum_loop_description_v1(
    void* plan, int edwards, GwnumLoopDescription* result) noexcept {
    if (!plan || !result) return 0;
    *result = {};
    if (edwards) static_cast<EdwardsNaf*>(plan)->describe_loop(*result);
    else static_cast<Ladder*>(plan)->describe_loop(*result);
    return result->length != 0;
}

extern "C" __declspec(dllexport) const char* ecm_gwnum_loop_build() noexcept {
    return ECM_GW_LOOP_BUILD;
}

extern "C" __declspec(dllexport) const GwnumLoopLayouts* ecm_gwnum_loop_layouts(uint32_t version) noexcept {
    static const GwnumLoopLayouts layouts{create_naf_layout, create_layout};
    return version == 1 ? &layouts : nullptr;
}

extern "C" __declspec(dllexport) int ecm_gwnum_stage1_plan_v1(
    uint32_t exponent, const ecm_gw_fft_layout* layout, GwnumPlanInfo* out) noexcept {
    if (!out || !gwnum_medium_exponent(exponent)) return 0;
    try {
        *out = {};
        Arithmetic plan((exponent + 31) / 32);
        return plan.describe(exponent, layout, *out);
    } catch (...) {
        return 0;
    }
}

extern "C" __declspec(dllexport) int ecm_gwnum_edwards_retry_v1(
    void* plan, uint32_t exponent, ecm_gw_fft_layout* out) noexcept {
    if (!plan || !out || !gwnum_medium_exponent(exponent)) return 0;
    try {
        return static_cast<EdwardsNaf*>(plan)->retry_layout(exponent, *out);
    } catch (...) {
        return 0;
    }
}

extern "C" __declspec(dllexport) uint32_t ecm_gwnum_set_cpu_isa_mask_v1(
    uint32_t allowed_mask) noexcept {
    try {
        return ecm_platform::set_cpu_isa_allowed_mask(allowed_mask);
    } catch (...) {
        return 0u;
    }
}
