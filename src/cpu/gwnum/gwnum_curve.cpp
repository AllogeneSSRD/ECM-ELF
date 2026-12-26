#include "gwnum_curve.h"
#include "ecm/stage1/mersenne_target.h"
#include "common/stage1/ntt/dictionary.h"
#include "../../common/curve/edwards_init.h"

#include "ecm/integer.h"
#include "ecm/platform/cpu_isa.h"
#include "ecm/platform/logging.h"
#include "ecm/stage1/gwnum_abi.h"
#include <algorithm>

#ifdef _WIN64
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <atomic>
#include <exception>
#include <filesystem>
#include <iterator>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace {

using Info = uint32_t (*)(void*, int, double*);
using SetCpuIsaMask = uint32_t (*)(uint32_t);
std::atomic<SetCpuIsaMask> g_gwnum_set_cpu_isa_mask{nullptr};

void sync_gwnum_cpu_isa(uint32_t allowed_mask) {
    if (const auto fn = g_gwnum_set_cpu_isa_mask.load(std::memory_order_acquire))
        (void)fn(allowed_mask);
}

struct Plugin {
    Info info = nullptr;
    DescribeLoop describe = nullptr;
    GetStage1Plan inspect = nullptr;
    GetEdwardsRetry retry = nullptr;
    const GwnumLoopLayouts* layouts = nullptr;
    HMODULE module = nullptr;
    const ecm_gwnum_api* api = nullptr;
    const ecm_gwnum_edwards_api* edwards = nullptr;
    const ecm_gwnum_naf_api* naf = nullptr;
    std::string error;

    Plugin() {
        wchar_t executable[32768];
        const auto size = GetModuleFileNameW(nullptr, executable, static_cast<DWORD>(std::size(executable)));
        if (!size || size == std::size(executable)) {
            error = "GWNUM Stage1: cannot locate worker executable";
            return;
        }
        const auto path = std::filesystem::path(std::wstring_view(executable, size)).parent_path() /
                          ECM_GWNUM_PLUGIN_FILENAME;
        module = LoadLibraryExW(path.c_str(), nullptr,
                                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!module) {
            const auto code = GetLastError();
            error = "GWNUM Stage1: cannot load gwnum.dll beside the worker (Windows error " +
                    std::to_string(code) + ")";
            return;
        }
        if (const auto set_isa = reinterpret_cast<SetCpuIsaMask>(
                GetProcAddress(module, ECM_GWNUM_SET_CPU_ISA_MASK_SYMBOL))) {
            g_gwnum_set_cpu_isa_mask.store(set_isa, std::memory_order_release);
            ecm_platform::register_cpu_isa_observer(sync_gwnum_cpu_isa);
        }
        const auto get_api = reinterpret_cast<ecm_gwnum_get_api_fn>(
            GetProcAddress(module, ECM_GWNUM_GET_API_SYMBOL));
        const auto* table = get_api ? get_api(ECM_GWNUM_ABI_VERSION) : nullptr;
        if (!table || table->abi_version != ECM_GWNUM_ABI_VERSION ||
            table->struct_size < sizeof(ecm_gwnum_api) || !table->gwnum_version ||
            std::string_view(table->gwnum_version) != "31.6" || !table->create ||
            !table->advance || !table->read || !table->destroy) {
            g_gwnum_set_cpu_isa_mask.store(nullptr, std::memory_order_release);
            FreeLibrary(module);
            module = nullptr;
            error = "GWNUM Stage1: gwnum.dll must provide ECM-ELF ABI 1 and GWNUM 31.6";
            return;
        }
        api = table;
        retry = reinterpret_cast<GetEdwardsRetry>(GetProcAddress(module, "ecm_gwnum_edwards_retry_v1"));
        inspect = reinterpret_cast<GetStage1Plan>(GetProcAddress(module, "ecm_gwnum_stage1_plan_v1"));
        const auto get_layouts = reinterpret_cast<GetLoopLayouts>(GetProcAddress(module, "ecm_gwnum_loop_layouts"));
        if (get_layouts) layouts = get_layouts(1);
        describe = reinterpret_cast<DescribeLoop>(GetProcAddress(module, "ecm_gwnum_loop_description_v1"));
        info = reinterpret_cast<Info>(GetProcAddress(module, "ecm_gwnum_loop_info"));
        const auto get_edwards = reinterpret_cast<ecm_gwnum_edwards_get_api_fn>(
            GetProcAddress(module, ECM_GWNUM_EDWARDS_GET_API_SYMBOL));
        const auto* init = get_edwards ? get_edwards(ECM_GWNUM_EDWARDS_ABI_VERSION) : nullptr;
        if (init && init->struct_size >= sizeof(ecm_gwnum_edwards_api) &&
            init->create && init->auxiliary_point && init->destroy && init->multiply)
            edwards = init;
        const auto get_naf = reinterpret_cast<ecm_gwnum_naf_get_api_fn>(
            GetProcAddress(module, ECM_GWNUM_NAF_GET_API_SYMBOL));
        const auto* loop = get_naf ? get_naf(ECM_GWNUM_NAF_ABI_VERSION) : nullptr;
        if (loop && loop->struct_size >= offsetof(ecm_gwnum_naf_api, prepare_dictionary) && loop->create && loop->reset &&
            loop->advance && loop->read && loop->destroy)
            naf = loop;
    }

    ~Plugin() {
        g_gwnum_set_cpu_isa_mask.store(nullptr, std::memory_order_release);
        if (module) FreeLibrary(module);
    }
};

const Plugin& gwnum_plugin() {
    static const Plugin plugin;
    return plugin;
}

#ifndef ECM_GWNUM_EDWARDS_ONLY
void report_layout(const GwnumTarget& target, void* plan, bool edwards, bool retry = false) {
    if (!plan || (!retry && target.reported_layout.exchange(true))) return;
    const auto& plugin = gwnum_plugin();
    GwnumLoopDescription result{};
    if ((!plugin.describe || !plugin.describe(plan, edwards, &result)) && plugin.info) {
        double unused = 0;
        result.length = plugin.info(plan, edwards, &unused);
    }
    if (!result.length) return;
    result.description[sizeof(result.description)-1] = 0;
    ecm_ts_fprintf(stdout, "cpu_stage1_fft: fft_length=%u fft_description=\"%s\"\n",
                   result.length, result.description);
    std::fflush(stdout);
}
#endif

using Clock = GwnumLoopProbe::Clock;
// Time groups of columns, never individual bits. For a tune sample both
// barriers sit outside the measured interval, including failure cancellation.
class LoopTimer {
    const GwnumTarget& target;
    GwnumLoopProbe* probe;
    size_t advanced = 0;
    Clock::time_point start;
public:
    LoopTimer(const GwnumTarget& t, GwnumLoopProbe* p) : target(t), probe(p) {}
    size_t begin(size_t count) {
        if (probe) {
            if (advanced < probe->warmup) return std::min(count, probe->warmup - advanced);
            if (advanced == probe->warmup) {
                probe->synchronize();
                probe->begin = Clock::now();
            }
            if (probe->duration_ms) return std::min<size_t>(count, 256);
            return std::min(count, probe->warmup + probe->iterations - advanced);
        }
        start = Clock::now();
        return count;
    }
    bool finish(size_t count, void* plan, bool edwards) {
        if (probe) {
            advanced += count;
            if (advanced <= probe->warmup) return false;
            if (probe->duration_ms) {
                const auto now = Clock::now();
                if (now - probe->begin < std::chrono::milliseconds(probe->duration_ms)) return false;
                probe->iterations = advanced - probe->warmup;
                probe->end = now;
            } else {
                if (advanced < probe->warmup + probe->iterations) return false;
                probe->end = Clock::now();
            }
            probe->synchronize();
            if (auto info = gwnum_plugin().info)
                probe->length = info(plan, edwards, &probe->roundoff);
            return true;
        }
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        target.nanoseconds.fetch_add(ns, std::memory_order_relaxed);
        target.iterations.fetch_add(count, std::memory_order_relaxed);
        return false;
    }
};

using Words = std::vector<uint32_t>;

Words export_words(const mpz_t value, uint32_t count) {
    Words words(count);
    mpz_export(words.data(), nullptr, -1, sizeof(words[0]), 0, 0, value);
    return words;
}

void import_words(mpz_t value, const Words& words, const mpz_t modulus) {
    mpz_import(value, words.size(), -1, sizeof(words[0]), 0, 0, words.data());
    mpz_mod(value, value, modulus);
}

} // namespace
#endif

namespace ecm_edwards {

bool gwnum_initialization_available() {
#ifdef _WIN64
    return ecm_platform::cpu_isa_allows(ecm_platform::kCpuIsaSse2) && gwnum_plugin().edwards != nullptr;
#else
    return false;
#endif
}

GwnumInitialization::GwnumInitialization(mpz_srcptr n, unsigned carrier_exponent, bool enabled) : modulus(n) {
#ifdef _WIN64
    if (!enabled || !ecm_platform::cpu_isa_allows(ecm_platform::kCpuIsaSse2)) return;
    api = gwnum_plugin().edwards;
    if (!api || mpz_cmp_ui(n, 3) <= 0 || mpz_even_p(n)) return;
    const auto bits = carrier_exponent ? carrier_exponent : mpz_sizeinbase(n, 2);
    if (bits > UINT32_MAX || bits < mpz_sizeinbase(n, 2)) return;
    const auto words = uint32_t((bits - 1) / 32 + 1);
    coordinates.resize(3ull * words);
    const auto input = carrier_exponent ? Words{} : export_words(n, words);
    plan = api->create(carrier_exponent ? nullptr : input.data(), words, carrier_exponent);
#else
    (void)carrier_exponent;
    (void)enabled;
#endif
}

GwnumInitialization::~GwnumInitialization() {
    if (plan) api->destroy(plan);
}

bool GwnumInitialization::auxiliary_point(uint64_t sigma, MersenneConstruction::Jacobian& point) {
    if (!plan) return false;
    const size_t words = coordinates.size() / 3;
    auto* base = coordinates.data();
    if (api->auxiliary_point(plan, sigma, base, base + words, base + 2 * words)) return false;
    mpz_ptr output[] = {point.x.v, point.y.v, point.z.v};
    for (size_t i = 0; i < 3; ++i) {
        mpz_import(output[i], words, -1, sizeof(uint32_t), 0, 0, base + i * words);
        if (mpz_cmp(output[i], modulus) >= 0) mpz_mod(output[i], output[i], modulus);
    }
    return mpz_sgn(point.z.v) != 0;
}

bool GwnumInitialization::multiply(mpz_ptr out, mpz_srcptr left, mpz_srcptr right) {
    if (!plan || coordinates.size() <= (3u << 15) ||
        std::min(mpz_sizeinbase(left, 2), mpz_sizeinbase(right, 2)) < (1u << 18))
        return false;
    return multiply_residues(out, left, right);
}

bool GwnumInitialization::multiply_residues(mpz_ptr out, mpz_srcptr left, mpz_srcptr right) {
    if (!plan) return false;
    const size_t words = coordinates.size() / 3;
    auto* first = coordinates.data();
    auto* second = left == right ? first : first + words;
    auto* result = first + 2 * words;
    const auto pack = [&](uint32_t* target, mpz_srcptr input) {
        Integer reduced;
        if (mpz_sgn(input) < 0 || mpz_cmp(input, modulus) >= 0) {
            mpz_mod(reduced.v, input, modulus);
            input = reduced.v;
        }
        size_t written = 0;
        mpz_export(target, &written, -1, sizeof(uint32_t), 0, 0, input);
        std::fill(target + written, target + words, 0u);
    };
    pack(first, left);
    if (first != second) pack(second, right);
    if (api->multiply(plan, first, second, result)) return false;
    mpz_import(out, words, -1, sizeof(uint32_t), 0, 0, result);
    if (mpz_cmp(out, modulus) >= 0) mpz_mod(out, out, modulus);
    return true;
}

} // namespace ecm_edwards

#ifndef ECM_GWNUM_EDWARDS_ONLY
void GwnumTarget::report_loop(const char* curve, unsigned threads, int window) const {
    const auto count = iterations.load(), ns = nanoseconds.load();
    if (!count || !ns) return;
    ecm_ts_fprintf(stdout, "cpu_stage1_loop: backend=gwnum curve=%s exponent=%u naf_window=%d threads=%u "
                   "iterations=%llu worker_seconds=%.9f us_per_iter=%.6f\n",
                   curve, exponent, window, threads, (unsigned long long)count, ns * 1e-9, ns * 1e-3 / count);
}

GwnumTarget::GwnumTarget(mpz_srcptr n, const ecm_stage1::Stage1Identity& identity, bool enabled) {
    if (!enabled) return;
    const auto bits = mpz_sizeinbase(n, 2);
    static constexpr size_t max_bits = (INT32_MAX / 32) * 32u;
    if (bits > max_bits || mpz_cmp_ui(n, 3) < 0 || mpz_even_p(n)) return;
    // Bound padding for heavily factored inputs. Keep the general plan for a
    // small residual target even if the original exponent is very large.
    exponent = ecm_stage1::mersenne_arithmetic_bits(n, identity, true, [bits](size_t p) {
        return p <= max_bits && p <= bits + bits / 2;
    });
    modulus.resize(((exponent ? exponent : bits) - 1) / 32 + 1);
    if (exponent) {
        std::fill(modulus.begin(), modulus.end(), UINT32_MAX);
        modulus.back() >>= (32 - exponent % 32) % 32;
    } else {
        mpz_export(modulus.data(), nullptr, -1, sizeof(uint32_t), 0, 0, n);
    }
    ecm_ts_fprintf(stdout, "GWNUM Stage1: target_bits=%zu mersenne=%u\n", bits, exponent);
}

const char* mont_stage1_gwnum_load_error() {
#ifdef _WIN64
    if (!ecm_platform::cpu_isa_allows(ecm_platform::kCpuIsaSse2))
        return "GWNUM Stage1 requires SSE2, which is disabled by cpu_isa";
    const auto& plugin = gwnum_plugin();
    return plugin.api ? nullptr : plugin.error.c_str();
#else
    return "GWNUM Stage1 requires a Windows x64 worker and gwnum.dll";
#endif
}

const char* edwards_stage1_gwnum_load_error() {
    if (const auto* error = mont_stage1_gwnum_load_error()) return error;
#ifdef _WIN64
    if (gwnum_plugin().naf) return nullptr;
#endif
    return "GWNUM Edwards Stage1 requires a gwnum.dll with the Edwards NAF API";
}

GwnumPlanInfo gwnum_plan_info(unsigned exponent, const ecm_gw_fft_layout& layout) {
#ifdef _WIN64
    if (gwnum_medium_exponent(exponent)) {
        const auto inspect = gwnum_plugin().inspect;
        GwnumPlanInfo result{};
        if (inspect && inspect(exponent, layout.ordinal ? &layout : nullptr, &result)) return result;
    }
#else
    (void)exponent;
    (void)layout;
#endif
    return {};
}

bool gwnum_has_native_dictionary(unsigned exponent) {
#ifdef _WIN64
    if (exponent < 10000) return false;
    const auto* api = gwnum_plugin().naf;
    return api && api->struct_size >= sizeof(ecm_gwnum_naf_api) &&
           api->prepare_dictionary && api->reset_prepared;
#else
    (void)exponent;
    return false;
#endif
}

EdwardsNafEngine::Result GwnumEdwards::multiply(
    mpz_ptr x, mpz_ptr y, mpz_ptr z, mpz_ptr factor, mpz_srcptr n,
    const ecm_edwards::CurveSeed& seed, const EdwardsNafPlan& naf,
    uint32_t chunk, const edwards_checkpoint_t* resume,
    edwards_checkpoint_t& current, edwards_progress_fn progress, void* ctx) {
#ifdef _WIN64
    using namespace ecm_edwards;
    api = gwnum_plugin().naf;
    const auto words = static_cast<uint32_t>(target.modulus.size());
    if (!api || mpz_sizeinbase(n, 2) > 32ull * words || naf.window() < 3 || naf.window() > 12)
        return Result::Error;
    const unsigned count = 1u << (naf.window() - 2);
    char message[256]{};
    const auto fail = [&] {
        ecm_ts_fprintf(stderr, "ERROR: GWNUM Edwards Stage1: %s\n", *message ? message : "DLL operation failed");
        return Result::Error;
    };
    size_t done = resume ? resume->bitnum : 0;
    if (done >= naf.size()) return Result::Error;
    Words xyz(3ull * words);
    if (done) {
        Integer reduced;
        if (!mpz_invert(reduced.v, resume->Rz, n)) {
            mpz_gcd(factor, resume->Rz, n);
            return mpz_cmp(factor, n) < 0 ? Result::Factor : Result::Error;
        }
        auto* dest = xyz.data();
        for (auto value : {resume->Rx, resume->Ry, resume->Rz}) {
            mpz_mod(reduced.v, value, n);
            mpz_export(dest, nullptr, -1, sizeof(uint32_t), 0, 0, reduced.v);
            dest += words;
        }
    } else {
        xyz[words] = xyz[2 * words] = 1;
    }
    if (!plan) {
        entries = count;
        const auto& layout = probe ? probe->layout : target.layout;
        if (layout.ordinal && gwnum_plugin().layouts)
            plan = gwnum_plugin().layouts->edwards(target.modulus.data(), words, target.exponent, entries,
                                                    message, sizeof(message), &layout);
        if (!plan && (!layout.ordinal || !probe)) {
            if (layout.ordinal) ecm_ts_fprintf(stderr, "Stage1 FFT unavailable, reverting to default\n");
            plan = api->create(target.modulus.data(), words, target.exponent, entries, message, sizeof(message));
        }
        if (!probe) report_layout(target, plan, true);
    }
    if (!plan || count != entries) return fail();
    auto initialize = [&]() -> Result {
        bool prepared = false;
        if (gwnum_has_native_dictionary(target.exponent)) {
            Words packed(3ull * words);
            auto* dest = packed.data();
            for (auto value : {seed.x.v, seed.y.v, seed.d.v}) {
                if (mpz_sgn(value) < 0 || mpz_cmp(value, n) >= 0) return Result::Error;
                mpz_export(dest, nullptr, -1, sizeof(uint32_t), 0, 0, value);
                dest += words;
            }
            Words product(words);
            if (api->prepare_dictionary(plan, packed.data(), product.data(), message, sizeof(message))) return Result::Error;
            Integer denominator, reciprocal;
            import_words(denominator.v, product, n);
            const auto status = inverse(reciprocal.v, denominator.v, n, factor);
            if (status == Setup::Factor) return Result::Factor;
            if (status == Setup::Ready) {
                const auto inv = export_words(reciprocal.v, words);
                if (api->reset_prepared(plan, xyz.data(), inv.data(), message, sizeof(message))) return Result::Error;
                prepared = true;
            }
        }
        if (!prepared) {
            // Share the CUDA/OpenCL host path on old DLLs, general plans and
            // zero products (individual GCD replay on the target).
            Words table(4ull * words * count);
            ntt::DictionaryProduct::Accelerate product;
            if (target.exponent >= 10000) {
                product = [this](mpz_ptr out, mpz_srcptr a, mpz_srcptr b) {
                    return auxiliary.multiply_residues(out, a, b);
                };
            }
            const auto status = ntt::affine_dictionary(table, 1, 0, words, naf.window(),
                                                        seed.x.v, seed.y.v, seed.d.v, n, factor, nullptr, product);
            if (status == Setup::Factor) return Result::Factor;
            if (status != Setup::Ready) return Result::Replay;
            if (api->reset(plan, xyz.data(), table.data(), message, sizeof(message)))
                return Result::Error;
        }
        return Result::Complete;
    };
    // Never continue from a suspect accumulator or publish a failed block.
    // xyz is the last successful raw read (or the initial/resumed point).
    // A production worker may rebuild once per curve, outside the timer.
    bool retried = false;
    auto retry = [&](size_t cursor) {
        const auto& plugin = gwnum_plugin();
        if (probe || retried || !target.recovery_budget || !plugin.retry || !plugin.layouts) return false;
        ecm_gw_fft_layout next{};
        if (!plugin.retry(plan, target.exponent, &next)) return false;
        const auto info = gwnum_plan_info(target.exponent, next);
        if (!info.operand_bytes || gwnum_worker_bytes(target.exponent, entries, info) > target.recovery_budget)
            return false;
        ecm_ts_fprintf(stderr, "GWNUM Edwards retry: %s; length=%llu cursor=%zu\n",
                       message, (unsigned long long)next.length, cursor);
        retried = true;
        api->destroy(plan);
        plan = plugin.layouts->edwards(target.modulus.data(), words, target.exponent, entries,
                                       message, sizeof(message), &next);
        report_layout(target, plan, true, true);
        return plan != nullptr;
    };
    auto status = initialize();
    if (status == Result::Error && retry(done)) status = initialize();
    if (status != Result::Complete) return status == Result::Error ? fail() : status;
    size_t verified = done;
    const auto project = [&](mpz_ptr rx, mpz_ptr ry, mpz_ptr rz) {
        auto* source = xyz.data();
        for (auto dest : {rx, ry, rz}) {
            mpz_import(dest, words, -1, sizeof(uint32_t), 0, 0, source);
            mpz_mod(dest, dest, n);
            source += words;
        }
    };
    std::array<int16_t, 4096> digits;
    LoopTimer timer(target, probe);
    while (done < naf.size()) {
        const auto limit = timer.begin(std::min({naf.size() - done, digits.size(), chunk ? size_t(chunk) : digits.size()}));
        const auto [source, length] = probe ? probe->span(naf.size(), done, limit)
                                            : GwnumLoopProbe::Span{done, limit};
        for (size_t i = 0; i < length; ++i)
            digits[i] = static_cast<int16_t>(naf[naf.size() - 1 - source - i]);
        if (api->advance(plan, digits.data(), length, message, sizeof(message))) {
            if (!retry(verified)) return fail();
            done = verified;
            status = initialize();
            if (status != Result::Complete) return status == Result::Error ? fail() : status;
            continue;
        }
        done += length;
        const bool sampled = timer.finish(length, plan, true);
        // A timed stream reuses the digit schedule on the same accumulator.
        // It is never published as a mathematical Stage1 result.
        if (probe && probe->duration_ms && !sampled && done == naf.size()) done = 0;
        const bool last = sampled || done == naf.size();
        if (!last && (!chunk || !progress)) continue;
        if (api->read(plan, xyz.data(), message, sizeof(message))) return fail();
        if (last) {
            project(x, y, z);
            break;
        } else {
            project(current.Rx, current.Ry, current.Rz);
            verified = done;
            current.bitnum = uint32_t(done);
            if (!progress(ctx, &current)) return Result::Stopped;
        }
    }
    return Result::Complete;
#else
    return Result::Error;
#endif
}

int mont_stage1_curve_gwnum_bits_ex(mpz_t factor, mpz_t Qx, mpz_t Qz, const mpz_t N,
                                   uint64_t sigma, const uint8_t* bits, size_t nbits,
                                   size_t start_bit, mont_ladder_state_t* st,
                                   mont_progress_fn cb, void* cb_ctx, size_t chunk_bits,
                                   const GwnumTarget& target, GwnumLoopProbe* probe) {
#ifdef _WIN64
    const auto* api = gwnum_plugin().api;
    if (!api || !bits || !nbits || start_bit > nbits || ((start_bit || (cb && chunk_bits)) && !st) ||
        mpz_cmp_ui(N, 3) < 0 || mpz_even_p(N)) {
        return MONT_LADDER_ERROR;
    }

    char error[256]{};
    const auto fail = [&](size_t bit) {
        ecm_ts_fprintf(stderr, "ERROR: GWNUM Stage1 at bit %zu: %s\n", bit,
                       *error ? error : "DLL operation failed");
        return MONT_LADDER_ERROR;
    };

    try {
        using ecm_edwards::Integer;
        Integer A, X0, Z0, a24, xdiff, inv, scratch;
        mont_suyama_curve(A.v, X0.v, Z0.v, sigma, N);
        mpz_add_ui(a24.v, A.v, 2);
        mpz_set_ui(inv.v, 4);
        mpz_invert(inv.v, inv.v, N);
        mpz_mul(a24.v, a24.v, inv.v);
        mpz_mod(a24.v, a24.v, N);
        // Match the scalar PARAM0 ladder when the starting Z is a non-unit.
        if (mpz_invert(scratch.v, Z0.v, N)) mpz_set(inv.v, scratch.v);
        mpz_mul(xdiff.v, X0.v, inv.v);
        mpz_mod(xdiff.v, xdiff.v, N);

        const auto& modulus = target.modulus;
        const auto count = static_cast<uint32_t>(modulus.size());
        if (mpz_sizeinbase(N, 2) > 32ull * count) return MONT_LADDER_ERROR;
        const auto p = target.exponent;
        const auto a24_words = export_words(a24.v, count);
        const auto xdiff_words = export_words(xdiff.v, count);
        Words x1, z1;
        if (start_bit) {
            mpz_mod(X0.v, st->X0, N);
            mpz_mod(Z0.v, st->Z0, N);
            mpz_mod(scratch.v, st->X1, N);
            x1 = export_words(scratch.v, count);
            mpz_mod(scratch.v, st->Z1, N);
            z1 = export_words(scratch.v, count);
        } else if (cb && chunk_bits) {
            x1.resize(count);
            z1.resize(count);
        }
        auto x0 = export_words(X0.v, count);
        auto z0 = export_words(Z0.v, count);
        const auto& layout = probe ? probe->layout : target.layout;
        void* raw = nullptr;
        if (layout.ordinal && gwnum_plugin().layouts)
            raw = gwnum_plugin().layouts->ladder(modulus.data(), count, p, a24_words.data(), xdiff_words.data(),
                    x0.data(), z0.data(), start_bit ? x1.data() : nullptr, start_bit ? z1.data() : nullptr,
                    error, sizeof(error), &layout);
        if (!raw && (!layout.ordinal || !probe)) {
            if (layout.ordinal) ecm_ts_fprintf(stderr, "Stage1 FFT unavailable, reverting to default\n");
            raw = api->create(modulus.data(), count, p, a24_words.data(), xdiff_words.data(),
                    x0.data(), z0.data(), start_bit ? x1.data() : nullptr, start_bit ? z1.data() : nullptr,
                    error, sizeof(error));
        }
        std::unique_ptr<void, decltype(api->destroy)> context(raw, api->destroy);
        if (!context) return fail(start_bit);
        if (!probe) report_layout(target, raw, false);

        const bool checkpoints = cb && chunk_bits;
        size_t bit = start_bit ? start_bit : 1;
        size_t end = checkpoints ? start_bit + std::min(chunk_bits, nbits - start_bit) : nbits;
        LoopTimer timer(target, probe);
        while (bit < nbits) {
            if (end > bit) {
                const auto limit = timer.begin(end - bit);
                const auto [source, length] = probe ? probe->span(nbits - 1, bit - 1, limit)
                                                    : GwnumLoopProbe::Span{bit - 1, limit};
                if (api->advance(context.get(), bits + 1 + source, length, error, sizeof(error)))
                    return fail(bit + length);
                bit += length;
                if (timer.finish(length, context.get(), false)) break;
                if (bit == nbits && probe && probe->duration_ms) bit = 1;
                if (bit == nbits) break;
                if (bit < end) continue;
            }
            if (api->read(context.get(), x0.data(), z0.data(), x1.data(), z1.data(), error, sizeof(error)))
                return fail(bit);
            import_words(st->X0, x0, N);
            import_words(st->Z0, z0, N);
            import_words(st->X1, x1, N);
            import_words(st->Z1, z1, N);
            st->bitnum = bit;
            if (cb(cb_ctx, st)) return MONT_LADDER_PAUSED;
            end += std::min(chunk_bits, nbits - end);
        }

        if (api->read(context.get(), x0.data(), z0.data(), nullptr, nullptr, error, sizeof(error)))
            return fail(nbits);
        import_words(Qx, x0, N);
        import_words(Qz, z0, N);
        if (factor) {
            mpz_gcd(factor, Qz, N);
            if (mpz_cmp_ui(factor, 1) > 0 && mpz_cmp(factor, N) < 0) return MONT_LADDER_HIT;
        }
        return MONT_LADDER_MISS;
    } catch (const std::exception& exception) {
        ecm_ts_fprintf(stderr, "ERROR: GWNUM Stage1: %s\n", exception.what());
        return MONT_LADDER_ERROR;
    }
#else
    return MONT_LADDER_ERROR;
#endif
}
#endif
