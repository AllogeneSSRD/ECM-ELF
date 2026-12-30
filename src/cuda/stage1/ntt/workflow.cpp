#include "workflow.h"
#include "common/stage1/cached_scalar.h"
#include "dictionary_layout.h"
#include "common/stage1/ntt/batch_timing.h"
#include "common/stage1/ntt/snapshot.h"
#include "crt_edwards.h"
#include "ecm/stage1/edwards_crt_sizes.h"
#include "ecm/stage1/progress.h"
#include "prefetch.h"
#include "ladder.h"
#include "pm1_crt.h"
#include "pm1_crt32.h"
#include "pm1_prpll.h"
#include "host_lanes.h"
#include "tune.h"
#include "../montgomery/host_math.h"
#include "../../../common/stage1/execution_details.h"
#include "../../../common/stage1/sigma.h"
#include "../../../common/curve/edwards_init.h"
#include "../../../common/stage1/edwards/background_preparation.h"
#include "../../../common/stage1/ntt/dictionary.h"
#include "../../../cpu/stage1/edwards/ecm_edwards_cpu.h"
#include "../../../common/stage1/edwards/memory.h"
#include "../../../io/stage1_binary.h"
#include "../../../io/stage1_checkpoint.h"
#include "ecm/stage1/ntt_target.h"
#include "ecm/integer.h"
#include "ecm/platform/logging.h"
#include <algorithm>
#include <bitset>
#include <chrono>
#include <cstdlib>
#include <future>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <thread>

namespace ecm_cuda_stage1 {
namespace {
using namespace ecm_stage1;
using Clock = std::chrono::steady_clock;
using ecm_stage1::ntt::ActiveLanes;
using ecm_stage1::ntt::Snapshot;
using ecm_stage1::ntt::read_snapshot;
using ecm_stage1::ntt::encode_snapshot;

double milliseconds_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void log_ntt_execution(const ExecutionOptions& opt, size_t modulus_bits, size_t batch, unsigned naf_window,
                       unsigned resume, const ecm_mersenne_ntt::Plan& plan,
                       const ecm_mersenne_ntt::BatchMemory& memory, size_t valid = 0, size_t target_bits = 0,
                       uint64_t b1 = 0, unsigned iterations = 0) {
    const bool edwards = opt.execution.selection.curve == CurveModel::Edwards;
    const char* chain = !edwards ? "ladder" : naf_window ? "naf" : "x-only";
    std::ostringstream details;
    details << "B1=" << b1 << " iter_total=" << iterations << " device=" << opt.execution.device_index
            << " chain=" << chain << " ntt_bits=" << modulus_bits << " ntt_type="
            << (plan.edwards_crt_type                            ? std::to_string(plan.edwards_crt_type)
                : ecm_mersenne_ntt::is_prpll_type(plan.pm1_type) ? std::to_string(plan.pm1_type)
                : plan.weighted                                  ? "weighted"
                                                                 : "linear")
            << " ntt_length=" << plan.length << " ntt_bpw=" << plan.bpw << " naf=" << naf_window
            << " ntt_batch=" << batch << " ntt_digits=" << plan.digits << " ntt_resume=" << resume
            << " ntt_shape=" << ecm_mersenne_ntt::tune_shape_descriptor(plan) << " ntt_tile_bits=" << plan.tile
            << " ntt_graph_bits=" << plan.window << " ntt_warp_tail=" << unsigned(plan.warp_tail)
            << " ntt_forward_pass_bits=" << plan.forward << " ntt_inverse_pass_bits=" << plan.inverse
            << " ntt_bpw_avg=" << std::fixed << std::setprecision(6) << double(modulus_bits) / plan.digits
            << " ntt_bpw_max=" << plan.bpw << " ntt_u=" << plan.coefficient_bound
            << " ntt_q=" << plan.field_modulus << " ntt_memory_per_curve_bytes=" << memory.per_curve_bytes
            << " ntt_memory_config_mib=" << memory.configured_mib
            << " ntt_memory_device_bytes=" << memory.device_budget_bytes
            << " ntt_naf_memory_mb=" << memory.naf_budget_mb << " max_curves_in_memory=" << memory.max_curves;
    if (valid && valid != batch)
        details << " ntt_valid_curves=" << valid;
    if (plan.edwards_crt_type)
        details << " ntt_max_exp="
                << edwards_crt_max_exp(plan.edwards_crt_type, plan.length, opt.execution.ntt.bpw)
                << " ntt_fused_max_exp="
                << edwards_crt_max_exp(plan.edwards_crt_type, plan.length, opt.execution.ntt.bpw, true)
                << " ntt_plan_max_exp=" << plan.max_exp;
    if (plan.edwards_crt_type == 20)
        details << " ntt_mixed_max_exp=" << crt20_mixed_max_exp(plan.length, opt.execution.ntt.bpw);
    if (target_bits && target_bits != modulus_bits)
        details << " target_bits=" << target_bits << " carrier_exponent=" << modulus_bits;
    details << ecm_mersenne_ntt::ntt_uses_suffix(plan);
    log_execution_details(opt, "ntt", details.str());
}

// Edwards saves already use the Montgomery x coordinate (1+y)/(1-y).
// Construct the Edwards curve and point before mapping into the shared ladder.
CurveKind prepare_edwards_lane(mpz_srcptr n, uint64_t sigma, mpz_ptr factor, uint32_t* initial, unsigned words,
                               mpz_ptr d, mpz_ptr px, mpz_ptr py, ecm_edwards::MersenneConstruction* construction,
                               ecm_edwards::GwnumInitialization& initializer, bool& used_gwnum) {
    using ecm_edwards::Integer;
    using ecm_edwards::Setup;
    Integer a24, x, inv, den;
    mpz_set_si(x.v, -1);
    const auto setup = ecm_edwards::initialize(d, px, py, a24.v, factor, sigma, n, construction, initializer,
                                               nullptr, x.v, &used_gwnum);
    if (setup == Setup::Factor)
        return CurveKind::Factor;
    if (setup != Setup::Ready)
        return ecm_edwards::construction_is_degenerate(setup, factor, n) ? CurveKind::Degenerate
                                                                         : CurveKind::Failed;

    if (mpz_sgn(x.v) < 0) {
        mpz_ui_sub(den.v, 1, py);
        const auto chart = ecm_edwards::inverse(inv.v, den.v, n, factor);
        if (chart == Setup::Factor)
            return CurveKind::Factor;
        if (chart == Setup::Degenerate)
            return CurveKind::CompletedWithoutPoint;
        mpz_add_ui(x.v, py, 1);
        mpz_mul(x.v, x.v, inv.v);
        mpz_mod(x.v, x.v, n);
    }
    // The point with x=0 has order two and the Edwards scalar is even.
    if (mpz_sgn(x.v) == 0)
        return CurveKind::CompletedWithoutPoint;

    Integer one, aa, bb, e, x2, z2;
    const auto reduce = [&](mpz_ptr value) {
        if (construction)
            construction->reduce(value);
        else
            mpz_mod(value, value, n);
    };
    mpz_set_ui(one.v, 1);
    mpz_add_ui(aa.v, x.v, 1);
    mpz_mul(aa.v, aa.v, aa.v);
    reduce(aa.v);
    mpz_sub_ui(bb.v, x.v, 1);
    mpz_mul(bb.v, bb.v, bb.v);
    reduce(bb.v);
    mpz_sub(e.v, aa.v, bb.v);
    mpz_mul(x2.v, aa.v, bb.v);
    reduce(x2.v);
    mpz_mul(z2.v, a24.v, e.v);
    mpz_add(z2.v, z2.v, bb.v);
    mpz_mul(z2.v, z2.v, e.v);
    reduce(z2.v);
    const mpz_srcptr slots[] = {x.v, one.v, x2.v, z2.v, a24.v, x.v};
    for (unsigned slot = 0; slot < 6; ++slot)
        mpz_export(initial + slot * words, nullptr, -1, sizeof(uint32_t), 0, 0, slots[slot]);
    return CurveKind::Stage2Point;
}

struct InitCounts {
    unsigned gwnum = 0, gpu = 0;
};

InitCounts prepare_edwards_batch(mpz_srcptr n, const std::vector<uint64_t>& sigmas, unsigned words,
                                 const ecm_mersenne_ntt::DeviceEdwardsSeeds& device, bool use_gwnum,
                                 unsigned threads, bool use_prefix, unsigned carrier_bits,
                                 std::vector<CurveKind>& kinds, ecm_edwards::Array& factors,
                                 std::vector<uint32_t>& initial, uint32_t* seeds, bool speculative = false) {
    using Seed = ecm_mersenne_ntt::DeviceEdwardsSeeds;
    const unsigned curves = unsigned(sigmas.size());
    const size_t stride = size_t(curves) * words;
    std::vector<unsigned> order(curves);
    std::iota(order.begin(), order.end(), 0u);
    if (use_prefix)
        std::sort(order.begin(), order.end(), [&](unsigned a, unsigned b) { return sigmas[a] < sigmas[b]; });

    const auto prepare = [&](unsigned worker) {
        InitCounts count;
        std::optional<ecm_edwards::MersenneConstruction> scratch;
        if (use_prefix)
            scratch.emplace(n, carrier_bits);
        const auto p = carrier_bits ? carrier_bits : unsigned(mpz_sizeinbase(n, 2));
        ecm_edwards::GwnumInitialization initializer(n, p, use_gwnum);
        ecm_edwards::Integer d, px, py;
        for (unsigned j = curves * worker / threads; j < curves * (worker + 1) / threads; ++j) {
            if (speculative && ecm_stage1_stop_requested())
                break;
            const unsigned i = order[j];
            auto* lane = initial.data() + size_t(i) * 6 * words;
            if (!device.status.empty() && device.status[i] == 0) {
                const auto field = [&](Seed::Field at) {
                    return device.values.data() + size_t(at) * stride + size_t(i) * words;
                };
                const auto* montgomery_x = field(Seed::MontgomeryX);
                ++count.gpu;
                if (std::all_of(montgomery_x, montgomery_x + words, [](auto value) { return value == 0; })) {
                    kinds[i] = CurveKind::CompletedWithoutPoint;
                    continue;
                }
                constexpr std::array<unsigned, 5> slots{0, 2, 3, 4, 5};
                constexpr std::array<Seed::Field, 5> sources{Seed::MontgomeryX, Seed::DoubleX, Seed::DoubleZ,
                                                             Seed::A24, Seed::MontgomeryX};
                for (size_t k = 0; k < slots.size(); ++k)
                    std::copy_n(field(sources[k]), words, lane + size_t(slots[k]) * words);
                lane[words] = 1;
                kinds[i] = CurveKind::Stage2Point;
                if (seeds) {
                    constexpr std::array<Seed::Field, 3> coordinates{Seed::EdwardsX, Seed::EdwardsY, Seed::D};
                    for (size_t k = 0; k < coordinates.size(); ++k)
                        std::copy_n(field(coordinates[k]), words, seeds + k * stride + size_t(i) * words);
                }
                continue;
            }
            if (!device.status.empty())
                ecm_ts_fprintf(stdout, "stage1_ntt_auxiliary: sigma=%llu %s replay=cpu\n",
                               static_cast<unsigned long long>(sigmas[i]),
                               device.status[i] == 2 ? "nonunit_z=1" : "exceptional_map=1");
            bool used_gwnum = false;
            kinds[i] = prepare_edwards_lane(n, sigmas[i], factors[i], lane, words, d.v, px.v, py.v,
                                            scratch ? &*scratch : nullptr, initializer, used_gwnum);
            count.gwnum += used_gwnum;
            if (!seeds || kinds[i] != CurveKind::Stage2Point)
                continue;
            const mpz_srcptr coordinates[] = {px.v, py.v, d.v};
            for (size_t k = 0; k < std::size(coordinates); ++k)
                mpz_export(seeds + k * stride + size_t(i) * words, nullptr, -1, sizeof(uint32_t), 0, 0,
                           coordinates[k]);
        }
        return count;
    };
    std::vector<std::future<InitCounts>> jobs;
    jobs.reserve(threads - 1);
    for (unsigned i = 1; i < threads; ++i)
        jobs.emplace_back(std::async(std::launch::async, prepare, i));
    auto total = prepare(0);
    for (auto& job : jobs) {
        const auto count = job.get();
        total.gwnum += count.gwnum;
        total.gpu += count.gpu;
    }
    return total;
}

NttCurveInit host_curve_init(unsigned p) {
    return p >= (64u << 10) && ecm_edwards::gwnum_initialization_available() ? NttCurveInit::Gwnum
                                                                             : NttCurveInit::Gmp;
}

std::optional<NttCurveInit> choose_curve_init(const Stage1NttOptions& options, unsigned p,
                                              bool gpu_available = true) {
    const auto automatic = [&] {
        return gpu_available && p >= (512u << 10) ? NttCurveInit::Gpu : host_curve_init(p);
    };
    if (options.curve_init_rules.empty()) {
        if (options.curve_init == NttCurveInit::Automatic)
            return automatic();
        if (options.curve_init != NttCurveInit::Gpu || gpu_available)
            return options.curve_init;
        return {};
    }
    for (const auto& rule : options.curve_init_rules) {
        if (p < rule.first_bit || (rule.end_bit && p >= *rule.end_bit))
            continue;
        if (rule.backend == NttCurveInit::Gpu && !gpu_available)
            continue;
        if (rule.backend == NttCurveInit::Gwnum && !ecm_edwards::gwnum_initialization_available())
            continue;
        return rule.backend == NttCurveInit::Automatic ? automatic() : rule.backend;
    }
    return {};
}

ecm_mersenne_ntt::DeviceEdwardsSeeds prepare_device_seeds(int device, unsigned p, mpz_srcptr n,
                                                          const std::vector<uint64_t>& sigmas,
                                                          Stage1NttOptions options,
                                                          ecm_mersenne_ntt::TransformWorkspace* workspace) {
    if (options.automatic())
        options.convolution = NttConvolution::Weighted;
    if (options.edwards_crt_type()) {
        options.convolution = NttConvolution::Weighted;
        options.length = options.bpw = 0;
    }
    const auto started = Clock::now();
    auto seeds = options.edwards_prpll_type()
                     ? ecm_mersenne_ntt::edwards_prpll_init(device, p, sigmas, n, options)
                     : ecm_mersenne_ntt::edwards_gold_init(device, p, sigmas, n, options, workspace);
    ecm_ts_fprintf(
        stdout,
        "stage1_ntt_auxiliary: backend=gpu curves=%zu ms=%.3f auxiliary_ms=%.3f "
        "map_projective_ms=%.3f map_inverse_ms=%.3f map_inverse_gpu_ms=%.3f map_inverse_gpu_curves=%u map_normalize_ms=%.3f\n",
        sigmas.size(), milliseconds_since(started), seeds.auxiliary_ms, seeds.projective_ms, seeds.inverse_ms,
        seeds.inverse_device_ms, seeds.inverse_device_curves, seeds.normalize_ms);
    return seeds;
}

void start_curve_prefetch(CurvePrefetch& buffer, mpz_srcptr modulus, unsigned p, bool carrier, unsigned words,
                          size_t host_headroom, NttCurveInit backend, int device, Stage1NttOptions options) {
    const auto next = buffer.next;
    const size_t host_bytes = (240 + 18 * next.size()) * words * sizeof(uint32_t);
    if (ecm_stage1_stop_requested() || host_bytes > host_headroom)
        return;
    buffer.predicted = next;
    buffer.pending = ecm_edwards::background_preparation(true, [=]() -> std::unique_ptr<PreparedCurves> {
        try {
            const auto started = Clock::now();
            const unsigned count = unsigned(next.size());
            const bool fold = !carrier || (p >= 8192 && p - mpz_sizeinbase(modulus, 2) <= 256);
            auto out = std::make_unique<PreparedCurves>(count, words);
            ecm_mersenne_ntt::DeviceEdwardsSeeds seeds;
            if (backend == NttCurveInit::Gpu)
                seeds = prepare_device_seeds(device, p, modulus, next, options, nullptr);
            const auto paths = prepare_edwards_batch(modulus, next, words, seeds, backend == NttCurveInit::Gwnum,
                                                     1, fold, carrier ? p : 0, out->kinds, out->factors,
                                                     out->initial, out->seeds.data(), true);
            out->gwnum_curves = paths.gwnum;
            out->gpu_curves = paths.gpu;
            if (ecm_stage1_stop_requested())
                return {};
            ecm_mersenne_ntt::log_batch_span("prefetch_ready", started);
            ecm_ts_fprintf(
                stdout,
                "stage1_ntt_prefetch: ready curves=%u gwnum_curves=%u gpu_curves=%u host_bytes=%zu elapsed_ms=%.3f\n",
                count, out->gwnum_curves, out->gpu_curves, host_bytes, milliseconds_since(started));
            return out;
        } catch (const std::exception& e) {
            ecm_ts_fprintf(stdout, "stage1_ntt_prefetch: skipped: %s\n", e.what());
            return {};
        }
    });
}

void poll_host_dictionary() {
    if (ecm_stage1_stop_requested())
        throw ecm_mersenne_ntt::DictionaryStopped();
}

std::vector<uint32_t> build_host_naf_fallback(ecm_mersenne_ntt::Run& run, mpz_srcptr modulus,
                                              const std::vector<uint32_t>& seeds, unsigned curves, unsigned words,
                                              unsigned window, size_t dictionary_budget,
                                              unsigned worker_cpu_count) {
    const size_t entries = size_t(1) << (window - 2);
    const size_t stride = size_t(curves) * words;
    const size_t table_words = 4 * entries * stride;
    if (dictionary_budget && table_words * sizeof(uint32_t) > dictionary_budget)
        throw ecm_mersenne_ntt::BudgetError("Edwards NTT host fallback exceeds naf_memory_mb");
    const size_t limit = ecm_edwards_memory::ntt_host_budget() / sizeof(uint32_t);
    const size_t capacity = ecm_mersenne_ntt::host_dictionary_capacity(limit, entries, words, curves);
    if (!capacity)
        throw ecm_mersenne_ntt::BudgetError("Edwards NTT host fallback exceeds available host memory");
    const auto cpus = worker_cpu_count ? worker_cpu_count : std::max(1u, std::thread::hardware_concurrency());
    const auto workers = std::min<size_t>({curves, cpus, capacity});
    ecm_ts_fprintf(
        stdout,
        "Stage1 NTT: GPU dictionary workspace exceeds the VRAM budget, building on the host (threads=%zu)\n",
        workers);

    poll_host_dictionary();
    std::vector<uint32_t> table(table_words);
    run.dictionary_status.assign(curves, 0);
    run.dictionary_factors.assign(stride, 0);
    ecm_mersenne_ntt::for_host_workers(workers, curves, [&](size_t i) {
        poll_host_dictionary();
        ecm_edwards::Integer px, py, d, factor;
        const auto* ptr = seeds.data() + i * words;
        mpz_import(px.v, words, -1, sizeof(uint32_t), 0, 0, ptr);
        mpz_import(py.v, words, -1, sizeof(uint32_t), 0, 0, ptr + stride);
        mpz_import(d.v, words, -1, sizeof(uint32_t), 0, 0, ptr + 2 * stride);
        const auto status = ecm_edwards::ntt::affine_dictionary(
            table, curves, unsigned(i), words, window, px.v, py.v, d.v, modulus, factor.v, poll_host_dictionary);
        if (status == ecm_edwards::Setup::Ready)
            return;
        if (status == ecm_edwards::Setup::Factor) {
            run.dictionary_status[i] = 1;
            mpz_export(run.dictionary_factors.data() + i * words, nullptr, -1, sizeof(uint32_t), 0, 0, factor.v);
        } else {
            run.dictionary_status[i] = 2;
        }
    });
    return table;
}
} // namespace

ComputationResult run_ntt_stage1(const Stage1Request& request, ExecutionOptions& opt,
                                 ecm_stage1_checkpoint::Context& checkpoint) {
    ComputationResult result;
    auto phase = FailureSource::Preparation;
    try {
        const auto compute_started = Clock::now();
        const auto N = request.modulus;
        const size_t p = ntt_arithmetic_bits(N, request.options);
        const auto target_bits = mpz_sizeinbase(N, 2);
        const bool carrier = p && mpz_scan0(N, 0) != p;
        const unsigned curves = request.curves;
        const bool edwards = opt.execution.selection.curve == CurveModel::Edwards;
        const bool prpll = opt.execution.ntt.edwards_prpll_type() != 0;
        const unsigned crt_type = opt.execution.ntt.edwards_crt_type();
        const unsigned requested_window = !edwards ? 0
                                          : (prpll || crt_type) && !opt.execution.naf_w
                                              ? 6
                                              : unsigned(opt.execution.naf_w);
        if ((prpll || crt_type) && !edwards)
            throw std::invalid_argument("Selected CUDA NTT type requires Edwards NAF");
        if (requested_window && (requested_window < 2 || requested_window > 12))
            throw std::invalid_argument("Edwards NTT NAF requires a window from 2 to 12");
        if (!curves || curves > stage1_ntt_max_curves || (!edwards && opt.execution.selection.gpu_param != 0) ||
            !p)
            throw std::invalid_argument(
                "NTT requires Edwards or Montgomery param0, a legal Mersenne carrier, and 1-" +
                std::to_string(stage1_ntt_max_curves) + " curves");
        if (carrier)
            ecm_ts_fprintf(stdout, "stage1_ntt_carrier: target_bits=%zu arithmetic_bits=%zu exponent=%zu\n",
                           target_bits, p, p);
        ecm_edwards::Integer scalar;
        const unsigned torsion =
            edwards                                                                                   ? 48u
            : opt.execution.selection.scalar_construction == ScalarConstruction::PrimePowerLcmTimes12 ? 12u
                                                                                                      : 1u;
        if (!prepare_cached_scalar(scalar.v, request.b1, torsion, opt.persistence.exponent_cache_dir))
            throw std::runtime_error("cannot compute the Stage1 scalar");
        const size_t scalar_bits = mpz_sizeinbase(scalar.v, 2);
        if (scalar_bits > UINT32_MAX - 63)
            throw std::invalid_argument("Stage1 scalar exceeds the NTT cursor range");
        const unsigned binary_count = unsigned(scalar_bits - 1);
        const unsigned words = unsigned((p + 31) / 32);
        const size_t host_limit = edwards ? ecm_edwards_memory::ntt_host_budget() : SIZE_MAX;
        const size_t encoding_bytes = (scalar_bits + 1) * sizeof(int16_t) + edwards_naf_bytes(scalar_bits, true);
        const auto prepare_naf = [&](unsigned window) {
            if (encoding_bytes > host_limit)
                throw ecm_mersenne_ntt::BudgetError("Edwards NTT NAF encoding exceeds available host memory");
            return edwards_prepare_naf(scalar.v, uint64_t(request.b1), int(window), true);
        };

        Snapshot snapshot;
        std::shared_ptr<const EdwardsNafPlan> naf_plan;
        double restore_encoding_ms = 0;
        phase = FailureSource::Persistence;
        checkpoint.validate_pending([&](const auto& records, auto& sigmas) {
            if (records.size() != curves || sigmas.size() != curves ||
                (!edwards && !montgomery_sigma_batch_fits(sigmas.front(), curves, 0)))
                return false;
            for (unsigned i = 0; i < curves; ++i)
                if ((edwards ? sigmas[i] == 0 : sigmas[i] != sigmas.front() + i) || (i && !records[i].empty()))
                    return false;
            Snapshot candidate;
            if (!read_snapshot(records.front(), unsigned(p), curves, edwards, candidate) ||
                candidate.count > scalar_bits + 1)
                return false;
            const auto encode_started = Clock::now();
            auto plan = candidate.naf_window ? prepare_naf(candidate.naf_window) : nullptr;
            if (candidate.count != (plan ? plan->size() : binary_count))
                return false;
            if (plan)
                restore_encoding_ms = milliseconds_since(encode_started);
            naf_plan = std::move(plan);
            snapshot = std::move(candidate);
            return true;
        });
        bool has_checkpoint = snapshot.lanes.any();
        const unsigned naf_window = has_checkpoint ? snapshot.naf_window : requested_window;
        if ((prpll || crt_type) && !naf_window)
            throw ecm_stage1_checkpoint::Error(
                ecm_stage1_checkpoint::RestoreState::Incompatible,
                "Selected Edwards NTT type requires a NAF checkpoint; resume the existing x-only batch with Goldilocks");
        if (naf_window != requested_window)
            ecm_ts_fprintf(stdout, "stage1_ntt_naf_resume: saved_window=%u configured_window=%u cursor=%u\n",
                           naf_window, requested_window, snapshot.cursor);
        phase = FailureSource::Preparation;

        const size_t entries = naf_window ? size_t(1) << (naf_window - 2) : 0;
        const bool gpu_dictionary = prpll || ecm_edwards::ntt::production_device_dictionary(
                                                 p, curves, naf_window, opt.execution.ntt.naf_gpu_min_bits);
        const bool automatic_dictionary = !std::getenv("ECM_EDWARDS_NTT_DICTIONARY");
        const size_t budget = size_t(opt.execution.naf_memory_mb) * ecm_edwards_memory::mb;
        const size_t dictionary_slots = !naf_window ? 0 : gpu_dictionary ? 3 : 4 * entries;
        const size_t host_dictionary_words = dictionary_slots * curves * words;
        const size_t host_seed_words = naf_window && !gpu_dictionary ? 3ull * curves * words : 0;
        const size_t host_required =
            naf_window
                ? encoding_bytes + ecm_edwards::ntt::preparation_bytes(gpu_dictionary, entries, words, curves)
                : 6ull * curves * words * sizeof(uint32_t);
        std::vector<int16_t> digits;
        double encoding_ms = restore_encoding_ms, curve_setup_ms = 0, host_points_ms = 0;
        InitCounts init_counts;
        std::optional<Stage1NttOptions> prpll_init_plan;
        unsigned host_dictionary_curves = 0;
        const auto naf_started = Clock::now();
        if (naf_window) {
            const size_t table_bytes = host_dictionary_words * sizeof(uint32_t);
            if (!gpu_dictionary && budget && table_bytes > budget)
                throw ecm_mersenne_ntt::BudgetError("Edwards NTT host dictionary exceeds naf_memory_mb");
            if (host_required > host_limit)
                throw ecm_mersenne_ntt::BudgetError("Edwards NTT NAF preparation exceeds available host memory");
            const auto encode_started = Clock::now();
            if (!naf_plan)
                naf_plan = prepare_naf(naf_window);
            digits.resize(naf_plan->size());
            for (size_t i = 0; i < digits.size(); ++i)
                digits[i] = int16_t((*naf_plan)[digits.size() - 1 - i]);
            naf_plan.reset();
            encoding_ms += milliseconds_since(encode_started);
        }
        const unsigned count = naf_window ? unsigned(digits.size()) : binary_count;
        std::vector<uint32_t> packed((scalar_bits + 31) / 32);
        mpz_export(packed.data(), nullptr, -1, sizeof(uint32_t), 0, 0, scalar.v);

        phase = FailureSource::Persistence;
        uint64_t saved_sigma = 0;
        checkpoint.saved_sigma(0, saved_sigma);
        std::vector<uint64_t> sigmas(curves);
        if (edwards) {
            CurveSigmas selection(opt.identity, CurveModel::Edwards);
            for (unsigned i = 0; i < curves; ++i) {
                uint64_t saved = 0;
                checkpoint.saved_sigma(i, saved);
                sigmas[i] = selection.next(checkpoint, saved, i);
            }
        } else {
            const uint64_t first =
                select_batch_sigma(saved_sigma, opt.identity.sigma_fixed, opt.identity.fixed_sigma64, curves, 0);
            if (first)
                checkpoint.set_seed(1, first);
            for (unsigned i = 0; i < curves; ++i)
                sigmas[i] = checkpoint.sigma(i, first + i);
        }
        phase = FailureSource::Preparation;
        result.curves.resize(curves);
        ecm_edwards::Array factors(curves);
        std::vector<uint32_t> lanes_initial(size_t(curves) * 6 * words);
        std::vector<CurveKind> kinds(curves, CurveKind::Stage2Point);
        std::vector<uint32_t> dictionary(host_dictionary_words);
        std::vector<unsigned> fallback;
        ecm_mersenne_ntt::TransformWorkspace workspace;
        const auto dict_started = Clock::now();
        auto* prefetch = edwards && opt.execution.curve_prefetch ? opt.curve_prefetch : nullptr;
        const auto selected_init = edwards ? choose_curve_init(opt.execution.ntt, unsigned(p)) : NttCurveInit::Gmp;
        if (!selected_init)
            throw std::invalid_argument("ntt_curve_init has no eligible rule for exponent " + std::to_string(p));
        const auto init_backend = *selected_init;
        const auto next_backend = prefetch && !prefetch->next.empty() ? init_backend : NttCurveInit::Gmp;
        const size_t prefetch_host_headroom = host_required < host_limit ? host_limit - host_required : 0;
        if (edwards) {
            if (init_backend == NttCurveInit::Gwnum && !ecm_edwards::gwnum_initialization_available())
                throw std::invalid_argument("ntt_curve_init=gwnum requires a GWNUM Edwards initialization plugin");
            const unsigned available = opt.execution.worker_cpu_count
                                           ? opt.execution.worker_cpu_count
                                           : std::max(1u, std::thread::hardware_concurrency());
            const unsigned automatic = (p >= 4096 && curves >= 8) || (carrier && p >= (1u << 20)) ? 4 : 1;
            const unsigned requested = opt.execution.gpu_init_threads ? opt.execution.gpu_init_threads : automatic;
            // Reserve complete prefix snapshots plus ordinary GMP temporaries per worker.
            const size_t scratch_bytes = size_t(3 * 64 + 48) * words * sizeof(uint32_t);
            const size_t affordable =
                host_required < host_limit ? (host_limit - host_required) / scratch_bytes : 0;
            const unsigned workers = unsigned(
                std::max<size_t>(1, std::min<size_t>(std::min({curves, available, requested}), affordable)));
            std::vector<uint32_t> host_seeds(host_seed_words);
            auto* seeds = !naf_window ? nullptr : gpu_dictionary ? dictionary.data() : host_seeds.data();
            const auto curve_started = Clock::now();
            const bool prefix = affordable != 0 && (!carrier || (p >= 8192 && p - target_bits <= 256));
            std::unique_ptr<PreparedCurves> ready;
            if (prefetch && prefetch->pending.valid()) {
                auto prepared = prefetch->pending.get();
                if (prefetch->predicted == sigmas)
                    ready = std::move(prepared);
            }
            if (ready) {
                init_counts = {ready->gwnum_curves, ready->gpu_curves};
                lanes_initial.swap(ready->initial);
                kinds.swap(ready->kinds);
                for (unsigned i = 0; i < curves; ++i)
                    mpz_swap(factors[i], ready->factors[i]);
                if (seeds)
                    std::copy(ready->seeds.begin(), ready->seeds.end(), seeds);
                ecm_ts_fprintf(stdout, "stage1_ntt_prefetch: reused curves=%u\n", curves);
            } else {
                auto backend = init_backend;
                ecm_mersenne_ntt::DeviceEdwardsSeeds device;
                if (backend == NttCurveInit::Gpu) {
                    auto init_options = opt.execution.ntt;
                    const auto use_next_rule = [&](const char* reason) {
                        const auto fallback = choose_curve_init(opt.execution.ntt, unsigned(p), false);
                        if (!fallback)
                            return false;
                        workspace.reset();
                        backend = *fallback;
                        ecm_ts_fprintf(stdout, "stage1_ntt_auxiliary: %s, replay=%s\n", reason,
                                       backend == NttCurveInit::Gwnum ? "gwnum" : "gmp");
                        return true;
                    };
                    try {
                        if (prpll) {
                            prpll_init_plan = ecm_mersenne_ntt::select_edwards_prpll_plan(
                                opt.execution.device_index, unsigned(p), naf_window, curves, init_options, budget);
                            init_options = *prpll_init_plan;
                        }
                        device = prepare_device_seeds(opt.execution.device_index, unsigned(p), N, sigmas,
                                                      init_options, &workspace);
                    } catch (const ecm_mersenne_ntt::BudgetError& error) {
                        if (!use_next_rule(error.what()))
                            throw;
                    } catch (const std::invalid_argument& error) {
                        if (!use_next_rule(error.what()))
                            throw;
                    }
                }
                init_counts =
                    prepare_edwards_batch(N, sigmas, words, device, backend == NttCurveInit::Gwnum, workers,
                                          prefix, carrier ? unsigned(p) : 0, kinds, factors, lanes_initial, seeds);
            }
            curve_setup_ms = milliseconds_since(curve_started);
            ecm_mersenne_ntt::log_batch_span(ready ? "curve_reuse" : "curve_setup", curve_started);
            ecm_ts_fprintf(
                stdout,
                "stage1_ntt_edwards_setup: threads=%u ms=%.3f prefix=%u fold=%u gwnum_curves=%u gpu_curves=%u\n",
                workers, curve_setup_ms, unsigned(prefix), unsigned(prefix && p >= 8192), init_counts.gwnum,
                init_counts.gpu);
            if (ecm_stage1_stop_requested()) {
                result.stop();
                return result;
            }
            if (prefetch && !prefetch->next.empty() && next_backend != NttCurveInit::Gpu)
                start_curve_prefetch(*prefetch, N, unsigned(p), carrier, words, prefetch_host_headroom,
                                     next_backend, opt.execution.device_index, opt.execution.ntt);
            ecm_edwards::Integer d, px, py;
            for (unsigned i = 0; i < curves; ++i) {
                if (!naf_window || kinds[i] != CurveKind::Stage2Point)
                    continue;
                if (gpu_dictionary && (!has_checkpoint || snapshot.lanes[i]))
                    continue;
                // Earlier snapshots could exclude lanes classified by the
                // host dictionary before entering the device loop.
                const auto points_started = Clock::now();
                const auto* seed = seeds + size_t(i) * words;
                const size_t stride = size_t(curves) * words;
                mpz_import(px.v, words, -1, sizeof(uint32_t), 0, 0, seed);
                mpz_import(py.v, words, -1, sizeof(uint32_t), 0, 0, seed + stride);
                mpz_import(d.v, words, -1, sizeof(uint32_t), 0, 0, seed + 2 * stride);
                std::vector<uint32_t> legacy_table;
                if (gpu_dictionary) {
                    const size_t table_words = 4 * entries * words;
                    if ((budget && table_words * sizeof(uint32_t) > budget) ||
                        3 * table_words * sizeof(uint32_t) > ecm_edwards_memory::ntt_host_budget())
                        throw ecm_mersenne_ntt::BudgetError("Edwards checkpoint dictionary exceeds host budget");
                    legacy_table.resize(table_words);
                }
                auto& table = gpu_dictionary ? legacy_table : dictionary;
                const auto status = ecm_edwards::ntt::affine_dictionary(
                    table, gpu_dictionary ? 1 : curves, gpu_dictionary ? 0 : i, words, naf_window, px.v, py.v, d.v,
                    N, factors[i], poll_host_dictionary);
                host_points_ms += milliseconds_since(points_started);
                ++host_dictionary_curves;
                if (gpu_dictionary && status == ecm_edwards::Setup::Ready)
                    throw ecm_stage1_checkpoint::Error(ecm_stage1_checkpoint::RestoreState::Incompatible,
                                                       "NTT checkpoint excludes a usable Edwards dictionary lane");
                if (status == ecm_edwards::Setup::Factor)
                    kinds[i] = CurveKind::Factor;
                if (status == ecm_edwards::Setup::Degenerate)
                    fallback.push_back(i);
            }
        } else {
            std::vector<int> hits(curves, ECM_NO_FACTOR_FOUND);
            uint32_t degenerate = curves;
            ecm_cuda_mont_host::ConstructionResults construction{factors.data(), hits.data(), nullptr, nullptr,
                                                                 &degenerate};
            size_t bytes = 0;
            const std::unique_ptr<uint32_t, decltype(&std::free)> initial_curves(
                ecm_cuda_mont_host::set_p_2p_suyama(N, curves, sigmas.front(), words * 32, &bytes, &construction),
                std::free);
            if (degenerate < curves)
                throw std::runtime_error("degenerate param0 construction");
            for (unsigned i = 0; i < curves; ++i) {
                if (hits[i] == ECM_FACTOR_FOUND_STEP1)
                    kinds[i] = CurveKind::Factor;
                constexpr unsigned slot_map[] = {3, 4, 5, 6, 1, 2};
                for (unsigned slot = 0; slot < 6; ++slot)
                    std::copy_n(initial_curves.get() + (7 * i + slot_map[slot]) * words, words,
                                lanes_initial.data() + (6 * i + slot) * words);
            }
        }
        std::vector<unsigned> active;
        ActiveLanes lanes;
        int legacy = ECM_NO_FACTOR_FOUND;
        auto edwards_identity = [&](unsigned lane) {
            ecm_ts_fprintf(stdout, "Edwards identity: sigma=%llu, no Stage2 point\n",
                           static_cast<unsigned long long>(sigmas[lane]));
            result.set_curve(lane, CurveKind::CompletedWithoutPoint, nullptr, sigmas[lane]);
        };
        for (unsigned i = 0; i < curves; ++i) {
            if (kinds[i] == CurveKind::Failed)
                throw std::runtime_error("invalid Atkin-Morain construction on sigma " +
                                         std::to_string(sigmas[i]));
            if (kinds[i] == CurveKind::Degenerate) {
                ecm_ts_fprintf(stdout, "NTT Edwards skipped degenerate construction: curve=%u sigma=%llu gcd=N\n",
                               i, static_cast<unsigned long long>(sigmas[i]));
                result.set_curve(i, CurveKind::Degenerate, nullptr, sigmas[i]);
            } else if (kinds[i] == CurveKind::Factor) {
                result.set_curve(i, CurveKind::Factor, factors.data()[i], sigmas[i]);
                legacy = ECM_FACTOR_FOUND_STEP1;
            } else if (kinds[i] == CurveKind::CompletedWithoutPoint) {
                edwards_identity(i);
            } else if (std::find(fallback.begin(), fallback.end(), i) == fallback.end()) {
                active.push_back(i);
                lanes.set(i);
            }
        }
        // The host builder can now prove a factor for a lane present in a
        // GPU-built snapshot. Removing that lane is safe; adding one is not.
        const bool compact_snapshot = has_checkpoint && naf_window && !gpu_dictionary && snapshot.lanes != lanes &&
                                      (lanes & ~snapshot.lanes).none();
        if (has_checkpoint && snapshot.lanes != lanes && !compact_snapshot)
            throw ecm_stage1_checkpoint::Error(ecm_stage1_checkpoint::RestoreState::Incompatible,
                                               "NTT checkpoint active curve mask differs");

        struct Observation {
            ecm_mersenne_ntt::Plan plan;
            ecm_mersenne_ntt::Run run;
            unsigned valid, batch;
            double seconds;
        };

        std::optional<Observation> observation;
        if (!active.empty()) {
            const auto valid = unsigned(active.size());
            const size_t stride = size_t(words) * valid;
            std::vector<uint32_t> initial((naf_window ? 3 : 6) * stride);
            if (naf_window) {
                for (size_t i = 0; i < active.size(); ++i) {
                    initial[stride + i * words] = 1;
                    initial[2 * stride + i * words] = 1;
                }
                if (active.size() != curves) {
                    for (size_t slot = 0; slot < dictionary_slots; ++slot)
                        for (size_t i = 0; i < active.size(); ++i) {
                            const size_t src = slot * curves + active[i], dst = slot * active.size() + i;
                            if (src != dst)
                                std::copy_n(dictionary.data() + src * words, words,
                                            dictionary.data() + dst * words);
                        }
                    dictionary.resize(dictionary_slots * stride);
                }
                ecm_ts_fprintf(
                    stdout, "stage1_ntt_edwards_naf: window=%u columns=%u additions=%zu host_dictionary_ms=%.3f\n",
                    naf_window, count,
                    size_t(std::count_if(digits.begin(), digits.end(), [](int d) { return d != 0; })),
                    1000 * std::chrono::duration<double>(Clock::now() - dict_started).count());
            } else {
                for (unsigned slot = 0; slot < 6; ++slot)
                    for (size_t i = 0; i < active.size(); ++i)
                        std::copy_n(lanes_initial.data() + (6 * active[i] + slot) * words, words,
                                    initial.data() + slot * stride + i * words);
            }
            if (compact_snapshot) {
                const size_t saved_stride = snapshot.lanes.count() * words;
                for (size_t lane = 0, saved_index = 0, active_index = 0; lane < curves; ++lane) {
                    if (!snapshot.lanes[lane])
                        continue;
                    if (lanes[lane]) {
                        for (unsigned slot = 0; slot < 3; ++slot)
                            std::copy_n(snapshot.points.data() + slot * saved_stride + saved_index * words, words,
                                        initial.data() + slot * stride + active_index * words);
                        ++active_index;
                    }
                    ++saved_index;
                }
            } else if (has_checkpoint) {
                std::copy(snapshot.points.begin(), snapshot.points.end(), initial.begin());
            }

            const unsigned batch = valid;

            ecm_mersenne_ntt::Control control;
            ecm_mersenne_ntt::Plan executed_plan{};
            ecm_mersenne_ntt::BatchMemory memory;
            if (prpll) {
                memory.configured_mib = opt.execution.ntt.memory_mib;
                memory.naf_budget_mb = opt.execution.naf_memory_mb;
                memory.max_curves = batch;
            }
            if (crt_type)
                workspace.reset();
            control.resume = snapshot.cursor;
            control.describe = [&](const ecm_mersenne_ntt::Plan& plan) {
                executed_plan = plan;
                log_ntt_execution(opt, p, batch, naf_window, control.resume, plan, memory, valid, target_bits,
                                  uint64_t(request.b1), count);
                ecm_ts_fprintf(stdout,
                               "stage1_ntt_plan: device=%d p=%zu curves=%zu length=%u bpw=%u digits=%u "
                               "forward_passes=%u inverse_passes=%u forward_layers=%s inverse_layers=%s "
                               "tile_layers=%u tile_elements=%u tile_threads=%u tile_smem_bytes=%u "
                               "inverse_tile_threads=%u inverse_tile_smem_bytes=%u "
                               "outer_max_layers=%u outer_threads=%u warp_tail=%u graph_bits=%u "
                               "profile=%u source=%s resume=%u bits=%u convolution=%s curve=%s%s "
                               "bpw_avg=%.6f bpw_max=%u U=%llu q=%llu pipeline=%s\n",
                               opt.execution.device_index, p, size_t(batch), plan.length, plan.bpw, plan.digits,
                               plan.passes, plan.passes, plan.forward.c_str(), plan.inverse.c_str(), plan.tile,
                               1u << plan.tile, plan.tile_threads, plan.tile_smem_bytes, plan.inverse_tile_threads,
                               plan.inverse_tile_smem_bytes, plan.outer_max, plan.outer_threads,
                               unsigned(plan.warp_tail), plan.window, opt.execution.ntt.profile, plan.source,
                               control.resume, count,
                               prpll           ? plan.source
                               : plan.weighted ? "weighted"
                                               : "linear",
                               edwards ? "edwards" : "mont0",
                               ecm_mersenne_ntt::ntt_dataflow_suffix(plan, opt.execution.ntt_diagnostics).c_str(),
                               double(p) / plan.digits, plan.bpw, plan.coefficient_bound, plan.field_modulus,
                               ecm_mersenne_ntt::ntt_pipeline(plan).c_str());
            };
            auto last_save = Clock::now(), last_progress = last_save;
            auto progress_started = last_save;
            bool first_poll = true;
            auto rate_clock = last_save;
            unsigned rate_cursor = control.resume;
            ecm_stage1_gpu_progress::SpeedWindow iter_speed;
            if (workspace.size)
                control.workspace = &workspace;
            Clock::time_point loop_started;
            control.iterations_started = [&](size_t headroom) {
                loop_started = Clock::now();
                if (!prefetch || prefetch->pending.valid() || prefetch->next.empty() ||
                    next_backend != NttCurveInit::Gpu)
                    return;
                const auto budget_mib = unsigned(headroom / ecm_edwards_memory::mib);
                if (!budget_mib)
                    return;
                auto options = prpll && prpll_init_plan ? *prpll_init_plan : opt.execution.ntt;
                options.memory_mib = budget_mib;
                start_curve_prefetch(*prefetch, N, unsigned(p), carrier, words, prefetch_host_headroom,
                                     next_backend, opt.execution.device_index, options);
            };
            const auto sample_progress = [&](unsigned cursor, Clock::time_point now) {
                if (first_poll) {
                    progress_started = now;
                } else {
                    // Async streams can poll the same completed window many times.
                    // Charge the whole interval to the next cursor advance.
                    if (cursor <= rate_cursor)
                        return;
                    iter_speed.add(cursor - rate_cursor,
                                   std::chrono::duration<double, std::milli>(now - rate_clock).count());
                }
                rate_clock = now;
                rate_cursor = cursor;
            };
            const auto report_progress = [&](unsigned cursor, Clock::time_point now, bool stop) {
                sample_progress(cursor, now);
                if (first_poll || cursor == count || stop || now - last_progress >= std::chrono::seconds(2)) {
                    const double eta = cursor == count          ? 0
                                       : iter_speed.speed() > 0 ? iter_speed.remaining(count, cursor)
                                                                : -1;
                    ecm_ts_fprintf(
                        stdout,
                        "stage1_ntt_progress: %s=%u/%u (%.1f%%) elapsed=%.3f iter_per_s=%.3f eta=%.3f curves=%zu\n",
                        naf_window ? "columns" : "bits", cursor, count, 100.0 * cursor / count,
                        std::chrono::duration<double>(now - progress_started).count(), iter_speed.speed() * 1000,
                        eta, size_t(batch));
                    last_progress = now;
                }
                first_poll = false;
            };
            control.poll = [&](unsigned cursor) {
                const auto now = Clock::now();
                const bool stop = ecm_stage1_stop_requested();
                report_progress(cursor, now, stop);
                const auto elapsed = std::chrono::duration<double, std::milli>(now - last_save).count();
                const bool due = opt.persistence.ckpt_ms && elapsed >= opt.persistence.ckpt_ms;
                return ecm_mersenne_ntt::Control::Action{!checkpoint.path().empty() && (stop || due), stop};
            };
            control.checkpoint = [&](unsigned cursor, const auto& points) {
                // Draining queued work for a checkpoint can advance both streams
                // past the last poll. Account for that work before excluding I/O.
                sample_progress(cursor, Clock::now());
                const auto payload = encode_snapshot(count, cursor, curves, lanes, naf_window, points);
                const bool ok = has_checkpoint ? checkpoint.write_blob(ecm_stage1_curve_record(0), payload)
                                               : checkpoint.import_payload(payload, sigmas);
                if (!ok)
                    throw ecm_stage1_checkpoint::Error(ecm_stage1_checkpoint::RestoreState::IoFailure,
                                                       "cannot persist NTT Stage1 checkpoint");
                has_checkpoint = true;
                last_save = Clock::now();
                rate_clock = last_save;
            };

            phase = FailureSource::Device;
            const auto plan_started = Clock::now();
            auto* plan_cache = opt.ntt_plan_cache;
            const bool reuse = !prpll && plan_cache && !has_checkpoint && plan_cache->p == p &&
                               plan_cache->batch >= batch && plan_cache->window == naf_window &&
                               ecm_mersenne_ntt::reuse_tuned_plan(request, unsigned(p), batch, naf_window,
                                                                  plan_cache->options, memory);
            if (plan_cache)
                plan_cache->reused = reuse;
            const auto selected = prpll   ? (prpll_init_plan ? *prpll_init_plan
                                                             : ecm_mersenne_ntt::select_edwards_prpll_plan(
                                                                   opt.execution.device_index, unsigned(p),
                                                                   naf_window, batch, opt.execution.ntt, budget))
                                  : reuse ? plan_cache->options
                                          : ecm_mersenne_ntt::select_tuned_plan(
                                                request, unsigned(p), batch, opt.execution.ntt, naf_window,
                                                opt.execution.ntt.observe_batch && !has_checkpoint, memory,
                                                plan_cache && !has_checkpoint ? plan_cache->preferred_batch : 0,
                                                has_checkpoint && naf_window ? &digits : nullptr);
            const auto plan_ms = milliseconds_since(plan_started);
            ecm_mersenne_ntt::log_batch_span(reuse ? "plan_reuse" : "select_plan", plan_started);
            ecm_ts_fprintf(stdout, "stage1_ntt_plan_timing: ms=%.3f reused=%u\n", plan_ms, unsigned(reuse));
            if (ecm_stage1_stop_requested()) {
                result.stop();
                return result;
            }
            ecm_mersenne_ntt::EdwardsNaf naf{naf_window, digits, dictionary, budget, gpu_dictionary, {}};
            if (carrier)
                naf.check_modulus = N;
            if (gpu_dictionary && !prpll && automatic_dictionary)
                naf.host_fallback = [&](ecm_mersenne_ntt::Run& run) {
                    return build_host_naf_fallback(run, N, dictionary, batch, words, naf_window, budget,
                                                   opt.execution.worker_cpu_count);
                };
            const double host_init_ms = milliseconds_since(naf_started) + restore_encoding_ms;
            const auto cuda_started = Clock::now();
            const auto run_crt = [&] {
                workspace.reset();
                return ecm_mersenne_ntt::edwards_crt_naf(opt.execution.device_index, unsigned(p), batch, initial,
                                                         naf, selected, control);
            };
            auto run = selected.edwards_crt_type() ? run_crt()
                       : prpll      ? ecm_mersenne_ntt::edwards_prpll_naf(opt.execution.device_index, unsigned(p),
                                                                          batch, initial, naf, selected, control)
                       : naf_window ? ecm_mersenne_ntt::edwards_naf(opt.execution.device_index, unsigned(p), batch,
                                                                    initial, naf, selected, control)
                                    : ecm_mersenne_ntt::ladder(opt.execution.device_index, unsigned(p), batch,
                                                               initial, packed, count, selected, control);
            const auto cuda_finished = Clock::now();
            if (loop_started != Clock::time_point{}) {
                ecm_mersenne_ntt::log_batch_span("cuda_init", cuda_started, loop_started);
                ecm_mersenne_ntt::log_batch_span("scalar_loop", loop_started, cuda_finished);
            }
            // The ladder polls before launching a slice, so it never polls the final cursor.
            if (!run.stopped && run.completed_bits == count)
                report_progress(count, Clock::now(), false);
            workspace.reset();
            ecm_ts_fprintf(stdout, "stage1_ntt_memory: owned_bytes=%zu observed_bytes=%zu budget_bytes=%zu\n",
                           run.owned_bytes, run.observed_bytes, run.budget_bytes);
            if (naf_window) {
                const double init_ms = host_init_ms + 1000 * run.setup_seconds;
                ecm_ts_fprintf(
                    stdout,
                    "stage1_ntt_edwards_dictionary: gpu_ms=%.3f backend=%s root_inverse_ms=%.3f root_check_ms=%.3f projective=%u\n",
                    run.dictionary_gpu_ms, run.dictionary_built_on_gpu ? "gpu" : "host", run.dictionary_inverse_ms,
                    run.dictionary_root_check_ms, unsigned(run.dictionary_projective));
                ecm_ts_fprintf(stdout,
                               "stage1_ntt_naf_init: ms=%.3f encoding_bytes=%zu host_dictionary_bytes=%zu "
                               "dictionary_spectra_bytes=%zu dictionary_workspace_bytes=%zu\n",
                               init_ms, edwards_naf_bytes(scalar_bits, true) + digits.size() * sizeof(int16_t),
                               (host_dictionary_words + host_seed_words) * sizeof(uint32_t) +
                                   run.dictionary_fallback_host_bytes,
                               run.dictionary_spectra_bytes, run.dictionary_workspace_bytes);
                const double all_host_points_ms = host_points_ms + run.dictionary_host_ms;
                ecm_ts_fprintf(
                    stdout,
                    "stage1_ntt_naf_init_parts: encoding_ms=%.3f curve_setup_ms=%.3f "
                    "host_points_ms=%.3f device_dictionary_ms=%.3f other_ms=%.3f "
                    "entries_per_curve=%zu host_dictionary_curves=%zu device_dictionary_curves=%zu\n",
                    encoding_ms, curve_setup_ms, all_host_points_ms, run.dictionary_device_wall_ms,
                    init_ms - encoding_ms - curve_setup_ms - all_host_points_ms - run.dictionary_device_wall_ms,
                    entries, size_t(host_dictionary_curves) + (run.dictionary_fallback_host_bytes ? batch : 0),
                    run.dictionary_built_on_gpu ? size_t(batch) : 0);
            }
            ecm_ts_fprintf(stdout,
                           "stage1_ntt_timing: %s=%u device_ms=%.3f wall_ms=%.3f "
                           "setup_ms=%.3f readback_ms=%.3f stopped=%u\n",
                           naf_window ? "columns" : "bits", run.completed_bits - control.resume,
                           run.device_ms.front(), run.wall_ms.front(), 1000 * run.setup_seconds,
                           1000 * run.readback_seconds, unsigned(run.stopped));
            if (run.stopped) {
                result.stop();
                return result;
            }

            phase = FailureSource::Execution;
            ecm_edwards::Array numerators(active.size()), denominators(active.size());
            std::vector<unsigned char> invertible(active.size());
            const auto normalize = [&] {
                const auto started = Clock::now();
                ecm_mersenne_ntt::for_host_lanes(unsigned(p), active.size(), [&](size_t i) {
                    if (!run.dictionary_status.empty() && run.dictionary_status[i])
                        return;
                    const auto x = numerators[i], z = denominators[i];
                    ecm_edwards::Integer y, inverse;
                    mpz_import(x, words, -1, sizeof(uint32_t), 0, 0, run.points.data() + i * words);
                    mpz_import(z, words, -1, sizeof(uint32_t), 0, 0, run.points.data() + stride + i * words);
                    if (naf_window) {
                        mpz_swap(y.v, z);
                        mpz_import(z, words, -1, sizeof(uint32_t), 0, 0,
                                   run.points.data() + 2 * stride + i * words);
                        mpz_add(x, z, y.v);
                        mpz_sub(z, z, y.v);
                    }
                    if (!mpz_invert(inverse.v, z, N))
                        return;
                    mpz_mul(x, x, inverse.v);
                    mpz_mod(x, x, N);
                    invertible[i] = 1;
                });
                ecm_mersenne_ntt::log_batch_span("normalize", started);
                return milliseconds_since(started);
            };
            const bool save_final =
                opt.persistence.ckpt_ms && !checkpoint.path().empty() && control.resume != count;
            const bool overlap = save_final && p >= (1u << 20) && active.size() > 1;
            std::future<double> normalization;
            if (overlap)
                normalization = std::async(std::launch::async, normalize);
            const auto checkpoint_started = Clock::now();
            if (overlap) {
                control.checkpoint(count, run.points);
                ecm_mersenne_ntt::log_batch_span("final_checkpoint", checkpoint_started);
            }
            double checkpoint_ms = milliseconds_since(checkpoint_started);
            const double normalize_ms = normalization.valid() ? normalization.get() : normalize();
            const auto classify_started = Clock::now();
            ecm_edwards::Integer inv;
            for (size_t i = 0; i < active.size(); ++i) {
                const unsigned lane = active[i];
                if (!run.dictionary_status.empty() && run.dictionary_status[i]) {
                    if (run.dictionary_status[i] == 1) {
                        mpz_import(inv.v, words, -1, sizeof(uint32_t), 0, 0,
                                   run.dictionary_factors.data() + i * words);
                        result.set_curve(lane, CurveKind::Factor, inv.v, sigmas[lane]);
                        legacy = ECM_FACTOR_FOUND_STEP1;
                    } else {
                        fallback.push_back(lane);
                    }
                    continue;
                }
                const auto x = numerators[i], z = denominators[i];
                if (!invertible[i]) {
                    mpz_gcd(inv.v, z, N);
                    if (mpz_cmp(inv.v, N) == 0) {
                        if (edwards) {
                            if (naf_window)
                                fallback.push_back(lane);
                            else
                                edwards_identity(lane);
                            continue;
                        }
                        result.set_curve(lane, CurveKind::Degenerate, nullptr, sigmas[lane]);
                        throw std::runtime_error("degenerate NTT endpoint on sigma " +
                                                 std::to_string(sigmas[lane]));
                    }
                    result.set_curve(lane, CurveKind::Factor, inv.v, sigmas[lane]);
                    if (edwards)
                        result.curves[lane].save_factor_endpoint(N, x, z);
                    legacy = ECM_FACTOR_FOUND_STEP1;
                } else {
                    result.set_curve(lane, CurveKind::Stage2Point, x, sigmas[lane]);
                }
            }
            const double classify_ms = milliseconds_since(classify_started);
            if (save_final && !overlap) {
                const auto started = Clock::now();
                control.checkpoint(count, run.points);
                checkpoint_ms = milliseconds_since(started);
                ecm_mersenne_ntt::log_batch_span("final_checkpoint", started);
            }
            ecm_ts_fprintf(stdout,
                           "stage1_ntt_finish: normalize_ms=%.3f classify_ms=%.3f checkpoint_ms=%.3f overlap=%u\n",
                           normalize_ms, classify_ms, checkpoint_ms, unsigned(overlap));
            if (!prpll && plan_cache && naf_window == requested_window && valid == curves && fallback.empty() &&
                std::none_of(run.dictionary_status.begin(), run.dictionary_status.end(),
                             [](unsigned status) { return status != 0; })) {
                plan_cache->p = unsigned(p);
                plan_cache->batch = batch;
                plan_cache->window = naf_window;
                plan_cache->options = selected;
                if (!executed_plan.edwards_crt_type)
                    plan_cache->options.convolution =
                        executed_plan.weighted ? NttConvolution::Weighted : NttConvolution::Linear;
                plan_cache->options.length = executed_plan.length;
                if (!is_edwards_weighted_crt(executed_plan.edwards_crt_type))
                    plan_cache->options.bpw = executed_plan.bpw;
            }
            if (!prpll && opt.execution.ntt.observe_batch && naf_window == requested_window && !control.resume &&
                fallback.empty() && valid == curves &&
                std::none_of(run.dictionary_status.begin(), run.dictionary_status.end(),
                             [](unsigned status) { return status != 0; }))
                observation = Observation{std::move(executed_plan), std::move(run), valid, batch,
                                          (milliseconds_since(compute_started) - plan_ms) / 1000};
        }
        auto replay_ntt = opt.execution.ntt;
        if (crt_type) {
            replay_ntt.convolution = NttConvolution::Automatic;
            replay_ntt.length = replay_ntt.bpw = 0;
        }
        if (!fallback.empty() && replay_ntt.weighted() && replay_ntt.length &&
            ecm_mersenne_ntt::resolve_packing(unsigned(p), replay_ntt, true,
                                              ecm_mersenne_ntt::WeightedBound::UnsignedProducts)
                .needs_unsigned_bound) {
            // An explicit native Edwards plan can exceed the x-only packing bound.
            replay_ntt.length = 0;
        }
        for (unsigned lane : fallback) {
            if (prpll) {
                ecm_ts_fprintf(stdout,
                               "stage1_ntt_edwards_naf: host replay after degenerate dictionary sigma=%llu\n",
                               static_cast<unsigned long long>(sigmas[lane]));
                ecm_edwards::Integer x, z, inverse;
                const auto rc = edwards_stage1_curve_progress(
                    factors[lane], x.v, z.v, N, sigmas[lane], scalar.v, 64, nullptr,
                    [](void*, const edwards_checkpoint_t*) -> int { return !ecm_stage1_stop_requested(); },
                    nullptr);
                if (rc == 2) {
                    result.stop();
                    return result;
                }
                if (rc < 0)
                    throw std::runtime_error("Edwards PRPLL host replay failed");
                if (rc == edwards_curve_degenerate) {
                    result.set_curve(lane, CurveKind::Degenerate, nullptr, sigmas[lane]);
                } else if (rc == 1) {
                    result.set_curve(lane, CurveKind::Factor, factors[lane], sigmas[lane]);
                    if (mpz_divisible_p(z.v, factors[lane]))
                        result.curves[lane].save_factor_endpoint(N, x.v, z.v);
                    legacy = ECM_FACTOR_FOUND_STEP1;
                } else if (mpz_invert(inverse.v, z.v, N)) {
                    mpz_mul(x.v, x.v, inverse.v);
                    mpz_mod(x.v, x.v, N);
                    result.set_curve(lane, CurveKind::Stage2Point, x.v, sigmas[lane]);
                } else
                    edwards_identity(lane);
                continue;
            }
            ecm_ts_fprintf(stdout, "stage1_ntt_edwards_naf: x-only replay sigma=%llu\n",
                           static_cast<unsigned long long>(sigmas[lane]));
            const auto* begin = lanes_initial.data() + size_t(6) * lane * words;
            const std::vector<uint32_t> initial(begin, begin + 6 * words);
            ecm_mersenne_ntt::Control control;
            ecm_mersenne_ntt::BatchMemory memory;
            control.describe = [&](const ecm_mersenne_ntt::Plan& plan) {
                log_ntt_execution(opt, p, 1, 0, control.resume, plan, memory, 0, target_bits, uint64_t(request.b1),
                                  binary_count);
            };
            control.poll = [](unsigned) {
                return ecm_mersenne_ntt::Control::Action{false, ecm_stage1_stop_requested()};
            };
            const auto selected =
                ecm_mersenne_ntt::select_tuned_plan(request, unsigned(p), 1, replay_ntt, 0, false, memory);
            const auto run = ecm_mersenne_ntt::ladder(opt.execution.device_index, unsigned(p), 1, initial, packed,
                                                      binary_count, selected, control);
            if (run.stopped) {
                result.stop();
                return result;
            }
            ecm_edwards::Integer x, z, inv;
            mpz_import(x.v, words, -1, sizeof(uint32_t), 0, 0, run.points.data());
            mpz_import(z.v, words, -1, sizeof(uint32_t), 0, 0, run.points.data() + words);
            const auto status = ecm_edwards::inverse(inv.v, z.v, N, factors[lane]);
            if (status == ecm_edwards::Setup::Ready) {
                mpz_mul(x.v, x.v, inv.v);
                mpz_mod(x.v, x.v, N);
                result.set_curve(lane, CurveKind::Stage2Point, x.v, sigmas[lane]);
            } else if (status == ecm_edwards::Setup::Factor) {
                result.set_curve(lane, CurveKind::Factor, factors[lane], sigmas[lane]);
                result.curves[lane].save_factor_endpoint(N, x.v, z.v);
                legacy = ECM_FACTOR_FOUND_STEP1;
            } else {
                edwards_identity(lane);
            }
        }
        result.legacy_code = legacy;
        result.completion = ComputationResult::Completion::Completed;
        result.validate(N);
        if (observation)
            ecm_mersenne_ntt::record_production_sample(request, observation->plan, observation->run,
                                                       observation->valid, observation->batch,
                                                       observation->seconds);
    } catch (const ecm_mersenne_ntt::DictionaryStopped&) {
        result.stop();
    } catch (const ecm_stage1_checkpoint::Error& error) {
        result.fail(FailureSource::Persistence);
        ecm_ts_fprintf(stderr, "ERROR: GPU Stage1 NTT checkpoint: %s\n", error.what());
    } catch (const ecm_mersenne_ntt::BudgetError& error) {
        if (ecm_stage1_stop_requested()) {
            result.stop();
        } else {
            result.fail(phase);
            result.retry_smaller_ntt_batch = true;
            ecm_ts_fprintf(stderr, "ERROR: GPU Stage1 NTT: %s\n", error.what());
        }
    } catch (const std::exception& error) {
        if (ecm_stage1_stop_requested()) {
            result.stop();
        } else {
            result.fail(phase);
            ecm_ts_fprintf(stderr, "ERROR: GPU Stage1 NTT: %s\n", error.what());
        }
    }
    return result;
}

ecm_mersenne_ntt::Pm1Progress run_pm1(const ecm_stage1::Stage1Options& options, unsigned p,
                                      const std::vector<uint32_t>& exponent, ecm_mersenne_ntt::Pm1Progress start,
                                      const std::function<bool(const ecm_mersenne_ntt::Pm1Progress&)>& verified,
                                      const std::vector<uint32_t>* extension_base,
                                      const std::function<void(const std::string&)>& ready) {
    using namespace ecm_mersenne_ntt;
    const auto describe = [&](const Plan& plan) {
        const auto suffix =
            options.execution.ntt_diagnostics ? ntt_dataflow_suffix(plan, true) : ntt_uses_suffix(plan);
        ready("pm1_stage1_ntt: length=" + std::to_string(plan.length) + " bpw=" + std::to_string(plan.bpw) +
              " shape=" + tune_shape_descriptor(plan) + " graph=" + std::to_string(plan.window) +
              " cached_powers=" + std::to_string(plan.pm1_cached_powers) + " pipeline=" + ntt_pipeline(plan) +
              suffix);
    };
    const auto type = options.execution.ntt.type_pm1;
    const auto run = is_prpll_type(type)          ? pm1_prpll_stage1
                     : is_pm1_crt32_type(type)    ? pm1_crt32_stage1
                     : type == pm1_goldilocks_m61 ? pm1_crt_stage1
                                                  : pm1_stage1;
    return run(options.execution.device_index, p, exponent, std::move(start), options.execution.ntt, verified,
               extension_base, describe);
}
} // namespace ecm_cuda_stage1
