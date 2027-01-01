#include "workflow.h"
#include "common/stage1/cached_scalar.h"
#include "point.h"
#include "point_tile.h"
#include "tune.h"
#include "common/curve/edwards_init.h"
#include "common/stage1/edwards/memory.h"
#include "common/stage1/execution_details.h"
#include "common/stage1/ntt/dictionary.h"
#include "common/stage1/ntt/snapshot.h"
#include "common/stage1/sigma.h"
#include "cpu/stage1/edwards/scalar_edwards.h"
#include "cpu/stage1/montgomery/scalar_montgomery.h"
#include "ecm/platform/stop.h"
#include "ecm/stage1/bounds.h"
#include "ecm/stage1/ntt_target.h"
#include "ecm/stage1/progress.h"
#include "io/stage1_checkpoint.h"
#include "opencl/ntt/prpll_vendor.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <sstream>

namespace ecm_opencl_stage1 {
namespace {
using namespace ecm_stage1;
using ecm_edwards::Integer;
using ecm_edwards::Setup;
using ecm_opencl::ntt::BudgetError;
using ecm_opencl::ntt::Runtime;
using Clock = std::chrono::steady_clock;

struct Stopped {};
void poll_stop() {
    if (ecm_stage1_stop_requested()) throw Stopped{};
}

unsigned configured_window(const Stage1Options& options) {
    if (options.execution.selection.curve == CurveModel::Montgomery) return 0;
    const auto& ntt = options.execution.ntt;
    return options.execution.naf_w ? unsigned(options.execution.naf_w) :
           (ntt.edwards_crt_type() || ntt.edwards_prpll_type()) ? 6 : 0;
}

NttChain chain_for(const Stage1Options& options, unsigned window) {
    if (!window) return NttChain::Ladder;
    return options.execution.edwards_doubling.value_or(1) ? NttChain::EdwardsNaf2XY : NttChain::EdwardsNaf;
}

NttCurveInit curve_initializer(const Stage1NttOptions& options, unsigned exponent, bool gpu = true) {
    using Init = NttCurveInit;
    const bool available = ecm_edwards::gwnum_initialization_available();
    auto backend = options.curve_init;
    if (!options.curve_init_rules.empty()) {
        const auto& rules = options.curve_init_rules;
        const auto rule = std::find_if(rules.begin(), rules.end(), [&](const auto& candidate) {
            return exponent >= candidate.first_bit && (!candidate.end_bit || exponent < *candidate.end_bit) &&
                   (candidate.backend != Init::Gpu || gpu) && (candidate.backend != Init::Gwnum || available);
        });
        if (rule == rules.end())
            throw std::invalid_argument("OpenCL NTT curve initialization policy has no eligible rule");
        backend = rule->backend;
    }
    if (backend == Init::Gwnum && !available)
        throw std::invalid_argument("OpenCL NTT curve initialization requires a usable GWNUM plugin");
    if (backend != Init::Automatic) return backend;
    if (gpu && exponent >= 524288) return Init::Gpu;
    return available && exponent >= 65536 ? Init::Gwnum : Init::Gmp;
}

struct Seed {
    Integer x, z, x2, z2, a24, difference, edwards_x, edwards_y, d, factor;
    CurveKind kind = CurveKind::Stage2Point;
};

void double_seed(Seed& seed, mpz_srcptr n) {
    Integer aa, bb, diff;
    mpz_add(aa.v, seed.x.v, seed.z.v);
    mpz_mul(aa.v, aa.v, aa.v);
    mpz_mod(aa.v, aa.v, n);
    mpz_sub(bb.v, seed.x.v, seed.z.v);
    mpz_mul(bb.v, bb.v, bb.v);
    mpz_mod(bb.v, bb.v, n);
    mpz_sub(diff.v, aa.v, bb.v);
    mpz_mul(seed.x2.v, aa.v, bb.v);
    mpz_mod(seed.x2.v, seed.x2.v, n);
    mpz_mul(seed.z2.v, seed.a24.v, diff.v);
    mpz_add(seed.z2.v, seed.z2.v, bb.v);
    mpz_mul(seed.z2.v, seed.z2.v, diff.v);
    mpz_mod(seed.z2.v, seed.z2.v, n);
}

void prepare_montgomery(Seed& seed, mpz_srcptr n, uint64_t sigma) {
    Integer a, inverse, denominator;
    mont_suyama_curve(a.v, seed.x.v, seed.z.v, sigma, n);
    mpz_mul(denominator.v, seed.x.v, seed.z.v);
    if (!mpz_invert(inverse.v, denominator.v, n)) {
        // Report the original Suyama denominator, including factor multiplicity.
        mont_set_sigma(denominator.v, sigma);
        mpz_mul(denominator.v, denominator.v, seed.x.v);
        mpz_gcd(seed.factor.v, denominator.v, n);
        if (!validate_stage1_factor(n, seed.factor.v))
            throw std::runtime_error("degenerate Montgomery param0 construction on sigma " + std::to_string(sigma));
        seed.kind = CurveKind::Factor;
        return;
    }
    mpz_mul(seed.difference.v, seed.x.v, seed.x.v);
    mpz_mul(seed.difference.v, seed.difference.v, inverse.v);
    mpz_mod(seed.difference.v, seed.difference.v, n);
    mpz_add_ui(a.v, a.v, 2);
    // Lift (A+2) by a multiple of odd n before division by four.
    const auto lift = (4 - mpz_fdiv_ui(a.v, 4)) * mpz_fdiv_ui(n, 4) % 4;
    mpz_addmul_ui(a.v, n, lift);
    mpz_fdiv_q_2exp(seed.a24.v, a.v, 2);
    mpz_mod(seed.a24.v, seed.a24.v, n);
    double_seed(seed, n);
}

void prepare_edwards(Seed& seed, mpz_srcptr n, uint64_t sigma,
                     ecm_edwards::MersenneConstruction& scratch, ecm_edwards::GwnumInitialization& gwnum,
                     const ecm_edwards::MersenneConstruction::Jacobian* auxiliary) {
    const auto setup = ecm_edwards::initialize(seed.d.v, seed.edwards_x.v, seed.edwards_y.v, seed.a24.v,
        seed.factor.v, sigma, n, &scratch, gwnum, auxiliary, seed.x.v);
    if (setup == Setup::Factor) seed.kind = CurveKind::Factor;
    else if (ecm_edwards::construction_is_degenerate(setup, seed.factor.v, n)) seed.kind = CurveKind::Degenerate;
    else if (setup != Setup::Ready)
        throw std::runtime_error("invalid Atkin-Morain construction on sigma " + std::to_string(sigma));
}

CurveKind edwards_ladder_seed(Seed& seed, mpz_srcptr n) {
    if (mpz_sgn(seed.x.v) < 0) {
        Integer denominator, inverse;
        mpz_ui_sub(denominator.v, 1, seed.edwards_y.v);
        const auto status = ecm_edwards::inverse(inverse.v, denominator.v, n, seed.factor.v);
        if (status == Setup::Factor) return CurveKind::Factor;
        if (status == Setup::Degenerate) return CurveKind::CompletedWithoutPoint;
        mpz_add_ui(seed.x.v, seed.edwards_y.v, 1);
        mpz_mul(seed.x.v, seed.x.v, inverse.v);
        mpz_mod(seed.x.v, seed.x.v, n);
    }
    if (!mpz_sgn(seed.x.v)) return CurveKind::CompletedWithoutPoint;
    mpz_set_ui(seed.z.v, 1);
    mpz_set(seed.difference.v, seed.x.v);
    double_seed(seed, n);
    return CurveKind::Stage2Point;
}

using Residues = std::vector<uint64_t>;

void pack_ladder(Residues& out, size_t lane, size_t count, unsigned words, const Seed& seed) {
    const std::array<mpz_srcptr, 6> slots{seed.x.v, seed.z.v, seed.x2.v, seed.z2.v,
                                          seed.a24.v, seed.difference.v};
    for (size_t slot = 0; slot < slots.size(); ++slot)
        mpz_export(out.data() + (slot * count + lane) * words, nullptr, -1, 8, 0, 32, slots[slot]);
}

void classify(ComputationResult& result, unsigned lane, uint64_t sigma, mpz_srcptr n,
              const Residues& state, size_t slot_lane, size_t count, unsigned words,
              bool edwards, bool naf) {
    Integer x, z, inverse, factor;
    const auto unpack = [&](mpz_ptr value, size_t slot) {
        mpz_import(value, words, -1, 8, 0, 32, state.data() + (slot * count + slot_lane) * words);
    };
    unpack(x.v, 0);
    unpack(z.v, 1);
    if (naf) {
        Integer y;
        mpz_swap(z.v, y.v);
        unpack(z.v, 2);
        mpz_add(x.v, z.v, y.v);
        mpz_sub(z.v, z.v, y.v);
    }
    const auto status = ecm_edwards::inverse(inverse.v, z.v, n, factor.v);
    if (status == Setup::Ready) {
        mpz_mul(x.v, x.v, inverse.v);
        mpz_mod(x.v, x.v, n);
        result.set_curve(lane, CurveKind::Stage2Point, x.v, sigma);
    } else if (status == Setup::Factor) {
        result.set_curve(lane, CurveKind::Factor, factor.v, sigma);
        if (edwards) result.curves[lane].save_factor_endpoint(n, x.v, z.v);
    } else if (edwards) {
        result.set_curve(lane, CurveKind::CompletedWithoutPoint, nullptr, sigma);
    } else {
        throw std::runtime_error("degenerate Montgomery param0 endpoint on sigma " + std::to_string(sigma));
    }
}

std::vector<int16_t> naf_digits(mpz_srcptr scalar, uint64_t b1, unsigned window) {
    const auto plan = edwards_prepare_naf(scalar, b1, int(window), true);
    std::vector<int16_t> digits(plan->size());
    for (size_t i = 0; i < digits.size(); ++i)
        digits[i] = static_cast<int16_t>((*plan)[digits.size() - 1 - i]);
    return digits;
}

} // namespace

unsigned select_ntt_batch(Runtime& runtime, const Stage1Request& request, unsigned available) {
    const auto window = configured_window(request.options);
    return select_ntt_batch(runtime, request.options, ntt_arithmetic_bits(request.modulus, request.options),
                            available, chain_for(request.options, window), window ? 1u << (window - 2) : 0u, request.b1, nullptr);
}

ComputationResult run_ntt_stage1(const Stage1Request& request, ExecutionOptions& options,
                                ecm_stage1_checkpoint::Context& checkpoint) {
    ComputationResult result;
    auto phase = FailureSource::Preparation;
    try {
        const auto n = request.modulus;
        const auto exponent = ntt_arithmetic_bits(n, options);
        const auto count = request.curves;
        const bool edwards = options.execution.selection.curve == CurveModel::Edwards;
        const bool carrier = exponent && mpz_scan0(n, 0) != exponent;
        auto window = configured_window(options);
        auto* runtime = options.opencl_ntt_runtime;
        std::optional<Runtime> local_runtime;
        const auto device = [&]() -> Runtime& {
            if (!runtime) {
                local_runtime.emplace(ntt_runtime_options(options));
                runtime = &*local_runtime;
            }
            return *runtime;
        };
        if (!exponent || !count || count > stage1_ntt_max_curves || (window && (window < 2 || window > 12)) ||
            (!edwards && options.execution.selection.gpu_param != 0) || !std::isfinite(request.b1) ||
            request.b1 < 1 || request.b1 > double(ecm_stage1::max_b1))
            throw std::invalid_argument("invalid OpenCL NTT modulus, curve batch, scalar or NAF window");
        const auto b1 = static_cast<uint64_t>(std::floor(request.b1 + 0.0001));
        const unsigned words = (exponent + 31) / 32;
        const uint64_t host_budget = ecm_edwards_memory::ntt_host_budget();
        if (ecm_edwards_memory::scalar_preparation_bytes(b1) > host_budget)
            throw std::runtime_error("OpenCL NTT Stage1 scalar exceeds available host memory");
        if (carrier)
            ecm_ts_fprintf(stdout, "stage1_ntt_carrier: target_bits=%zu arithmetic_bits=%u exponent=%u\n",
                           mpz_sizeinbase(n, 2), exponent, exponent);
        poll_stop();
        Integer scalar;
        const unsigned torsion = edwards ? 48 :
            options.execution.selection.scalar_construction == ScalarConstruction::PrimePowerLcmTimes12 ? 12 : 1;
        if (!prepare_cached_scalar(scalar.v, request.b1, torsion, options.persistence.exponent_cache_dir))
            throw std::runtime_error("cannot compute the OpenCL NTT Stage1 scalar");
        const size_t scalar_bits = mpz_sizeinbase(scalar.v, 2);
        if (scalar_bits >= UINT32_MAX - 1)
            throw std::invalid_argument("OpenCL NTT scalar exceeds the 32-bit cursor range");
        const unsigned binary_count = unsigned(scalar_bits - 1);
        const auto make_naf = [&](unsigned width) {
            const auto bytes = edwards_naf_bytes(scalar_bits, true) + (scalar_bits + 1) * sizeof(int16_t);
            if (bytes > host_budget)
                throw std::runtime_error("OpenCL NTT Stage1 NAF encoding exceeds available host memory");
            return naf_digits(scalar.v, b1, width);
        };

        phase = FailureSource::Persistence;
        ntt::Snapshot snapshot;
        std::vector<int16_t> digits;
        checkpoint.validate_pending([&](const auto& records, auto& sigmas) {
            if (records.size() != count || sigmas.size() != count ||
                (!edwards && !montgomery_sigma_batch_fits(sigmas.front(), count, 0))) return false;
            for (unsigned lane = 0; lane < count; ++lane)
                if (!sigmas[lane] || (!edwards && sigmas[lane] != sigmas.front() + lane) ||
                    (lane && !records[lane].empty())) return false;
            if (records.front().empty()) return true;
            ntt::Snapshot previous;
            if (!ntt::read_snapshot(records.front(), exponent, count, edwards, previous) ||
                previous.count > scalar_bits + 1 ||
                (!previous.naf_window && (options.execution.ntt.edwards_crt_type() || options.execution.ntt.edwards_prpll_type())))
                return false;
            auto saved_digits = previous.naf_window ? make_naf(previous.naf_window) : std::vector<int16_t>{};
            if (previous.count != (previous.naf_window ? saved_digits.size() : binary_count)) return false;
            snapshot = std::move(previous);
            digits = std::move(saved_digits);
            return true;
        });
        const bool resumed = snapshot.lanes.any();
        if (resumed) window = snapshot.naf_window;
        else if (edwards && !options.opencl_ntt_runtime && !options.execution.naf_w)
            window = select_ntt_window(device(), options, exponent, count, request.b1);
        if (window && digits.empty()) digits = make_naf(window);
        const unsigned iterations = window ? static_cast<unsigned>(digits.size()) : binary_count;
        std::vector<uint64_t> sigmas(count);
        CurveSigmas sigma_selector(options.identity, options.execution.selection.curve);
        uint64_t initial_sigma = 0;
        if (!edwards) {
            checkpoint.saved_sigma(0, initial_sigma);
            initial_sigma = select_batch_sigma(initial_sigma, options.identity.sigma_fixed,
                options.identity.fixed_sigma64, count, 0);
            if (initial_sigma) checkpoint.set_seed(1, initial_sigma);
        }
        for (unsigned lane = 0; lane < count; ++lane) {
            uint64_t saved = 0;
            checkpoint.saved_sigma(lane, saved);
            sigmas[lane] = edwards ? sigma_selector.next(checkpoint, saved, lane) : checkpoint.sigma(lane, initial_sigma + lane);
        }

        phase = FailureSource::Preparation;
        poll_stop();
        const unsigned entries = window ? 1u << (window - 2) : 0;
        const unsigned slots = window ? 3 + 4 * entries : 6;
        const uint64_t host_bytes = uint64_t(slots + 12) * count * words * sizeof(uint64_t) +
            uint64_t(10) * entries * words * sizeof(uint32_t);
        if (host_bytes > host_budget || uint64_t(slots) * count * words > SIZE_MAX / sizeof(uint64_t))
            throw BudgetError("OpenCL NTT batch preparation exceeds available host memory");
        const auto dictionary_bytes = uint64_t(entries) * 4 * count * words * sizeof(uint64_t);
        if (options.execution.naf_memory_mb && dictionary_bytes > options.execution.naf_memory_mb * ecm_edwards_memory::mb)
            throw BudgetError("OpenCL NTT dictionary exceeds naf_memory_mb");
        result.curves.resize(count);
        std::vector<Seed> seeds(count);
        std::optional<ecm_edwards::MersenneConstruction> construction;
        std::optional<ecm_edwards::GwnumInitialization> initializer;
        Residues auxiliary;
        if (edwards) {
            auto backend = curve_initializer(options.execution.ntt, exponent);
            if (backend == NttCurveInit::Gpu) {
                const auto start = Clock::now();
                try {
                    auto setup = options;
                    // Initialization has a fixed addition chain. Reuse the selected
                    // packing but skip sampling the Stage1 scalar for this short job.
                    setup.execution.ntt.runtime_enabled = false;
                    if (setup.execution.ntt.edwards_prpll_type() == 74) {
                        setup.execution.ntt.convolution = NttConvolution::Prpll3161;
                        setup.execution.ntt.length = setup.execution.ntt.bpw = 0;
                        setup.execution.ntt.prpll_fft.clear();
                        setup.execution.ntt.prpll_uses.clear();
                    }
                    const auto plan = select_ntt_plan(device(), setup, exponent, count, NttChain::EdwardsNaf2XY, 1, request.b1);
                    NttPoints points(device(), plan, NttChain::EdwardsNaf2XY, 1);
                    auxiliary = points.auxiliary_points(sigmas, poll_stop);
                    ecm_ts_fprintf(stdout, "stage1_ntt_auxiliary: backend=gpu curves=%u wall_ms=%.3f\n", count,
                        std::chrono::duration<double, std::milli>(Clock::now() - start).count());
                } catch (const BudgetError&) {
                    backend = curve_initializer(options.execution.ntt, exponent, false);
                    if (backend == NttCurveInit::Gpu) throw;
                }
            }
            construction.emplace(n, carrier ? exponent : 0u, exponent < 524288);
            initializer.emplace(n, exponent, backend == NttCurveInit::Gwnum);
        }
        Residues initial(size_t(slots) * count * words);
        ntt::ActiveLanes mask;
        std::vector<unsigned> active, replay;
        for (unsigned lane = 0; lane < count; ++lane) {
            poll_stop();
            auto& seed = seeds[lane];
            if (edwards) {
                using Jacobian = ecm_edwards::MersenneConstruction::Jacobian;
                std::optional<Jacobian> point;
                if (!auxiliary.empty()) {
                    point.emplace();
                    const mpz_ptr fields[] = {point->x.v, point->y.v, point->z.v};
                    for (unsigned field = 0; field < 3; ++field)
                        mpz_import(fields[field], words, -1, 8, 0, 32,
                            auxiliary.data() + (size_t(field) * count + lane) * words);
                }
                prepare_edwards(seed, n, sigmas[lane], *construction, *initializer, point ? &*point : nullptr);
            } else prepare_montgomery(seed, n, sigmas[lane]);
            if (edwards && !window && seed.kind == CurveKind::Stage2Point)
                seed.kind = edwards_ladder_seed(seed, n);
            if (seed.kind == CurveKind::Stage2Point) {
                if (!window) pack_ladder(initial, lane, count, words, seed);
                active.push_back(lane);
                mask.set(lane);
            } else {
                result.set_curve(lane, seed.kind, seed.kind == CurveKind::Factor ? seed.factor.v : nullptr, sigmas[lane]);
            }
        }
        Residues().swap(auxiliary);
        construction.reset();
        initializer.reset();
        std::unique_ptr<NttPoints> dictionary_points;
        ecm_opencl::ntt::MersenneOptions dictionary_plan;
        if (window && !active.empty()) {
            const auto dictionary_start = Clock::now();
            auto* dictionary = initial.data() + 3ull * count * words;
            bool gpu_dictionary = ecm_edwards::ntt::production_device_dictionary(
                exponent, unsigned(active.size()), window, options.execution.ntt.naf_gpu_min_bits);
            Residues projective;
            if (gpu_dictionary) {
                try {
                    if (host_bytes + dictionary_bytes > host_budget)
                        throw BudgetError("OpenCL NTT device dictionary readback exceeds available host memory");
                    const size_t plane = active.size() * words;
                    Residues dictionary_seeds(3 * plane);
                    for (size_t i = 0; i < active.size(); ++i) {
                        const auto& seed = seeds[active[i]];
                        const mpz_srcptr values[] = {seed.edwards_x.v, seed.edwards_y.v, seed.d.v};
                        for (unsigned field = 0; field < 3; ++field)
                            mpz_export(dictionary_seeds.data() + field * plane + i * words, nullptr, -1, 8, 0, 32, values[field]);
                    }
                    const auto chain = chain_for(options, window);
                    auto plan = select_ntt_plan(device(), options, exponent, unsigned(active.size()), chain, entries, request.b1, digits);
                    auto points = std::make_unique<NttPoints>(device(), plan, chain, entries);
                    projective = points->projective_dictionary(dictionary_seeds, poll_stop);
                    if (plan.type == 71) {
                        dictionary_plan = std::move(plan);
                        dictionary_points = std::move(points);
                    }
                } catch (const BudgetError&) {
                    if (std::getenv("ECM_EDWARDS_NTT_DICTIONARY")) throw;
                    gpu_dictionary = false;
                } catch (const ecm_opencl::ntt::PrpllRejected&) {
                    gpu_dictionary = false;
                }
            }
            size_t packed_lane = 0;
            const auto prepared = std::remove_if(active.begin(), active.end(), [&](unsigned lane) {
                auto& seed = seeds[lane];
                auto status = Setup::Ready;
                if (gpu_dictionary) {
                    ecm_edwards::Array coordinates(4u * entries);
                    for (unsigned j = 0; j < entries; ++j) {
                        for (unsigned k = 0; k < 3; ++k) {
                            const size_t offset = (size_t(4 * j + k) * active.size() + packed_lane) * words;
                            mpz_import(coordinates[4 * j + k], words, -1, 8, 0, 32, projective.data() + offset);
                        }
                    }
                    status = ecm_edwards::ntt::normalize_dictionary(dictionary, count, lane, words, entries,
                        coordinates, seed.d.v, n, seed.factor.v, poll_stop);
                } else {
                    status = ecm_edwards::ntt::affine_dictionary(dictionary, count, lane, words, window,
                        seed.edwards_x.v, seed.edwards_y.v, seed.d.v, n, seed.factor.v, poll_stop);
                }
                ++packed_lane;
                if (status == Setup::Ready) {
                    initial[(size_t(count) + lane) * words] = 1;
                    initial[(2ull * count + lane) * words] = 1;
                    return false;
                }
                mask.reset(lane);
                if (status == Setup::Factor) result.set_curve(lane, CurveKind::Factor, seed.factor.v, sigmas[lane]);
                else replay.push_back(lane);
                return true;
            });
            active.erase(prepared, active.end());
            // Normalization can remove curves. Its compacted coordinates
            // require a different device batch in that case.
            if (dictionary_points && dictionary_plan.batch != active.size()) dictionary_points.reset();
            ecm_ts_fprintf(stdout, "stage1_ntt_edwards_dictionary: backend=%s projective=%u wall_ms=%.3f\n",
                gpu_dictionary ? "gpu" : "host", unsigned(gpu_dictionary),
                std::chrono::duration<double, std::milli>(Clock::now() - dictionary_start).count());
        }
        if (resumed && mask != snapshot.lanes)
            throw ecm_stage1_checkpoint::Error(ecm_stage1_checkpoint::RestoreState::Incompatible,
                "NTT Stage1 checkpoint curve classifications differ from the reconstructed curves");
        for (unsigned slot = 0; slot < slots; ++slot) {
            for (size_t i = 0; i < active.size(); ++i) {
                const size_t source = (size_t(slot) * count + active[i]) * words;
                const size_t dest = (size_t(slot) * active.size() + i) * words;
                if (source != dest) std::copy_n(initial.data() + source, words, initial.data() + dest);
            }
        }
        initial.resize(size_t(slots) * active.size() * words);
        phase = FailureSource::Device;
        if (!active.empty() || !replay.empty()) (void)device();
        if (!active.empty()) {
            const auto chain = chain_for(options, window);
            const bool reuse_dictionary = bool(dictionary_points);
            auto plan = reuse_dictionary ? std::move(dictionary_plan) :
                select_ntt_plan(*runtime, options, exponent, unsigned(active.size()), chain, entries, request.b1, digits);
            auto points = reuse_dictionary ? std::move(dictionary_points) :
                std::make_unique<NttPoints>(*runtime, plan, chain, entries);
            const auto shape = points->shape();
            const auto start_setup = Clock::now();
            points->initialize(initial);
            bool tiled = false;
            if (window) tiled = points->prepare_columns(digits);
            else if (binary_count && plan.point_tile && PointTile::supports(shape)) {
                std::vector<uint64_t> scalar_words((uint64_t(binary_count) + 64) / 64);
                mpz_export(scalar_words.data(), nullptr, -1, sizeof(uint64_t), 0, 0, scalar.v);
                scalar_words.resize((uint64_t(binary_count) + 63) / 64);
                tiled = points->prepare_bits(scalar_words, binary_count);
            }
            if (resumed) points->restore(Residues(snapshot.points.begin(), snapshot.points.end()));
            if (points->uses_prpll_point()) runtime->finish();
            if (shape.type != 74) Residues().swap(initial);
            const auto memory = runtime->memory();
            std::ostringstream details;
            const auto type = shape.type <= 1 ? (shape.weighted() ? "weighted" : "linear") : std::to_string(shape.type);
            details << "B1=" << b1 << " iter_total=" << iterations << " device=" << options.execution.device_index
                    << " platform=opencl chain=" << (window ? "naf" : edwards ? "x-only" : "ladder")
                    << " ntt_bits=" << exponent << " ntt_type=" << type << " ntt_length=" << shape.length
                    << " ntt_bpw=" << shape.digit_bits << " naf=" << window << " ntt_batch=" << active.size()
                    << " ntt_digits=" << shape.digits << " ntt_resume=" << snapshot.cursor
                    << " ntt_tile_bits=" << plan.transform.tile_bits << " ntt_work_group=" << plan.transform.work_group
                    << " ntt_u=" << shape.coefficient_bound << " ntt_point_tile=" << unsigned(tiled)
                    << " ntt_point_warp=" << unsigned(points->tile_uses_warp())
                    << " ntt_point_prpll=" << unsigned(points->uses_prpll_point())
                    << " ntt_prpll_products=" << unsigned(points->reuses_prpll_edwards_products())
                    << " ntt_prpll_batch_middle=" << unsigned(points->batches_prpll_middle())
                    << " ntt_prpll_batch_width=" << unsigned(points->batches_prpll_width())
                    << " ntt_prpll_batch_tail=" << unsigned(points->batches_prpll_tail())
                    << " ntt_prpll_batch_carry=" << unsigned(points->batches_prpll_carry())
                    << " ntt_prpll_quad=" << unsigned(points->fuses_prpll_doubling())
                    << " ntt_prpll_double_group=" << (points->fuses_prpll_doubling() ? plan.prpll_edwards_double_group : 0)
                    << " ntt_pfa5=" << unsigned(plan.radix5_pfa)
                    << " ntt_fused_edwards_point=" << unsigned(plan.fused_edwards_point);
            if (!shape.prpll_fft.empty())
                details << " ntt_prpll_fft=" << shape.prpll_fft << " ntt_dictionary_reuse=" << unsigned(reuse_dictionary);
            if (carrier) details << " target_bits=" << mpz_sizeinbase(n, 2) << " carrier_exponent=" << exponent;
            log_execution_details(options, "ntt", details.str());
            ecm_ts_fprintf(stdout, "stage1_ntt_memory: owned_bytes=%llu observed_bytes=%llu budget_bytes=%llu\n",
                static_cast<unsigned long long>(memory.live_bytes), static_cast<unsigned long long>(memory.peak_bytes),
                static_cast<unsigned long long>(memory.budget_bytes));
            bool saved_checkpoint = resumed;
            const auto persist = [&](unsigned cursor, const Residues& state) {
                if (checkpoint.path().empty()) return;
                std::vector<uint32_t> packed(state.size());
                std::transform(state.begin(), state.end(), packed.begin(), [](uint64_t word) { return uint32_t(word); });
                const auto payload = ntt::encode_snapshot(iterations, cursor, count, mask, window, packed);
                const bool saved = saved_checkpoint ? checkpoint.write_blob(ecm_stage1_curve_record(0), payload) :
                                                     checkpoint.import_payload(payload, sigmas);
                if (!saved)
                    throw ecm_stage1_checkpoint::Error(ecm_stage1_checkpoint::RestoreState::IoFailure,
                        "cannot persist OpenCL NTT Stage1 checkpoint");
                saved_checkpoint = true;
            };
            const auto loop_start = Clock::now();
            auto last_progress = loop_start, last_save = loop_start;
            const char* unit = window ? "columns" : "bits";
            ecm_stage1_gpu_progress::SpeedWindow speed;
            const auto report = [&](unsigned cursor, Clock::time_point now) {
                ecm_ts_fprintf(stdout, "stage1_ntt_progress: %s=%u/%u (%.1f%%) elapsed=%.3f iter_per_s=%.3f eta=%.3f curves=%zu\n",
                    unit, cursor, iterations, iterations ? 100.0 * cursor / iterations : 100.0,
                    std::chrono::duration<double>(now - loop_start).count(), speed.speed() * 1000,
                    cursor == iterations ? 0.0 : speed.speed() ? speed.remaining(iterations, cursor) : -1.0,
                    active.size());
                last_progress = now;
            };
            unsigned cursor = snapshot.cursor;
            report(cursor, loop_start);
            // The first slice bounds stop latency and estimates a suitable queue depth for this shape.
            unsigned slice = 1;
            const unsigned configured_slice = options.execution.ntt.window > 0 ? unsigned(options.execution.ntt.window) : 64;
            while (cursor < iterations) {
                if (ecm_stage1_stop_requested()) {
                    if (!checkpoint.path().empty()) persist(cursor, points->download());
                    result.stop();
                    return result;
                }
                const auto begin = Clock::now();
                const auto first = cursor;
                const unsigned stop = cursor + std::min(slice, iterations - cursor);
                try {
                    if (plan.type == 74) points->begin_verified_slice();
                    if (tiled) {
                        points->submit_slice(cursor, stop - cursor);
                        cursor = stop;
                    } else if (window) {
                        points->edwards(digits, cursor, stop - cursor);
                        cursor = stop;
                    } else {
                        while (cursor < stop) {
                            points->ladder(mpz_tstbit(scalar.v, binary_count - cursor - 1));
                            ++cursor;
                        }
                    }
                    if (plan.type == 74) points->check_arithmetic_guard();
                    else runtime->finish();
                } catch (const ecm_opencl::ntt::PrpllRejected& rejected) {
                    if (plan.type != 74) throw;
                    ecm_ts_fprintf(stdout, "stage1_ntt_prpll_retry: cursor=%u type=71 reason=%s\n%s\n",
                                   first, rejected.reason, rejected.what());
                    const auto verified = points->rejected_slice_state();
                    points.reset();
                    plan.type = 71;
                    plan.length = plan.digit_bits = 0;
                    plan.prpll_fft.clear();
                    plan.prpll_uses.clear();
                    points = std::make_unique<NttPoints>(*runtime, plan, chain, entries);
                    points->initialize(initial);
                    points->restore(verified);
                    tiled = window && points->prepare_columns(digits);
                    Residues().swap(initial);
                    cursor = first;
                    continue;
                }
                const auto now = Clock::now();
                const double ms = std::chrono::duration<double, std::milli>(now - begin).count();
                speed.add(cursor - first, ms);
                slice = std::max(1u, static_cast<unsigned>(std::min(double(configured_slice), speed.speed() * 100)));
                if (cursor == iterations || now - last_progress >= std::chrono::seconds(2)) report(cursor, now);
                if (options.persistence.ckpt_ms && !checkpoint.path().empty() &&
                    now - last_save >= std::chrono::milliseconds(options.persistence.ckpt_ms)) {
                    persist(cursor, points->download());
                    last_save = Clock::now();
                }
            }
            const auto readback = Clock::now();
            const auto final = points->download();
            const auto readback_ms = std::chrono::duration<double, std::milli>(Clock::now() - readback).count();
            const auto loop_ms = std::chrono::duration<double, std::milli>(readback - loop_start).count();
            const auto setup_ms = std::chrono::duration<double, std::milli>(loop_start - start_setup).count();
            ecm_ts_fprintf(stdout, "stage1_ntt_timing: %s=%u device_ms=%.3f wall_ms=%.3f setup_ms=%.3f readback_ms=%.3f stopped=0\n",
                unit, cursor - snapshot.cursor, 0.0, loop_ms, setup_ms, readback_ms);
            if (options.persistence.ckpt_ms || options.persistence.retain_completed_checkpoint || ecm_stage1_stop_requested())
                persist(cursor, final);
            poll_stop();
            phase = FailureSource::Execution;
            for (size_t i = 0; i < active.size(); ++i) {
                const auto lane = active[i];
                classify(result, lane, sigmas[lane], n, final, i, active.size(), words, edwards, window != 0);
                if (window && result.curves[lane].kind == CurveKind::CompletedWithoutPoint)
                    replay.push_back(lane);
            }
        }

        // An exceptional affine dictionary or a failed Edwards chart is retried
        // with the same curve and scalar in the Montgomery representation.
        for (const auto lane : replay) {
            auto& seed = seeds[lane];
            const auto kind = edwards_ladder_seed(seed, n);
            if (kind != CurveKind::Stage2Point) {
                result.set_curve(lane, kind, kind == CurveKind::Factor ? seed.factor.v : nullptr, sigmas[lane]);
                continue;
            }
            phase = FailureSource::Device;
            auto replay_options = options;
            auto& ntt = replay_options.execution.ntt;
            ntt.runtime_enabled = false;
            auto replay_chain = NttChain::Ladder;
            if (ntt.edwards_prpll_type()) {
                ntt.convolution = NttConvolution::Prpll3161;
                ntt.prpll_fft.clear();
                ntt.prpll_uses.clear();
                ntt.length = ntt.bpw = 0;
                replay_chain = chain_for(options, window);
            } else if (ntt.edwards_crt_type()) {
                ntt.convolution = NttConvolution::Automatic;
                ntt.length = ntt.bpw = 0;
            }
            const auto plan = select_ntt_plan(*runtime, replay_options, exponent, 1, replay_chain,
                replay_chain == NttChain::Ladder ? 0 : entries, request.b1);
            NttPoints points(*runtime, plan, NttChain::Ladder);
            Residues packed(6ull * words);
            pack_ladder(packed, 0, 1, words, seed);
            points.initialize(packed);
            for (unsigned bit = binary_count; bit-- > 0;) {
                poll_stop();
                points.ladder(mpz_tstbit(scalar.v, bit));
                if (!(bit % 16)) runtime->finish();
            }
            classify(result, lane, sigmas[lane], n, points.download(), 0, 1, words, true, false);
        }
        result.completion = ComputationResult::Completion::Completed;
        result.legacy_code = std::any_of(result.curves.begin(), result.curves.end(), [](const auto& curve) {
            return curve.kind == CurveKind::Factor;
        }) ? ECM_FACTOR_FOUND_STEP1 : ECM_NO_FACTOR_FOUND;
        result.validate(n);
    } catch (const Stopped&) {
        result.stop();
    } catch (const ecm_stage1_checkpoint::Error& error) {
        result.fail(FailureSource::Persistence);
        ecm_ts_fprintf(stderr, "ERROR: OpenCL Stage1 NTT checkpoint: %s\n", error.what());
    } catch (const BudgetError& error) {
        result.fail(phase);
        result.retry_smaller_ntt_batch = true;
        ecm_ts_fprintf(stderr, "ERROR: OpenCL Stage1 NTT: %s\n", error.what());
    } catch (const std::exception& error) {
        result.fail(phase);
        ecm_ts_fprintf(stderr, "ERROR: OpenCL Stage1 NTT: %s\n", error.what());
    }
    return result;
}

} // namespace ecm_opencl_stage1
