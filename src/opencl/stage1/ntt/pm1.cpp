#include "pm1.h"
#include "point.h"
#include "tune.h"
#include "common/stage1/ntt/pm1_replay.h"
#include "ecm/stage1/prpll_length.h"
#include "opencl/ntt/native.h"
#include "opencl/ntt/prpll_vendor.h"
#include <iostream>
#include <filesystem>
#include "common/prpcf/chain.h"
#include "ecm/platform/logging.h"
#include <chrono>
#include "opencl/runtime/cgbn_opencl.h"

namespace ecm_opencl_stage1 {
using namespace ecm_opencl::ntt;
using namespace ecm_mersenne_ntt::pm1_detail;

NttPm1::NttPm1(Runtime& runtime, const MersenneOptions& options)
    : runtime_(runtime), field_(runtime, options), storage_(runtime.allocate(SlotCount * shape().limbs)) {}

const MersenneShape& NttPm1::shape() const { return field_.shape(); }
void NttPm1::begin_guard() { field_.begin_guard(); }
void NttPm1::check_guard() { field_.check_guard(); }

unsigned NttPm1::reserve_fold(unsigned count) {
    const auto base = ecm_prpcf::fold_base_slots;
    while (base + fold_slots_.size() < std::min(count, ecm_prpcf::fold_max_slots)) {
        try { fold_slots_.push_back(runtime_.allocate(shape().limbs)); }
        catch (const BudgetError&) { break; }
    }
    return base + unsigned(fold_slots_.size());
}

MersenneView NttPm1::view(unsigned slot) const {
    if (slot >= SlotCount) return {fold_slots_.at(slot-SlotCount), 0, shape().limbs};
    return {storage_, size_t(slot) * shape().limbs, shape().limbs};
}

unsigned NttPm1::prepare_powers(unsigned window) {
    if (!field_.supports_prepared()) return 1;
    const auto count = 1u << std::clamp(window, 1u, ecm_mersenne_ntt::pm1_max_graph_bits);
    powers_.resize(1);
    powers_.reserve(count);
    try {
        powers_.push_back(field_.prepare(view(PowerBase), 1));
        copy(Scratch, PowerBase);
        while (powers_.size() < count) {
            field_.multiply(view(Scratch), view(Scratch), powers_[1], 1);
            powers_.push_back(field_.prepare(view(Scratch), 1));
        }
    } catch (const BudgetError&) {
        runtime_.finish();
    }
    unsigned available = 1;
    while ((2u << available) <= powers_.size()) ++available;
    if (powers_.size() > (1u << available)) powers_.resize(1u << available);
    return available;
}

unsigned NttPm1::prepare_odd_powers(unsigned requested_window) {
    odd_powers_.clear();
    odd_slots_.clear();
    if (requested_window == 1) return 1;
    const unsigned target_w = requested_window >= 2 ? std::min(requested_window, 8u) : 6u;
    const unsigned target_count = 1u << (target_w - 1);
    const bool use_prepared = field_.supports_prepared();
    try {
        if (use_prepared) {
            odd_powers_.reserve(target_count);
            odd_powers_.push_back(field_.prepare(view(PowerBase), 1));
            if (target_count > 1) {
                // BlockEnd = base^2, Scratch = running odd power T[k].
                field_.multiply(view(BlockEnd), view(PowerBase), odd_powers_[0], 1);
                auto base2 = field_.prepare(view(BlockEnd), 1);
                copy(Scratch, PowerBase);
                while (odd_powers_.size() < target_count) {
                    field_.multiply(view(Scratch), view(Scratch), base2, 1);
                    odd_powers_.push_back(field_.prepare(view(Scratch), 1));
                }
            }
        } else {
            odd_slots_.reserve(target_count);
            auto alloc_copy = [&](unsigned src_slot) {
                auto buf = runtime_.allocate(shape().limbs);
                const auto src = view(src_slot);
                const auto code = clEnqueueCopyBuffer(NativeAccess::queue(runtime_),
                    NativeAccess::memory(src.buffer), NativeAccess::memory(buf),
                    src.offset * sizeof(Word), 0, size_t(shape().limbs) * sizeof(Word), 0, nullptr, nullptr);
                if (code != CL_SUCCESS)
                    throw std::runtime_error("OpenCL P-1 window slot copy failed: " + std::to_string(code));
                odd_slots_.push_back(std::move(buf));
            };
            alloc_copy(PowerBase);
            if (target_count > 1) {
                multiply(BlockEnd, PowerBase, PowerBase);
                copy(Scratch, PowerBase);
                while (odd_slots_.size() < target_count) {
                    multiply(Scratch, Scratch, BlockEnd);
                    alloc_copy(Scratch);
                }
            }
        }
    } catch (const BudgetError&) {
        runtime_.finish();
    }
    const size_t built = use_prepared ? odd_powers_.size() : odd_slots_.size();
    unsigned w = 1;
    while ((size_t(1u) << w) <= built) ++w;
    if (w < 2) {
        odd_powers_.clear();
        odd_slots_.clear();
        return 1;
    }
    const size_t keep = size_t(1u) << (w - 1);
    if (use_prepared) odd_powers_.resize(keep);
    else odd_slots_.resize(keep);
    return w;
}

void NttPm1::square_n(unsigned count) {
    if (count) field_.square_repeat(view(Current), view(Current), 1, count);
}

void NttPm1::multiply_odd_power(unsigned index) {
    if (!odd_powers_.empty()) {
        field_.multiply(view(Current), view(Current), odd_powers_[index], 1);
    } else {
        field_.multiply(view(Current), view(Current), {odd_slots_[index], 0, shape().limbs}, 1);
    }
}

void NttPm1::step(unsigned pattern, unsigned width) {
    if (!pattern || pattern < powers_.size()) {
        field_.square_repeat(view(Current), view(Current), 1, width);
        if (pattern) field_.multiply(view(Current), view(Current), powers_[pattern], 1);
        return;
    }
    while (width) {
        unsigned squares = 1;
        while (squares < width && !((pattern >> (width - squares)) & 1)) ++squares;
        width -= squares;
        field_.square_repeat(view(Current), view(Current), 1, squares);
        if ((pattern >> width) & 1) multiply(Current, Current, PowerBase);
    }
}

void NttPm1::copy(unsigned out, unsigned input) {
    if (out == input) return;
    const auto src = view(input), dest = view(out);
    const auto code = clEnqueueCopyBuffer(NativeAccess::queue(runtime_),
        NativeAccess::memory(src.buffer), NativeAccess::memory(dest.buffer),
        src.offset * sizeof(Word), dest.offset * sizeof(Word), size_t(shape().limbs) * sizeof(Word), 0, nullptr, nullptr);
    if (code != CL_SUCCESS)
        throw std::runtime_error("OpenCL P-1 residue copy failed: " + std::to_string(code));
}

void NttPm1::multiply(unsigned out, unsigned a, unsigned b) {
    field_.multiply(view(out), view(a), view(b), 1);
}

std::vector<uint32_t> NttPm1::read(unsigned slot) {
    std::vector<Word> words(shape().limbs);
    auto source = view(slot);
    runtime_.download(source.buffer, words.data(), words.size(), source.offset);
    std::vector<uint32_t> residue(words.size());
    std::transform(words.begin(), words.end(), residue.begin(), [](Word word) {
        if (word > UINT32_MAX) throw std::runtime_error("invalid OpenCL P-1 residue limb");
        return uint32_t(word);
    });
    return residue;
}

void NttPm1::write(unsigned slot, const std::vector<uint32_t>& residue) {
    if (residue.size() != shape().limbs) throw std::invalid_argument("invalid OpenCL P-1 residue width");
    const std::vector<Word> words(residue.begin(), residue.end());
    auto dest = view(slot);
    runtime_.upload(dest.buffer, words.data(), words.size(), dest.offset);
    if (slot == PowerBase) { powers_.clear(); odd_powers_.clear(); odd_slots_.clear(); }
}

} // namespace ecm_opencl_stage1

void ecm_prpcf::select_gpu_batch(GpuOptions& config, const std::vector<unsigned>& exponents) {
    using namespace ecm_opencl::ntt;
    ecm_stage1::Stage1Options opts{};
    opts.execution.device_index = int(config.device);
    opts.execution.ntt = config.ntt;
    Runtime runtime(ecm_opencl_stage1::ntt_runtime_options(opts));
    const auto cached = ecm_opencl_stage1::cached_prp_plan(runtime, config.ntt, exponents.front(),
                                                         config.type, unsigned(exponents.size()));
    MersenneOptions plan;
    plan.exponent = exponents.front();
    plan.type = config.type ? config.type : 71;
    plan.length = config.ntt.length;
    plan.pm1 = true;
    if (cached) plan = *cached;
    unsigned limit = cached ? unsigned(plan.batch) : config.ntt.max_batch_pm1;
    if (limit <= 1) return;
    plan.batch = 1;
    ecm_opencl_stage1::NttPm1 first(runtime, plan);
    const auto memory = runtime.memory();
    limit = std::min(limit, unsigned(exponents.size()));
    while (limit > 1 && memory.live_bytes > memory.budget_bytes / limit) --limit;
    plan.length = first.shape().length;
    plan.prpll_fft = first.shape().prpll_fft;
    for (unsigned i = 1; i < limit; ++i) {
        plan.exponent = exponents[i];
        try {
            if (mersenne_shape(plan).length != plan.length) break;
        } catch (const std::invalid_argument&) { break; }
        config.batch = i + 1;
    }
    if (config.batch > 1) {
        config.type = plan.type;
        config.ntt.length = plan.length;
        config.ntt.prpll_fft = plan.prpll_fft;
        config.ntt.prpll_uses = plan.prpll_uses;
        config.ntt.window = cached ? 0 : -1;
    }
}

template<class Fn>
static void with_prp_lane(unsigned p, const ecm_prpcf::GpuOptions& config, Fn use) {
    using namespace ecm_opencl::ntt;
    using namespace ecm_mersenne_ntt::pm1_detail;
    ecm_stage1::Stage1Options opts{};
    opts.execution.device_index = int(config.device);
    opts.execution.ntt = config.ntt;
    auto runtime_options = ecm_opencl_stage1::ntt_runtime_options(opts);
    runtime_options.budget_bytes /= config.batch;
    Runtime runtime(runtime_options);
    const auto cached = config.batch == 1
        ? ecm_opencl_stage1::cached_prp_plan(runtime, config.ntt, p, config.type) : std::nullopt;
    MersenneOptions plan;
    plan.exponent = p;
    plan.type = config.type ? config.type : 71;
    plan.length = config.ntt.length;
    plan.pm1 = true;
    if (cached) plan = *cached;
    if (config.batch > 1) {
        plan.prpll_fft = config.ntt.prpll_fft;
        plan.prpll_uses = config.ntt.prpll_uses;
    }
    ecm_opencl_stage1::NttPm1 engine(runtime, plan);
    ecm_ts_fprintf(stderr, "OpenCL device=%u PRPLL %s type=%u source=%s p=%u batch=%u\n",
                   config.device, engine.shape().prpll_fft.c_str(), plan.type,
                   cached || config.ntt.window >= 0 ? "pm1" : "default", p, config.batch);

    use(engine, runtime);
}

void ecm_prpcf::with_gpu_fold(unsigned p, const GpuOptions& config, const FoldWork& work) {
    with_prp_lane(p, config, [&](auto& engine, auto&) {
        engine.begin_guard();
        device_fold(work, "opencl", [&](unsigned s, const Words& w) { engine.write(s, w); }, engine,
                    [&](unsigned bit) { engine.step(bit, 1); }, [&](unsigned s) {
                        engine.check_guard();
                        auto value = engine.read(s);
                        engine.begin_guard();
                        return value;
                    }, p);
    });
}

void ecm_prpcf::run_gpu(Chain& chain, const GpuOptions& config) {
    using namespace ecm_mersenne_ntt::pm1_detail;
    with_prp_lane(chain.p, config, [&](auto& engine, auto& runtime) {
        chain.fft_length = engine.shape().length;
        double read_ms = 0;
        auto restore = [&](const Words& value) { engine.write(Current, value); };
        restore(chain.state.residue);
        engine.begin_guard();
        run_segments(chain, 256,
            [&](unsigned, unsigned count, Boundary) { engine.step(0, count); },
            [&](Slot dest, Slot source) { engine.copy(dest, source); },
            [&](Slot dest, Slot left, Slot right) { engine.multiply(dest, left, right); },
            [&](Slot slot) {
                using Clock = std::chrono::steady_clock;
                Clock::time_point start;
                if (config.timings) { runtime.finish(); start = Clock::now(); }
                if (slot == Current) {
                    engine.check_guard();
                    engine.begin_guard();
                }
                auto value = engine.read(slot);
                if (config.timings) {
                    read_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                    if (slot == BlockEnd) {
                        ecm_ts_fprintf(stderr, "PRP read_ms=%.4f p=%u\n", read_ms, chain.p);
                        read_ms = 0;
                    }
                }
                return value;
            }, restore);
    });
}
namespace ecm_opencl_stage1 {
ecm_mersenne_ntt::Pm1Progress run_pm1(const ecm_stage1::Stage1Options& opts, unsigned p, uint64_t b1,
        const std::vector<uint32_t>& exponent, ecm_mersenne_ntt::Pm1Progress saved,
        const std::function<bool(const ecm_mersenne_ntt::Pm1Progress&)>& verified,
        const std::vector<uint32_t>* extension_base, const std::function<void(const std::string&)>& ready) {
    const auto bits = exponent_bits(exponent);
    if (!saved.k || saved.k > bits ||
        std::none_of(saved.residue.begin(), saved.residue.end(), [](auto word) { return word; }))
        throw std::invalid_argument("invalid OpenCL P-1 checkpoint");
    auto runtime_options = ntt_runtime_options(opts);
    runtime_options.budget_bytes /= std::max(1u, opts.execution.ntt.max_batch);
    Runtime runtime(runtime_options);
    auto plan = select_ntt_plan(runtime, opts, p, 1, NttChain::Pm1, 0, double(b1));
    const auto run = [&](const MersenneOptions& candidate) {
        NttPm1 engine(runtime, candidate);
        auto base = extension_base ? *extension_base : std::vector<uint32_t>(engine.shape().limbs);
        if (!extension_base) base.front() = 3;
        engine.write(PowerBase, base);
        engine.write(Current, saved.residue);
        const int requested = opts.execution.ntt.window;
        engine.begin_guard();
        const unsigned ext_w = extension_base
            ? engine.prepare_odd_powers(opts.execution.ntt.pm1_extension_window_bits)
            : 0u;
        const unsigned window = ext_w >= 2 ? ext_w
            : engine.prepare_powers(requested < 0 ? ecm_mersenne_ntt::pm1_max_graph_bits : unsigned(requested));
        engine.check_guard();
        if (ready) ready("pm1_stage1_ntt: backend=opencl type=" + std::to_string(engine.shape().type) +
            " length=" + std::to_string(engine.shape().length) + " bpw=" + std::to_string(engine.shape().digit_bits) +
            (ext_w >= 2 ? " ext_window=" : " power_window=") + std::to_string(window));
        engine.begin_guard();
        const auto on_read = [&](unsigned slot) {
            if (slot == Current) {
                engine.check_guard();
                engine.begin_guard();
            }
            return engine.read(slot);
        };
        if (ext_w >= 2) {
            replay_windowed(exponent, saved, verified, ext_w,
                [&](unsigned m) { engine.square_n(m); },
                [&](unsigned idx) { engine.multiply_odd_power(idx); },
                [&](unsigned out, unsigned in) { engine.copy(out, in); },
                [&](unsigned out, unsigned a, unsigned b) { engine.multiply(out, a, b); },
                on_read,
                [&](const std::vector<uint32_t>& residue) { engine.write(Current, residue); });
        } else {
            replay(exponent, saved, verified, window,
                [&](unsigned pattern, unsigned width, ecm_mersenne_ntt::Pm1Boundary) { engine.step(pattern, width); },
                [&](unsigned out, unsigned in) { engine.copy(out, in); },
                [&](unsigned out, unsigned a, unsigned b) { engine.multiply(out, a, b); },
                on_read,
                [&](const std::vector<uint32_t>& residue) { engine.write(Current, residue); });
        }
    };
    try {
        run(plan);
    } catch (const PrpllRejected&) {
        if (plan.type != 74) throw;
        ++saved.errors;
        std::cerr << "OpenCL P-1 PRPLL74 guard at verified k=" << saved.k << "; retrying with type71\n";
        plan.type = 71;
        plan.length = 0;
        plan.digit_bits = opts.execution.ntt.bpw;
        plan.prpll_fft.clear();
        plan.prpll_uses.clear();
        run(plan);
    }
    return saved;
}

ecm_mersenne_ntt::Pm1BatchPlan select_opencl_pm1_batch(const ecm_stage1::Stage1Options& opts,
        const std::vector<unsigned>& exponents, uint64_t b1, bool select_type) {
    if (exponents.empty()) throw std::invalid_argument("OpenCL P-1 queue prefix is empty");
    auto options = opts;
    auto& ntt = options.execution.ntt;
    ntt.opencl_pm1_auto = select_type;
    Runtime runtime(ntt_runtime_options(options));
    const auto p = exponents.front();
    const auto select = [&](unsigned batch) {
        return select_ntt_plan(runtime, options, p, batch, NttChain::Pm1, 0, double(b1));
    };
    auto selected = select(1);
    ntt.type_pm1 = selected.type;
    ntt.opencl_pm1_auto = false;
    const auto permits = [selected, bpw = ntt.bpw](unsigned p) {
        auto candidate = selected;
        candidate.exponent = p;
        candidate.digit_bits = bpw;
        try {
            return mersenne_shape(candidate).length == selected.length;
        } catch (const std::invalid_argument&) {
            return false;
        }
    };
    const auto first_unmatched = std::find_if_not(exponents.begin(), exponents.end(), permits);
    const auto available = unsigned(first_unmatched - exponents.begin());
    auto shape_options = options;
    shape_options.execution.ntt.length = selected.length;
    std::string selection;
    const auto batch = select_ntt_batch(runtime, shape_options, p, available, NttChain::Pm1, 0, double(b1), &selection);
    auto result = ecm_mersenne_ntt::Pm1BatchPlan{batch, available, ntt, permits, std::move(selection)};
    if (batch > 1) selected = select_ntt_plan(runtime, shape_options, p, batch, NttChain::Pm1, 0, double(b1));
    result.ntt.length = selected.length;
    result.ntt.tile = selected.transform.tile_bits;
    result.ntt.opencl_layout = ecm_stage1::Stage1NttOptions::OpenClLayout{
        unsigned(selected.transform.work_group), selected.transform.split_multiply, selected.transform.radix4,
        selected.fused_pack, selected.fused_carry, selected.fused_product};
    result.ntt.prpll_fft = selected.prpll_fft;
    result.ntt.mixed_layout = selected.radix5_pfa ? ecm_stage1::Stage1NttOptions::MixedLayout::Pfa
                                                : ecm_stage1::Stage1NttOptions::MixedLayout::Twiddle;
    return result;
}

} // namespace ecm_opencl_stage1
