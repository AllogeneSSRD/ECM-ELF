// SPDX-License-Identifier: GPL-3.0-only
#include "point_prpll.h"

#include "opencl/ntt/native.h"
#include "opencl/ntt/prpll.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <type_traits>

namespace ecm_opencl_stage1 {
namespace {
using namespace ecm_opencl::ntt;

enum Register { X, Y, Z, A, B, C, Cross, E, F, G, H, T, Sum, register_count };
constexpr unsigned index_bits = 20;
constexpr size_t work_group = 64;

void check(cl_int result, const char* action) {
    if (result != CL_SUCCESS)
        throw std::runtime_error(std::string(action) + ": OpenCL error " + std::to_string(result));
}

struct KernelRelease {
    void operator()(cl_kernel kernel) const { clReleaseKernel(kernel); }
};
using Kernel = std::unique_ptr<std::remove_pointer_t<cl_kernel>, KernelRelease>;

struct Slot {
    Buffer storage;
    NativePrpllWordsHandle words;
    std::shared_ptr<PrpllPrepared> spectrum;
};

std::vector<Word> make_layout(unsigned p, unsigned length, const NativePrpllLayout& native) {
    // Invert the pack kernel's logical_pair mapping to find the physically
    // adjacent carry sources in both binary and Good–Thomas layouts.
    const unsigned plane_height = native.height / native.pfa;
    const unsigned plane = native.width * plane_height;
    unsigned inverse = 1;
    while (native.pfa > 1 && inverse < native.pfa && plane * inverse % native.pfa != 1) ++inverse;
    if (native.pfa > 1 && inverse == native.pfa)
        throw std::invalid_argument("invalid OpenCL PRPLL point layout radix");
    std::vector<unsigned> pair_index(length / 2);
    for (unsigned row = 0; row < native.height; ++row) {
        for (unsigned x = 0; x < native.width; ++x) {
            const unsigned base = x * plane_height + row % plane_height;
            const unsigned block = (row % native.pfa + native.pfa - base % native.pfa) * inverse % native.pfa;
            pair_index[base + plane * block] = row * native.width + x;
        }
    }
    const auto physical = [&](unsigned i) { return 2 * pair_index[i / 2] + i % 2; };
    const auto start = [&](unsigned i) { return unsigned((Word(i) * p + length - 1) / length); };
    const auto width_at = [&](unsigned i) { return start(i + 1) - start(i); };
    std::vector<Word> layout(length);
    for (unsigned i = 0; i < length; ++i) {
        const unsigned prior = i ? i - 1 : length - 1;
        layout[physical(i)] = physical(prior) | (width_at(i) << index_bits) |
            (width_at(prior) << (index_bits + 6));
    }
    return layout;
}
} // namespace

struct PrpllEdwardsPoint::State {
    Runtime& runtime;
    PrpllPlan& plan;
    unsigned length;
    unsigned limbs;
    unsigned double_group;
    std::vector<int16_t> columns;
    std::array<Slot, register_count> registers;
    std::array<Slot, 3> verified;
    std::vector<std::array<Slot,4>> dictionary;
    std::shared_ptr<PrpllEdwardsScratch> double_scratch;
    std::shared_ptr<PrpllEdwardsScratch> product_scratch;
    Buffer layout;
    Kernel sum, doubling, addition;

    State(Runtime& device, PrpllPlan& field, const MersenneShape& shape, unsigned entries,
          const std::vector<int16_t>& digits, unsigned group)
        : runtime(device), plan(field), length(shape.length), limbs(shape.limbs), double_group(group), columns(digits),
          dictionary(entries), layout(runtime.allocate(length)) {
        const auto geometry = make_layout(shape.exponent, length, plan.word_layout());
        runtime.upload(layout, geometry.data(), geometry.size());
        for (auto& slot : registers) slot = allocate();
        const auto path = std::filesystem::u8path(NativeAccess::resource_root(runtime)) / "point_prpll.cl";
        std::ifstream input(path, std::ios::binary);
        if (!input) throw std::runtime_error("cannot read OpenCL PRPLL point source " + path.string());
        const std::string source{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
        struct ProgramRelease { void operator()(cl_program p) const { clReleaseProgram(p); } };
        const std::unique_ptr<std::remove_pointer_t<cl_program>, ProgramRelease> program(
            NativeAccess::program(runtime, source, "-cl-std=CL1.2"));
        const auto kernel = [&](const char* name) {
            cl_int result = CL_SUCCESS;
            Kernel created(clCreateKernel(program.get(), name, &result));
            check(result, "create OpenCL PRPLL point kernel");
            return created;
        };
        sum = kernel("ecm_prpll_coordinate_add");
        doubling = kernel("ecm_prpll_double_sums");
        addition = kernel("ecm_prpll_add_sums");
    }

    Slot allocate() {
        auto storage = runtime.allocate(length);
        auto words = plan.bind_words(storage);
        return {std::move(storage), std::move(words), {}};
    }

    MersenneView canonical(const Buffer& slab, unsigned slot) const {
        return {slab, size_t(slot) * limbs, limbs};
    }

    void load_dictionary(const Buffer& slab) {
        for (int digit : columns) {
            if (!digit) continue;
            const unsigned index = unsigned(digit < 0 ? -digit : digit) / 2;
            auto& entry = dictionary[index];
            if (entry.front().words) continue;
            for (unsigned i = 0; i < entry.size(); ++i) {
                entry[i] = allocate();
                plan.pack_words(*entry[i].words, canonical(slab, 3 + 4 * index + i));
            }
        }
        try {
            for (auto& entry : dictionary) {
                if (!entry.front().words) continue;
                for (auto& slot : entry) slot.spectrum = plan.prepare_words(*slot.words);
            }
        } catch (const BudgetError&) {
            runtime.finish();
            for (auto& entry : dictionary)
                for (auto& slot : entry) slot.spectrum.reset();
        }
    }

    template<class... Args>
    void launch(const Kernel& kernel, const Args&... args) {
        cl_uint index = 0;
        (check(clSetKernelArg(kernel.get(), index++, sizeof(args), &args), "bind OpenCL PRPLL point arguments"), ...);
        const size_t global = length;
        check(clEnqueueNDRangeKernel(NativeAccess::queue(runtime), kernel.get(), 1, nullptr, &global,
                                    &work_group, 0, nullptr, nullptr), "launch OpenCL PRPLL point kernel");
    }

    cl_mem memory(Register slot) const { return NativeAccess::memory(registers[slot].storage); }
    NativePrpllWords& words(Register slot) const { return *registers[slot].words; }
    void multiply_fixed(Register out, Register operand, Slot& fixed) {
        if (fixed.spectrum) plan.multiply_prepared_words(words(out), words(operand), *fixed.spectrum);
        else plan.multiply_words(words(out), words(operand), *fixed.words);
    }

    void products(bool extended) {
        auto* scratch = product_scratch ? product_scratch.get() : extended ? nullptr : double_scratch.get();
        if (scratch) {
            plan.edwards_products(*scratch, {&words(X), &words(Y), &words(Z), extended ? &words(T) : nullptr},
                                   {&words(E), &words(F), &words(G), &words(H)});
            return;
        }
        plan.multiply_words(words(X), words(E), words(F));
        plan.multiply_words(words(Y), words(G), words(H));
        plan.multiply_words(words(Z), words(F), words(G));
        if (extended) plan.multiply_words(words(T), words(E), words(H));
    }

    void step(int digit, unsigned doubles) {
        const auto map = NativeAccess::memory(layout);
        if (double_scratch) {
            plan.edwards_double_words(*double_scratch, words(X), words(Y), words(Z), digit ? &words(T) : nullptr,
                                     doubles);
        } else {
            if (product_scratch && PrpllPlan::batches_edwards_middle(*product_scratch)) {
                plan.edwards_quadratics(*product_scratch, {&words(A), &words(B), &words(C), &words(Cross)},
                                         {&words(X), &words(Y), &words(Z)});
            } else {
                plan.square_words(words(A), words(X));
                plan.square_words(words(B), words(Y));
                plan.square_words(words(C), words(Z));
                plan.multiply_words(words(Cross), words(X), words(Y));
            }
            launch(doubling, memory(E), memory(F), memory(G), memory(H),
                   memory(A), memory(B), memory(C), memory(Cross), map);
            products(digit != 0);
        }
        if (!digit) return;

        const cl_int sign = digit < 0 ? -1 : 1;
        auto& entry = dictionary[unsigned(digit < 0 ? -digit : digit) / 2];
        launch(sum, memory(Sum), memory(X), memory(Y), map, sign);
        multiply_fixed(A, X, entry[0]);
        multiply_fixed(B, Y, entry[1]);
        multiply_fixed(C, T, entry[2]);
        multiply_fixed(Cross, Sum, entry[3]);
        launch(addition, memory(E), memory(F), memory(G), memory(H),
               memory(A), memory(B), memory(C), memory(Cross), memory(Z), map, sign);
        products(false);
    }
};

PrpllEdwardsPoint::PrpllEdwardsPoint(std::unique_ptr<State> state) : state_(std::move(state)) {}
PrpllEdwardsPoint::~PrpllEdwardsPoint() = default;

std::unique_ptr<PrpllEdwardsPoint> PrpllEdwardsPoint::create(Runtime& runtime, MersennePlan& field,
        const Buffer& canonical, unsigned entries, const std::vector<int16_t>& columns, unsigned double_group) {
    const auto& shape = field.shape();
    auto* plan = field.prpll_plan();
    if (!plan || (shape.type != 71 && shape.type != 74) || shape.length > (1u << index_bits) ||
        runtime.device().max_work_group < work_group) return {};
    auto state = std::make_unique<State>(runtime, *plan, shape, entries, columns, double_group);
    if (shape.type == 74) {
        for (auto& slot : state->verified) slot = state->allocate();
        try {
            state->product_scratch = plan->prepare_edwards_products();
        } catch (const BudgetError&) {
            // Individual native products need less scratch memory.
        }
    }
    state->load_dictionary(canonical);
    if (double_group) {
        try {
            state->double_scratch = plan->prepare_edwards_double();
        } catch (const BudgetError&) {
            // The native word path also works without the extra spectra for doubling.
        }
    }
    auto point = std::unique_ptr<PrpllEdwardsPoint>(new PrpllEdwardsPoint(std::move(state)));
    point->restore(canonical);
    return point;
}

void PrpllEdwardsPoint::restore(const Buffer& canonical) {
    auto& p = *state_;
    for (auto slot : {X, Y, Z}) p.plan.pack_words(p.words(slot), p.canonical(canonical, slot));
}

void PrpllEdwardsPoint::export_point(const Buffer& canonical) {
    auto& p = *state_;
    for (auto slot : {X, Y, Z}) p.plan.unpack_words(p.canonical(canonical, slot), p.words(slot));
}

void PrpllEdwardsPoint::save_verified_point() {
    auto& p = *state_;
    const auto queue = NativeAccess::queue(p.runtime);
    for (auto slot : {X, Y, Z})
        check(clEnqueueCopyBuffer(queue, p.memory(slot), NativeAccess::memory(p.verified[slot].storage),
                                  0, 0, p.length * sizeof(Word), 0, nullptr, nullptr),
              "save verified OpenCL PRPLL coordinates");
}

void PrpllEdwardsPoint::export_verified_point(const Buffer& canonical) {
    auto& p = *state_;
    for (auto slot : {X, Y, Z})
        p.plan.unpack_words(p.canonical(canonical, slot), *p.verified[slot].words);
}

void PrpllEdwardsPoint::submit(unsigned first, unsigned count) {
    auto& p = *state_;
    if (first > p.columns.size() || count > p.columns.size() - first)
        throw std::out_of_range("OpenCL PRPLL point scalar slice");
    const size_t end = size_t(first) + count;
    for (size_t cursor = first; cursor < end;) {
        size_t last = cursor;
        if (p.double_scratch) {
            const size_t group_end = std::min(end, cursor + p.double_group);
            while (last + 1 < group_end && p.columns[last] == 0) ++last;
        }
        p.step(p.columns[last], unsigned(last - cursor + 1));
        cursor = last + 1;
    }
}

bool PrpllEdwardsPoint::fuses_doubling() const { return bool(state_->double_scratch); }
bool PrpllEdwardsPoint::reuses_edwards_products() const { return state_->product_scratch || state_->double_scratch; }
bool PrpllEdwardsPoint::batches_middle() const {
    const auto& work = state_->product_scratch ? state_->product_scratch : state_->double_scratch;
    return work && PrpllPlan::batches_edwards_middle(*work);
}
bool PrpllEdwardsPoint::batches_width() const {
    const auto& work = state_->product_scratch ? state_->product_scratch : state_->double_scratch;
    return work && PrpllPlan::batches_edwards_width(*work);
}
bool PrpllEdwardsPoint::batches_tail() const {
    const auto& work = state_->product_scratch ? state_->product_scratch : state_->double_scratch;
    return work && PrpllPlan::batches_edwards_tail(*work);
}
bool PrpllEdwardsPoint::batches_carry() const {
    const auto& work = state_->product_scratch ? state_->product_scratch : state_->double_scratch;
    return work && PrpllPlan::batches_edwards_carry(*work);
}

} // namespace ecm_opencl_stage1
