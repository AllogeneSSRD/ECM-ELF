// SPDX-License-Identifier: GPL-3.0-only
#include "prpll.h"
#include "native.h"
#include "prpll_vendor.h"
#include "ecm/stage1/prpll_length.h"
#include <filesystem>
#include <fstream>
#include <iterator>
#include <type_traits>
#include <utility>

namespace ecm_opencl::ntt {
namespace {

constexpr unsigned block_digits = 128;
constexpr unsigned pack_tile = 16;
constexpr std::size_t work_group = 64;

void check(cl_int status, const char* operation) {
    if (status != CL_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": OpenCL error " + std::to_string(status));
}

template<class T> void arg(cl_kernel kernel, cl_uint index, const T& value) {
    check(clSetKernelArg(kernel, index, sizeof(value), &value), "set OpenCL PRPLL kernel argument");
}

struct KernelDeleter {
    void operator()(cl_kernel kernel) const { clReleaseKernel(kernel); }
};
using Kernel = std::unique_ptr<std::remove_pointer_t<cl_kernel>, KernelDeleter>;

Kernel load_kernel(cl_program program, const char* name) {
    cl_int status = 0;
    Kernel kernel(clCreateKernel(program, name, &status));
    check(status, name);
    return kernel;
}

std::string load_source(const Runtime& runtime) {
    const auto directory = std::filesystem::path(NativeAccess::resource_root(runtime));
    const auto read = [&](const char* name) {
        const auto path = directory / name;
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("cannot read OpenCL PRPLL resource: " + path.string());
        return std::string(std::istreambuf_iterator<char>(file), {});
    };
    return read("goldilocks.clh") + "\n#line 1 \"prpll_stage1.cl\"\n" + read("prpll_stage1.cl");
}

} // namespace

std::vector<MersenneShape> prpll_shapes(const MersenneOptions& options) {
    using namespace ecm_stage1;
    const auto p = options.exponent;
    if (!edwards_prpll_width_supported(options.type, p, options.length, options.digit_bits))
        throw std::invalid_argument("exponent requires a different PRPLL length or digit width");

    const auto accepted = [&](const std::string& fft) -> MersenneShape {
        const auto config = native_prpll_shape(fft);
        if (config.type != options.type || p > config.maximum ||
            (options.length && config.length != options.length) ||
            !edwards_prpll_width_supported(options.type, p, config.length, options.digit_bits))
            return {};
        MersenneShape shape;
        shape.exponent = p;
        shape.length = shape.digits = config.length;
        shape.digit_bits = (p + config.length - 1) / config.length;
        shape.type = config.type;
        shape.limbs = (p + 31) / 32;
        shape.prpll_fft = fft;
        return shape;
    };
    if (!options.prpll_fft.empty()) {
        if (auto shape = accepted(options.prpll_fft); shape.length) return {std::move(shape)};
        throw std::invalid_argument("explicit OpenCL PRPLL FFT shape does not fit the exponent");
    }
    std::vector<MersenneShape> shapes;
    const auto add = [&](unsigned width, unsigned middle, unsigned height, unsigned variant) {
        const std::string fft = (options.type == 71 ? "1:" : "4:") +
                               std::to_string(width) + ":" + std::to_string(middle) + ":" +
                               std::to_string(height) + ":" + std::to_string(variant);
        if (auto shape = accepted(fft); shape.length) shapes.push_back(std::move(shape));
    };
    for (unsigned units : {1, 2, 3, 4, 6, 7, 8}) {
        add(256, units, 256, 202);
        if (units % 2 == 0) {
            add(512, units / 2, 256, 202);
            add(256, units / 2, 512, 202);
        } else if (units > 1) {
            add(256, units, 256, 101);
        }
    }
    if (shapes.empty()) throw std::invalid_argument("no OpenCL PRPLL FFT shape fits the exponent");
    // Preserve the production default and compare additional vendor variants
    // when the caller scans all recipes. Each has its own numerical limit.
    for (unsigned units : {1, 2, 4, 8}) {
        add(256, units, 256, 101);
        add(256, units, 256, 212);
    }
    return shapes;
}

MersenneShape prpll_shape(const MersenneOptions& options) {
    return prpll_shapes(options).front();
}

struct PrpllState {
    Runtime runtime;
    MersenneShape shape;
    std::size_t max_batch;
    cl_command_queue queue;
    cl_uint blocks;
    std::size_t pack_threads = 0;
    Buffer summary;
    std::shared_ptr<void> vendor_allocation;
    NativePrpllHandle vendor;
    Kernel pack_summary, resolve, pack, unpack_summary, unpack;

    PrpllState(Runtime& source, const MersenneOptions& options, const MersenneShape& selected)
        : runtime(source), shape(selected), max_batch(options.batch), queue(NativeAccess::queue(runtime)),
          blocks((shape.length + block_digits - 1) / block_digits), summary(runtime.allocate(blocks)) {
        // Four resident integer buffers and three transform buffers are
        // mandatory. Check their minimum size before initializing PRPLL.
        const auto memory = runtime.memory();
        if (std::size_t(shape.length) * 7 * sizeof(Word) > memory.budget_bytes - memory.live_bytes)
            throw std::runtime_error("OpenCL PRPLL device buffers exceed the owned payload budget");
        vendor = native_prpll_create(NativeAccess::context(runtime), NativeAccess::device(runtime),
                                     queue, shape.exponent, shape.prpll_fft, options.prpll_uses);
        vendor_allocation = NativeAccess::reserve(runtime, native_prpll_bytes(*vendor));
        const auto layout = native_prpll_layout(*vendor);
        if (layout.width % pack_tile || layout.height % pack_tile ||
            std::size_t(layout.width) * layout.height * 2 != shape.length)
            throw std::runtime_error("invalid native OpenCL PRPLL transposition geometry");
        pack_threads = std::size_t(layout.width / pack_tile) * (layout.height / pack_tile) * work_group;
        unsigned inverse = 1;
        if (layout.pfa > 1) {
            const auto plane = shape.length / (2 * layout.pfa);
            while (inverse < layout.pfa && plane * inverse % layout.pfa != 1) ++inverse;
            if (inverse == layout.pfa) throw std::runtime_error("invalid native OpenCL PRPLL PFA geometry");
        }

        struct ProgramDeleter {
            void operator()(cl_program program) const { clReleaseProgram(program); }
        };
        const auto flags = "-cl-std=CL1.2 -DPRPLL_EXPONENT=" + std::to_string(shape.exponent) +
                           "u -DPRPLL_LENGTH=" + std::to_string(shape.length) +
                           "u -DPRPLL_WIDTH=" + std::to_string(layout.width) +
                           "u -DPRPLL_HEIGHT=" + std::to_string(layout.height) +
                           "u -DPRPLL_RADIX=" + std::to_string(layout.pfa) +
                           "u -DPRPLL_PFA_LINV=" + std::to_string(inverse) + "u";
        const std::unique_ptr<std::remove_pointer_t<cl_program>, ProgramDeleter> program(
            NativeAccess::program(runtime, load_source(runtime), flags));
        pack_summary = load_kernel(program.get(), "prpll_pack_summary");
        resolve = load_kernel(program.get(), "prpll_resolve");
        pack = load_kernel(program.get(), "prpll_pack");
        unpack_summary = load_kernel(program.get(), "prpll_unpack_summary");
        unpack = load_kernel(program.get(), "prpll_unpack");

        const auto sums = NativeAccess::memory(summary);
        const auto digits = static_cast<cl_mem>(native_prpll_digits(*vendor));
        arg(pack_summary.get(), 0, sums);
        arg(resolve.get(), 0, sums);
        arg(pack.get(), 0, sums);
        arg(pack.get(), 2, static_cast<cl_mem>(native_prpll_operand(*vendor, true)));
        arg(unpack_summary.get(), 0, sums);
        arg(unpack_summary.get(), 1, digits);
        arg(unpack.get(), 2, sums);
        arg(unpack.get(), 3, digits);
    }

    void launch(const Kernel& kernel, std::size_t count, std::size_t operands = 1) {
        const std::size_t global[] = {((count + work_group - 1) / work_group) * work_group, operands};
        const std::size_t local[] = {work_group, 1};
        check(clEnqueueNDRangeKernel(queue, kernel.get(), 2, nullptr, global, local, 0, nullptr, nullptr),
              "enqueue OpenCL PRPLL digit conversion");
    }

    void load(const MersenneView& a, const MersenneView* right, std::size_t lane, cl_mem left = nullptr) {
        const auto& b = right ? *right : a;
        const auto mem_a = NativeAccess::memory(a.buffer);
        const auto mem_b = NativeAccess::memory(b.buffer);
        const auto offset_a = cl_ulong(a.offset + lane * a.stride);
        const auto offset_b = cl_ulong(b.offset + lane * b.stride);
        const std::size_t operands = right ? 2 : 1;
        arg(pack_summary.get(), 1, mem_a);
        arg(pack_summary.get(), 2, offset_a);
        arg(pack_summary.get(), 3, mem_b);
        arg(pack_summary.get(), 4, offset_b);
        launch(pack_summary, blocks, operands);
        launch(resolve, work_group, operands);
        arg(pack.get(), 1, left ? left : static_cast<cl_mem>(native_prpll_operand(*vendor, false)));
        arg(pack.get(), 3, mem_a);
        arg(pack.get(), 4, offset_a);
        arg(pack.get(), 5, mem_b);
        arg(pack.get(), 6, offset_b);
        launch(pack, pack_threads, operands);
    }

    void validate_batch(std::size_t batch) const {
        if (!batch || batch > max_batch) throw std::invalid_argument("invalid OpenCL PRPLL batch");
    }

    void store(const MersenneView& out, std::size_t lane) {
        launch(unpack_summary, blocks);
        launch(resolve, work_group);
        arg(unpack.get(), 1, cl_ulong(out.offset + lane * out.stride));
        launch(unpack, shape.limbs);
    }

    template<class Operation>
    void execute(MersenneView out, const MersenneView& a, const MersenneView* b,
                 std::size_t batch, Operation operation) {
        validate_batch(batch);
        arg(unpack.get(), 0, NativeAccess::memory(out.buffer));
        for (std::size_t lane = 0; lane < batch; ++lane) {
            load(a, b, lane);
            operation(*vendor, lane);
            store(out, lane);
        }
    }
};

struct PrpllPrepared {
    std::shared_ptr<PrpllState> owner;
    std::shared_ptr<void> allocation;
    std::vector<NativePrpllSpectrumHandle> spectra;
};

struct PrpllEdwardsScratch {
    std::shared_ptr<PrpllState> owner;
    std::shared_ptr<void> allocation;
    NativePrpllEdwardsScratchHandle scratch;
};

namespace {
std::shared_ptr<void> reserve_spectral_payload(const PrpllState& state, std::size_t count) {
    const auto bytes = native_prpll_spectrum_bytes(*state.vendor);
    const auto memory = state.runtime.memory();
    if (bytes > state.runtime.device().max_allocation_bytes ||
        bytes > (memory.budget_bytes - memory.live_bytes) / count)
        throw BudgetError("OpenCL PRPLL spectra exceed the device budget");
    return NativeAccess::reserve(state.runtime, bytes * count);
}

std::shared_ptr<PrpllPrepared> reserve_spectra(const std::shared_ptr<PrpllState>& state, std::size_t batch) {
    state->validate_batch(batch);
    auto prepared = std::make_shared<PrpllPrepared>();
    prepared->owner = state;
    prepared->allocation = reserve_spectral_payload(*state, batch);
    prepared->spectra.reserve(batch);
    return prepared;
}
} // namespace

PrpllPlan::PrpllPlan(Runtime& runtime, const MersenneOptions& options, const MersenneShape& shape)
    : state_(std::make_shared<PrpllState>(runtime, options, shape)) {}
PrpllPlan::~PrpllPlan() = default;
void PrpllPlan::multiply(MersenneView out, MersenneView a, MersenneView b, std::size_t batch) {
    state_->execute(out, a, &b, batch, [](NativePrpll& plan, std::size_t) {
        native_prpll_product(plan, nullptr);
    });
}
void PrpllPlan::multiply(MersenneView out, MersenneView a, const PrpllPrepared& b, std::size_t batch) {
    if (b.owner != state_ || b.spectra.size() != batch)
        throw std::invalid_argument("OpenCL PRPLL prepared spectrum belongs to another plan or batch");
    state_->execute(out, a, nullptr, batch, [&](NativePrpll& plan, std::size_t lane) {
        native_prpll_product(plan, b.spectra[lane].get());
    });
}
std::shared_ptr<PrpllPrepared> PrpllPlan::prepare(MersenneView source, std::size_t batch) {
    auto& state = *state_;
    auto prepared = reserve_spectra(state_, batch);
    try {
        for (std::size_t lane = 0; lane < batch; ++lane) {
            state.load(source, nullptr, lane);
            prepared->spectra.push_back(native_prpll_prepare(*state.vendor));
        }
    } catch (const std::bad_alloc&) {
        throw BudgetError("OpenCL PRPLL spectrum allocation failed");
    }
    return prepared;
}
void PrpllPlan::square(MersenneView out, MersenneView a, std::size_t batch) {
    square_repeat(out, a, batch, 1);
}
void PrpllPlan::square_repeat(MersenneView out, MersenneView a, std::size_t batch, unsigned count) {
    if (!count) throw std::invalid_argument("OpenCL PRPLL square count must be positive");
    state_->execute(out, a, nullptr, batch, [&](NativePrpll& plan, std::size_t) {
        native_prpll_square_repeat(plan, count);
    });
}
void PrpllPlan::begin_guard() { native_prpll_begin_guard(*state_->vendor); }
void PrpllPlan::check_guard() { native_prpll_check_guard(*state_->vendor); }

NativePrpllLayout PrpllPlan::word_layout() const { return native_prpll_layout(*state_->vendor); }

NativePrpllWordsHandle PrpllPlan::bind_words(const Buffer& buffer) {
    NativeAccess::span(state_->runtime, buffer, state_->shape.length, 0);
    return native_prpll_bind_words(*state_->vendor, NativeAccess::memory(buffer), std::make_shared<Buffer>(buffer));
}

void PrpllPlan::pack_words(NativePrpllWords& out, MersenneView source) {
    NativeAccess::span(state_->runtime, source.buffer, state_->shape.limbs, source.offset);
    const auto memory = static_cast<cl_mem>(native_prpll_word_memory(*state_->vendor, out));
    if (memory == NativeAccess::memory(source.buffer))
        throw std::invalid_argument("OpenCL PRPLL packing requires distinct buffers");
    state_->load(source, nullptr, 0, memory);
}

void PrpllPlan::unpack_words(MersenneView out, NativePrpllWords& source) {
    NativeAccess::span(state_->runtime, out.buffer, state_->shape.limbs, out.offset);
    native_prpll_decode_words(*state_->vendor, source);
    arg(state_->unpack.get(), 0, NativeAccess::memory(out.buffer));
    state_->store(out, 0);
}

void PrpllPlan::square_words(NativePrpllWords& out, NativePrpllWords& a) {
    native_prpll_square_words(*state_->vendor, out, a);
}

void PrpllPlan::multiply_words(NativePrpllWords& out, NativePrpllWords& a, NativePrpllWords& b) {
    native_prpll_multiply_words(*state_->vendor, out, a, b);
}

std::shared_ptr<PrpllPrepared> PrpllPlan::prepare_words(NativePrpllWords& source) {
    auto prepared = reserve_spectra(state_, 1);
    try {
        prepared->spectra.push_back(native_prpll_prepare_words(*state_->vendor, source));
    } catch (const std::bad_alloc&) {
        throw BudgetError("OpenCL PRPLL spectrum allocation failed");
    }
    return prepared;
}

void PrpllPlan::multiply_prepared_words(NativePrpllWords& out, NativePrpllWords& a, const PrpllPrepared& b) {
    if (b.owner != state_ || b.spectra.size() != 1)
        throw std::invalid_argument("OpenCL PRPLL prepared spectrum belongs to another plan or batch");
    native_prpll_multiply_prepared_words(*state_->vendor, out, a, *b.spectra.front());
}

std::shared_ptr<PrpllEdwardsScratch> PrpllPlan::prepare_edwards_double() {
    auto& vendor = *state_->vendor;
    if (!native_prpll_supports_edwards_double(vendor)) return {};
    try {
        auto work = std::make_shared<PrpllEdwardsScratch>();
        work->owner = state_;
        work->allocation = reserve_spectral_payload(*state_, native_prpll_edwards_spectrum_count);
        work->scratch = native_prpll_prepare_edwards_double(vendor);
        return work->scratch ? work : nullptr;
    } catch (const std::bad_alloc&) {
        throw BudgetError("OpenCL PRPLL Edwards scratch allocation failed");
    }
}

std::shared_ptr<PrpllEdwardsScratch> PrpllPlan::prepare_edwards_products() {
    auto& vendor = *state_->vendor;
    if (!native_prpll_supports_edwards_products(vendor)) return {};
    for (bool batch_middle : {true, false}) {
        if (batch_middle && !native_prpll_supports_batched_middle(vendor)) continue;
        try {
            auto work = std::make_shared<PrpllEdwardsScratch>();
            work->owner = state_;
            work->allocation = reserve_spectral_payload(*state_, native_prpll_edwards_product_count *
                                                                    (batch_middle ? 2 : 1));
            work->scratch = native_prpll_prepare_edwards_products(vendor, batch_middle);
            if (work->scratch) return work;
        } catch (const BudgetError&) {
            if (!batch_middle) throw;
        } catch (const std::bad_alloc&) {
            if (!batch_middle) throw BudgetError("OpenCL PRPLL Edwards product scratch allocation failed");
        }
    }
    return {};
}

bool PrpllPlan::batches_edwards_middle(const PrpllEdwardsScratch& work) {
    return native_prpll_uses_batched_middle(*work.scratch);
}

bool PrpllPlan::batches_edwards_width(const PrpllEdwardsScratch& work) {
    return native_prpll_uses_batched_width(*work.scratch);
}

bool PrpllPlan::batches_edwards_tail(const PrpllEdwardsScratch& work) {
    return native_prpll_uses_batched_tail(*work.scratch);
}

bool PrpllPlan::batches_edwards_carry(const PrpllEdwardsScratch& work) {
    return native_prpll_uses_batched_carry(*work.scratch);
}

void PrpllPlan::edwards_products(PrpllEdwardsScratch& work, const NativePrpllCoordinates& outputs,
                                 const NativePrpllCoordinates& terms) {
    if (work.owner != state_) throw std::invalid_argument("foreign OpenCL PRPLL Edwards work");
    native_prpll_edwards_products(*state_->vendor, *work.scratch, outputs, terms);
}

void PrpllPlan::edwards_quadratics(PrpllEdwardsScratch& work, const NativePrpllCoordinates& outputs,
                                   const std::array<NativePrpllWords*, 3>& coordinates) {
    if (work.owner != state_) throw std::invalid_argument("foreign OpenCL PRPLL Edwards work");
    native_prpll_edwards_quadratics(*state_->vendor, *work.scratch, outputs, coordinates);
}

void PrpllPlan::edwards_double_words(PrpllEdwardsScratch& work, NativePrpllWords& x, NativePrpllWords& y,
                                    NativePrpllWords& z, NativePrpllWords* t, unsigned rounds) {
    if (work.owner != state_)
        throw std::invalid_argument("OpenCL PRPLL Edwards scratch belongs to another plan");
    native_prpll_edwards_double_words(*state_->vendor, *work.scratch, x, y, z, t, rounds);
}

} // namespace ecm_opencl::ntt
