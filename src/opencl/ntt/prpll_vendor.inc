// SPDX-License-Identifier: GPL-3.0-only
// Included by PRPLL's Gpu.cpp so it can reuse the native OpenCL multiplication
// and transposed word buffers with the Stage1 queue.
#include "prpll_vendor.h"

namespace ecm_opencl::ntt {

namespace {
cl_context retain_context(cl_context context) {
    CHECK1(clRetainContext(context));
    return context;
}
}

struct NativePrpllSpectrum {
    const NativePrpll* owner;
    ::Buffer<double> words;

    NativePrpllSpectrum(const NativePrpll* plan, TimeInfo* time, Queue* queue, std::size_t size)
        : owner(plan), words(time, queue, size) {}
};

struct NativePrpllWords {
    const NativePrpll* owner;
    std::shared_ptr<void> lease;
    ::Buffer<Word> words;

    NativePrpllWords(const NativePrpll* plan, TimeInfo* time, Queue* queue, std::size_t size,
                     cl_mem retained, std::shared_ptr<void> account) noexcept
        : owner(plan), lease(std::move(account)), words(time, queue, size, retained) {}
};

struct NativePrpllEdwardsScratch {
    const NativePrpll* owner;
    std::array<NativePrpllSpectrumHandle, native_prpll_edwards_spectrum_count> spectra;
    std::array<std::unique_ptr<Kernel>, 2> tails;
    std::array<NativePrpllSpectrumHandle, native_prpll_edwards_product_count> products{};
    std::array<std::unique_ptr<Kernel>, 3> middle_in{}, middle_out{};
    std::unique_ptr<Kernel> width_in;
    std::array<std::unique_ptr<Kernel>, 3> width_out{};
    std::array<std::unique_ptr<Kernel>, 3> squares{}, multiplies{};
    std::unique_ptr<Kernel> carry_a, carry_b;
};

struct NativePrpll {
    Args args{true};
    Context context;
    TrigBufCache buffers{&context};
    Background background;
    std::unique_ptr<Gpu> gpu;
    std::unique_ptr<Kernel> decode;
    bool hybrid;
    bool deferred_guard = false;
    std::size_t bytes = 0;

    NativePrpll(cl_context ctx, cl_device_id device, cl_command_queue queue,
                unsigned exponent, const FFTConfig& fft, const std::string& uses)
        : context(device, retain_context(ctx)), hybrid(fft.shape.fft_type == FFT323161) {
        if (!uses.empty()) args.parse("-use " + uses);
        const auto prior = AllocTrac::totalAllocBytes(context.get());
        const vector<KeyVal> fixed{{"MULTI_Q", "0"}, {"L2_STRIPING", "0"}, {"STATS", "0"}};
        gpu = Gpu::make(exponent, {&context, &args, &buffers, &background}, fft, fixed, false, {});
        if (gpu->fft.WordSize != 8 || gpu->multi_q || gpu->l2_striping || gpu->zero_q || gpu->use_graphs)
            throw std::runtime_error("OpenCL PRPLL requires single-queue 64-bit words");
        // carryB normalizes the first 2*CARRY_LEN-1 digits of each group.
        // Their widths reduce its at most 96-bit incoming carry to ±1.
        // The last digit can absorb that carry and stays strictly between
        // -base and base. The unsigned decoder can propagate its sign directly.
        static_assert(10 * (2 * CARRY_LEN - 1) >= 96);
        if (exponent / fft.size() < 10)
            throw std::invalid_argument("OpenCL PRPLL requires at least 10 bits per digit");
        bytes = AllocTrac::totalAllocBytes(context.get()) - prior + gpu->hostStage.size * sizeof(Word) + sizeof(u64);
        gpu->queue.finish();
        CHECK1(clRetainCommandQueue(queue));
        gpu->queue.reset(queue);
        const auto queue_commands = args.value("ECM_STAGE1_QUEUE_COMMANDS", 0);
        if (queue_commands > 0)
            gpu->queue.setCommandLimit(std::clamp(queue_commands, 500, 3200));
        decode = std::make_unique<Kernel>("stage1Decode", &gpu->compiler,
            gpu->profile.make("stage1Decode"), &gpu->queue, "transpose.cl", "transposeOutStage1",
            gpu->hN / 64, "-DECM_PRPLL_STAGE1_DECODE=1");
    }

    void* digits() const { return gpu->bufAux.get(); }

    NativePrpllLayout layout() const {
        return {gpu->WIDTH, gpu->BIG_H, gpu->fft.isPfa() ? gpu->fft.shape.pfaRadix() : 1};
    }

    void* operand(bool right) const {
        return (right ? gpu->bufCheck : gpu->bufData).get();
    }

    std::size_t spectrum_bytes() const { return gpu->buf1.size * sizeof(double); }

    void transform_middle(::Buffer<double>& spectrum, ::Buffer<Word>& input) {
        gpu->fftP(spectrum, input);
        gpu->fftMidIn(spectrum);
        gpu->replay();
    }

    NativePrpllSpectrumHandle prepare(::Buffer<Word>& input) {
        NativePrpllSpectrumHandle rhs(new NativePrpllSpectrum(this, gpu->timeBufVect, &gpu->queue, gpu->buf1.size));
        transform_middle(rhs->words, input);
        return rhs;
    }
    NativePrpllSpectrumHandle prepare() { return prepare(gpu->bufData); }

    void start_product() {
        if (hybrid) {
            gpu->wantROE = 1;
            gpu->roePos = 0;
            gpu->mulRoePos.clear();
        }
    }

    void verify_guard() {
        if (hybrid) {
            float rejected = 0;
            gpu->bufROE.read(&rejected, 1);
            if (rejected != 0) {
                gpu->bufROE.zero(1);
                throw PrpllRejected();
            }
        }
    }

    void product(NativePrpllSpectrum* rhs) {
        if (rhs && rhs->owner != this) throw std::invalid_argument("foreign OpenCL PRPLL spectrum");
        start_product();
        if (rhs) gpu->mul(gpu->bufData, rhs->words, gpu->buf2, false);
        else gpu->modMul(gpu->bufData, gpu->bufCheck);
        (*decode)(gpu->bufAux, gpu->bufData);
        if (!deferred_guard) verify_guard();
    }

    void square_repeat(unsigned count) {
        if (hybrid) {
            for (unsigned i = 0; i < count; ++i) {
                start_product();
                gpu->square(gpu->bufData, gpu->bufData, Gpu::LEAD_NONE, Gpu::LEAD_NONE, false);
                if (!deferred_guard) verify_guard();
            }
        } else {
            gpu->squareLoop(gpu->bufData, gpu->bufData, 0, count, false);
        }
        (*decode)(gpu->bufAux, gpu->bufData);
    }

    void begin_guard() {
        if (!hybrid) return;
        if (deferred_guard) throw std::logic_error("OpenCL PRPLL guard is already active");
        deferred_guard = true;
    }

    void check_guard() {
        deferred_guard = false;
        verify_guard();
    }

    NativePrpllWordsHandle bind_words(cl_mem memory, std::shared_ptr<void> lease) {
        constexpr unsigned mem_size = 0x1102;
        constexpr unsigned mem_context = 0x1106;
        std::size_t bytes = 0;
        cl_context owner = nullptr;
        CHECK1(clGetMemObjectInfo(memory, mem_size, sizeof(bytes), &bytes, nullptr));
        CHECK1(clGetMemObjectInfo(memory, mem_context, sizeof(owner), &owner, nullptr));
        if (bytes != gpu->N * sizeof(Word) || owner != context.get())
            throw std::invalid_argument("native OpenCL PRPLL word buffer has an incompatible context or size");
        // The Stage1 runtime retains the allocation account. This additional
        // OpenCL reference belongs to the lifetime of the native word handle.
        CHECK1(clRetainMemObject(memory));
        try {
            return NativePrpllWordsHandle(new NativePrpllWords(this, gpu->timeBufVect, &gpu->queue, gpu->N,
                                                               memory, std::move(lease)));
        } catch (...) {
            clReleaseMemObject(memory);
            throw;
        }
    }

    ::Buffer<Word>& word_buffer(NativePrpllWords& slot) const {
        if (slot.owner != this) throw std::invalid_argument("foreign OpenCL PRPLL word buffer");
        return slot.words;
    }

    void square_words(NativePrpllWords& out, NativePrpllWords& a) {
        start_product();
        gpu->square(word_buffer(out), word_buffer(a), Gpu::LEAD_NONE, Gpu::LEAD_NONE, false);
        if (!deferred_guard) verify_guard();
    }

    void multiply_words(NativePrpllWords& out, NativePrpllWords& a, NativePrpllWords& b) {
        auto& dest = word_buffer(out);
        auto& left = word_buffer(a);
        start_product();
        gpu->fftP(gpu->buf1, word_buffer(b));
        gpu->fftMidIn(gpu->buf1);
        gpu->mul(dest, left, gpu->buf1, gpu->buf2, false);
        if (!deferred_guard) verify_guard();
    }

    void multiply_prepared_words(NativePrpllWords& out, NativePrpllWords& a, NativePrpllSpectrum& b) {
        if (b.owner != this) throw std::invalid_argument("foreign OpenCL PRPLL spectrum");
        start_product();
        gpu->mul(word_buffer(out), word_buffer(a), b.words, gpu->buf2, false);
        if (!deferred_guard) verify_guard();
    }

    void decode_words(NativePrpllWords& a) { (*decode)(gpu->bufAux, word_buffer(a)); }

    bool supports_edwards_products() const {
        return gpu->in_place && gpu->in_place32 <= 2 && gpu->in_place64 <= 2 &&
               !gpu->tail_single_wide && gpu->tail_single_kernel && !gpu->useLongCarry;
    }

    bool supports_edwards_double() const { return !hybrid && supports_edwards_products(); }

    bool supports_batched_middle() const {
        return hybrid && supports_edwards_products() && !gpu->msplit;
    }

    bool prepare_batched_middle(NativePrpllEdwardsScratch& work) {
        using G = Gpu;
        const auto make_middle = [&](const char* name, const char* file, G::WHICH_KERNEL_TYPE field,
                                     G::WHICH_KERNEL kind) {
            const auto defines = gpu->kernelDefines(field) + gpu->numRegisters(kind) +
                                 " -DECM_EDWARDS_BATCH_MIDDLE=1";
            return std::make_unique<Kernel>(name, &gpu->compiler, gpu->profile.make(name), &gpu->queue,
                file, name, gpu->hN / (gpu->BIG_H / gpu->SMALL_H), defines);
        };
        try {
            decltype(work.middle_in) in, out;
            if (hybrid) {
                in[0] = make_middle("fftMiddleIn", "fftmiddlein.cl", G::KFP, G::MIDIN);
                out[0] = make_middle("fftMiddleOut", "fftmiddleout.cl", G::KFP, G::MIDOUT);
            }
            in[1] = make_middle("fftMiddleInGF31", "fftmiddlein.cl", G::K31, G::MIDIN31);
            in[2] = make_middle("fftMiddleInGF61", "fftmiddlein.cl", G::K61, G::MIDIN61);
            out[1] = make_middle("fftMiddleOutGF31", "fftmiddleout.cl", G::K31, G::MIDOUT31);
            out[2] = make_middle("fftMiddleOutGF61", "fftmiddleout.cl", G::K61, G::MIDOUT61);
            for (auto* middle : {&in, &out})
                for (auto& kernel : *middle) if (kernel) kernel->startLoad(&gpu->compiler);
            for (auto* middle : {&in, &out})
                for (auto& kernel : *middle) if (kernel) kernel->finishLoad();
            work.middle_in = std::move(in);
            work.middle_out = std::move(out);
            return true;
        } catch (const std::runtime_error&) {
            return false;
        } catch (const std::string&) {
            return false;
        }
    }

    void prepare_batched_width(NativePrpllEdwardsScratch& work) {
        using G = Gpu;
        const auto make_width = [&](const char* name, const char* file, G::WHICH_KERNEL_TYPE field) {
            const auto defines = gpu->kernelDefines(field) + " -DECM_EDWARDS_BATCH_WIDTH=1";
            return std::make_unique<Kernel>(name, &gpu->compiler, gpu->profile.make(name), &gpu->queue,
                                            file, name, gpu->hN / gpu->nW, defines);
        };
        try {
            auto forward = make_width("fftP", "fftp.cl", G::KALL);
            decltype(work.width_out) inverse{
                nullptr, make_width("fftWGF31", "fftw.cl", G::K31),
                make_width("fftWGF61", "fftw.cl", G::K61)};
            if (hybrid) inverse[0] = make_width("fftW", "fftw.cl", G::KFP);
            forward->startLoad(&gpu->compiler);
            for (auto& kernel : inverse) if (kernel) kernel->startLoad(&gpu->compiler);
            forward->finishLoad();
            for (auto& kernel : inverse) if (kernel) kernel->finishLoad();
            work.width_in = std::move(forward);
            work.width_out = std::move(inverse);
        } catch (const std::runtime_error&) {
            // The batched middle kernels can still use the ordinary width kernels.
        } catch (const std::string&) {
        }
    }

    void prepare_batched_tails(NativePrpllEdwardsScratch& work) {
        if (gpu->fft.isPfa()) return;
        using G = Gpu;
        const auto make_tail = [&](const char* name, const char* file, G::WHICH_KERNEL_TYPE field,
                                   const std::string& registers = {}) {
            const auto defines = gpu->kernelDefines(field) + registers + " -DECM_EDWARDS_BATCH_TAIL=1";
            return std::make_unique<Kernel>(name, &gpu->compiler, gpu->profile.make(name), &gpu->queue,
                                            file, name, gpu->hN / gpu->nH, defines);
        };
        try {
            decltype(work.squares) squares, multiplies;
            if (hybrid) {
                squares[0] = make_tail("tailSquare", "tailsquare.cl", G::KFP, gpu->numRegisters(G::TAIL));
                squares[1] = make_tail("tailSquareGF31", "tailsquare.cl", G::K31, gpu->numRegisters(G::TAIL31));
                squares[2] = make_tail("tailSquareGF61", "tailsquare.cl", G::K61, gpu->numRegisters(G::TAIL61));
                multiplies[0] = make_tail("tailMul", "tailmul.cl", G::KFP);
            }
            multiplies[1] = make_tail("tailMulGF31", "tailmul.cl", G::K31);
            multiplies[2] = make_tail("tailMulGF61", "tailmul.cl", G::K61);
            for (auto* group : {&squares, &multiplies})
                for (auto& kernel : *group) if (kernel) kernel->startLoad(&gpu->compiler);
            for (auto* group : {&squares, &multiplies})
                for (auto& kernel : *group) if (kernel) kernel->finishLoad();
            work.squares = std::move(squares);
            work.multiplies = std::move(multiplies);
        } catch (const std::runtime_error&) {
            // Keep the individually submitted tails for this plan.
        } catch (const std::string&) {
        }
    }

    void prepare_batched_carry(NativePrpllEdwardsScratch& work) {
        if (!work.width_in || gpu->buf1.size < gpu->bufCarry.size) return;
        const auto make_carry = [&](const char* name, const char* file, const char* options) {
            const auto defines = gpu->kernelDefines(Gpu::KALL) + " -DECM_EDWARDS_BATCH_CARRY=1 " + options;
            return std::make_unique<Kernel>(name, &gpu->compiler, gpu->profile.make(name), &gpu->queue,
                                            file, name, gpu->hN / CARRY_LEN, defines);
        };
        try {
            auto a = make_carry("carry", "carry.cl", hybrid ? "-DROE=1 -DECM_PRPLL_STAGE1_CARRY_GUARD=1" : "");
            auto b = make_carry("carryB", "carryb.cl", "");
            a->startLoad(&gpu->compiler);
            b->startLoad(&gpu->compiler);
            a->finishLoad();
            b->finishLoad();
            work.carry_a = std::move(a);
            work.carry_b = std::move(b);
        } catch (const std::runtime_error&) {
            // Use the original guarded carry if the batched kernels do not compile.
        } catch (const std::string&) {
        }
    }

    NativePrpllEdwardsScratchHandle prepare_edwards_products(bool batch_middle) {
        if (!supports_edwards_products()) return {};
        NativePrpllEdwardsScratchHandle work(new NativePrpllEdwardsScratch{this, {}, {}});
        if (batch_middle) {
            if (!supports_batched_middle() || !prepare_batched_middle(*work)) return {};
            for (auto& product : work->products)
                product.reset(new NativePrpllSpectrum(this, gpu->timeBufVect, &gpu->queue, gpu->buf1.size));
            prepare_batched_width(*work);
            prepare_batched_tails(*work);
            prepare_batched_carry(*work);
        }
        for (size_t i = 0; i < native_prpll_edwards_product_count; ++i)
            work->spectra[i].reset(new NativePrpllSpectrum(this, gpu->timeBufVect, &gpu->queue, gpu->buf1.size));
        return work;
    }

    NativePrpllEdwardsScratchHandle prepare_edwards_double() {
        if (!supports_edwards_double()) return {};
        NativePrpllEdwardsScratchHandle work(new NativePrpllEdwardsScratch{this, {}, {}});
        const auto tail = [&](const char* name, Gpu::WHICH_KERNEL_TYPE field, Gpu::WHICH_KERNEL kind) {
            const auto defines = gpu->kernelDefines(field) + gpu->numRegisters(kind) +
                                 " -DECM_EDWARDS_TAIL=1 -DECM_EDWARDS_QUAD=1";
            return std::make_unique<Kernel>(name, &gpu->compiler, gpu->profile.make(name), &gpu->queue,
                                            "tailmul.cl", "edwardsTail", gpu->hN / gpu->nH, defines);
        };
        try {
            work->tails[0] = tail("nativeQuad31", Gpu::K31, Gpu::TAIL31);
            work->tails[1] = tail("nativeQuad61", Gpu::K61, Gpu::TAIL61);
            for (auto& kernel : work->tails) kernel->startLoad(&gpu->compiler);
            // Finish compilation and check the required workgroup against the
            // compiled kernel's limit before accepting the optional path.
            for (auto& kernel : work->tails) kernel->finishLoad();
            if (!gpu->kCarryFused.isLoaded()) {
                gpu->kCarryFused.startLoad(&gpu->compiler);
                gpu->kCarryFused.finishLoad();
            }
        } catch (const std::runtime_error&) {
            return {};
        } catch (const std::string&) {
            return {};
        }
        if (!gpu->msplit && prepare_batched_middle(*work)) {
            prepare_batched_width(*work);
            prepare_batched_tails(*work);
            prepare_batched_carry(*work);
        }
        for (auto& spectrum : work->spectra)
            spectrum.reset(new NativePrpllSpectrum(this, gpu->timeBufVect, &gpu->queue, gpu->buf1.size));
        return work;
    }

    void edwards_tail_product(::Buffer<double>& spectrum, const ::Buffer<double>& a, const ::Buffer<double>& b) {
        if (hybrid) gpu->ktailMul(spectrum, a, b, 0u);
        gpu->ktailMulGF31(spectrum, a, b, 0u);
        gpu->ktailMulGF61(spectrum, a, b, 0u);
    }

    template<class Output, class Input>
    void edwards_tail_products(NativePrpllEdwardsScratch& work, const Output& out,
                               const Input& in, unsigned count) {
        if (work.multiplies[1]) {
            for (auto& kernel : work.multiplies) {
                if (!kernel) continue;
                kernel->setBatchCount(count);
                (*kernel)(out[0]->words, in[0]->words, in[1]->words, 0u, gpu->bufTrigH,
                          out[1]->words, in[2]->words, in[3]->words,
                          out[2]->words, in[1]->words, in[2]->words,
                          out[3]->words, in[0]->words, in[3]->words);
            }
        } else {
            constexpr std::pair<unsigned, unsigned> factors[]{{0, 1}, {2, 3}, {1, 2}, {0, 3}};
            for (unsigned i = 0; i < count; ++i) {
                const auto [a, b] = factors[i];
                edwards_tail_product(out[i]->words, in[a]->words, in[b]->words);
            }
        }
    }

    void edwards_product_spectrum(::Buffer<double>& spectrum, const ::Buffer<double>& a, const ::Buffer<double>& b) {
        edwards_tail_product(spectrum, a, b);
        gpu->fftMidOut(spectrum);
    }

    void carry_edwards_product(::Buffer<Word>& out, ::Buffer<double>& coefficients) {
        start_product();
        gpu->carryA(out, coefficients);
        gpu->carryB(out);
        if (!deferred_guard) verify_guard();
    }

    void finish_edwards_product(::Buffer<Word>& out, ::Buffer<double>& spectrum) {
        gpu->fftW(gpu->buf3, spectrum);
        carry_edwards_product(out, gpu->buf3);
    }

    void edwards_product(::Buffer<Word>& out, const ::Buffer<double>& a, const ::Buffer<double>& b) {
        auto& spectrum = gpu->buf2;
        edwards_product_spectrum(spectrum, a, b);
        finish_edwards_product(out, spectrum);
    }

    template<class Spectra>
    void batch_middle(std::array<std::unique_ptr<Kernel>, 3>& kernels, const Spectra& spectra, unsigned count) {
        for (auto& kernel : kernels) {
            if (!kernel) continue;
            kernel->setBatchCount(count);
            (*kernel)(spectra[0]->words, spectra[0]->words, 0u, gpu->bufTrigM,
                      spectra[1]->words, spectra[2]->words, spectra[3]->words);
        }
    }

    template<class Coefficients, class Spectra>
    void finish_batched_products(NativePrpllEdwardsScratch& work, const Coefficients& w, const Spectra& p,
                                 const std::array<::Buffer<Word>*, 4>& out, unsigned count) {
        batch_middle(work.middle_out, p, count);
        if (work.width_in) {
            for (auto& kernel : work.width_out) {
                if (!kernel) continue;
                kernel->setBatchCount(count);
                (*kernel)(w[0]->words, p[0]->words, gpu->bufTrigW,
                          w[1]->words, p[1]->words, w[2]->words, p[2]->words, w[3]->words, p[3]->words);
            }
            if (work.carry_a) {
                // Inverse width has consumed the tail spectra. Use their memory as
                // distinct carry shuttles, with the same sticky guard for all coordinates.
                start_product();
                auto& x = *out[0];
                auto& y = *out[1];
                auto& z = *out[2];
                auto& t = *out[3];
                work.carry_a->setBatchCount(count);
                if (hybrid) {
                    (*work.carry_a)(x, w[0]->words, 0u, p[0]->words, gpu->bufWeights, gpu->bufROE,
                                    y, w[1]->words, p[1]->words, z, w[2]->words, p[2]->words,
                                    t, w[3]->words, p[3]->words);
                } else {
                    (*work.carry_a)(x, w[0]->words, 0u, p[0]->words, gpu->bufStatsCarry,
                                    y, w[1]->words, p[1]->words, z, w[2]->words, p[2]->words,
                                    t, w[3]->words, p[3]->words);
                }
                work.carry_b->setBatchCount(count);
                (*work.carry_b)(x, p[0]->words, y, p[1]->words, z, p[2]->words, t, p[3]->words);
                if (!deferred_guard) verify_guard();
                return;
            }
            for (unsigned i = 0; i < count; ++i)
                carry_edwards_product(*out[i], w[i]->words);
            return;
        }
        for (unsigned i = 0; i < count; ++i)
            finish_edwards_product(*out[i], p[i]->words);
    }

    void finish_batched_products(NativePrpllEdwardsScratch& work, const NativePrpllCoordinates& outputs) {
        // The tails have consumed the input spectra. Reuse them for inverse-width results.
        const std::array out{&word_buffer(*outputs[0]), &word_buffer(*outputs[1]), &word_buffer(*outputs[2]),
                            &word_buffer(*(outputs[3] ? outputs[3] : outputs[0]))};
        finish_batched_products(work, work.spectra, work.products, out, outputs[3] ? 4 : 3);
    }

    void forward_batched_products(NativePrpllEdwardsScratch& work, const NativePrpllCoordinates& inputs,
                                  unsigned count) {
        if (work.width_in) {
            gpu->replay();
            work.width_in->setBatchCount(count);
            auto& s = work.spectra;
            auto& x = word_buffer(*inputs[0]);
            auto& y = word_buffer(*inputs[1]);
            auto& z = word_buffer(*inputs[2]);
            auto& t = word_buffer(*(count == 4 ? inputs[3] : inputs[0]));
            if (hybrid) {
                (*work.width_in)(s[0]->words, x, gpu->bufTrigW, gpu->bufWeights,
                                 s[1]->words, y, s[2]->words, z, s[3]->words, t);
            } else {
                (*work.width_in)(s[0]->words, x, gpu->bufTrigW,
                                 s[1]->words, y, s[2]->words, z, s[3]->words, t);
            }
        } else {
            for (unsigned i = 0; i < count; ++i)
                gpu->fftP(work.spectra[i]->words, word_buffer(*inputs[i]));
        }
        batch_middle(work.middle_in, work.spectra, count);
    }

    void edwards_quadratics(NativePrpllEdwardsScratch& work, const NativePrpllCoordinates& outputs,
                            const std::array<NativePrpllWords*, 3>& coordinates) {
        if (work.owner != this || !work.middle_in[0])
            throw std::invalid_argument("OpenCL PRPLL Edwards quadratics require batched middle scratch");
        // X and Y feed both their squares and the cross product. Keep their
        // transformed inputs until all four tail operations have been submitted.
        forward_batched_products(work, {coordinates[0], coordinates[1], coordinates[2], nullptr}, 3);
        if (work.squares[0]) {
            for (auto& kernel : work.squares) {
                kernel->setBatchCount(3);
                (*kernel)(work.products[0]->words, work.spectra[0]->words, 0u, gpu->bufTrigH,
                          work.products[1]->words, work.spectra[1]->words,
                          work.products[2]->words, work.spectra[2]->words);
            }
        } else {
            for (size_t i = 0; i < coordinates.size(); ++i) {
                auto& out = work.products[i]->words;
                const auto& in = work.spectra[i]->words;
                gpu->ktailSquare(out, in, 0u);
                gpu->ktailSquareGF31(out, in, 0u);
                gpu->ktailSquareGF61(out, in, 0u);
            }
        }
        edwards_tail_product(work.products[3]->words, work.spectra[0]->words, work.spectra[1]->words);
        finish_batched_products(work, outputs);
    }

    void edwards_products(NativePrpllEdwardsScratch& work, const NativePrpllCoordinates& outputs,
                          const NativePrpllCoordinates& terms) {
        if (work.owner != this) throw std::invalid_argument("foreign OpenCL PRPLL Edwards scratch");
        // The inverse tail-products preserve their inputs. A single forward batch for
        // E, F, G and H supplies all four output coordinates.
        constexpr std::pair<unsigned, unsigned> factors[]{{0, 1}, {2, 3}, {1, 2}, {0, 3}};
        if (work.middle_in[0]) {
            forward_batched_products(work, terms, unsigned(terms.size()));
            const unsigned count = outputs.back() ? 4 : 3;
            edwards_tail_products(work, work.products, work.spectra, count);
            finish_batched_products(work, outputs);
            return;
        }
        if (work.middle_in[1] && work.tails[0] && !outputs[3]) {
            // After doubling, the seven spectra can hold four inputs and the
            // three products of the following signed addition.
            forward_batched_products(work, terms, unsigned(terms.size()));
            const auto& s = work.spectra;
            const std::array products{s[4].get(), s[5].get(), s[6].get(), s[4].get()};
            edwards_tail_products(work, products, s, 3);
            const std::array out{&word_buffer(*outputs[0]), &word_buffer(*outputs[1]), &word_buffer(*outputs[2]),
                                &word_buffer(*outputs[0])};
            finish_batched_products(work, s, products, out, 3);
            return;
        }
        for (size_t i = 0; i < terms.size(); ++i)
            gpu->fftP(work.spectra[i]->words, word_buffer(*terms[i]));
        for (size_t i = 0; i < terms.size(); ++i)
            gpu->fftMidIn(work.spectra[i]->words);
        gpu->replay();
        for (size_t i = 0; i < outputs.size(); ++i) {
            if (!outputs[i]) continue;
            const auto [a, b] = factors[i];
            edwards_product(word_buffer(*outputs[i]), work.spectra[a]->words, work.spectra[b]->words);
        }
    }

    void edwards_double_words(NativePrpllEdwardsScratch& work, NativePrpllWords& x, NativePrpllWords& y,
                              NativePrpllWords& z, NativePrpllWords* t, unsigned rounds) {
        if (!rounds) throw std::invalid_argument("OpenCL PRPLL Edwards doubling count must be positive");
        if (work.owner != this) throw std::invalid_argument("foreign OpenCL PRPLL Edwards scratch");
        auto& x_words = word_buffer(x);
        auto& y_words = word_buffer(y);
        auto& z_words = word_buffer(z);
        auto* t_words = t ? &word_buffer(*t) : nullptr;
        if (x_words.get() == y_words.get() || x_words.get() == z_words.get() || y_words.get() == z_words.get() ||
            (t_words && (t_words->get() == x_words.get() || t_words->get() == y_words.get() ||
                         t_words->get() == z_words.get())))
            throw std::invalid_argument("OpenCL PRPLL Edwards coordinates require distinct buffers");

        auto& [fx, fy, fz, e, f, g, h] = work.spectra;
        const std::array inputs{fx.get(), fy.get(), fz.get(), fx.get()};
        const std::array terms{e.get(), f.get(), g.get(), h.get()};
        const auto middle = [&](const auto& group, unsigned count, bool inverse) {
            if (work.middle_in[1]) {
                gpu->replay();
                batch_middle(inverse ? work.middle_out : work.middle_in, group, count);
            } else {
                for (unsigned i = 0; i < count; ++i) {
                    if (inverse) gpu->fftMidOut(group[i]->words);
                    else gpu->fftMidIn(group[i]->words);
                }
                gpu->replay();
            }
        };
        const auto carry_to_middle = [&](const auto& group, unsigned count) {
            for (unsigned i = 0; i < count; ++i) gpu->carryFused(group[i]->words);
            middle(group, count, false);
        };
        if (work.width_in) {
            gpu->replay();
            work.width_in->setBatchCount(3);
            (*work.width_in)(fx->words, x_words, gpu->bufTrigW, fy->words, y_words,
                             fz->words, z_words, fx->words, x_words);
        } else {
            gpu->fftP(fx->words, x_words);
            gpu->fftP(fy->words, y_words);
            gpu->fftP(fz->words, z_words);
        }
        middle(inputs, 3, false);
        for (unsigned round = 0; round < rounds; ++round) {
            for (auto& tail : work.tails) {
                (*tail)(e->words, f->words, g->words, h->words, fx->words, fy->words, fz->words, 0u, gpu->bufTrigH);
            }
            middle(terms, 4, true);
            carry_to_middle(terms, 4);
            if (round + 1 == rounds) break;
            // Reuse the three input spectra for the next doubling. The last
            // round emits native signed coordinates for addition or export.
            edwards_tail_products(work, inputs, terms, 3);
            middle(inputs, 3, true);
            carry_to_middle(inputs, 3);
        }
        edwards_tail_products(work, inputs, terms, 3);
        if (t_words) edwards_product(*t_words, e->words, h->words);
        if (work.width_in) {
            // The output T has consumed the last input spectra. Use those
            // buffers for the inverse-width coefficients of X, Y and Z.
            finish_batched_products(work, terms, inputs, {&x_words, &y_words, &z_words, &x_words}, 3);
        } else {
            middle(inputs, 3, true);
            finish_edwards_product(x_words, fx->words);
            finish_edwards_product(y_words, fy->words);
            finish_edwards_product(z_words, fz->words);
        }
    }
};

void NativePrpllDeleter::operator()(NativePrpll* plan) const noexcept { delete plan; }
void NativePrpllSpectrumDeleter::operator()(NativePrpllSpectrum* spectrum) const noexcept { delete spectrum; }
void NativePrpllWordsDeleter::operator()(NativePrpllWords* words) const noexcept { delete words; }
void NativePrpllEdwardsScratchDeleter::operator()(NativePrpllEdwardsScratch* work) const noexcept { delete work; }

NativePrpllShape native_prpll_shape(const std::string& fft) {
    try {
        const FFTConfig config(fft);
        const unsigned type = config.shape.fft_type == FFT3161 ? 71 :
                              config.shape.fft_type == FFT323161 ? 74 : 0;
        return {type, config.size(), unsigned(config.maxExp())};
    } catch (const std::string& error) {
        throw std::invalid_argument(error);
    } catch (const char* error) {
        throw std::invalid_argument(error);
    }
}

NativePrpllHandle native_prpll_create(void* context, void* device, void* queue,
                                     unsigned exponent, const std::string& fft, const std::string& uses) {
    try {
        return NativePrpllHandle(new NativePrpll(static_cast<cl_context>(context), static_cast<cl_device_id>(device),
                                                 static_cast<cl_command_queue>(queue), exponent, FFTConfig(fft), uses));
    } catch (const std::string& error) {
        throw std::runtime_error(error);
    } catch (const char* error) {
        throw std::runtime_error(error);
    }
}

std::size_t native_prpll_bytes(const NativePrpll& plan) {
    return plan.bytes;
}
std::size_t native_prpll_spectrum_bytes(const NativePrpll& plan) { return plan.spectrum_bytes(); }
void* native_prpll_digits(const NativePrpll& plan) { return plan.digits(); }
NativePrpllLayout native_prpll_layout(const NativePrpll& plan) { return plan.layout(); }
void* native_prpll_operand(const NativePrpll& plan, bool right) { return plan.operand(right); }
NativePrpllSpectrumHandle native_prpll_prepare(NativePrpll& plan) { return plan.prepare(); }
void native_prpll_product(NativePrpll& plan, NativePrpllSpectrum* rhs) { plan.product(rhs); }
void native_prpll_square_repeat(NativePrpll& plan, unsigned count) { plan.square_repeat(count); }
void native_prpll_begin_guard(NativePrpll& plan) { plan.begin_guard(); }
void native_prpll_check_guard(NativePrpll& plan) { plan.check_guard(); }
NativePrpllWordsHandle native_prpll_bind_words(NativePrpll& plan, void* memory, std::shared_ptr<void> lease) {
    return plan.bind_words(static_cast<cl_mem>(memory), std::move(lease));
}
void* native_prpll_word_memory(NativePrpll& plan, NativePrpllWords& words) {
    return plan.word_buffer(words).get();
}
void native_prpll_square_words(NativePrpll& plan, NativePrpllWords& out, NativePrpllWords& a) {
    plan.square_words(out, a);
}
void native_prpll_multiply_words(NativePrpll& plan, NativePrpllWords& out, NativePrpllWords& a, NativePrpllWords& b) {
    plan.multiply_words(out, a, b);
}
NativePrpllSpectrumHandle native_prpll_prepare_words(NativePrpll& plan, NativePrpllWords& a) {
    return plan.prepare(plan.word_buffer(a));
}
void native_prpll_multiply_prepared_words(NativePrpll& plan, NativePrpllWords& out,
                                         NativePrpllWords& a, NativePrpllSpectrum& b) {
    plan.multiply_prepared_words(out, a, b);
}
void native_prpll_decode_words(NativePrpll& plan, NativePrpllWords& a) { plan.decode_words(a); }
bool native_prpll_supports_edwards_double(const NativePrpll& plan) { return plan.supports_edwards_double(); }
bool native_prpll_supports_edwards_products(const NativePrpll& plan) { return plan.supports_edwards_products(); }
bool native_prpll_supports_batched_middle(const NativePrpll& plan) { return plan.supports_batched_middle(); }
bool native_prpll_uses_batched_middle(const NativePrpllEdwardsScratch& work) { return bool(work.middle_in[1]); }
bool native_prpll_uses_batched_width(const NativePrpllEdwardsScratch& work) { return bool(work.width_in); }
bool native_prpll_uses_batched_tail(const NativePrpllEdwardsScratch& work) { return bool(work.multiplies[1]); }
bool native_prpll_uses_batched_carry(const NativePrpllEdwardsScratch& work) { return bool(work.carry_a); }

NativePrpllEdwardsScratchHandle native_prpll_prepare_edwards_products(NativePrpll& plan, bool batch_middle) {
    return plan.prepare_edwards_products(batch_middle);
}

void native_prpll_edwards_products(NativePrpll& plan, NativePrpllEdwardsScratch& scratch,
                                  const NativePrpllCoordinates& outputs, const NativePrpllCoordinates& terms) {
    plan.edwards_products(scratch, outputs, terms);
}

void native_prpll_edwards_quadratics(NativePrpll& plan, NativePrpllEdwardsScratch& scratch,
                                    const NativePrpllCoordinates& outputs,
                                    const std::array<NativePrpllWords*, 3>& coordinates) {
    plan.edwards_quadratics(scratch, outputs, coordinates);
}
NativePrpllEdwardsScratchHandle native_prpll_prepare_edwards_double(NativePrpll& plan) {
    return plan.prepare_edwards_double();
}
void native_prpll_edwards_double_words(NativePrpll& plan, NativePrpllEdwardsScratch& work,
                                      NativePrpllWords& x, NativePrpllWords& y, NativePrpllWords& z,
                                      NativePrpllWords* t, unsigned rounds) {
    plan.edwards_double_words(work, x, y, z, t, rounds);
}

} // namespace ecm_opencl::ntt
