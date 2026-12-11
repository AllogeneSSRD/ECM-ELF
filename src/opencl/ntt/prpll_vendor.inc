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
        if (hybrid) throw std::invalid_argument("resident OpenCL PRPLL words require exact type 71");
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
        gpu->square(word_buffer(out), word_buffer(a), Gpu::LEAD_NONE, Gpu::LEAD_NONE, false);
    }

    void multiply_words(NativePrpllWords& out, NativePrpllWords& a, NativePrpllWords& b) {
        auto& dest = word_buffer(out);
        auto& left = word_buffer(a);
        gpu->fftP(gpu->buf1, word_buffer(b));
        gpu->fftMidIn(gpu->buf1);
        gpu->mul(dest, left, gpu->buf1, gpu->buf2, false);
    }

    void multiply_prepared_words(NativePrpllWords& out, NativePrpllWords& a, NativePrpllSpectrum& b) {
        if (b.owner != this) throw std::invalid_argument("foreign OpenCL PRPLL spectrum");
        gpu->mul(word_buffer(out), word_buffer(a), b.words, gpu->buf2, false);
    }

    void decode_words(NativePrpllWords& a) { (*decode)(gpu->bufAux, word_buffer(a)); }

    bool supports_edwards_double() const {
        return !hybrid && gpu->in_place && gpu->in_place32 <= 2 && gpu->in_place64 <= 2 &&
               !gpu->tail_single_wide && gpu->tail_single_kernel && !gpu->useLongCarry;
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
        for (auto& spectrum : work->spectra)
            spectrum.reset(new NativePrpllSpectrum(this, gpu->timeBufVect, &gpu->queue, gpu->buf1.size));
        return work;
    }

    void edwards_product_spectrum(::Buffer<double>& spectrum, const ::Buffer<double>& a, const ::Buffer<double>& b) {
        gpu->ktailMulGF31(spectrum, a, b, 0u);
        gpu->ktailMulGF61(spectrum, a, b, 0u);
        gpu->fftMidOut(spectrum);
    }

    void edwards_product(::Buffer<Word>& out, const ::Buffer<double>& a, const ::Buffer<double>& b) {
        auto& spectrum = gpu->buf2;
        edwards_product_spectrum(spectrum, a, b);
        gpu->fftW(gpu->buf3, spectrum);
        gpu->carryA(out, gpu->buf3);
        gpu->carryB(out);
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
        transform_middle(fx->words, x_words);
        transform_middle(fy->words, y_words);
        transform_middle(fz->words, z_words);
        const auto carry_to_middle = [&](::Buffer<double>& spectrum) {
            gpu->carryFused(spectrum);
            gpu->fftMidIn(spectrum);
            gpu->replay();
        };
        const auto product_to_middle = [&](::Buffer<double>& spectrum, const NativePrpllSpectrum& a,
                                           const NativePrpllSpectrum& b) {
            edwards_product_spectrum(spectrum, a.words, b.words);
            carry_to_middle(spectrum);
        };
        for (unsigned round = 0; round < rounds; ++round) {
            for (auto& tail : work.tails) {
                (*tail)(e->words, f->words, g->words, h->words, fx->words, fy->words, fz->words, 0u, gpu->bufTrigH);
            }
            for (auto* term : {e.get(), f.get(), g.get(), h.get()}) {
                gpu->fftMidOut(term->words);
                carry_to_middle(term->words);
            }
            if (round + 1 == rounds) break;
            // Reuse the three input spectra for the next doubling. The last
            // round emits native signed coordinates for addition or export.
            product_to_middle(fx->words, *e, *f);
            product_to_middle(fy->words, *g, *h);
            product_to_middle(fz->words, *f, *g);
        }
        edwards_product(x_words, e->words, f->words);
        edwards_product(y_words, g->words, h->words);
        edwards_product(z_words, f->words, g->words);
        if (t_words) edwards_product(*t_words, e->words, h->words);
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
NativePrpllEdwardsScratchHandle native_prpll_prepare_edwards_double(NativePrpll& plan) {
    return plan.prepare_edwards_double();
}
void native_prpll_edwards_double_words(NativePrpll& plan, NativePrpllEdwardsScratch& work,
                                      NativePrpllWords& x, NativePrpllWords& y, NativePrpllWords& z,
                                      NativePrpllWords* t, unsigned rounds) {
    plan.edwards_double_words(work, x, y, z, t, rounds);
}

} // namespace ecm_opencl::ntt
