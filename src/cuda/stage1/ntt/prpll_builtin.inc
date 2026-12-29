// SPDX-License-Identifier: GPL-3.0-only
// Included by the vendored Gpu.cpp to reuse PRPLL's private arithmetic setup.
#include "prpll_builtin.h"
#include "cuda/tinycuda.h"
#include "gpuid.h"

namespace ecmPrpllPlan {
void setCapture(bool active);
void configure(const std::filesystem::path&, cl_command_queue, const vector<cl_mem>&);
void begin();
void end(const char* name);
void finish(unsigned type, unsigned p, unsigned n, uint64_t maxExp, cl_mem input, cl_mem checksum,
            cl_mem persistent, cl_mem current, cl_mem right);
}

void Gpu::buildStage1Plan(GpuCommon shared, unsigned p, const std::filesystem::path& output, bool edwards) {
    const FFTConfig fft(shared.args->fftSpec);
    const bool hybrid = fft.shape.fft_type == FFT323161;
    if ((!hybrid && fft.shape.fft_type != FFT3161) || p > fft.maxExp() || double(p) / fft.size() < fft.minBpw())
        throw std::runtime_error("the exponent exceeds the PRPLL shape's arithmetic range");
    auto gpu = Gpu::make(p, shared, fft, {}, false, {});
    if (fft.WordSize != 8 || !gpu->in_place || gpu->useLongCarry || gpu->use_graphs || gpu->multi_q ||
        gpu->l2_striping || gpu->zero_q || gpu->statsBits || gpu->wantROE)
        throw std::runtime_error("PRPLL replay requires a single stream and in-place short carry");
    if (shared.args->flags.contains("WMUL") && shared.args->value("WMUL", 2) != gpu->effectiveWmul())
        throw std::runtime_error("requested WMUL does not fit this PRPLL shape");
    const auto tail = shared.args->value("TAIL_KERNELS", 2);
    if (shared.args->flags.contains("TAIL_KERNELS") &&
        ((tail < 2) != gpu->tail_single_wide || (tail % 2 == 0) != gpu->tail_single_kernel))
        throw std::runtime_error("requested TAIL_KERNELS does not fit this PRPLL shape");

    auto& data = gpu->bufData;
    auto& aux = gpu->bufAux;
    auto& sum = gpu->bufSumOut;
    gpu->queue.finish();
    const auto queue = gpu->queue.get();
    if (cuCtxSetCurrent(queue->context->ctx) != CUDA_SUCCESS)
        throw std::runtime_error("could not select the FFT3161 compilation context");
    ecmPrpllPlan::configure(output, queue, {gpu->bufTrigH->get(), gpu->bufTrigM->get(),
        gpu->bufTrigW->get(), gpu->bufConstWeights.get(), gpu->bufWeights.get()});
    const auto phase = [](const char* name, auto fn) {
        ecmPrpllPlan::begin();
        fn();
        ecmPrpllPlan::end(name);
    };
    phase("load", [&] { gpu->transpIn(data, aux); });
    for (bool mul3 : {false, true}) {
        phase(mul3 ? "first3" : "first1", [&] { gpu->square(data, data, LEAD_NONE, LEAD_WIDTH, mul3); });
        phase(mul3 ? "step3" : "step1", [&] { gpu->square(data, data, LEAD_WIDTH, LEAD_WIDTH, mul3); });
        phase(mul3 ? "last3" : "last1", [&] { gpu->square(data, data, LEAD_WIDTH, LEAD_NONE, mul3); });
        phase(mul3 ? "single3" : "single1", [&] { gpu->square(data, data, LEAD_NONE, LEAD_NONE, mul3); });
    }
    phase("decode", [&] { gpu->transpOut(aux, data, sum); });
    phase("multiply", [&] { gpu->modMul(data, gpu->bufCheck); });
    // Pre-transformed sliding-window phases for P-1 Stage 1 extensions:
    // Use buf2 (not buf1, which aliases buf3 in INPLACE mode) as the read-only LEAD_MIDDLE
    // spectrum buffer, and flush Gpu::replay() so queued fftMidIn(buf2) lands in windowForward.
    phase("windowForward", [&] {
        gpu->fftP(gpu->buf2, gpu->bufCheck);
        gpu->fftMidIn(gpu->buf2);
        gpu->replay();
    });
    phase("windowMul", [&] { gpu->mul(data, gpu->buf2, gpu->buf1, false); });

    // Keep all loaded modules alive until the plan's image registry is flushed.
    std::vector<std::unique_ptr<Kernel>> optional_kernels;
    if (edwards && !hybrid && gpu->tail_single_kernel && gpu->in_place32 <= 2 && gpu->in_place64 <= 2) {
        const auto load = [&](const char* name, const char* file, const char* symbol, size_t threads,
                              const std::string& defines) -> Kernel* {
            auto& kernel = optional_kernels.emplace_back(std::make_unique<Kernel>(
                name, &gpu->compiler, gpu->profile.make(name), &gpu->queue, file, symbol, threads, defines));
            try {
                kernel->startLoad(&gpu->compiler);
                kernel->finishLoad();
                return kernel.get();
            } catch (const std::exception& error) {
                log("Edwards PRPLL optional kernel %s: %s\n", name, error.what());
            } catch (const std::string& error) {
                log("Edwards PRPLL optional kernel %s: %s\n", name, error.c_str());
            } catch (const char* error) {
                log("Edwards PRPLL optional kernel %s: %s\n", name, error);
            }
            return nullptr;
        };
        bool quad = true;
        // PRPLL encodes the SM version as major * 100 + minor.
        bool late_z = getNvidiaComputeCapability(shared.context->deviceId()) == 809 &&
            fft.shape.width == 512 && fft.shape.height == 256 && fft.shape.middle == 3 && fft.variant == 202;
        std::array<Kernel*, 2> tails{};
        const auto load_tails = [&](bool combine, bool late) {
            for (unsigned field = 0; field < tails.size(); ++field) {
                auto defines = gpu->kernelDefines(field ? K61 : K31) + " -DECM_EDWARDS_TAIL=1";
                if (combine) defines += " -DECM_EDWARDS_QUAD=1";
                if (field && late) defines += " -DECM_EDWARDS_LATE_Z=1";
                defines += ' ' + gpu->numRegisters(field ? TAIL61 : TAIL31);
                tails[field] = load(field ? "edwardsTailGF61" : "edwardsTailGF31", "tailmul.cl",
                                    "edwardsTail", gpu->hN / gpu->nH, defines);
                if (!tails[field]) return false;
            }
            return true;
        };
        bool use_tails = false;
        if (!gpu->tail_single_wide) {
            use_tails = load_tails(true, late_z);
            if (!use_tails && late_z) {
                late_z = false;
                use_tails = load_tails(true, false);
            }
            if (!use_tails) {
                quad = false;
                use_tails = load_tails(false, false);
            }
        }
        if (use_tails) {
            phase(quad ? "edwardsQuad31" : "edwardsTail31", [&] {
                (*tails[0])(data, gpu->buf1, gpu->buf2, aux, gpu->buf1, gpu->buf2, data, 0u, gpu->bufTrigH);
            });
            const char* name = quad ? (late_z ? "edwardsQuadLate61" : "edwardsQuad61") : "edwardsTail61";
            phase(name, [&] {
                (*tails[1])(data, gpu->buf1, gpu->buf2, aux, gpu->buf1, gpu->buf2, data, 0u, gpu->bufTrigH);
            });
        }
        if (!use_tails || !quad) {
            auto* mixed = load("edwardsCarry", "carryfused.cl", "carryFused", gpu->WIDTH * (gpu->BIG_H + gpu->wmul) / gpu->nW,
                               gpu->kernelDefines(KALL) + gpu->numRegisters(CARRYFUSED) + " -DECM_EDWARDS_CARRY=1");
            if (mixed) phase("edwardsCarry", [&] {
                (*mixed)(data, data, 0u, gpu->bufCarry, gpu->bufReady, gpu->bufTrigW,
                         gpu->bufStatsCarry, gpu->bufWeights, gpu->buf1, gpu->buf2, 0u);
            });
        }
    }
    ecmPrpllPlan::finish(hybrid ? 74 : 71, p, gpu->N, fft.maxExp(), aux.get(), sum.get(), gpu->buf1.get(),
                         data.get(), gpu->bufCheck.get());
}

namespace ecm_mersenne_ntt {
unsigned prpll_shape_max_exponent(const std::string& fft) {
    return unsigned(FFTConfig(fft).maxExp());
}

unsigned prpll_lds_swizzle_mask(int device, const std::string& fft, const std::string& uses) {
    Args args(true);
    args.parse("-fft " + fft + " -use " + uses);
    const auto eligible = Gpu::ldsSwizzleEligible(args, getDevice(device), FFTConfig(fft));
    return unsigned(eligible.w) | (unsigned(eligible.h) << 1);
}

#ifdef _WIN32
void load_prpll_nvrtc();
#endif
void build_prpll_plan(int device, unsigned p, const std::string& fft, const std::string& uses,
                      const std::filesystem::path& kernel_cache, const std::filesystem::path& output, bool edwards) {
#ifdef _WIN32
    load_prpll_nvrtc();
#endif
    static std::mutex build_mutex;
    const std::lock_guard lock(build_mutex);
    struct RestoreCapture {
        CUcontext previous{};
        RestoreCapture() {
            if (cuCtxGetCurrent(&previous) != CUDA_SUCCESS)
                throw std::runtime_error("could not read the CUDA context for FFT3161");
            ecmPrpllPlan::setCapture(true);
        }
        ~RestoreCapture() {
            ecmPrpllPlan::setCapture(false);
            cuCtxSetCurrent(previous);
        }
    } restore;
    try {
        Args args(true);
        args.parse("-fft " + fft + " -use " + uses);
        args.device = device;
        args.uid = getUidFromPos(device);
        args.cacheDir = kernel_cache;
        args.useCache = true;
        std::filesystem::create_directories(args.cacheDir);
        Context context(getDevice(device));
        TrigBufCache buffers(&context);
        Background background;
        Gpu::buildStage1Plan({&context, &args, &buffers, &background}, p, output, edwards);
    } catch (const std::string& error) {
        throw std::runtime_error(error);
    } catch (const char* error) {
        throw std::runtime_error(error);
    }
}
}
