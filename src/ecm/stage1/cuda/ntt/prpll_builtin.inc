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

void Gpu::buildStage1Plan(GpuCommon shared, unsigned p, const std::filesystem::path& output) {
    const FFTConfig fft(shared.args->fftSpec);
    const bool hybrid = fft.shape.fft_type == FFT323161;
    if ((!hybrid && fft.shape.fft_type != FFT3161) || p > fft.maxExp() || double(p) / fft.size() < fft.minBpw())
        throw std::runtime_error("the exponent exceeds the PRPLL shape's arithmetic range");
    auto gpu = Gpu::make(p, shared, fft, {}, false, {});
    if (fft.WordSize != 8 || !gpu->in_place || gpu->useLongCarry || gpu->use_graphs || gpu->multi_q ||
        gpu->l2_striping || gpu->statsBits || gpu->wantROE)
        throw std::runtime_error("PRPLL replay requires a single stream and in-place short carry");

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
    ecmPrpllPlan::finish(hybrid ? 74 : 71, p, gpu->N, fft.maxExp(), aux.get(), sum.get(), gpu->buf1.get(),
                         data.get(), gpu->bufCheck.get());
}

namespace ecm_mersenne_ntt {
unsigned prpll_shape_max_exponent(const std::string& fft) {
    return unsigned(FFTConfig(fft).maxExp());
}

#ifdef _WIN32
void load_prpll_nvrtc();
#endif
void build_prpll_plan(int device, unsigned p, const std::string& fft, const std::string& uses,
                      const std::filesystem::path& kernel_cache, const std::filesystem::path& output) {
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
        Gpu::buildStage1Plan({&context, &args, &buffers, &background}, p, output);
    } catch (const std::string& error) {
        throw std::runtime_error(error);
    } catch (const char* error) {
        throw std::runtime_error(error);
    }
}
}
