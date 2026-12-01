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
    if (fft.shape.fft_type != FFT3161 || p > fft.maxExp() || double(p) / fft.size() < fft.minBpw())
        throw std::runtime_error("the exponent exceeds the FFT3161 shape's arithmetic range");
    auto gpu = Gpu::make(p, shared, fft, {}, false, {});
    if (fft.WordSize != 8 || !gpu->in_place || gpu->useLongCarry || gpu->use_graphs || gpu->multi_q ||
        gpu->l2_striping || gpu->statsBits || gpu->wantROE)
        throw std::runtime_error("FFT3161 requires a single stream and in-place short carry");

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
    phase("single1", [&] { gpu->square(data, data, LEAD_NONE, LEAD_NONE, false); });
    phase("decode", [&] { gpu->transpOut(aux, data, sum); });
    phase("multiply", [&] { gpu->modMul(data, gpu->bufCheck); });
    ecmPrpllPlan::finish(71, p, gpu->N, fft.maxExp(), aux.get(), sum.get(), gpu->buf1.get(),
                         data.get(), gpu->bufCheck.get());
}

namespace ecm_mersenne_ntt {
#ifdef _WIN32
void load_prpll_nvrtc();
#endif
void build_prpll_3161(int device, unsigned p, const std::string& fft, const std::string& uses,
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
