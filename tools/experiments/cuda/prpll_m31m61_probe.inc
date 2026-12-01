// SPDX-License-Identifier: GPL-3.0-only
// Included in Gpu.cpp in the isolated PRPLL build.
#include "cuda/tinycuda.h"

#include <charconv>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

namespace {

const char* probeEnv(const char* key) {
  const char* value = std::getenv(key);
  if (!value || !*value) { throw std::invalid_argument(std::string("missing ") + key); }
  return value;
}

u32 probeInteger(const char* key, u32 min, u32 max) {
  std::string_view value(probeEnv(key));
  u32 n{};
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), n);
  if (error != std::errc{} || end != value.data() + value.size() || n < min || n > max) {
    throw std::invalid_argument(std::string("invalid ") + key);
  }
  return n;
}

void probeCuda(CUresult result) {
  if (result == CUDA_SUCCESS) { return; }
  const char* name = nullptr;
  cuGetErrorName(result, &name);
  throw std::runtime_error(name ? name : "CUDA event failed");
}

struct ProbeEvent {
  CUevent event{};
  ProbeEvent() { probeCuda(cuEventCreate(&event, CU_EVENT_DEFAULT)); }
  ~ProbeEvent() { cuEventDestroy(event); }
  ProbeEvent(const ProbeEvent&) = delete;
  ProbeEvent& operator=(const ProbeEvent&) = delete;
};

} // namespace

#ifdef ECM_PRPLL_NATIVE_EXPORT
namespace ecmPrpllPlan {
void setCapture(bool active);
void configure(const std::filesystem::path& path, cl_command_queue queue, const vector<cl_mem>& initialized);
void begin();
void end(const char* name);
void finish(unsigned type, unsigned p, unsigned n, uint64_t maxExp, cl_mem input, cl_mem checksum, cl_mem persistent,
            cl_mem current, cl_mem right);
}
#endif

void Gpu::runEcmProbe(GpuCommon shared) {
  const u32 p = probeInteger("ECM_PRPLL_PROBE_EXPONENT", 3, 1000000000);
  const u32 steps = probeInteger("ECM_PRPLL_PROBE_STEPS", 1, 10000000);
  const u32 scale = probeInteger("ECM_PRPLL_PROBE_SCALE", 1, 3);
  const u32 batch = probeInteger("ECM_PRPLL_PROBE_BATCH", 1, 256);
  if (scale == 2 || !std::has_single_bit(batch)) { throw std::invalid_argument("scale must be 1 or 3 and batch a power of two"); }
  const auto& spec = shared.args->fftSpec;
  if ((!spec.starts_with("1:") && !spec.starts_with("4:")) || spec.find_first_of(",-+") != std::string::npos) {
    throw std::invalid_argument("an explicit PRPLL 3161 (or 323161 control) -fft is required");
  }
  vector<KeyVal> uses;
  const auto fft = FFTConfig::bestFit(*shared.args, p, spec, &uses, false);
  if (fft.spec() != FFTConfig(spec).spec()) {
    throw std::invalid_argument("PRPLL substituted another transform for the requested -fft");
  }

#ifdef ECM_PRPLL_NATIVE_EXPORT
  if (const char* directory = std::getenv("ECM_PRPLL_NATIVE_PLAN")) {
    ecmPrpllPlan::setCapture(true);
    auto gpu = Gpu::make(p, shared, fft, {}, true, uses);
    if ((fft.shape.fft_type != FFT3161 && fft.shape.fft_type != FFT323161) ||
        fft.WordSize != 8 || !gpu->in_place || gpu->useLongCarry ||
        gpu->use_graphs || gpu->multi_q || gpu->l2_striping || gpu->statsBits || gpu->wantROE) {
      throw std::invalid_argument("ECM PRPLL plan requires in-place short carry, one queue and no graphs or stats");
    }
    auto& data = gpu->bufData;
    auto& aux = gpu->bufAux;
    auto& sum = gpu->bufSumOut;
    auto q = gpu->queue.get();
    gpu->queue.finish();
    probeCuda(cuCtxSetCurrent(q->context->ctx));
    ecmPrpllPlan::configure(directory, q, {gpu->bufTrigH->get(), gpu->bufTrigM->get(),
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
    ecmPrpllPlan::finish(fft.shape.fft_type==FFT3161 ? 71 : 74, p, gpu->N, fft.maxExp(), aux.get(), sum.get(),
                         gpu->buf1.get(), data.get(), gpu->bufCheck.get());
    log("ECM_PRPLL_NATIVE_PLAN p=%u fft=%s length=%u\n", p, fft.spec().c_str(), gpu->N);
    return;
  }
#endif

  const auto bytes = (p + 7) / 8;
  Words initial((p + 31) / 32, 0);
  std::ifstream input(probeEnv("ECM_PRPLL_PROBE_INPUT"), std::ios::binary);
  if (!input.read(reinterpret_cast<char*>(initial.data()), bytes) || input.peek() != std::char_traits<char>::eof()) {
    throw std::runtime_error("input must contain exactly ceil(p/8) little-endian bytes");
  }
  const u32 topMask = ~u32(0) >> ((32 - p % 32) % 32);
  if ((initial.back() & ~topMask) || (initial.back() == topMask &&
      std::ranges::all_of(initial.begin(), initial.end() - 1, [](u32 v) { return v == ~u32(0); }))) {
    throw std::runtime_error("input is outside the canonical residue range");
  }

  auto gpu = Gpu::make(p, shared, fft, {}, true, uses);
  auto& data = gpu->bufData;
  auto& queue = gpu->queue;
  const auto middle = gpu->useLongCarry ? LEAD_NONE : LEAD_WIDTH;
  const bool mul3 = scale == 3;
  auto& graph = gpu->graph_square[4 * mul3 + 1];
  const auto square = [&](LEAD_TYPE in, LEAD_TYPE out) { gpu->square(data, data, in, out, mul3); };

  gpu->writeIn(data, initial);
  square(LEAD_NONE, middle);
  for (unsigned i = 0; i < 30; ++i) { square(middle, middle); }
  square(middle, LEAD_NONE);
  queue.finish();
  const unsigned statsBit = mul3 ? 2 : 1;
  const bool repeat = batch > 1 && middle == LEAD_WIDTH && graph.isRecorded() && !(gpu->statsBits & statsBit);
  if (batch > 1 && !repeat) { throw std::runtime_error("selected PRPLL path cannot replay a batched square graph"); }
  if (repeat) { graph.prepareRepeated(batch); }

  gpu->writeIn(data, initial);
  queue.finish();
  gpu->profile.reset();
  probeCuda(cuCtxSetCurrent(queue.get()->context->ctx));
  ProbeEvent first, last;
  const auto stream = queue.get()->stream;
  probeCuda(cuEventRecord(first.event, stream));
  square(LEAD_NONE, steps == 1 ? LEAD_NONE : middle);
  u32 done = 1;
  if (repeat && steps > 1) {
    for (; batch <= steps - 1 - done; done += batch) {
      graph.launchRepeated(&queue, batch);
      queue.incSquareCount(batch);
    }
  }
  for (; done < steps; ++done) { square(middle, done + 1 == steps ? LEAD_NONE : middle); }
  probeCuda(cuEventRecord(last.event, stream));
  probeCuda(cuEventSynchronize(last.event));
  float ms{};
  probeCuda(cuEventElapsedTime(&ms, first.event, last.event));

  gpu->canonicalize(data);
  auto result = gpu->readData();
  result.resize(initial.size(), 0);
  std::ofstream output(probeEnv("ECM_PRPLL_PROBE_OUTPUT"), std::ios::binary);
  if (!output.write(reinterpret_cast<const char*>(result.data()), bytes) || !(output.flush())) {
    throw std::runtime_error("could not write the probe residue");
  }
  log("ECM_PRPLL_PROBE p=%u fft=%s length=%u steps=%u scale=%u fused=%d graphs=%d batch=%u total_ms=%.6f us_per_step=%.6f\n",
      p, fft.spec().c_str(), gpu->N, steps, scale, middle == LEAD_WIDTH, gpu->use_graphs,
      batch, ms, 1000.0 * ms / steps);
}
