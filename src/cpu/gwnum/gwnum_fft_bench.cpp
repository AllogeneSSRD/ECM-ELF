#include "gwnum_fft_layout.h"
#include "gwnum_isa_mask.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <future>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

struct Handle {
    gwhandle gw{};
    bool ready = false;
    ~Handle() { if (ready) gwdone(&gw); }
};

void configure(gwhandle& gw, uint64_t length, uint32_t threads, uint32_t ordinal) {
    gwclear_use_benchmarks(&gw);
    gwset_using_polymult(&gw);
    gwset_will_error_check(&gw);
    gwset_minimum_fftlen(&gw, static_cast<unsigned long>(length));
    gwset_num_threads(&gw, threads);
    gw.bench_pick_nth_fft = ordinal;
}

uint64_t next_length(uint64_t exponent, uint64_t minimum_length) noexcept {
    if (exponent < 64 || exponent > UINT32_MAX || minimum_length > UINT32_MAX) return 0;
    ecm_gwnum_isa::ensure_cpu_detected();
    const int available_flags = ecm_gwnum_isa::effective_cpu_flags(CPU_FLAGS);
    if ((available_flags & CPU_SSE2) == 0) return 0;
    Handle root;
    auto& gw = root.gw;
    gwinit(&gw);
    gw.cpu_flags &= available_flags;
    root.ready = true;
    configure(gw, minimum_length, 1, 1);
    if (gwinfo(&gw, 1.0, 2, static_cast<unsigned long>(exponent), -1) ||
        gw.bench_pick_nth_fft || gw.ZERO_PADDED_FFT || gw.FFTLEN < minimum_length)
        return 0;
    return gw.FFTLEN;
}

struct Lane {
    Handle clone;
    gwhandle* gw;
    gwnum value = nullptr, transformed = nullptr;
    std::vector<uint32_t> input;

    Lane(gwhandle& root, bool use_clone, uint64_t exponent, uint32_t seed) : gw(&root) {
        if (use_clone) {
            if (gwclone(&clone.gw, &root)) throw std::runtime_error("Cannot clone benchmark handle");
            clone.ready = true;
            gw = &clone.gw;
        }
        input.resize(static_cast<size_t>((exponent - 1) / 32));
        value = gwalloc(gw);
        transformed = gwalloc(gw);
        if (!value || !transformed) {
            if (value) gwfree(gw, value);
            if (transformed) gwfree(gw, transformed);
            throw std::bad_alloc();
        }
        std::minstd_rand random(seed);
        for (auto& word : input) word = (static_cast<uint32_t>(random()) << 1) ^ random();
        binarytogw(gw, input.data(), static_cast<uint32_t>(input.size()), value);
        pair();
    }
    ~Lane() { gwfree(gw, transformed); gwfree(gw, value); }

    void pair() const { gwfft(gw, value, transformed); gwunfft(gw, transformed, value); }

    double verify() const {
        const auto error = gw_get_maxerr(gw);
        if (gw_test_for_error(gw) || !std::isfinite(error) || error > 0.40)
            throw std::runtime_error("GWNUM benchmark roundoff exceeds the Stage2 limit");
        std::vector<uint32_t> output(input.size() + 2);
        const auto words = gwtobinary(gw, value, output.data(), static_cast<uint32_t>(output.size()));
        if (words < 0 || !std::equal(input.begin(), input.end(), output.begin()) ||
            std::any_of(output.begin() + input.size(), output.end(), [](uint32_t word) { return word != 0; }))
            throw std::runtime_error("GWNUM benchmark FFT round trip changed the residue");
        return error;
    }
};

int measure(const ecm_gw_fft_request* r, ecm_gw_fft_sample* sample, char* error, uint32_t size) noexcept {
    try {
        if (!r || !sample || !r->length || r->length > UINT32_MAX || r->exponent < 64 ||
            r->exponent > UINT32_MAX || !r->ordinal || r->ordinal > 256 || !r->threads || r->threads > 1024 ||
            r->concurrent > 1 || !std::isfinite(r->seconds) || r->seconds < 0 || r->seconds > 60)
            throw std::invalid_argument("Invalid GWNUM FFT benchmark request");
        *sample = {};
        ecm_gwnum_isa::ensure_cpu_detected();
        const int available_flags = ecm_gwnum_isa::effective_cpu_flags(CPU_FLAGS);
        if ((available_flags & CPU_SSE2) == 0)
            throw std::runtime_error(ecm_gwnum_isa::kSse2DisabledMessage);
        Handle root;
        auto& gw = root.gw;
        gwinit(&gw);
        gw.cpu_flags &= available_flags;
        root.ready = true;
        configure(gw, r->length, r->concurrent ? 1 : r->threads, r->ordinal);
        if (gwsetup(&gw, 1.0, 2, static_cast<unsigned long>(r->exponent), -1) ||
            gw.FFTLEN != r->length || gw.bench_pick_nth_fft || gw.ZERO_PADDED_FFT || gw.GENERAL_MMGW_MOD)
            return 0;
        sample->layout = gw_fft_layout(gw, r->ordinal);
        if (!r->seconds) return 1;
        gwerror_checking(&gw, 1);
        gwuser_init_FFT1(&gw);
        std::vector<std::unique_ptr<Lane>> lanes;
        const auto count = r->concurrent ? r->threads : 1u;
        for (uint32_t i = 0; i < count; ++i)
            lanes.push_back(std::make_unique<Lane>(gw, i != 0, r->exponent, i + 42));

        Clock::time_point deadline;
        const auto measure_lane = [&](size_t index) {
            uint64_t pairs = 0;
            do { lanes[index]->pair(); ++pairs; }
            while (Clock::now() < deadline && !(r->stop && r->stop()));
            return pairs;
        };
        std::promise<void> start;
        const auto gate = start.get_future().share();
        std::vector<std::future<uint64_t>> work;
        try {
            for (uint32_t i = 1; i < count; ++i)
                work.push_back(std::async(std::launch::async, [&, i] { gate.wait(); return measure_lane(i); }));
        } catch (...) {
            start.set_value();
            throw;
        }
        const auto begin = Clock::now();
        deadline = begin + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(r->seconds));
        start.set_value();
        auto pairs = measure_lane(0);
        for (auto& result : work) pairs += result.get();
        const auto elapsed = std::chrono::duration<double>(Clock::now() - begin).count();
        if (r->stop && r->stop()) throw std::runtime_error("GWNUM FFT benchmark interrupted");
        for (const auto& lane : lanes) sample->max_roundoff = std::max(sample->max_roundoff, lane->verify());
        sample->transforms_per_second = 2.0 * pairs / elapsed;
        return 1;
    } catch (const std::exception& failure) {
        if (error && size) std::snprintf(error, size, "%s", failure.what());
    } catch (...) {
        if (error && size) std::snprintf(error, size, "GWNUM FFT benchmark failed");
    }
    return -1;
}
}

extern "C" __declspec(dllexport) const ecm_gw_fft_api* ecm_gw_fft_get_api(uint32_t abi) noexcept {
    static std::mutex cpu_mutex;
    static char cpu_buf[256]{};
    const auto refresh_cpu = [](uint32_t) {
        std::lock_guard<std::mutex> lock(cpu_mutex);
        ecm_gwnum_isa::ensure_cpu_detected();
        std::string brand(CPU_BRAND);
        const auto last = brand.find_last_not_of(' ');
        if (last != std::string::npos) brand.erase(last + 1);
        else brand.clear();
        const int flags = ecm_gwnum_isa::effective_cpu_flags(CPU_FLAGS);
        const std::string text = brand + "/" + std::to_string(flags);
        std::snprintf(cpu_buf, sizeof(cpu_buf), "%s", text.c_str());
    };
    static const bool registered = [&] {
        ecm_platform::register_cpu_isa_observer(refresh_cpu);
        return true;
    }();
    (void)registered;
    refresh_cpu(ecm_platform::current_cpu_isa_allowed_mask());
    static const ecm_gw_fft_api api{1, sizeof(api), ECM_GW_FFT_BUILD, cpu_buf, measure};
    static const ecm_gw_fft_api_v2 api_v2{
        {2, sizeof(api_v2), ECM_GW_FFT_BUILD, cpu_buf, measure}, next_length};
    if (abi == 2) return &api_v2.base;
    return abi == api.abi ? &api : nullptr;
}
