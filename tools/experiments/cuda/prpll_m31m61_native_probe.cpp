// SPDX-License-Identifier: GPL-3.0-only
// CUDA Driver replay for the isolated PRPLL 3161 plan exporter.
#include "../../../src/cuda/stage1/ntt/prpll_plan_runtime.h"

using namespace ecm_prpll;

namespace {
unsigned number(std::string_view arg, unsigned min, unsigned max) {
    unsigned result{};
    const auto [end, ec] = std::from_chars(arg.data(), arg.data() + arg.size(), result);
    if (ec != std::errc{} || end != arg.data() + arg.size() || result < min || result > max) {
        throw std::runtime_error("invalid numeric argument");
    }
    return result;
}

// Inspect compiled functions with their actual block size and dynamic shared
// memory. This is a residency limit, not a measurement of achieved occupancy.
void occupancy(const fs::path& directory, unsigned ordinal) {
    Session gpu;
    const Plan plan(gpu, directory, ordinal, true, true, false);
    const auto sms = gpu.attribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
    const auto warp = gpu.attribute(CU_DEVICE_ATTRIBUTE_WARP_SIZE);
    const auto maxWarps = gpu.attribute(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR) / warp;
    std::cout << "phase,kernel,blocks,threads,registers,shared_bytes,local_bytes_per_thread,"
                 "blocks_per_sm,warps_per_sm,occupancy_pct,grid_waves\n";
    for (const auto& [phase, launches] : plan.phases) {
        for (const auto& launch : launches) {
            const auto& p = launch.params;
            const auto attribute = [&](CUfunction_attribute key) {
                int value{};
                cuda(cuFuncGetAttribute(&value, key, p.func), "query PRPLL kernel resources");
                return value;
            };
            const auto threads = p.blockDimX * p.blockDimY * p.blockDimZ;
            const auto blocks = uint64_t(p.gridDimX) * p.gridDimY * p.gridDimZ;
            int active{};
            cuda(cuOccupancyMaxActiveBlocksPerMultiprocessor(&active, p.func, threads, p.sharedMemBytes),
                 "estimate PRPLL kernel occupancy");
            if (!active) throw std::runtime_error("no resident blocks for " + launch.symbol);
            const auto warps = active * ((threads + warp - 1) / warp);
            std::cout << phase << ',' << launch.symbol << ',' << blocks << ',' << threads << ','
                      << attribute(CU_FUNC_ATTRIBUTE_NUM_REGS) << ','
                      << attribute(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES) + p.sharedMemBytes << ','
                      << attribute(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES) << ',' << active << ',' << warps
                      << ',' << 100.0 * warps / maxWarps << ',' << double(blocks) / (active * sms) << '\n';
        }
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc==4 && std::string_view(argv[1])=="--occupancy") {
        occupancy(argv[2], number(argv[3], 0, 63));
        return 0;
    }
    const bool checkCrtBound = argc==9 && std::string_view(argv[8])=="--check-crt-bound";
    if (argc!=8 && !checkCrtBound) {
        throw std::runtime_error("usage: prpll_m31m61_native_probe PLAN INPUT OUTPUT DEVICE STEPS SCALE_PATTERN BATCH [--check-crt-bound] or --occupancy PLAN DEVICE");
    }
    const auto ordinal = number(argv[4], 0, 63);
    const auto steps = number(argv[5], 1, 10000000);
    const std::string pattern = argv[6];
    const auto batch = number(argv[7], 1, 256);
    if (pattern.empty() || pattern.find_first_not_of("13") != std::string::npos || batch % pattern.size()) {
        throw std::runtime_error("scale pattern must contain 1/3 digits and divide the batch length");
    }
    if (fs::weakly_canonical(argv[2]) == fs::weakly_canonical(argv[3])) {
        throw std::runtime_error("input and output must differ");
    }
    Session gpu;
    const Plan plan(gpu, argv[1], ordinal, checkCrtBound);
    const auto& geometry = plan.geometry;
    const auto initial = expand(geometry, readBytes(argv[2], geometry.bytes()));
    Graph load, decode, batchGraph;
    std::map<std::string, Graph> iterations;
    for (const char* phase : {"first1", "first3", "step1", "step3", "last1", "last3", "single1", "single3"}) {
        gpu.prepare(iterations.try_emplace(phase).first->second, {&plan.phases.at(phase)});
    }
    gpu.prepare(load, {&plan.phases.at("load")});
    gpu.prepare(decode, {&plan.phases.at("decode")});
    const auto scale = [&](unsigned step) { return pattern[step % pattern.size()]; };
    std::vector<const Phase*> steady;
    for (unsigned i = 1; i <= batch; ++i) steady.push_back(&plan.phases.at(std::string("step") + scale(i)));
    gpu.prepare(batchGraph, steady);
    cuda(cuStreamSynchronize(gpu.stream), "finish graph upload");

    const auto restore = [&] {
        cuda(cuMemcpyHtoD(plan.input.address, initial.data(), plan.input.bytes), "copy initial residue");
        // Pageable HtoD may return after staging, while the graph uses a nonblocking stream.
        cuda(cuCtxSynchronize(), "finish residue upload");
        gpu.run(load);
    };
    const auto iterate = [&](unsigned count) {
        const auto launch = [&](const char* phase, unsigned i) {
            gpu.run(iterations.at(std::string(phase) + scale(i)));
        };
        if (count == 1) { launch("single", 0); return; }
        launch("first", 0);
        unsigned i = 1;
        for (; i + batch < count; i += batch) gpu.run(batchGraph);
        for (; i + 1 < count; ++i) launch("step", i);
        launch("last", i);
    };
    restore();
    iterate(batch * 2 + 2);
    cuda(cuStreamSynchronize(gpu.stream), "finish warmup");
    restore();
    cuda(cuEventRecord(gpu.start, gpu.stream), "record start event");
    iterate(steps);
    cuda(cuEventRecord(gpu.stop, gpu.stream), "record stop event");
    cuda(cuEventSynchronize(gpu.stop), "finish timed square chain");
    float milliseconds{};
    cuda(cuEventElapsedTime(&milliseconds, gpu.start, gpu.stop), "read square time");

    cuda(cuMemsetD8Async(plan.checksum.address, 0, plan.checksum.bytes, gpu.stream), "reset transpose checksum");
    gpu.run(decode);
    cuda(cuStreamSynchronize(gpu.stream), "finish transpose");
    plan.checkHybrid();
    std::vector<int64_t> words(geometry.n);
    uint64_t checksum{};
    cuda(cuMemcpyDtoH(words.data(), plan.input.address, plan.input.bytes), "read residue words");
    cuda(cuMemcpyDtoH(&checksum, plan.checksum.address, sizeof(checksum)), "read transpose checksum");
    const uint64_t hostSum = std::accumulate(words.begin(), words.end(), uint64_t{0});
    if (hostSum != checksum) {
        std::ostringstream message;
        message << "3161 transpose checksum mismatch (GPU " << std::hex << checksum << ", host " << hostSum << ')';
        throw std::runtime_error(message.str());
    }
    if (checkCrtBound) {
        const auto limit = int64_t{1} << (geometry.maxWordBits()+1);
        if (std::ranges::any_of(words,[=](int64_t word) { return word < -limit || word > limit; })) {
            throw std::runtime_error("3161 exit words exceeded the deferred-carry bound");
        }
    }
    const auto result = compact(geometry, words);
    std::ofstream output(argv[3], std::ios::binary);
    if (!output.write(reinterpret_cast<const char*>(result.data()), result.size()) || !output.flush()) {
        throw std::runtime_error("cannot write residue");
    }
    std::cout << std::fixed << std::setprecision(6) << "ECM_PRPLL_NATIVE_PROBE p=" << geometry.p
              << " length=" << geometry.n << " sm=" << geometry.sm << " device=" << ordinal
              << " buffer_bytes=" << std::accumulate(gpu.buffers.begin(), gpu.buffers.end(), size_t{},
                   [](size_t bytes, Buffer buffer) { return bytes + buffer.bytes; })
              << " steps=" << steps << " scale=" << pattern << " batch=" << batch << " total_ms=" << milliseconds
              << " crt_bound_bits=" << geometry.coefficientBoundBits() << " crt_bound_check=" << checkCrtBound
              << " us_per_step=" << 1000.0 * milliseconds / steps << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
