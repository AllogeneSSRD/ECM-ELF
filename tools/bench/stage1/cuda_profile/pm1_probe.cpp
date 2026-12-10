// SPDX-License-Identifier: GPL-3.0-only
#include "src/cuda/stage1/ntt/prpll_plan_runtime.h"
#include <cudaProfiler.h>
#include <nvtx3/nvToolsExt.h>

using namespace ecm_prpll;

namespace {
constexpr unsigned slice = 16;
constexpr unsigned exponent_pattern = 0xb269;

struct Lane {
    Session gpu;
    Plan plan;
    Graph load, first, step, chunk, last, decode;
    std::vector<int64_t> seed;

    Lane(const fs::path& recipe, const fs::path& file, unsigned device)
        : plan(gpu, recipe, device, true, true, false),
          seed(expand(plan.geometry,readBytes(file,plan.geometry.bytes()))) {
        gpu.prepare(load,{&plan.phases.at("load")});
        gpu.prepare(first,{&plan.phases.at("first3")});
        gpu.prepare(step,{&plan.phases.at("step1")});
        gpu.prepare(last,{&plan.phases.at("last3")});
        gpu.prepare(decode,{&plan.phases.at("decode")});
        std::vector<const Phase*> phases;
        for (unsigned i=0;i<slice;++i) {
            const char* phase = !i ? "first" : i+1==slice ? "last" : "step";
            const char scaling = (exponent_pattern >> (slice-1-i)) & 1u ? '3' : '1';
            phases.push_back(&plan.phases.at(std::string(phase)+scaling));
        }
        gpu.prepare(chunk,phases);
        synchronize();
    }

    void synchronize() const { cuda(cuStreamSynchronize(gpu.stream),"synchronize PRPLL stream"); }

    void restore() const {
        cuda(cuMemcpyHtoD(plan.input.address,seed.data(),plan.input.bytes),"upload residue");
        cuda(cuCtxSynchronize(),"complete residue upload");
        gpu.run(load);
        synchronize();
    }

    void save(const fs::path& path) const {
        cuda(cuMemsetD8Async(plan.checksum.address,0,plan.checksum.bytes,gpu.stream),"reset transpose checksum");
        gpu.run(decode);
        synchronize();
        plan.checkHybrid();
        std::vector<int64_t> words(plan.geometry.n);
        uint64_t checked{};
        cuda(cuMemcpyDtoH(words.data(),plan.input.address,plan.input.bytes),"read residue");
        cuda(cuMemcpyDtoH(&checked,plan.checksum.address,sizeof(checked)),"read checksum");
        if (checked != std::accumulate(words.begin(),words.end(),uint64_t{}))
            throw std::runtime_error("transpose checksum mismatch");
        const auto limit = int64_t{1} << (plan.geometry.maxWordBits()+1);
        if (std::any_of(words.begin(),words.end(),[=](int64_t word) { return word < -limit || word > limit; }))
            throw std::runtime_error("PRPLL exit words exceeded the deferred-carry bound");
        const auto bytes = compact(plan.geometry,words);
        std::ofstream out(path,std::ios::binary);
        if (!out.write(reinterpret_cast<const char*>(bytes.data()),bytes.size()) || !out.flush())
            throw std::runtime_error("cannot write residue");
    }
};

void iterate(const std::vector<std::unique_ptr<Lane>>& lanes,unsigned count,bool profile_step=false) {
    if (profile_step) {
        for (const auto& lane : lanes) lane->gpu.run(lane->first);
        for (const auto& lane : lanes) lane->synchronize();
        cuda(cuProfilerStart(),"begin steppable region");
        for (const auto& lane : lanes) lane->gpu.run(lane->step);
        for (const auto& lane : lanes) lane->synchronize();
        cuda(cuProfilerStop(),"end steppable region");
        for (const auto& lane : lanes) lane->gpu.run(lane->last);
        return;
    }
    for (unsigned i=0;i<count;i+=slice)
        for (const auto& lane : lanes) lane->gpu.run(lane->chunk);
}
}

int main(int argc,char** argv) try {
    if (argc!=8) throw std::invalid_argument("probe PLAN SEED_DIR OUT_DIR DEVICE STEPS LANES PROFILE_MODE");
    const auto device = std::stoul(argv[4]);
    const auto steps = std::stoul(argv[5]);
    const auto count = std::stoul(argv[6]);
    const std::string mode = argv[7];
    if (count<1 || count>2 || (mode!="plain" && mode!="system" && mode!="step") ||
        (mode=="step" ? steps!=3 : !steps || steps%slice))
        throw std::invalid_argument("invalid step count, parallel task count or profiling mode");
    const fs::path seeds=argv[2], output=argv[3];
    std::vector<std::unique_ptr<Lane>> lanes;
    for (unsigned i=0;i<count;++i)
        lanes.push_back(std::make_unique<Lane>(argv[1],seeds/("seed"+std::to_string(i)+".bin"),device));
    auto& primary=lanes.front()->gpu;
    if (count==2 && primary.ctx!=lanes.back()->gpu.ctx) throw std::runtime_error("expected one primary context");
    for (const auto& lane : lanes) lane->restore();
    iterate(lanes,512);
    for (const auto& lane : lanes) lane->synchronize();
    for (const auto& lane : lanes) lane->restore();

    if (mode=="system") nvtxRangePushA("PRPLL timed squares");
    cuda(cuEventRecord(primary.start,primary.stream),"record common start");
    if (count==2) cuda(cuStreamWaitEvent(lanes[1]->gpu.stream,primary.start,0),"align second stream");
    iterate(lanes,steps,mode=="step");
    if (count==2) {
        auto& second=lanes[1]->gpu;
        cuda(cuEventRecord(second.stop,second.stream),"record second stream end");
        cuda(cuStreamWaitEvent(primary.stream,second.stop,0),"join second stream");
    }
    cuda(cuEventRecord(primary.stop,primary.stream),"record final event");
    cuda(cuEventSynchronize(primary.stop),"finish all squares");
    if (mode=="system") nvtxRangePop();
    float ms{};
    cuda(cuEventElapsedTime(&ms,primary.start,primary.stop),"read CUDA elapsed time");
    for (unsigned i=0;i<count;++i) lanes[i]->save(output/("result"+std::to_string(i)+".bin"));
    const auto& plan = lanes.front()->plan;
    std::cout << std::fixed << std::setprecision(6)
              << "pm1_probe: type=" << plan.type << " p=" << plan.geometry.p << " length=" << plan.geometry.n
              << " device=" << device << " steps=" << steps << " tasks=" << count << " graph=" << slice << " device_ms=" << ms
              << " aggregate_iter_s=" << double(steps)*count*1000/ms << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
