// SPDX-License-Identifier: GPL-3.0-only
#include "pm1_prpll.h"
#include "pm1_replay.h"
#include "prpll_plan_runtime.h"
#include "ladder.h"
#include "ecm/platform/logging.h"
#include <array>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace ecm_mersenne_ntt {
namespace {
using namespace pm1_detail;

std::filesystem::path plan_path(int device,unsigned p,unsigned type) {
#ifdef _WIN32
    const wchar_t* root = _wgetenv(L"ECM_PRPLL_PLAN_DIR");
#else
    const char* root = std::getenv("ECM_PRPLL_PLAN_DIR");
#endif
    if (!root || !*root) throw std::invalid_argument("set ECM_PRPLL_PLAN_DIR for P-1 NTT types 71 and 74");
    return std::filesystem::path(root)/std::to_string(device)/std::to_string(type)/std::to_string(p);
}

class PrpllLane {
    ecm_prpll::Session gpu;
    ecm_prpll::Plan plan;
    std::array<CUdeviceptr,SlotCount> slots{};
    std::map<std::pair<Slot,Slot>,std::unique_ptr<ecm_prpll::Graph>> products;
    std::array<std::unique_ptr<ecm_prpll::Graph>,SlotCount> loads,reads;
    std::map<unsigned,std::unique_ptr<ecm_prpll::Graph>> iterations;
    const bool graph_iterations;

    using Phase = ecm_prpll::Phase;
    const Phase* phase(const std::string& name) const { return &plan.phases.at(name); }

    void graph(std::unique_ptr<ecm_prpll::Graph>& target,const std::vector<const Phase*>& phases,
               const std::map<CUdeviceptr,CUdeviceptr>& bindings = {}) {
        auto fresh = std::make_unique<ecm_prpll::Graph>();
        gpu.prepare(*fresh,phases,bindings);
        target = std::move(fresh);
    }

public:
    PrpllLane(int device,unsigned p,unsigned type,bool use_graph)
        : plan(gpu,plan_path(device,p,type),device,true,true), graph_iterations(use_graph) {
        if (plan.type!=type || plan.geometry.p!=p || !plan.current.address || !plan.right.address)
            throw std::runtime_error("PRPLL plan identity does not match the P-1 task");
        slots[Current] = plan.current.address;
        slots[Scratch] = plan.right.address;
        for (Slot slot : {BlockStart,Product,BlockEnd,Left,PowerBase}) {
            ecm_prpll::Buffer b{0,plan.current.bytes};
            ecm_prpll::cuda(cuMemAlloc(&b.address,b.bytes),"allocate PRPLL checkpoint slot");
            gpu.buffers.push_back(b);
            slots[slot] = b.address;
        }
    }

    bool guarded() const { return !plan.hybridFlags.empty(); }

    void upload(Slot slot,const std::vector<uint32_t>& value) {
        const auto& g = plan.geometry;
        std::vector<uint8_t> bytes(g.bytes());
        std::memcpy(bytes.data(),value.data(),bytes.size());
        auto words = ecm_prpll::expand(g,bytes);
        auto& load = loads[slot];
        if (!load) graph(load,{phase("load")},{{plan.current.address,slots[slot]}});
        ecm_prpll::cuda(cuStreamSynchronize(gpu.stream),"finish PRPLL work before residue upload");
        ecm_prpll::cuda(cuMemcpyHtoD(plan.input.address,words.data(),plan.input.bytes),"upload PRPLL residue");
        ecm_prpll::cuda(cuCtxSynchronize(),"finish PRPLL residue upload");
        gpu.run(*load);
    }

    std::vector<uint32_t> download(Slot slot) {
        auto& read = reads[slot];
        if (!read) graph(read,{phase("decode")},{{plan.current.address,slots[slot]}});
        ecm_prpll::cuda(cuMemsetD8Async(plan.checksum.address,0,plan.checksum.bytes,gpu.stream),"reset PRPLL checksum");
        gpu.run(*read);
        ecm_prpll::cuda(cuStreamSynchronize(gpu.stream),"finish PRPLL residue decode");
        plan.checkHybrid();
        std::vector<int64_t> words(plan.geometry.n);
        uint64_t checksum{};
        ecm_prpll::cuda(cuMemcpyDtoH(words.data(),plan.input.address,plan.input.bytes),"read PRPLL words");
        ecm_prpll::cuda(cuMemcpyDtoH(&checksum,plan.checksum.address,sizeof(checksum)),"read PRPLL checksum");
        if (std::accumulate(words.begin(),words.end(),uint64_t{})!=checksum)
            throw std::runtime_error("PRPLL residue checksum mismatch");
        const auto limit = int64_t{1} << (plan.geometry.maxWordBits()+1);
        if (std::any_of(words.begin(),words.end(),[=](int64_t word) { return word < -limit || word > limit; }))
            throw std::runtime_error("PRPLL exit words exceeded the deferred-carry bound");
        const auto bytes = ecm_prpll::compact(plan.geometry,words);
        std::vector<uint32_t> residue((plan.geometry.p+31)/32);
        std::memcpy(residue.data(),bytes.data(),bytes.size());
        return residue;
    }

    void copy(Slot dest,Slot source) const {
        if (dest!=source) ecm_prpll::cuda(cuMemcpyDtoDAsync(slots[dest],slots[source],plan.current.bytes,gpu.stream),
                                         "copy PRPLL register");
    }

    void multiply(Slot dest,Slot left,Slot right) {
        if (right==dest) {
            copy(Scratch,right);
            right = Scratch;
        }
        copy(dest,left);
        auto& product = products[{dest,right}];
        if (!product) graph(product,{phase("multiply")},
                            {{plan.current.address,slots[dest]},{plan.right.address,slots[right]}});
        gpu.run(*product);
    }

    void step(unsigned pattern,unsigned width,bool extension) {
        if (extension) {
            while (width) {
                step(0,1,false);
                if ((pattern >> --width)&1u) multiply(Current,Current,PowerBase);
            }
            return;
        }
        if (!graph_iterations) {
            gpu.runDirect(*phase(pattern ? "single3" : "single1"));
            return;
        }
        auto& chain = iterations[(1u << width)|pattern];
        if (!chain) {
            std::vector<const Phase*> phases;
            for (unsigned i=0; i<width; ++i) {
                const char* name = width==1 ? "single" : !i ? "first" : i+1==width ? "last" : "step";
                phases.push_back(phase(std::string(name)+(((pattern >> (width-i-1))&1) ? '3' : '1')));
            }
            graph(chain,phases);
        }
        gpu.run(*chain);
    }
};
}

unsigned pm1_prpll_length(int device,unsigned p,const ecm_stage1::Stage1NttOptions& options) {
    const auto directory = plan_path(device,p,options.type_pm1);
    std::ifstream input(directory/"plan.txt");
    if (!input) throw std::runtime_error("missing P-1 PRPLL plan: "+directory.u8string());
    const auto plan = ecm_prpll::readHeader(input);
    if (!plan.production || plan.type!=options.type_pm1 || plan.geometry.p!=p ||
        (options.length && options.length!=plan.geometry.n))
        throw std::runtime_error("P-1 PRPLL plan does not match the configured type, exponent or length");
    if (p > ecm_stage1::pm1_ntt_max_exponent || !plan.fits(true) ||
        (options.bpw && plan.geometry.maxWordBits()>options.bpw))
        throw std::runtime_error("P-1 PRPLL plan exceeds the centered CRT bound or configured bit-width limit; "
                                 "wide FFT323161 requires a guarded V3 plan");
    return plan.geometry.n;
}

Pm1Progress pm1_prpll_stage1(int device,unsigned p,const std::vector<uint32_t>& exponent,
                            Pm1Progress start,const ecm_stage1::Stage1NttOptions& options,
                            const std::function<bool(const Pm1Progress&)>& verified,
                            const std::vector<uint32_t>* extension_base,
                            const std::function<void(const Plan&)>& ready) {
    const unsigned length = pm1_prpll_length(device,p,options);
    const unsigned words = (p+31)/32;
    if (!start.k || start.k>exponent_bits(exponent) || start.residue.size()!=words ||
        (extension_base && extension_base->size()!=words) ||
        std::none_of(start.residue.begin(),start.residue.end(),[](uint32_t w) { return w!=0; }))
        throw std::invalid_argument("invalid PRPLL P-1 Stage1 checkpoint");
    if (options.window > int(pm1_max_graph_bits))
        throw std::invalid_argument("P-1 PRPLL supports at most four graph bits");
    const unsigned graph_bits = options.window<0 ? pm1_max_graph_bits : unsigned(options.window);
    bool guarded = false;
    std::string failure;
    try {
        PrpllLane lane(device,p,options.type_pm1,graph_bits!=0);
        guarded = lane.guarded();
        auto base = extension_base ? *extension_base : std::vector<uint32_t>(words);
        if (!extension_base) base[0] = 3;
        lane.upload(PowerBase,base);
        lane.upload(Current,start.residue);
        if (ready) {
            Plan plan{};
            plan.length = plan.digits = length;
            plan.bpw = (p+length-1)/length;
            plan.window = graph_bits;
            plan.weighted = true;
            plan.pm1_type = options.type_pm1;
            plan.source = guarded ? "prpll-guarded" : "prpll";
            ready(plan);
        }
        replay(exponent,start,verified,std::max(1u,graph_bits),
               [&](unsigned pattern,unsigned width) { lane.step(pattern,width,extension_base!=nullptr); },
               [&](Slot dest,Slot source) { lane.copy(dest,source); },
               [&](Slot dest,Slot left,Slot right) { lane.multiply(dest,left,right); },
               [&](Slot source) { return lane.download(source); },
               [&](const auto& value) { lane.upload(Current,value); });
        return start;
    } catch (const ecm_prpll::HybridRejected& error) {
        ++start.errors;
        failure = error.what();
    } catch (const GerbiczFailure& error) {
        if (!guarded) throw;
        failure = error.what();
    }
    ecm_ts_fprintf(stdout,"P-1 M%u switching from guarded FFT323161 to Goldilocks at verified k=%llu (%s)\n",
                   p,static_cast<unsigned long long>(start.k),failure.c_str());
    auto fallback = options;
    fallback.type_pm1 = 1;
    fallback.length = fallback.bpw = 0;
    return pm1_stage1(device,p,exponent,std::move(start),fallback,verified,extension_base,ready);
}
}
