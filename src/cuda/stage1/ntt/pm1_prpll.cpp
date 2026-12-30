// SPDX-License-Identifier: GPL-3.0-only
#include "pm1_prpll.h"
#include "common/stage1/ntt/pm1_replay.h"
#include "prpll_builtin.h"
#include "prpll_cache.h"
#include "prpll_plan_runtime.h"
#include "ladder.h"
#include "ecm/platform/logging.h"
#include "ecm/stage1/prpll_length.h"
#include <array>
#include <cstring>
#include <memory>
#include "common/prpcf/chain.h"
#include "tune.h"
#include <cuda_runtime_api.h>
#include <chrono>
#include <iostream>

namespace ecm_mersenne_ntt {
namespace {
using namespace pm1_detail;

PrpllCandidate describe(const std::filesystem::path& directory, unsigned p,
                        const ecm_stage1::Stage1NttOptions& options, const PrpllRecipe& recipe, unsigned type) {
    std::ifstream input(directory / "plan.txt");
    const auto plan = ecm_prpll::readHeader(input);
    const auto& g = plan.geometry;
    if (plan.type != type || g.p != p || g.n != prpll_recipe_length(recipe.fft) ||
        !plan.fits(true) || (options.bpw && g.maxWordBits() > options.bpw))
        throw std::runtime_error("PRPLL plan does not match the configured recipe or arithmetic bounds");
    const auto cap = ecm_stage1::prpll_bounds(plan.type, g.n, options.bpw).max;
    const auto limit = plan.guardedMaxExp ? std::min<uint64_t>(plan.guardedMaxExp, cap) : cap;
    size_t buffer_bytes = 5ull * g.n * sizeof(int64_t);
    size_t shared_bytes = 0;
    for (size_t i = 0; i < plan.buffers; ++i) {
        size_t bytes{};
        bool initialized{};
        if (!(input >> bytes >> initialized) || !bytes || bytes > SIZE_MAX - buffer_bytes)
            throw std::runtime_error("invalid PRPLL plan buffer sizes");
        buffer_bytes += bytes;
        if (initialized) shared_bytes += bytes;
    }
    return {p, plan.type, g.n, g.maxWordBits(),
            unsigned(limit), buffer_bytes, shared_bytes,
            directory.filename().u8string(), recipe.fft, recipe.uses, directory};
}

std::string default_sm89_pm1_uses(int device, unsigned type, const std::string& fft) {
    if (type != prpll_323161) return "INPLACE=1";
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
        major * 10 + minor != 89)
        return "INPLACE=1";
    std::string uses = "INPLACE=1,NTT_WEIGHT_TABLE=1,L1CUDA=3";
    const unsigned swizzle = prpll_lds_swizzle_mask(device, fft, uses);
    if (swizzle & 1u) uses += ",LDS_SWIZZLE_W=1";
    if (swizzle & 2u) uses += ",LDS_SWIZZLE_H=1";
    return uses;
}

PrpllCandidate native_plan(int device, unsigned p, const ecm_stage1::Stage1NttOptions& options,
                           bool fallback, PrpllPlanKind kind) {
    const auto type = prpll_plan_type(options, kind);
    const auto build = [&](const PrpllRecipe& recipe) {
        const auto path = cache_prpll_recipe(device, p, recipe, options, kind);
        if (!options.prpll_plan.empty() && path.filename().u8string() != options.prpll_plan)
            throw std::runtime_error("PRPLL plan changed during tuning");
        return describe(path, p, options, recipe, type);
    };
    std::string error = "no legal short-carry PRPLL shape for this exponent and length";
    if (!options.prpll_fft.empty()) {
        if (!fallback) return build({options.prpll_fft, options.prpll_uses});
        try { return build({options.prpll_fft, options.prpll_uses}); }
        catch (const std::exception& e) { error = e.what(); }
    }
    for (auto recipe : prpll_recipes(type, p, options.length, options.bpw)) {
        if (kind == PrpllPlanKind::Pm1 && options.prpll_uses.empty() && recipe.uses == "INPLACE=1")
            recipe.uses = default_sm89_pm1_uses(device, type, recipe.fft);
        if (recipe.fft == options.prpll_fft && recipe.uses == options.prpll_uses) continue;
        try { return build(recipe); }
        catch (const std::exception& e) { error = e.what(); }
    }
    throw std::runtime_error(error);
}

class PrpllLane {
    ecm_prpll::Session gpu;
    ecm_prpll::Plan plan;
    static constexpr unsigned max_slots = SlotCount + ecm_prpcf::fold_max_slots - ecm_prpcf::fold_base_slots;
    std::array<CUdeviceptr,max_slots> slots{};
    std::vector<CUdeviceptr> window_slots;
    CUdeviceptr window_spec_binding = 0;
    bool window_spectral = false;
    std::unique_ptr<ecm_prpll::Graph> window_forward;
    std::map<unsigned,std::unique_ptr<ecm_prpll::Graph>> window_products;
    size_t extra_budget = SIZE_MAX;
    std::map<std::pair<Slot,Slot>,std::unique_ptr<ecm_prpll::Graph>> products;
    std::array<std::unique_ptr<ecm_prpll::Graph>,max_slots> loads,reads;
    std::map<unsigned,std::unique_ptr<ecm_prpll::Graph>> iterations;
    std::map<unsigned,std::unique_ptr<ecm_prpll::DynamicStepGraph>> dynamic_steps;
    static constexpr unsigned pace_slots = 2;
    std::array<CUevent, pace_slots> pace_events{};
    unsigned pace_idx = 0;
    const unsigned batch_lanes;
    const bool graph_iterations;
    const bool chained_lead_width;
    std::unique_ptr<int64_t,decltype(&cuMemFreeHost)> transfer{nullptr,&cuMemFreeHost};

    static std::shared_ptr<ecm_prpll::PlanAssets> shared_assets(int device, const PrpllCandidate& candidate) {
        if (candidate.type != prpll_3161) return {};
        static std::mutex mutex;
        static std::map<std::pair<int, std::string>, std::weak_ptr<ecm_prpll::PlanAssets>> pool;
        std::lock_guard<std::mutex> lock(mutex);
        auto& weak = pool[{device, candidate.directory.u8string()}];
        auto ptr = weak.lock();
        if (!ptr) {
            ptr = std::make_shared<ecm_prpll::PlanAssets>();
            weak = ptr;
        }
        return ptr;
    }

    using Phase = ecm_prpll::Phase;
    const Phase* phase(const std::string& name) const { return &plan.phases.at(name); }

    void graph(std::unique_ptr<ecm_prpll::Graph>& target,const std::vector<const Phase*>& phases,
               const std::map<CUdeviceptr,CUdeviceptr>& bindings = {}) {
        auto fresh = std::make_unique<ecm_prpll::Graph>();
        gpu.prepare(*fresh,phases,bindings);
        target = std::move(fresh);
    }

public:
    PrpllLane(int device, const PrpllCandidate& candidate, const ecm_stage1::Stage1NttOptions& options)
        : plan(gpu,candidate.directory,device,true,true,options.prpll_l2,
               shared_assets(device, candidate),
               std::max(1u,options.max_batch),true),
          batch_lanes(std::max(1u,options.max_batch)),
          graph_iterations(options.window!=0),
          chained_lead_width(plan.phases.count("first1") && plan.phases.count("first3") &&
                             plan.phases.count("step1") && plan.phases.count("step3") &&
                             plan.phases.count("last1") && plan.phases.count("last3")) {
        if (plan.type!=candidate.type || plan.geometry.p!=candidate.p || !plan.current.address || !plan.right.address)
            throw std::runtime_error("PRPLL plan identity does not match the P-1 task");
        slots[Current] = plan.current.address;
        slots[Scratch] = plan.right.address;
        if (options.memory_mib) {
            const auto budget = size_t(options.memory_mib)*1024*1024 / std::max(1u,options.max_batch);
            extra_budget = budget - std::min(budget,candidate.buffer_bytes);
        }
        for (Slot slot : {BlockStart,Product,BlockEnd,Left,PowerBase}) {
            ecm_prpll::Buffer b{0,plan.current.bytes};
            ecm_prpll::cuda(cuMemAlloc(&b.address,b.bytes),"allocate PRPLL checkpoint slot");
            gpu.buffers.push_back(b);
            slots[slot] = b.address;
        }
        void* host = nullptr;
        ecm_prpll::cuda(cuMemAllocHost(&host,plan.input.bytes+sizeof(uint64_t)+
                       plan.hybridFlags.size()*sizeof(uint32_t)), "allocate pinned PRPLL residue buffer");
        transfer.reset(static_cast<int64_t*>(host));
        if (batch_lanes > 1) {
            for (auto& ev : pace_events)
                ecm_prpll::cuda(cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING), "create PRPLL pacing event");
        }
    }

    ~PrpllLane() {
        cuStreamSynchronize(gpu.stream);
        for (auto& ev : pace_events) if (ev) cuEventDestroy(ev);
    }

    bool guarded() const { return !plan.hybridFlags.empty(); }
    unsigned reserve_fold(unsigned count) {
        unsigned capacity = ecm_prpcf::fold_base_slots;
        if (count <= capacity) return capacity;
        size_t free = 0, total = 0;
        ecm_prpll::cuda(cuMemGetInfo(&free,&total),"query PRPLL proof budget");
        extra_budget = std::min(extra_budget,memory_budget(free,0));
        for (unsigned i=SlotCount; capacity<count && i<max_slots; ++i) {
            if (!slots[i]) {
                ecm_prpll::Buffer b{0,plan.current.bytes};
                if (b.bytes > extra_budget) break;
                const auto status = cuMemAlloc(&b.address,b.bytes);
                if (status == CUDA_ERROR_OUT_OF_MEMORY) break;
                ecm_prpll::cuda(status,"allocate PRPLL proof slot");
                gpu.buffers.push_back(b);
                slots[i] = b.address;
                extra_budget -= b.bytes;
            }
            ++capacity;
        }
        return capacity;
    }
    cudaStream_t stream() const { return reinterpret_cast<cudaStream_t>(gpu.stream); }
    void upload(Slot slot,const std::vector<uint32_t>& value) {
        const auto& g = plan.geometry;
        std::vector<uint8_t> bytes(g.bytes());
        std::memcpy(bytes.data(),value.data(),bytes.size());
        auto words = ecm_prpll::expand(g,bytes);
        auto& load = loads[slot];
        if (!load) graph(load,{phase("load")},{{plan.current.address,slots[slot]}});
        ecm_prpll::cuda(cuStreamSynchronize(gpu.stream),"finish PRPLL work before residue upload");
        std::copy(words.begin(),words.end(),transfer.get());
        ecm_prpll::cuda(cuMemcpyHtoDAsync(plan.input.address,transfer.get(),plan.input.bytes,gpu.stream),
                       "upload PRPLL residue");
        gpu.run(*load);
    }

    std::vector<uint32_t> download(Slot slot) {
        auto& read = reads[slot];
        if (!read) graph(read,{phase("decode")},{{plan.current.address,slots[slot]}});
        ecm_prpll::cuda(cuMemsetD8Async(plan.checksum.address,0,plan.checksum.bytes,gpu.stream),"reset PRPLL checksum");
        gpu.run(*read);
        auto* checksum = transfer.get()+plan.geometry.n;
        auto* flags = reinterpret_cast<uint32_t*>(checksum+1);
        const auto fetch = [&](void* dest,CUdeviceptr source,size_t bytes) {
            ecm_prpll::cuda(cuMemcpyDtoHAsync(dest,source,bytes,gpu.stream),"read PRPLL residue or check");
        };
        fetch(transfer.get(),plan.input.address,plan.input.bytes);
        fetch(checksum,plan.checksum.address,sizeof(*checksum));
        for (size_t i=0;i<plan.hybridFlags.size();++i)
            fetch(flags+i,plan.hybridFlags[i],sizeof(*flags));
        ecm_prpll::cuda(cuStreamSynchronize(gpu.stream),"finish PRPLL residue decode");
        if (std::any_of(flags,flags+plan.hybridFlags.size(),[](uint32_t flag) { return flag!=0; }))
            throw ecm_prpll::HybridRejected();
        std::vector<int64_t> words(transfer.get(),checksum);
        if (std::accumulate(words.begin(),words.end(),uint64_t{})!=uint64_t(*checksum))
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

    // Allocate and precompute odd powers base^1, base^3, ..., base^(2^w - 1) in device memory,
    // preferring pre-transformed LEAD_MIDDLE FFT spectra (windowForward/windowMul) when available
    // so each window multiply skips the right-hand forward FFT.
    unsigned prepare_window_table(unsigned requested_w) {
        if (requested_w == 1) return 1;
        unsigned w = requested_w >= 2 ? std::min(requested_w, 8u) : 6u;
        // Identify the read-only spectrum buffer (buf2) recorded as arg 0 of windowForward's fftP.
        // Guard against old cached plans where buf1 (plan.hot) was used and aliases buf3 in INPLACE mode.
        CUdeviceptr spec_addr = 0;
        if (plan.phases.count("windowForward") && plan.phases.count("windowMul")) {
            const auto& wf = plan.phases.at("windowForward");
            if (!wf.empty() && !wf[0].args.empty() && (wf[0].bufferArgs & 1u)) {
                const CUdeviceptr candidate_addr = wf[0].args[0];
                if (candidate_addr && candidate_addr != plan.hot.address)
                    spec_addr = candidate_addr;
            }
        }
        const bool can_spectral = spec_addr && plan.hot.bytes;
        const size_t slot_bytes = can_spectral ? plan.hot.bytes : plan.current.bytes;
        size_t free_mem = 0, total_mem = 0;
        ecm_prpll::cuda(cuMemGetInfo(&free_mem, &total_mem), "query PRPLL window table VRAM");
        const size_t max_table_bytes = std::min<size_t>(256ull * 1024 * 1024, free_mem / 4);
        while (w > 2 && (size_t(1u << (w - 1)) * slot_bytes) > max_table_bytes)
            --w;
        const unsigned table_size = 1u << (w - 1);
        if (size_t(table_size) * slot_bytes > max_table_bytes)
            return 1;
        window_spectral = can_spectral;
        window_spec_binding = spec_addr;
        window_slots.reserve(table_size);
        for (unsigned k = 0; k < table_size; ++k) {
            ecm_prpll::Buffer b{0, slot_bytes};
            const auto st = cuMemAlloc(&b.address, b.bytes);
            if (st == CUDA_ERROR_OUT_OF_MEMORY) return 1;
            ecm_prpll::cuda(st, "allocate PRPLL sliding-window slot");
            gpu.buffers.push_back(b);
            window_slots.push_back(b.address);
        }
        auto store_window = [&](unsigned idx, Slot src) {
            if (window_spectral) {
                if (!window_forward) {
                    graph(window_forward, {phase("windowForward")},
                          {{plan.right.address, slots[BlockStart]}});
                }
                if (src != BlockStart) copy(BlockStart, src);
                gpu.run(*window_forward);
                ecm_prpll::cuda(cuMemcpyDtoDAsync(window_slots[idx], window_spec_binding, slot_bytes, gpu.stream),
                                "store PRPLL window spectrum");
            } else {
                ecm_prpll::cuda(cuMemcpyDtoDAsync(window_slots[idx], slots[src], slot_bytes, gpu.stream),
                                "store PRPLL window residue");
            }
        };
        store_window(0, PowerBase);
        if (table_size > 1) {
            multiply(BlockEnd, PowerBase, PowerBase);
            copy(BlockStart, PowerBase);
            for (unsigned k = 1; k < table_size; ++k) {
                multiply(BlockStart, BlockStart, BlockEnd);
                store_window(k, BlockStart);
            }
        }
        return w;
    }

    void multiply_window(unsigned idx) {
        auto& product = window_products[idx];
        if (!product) {
            if (window_spectral) {
                graph(product, {phase("windowMul")},
                      {{plan.current.address, slots[Current]},
                       {window_spec_binding, window_slots[idx]}});
            } else {
                graph(product, {phase("multiply")},
                      {{plan.current.address, slots[Current]},
                       {plan.right.address, window_slots[idx]}});
            }
        }
        gpu.run(*product);
    }

    void step(unsigned pattern,unsigned width,bool extension,Pm1Boundary boundary={}) {
        if (extension) {
            while (width) {
                step(0,1,false);
                if ((pattern >> --width)&1u) multiply(Current,Current,PowerBase);
            }
            return;
        }
        if (!graph_iterations) {
            while (width) {
                const bool bit = (pattern >> --width) & 1u;
                gpu.runDirect(*phase(bit ? "single3" : "single1"));
            }
            return;
        }
        if (!chained_lead_width || (boundary.first && boundary.last && width == 1)) {
            while (width) {
                const unsigned take = std::min(width, pm1_max_graph_bits);
                const unsigned sub = (pattern >> (width - take)) & ((1u << take) - 1u);
                gpu.run(iteration(sub, take, {}));
                width -= take;
            }
            return;
        }
        // Keep the fused carry output in the FFT input buffers across graph launches
        // for both Type 71 and Type 74. Share all interior graphs and use a single
        // dynamically-patched CUgraphExec for widths > 4 (up to 32 steps per launch).
        if (boundary.first) {
            --width;
            gpu.run(iteration((pattern >> width) & 1u, 1, {true, false}));
            pattern &= width >= 32 ? ~0u : ((1u << width) - 1u);
        }
        const unsigned interior = boundary.last ? (width > 1 ? width - 1 : 0) : width;
        if (interior) {
            const unsigned interior_pattern = boundary.last ? (pattern >> 1) : pattern;
            if (interior > pm1_max_graph_bits) {
                auto& dg = dynamic_steps[interior];
                if (!dg) {
                    auto fresh = std::make_unique<ecm_prpll::DynamicStepGraph>();
                    if (gpu.prepareDynamic(*fresh, *phase("step1"), *phase("step3"), interior))
                        dg = std::move(fresh);
                }
                if (dg) {
                    if (batch_lanes > 1) {
                        // Keep at most 2 in-flight step graphs per stream so concurrent lanes
                        // interleave finely on the GPU (hiding carryFused spin & tail waves)
                        // instead of one stream flooding the WDDM queue for hundreds of ms.
                        CUevent ev = pace_events[pace_idx];
                        pace_idx = (pace_idx + 1) % pace_slots;
                        if (cuEventQuery(ev) == CUDA_ERROR_NOT_READY)
                            ecm_prpll::cuda(cuEventSynchronize(ev), "pace PRPLL multi-lane stream");
                        gpu.runDynamic(*dg, interior_pattern);
                        ecm_prpll::cuda(cuEventRecord(ev, gpu.stream), "record PRPLL pacing event");
                    } else {
                        gpu.runDynamic(*dg, interior_pattern);
                    }
                } else {
                    unsigned rem = interior;
                    while (rem) {
                        const unsigned take = std::min(rem, pm1_max_graph_bits);
                        const unsigned sub = (interior_pattern >> (rem - take)) & ((1u << take) - 1u);
                        gpu.run(iteration(sub, take, {false, false}));
                        rem -= take;
                    }
                }
            } else {
                gpu.run(iteration(interior_pattern, interior, {false, false}));
            }
        }
        if (boundary.last) {
            gpu.run(iteration(pattern & 1u, 1, {false, true}));
        }
    }

    void prepare_iterations(unsigned window) {
        const unsigned capped = std::min(window, pm1_max_graph_bits);
        for (unsigned bits=1; bits<=capped; ++bits) {
            for (unsigned pattern=0; pattern<(1u<<bits); ++pattern) {
                iteration(pattern,bits,{});
                if (!chained_lead_width) continue;
                iteration(pattern,bits,{false,false});
                if (bits==1) {
                    iteration(pattern,1,{true,false});
                    iteration(pattern,1,{false,true});
                }
            }
        }
    }

private:
    const ecm_prpll::Graph& iteration(unsigned pattern,unsigned width,Pm1Boundary boundary) {
        const unsigned key = (1u<<width) | pattern;
        const unsigned ends = unsigned(boundary.first) | (unsigned(boundary.last)<<1);
        auto& chain = iterations[(key<<2) | ends];
        if (!chain) {
            std::vector<const Phase*> phases;
            for (unsigned i=0; i<width; ++i) {
                const bool first = boundary.first && i==0;
                const bool last = boundary.last && i+1==width;
                const char* name = first ? (last ? "single" : "first") : last ? "last" : "step";
                phases.push_back(phase(std::string(name)+(((pattern >> (width-i-1))&1) ? '3' : '1')));
            }
            graph(chain,phases);
        }
        return *chain;
    }
};
}

PrpllCandidate pm1_prpll_plan(int device, unsigned p, const ecm_stage1::Stage1NttOptions& options) {
    return native_plan(device, p, options, false, PrpllPlanKind::Pm1);
}

} // namespace ecm_mersenne_ntt

void ecm_prpcf::select_gpu_batch(GpuOptions& config, const std::vector<unsigned>& exponents) {
    using namespace ecm_mersenne_ntt;
    auto base = config.ntt;
    base.type_pm1 = config.type ? config.type : 71;
    auto selected = select_pm1_batch(config.device, exponents, base, !config.type, false);
    auto& options = selected.ntt;
    if (options.window < 0 && base.max_batch_pm1 > 1) {
        // An explicit limit also permits untuned parallelism. Check each
        // exponent with the first lane's recipe, never reuse its plan ID.
        size_t free = 0, total = 0;
        if (cudaSetDevice(config.device) != cudaSuccess || cudaMemGetInfo(&free, &total) != cudaSuccess) return;
        const auto budget = memory_budget(free, base.memory_mib);
        options.prpll_plan.clear();
        size_t largest = 0;
        for (size_t i = 0; i < exponents.size(); ++i) {
            const unsigned p = exponents[i];
            if (!prpll_recipe_accepts(options.type_pm1, p, options.prpll_fft, options.bpw)) break;
            const auto plan = pm1_prpll_plan(config.device, p, options);
            largest = std::max(largest, plan.buffer_bytes);
            if (largest > budget / (i + 1)) break;
            selected.batch = unsigned(i + 1);
        }
    }
    if (selected.batch > 1) {
        config.batch = selected.batch;
        config.type = options.type_pm1;
        options.max_batch = options.max_batch_pm1 = selected.batch;
        config.ntt = std::move(options);
    }
}

template<class Fn>
static void with_prp_lane(unsigned p, const ecm_prpcf::GpuOptions& config, Fn use) {
    using namespace ecm_mersenne_ntt;
    using namespace pm1_detail;
    const auto device = config.device;
    auto options = config.ntt;
    options.type_pm1 = config.type ? config.type : 71;
    options.max_batch = options.max_batch_pm1 = config.batch;
    if (config.batch == 1 && !options.tune_file.empty())
        options = select_pm1_batch(device, {p}, options, !config.type, false).ntt;
    const unsigned graph = options.window < 0 ? pm1_max_graph_bits : unsigned(options.window);
    if (graph > pm1_max_graph_bits) throw std::invalid_argument("invalid PRP graph width");
    const auto info = pm1_prpll_plan(device, p, options);
    PrpllLane lane(device, info, options);
    ecm_ts_fprintf(stderr, "CUDA device=%u PRPLL %s type=%u source=%s graph=%u l2=%d p=%u batch=%u\n",
                   device, info.fft.c_str(), options.type_pm1, options.window >= 0 ? "pm1" : "default",
                   graph, options.prpll_l2, p, config.batch);

    use(lane, info.length, graph);
}

void ecm_prpcf::with_gpu_fold(unsigned p, const GpuOptions& config, const FoldWork& work) {
    using namespace ecm_mersenne_ntt::pm1_detail;
    with_prp_lane(p, config, [&](auto& lane, unsigned, unsigned) {
        device_fold(work, "cuda", [&](Slot s, const Words& w) { lane.upload(s, w); }, lane,
                    [&](unsigned bit) { lane.step(bit, 1, false); }, [&](Slot s) { return lane.download(s); }, p);
    });
}

void ecm_prpcf::run_gpu(Chain& chain, const GpuOptions& config) {
    using namespace ecm_mersenne_ntt::pm1_detail;
    with_prp_lane(chain.p, config, [&](auto& lane, unsigned length, unsigned graph) {
        chain.fft_length = length;
        double read_ms = 0;
        auto restore = [&](const Words& value) { lane.upload(Current, value); };
        restore(chain.state.residue);
        run_segments(chain, std::max(graph, 1u),
            [&](unsigned pattern, unsigned width, Boundary boundary) { lane.step(pattern, width, false, boundary); },
            [&](Slot dest, Slot source) { lane.copy(dest, source); },
            [&](Slot dest, Slot left, Slot right) { lane.multiply(dest, left, right); },
            [&](Slot slot) {
                if (!config.timings) return lane.download(slot);
                using Clock = std::chrono::steady_clock;
                ecm_prpll::cuda(cuStreamSynchronize(reinterpret_cast<CUstream>(lane.stream())), "time PRP reads");
                const auto start = Clock::now();
                auto value = lane.download(slot);
                read_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                if (slot == BlockEnd) {
                    ecm_ts_fprintf(stderr, "PRP read_ms=%.4f p=%u\n", read_ms, chain.p);
                    read_ms = 0;
                }
                return value;
            }, restore);
    });
}
namespace ecm_mersenne_ntt {
std::filesystem::path edwards_prpll_plan(int device, unsigned p, const ecm_stage1::Stage1NttOptions& options,
                                         PrpllCandidate& candidate) {
    candidate = native_plan(device, p, options, options.prpll_plan.empty(), PrpllPlanKind::Edwards);
    // Edwards has its own working registers instead of the P-1 checkpoint slots.
    candidate.buffer_bytes -= 5ull * candidate.length * sizeof(int64_t);
    return candidate.directory;
}

Run pm1_prpll_probe(int device,unsigned p,const ecm_stage1::Stage1NttOptions& options,Plan& plan,
                    const Pm1Probe& probe,unsigned lane_index,std::vector<uint32_t>* reference) {
    const auto info = pm1_prpll_plan(device,p,options);
    plan = {};
    plan.pm1_type = info.type;
    plan.prpll_fft = info.fft;
    plan.weighted = true;
    plan.length = plan.digits = info.length;
    plan.bpw = info.bpw;
    plan.max_exp = info.max_exp;
    plan.window = options.window<0 ? pm1_max_graph_bits : unsigned(options.window);
    if (plan.window>pm1_max_graph_bits) throw std::invalid_argument("invalid PRPLL tune window");
    Run result{};
    result.owned_bytes = info.buffer_bytes;
    if (!probe) return result;

    PrpllLane lane(device,info,options);
    std::vector<uint32_t> residue((p+31)/32);
    uint32_t word=0x85ebca6bu ^ (0x9e3779b9u*lane_index);
    for (auto& limb : residue) {
        word^=word<<13; word^=word>>17; word^=word<<5;
        limb=word;
    }
    if (p%32) residue.back()&=(1u<<(p%32))-1;
    residue.front()&=~2u;
    lane.upload(Current,residue);
    const auto width = std::max(1u,plan.window), power = 1u << width;
    if (plan.window && width>=2) {
        lane.step(1,1,false,{true,false});
        lane.step((power>>1)-1,width-1,false,{false,true});
    } else lane.step(power-1,width,false);
    // Only the exponent, deterministic lane seed and width determine the
    // reference. Every candidate still decodes and compares its full residue.
    std::vector<uint32_t> temporary;
    auto& expected = reference ? *reference : temporary;
    if (expected.empty()) {
        ecm_edwards::Integer power_value,modulus;
        mpz_import(power_value.v,residue.size(),-1,4,0,0,residue.data());
        mpz_setbit(modulus.v,p);
        mpz_sub_ui(modulus.v,modulus.v,1);
        mpz_powm_ui(power_value.v,power_value.v,power,modulus.v);
        for (unsigned i=1; i<power; ++i) mpz_mul_ui(power_value.v,power_value.v,3);
        mpz_mod(power_value.v,power_value.v,modulus.v);
        expected.resize(residue.size());
        mpz_export(expected.data(),nullptr,-1,4,0,0,power_value.v);
    }
    if (lane.download(Current)!=expected) throw std::runtime_error("PRPLL tune residue mismatch");
    // Materialize each small graph before GPU-event sampling starts.
    lane.prepare_iterations(plan.window);
    lane.upload(Current,residue);
    probe(lane.stream(),[&](unsigned pattern,unsigned bits,Pm1Boundary boundary) { lane.step(pattern,bits,false,boundary); });
    (void)lane.download(Current);
    return result;
}

Pm1Progress pm1_prpll_stage1(int device,unsigned p,const std::vector<uint32_t>& exponent,
                            Pm1Progress start,const ecm_stage1::Stage1NttOptions& options,
                            const std::function<bool(const Pm1Progress&)>& verified,
                            const std::vector<uint32_t>* extension_base,
                            const std::function<void(const Plan&)>& ready) {
    const auto info = pm1_prpll_plan(device,p,options);
    const unsigned length = info.length;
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
        PrpllLane lane(device,info,options);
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
            plan.pm1_type = info.type;
            plan.prpll_fft = info.fft;
            plan.prpll_uses = info.uses;
            plan.source = guarded ? "prpll-guarded" : "prpll";
            ready(plan);
        }
        // Use 32-step dynamic graphs for single lane, and 16-step fine-grained dynamic graphs
        // for multi-lane concurrency so 2-4 streams interleave cleanly with minimal pacing overhead.
        const unsigned multi_batch = std::max(1u, options.max_batch);
        const unsigned group_w = options.window < 0 ? (multi_batch > 1 ? 16u : 32u) : std::max(1u, graph_bits);
        if (extension_base) {
            const unsigned ext_w = lane.prepare_window_table(options.pm1_extension_window_bits);
            if (ext_w >= 2) {
                replay_windowed(
                    exponent, start, verified, ext_w,
                    [&](unsigned m) {
                        while (m) {
                            const unsigned take = std::min(m, group_w);
                            lane.step(0u, take, false, {true, true});
                            m -= take;
                        }
                    },
                    [&](unsigned idx) { lane.multiply_window(idx); },
                    [&](Slot dest, Slot source) { lane.copy(dest, source); },
                    [&](Slot dest, Slot left, Slot right) { lane.multiply(dest, left, right); },
                    [&](Slot source) { return lane.download(source); },
                    [&](const auto& value) { lane.upload(Current, value); });
                return start;
            }
        }
        replay(exponent,start,verified,group_w,
               [&](unsigned pattern,unsigned width,Pm1Boundary boundary) {
                   lane.step(pattern,width,extension_base!=nullptr,boundary);
               },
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
    const bool wide = p > ecm_stage1::pm1_ntt_max_exponent;
    ecm_ts_fprintf(stdout,"P-1 M%u switching from guarded FFT323161 to %s at verified k=%llu (%s)\n",
                   p,wide ? "FFT3161" : "Goldilocks",static_cast<unsigned long long>(start.k),failure.c_str());
    auto fallback = options;
    fallback.type_pm1 = wide ? prpll_3161 : 1;
    fallback.prpll_fft.clear();
    fallback.prpll_uses.clear();
    fallback.prpll_plan.clear();
    fallback.length = fallback.bpw = 0;
    if (wide) return pm1_prpll_stage1(device,p,exponent,std::move(start),fallback,verified,extension_base,ready);
    return pm1_stage1(device,p,exponent,std::move(start),fallback,verified,extension_base,ready);
}
}
