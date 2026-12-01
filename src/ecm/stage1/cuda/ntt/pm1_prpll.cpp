// SPDX-License-Identifier: GPL-3.0-only
#include "pm1_prpll.h"
#include "pm1_replay.h"
#include "prpll_cache.h"
#include "prpll_plan_runtime.h"
#include "ladder.h"
#include "ecm/platform/logging.h"
#include "ecm/stage1/prpll_length.h"
#include "ecm/stage1/prpll_uses.h"
#include <array>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>

namespace ecm_mersenne_ntt {
namespace {
using namespace pm1_detail;

std::filesystem::path plan_root() {
#ifdef _WIN32
    const wchar_t* root = _wgetenv(L"ECM_PRPLL_PLAN_DIR");
#else
    const char* root = std::getenv("ECM_PRPLL_PLAN_DIR");
#endif
    return root && *root ? std::filesystem::path(root) : std::filesystem::path{};
}

bool valid_plan_id(std::string_view id) {
    return !id.empty() && id.size()<=96 && id.front()!='.' &&
           id.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_.")==id.npos;
}

std::filesystem::path plan_path(int device,unsigned p,const ecm_stage1::Stage1NttOptions& options) {
    const auto root = plan_root();
    if (root.empty()) throw std::invalid_argument("set ECM_PRPLL_PLAN_DIR for PRPLL NTT types 71 and 74");
    const auto directory = root/std::to_string(device)/std::to_string(options.type_pm1)/std::to_string(p);
    if (options.prpll_plan.empty() || options.prpll_plan=="default") return directory;
    if (!valid_plan_id(options.prpll_plan)) throw std::invalid_argument("invalid PRPLL plan identifier");
    return directory/options.prpll_plan;
}

PrpllCandidate describe(const std::filesystem::path& directory,unsigned p,
                        const ecm_stage1::Stage1NttOptions& options) {
    std::ifstream input(directory/"plan.txt");
    if (!input) throw std::runtime_error("missing PRPLL plan: "+directory.u8string());
    const auto plan = ecm_prpll::readHeader(input);
    const auto& g = plan.geometry;
    if (!plan.production || plan.type!=options.type_pm1 || g.p!=p || (options.length && options.length!=g.n))
        throw std::runtime_error("PRPLL plan does not match the configured type, exponent or length");
    if (p>ecm_stage1::pm1_ntt_max_exponent || !plan.fits(true) ||
        (options.bpw && g.maxWordBits()>options.bpw))
        throw std::runtime_error("PRPLL plan exceeds the centered CRT bound or configured bit-width limit; "
                                 "wide FFT323161 requires a guarded V3 plan");
    if (!ecm_stage1::pm1_prpll_supported_length(g.n))
        throw std::runtime_error("PRPLL plan length is unsupported; use 128K, 256K, 384K, 512K, 768K, 896K or 1024K");
    const auto limit = plan.guardedMaxExp ? plan.guardedMaxExp :
        uint64_t(g.n)*((90-(g.coefficientBoundBits()-2*g.maxWordBits()))/2);
    size_t buffer_bytes = 5ull*g.n*sizeof(int64_t);
    for (size_t i=0; i<plan.buffers; ++i) {
        size_t bytes{};
        bool initialized{};
        if (!(input>>bytes>>initialized) || !bytes || bytes>SIZE_MAX-buffer_bytes)
            throw std::runtime_error("invalid PRPLL plan buffer sizes");
        buffer_bytes += bytes;
    }
    std::string fft;
    std::ifstream(directory/"fft.txt")>>fft;
    std::ifstream parameters(directory/"uses.txt");
    auto uses=ecm_stage1::normalize_prpll_uses(std::string(std::istreambuf_iterator<char>(parameters),{}));
    std::string tune_base,tune_option;
    if (std::ifstream marker(directory/"tune-use.txt"); marker.is_open() &&
        (!(marker>>tune_base>>tune_option) || !valid_plan_id(tune_base) || tune_option.find('=')==tune_option.npos || fft.empty()))
        throw std::runtime_error("invalid PRPLL tune-use metadata");
    return {p,plan.type,g.n,g.maxWordBits(),unsigned(std::min<uint64_t>(limit,ecm_stage1::pm1_ntt_max_exponent)),
            buffer_bytes,options.prpll_plan.empty() ? "default" : options.prpll_plan,std::move(fft),
            std::move(uses),std::move(tune_base),std::move(tune_option),directory};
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
    PrpllLane(int device,unsigned p,const ecm_stage1::Stage1NttOptions& options)
        : plan(gpu,plan_path(device,p,options),device,true,true,options.prpll_l2), graph_iterations(options.window!=0) {
        if (plan.type!=options.type_pm1 || plan.geometry.p!=p || !plan.current.address || !plan.right.address)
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
    cudaStream_t stream() const { return reinterpret_cast<cudaStream_t>(gpu.stream); }
    void reset_tune_cache() const {
        if (gpu.attribute(CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE))
            ecm_prpll::cuda(cuCtxResetPersistingL2Cache(),"reset PRPLL L2 before measuring");
    }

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
    return describe(plan_path(device,p,options),p,options).length;
}

std::filesystem::path edwards_prpll_plan(int device, unsigned p, const ecm_stage1::Stage1NttOptions& options,
                                         PrpllCandidate& candidate) {
    auto selection = options;
    selection.type_pm1 = pm1_prpll_3161;
    const auto inspect = [&](const std::filesystem::path& path, bool cached) {
        candidate = describe(path, p, selection);
        if (cached) candidate.id = path.filename().u8string();
        // The Edwards replay owns its own working registers.
        candidate.buffer_bytes -= 5ull * candidate.length * sizeof(int64_t);
        return path;
    };
    std::string error = "no legal short-carry FFT3161 shape for this exponent and length";
    if (!selection.prpll_fft.empty()) {
        try { return inspect(cache_prpll_recipe(device, p, {selection.prpll_fft, selection.prpll_uses}, selection), true); }
        catch (const std::exception& e) { error = e.what(); }
    }
    if (!plan_root().empty()) {
        const auto legacy = plan_path(device, p, selection);
        if (std::filesystem::is_regular_file(legacy / "plan.txt"))
            return inspect(legacy, false);
    }
    for (const auto& recipe : prpll_recipes(p, selection.length, selection.bpw)) {
        if (recipe.fft == selection.prpll_fft && recipe.uses == selection.prpll_uses) continue;
        try { return inspect(cache_prpll_recipe(device, p, recipe, selection), true); }
        catch (const std::exception& e) { error = e.what(); }
    }
    throw std::runtime_error(error);
}

std::vector<PrpllCandidate> pm1_prpll_candidates(int device,const ecm_stage1::NttTuneGrid& grid,
                                                const ecm_stage1::Stage1NttOptions& base) {
    std::vector<PrpllCandidate> result;
    const auto root = plan_root();
    if (root.empty()) return result;
    for (const auto type : {pm1_prpll_3161,pm1_prpll_323161}) {
        const auto type_dir = root/std::to_string(device)/std::to_string(type);
        if (!std::filesystem::is_directory(type_dir)) continue;
        auto options = base;
        options.type_pm1 = type;
        for (const auto& exponent : std::filesystem::directory_iterator(type_dir)) {
            if (!exponent.is_directory()) continue;
            auto name = exponent.path().filename().u8string();
            unsigned p{};
            const auto [end,ec] = std::from_chars(name.data(),name.data()+name.size(),p);
            if (ec!=std::errc{} || end!=name.data()+name.size() || name!=std::to_string(p) || !grid.exp.contains(p)) continue;
            const auto add = [&](const auto& directory,const std::string& id) {
                if (!std::filesystem::is_regular_file(directory/"plan.txt")) return;
                options.prpll_plan = id;
                try {
                    auto item = describe(directory,p,options);
                    if (grid.length.contains(item.length)) result.push_back(std::move(item));
                } catch (const std::runtime_error& error) {
                    ecm_ts_fprintf(stderr,"pm1_stage1_prpll_skip: p=%u type=%u plan=%s (%s)\n",p,type,id.c_str(),error.what());
                }
            };
            add(exponent.path(),"default");
            for (const auto& variant : std::filesystem::directory_iterator(exponent.path())) {
                const auto id = variant.path().filename().u8string();
                if (variant.is_directory() && valid_plan_id(id) && id!="default") add(variant.path(),id);
            }
        }
    }
    std::sort(result.begin(),result.end(),[](const auto& a,const auto& b) {
        return std::tie(a.p,a.type,a.length,a.id)<std::tie(b.p,b.type,b.length,b.id);
    });
    return result;
}

Run pm1_prpll_probe(int device,unsigned p,const ecm_stage1::Stage1NttOptions& options,Plan& plan,
                    const Pm1Probe& probe) {
    const auto info = describe(plan_path(device,p,options),p,options);
    plan = {};
    plan.pm1_type = info.type;
    plan.weighted = true;
    plan.length = plan.digits = info.length;
    plan.bpw = info.bpw;
    plan.max_exp = info.max_exp;
    plan.window = options.window<0 ? pm1_max_graph_bits : unsigned(options.window);
    if (plan.window>pm1_max_graph_bits) throw std::invalid_argument("invalid PRPLL tune window");
    Run result{};
    result.owned_bytes = info.buffer_bytes;
    if (!probe) return result;

    PrpllLane lane(device,p,options);
    lane.reset_tune_cache();
    std::vector<uint32_t> residue((p+31)/32);
    uint32_t word=0x85ebca6bu;
    for (auto& limb : residue) {
        word^=word<<13; word^=word>>17; word^=word<<5;
        limb=word;
    }
    if (p%32) residue.back()&=(1u<<(p%32))-1;
    residue.front()&=~2u;
    lane.upload(Current,residue);
    const auto width = std::max(1u,plan.window), power = 1u << width;
    lane.step(power-1,width,false);
    ecm_edwards::Integer expected,modulus,actual;
    mpz_import(expected.v,residue.size(),-1,4,0,0,residue.data());
    mpz_setbit(modulus.v,p);
    mpz_sub_ui(modulus.v,modulus.v,1);
    mpz_powm_ui(expected.v,expected.v,power,modulus.v);
    for (unsigned i=1; i<power; ++i) mpz_mul_ui(expected.v,expected.v,3);
    mpz_mod(expected.v,expected.v,modulus.v);
    const auto check = lane.download(Current);
    mpz_import(actual.v,check.size(),-1,4,0,0,check.data());
    if (mpz_cmp(actual.v,expected.v)!=0) throw std::runtime_error("PRPLL tune residue mismatch");
    // Materialize each small graph before GPU-event sampling starts.
    if (plan.window) for (unsigned bits=1; bits<=plan.window; ++bits)
        for (unsigned pattern=0; pattern<(1u<<bits); ++pattern) lane.step(pattern,bits,false);
    lane.upload(Current,residue);
    probe(lane.stream(),[&](unsigned pattern,unsigned bits) { lane.step(pattern,bits,false); });
    (void)lane.download(Current);
    return result;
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
        PrpllLane lane(device,p,options);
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
