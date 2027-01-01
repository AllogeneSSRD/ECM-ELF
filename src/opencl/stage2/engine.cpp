// The OpenCL engine uses the same save and queue ABI as the other GPU backends.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "ecm/platform/resources.h"
#include <windows.h>
#include "engine.h"
#include "tree.h"
#include "points.h"
#include "point_plan.h"
#include "io/tune_file.h"
#include "ecm/platform/program_version.h"
#include "ecm/platform/windows_image.h"
#if defined(_M_X64) || defined(_M_IX86)
#include <intrin.h>
#endif
#include "../../common/stage2/gpu_engine.h"
#include "../../common/stage2/modulus.h"
#include "../../common/stage2/relocation.h"
#include "../../common/stage2/planning/d_catalog.h"
#include "platform/compute_log.h"
#include "io/generated/configuration_defaults.h"
#include <gmp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace cln=ecm_opencl::ntt;
namespace cls=ecm_opencl::stage2;
using Word=cln::Word;
struct Big {
    mpz_t v;
    Big(){mpz_init(v);} explicit Big(Word n):Big(){mpz_import(v,1,-1,8,0,0,&n);}
    Big(const Big&b):Big(){mpz_set(v,b.v);} Big&operator=(const Big&b){mpz_set(v,b.v);return *this;}
    ~Big(){mpz_clear(v);}
};
using Values=std::vector<Big>;
double now(){return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();}
Word setting(const char*key,Word fallback){const char*s=std::getenv(key);if(!s||!*s)return fallback;char*end=nullptr;const auto n=std::strtoull(s,&end,10);if(*s=='-'||*end)throw std::runtime_error(std::string("invalid ")+key);return n;}
bool overridden(const char*key){const char*s=std::getenv(key);return s&&*s;}
std::string cpu_name(){
#if defined(_M_X64) || defined(_M_IX86)
    int words[12]={};__cpuid(words,static_cast<int>(0x80000000u));
    if(static_cast<unsigned>(words[0])>=0x80000004u){
        for(unsigned i=0;i<3;++i)__cpuid(words+4*i,static_cast<int>(0x80000002u+i));
        const char* text=reinterpret_cast<const char*>(words);return std::string(text,strnlen(text,sizeof(words)));
    }
#endif
    return "unknown";
}
unsigned scalar_bits(Word value){unsigned bits=0;do{++bits;}while(value>>=1);return bits;}
std::string decimal(mpz_srcptr v){std::string s(mpz_sizeinbase(v,10)+2,'\0');mpz_get_str(s.data(),10,v);s.resize(s.find('\0'));return s;}
std::vector<Word> flatten(const Values&a,std::size_t w){std::vector<Word> out(a.size()*w);for(std::size_t i=0;i<a.size();++i){std::size_t n=0;mpz_export(out.data()+i*w,&n,-1,8,0,0,a[i].v);if(n>w)throw std::runtime_error("coefficient width overflow");}return out;}
Values import(const std::vector<Word>&a,std::size_t w){if(a.size()%w)throw std::runtime_error("coordinate width");Values out(a.size()/w);for(std::size_t i=0;i<out.size();++i)mpz_import(out[i].v,w,-1,8,0,0,a.data()+i*w);return out;}
Big add(const Big&a,const Big&b,mpz_srcptr n){Big r;mpz_add(r.v,a.v,b.v);mpz_mod(r.v,r.v,n);return r;}
Big sub(const Big&a,const Big&b,mpz_srcptr n){Big r;mpz_sub(r.v,a.v,b.v);mpz_mod(r.v,r.v,n);return r;}
Big mul(const Big&a,const Big&b,mpz_srcptr n){Big r;mpz_mul(r.v,a.v,b.v);mpz_mod(r.v,r.v,n);return r;}
struct Point {Big x,z;};
Point twice(const Point&p,const Big&a24,mpz_srcptr n){auto a=add(p.x,p.z,n),b=sub(p.x,p.z,n);a=mul(a,a,n);b=mul(b,b,n);auto e=sub(a,b,n);return {mul(a,b,n),mul(e,add(b,mul(a24,e,n),n),n)};}
Point sum(const Point&a,const Point&b,const Point&diff,mpz_srcptr n){auto u=mul(sub(b.x,b.z,n),add(a.x,a.z,n),n),v=mul(add(b.x,b.z,n),sub(a.x,a.z,n),n);auto s=add(u,v,n),t=sub(u,v,n);return {mul(diff.z,mul(s,s,n),n),mul(diff.x,mul(t,t,n),n)};}
Point ladder(const Point&p,Word scalar,const Big&a24,mpz_srcptr n){if(!scalar)return {Big(1),Big(0)};auto a=p,b=twice(p,a24,n);unsigned bit=63;while(!((scalar>>bit)&1))--bit;while(bit--){auto c=sum(a,b,p,n);if((scalar>>bit)&1){b=twice(b,a24,n);a=c;}else{a=twice(a,a24,n);b=c;}}return a;}
void factor(std::set<std::string>&f,mpz_srcptr v,mpz_srcptr n){if(mpz_cmp_ui(v,1)>0&&mpz_cmp(v,n)<0){if(!mpz_divisible_p(n,v))throw std::runtime_error("invalid factor");f.insert(decimal(v));}}

// A batch of 256 projective denominators needs one GMP inverse.
// On inverse failure inspect every denominator before accepting any result.
// With no factor sink, a nonunit rejects the whole speculative chain segment.
Values normalize(const Values&x,const Values&z,mpz_srcptr n,std::set<std::string>*f){
    Values out(x.size()),prefix(257);Big inv,t,g;
    for(std::size_t lo=0;lo<x.size();lo+=256){const auto count=std::min(std::size_t(256),x.size()-lo);mpz_set_ui(prefix[0].v,1);
        for(std::size_t j=0;j<count;++j)prefix[j+1]=mul(prefix[j],z[lo+j],n);
        if(mpz_invert(inv.v,prefix[count].v,n)){
            for(std::size_t j=count;j-->0;){t=mul(inv,prefix[j],n);inv=mul(inv,z[lo+j],n);out[lo+j]=mul(x[lo+j],t,n);}
        }else{
            if(!f)return {};
            bool saturated=false;
            for(std::size_t j=0;j<count;++j){if(mpz_invert(inv.v,z[lo+j].v,n))out[lo+j]=mul(x[lo+j],inv,n);else{mpz_gcd(g.v,z[lo+j].v,n);factor(*f,g.v,n);saturated|=mpz_cmp(g.v,n)==0;}}
            // Never manufacture an affine root for the point at infinity.
            if(saturated&&f->empty())throw std::runtime_error("saturated projective denominator; no affine Stage2 result can be published");
        }
    }return out;
}
std::string resources(){
#if defined(ECM_STAGE2_MODULE)
    static const int anchor=0;
    const auto image=ecm_platform::windows_image_path(&anchor);
    constexpr bool module=true;
#else
    const auto image=ecm_platform::windows_image_path();
    constexpr bool module=false;
#endif
    return (ecm_resources::opencl(image.parent_path(), module)/"ntt").string();
}
Word budget(const cln::DeviceInfo&d){const auto kb=setting("NTT_ARENA_CAP_KB",0);if(kb>std::numeric_limits<Word>::max()/1024)throw std::runtime_error("arena budget overflow");return kb?kb*1024:std::min(Word(1024)<<20,d.global_bytes/2);}
struct Shape {Word d=0,p=0,giants=0,chunk=0,bytes=0,first_giant=1;double score=0;};
bool wide_point_chains(const Shape& shape,size_t words) {
    return words>=160 && words<=255 && shape.p>=144 && shape.p<=240 &&
        shape.d/2<2048 && shape.giants>=716 && shape.giants<=1127;
}
// On the qualified host, production G batches can amortize a GMP recurrence.
// Limit the default to measured per-point width, density and workload.
bool production_cpu_points(const Shape& s,size_t w) {
    return w==31 && s.p>=51840 && s.p<=80640 && s.d/2<=6*s.p &&
        s.giants>=3*s.p && s.giants<=38*s.p;
}
// Closed TOML subset owned by this tuner. Reject unknown formats rather than
// replacing a user-selected CUDA profile (or a partially damaged file).
struct PointSample {
    unsigned count = 0;
    double mean = 0;
};

using PointSamples = std::map<std::string, PointSample>;

PointSamples parse_point_samples(const std::optional<std::string>& bytes) {
    PointSamples rows;
    if (!bytes)
        return rows;
    std::istringstream input(*bytes);
    std::string line;
    std::getline(input, line);
    if (!line.empty() && line.back() == '\r')
        line.pop_back();
    if (line.compare(0, 3, "\xEF\xBB\xBF") == 0)
        line.erase(0, 3);
    if (line != "opencl_points_format = 1")
        throw std::runtime_error("not a native OpenCL point timing profile");
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r')
            line.pop_back();
        if (line.empty() || line.front() == '#')
            continue;
        std::istringstream in(line);
        std::string key;
        char eq, left, comma, right;
        PointSample s;
        if (!(in >> key >> eq >> left >> s.count >> comma >> s.mean >> right) || eq != '=' ||
            left != '[' || comma != ',' || right != ']' || !(in >> std::ws).eof() ||
            key.compare(0, 2, "g_") ||
            key.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_.") != std::string::npos ||
            !s.count || s.count > 1000 || !(s.mean > 0) || !std::isfinite(s.mean) ||
            !rows.emplace(key, s).second)
            throw std::runtime_error("invalid OpenCL point timing row");
    }
    return rows;
}

struct PointTrial {
    std::filesystem::path path;
    std::string key, plan;
    unsigned repeats = 1;
    bool collect = false;

    // Baseline first; interleave candidates across productive curves. A trial
    // budget smaller than the complete grid admits only fully comparable arms.
    void select(std::vector<std::string> candidates, unsigned budget) {
        if (!repeats || repeats > 1000 || budget > 1000)
            throw std::runtime_error("invalid OpenCL tune budget");
        candidates.resize(std::min(candidates.size(), size_t(budget / repeats)));
        if (candidates.size() < 2)
            return;
        auto rows = parse_point_samples(ecm_io::read_tune_file(path));
        unsigned smallest = repeats;
        double best = std::numeric_limits<double>::infinity();
        for (const auto& candidate : candidates) {
            const auto s = rows[key + "." + candidate];
            if (s.count < smallest) {
                smallest = s.count;
                plan = candidate;
                collect = true;
            } else if (!collect && s.count >= repeats && s.mean < best) {
                best = s.mean;
                plan = candidate;
            }
        }
    }

    void record(double seconds) const {
        if (!collect || !(seconds > 0) || !std::isfinite(seconds))
            return;
        ecm_io::TuneFileWriter writer(path);
        auto rows = parse_point_samples(writer.read());
        auto& s = rows[key + "." + plan];
        if (s.count >= repeats)
            return; // Concurrent workers can complete the same trial.
        s.mean += (seconds - s.mean) / ++s.count;
        std::ostringstream out;
        out << "opencl_points_format = 1\n# device/host, point and arithmetic limbs, D, giants, "
               "carrier, budgets, plan = [curves, mean engine seconds]\n"
            << std::setprecision(17);
        for (const auto& [name, row] : rows)
            out << name << " = [" << row.count << ", " << row.mean << "]\n";
        writer.write(out.str());
    }
};

PointTrial choose_points(const cln::DeviceInfo& device,const Shape& s,size_t w,size_t arithmetic_words,
                             unsigned carrier,Word arena) {
    PointTrial trial;
    const char* config=std::getenv("ECM_OPENCL_CONFIG_PLAN");
    trial.plan=config?config:"auto";
    if(trial.plan!="auto")return trial;
    const auto host=cpu_name();
    const bool short_shape=s.p>=32 && s.p<=256 && s.d/2<2048 && s.giants>=32 && s.giants<=1152;
    const bool qualified_device=device.name=="NVIDIA GeForce RTX 4060 Laptop GPU";
    trial.plan="device";
    if(overridden("ECM_OPENCL_POINTS")){trial.plan=std::getenv("ECM_OPENCL_POINTS");return trial;}
    for(auto key:{"ECM_OPENCL_GIANT_CHAIN","ECM_OPENCL_POINT_CHUNK","ECM_OPENCL_POINT_GROUP",
                  "ECM_OPENCL_POINT_WINDOW","ECM_OPENCL_POINT_AUTO","ECM_OPENCL_WIDE_AUTO",
                  "ECM_OPENCL_SHORT_POINT_BATCH","ECM_OPENCL_GIANT_BASE"})
        if(overridden(key))return trial;
    // CPU performance is part of this policy: other hosts start from device points.
    const bool local_hybrid=qualified_device && host.find("Ryzen AI 9 HX 370")!=std::string::npos;
    const bool production_hybrid=local_hybrid && production_cpu_points(s,w);
    const bool small_hybrid=short_shape && s.p>=144 && s.p<=240 && s.giants>=100 && s.giants<=114 && w>=31 && w<=255;
    const bool hybrid_default=production_hybrid || (local_hybrid && (small_hybrid || wide_point_chains(s,w)));
    if(hybrid_default)trial.plan="cpu";
    if(overridden("ECM_OPENCL_CPU_CHAINS") || overridden("ECM_OPENCL_BATCH_GATHERS") ||
       overridden("ECM_OPENCL_MONIC_G_LEVELS") || overridden("ECM_OPENCL_FULL_G_BATCH") || overridden("ECM_OPENCL_GIANT_CPU_THREADS") || overridden("ECM_OPENCL_QUADRATIC_G_LEAVES"))return trial;
    const wchar_t* path=_wgetenv(L"ECM_OPENCL_RUNTIME_PROFILE");
    const bool amd=device.vendor=="AMD" || device.vendor.find("Advanced Micro Devices")!=std::string::npos;
    if(!path || !*path || (!short_shape && !production_hybrid) || (amd && w>8))return trial;
    trial.path=path;
    const std::string identity=device.platform+"|"+device.name+"|"+device.driver+"|"+std::to_string(device.index)+
        "|"+host+"|"+gmp_version+"|"+ecm_program::version;
    std::ostringstream key;
    key<<"g_"<<std::hex<<ecm_io::fingerprint(identity)<<std::dec<<"_w"<<w<<"_a"<<arithmetic_words
       <<"_d"<<s.d<<"_i"<<s.giants<<"_c"<<carrier<<"_m"<<arena<<"_b"<<setting("NTT_S4_BATCH_MB",64)
       <<"_j"<<setting("ECM_OPENCL_CACHE_PROGRAMS",1);
    trial.key=key.str();
    trial.repeats=static_cast<unsigned>(setting("ECM_OPENCL_RUNTIME_REPEATS",
        ecm_config::defaults::stage2_stage2_cpu_tune_repeat_min));
    std::vector<std::string> candidates{trial.plan,trial.plan=="cpu"?"device":"cpu"};
    if(production_hybrid)candidates[1]="chain"; // Measured device alternative at production scale.
    // On compact shapes with a qualified paired GPU plan, a separate chain trial
    // would only revert baby batching. Other devices can measure chain directly.
    if(device.vendor.find("NVIDIA")!=std::string::npos && w>8 && !hybrid_default &&
       !(qualified_device && w>128 && w<=160))candidates.push_back("chain");
    try{trial.select(candidates,static_cast<unsigned>(setting("ECM_OPENCL_RUNTIME_BUDGET",
        ecm_config::defaults::stage2_stage2_cpu_tune_repeat_max)));}
    catch(const std::exception&e){std::cerr<<"opencl_point_tune: "<<e.what()<<'\n';}
    return trial;
}
Shape shape(Word d,Word b2,unsigned bits,Word limit,Word b2_min){
    const auto giants=ecm_stage2::giant_range(b2,d,false,b2_min);
    Shape s;s.d=d;s.p=ecm_stage2::d_catalog::degree(d);s.giants=giants.points;s.first_giant=giants.first;
    const auto batch_mb=setting("NTT_S4_BATCH_MB",64);
    if(!batch_mb||batch_mb>(Word(1)<<20))throw std::runtime_error("invalid OpenCL batch budget");
    s.chunk=std::min(s.p,std::max(Word(1),(batch_mb<<20)/(6*((bits+63)/64)*8)));
    const auto packed=cls::integer_shape(bits,std::size_t(s.p+1));
    // Conservative payload admission: retained F, concurrent G/fold/descent,
    // shared NTT high-water scratch and cached root tables. Runtime enforces
    // the hard owned-payload budget independently; this is not free VRAM.
    const double l=std::ceil(std::log2(double(s.p)))+1;
    const double bytes=64.*packed.length+double(s.p)*(bits+63)/64*8*(4*l+32)+(32u<<20);
    if(bytes>double(limit)||bytes>double(std::numeric_limits<Word>::max()))return {};
    s.bytes=Word(bytes);const double groups=std::ceil(double(s.giants)/s.chunk);
    s.score=double(s.p)*l*l+groups*(double(s.chunk)*std::pow(std::log2(double(s.chunk)+1),2)+double(s.p)*l);
    s.score+=double(s.p+s.giants)*std::log2(double(b2)+1);return s;
}
Shape choose(Word requested,Word b2,unsigned bits,Word limit,Word b2_min){
    if(requested){if(requested<6||requested%2||requested>200000000)throw std::runtime_error("D must be even, 6..200000000");auto s=shape(requested,b2,bits,limit,b2_min);if(!s.d)throw std::runtime_error("OpenCL D exceeds conservative payload budget");return s;}
    Shape best;for(const auto&e:ecm_stage2::d_catalog::entries()){try{const auto s=shape(e.d,b2,bits,limit,b2_min);if(s.d&&(!best.d||s.score<best.score))best=s;}catch(const std::exception&){}}
    if(!best.d)throw std::runtime_error("no OpenCL D fits the payload budget");return best;
}
bool counts_enabled=false;
Word g_batch_size(const Shape& s,const cln::DeviceInfo& dev,size_t w,unsigned carrier){
    // Group after D selection. Keep point-generator windows and their original oracles.
    const bool local=dev.name=="NVIDIA GeForce RTX 4060 Laptop GPU" && !carrier &&
        w==31 && s.p==80640 && s.chunk==45100 && budget(dev)>=(Word(5120)<<20);
    const auto full=setting("ECM_OPENCL_FULL_G_BATCH",local);
    if(full>1)throw std::runtime_error("ECM_OPENCL_FULL_G_BATCH must be 0 or 1");
    return full?s.p:s.chunk;
}
void print_shape(const Shape&s,Word b1,Word b2,unsigned bits,Word g_batch){stage2_log::print(stage2_log::phases,"real_shape: D=%llu P=phi(D)/2=%llu baby_points=%llu giant_points=%llu num_poly_g=%llu loops=%llu B1=%llu B2=%llu S_bits=%u\n",s.d,s.p,s.p,s.giants,(1+(s.giants-1)/g_batch),(1+(s.giants-1)/g_batch)-1,b1,b2,bits);}
struct PointGenerator {
    cln::Runtime &runtime;mpz_srcptr n;Big a24;Point base;std::size_t w;std::unique_ptr<cls::Points> device;
    double kernel_seconds=0,kernel_max_seconds=0,coordinate_seconds=0,check_seconds=0,normalize_seconds=0,seed_seconds=0;
    Word launches=0,points=0,upload_bytes=0,download_bytes=0;
    Word base_prepares=0,base_bytes=0;double base_kernel_seconds=0;
    std::size_t chunk=0,group=0;
    cls::PointPlan plan{256,32,0,false};Word promoted_launches=0,max_command_points=0,budget_clamps=0;
    bool chain_requested=false,chain_enabled=false,short_scalar_batch=false;
    Word chain_launches=0,chain_points=0,chain_seeds=0,chain_recoveries=0;
    bool cpu_chains=false;
    size_t cpu_threads=1,parallel_min_points=4096;
    Word parallel_windows=0;double parallel_seconds=0;
    Word cpu_chain_babies=0,cpu_chain_giants=0,cpu_chain_recoveries=0;
    double chain_recovery_seconds=0,chain_kernel_seconds=0,chain_max_seconds=0,giant_kernel_seconds=0;
    Word giant_step=0;Point giant_base;bool use_giant_base=false;
    const Word first_giant;
    PointGenerator(cln::Runtime&r,mpz_srcptr modulus,const Big&x,const Big&a,const Shape&shape,const std::string& point_plan):runtime(r),n(modulus),a24(a),base{x,Big(1)},w((mpz_sizeinbase(n,2)+63)/64),first_giant(shape.first_giant){
        const auto&v=r.device().vendor;const bool amd=v.find("Advanced Micro Devices")!=v.npos||v=="AMD";
        const bool nvidia=v.find("NVIDIA")!=v.npos;
        const auto automatic=setting("ECM_OPENCL_POINT_AUTO",1);
        if(automatic>1)throw std::runtime_error("ECM_OPENCL_POINT_AUTO must be 0 or 1");
        // The bounded ramp is qualified separately from giant chains. Its
        // actual eligibility below still requires NVIDIA device points and
        // honors explicit chunk/group plans and POINT_AUTO=0.
        const auto wide_auto=setting("ECM_OPENCL_WIDE_AUTO",1);
        if(wide_auto>1)throw std::runtime_error("ECM_OPENCL_WIDE_AUTO must be 0 or 1");
        // The existing wide-AMD point qualification guard remains intact.
        // CPU points still feed the same native OpenCL polynomial pipeline.
        const char* mode=std::getenv("ECM_OPENCL_POINTS");
        if(mode&&std::string(mode)!="cpu"&&std::string(mode)!="device")throw std::runtime_error("ECM_OPENCL_POINTS must be cpu or device");
        group=std::size_t(setting("ECM_OPENCL_POINT_GROUP",nvidia?32:0));
        if(point_plan!="cpu"&&(!amd||w<=8))device=std::make_unique<cls::Points>(runtime,flatten({BigValue()},w),group);
        const std::size_t default_chunk=w<=8?1024:(nvidia&&w<=128)?256:w<=32?256:w<=64?128:w<=128?64:16;
        chunk=std::size_t(setting("ECM_OPENCL_POINT_CHUNK",default_chunk));
        if(!chunk||chunk>4096)throw std::runtime_error("ECM_OPENCL_POINT_CHUNK must be 1..4096");
        // Respect manual chunk/group plans and keep the existing wide/vendor
        // qualification guards. Only ordinary useful commands train the plan.
        const bool wide_ramp=wide_auto&&w>128&&w<=256;
        const bool adaptive=automatic&&device&&nvidia&&w>8&&(w<=128||wide_ramp)&&group==32&&
            !overridden("ECM_OPENCL_POINT_CHUNK")&&!overridden("ECM_OPENCL_POINT_GROUP");
        plan=cls::PointPlan(chunk,group,r.device().compute_units,adaptive,wide_ramp);
        const auto use=setting("ECM_OPENCL_GIANT_BASE",1);if(use>1)throw std::runtime_error("ECM_OPENCL_GIANT_BASE must be 0 or 1");use_giant_base=use!=0;
        const auto chain=setting("ECM_OPENCL_GIANT_CHAIN",0);if(chain>1)throw std::runtime_error("ECM_OPENCL_GIANT_CHAIN must be 0 or 1");
        const auto short_batch=setting("ECM_OPENCL_SHORT_POINT_BATCH",1);
        if(short_batch>1)throw std::runtime_error("ECM_OPENCL_SHORT_POINT_BATCH must be 0 or 1");
        // Qualify on actual point work, independent of polynomial carrier width.
        // Outside these short-scalar command sizes keep the measured wide ramp.
        short_scalar_batch=point_plan!="chain" && short_batch && plan.wide_ramp && w<=160 && use_giant_base &&
            r.device().name=="NVIDIA GeForce RTX 4060 Laptop GPU" &&
            shape.p>=32 && shape.p<=256 && shape.d/2<2048 &&
            shape.giants>=32 && shape.giants<=1152 &&
            !overridden("ECM_OPENCL_GIANT_CHAIN") && !overridden("ECM_OPENCL_POINT_WINDOW");
        chain_requested=chain!=0 || point_plan=="chain";
        chain_enabled=(chain_requested||short_scalar_batch)&&device&&use_giant_base;
        // A user who explicitly selects GMP can use the recurrence on larger
        // dense workloads without forcing an experimental environment switch.
        const bool dense_cpu=point_plan=="cpu" && shape.p>=4096 && shape.d/2<=6*shape.p && shape.giants>=shape.p;
        const auto cpu_chain=setting("ECM_OPENCL_CPU_CHAINS",wide_point_chains(shape,w) || dense_cpu);
        if(cpu_chain>1)throw std::runtime_error("ECM_OPENCL_CPU_CHAINS must be 0 or 1");
        cpu_chains=!device && cpu_chain;
        const bool local=cpu_chains && dense_cpu && (w==31 || w==192) &&
            r.device().name=="NVIDIA GeForce RTX 4060 Laptop GPU" && cpu_name().find("Ryzen AI 9 HX 370")!=std::string::npos;
        cpu_threads=setting("ECM_OPENCL_GIANT_CPU_THREADS",local?4:1);
        if(!cpu_threads || cpu_threads>4)throw std::runtime_error("ECM_OPENCL_GIANT_CPU_THREADS must be 1..4");
        if(overridden("ECM_OPENCL_GIANT_CPU_THREADS"))parallel_min_points=2;
    }
    Word chain_capacity()const {
        if(overridden("ECM_OPENCL_POINT_CHUNK"))return chunk; // Manual command bounds also govern chains.
        return std::max(Word(chunk),std::min(Word(4096),std::max(Word(1),Word(runtime.device().compute_units))*std::max(Word(1),Word(group))*4));
    }
    Big BigValue(){Big value;mpz_set(value.v,n);return value;}
    // xADD needs the difference. For adjacent giants it is the previous
    // multiple of [D]Q. Baby residues of an even D are all odd, so walking
    // with [2]Q can skip storing non-coprime indices without another ladder.
    void cpu_progression(const Point& origin,const Word* work,size_t count,Word stride,Values& x,Values& z) const {
        Point delta=stride==1?origin:twice(origin,a24,n);
        Point prev=ladder(origin,work[0],a24,n);
        Word at=work[0]+stride;
        Point curr=ladder(origin,at,a24,n);
        x.push_back(prev.x);z.push_back(prev.z);
        for(size_t j=1;j<count;++j){
            while(at<work[j]){
                Point next=sum(curr,delta,prev,n);
                prev=curr;curr=next;at+=stride;
            }
            x.push_back(curr.x);z.push_back(curr.z);
        }
    }
    Values parallel_giants(const Point& origin,const std::vector<Word>& work) const {
        const size_t parts=std::min(cpu_threads,work.size());
        auto segment=[&](size_t i){
            const auto lo=work.size()*i/parts,count=work.size()*(i+1)/parts-lo;
            Values x,z;x.reserve(count);z.reserve(count);
            cpu_progression(origin,work.data()+lo,count,1,x,z);
            // Successful batch inversion proves every denominator is a unit.
            return normalize(x,z,n,nullptr);
        };
        std::vector<std::future<Values>> jobs;
        for(size_t i=1;i<parts;++i)jobs.push_back(std::async(std::launch::async,segment,i));
        Values affine=segment(0);
        if(affine.empty())return {}; // Futures join before references expire.
        affine.reserve(work.size());
        for(auto& job:jobs){
            auto next=job.get();if(next.empty())return {};
            for(auto& value:next){affine.emplace_back();mpz_swap(affine.back().v,value.v);}
        }
        return affine;
    }
    // A chain may introduce a nonunit projective scale. Only the original
    // full-scalar ladders may supply a factor in this case.
    bool restore_nonunit(Values& x,Values& z,const Word* scalars) {
        Big product(1),g;
        for(const auto& v:z)product=mul(product,v,n);
        mpz_gcd(g.v,product.v,n);
        if(mpz_cmp_ui(g.v,1)==0)return false;
        for(size_t j=0;j<z.size();++j){auto p=ladder(base,scalars[j],a24,n);x[j]=p.x;z[j]=p.z;}
        return true;
    }
    Values generate(const std::vector<Word>&scalars,std::set<std::string>&f,Word&checked,Word step=1,std::size_t sample_span=0,Word regroup=0,Word total_giants=0){
        if(scalars.empty())throw std::runtime_error("empty point generation");
        const Point* origin=&base;std::vector<Word> reduced;
        if(step>1&&use_giant_base){
            if(giant_step!=step){
                const auto start=now();auto seed=ladder(base,step,a24,n);
                // Nonunit [D]Q is already one of the required giant points.
                // Inspect it before changing the base; never hide its factor.
                auto affine=normalize({seed.x},{seed.z},n,&f);seed_seconds+=now()-start;
                if(!f.empty())return {};
                giant_base={affine[0],Big(1)};giant_step=step;
            }
            origin=&giant_base;reduced.reserve(scalars.size());
            for(auto scalar:scalars){if(scalar%step)throw std::runtime_error("nonmultiple giant scalar");reduced.push_back(scalar/step);}
        }
        const auto&work=reduced.empty()?scalars:reduced;
        const bool chained=chain_enabled&&step>1&&!reduced.empty()&&work.size()>1;
        if(chained)for(std::size_t i=1;i<work.size();++i)if(work[i-1]==std::numeric_limits<Word>::max()||work[i]!=work[i-1]+1)throw std::runtime_error("nonconsecutive giant chain scalars");
        points+=scalars.size();const auto begin=now();Values x,z;if(device){
            const auto bits=scalar_bits(*std::max_element(work.begin(),work.end()));
            // Bound each scalar-ladder submission on display GPUs. Wide scalar
            // kernels are slow; a whole production giant batch can otherwise
            // become a single multi-second command. This is separate from the
            // polynomial batch size and is not a calibrated watchdog guarantee.
            // The qualified baby list fits in one command. Short-batch giants
            // use adjacent seeds instead, avoiding one long independent ladder launch.
            const bool batch_babies=short_scalar_batch && step==1;
            for(std::size_t first=0;first<scalars.size();){const auto remaining=scalars.size()-first;
                const auto wanted=chained?std::size_t(chain_capacity()):batch_babies?remaining:plan.chunk(bits);
                const auto mem=runtime.memory();const auto available=(mem.budget_bytes-mem.live_bytes)/(8*(2*w+1));
                const auto count=chained?std::min(remaining,std::max(std::min(chunk,remaining),std::min(wanted,std::size_t(available)))):plan.admit(wanted,remaining,std::size_t(available)),last=first+count;
                budget_clamps+=count<std::min(wanted,remaining);
                std::vector<Word> slice(work.begin()+first,work.begin()+last);
                const auto lanes=std::max(Word(1),Word(runtime.device().compute_units))*std::max(Word(1),Word(group));
                const auto segment=std::size_t(std::clamp((Word(count)+lanes-1)/lanes,Word(2),Word(32)));
                auto points=chained?device->consecutive(flatten({origin->x},w),flatten({origin->z},w),flatten({a24},w),slice.front(),count,segment):device->ladder(flatten({origin->x},w),flatten({origin->z},w),flatten({a24},w),slice);
                if(device->timing().base_upload_bytes){++base_prepares;base_bytes+=device->timing().base_upload_bytes;}
                base_kernel_seconds+=device->timing().prepare_seconds;
                kernel_seconds+=device->timing().kernel_seconds;upload_bytes+=device->timing().upload_bytes;++launches;
                if(step>1)giant_kernel_seconds+=device->timing().kernel_seconds;
                kernel_max_seconds=std::max(kernel_max_seconds,device->timing().kernel_seconds);
                if(chained){++chain_launches;chain_points+=count;chain_seeds+=1+(count-1)/segment;
                    chain_kernel_seconds+=device->timing().kernel_seconds;chain_max_seconds=std::max(chain_max_seconds,device->timing().kernel_seconds);}
                else{if(!batch_babies)plan.observe(device->timing().kernel_seconds,scalar_bits(*std::max_element(slice.begin(),slice.end())),slice.size());
                    promoted_launches+=slice.size()>chunk;max_command_points=std::max(max_command_points,Word(slice.size()));}
                auto xx=import(device->download(points.x),w),zz=import(device->download(points.z),w);
                download_bytes+=2*slice.size()*w*8;
                if(chained){
                    // A differential chain may acquire a nonunit projective
                    // scale on a composite target. Never interpret that scale
                    // as a factor: recompute the entire affected command from
                    // the ORIGINAL Q and full iD before normalization/oracles.
                    const auto recovery_begin=now();
                    chain_recoveries+=restore_nonunit(xx,zz,scalars.data()+first);
                    chain_recovery_seconds+=now()-recovery_begin;
                }
                x.insert(x.end(),xx.begin(),xx.end());z.insert(z.end(),zz.begin(),zz.end());
                first=last;
            }
        }else if(cpu_chains && cpu_threads>1 && !reduced.empty() && work.size()>=parallel_min_points){
            x=parallel_giants(*origin,work);
            parallel_seconds+=now()-begin;++parallel_windows;cpu_chain_giants+=work.size();
            if(x.empty()){
                // No chain-generated factor is admissible. Recover the entire
                // original window before the point checks and factor extraction.
                ++cpu_chain_recoveries;
                for(auto scalar:scalars){auto p=ladder(base,scalar,a24,n);x.push_back(p.x);z.push_back(p.z);}
            }
        }else if(cpu_chains && work.size()>1 && (step==1 || !reduced.empty())){
            x.reserve(work.size());z.reserve(work.size());
            cpu_progression(*origin,work.data(),work.size(),step==1?2:1,x,z);
            cpu_chain_recoveries+=restore_nonunit(x,z,scalars.data());
            (step==1?cpu_chain_babies:cpu_chain_giants)+=work.size();
        }else{for(auto scalar:work){auto p=ladder(*origin,scalar,a24,n);x.push_back(p.x);z.push_back(p.z);}}
        coordinate_seconds+=now()-begin;
        // Always compare rebased points with the original [iD]Q ladder,
        // including the CPU fallback. This oracle does not reuse giant_base.
        {const auto check_begin=now();
            // A wider generation window must preserve the three original
            // samples of EVERY G batch, including the final short batch.
            const auto span=sample_span?sample_span:scalars.size();
            std::set<std::size_t> samples;
            for(std::size_t lo=0;lo<scalars.size();lo+=span){const auto count=std::min(span,scalars.size()-lo);
                samples.insert({lo,lo+count/2,lo+count-1});}
            if(regroup){
                // Also check the actual polynomial blocks (including the final short one).
                const Word first=scalars.front()/step-first_giant,end=first+scalars.size();
                for(Word lo=first-first%regroup;lo<end;){const Word count=std::min(regroup,total_giants-lo);
                    for(Word at:{lo,lo+count/2,lo+count-1})if(at>=first && at<end)samples.insert(size_t(at-first));
                    lo+=count;
                }
            }
            for(auto k:samples){const auto oracle=ladder(base,scalars[k],a24,n);auto cross=sub(mul(x[k],oracle.z,n),z.empty()?oracle.x:mul(z[k],oracle.x,n),n);if(mpz_sgn(cross.v))throw std::runtime_error("OpenCL ladder GMP mismatch");checked+=w*2;}
            check_seconds+=now()-check_begin;
        }
        if(z.empty())return x; // Segment inversions already produced affine coordinates.
        const auto norm_begin=now();auto out=normalize(x,z,n,&f);normalize_seconds+=now()-norm_begin;return out;
    }
};
Big curve_a24(Word sigma,mpz_srcptr n,std::set<std::string>&f){Big s(sigma),u=sub(mul(s,s,n),Big(5),n),v=mul(Big(4),s,n);auto u3=mul(mul(u,u,n),u,n),d=sub(v,u,n);auto numerator=mul(mul(mul(d,d,n),d,n),add(mul(Big(3),u,n),v,n),n),den=mul(Big(16),mul(u3,v,n),n);Big inv,g;if(!mpz_invert(inv.v,den.v,n)){mpz_gcd(g.v,den.v,n);factor(f,g.v,n);if(f.empty())throw std::runtime_error("degenerate Suyama curve");return {}; }return mul(numerator,inv,n);}
std::string result_json(const std::set<std::string>&f){std::string text="\"hits\":"+std::to_string(f.size())+",\"bad_factors\":0,\"factors\":[";for(const auto&v:f){if(text.back()!='[')text+=',';text+='"'+v+'"';}return text+']';}
}

int ecm_opencl_stage2_list_devices(){try{for(const auto&d:cln::devices())std::cout<<"opencl_device: index="<<d.index<<" name="<<d.name<<" vendor="<<d.vendor<<" driver="<<d.driver<<" supported="<<d.supported<<" global_bytes="<<d.global_bytes<<" reason="<<d.reason<<'\n';return 0;}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}}
int ecm_gpu_stage2_default_log_level(){return stage2_log::batches;}
int ecm_gpu_stage2_set_log_level(int level){if(level<0||level>4)return 2;stage2_log::level=level;return 0;}
int ecm_gpu_stage2_set_ntt_counts(bool on){counts_enabled=on;return 0;}
int ecm_gpu_stage2_set_relocation(bool on){return on?2:0;}
int ecm_gpu_stage2_set_algorithm(EcmStage2GpuAlgorithm alg){return alg==EcmStage2GpuAlgorithm::Eds?2:0;}
int ecm_gpu_stage2_check_configuration(){return 0;}
int ecm_gpu_stage2_set_short_ntt_batches(const EcmStage2NttBatchSample*,size_t count){return count?2:0;}
bool ecm_gpu_stage2_shape_query(uint64_t coefficients,int bits,uint64_t*length,uint64_t*slots){try{auto s=cls::integer_shape(bits,coefficients);if(length)*length=s.length;if(slots)*slots=coefficients*2-1;return true;}catch(...){return false;}}
int ecm_gpu_stage2_device_info(int index,EcmStage2DeviceInfo*info,const char*expected){try{const auto ds=cln::devices();if(index<0||size_t(index)>=ds.size()||!info)return 2;const auto&d=ds[index];*info={};info->total_bytes=d.global_bytes;info->fixed_mode=-2;
    // OpenCL 1.2 has no portable free-memory or UUID query. This is a device
    // identity token, not a hardware UUID and never a free-memory promise.
    Word a=14695981039346656037ull,b=1099511628211ull;for(unsigned char c:d.platform+d.vendor+d.name+d.driver+std::to_string(index)){a=(a^c)*1099511628211ull;b=(b^c)*1099511628211ull;}
    std::snprintf(info->uuid_hex,sizeof(info->uuid_hex),"%016llx%016llx",a,b);return expected&&std::string(expected)!=info->uuid_hex?2:0;}catch(...){return 2;}}
int ecm_gpu_stage2_plan(const char*n, uint64_t sigma,uint64_t b1,uint64_t b2,uint64_t d,int device,void(*report)(const char*,void*),void*ctx,unsigned carrier,uint64_t b2_min){try{ecm_stage2::ModulusContext m;std::string error;if(!m.configure(n,16,carrier,error,ecm_stage2::opencl_max_input_bits))throw std::runtime_error(error);auto ds=cln::devices();if(device<0||size_t(device)>=ds.size())throw std::runtime_error("OpenCL device index");const auto s=choose(d,b2,unsigned(m.S),budget(ds[device]),b2_min);print_shape(s,b1,b2,unsigned(m.S),g_batch_size(s,ds[device],m.W,carrier));std::ostringstream text;text<<"{\"backend\":\"opencl-ntt\",\"D\":"<<s.d<<",\"P\":"<<s.p<<",\"giant_first\":"<<s.first_giant<<",\"giant_points\":"<<s.giants<<",\"estimated_payload_bytes\":"<<s.bytes<<",\"payload_budget_bytes\":"<<budget(ds[device])<<",\"live_free_memory_known\":false}";report(text.str().c_str(),ctx);return 0;}catch(const std::exception&e){std::cerr<<"OpenCL plan: "<<e.what()<<'\n';return 2;}}
int ecm_gpu_stage2_tune_ntt(int,int,int,int,uint64_t,void(*)(const char*,void*),void*,bool){return 2;}
int ecm_gpu_stage2_tune_ntt_batches(int,int,int,int,uint64_t,const uint64_t*,size_t,void(*)(const char*,void*),void*,bool){return 2;}

int ecm_gpu_stage2_run(const char*n,const char*x,uint64_t sigma,uint64_t b1,uint64_t b2,uint64_t d,int index,void(*report)(const char*,void*),void*ctx,unsigned carrier,EcmStage2Metrics*metrics,const char*a24,const EcmStage2GpuHandoff*,uint64_t b2_min,const EcmStage2RunPlanHook *run_plan){
    try{
        if(!n||!x||!report||b1<2||b2<=b1||b2>uint64_t(INT64_MAX)-8192||
           (b2_min && (b2_min<b1 || b2_min>=b2)))throw std::runtime_error("invalid Stage2 bounds");
        stage2_log::phase("Plan Stage2 bounds and OpenCL payload");
        const double begin=now();ecm_stage2::ModulusContext m;std::string error;if(!m.configure(n,16,carrier,error,ecm_stage2::opencl_max_input_bits))throw std::runtime_error(error);
        Big saved;if(mpz_set_str(saved.v,x,16)||mpz_sgn(saved.v)<0||mpz_cmp(saved.v,m.target())>=0)throw std::runtime_error("invalid Stage1 X");
        auto ds=cln::devices();if(index<0||size_t(index)>=ds.size()||!ds[index].supported)throw std::runtime_error("unsupported OpenCL device index");const auto s=choose(d,b2,unsigned(m.S),budget(ds[index]),b2_min);
        const auto requested_window=setting("ECM_OPENCL_POINT_WINDOW",0);
        if(requested_window>65536)throw std::runtime_error("ECM_OPENCL_POINT_WINDOW must be 0..65536");
        if(run_plan && run_plan->report)
            run_plan->report({s.d,s.p,s.giants,uint64_t(m.S),s.bytes,budget(ds[index]),0},run_plan->context);
        EcmStage2Metrics result;result.d=s.d;result.p=s.p;result.giant_points=s.giants;result.giant_first=s.first_giant;result.giant_last=s.first_giant+s.giants-1;result.phases.seconds[0]=now()-begin;
        stage2_log::phase("Initialize OpenCL arithmetic and validate");
        cln::Options options;options.device=index;options.budget_bytes=budget(ds[index]);options.resource_root=resources();
        const auto cache=setting("ECM_OPENCL_CACHE_PROGRAMS",1);if(cache>1)throw std::runtime_error("ECM_OPENCL_CACHE_PROGRAMS must be 0 or 1");options.cache_programs=cache!=0;cln::Runtime runtime(options);
        cls::ArithmeticOptions arithmetic;Big modulus;mpz_set(modulus.v,m.N);arithmetic.product.modulus=flatten({modulus},m.W);arithmetic.product.mersenne=carrier!=0;
        const bool production_gathers=ds[index].name=="NVIDIA GeForce RTX 4060 Laptop GPU" && s.p>=32768;
        const auto batch_gathers=setting("ECM_OPENCL_BATCH_GATHERS",production_gathers);
        if(batch_gathers>1)throw std::runtime_error("ECM_OPENCL_BATCH_GATHERS must be 0 or 1");
        arithmetic.batch_gathers=batch_gathers!=0;
        const bool paired_shape=(m.W==31 && s.p==80640) || (m.W==192 && s.p==13440);
        const bool paired_default=!carrier && paired_shape && s.chunk>=4096 &&
            ds[index].name=="NVIDIA GeForce RTX 4060 Laptop GPU";
        const auto paired=setting("ECM_OPENCL_QUADRATIC_G_LEAVES",paired_default);
        if(paired>1)throw std::runtime_error("ECM_OPENCL_QUADRATIC_G_LEAVES must be 0 or 1");
        arithmetic.quadratic_g_leaves=paired!=0;
        const auto monic=setting("ECM_OPENCL_MONIC_G_LEVELS",paired_default && m.W==192);
        if(monic>1)throw std::runtime_error("ECM_OPENCL_MONIC_G_LEVELS must be 0 or 1");
        arithmetic.monic_g_levels=monic!=0;
        cls::Arithmetic field(runtime,arithmetic);std::set<std::string> factors;Big a;if(a24){if(mpz_set_str(a.v,a24,16)||mpz_sgn(a.v)<0||mpz_cmp(a.v,m.target())>=0)throw std::runtime_error("invalid curve a24");}else a=curve_a24(sigma,m.target(),factors);
        auto trial=choose_points(ds[index],s,(m.target_bits()+63)/64,m.W,carrier,options.budget_bytes);
        PointGenerator generator(runtime,m.target(),saved,a,s,trial.plan);double sentinel_seconds=0;cls::GTreeTiming tree_timing;
        const bool time_tree=stage2_log::enabled(stage2_log::phases);
        if(!trial.key.empty())stage2_log::print(stage2_log::curve,"opencl_point_tune: plan=%s collect=%d key=%s\n",trial.plan.c_str(),int(trial.collect),trial.key.c_str());
        // Real device multiply, independently checked with GMP before any result.
        const auto self=field.download(field.multiply(field.upload(flatten({Big(1),Big(2)},m.W),2),field.upload(flatten({Big(3),Big(1)},m.W),2)));
        auto check=import(self,m.W);for(std::size_t k=0;k<3;++k){Big v(k==0?3:k==1?7:2);mpz_mod(v.v,v.v,m.N);if(mpz_cmp(v.v,check[k].v))throw std::runtime_error("OpenCL polynomial startup selftest");}result.selftest_cases=1;result.checked+=self.size();
        result.phases.seconds[1]=now()-begin-result.phases.seconds[0];
        std::cout<<"stage2_opencl: device="<<index<<" name="<<ds[index].name<<" target_bits="<<m.target_bits()<<" arithmetic_bits="<<m.S<<" carrier="<<carrier<<" point_backend="<<(generator.device?"opencl":"cpu_gmp")<<" point_chunk="<<generator.chunk<<" point_group="<<generator.group<<" giant_base="<<generator.use_giant_base<<" normalization=cpu_batch256 gcd=cpu_gmp payload_budget_bytes="<<options.budget_bytes<<" free_memory_known=0\n";
        const auto g_batch=g_batch_size(s,ds[index],m.W,carrier);
        print_shape(s,b1,b2,unsigned(m.S),g_batch);
        {
            const auto mem=runtime.memory();
            stage2_log::print(stage2_log::phases,"stage2_memory: scope=opencl_buffers used_bytes=%llu budget_bytes=%llu\n",
                mem.live_bytes,mem.budget_bytes);
        }
        auto finish=[&](){field.finish();runtime.finish();for(const auto&f:factors){Big v;if(mpz_set_str(v.v,f.c_str(),10))throw std::runtime_error("factor encoding");if(mpz_cmp_ui(v.v,1)<=0||mpz_cmp(v.v,m.target())>=0||!mpz_divisible_p(m.target(),v.v))throw std::runtime_error("factor validation");}
            const double tail=now()-begin-result.phases.total();result.phases.seconds[9]=std::max(0.,tail);result.phases.complete=true;result.total_seconds=result.phases.total();result.init_seconds=0;for(unsigned k=0;k<4;++k)result.init_seconds+=result.phases.seconds[k];result.main_seconds=result.total_seconds-result.init_seconds;result.clean=true;result.fold_resident=true;result.frontier_resident=true;
            const auto mem=runtime.memory();stage2_log::print(stage2_log::curve,"stage2_full_wall: curve=1 shape=%.6f init=%.6f main=%.6f total=%.6f backend=opencl-ntt (planning/JIT/selftest included; Stage1 excluded)\n",result.phases.seconds[0],result.init_seconds,result.main_seconds,result.total_seconds);
            stage2_log::print(stage2_log::phases,"opencl_payload: live_bytes=%llu peak_bytes=%llu budget_bytes=%llu scope=owned_buffers\n",mem.live_bytes,mem.peak_bytes,mem.budget_bytes);
            stage2_log::print(stage2_log::phases,"opencl_points: points=%llu launches=%llu coordinates=%.6f kernel=%.6f sample_checks=%.6f normalize=%.6f seed=%.6f\n",generator.points,generator.launches,generator.coordinate_seconds,generator.kernel_seconds,generator.check_seconds,generator.normalize_seconds,generator.seed_seconds);
            if(generator.cpu_chains)stage2_log::print(stage2_log::phases,"opencl_cpu_chain: baby_points=%llu giant_points=%llu recovery_windows=%llu\n",generator.cpu_chain_babies,generator.cpu_chain_giants,generator.cpu_chain_recoveries);
            if(generator.parallel_windows)stage2_log::print(stage2_log::phases,"opencl_cpu_giants: threads=%zu windows=%llu affine_wall=%.6f (included in coordinates)\n",generator.cpu_threads,generator.parallel_windows,generator.parallel_seconds);
            stage2_log::print(stage2_log::phases,"opencl_point_base: prepares=%llu h2d_bytes=%llu kernel=%.6f (included in coordinates)\n",generator.base_prepares,generator.base_bytes,generator.base_kernel_seconds);
            stage2_log::print(stage2_log::phases,"opencl_point_io: h2d_bytes=%llu d2h_bytes=%llu (kernel nested in coordinates; point timings nested in baby/giant)\n",generator.upload_bytes,generator.download_bytes);
            stage2_log::print(stage2_log::phases,"opencl_point_command: max_kernel_seconds=%.6f chunk=%llu group=%llu\n",generator.kernel_max_seconds,Word(generator.chunk),Word(generator.group));
            stage2_log::print(stage2_log::phases,"opencl_point_plan: enabled=%d compute_units=%u seed_chunk=%llu ceiling=%llu samples=%llu promotions=%llu max_points=%llu budget_clamps=%llu target_seconds=%.3f seconds_per_bit=%.6f wide_ramp=%d ramp_stopped=%d growth_limit=%.3f ramp_accepted=%llu ramp_next=%llu seed_efficiency_limit=%.3f short_scalar_batch=%d\n",int(generator.plan.enabled),runtime.device().compute_units,Word(generator.chunk),Word(generator.plan.ceiling),Word(generator.plan.samples),generator.promoted_launches,generator.max_command_points,generator.budget_clamps,generator.plan.wide_ramp?0.:cls::PointPlan::target_seconds,generator.plan.seconds_per_bit,int(generator.plan.wide_ramp),int(generator.plan.ramp_stopped),cls::PointPlan::growth_limit,Word(generator.plan.accepted),Word(generator.plan.proposed),cls::PointPlan::seed_efficiency_limit,int(generator.short_scalar_batch));
            stage2_log::print(stage2_log::phases,"opencl_giant_chain: requested=%d enabled=%d launches=%llu points=%llu seed_pairs=%llu recovery_commands=%llu guard_and_recovery_seconds=%.6f kernel=%.6f max_kernel_seconds=%.6f giant_kernel=%.6f\n",int(generator.chain_requested),int(generator.chain_enabled),generator.chain_launches,generator.chain_points,generator.chain_seeds,generator.chain_recoveries,generator.chain_recovery_seconds,generator.chain_kernel_seconds,generator.chain_max_seconds,generator.giant_kernel_seconds);
            stage2_log::print(stage2_log::phases,"opencl_split: baby=%.6f ftree_inverse=%.6f giant=%.6f gtree_fold=%.6f\n",result.phases.seconds[2],result.phases.seconds[3],result.giant_seconds,result.gtrees_seconds);
            stage2_log::print(stage2_log::phases,"opencl_tail: leaf_oracle=%.6f descent=%.6f accum=%.6f\n",sentinel_seconds,result.descent_seconds,result.accum_seconds);
            const auto programs=runtime.programs();stage2_log::print(stage2_log::phases,"opencl_programs: builds=%llu hits=%llu build_seconds=%.6f cache=%d scope=context\n",programs.builds,programs.hits,programs.build_seconds,int(options.cache_programs));
            stage2_log::print(stage2_log::phases,"opencl_gathers: batched=%d row_kernels=%llu rows=%llu single_copies=%llu copy_bytes=%llu borrowed=%llu\n",int(arithmetic.batch_gathers),field.stats().gather_kernels,field.stats().gather_rows,field.stats().device_copies,field.stats().device_copy_bytes,field.stats().borrowed_gathers);
            if(time_tree && tree_timing.build>0){
                stage2_log::print(stage2_log::phases,"opencl_gtree_wall: build=%.6f fold_product=%.6f remainder=%.6f quotient=%.6f qF=%.6f (host seconds, nested in gtree_fold)\n",tree_timing.build,tree_timing.fold_product,tree_timing.remainder,tree_timing.division.quotient,tree_timing.division.product);
                std::ostringstream levels;for(size_t i=0;i<tree_timing.level.size();++i)if(tree_timing.level[i]>0)levels<<' '<<i<<':'<<std::fixed<<std::setprecision(4)<<tree_timing.level[i];
                stage2_log::print(stage2_log::phases,"opencl_gtree_levels:%s\n",levels.str().c_str());
            }
            if(arithmetic.monic_g_levels)stage2_log::print(stage2_log::phases,"opencl_g_monic: pairs=%llu\n",field.stats().monic_pairs);
            if(arithmetic.quadratic_g_leaves)stage2_log::print(stage2_log::phases,"opencl_g_leaves: quadratic_pairs=%llu\n",field.stats().quadratic_pairs);
            stage2_log::print(stage2_log::phases,"opencl_checks: startup_cases=%llu checked_words=%llu bad=0 point_samples=GMP leaf_sentinels=GMP factors=divisibility\n",result.selftest_cases,result.checked);
            if(counts_enabled){std::cout<<"ntt_lengths:";for(const auto&entry:field.stats().ntt_transforms)std::cout<<' '<<entry.first<<':'<<entry.second;std::cout<<" backend=opencl scope=transforms\n";}
            if(factors.empty()){
                try{trial.record(result.total_seconds);}
                catch(const std::exception&e){std::cerr<<"opencl_point_tune: observation not saved: "<<e.what()<<'\n';}
            }
            if(metrics)*metrics=result;const auto json=result_json(factors);report(json.c_str(),ctx);return 0;};
        if(!factors.empty())return finish();
        stage2_log::phase("Generate and normalize baby points");double t=now();std::vector<Word> indices;indices.reserve(s.p);for(Word j=1;j<=s.d/2;++j)if(std::gcd(j,s.d)==1)indices.push_back(j);if(indices.size()!=s.p)throw std::runtime_error("D/phi baby count");auto babies=generator.generate(indices,factors,result.checked);result.phases.seconds[2]=now()-t;if(!factors.empty())return finish();
        if(b2_min && b2_min<s.d/2){
            // Baby points already prove the coprime residues. Check primes
            // dividing the wheel, which have no baby representative.
            const auto check_prime=[&](Word prime){
                if(prime<=b2_min || prime>std::min<Word>(b2,s.d/2))return;
                const auto point=ladder(generator.base,prime,a,m.target());
                Big gcd;
                mpz_gcd(gcd.v,point.z.v,m.target());
                factor(factors,gcd.v,m.target());
            };
            auto rest=s.d;
            for(Word prime=2;prime<=rest/prime;++prime)if(rest%prime==0){
                check_prime(prime);
                do {rest/=prime;} while(rest%prime==0);
            }
            if(rest>1)check_prime(rest);
            result.phases.seconds[2]=now()-t;
            if(!factors.empty())return finish();
        }
        stage2_log::phase("Build baby-point F tree and polynomial inverse");t=now();cls::Resultant tree(field,field.upload(flatten(babies,m.W),babies.size()));result.phases.seconds[3]=now()-t;
        std::vector<std::size_t> sentinels;for(auto k:std::set<std::size_t>{0,std::size_t(s.p/2),std::size_t(s.p-1)})sentinels.push_back(k);Values expected(sentinels.size(),Big(1));
        // The point window may span several G batches. Keep G boundaries
        // unchanged and admit the host coordinate staging independently.
        const auto window_cap=(setting("NTT_S4_BATCH_MB",64)<<20)/(6*m.W*8);
        auto window_request=overridden("ECM_OPENCL_POINT_WINDOW")?requested_window:generator.plan.window(s.chunk,window_cap);
        if(!overridden("ECM_OPENCL_POINT_WINDOW")&&generator.chain_enabled)window_request=std::max(window_request,std::min(window_cap,generator.chain_capacity()));
        const auto admitted_window=std::min(window_request,window_cap);
        const auto point_window=std::max(s.chunk,(admitted_window/s.chunk)*s.chunk);
        stage2_log::print(stage2_log::phases,"opencl_point_window: requested=%llu effective=%llu cap=%llu G_batch=%llu source=%s\n",requested_window,point_window,window_cap,g_batch,overridden("ECM_OPENCL_POINT_WINDOW")?"explicit":generator.chain_enabled?"chain":generator.plan.enabled?"adaptive":"default");
        stage2_log::phase("Giant points, G trees and fold");const double loop=now();Word batches=0,filled=0;cls::Polynomial roots;
        for(Word first=1;first<=s.giants;){const auto amount=std::min(point_window,s.giants-first+1);indices.resize(amount);for(Word k=0;k<amount;++k)indices[k]=(s.first_giant+first-1+k)*s.d;
            t=now();auto window=generator.generate(indices,factors,result.checked,s.d,std::size_t(s.chunk),g_batch!=s.chunk?g_batch:0,s.giants);result.giant_seconds+=now()-t;
            if(!factors.empty()){result.phases.seconds[6]=now()-loop;return finish();}
            for(Word offset=0;offset<amount;){
                const auto target=std::min(g_batch,filled+(s.giants-first+1));
                const auto count=std::min(target-filled,amount-offset);
                Values giants(window.begin()+std::size_t(offset),window.begin()+std::size_t(offset+count));
                t=now();for(std::size_t k=0;k<sentinels.size();++k)for(const auto&g:giants)expected[k]=mul(expected[k],sub(babies[sentinels[k]],g,m.target()),m.target());
                sentinel_seconds+=now()-t;t=now();
                auto packed=flatten(giants,m.W);
                if(count==target)roots=field.upload(packed,count);
                else{
                    if(!filled)roots=field.allocate_roots(target);
                    field.write_roots(field.window(roots,filled,count),packed);
                }
                first+=count;offset+=count;filled+=count;
                if(filled==target){
                    tree.append(roots,time_tree?&tree_timing:nullptr);roots={};filled=0;++batches;
                    if(stage2_log::enabled(stage2_log::batches)){
                        const auto mem=runtime.memory();
                        std::cout<<"batched_progress: batch="<<batches<<'/'<<(1+(s.giants-1)/g_batch)<<" points="<<first-1<<'/'<<s.giants
                            <<" backend=opencl scope=opencl_buffers used_bytes="<<mem.live_bytes<<" budget_bytes="<<mem.budget_bytes<<'\n';
                    }
                }
                result.gtrees_seconds+=now()-t;
            }
        }result.phases.seconds[6]=now()-loop;
        stage2_log::phase("Normalize fold and descend F tree");t=now();const auto leaves=import(field.download(tree.values()),m.W);result.descent_seconds=now()-t;result.phases.seconds[7]=result.descent_seconds;
        for(std::size_t k=0;k<sentinels.size();++k){Big v;mpz_mod(v.v,leaves[sentinels[k]].v,m.target());if(mpz_cmp(v.v,expected[k].v))throw std::runtime_error("OpenCL full-range leaf sentinel mismatch");result.checked+=m.W;}
        stage2_log::phase("Accumulate leaf products and GCD");t=now();Big product,g;
        for(std::size_t lo=0;lo<leaves.size();lo+=64){const auto hi=std::min(lo+64,leaves.size());mpz_set_ui(product.v,1);for(std::size_t k=lo;k<hi;++k){mpz_mul(product.v,product.v,leaves[k].v);mpz_mod(product.v,product.v,m.target());}mpz_gcd(g.v,product.v,m.target());factor(factors,g.v,m.target());
            if(mpz_cmp_ui(g.v,1)>0)for(std::size_t k=lo;k<hi;++k){mpz_gcd(g.v,leaves[k].v,m.target());factor(factors,g.v,m.target());}}
        result.accum_seconds=now()-t;result.phases.seconds[8]=result.accum_seconds;return finish();
    }catch(const std::exception&e){std::cerr<<"OpenCL Stage2 failed: "<<e.what()<<'\n';return 2;}
}
