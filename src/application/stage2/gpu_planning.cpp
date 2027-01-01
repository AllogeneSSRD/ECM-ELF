#include "common/stage2/giant_policy.h"
#include "common/stage2/schedule_policy.h"
#include "common/stage2/planning/initial_memory.h"
// Stage2 selection, calibration and profile publication; one complete planning TU.
#define NOMINMAX
#include <windows.h>
#ifndef ECM_STAGE2_OPENCL
#include <cuda_runtime_api.h>
#include "cuda/runtime/tune_device.h"
#endif
#include "common/stage2/gpu_engine.h"
#include "gpu_policy.h"
#include "common/stage2/modulus.h"
#include "io/worktodo.h"
#include "ecm/stage1/bounds.h"
#include "ecm/platform/program_version.h"
#include "ecm/platform/fingerprint.h"
#include "gpu_planning.h"
#include "common/stage2/input.h"
#include "task.h"
#include "process.h"
#include "gpu_backend.h"
#include "io/generated/ecm_config_generated.h"
#include "common/stage2/planning/cost_profile.h"
#include "common/stage2/planning/preplan.h"
#include "common/stage2/planning/d_search.h"
#include "common/stage2/planning/tune_search.h"
#include "common/stage2/planning/tune_format.h"
#include "common/stage2/planning/tune_ecm.h"
#include "common/stage2/planning/tune_prediction.h"
#include "common/stage2/planning/tune_components.h"
#include "common/stage2/planning/tune_ntt_profile.h"
#include "common/stage2/planning/auto_b2.h"
#include "common/stage2/time_adjustment.h"
#include "common/stage2/planning/portable_model.h"
#include "common/stage2/planning/width_prediction.h"
#include "common/stage2/planning/runtime_tune.h"
#include "common/stage2/geometry.h"
#include "platform/compute_log.h"
#include "ecm/io/stage2_checkpoint.h"
#include "ecm/io/save.h"
#include "io/json.h"
#include "ecm/io/results.h"
#include "io/files.h"
#include "io/tune_file.h"
#include "common/stage2/planning/tune_calibration.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>
#include <iomanip>
#include <sstream>
#include <random>

#ifndef NTT_GL_ADD_SUB_MASK
#define NTT_GL_ADD_SUB_MASK 0
#endif

namespace s2prod {
namespace fs=std::filesystem;
namespace pt=ecm_stage2::tune::portable;
namespace et=ecm_stage2::tune;
struct PortableQuiet {
    int previous=stage2_log::level;
    PortableQuiet(){ecm_gpu_stage2_set_log_level(stage2_log::quiet);stage2_log::level=stage2_log::quiet;}
    ~PortableQuiet(){ecm_gpu_stage2_set_log_level(previous);stage2_log::level=previous;}
};
std::string portable_identity(const fs::path &evidence) {
    const auto image=engine_image();
    const auto hash=ecm_stage2::sha256_file(image);
    append(evidence/"identity.jsonl","{\"binary_sha256\":"+ecm_results::json::quote(hash)+",\"binary\":"+ecm_results::json::quote(image.string())+"}");
    const auto manifest=image.parent_path()/"build_manifest.json";
    if(fs::is_regular_file(manifest))fs::copy_file(manifest,evidence/"build_manifest.json",fs::copy_options::none);
    return hash;
}
static fs::path source_receipts(const fs::path& path) {
    return path.parent_path()/"cache"/"tune"/(path.stem().u8string()+".stage2.sources");
}
pt::Profile portable_snapshot(const fs::path &path,const std::optional<std::string> &bytes) {
#ifndef ECM_STAGE2_OPENCL
    pt::discover_devices();
#endif
    if(!bytes)return {};
    try {
        auto profile=pt::Profile::parse(*bytes,false,path);
        if (profile.model_file()) {
            if (const auto bytes=ecm_io::read_tune_file(source_receipts(path))) {
                std::istringstream input(*bytes);
                std::string stamp,id;
                while (input>>stamp>>id)
                    if(stamp.size()==30 && id.size()==32)profile.sources.emplace(stamp,id);
            }
        } else profile.to_model();
        return profile;
    }
    catch(const pt::UnsupportedFormat &) {
        std::cout<<"tune_profile_reset: incompatible development format; calibration will regenerate "<<path.string()<<std::endl;
        return pt::Profile::parse(*bytes,true,path);
    }
}
pt::Profile portable_read(const fs::path &path) {
    return portable_snapshot(path,ecm_io::read_tune_file(path));
}
pt::Profile portable_import(const fs::path &path) {
    const auto bytes=ecm_io::read_tune_file(path);
    if(!bytes)throw std::runtime_error("missing tune input: "+path.u8string());
    auto profile=pt::Profile::parse(*bytes,false,path);
    profile.to_model();
    return profile;
}
using TuneFileStamp=std::array<DWORD,7>;
struct PreparedRuntimeProfile {
    TuneFileStamp stamp;
    pt::Profile profile;
};
static std::optional<TuneFileStamp> tune_file_stamp(const fs::path &path) {
    if(path.empty())return std::nullopt;
    Handle file;
    file.value=CreateFileW(path.c_str(),FILE_READ_ATTRIBUTES,FILE_SHARE_READ|FILE_SHARE_WRITE|FILE_SHARE_DELETE,
        nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    BY_HANDLE_FILE_INFORMATION info{};
    if(file.value==INVALID_HANDLE_VALUE || !GetFileInformationByHandle(file.value,&info))return std::nullopt;
    return TuneFileStamp{info.dwVolumeSerialNumber,info.nFileIndexHigh,info.nFileIndexLow,
        info.ftLastWriteTime.dwHighDateTime,info.ftLastWriteTime.dwLowDateTime,info.nFileSizeHigh,info.nFileSizeLow};
}
std::shared_ptr<const PreparedRuntimeProfile> prepare_runtime_profile(const Options &o) {
    const auto path=fs::path(o.tune_profile);
    const auto stamp=tune_file_stamp(path);
    if(!stamp)return {};
    auto profile=portable_read(path);
    if(stamp!=tune_file_stamp(path))return {};
    return std::make_shared<PreparedRuntimeProfile>(PreparedRuntimeProfile{*stamp,std::move(profile)});
}
static pt::Profile read_runtime_profile(const Options &o) {
    const auto path=fs::path(o.tune_profile);
    const bool cached=o.queue_tune_snapshot && tune_file_stamp(path)==o.queue_tune_snapshot->stamp;
    auto profile=cached?o.queue_tune_snapshot->profile:portable_read(path);
    if(o.queue_tune_observation.empty() || o.queue_tune_observation=="null")return profile;
    const auto feedback=ecm_results::json::parse(o.queue_tune_observation);
    auto sample=et::fields(feedback.get("sample").dump());
    sample["condition"]=std::to_string(profile.condition(et::fields(feedback.get("condition").dump())));
    const auto key=pt::scope(sample);
    const auto stamp=pt::updated_at(sample);
    const bool present=std::any_of(profile.samples.begin(),profile.samples.end(),[&](const auto &saved){
        return pt::measured(saved)&&pt::scope(saved)==key&&pt::updated_at(saved)>=stamp;
    });
    const bool added=!stamp.empty()&&!present&&profile.update(std::move(sample),o.runtime_samples);
    stage2_log::print(stage2_log::debug,"stage2_queue_tune_profile: snapshot=%d applied=%d\n",int(cached),int(added));
    return profile;
}
et::Fields portable_condition(const Options &o) {
#ifndef ECM_STAGE2_OPENCL
    pt::discover_devices();
#endif
    EcmStage2DeviceInfo info;if(ecm_gpu_stage2_device_info(o.device,&info))throw std::runtime_error("cannot query tuning device");
    et::Fields f={{"uuid_hex",ecm_results::json::quote(info.uuid_hex)},{"sm_major",std::to_string(info.major)},
        {"sm_minor",std::to_string(info.minor)},{"cuda_runtime",std::to_string(info.runtime)},
        {"cuda_driver",std::to_string(info.driver)},{"gl_fixed_mode",std::to_string(info.fixed_mode)},
        {"outer_unroll_u",std::to_string(info.outer_unroll_u)},{"add_sub_mask",std::to_string(NTT_GL_ADD_SUB_MASK)},
        {"batch_mb",std::to_string(o.batch)},{"arena_mb",std::to_string(o.arena)},{"fold_mb",std::to_string(o.owner_mb)},
        {"env_condition_tag",ecm_results::json::quote(o.condition_tag)}};
    for(const auto &e:tune_environment())if(e.first!="giant_seed_coop" && e.first!="s4_coop_reduce" && e.first!="s4_coop_tpb" && e.first!="s4_coop_kernel")f["env_"+e.first]=e.second;
    return pt::compact_condition(std::move(f));
}
void configure_short_ntt_batches(const Options &o) {
    // Matching ignores only the dimensions explicitly allowed by tune-ignore;
    // memory admission always uses the current request and live device budget.
    _putenv_s("NTT_S4_SHORT_BATCH_TUNE",o.short_batch_tune?"1":"");
    _putenv_s("NTT_S4_SHORT_BATCH_HASH",o.short_batch_tune?"0":"");
    std::vector<EcmStage2NttBatchSample> samples;uint64_t hash=0;
    if(o.short_batch_tune && !o.tune_profile.empty() && fs::is_regular_file(o.tune_profile)) {
        const auto profile=portable_read(o.tune_profile);const auto current=portable_condition(o);
        const auto ignore=pt::Ignore::parse(o.tune_ignore);ecm_stage2::ShortNttBatchPolicy policy;
        for(const auto &s:profile.ntt)if(pt::ntt_matches(profile.conditions.at(et::uint(s,"condition")),current,ignore))
            policy.observe(et::uint(s,"length"),et::uint(s,"batch"),et::real(s,"mean_seconds"));
        hash=14695981039346656037ull;
        for(const auto &length:policy.seconds)for(const auto &batch:length.second) {
            samples.push_back({length.first,batch.first,batch.second});
            const auto key=std::to_string(length.first)+":"+std::to_string(batch.first)+":"+pt::numeric(batch.second)+";";
            for(unsigned char c:key)hash=(hash^c)*1099511628211ull;
        }
        if(samples.empty())hash=0;
    }
#ifndef ECM_STAGE2_OPENCL
    pt::local_batches={};pt::local_batches_hash=hash;
    for(const auto& [length,batch,seconds]:samples)pt::local_batches.observe(length,batch,seconds);
#endif
    if(ecm_gpu_stage2_set_short_ntt_batches(samples.data(),samples.size()))
        throw std::runtime_error("short NTT batch policy is unsupported or invalid");
    _putenv_s("NTT_S4_SHORT_BATCH_HASH",o.short_batch_tune?std::to_string(hash).c_str():"");
    if(o.short_batch_tune)stage2_log::print(stage2_log::phases,
        "ntt_batch_policy: mode=tune max_log2=19 samples=%llu hash=%llu fallback=%s\n",
        (unsigned long long)samples.size(),(unsigned long long)hash,samples.empty()?"no_matching_short_ntt":"legacy_when_unmeasured");
}
void portable_prediction_fields(et::Fields &sample,const pt::WidthEstimate &prediction,const char *basis) {
    sample["predicted_seconds"]=pt::numeric(prediction.seconds);
    sample["measured_model_ratio"]=pt::numeric(et::real(sample,"mean_seconds")/prediction.seconds);
    sample["prediction_model"]=pt::quoted(prediction.model);sample["prediction_basis"]=pt::quoted(basis);
}
void portable_publish(const ecm_io::TuneFileWriter &writer,pt::Profile &profile,const fs::path& path) {
    profile.to_model();
    const auto bytes=profile.serialize();
    const auto published=pt::Profile::parse(bytes);
    writer.write(bytes);
    if (profile.model_file() && !profile.sources.empty()) {
        // Only retain receipts still referenced by the published snapshot.
        std::ostringstream rows;
        for (const auto* table:{&published.samples,&published.ntt,&published.parallel})
            for (const auto& row:*table) {
                const auto it=profile.sources.find(pt::updated_at(row));
                if (it!=profile.sources.end())rows<<it->first<<' '<<it->second<<'\n';
            }
        try {ecm_io::TuneFileWriter(source_receipts(path)).write(rows.str());}
        catch(const std::exception& e){std::cerr<<"stage2_tune_sources: "<<e.what()<<'\n';}
    }
}

void publish_calibration(const fs::path &path,pt::Calibration &updates) {
    ecm_io::TuneFileWriter writer(path);
    auto latest=portable_snapshot(path,writer.read());
    updates.merge_into(latest);
    portable_publish(writer,latest,path);
    updates.clear_pending();
}
bool portable_query(ecm_stage2::Word m,int bits,ecm_stage2::Word *n,ecm_stage2::Word *slots) {
    // Pure packing geometry has no device/free-memory dependencies.
    struct Result {bool ok;ecm_stage2::Word n=0,slots=0;};
    static std::map<std::pair<ecm_stage2::Word,int>,Result> cache;
    const auto key=std::make_pair(m,bits);auto at=cache.find(key);
    if(at==cache.end()) {Result r;r.ok=ecm_gpu_stage2_shape_query(m,bits,&r.n,&r.slots);at=cache.emplace(key,r).first;}
    if(n)*n=at->second.n;if(slots)*slots=at->second.slots;return at->second.ok;
}
void portable_point_backends(pt::Shape &s) {
    s.canonicalize_reduce_policy();
#ifdef ECM_STAGE2_OPENCL
    s.baby_coop=s.giant_coop=s.seed_coop=s.reduce_coop=s.reduce_threads=s.reduce_kernel=0;return;
#endif
    if(!ecm_stage2::cooperative_point_width(s.arithmetic_bits)){s.baby_coop=s.giant_coop=s.seed_coop=0;return;}
    const auto env=tune_environment();const auto p=ecm_stage2::cost::phi(s.d)/2;const uint64_t w=(s.arithmetic_bits+63)/64;
    ecm_stage2::BabyMemoryLayout baby;
    const auto mb=et::environment_uint(env,"baby_device_max_mb",512);
    if(!et::environment_uint(env,"baby_device",1) || et::environment_uint(env,"baby_device_alloc_fail",0) ||
       !ecm_stage2::baby_memory_layout(p,w,baby) || mb>~uint64_t(0)/1048576 || baby.bytes>mb*1048576)s.baby_coop=0;
    ecm_stage2::GiantWork giant;
    if((s.giant_coop || s.seed_coop) && (!ecm_stage2::giant_work(s.giant_points(),s.d,s.giant_chunk,s.chain_min,s.force_ladder,giant,p,s.tail_balance) ||
        !giant.chain_points))s.giant_coop=s.seed_coop=0;
    if(s.seed_coop && !et::environment_uint(env,"giant_seed_pair",1))s.seed_coop=0;
}
pt::Shape portable_shape(const Options &o,const Record &r,uint64_t b2,uint64_t d,unsigned carrier) {
    Big n,plus;mpz_set_str(n.z,r.n.c_str(),16);mpz_add_ui(plus.z,n.z,1);
    pt::Shape s;s.target_bits=unsigned(mpz_sizeinbase(n.z,2));s.arithmetic_bits=carrier?carrier:s.target_bits;
    s.carrier=carrier;s.b1=r.b1;s.b2=b2;s.d=d;s.mersenne=carrier || mpz_popcount(plus.z)==1;
    s.b2_min=o.b2_min;
    s.baby_coop=o.selected_baby_coop;s.giant_coop=o.selected_giant_coop;s.seed_coop=o.selected_seed_coop;
    pt::set_reduce_backend(s,o.selected_reduce_coop,o.reduce_threads,o.selected_reduce_kernel?o.selected_reduce_kernel:(o.reduce_kernel?o.reduce_kernel:ecm_stage2::reduce_kernel_current));
    const auto packing=et::ntt_packing_policy(tune_environment());
    s.batch_bytes=et::uint(packing,"batch_bytes");s.buffers=unsigned(et::uint(packing,"buffers"));
    s.physical=et::uint(packing,"physical_chunks")!=0;s.chunk_max=et::uint(packing,"chunk_max");
    s.short_batch_tune=o.short_batch_tune;
    if(const char *hash=std::getenv("NTT_S4_SHORT_BATCH_HASH"))s.short_batch_hash=ecm_stage2::cost::integer(hash);
    const auto p=ecm_stage2::cost::phi(d)/2;
    const uint64_t w=(s.arithmetic_bits+63)/64;
    s.fold=ecm_stage2::owner_bytes(p,w,3)<=o.owner_mb*1048576;
    const auto env=tune_environment();const auto front=et::environment_uint(env,"scaled_frontier_max_mb",o.owner_mb);
    s.frontier=s.fold && ecm_stage2::owner_bytes(p,w,3)+24*p<=std::min(o.owner_mb,front)*1048576;
    const auto leaf_mb=et::environment_uint(env,"device_gleaf_max_mb",512);
    const auto leaf_bytes=leaf_mb<=~uint64_t(0)/1048576?leaf_mb*1048576:0;
    const auto configured_chain_min=et::environment_uint(env,"giant_chain_min",32768);
    s.chain_min=ecm_stage2::giant_chain_minimum(w,configured_chain_min,leaf_bytes);
#ifdef ECM_STAGE2_OPENCL
    if(w<=128)s.chain_min=configured_chain_min;
#endif
    s.force_ladder=et::environment_uint(env,"giant_ladder",0)!=0;
    s.tail_balance=o.giant_tail_balance;s.chain_block=o.selected_chain;
    const auto kb=et::environment_uint(env,"giant_point_budget_kb",262144);
    const auto k=kb*1024/(w*16);
    const bool floor=et::environment_uint(env,"giant_chunk_floor",0)!=0;
    s.giant_chunk=std::max(uint64_t(1),k/p+uint64_t(!floor && k%p))*p;
    s.canonicalize_point_policy();
    portable_point_backends(s);
    {ecm_stage2::GrootLayoutScope layout(o.groot_layout);
#ifndef ECM_STAGE2_OPENCL
     s.groot_subtree=ecm_stage2::groot_subtree_supported(s.arithmetic_bits,s.mersenne) &&
          (o.selected_groot_subtree>=0?o.selected_groot_subtree:o.groot_subtree_mode(s.target_bits))==1;
     s.groot_balanced=ecm_stage2::select_groot_layout(w,s.giant_points(),p,int(s.arithmetic_bits),portable_query);}
#else
     s.groot_balanced=false;}
#endif
    return s;
}
bool portable_admit(const Options&,const Record&,pt::Shape&,std::string&);
static const et::Fields *preferred_subtree_sample(pt::Estimator &model,pt::Shape shape,unsigned repeats) {
    const auto *original=model.observed(shape);
    if(!original || !ecm_stage2::groot_subtree_supported(shape.arithmetic_bits,shape.mersenne))return original;
    shape.groot_subtree=true;
    const auto *candidate=model.observed(shape);
    if(candidate && et::uint(*original,"repeats")>=repeats && et::uint(*candidate,"repeats")>=repeats &&
       et::real(*candidate,"mean_seconds")<et::real(*original,"mean_seconds"))return candidate;
    return original;
}

void resolve_groot_subtree(Options &o,const Record &r) {
    if(o.auto_requested_b2)return;
#ifndef ECM_STAGE2_OPENCL
    if(o.d) {
        const auto shape=portable_shape(o,r,o.b2,o.d,o.carrier_exponent);
        if(!ecm_stage2::groot_subtree_supported(shape.arithmetic_bits,shape.mersenne)) {o.selected_groot_subtree=0;return;}
        const auto mode=o.groot_subtree_mode(shape.target_bits);
        if(mode>=0) {o.selected_groot_subtree=mode;return;}
        if(!o.tune_child && !o.tune_profile.empty()) {
            const auto profile=read_runtime_profile(o);
            pt::Estimator model(profile,portable_condition(o),pt::Ignore::parse(o.tune_ignore),portable_query,
                                o.runtime_prepare_cache,o.tune_min_repeats);
            const auto *row=preferred_subtree_sample(model,shape,unsigned(o.tune_min_repeats));
            o.selected_groot_subtree=row && pt::optional_uint(*row,"groot_subtree")!=0;
            return;
        }
    }
#else
    (void)r;
#endif
    o.selected_groot_subtree=0;
}
bool portable_runtime_candidate_admit(const Options&,const Record&,pt::Shape&,std::string&,bool *hit=nullptr);
ecm_stage2::Word portable_runtime_bound_limit(const Options &o,uint64_t b1) {
    if(!o.auto_b2)return ecm_stage2::Word(INT64_MAX)-8192;
    const auto cap=o.auto_max?o.auto_max:pt::default_auto_b2_max;
    constexpr uint64_t ratio=ecm_config::limits::stage2_b2_ratio_maximum;
    return b1>cap/ratio?cap:b1*ratio;
}
bool portable_runtime_bounds(const Options &o,pt::Shape &shape) {
    if(!pt::runtime_bounds(shape,o.b2,o.b2_round_chain,portable_runtime_bound_limit(o,shape.b1)))return false;
    if(o.b2_round_chain) {
        // A short requested interval may have no chain until it is rounded.
        if(o.giant_backend!="auto")shape.giant_coop=ecm_stage2::cooperative_point_width(shape.arithmetic_bits)?o.selected_giant_coop:0;
        if(o.seed_backend!="auto")shape.seed_coop=ecm_stage2::cooperative_point_width(shape.arithmetic_bits)?o.selected_seed_coop:0;
        portable_point_backends(shape);
    }
    return true;
}
void round_giant_bounds(Options &o,const Record &r) {
    if(!o.b2_round_chain)return;
    if(!o.d)throw std::runtime_error("B2 rounding requires a selected D");
    auto shape=portable_shape(o,r,o.b2,o.d,o.carrier_exponent);
    // The short request can have no chain, while its rounded execution does.
    // Preserve the selector's backend until actual-bound admission resolves it.
    shape.giant_coop=o.selected_giant_coop;shape.seed_coop=o.selected_seed_coop;
    std::string admitted;
    // A narrow interval can initially fit in one partial G block, for which
    // native admission has no full-fold memory model. Admit the rounded shape.
    if(!portable_runtime_bounds(o,shape) || !portable_runtime_candidate_admit(o,r,shape,admitted))
        throw std::runtime_error("B2 rounding cannot satisfy the chain, live memory or AutoB2 bound limit");
    std::cout<<"stage2_bounds: requested_B2="<<o.b2<<" actual_B2="<<shape.b2<<" D="<<o.d<<" P="<<ecm_stage2::cost::phi(o.d)/2
        <<" rounding=chain_P giant_points="<<shape.giant_points()<<std::endl;
    o.b2=shape.b2;o.groot_layout=int(shape.groot_balanced);o.selected_chain=unsigned(shape.chain_block);
    o.selected_baby_coop=shape.baby_coop;o.selected_giant_coop=shape.giant_coop;o.selected_seed_coop=shape.seed_coop;
    o.selected_reduce_coop=shape.reduce_coop;o.selected_reduce_threads=shape.reduce_threads;o.selected_reduce_kernel=shape.reduce_kernel;
}
struct PortablePlanMetrics {
    uint64_t calls=0,cache_hits=0,route_hits=0;double seconds=0;
    std::set<std::pair<uint64_t,unsigned>> d_carriers;
};
PortablePlanMetrics *portable_plan_metrics=nullptr;
struct PortablePlanMetricsScope {
    PortablePlanMetrics *previous;
    explicit PortablePlanMetricsScope(PortablePlanMetrics &m):previous(portable_plan_metrics){portable_plan_metrics=&m;}
    ~PortablePlanMetricsScope(){portable_plan_metrics=previous;}
};
std::vector<pt::Shape> portable_layout_variants(const Options &o,const pt::Shape &shape,pt::Estimator &model) {
    std::vector<pt::Shape> out{shape};if(o.groot_layout>=0)return out;
    auto other=shape;other.groot_balanced=!shape.groot_balanced;
    const bool legacy=ecm_stage2::legacy_groot_layout((shape.arithmetic_bits+63)/64,
        shape.giant_points(),ecm_stage2::d_catalog::degree(shape.d));
    // Always protect the legacy route. Also retain an explicitly measured
    // opposite layout even when it is outside automatic qualification.
    if(other.groot_balanced==legacy || model.observed(other))out.push_back(other);
    return out;
}
int portable_native_plan(const Options &o,const Record &r,uint64_t b2,uint64_t d,unsigned carrier,std::string &plan,int layout=-1) {
    ecm_stage2::GrootLayoutScope layout_scope(layout<0?o.groot_layout:layout);
    const auto start=std::chrono::steady_clock::now();
    const int code=ecm_gpu_stage2_plan(r.n.c_str(),r.sigma,r.b1,b2,d,o.device,
        [](const char *json,void *ctx){*static_cast<std::string*>(ctx)=json;},&plan,carrier,o.b2_min);
    if(portable_plan_metrics) {
        ++portable_plan_metrics->calls;portable_plan_metrics->d_carriers.insert({d,carrier});
        portable_plan_metrics->seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    }
    return code;
}
bool portable_admit(const Options &o,const Record &r,pt::Shape &s,std::string &plan) {
    // Native admission can choose a different chunk from the coarse estimate.
    // Keep permission until that final geometry has been checked.
    ecm_stage2::GiantPolicyScope point_scope(o.giant_tail_balance?1:0,s.chain_block);
    ecm_stage2::GrootSubtreeScope subtree_scope(s.groot_subtree);
    const int code=portable_native_plan(o,r,s.b2,s.d,s.carrier,plan,int(s.groot_balanced));
    if(code==3)return false;
    if(code)
        throw std::runtime_error("portable candidate planning failed");
#ifndef ECM_STAGE2_OPENCL
    if(u64(plan_scalar(plan,"groot_balanced"),"G-root layout")!=uint64_t(s.groot_balanced))
        throw std::runtime_error("native G-root layout differs from requested shape");
#endif
    const auto memory=curve_memory_record(plan);
    if(plan_scalar(memory,"valid")!="true" || plan_scalar(memory,"finished")!="true" ||
       plan_scalar(memory,"initial_free_snapshot_fits")!="true")return false;
    if(memory.find("\"fold_enabled\":")!=memory.npos) {
        s.fold=plan_scalar(memory,"fold_enabled")=="true";s.frontier=plan_scalar(memory,"frontier_enabled")=="true";
    } else {s.fold=s.frontier=true;}
    const auto giant=giant_memory_record(plan);if(plan_scalar(giant,"valid")!="true")return false;
    s.giant_chunk=u64(plan_scalar(giant,"chunk_points"),"giant chunk");
    s.chain_min=u64(plan_scalar(giant,"chain_min"),"giant chain minimum");s.force_ladder=plan_scalar(giant,"force_ladder")=="true";
    s.chain_block=u64(plan_scalar(giant,"chain_block"),"giant chain block");
    s.tail_balance=giant.find("\"tail_balance\":")!=giant.npos && plan_scalar(giant,"tail_balance")=="true";
    portable_point_backends(s);
    return true;
}
pt::RuntimeMemorySnapshot portable_memory_snapshot(int device) {
#ifdef ECM_STAGE2_OPENCL
    EcmStage2DeviceInfo info;
    if(ecm_gpu_stage2_device_info(device,&info))return {};
    return {info.free_bytes,info.total_bytes};
#else
    size_t free=0,total=0;
    if(cudaSetDevice(device)!=cudaSuccess || cudaMemGetInfo(&free,&total)!=cudaSuccess)return {};
    return {uint64_t(free),uint64_t(total)};
#endif
}
bool portable_plan_context(const Options &o,const Record &r,std::string &scope,bool include_sigma=true) {
    std::ostringstream out;out<<"worker-plan-v3 "<<o.device<<' '<<(include_sigma?r.sigma:0)<<' '<<r.b1<<' '<<o.b2<<' '
        <<o.batch<<' '<<o.arena<<' '<<o.owner_mb<<' '<<o.log_level<<' '<<o.debug_log<<' '<<o.ntt_counts<<' '
        <<o.relocation<<' '<<o.giant_tail_balance<<' '<<o.giant_chain<<' '<<o.b2_round_chain<<' '<<o.factor_only<<' '<<r.n<<'\n';
    if(o.b2_min)out<<"B2min="<<o.b2_min<<'\n';
    // This local memo uses the complete environment, including diagnostic flags
    // excluded from statistical compatibility. It never crosses curve workers.
    const auto block=GetEnvironmentStringsA();if(!block)return false;
    for(const char *p=block;*p;p+=std::strlen(p)+1)out.write(p,std::strlen(p)+1);
    FreeEnvironmentStringsA(block);scope=out.str();return true;
}
struct PortableRuntimeRoutes {
    bool initialized=false;std::string context;pt::RuntimeRouteHints hints;
};
PortableRuntimeRoutes portable_runtime_routes;
bool portable_route_scope(const Options &o,const Record &r) {
    auto &state=portable_runtime_routes;
    if(!state.initialized){open_runtime_routes(o.runtime_route_hints,state.hints);state.initialized=true;}
    std::string context;if(!portable_plan_context(o,r,context,false)){state.hints={};state.context.clear();return false;}
    if(context==state.context && !state.hints.scope_key.empty())return true;
    EcmStage2DeviceInfo info;
    if(ecm_gpu_stage2_device_info(o.device,&info)){state.hints={};state.context.clear();return false;}
    std::ostringstream scope;scope<<"runtime-routes-v1 "<<ecm_program::version<<' '<<info.uuid_hex<<' '
        <<info.major<<' '<<info.minor<<' '<<info.runtime<<' '<<info.driver<<' '<<info.fixed_mode<<' '
        <<info.outer_unroll_u<<' '<<NTT_GL_ADD_SUB_MASK<<'\n'<<context;
    state.hints.scope(ecm_stage2::sha256_text(scope.str()));state.context=std::move(context);return true;
}
pt::RuntimeRouteHint portable_route(const pt::Shape &s,const pt::RuntimeMemorySnapshot &memory) {
    return {s.d,s.carrier,memory.free,memory.total,uint64_t(s.fold),uint64_t(s.frontier),s.giant_chunk,s.chain_min,uint64_t(s.force_ladder),uint64_t(s.groot_balanced)};
}
std::string runtime_route_event(const Options &o) {
    return o.runtime_prepare_cache && !o.b2_round_chain?seal_runtime_routes(portable_runtime_routes.hints):std::string{};
}
bool portable_runtime_admit(const Options &o,const Record &r,pt::Shape &shape,std::string &plan,bool *hit=nullptr) {
    portable_point_backends(shape);
    if(hit)*hit=false;
    if(!o.runtime_prepare_cache)return portable_admit(o,r,shape,plan);
    struct Value {pt::Shape shape;std::string plan;};
    static pt::RuntimePlanMemo<pt::Shape::Key,Value> memo;
    std::string scope;if(!portable_plan_context(o,r,scope))return portable_admit(o,r,shape,plan);
    memo.scope(scope);const auto key=shape.key();const auto before=portable_memory_snapshot(o.device);
    if(const auto cached=memo.find(key,before)) {
        shape=cached->shape;plan=cached->plan;if(hit)*hit=true;
        if(portable_plan_metrics)++portable_plan_metrics->cache_hits;
        std::string route_context;
        if(!o.b2_round_chain && pt::runtime_point_route_cacheable(shape.tail_balance,shape.chain_block) &&
           portable_route_scope(o,r) && portable_plan_context(o,r,route_context,false) && route_context==portable_runtime_routes.context)
            portable_runtime_routes.hints.put(portable_route(shape,before),true,before);
        return true;
    }
    const bool route_scope=!o.b2_round_chain && pt::runtime_point_route_cacheable(shape.tail_balance,shape.chain_block) && portable_route_scope(o,r);
    pt::RuntimeRouteHint route;
    if(route_scope && portable_runtime_routes.hints.find(shape.d,shape.carrier,before,route,shape.groot_balanced)) {
        const auto after=portable_memory_snapshot(o.device);
        auto routed=shape;routed.fold=route.fold!=0;routed.frontier=route.frontier!=0;routed.giant_chunk=route.chunk;
        routed.chain_min=route.chain_min;routed.force_ladder=route.ladder!=0;
        routed.tail_balance=o.giant_tail_balance;routed.canonicalize_point_policy();
        if(after.valid() && after==before && pt::runtime_point_route_cacheable(routed.tail_balance,routed.chain_block)) {
            shape=routed;plan.clear();if(hit)*hit=true;
            memo.put(key,Value{shape,plan},before,route.free,after,true);
            if(portable_plan_metrics){++portable_plan_metrics->cache_hits;++portable_plan_metrics->route_hits;}
            return true;
        }
        portable_runtime_routes.hints.put(route,false,after);
    }
    const bool admitted=portable_admit(o,r,shape,plan);
    uint64_t reported=~uint64_t(0);
    if(admitted)try {reported=u64(plan_scalar(plan,"free_bytes"),"plan free snapshot");}catch(const std::runtime_error &){}
    const auto after=portable_memory_snapshot(o.device);
    memo.put(key,Value{shape,plan},before,reported,after,admitted);
    if(!admitted && route_scope && !plan.empty())try {
        const auto memory=curve_memory_record(plan);
        // Unsupported/incomplete/error plans must never become cached rejects.
        if(plan_scalar(memory,"valid")=="true" && plan_scalar(memory,"finished")=="true" &&
            plan_scalar(memory,"initial_free_snapshot_fits")=="false")
            portable_runtime_routes.hints.rejected.put(shape.d,shape.carrier,before,
                u64(plan_scalar(plan,"free_bytes"),"plan free snapshot"),
                u64(plan_scalar(memory,"required_free_bytes"),"required free snapshot"),after,shape.groot_balanced);
    }catch(const std::runtime_error &){}
    if(route_scope && pt::runtime_point_route_cacheable(shape.tail_balance,shape.chain_block))
        portable_runtime_routes.hints.put(portable_route(shape,before),
        admitted && pt::runtime_plan_may_reuse(before,reported,after),after);
    return admitted;
}
bool portable_runtime_candidate_admit(const Options &o,const Record &r,pt::Shape &shape,std::string &plan,bool *hit) {
    if(!o.b2_round_chain)return portable_runtime_admit(o,r,shape,plan,hit);
    // Actual B2 can change the native capacity. Require a stable admitted
    // fixed point, with a hard attempt bound; never relabel a stale plan.
    bool all_cached=true;
    const auto requested_backend=o.giant_backend=="auto"?shape.giant_coop:o.selected_giant_coop;
    const auto requested_seed=o.seed_backend=="auto"?shape.seed_coop:o.selected_seed_coop;
    for(unsigned attempt=0;attempt<4;++attempt) {
        shape.giant_coop=ecm_stage2::cooperative_point_width(shape.arithmetic_bits)?requested_backend:0;
        shape.seed_coop=ecm_stage2::cooperative_point_width(shape.arithmetic_bits)?requested_seed:0;
        bool cached=false;
        if(!portable_runtime_admit(o,r,shape,plan,&cached))return false;
        all_cached&=cached;const auto admitted_b2=shape.b2;
        if(!portable_runtime_bounds(o,shape))return false;
        if(shape.b2==admitted_b2){if(hit)*hit=all_cached;return true;}
    }
    return false;
}
uint64_t portable_legacy_d(const Options &o,const Record &r,uint64_t b2,unsigned carrier,bool allow_no_plan);
static bool portable_calibration_width(const Record &r,unsigned carrier) {
    if(carrier>ecm_stage2::max_calibration_bits)return false;
    const auto first_digit=r.n.find_first_not_of('0');
    return first_digit!=std::string::npos && r.n.size()-first_digit<=ecm_stage2::max_calibration_bits/4;
}

void configure_stage2_wide_bounds(Options &o,const Record &r) {
    if(o.b2_round_chain && !o.portable_cli.count("--b2-round-chain") &&
       !portable_calibration_width(r,o.carrier_exponent))
        o.b2_round_chain=false;
}

RuntimeTuneObservation prepare_runtime_tune(const Options &o,const Record &r) {
    RuntimeTuneObservation result;
    if(!portable_calibration_width(r,o.carrier_exponent))return result;
    const auto profile=read_runtime_profile(o);result.condition=portable_condition(o);
    pt::Estimator engine(profile,result.condition,pt::Ignore::parse(o.tune_ignore),portable_query,o.runtime_prepare_cache,o.tune_min_repeats);
    pt::WidthPredictor predictor(engine);
    // Selection normally fixes D. A protected legacy fallback may leave it 0.
    const auto d=o.d?o.d:portable_legacy_d(o,r,o.b2,o.carrier_exponent,false);
    auto shape=portable_shape(o,r,o.b2,d,o.carrier_exponent);pt::Work work;
    if(!engine.cached_work(shape,work) || (work.p<512 && !o.auto_requested_b2 && !(o.has_d && o.d)) || !work.exact_topology)return result;
    std::string plan;bool cache_hit=false;
    const bool admitted=portable_runtime_admit(o,r,shape,plan,&cache_hit);result.plan_cache_hits=cache_hit?1:0;
    if(!admitted || engine.runtime_statistics(shape,true).count>=o.runtime_samples)return result;
    pt::WidthEstimate prediction;if(!predictor.predict(shape,prediction))return result;
    // A cached route hint can omit the native plan. Reuse the requirement only
    // from the exact shape, or obtain it once from native admission.
    uint64_t required_free=0;
    if(plan.empty()){
        if(const auto* saved=engine.observed(shape))required_free=pt::optional_uint(*saved,"required_free_bytes");
        if(!required_free){
            auto planned=shape;
            if(!portable_admit(o,r,planned,plan)||planned.key()!=shape.key())return result;
        }
    }
    if(!plan.empty())required_free=u64(plan_scalar(curve_memory_record(plan),"required_free_bytes"),"curve memory requirement");
    result.shape=shape;
    auto &s=result.sample;
    s["target_bits"]=std::to_string(shape.target_bits);s["arithmetic_bits"]=std::to_string(shape.arithmetic_bits);
    s["carrier_exponent"]=std::to_string(shape.carrier);s["modulus_kind"]=pt::quoted(shape.mersenne?"mersenne":"generic");
    s["b1"]=std::to_string(r.b1);s["b2"]=std::to_string(o.b2);s["source"]="\"measured\"";
    if(o.b2_min)s["b2_min"]=std::to_string(o.b2_min);
    s["benchmark_kind"]="\"runtime_save\"";s["repeats"]="1";s["warmup_runs"]="0";s["stddev_seconds"]="0";
    s["condition"]="0";s["execution_path"]=pt::quoted(shape.fold?(shape.frontier?"resident":"host_frontier"):"host_fold_frontier");
    s["giant_chunk_points"]=std::to_string(shape.giant_chunk);s["giant_chain_min"]=std::to_string(shape.chain_min);
    s["giant_force_ladder"]=shape.force_ladder?"1":"0";
    s["groot_balanced"]=shape.groot_balanced?"1":"0";
    s["groot_subtree"]=shape.groot_subtree?"1":"0";
    s["giant_tail_balance"]=shape.tail_balance?"1":"0";s["giant_chain_block"]=std::to_string(shape.chain_block);
    s["baby_coop"]=std::to_string(shape.baby_coop);s["giant_coop"]=std::to_string(shape.giant_coop);s["seed_coop"]=std::to_string(shape.seed_coop);
    s["reduce_coop"]=std::to_string(shape.reduce_coop);s["reduce_threads"]=std::to_string(shape.reduce_threads);s["reduce_kernel"]=std::to_string(shape.reduce_kernel);
    s["predicted_seconds"]=pt::numeric(prediction.seconds);s["prediction_model"]=pt::quoted(prediction.model);
    s["prediction_basis"]="\"before_measurement\"";
    s["program_version"]=pt::quoted(ecm_program::version);
    if(required_free)s["required_free_bytes"]=std::to_string(required_free);
    s["runtime_probe"]=o.runtime_probe?"1":"0";
    return result;
}
void complete_runtime_tune(RuntimeTuneObservation &observation,const EcmStage2Metrics &m) {
    const auto &s=observation.shape;
    if(!m.clean || m.bad || !m.checked || !m.selftest_cases || !m.phases.complete || m.point_policy_replayed ||
       !(m.total_seconds>0) || m.d!=s.d || m.p!=ecm_stage2::cost::phi(s.d)/2 ||
       m.giant_points!=s.giant_points() || m.fold_resident!=s.fold || m.frontier_resident!=s.frontier ||
       m.groot_balanced!=s.groot_balanced || m.groot_subtree!=s.groot_subtree || m.giant_tail_balance!=s.tail_balance || m.baby_coop!=s.baby_coop || m.giant_coop!=s.giant_coop || m.seed_coop!=s.seed_coop || m.reduce_coop!=s.reduce_coop || m.reduce_threads!=s.reduce_threads || m.reduce_kernel!=s.reduce_kernel)
        throw std::runtime_error("curve is incomplete, unchecked, or changed its planned execution path");
    auto metrics=et::fields(tune_metrics_json(m));metrics.erase("total_seconds");metrics.erase("point_policy_replayed");
    for(const auto &field:metrics)observation.sample[field.first]=field.second;
    auto &sample=observation.sample;
    sample["mean_seconds"]=pt::numeric(m.total_seconds);sample["min_seconds"]=sample["max_seconds"]=sample["mean_seconds"];
    sample["runtime_completed_ns"]=std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
    pt::stamp_provenance(sample,et::uint(sample,"runtime_completed_ns"));
    const auto predicted=et::real(sample,"predicted_seconds");
    sample["measured_model_ratio"]=pt::numeric(m.total_seconds/predicted);
    sample["validation_count"]="1";sample["validation_max_relative_error"]=pt::numeric(std::abs(predicted-m.total_seconds)/m.total_seconds);
    pt::validate(sample);
}
std::string portable_fields_json(const et::Fields &fields) {
    std::string out="{";for(const auto &f:fields){if(out.size()>1)out+=',';out+=ecm_results::json::quote(f.first)+':'+f.second;}return out+'}';
}
std::string runtime_tune_json(const RuntimeTuneObservation &observation) {
    if(observation.sample.empty())return {};
    return ",\"tune_observation\":"+runtime_tune_observation_json(observation);
}
std::string runtime_tune_observation_json(const RuntimeTuneObservation &observation) {
    if(observation.sample.empty())return "null";
    return "{\"condition\":"+portable_fields_json(observation.condition)+
        ",\"sample\":"+portable_fields_json(observation.sample)+"}";
}
void publish_runtime_tune(const Options &o,const RuntimeTuneObservation &observation) {
    // Reload under the shared writer lock; never overwrite concurrent tune work.
    const auto path=fs::path(o.tune_profile);
    ecm_io::TuneFileWriter writer(path);
    auto profile=portable_snapshot(path,writer.read());
    auto sample=observation.sample;sample["condition"]=std::to_string(profile.condition(observation.condition));
    if(!profile.update(std::move(sample),o.runtime_samples))return;
    portable_publish(writer,profile,path);
    stage2_log::print(stage2_log::phases,"stage2_tune_runtime: arithmetic_bits=%u kind=%s D=%llu B2=%llu ratio=%.3f profile=%s\n",
        observation.shape.arithmetic_bits,observation.shape.mersenne?"mersenne":"generic",
        (unsigned long long)observation.shape.d,(unsigned long long)observation.shape.b2,
        et::real(observation.sample,"measured_model_ratio"),o.tune_profile.c_str());
}
std::vector<unsigned> portable_carriers(const Options &o,const Record &r) {
    if(o.has_carrier)return {o.carrier_exponent};
    std::vector<unsigned> out{0};
    if(o.auto_carrier && o.inferred_carrier) {
        ecm_stage2::ModulusContext m;std::string error;
        if(m.configure(r.n.c_str(),16,o.inferred_carrier,error)) {if(m.lifted())out.push_back(o.inferred_carrier);}
        else throw std::runtime_error("validated worktodo carrier failed divisibility: "+error);
    }
    return out;
}
uint64_t portable_legacy_d(const Options &o,const Record &r,uint64_t b2,unsigned carrier,bool allow_no_plan=false) {
    std::string plan;
    const int code=portable_native_plan(o,r,b2,0,carrier,plan);
    if(code==3 && allow_no_plan)return 0;
    if(code)
        throw std::runtime_error("default D planning failed");
    return u64(plan_scalar(plan,"D"),"default D");
}
uint64_t portable_default_d(const Options &o,const Record &r,uint64_t b2,unsigned carrier,bool allow_no_plan=false) {
    const auto legacy=portable_legacy_d(o,r,b2,carrier,allow_no_plan);if(!legacy)return 0;
    auto baseline=portable_shape(o,r,b2,legacy,carrier);pt::Work before;
    auto ntt=[](uint64_t n,uint64_t batch){return double(n)*batch*std::log2(double(n));};
    if(!baseline.fold || !baseline.frontier || !pt::work(baseline,portable_query,ntt,before) ||
        before.largest_ntt!=(1ull<<27) || (!baseline.mersenne && before.points/before.p<16))return legacy;
    // At the portable cost boundary, compare established larger D inside the
    // same NTT plateau. Lower lengths retain the established default model.
    // These normalized weights describe the observed production split, not
    // absolute seconds or a claim that all devices have identical rates.
    auto ratio=[](double a,double b){return b>0?a/b:1.;};
    double best=.95;uint64_t winner=legacy;
    for(const auto &entry:ecm_stage2::d_catalog::entries())if(entry.default_plateau && entry.d>legacy) {
        const auto d=entry.d;
        auto shape=portable_shape(o,r,b2,d,carrier);pt::Work after;
        if(!shape.fold || !shape.frontier || !pt::work(shape,portable_query,ntt,after) ||
            !after.exact_topology || after.largest_ntt!=before.largest_ntt)continue;
        auto poly=[&](unsigned phase){return .7*ratio(after.ntt[phase],before.ntt[phase])+
            .3*ratio(after.reduce[phase],before.reduce[phase]);};
        const double score=.58*poly(ecm_stage2::RequestGtrees)+.22*poly(ecm_stage2::RequestFold)+
            .13*ratio(after.giant,before.giant)+.07*std::max(poly(ecm_stage2::RequestFtree),ratio(after.baby,before.baby));
        if(score>=best)continue;
        std::string plan;if(!portable_admit(o,r,shape,plan) || !shape.fold || !shape.frontier)continue;
        best=score;winner=d;
    }
    return winner;
}
std::string portable_runtime_search(const Options &o,const Record &r,const pt::Shape &reference,
        pt::Estimator &engine,pt::WidthPredictor &predictor,std::vector<pt::RuntimeCandidate> &candidates,
        const std::string &pause_context,pt::RuntimePauseHints &outgoing,const pt::RuntimeAllocation &allocation) {
    if(!o.tune_runtime || (o.has_d && o.d))return {};
    std::vector<pt::DSearchNode> existing;bool partial=false;
    for(const auto &c:candidates)if(c.shape.carrier==reference.carrier && c.shape.groot_balanced==reference.groot_balanced && c.shape.chain_block==reference.chain_block && c.shape.same_point_backend(reference)) {
        existing.push_back({c.shape.d,ecm_stage2::d_catalog::degree(c.shape.d),{},1,
            c.statistics.seconds,c.statistics.stddev,c.statistics.count});
        partial|=c.shape.d!=reference.d && c.statistics.count && c.statistics.count<o.tune_min_repeats;
    }
    const auto initial_budget=pt::runtime_family_budget(candidates,reference,o.runtime_samples,allocation,o.tune_min_repeats);
    if((pt::DSearch(existing,reference.d,unsigned(o.tune_min_repeats)).explored()>=initial_budget.candidates && !partial) ||
       !initial_budget.remaining || (o.runtime_remaining && o.runtime_remaining<2*o.tune_min_repeats))return {};
    std::string pause_key;
    const bool rejection_cache=o.runtime_prepare_cache && !o.b2_round_chain && portable_route_scope(o,r);
    const auto search_memory=rejection_cache?portable_memory_snapshot(o.device):pt::RuntimeMemorySnapshot{};
    if(rejection_cache && search_memory.valid() && !pause_context.empty()) {
        const auto context=pause_context+'\n'+portable_runtime_routes.hints.scope_key+'\n'+
            std::to_string(search_memory.free)+','+std::to_string(search_memory.total);
        pause_key=ecm_stage2::sha256_text(pt::runtime_pause_scope(context,reference,candidates));
        pt::RuntimePauseHints incoming;incoming.assign(o.runtime_prepare_hints);
        if(incoming.contains(pause_key)) {
            outgoing.add(pause_key);
            std::ostringstream out;out<<std::setprecision(17)<<"{\"carrier_exponent\":"<<reference.carrier<<",\"groot_balanced\":"<<int(reference.groot_balanced)
                <<",\"candidate_limit\":"<<initial_budget.candidates<<",\"explored\":"<<pt::DSearch(existing,reference.d,unsigned(o.tune_min_repeats)).explored()
                <<",\"extra_seconds\":"<<initial_budget.spent<<",\"remaining_extra_seconds\":"<<initial_budget.remaining
                <<",\"proposed_D\":0,\"reason\":\"cached_model_pause\",\"scale\":0,\"cached_pause\":true"
                <<",\"ranked_shapes\":0,\"rank_seconds\":0,\"native_admission_calls\":0}";
            return out.str();
        }
    }
    const auto rank_start=std::chrono::steady_clock::now();
    std::vector<pt::DSearchNode> nodes;std::vector<pt::Shape> shapes;std::vector<pt::WidthEstimate> estimates;
    std::set<uint64_t> ds;for(const auto &entry:ecm_stage2::d_catalog::entries())ds.insert(entry.d);
    for(const auto &c:candidates)if(c.shape.carrier==reference.carrier && c.shape.groot_balanced==reference.groot_balanced && c.shape.chain_block==reference.chain_block && c.shape.same_point_backend(reference))ds.insert(c.shape.d);
    for(auto d:ds) {
        if(ecm_stage2::d_catalog::degree(d)<512)continue;
        auto s=portable_shape(o,r,o.b2,d,reference.carrier);pt::Work w;
        const bool preferred=s.groot_balanced;
        if(reference.groot_balanced && !preferred && o.groot_layout<0 &&
           !ecm_stage2::legacy_groot_layout((s.arithmetic_bits+63)/64,s.b2/s.d+2,ecm_stage2::d_catalog::degree(d)))continue;
        s.groot_balanced=reference.groot_balanced;s.chain_block=reference.chain_block;
        s.baby_coop=reference.baby_coop;s.giant_coop=reference.giant_coop;s.seed_coop=reference.seed_coop;s.reduce_coop=reference.reduce_coop;s.reduce_threads=reference.reduce_threads;s.reduce_kernel=reference.reduce_kernel;
        if(o.reduce_backend=="auto") {
            const auto qualified=pt::qualified_reduce_backend(engine,s,o.tune_min_repeats,o.reduce_threads,o.reduce_kernel);
            pt::set_reduce_backend(s,qualified.available?qualified.mode:0,qualified.threads,qualified.kernel);
        }
        pt::WidthEstimate e;
        if(!portable_runtime_bounds(o,s) || !engine.cached_work(s,w) || w.p<512 || !w.exact_topology || !predictor.predict(s,e))continue;
        // Reuse the admitted shape of existing candidates; predicted chunk and
        // residency are not a substitute for their exact runtime identity.
        for(const auto &c:candidates)if(c.shape.d==d && c.shape.carrier==reference.carrier && c.shape.groot_balanced==reference.groot_balanced && c.shape.chain_block==reference.chain_block && c.shape.same_point_backend(reference)){s=c.shape;break;}
        if(!engine.cached_work(s,w) || !predictor.predict(s,e))continue;
        const auto stats=engine.runtime_statistics(s);
        nodes.push_back({d,w.p,pt::interval(s,w).key,e.rank,stats.seconds,stats.stddev,stats.count});
        shapes.push_back(s);estimates.push_back(e);
    }
    const double rank_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-rank_start).count();
    auto budget=pt::runtime_family_budget(candidates,reference,o.runtime_samples,allocation,o.tune_min_repeats);
    pt::RuntimeSearchAttempts attempts(nodes.size(),!reference.carrier && allocation.ordinary_reduced?allocation.ordinary_admissions:16);auto &native_admissions=attempts.admissions;
    const char *reason="admission_attempt_limit";uint64_t proposed=0;double scale=0;
    unsigned model_rejected=0,budget_rejected=0,memory_rejected=0,memory_cache_hits=0;
    std::string memory_rejection="null";
    // Cheap model rejections must not consume the native-admission allowance:
    // otherwise every new worker can get stuck on the same first 16 rejects.
    while(attempts.next()) {
        budget=pt::runtime_family_budget(candidates,reference,o.runtime_samples,allocation,o.tune_min_repeats);
        const pt::DSearch search(nodes,reference.d,unsigned(o.tune_min_repeats),budget.candidates,pt::RuntimeSearchBudget::regions);
        const auto step=search.next();reason=step.reason;scale=step.scale;if(!step.available)break;
        const auto i=step.index;auto s=shapes[i];std::string plan;
        if(estimates[i].seconds>1.5*budget.reference) {
            ++model_rejected;nodes[i].rejected=true;reason="model_uncompetitive";continue;
        }
        if(!budget.permits(estimates[i].seconds*(1+estimates[i].relative_error)+2*estimates[i].stddev,
                           nodes[i].samples,o.runtime_remaining)) {
            ++budget_rejected;nodes[i].rejected=true;reason="exploration_budget";continue;
        }
        if(rejection_cache && pt::runtime_point_route_cacheable(s.tail_balance,s.chain_block) &&
           portable_runtime_routes.hints.rejected.contains(s.d,s.carrier,portable_memory_snapshot(o.device),s.groot_balanced)) {
            ++memory_cache_hits;nodes[i].rejected=true;reason="cached_memory_admission";continue;
        }
        ++native_admissions;
        if(!portable_runtime_candidate_admit(o,r,s,plan)) {
            ++memory_rejected;nodes[i].rejected=true;reason="memory_admission";
            memory_rejection="{\"D\":"+std::to_string(s.d)+"}";
            if(!plan.empty())try {
                const auto memory=curve_memory_record(plan);
                memory_rejection="{\"D\":"+std::to_string(s.d)+",\"required_free_bytes\":"+
                    plan_scalar(memory,"required_free_bytes")+",\"free_bytes\":"+plan_scalar(plan,"free_bytes")+
                    ",\"initial_free_snapshot_fits\":"+plan_scalar(memory,"initial_free_snapshot_fits")+"}";
            }catch(const std::runtime_error &){}
            continue;
        }
        pt::Work w;pt::WidthEstimate e;
        if(!engine.cached_work(s,w) || !w.exact_topology || !predictor.predict(s,e)) {
            nodes[i].rejected=true;reason="admitted_model_unavailable";continue;
        }
        const auto stats=engine.runtime_statistics(s);
        // A physical route may differ from the cheap ranking shape. Reconcile
        // its existing observations before exposing another trial.
        if(stats.count>=o.tune_min_repeats) {
            nodes[i]={s.d,w.p,pt::interval(s,w).key,e.rank,stats.seconds,stats.stddev,stats.count};
            bool present=false;for(auto &c:candidates)if(c.shape.d==s.d && c.shape.carrier==s.carrier && c.shape.groot_balanced==s.groot_balanced) {
                c.shape=s;c.statistics=stats;present=true;break;
            }
            if(!present)candidates.push_back({s,stats,2,false});continue;
        }
        if(!budget.permits(e.seconds*(1+e.relative_error)+2*e.stddev,stats.count,o.runtime_remaining)) {
            ++budget_rejected;nodes[i].rejected=true;reason="admitted_exploration_budget";continue;
        }
        bool present=false;for(auto &c:candidates)if(c.shape.d==s.d && c.shape.carrier==s.carrier && c.shape.groot_balanced==s.groot_balanced) {
            c.shape=s;c.statistics=stats;c.probe_allowed=true;present=true;break;
        }
        if(!present)candidates.push_back({s,stats,3,true});proposed=s.d;break;
    }
    const bool cacheable=!proposed && !native_admissions && !pause_key.empty() &&
        search_memory==portable_memory_snapshot(o.device);
    if(cacheable)outgoing.add(pause_key);
    const auto center=pt::DSearch(nodes,reference.d,unsigned(o.tune_min_repeats)).center();
    std::set<pt::DSearchRegion> measured_regions;
    size_t forward=nodes.size();
    for(size_t i=0;i<nodes.size();++i) {
        if(nodes[i].samples>=o.tune_min_repeats)measured_regions.insert(nodes[i].region);
        if(center<nodes.size() && !nodes[i].samples && nodes[i].d>nodes[center].d &&
           nodes[i].p>nodes[center].p && (forward==nodes.size() || nodes[i].rank<nodes[forward].rank))forward=i;
    }
    std::ostringstream out;out<<std::setprecision(17)<<"{\"carrier_exponent\":"<<reference.carrier<<",\"groot_balanced\":"<<int(reference.groot_balanced)
        <<",\"candidate_limit\":"<<budget.candidates<<",\"explored\":"<<pt::DSearch(nodes,reference.d,unsigned(o.tune_min_repeats)).explored()
        <<",\"extra_seconds\":"<<budget.spent<<",\"remaining_extra_seconds\":"<<budget.remaining
        <<",\"proposed_D\":"<<proposed<<",\"reason\":"<<ecm_results::json::quote(reason)<<",\"scale\":"<<scale
        <<",\"center_D\":"<<(center<nodes.size()?nodes[center].d:0)
        <<",\"center_P\":"<<(center<nodes.size()?nodes[center].p:0)
        <<",\"measured_regions\":"<<measured_regions.size()
        <<",\"forward_model_D\":"<<(forward<nodes.size()?nodes[forward].d:0)
        <<",\"forward_model_P\":"<<(forward<nodes.size()?nodes[forward].p:0)
        <<",\"forward_model_seconds\":"<<(forward<nodes.size()?estimates[forward].seconds:0)
        <<",\"model_rejected\":"<<model_rejected<<",\"budget_rejected\":"<<budget_rejected
        <<",\"memory_rejected\":"<<memory_rejected<<",\"last_memory_rejection\":"<<memory_rejection
        <<",\"memory_rejection_cache_hits\":"<<memory_cache_hits
        <<",\"ranked_shapes\":"<<nodes.size()<<",\"rank_seconds\":"<<rank_seconds
        <<",\"native_admission_calls\":"<<native_admissions<<",\"cached_pause\":false,\"pause_cacheable\":"
        <<(cacheable?"true":"false")<<'}';
    return out.str();
}
std::string portable_runtime_select(Options &o,const Record &r,pt::Estimator &engine,pt::WidthPredictor &predictor) {
    if(o.relocation || o.tune_child || o.tune_profile.empty())return {};
    const auto prepare_start=std::chrono::steady_clock::now();
    PortablePlanMetrics plan_metrics;PortablePlanMetricsScope metric_scope(plan_metrics);
    double default_seconds=0,candidate_seconds=0,search_seconds=0;
    const auto carriers=portable_carriers(o,r);
    std::vector<pt::RuntimeCandidate> candidates;
    std::vector<pt::Shape> references;std::vector<std::string> searches;bool references_ready=true;
    uint64_t ordinary_default=0;
    for(auto carrier:carriers) {
        const auto default_start=std::chrono::steady_clock::now();
        const auto center=o.has_d && o.d?o.d:portable_default_d(o,r,o.b2,carrier,true);
        default_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-default_start).count();
        if(!center)continue;
        const auto candidate_start=std::chrono::steady_clock::now();
        if(!carrier || !ordinary_default)ordinary_default=center;
        auto original=portable_shape(o,r,o.b2,center,carrier);
        if(o.reduce_backend=="auto")pt::set_reduce_backend(original,0);
        if(!portable_runtime_bounds(o,original))continue;
        const bool legacy=ecm_stage2::legacy_groot_layout((original.arithmetic_bits+63)/64,original.giant_points(),ecm_stage2::d_catalog::degree(center));
        const bool protected_layout=o.groot_layout>=0?original.groot_balanced:legacy;
        std::map<std::pair<uint64_t,bool>,unsigned> ds{{{center,protected_layout},carrier?0u:1u}};
        if(original.groot_balanced!=protected_layout)ds[{center,original.groot_balanced}]=2;
        std::map<bool,const et::Fields*> historical;
        unsigned preferred_baby=o.selected_baby_coop,preferred_giant=o.selected_giant_coop,preferred_seed=o.selected_seed_coop;
        unsigned preferred_reduce=original.reduce_coop,preferred_reduce_threads=original.reduce_threads,preferred_reduce_kernel=original.reduce_kernel;
        double preferred_seconds=std::numeric_limits<double>::infinity();
        for(const auto &sample:engine.profile.samples)if(pt::measured(sample) &&
            engine.profile.accepts(sample,engine.condition,engine.ignore)) {
            const auto shape=engine.shape(sample);
            if(shape.baby_coop==ecm_stage2::point_backend_unknown || shape.giant_coop==ecm_stage2::point_backend_unknown || shape.seed_coop==ecm_stage2::point_backend_unknown || shape.reduce_coop==ecm_stage2::point_backend_unknown ||
               (o.baby_backend!="auto" && shape.baby_coop!=original.baby_coop) ||
               (o.giant_backend!="auto" && shape.giant_coop!=original.giant_coop) ||
               (o.seed_backend!="auto" && shape.seed_coop!=original.seed_coop) ||
               (o.reduce_backend!="auto" && !shape.same_reduce_backend(original)) ||
               (shape.reduce_coop && (shape.reduce_threads!=o.reduce_threads || (o.reduce_kernel && shape.reduce_kernel!=o.reduce_kernel))))continue;
            if(shape.target_bits!=original.target_bits || shape.arithmetic_bits!=original.arithmetic_bits ||
               shape.carrier!=carrier || shape.b2_min!=o.b2_min ||
               !pt::runtime_bound_matches(shape,o.b2,o.b2_round_chain,portable_runtime_bound_limit(o,original.b1)) ||
               (o.giant_chain!="auto" && shape.chain_block!=original.chain_block) || (o.has_d && o.d && shape.d!=o.d) ||
               (o.groot_layout>=0 && shape.groot_balanced!=bool(o.groot_layout)))continue;
            // Check only this target family, not every row of a wide profile.
            // A forced-coop result alone does not prove an automatic benefit.
            if(!pt::qualified_point_backends(engine,shape,o.baby_backend=="auto",o.giant_backend=="auto",o.tune_min_repeats,o.seed_backend=="auto",o.reduce_backend=="auto"))continue;
            if(o.baby_backend=="auto" || o.giant_backend=="auto" || o.seed_backend=="auto" || o.reduce_backend=="auto") {
                const auto measured=engine.runtime_statistics(shape);
                if(measured.count>=o.tune_min_repeats && measured.seconds>0 && measured.comparison_seconds()<preferred_seconds) {
                    preferred_seconds=measured.comparison_seconds();preferred_baby=shape.baby_coop;preferred_giant=shape.giant_coop;preferred_seed=shape.seed_coop;
                    preferred_reduce=shape.reduce_coop;preferred_reduce_threads=shape.reduce_threads;preferred_reduce_kernel=shape.reduce_kernel;
                }
            }
            auto &best=historical[shape.groot_balanced];
            if(!best || et::real(sample,"mean_seconds")<et::real(*best,"mean_seconds"))best=&sample;
            if(pt::runtime_observation(sample) && !ds.count({shape.d,shape.groot_balanced}))ds[{shape.d,shape.groot_balanced}]=2;
        }
        for(const auto &item:historical)ds.emplace(std::make_pair(et::uint(*item.second,"d"),item.first),2);
        for(const auto &entry:ds) {
            auto shape=portable_shape(o,r,o.b2,entry.first.first,carrier);shape.groot_balanced=entry.first.second;
            if(o.baby_backend=="auto")shape.baby_coop=preferred_baby;
            if(o.giant_backend=="auto")shape.giant_coop=preferred_giant;
            if(o.seed_backend=="auto")shape.seed_coop=preferred_seed;
            if(o.reduce_backend=="auto")pt::set_reduce_backend(shape,preferred_reduce,preferred_reduce_threads,preferred_reduce_kernel);
            pt::Work w;std::string plan;
            if(!portable_runtime_bounds(o,shape) || !engine.cached_work(shape,w) ||
               (w.p<512 && !(o.has_d && o.d)) || !w.exact_topology || !portable_runtime_candidate_admit(o,r,shape,plan))continue;
            if(o.reduce_backend=="auto") {
                const auto known=pt::qualified_reduce_backend(engine,shape,o.tune_min_repeats,o.reduce_threads,o.reduce_kernel);
                if(known.available)pt::set_reduce_backend(shape,known.mode,known.threads,known.kernel);
            }
            const auto stats=engine.runtime_statistics(shape);
            candidates.push_back({shape,stats,entry.second,shape.d==center || (o.has_d && o.d)});
            if(o.baby_backend=="auto" && ecm_stage2::cooperative_point_width(shape.arithmetic_bits)) {
                auto other=shape;other.baby_coop=shape.baby_coop?0:32;portable_point_backends(other);
                const auto previous=engine.runtime_statistics(other);
                const bool reference_ready=shape.baby_coop || stats.count>=o.tune_min_repeats;
                if(reference_ready && other.key()!=shape.key() && previous.count && portable_runtime_candidate_admit(o,r,other,plan))
                    candidates.push_back({other,engine.runtime_statistics(other),2,true});
            }
            if(o.giant_backend=="auto" && pt::giant_backend_bucket(shape))for(auto mode:{0u,32u,16u}) {
                if(mode==shape.giant_coop)continue;
                auto other=shape;other.giant_coop=mode;const auto previous=engine.runtime_statistics(other);
                if(previous.count && (shape.giant_coop || stats.count>=o.tune_min_repeats) &&
                   portable_runtime_candidate_admit(o,r,other,plan))
                    candidates.push_back({other,engine.runtime_statistics(other),2,true});
            }
            if(o.seed_backend=="auto" && pt::giant_backend_bucket(shape)) {
                auto other=shape;other.seed_coop=shape.seed_coop?0:32;
                const auto previous=engine.runtime_statistics(other);
                if(previous.count && (shape.seed_coop || stats.count>=o.tune_min_repeats) &&
                   portable_runtime_candidate_admit(o,r,other,plan))
                    candidates.push_back({other,engine.runtime_statistics(other),2,true});
            }
            if(o.reduce_backend=="auto" && ecm_stage2::cooperative_reduce_width(shape.arithmetic_bits,shape.mersenne)) {
                for(unsigned k=0;k<=2;++k) {
                    if(k && o.reduce_kernel && k!=o.reduce_kernel)continue;
                    auto other=shape;pt::set_reduce_backend(other,k?32:0,o.reduce_threads,k);
                    if(other.key()==shape.key())continue;
                    const auto previous=engine.runtime_statistics(other);
                    auto scalar=other;pt::set_reduce_backend(scalar,0);
                    const bool resumable=o.tune_runtime && previous.count<o.tune_min_repeats &&
                        engine.runtime_statistics(scalar).count>=o.tune_min_repeats &&
                        pt::qualified_point_backends(engine,scalar,o.baby_backend=="auto",o.giant_backend=="auto",
                            o.tune_min_repeats,o.seed_backend=="auto",true);
                    // Forced-only observations may be reused by forced mode,
                    // but auto needs the same checked scalar comparison as the
                    // historical-incumbent path above. New trials are admitted
                    // separately after the scalar reference has enough repeats.
                    if(previous.count && (resumable || pt::qualified_point_backends(engine,other,o.baby_backend=="auto",o.giant_backend=="auto",
                           o.tune_min_repeats,o.seed_backend=="auto",true)) && portable_runtime_candidate_admit(o,r,other,plan))
                        candidates.push_back({other,engine.runtime_statistics(other),2,true});
                }
            }
            if(o.giant_chain=="auto") {
                auto other=shape;other.chain_block=32;const auto previous=engine.runtime_statistics(other);
                if(previous.count && portable_runtime_candidate_admit(o,r,other,plan))
                    candidates.push_back({other,engine.runtime_statistics(other),2,true});
            }
            if(shape.d==center) {
                if(shape.groot_balanced==protected_layout){references.push_back(shape);references_ready&=stats.count>=o.tune_min_repeats;}
                else if(stats.count>=o.tune_min_repeats)references.push_back(shape);
            }
        }
        candidate_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-candidate_start).count();
    }
    bool backend_pending=false;
    if(o.baby_backend=="auto" && o.tune_runtime && (!o.runtime_remaining || o.runtime_remaining>=2*o.tune_min_repeats)) {
        for(auto shape:pt::runtime_baby_trials(candidates,o.tune_min_repeats)) {
            std::string plan;
            if(portable_runtime_candidate_admit(o,r,shape,plan) && shape.baby_coop==32)
                candidates.push_back({shape,engine.runtime_statistics(shape),1,true});
        }
        for(auto &c:candidates)if(c.shape.baby_coop==32 && c.statistics.count<o.tune_min_repeats) {
            c.priority=1;backend_pending=true;
        }
    }
    if(!backend_pending && o.giant_backend=="auto" && o.tune_runtime && (!o.runtime_remaining || o.runtime_remaining>=2*o.tune_min_repeats)) {
        for(auto shape:pt::runtime_giant_trials(candidates,o.tune_min_repeats)) {
            // A paired region already determines this backend; only the winner
            // needs measurement at a neighboring D, not both losing alternatives.
            if(pt::qualified_giant_backend(engine,shape,o.tune_min_repeats,shape.giant_coop).available)continue;
            std::string plan;
            if(portable_runtime_candidate_admit(o,r,shape,plan) && shape.giant_coop)
                candidates.push_back({shape,engine.runtime_statistics(shape),1,true});
        }
        for(auto &c:candidates)if(c.shape.giant_coop && c.statistics.count<o.tune_min_repeats) {
            c.priority=1;backend_pending=true;
        }
    }
    if(!backend_pending && o.seed_backend=="auto" && o.tune_runtime && (!o.runtime_remaining || o.runtime_remaining>=2*o.tune_min_repeats)) {
        for(auto shape:pt::runtime_seed_trials(candidates,o.tune_min_repeats)) {
            if(pt::qualified_seed_backend(engine,shape,o.tune_min_repeats).available)continue;
            std::string plan;
            if(portable_runtime_candidate_admit(o,r,shape,plan) && shape.seed_coop==32)
                candidates.push_back({shape,engine.runtime_statistics(shape),1,true});
        }
        for(auto &c:candidates)if(c.shape.seed_coop && c.statistics.count<o.tune_min_repeats) {
            c.priority=1;backend_pending=true;
        }
    }
    if(!backend_pending && o.reduce_backend=="auto" && o.tune_runtime && (!o.runtime_remaining || o.runtime_remaining>=2*o.tune_min_repeats)) {
        for(auto shape:pt::runtime_reduce_trials(candidates,o.tune_min_repeats,o.reduce_threads,o.reduce_kernel)) {
            // A paired region can skip the first variant, but the merged
            // alternative still needs its own completed reference comparison.
            const auto paired=pt::qualified_reduce_backend(engine,shape,o.tune_min_repeats,shape.reduce_threads,shape.reduce_kernel);
            if(paired.available)continue;
            std::string plan;
            if(portable_runtime_candidate_admit(o,r,shape,plan) && shape.reduce_coop==32)
                candidates.push_back({shape,engine.runtime_statistics(shape),1,true});
        }
        for(auto &c:candidates)if(c.shape.reduce_coop && c.statistics.count<o.tune_min_repeats) {
            c.priority=1;backend_pending=true;
        }
    }
    // Follow the fastest measured backend before growing either D or chain
    // length. Existing scalar candidates remain the protected reference.
    // Finish an already started comparison even when fewer than 2R curves
    // remain. The remaining-curve gate only controls starting new variants.
    if(o.reduce_backend=="auto" && o.tune_runtime)for(auto &c:candidates)
        if(c.shape.reduce_coop && c.statistics.count && c.statistics.count<o.tune_min_repeats) {
            c.priority=1;backend_pending=true;
        }
    for(auto &reference:references)for(const auto &c:candidates)
        if(c.shape.carrier==reference.carrier && c.shape.groot_balanced==reference.groot_balanced &&
           c.shape.chain_block==reference.chain_block && c.statistics.count>=o.tune_min_repeats &&
           c.statistics.seconds>0 && c.statistics.comparison_seconds()<engine.runtime_statistics(reference).comparison_seconds())
            reference=c.shape;
    if(!backend_pending && o.giant_chain=="auto" && o.tune_runtime && (!o.runtime_remaining || o.runtime_remaining>=2*o.tune_min_repeats))
        for(auto shape:pt::runtime_chain_trials(candidates,o.tune_min_repeats)) {
            std::string plan;
            if(portable_runtime_candidate_admit(o,r,shape,plan))candidates.push_back({shape,engine.runtime_statistics(shape),2,true});
        }
    const auto allocation=pt::runtime_allocation(candidates,o.tune_min_repeats);
    if(allocation.ordinary_reduced) {
        unsigned used=0;for(const auto &c:candidates)if(!c.shape.carrier && c.priority>=2 && c.statistics.count)++used;
        for(auto &c:candidates)if(!c.shape.carrier && c.priority>=2 && !c.statistics.count && used>=allocation.ordinary_candidates)c.probe_allowed=false;
    }
    const auto search_start=std::chrono::steady_clock::now();
    pt::RuntimePauseHints outgoing;std::string pause_context;
    if(references_ready && o.tune_runtime && o.runtime_prepare_cache && (!o.runtime_remaining || o.runtime_remaining>=2*o.tune_min_repeats)) {
        std::ostringstream context;context<<"runtime-pause-v1 "<<ecm_program::version<<' '<<o.runtime_samples<<' '<<o.tune_min_repeats<<' '
            <<o.tune_ignore<<' '<<o.groot_layout<<' '<<r.n<<' '<<r.b1<<' '<<o.b2<<' '<<o.b2_min<<'\n'<<portable_fields_json(engine.condition)<<'\n'
            <<ecm_stage2::sha256_text(engine.profile.serialize(false,false));
        pause_context=context.str();
    }
    if(references_ready && !backend_pending)for(const auto &reference:references) {
        const auto search=portable_runtime_search(o,r,reference,engine,predictor,candidates,pause_context,outgoing,allocation);
        if(!search.empty())searches.push_back(search);
    }
    search_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-search_start).count();
    const auto choice=pt::runtime_choice(candidates,o.tune_runtime,o.tune_min_repeats);if(!choice.available)return {};
    const auto &chosen=candidates[choice.index];const auto &shape=chosen.shape;
    o.d=shape.d;o.carrier_exponent=shape.carrier;o.groot_layout=int(shape.groot_balanced);o.selected_chain=unsigned(shape.chain_block);o.runtime_probe=choice.probe;
    o.selected_baby_coop=shape.baby_coop;o.selected_giant_coop=shape.giant_coop;o.selected_seed_coop=shape.seed_coop;
    o.selected_reduce_coop=shape.reduce_coop;o.selected_reduce_threads=shape.reduce_threads;o.selected_reduce_kernel=shape.reduce_kernel;
    const char *reason=!choice.probe?"runtime_measured_fastest":chosen.priority==0?
        "runtime_probe_carrier_first":chosen.priority==1?"runtime_probe_reference":"runtime_probe_candidate";
    std::ostringstream out;out<<std::setprecision(17)<<"{\"type\":\"tune_selection\",\"selected\":true,\"policy\":\"model\""
        <<",\"reason\":"<<ecm_results::json::quote(reason)<<",\"default_D\":"<<ordinary_default
        <<",\"B1\":"<<r.b1<<",\"B2\":"<<shape.b2<<",\"requested_B2\":"<<o.b2<<",\"b2_round_chain\":"<<(o.b2_round_chain?"true":"false")<<",\"D\":"<<shape.d
        <<",\"P\":"<<ecm_stage2::d_catalog::degree(shape.d)<<",\"target_bits\":"<<shape.target_bits
        <<",\"arithmetic_bits\":"<<shape.arithmetic_bits<<",\"carrier_exponent\":"<<shape.carrier
        <<",\"groot_balanced\":"<<int(shape.groot_balanced)<<",\"giant_chain_block\":"<<shape.chain_block
        <<",\"baby_coop\":"<<shape.baby_coop<<",\"giant_coop\":"<<shape.giant_coop<<",\"seed_coop\":"<<shape.seed_coop<<",\"reduce_coop\":"<<shape.reduce_coop<<",\"reduce_threads\":"<<shape.reduce_threads<<",\"reduce_kernel\":"<<shape.reduce_kernel
        <<",\"source\":"<<ecm_results::json::quote(choice.probe?"runtime_trial":"measured")
        <<",\"model\":\"runtime_shape_mean_v2\",\"runtime_probe\":"<<(choice.probe?"true":"false")
        <<",\"runtime_samples\":"<<chosen.statistics.count<<",\"runtime_sample_limit\":"<<o.runtime_samples<<",\"runtime_min_repeats\":"<<o.tune_min_repeats;
    if(chosen.statistics.count)out<<",\"mean_seconds\":"<<chosen.statistics.seconds<<",\"stddev_seconds\":"<<chosen.statistics.stddev
        <<",\"point_check_seconds\":"<<chosen.statistics.point_check_seconds<<",\"comparison_seconds\":"<<chosen.statistics.comparison_seconds();
    out<<",\"runtime_candidates\":[";
    for(size_t i=0;i<candidates.size();++i) {
        if(i)out<<',';const auto &c=candidates[i];
        out<<"{\"D\":"<<c.shape.d<<",\"B2\":"<<c.shape.b2<<",\"carrier_exponent\":"<<c.shape.carrier
            <<",\"groot_balanced\":"<<int(c.shape.groot_balanced)<<",\"giant_chain_block\":"<<c.shape.chain_block<<",\"priority\":"<<c.priority<<",\"samples\":"<<c.statistics.count;
        out<<",\"baby_coop\":"<<c.shape.baby_coop<<",\"giant_coop\":"<<c.shape.giant_coop<<",\"seed_coop\":"<<c.shape.seed_coop<<",\"reduce_coop\":"<<c.shape.reduce_coop<<",\"reduce_threads\":"<<c.shape.reduce_threads<<",\"reduce_kernel\":"<<c.shape.reduce_kernel;
        if(c.statistics.count)out<<",\"mean_seconds\":"<<c.statistics.seconds<<",\"stddev_seconds\":"<<c.statistics.stddev
            <<",\"point_check_seconds\":"<<c.statistics.point_check_seconds<<",\"comparison_seconds\":"<<c.statistics.comparison_seconds();
        out<<'}';
    }
    out<<"],\"runtime_search\":[";for(size_t i=0;i<searches.size();++i){if(i)out<<',';out<<searches[i];}out<<']';
    out<<",\"runtime_allocation\":{\"ordinary_reduced\":"<<(allocation.ordinary_reduced?"true":"false")
        <<",\"conservative_advantage\":"<<allocation.advantage<<",\"threshold\":0.2,\"ordinary_candidates\":"
        <<allocation.ordinary_candidates<<",\"ordinary_admissions\":"<<allocation.ordinary_admissions<<'}';
    out<<",\"runtime_prepare_hints\":"<<ecm_results::json::quote(outgoing.text());
    out<<",\"runtime_prepare\":{\"default_seconds\":"<<default_seconds<<",\"candidate_seconds\":"<<candidate_seconds
        <<",\"search_seconds\":"<<search_seconds<<",\"native_plan_seconds\":"<<plan_metrics.seconds
        <<",\"native_plan_calls\":"<<plan_metrics.calls<<",\"plan_cache_hits\":"<<plan_metrics.cache_hits
        <<",\"route_cache_hits\":"<<plan_metrics.route_hits
        <<",\"ntt_cost_evaluations\":"<<engine.ntt_cost_evaluations<<",\"ntt_cost_cache_hits\":"<<engine.ntt_cost_hits
        <<",\"prediction_evaluations\":"<<predictor.prediction_evaluations<<",\"prediction_cache_hits\":"<<predictor.prediction_hits
        <<",\"distinct_D_carrier\":"<<plan_metrics.d_carriers.size()
        <<",\"total_seconds\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now()-prepare_start).count()<<'}';
    return out.str()+'}';
}
std::string portable_width_select(Options &o,const Record &r) {
    const auto profile=read_runtime_profile(o);const auto condition=portable_condition(o);
    pt::Estimator engine(profile,condition,pt::Ignore::parse(o.tune_ignore),portable_query,o.runtime_prepare_cache,o.tune_min_repeats);
    pt::WidthPredictor runtime_predictor(engine,nullptr,true);
    const auto runtime=portable_runtime_select(o,r,engine,runtime_predictor);if(!runtime.empty())return runtime;
    pt::WidthPredictor predictor(engine);
    const auto carriers=portable_carriers(o,r);const unsigned initial=carriers.front();
    const auto default_d=o.has_d && o.d?o.d:portable_default_d(o,r,o.b2,initial);
    auto baseline=portable_shape(o,r,o.b2,default_d,initial);std::string baseline_plan;
    const et::Fields *baseline_observation=nullptr;
    for(auto trial:portable_layout_variants(o,baseline,engine)) {
        std::string plan;if(!portable_admit(o,r,trial,plan))continue;
        const auto row=engine.observed(trial);
        if(row && (!baseline_observation || et::real(*row,"mean_seconds")<et::real(*baseline_observation,"mean_seconds"))) {
            baseline=trial;baseline_observation=row;
        }
    }
    pt::WidthEstimate reference;
    if(!portable_admit(o,r,baseline,baseline_plan) || !predictor.predict(baseline,reference))
        return "{\"type\":\"tune_selection\",\"selected\":false,\"reason\":\"default_prediction_or_memory_unavailable\",\"default_D\":"+std::to_string(default_d)+'}';
    struct Candidate {pt::Shape shape;pt::WidthEstimate estimate,family;uint64_t center;};
    std::vector<Candidate> candidates;std::string alternatives;
    auto describe=[&](const pt::Shape &shape,const pt::WidthEstimate &e) {
        std::ostringstream out;out<<std::setprecision(17)<<"{\"target_bits\":"<<shape.target_bits
            <<",\"arithmetic_bits\":"<<shape.arithmetic_bits<<",\"carrier_exponent\":"<<shape.carrier
            <<",\"D\":"<<shape.d<<",\"P\":"<<ecm_stage2::d_catalog::degree(shape.d)
            <<",\"estimated_seconds\":"<<e.seconds<<",\"upper_seconds\":"<<e.rank
            <<",\"lower_seconds\":"<<pt::WidthPredictor::lower(e)<<",\"model\":"<<ecm_results::json::quote(e.model)
            <<",\"source\":"<<ecm_results::json::quote(e.exact?"measured":e.anchors?(e.extrapolated?"extrapolated":"interpolated"):"builtin_model")
            <<",\"arithmetic_low\":"<<e.arithmetic_low<<",\"arithmetic_high\":"<<e.arithmetic_high
            <<",\"anchors\":"<<e.anchors<<",\"region_covered\":"<<(e.region_covered?"true":"false")
            <<",\"relative_error_allowance\":"<<e.relative_error<<",\"uncertainty_source\":"<<ecm_results::json::quote(e.uncertainty)<<'}';
        return out.str();
    };
    for(auto carrier:carriers) {
        const auto center=o.has_d && o.d?o.d:portable_default_d(o,r,o.b2,carrier,true);if(!center)continue;
        auto shape=portable_shape(o,r,o.b2,center,carrier);pt::WidthEstimate estimate;
        std::string center_plan;
        if(!portable_admit(o,r,shape,center_plan) || !predictor.predict(shape,estimate))continue;
        const auto family_reference=estimate;
        if(!alternatives.empty())alternatives+=',';alternatives+=describe(shape,estimate);
        std::vector<uint64_t> ds{center};
        if(!(o.has_d && o.d))for(const auto &entry:ecm_stage2::d_catalog::entries())ds.push_back(entry.d);
        std::sort(ds.begin(),ds.end());ds.erase(std::unique(ds.begin(),ds.end()),ds.end());
        for(auto d:ds)for(auto trial:portable_layout_variants(o,portable_shape(o,r,o.b2,d,carrier),engine)) {
            shape=trial;
            if(!predictor.predict(shape,estimate))continue;
            const bool paired=estimate.exact && reference.exact && pt::LocalSearch::improves(
                {estimate.seconds,estimate.stddev},{reference.seconds,reference.stddev});
            const bool family_pair=estimate.exact && family_reference.exact && pt::LocalSearch::improves(
                {estimate.seconds,estimate.stddev},{family_reference.seconds,family_reference.stddev});
            if(d!=center && !paired && !family_pair && !pt::WidthPredictor::improves(estimate,family_reference))continue;
            if(paired || pt::WidthPredictor::improves(estimate,reference))candidates.push_back({shape,estimate,family_reference,center});
        }
    }
    std::stable_sort(candidates.begin(),candidates.end(),[](const Candidate &a,const Candidate &b){return a.estimate.rank<b.estimate.rank;});
    auto chosen=baseline;auto prediction=reference;uint64_t rejected=0;
    for(auto &candidate:candidates) {
        std::string plan;auto shape=candidate.shape;
        if(!portable_admit(o,r,shape,plan) || !predictor.predict(shape,candidate.estimate)){++rejected;continue;}
        const auto &estimate=candidate.estimate;
        const bool paired=estimate.exact && reference.exact && pt::LocalSearch::improves(
            {estimate.seconds,estimate.stddev},{reference.seconds,reference.stddev});
        const bool family_pair=estimate.exact && candidate.family.exact && pt::LocalSearch::improves(
            {estimate.seconds,estimate.stddev},{candidate.family.seconds,candidate.family.stddev});
        if(shape.d!=candidate.center && !paired && !family_pair && !pt::WidthPredictor::improves(estimate,candidate.family)){++rejected;continue;}
        if(!paired && !pt::WidthPredictor::improves(estimate,reference)){++rejected;continue;}
        chosen=shape;prediction=estimate;break;
    }
    const bool selected=chosen.d!=baseline.d || chosen.carrier!=baseline.carrier || chosen.groot_balanced!=baseline.groot_balanced;
    o.d=chosen.d;o.carrier_exponent=chosen.carrier;o.groot_layout=int(chosen.groot_balanced);o.selected_chain=unsigned(chosen.chain_block);
    o.selected_baby_coop=chosen.baby_coop;o.selected_giant_coop=chosen.giant_coop;o.selected_seed_coop=chosen.seed_coop;
    o.selected_reduce_coop=chosen.reduce_coop;o.selected_reduce_threads=chosen.reduce_threads;o.selected_reduce_kernel=chosen.reduce_kernel;
    auto details=describe(chosen,prediction);details.erase(details.begin());
    return "{\"type\":\"tune_selection\",\"selected\":"+std::string(selected?"true":"false")+
        ",\"reason\":"+ecm_results::json::quote(selected?"arithmetic_width_cost_win":"default_protected_by_prediction_uncertainty")+
        ",\"policy\":\"model\",\"default_D\":"+std::to_string(default_d)+
        ",\"B1\":"+std::to_string(r.b1)+",\"B2\":"+std::to_string(o.b2)+
        ",\"memory_rejected\":"+std::to_string(rejected)+",\"alternatives\":["+alternatives+"],"+details;
}
static fs::path auto_stage1_executable() {
    const auto folder=executable().parent_path();
    for(const auto *name:{"ecm.exe","ecm_cuda.exe"})
        if(fs::is_regular_file(folder/name))return folder/name;
    throw std::runtime_error("Auto B2 cannot find the adjacent Stage1 executable");
}

static DWORD run_stage1_tune_process(const fs::path &exe,std::wstring command,
                                     std::chrono::steady_clock::time_point deadline,
                                     const fs::path &directory={},HANDLE input=nullptr,HANDLE output=nullptr) {
    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb=sizeof(STARTUPINFOW);
    std::vector<std::byte> attributes;
    HANDLE inherited[]={input,output};
    DWORD flags=0;
    if(input && output) {
        startup.StartupInfo.cb=sizeof(startup);
        startup.StartupInfo.dwFlags=STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdInput=input;
        startup.StartupInfo.hStdOutput=startup.StartupInfo.hStdError=output;
        SIZE_T bytes=0;
        InitializeProcThreadAttributeList(nullptr,1,0,&bytes);
        attributes.resize(bytes);
        startup.lpAttributeList=reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributes.data());
        if(!InitializeProcThreadAttributeList(startup.lpAttributeList,1,0,&bytes))
            throw std::runtime_error("cannot initialize Stage1 tune process attributes");
        if(!UpdateProcThreadAttribute(startup.lpAttributeList,0,PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
            inherited,sizeof(inherited),nullptr,nullptr)) {
            DeleteProcThreadAttributeList(startup.lpAttributeList);
            throw std::runtime_error("cannot restrict Stage1 tune input and output handles");
        }
        flags=EXTENDED_STARTUPINFO_PRESENT|CREATE_NO_WINDOW;
    }
    PROCESS_INFORMATION process{};
    const bool started=CreateProcessW(exe.c_str(),command.data(),nullptr,nullptr,input&&output,flags,
        nullptr,directory.empty()?nullptr:directory.c_str(),&startup.StartupInfo,&process);
    if(startup.lpAttributeList)DeleteProcThreadAttributeList(startup.lpAttributeList);
    if(!started)throw std::runtime_error("cannot start Stage1 short tune");
    Handle worker,thread;worker.value=process.hProcess;thread.value=process.hThread;
    for(;;) {
        const auto status=WaitForSingleObject(worker.value,100);
        if(status==WAIT_OBJECT_0)break;
        if(status!=WAIT_TIMEOUT || stop_requests ||
           (inherited_stop_event && WaitForSingleObject(inherited_stop_event,0)==WAIT_OBJECT_0) ||
           std::chrono::steady_clock::now()>=deadline) {
            TerminateProcess(worker.value,1);
            WaitForSingleObject(worker.value,5000);
            throw std::runtime_error("Stage1 short tune stopped or exceeded its deadline");
        }
    }
    DWORD code=1;
    if(!GetExitCodeProcess(worker.value,&code))throw std::runtime_error("cannot read Stage1 short tune status");
    return code;
}

static void short_auto_stage1_ntt(const Options &o,unsigned bits,int device,uint64_t b1,bool edwards) {
    const auto exe=auto_stage1_executable();
    auto command=quote(exe.wstring())+L" stage1 --target gpu --gpu-backend cuda --gpu-algorithm ntt --param "+
        (edwards?L"e":L"m0");
    if(!o.stage1_tune_config.empty())command+=L" --config "+quote(fs::path(o.stage1_tune_config).wstring());
    command+=L" --worker "+std::to_wstring(o.worker)+L" -d "+std::to_wstring(device)+
        (edwards?L" --tune ntt,repeat=1:1,naf=6":L" --tune ntt,repeat=1:1")+
        L" --tune-exact-width --bits "+std::to_wstring(bits)+
        L" --tune-file "+quote(fs::path(o.stage1_tune_file).wstring())+
        L" --tune-seconds "+std::to_wstring(o.short_budget)+L" "+std::to_wstring(std::min<uint64_t>(b1,ecm_stage1::default_pm1_chunk_span));
    std::cout<<"stage1_auto_b2_short_tune: backend=ntt bits="<<bits<<" device="<<device<<" seconds="<<o.short_budget<<std::endl;
    if(run_stage1_tune_process(exe,std::move(command),std::chrono::steady_clock::now()+std::chrono::seconds(o.short_budget+30)))
        throw std::runtime_error("Stage1 NTT short tune failed");
}

struct AutoStage1Scratch {
    fs::path path;
    explicit AutoStage1Scratch(const fs::path &directory):path(directory/(".ecm-stage1-auto-b2-"+
        std::to_string(GetCurrentProcessId())+"-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))) {
        fs::create_directories(directory);
        if(!fs::create_directory(path))throw std::runtime_error("cannot create private Stage1 tune directory");
    }
    ~AutoStage1Scratch() {std::error_code ignored;fs::remove_all(path,ignored);}
};

static void short_auto_stage1_cgbn(const Options &o,const Record &r,unsigned bits,int device,
                                  const EcmStage2DeviceInfo &info,unsigned param,mpz_srcptr n) {
    const auto exe=auto_stage1_executable();
    const fs::path path(o.stage1_tune_file);
    AutoStage1Scratch scratch(path.parent_path());
    const auto config=scratch.path/"probe.toml",input=scratch.path/"modulus.txt";
    const auto save=scratch.path/"probe.save",log=scratch.path/"probe.log";
    const bool times12=o.stage1_exponent=="choose12";
    const auto probe_b1=std::min<uint64_t>(r.b1,4096);
    {
        std::ofstream settings(config), modulus(input);
        settings<<"config_version = 4\n[shared]\nlog_file = \"\"\ntune_file = \"\"\n"
                  "[stage1]\nhandoff_mode = \"off\"\ncheckpoint_interval_seconds = 0\n"
                  "cuda_montgomery_chain = \"ladder\"\n";
        modulus<<"0x"<<r.n<<'\n';
        if(!settings || !modulus)throw std::runtime_error("cannot prepare Stage1 CGBN tune");
    }
    std::vector<et::Fields> measurements;
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(o.short_budget);
    std::cout<<"stage1_auto_b2_short_tune: backend=cgbn bits="<<bits<<" device="<<device<<" seconds="<<o.short_budget<<std::endl;
    const std::set<unsigned> batches{std::min(64u,o.stage1_tune_max_batch),
        std::min(256u,o.stage1_tune_max_batch),o.stage1_tune_max_batch};
    for(unsigned batch:batches) {
        if(!batch || std::chrono::steady_clock::now()>=deadline)break;
        std::error_code ignored;fs::remove(save,ignored);
        SECURITY_ATTRIBUTES inherit{sizeof(inherit),nullptr,TRUE};
        auto command=quote(exe.wstring())+L" stage1 --config "+quote(config.wstring())+
            L" --target gpu --gpu-backend cuda --gpu-algorithm cgbn --param m"+std::to_wstring(param)+L" -sigma 26 --lcm "+
            (times12?L"12":L"1")+L" -d "+std::to_wstring(device)+L" -gpucurves "+std::to_wstring(batch)+
            L" -save "+quote(save.wstring())+L" "+std::to_wstring(probe_b1)+L" 0";
        {
            Handle in,out;
            in.value=CreateFileW(input.c_str(),GENERIC_READ,FILE_SHARE_READ,&inherit,OPEN_EXISTING,0,nullptr);
            out.value=CreateFileW(log.c_str(),GENERIC_WRITE,FILE_SHARE_READ,&inherit,CREATE_ALWAYS,0,nullptr);
            if(in.value==INVALID_HANDLE_VALUE || out.value==INVALID_HANDLE_VALUE)
                throw std::runtime_error("cannot open Stage1 CGBN tune streams");
            if(run_stage1_tune_process(exe,std::move(command),deadline+std::chrono::seconds(15),scratch.path,in.value,out.value))continue;
        }
        if(!fs::is_regular_file(save))continue;
        auto range=ecm_save::inspect_range(save.string(),0,batch);
        if(range.records.size()!=batch)continue;
        std::vector<uint64_t> sigmas(batch);
        std::iota(sigmas.begin(),sigmas.end(),uint64_t(26));
        ecm_save::validate_batch(range,n,probe_b1,int(param),sigmas);
        std::ifstream stream(log);
        double ms=0;
        for(std::string line;std::getline(stream,line);) {
            constexpr std::string_view prefix="GPU stage1 returned: 0 gputime=";
            if(const auto pos=line.find(prefix);pos!=line.npos) {
                std::istringstream timing(line.substr(pos+prefix.size()));
                timing.imbue(std::locale::classic());timing>>ms;
            }
        }
        if(!(ms>0) || !std::isfinite(ms))continue;
        et::Fields row{
            {"operand_bits",std::to_string(bits)},{"probe_b1",std::to_string(probe_b1)},
            {"scalar_multiplier",times12?"12":"1"},{"batch",std::to_string(batch)},
            {"iter_per_s",pt::numeric(batch*pt::auto_stage1_ladder_steps(probe_b1,times12)*1000/ms)}};
        if(param)row["montgomery_param"]=std::to_string(param);
        pt::stamp_provenance(row);
        measurements.push_back(std::move(row));
    }
    if(measurements.empty())throw std::runtime_error("Stage1 CGBN short tune completed no qualified throughput samples");
    ecm_io::TuneFileWriter writer(path);
    auto profile=portable_snapshot(path,writer.read());
    const auto id=std::to_string(profile.condition({{"uuid_hex",ecm_results::json::quote(info.uuid_hex)}}));
    for(auto &row:measurements) {
        row["condition"]=id;
        profile.update_stage1_probe(std::move(row));
    }
    writer.write(profile.production_bytes());
}

static pt::Stage1Throughput auto_stage1_throughput(const Options &o,const Record &r,mpz_srcptr n,
                                                  const pt::Profile &stage2_profile) {
    const auto param=o.preplan?o.preplan_param:0;
    const bool edwards=param==ecm_stage2::preplan::edwards_param;
    if(param==1)throw std::runtime_error("PARAM1 Stage1 executor unavailable");
    if(o.stage1_tune_file.empty())throw std::runtime_error("Auto B2 requires a Stage1 tune file path");
    const auto device=o.stage1_tune_device<0?o.device:o.stage1_tune_device;
    EcmStage2DeviceInfo info;
    if(ecm_gpu_stage2_device_info(device,&info))throw std::runtime_error("cannot query the Stage1 tuning device");
    const auto target_bits=unsigned(mpz_sizeinbase(n,2));
    const bool full_mersenne=mpz_scan0(n,0)==target_bits;
    auto ntt_bits=full_mersenne?target_bits:o.inferred_carrier;
    if(ntt_bits && !full_mersenne) {
        Big carrier;
        if(ntt_bits>=2 && ntt_bits<=ecm_stage1::stage1_ntt_max_exponent) {
            mpz_setbit(carrier.z,ntt_bits);mpz_sub_ui(carrier.z,carrier.z,1);
            if(!mpz_divisible_p(carrier.z,n))ntt_bits=0;
        }
    }
    const bool ntt_eligible=(param==0 || edwards) && ntt_bits>=ecm_stage1::stage1_ntt_min_exponent &&
        ntt_bits<=ecm_stage1::stage1_ntt_max_exponent;
    const auto configured=uint64_t(o.stage1_tune_memory_mib)*1048576;
    const auto device_budget=o.preplan?info.total_bytes:info.free_bytes;
    const auto memory=configured?std::min(configured,device_budget):device_budget;
    const bool times12=o.stage1_exponent=="choose12";
    auto lookup=[&](const pt::Profile &profile) {
        const auto cgbn=edwards?pt::Stage1Throughput{}:pt::auto_stage1_probe_cost(profile,info.uuid_hex,target_bits,r.b1,
            times12,o.stage1_tune_max_batch,unsigned(param));
        if(ntt_eligible) {
            const auto ntt=pt::auto_stage1_cost(profile,info.uuid_hex,ntt_bits,r.b1,times12,o.stage1_tune_max_batch,
                memory,edwards,o.preplan);
            if(ntt.batch && (!cgbn.batch || ntt.seconds<=cgbn.seconds))return ntt;
        }
        return cgbn;
    };
    auto best=o.stage1_tune_file==o.tune_profile?lookup(stage2_profile):
        lookup(portable_read(fs::path(o.stage1_tune_file)));
    if(!best.batch && o.short_calibration) {
        if(ntt_eligible) {
            try {short_auto_stage1_ntt(o,ntt_bits,device,r.b1,edwards);}
            catch(const std::exception &error) {
                if(stop_requests || (inherited_stop_event && WaitForSingleObject(inherited_stop_event,0)==WAIT_OBJECT_0))throw;
                std::cout<<"stage1_auto_b2_ntt_unavailable: "<<error.what()<<std::endl;
            }
        }
        best=lookup(portable_read(fs::path(o.stage1_tune_file)));
        if(!best.batch && !edwards) {
            short_auto_stage1_cgbn(o,r,target_bits,device,info,unsigned(param),n);
            best=lookup(portable_read(fs::path(o.stage1_tune_file)));
        }
    }
    if(!best.batch)throw std::runtime_error("no qualified Stage1 throughput tune for Auto B2 on CUDA device "+
        std::to_string(device)+" (target "+std::to_string(target_bits)+" bits): "+o.stage1_tune_file);
    return best;
}
std::string portable_select(Options &o,const Record &r,bool automatic,PreplanEstimate *estimate=nullptr) {
    auto *preview=o.preplan?estimate:nullptr;
    if(!automatic && o.prediction_policy=="model")return portable_width_select(o,r);
    if(!preview && o.tune_profile.empty() && o.prediction_policy!="model")return {};
    if(!preview && !fs::is_regular_file(o.tune_profile) && o.prediction_policy!="model" &&
       (o.queue_tune_observation.empty() || o.queue_tune_observation=="null")) {
        if(automatic)throw std::runtime_error("Auto B2 needs a tune summary; enable short calibration or supply a profile");
        return "{\"type\":\"tune_selection\",\"selected\":false,\"reason\":\"missing_profile\"}";
    }
    const auto profile=read_runtime_profile(o);const auto condition=portable_condition(o);
    if(preview && profile.samples.empty())o.prediction_policy="model";
    pt::Estimator estimator(profile,condition,pt::Ignore::parse(o.tune_ignore),portable_query,o.runtime_prepare_cache,o.tune_min_repeats);
    pt::WidthPredictor width_predictor(estimator);
    const auto high=portable_runtime_bound_limit(o,r.b1);
    uint64_t low=0;
    if(automatic) {
        if(r.b1>=high || o.auto_max>uint64_t(INT64_MAX)-8192)
            throw std::runtime_error("Auto B2 has an invalid search interval");
        constexpr uint64_t min_ratio=100;
        low=o.auto_min?std::max(r.b1+1,o.auto_min):r.b1>high/min_ratio?high+1:r.b1*min_ratio;
        if(low>high)throw std::runtime_error("Auto B2 has an empty search interval after applying the B1 multiplier limits");
    }
    Big n;mpz_set_str(n.z,r.n.c_str(),16);const unsigned bits=unsigned(mpz_sizeinbase(n.z,2));
    const auto arithmetic_bits=std::max(bits,o.carrier_exponent);
    if(automatic && arithmetic_bits>ecm_stage2::max_input_bits)
        throw std::runtime_error("Auto B2 exceeds the CUDA Stage2 arithmetic limit of " +
                                 std::to_string(ecm_stage2::max_input_bits) + " bits");
    const bool analytic_width=automatic && arithmetic_bits>ecm_stage2::max_calibration_bits;
    if(analytic_width)o.prediction_policy="model";
    const bool bounded_search=preview || analytic_width;
    pt::Stage1Throughput stage1;
    if(automatic) {
        try {stage1=auto_stage1_throughput(o,r,n.z,profile);}
        catch(const std::exception& error) {
            if(!preview || stop_requests || (inherited_stop_event && WaitForSingleObject(inherited_stop_event,0)==WAIT_OBJECT_0))throw;
            preview->stage1_unavailable=error.what();
        }
    }
    const double t1=stage1.seconds;
    const pt::AutoTimeRange time_range{t1,t1>0?o.auto_ratio_min:0,t1>0?o.auto_ratio_max:0};
    const double factor=o.preplan_digits?ecm_stage2::preplan::Tier{o.preplan_digits,true}.model_bits():
        o.factor_bits?double(o.factor_bits):unsigned(ecm_stage2::probability::recommended_factor_bits(double(r.b1),bits));
    const auto delta=ecm_stage2::preplan::smoothness(preview?o.preplan_param:0);
    const double gmp_seed=std::pow(11.*double(r.b1)/6.,1.43);
    const bool stage2_only=automatic && preview && !(t1>0);
    const double stage1_probability=stage2_only?ecm_stage2::probability::success(double(r.b1),double(r.b1),factor,delta):0;
    if(estimate) {
        estimate->factor_bits=factor;
        estimate->stage1_seconds=t1;
        estimate->stage1_batch=stage1.batch;
        estimate->stage1_source=stage1.source;
        estimate->stage1_source_bits=stage1.source_bits;
        estimate->stage1_source_b1=stage1.source_b1;
    }
    std::vector<uint64_t> ds=pt::grid(10).ds;
    if(o.has_d && o.d)ds={o.d};
    std::vector<uint64_t> b2s;
    if(automatic) {
        const unsigned intervals=bounded_search?16:48;
        for(unsigned i=0;i<=intervals;++i)b2s.push_back(i==intervals?high:std::max(low,uint64_t(std::exp(std::log(double(low))+
            (std::log(double(high))-std::log(double(low)))*i/intervals))));
        if(gmp_seed>=double(low) && gmp_seed<double(high))b2s.push_back(uint64_t(gmp_seed));
        std::set<uint64_t> observed_bounds;
        for(const auto &s:profile.samples) {
            const auto b=et::uint(s,"b2");
            if(b<low || b>high)continue;
            if(bounded_search)observed_bounds.insert(b);
            else b2s.push_back(b);
        }
        if(!observed_bounds.empty()) {
            const std::vector<uint64_t> observed(observed_bounds.begin(),observed_bounds.end());
            const auto count=std::min<size_t>(9,observed.size());
            for(size_t i=0;i<count;++i)b2s.push_back(observed[i*(observed.size()-1)/std::max<size_t>(1,count-1)]);
        }
        std::sort(b2s.begin(),b2s.end());b2s.erase(std::unique(b2s.begin(),b2s.end()),b2s.end());
    } else b2s={o.b2};
    struct Candidate {
        pt::Shape shape;pt::Estimate estimate;
        uint64_t requested=0;
        double score=0,probability=0,violation=0;
        double raw_forecast=0, adjustment=1;
    };
    auto route_key=[](const pt::Shape &shape) {
        auto route=shape;
        route.b1=route.b2=0;
        return route.key();
    };
    std::map<pt::Shape::Key,std::vector<const et::Fields *>> observations;
    if(automatic)for(const auto *sample:estimator.runtime_samples)
        if(et::uint(*sample,"repeats")>=estimator.minimum_repeats)
            observations[route_key(estimator.shape(*sample))].push_back(sample);
    std::map<uint64_t,double> probabilities;
    auto score_plan=[&](Candidate &c) {
        if(automatic) {
            const auto [at,inserted]=probabilities.try_emplace(c.shape.b2);
            if(inserted)at->second=ecm_stage2::probability::success(double(r.b1),double(c.shape.b2),factor,delta);
            c.probability=at->second;
            const auto stats=estimator.runtime_statistics(c.shape);
            double check=c.estimate.anchor && c.estimate.exact?
                pt::optional_real(*c.estimate.anchor,"point_check_seconds"):0.;
            if(stats.count>=estimator.minimum_repeats) {
                c.estimate.seconds=stats.seconds;c.estimate.stddev=stats.stddev;
                c.estimate.relative_error=0;c.estimate.rank=stats.seconds+2*stats.stddev;c.estimate.exact=true;
                c.estimate.model="auto_runtime_shape_mean";
                check=stats.point_check_seconds;
            } else if(!c.estimate.exact) {
                const et::Fields *nearby=nullptr;
                double distance=1.;
                const auto match=observations.find(route_key(c.shape));
                if(match!=observations.end())for(const auto *sample:match->second) {
                    const double separation=std::abs(std::log2(double(et::uint(*sample,"b2"))/double(c.shape.b2)));
                    if(separation<distance){distance=separation;nearby=sample;}
                }
                pt::Work work;
                if(nearby && estimator.cached_work(c.shape,work)) {
                    const double measured=et::real(*nearby,"mean_seconds");
                    const double prediction=estimator.scaled(*nearby,c.shape,work);
                    if(prediction>0 && std::isfinite(prediction)) {
                        const double stddev=et::real(*nearby,"stddev_seconds")*prediction/measured;
                        c.estimate.seconds=prediction;c.estimate.stddev=stddev;
                        c.estimate.rank=prediction*(1+c.estimate.relative_error)+2*stddev;
                        c.estimate.model="auto_runtime_nearby_b2";
                        check=pt::optional_real(*nearby,"point_check_seconds");
                    }
                }
            }
            c.estimate.seconds+=check;
            c.estimate.rank+=check;
            c.raw_forecast=c.estimate.exact?0:c.estimate.seconds;
            c.adjustment=ecm_stage2::stage2_time_multiplier(o.ratio_adjust,o.learned_ratio_adjust,c.estimate.exact);
            c.estimate.seconds*=c.adjustment;
            c.estimate.rank*=c.adjustment;
            // Without Stage1 timing, score only the extra probability added by Stage2.
            c.score=std::max(0.,c.probability-stage1_probability)/(t1+c.estimate.rank);
            c.violation=time_range.violation(c.estimate.seconds,c.estimate.rank);
        } else c.score=-c.estimate.rank;
    };
    auto better=[](const Candidate &a,const Candidate &b) {
        if(a.violation!=b.violation)return a.violation<b.violation;
        if(a.score!=b.score)return a.score>b.score;
        return a.estimate.rank<b.estimate.rank;
    };
    std::vector<Candidate> candidates;
    const auto carriers=portable_carriers(o,r);
    std::map<std::pair<uint64_t,unsigned>,const et::Fields*> baselines;
    std::map<std::pair<uint64_t,unsigned>,uint64_t> default_ds;
    if(automatic && !(o.has_d && o.d)) {
        for(auto b:b2s)for(auto carrier:carriers) {
            const auto d=portable_default_d(o,r,b,carrier,true);
            default_ds[{b,carrier}]=d;
            if(d && !bounded_search)ds.push_back(d);
        }
        std::sort(ds.begin(),ds.end());ds.erase(std::unique(ds.begin(),ds.end()),ds.end());
    }
    if(!automatic && !(o.has_d && o.d))for(auto b:b2s)for(auto carrier:carriers) {
        const auto d=portable_default_d(o,r,b,carrier);default_ds[{b,carrier}]=d;
        const auto shape=portable_shape(o,r,b,d,carrier);
        auto &best=baselines[{b,carrier}];best=nullptr;
        for(auto trial:portable_layout_variants(o,shape,estimator)) {
            std::string plan;if(!portable_admit(o,r,trial,plan))continue;
            const auto row=estimator.observed(trial);
            if(row && (!best || et::real(*row,"mean_seconds")<et::real(*best,"mean_seconds")))best=row;
        }
    }
    auto protected_default=[&](const char *reason) {
        std::string out="{\"type\":\"tune_selection\",\"selected\":false,\"reason\":"+ecm_results::json::quote(reason);
        if(!automatic && !(o.has_d && o.d))out+=",\"default_D\":"+std::to_string(default_ds.at({o.b2,carriers.front()}));
        return out+'}';
    };
    if(!automatic && !(o.has_d && o.d)) {
        bool covered=false;for(auto b:b2s)covered|=baselines.at({b,carriers.front()})!=nullptr;
        if(!covered)return protected_default("default_planner_protected_missing_paired_baseline");
    }
    std::map<std::pair<uint64_t,unsigned>,std::set<uint64_t>> paired_ds;
    if(!automatic && !(o.has_d && o.d))for(auto b:b2s)for(auto carrier:carriers) {
        const auto base=baselines.at({b,carriers.front()});if(!base)continue;
        for(const auto &s:profile.samples)if(pt::measured(s) && et::uint(s,"target_bits")==bits &&
            et::uint(s,"arithmetic_bits")==unsigned(carrier?carrier:bits) &&
            et::uint(s,"carrier_exponent")==carrier && et::uint(s,"b2")==b &&
            ecm_stage2::d_catalog::contains(et::uint(s,"d")) &&
            pt::LocalSearch::improves({et::real(s,"mean_seconds"),et::real(s,"stddev_seconds")},
                {et::real(*base,"mean_seconds"),et::real(*base,"stddev_seconds")}))
            paired_ds[{b,carrier}].insert(et::uint(s,"d"));
    }
    auto propose=[&](uint64_t b,uint64_t d,unsigned carrier,bool refine) {
        const auto baseline=default_ds.find({b,carrier});
        if(automatic && !refine && !(o.has_d && o.d) &&
           (baseline==default_ds.end() || !baseline->second))return;
        const auto initial=portable_shape(o,r,b,d,carrier);
        auto shapes=portable_layout_variants(o,initial,estimator);
        if(automatic && o.groot_subtree_mode(initial.target_bits)<0 &&
           ecm_stage2::groot_subtree_supported(initial.arithmetic_bits,initial.mersenne)) {
            const auto regular=shapes;
            for(auto subtree:regular) {
                subtree.groot_subtree=true;
                if(estimator.observed(subtree))shapes.push_back(subtree);
            }
        }
        for(auto shape:shapes) {
            const bool paired=!automatic && !(o.has_d && o.d);
            if(paired && !paired_ds[{b,carrier}].count(d))continue;
            if(automatic && o.b2_round_chain) {
                auto request=o;request.b2=b;
                if(!portable_runtime_bounds(request,shape))continue;
            }
            pt::Estimate e;
            if(paired) {
                // Only paired measurements can replace the default planner. A
                // sparse extrapolation is useful for scheduling tune, not a win.
                std::string trial_plan;if(!portable_admit(o,r,shape,trial_plan))continue;
                const auto base=baselines.at({b,carriers.front()}),trial=estimator.observed(shape);
                if(!base || !trial || !pt::LocalSearch::improves(
                    {et::real(*trial,"mean_seconds"),et::real(*trial,"stddev_seconds")},
                    {et::real(*base,"mean_seconds"),et::real(*base,"stddev_seconds")}))continue;
                e.seconds=et::real(*trial,"mean_seconds");e.stddev=et::real(*trial,"stddev_seconds");
                e.rank=e.seconds+2*e.stddev;e.exact=true;e.model="paired_measured_d_v1";
                e.anchor=trial;e.anchors=1;
                e.validated=pt::optional_uint(*trial,"validation_count")>0 &&
                    profile.accepts(*trial,condition,pt::Ignore{});
                e.relative_error=e.validated?pt::optional_real(*trial,"validation_max_relative_error"):.25;
            } else {
                pt::WidthEstimate reusable;
                if(o.prediction_policy=="model") {if(!width_predictor.predict(shape,reusable))continue;e=reusable;}
                else if(!estimator.predict(shape,e))continue;
                if(automatic && !refine && !(o.has_d && o.d) && d!=baseline->second &&
                    !e.exact && (o.prediction_policy=="model"?!reusable.region_covered:std::string(e.model)!="portable_nonnegative_v1"))continue;
            }
            Candidate candidate{shape,e,b};
            score_plan(candidate);
            if(!std::isfinite(candidate.estimate.rank))continue;
            candidates.push_back(std::move(candidate));
        }
    };
    if(bounded_search && automatic && !(o.has_d && o.d)) {
        for(auto b:b2s)for(auto carrier:carriers) {
            const auto d=default_ds.at({b,carrier});
            if(!d)continue;
            propose(b,d,carrier,false);
            if(analytic_width)continue;
            // Try the wheel on either side of the native planner's D.
            const auto next=std::upper_bound(ds.begin(),ds.end(),d);
            if(next!=ds.end())propose(b,*next,carrier,false);
            const auto previous=std::lower_bound(ds.begin(),ds.end(),d);
            if(previous!=ds.begin())propose(b,*std::prev(previous),carrier,false);
        }
    } else for(auto b:b2s)for(auto d:ds)for(auto carrier:carriers)propose(b,d,carrier,false);
    if(automatic && !candidates.empty()) {
        std::stable_sort(candidates.begin(),candidates.end(),better);
        std::set<std::tuple<uint64_t,uint64_t,unsigned>> refinements;
        std::set<uint64_t> seed_bounds;
        for(const auto &seed:candidates) {
            if(!seed_bounds.insert(seed.requested).second)continue;
            const auto d=seed.shape.d;
            const auto block=d*ecm_stage2::d_catalog::degree(d);
            auto add=[&](double proposal) {
                if(std::isfinite(proposal))
                    refinements.emplace(std::clamp(uint64_t(std::clamp(proposal,double(low),double(high))),low,high),d,seed.shape.carrier);
            };
            add(double(seed.requested)*.94);add(double(seed.requested)*1.06);
            add(double(seed.shape.b2)-double(block));add(double(seed.shape.b2)+double(block));
            if(time_range.maximum>0 && seed.estimate.rank>0)
                add(double(seed.requested)*t1*time_range.maximum/seed.estimate.rank);
            if(time_range.minimum>0 && seed.estimate.seconds>0)
                add(double(seed.requested)*t1*time_range.minimum/seed.estimate.seconds);
            if(seed_bounds.size()==(bounded_search?3:6))break;
        }
        for(const auto &[b,d,carrier]:refinements)propose(b,d,carrier,true);
    }

    std::stable_sort(candidates.begin(),candidates.end(),better);
    size_t rejected=0,ratio_rejected=0;
    double shortest_guarded=std::numeric_limits<double>::infinity(),longest_estimate=0;
    std::vector<Candidate> admitted;
    std::set<pt::Shape::Key> checked_shapes;
    auto qualify=[&](Candidate candidate) {
        auto &shape=candidate.shape;
        if(automatic && !checked_shapes.insert(shape.key()).second)return;
        std::string plan;
        auto request=o;request.b2=candidate.requested;
        if(automatic)request.runtime_route_hints.clear();
        if(!(automatic?portable_runtime_candidate_admit(request,r,shape,plan):portable_admit(o,r,shape,plan))) {
            ++rejected;return;
        }
        if(automatic || (o.has_d && o.d)) {
            pt::WidthEstimate estimate;
            if(o.prediction_policy=="model") {
                if(!width_predictor.predict(shape,estimate)){++rejected;return;}
                candidate.estimate=estimate;
            } else if(!estimator.predict(shape,candidate.estimate)){++rejected;return;}
        }
        score_plan(candidate);
        if(!std::isfinite(candidate.estimate.rank)){++rejected;return;}
        admitted.push_back(std::move(candidate));
    };
    if(automatic) {
        const size_t ranked_trials=bounded_search?10:24, coverage_trials=bounded_search?6:12;
        std::map<uint64_t,const Candidate *> fastest;
        for(const auto &candidate:candidates) {
            auto &best=fastest[candidate.shape.b2];
            if(!best || candidate.estimate.rank<best->estimate.rank)best=&candidate;
        }
        for(const auto &candidate:candidates) {
            if(checked_shapes.size()>=ranked_trials-1)break;
            qualify(*fastest.at(candidate.shape.b2));
            qualify(candidate);
        }
        // A cheap modeled plateau can occupy most of the ranked shortlist
        // even when its native geometry cannot run. Keep both endpoints and
        // intermediate coverage in the native checks.
        if(!fastest.empty()) {
            auto it=fastest.begin();
            size_t index=0;
            for(size_t i=0;i<coverage_trials;++i) {
                const size_t next=i*(fastest.size()-1)/(coverage_trials-1);
                std::advance(it,next-index);index=next;
                qualify(*it->second);
            }
        }
        std::map<uint64_t,Candidate> fastest_by_bound;
        for(const auto &candidate:admitted) {
            const auto at=fastest_by_bound.find(candidate.shape.b2);
            if(at==fastest_by_bound.end() || candidate.estimate.rank<at->second.estimate.rank)
                fastest_by_bound.insert_or_assign(candidate.shape.b2,candidate);
        }
        admitted.clear();
        std::vector<Candidate> outside_ratio;
        for(auto &item:fastest_by_bound) {
            if(item.second.violation==0)admitted.push_back(std::move(item.second));
            else {
                ++ratio_rejected;
                shortest_guarded=std::min(shortest_guarded,item.second.estimate.rank/t1);
                longest_estimate=std::max(longest_estimate,item.second.estimate.seconds/t1);
                if(preview)outside_ratio.push_back(std::move(item.second));
            }
        }
        if(preview && admitted.empty() && !outside_ratio.empty()) {
            // Report the nearest memory-admitted plan in preview, keeping the
            // failed ratio distinct from a runnable production selection.
            preview->outside_ratio=true;
            admitted=std::move(outside_ratio);
        }
        std::stable_sort(admitted.begin(),admitted.end(),better);
    } else {
        // Fixed B2 keeps the existing admission order and route protections.
        for(const auto &candidate:candidates) {
            qualify(candidate);
            if(admitted.empty())continue;
            if(admitted.back().shape.fold==candidate.shape.fold &&
                admitted.back().shape.frontier==candidate.shape.frontier)break;
            admitted.pop_back();++rejected;
        }
    }
    for(const auto &candidate:admitted) {
        const auto &shape=candidate.shape;const auto &e=candidate.estimate;
        std::string plan;
        auto request=o;request.b2=candidate.requested;
        auto live=shape;
        if(!(automatic?portable_runtime_candidate_admit(request,r,live,plan):portable_admit(o,r,live,plan)) ||
            live.key()!=shape.key()){++rejected;continue;}
        if(plan.empty() && (!portable_admit(o,r,live,plan) || live.key()!=shape.key())){++rejected;continue;}
        if(automatic) {
            o.auto_requested_b2=candidate.requested;
            o.auto_stage1_seconds=t1;
            o.selected_groot_subtree=int(shape.groot_subtree);
        }
        if(estimate) {
            estimate->stage2_seconds=e.seconds;
            estimate->stage2_guard=e.rank;
            estimate->raw_stage2_seconds=candidate.raw_forecast;
            estimate->stage2_time_multiplier=candidate.adjustment;
            estimate->required_free_bytes=u64(plan_scalar(curve_memory_record(plan),"required_free_bytes"),"required VRAM");
            estimate->free_bytes=u64(plan_scalar(plan,"free_bytes"),"available VRAM");
            estimate->arena_bytes=u64(plan_scalar(plan,"arena_cap_bytes"),"Stage2 arena cap");
            estimate->stage2_model=e.model;
        }
        o.b2=shape.b2;o.d=shape.d;o.carrier_exponent=shape.carrier;o.groot_layout=int(shape.groot_balanced);o.selected_chain=unsigned(shape.chain_block);
        o.selected_baby_coop=shape.baby_coop;o.selected_giant_coop=shape.giant_coop;o.selected_seed_coop=shape.seed_coop;
        o.selected_reduce_coop=shape.reduce_coop;o.selected_reduce_threads=shape.reduce_threads;o.selected_reduce_kernel=shape.reduce_kernel;
        std::ostringstream out;out<<std::setprecision(17)<<"{\"type\":"<<ecm_results::json::quote(automatic?"auto_b2":"tune_selection")
            <<",\"selected\":true,\"model\":"<<ecm_results::json::quote(e.model)<<",\"B1\":"<<r.b1<<",\"B2\":"<<shape.b2
            <<",\"D\":"<<shape.d<<",\"P\":"<<ecm_stage2::cost::phi(shape.d)/2<<",\"carrier_exponent\":"<<shape.carrier
            <<",\"groot_balanced\":"<<int(shape.groot_balanced)
            <<",\"estimated_seconds\":"<<e.seconds<<",\"rank_seconds\":"<<e.rank<<",\"source\":"<<ecm_results::json::quote(e.exact?"measured":"estimated")
            <<",\"independently_validated\":"<<(e.validated?"true":"false")<<",\"relative_error_allowance\":"<<e.relative_error
            <<",\"fold_resident\":"<<(shape.fold?1:0)<<",\"frontier_resident\":"<<(shape.frontier?1:0)
            <<",\"memory_rejected\":"<<rejected<<",\"required_free_bytes\":"<<plan_scalar(curve_memory_record(plan),"required_free_bytes");
        if(automatic)out<<",\"adjustment_ratio\":"<<candidate.adjustment;
        if(automatic && !stage2_only)out<<",\"T1\":"<<t1<<",\"T1_source\":"<<ecm_results::json::quote(stage1.source)
            <<",\"stage1_batch\":"<<stage1.batch<<",\"requested_B2\":"<<candidate.requested
            <<",\"stage2_ratio\":"<<e.seconds/t1<<",\"stage2_guarded_ratio\":"<<e.rank/t1
            <<",\"stage2_ratio_min\":"<<o.auto_ratio_min<<",\"stage2_ratio_max\":"<<o.auto_ratio_max
            <<",\"ratio_rejected\":"<<ratio_rejected<<",\"target_factor_bits\":"<<factor
            <<",\"success_probability\":"<<candidate.probability<<",\"benefit_per_second\":"<<candidate.score;
        if(stage2_only)out<<",\"T1\":null,\"stage2_ratio\":null,\"stage2_guarded_ratio\":null"
            <<",\"target_factor_bits\":"<<factor<<",\"success_probability\":"<<candidate.probability;
        out<<'}';return out.str();
    }
    if(automatic) {
        if(ratio_rejected)throw std::runtime_error("Auto B2 found no admitted plan in the requested Stage2/Stage1 time range; "
            "shortest guarded ratio="+std::to_string(shortest_guarded)+", longest estimated ratio="+
            std::to_string(longest_estimate));
        throw std::runtime_error("Auto B2 has no costed candidate admitted by the current memory model");
    }
    return protected_default("default_planner_protected_no_measured_win");
}
std::string select_tuned(Options &o,const Record &r){
#ifdef ECM_STAGE2_OPENCL
    (void)o;(void)r;return {}; // The OpenCL engine owns its basic D/budget planner.
#else
    if(!portable_calibration_width(r,o.carrier_exponent)) {
        if(!o.d)o.d=portable_legacy_d(o,r,o.b2,o.carrier_exponent);
        return {};
    }
    auto result=portable_select(o,r,false);
    if(!(o.has_d && o.d) && (result.empty() || result.find("\"selected\":false")!=result.npos)) {
        const auto planned=result.find("\"default_D\":")==result.npos?std::string{}:plan_scalar(result,"default_D");
        o.d=planned.empty()?portable_default_d(o,r,o.b2,o.carrier_exponent):u64(planned,"default D");
        if(result.empty())result="{\"type\":\"tune_selection\",\"selected\":false,\"reason\":\"no_suitable_tune_profile\"}";
        result.pop_back();
        if(planned.empty())result+=",\"default_D\":"+std::to_string(o.d);
        result+=",\"default_model\":\"ntt_ceiling_plateau_v1\"}";
    }
    return result;
#endif
}

#ifndef ECM_STAGE2_OPENCL
static std::optional<ParallelRoute> admit_parallel_route(Options o,const Record &r,bool writes_log) {
    if(!o.d)return std::nullopt;
    auto shape=portable_shape(o,r,o.b2,o.d,o.carrier_exponent);
    if(!portable_runtime_bounds(o,shape))return std::nullopt;
    o.b2=shape.b2;
    resolve_groot_subtree(o,r);
    shape.groot_subtree=o.selected_groot_subtree==1;
    std::string plan;
    if(!portable_admit(o,r,shape,plan))return std::nullopt;
    const auto memory=curve_memory_record(plan);
    const auto required=u64(plan_scalar(memory,"required_free_bytes"),"curve memory requirement");
    const auto peak=u64(plan_scalar(memory,"peak_bytes"),"curve memory peak");
    const auto headroom=std::max(uint64_t(256)<<20,peak/8);
    if(!required || required>UINT64_MAX-headroom)return std::nullopt;
    auto reservation=required+headroom;
    if(shape.carrier && o.ntt_two_axis) {
        // Giant-tree and fold workspaces can coexist. Each concurrent worker
        // needs room for its optional CUDA allocations in addition to the
        // regular route reservations.
        for(const char* key:{"NTT_S4_FOLD_TWO_AXIS_MIB","NTT_S4_TWO_AXIS_MIB"}) {
            const char* value=std::getenv(key);
            if(!value)continue;
            const auto mib=ecm_stage2::cost::integer(value);
            if(mib>((UINT64_MAX-reservation)>>20))return std::nullopt;
            reservation+=mib<<20;
        }
    }
    const auto baby=u64(plan_scalar(memory,"baby_headroom_bytes"),"pre-F-tree memory requirement");
    const auto initial=u64(plan_scalar(memory,"initial_peak_bytes"),"initial memory peak");
    const auto preparation=std::max(baby,initial);
    if(preparation>UINT64_MAX-parallel_memory_margin)return std::nullopt;
    auto condition=portable_condition(o);
    const auto device=pt::text(condition,"uuid_hex");
    std::ostringstream key;
    key<<"stage2-parallel-v1 "<<r.edwards<<' '<<r.n<<' '<<o.factor_only<<' '<<o.factorize_hits<<' '
       <<o.debug_log<<' '<<o.ntt_counts<<' '<<o.log_level<<' '<<o.gui_events<<' '
       <<o.save.empty()<<' '<<writes_log<<'\n';
    if(queue_pipeline_level(shape.arithmetic_bits,1,o.factor_only)) {
        key<<(queue_pipeline_level(shape.arithmetic_bits,2,o.factor_only)?"host_pipeline\n":"host_pipeline_serial\n");
        if(o.factor_only && shape.chain_block==64 && !shape.tail_balance && early_gpu_handoff_requested())
            key<<"early_gpu_handoff\n";
    }
    if(stage2_schedule::whole_giant_loop_requested())key<<"whole_giant_loop\n";
    for(const auto field:shape.key())key<<field<<' ';
    o.b2=shape.b2;o.d=shape.d;o.has_d=true;o.auto_b2=false;o.auto_carrier=false;
    o.carrier_exponent=shape.carrier;o.has_carrier=true;o.inferred_carrier=0;
    o.groot_layout=int(shape.groot_balanced);o.giant_chain=std::to_string(shape.chain_block);
    o.baby_backend=ecm_stage2::point_backend_name(shape.baby_coop);
    o.giant_backend=ecm_stage2::point_backend_name(shape.giant_coop);
    o.seed_backend=ecm_stage2::point_backend_name(shape.seed_coop);
    o.reduce_backend=ecm_stage2::point_backend_name(shape.reduce_coop);
    if(shape.reduce_coop){o.reduce_threads=shape.reduce_threads;o.reduce_kernel=shape.reduce_kernel;}
    o.fixed_queue_route=true;o.b2_round_chain=false;o.tune_runtime=false;
    o.runtime_prepare_cache=false;o.runtime_prepare_hints.clear();o.runtime_route_hints.clear();
    o.queue_workspace_lease=o.parallel_workspace==2?2:0;
    return ParallelRoute{std::move(o),shape,std::move(condition),key.str(),device,
        reservation,preparation+parallel_memory_margin};
}
#endif

std::optional<ParallelRoute> prepare_parallel_route(Options o,const Record &r,bool writes_log,const char *&rejection) {
    rejection="single_curve_plan_rejected";
#ifdef ECM_STAGE2_OPENCL
    (void)o;(void)r;(void)writes_log;return std::nullopt;
#else
    if(!o.b2 || o.relocation)return std::nullopt;
    const auto requested_b2=o.b2;
    const bool fixed_d=o.has_d && o.d;
    if(o.parallel==ParallelMode::paired)o.tune_runtime=false;
    configure_weighted_ntt(o);
    configure_two_axis_ntt(o);
    configure_short_ntt_batches(o);
    const auto selection=select_tuned(o,r);
    const bool measured=selection.find("\"source\":")!=selection.npos && plan_scalar(selection,"source")=="\"measured\"";
    if(o.tune_runtime) {
        const auto mature=std::min(o.runtime_samples,std::max<uint64_t>(3,o.tune_min_repeats));
        if(!measured || o.runtime_probe){rejection="runtime_route_unsettled";return std::nullopt;}
        if(selection.find("\"runtime_samples\":")==selection.npos ||
           u64(plan_scalar(selection,"runtime_samples"),"runtime samples")<mature){
            rejection="single_curve_samples_insufficient";return std::nullopt;
        }
    }
    if(o.parallel==ParallelMode::automatic && !o.tune_runtime && !fixed_d && !measured){
        rejection="single_curve_route_unmeasured";return std::nullopt;
    }
    auto route=admit_parallel_route(std::move(o),r,writes_log);
    if(route && route->shape.b2>=requested_b2)return route;
    return std::nullopt;
#endif
}

std::vector<ParallelRoute> prepare_parallel_alternatives(const ParallelRoute &primary,const Record &r,
                                                        bool writes_log,bool explore_layout,uint64_t free,
                                                        uint64_t requested_b2,bool round_bounds) {
    std::vector<ParallelRoute> routes;
#ifdef ECM_STAGE2_OPENCL
    (void)primary;(void)r;(void)writes_log;(void)explore_layout;(void)free;(void)requested_b2;(void)round_bounds;
#else
    if(free<=parallel_memory_margin)return routes;
    const auto limit=(free-parallel_memory_margin)/2;
    const auto p=ecm_stage2::d_catalog::degree(primary.shape.d);
    const auto original_layout=primary.shape.groot_balanced;
    const auto &options=primary.options;
    const auto profile=portable_read(options.tune_profile);
    pt::Estimator model(profile,primary.condition,pt::Ignore{},portable_query,true,options.tune_min_repeats);
    pt::WidthPredictor predictor(model);
    struct Candidate {ParallelRoute route;double rank;};
    std::vector<Candidate> ranked;
    std::set<std::pair<uint64_t,bool>> tried{{primary.shape.d,original_layout}};
    auto candidate=[&](uint64_t d,bool layout) {
        if(!tried.emplace(d,layout).second)return;
        auto o=options;o.d=d;o.groot_layout=int(layout);o.b2=requested_b2;o.b2_round_chain=round_bounds;
        auto route=admit_parallel_route(std::move(o),r,writes_log);
        if(!route || route->shape.b2<requested_b2 || route->reservation>limit)return;
        const auto measured=model.runtime_statistics(route->shape);
        pt::WidthEstimate estimate;
        const double rank=measured.count>=options.tune_min_repeats?measured.comparison_seconds():
            predictor.predict(route->shape,estimate)?estimate.rank:std::numeric_limits<double>::infinity();
        ranked.push_back({std::move(*route),rank});
    };
    if(explore_layout)candidate(primary.shape.d,!original_layout);
    // Reuse timed geometries from this device first. The recorded memory
    // requirement only filters; current native admission still decides.
    std::map<std::pair<uint64_t,bool>,double> measured;
    for(const auto &row:profile.samples){
        if(!pt::measured(row)||!profile.accepts(row,primary.condition,pt::Ignore{}))continue;
        const auto shape=model.shape(row);
        if(shape.arithmetic_bits!=primary.shape.arithmetic_bits || shape.carrier!=primary.shape.carrier ||
           shape.b2<requested_b2 || !shape.same_point_backend(primary.shape) ||
           !shape.same_reduce_backend(primary.shape) || shape.chain_block!=primary.shape.chain_block ||
           (!explore_layout&&shape.groot_balanced!=original_layout) ||
           pt::optional_uint(row,"required_free_bytes")>limit)continue;
        const auto key=std::make_pair(shape.d,shape.groot_balanced);
        const double seconds=et::real(row,"mean_seconds")+pt::optional_real(row,"point_check_seconds");
        const auto [it,inserted]=measured.emplace(key,seconds);
        if(!inserted)it->second=std::min(it->second,seconds);
    }
    std::vector<std::pair<double,std::pair<uint64_t,bool>>> timed;
    for(const auto &entry:measured)timed.emplace_back(entry.second,entry.first);
    std::sort(timed.begin(),timed.end());
    for(size_t i=0;i<std::min<size_t>(12,timed.size());++i)candidate(timed[i].second.first,timed[i].second.second);
    // Also span smaller memory/NTT steps where no timings exist.
    for(const uint64_t ratio:{87,72,58,43,30,20}) {
        const auto ceiling=p*ratio/100;
        ecm_stage2::d_catalog::Entry best{};
        for(const auto &entry:ecm_stage2::d_catalog::entries()) {
            if(entry.d>=primary.shape.d || entry.p>ceiling)continue;
            if(std::tie(entry.p,entry.d)>std::tie(best.p,best.d))best=entry;
        }
        if(!best.d)continue;
        candidate(best.d,original_layout);
        if(explore_layout)candidate(best.d,!original_layout);
    }
    std::stable_sort(ranked.begin(),ranked.end(),[](const auto &a,const auto &b){return a.rank<b.rank;});
    for(size_t i=0;i<std::min<size_t>(3,ranked.size());++i)routes.push_back(std::move(ranked[i].route));
#endif
    return routes;
}

std::optional<uint64_t> parallel_free_memory(int device) {
    const auto memory=portable_memory_snapshot(device);
    if(!memory.valid())return std::nullopt;
#ifndef ECM_STAGE2_OPENCL
    // Queue workers have independent CUDA contexts. Also check device-wide
    // free memory when the NVIDIA driver exposes it.
    struct NvmlMemory {unsigned long long total,free,used;};
    struct Nvml {
        HMODULE module=LoadLibraryExW(L"nvml.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
        int (*shutdown)()=nullptr;
        int (*by_pci)(const char*,void**)=nullptr;
        int (*memory_info)(void*,NvmlMemory*)=nullptr;
        Nvml(){
            if(!module)return;
            const auto init=reinterpret_cast<int(*)()>(GetProcAddress(module,"nvmlInit_v2"));
            const auto close=reinterpret_cast<int(*)()>(GetProcAddress(module,"nvmlShutdown"));
            if(!init || !close || init()!=0)return;
            shutdown=close;
            by_pci=reinterpret_cast<decltype(by_pci)>(GetProcAddress(module,"nvmlDeviceGetHandleByPciBusId_v2"));
            memory_info=reinterpret_cast<decltype(memory_info)>(GetProcAddress(module,"nvmlDeviceGetMemoryInfo"));
        }
        ~Nvml(){if(shutdown)shutdown();if(module)FreeLibrary(module);}
    };
    static const Nvml nvml;
    char pci_bus[32]{};
    void *adapter=nullptr;
    NvmlMemory reported{};
    if(nvml.by_pci && nvml.memory_info &&
       cudaDeviceGetPCIBusId(pci_bus,sizeof(pci_bus),device)==cudaSuccess &&
       nvml.by_pci(pci_bus,&adapter)==0 && nvml.memory_info(adapter,&reported)==0 && reported.total)
        return std::min(memory.free,uint64_t(reported.free));
#endif
    return memory.free;
}

static std::string legacy_parallel_scope(const ParallelRoute &route) {
    if(!route.options.queue_workspace_lease)return ecm_stage2::sha256_text(route.scope_key);
    const auto shape=route.scope_key.rfind('\n')+1;
    return ecm_stage2::sha256_text(route.scope_key.substr(0,shape)+"workspace_lease 3\n"+
        route.scope_key.substr(shape));
}

static std::string parallel_scope(const ParallelRoute& route) {
    // Keep the workload, queue pipeline and lease. Logging flags and raw
    // workspace limits influence neither arithmetic nor admitted slice counts.
    std::istringstream input(route.scope_key);
    std::string tag,curve,modulus,factor,hits;
    if (!(input>>tag>>curve>>modulus>>factor>>hits)) return legacy_parallel_scope(route);
    const auto& shape=route.shape;
    et::Fields row={{"d",std::to_string(shape.d)},{"b2",std::to_string(shape.b2)},
        {"b2_min",std::to_string(shape.b2_min)},{"arithmetic_bits",std::to_string(shape.arithmetic_bits)},
        {"groot_balanced",shape.groot_balanced?"1":"0"}};
    const auto chunks=pt::slice_plan?pt::slice_plan(row,route.condition):"unknown";
    if (chunks=="unknown") return legacy_parallel_scope(route);
    const auto first=route.scope_key.find('\n'),last=route.scope_key.rfind('\n');
    if(first==std::string::npos)return legacy_parallel_scope(route);
    auto plan=shape;
    plan.batch_bytes=plan.chunk_max=plan.short_batch_hash=0;
    plan.buffers=0; plan.physical=plan.short_batch_tune=false;
    std::ostringstream key;
    key<<"stage2-parallel-v2 "<<curve<<' '<<modulus<<' '<<factor<<' '<<hits<<' '
       <<route.options.queue_workspace_lease<<route.scope_key.substr(first,last-first+1);
    for(auto field:plan.key())key<<field<<' ';
    key<<chunks;
    return ecm_stage2::sha256_text(key.str());
}

ParallelEvidence read_parallel_evidence(const ParallelRoute &route,unsigned mask,uint64_t preferred_curves) {
    if(route.options.tune_profile.empty())return {preferred_curves};
    const auto profile=portable_read(route.options.tune_profile);
    const auto scope=parallel_scope(route),legacy=legacy_parallel_scope(route);
    std::map<uint64_t,ParallelEvidence> windows;
    for(const auto &row:profile.parallel) {
        if((pt::text(row,"scope")!=scope && pt::text(row,"scope")!=legacy) || !profile.accepts(row,route.condition,pt::Ignore{},true))
            continue;
        const auto size=et::uint(row,"curves");
        if(size!=preferred_curves)continue;
        auto &w=windows[size];w.curves=size;
        if(et::uint(row,"workers")==1) {
            w.serial_wall=et::real(row,"mean_wall_seconds");
            w.serial_middle=et::real(row,"mean_middle_seconds");
        } else if(et::uint(row,"phase_mask")==mask) {
            w.paired_wall=et::real(row,"mean_wall_seconds");
            w.paired_middle=et::real(row,"mean_middle_seconds");
        }
    }
    for(auto i=windows.rbegin();i!=windows.rend();++i)
        if(i->second.serial_middle && i->second.paired_middle)return i->second;
    const auto preferred=windows.find(preferred_curves);
    return preferred!=windows.end()?preferred->second:ParallelEvidence{preferred_curves};
}

void record_parallel_window(const ParallelRoute &route,unsigned mask,unsigned workers,
                            uint64_t curves,double wall,double middle,uint64_t required_free) {
    if(route.options.tune_profile.empty())return;
    const fs::path destination=fs::path(route.options.tune_profile);
    ecm_io::TuneFileWriter writer(destination);
    auto profile=portable_snapshot(destination,writer.read());
    const auto &s=route.shape;
    et::Fields row={{"condition",std::to_string(profile.condition(route.condition))},{"scope",pt::quoted(parallel_scope(route))},
        {"target_bits",std::to_string(s.target_bits)},{"b1",std::to_string(s.b1)},{"b2",std::to_string(s.b2)},
        {"d",std::to_string(s.d)},{"carrier_exponent",std::to_string(s.carrier)},
        {"phase_mask",std::to_string(mask)},{"workers",std::to_string(workers)},{"curves",std::to_string(curves)},
        {"required_free_bytes",std::to_string(required_free)},
        {"repeats","1"},{"mean_wall_seconds",pt::numeric(wall)},{"mean_middle_seconds",pt::numeric(middle)},
        {"middle_stddev_seconds","0"}};
    pt::stamp_provenance(row);
    profile.update_parallel(std::move(row),true);
    portable_publish(writer,profile,destination);
}

struct PortableInput {fs::path save;Record record;std::string kind;};
void merge_portable_tune(const Options &o,const fs::path &destination) {
    if(o.tune_merge.size()>64 || !o.tune_save.empty() || !o.tune_worktodo.empty() || o.tune_carrier || !o.tune_ds.empty() ||
       !o.tune_b2s.empty() || !o.tune_exponents.empty())throw std::runtime_error("merge accepts at most 64 profiles and no curve grid");
    ecm_io::TuneFileWriter writer(destination);
    auto combined=portable_snapshot(destination,writer.read());
    auto merge_ntt=[&](const pt::Profile &source) {
        for(auto s:source.ntt){s["condition"]=std::to_string(combined.condition(source.conditions.at(et::uint(s,"condition"))));combined.update_ntt(std::move(s),false);}
        for(auto s:source.stage1_probes){s["condition"]=std::to_string(combined.condition(source.conditions.at(et::uint(s,"condition"))));combined.update_stage1_probe(std::move(s));}
        for(auto s:source.stage1_ntt){s["condition"]=std::to_string(combined.condition(source.conditions.at(et::uint(s,"condition"))));combined.update_stage1_ntt(std::move(s));}
        for(auto s:source.edwards_prpll){s["condition"]=std::to_string(combined.condition(source.conditions.at(et::uint(s,"condition"))));combined.update_edwards_prpll(std::move(s));}
        for(auto s:source.pm1_stage1){s["condition"]=std::to_string(combined.condition(source.conditions.at(et::uint(s,"condition"))));combined.update_pm1(std::move(s));}
    };
    for(const auto &path:o.tune_merge) {
        const auto source=portable_import(absolute_from(fs::current_path(),path));
        for(auto s:source.samples){s["condition"]=std::to_string(combined.condition(source.conditions.at(et::uint(s,"condition"))));combined.update(std::move(s),o.runtime_samples,false);}
        for(auto s:source.parallel){s["condition"]=std::to_string(combined.condition(source.conditions.at(et::uint(s,"condition"))));combined.update_parallel(std::move(s),false);}
        merge_ntt(source);
    }
    for(const auto &path:o.tune_ntt_profiles)merge_ntt(portable_import(absolute_from(fs::current_path(),path)));
    portable_publish(writer,combined,destination);
    std::cout<<"ecm_tune_merge_complete: summaries="<<combined.samples.size()<<" ntt="<<combined.ntt.size()
        <<" profile="<<destination.string()<<std::endl;
}
PortableInput portable_input(unsigned bits,const fs::path &evidence,bool mersenne=false) {
    if(bits<5 || bits>16384)throw std::runtime_error("portable benchmark width must be 5..16384");
    Big n;mpz_set_ui(n.z,1);
    if(mersenne){
        mpz_mul_2exp(n.z,n.z,bits);mpz_sub_ui(n.z,n.z,1);
        // Arithmetic-band fixture only; never used to rewrite production factors.
        // Drop factors inherited from proper exponent divisors. For power-of-two
        // bands this removes earlier Fermat factors which would always be hits.
        Big inherited,common;
        auto strip_exponent=[&](unsigned exponent) {
            mpz_set_ui(inherited.z,1);mpz_mul_2exp(inherited.z,inherited.z,exponent);mpz_sub_ui(inherited.z,inherited.z,1);
            for(;;) {mpz_gcd(common.z,n.z,inherited.z);if(mpz_cmp_ui(common.z,1)<=0)break;mpz_divexact(n.z,n.z,common.z);}
        };
        unsigned rest=bits;
        for(unsigned prime=2;prime<=rest/prime;++prime)if(rest%prime==0) {
            while(rest%prime==0)rest/=prime;strip_exponent(bits/prime);
        }
        if(rest>1)strip_exponent(bits/rest);
        for(unsigned divisor=3;divisor<=10000;divisor+=2)
            while(mpz_divisible_ui_p(n.z,divisor))mpz_divexact_ui(n.z,n.z,divisor);
    }
    else {mpz_mul_2exp(n.z,n.z,bits-1);mpz_add_ui(n.z,n.z,bits<16?1:12345);mpz_nextprime(n.z,n.z);}
    if((!mersenne && mpz_sizeinbase(n.z,2)!=bits) || mpz_cmp_ui(n.z,3)<=0)
        throw std::runtime_error("benchmark construction has no usable modulus at requested width");
    const auto hex=number(n.z);
    std::string x;
    try {x=et::benchmark_point(hex);}
    catch(const std::runtime_error &error) {throw TaskInputError(error.what());}
    const auto save=evidence/((mersenne?"m":"p")+std::to_string(bits)+".save");
    append(save,"METHOD=ECM; PARAM=0; SIGMA=26; B1=20; N=0x"+hex+"; X=0x"+x+"; Z=1;");
    return {save,records(save,0,1).at(0),mersenne?"mersenne_small_factor_stripped_band":"probable_prime_gmp_nextprime"};
}
bool portable_layouts_complete(pt::Estimator &model,pt::Shape shape,unsigned repeats,bool pair,bool auto_baby=false,bool auto_giant=false,bool auto_seed=false,bool auto_reduce=false,unsigned reduce_threads=128,unsigned reduce_kernel=0,bool auto_subtree=false) {
    if(auto_reduce)pt::set_reduce_backend(shape,0);
    if(auto_seed)shape.seed_coop=0;
    if(auto_giant)shape.giant_coop=0;
    if(auto_baby && ecm_stage2::cooperative_point_width(shape.arithmetic_bits) && ecm_stage2::d_catalog::degree(shape.d)>=512) {
        auto trial=shape;trial.baby_coop=32;portable_point_backends(trial);
        if(trial.baby_coop==32) {
            const auto choice=pt::qualified_baby_backend(model,shape,repeats);
            if(!choice.available)return false;
            shape.baby_coop=choice.mode;
        }
    }
    if(auto_giant && pt::giant_backend_bucket(shape)) {
        const auto choice=pt::qualified_giant_backend(model,shape,repeats);
        if(!choice.available || !pt::qualified_giant_backend(model,shape,repeats,16).available ||
           !pt::qualified_giant_backend(model,shape,repeats,32).available)return false;
        shape.giant_coop=choice.mode;
    }
    if(auto_seed && pt::giant_backend_bucket(shape)) {
        const auto choice=pt::qualified_seed_backend(model,shape,repeats);
        if(!choice.available)return false;
        shape.seed_coop=choice.mode;
    }
    if(auto_reduce && ecm_stage2::cooperative_reduce_width(shape.arithmetic_bits,shape.mersenne)) {
        for(unsigned k=1;k<=2;++k) {
            if(reduce_kernel && k!=reduce_kernel)continue;
            if(!pt::qualified_reduce_backend(model,shape,repeats,reduce_threads,k).available)return false;
        }
        const auto choice=pt::qualified_reduce_backend(model,shape,repeats,reduce_threads,reduce_kernel);
        if(!choice.available)return false;
        pt::set_reduce_backend(shape,choice.mode,choice.threads,choice.kernel);
    }
    const auto observed=[&](const pt::Shape &s){const auto row=model.observed(s);return row && et::uint(*row,"repeats")>=repeats;};
    const auto complete=[&](pt::Shape s) {
        if(!observed(s))return false;
        if(!auto_subtree || !ecm_stage2::groot_subtree_supported(s.arithmetic_bits,s.mersenne))return true;
        s.groot_subtree=true;return observed(s);
    };
    if(!complete(shape))return false;
    const bool legacy=ecm_stage2::legacy_groot_layout((shape.arithmetic_bits+63)/64,shape.giant_points(),ecm_stage2::d_catalog::degree(shape.d));
    if(!pair || legacy==shape.groot_balanced)return true;
    auto baseline=shape;baseline.groot_balanced=legacy;return complete(baseline);
}
bool portable_measure(Options &requested,const TaskDefaults &settings,const PortableInput &input,uint64_t b2,uint64_t d,unsigned carrier,
    unsigned repeats,pt::Budget &budget,const fs::path &evidence,pt::Calibration &updates,ecm_stage2::Word condition,
    bool skip_verified_factor=false,unsigned *completed_repeats=nullptr,et::Fields *completed_sample=nullptr) {
    auto &profile=updates.profile;
    if(completed_repeats)*completed_repeats=0;
    if(completed_sample)completed_sample->clear();
    if(budget.expired() || stop_requests)return false;
    Options o=requested;
    // Full-engine calibration remains independent of a mutable NTT tune file.
    // Store that legacy policy in its actual condition, never label it as tuned.
    o.short_batch_tune=false;configure_short_ntt_batches(o);
    condition=profile.condition(portable_condition(o));
    const auto subtree_shape=portable_shape(o,input.record,b2,d,carrier);
    if(o.groot_subtree_mode(subtree_shape.target_bits)<0 &&
       ecm_stage2::groot_subtree_supported(subtree_shape.arithmetic_bits,subtree_shape.mersenne)) {
        Options original=o,subtree=o;original.selected_groot_subtree=0;subtree.selected_groot_subtree=1;
        unsigned original_n=0,subtree_n=0;et::Fields original_sample,subtree_sample;
        const bool first=portable_measure(original,settings,input,b2,d,carrier,repeats,budget,evidence,updates,condition,
            skip_verified_factor,&original_n,&original_sample);
        const bool second=original_n>=repeats && portable_measure(subtree,settings,input,b2,d,carrier,repeats,budget,evidence,updates,condition,
            skip_verified_factor,&subtree_n,&subtree_sample);
        const bool use_subtree=subtree_n>=repeats && et::real(subtree_sample,"mean_seconds")<et::real(original_sample,"mean_seconds");
        if(completed_repeats)*completed_repeats=use_subtree?subtree_n:original_n;
        if(completed_sample)*completed_sample=use_subtree?subtree_sample:original_sample;
        return first || second;
    }
    if(o.reduce_backend=="auto") {
        auto reference=portable_shape(o,input.record,b2,d,carrier);pt::set_reduce_backend(reference,0);
        if(o.seed_backend=="auto")reference.seed_coop=0;
        if(o.giant_backend=="auto")reference.giant_coop=0;
        if(o.baby_backend=="auto")reference.baby_coop=0;
        pt::Estimator known(profile,profile.conditions.at(condition),pt::Ignore::parse(o.tune_ignore),portable_query,true,repeats);
        bool ready=true;
        if(o.baby_backend=="auto" && ecm_stage2::d_catalog::degree(d)>=512 && ecm_stage2::cooperative_point_width(reference.arithmetic_bits)) {
            const auto c=pt::qualified_baby_backend(known,reference,repeats);ready=c.available;if(ready)reference.baby_coop=c.mode;
        }
        if(ready && o.giant_backend=="auto" && pt::giant_backend_bucket(reference)) {
            const auto c=pt::qualified_giant_backend(known,reference,repeats);ready=c.available;if(ready)reference.giant_coop=c.mode;
        }
        if(ready && o.seed_backend=="auto" && pt::giant_backend_bucket(reference)) {
            const auto c=pt::qualified_seed_backend(known,reference,repeats);ready=c.available;if(ready)reference.seed_coop=c.mode;
        }
        auto bind=[&](Options &dst,const pt::Shape &s) {
            dst.selected_baby_coop=s.baby_coop;dst.baby_backend=ecm_stage2::point_backend_name(s.baby_coop);
            dst.selected_giant_coop=s.giant_coop;dst.giant_backend=ecm_stage2::point_backend_name(s.giant_coop);
            dst.selected_seed_coop=s.seed_coop;dst.seed_backend=ecm_stage2::point_backend_name(s.seed_coop);
            dst.selected_reduce_coop=s.reduce_coop;dst.selected_reduce_threads=s.reduce_threads;dst.selected_reduce_kernel=s.reduce_kernel;
            dst.reduce_backend=ecm_stage2::point_backend_name(s.reduce_coop);
        };
        bool paired=ready;
        if(ecm_stage2::cooperative_reduce_width(reference.arithmetic_bits,reference.mersenne))for(unsigned k=1;k<=2;++k)
            if(!o.reduce_kernel || k==o.reduce_kernel)paired&=pt::qualified_reduce_backend(known,reference,repeats,o.reduce_threads,k).available;
        if(paired) {
            const auto c=pt::qualified_reduce_backend(known,reference,repeats,o.reduce_threads,o.reduce_kernel);
            pt::set_reduce_backend(reference,c.available?c.mode:0,c.threads,c.kernel);bind(o,reference);
            requested.selected_baby_coop=o.selected_baby_coop;requested.selected_giant_coop=o.selected_giant_coop;requested.selected_seed_coop=o.selected_seed_coop;
            requested.selected_reduce_coop=o.selected_reduce_coop;requested.selected_reduce_threads=o.selected_reduce_threads;requested.selected_reduce_kernel=o.selected_reduce_kernel;
        } else {
            Options baseline=o;baseline.reduce_backend="scalar";baseline.selected_reduce_coop=baseline.selected_reduce_threads=baseline.selected_reduce_kernel=0;
            unsigned count=0;et::Fields best;
            bool changed=portable_measure(baseline,settings,input,b2,d,carrier,repeats,budget,evidence,updates,condition,skip_verified_factor,&count,&best);
            if(count>=repeats && ecm_stage2::cooperative_reduce_width(reference.arithmetic_bits,reference.mersenne))for(unsigned k=1;k<=2;++k) {
                if(o.reduce_kernel && k!=o.reduce_kernel)continue;
                Options trial=baseline;auto s=known.shape(best);pt::set_reduce_backend(s,32,o.reduce_threads,k);bind(trial,s);
                unsigned n=0;et::Fields row;
                changed=portable_measure(trial,settings,input,b2,d,carrier,repeats,budget,evidence,updates,condition,skip_verified_factor,&n,&row) || changed;
                if(n>=repeats && et::real(row,"mean_seconds")+pt::optional_real(row,"point_check_seconds")<et::real(best,"mean_seconds")+pt::optional_real(best,"point_check_seconds")){best=row;count=n;}
            }
            if(!best.empty()) {
                const auto s=known.shape(best);requested.selected_baby_coop=s.baby_coop;requested.selected_giant_coop=s.giant_coop;requested.selected_seed_coop=s.seed_coop;
                requested.selected_reduce_coop=s.reduce_coop;requested.selected_reduce_threads=s.reduce_threads;requested.selected_reduce_kernel=s.reduce_kernel;
                if(completed_repeats)*completed_repeats=count;if(completed_sample)*completed_sample=best;
            }
            return changed;
        }
    }
    if(o.seed_backend=="auto") {
        auto reference=portable_shape(o,input.record,b2,d,carrier);reference.seed_coop=0;
        if(o.giant_backend=="auto")reference.giant_coop=0;
        if(o.baby_backend=="auto")reference.baby_coop=0;
        pt::Estimator known(profile,profile.conditions.at(condition),pt::Ignore::parse(o.tune_ignore),portable_query,true,repeats);
        bool ready=true;
        if(o.baby_backend=="auto" && ecm_stage2::d_catalog::degree(d)>=512 && ecm_stage2::cooperative_point_width(reference.arithmetic_bits)) {
            const auto choice=pt::qualified_baby_backend(known,reference,repeats);ready=choice.available;
            if(ready)reference.baby_coop=choice.mode;
        }
        if(ready && o.giant_backend=="auto" && pt::giant_backend_bucket(reference)) {
            const auto choice=pt::qualified_giant_backend(known,reference,repeats);ready=choice.available;
            if(ready)reference.giant_coop=choice.mode;
        }
        const auto choice=ready?pt::qualified_seed_backend(known,reference,repeats):pt::PointBackendChoice{};
        if(choice.available) {
            requested.selected_baby_coop=o.selected_baby_coop=reference.baby_coop;
            requested.selected_giant_coop=o.selected_giant_coop=reference.giant_coop;
            requested.selected_seed_coop=o.selected_seed_coop=choice.mode;
            o.seed_backend=ecm_stage2::point_backend_name(choice.mode);
            o.baby_backend=ecm_stage2::point_backend_name(reference.baby_coop);
            o.giant_backend=ecm_stage2::point_backend_name(reference.giant_coop);
        } else {
            Options scalar=o;scalar.seed_backend="scalar";scalar.selected_seed_coop=0;
            unsigned count=0;et::Fields best;
            bool changed=portable_measure(scalar,settings,input,b2,d,carrier,repeats,budget,evidence,updates,condition,
                skip_verified_factor,&count,&best);
            if(count>=repeats && pt::giant_backend_bucket(reference)) {
                Options trial=scalar;trial.seed_backend="coop32";trial.selected_seed_coop=32;
                trial.selected_baby_coop=unsigned(et::uint(best,"baby_coop"));trial.baby_backend=ecm_stage2::point_backend_name(trial.selected_baby_coop);
                trial.selected_giant_coop=unsigned(et::uint(best,"giant_coop"));trial.giant_backend=ecm_stage2::point_backend_name(trial.selected_giant_coop);
                unsigned n=0;et::Fields row;
                changed=portable_measure(trial,settings,input,b2,d,carrier,repeats,budget,evidence,updates,condition,
                    skip_verified_factor,&n,&row) || changed;
                if(n>=repeats && et::real(row,"mean_seconds")+pt::optional_real(row,"point_check_seconds")<
                    et::real(best,"mean_seconds")+pt::optional_real(best,"point_check_seconds")){best=row;count=n;}
            }
            if(!best.empty()) {
                requested.selected_baby_coop=unsigned(et::uint(best,"baby_coop"));
                requested.selected_giant_coop=unsigned(et::uint(best,"giant_coop"));
                requested.selected_seed_coop=unsigned(et::uint(best,"seed_coop"));
                if(completed_repeats)*completed_repeats=count;
                if(completed_sample)*completed_sample=best;
            }
            return changed;
        }
    }
    if(o.giant_backend=="auto") {
        auto reference=portable_shape(o,input.record,b2,d,carrier);reference.giant_coop=0;std::string admitted;
        if(!portable_admit(o,input.record,reference,admitted))return false;
        if(pt::giant_backend_bucket(reference)) {
            pt::Estimator known(profile,profile.conditions.at(condition),pt::Ignore::parse(o.tune_ignore),portable_query,true,repeats);
            bool baby_ready=true;
            if(o.baby_backend=="auto") {
                auto trial=reference;trial.baby_coop=32;portable_point_backends(trial);
                if(trial.baby_coop==32 && ecm_stage2::d_catalog::degree(d)>=512) {
                    const auto baby=pt::qualified_baby_backend(known,reference,repeats);
                    baby_ready=baby.available;if(baby_ready)reference.baby_coop=baby.mode;
                } else reference.baby_coop=0;
            }
            const auto choice=baby_ready?pt::qualified_giant_backend(known,reference,repeats):pt::PointBackendChoice{};
            if(choice.available && pt::qualified_giant_backend(known,reference,repeats,16).available &&
               pt::qualified_giant_backend(known,reference,repeats,32).available) {
                requested.selected_baby_coop=o.selected_baby_coop=reference.baby_coop;
                requested.selected_giant_coop=o.selected_giant_coop=choice.mode;
                o.baby_backend=ecm_stage2::point_backend_name(reference.baby_coop);
                o.giant_backend=ecm_stage2::point_backend_name(choice.mode);
            } else {
                // Settle baby once against scalar giant, then try the two giant
                // alternatives with that baby fixed. Neighboring D reuse this
                // paired region instead of repeating a Cartesian grid.
                Options scalar=o;scalar.giant_backend="scalar";scalar.selected_giant_coop=0;
                unsigned count=0;et::Fields best;
                bool changed=portable_measure(scalar,settings,input,b2,d,carrier,repeats,budget,evidence,updates,condition,
                    skip_verified_factor,&count,&best);
                if(count>=repeats)for(auto mode:{32u,16u}) {
                    Options trial=o;trial.baby_backend=ecm_stage2::point_backend_name(unsigned(et::uint(best,"baby_coop")));
                    trial.selected_baby_coop=unsigned(et::uint(best,"baby_coop"));
                    trial.giant_backend=ecm_stage2::point_backend_name(mode);trial.selected_giant_coop=mode;
                    unsigned n=0;et::Fields row;
                    changed=portable_measure(trial,settings,input,b2,d,carrier,repeats,budget,evidence,updates,condition,
                        skip_verified_factor,&n,&row) || changed;
                    if(n>=repeats && et::real(row,"mean_seconds")+pt::optional_real(row,"point_check_seconds")<
                        et::real(best,"mean_seconds")+pt::optional_real(best,"point_check_seconds")){best=row;count=n;}
                }
                if(!best.empty()) {
                    requested.selected_baby_coop=unsigned(et::uint(best,"baby_coop"));
                    requested.selected_giant_coop=unsigned(et::uint(best,"giant_coop"));
                    if(completed_repeats)*completed_repeats=count;
                    if(completed_sample)*completed_sample=best;
                }
                return changed;
            }
        } else {o.giant_backend="scalar";requested.selected_giant_coop=o.selected_giant_coop=0;}
    }
    if(o.baby_backend=="auto") {
        auto reference=portable_shape(o,input.record,b2,d,carrier),trial=reference;
        trial.baby_coop=32;portable_point_backends(trial);
        if(trial.baby_coop==32 && ecm_stage2::d_catalog::degree(d)>=512) {
            pt::Estimator known(profile,profile.conditions.at(condition),pt::Ignore::parse(o.tune_ignore),portable_query,true,repeats);
            const auto choice=pt::qualified_baby_backend(known,reference,repeats);
            if(!choice.available) {
                Options scalar=o,coop=o;scalar.baby_backend="scalar";scalar.selected_baby_coop=0;
                coop.baby_backend="coop32";coop.selected_baby_coop=32;
                unsigned scalar_n=0,coop_n=0;et::Fields scalar_sample,coop_sample;
                const bool first=portable_measure(scalar,settings,input,b2,d,carrier,repeats,budget,evidence,updates,condition,
                    skip_verified_factor,&scalar_n,&scalar_sample);
                const bool second=scalar_n>=repeats && portable_measure(coop,settings,input,b2,d,carrier,repeats,budget,evidence,updates,condition,
                    skip_verified_factor,&coop_n,&coop_sample);
                const bool use_coop=coop_n>=repeats && (!scalar_n ||
                    et::real(coop_sample,"mean_seconds")+pt::optional_real(coop_sample,"point_check_seconds")<
                    et::real(scalar_sample,"mean_seconds")+pt::optional_real(scalar_sample,"point_check_seconds"));
                requested.selected_baby_coop=use_coop?32:0;
                if(completed_repeats)*completed_repeats=use_coop?coop_n:scalar_n;
                if(completed_sample)*completed_sample=use_coop?coop_sample:scalar_sample;
                return first || second;
            }
            requested.selected_baby_coop=o.selected_baby_coop=choice.mode;
            o.baby_backend=ecm_stage2::point_backend_name(choice.mode);
        } else requested.selected_baby_coop=o.selected_baby_coop=0;
    }
    bool paired_changed=false;
    if(o.groot_layout<0) {
        const auto automatic=portable_shape(o,input.record,b2,d,carrier);
        const bool legacy=ecm_stage2::legacy_groot_layout((automatic.arithmetic_bits+63)/64,b2/d+2,ecm_stage2::d_catalog::degree(d));
        if(legacy!=automatic.groot_balanced) {
            auto old_shape=automatic;old_shape.groot_balanced=legacy;
            pt::Estimator known(profile,profile.conditions.at(condition),pt::Ignore::parse(o.tune_ignore),portable_query,true,o.tune_min_repeats);
            const auto old=known.observed(old_shape);
            if(!old || et::uint(*old,"repeats")<repeats) {
                Options baseline=o;baseline.groot_layout=int(legacy);
                paired_changed=portable_measure(baseline,settings,input,b2,d,carrier,repeats,budget,evidence,updates,condition,skip_verified_factor);
            }
        }
        o.groot_layout=int(automatic.groot_balanced);
    }
    auto shape=portable_shape(o,input.record,b2,d,carrier);std::string plan;
    if(!portable_admit(o,input.record,shape,plan))return paired_changed;
    {pt::Estimator known(profile,profile.conditions.at(condition),pt::Ignore::parse(o.tune_ignore),portable_query,true,o.tune_min_repeats);
     if(const auto old=known.observed(shape);old && et::uint(*old,"repeats")>=repeats) {
         if(completed_repeats)*completed_repeats=repeats;
         if(completed_sample)*completed_sample=*old;
         return paired_changed;
     }}
    pt::Estimator before_model(profile,profile.conditions.at(condition),pt::Ignore::parse(o.tune_ignore),portable_query,o.runtime_prepare_cache,o.tune_min_repeats);
    pt::WidthPredictor before_predictor(before_model);pt::WidthEstimate prediction;
    const bool predicted=before_predictor.predict(shape,prediction);
    const std::string stem="measure_"+std::to_string(profile.revision)+"_"+std::to_string(GetTickCount64());
    append(evidence/(stem+".plan.jsonl"),plan);
    std::vector<et::Fields> trials;
    for(unsigned repeat=o.tune_warmup?0:1;repeat<=repeats;++repeat) {
        // Optional warmup consumes the same budget; never start after expiry.
        if(budget.expired() || stop_requests) {if(trials.empty())return paired_changed;break;}
        Options worker=o;worker.tune_child=true;worker.auto_b2=false;worker.factor_only=false;worker.factorize_hits=false;
        worker.gpu_algorithm=EcmStage2GpuAlgorithm::Poly;
        // Calibration times exactly the admitted D/B2. Production rounding is
        // a request policy, not permission to change a calibration's identity.
        worker.b2_round_chain=false;
        worker.carrier_exponent=carrier;worker.has_carrier=true;worker.log_level=stage2_log::quiet;
        worker.selected_groot_subtree=shape.groot_subtree;
        worker.debug_log=false;worker.debug_file.clear();worker.tune_profile.clear();
        const auto base=stem+"_"+std::to_string(repeat);
        const auto result=evidence/(base+".jsonl"),log=evidence/(base+".log");
        const int code=child_run(worker,input.save,input.record,b2,d,o.device,result,log,o.batch,settings);
        if(code==3 && skip_verified_factor) {
            std::ifstream receipt(result);std::string row,extra;
            if(!std::getline(receipt,row) || std::getline(receipt,extra))throw std::runtime_error("invalid factor calibration receipt");
            const auto f=et::fields(row);
            if(et::required(f,"status")!="\"verified_factor_not_timing_sample\"" || !et::uint(f,"clean") ||
                et::uint(f,"bad") || !et::uint(f,"selftest_cases") || !et::uint(f,"checked"))
                throw std::runtime_error("unverified factor calibration receipt");
            std::cout<<"stage2_short_calibration_skip: reason=verified_factor evidence="<<result.string()<<std::endl;
            return paired_changed;
        }
        if(code==3)
            throw std::runtime_error("ECM tune cannot time a factor-producing curve; inspect "+result.string());
        if(code)
            throw std::runtime_error("portable calibration failed arithmetic/curve checks; inspect "+log.string());
        std::ifstream in(result);std::string row,extra;if(!std::getline(in,row) || std::getline(in,extra))throw std::runtime_error("invalid calibration receipt");
        auto f=et::fields(row);if(et::uint(f,"d")!=d || et::uint(f,"giant_points")!=b2/d+2 || et::uint(f,"bad") ||
            !et::uint(f,"clean") || !et::uint(f,"selftest_cases") || !et::uint(f,"checked"))
            throw std::runtime_error("invalid completed calibration shape\nexpected_D="+std::to_string(d)+
                "\nexpected_B2="+std::to_string(b2)+"\nexpected_giant_points="+std::to_string(b2/d+2)+
                "\nactual_D="+std::to_string(et::uint(f,"d"))+"\nactual_giant_points="+std::to_string(et::uint(f,"giant_points"))+
                "\nclean="+std::to_string(et::uint(f,"clean"))+"\nbad="+std::to_string(et::uint(f,"bad"))+
                "\nselftest_cases="+std::to_string(et::uint(f,"selftest_cases"))+"\nchecked="+std::to_string(et::uint(f,"checked"))+
                "\nevidence="+result.string());
        if(pt::optional_uint(f,"point_policy_replayed"))throw std::runtime_error("calibration replayed the original point policy; timing is not eligible");
        if(bool(et::uint(f,"fold_resident"))!=shape.fold || bool(et::uint(f,"frontier_resident"))!=shape.frontier ||
           bool(pt::optional_uint(f,"giant_tail_balance"))!=shape.tail_balance ||
           bool(et::uint(f,"groot_balanced"))!=shape.groot_balanced || bool(et::uint(f,"groot_subtree"))!=shape.groot_subtree || pt::optional_uint(f,"baby_coop")!=shape.baby_coop || pt::optional_uint(f,"giant_coop")!=shape.giant_coop || pt::optional_uint(f,"seed_coop")!=shape.seed_coop || pt::optional_uint(f,"reduce_coop")!=shape.reduce_coop || pt::optional_uint(f,"reduce_threads")!=shape.reduce_threads || pt::optional_uint(f,"reduce_kernel")!=shape.reduce_kernel)
            throw std::runtime_error("calibration execution path differs from planned path; evidence retained");
        f.erase("point_policy_replayed");
        if(repeat)trials.push_back(std::move(f));
        std::cout<<"ecm_tune_progress: N="<<shape.target_bits<<" D="<<d<<" B2="<<b2<<" repeat="<<repeat<<'/'<<repeats
            <<" arithmetic_bits="<<shape.arithmetic_bits<<" kind="<<(shape.mersenne?"mersenne":"generic")
            <<" groot_balanced="<<int(shape.groot_balanced)
            <<" groot_subtree="<<int(shape.groot_subtree)
            <<" budget_left="<<budget.remaining()<<" s"<<std::endl;
    }
    if(trials.empty())return paired_changed;
    auto sample=trials.front();std::vector<double> seconds;
    for(const auto &f:trials)seconds.push_back(et::real(f,"total_seconds"));
    sample.erase("total_seconds");sample["mean_seconds"]=pt::numeric(pt::average(seconds));sample["stddev_seconds"]=pt::numeric(pt::deviation(seconds));
    for(auto &field:sample)if(field.first.size()>8 && field.first.compare(field.first.size()-8,8,"_seconds")==0 && field.first!="mean_seconds" && field.first!="stddev_seconds") {
        std::vector<double> values;for(const auto &f:trials)values.push_back(et::real(f,field.first.c_str()));field.second=pt::numeric(pt::average(values));
    }
    for(const char *key:{"selftest_cases","checked"}) {auto minimum=et::uint(sample,key);for(const auto &f:trials)minimum=std::min(minimum,et::uint(f,key));sample[key]=std::to_string(minimum);}
    sample["condition"]=std::to_string(condition);sample["target_bits"]=std::to_string(shape.target_bits);
    sample["arithmetic_bits"]=std::to_string(shape.arithmetic_bits);sample["carrier_exponent"]=std::to_string(carrier);
    sample["modulus_kind"]=ecm_results::json::quote(shape.mersenne?"mersenne":"generic");sample["benchmark_kind"]=ecm_results::json::quote(input.kind);
    sample["b1"]=std::to_string(input.record.b1);sample["b2"]=std::to_string(b2);sample["repeats"]=std::to_string(trials.size());
    sample["warmup_runs"]=o.tune_warmup?"1":"0";
    pt::stamp_provenance(sample);
    const auto required_free=u64(plan_scalar(curve_memory_record(plan),"required_free_bytes"),"curve memory requirement");
    if(required_free)sample["required_free_bytes"]=std::to_string(required_free);
    sample["source"]="\"measured\"";sample["execution_path"]=ecm_results::json::quote(shape.fold?(shape.frontier?"resident":"host_frontier"):"host_fold_frontier");
    sample["giant_chunk_points"]=std::to_string(shape.giant_chunk);sample["giant_chain_min"]=std::to_string(shape.chain_min);
    sample["giant_force_ladder"]=shape.force_ladder?"1":"0";
    sample["groot_balanced"]=shape.groot_balanced?"1":"0";
    sample["groot_subtree"]=shape.groot_subtree?"1":"0";
    sample["giant_tail_balance"]=shape.tail_balance?"1":"0";sample["giant_chain_block"]=std::to_string(shape.chain_block);
    sample["baby_coop"]=std::to_string(shape.baby_coop);sample["giant_coop"]=std::to_string(shape.giant_coop);
    // The prediction was formed before admitting this new measurement. Store
    // its error as independent holdout evidence, never the training residual.
    if(predicted) {
        portable_prediction_fields(sample,prediction,"before_measurement");
        sample["validation_count"]="1";
        sample["validation_max_relative_error"]=pt::numeric(std::abs(prediction.seconds-pt::average(seconds))/pt::average(seconds));
    }
    if(completed_repeats)*completed_repeats=unsigned(trials.size());
    if(completed_sample)*completed_sample=sample;
    return updates.observe(std::move(sample)) || paired_changed;
}
void portable_ntt(Options o,pt::Calibration &updates,ecm_stage2::Word condition,pt::Budget &budget,const fs::path &evidence,
    const std::vector<std::pair<unsigned,uint64_t>> &grid,unsigned repeats) {
    struct Sink {pt::Calibration &updates;ecm_stage2::Word condition;unsigned repeats;fs::path evidence;bool skipped=false;};
    const auto &profile=updates.profile;
    // The file model gates reused field measurements. Keep the producer's
    // device identity only for local aggregation of newly timed rows.
    condition=updates.profile.condition(pt::convolution_condition(profile.conditions.at(condition)));
    Sink sink{updates,condition,repeats,evidence};
    unsigned reused=0;
    for(auto item:grid) {
        if(budget.expired() || stop_requests)break;
        bool exists=false;for(const auto &s:profile.ntt)if(et::uint(s,"length")==1ull<<item.first &&
            et::uint(s,"condition")== (profile.model_file()?0:condition) &&
            et::uint(s,"batch")==item.second && et::uint(s,"repeats")>=repeats){exists=true;break;}
        if(exists){++reused;continue;}
        sink.skipped=false;
        const auto callback=[](const char *json,void *ctx) {
            auto &sink=*static_cast<Sink*>(ctx);append(sink.evidence/"ntt.jsonl",json);
            auto f=et::fields(json);if(et::required(f,"type")!="\"sample\"")return;
            if(et::required(f,"status")=="\"skipped_memory\""){sink.skipped=true;return;}
            if(et::required(f,"status")!="\"measured\"")return;
            f["repeats"]=std::to_string(sink.repeats);et::validate_ntt_measurement(f);
            const auto times=et::array(et::required(f,"seconds"));
            f["mean_seconds"]=pt::numeric(pt::average(times));f["stddev_seconds"]=pt::numeric(pt::deviation(times));
            f["conv_iter_per_s"]=pt::numeric(et::uint(f,"batch")/pt::average(times));f["batch_iter_per_s"]=pt::numeric(1/pt::average(times));
            pt::stamp_provenance(f);
            f.erase("median_seconds");
            for(auto i=f.begin();i!=f.end();)if(!i->second.empty() && i->second.front()=='[')i=f.erase(i);else ++i;
            f.erase("type");f.erase("device_index");
            f["condition"]=std::to_string(sink.condition);f["source"]="\"measured\"";sink.updates.observe_ntt(std::move(f));
        };
        const uint64_t slices=item.second;
        if(ecm_gpu_stage2_tune_ntt_batches(o.device,item.first,item.first,repeats,
            o.tune_memory_mb*1048576,&slices,1,callback,&sink,o.tune_warmup) && !sink.skipped)
            throw std::runtime_error("NTT calibration failed or shape did not fit; inspect evidence");
    }
    std::cout<<"stage2_ntt_tune: requested="<<grid.size()<<" reused="<<reused
             <<" s4_batch_mib="<<o.batch<<std::endl;
}
void run_portable_ntt(const Options &o,const fs::path &destination) {
    PortableQuiet quiet;
    pt::Calibration updates(portable_read(destination));
    auto &profile=updates.profile;
    const auto condition=profile.condition(portable_condition(o));pt::Budget budget(double(o.tune_budget));
    const auto evidence=fs::current_path()/"data"/"experiments"/
        ("portable_ntt_tune_"+std::to_string(GetCurrentProcessId())+"_"+std::to_string(GetTickCount64()));fs::create_directories(evidence);
    const auto binary=portable_identity(evidence);
    std::vector<std::pair<unsigned,uint64_t>> grid;
    for(unsigned n=o.tune_first;n<=unsigned(o.tune_last);++n)for(auto b:o.tune_slices)grid.push_back({n,b});
    portable_ntt(o,updates,condition,budget,evidence,grid,unsigned(o.tune_repeats));
    updates.metadata("component_unit","\"field_convolution\"");
    updates.metadata("effort_level",std::to_string(o.tune_level));
    if(binary!=ecm_stage2::sha256_file(engine_image()))throw std::runtime_error("NTT calibration binary changed; evidence retained");
    publish_calibration(destination,updates);
    std::cout<<"tune_complete: ntt_summaries="<<profile.ntt.size()<<" elapsed="<<budget.elapsed()<<" s profile="<<destination.string()
        <<" evidence="<<evidence.string()<<std::endl;
}
std::vector<Record> portable_queue_range(const fs::path &worktodo,int worker,const fs::path &save_dir) {
    std::vector<Record> range;std::ifstream in(worktodo);std::string line;int section=1;
    while(std::getline(in,line)) {
        bool header=false;const int next=ecm_worktodo_parse_worker_header(line,&header);
        if(header){section=next;continue;}
        if(section!=worker || trim(line).empty() || trim(line)[0]=='#')continue;
        try {
            const auto fields=queue_fields(line);
            const auto records_in_task=records(absolute_from(save_dir,fields.task.save_name),
                fields.skip,1,stage2_backend::input_max_bits,EdwardsPreparation::ValidateOnly);
            if(!records_in_task.empty() &&
               records_in_task.front().n==queue_modulus(fields.task,&records_in_task.front()))
                range.push_back(records_in_task.front());
        } catch(const std::exception &) {
            // Invalid future tasks are handled by the normal queue consumer.
            // They provide no calibration coverage and are never rewritten here.
        }
    }
    return range;
}
void ensure_portable_calibration(Options &o,const Record &r,const TaskDefaults &settings,const std::vector<Record> &range) {
    Big n,plus;mpz_set_str(n.z,r.n.c_str(),16);mpz_add_ui(plus.z,n.z,1);const unsigned bits=unsigned(mpz_sizeinbase(n.z,2));
    const bool ordinary_kind=mpz_popcount(plus.z)==1;
    const unsigned needed_carrier=o.has_carrier?o.carrier_exponent:(o.auto_carrier && !ordinary_kind?o.inferred_carrier:0);
    if(std::max(bits,needed_carrier)>ecm_stage2::max_calibration_bits)return;
    auto profile=portable_read(o.tune_profile);const auto current=portable_condition(o);const auto ignore=pt::Ignore::parse(o.tune_ignore);
    unsigned low=16385,high=0;double ordinary_distance=100,carrier_distance=100;
    bool components=false,ordinary=false,carrier_covered=!needed_carrier;
    const auto path=portable_shape(o,r,std::min(r.b1,uint64_t(20))+42000,210,0);
    for(const auto &s:profile.samples)if(pt::measured(s) && profile.accepts(s,current,ignore)) {
        if(!ignore.memory && (bool(et::uint(s,"fold_resident"))!=path.fold || bool(et::uint(s,"frontier_resident"))!=path.frontier))continue;
        if((pt::text(s,"modulus_kind")=="mersenne")==ordinary_kind) {
            const auto width=unsigned(et::uint(s,"arithmetic_bits"));
            low=std::min(low,width);high=std::max(high,width);ordinary=true;
            ordinary_distance=std::min(ordinary_distance,std::abs(std::log2(double(bits)/width)));
        }
        if(needed_carrier && pt::text(s,"modulus_kind")=="mersenne")
            carrier_distance=std::min(carrier_distance,std::abs(std::log2(double(needed_carrier)/et::uint(s,"arithmetic_bits"))));
    }
    for(const auto &s:profile.ntt)if(pt::ntt_matches(profile.conditions.at(et::uint(s,"condition")),current,ignore))components=true;
    bool width_covered=(low<=bits && bits<=high) || (o.prediction_policy=="model" && ordinary_distance<=std::log2(1.25));
    if(o.prediction_policy=="model")carrier_covered|=carrier_distance<=std::log2(1.25);
    else for(const auto &sample:profile.samples)if(pt::measured(sample) && et::uint(sample,"carrier_exponent")==needed_carrier &&
            profile.accepts(sample,current,ignore))carrier_covered=true;
    for(const auto &future:range) {
        Big target,next;mpz_set_str(target.z,future.n.c_str(),16);mpz_add_ui(next.z,target.z,1);
        const auto width=mpz_sizeinbase(target.z,2);
        if((mpz_popcount(next.z)==1)==ordinary_kind && low<=width && width<=high)width_covered=true;
    }
    if(width_covered && components && ordinary && carrier_covered)return;
    if(!o.short_calibration)return;
    pt::Calibration updates(std::move(profile));
    const auto condition=updates.profile.condition(current);const auto evidence=fs::current_path()/"data"/"experiments"/
        ("stage2_short_calibration_"+std::to_string(GetCurrentProcessId())+"_"+std::to_string(GetTickCount64()));fs::create_directories(evidence);
    const auto binary=portable_identity(evidence);
    // Device initialization above lies outside the measurement budget.
    pt::Budget budget(double(o.short_budget));std::cout<<"stage2_short_calibration: N="<<bits<<" budget="<<o.short_budget<<" s reason="
        <<(low>high?"no_suitable_profile":!components?"missing_ntt":"outside_calibrated_widths")<<std::endl;
    if(!width_covered || !ordinary || !carrier_covered) {
        // Reuse the validated affine Stage1 point. A fixed sigma=26 curve may
        // be singular or infinity on a composite target whose saved curve is
        // valid; calibration must not make that otherwise valid task fail.
        // Probe small bounds on the same valid curve point. Do not use a
        // production B1 here: giant_points scales with absolute B2, so D=210
        // with B2=production_B1+42000 would defeat the short budget.
        const auto probe_b1=std::min(r.b1,uint64_t(20));
        append(evidence/"target_origin.jsonl","{\"saved_b1\":"+std::to_string(r.b1)+
            ",\"probe_b1\":"+std::to_string(probe_b1)+",\"point_reused\":true}");
        const auto save=evidence/"target.save";
        append(save,"METHOD=ECM; PARAM=0; SIGMA="+std::to_string(r.sigma)+"; B1="+std::to_string(probe_b1)+
            "; N=0x"+r.n+"; X=0x"+r.x+"; Z=1;");
        PortableInput input{save,records(save,0,1).at(0),"validated_saved_point_cost_probe"};
        ecm_stage2::Word calibration_b2=0;
        if(!ecm_stage2::add(probe_b1,42000,calibration_b2))throw std::runtime_error("short calibration B2 overflows");
        if(!ordinary || !width_covered)portable_measure(o,settings,input,calibration_b2,210,0,unsigned(o.tune_min_repeats),budget,evidence,updates,condition,true);
        if(!carrier_covered && !budget.expired())portable_measure(o,settings,input,calibration_b2,210,needed_carrier,unsigned(o.tune_min_repeats),budget,evidence,updates,condition,true);
    }
    portable_ntt(o,updates,condition,budget,evidence,{{16,1},{18,1},{20,1}},2);
    updates.metadata("short_calibration_budget_seconds",std::to_string(o.short_budget));
    if(binary!=ecm_stage2::sha256_file(engine_image()))throw std::runtime_error("short calibration binary changed; evidence retained");
    publish_calibration(fs::path(o.tune_profile),updates);
    std::cout<<"stage2_short_calibration_done: samples="<<updates.profile.samples.size()<<" ntt="<<updates.profile.ntt.size()
        <<" elapsed="<<budget.elapsed()<<" s profile="<<o.tune_profile<<std::endl;
}

struct PortableTuneTarget {
    unsigned bits=0;
    PortableInput input;
    std::vector<uint64_t> bounds;
    unsigned carrier=0;
    bool grid_mersenne=false;
};
PortableInput portable_freeze_input(const PortableInput &input,const fs::path &snapshot,const fs::path &destination) {
    std::error_code error;
    if((fs::equivalent(destination,input.save,error) && !error) ||
       upper(destination.lexically_normal().string())==upper(input.save.lexically_normal().string()))
        throw std::runtime_error("tune-file must differ from every task save");
    append(snapshot, saved_record_line(input.save, input.record.offset, input.record.index, input.record.hash));
    auto record=records(snapshot,0,1).at(0);
    if(record.n!=input.record.n || record.x!=input.record.x || record.b1!=input.record.b1 || record.sigma!=input.record.sigma)
        throw TaskInputError("tune save snapshot differs from selected record");
    return {snapshot,record,input.kind};
}
unsigned portable_task_carrier(const EcmStage2Task &task,const Record &record,bool enabled) {
    if(!enabled || task.k!="1" || task.b!="2" || task.c!="-1" ||
       task.n<2 || task.n>ecm_stage2::max_calibration_bits)return 0;
    ecm_stage2::ModulusContext modulus;std::string error;
    if(!modulus.configure(record.n.c_str(),16,unsigned(task.n),error))
        throw TaskInputError("worktodo carrier: "+error);
    // Full M_p already uses native Mersenne reduction in ordinary mode.
    if(modulus.target_bits()==task.n && !modulus.lifted())return 0;
    return unsigned(task.n);
}
std::vector<PortableTuneTarget> portable_tune_tasks(const Options &o,const TaskDefaults &settings,
    const fs::path &worktodo,const fs::path &save_dir,const std::vector<uint64_t> &fallback_bounds,
    const fs::path &evidence,const fs::path &destination,bool require_tasks) {
    std::ifstream in(worktodo);std::vector<PortableTuneTarget> targets;
    if(!in) {
        if(require_tasks || fs::exists(worktodo))throw std::runtime_error("cannot read tune worktodo: "+worktodo.string());
        return targets;
    }
    std::string line;int section=1;size_t line_number=0,active=0;
    std::set<std::string> seen;
    while(std::getline(in,line)) {
        ++line_number;
        if(line.compare(0,3,"\xef\xbb\xbf")==0)line.erase(0,3);
        bool header=false;const auto next=ecm_worktodo_parse_worker_header(line,&header);
        if(next){section=next;continue;}
        line=trim(line);
        if(header || section!=o.worker || line.empty() || line.front()=='#' || line.front()==';')continue;
        if(ecm_queue::task_stage(line)!=WorktodoStage::Stage2)continue;
        ++active;
        try {
            const auto task=queue_fields(line);
            const auto save=absolute_from(save_dir,task.task.save_name);
            auto records_in_task=records(save,task.skip,1);
            if(records_in_task.empty())throw TaskInputError("no available save record after skip");
            const auto &r=records_in_task.front();
            if(r.n!=queue_modulus(task.task,&r))throw TaskInputError("worktodo N differs from save N");
            if(r.x=="0")throw TaskInputError("saved X=0 gives no usable Stage1 point");
            PortableTuneTarget target;
            Big expected;mpz_set_str(expected.z,r.n.c_str(),16);
            target.bits=unsigned(mpz_sizeinbase(expected.z,2));
            if(target.bits<2 || target.bits>ecm_stage2::max_calibration_bits)throw TaskInputError("target width is outside 2..16384 bits");
            target.input={save,r,"validated_worktodo_save"};
            target.carrier=portable_task_carrier(task.task,r,o.auto_carrier);
            const auto b2=task.b2?task.b2:settings.b2;
            target.bounds=!o.tune_b2s.empty()?o.tune_b2s:b2?std::vector<uint64_t>{b2}:fallback_bounds;
            for(auto b:target.bounds)if(b>uint64_t(INT64_MAX)-8192)
                throw TaskInputError("tune B2 must fit signed indices");
            target.bounds.erase(std::remove_if(target.bounds.begin(),target.bounds.end(),
                [&](uint64_t b){return b<=r.b1;}),target.bounds.end());
            if(target.bounds.empty())throw TaskInputError("no tune B2 exceeds saved B1");
            std::string key=r.n+":"+std::to_string(r.b1)+":"+std::to_string(target.carrier);
            for(auto b:target.bounds)key+=':'+std::to_string(b);
            if(!seen.insert(key).second)continue;
            target.input=portable_freeze_input(target.input,evidence/("task_"+std::to_string(targets.size())+".save"),destination);
            append(evidence/"target_origin.jsonl","{\"worktodo\":"+ecm_results::json::quote(worktodo.string())+
                ",\"line\":"+std::to_string(line_number)+",\"task\":"+ecm_results::json::quote(line)+",\"save\":"+ecm_results::json::quote(save.string())+
                ",\"snapshot\":"+ecm_results::json::quote(target.input.save.string())+
                ",\"record\":"+std::to_string(r.index)+",\"record_hash\":"+std::to_string(r.hash)+
                ",\"target_bits\":"+std::to_string(target.bits)+",\"carrier_exponent\":"+std::to_string(target.carrier)+'}');
            targets.push_back(std::move(target));
        } catch(const TaskInputError &error) {
            std::cout<<"ecm_tune_input_skip: line="<<line_number<<" reason="<<error.what()<<std::endl;
        }
    }
    if(in.bad())throw std::runtime_error("tune worktodo read failed");
    if(targets.empty() && (require_tasks || active))throw std::runtime_error("tune worktodo has no valid available save tasks");
    return targets;
}
unsigned portable_tune_save_carrier(const Options &o,const Record &record,const fs::path &worktodo) {
    // This optional lookup never needs to open unrelated future save files.
    std::ifstream in(worktodo);if(!in)return 0;
    std::string line;int section=1;
    while(std::getline(in,line)) {
        if(line.compare(0,3,"\xef\xbb\xbf")==0)line.erase(0,3);
        bool header=false;const auto next=ecm_worktodo_parse_worker_header(line,&header);
        if(next){section=next;continue;}
        line=trim(line);
        if(header || section!=o.worker || ecm_queue::task_stage(line)!=WorktodoStage::Stage2 ||
           ecm_queue::stage2_from_save(line))continue;
        try {
            const auto task=queue_fields(line);
            if(task.task.k!="1" || task.task.b!="2" || task.task.c!="-1" ||
               task.task.n<2 || task.task.n>ecm_stage2::max_calibration_bits)continue;
            Big expected;std::string error;
            if(ecm_compute_stage2_n(task.task,expected.z,error) && number(expected.z)==record.n)
                return portable_task_carrier(task.task,record,o.auto_carrier);
        } catch(const std::runtime_error &) {
            // A future malformed task is not authority for this valid save.
        }
    }
    if(in.bad())throw std::runtime_error("tune carrier worktodo read failed");
    return 0;
}
void run_portable_tune(Options o,const TaskDefaults &settings,const fs::path &destination,
    const fs::path &default_worktodo,const fs::path &save_dir) {
    PortableQuiet quiet;
    o.short_batch_tune=false;configure_short_ntt_batches(o);
    if(!o.tune_save.empty() && !o.tune_exponents.empty())throw std::runtime_error("choose tune-save or tune-exponents");
    if(!o.tune_worktodo.empty() && (!o.tune_save.empty() || !o.tune_exponents.empty()))
        throw std::runtime_error("choose tune-worktodo, tune-save or tune-exponents");
    if(o.tune_carrier && o.tune_save.empty())throw std::runtime_error("carrier tuning requires a validated --tune-save");
    if(o.has_tune_tail_samples && o.tune_tail_samples)throw std::runtime_error("portable tune uses the default grid; legacy tune-tail-samples accepts only 0");
    pt::Calibration updates(portable_read(destination));
    auto &profile=updates.profile;
    const auto current=portable_condition(o);
    updates.metadata("error_limit",pt::numeric(o.tune_error));
    const auto condition=profile.condition(current);const unsigned level=o.tune_level?o.tune_level:1;
    auto grid=pt::grid(level,o.auto_max?o.auto_max:pt::default_b2_max);
    if(!o.tune_ds.empty())grid.ds=o.tune_ds;if(!o.tune_b2s.empty())grid.b2s=o.tune_b2s;
    if(!o.tune_exponents.empty()){grid.widths.clear();for(auto bits:o.tune_exponents)grid.widths.push_back(unsigned(bits));}
    if(o.has_tune_repeats)grid.repeats=o.tune_repeats;
    grid.repeats=std::max(grid.repeats,unsigned(o.tune_min_repeats));
    const auto evidence=fs::current_path()/"data"/"experiments"/
        ("portable_ecm_tune_"+std::to_string(GetCurrentProcessId())+"_"+std::to_string(GetTickCount64()));fs::create_directories(evidence);
    const auto binary=portable_identity(evidence);
    for(const auto &path:o.tune_ntt_profiles)
        updates.import_components(portable_import(absolute_from(fs::current_path(),path)));
    pt::Budget budget(double(o.tune_budget));
    std::vector<PortableTuneTarget> targets;
    const auto task_path=o.tune_worktodo.empty()?default_worktodo:absolute_from(fs::current_path(),o.tune_worktodo);
    if(!o.tune_save.empty()) {
        const auto path=absolute_from(fs::current_path(),o.tune_save);auto rec=records(path,0,1);if(rec.empty())throw std::runtime_error("empty tune save");
        Big n,plus;mpz_set_str(n.z,rec[0].n.c_str(),16);mpz_add_ui(plus.z,n.z,1);
        const auto bits=unsigned(mpz_sizeinbase(n.z,2));
        if(bits>ecm_stage2::max_calibration_bits)throw std::runtime_error("ECM tune save exceeds 16384 bits");
        unsigned carrier=o.tune_carrier;
        if(!carrier && o.auto_carrier) {
            // A cofactor save alone does not reveal p. Obtain it only from a
            // validated matching task. Full M_p already has native reduction.
            carrier=portable_tune_save_carrier(o,rec[0],task_path);
            if(carrier==bits && mpz_popcount(plus.z)==1)carrier=0;
        }
        if(carrier) {ecm_stage2::ModulusContext modulus;std::string error;
            if(!modulus.configure(rec[0].n.c_str(),16,carrier,error))throw std::runtime_error(error);}
        auto input=portable_freeze_input({path,rec[0],"validated_save"},evidence/"target.save",destination);
        append(evidence/"target_origin.jsonl","{\"save\":"+ecm_results::json::quote(path.string())+
            ",\"snapshot\":"+ecm_results::json::quote(input.save.string())+",\"record\":"+std::to_string(rec[0].index)+
            ",\"record_hash\":"+std::to_string(rec[0].hash)+",\"carrier_exponent\":"+std::to_string(carrier)+'}');
        targets.push_back({bits,std::move(input),grid.b2s,carrier});
    } else if(o.tune_exponents.empty()) {
        targets=portable_tune_tasks(o,settings,task_path,save_dir,grid.b2s,evidence,destination,!o.tune_worktodo.empty());
    }
    if(targets.empty())for(auto bits:grid.widths) {
        if(o.tune_arithmetic!="mersenne")targets.push_back({bits,{},grid.b2s,0,false});
        if(o.tune_arithmetic!="generic")targets.push_back({bits,{},grid.b2s,0,true});
    }
    for(const auto &target:targets)if(!target.input.save.empty()) {
        std::error_code error;
        if((fs::equivalent(destination,target.input.save,error) && !error) ||
           upper(destination.lexically_normal().string())==upper(target.input.save.lexically_normal().string()))
            throw std::runtime_error("tune-file must differ from every task save");
    }
    std::sort(grid.ds.begin(),grid.ds.end());grid.ds.erase(std::unique(grid.ds.begin(),grid.ds.end()),grid.ds.end());
    size_t full_grid=0;for(const auto &target:targets)full_grid+=target.bounds.size()*grid.ds.size()*(target.carrier?2:1);
    struct Case {size_t target;uint64_t b2,d;unsigned carrier;double priority;};std::vector<Case> cases;
    size_t measured=0,skipped=0;
    std::cout<<"ecm_tune_inputs: targets="<<targets.size()<<" source="<<
        (!o.tune_save.empty()?"save":targets.front().input.save.empty()?"width_grid":"worktodo")
        <<" auto_carrier="<<o.auto_carrier<<" warmup="<<o.tune_warmup<<std::endl;
    // Complete ordinary and carrier default references before spending the
    // remaining budget on neighborhoods. Explicit D lists remain exact.
    size_t paired_references=0;
    std::map<std::pair<size_t,pt::Shape::Key>,et::Fields> reference_samples;
    for(size_t target_index=0;target_index<targets.size();++target_index) {
        if(budget.expired() || stop_requests)break;
        auto &target=targets[target_index];if(!target.carrier)continue;
        for(auto b:target.bounds)for(auto carrier:{0u,target.carrier}) {
            if(budget.expired() || stop_requests)break;
            const auto d=portable_default_d(o,target.input.record,b,carrier);
            if(!std::binary_search(grid.ds.begin(),grid.ds.end(),d))continue;
            auto shape=portable_shape(o,target.input.record,b,d,carrier);std::string plan;
            if(!portable_admit(o,target.input.record,shape,plan))continue;
            const auto p=ecm_stage2::cost::phi(d)/2,points=b/d+2;
            if(points<=p || (o.tune_max_batches && (points+p-1)/p>o.tune_max_batches))continue;
            pt::Estimator estimator(profile,current,pt::Ignore::parse(o.tune_ignore),portable_query,o.runtime_prepare_cache,o.tune_min_repeats);
            const auto prior=estimator.observed(shape);
            if(portable_layouts_complete(estimator,shape,grid.repeats,o.groot_layout<0,o.baby_backend=="auto",o.giant_backend=="auto",o.seed_backend=="auto",o.reduce_backend=="auto",o.reduce_threads,o.reduce_kernel,o.groot_subtree_mode(shape.target_bits)<0)){++skipped;++paired_references;continue;}
            unsigned completed=0;
            et::Fields formal_sample;
            const bool changed=portable_measure(o,settings,target.input,b,d,carrier,grid.repeats,
                budget,evidence,updates,condition,false,&completed,&formal_sample);
            if(completed)++measured;
            if(changed)publish_calibration(destination,updates);
            if(completed>=grid.repeats) {
                ++paired_references;
                pt::Estimator updated(profile,current,pt::Ignore::parse(o.tune_ignore),portable_query,o.runtime_prepare_cache,o.tune_min_repeats);
                reference_samples[{target_index,updated.shape(formal_sample).key()}]=std::move(formal_sample);
            }
        }
    }
    // NTT measurements are component evidence, never a substitute for paired
    // full-engine D comparisons. No tiny-P full-engine seed is required.
    portable_ntt(o,updates,condition,budget,evidence,{{16,1},{18,1},{20,1},{22,1}},grid.repeats);
    for(size_t target_index=0;target_index<targets.size();++target_index) {
        if(budget.expired() || stop_requests)break;
        auto &target=targets[target_index];
        if(target.input.save.empty()) {
            try {target.input=portable_input(target.bits,evidence,target.grid_mersenne);}
            catch(const TaskInputError &error) {
                if(!target.grid_mersenne)throw;
                std::cout<<"ecm_tune_input_skip: arithmetic_bits="<<target.bits<<" kind=mersenne reason="<<error.what()<<std::endl;
                continue;
            }
            if(target.grid_mersenne)target.carrier=target.bits;
            Big n;mpz_set_str(n.z,target.input.record.n.c_str(),16);target.bits=unsigned(mpz_sizeinbase(n.z,2));
        }
        const auto bits=target.bits;
        const auto &input=target.input;const auto &r=input.record;
        for(auto b:target.bounds)for(unsigned mode=0;mode<(target.carrier && !target.grid_mersenne?2u:1u);++mode) {
            if(b<=r.b1 || budget.expired() || stop_requests)continue;
            const unsigned carrier=target.grid_mersenne || mode?target.carrier:0;
            const auto baseline=portable_default_d(o,r,b,carrier);
            struct Outcome {enum State {Tested,Rejected,Deferred} state=Deferred;pt::LocalSearch::Timing time;};
            std::map<uint64_t,Outcome> outcomes;
            std::map<uint64_t,std::pair<bool,pt::Shape>> admissions;
            auto admit=[&](uint64_t d,pt::Shape &shape) {
                auto at=admissions.find(d);
                if(at==admissions.end()) {
                    shape=portable_shape(o,r,b,d,carrier);std::string plan;
                    const bool ok=portable_admit(o,r,shape,plan);
                    if(!plan.empty())append(evidence/"candidate_plans.jsonl",plan);
                    at=admissions.emplace(d,std::make_pair(ok,shape)).first;
                }
                shape=at->second.second;return at->second.first;
            };
            auto measure=[&](uint64_t d) {
                if(outcomes.count(d))return outcomes.at(d);
                Outcome result;
                if(budget.expired() || stop_requests)return outcomes[d]=result;
                auto shape=portable_shape(o,r,b,d,carrier);pt::Work topology;
                const auto p=ecm_stage2::cost::phi(d)/2,points=b/d+2;
                if(points<=p || (o.tune_max_batches && (points+p-1)/p>o.tune_max_batches) ||
                   !pt::work(shape,portable_query,[](uint64_t n,uint64_t batch){return double(n)*batch;},topology) ||
                   !admit(d,shape)) {result.state=Outcome::Rejected;++skipped;return outcomes[d]=result;}
                pt::Estimator model(profile,current,pt::Ignore::parse(o.tune_ignore),portable_query,o.runtime_prepare_cache,o.tune_min_repeats);
                const auto prior=model.observed(shape);
                const auto reference=reference_samples.find({target_index,shape.key()});
                const bool reuse_current=reference!=reference_samples.end();
                const bool auto_subtree=o.groot_subtree_mode(shape.target_bits)<0;
                const bool reuse=portable_layouts_complete(model,shape,grid.repeats,o.groot_layout<0,o.baby_backend=="auto",o.giant_backend=="auto",o.seed_backend=="auto",o.reduce_backend=="auto",o.reduce_threads,o.reduce_kernel,auto_subtree);
                unsigned completed=0;
                et::Fields formal_sample;
                if(!reuse) {
                    // A known local duration is a budget bound. A remote tiny-P
                    // prediction cannot reject a production-sized measurement.
                    if(prior && et::real(*prior,"mean_seconds")*(grid.repeats+(o.tune_warmup?1:0))>budget.remaining())
                        return outcomes[d]=result;
                    const bool changed=portable_measure(o,settings,input,b,d,carrier,grid.repeats,
                        budget,evidence,updates,condition,target.grid_mersenne,&completed,&formal_sample);
                    if(completed)++measured;
                    if(changed)publish_calibration(destination,updates);
                } else ++skipped;
                pt::Estimator updated(profile,current,pt::Ignore::parse(o.tune_ignore),portable_query,o.runtime_prepare_cache,o.tune_min_repeats);
                const auto observation=auto_subtree?preferred_subtree_sample(updated,shape,grid.repeats):updated.observed(shape);
                if(!observation || (!reuse && completed<grid.repeats))return outcomes[d]=result;
                result.state=Outcome::Tested;
                // Rank this completed trial population; persistent rows combine
                // independent batches with their true repeat counts.
                const auto &timing=reuse_current?reference->second:reuse?*observation:formal_sample;
                result.time={et::real(timing,"mean_seconds"),et::real(timing,"stddev_seconds")};
                if(o.groot_layout<0) {
                    auto legacy=shape;legacy.groot_balanced=ecm_stage2::legacy_groot_layout((shape.arithmetic_bits+63)/64,points,p);
                    if(const auto other=auto_subtree?preferred_subtree_sample(updated,legacy,grid.repeats):updated.observed(legacy);other && et::uint(*other,"repeats")>=grid.repeats &&
                       et::real(*other,"mean_seconds")<result.time.seconds)
                        result.time={et::real(*other,"mean_seconds"),et::real(*other,"stddev_seconds")};
                }
                cases.push_back({target_index,b,d,carrier,0});
                std::cout<<"ecm_tune_progress: N="<<bits<<" B2="<<b<<" D="<<d
                    <<" mean="<<result.time.seconds<<" s reused="<<reuse<<std::endl;
                return outcomes[d]=result;
            };
            // Measure the protected reference independently of model seeds.
            // Explicit user lists remain exact and may intentionally omit it.
            const bool has_baseline=std::binary_search(grid.ds.begin(),grid.ds.end(),baseline);
            std::cout<<"ecm_tune_window: N="<<bits<<" B2="<<b<<" carrier="<<carrier
                <<" baseline_D="<<baseline<<" search=ntt_intervals basins_limit="<<grid.basins
                <<" catalog_candidates="<<ecm_stage2::d_catalog::count<<std::endl;
            if(has_baseline)measure(baseline);
            struct Node {uint64_t d,p;double rank;};
            struct Basin {pt::NttInterval key;std::vector<Node> nodes;double rank;};
            std::map<pt::NttInterval,std::vector<Node>> groups;
            auto reference=portable_shape(o,r,b,baseline,carrier);pt::Work reference_work;
            if(admissions.count(baseline) && admissions.at(baseline).first)reference=admissions.at(baseline).second;
            pt::Estimator guide(profile,current,pt::Ignore::parse(o.tune_ignore),portable_query,o.runtime_prepare_cache,o.tune_min_repeats);
            pt::WidthPredictor reusable_guide(guide);
            const bool reference_ok=guide.cached_work(reference,reference_work);
            pt::WidthEstimate reference_estimate;
            const bool reference_predicted=reusable_guide.predict(reference,reference_estimate);
            bool ranking_complete=true;
            for(auto d:grid.ds) {
                if(budget.expired() || stop_requests){ranking_complete=false;break;}
                const auto p=ecm_stage2::cost::phi(d)/2,points=b/d+2;
                if(points<=p || (o.tune_max_batches && (points+p-1)/p>o.tune_max_batches))continue;
                auto shape=portable_shape(o,r,b,d,carrier);pt::Work w;
                if(!guide.cached_work(shape,w) || !w.exact_topology)continue;
                double score=reference_ok?pt::relative_work(w,reference_work):double(w.largest_ntt);
                pt::WidthEstimate prediction;
                if(reference_predicted && reusable_guide.predict(shape,prediction))score=prediction.rank/reference_estimate.rank;
                if(score>0 && std::isfinite(score))groups[pt::interval(shape,w)].push_back({d,p,score});
            }
            std::vector<Basin> basins;
            for(auto &group:groups) {
                auto &nodes=group.second;
                std::sort(nodes.begin(),nodes.end(),[](const Node &a,const Node &b){return a.p!=b.p?a.p<b.p:a.d>b.d;});
                double rank=std::numeric_limits<double>::infinity();for(const auto &node:nodes)rank=std::min(rank,node.rank);
                basins.push_back({group.first,std::move(nodes),rank});
            }
            std::sort(basins.begin(),basins.end(),[](const Basin &a,const Basin &b){return a.rank!=b.rank?a.rank<b.rank:a.key<b.key;});
            // Bounded multi-region restarts may cross an uphill transform step.
            // Sampling scheduling is separate from paired/model production guards.
            size_t requested=0;
            while(requested<basins.size() && requested<grid.basins &&
                  (requested==0 || basins[requested].rank<=1.5*basins.front().rank))++requested;
            size_t explored=0;bool complete=ranking_complete && requested!=0;
            for(size_t region=0;region<requested;++region) {
                if(budget.expired() || stop_requests){complete=false;break;}
                auto &basin=basins[region];const auto &nodes=basin.nodes;
                std::vector<size_t> seeds;for(size_t i=0;i<nodes.size();++i)seeds.push_back(i);
                std::sort(seeds.begin(),seeds.end(),[&](size_t a,size_t b){return nodes[a].rank!=nodes[b].rank?
                    nodes[a].rank<nodes[b].rank:nodes[a].d<nodes[b].d;});
                size_t center=nodes.size();
                // Existing paired winners get priority, with actual route admission.
                const auto base=outcomes.find(baseline);
                if(base!=outcomes.end() && base->second.state==Outcome::Tested) {
                    pt::LocalSearch::Timing best=base->second.time;
                    pt::Estimator observed(profile,current,pt::Ignore::parse(o.tune_ignore),portable_query,o.runtime_prepare_cache,o.tune_min_repeats);
                    for(size_t i=0;i<nodes.size();++i) {
                        if(budget.expired() || stop_requests){complete=false;break;}
                        auto shape=portable_shape(o,r,b,nodes[i].d,carrier);
                        const auto sample=observed.observed(shape);
                        if(!sample || !pt::LocalSearch::improves({et::real(*sample,"mean_seconds"),et::real(*sample,"stddev_seconds")},best))continue;
                        if(!admit(nodes[i].d,shape))continue;
                        const auto actual=observed.observed(shape);
                        if(actual && pt::LocalSearch::improves({et::real(*actual,"mean_seconds"),et::real(*actual,"stddev_seconds")},best)) {
                            best={et::real(*actual,"mean_seconds"),et::real(*actual,"stddev_seconds")};center=i;
                        }
                    }
                }
                // A rejected model seed does not reject every other D in the region.
                if(center==nodes.size())for(auto i:seeds) {
                    if(budget.expired() || stop_requests){complete=false;break;}
                    pt::Shape shape;
                    if(admit(nodes[i].d,shape)){center=i;break;}
                    Outcome rejected;rejected.state=Outcome::Rejected;outcomes[nodes[i].d]=rejected;
                }
                if(center==nodes.size()) {if(budget.expired() || stop_requests)break;++explored;continue;}
                std::cout<<"ecm_tune_window: N="<<bits<<" B2="<<b<<" carrier="<<carrier
                    <<" region="<<(region+1)<<'/'<<requested<<" center_D="<<nodes[center].d
                    <<" fold_ntt="<<basin.key.key[0]<<" tree_ntt="<<basin.key.key[2]
                    <<" predicted_ratio="<<basin.rank<<" restart="<<(region!=0)<<std::endl;
                if(!o.tune_ds.empty()) {
                    // Explicit research lists retain their established local
                    // traversal; automatic catalogues use the shared search.
                    pt::LocalSearch search(center,nodes.size());
                    for(;;) {
                        const auto i=search.next();if(i==nodes.size())break;
                        if(budget.expired() || stop_requests){search.deferred.insert(i);outcomes[nodes[i].d]=Outcome{};break;}
                        const auto result=measure(nodes[i].d);
                        if(result.state==Outcome::Tested)search.tested[i]=result.time;
                        else if(result.state==Outcome::Rejected)search.rejected.insert(i);
                        else search.deferred.insert(i);
                    }
                    complete=search.complete() && complete;
                } else {
                    std::vector<pt::DSearchNode> pool;
                    for(const auto &n:nodes)pool.push_back({n.d,n.p,basin.key.key,n.rank});
                    for(size_t i=0;i<pool.size();++i)if(outcomes.count(pool[i].d)) {
                        const auto &prior=outcomes.at(pool[i].d);
                        if(prior.state==Outcome::Tested) {
                            pool[i].seconds=prior.time.seconds;pool[i].stddev=prior.time.stddev;pool[i].samples=grid.repeats;
                        } else pool[i].rejected=true;
                    }
                    for(;;) {
                        const auto step=pt::DSearch(pool,nodes[center].d,grid.repeats,std::max(4u,grid.basins*2),1).next();
                        if(!step.available)break;const auto i=step.index;
                        if(budget.expired() || stop_requests){complete=false;outcomes[pool[i].d]=Outcome{};break;}
                        const auto result=measure(pool[i].d);
                        if(result.state==Outcome::Tested) {
                            pool[i].seconds=result.time.seconds;pool[i].stddev=result.time.stddev;pool[i].samples=grid.repeats;
                        } else {pool[i].rejected=true;if(result.state==Outcome::Deferred)complete=false;}
                    }
                }
                ++explored;
            }
            size_t tested=0,rejected=0,deferred=0;uint64_t best_d=baseline;
            pt::LocalSearch::Timing best_time;
            if(outcomes.count(baseline) && outcomes.at(baseline).state==Outcome::Tested)best_time=outcomes.at(baseline).time;
            for(const auto &item:outcomes) {
                if(item.second.state==Outcome::Tested) {
                    ++tested;
                    if(!best_time.seconds || pt::LocalSearch::improves(item.second.time,best_time))
                        {best_time=item.second.time;best_d=item.first;}
                } else if(item.second.state==Outcome::Rejected)++rejected;
                else ++deferred;
            }
            complete=complete && tested!=0 && explored==requested && !deferred && !(budget.expired() || stop_requests);
            std::cout<<"ecm_tune_window_done: N="<<bits<<" B2="<<b<<" carrier="<<carrier
                <<" best_D="<<best_d<<" tested="<<tested<<" rejected="<<rejected
                <<" deferred="<<deferred<<" regions="<<explored<<'/'<<requested<<" complete="<<complete
                <<" reason="<<(stop_requests?"interrupted":budget.expired()?"budget_expired":deferred?"budget_deferred":
                              !ranking_complete?"ranking_incomplete":!requested?"no_supported_interval":!tested?"no_admissible_interval":
                              complete?"local_regions_complete":"region_deferred")<<std::endl;
        }
    }
    // Persist only final candidate summaries. Estimates cannot replace measured
    // measured values; their source and validation state remain explicit.
    pt::Estimator estimator(profile,current,pt::Ignore::parse(o.tune_ignore),portable_query,o.runtime_prepare_cache,o.tune_min_repeats);
    std::ostringstream evidence_key;
    for(const auto &s:profile.samples)if(pt::measured(s))evidence_key<<pt::scope(s)<<et::required(s,"mean_seconds")<<';';
    for(const auto &s:profile.ntt)evidence_key<<et::required(s,"condition")<<':'<<et::required(s,"length")<<':'
        <<et::required(s,"batch")<<':'<<et::required(s,"mean_seconds")<<';';
    const auto model_evidence=std::to_string(fingerprint(evidence_key.str()));
    std::vector<et::Fields> estimates;
    for(const auto &c:cases) {
        const auto &r=targets.at(c.target).input.record;
        auto shape=portable_shape(o,r,c.b2,c.d,c.carrier);pt::Estimate e;
        if(!estimator.predict(shape,e))continue;
        et::Fields s={{"condition",std::to_string(condition)},{"target_bits",std::to_string(shape.target_bits)},
            {"arithmetic_bits",std::to_string(shape.arithmetic_bits)},{"carrier_exponent",std::to_string(shape.carrier)},
            {"modulus_kind",ecm_results::json::quote(shape.mersenne?"mersenne":"generic")},{"b1",std::to_string(r.b1)},{"b2",std::to_string(c.b2)},
            {"d",std::to_string(c.d)},{"p",std::to_string(ecm_stage2::cost::phi(c.d)/2)},{"fold_resident",shape.fold?"1":"0"},
            {"frontier_resident",shape.frontier?"1":"0"},{"groot_balanced",shape.groot_balanced?"1":"0"},{"source","\"model\""},{"repeats","0"},
            {"execution_path",ecm_results::json::quote(shape.fold?(shape.frontier?"resident":"host_frontier"):"host_fold_frontier")},
            {"mean_seconds",pt::numeric(e.seconds)},{"stddev_seconds",pt::numeric(e.stddev)},
            {"model_anchor_count",std::to_string(e.anchors)},{"model_evidence",ecm_results::json::quote(model_evidence)},
            {"model_relative_error_allowance",pt::numeric(e.relative_error)}};
        pt::stamp_provenance(s);estimates.push_back(std::move(s));
    }
    for(auto &s:estimates)updates.observe(std::move(s));
    updates.metadata("effort_level",std::to_string(level));
    updates.metadata("budget_seconds",std::to_string(o.tune_budget));
    updates.metadata("error_limit",pt::numeric(o.tune_error));
    updates.metadata("grid_candidates",std::to_string(full_grid));
    updates.metadata("selected_candidates",std::to_string(cases.size()));
    updates.metadata("selection","\"ntt_interval_descent_v1\"");
    updates.metadata("catalogue_candidates",std::to_string(ecm_stage2::d_catalog::count));
    updates.metadata("input_targets",std::to_string(targets.size()));
    updates.metadata("paired_references",std::to_string(paired_references));
    if(binary!=ecm_stage2::sha256_file(engine_image()))throw std::runtime_error("ECM calibration binary changed; evidence retained");
    publish_calibration(destination,updates);
    std::cout<<"ecm_tune_complete: measured="<<measured<<" skipped="<<skipped<<" grid="<<full_grid<<" selected="<<cases.size()<<" summaries="<<profile.samples.size()
        <<" budget_elapsed="<<budget.elapsed()<<" s profile="<<destination.string()<<" evidence="<<evidence.string()<<std::endl;
}

bool open_runtime_routes(const std::string &text,ecm_stage2::tune::portable::RuntimeRouteHints &out) {
    out={};if(text.empty())return true;
    if(text.size()>8257 || text.size()<130 || text[text.size()-65]!='#')return false;
    const auto body=text.substr(0,text.size()-65),digest=text.substr(text.size()-64);
    if(!ecm_stage2::tune::portable::RuntimePauseHints::valid_key(digest) ||
       ecm_stage2::sha256_text(body)!=digest)return false;
    return out.assign(body);
}
std::string seal_runtime_routes(const ecm_stage2::tune::portable::RuntimeRouteHints &routes) {
    const auto body=routes.text();return body.empty()?std::string{}:body+'#'+ecm_stage2::sha256_text(body);
}
std::string select_auto(Options &o,const Record &r,PreplanEstimate *estimate) {
    if(o.tune_profile.empty() && !o.preplan)throw std::runtime_error("Auto B2 requires a Stage2 tune file path");
    configure_stage2_wide_bounds(o,r);
    return portable_select(o,r,true,estimate);
}
std::string tune_metrics_json(const EcmStage2Metrics &m) {
    std::ostringstream out;out<<std::setprecision(17)<<"{\"d\":"<<m.d<<",\"p\":"<<m.p<<",\"giant_points\":"<<m.giant_points
        <<",\"total_seconds\":"<<m.total_seconds<<",\"init_seconds\":"<<m.init_seconds<<",\"main_seconds\":"<<m.main_seconds
        <<",\"giant_seconds\":"<<m.giant_seconds<<",\"gtrees_seconds\":"<<m.gtrees_seconds<<",\"fold_seconds\":"<<m.fold_seconds
        <<",\"descent_seconds\":"<<m.descent_seconds<<",\"inverse_seconds\":"<<m.inverse_seconds<<",\"accum_seconds\":"<<m.accum_seconds
        <<",\"selftest_cases\":"<<m.selftest_cases<<",\"checked\":"<<m.checked<<",\"bad\":"<<m.bad
        <<",\"hits\":0,\"clean\":1,\"fold_resident\":"<<int(m.fold_resident)<<",\"frontier_resident\":"<<int(m.frontier_resident)
        <<",\"groot_balanced\":"<<int(m.groot_balanced)<<",\"groot_subtree\":"<<int(m.groot_subtree)
        <<",\"baby_coop\":"<<m.baby_coop<<",\"giant_coop\":"<<m.giant_coop<<",\"seed_coop\":"<<m.seed_coop<<",\"reduce_coop\":"<<m.reduce_coop<<",\"reduce_threads\":"<<m.reduce_threads<<",\"reduce_kernel\":"<<m.reduce_kernel<<",\"point_check_seconds\":"<<m.point_check_seconds
        <<",\"giant_tail_balance\":"<<int(m.giant_tail_balance)<<",\"point_policy_replayed\":"<<int(m.point_policy_replayed)
        <<",\"phase_accounting\":"<<ecm_results::json::quote(ecm_stage2::timing::contract);
    for(size_t i=0;i<ecm_stage2::timing::count;++i)
        out<<",\"phase_"<<ecm_stage2::timing::names[i]<<"_seconds\":"<<m.phases.seconds[i];
    out<<'}';return out.str();
}
ecm_stage2::tune::Fields tune_environment() {
    std::map<std::string,std::string> env;
    const auto block=GetEnvironmentStringsA();if(!block)throw std::runtime_error("cannot inspect tune policy");
    for(const char *p=block;*p;p+=std::strlen(p)+1) {
        std::string row=p;const auto eq=row.find('=');if(eq==row.npos || row.compare(0,4,"NTT_")!=0)continue;
        const auto key=row.substr(0,eq),value=row.substr(eq+1);
        // D is explicit during tune; logging and audits are not runtime knobs.
        if(key=="NTT_D_MODEL" || key=="NTT_NO_PROGRESS" || key=="NTT_MEMORY_AUDIT" || key=="NTT_REQUEST_AUDIT" ||
           key=="NTT_GROOT_BALANCED")continue; // Layout is carried by the selected shape.
        // Actual borrowing is a row/Shape identity, not an environment request.
        // The full native-plan memo still binds the complete environment.
        if(key=="NTT_GIANT_TAIL_BALANCE" || key=="NTT_BABY_COOP" || key=="NTT_GIANT_COOP")continue;
        if(value.find_first_not_of("0123456789.eE+-")!=value.npos) {
            FreeEnvironmentStringsA(block);throw std::runtime_error("ECM tune cannot describe nonnumeric policy: "+key);
        }
        auto field=key.substr(4);for(char &c:field)c=(char)std::tolower((unsigned char)c);
        env[field]=value.empty()?"\"\"":value;
    }
    FreeEnvironmentStringsA(block);
#ifndef ECM_STAGE2_OPENCL
    env.try_emplace("stage2_resident_products","1");
#endif
    return env;
}
std::string plan_scalar(const std::string &json,const char *key) {
    const auto marker=std::string("\"")+key+"\":";auto a=json.find(marker);
    if(a==json.npos)throw std::runtime_error(std::string("plan field missing: ")+key);a+=marker.size();
    const auto b=json.find_first_of(",}",a);return json.substr(a,b-a);
}
std::string curve_memory_record(const std::string &json) {
    const auto a=json.find("\"curve_workspace_memory\":{");if(a==json.npos)throw std::runtime_error("curve memory model unavailable");
    return json.substr(a,json.find("\"s4_memory\":",a)-a);
}
std::string giant_memory_record(const std::string &json) {
    const auto a=json.find("\"giant_memory\":{");
    if(a==json.npos)throw std::runtime_error("giant route plan missing");
    return json.substr(a,json.find("\"model\":",a)-a);
}
}
