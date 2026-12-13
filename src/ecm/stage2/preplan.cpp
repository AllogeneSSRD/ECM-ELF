#include "preplan.h"
#include "../../common/stage2/geometry.h"
#include "../../common/stage2/planning/auto_b2.h"
#include "../../common/stage2/queue_paths.h"
#include "../application/configuration/generated/ecm_config_generated.h"
#include "ecm/platform/fingerprint.h"
#include "ecm/platform/gpu_worker.h"
#include "io/tune_file.h"

#include <array>
#include <climits>
#include <iomanip>
#include <iostream>
#include <locale>
#include <set>
#include <sstream>

namespace ecm_stage2::preplan {
namespace {
namespace fs = std::filesystem;
namespace pt = tune::portable;

std::vector<unsigned> tiers(std::string_view spec,bool digits) {
    std::set<unsigned> sizes;
    const auto first = spec.find(':');
    if (first != spec.npos) {
        const auto second = spec.find(':',first+1);
        if (second == spec.npos) throw std::invalid_argument("factor range requires FIRST:LAST:STEP");
        auto value = tier_size(spec.substr(0,first),digits);
        const auto last = tier_size(spec.substr(first+1,second-first-1),digits);
        const auto step = integer(spec.substr(second+1));
        if (!step || value>last) throw std::invalid_argument("invalid factor range");
        for (;;) {
            sizes.insert(value);
            if (sizes.size()>64 || step>last-value) break;
            value += unsigned(step);
        }
    } else {
        for (;;) {
            const auto comma = spec.find(',');
            sizes.insert(tier_size(spec.substr(0,comma),digits));
            if (sizes.size()>64 || comma==spec.npos) break;
            spec.remove_prefix(comma+1);
        }
    }
    if (sizes.size()>64) throw std::invalid_argument("preplan supports up to 64 factor tiers");
    return {sizes.begin(),sizes.end()};
}

std::string device_uuid(int index) {
#ifdef _WIN32
    const auto dll=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
    if(!dll)return {};
    const auto initialize=reinterpret_cast<int (WINAPI*)(unsigned)>(GetProcAddress(dll,"cuInit"));
    const auto get=reinterpret_cast<int (WINAPI*)(int*,int)>(GetProcAddress(dll,"cuDeviceGet"));
    struct Uuid {unsigned char bytes[16];};
    auto uuid=reinterpret_cast<int (WINAPI*)(Uuid*,int)>(GetProcAddress(dll,"cuDeviceGetUuid_v2"));
    if(!uuid)uuid=reinterpret_cast<decltype(uuid)>(GetProcAddress(dll,"cuDeviceGetUuid"));
    Uuid value{};
    int device;
    const bool ok=initialize && get && uuid && !initialize(0) && !get(&device,index) && !uuid(&value,device);
    char model[256]{};
    int major=0,minor=0;
    const auto name=reinterpret_cast<int (WINAPI*)(char*,int,int)>(GetProcAddress(dll,"cuDeviceGetName"));
    const auto capability=reinterpret_cast<int (WINAPI*)(int*,int*,int)>(GetProcAddress(dll,"cuDeviceComputeCapability"));
    const bool identified=ok && name && capability && !name(model,sizeof(model),device) &&
        !capability(&major,&minor,device);
    FreeLibrary(dll);
    if(ok) {
        std::string text;
        constexpr std::string_view hex="0123456789abcdef";
        for(auto byte:value.bytes){text+=hex[byte>>4];text+=hex[byte&15];}
        if(identified)pt::register_gpu(text,model,10*major+minor);
        return text;
    }
#endif
    return {};
}

std::map<uint64_t,double> edwards_stage1(const LaunchConfig& launch,const fs::path& path,
                                         int device,unsigned exponent,const std::vector<TierBounds>& bounds) {
    std::map<uint64_t,double> times;
    if (!exponent || path.empty() || !fs::is_regular_file(path)) return times;
    ecm_config::Stage1Values stage1;
    if (fs::is_regular_file(launch.path)) {
        std::vector<ecm_config::TomlLine> lines;
        if (!ecm_config::read_toml(launch.path.string(),lines,ecm_config::TomlReadMode::Stage1,
                nullptr,nullptr,launch.worker)) throw std::runtime_error("cannot read Stage1 tune configuration");
        stage1=ecm_config::read_stage1(ecm_config::cli_entries(lines,launch.worker));
        if(stage1.device>=0)device=stage1.device;
    }
    const auto uuid=device_uuid(device);
    if (uuid.empty()) return times;
    const auto snapshot=ecm_io::read_tune_file(path);
    if (!snapshot) return times;
    const auto profile=pt::Profile::parse(*snapshot,false,path);
    for (const auto& bound:bounds) {
        if(!bound.b1 || times.count(bound.b1))continue;
        const auto estimate=pt::auto_stage1_cost(profile,uuid,exponent,bound.b1,false,unsigned(stage1.ntt_max_batch),
            uint64_t(stage1.ntt_memory_mib)*1048576,true,true);
        if(estimate.batch)times.emplace(bound.b1,estimate.seconds);
    }
    return times;
}

using BoundsKey = std::pair<uint64_t,uint64_t>;
std::map<BoundsKey,double> eds_gpu(const fs::path& path,const std::string& modulus,
                                  const std::string& uuid,uint64_t min_repeats) {
    std::map<BoundsKey,double> times;
    if (path.empty()) return times;
    if (fs::file_size(path)>16*1048576) throw std::invalid_argument("EDS GPU tune file exceeds 16 MiB");
    std::ifstream input(path,std::ios::binary);
    if (!input) throw std::runtime_error("cannot read EDS GPU tune file");
    for (std::string line;std::getline(input,line);) {
        if (line.find_first_not_of(" \t\r")==line.npos)continue;
        const auto row=tune::fields(line);
        if (pt::text(row,"type")!="eds_gpu_stage2_v1" || pt::text(row,"curve")!="edwards_am" ||
            pt::text(row,"timing")!="stage2_wall_per_curve" || tune::uint(row,"verified")!=1)
            throw std::invalid_argument("invalid EDS GPU timing scope");
        const auto b1=tune::uint(row,"b1"),b2=tune::uint(row,"b2");
        const auto repeats=tune::uint(row,"repeats");
        const auto seconds=tune::real(row,"mean_seconds_per_curve");
        if(b1<2 || b2<=b1 || !repeats || !(seconds>0) || !std::isfinite(seconds))
            throw std::invalid_argument("invalid EDS GPU timing sample");
        if (uuid.empty() || pt::text(row,"gpu_uuid")!=uuid || pt::text(row,"modulus_sha256")!=modulus ||
            repeats<min_repeats)continue;
        const auto added=times.emplace(BoundsKey{b1,b2},seconds);
        if(!added.second)added.first->second=std::min(added.first->second,seconds);
    }
    if(input.bad())throw std::runtime_error("could not read all EDS GPU timings");
    return times;
}

std::string fixed(double value,int precision) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out<<std::fixed<<std::setprecision(precision)<<value;
    return out.str();
}

std::string duration(double seconds) {
    if (!(seconds>0) || !std::isfinite(seconds))return "-";
    if(seconds<60)return fixed(seconds,seconds<.01?4:2)+"s";
    if(seconds<3600)return fixed(seconds/60,2)+"m";
    if(seconds<86400)return fixed(seconds/3600,2)+"h";
    if(seconds<31557600)return fixed(seconds/86400,2)+"d";
    std::ostringstream out;
    out.imbue(std::locale::classic());out<<std::setprecision(3)<<seconds/31557600<<'y';
    return out.str();
}

std::string curves_text(double curves) {
    if (!(curves>0) || !std::isfinite(curves))return "-";
    if(curves<1e8) {
        auto text=fixed(curves,0);
        for(auto at=text.size();at>3;)text.insert(at-=3,1,',');
        return text;
    }
    std::ostringstream out;
    out.imbue(std::locale::classic());out<<std::scientific<<std::setprecision(2)<<curves;
    return out.str();
}

void print_table(const std::vector<Tier>& sizes,const std::vector<TierBounds>& bounds,
                 const CpuForecast& forecasts,
                 const std::map<BoundsKey,double>& eds,bool show_gpu,int worker,bool shared_b1,unsigned bits,
                 const std::string& b2_source) {
    constexpr int widths[]={7,8,13,13,11,15,11,13,13,13};
    const auto line=[&](const std::array<std::string,10>& cells) {
        for (size_t i=0;i<cells.size();++i)std::cout<<std::setw(widths[i])<<cells[i];
        if(!show_gpu)std::cout<<'\n';
    };
    const bool digits=sizes.front().digits;
    std::cout<<"\nFactor tiers | Edwards AM | CPU worker "<<worker<<" | "<<forecasts.threads
             <<" threads | RAM budget "<<forecasts.memory_mib<<" MiB | B2 source: "<<b2_source<<"\n\n";
    line({digits?"Digits":"Digits~",digits?"Bits~":"Bits",shared_b1?"B1":"Std B1","B2","B2 ratio","RAM GB GW/EDS",
        "Curves","ET Stage2","ET Total","EDS-GW/GW"});
    if(show_gpu)std::cout<<std::setw(13)<<"EDS GPU/GW"<<'\n';
    std::map<std::string,std::string> refused;
    size_t missing_cpu=0,missing_stage1=0,missing_comparison=0;
    bool requested_only=false;
    for (size_t i=0;i<sizes.size();++i) {
        const auto tier=sizes[i];
        const auto bound=bounds[i];
        const auto& gw=forecasts.rows[i];
        const auto gpu=eds.find({bound.b1,gw.effective_b2});
        // The two-stage Edwards estimate uses an approximate effective divisor
        // of 32 from the repository's pooled AM smoothness study.
        const double p=gw.effective_b2 && tier.log2_factor()<bits ?
            probability::success(double(bound.b1),double(gw.effective_b2),bound.factor_bits,smoothness(edwards_param)) : 0;
        const auto expected=p>0?1./p:0;
        const bool with_stage1=gw.stage1_seconds>0;
        const auto size_text=std::to_string(tier.size);
        auto eta=duration(expected*gw.seconds);
        if(eta!="-" && !gw.measured)eta="~"+eta;
        auto total=duration(gw.seconds>0 && with_stage1?expected*(gw.seconds+gw.stage1_seconds):0);
        if(total!="-")total="~"+total;
        const bool compare=gw.gw_seconds>0 && gw.eds_seconds>0;
        auto ratio=compare?fixed(gw.eds_seconds/gw.gw_seconds,2)+"x":"-";
        if(compare && !(gw.gw_measured && gw.eds_measured))ratio="~"+ratio;
        const auto b2=gw.effective_b2?gw.effective_b2:bound.b2;
        std::string b2_ratio="-";
        if(bound.b1 && b2) {
            const auto multiplier=double(b2)/bound.b1;
            b2_ratio=(multiplier>=1e6?bound_text(b2/bound.b1,3):fixed(multiplier,multiplier>=1000?0:2))+"x";
        }
        const auto gw_ram=gw.memory_mib>0?fixed(gw.memory_mib*1048576./1e9,2):"-";
        const auto eds_ram=gw.eds_memory_mib>0?fixed(gw.eds_memory_mib*1048576./1e9,2):"-";
        line({digits?size_text:fixed(tier.standard_digits(),1),digits?fixed(tier.log2_factor(),1):size_text,
            bound_text(bound.b1,2),bound_text(b2,3)+(bound.b2 && !gw.effective_b2?"*":""),
            b2_ratio,gw_ram+"/"+eds_ram,curves_text(expected),
            eta,total,ratio});
        if(show_gpu) {
            auto gpu_ratio=gw.gw_seconds>0 && gpu!=eds.end()?fixed(gpu->second/gw.gw_seconds,2)+"x":"-";
            if(gpu_ratio!="-" && !gw.gw_measured)gpu_ratio="~"+gpu_ratio;
            std::cout<<std::setw(13)<<gpu_ratio<<'\n';
        }
        if(!gw.unavailable.empty()) {
            auto& labels=refused[gw.unavailable];
            labels+=(labels.empty()?"":", ")+size_text;
        }
        requested_only|=bound.b2 && !gw.effective_b2;
        if(gw.effective_b2) {
            missing_cpu+=!(gw.seconds>0);
            missing_stage1+=!with_stage1;
            missing_comparison+=!compare;
        }
    }
    std::cout<<"\n~ includes a timing projection.\n";
    for(size_t i=0;i<sizes.size();++i) {
        const auto& row=forecasts.rows[i];
        if(bounds[i].b2 || !row.effective_b2)continue;
        const auto seconds=[](double value){return value>0 && std::isfinite(value)?fixed(value,6):"-";};
        std::cout<<"CPU Auto B2: tier="<<sizes[i].size<<(sizes[i].digits?" digits":" bits")
                 <<" selected="<<row.backend<<" B2="<<row.effective_b2
                 <<" T1_seconds="<<seconds(row.stage1_seconds)<<" T1_source="<<row.stage1_source
                 <<" gwpoly_B2="<<row.gw_auto.b2<<" gwpoly_ET_seconds="<<seconds(row.gw_auto.expected_total)
                 <<" eds-gw_B2="<<row.eds_auto.b2<<" eds-gw_ET_seconds="<<seconds(row.eds_auto.expected_total)<<'\n';
    }
    if(requested_only)std::cout<<"* Requested B2 where no GWNUM plan was admitted.\n";
    for(const auto& reason:refused)std::cout<<"  "<<reason.second<<(digits?" digits: ":" bits: ")<<reason.first<<'\n';
    if(missing_cpu)std::cout<<"  "<<missing_cpu<<" admitted tiers lack usable CPU Stage 2 timings.\n";
    if(missing_stage1)std::cout<<"  "<<missing_stage1<<" admitted tiers lack matching Edwards Stage 1 throughput.\n";
    if(missing_comparison)std::cout<<"  "<<missing_comparison<<" admitted tiers lack both CPU timings at the displayed B2.\n";
}
} // namespace

double edwards_stage1_seconds(const LaunchConfig& launch,const fs::path& tune_file,
                              unsigned exponent,uint64_t b1) {
    const auto times=edwards_stage1(launch,tune_file,0,exponent,{{b1}});
    const auto time=times.find(b1);
    return time!=times.end()?time->second:0;
}

int run(int argc,char** argv,GpuEntry gpu) {
    std::vector<std::string> gpu_args{argv[0],"--preplan","--gpu-backend","cuda","--log-level","quiet"};
    std::string config, stage1_file, stage2_file, cpu_tune_file, eds_file, display;
    Target target;
    Tier anchor;
    int worker=1,device=-1,cpu_worker=0;
    uint64_t b1=0,cpu_b2=0,memory_mib=0,threads=0,min_repeats=0;
    bool use_digits=true,has_display=false;
    const std::set<std::string_view> forwarded{"--d","--auto-min-b2","--auto-max-b2","--ecm-stage2-time-ratio-min",
        "--ecm-stage2-time-ratio-max","--ecm-stage2-adjust-ratio","--gpu-workspace-mib","--arena-mb","--batch-mb","--owner-budget-mb",
        "--short-calibration","--short-calibration-seconds","--tune-runtime-samples","--b2-round-chain","--lcm"};
    for(int i=1;i<argc;++i) {
        const std::string_view key=argv[i];
        if(key=="--preplan")continue;
        if(key=="--help" || key=="-h") {
            std::cout<<"ecm stage2 --preplan (--mersenne P | --number N) [--b1 B1]\n"
                     <<"  [--b2 B2]  B2 override for the CPU factor tiers\n"
                     <<"  [--param auto|e|m0|m1|m2|m3]\n"
                     <<"  [--factor-digits LIST | --factor-bits LIST] [--target-factor-digits N | --target-factor-bits N]\n"
                     <<"  [--config FILE] [--worker N] [--device N] [--gpu-workspace-mib GPU_MiB] [--cpu-worker N] [--memory-mib CPU_MiB] [--threads CPU_THREADS]\n"
                     <<"  [--tune-profile FILE.toml] [--stage1-tune-file FILE.toml] [--cpu-tune-profile FILE.toml] [--eds-gpu-tune-file FILE.jsonl]\n"
                     <<"  LIST is comma-separated or FIRST:LAST:STEP. CUDA Auto B2 controls apply to the top plan.\n";
            return 0;
        }
        if(++i==argc)throw std::invalid_argument("missing value for "+std::string(key));
        const std::string value=argv[i];
        if(key=="--factor-bits" || key=="--factor-digits") {
            if(has_display)throw std::invalid_argument("choose one factor tier unit");
            has_display=true;use_digits=key=="--factor-digits";display=value;continue;
        }
        if(key=="--target-factor-bits" || key=="--target-factor-digits") {
            if(anchor.size)throw std::invalid_argument("choose one target factor size");
            anchor.digits=key=="--target-factor-digits";anchor.size=tier_size(value,anchor.digits);continue;
        }
        if(key=="--b1") {b1=s2prod::u64(value,"B1");if(b1<2)throw std::invalid_argument("B1 must be at least 2");continue;}
        if(key=="--b2") {cpu_b2=s2prod::u64(value,"B2");if(cpu_b2<2)throw std::invalid_argument("B2 must be at least 2");continue;}
        if(key=="--threads" || key=="--memory-mib") {
            const auto count=integer(value);
            if(!count || count>(key=="--threads"?1024u:1048576u))throw std::invalid_argument("invalid "+std::string(key));
            (key=="--threads"?threads:memory_mib)=count;continue;
        }
        if(key=="--eds-gpu-tune-file") {eds_file=value;continue;}
        if(key=="--cpu-worker") {cpu_worker=launch_worker(value);continue;}
        if(key=="--cpu-tune-profile") {cpu_tune_file=value;continue;}
        if(key=="--param") {curve_param(value);gpu_args.emplace_back(key);gpu_args.push_back(value);continue;}
        if(key=="--hardware" || key=="--target" || key=="--gpu-backend") {
            const auto mode=ecm_config::lower(value);
            if(mode!=(key=="--gpu-backend"?"cuda":"gpu") && mode!="auto")throw std::invalid_argument("preplan summary requires CUDA");
            continue;
        }
        if(key=="--mersenne") {
            target.mersenne=mersenne_exponent(integer(value));
        } else if(key=="--number")target.number=value;
        else if(key=="--config")config=value;
        else if(key=="--worker")worker=launch_worker(value);
        else if(key=="--device") {
            const auto index=integer(value);
            if(index>INT_MAX)throw std::invalid_argument("invalid CUDA device");
            device=int(index);
        } else if(key=="--stage1-tune-file")stage1_file=value;
        else if(key=="--tune-profile")stage2_file=value;
        else if(key=="--tune-min-repeats") {
            min_repeats=integer(value);
            if(!min_repeats || min_repeats>1000)throw std::invalid_argument("tune-min-repeats must be 1..1000");
        }
        else if(!forwarded.count(key))throw std::invalid_argument("unsupported preplan option "+std::string(key));
        gpu_args.emplace_back(key);
        gpu_args.push_back(value);
    }
    if((target.mersenne!=0)==!target.number.empty())throw std::invalid_argument("choose --mersenne or --number");
    s2prod::Big n;
    target.load(n.z);
    const auto bits=unsigned(mpz_sizeinbase(n.z,2));
    const bool cuda_width=bits<=ecm_stage2::max_input_bits;
    const auto sizes=tiers(has_display?display:"35:70:5",use_digits);
    if(!anchor.size)anchor=has_display?Tier{sizes.front(),use_digits}:Tier{40,true};
    if(anchor.log2_factor()>=bits)throw std::invalid_argument("target factor must be smaller than the modulus width");
    const auto cuda_b1=b1?b1:standard_b1(anchor);
    if(!cuda_b1)throw std::invalid_argument("supply --b1 for a target outside the standard tiers");
    const auto launch=read_launch_config(config,worker,s2prod::executable());
    const auto settings=ecm_config::read_stage2(ecm_config::cli_entries(launch.lines,worker,true));
    const bool explicit_cpu_worker=cpu_worker!=0;
    if(!cpu_worker) {
        cpu_worker=worker;
        if(settings.execution_device!="cpu") {
            std::set<int> workers;
            for(const auto& entry:launch.lines)
                if(entry.worker_scope>0)workers.insert(entry.worker_scope);
            for(const auto candidate:workers) {
                const auto preview=ecm_config::read_stage2(ecm_config::preview_entries(launch.lines,candidate));
                if(preview.execution_device=="cpu"){cpu_worker=candidate;break;}
            }
        }
    }
    const auto cpu_launch=cpu_worker==worker?launch:read_launch_config(config,cpu_worker,s2prod::executable());
    if(device<0) {
        EcmQueueConfig inherited;
        ecm_queue_config_project(launch.lines,launch.path.u8string(),worker,inherited,{"device"});
        device=settings.device>=0?settings.device:inherited.device;
    }
    const auto root=launch.path.parent_path();
    const auto configured_profile=settings.tune_profile.empty()?settings.shared_tune_file:settings.tune_profile;
    const auto stage2_path=stage2_file.empty()?(configured_profile.empty()?fs::path{}:root/fs::u8path(configured_profile)):
        fs::absolute(fs::u8path(stage2_file));
    const auto stage1_path=!stage1_file.empty()?fs::absolute(fs::u8path(stage1_file)):
        settings.stage1_tune_file.empty()?stage2_path:root/fs::u8path(settings.stage1_tune_file);
    std::map<BoundsKey,double> compared;
    if(!eds_file.empty()) {
        std::string hex(mpz_sizeinbase(n.z,16)+1,'\0');
        mpz_get_str(hex.data(),16,n.z);
        hex.pop_back();
        compared=eds_gpu(fs::u8path(eds_file),sha256_text(hex),device_uuid(device),
                         min_repeats?min_repeats:settings.cpu_tune_repeat_min);
    }
    gpu_args.insert(gpu_args.end(),{"--b1",std::to_string(cuda_b1),
        anchor.digits?"--target-factor-digits":"--target-factor-bits",std::to_string(anchor.size)});
    std::vector<char*> pointers;
    for(auto& arg:gpu_args)pointers.push_back(arg.data());
    pointers.push_back(nullptr);
    int code=2;
    if(cuda_width) {
        try {code=gpu(int(gpu_args.size()),pointers.data(),&launch);}
        catch(const std::exception& error) {std::cerr<<"CUDA preplan: "<<error.what()<<'\n';}
    } else {
        std::cout<<"ECM-ELF preplan | "<<target.label(bits)<<" | CPU Edwards AM\n"
                 <<"CUDA Stage2 supports at most "<<ecm_stage2::max_input_bits
                 <<" bits. Showing CPU Stage2 plans for "<<bits<<" bits.\n";
    }

    std::vector<Tier> factor_tiers;
    std::string b2_source=cpu_b2?"--b2":"Auto B2";
    uint64_t b2_ratio=0;
    CpuAutoBounds auto_bounds;
    if(!cpu_b2) {
        // Auto-discovery selects CPU resources only. Bounds follow the requested configuration scope.
        const auto& b2_launch=explicit_cpu_worker?cpu_launch:launch;
        const auto b2_settings=ecm_config::read_stage2(ecm_config::cli_entries(b2_launch.lines,b2_launch.worker,true));
        auto_bounds={b2_settings.auto_min,b2_settings.auto_max};
        cpu_b2=b2_settings.b2;
        if(cpu_b2)b2_source="configured b2";
        else {
            EcmQueueConfig inherited;
            ecm_queue_config_project(b2_launch.lines,b2_launch.path.u8string(),b2_launch.worker,inherited,{});
            b2_ratio=inherited.b2_ratio;
            if(b2_ratio)b2_source="b2_ratio="+std::to_string(b2_ratio);
        }
    }
    std::vector<TierBounds> bounds;
    for(auto size:sizes) {
        const Tier tier{size,use_digits};
        const auto tier_b1=b1?b1:standard_b1(tier);
        if(b2_ratio && tier_b1>(static_cast<uint64_t>(INT64_MAX)-8192)/b2_ratio)
            throw std::runtime_error("b2_ratio multiplication exceeds Stage2 B2 range");
        factor_tiers.push_back(tier);
        bounds.push_back({tier_b1,cpu_b2?cpu_b2:tier_b1*b2_ratio,tier.model_bits()});
    }
    std::map<uint64_t,double> stage1;
    try {stage1=edwards_stage1(launch,stage1_path,device,target.mersenne,bounds);}
    catch(const std::exception& error) {std::cerr<<"Edwards Stage 1 tune: "<<error.what()<<'\n';}
    const auto cpu_profile=!cpu_tune_file.empty()?fs::absolute(fs::u8path(cpu_tune_file)):
        cpu_worker==worker && !stage2_file.empty()?stage2_path:fs::path{};
    const auto forecasts=forecast_gw(cpu_launch,n.z,target.mersenne,bounds,auto_bounds,stage1,memory_mib,threads,cpu_profile);
    print_table(factor_tiers,bounds,forecasts,compared,!eds_file.empty(),cpu_worker,b1!=0,bits,b2_source);
    if(!cuda_width && std::any_of(forecasts.rows.begin(),forecasts.rows.end(),
        [](const auto& row){return row.effective_b2!=0;}))code=0;
    return code;
}
} // namespace ecm_stage2::preplan
