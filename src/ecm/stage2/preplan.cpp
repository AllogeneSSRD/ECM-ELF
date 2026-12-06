#include "preplan.h"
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
    FreeLibrary(dll);
    if(ok) {
        std::string text;
        constexpr std::string_view hex="0123456789abcdef";
        for(auto byte:value.bytes){text+=hex[byte>>4];text+=hex[byte&15];}
        return text;
    }
#endif
    return {};
}

std::map<uint64_t,double> edwards_stage1(const LaunchConfig& launch,const fs::path& path,
                                         int device,unsigned exponent,const std::vector<StandardBounds>& bounds) {
    std::map<uint64_t,double> times;
    if (!exponent || path.empty() || !fs::is_regular_file(path)) return times;
    ecm_config::Stage1Values stage1;
    if (fs::is_regular_file(launch.path)) {
        std::vector<ecm_config::TomlLine> lines;
        if (!ecm_config::read_toml(launch.path.string(),lines,ecm_config::TomlReadMode::Stage1,
                nullptr,nullptr,launch.worker)) throw std::runtime_error("cannot read Stage1 tune configuration");
        stage1=ecm_config::read_stage1(ecm_config::cli_entries(lines,launch.worker));
        device=stage1.device;
    }
    const auto uuid=device_uuid(device);
    if (uuid.empty()) return times;
    const auto snapshot=ecm_io::read_tune_file(path);
    if (!snapshot) return times;
    const auto profile=pt::Profile::parse(*snapshot);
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

std::string bound_text(uint64_t value) {
    if(!value)return "-";
    auto digits=std::to_string(value);
    if(digits.size()<=6)return digits;
    const auto end=digits.find_last_not_of('0')+1;
    if(end>4)return digits;
    return digits.substr(0,1)+(end>1?"."+digits.substr(1,end-1):"")+"e"+std::to_string(digits.size()-1);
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

void print_table(const std::vector<Tier>& sizes,const std::vector<StandardBounds>& bounds,
                 const std::vector<GwForecast>& forecasts,const std::map<uint64_t,double>& stage1,
                 const std::map<BoundsKey,double>& eds,bool shared_b1,unsigned bits) {
    constexpr int widths[]={7,8,13,19,9,12,12,12,10};
    const auto line=[&](const std::array<std::string,9>& cells) {
        for (size_t i=0;i<cells.size();++i)std::cout<<std::setw(widths[i])<<cells[i];
        std::cout<<'\n';
    };
    const bool digits=sizes.front().digits;
    std::cout<<"\nFactor tiers | Edwards AM | baseline GWNUM (gwpoly) | compare EDS GPU\n\n";
    line({digits?"Digits":"Digits~",digits?"Bits~":"Bits",shared_b1?"B1":"Std B1","B2","RAM GB",
        "Curves","ET Stage2","ET Total","EDS/GW"});
    std::map<std::string,std::string> refused;
    size_t missing_gw=0,missing_stage1=0,missing_eds=0;
    for (size_t i=0;i<sizes.size();++i) {
        const auto tier=sizes[i];
        const auto bound=bounds[i];
        const auto& gw=forecasts[i];
        const auto found=stage1.find(bound.b1);
        const auto gpu=eds.find({bound.b1,gw.effective_b2});
        // The two-stage Edwards estimate uses an approximate effective divisor
        // of 32 from the repository's pooled AM smoothness study.
        const double p=gw.effective_b2 && tier.log2_factor()<bits ?
            probability::success(double(bound.b1),double(gw.effective_b2),tier.model_bits(),std::log(32.)) : 0;
        const auto expected=p>0?1./p:0;
        const bool with_stage1=found!=stage1.end();
        const auto size_text=std::to_string(tier.size);
        line({digits?size_text:fixed(tier.standard_digits(),1),digits?fixed(tier.log2_factor(),1):size_text,
            bound_text(bound.b1),gw.effective_b2?bound_text(gw.effective_b2):bound_text(bound.b2)+(bound.b2?"*":""),
            gw.effective_b2?fixed(gw.memory_mib*1048576./1e9,2):"-",curves_text(expected),
            duration(expected*gw.seconds),duration(gw.seconds>0 && with_stage1?expected*(gw.seconds+found->second):0),
            gw.seconds>0 && gpu!=eds.end()?fixed(gpu->second/gw.seconds,2)+"x":"-"});
        if(!gw.unavailable.empty()) {
            auto& labels=refused[gw.unavailable];
            labels+=(labels.empty()?"":", ")+size_text;
        }
        if(gw.effective_b2) {
            missing_gw+=!(gw.seconds>0);
            missing_stage1+=!with_stage1;
            missing_eds+=gpu==eds.end();
        }
    }
    std::cout<<"\nET = GWNUM expected time if a factor of the displayed size exists. EDS/GW compares Stage 2 seconds per curve.\n"
             <<"Curves use the Edwards AM semismooth estimate. RAM GB uses decimal GB.\n";
    if(!refused.empty())std::cout<<"* B2 shown as requested where no GWNUM plan was admitted.\n";
    for(const auto& reason:refused)std::cout<<"  "<<reason.second<<(digits?" digits: ":" bits: ")<<reason.first<<'\n';
    if(missing_gw)std::cout<<"  "<<missing_gw<<" admitted tiers lack matching GWNUM Stage 2 timings.\n";
    if(missing_stage1)std::cout<<"  "<<missing_stage1<<" admitted tiers lack matching Edwards Stage 1 throughput.\n";
    if(missing_eds)std::cout<<"  "<<missing_eds<<" admitted tiers lack comparable EDS GPU timings.\n";
}
} // namespace

int run(int argc,char** argv,GpuEntry gpu) {
    std::vector<std::string> gpu_args{argv[0],"--preplan","--gpu-backend","cuda","--log-level","quiet"};
    std::string config, stage1_file, stage2_file, eds_file, display;
    Target target;
    Tier anchor;
    int worker=1,device=-1;
    uint64_t b1=0,memory_mib=0,threads=0;
    bool use_digits=true,has_display=false;
    const std::set<std::string_view> forwarded{"--d","--auto-min-b2","--auto-max-b2","--auto-stage2-ratio-min",
        "--auto-stage2-ratio-max","--stage2-ratio-adjust","--arena-mb","--batch-mb","--owner-budget-mb",
        "--short-calibration","--short-calibration-seconds","--tune-min-repeats","--b2-round-chain","--lcm"};
    for(int i=1;i<argc;++i) {
        const std::string_view key=argv[i];
        if(key=="--preplan")continue;
        if(key=="--help" || key=="-h") {
            std::cout<<"ecm stage2 --preplan (--mersenne P | --number N) [--b1 B1]\n"
                     <<"  [--param auto|e|m0|m1|m2|m3]\n"
                     <<"  [--factor-digits LIST | --factor-bits LIST] [--target-factor-digits N | --target-factor-bits N]\n"
                     <<"  [--config FILE] [--worker N] [--device N] [--memory-mib GWNUM_MiB] [--threads GWNUM_THREADS]\n"
                     <<"  [--tune-profile FILE.toml] [--stage1-tune-file FILE.toml] [--eds-gpu-tune-file FILE.jsonl]\n"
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
        if(key=="--threads" || key=="--memory-mib") {
            const auto count=integer(value);
            if(!count || count>(key=="--threads"?1024u:1048576u))throw std::invalid_argument("invalid "+std::string(key));
            (key=="--threads"?threads:memory_mib)=count;continue;
        }
        if(key=="--eds-gpu-tune-file") {eds_file=value;continue;}
        if(key=="--param") {curve_param(value);gpu_args.emplace_back(key);gpu_args.push_back(value);continue;}
        if(key=="--target" || key=="--gpu-backend") {
            if(value!=(key=="--target"?"gpu":"cuda") && value!="auto")throw std::invalid_argument("preplan summary requires CUDA");
            continue;
        }
        if(key=="--mersenne") {
            const auto exponent=integer(value);
            if(exponent<4 || exponent>65536)throw std::invalid_argument("--mersenne requires 4..65536");
            target.mersenne=unsigned(exponent);
        } else if(key=="--number")target.number=value;
        else if(key=="--config")config=value;
        else if(key=="--worker")worker=launch_worker(value);
        else if(key=="--device") {
            const auto index=integer(value);
            if(index>INT_MAX)throw std::invalid_argument("invalid CUDA device");
            device=int(index);
        } else if(key=="--stage1-tune-file")stage1_file=value;
        else if(key=="--tune-profile")stage2_file=value;
        else if(!forwarded.count(key))throw std::invalid_argument("unsupported preplan option "+std::string(key));
        gpu_args.emplace_back(key);
        gpu_args.push_back(value);
    }
    if((target.mersenne!=0)==!target.number.empty())throw std::invalid_argument("choose --mersenne or --number");
    s2prod::Big n;
    target.load(n.z);
    const auto bits=unsigned(mpz_sizeinbase(n.z,2));
    std::string hex(mpz_sizeinbase(n.z,16)+1,'\0');
    mpz_get_str(hex.data(),16,n.z);
    hex.pop_back();
    const auto sizes=tiers(has_display?display:"35:70:5",use_digits);
    if(!anchor.size)anchor=has_display?Tier{sizes.front(),use_digits}:Tier{40,true};
    if(anchor.log2_factor()>=bits)throw std::invalid_argument("target factor must be smaller than the modulus width");
    const auto cuda_b1=b1?b1:standard_bounds(anchor).b1;
    if(!cuda_b1)throw std::invalid_argument("supply --b1 for a target outside the standard tiers");
    const auto launch=read_launch_config(config,worker,s2prod::executable());
    const auto settings=ecm_config::read_stage2(ecm_config::cli_entries(launch.lines,worker,true));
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
    const auto compared=eds_gpu(fs::u8path(eds_file),sha256_text(hex),device_uuid(device),settings.tune_min_repeats);
    gpu_args.insert(gpu_args.end(),{"--b1",std::to_string(cuda_b1),
        anchor.digits?"--target-factor-digits":"--target-factor-bits",std::to_string(anchor.size)});
    std::vector<char*> pointers;
    for(auto& arg:gpu_args)pointers.push_back(arg.data());
    pointers.push_back(nullptr);
    int code=2;
    try {code=gpu(int(gpu_args.size()),pointers.data(),&launch);}
    catch(const std::exception& error) {std::cerr<<"CUDA preplan: "<<error.what()<<'\n';}

    std::vector<Tier> factor_tiers;
    std::vector<StandardBounds> bounds;
    for(auto size:sizes) {
        const Tier tier{size,use_digits};
        auto preset=standard_bounds(tier);
        if(b1)preset.b1=b1;
        factor_tiers.push_back(tier);
        bounds.push_back(preset);
    }
    std::map<uint64_t,double> stage1;
    try {stage1=edwards_stage1(launch,stage1_path,device,target.mersenne,bounds);}
    catch(const std::exception& error) {std::cerr<<"Edwards Stage 1 tune: "<<error.what()<<'\n';}
    const auto forecasts=forecast_gw(launch,n.z,hex,target.mersenne,bounds,memory_mib,threads,stage2_path);
    print_table(factor_tiers,bounds,forecasts,stage1,compared,b1!=0,bits);
    return code;
}
} // namespace ecm_stage2::preplan
