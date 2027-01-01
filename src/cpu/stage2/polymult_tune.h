#pragma once
#include "common/tune/table_text.h"
#include "../gwnum/gwnum_fft_tune.h"
#include "ecm/polymult_abi.h"

#include <chrono>
#include <cstring>
#include <iostream>
#include <set>

namespace ecm_pm_tune {
namespace fft=ecm_gw_fft_tune;
namespace fs=std::filesystem;
namespace json=ecm_results::json;
using namespace ecm_pm;
using ecm_tune::polymult_section;

inline bool is_command(std::string_view spec) {
    return spec=="cpu_polymult" || spec.substr(0,13)=="cpu_polymult,";
}

inline constexpr const char* kinds[]={"raw","prepared","monic","low","fold"};
inline constexpr const char* policies[]={"default","toggle_writes","shared_fft"};
inline constexpr const char* columns[]={
    "library","cpu","logical_cpus","p_threads","e_threads","p_smt","e_smt",
    "bits","modulus","threads","fft_length","fft_layout","isa","operation","size","source",
    "policy","planned_mib","samples","seconds","prepare","min_seconds","max_seconds","max_roundoff"};

struct Row {
    std::string build,cpu;
    ecm_cpu_tune::ThreadLayout layout;
    unsigned repeats{};
    Sample sample{};

    auto key()const {
        const auto& s=sample.shape;
        return std::make_tuple(build,cpu,layout.logical_cpus,layout.threads,layout.smt_extra,
            s.bits,s.mersenne,s.threads,sample.fft_length,std::string(s.layout),std::string(s.isa),
            s.kind,s.size,s.source);
    }
};

inline void require(bool valid){
    if(!valid)throw std::runtime_error("Invalid cpu_polymult tune matrix");
}

inline Row decode(const std::vector<std::string>& v){
    Row row;
    auto& m=row.sample;
    auto& s=m.shape;
    size_t i=0;
    const auto str=[&]{
        auto cell=json::parse(v.at(i++));
        require(cell.type=='s' && !cell.scalar.empty() && cell.scalar.find('\0')==std::string::npos);
        return cell.scalar;
    };
    const auto u=[&]{return static_cast<unsigned>(fft::integer(v.at(i++),UINT32_MAX));};
    const auto real=[&]{return fft::real(v.at(i++));};
    const auto label=[&](const auto& names){
        const auto name=str();
        const auto it=std::find(std::begin(names),std::end(names),name);
        require(it!=std::end(names));
        return it-std::begin(names);
    };
    row.build=str();row.cpu=str();row.layout.logical_cpus=str();
    row.layout.threads={u(),u()};row.layout.smt_extra={u(),u()};
    s.bits=u();
    const auto modulus=str();
    require(modulus=="mersenne" || modulus=="general");
    s.mersenne=modulus=="mersenne";s.threads=u();m.fft_length=u();
    const auto name=str(),isa=str();
    require(name.size()<sizeof(s.layout) && isa.size()<sizeof(s.isa));
    std::memcpy(s.layout,name.c_str(),name.size()+1);
    std::memcpy(s.isa,isa.c_str(),isa.size()+1);
    s.kind=static_cast<Kind>(label(kinds));s.size=u();s.source=u();
    m.policy=static_cast<Policy>(label(policies));m.planned_mib=u();row.repeats=u();
    m.seconds=real();m.prepare=real();m.min_seconds=real();m.max_seconds=real();m.roundoff=real();
    require(s.bits>=1024 && s.bits<=1048576 && s.threads && s.threads<=256 &&
        s.threads==uint64_t(row.layout.threads[0])+row.layout.threads[1] && m.fft_length &&
        s.size>=1024 && s.size<=16777216 && s.source>=2 && s.source<=s.size &&
        (s.kind<=prepared || s.size==s.source) && m.planned_mib &&
        row.repeats>=3 && row.repeats<=31 && row.repeats%2 &&
        m.min_seconds>0 && m.min_seconds<=m.seconds && m.seconds<=m.max_seconds &&
        m.max_seconds<86400 && m.prepare>=0 && m.prepare<86400 && (m.prepare>0)==(s.kind==prepared) &&
        m.roundoff>=0 && m.roundoff<=.40 &&
        (m.policy!=shared_fft || (s.kind>=monic && s.size>=8192 && s.threads>1)) &&
        (m.policy!=toggle_writes || s.kind!=fold));
    return row;
}

struct Profile {
    std::vector<Row> rows;
    size_t begin=std::string::npos,end=0;
};

inline Profile parse(const std::string& bytes){
    Profile result;
    bool active=false,format=false,matrix=false,header=false,done=false;
    for(size_t at=bytes.compare(0,3,"\xef\xbb\xbf")==0?3:0;at<bytes.size();){
        const auto newline=bytes.find('\n',at);
        auto line=bytes.substr(at,newline-at);
        line=ecm_config::trim(line.substr(0,ecm_config::toml_comment_offset(line)));
        if(fft::is_tune_section(line)){
            if(active){require(done);result.end=at;}
            active=fft::has_tune_header(line,polymult_section);
            if(active){require(result.begin==bytes.npos);result.begin=at;}
        }else if(active && !line.empty()){
            require(!done);
            if(!format){require(line=="format = 1");format=true;}
            else if(!matrix){require(line=="matrix = [");matrix=true;}
            else if(line=="]"){require(header);done=true;}
            else{
                if(line.back()==',')line.pop_back();
                auto cells=ecm_tune::read_matrix_row(line);
                require(cells.size()==std::size(columns));
                if(!header){
                    for(size_t i=0;i<cells.size();++i)require(cells[i]==json::quote(columns[i]));
                    header=true;
                }else result.rows.push_back(decode(cells));
            }
        }
        at=newline==bytes.npos?bytes.size():newline+1;
    }
    if(active){require(done);result.end=bytes.size();}
    return result;
}

inline void persist(const fs::path& path,const std::vector<Row>& batch){
    ecm_io::TuneFileWriter writer(path);
    auto bytes=writer.read().value_or("");
    auto p=parse(bytes);
    // Replace the entire paired trial, never combine best times across runs.
    const auto key=batch.front().key();
    auto& rows=p.rows;
    rows.erase(std::remove_if(rows.begin(),rows.end(),[&](const Row& row){return row.key()==key;}),rows.end());
    rows.insert(rows.end(),batch.begin(),batch.end());
    std::vector<std::vector<std::string>> matrix(1);
    for(auto column:columns)matrix.front().push_back(json::quote(column));
    for(const auto& row:rows){
        using std::to_string;
        using fft::numeric;
        using json::quote;
        const auto& l=row.layout;
        const auto& m=row.sample;
        const auto& s=m.shape;
        matrix.push_back({quote(row.build),quote(row.cpu),quote(l.logical_cpus),
            to_string(l.threads[0]),to_string(l.threads[1]),to_string(l.smt_extra[0]),to_string(l.smt_extra[1]),
            to_string(s.bits),quote(s.mersenne?"mersenne":"general"),to_string(s.threads),to_string(m.fft_length),
            quote(s.layout),quote(s.isa),quote(kinds[s.kind]),to_string(s.size),to_string(s.source),
            quote(policies[m.policy]),to_string(m.planned_mib),to_string(row.repeats),
            numeric(m.seconds),numeric(m.prepare),numeric(m.min_seconds),numeric(m.max_seconds),numeric(m.roundoff)});
    }
    std::ostringstream out;
    out<<polymult_section<<"\nformat = 1\n";
    ecm_tune::write_aligned_matrix(out,matrix);
    if(p.begin==bytes.npos)bytes+=(bytes.empty()?"":"\n\n")+out.str();
    else bytes.replace(p.begin,p.end-p.begin,out.str()+"\n");
    writer.write(bytes);
}

inline std::vector<Sample> select(const fs::path& path,const char* build,const char* cpu,
                                 const ecm_cpu_tune::ThreadLayout& layout){
    const auto bytes=ecm_io::read_tune_file(path);
    if(!bytes || bytes->find(polymult_section)==bytes->npos)return {};
    std::map<decltype(Row{}.key()),std::map<Policy,Sample>> groups;
    for(const auto& row:parse(*bytes).rows){
        if(row.cpu!=cpu || row.build!=build || row.layout.threads!=layout.threads ||
           row.layout.smt_extra!=layout.smt_extra || row.layout.logical_cpus!=layout.logical_cpus)continue;
        require(groups[row.key()].emplace(row.sample.policy,row.sample).second);
    }
    std::vector<Sample> result;
    for(const auto& entry:groups){
        const auto& trials=entry.second;
        if(!trials.count(standard))continue;
        auto best=trials.at(standard);
        const auto score=[](const Sample& x){return x.seconds+x.prepare/2;};
        const auto threshold=.95*score(best);
        for(const auto& pair:trials){
            const auto& trial=pair.second;
            if(score(trial)<threshold && score(trial)<score(best) &&
               trial.max_seconds<=1.25*trial.min_seconds)best=trial;
        }
        best.baseline=trials.at(standard).seconds;
        result.push_back(best);
    }
    return result;
}

struct PlanOptions {
    uint64_t b1=0,d=0;
    std::set<uint64_t> endpoints;
    std::string backend="both",known;
    bool preview=false,resume=true;
    double seconds=0;

    void bounds(const std::string& value){
        constexpr uint64_t cap=(uint64_t{1}<<61)-1;
        for(const auto& item:fft::fields(value,':')){
            const auto parts=fft::fields(item,'-');
            const auto first=fft::integer(parts.front(),cap),last=fft::integer(parts.back(),cap);
            if(parts.size()>2 || !first || last<first)throw std::runtime_error("Expected b2=N[:N...] or b2=low-high");
            endpoints.insert(first);endpoints.insert(last);
            // Same initial log grid as Auto B2. Keep integer endpoints exact.
            if(first<last)for(int i=1;i<8;++i)
                endpoints.insert(uint64_t(std::llround(first*std::pow(double(last)/first,i/8.))));
        }
    }
};

struct Job {
    Row row;
    Bounds bounds{};
    std::vector<ecm_gw_fft_layout> layouts;
    double work=0;
    unsigned plans=0;
};

// Accumulate expected convolution work, not seconds. No extrapolated price
// or planning-only row can enter the persistent, measured matrix.
class Jobs {
    std::map<decltype(Row{}.key()),Job> jobs;
public:
    void add(Row base,const Geometry& p,Bounds bounds,const std::vector<ecm_gw_fft_layout>& layouts,bool cache){
        auto& m=base.sample;
        auto& k=m.shape;
        m.fft_length=p.fft_length;
        std::memcpy(k.layout,p.layout,sizeof(k.layout));
        std::memcpy(k.isa,p.isa,sizeof(k.isa));
        const auto include=[&](Kind kind,uint64_t size,uint64_t source,double calls){
            if(size<1024 || size>16777216 || calls<=0)return;
            k.kind=kind;k.size=uint32_t(size);k.source=uint32_t(source);
            auto [it,inserted]=jobs.try_emplace(base.key());
            auto& job=it->second;
            if(inserted){job.row=base;job.bounds=bounds;job.layouts=layouts;}
            const double length=kind<=prepared?double(size):2.*size;
            job.work+=calls*length*std::log2(length)*(kind==fold?3.:1.);
            ++job.plans;
        };
        if(p.length){
            const auto full=p.terms/(p.length-p.degree+1);
            const bool reuse=cache && p.cache && full>=2;
            // Keep an uncached comparison even for a cached production plan.
            include(raw,p.length,p.degree,reuse?1.:double(full));
            if(reuse)include(prepared,p.length,p.degree,double(full));
        }else{
            const auto full=p.terms/p.degree,tail=p.terms%p.degree;
            const auto merges=[&](uint64_t width){return double(full+1)*(p.degree/(2*width))+tail/(2*width);};
            // The first full G block initializes H without a polynomial fold.
            include(fold,p.degree,p.degree,full?double(full-1)+double(tail!=0):0.);
            include(low,p.degree,p.degree,1);
            for(uint64_t w=1024;w<p.degree;w*=2){
                include(monic,w,w,merges(w)+(p.degree%(2*w)>w?double(full+1)*.5:0.));
                include(low,w,w,1.+(p.degree-w>=w)+2.*(p.degree/(2*w)));
            }
        }
    }
    std::vector<Job> ordered()const {
        std::vector<Job> result;
        for(const auto& item:jobs)result.push_back(item.second);
        std::stable_sort(result.begin(),result.end(),[](const Job& a,const Job& b){return a.work>b.work;});
        return result;
    }
};

inline void publish(const fs::path& path,const Row& base,Sample* results,int n){
    std::vector<Row> batch;
    for(int i=0;i<n;++i){
        auto& row=batch.emplace_back(base);
        const auto& m=row.sample=results[i];
        const auto& s=m.shape;
        std::cout<<"cpu_polymult: bits="<<s.bits<<" threads="<<s.threads<<" "<<kinds[s.kind]<<" "<<s.size<<"x"<<s.source
                 <<" "<<policies[m.policy]<<" seconds="<<m.seconds<<" prepare="<<m.prepare
                 <<" MiB="<<m.planned_mib<<" maxerr="<<m.roundoff<<std::endl;
    }
    persist(path,batch);
}

#ifdef _WIN32
inline int execute_jobs(const PlanOptions& options,const Jobs& jobs,Automatic automatic,const fs::path& path,
                        const std::string& affinity,fft::AffinityRestore& restore,unsigned memory){
    auto order=jobs.ordered();
    if(order.empty())throw std::runtime_error("No large polymult operations in admitted plans");
    std::set<decltype(Row{}.key())> complete;
    if(options.resume)for(const auto& row:parse(ecm_io::read_tune_file(path).value_or("")).rows)
        if(row.sample.policy==standard && row.repeats>=order.front().row.repeats)complete.insert(row.key());
    unsigned rank=0,done=0,reused=0,skipped=0;
    for(const auto& job:order){
        const auto& k=job.row.sample.shape;
        reused+=unsigned(complete.count(job.row.key()));
        std::cout<<"polymult_job: rank="<<++rank<<" bits="<<k.bits<<" threads="<<k.threads<<" op="<<kinds[k.kind]
                 <<" size="<<k.size<<" source="<<k.source<<" fft="<<job.row.sample.fft_length
                 <<" plans="<<job.plans<<" work="<<job.work<<" reuse="<<complete.count(job.row.key())<<'\n';
    }
    if(options.preview)return 0;
    const auto start=std::chrono::steady_clock::now();
    unsigned bound=0;
    for(const auto& job:order){
        if(complete.count(job.row.key()))continue;
        if((done || skipped) && options.seconds>0 &&
           std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()>=options.seconds)break;
        const auto& row=job.row;
        const auto& k=row.sample.shape;
        if(bound!=k.threads){
            if(!restore.restore())throw std::runtime_error("Cannot restore CPU affinity");
            uint64_t actual=k.threads;
            const auto layout=ecm_cpu_tune::bind_worker(affinity,actual,false);
            if(!layout || actual!=k.threads || layout->logical_cpus!=row.layout.logical_cpus)
                throw std::runtime_error("CPU affinity changed after polymult preflight");
            bound=k.threads;
        }
        const Request request{k.bits,k.mersenne,k.threads,row.repeats,memory,k.kind,k.size,k.source,
                              job.layouts.data(),uint32_t(job.layouts.size())};
        Geometry plan{};
        Sample results[3]{};
        char error[512]{};
        int n=automatic(&request,&job.bounds,&plan,results,3,error,sizeof(error));
        if(n<0 && std::string_view(error).find("CPU polymult exceeds memory_mib")==0){
            std::cout<<"polymult_skip: "<<kinds[k.kind]<<" "<<k.size<<" "<<error<<'\n';
            ++skipped;continue;
        }
        if(n<=0 || n>3)throw std::runtime_error(std::string(kinds[k.kind])+" size="+std::to_string(k.size)+" "+error);
        Row check=row;check.sample=results[0];
        if(check.key()!=row.key())throw std::runtime_error("CPU polymult FFT changed after preflight");
        publish(path,row,results,n);
        ++done;
    }
    std::cout<<"polymult_summary: jobs="<<rank<<" measured="<<done<<" reused="<<reused
             <<" skipped="<<skipped<<" pending="<<(rank-done-reused-skipped)<<'\n';
    return done || reused?0:1;
}
#endif

inline int run(const std::string& spec,const fs::path& directory,const fs::path& path,const std::string& affinity){
#ifdef _WIN32
    try{
        if(path.empty() || ecm_config::trim(affinity)=="none")
            throw std::runtime_error("CPU polymult requires a tune file and bound CPU pool");
        std::vector<unsigned> bits{17807},threads{4};
        std::vector<std::tuple<Kind,unsigned,unsigned>> shapes;
        unsigned repeats=3,memory=4060,native=1,cache=1;
        PlanOptions options;
        std::set<std::string> seen;
        const auto number=[](const std::string& value,unsigned lo,unsigned hi){
            const auto n=fft::integer(value,hi);
            if(n<lo)throw std::runtime_error("CPU polymult value out of range: "+value);
            return static_cast<unsigned>(n);
        };
        auto args=fft::fields(spec,',');
        for(size_t i=1;i<args.size();++i){
            const auto kv=fft::fields(args[i],'=');
            if(kv.size()!=2 || !seen.insert(kv[0]).second)throw std::runtime_error("Expected unique cpu_polymult key=value");
            const auto& key=kv[0];
            const auto& value=kv[1];
            if(key=="bits" || key=="threads"){
                auto& list=key=="bits"?bits:threads;
                list.clear();
                for(const auto& v:fft::fields(value,':'))
                    list.push_back(key=="bits"?number(v,1024,1048576):number(v,1,256));
            }else if(key=="repeat"){
                repeats=number(value,3,31);
                if(!(repeats%2))throw std::runtime_error("CPU polymult repeat must be odd");
            }else if(key=="b1")options.b1=fft::integer(value,(uint64_t{1}<<61)-1);
            else if(key=="b2")options.bounds(value);
            else if(key=="d")options.d=fft::integer(value,INT32_MAX);
            else if(key=="known")options.known=value;
            else if(key=="backend" && (value=="both" || value=="gwpoly" || value=="eds-gw"))options.backend=value;
            else if(key=="preview")options.preview=number(value,0,1)!=0;
            else if(key=="resume")options.resume=number(value,0,1)!=0;
            else if(key=="time"){
                options.seconds=fft::real(value);
                if(options.seconds<=0)throw std::runtime_error("CPU polymult time must be positive");
            }else if(key=="memory_mib")memory=number(value,1,1048576);
            else if(key=="cache")cache=number(value,0,1);
            else if(key=="modulus" && (value=="mersenne" || value=="general"))native=value=="mersenne";
            else if(key=="eds"){
                for(const auto& v:fft::fields(value,':')){
                    auto pair=fft::fields(v,'x');
                    if(pair.size()!=2)throw std::runtime_error("Expected eds=Lxphi[:Lxphi...]");
                    const auto s=number(pair[0],1024,16777216),h=number(pair[1],2,s);
                    for(auto kind:{raw,prepared})shapes.emplace_back(kind,s,h);
                }
            }else if(key=="tree"){
                for(const auto& v:fft::fields(value,':')){
                    const auto s=number(v,1024,4194304);
                    for(auto kind:{monic,low,fold})shapes.emplace_back(kind,s,s);
                }
            }else throw std::runtime_error("Invalid cpu_polymult option: "+args[i]);
        }
        const bool automatic_mode=seen.count("b1") || seen.count("b2") || seen.count("d") || seen.count("known") ||
            seen.count("backend") || seen.count("preview") || seen.count("resume") || seen.count("time");
        if(automatic_mode && (options.b1<2 || options.endpoints.empty() || *options.endpoints.begin()<=options.b1 ||
            !shapes.empty() || (!options.known.empty() && (!native || bits.size()!=1))))
            throw std::runtime_error("Automatic cpu_polymult requires b1 and b2>b1, no explicit eds/tree, known requires one Mersenne width");
        if(shapes.empty() && !automatic_mode)shapes={{raw,102400,34560},{prepared,102400,34560},
            {monic,16384,16384},{low,16384,16384},{fold,16384,16384}};
        const auto dll=fs::absolute(directory/L"gwnum.dll");
        const auto module=LoadLibraryExW(dll.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!module)throw std::runtime_error("Cannot load adjacent gwnum.dll");
        struct Module {HMODULE handle;~Module(){FreeLibrary(handle);}} loaded{module};
        if(const auto set_isa=reinterpret_cast<uint32_t(*)(uint32_t)>(
               GetProcAddress(module,ECM_GWNUM_SET_CPU_ISA_MASK_SYMBOL)))
            (void)set_isa(ecm_platform::current_cpu_isa_allowed_mask());
        const auto get=reinterpret_cast<ecm_gw_stage2_get_api_fn>(GetProcAddress(module,"ecm_gw_stage2_get_api"));
        const auto measure=reinterpret_cast<Measure>(GetProcAddress(module,"ecm_gw_polymult_measure_v1"));
        const auto api=get?get(1):nullptr;
        if(!api || api->abi!=1 || api->size<sizeof(*api) || !api->cpu || !api->build || !measure)
            throw std::runtime_error("Adjacent gwnum.dll lacks the CPU polymult benchmark API");
        parse(ecm_io::read_tune_file(path).value_or(""));
        fft::AffinityRestore restore;
        Jobs jobs;
        const auto automatic=reinterpret_cast<Automatic>(GetProcAddress(module,"ecm_gw_polymult_auto_v1"));
        if(automatic_mode && !automatic)throw std::runtime_error("Adjacent gwnum.dll lacks polymult planning support");
        bool saved=false;
        for(auto t:threads){
            if(!restore.restore())throw std::runtime_error("Cannot restore CPU affinity");
            uint64_t actual=t;
            const auto layout=ecm_cpu_tune::bind_worker(affinity,actual);
            if(!layout || actual!=t)continue;
            std::vector<ecm_gw_fft_layout> layouts;
            if(native)if(const auto fft_api=fft::plugin_api(module))layouts=fft::select(path,*fft_api,*layout,t);
            Row base{api->build,api->cpu,*layout,repeats,{}};
            if(automatic_mode)for(auto width:bits)for(auto b2:options.endpoints)for(auto kind:{raw,monic}){
                const bool eds=kind==raw;
                const auto* backend=eds?"eds-gw":"gwpoly";
                if(options.backend!="both" && options.backend!=backend)continue;
                if(!eds && b2>1000000000000000ull)continue;
                Request request{width,native,t,repeats,memory,kind,0,0,layouts.data(),uint32_t(layouts.size())};
                const Bounds bounds{options.b1,b2,options.d,options.known.empty()?nullptr:options.known.c_str()};
                Geometry plan{};
                char error[512]{};
                const auto status=automatic(&request,&bounds,&plan,nullptr,0,error,sizeof(error));
                if(status<0){
                    if(std::string_view(error).find("memory budget")==std::string_view::npos)
                        throw std::runtime_error(error);
                    std::cout<<"polymult_skip: "<<backend<<" bits="<<width<<" B2="<<b2<<" "<<error<<'\n';
                    continue;
                }
                std::cout<<"polymult_plan: backend="<<backend<<" bits="<<width<<" threads="<<t<<" B1="<<options.b1
                         <<" B2="<<b2<<" D="<<plan.d<<(eds?" phi=":" P=")<<plan.degree<<" L="<<plan.length
                         <<" lanes="<<plan.lanes<<" cache="<<plan.cache<<" terms="<<plan.terms
                         <<" fft="<<plan.fft_length<<" MiB="<<plan.planned_mib<<'\n';
                base.sample.shape={width,native,t,kind,0,0};
                jobs.add(base,plan,bounds,layouts,cache!=0);
            }
            for(auto width:bits)for(const auto& [kind,s,h]:shapes){
                if(kind==prepared && !cache)continue;
                Request request{width,native,t,repeats,memory,kind,s,h,layouts.data(),uint32_t(layouts.size())};
                char error[512]{};
                Sample results[3]{};
                const int n=measure(&request,results,3,error,sizeof(error));
                if(n<=0 || n>3)throw std::runtime_error(std::string(kinds[kind])+" size="+std::to_string(s)+" "+error);
                publish(path,base,results,n);
                saved=true;
            }
        }
        if(automatic_mode)return execute_jobs(options,jobs,automatic,path,affinity,restore,memory);
        if(!saved)throw std::runtime_error("No requested CPU polymult thread count is available");
        return 0;
    }catch(const std::exception& e){std::cerr<<"CPU polymult: "<<e.what()<<'\n';return 1;}
#else
    (void)spec;(void)directory;(void)path;(void)affinity;
    std::cerr<<"CPU polymult tuning requires Windows\n";return 1;
#endif
}
}
