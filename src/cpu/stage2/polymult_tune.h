#pragma once
#include "../gwnum/gwnum_fft_tune.h"
#include "ecm/polymult_abi.h"

#include <cstring>
#include <iostream>
#include <set>

namespace ecm_pm_tune {
namespace fft=ecm_gw_fft_tune;
namespace fs=std::filesystem;
namespace json=ecm_results::json;
using namespace ecm_pm;
using ecm_stage2::tune::polymult_section;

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
        s.size>=1024 && s.size<=4194304 && s.source>=2 && s.source<=s.size &&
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
                auto cells=ecm_stage2::tune::read_matrix_row(line);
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
    ecm_stage2::tune::write_aligned_matrix(out,matrix);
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

inline int run(const std::string& spec,const fs::path& directory,const fs::path& path,const std::string& affinity){
#ifdef _WIN32
    try{
        if(path.empty() || ecm_config::trim(affinity)=="none")
            throw std::runtime_error("CPU polymult requires a tune file and bound CPU pool");
        std::vector<unsigned> bits{17807},threads{4};
        std::vector<std::tuple<Kind,unsigned,unsigned>> shapes;
        unsigned repeats=3,memory=4060,native=1,cache=1;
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
            }else if(key=="memory_mib")memory=number(value,1,1048576);
            else if(key=="cache")cache=number(value,0,1);
            else if(key=="modulus" && (value=="mersenne" || value=="general"))native=value=="mersenne";
            else if(key=="eds"){
                for(const auto& v:fft::fields(value,':')){
                    auto pair=fft::fields(v,'x');
                    if(pair.size()!=2)throw std::runtime_error("Expected eds=Lxphi[:Lxphi...]");
                    const auto s=number(pair[0],1024,4194304),h=number(pair[1],2,s);
                    for(auto kind:{raw,prepared})shapes.emplace_back(kind,s,h);
                }
            }else if(key=="tree"){
                for(const auto& v:fft::fields(value,':')){
                    const auto s=number(v,1024,4194304);
                    for(auto kind:{monic,low,fold})shapes.emplace_back(kind,s,s);
                }
            }else throw std::runtime_error("Invalid cpu_polymult option: "+args[i]);
        }
        if(shapes.empty())shapes={{raw,102400,34560},{prepared,102400,34560},
            {monic,16384,16384},{low,16384,16384},{fold,16384,16384}};
        const auto dll=fs::absolute(directory/L"gwnum.dll");
        const auto module=LoadLibraryExW(dll.c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_SYSTEM32);
        if(!module)throw std::runtime_error("Cannot load adjacent gwnum.dll");
        struct Module {HMODULE handle;~Module(){FreeLibrary(handle);}} loaded{module};
        const auto get=reinterpret_cast<ecm_gw_stage2_get_api_fn>(GetProcAddress(module,"ecm_gw_stage2_get_api"));
        const auto measure=reinterpret_cast<Measure>(GetProcAddress(module,"ecm_gw_polymult_measure_v1"));
        const auto api=get?get(1):nullptr;
        if(!api || api->abi!=1 || api->size<sizeof(*api) || !api->cpu || !api->build || !measure)
            throw std::runtime_error("Adjacent gwnum.dll lacks the CPU polymult benchmark API");
        parse(ecm_io::read_tune_file(path).value_or(""));
        fft::AffinityRestore restore;
        bool saved=false;
        for(auto t:threads){
            if(!restore.restore())throw std::runtime_error("Cannot restore CPU affinity");
            uint64_t actual=t;
            const auto layout=ecm_cpu_tune::bind_worker(affinity,actual);
            if(!layout || actual!=t)continue;
            std::vector<ecm_gw_fft_layout> layouts;
            if(native)if(const auto fft_api=fft::plugin_api(module))layouts=fft::select(path,*fft_api,*layout,t);
            for(auto width:bits)for(const auto& [kind,s,h]:shapes){
                if(kind==prepared && !cache)continue;
                Request request{width,native,t,repeats,memory,kind,s,h,layouts.data(),uint32_t(layouts.size())};
                char error[512]{};
                Sample results[3]{};
                const int n=measure(&request,results,3,error,sizeof(error));
                if(n<=0 || n>3)throw std::runtime_error(std::string(kinds[kind])+" size="+std::to_string(s)+" "+error);
                std::vector<Row> batch;
                for(int i=0;i<n;++i){
                    const auto& m=results[i];
                    batch.push_back({api->build,api->cpu,*layout,repeats,m});
                    std::cout<<"cpu_polymult: bits="<<width<<" threads="<<t<<" "<<kinds[kind]<<" "<<s<<"x"<<h
                             <<" "<<policies[m.policy]<<" seconds="<<m.seconds<<" prepare="<<m.prepare
                             <<" MiB="<<m.planned_mib<<" maxerr="<<m.roundoff<<std::endl;
                }
                persist(path,batch);
                saved=true;
            }
        }
        if(!saved)throw std::runtime_error("No requested CPU polymult thread count is available");
        return 0;
    }catch(const std::exception& e){std::cerr<<"CPU polymult: "<<e.what()<<'\n';return 1;}
#else
    (void)spec;(void)directory;(void)path;(void)affinity;
    std::cerr<<"CPU polymult tuning requires Windows\n";return 1;
#endif
}
}
