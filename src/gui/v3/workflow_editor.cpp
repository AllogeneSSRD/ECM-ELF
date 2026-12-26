#include <winsock2.h>
#include <ws2tcpip.h>
#include "station.h"
#include "gui_v3_fields.h"
#include <charconv>
#include <cmath>
#include <set>

namespace ecmgui_v3 {
namespace {
std::string section(const Field& field,int worker){
    if(!worker)return field.table;
    return ecm_config::toml_binding_section(field.table,worker);
}
double numeric(std::string_view value){
    double result=0;
    const auto parsed=std::from_chars(value.data(),value.data()+value.size(),result);
    if(parsed.ec!=std::errc{}||parsed.ptr!=value.data()+value.size()||!std::isfinite(result))
        throw std::runtime_error("Expected a finite number.");
    return result;
}
void validate(const Field& field,const std::string& value){
    const std::string_view table=field.table,key=field.key,kind=field.type;
    const ecm_config::Entries entry{{field.key,value}};
    if(kind=="bool")ecm_config::boolean(value,field.key);
    if(kind=="u64")ecm_config::unsigned_integer(value,field.key);
    if(kind=="u32"){std::uint32_t n=0;ecm_config::assign_value(n,value);}
    if(kind=="int"){int n=0;ecm_config::assign_value(n,value);}
    if(kind=="i64"){
        std::int64_t n=0;
        const auto parsed=std::from_chars(value.data(),value.data()+value.size(),n);
        if(parsed.ec!=std::errc{}||parsed.ptr!=value.data()+value.size())
            throw std::runtime_error("Expected an integer.");
    }
    if((field.low[0]||field.high[0])&&value!="auto"&&kind!="string|string_array"){
        const auto v=numeric(value);
        if((field.low[0]&&v<numeric(field.low))||(field.high[0]&&v>numeric(field.high)))
            throw std::runtime_error("Out of range "+std::string(field.domain));
    }
    if(table=="shared"||table=="stage1")ecm_config::read_stage1(entry);
    if(table=="shared"||table=="stage2")ecm_config::read_stage2(entry);
    if(table=="workers.1"){
        if(key=="hardware"&&value!=""&&value!="cpu"&&value!="gpu"&&value!="auto")
            throw std::runtime_error("Invalid hardware.");
        if(key=="gpucurves"&&numeric(value)<0)throw std::runtime_error("Expected a non-negative integer.");
        ecm_config::read_worker(entry);
    }
    if(table=="gui"){
        if(key=="web_bind"){
            IN6_ADDR address{};
            if(InetPtonA(AF_INET,value.c_str(),&address)!=1&&InetPtonA(AF_INET6,value.c_str(),&address)!=1)
                throw std::runtime_error("Use a numeric IPv4 or IPv6 address.");
        }
        if(key=="priority"&&value!="idle"&&value!="below_normal"&&value!="normal"&&value!="above_normal"&&value!="high")
            throw std::runtime_error("Invalid process priority.");
        if(key=="stage2_timing_source"&&value!="auto"&&value!="previous"&&value!="tune")
            throw std::runtime_error("Invalid timing source.");
        ecm_config::read_gui(entry);
    }
}
} // namespace

Value Station::settings(int worker) const{
    Value out;out.type='o';
    Value fields;fields.type='o';
    for(const auto& field:editor_fields){
        const std::string_view table=field.table;
        if((!worker&&table=="workers.1")||(worker&&table=="gui"))continue;
        const auto name=section(field,worker);
        const auto* meta=ecm_config::toml_option(name,field.key);
        if(!meta||(worker&&meta->global_only)||!config.has(name,field.key))continue;
        const std::string id=std::string(field.table)+"."+field.key;
        if(id=="gui.pause_schedule"){
            Value rows;rows.type='a';
            for(const auto& line:ecm_config::toml_string_array(config.get(name,field.key)))
                rows.items.push_back(Value::string(line));
            fields.set(id,Value::string(rows.dump()));
        }else fields.set(id,Value::string(config.display_value(name,field.key)));
    }
    out.set("values",std::move(fields));
    out.set("worker",ecmgui::web_snapshot::number(worker));
    out.set("epoch",Value::string(snapshots_.epoch));
    out.set("version",ecmgui::web_snapshot::number(config.config_version()));
    return out;
}

void Station::create_workflow(const ecm_config::TomlFile& file,const std::string& destination){
    // Validate in the destination directory, then publish without replacing an
    // existing file. The original workflow is never rewritten by Save As.
    const auto dest=std::filesystem::u8path(destination);
    if(!dest.is_absolute()||_wcsicmp(dest.extension().c_str(),L".toml")!=0)
        throw std::runtime_error("Choose an absolute .toml path.");
    const auto scratch=dest.parent_path()/("ecm-"+ecmgui::WorkerWeb::generate_token()+".toml");
    std::string bytes;
    for(const auto& line:file.lines())bytes+=line.raw+"\r\n";
    const auto handle=CreateFileW(scratch.c_str(),GENERIC_WRITE,0,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);
    if(handle==INVALID_HANDLE_VALUE)throw std::runtime_error("Cannot create workflow in this directory.");
    DWORD written=0;
    const bool ok=bytes.size()<=MAXDWORD&&WriteFile(handle,bytes.data(),static_cast<DWORD>(bytes.size()),&written,nullptr)
        &&written==bytes.size()&&FlushFileBuffers(handle);
    CloseHandle(handle);
    try{
        if(!ok)throw std::runtime_error("Cannot write workflow.");
        prepare_workflow(scratch.u8string());
        if(!MoveFileExW(scratch.c_str(),dest.c_str(),MOVEFILE_WRITE_THROUGH))
            throw std::runtime_error("Choose a new filename. Existing files cannot be overwritten.");
    }catch(...){DeleteFileW(scratch.c_str());throw;}
    load(destination,false);
}

void Station::save_settings(const Value& draft,const std::string& destination){
    const auto& edits=draft.get("edits");
    if(edits.type!='a'||(edits.items.empty()&&destination.empty())||edits.items.size()>512)
        throw std::runtime_error("Invalid edit list.");
    const bool schedule_only=edits.items.size()==1&&edits.items.front().get("id").text()=="gui.pause_schedule";
    if(!schedule_only&&controller.busy())throw std::runtime_error("Stop workers before saving workflow changes.");
    if(!refresh_workflow())throw std::runtime_error(status);
    auto candidate=config;
    std::set<std::pair<int,std::string>> seen;
    ecmgui::PauseSchedule schedule;
    std::vector<std::string> rows;
    for(const auto& edit:edits.items){
        const auto id=edit.get("id").text();
        const auto text=edit.get("worker").text();
        int worker=0;
        const auto parsed=std::from_chars(text.data(),text.data()+text.size(),worker);
        const auto& input=edit.get("value");
        if(parsed.ec!=std::errc{}||parsed.ptr!=text.data()+text.size()||worker<0||worker>workflow_worker_count||
           input.type!='s'||input.scalar.size()>65536||input.scalar.find_first_of("\r\n\0",0,3)!=std::string::npos||
           !seen.emplace(worker,id).second)throw std::runtime_error("Invalid editor input.");
        const auto* field=std::find_if(std::begin(editor_fields),std::end(editor_fields),[&](const Field& f){
            return id==std::string(f.table)+"."+f.key;
        });
        if(field==std::end(editor_fields)||(!worker&&std::string_view(field->table)=="workers.1")||
           (worker&&std::string_view(field->table)=="gui"))throw std::runtime_error("Invalid option.");
        const auto name=section(*field,worker);
        const auto* meta=ecm_config::toml_option(name,field->key);
        if(!meta||(worker&&meta->global_only))throw std::runtime_error("Invalid option scope.");
        try {
            auto value=input.scalar;
            if(id=="gui.pause_schedule"){
                const auto list=ecm_results::json::parse(value);
                if(list.type!='a'||list.items.size()>512)throw std::runtime_error("Invalid schedule.");
                for(const auto& row:list.items){
                    if(row.type!='s'||row.scalar.find_first_of("\r\n\0",0,3)!=std::string::npos)
                        throw std::runtime_error("Invalid schedule row.");
                    rows.push_back(row.scalar);
                }
                ecmgui::PauseScheduleError error;
                if(!schedule.parse(rows,error))throw std::runtime_error("Invalid pause rule #"+std::to_string(error.item));
                value=ecm_config::encode_toml_string_array(rows);
            }
            const auto binding=candidate.binding_value(name,field->key,value);
            validate(*field,binding);
            candidate.set(name,field->key,binding);
        }catch(const std::exception& e){throw std::runtime_error(id+" · "+e.what());}
    }
    const int count=ecm_config::configured_workflow_worker_count(candidate.lines(),config_path);
    if(!schedule_only)
        ecmgui::result_paths(candidate.lines(),config_path,std::max(1,count));
    const auto gui=ecm_config::read_gui(ecm_config::section_entries(candidate.lines(),"gui"));
    if(gui.web_https&&(gui.web_tls_cert.empty()||gui.web_tls_key.empty()))
        throw std::runtime_error("HTTPS requires a certificate and key.");
    if(!destination.empty()){
        create_workflow(candidate,destination);
        return;
    }
    std::string error;
    if(!candidate.save(error,&workflow_source_))throw std::runtime_error(error);
    if(schedule_only){
        adopt_workflow(std::move(candidate));
        install_pause_schedule(std::move(schedule),{},rows);
        SYSTEMTIME local{};GetLocalTime(&local);update_pause_schedule(local);
    }else{
        const auto path=config_path;
        load(path,false);
    }
}
} // namespace ecmgui_v3
