#include <winsock2.h>
#include <ws2tcpip.h>
#include "station.h"
#include "gui_v3_fields.h"
#include <charconv>
#include <cmath>
#include <set>

namespace ecmgui_v3 {
namespace {
// These fields define active queue ownership, which workers may consume it, and
// the completion/result files shared with the archive. Changing them requires
// reopening the workflow with no running or retrying processes.
constexpr const char* locked_while_busy[]={
    "shared.workflow_worker_count","shared.worktodo","shared.skip","shared.shared_finished_file",
    "stage1.stage1_submission_file","stage2.stage2_submission_file",
    "stage1.stage1_results_file","stage2.stage2_results_file"
};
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
    if((field.low[0]||field.high[0])&&value!="auto"&&kind!="bool"&&kind!="string|string_array"){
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

void Station::sync_launch_settings(DraftConflict drafts){
    ecm_config::TomlFile disk;
    ecmgui::FileStamp stamp;
    if(!read_changed_workflow(disk,stamp))return;
    const auto source=disk.workflow_source();
    if(source==workflow_source_){
        // Only the PrimeNet synchronization timestamp or the file stamp changed.
        config.replay_edits(disk);
        config=std::move(disk);
        config_stamp=stamp;
        return;
    }
    if(config.dirty())throw std::runtime_error("Save or reload workflow changes before starting workers.");
    if(drafts){
        const auto conflict=drafts(nullptr);
        if(!conflict.empty())throw std::runtime_error(conflict);
    }
    const auto launch=worker_settings(disk,config_path);
    // This callback can run inside the controller's iteration. Never resize its
    // Worker collection or replace a queue lease during a retry or handoff.
    if(launch.num_workers!=workflow_worker_count)
        throw std::runtime_error("Worker count changed. Reload the workflow before starting workers.");
    const bool in_use=owns_worker_queues()||controller.busy();
    bool paths_changed=false;
    for(const auto& field:editor_fields){
        const auto id=std::string(field.table)+"."+field.key;
        if(std::find(std::begin(locked_while_busy),std::end(locked_while_busy),id)==std::end(locked_while_busy))
            continue;
        for(int n=0;n<=workflow_worker_count;++n){
            const auto table=section(field,n);
            if(config.has(table,field.key)==disk.has(table,field.key) &&
               config.get(table,field.key)==disk.get(table,field.key))continue;
            if(in_use)throw std::runtime_error("Stop workers before changing this option: "+id);
            paths_changed=true;
        }
    }
    if(config.get("gui","pause_schedule","[]")!=disk.get("gui","pause_schedule","[]"))
        throw std::runtime_error("Pause schedule changed. Reload the workflow before starting workers.");
    ecmgui::ResultStore updated_results;
    if(paths_changed)updated_results.set_paths(ecmgui::result_paths(disk.lines(),config_path,workflow_worker_count));
    std::set<int> scopes;
    for(int n=1;n<=workflow_worker_count;++n){
        const auto table="workers."+std::to_string(n);
        if(config.get(table,"autostart")!=disk.get(table,"autostart"))primenet_resumable_.erase(n);
        if(ecm_config::preview_entries(config.lines(),n)!=ecm_config::preview_entries(disk.lines(),n) ||
           ecm_config::section_entries(config.lines(),table)!=ecm_config::section_entries(disk.lines(),table))
            scopes.insert(n);
    }
    for(const auto* key:{"exe","stage2_exe","priority"})
        if(config.get("gui",key)!=disk.get("gui",key))scopes.insert(0);
    controller.stage_launch_settings(launch,scopes);
    if(paths_changed){
        results=std::move(updated_results);
        archive_.clear();
        next_results_=0;
    }
    config=std::move(disk);
    workflow_source_=source;
    config_stamp=stamp;
    ++external_revision_;
    next_snapshot_=0;
}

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
    Value locked;locked.type='a';
    for(const auto* id:locked_while_busy)locked.items.push_back(Value::string(id));
    out.set("lockedWhileBusy",std::move(locked));
    out.set("worker",ecmgui::web_snapshot::number(worker));
    out.set("epoch",Value::string(snapshots_.epoch));
    out.set("external_revision",ecmgui::web_snapshot::number(external_revision_));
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
    if(draft.get("external_revision").text("0")!=std::to_string(external_revision_))
        throw std::runtime_error("Workflow changed externally. Reload before saving.");
    const auto& edits=draft.get("edits");
    if(edits.type!='a'||(edits.items.empty()&&destination.empty())||edits.items.size()>512)
        throw std::runtime_error("Invalid edit list.");
    const bool schedule_only=edits.items.size()==1&&edits.items.front().get("id").text()=="gui.pause_schedule";
    const bool busy=controller.busy();
    if(busy&&!destination.empty())throw std::runtime_error("Stop workers before switching workflows.");
    if(!refresh_workflow())throw std::runtime_error(status);
    auto candidate=config;
    std::set<std::pair<int,std::string>> seen;
    std::set<int> launch_scopes;
    bool apply_window=false,apply_web=false;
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
        if(busy&&std::find(std::begin(locked_while_busy),std::end(locked_while_busy),id)!=std::end(locked_while_busy))
            throw std::runtime_error("Stop workers before changing this option: "+id);
        if(id.rfind("gui.window_",0)==0)apply_window=true;
        if(id.rfind("gui.web_",0)==0)apply_web=true;
        if(id.rfind("gui.",0)!=0||id=="gui.exe"||id=="gui.stage2_exe"||id=="gui.priority")
            launch_scopes.insert(worker);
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
    std::optional<WindowSettings> window;
    if(apply_window)window=window_settings(candidate);
    std::optional<ecmgui::WorkerSettings> launch;
    if(busy&&(!launch_scopes.empty()||seen.count({0,"gui.graceful_stop_ms"}))){
        launch=worker_settings(candidate,config_path);
        if(launch->num_workers!=workflow_worker_count)
            throw std::runtime_error("Stop workers before changing this option: shared.workflow_worker_count");
    }
    const bool listen=apply_web&&gui.web_autostart!=ecm_config::read_gui(
        ecm_config::section_entries(config.lines(),"gui")).web_autostart?gui.web_autostart:web_.running();
    std::string error;
    if(!candidate.save(error,&workflow_source_))throw std::runtime_error(error);
    if(schedule_only||busy){
        // Retain leases, task history, telemetry and the current workflow identity.
        // Never start or stop a process solely to refresh its launch parameters.
        adopt_workflow(std::move(candidate));
        if(launch){
            controller.stage_launch_settings(*launch,launch_scopes);
            controller.refresh_names();
            // A changed startup preference must not retain an old PrimeNet
            // resume authorization. Only a subsequent start may grant it again.
            for(const auto& edit:seen)
                if(edit.second=="workers.1.autostart")primenet_resumable_.erase(edit.first);
        }
        if(window)pending_window_=window;
        if(seen.count({0,"gui.pause_schedule"})){
            install_pause_schedule(std::move(schedule),{},rows);
            SYSTEMTIME local{};GetLocalTime(&local);update_pause_schedule(local);
        }
        if(apply_web){
            configure_web(listen&&!options_.no_web);
            if(!web_error_.empty())post_notice(web_error_);
        }
    }else{
        const auto path=config_path;
        load(path,false,apply_window);
    }
}
} // namespace ecmgui_v3
