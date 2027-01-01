#include "worker_controller.h"
#include "worker_proc.h"
#include "io/toml_file.h"
#include "ecm/platform/gpu_worker.h"
#include "../../../src/io/generated/ecm_config_generated.h"
#include <windows.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <type_traits>
namespace fs=std::filesystem;
using namespace ecmgui;
static int checks=0,scenarios=0;
static void check(bool yes,const char *message){if(!yes)throw std::runtime_error(message);++checks;}
static std::string quoted(const std::string &s){std::ostringstream out;out<<std::quoted(s);return out.str();}
static std::string value(int argc,char **argv,const char *key){for(int i=1;i+1<argc;++i)if(std::string(argv[i])==key)return argv[i+1];return {};}
static bool contains(const std::vector<std::string> &lines,const std::string &text){for(const auto &v:lines)if(v.find(text)!=v.npos)return true;return false;}
static int child(int argc,char **argv) {
    std::cout.setf(std::ios::unitbuf);
    const auto scenario=value(argc,argv,"--controller-fixture");
    const auto stop1=value(argc,argv,"--stage1-stop-handle"),stop2=value(argc,argv,"--stage2-stop-handle");
    const bool stage2=!stop2.empty();
    std::cout<<"ECM-ELF 0.0.0 ("<<(stage2?"Stage2":"Stage1")<<")\n";
    if(scenario=="stage-cli") {
        const std::string stage=stage2?"stage2":"stage1";
        if(argc<2 || argv[1]!=stage || (stop1.empty()==stop2.empty()))return 7;
        const auto event=reinterpret_cast<HANDLE>(static_cast<uintptr_t>(std::stoull(stage2?stop2:stop1)));
        if(WaitForSingleObject(event,0)!=WAIT_TIMEOUT)return 7;
        std::cout<<(stage2?"stage2_complete: curves_this_run=0 invalid_tasks=0\n":
                            "===== queue done, 0 task(s) processed =====\n");
        return 0;
    }
    if(scenario=="crash")return 9;
    if(scenario=="old"){std::cout<<"No input number on stdin\n";return 1;}
    if(scenario=="counter-replay") {
        std::ifstream input(fs::u8path(value(argc,argv,"--replay")));
        std::cout<<input.rdbuf();
        return input.bad()?2:0;
    }
    if(scenario=="counter-stream") {
        const auto wait=[](const char* file){
            const auto deadline=mono_ms()+10000;
            while(!fs::exists(file)&&mono_ms()<deadline)Sleep(5);
            if(!fs::exists(file))throw std::runtime_error("counter stream wait timed out");
        };
        if(stage2){
            std::cout<<"stage2_plan: save=f.save requested=960 available=960 completed=0 B2=1000 D=210\n"
                "curve_start: 1/960 record=1 sigma=26 B1=20\n"
                "stage2_result: record=1 sigma=26 B1=20 result={\"status\":\"F\",\"factors\":[\"101\"]}\n"
                "curve_done: 1/960 record=1 completed=1 wall=1\n";
            wait("next-output");
            std::cout<<"stage2_result: record=1 sigma=26 B1=20 result={\"status\":\"F\",\"factors\":[\"101\"]}\n"
                "task_done: requested=960 available=960 completed=960\n"
                "stage2_complete: curves_this_run=960 invalid_tasks=0\n";
        }else{
            std::cout<<"START: ECMSTAGE1=first\ncurve 0 sigma=26 -> factor found\n"
                "factor[0]=101 curve=0 sigma=26\nFACTOR FOUND aid=N/A task=first\n"
                "stage1_task_done: processed=1\n";
            wait("next-output");
            std::cout<<"factor[0]=101 curve=0 sigma=26\nstage1_task_done: processed=1\n"
                "START: ECMSTAGE1=second\nfactor[0]=101 curve=0 sigma=27\n"
                "factor[1]=103 curve=1 sigma=28\nFACTOR FOUND aid=N/A task=second\n"
                "stage1_task_done: processed=2\n===== queue done, 2 task(s) processed =====\n";
        }
        return 0;
    }
    if(scenario=="stage1-metadata") {
        std::cout<<"START: ECMSTAGE1=first\n"
            "Stage1 execution: curve=ed param=e backend=ntt ntt_type=weighted ntt_length=32 naf=0\n";
        const auto deadline=mono_ms()+5000;
        while(!fs::exists("next-task") && mono_ms()<deadline)Sleep(5);
        std::cout<<"START: ECMSTAGE1=second\n===== queue done, 2 task(s) processed =====\n";
        return 0;
    }
    if(scenario=="queue-step") {
        const auto queue=fs::u8path(value(argc,argv,"--queue"));std::ifstream in(queue);std::string first,rest,line;
        std::getline(in,first);while(std::getline(in,line))rest+=line+'\n';in.close();
        std::cout<<"START: "<<first<<'\n';
        if(!stage2)std::cout<<"factor[0]=101 curve=0 sigma=26 param=0 curve_model=mont execution_target=gpu\n";
        {std::ofstream out(queue);out<<rest;}
        if(stage2)std::cout<<"task_done: requested=1 available=1 completed=1\nstage2_complete: curves_this_run=1 invalid_tasks=0\n";
        else std::cout<<"===== queue done, 1 task(s) processed =====\n";
        return 0;
    }
    if(scenario=="resumed")std::cout<<"Resuming from checkpoint: 23.8% complete (s_partial=1/4)\n";
    else std::cout<<"START: fixture task\nGPU: [====>   ] 42.0%  100, +50 bits (~1.25 s/curve) elapsed 1.0s remaining 1.0s\n";
    if(scenario=="checkpoint" || scenario=="stage2-stop") {
        const auto token=stage2?stop2:stop1;
        HANDLE event=reinterpret_cast<HANDLE>(static_cast<uintptr_t>(std::stoull(token)));
        if(WaitForSingleObject(event,10000)!=WAIT_OBJECT_0)return 7;
        if(!stage2){{std::ofstream out(".m0_s1_m127_20.ckpt");out<<"fixture";}std::cout<<"Checkpoint saved: fixture\n";}
        std::this_thread::sleep_for(std::chrono::milliseconds(600));
        if(stage2)std::cout<<"stage2_stopped: curves_this_run=1 invalid_tasks=0\n";
        return 1;
    }
    if(scenario=="ok") {std::cout<<"===== queue done, 0 task(s) processed =====\n";return 0;}
    for(;;)std::this_thread::sleep_for(std::chrono::milliseconds(20));
}
struct Fixture {
    fs::path directory,queue,config;
    ecm_config::TomlFile ini;
    WorkerController controller{ini};
    WorkerSettings settings;
    std::vector<std::string> trace;
    std::vector<WorkerNotice> notices;
    Fixture(const fs::path &root,const fs::path &self,const std::string &name,const std::string &scenario,
            bool stage2=false,int autostart=0):directory(root/name) {
        ++scenarios;
        fs::create_directories(directory/"bin");
        const auto exe=directory/"bin/fixture.exe";fs::copy_file(self,exe);
        queue=directory/"worktodo.txt";{std::ofstream out(queue);out<<(stage2?"ECMSTAGE2=fixture\n":"ECMSTAGE1=fixture\n");}
        config=directory/"ecm.toml";
        const auto args="--controller-fixture "+scenario+" --queue \""+queue.string()+"\"";
        {std::ofstream out(config);out<<"config_version=4\n[shared]\nworktodo_file="
            <<quoted(queue.string())<<"\n"
            // The queue-step fixture consumes exactly the first line on each invocation.
            <<(scenario=="queue-step" ? "queue_order=\"file_order\"\n" : "")
            <<"[worker.1]\nautostart="
            <<(autostart?"true":"false")<<"\nextra_args="<<quoted(args)<<"\n";}
        std::string error;const bool loaded=ini.load(config.string(),error);check(loaded,error.c_str());
        settings.ini_path=config.string();
        settings.worker_exe=settings.stage2_exe=exe.string();
        settings.priority="normal";settings.exit_confirm="ask";
        settings.num_workers=1;settings.graceful_stop_ms=3000;
        controller.set_sinks([this](const std::string &line){trace.push_back(line);},[this](const WorkerNotice &notice){notices.push_back(notice);});
        controller.configure(settings);
        if(controller.workers().size()!=1)throw std::runtime_error("Controller fixture must own exactly one Worker");
    }
    void wait(const std::function<bool()> &done,int milliseconds=5000) {
        const auto deadline=mono_ms()+milliseconds;
        while(mono_ms()<deadline){controller.tick();if(done())return;std::this_thread::sleep_for(std::chrono::milliseconds(5));}
        std::cerr<<"Controller timeout: "<<directory.string()<<" tasks="<<view().tasks_done<<" hits="<<view().hits<<'\n';
        for(const auto& line:view().raw)std::cerr<<line<<'\n';
        throw std::runtime_error("Controller wait timed out");
    }
    const WorkerView &view()const{return controller.workers().front();}
    ~Fixture(){std::ofstream out(directory/"trace.log");for(const auto &line:trace)out<<line<<'\n';}
};
static int real_workers(const fs::path &config,const std::string &stage1,const std::string &stage2) {
    ecm_config::TomlFile ini;std::string error;const bool loaded=ini.load(config.string(),error);check(loaded,error.c_str());
    WorkerController controller(ini);std::vector<std::string> trace;
    controller.set_sinks([&](const std::string &line){trace.push_back(line);std::cout<<line<<std::endl;},{});
    WorkerSettings settings;
    settings.ini_path=config.string();settings.worker_exe=stage1;settings.stage2_exe=stage2;
    settings.priority="normal";settings.exit_confirm="stop";
    settings.num_workers=1;settings.graceful_stop_ms=5000;
    controller.configure(settings);
    const auto check_stage_command=[](const WorkerView& worker) {
        auto prefix=worker.exe;
        if(ecm_gpu::has_worker_marker(fs::u8path(worker.exe),"ecm_stage_cli_worker"))
            prefix+=worker.stage2?" stage2":" stage1";
        check(worker.command_line().rfind(prefix+" --config ",0)==0,"actual worker CLI prefix is incorrect");
    };
    check_stage_command(controller.workers().front());
    const auto cfg=ecm_config::read_stage1(ecm_config::cli_entries(ini.lines(),1,true));
    const auto queue=fs::u8path(cfg.worktodo);controller.start_all();const auto deadline=mono_ms()+60000;
    for(;;) {
        controller.tick();const auto &w=controller.workers().front();
        if(w.state()==WorkerRunState::Error || w.state()==WorkerRunState::Restarting) {
            for(const auto &line:w.raw)std::cerr<<line<<'\n';
            throw std::runtime_error("actual worker failed: "+w.state_text());
        }
        if(w.state()==WorkerRunState::QueueEmpty && fs::file_size(queue)==0)break;
        check(mono_ms()<deadline,"actual workers timed out");std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const auto &w=controller.workers().front();
    for(const auto &line:w.raw)std::cout<<"captured: "<<line<<'\n';
    check(w.stage2 && contains(trace,"dispatch ECMSTAGE2"),"actual mixed queue did not switch stages");
    check(w.application_version.rfind("ECM-ELF ",0)==0,"actual worker banner missing");
    check_stage_command(w);
    std::cout<<"{\"passed\":true,\"actual_workers\":2,\"gui_window\":false,\"queue_empty\":true,\"stage1_to_stage2\":true}\n";
    return 0;
}
int main(int argc,char **argv) {
    try {
        if(!value(argc,argv,"--worker").empty())return child(argc,argv);
        if(argc==4 && std::string(argv[1])=="--counter-replay") {
            const auto root=fs::absolute(argv[2]),self=fs::absolute(argv[0]);
            Fixture f(root,self,"counter-replay","counter-replay");
            f.ini.set("workers.1","extra_args","--controller-fixture counter-replay --replay \""+fs::absolute(argv[3]).string()+"\"");
            f.controller.configure(f.settings);
            check(f.controller.start(1),"counter replay start failed");
            f.wait([&]{return !f.controller.busy();});
            std::cout<<"{\"tasks_done\":"<<f.view().tasks_done<<",\"hits\":"<<f.view().hits<<"}\n";
            check(f.view().tasks_done==1&&f.view().hits==1,"one completed task with one factor must display 1 / 1");
            return 0;
        }
        if(argc==5 && std::string(argv[1])=="--real")return real_workers(fs::absolute(argv[2]),argv[3],argv[4]);
        check(argc==2,"expected fresh output directory");const auto root=fs::absolute(argv[1]),self=fs::absolute(argv[0]);
        check(!fs::exists(root),"output must be fresh");fs::create_directories(root);
        static_assert(std::is_const_v<std::remove_reference_t<decltype(std::declval<WorkerController &>().workers()[0])>>);
        for(const bool stage2:{false,true}) {
            ++scenarios;
            WorkerProc worker;
            WorkerSpawn spawn;
            spawn.exe=self.string();
            spawn.working_dir=root.string();
            spawn.extra_args={"--controller-fixture","stage-cli"};
            spawn.stage2=stage2;
            spawn.stage_cli=true;
            worker.configure(spawn,WorkerLimits{});
            std::string error;
            check(worker.start(error),error.c_str());
            const auto deadline=mono_ms()+5000;
            while(worker.running() && mono_ms()<deadline) {
                worker.poll(mono_ms());
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            check(worker.state()==WorkerRunState::QueueEmpty,"stage CLI prefix or inherited stop handle is incorrect");
        }
        for(const bool stage2:{false,true}) {
            Fixture f(root,self,stage2?"live-edit-stage2":"live-edit-stage1","counter-stream",stage2);
            check(f.controller.start(1),"live config fixture start failed");
            f.wait([&]{return f.view().hits==1;});
            const auto previous=f.view().command_line();
            auto wrong=f.settings;
            ++wrong.num_workers;
            bool rejected=false;
            try{f.controller.stage_launch_settings(wrong,{0});}catch(const std::runtime_error&){rejected=true;}
            check(rejected,"staged edit changed the worker count");
            f.ini.set("workers.1","extra_args","--controller-fixture ok");
            f.controller.stage_launch_settings(f.settings,{stage2?0:1});
            f.controller.tick();
            check(f.view().running() && f.view().command_line()==previous,
                  "staged edit changed an active worker");
            {std::ofstream next(fs::u8path(f.view().working_dir)/"next-output");next<<"next";}
            f.wait([&]{return f.view().state()==WorkerRunState::QueueEmpty;});
            const auto tasks=f.view().tasks_done,hits=f.view().hits;
            check(f.controller.start(1),"staged worker restart failed");
            check(f.view().command_line().find("--controller-fixture ok")!=std::string::npos,
                  "same-stage restart used stale arguments");
            f.wait([&]{return f.view().state()==WorkerRunState::QueueEmpty;});
            check(f.view().tasks_done==tasks && f.view().hits==hits &&
                  contains(f.view().raw,stage2?"stage2_plan:":"START: ECMSTAGE1=first"),
                  "staged restart reset worker counters or logs");
        }
        {
            Fixture f(root,self,"live-edit-cancel","checkpoint");
            f.controller.suppress_autostart();
            check(f.controller.start(1),"pending edit stop fixture failed");
            f.wait([&]{return !f.view().task.empty();});
            f.ini.set("workers.1","autostart","1");
            f.ini.set("workers.1","extra_args","--controller-fixture ok");
            f.controller.stage_launch_settings(f.settings,{1});
            f.controller.request_stop(1);
            const auto deadline=f.controller.stop_deadline(f.view());
            f.controller.begin_graceful_exit();
            f.controller.stop_all();
            f.controller.cancel_close();
            check(f.view().stop_requested && f.controller.stop_deadline(f.view())==deadline,
                  "cancel changed pending worker stop");
            f.wait([&]{return !f.controller.busy()&&!f.view().stop_requested;});
            f.controller.tick();
            check(!f.controller.quit_requested() && !f.controller.busy() &&
                  f.view().state()==WorkerRunState::Stopped && !contains(f.trace,"autostart pid="),
                  "pending edit restarted a stopped worker after cancel");
            check(f.controller.start(1) && f.view().autostart,"next manual start lost staged settings");
            f.wait([&]{return f.view().state()==WorkerRunState::QueueEmpty;});
        }
        {
            Fixture f(root,self,"counter-stage1","counter-stream");
            check(f.controller.start(1),"Stage1 counter fixture start failed");
            f.wait([&]{return contains(f.view().events,"stage1_task_done: processed=1");});
            check(f.view().running()&&f.view().tasks_done==1&&f.view().hits==1,"Stage1 live counters double-counted a factor or lost task completion");
            {std::ofstream next(fs::u8path(f.view().working_dir)/"next-output");next<<"next";}
            f.wait([&]{return f.view().state()==WorkerRunState::QueueEmpty;});
            check(f.view().tasks_done==2&&f.view().hits==3,"Stage1 summary/duplicate events changed task or factor totals");
            check(f.controller.start(1),"Stage1 counter restart failed");
            f.wait([&]{return f.view().state()==WorkerRunState::QueueEmpty;});
            check(f.view().tasks_done==4&&f.view().hits==6,"counter accumulation lost a manual restart");
        }
        {
            Fixture f(root,self,"counter-stage2","counter-stream",true);
            check(f.controller.start(1),"Stage2 counter fixture start failed");
            f.wait([&]{return f.view().hits==1;});
            check(f.view().tasks_done==0,"completed curve was counted as a completed task");
            {std::ofstream next(fs::u8path(f.view().working_dir)/"next-output");next<<"next";}
            f.wait([&]{return f.view().state()==WorkerRunState::QueueEmpty;});
            check(f.view().tasks_done==1&&f.view().hits==1,"Stage2 repeated factor or curve total inflated counters");
        }
        {
            Fixture f(root,self,"stage1-metadata","stage1-metadata");
            check(f.controller.start(1),"Stage1 metadata fixture start failed");
            f.wait([&]{return f.view().stage1_execution.valid();});
            check(f.view().task=="ECMSTAGE1=first" && f.view().stage1_execution.backend=="ntt",
                  "Stage1 execution details did not follow the current task");
            {std::ofstream next(f.directory/"bin"/"next-task");next<<"next";}
            f.wait([&]{return f.view().task=="ECMSTAGE1=second";});
            check(!f.view().stage1_execution.valid(),"Stage1 details leaked into the following task");
        }
        {
            Fixture f(root,self,"stage-args","ok");
            f.ini.set("workers.1","stage1_extra_args","--stage-one 7");
            f.ini.set("workers.1","stage2_extra_args","--stage-two 9");
            f.controller.configure(f.settings);
            const auto stage1=f.view().command_line();
            check(stage1.rfind(f.view().exe+" --config ",0)==0 &&
                  stage1.find("--controller-fixture ok")!=stage1.npos &&
                  stage1.find("--stage-one 7")!=stage1.npos && stage1.find("--stage-two")==stage1.npos,
                  "Stage1 received the wrong additional arguments");
            {std::ofstream out(f.queue);out<<"[Worker #1]\n[unrelated header]\nECMSTAGE2=fixture\n";}
            check(f.controller.start(1),"shared queue selection failed to launch Stage2");
            f.wait([&]{return f.view().state()==WorkerRunState::QueueEmpty;});
            const auto stage2=f.view().command_line();
            check(f.view().stage2 && stage2.rfind(f.view().exe+" --config ",0)==0 &&
                  stage2.find("--controller-fixture ok")!=stage2.npos &&
                  stage2.find("--stage-two 9")!=stage2.npos && stage2.find("--stage-one")==stage2.npos,
                  "Stage2 received the wrong additional arguments");
        }
        {
            Fixture f(root,self,"reserved-args","ok");
            f.ini.set("workers.1","stage1_extra_args","--worker 2 --config other.toml");
            f.controller.configure(f.settings);
            check(!f.controller.start(1) && f.view().state_text().find("stage1_extra_args: --worker")!=std::string::npos,
                  "Stage1 accepted a worker override");
            f.ini.set("workers.1","stage1_extra_args","");
            f.ini.set("workers.1","extra_args","--config=other.toml");
            f.controller.configure(f.settings);
            check(!f.controller.start(1) && f.view().state_text().find("extra_args: --config")!=std::string::npos,
                  "shared arguments accepted a config override");
            f.ini.set("workers.1","extra_args","");
            f.ini.set("workers.1","stage2_extra_args","\"--worktodo\" elsewhere.txt");
            {std::ofstream out(f.queue);out<<"ECMSTAGE2=fixture\n";}
            f.controller.configure(f.settings);
            check(!f.controller.start(1) && f.view().state_text().find("stage2_extra_args: --worktodo")!=std::string::npos,
                  "Stage2 accepted a queue override");
        }
        {
            Fixture f(root,self,"autostart","ok",false,1);
            f.wait([&]{return f.view().state()==WorkerRunState::QueueEmpty;});
            const auto size=f.trace.size();for(int i=0;i<5;++i)f.controller.tick();
            check(f.trace.size()==size,"autostart repeated after queue completion");
            check(contains(f.trace,"autostart pid="),"autostart trace missing");
            check(f.view().progress_lines==1 && f.view().progress.valid && f.view().hist_s_per_curve.size()==1,"progress merge changed");
            check(f.view().application_version=="ECM-ELF 0.0.0","worker version lost");
            check(f.view().working_dir==(f.directory/"bin").string(),"Stage1 cwd changed");
        }
        {
            Fixture f(root,self,"checkpoint","checkpoint");check(f.controller.start(1),"start failed");
            f.wait([&]{return !f.view().task.empty();});
            bool rejected=false;try{f.controller.configure(f.settings);}catch(const std::runtime_error &){rejected=true;}
            check(rejected && f.view().running(),"reconfiguration changed active ownership");
            f.controller.request_stop(1);
            f.wait([&]{return contains(f.trace,"checkpoint file updated");});
            check(f.view().running(),"checkpoint notice killed the worker");
            f.wait([&]{return !f.view().stop_requested && !f.view().running();});
            check(f.view().state()==WorkerRunState::Stopped && !contains(f.trace,"stop timeout"),"normal checkpoint exit changed");
        }
        {
            Fixture f(root,self,"stage2","stage2-stop",true);check(f.controller.start(1),"Stage2 start failed");
            f.wait([&]{return !f.view().task.empty();});
            check(f.view().stage2 && f.view().working_dir==f.directory.string(),"Stage2 cwd/dispatch changed");
            check(f.view().command_line().find("--gui-events")!=std::string::npos,"Stage2 events missing");
            f.controller.request_stop(1);f.wait([&]{return !f.view().stop_requested && !f.view().running();});
            check(contains(f.trace,"finishing current Stage2 curve") && !contains(f.trace,"stop timeout"),"Stage2 graceful stop changed");
        }
        {
            Fixture f(root,self,"timeout","hang");f.settings.graceful_stop_ms=100;f.controller.configure(f.settings);
            check(f.controller.start(1),"hang start failed");f.controller.request_stop(1);
            f.wait([&]{return !f.view().running();});check(contains(f.trace,"stop timeout"),"stop deadline not enforced");
        }
        {
            Fixture f(root,self,"close-pending","hang");
            f.settings.graceful_stop_ms=350;f.controller.configure(f.settings);
            check(f.controller.start(1),"pending stop start failed");
            f.controller.request_stop(1);
            const auto until=f.controller.stop_deadline(f.view());
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            f.controller.begin_graceful_exit();
            const auto deadline=f.controller.exit_deadline();
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            f.controller.begin_graceful_exit();
            check(until==f.controller.stop_deadline(f.view()) && deadline==f.controller.exit_deadline(),
                  "close postponed a pending stop");
            f.wait([&]{return f.controller.quit_requested();});
            check(!f.controller.busy(),"timeout left a running worker");
        }
        {
            Fixture f(root,self,"close-restart","crash");
            check(f.controller.start(1),"restart close start failed");
            f.wait([&]{return f.view().state()==WorkerRunState::Restarting;});
            f.controller.begin_graceful_exit();
            f.wait([&]{return f.controller.quit_requested();});
            check(!f.controller.busy() && f.view().state()==WorkerRunState::Stopped,
                  "exit did not cancel restart");
        }
        {
            Fixture f(root,self,"close-before-autostart","ok",false,1);
            f.controller.begin_graceful_exit();
            f.controller.tick();
            check(f.controller.quit_requested() && !f.controller.busy(),"autostart ran during shutdown");
        }
        {
            Fixture f(root,self,"close","hang");check(f.controller.start(1),"close start failed");
            check(!f.controller.request_close() && f.controller.exit_phase()==WorkerController::ExitPhase::Confirm,"close confirmation lost");
            f.controller.cancel_close();check(f.controller.exit_phase()==WorkerController::ExitPhase::Idle && f.view().running(),"cancel killed worker");
            f.controller.force_close();check(f.controller.quit_requested() && !f.view().running(),"force close failed");
        }
        {
            Fixture f(root,self,"graceful-close","checkpoint");f.settings.exit_confirm="stop";f.controller.configure(f.settings);
            check(f.controller.start(1),"graceful close start failed");f.wait([&]{return !f.view().task.empty();});
            check(!f.controller.request_close(),"graceful close returned early");f.wait([&]{return f.controller.quit_requested();});
            check(!f.view().running() && !contains(f.trace,"stop timeout"),"graceful close did not wait for exit");
        }
        {
            Fixture f(root,self,"restart","crash");check(f.controller.start(1),"crash start failed");
            f.wait([&]{return f.view().state()==WorkerRunState::Restarting;});
            bool rejected=false;try{f.controller.configure(f.settings);}catch(const std::runtime_error &){rejected=true;}
            check(rejected,"restarting worker reconfigured");f.controller.request_stop(1);
            check(f.view().state()==WorkerRunState::Stopped && !f.controller.busy(),"restart cancellation changed");
        }
        {
            Fixture f(root,self,"resumed","resumed");check(f.controller.start(1),"resume start failed");
            f.wait([&]{return f.view().resume_pct>0;});check(f.view().resume_pct==23.8 && !f.view().progress.valid,"resume projection changed");f.controller.force_close();
        }
        {
            Fixture f(root,self,"old","old");check(f.controller.start(1),"old start failed");
            f.wait([&]{return f.view().old_driver;});check(!f.notices.empty() && f.notices.back().kind==WorkerNotice::Kind::OldDriver,"old driver notice lost");f.controller.force_close();
        }
        {
            Fixture f(root,self,"mixed","queue-step");{std::ofstream out(f.queue);out<<"ECMSTAGE1=first\nECMSTAGE2=second\nECMSTAGE1=third\n";}
            f.controller.start_all();f.wait([&]{return f.view().state()==WorkerRunState::QueueEmpty && fs::file_size(f.queue)==0;});
            check(contains(f.trace,"dispatch ECMSTAGE2") && contains(f.trace,"dispatch ECMSTAGE1"),"mixed queue phase switch lost");
            check(f.view().hits==2 && f.view().tasks_done==3 && !f.view().events.empty(),"retained counters changed across phases");
            int changed=0;for(const auto &n:f.notices)changed+=n.kind==WorkerNotice::Kind::StageChanged;
            check(changed==2,"duplicate mixed dispatch");
        }
        std::cout<<"{\"passed\":true,\"checks\":"<<checks<<",\"scenarios\":"<<scenarios<<",\"gpu_devices\":0}\n";return 0;
    }catch(const std::exception &e){std::cerr<<"Controller test: "<<e.what()<<'\n';return 1;}
}
