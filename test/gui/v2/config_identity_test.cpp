#include "gui/shared/config_preview.h"
#include "../../../src/gui/v2/version.h"
#include "../../../include/ecm/platform/program_version.h"
#include "../../../src/gui/v2/generated/business_options.h"
#include "../../../src/io/toml_file.h"
#include "../../../src/io/generated/ecm_config_generated.h"
#include "../../../src/io/worktodo_selection.h"
#include <sstream>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

static void require(bool valid,const char* message) {
    if(!valid)throw std::runtime_error(message);
}
static std::string read_text(const std::filesystem::path& path) {
    std::ifstream input(path);
    return {std::istreambuf_iterator<char>(input), {}};
}
int main(int argc,char** argv) {
    try {
        if(argc==3 && std::string(argv[1])=="--read") {
            ecm_config::TomlFile config;std::string error;
            if(!config.load(argv[2],error))throw std::runtime_error(error);
            const auto workers=std::max(1,ecm_config::configured_workflow_worker_count(config.lines(),config.path()));
            std::cout<<"Workflow accepted; workers="<<workers<<"; compute_started=0\n";
            return 0;
        }
        require(argc==2,"need isolated output directory or --read FILE");
        require(std::string(ecmgui_v2::version)==ecm_program::version,"GUI version differs from public program version");
        for(const auto* key:{"stage2_baby_backend","stage2_giant_backend","stage2_b2_round_chain","stage2_execution_device"}) {
            bool found=false;
            for(const auto& option:ecmgui_v2::business_options)
                if(std::string(option.table)=="stage2" && std::string(option.key)==key)found=true;
            require(found,"current Stage2 option missing from GUI metadata");
        }
        const auto out=std::filesystem::path(argv[1]);std::filesystem::create_directories(out);
        const auto path=out/"ecm.toml";
        ecm_config::TomlFile config;config.reset(path.u8string());
        config.set("shared","workflow_worker_count","2");
        config.set("stage2","stage2_baby_backend","auto");
        config.set("stage2","stage2_giant_backend","auto");
        config.set("stage2","stage2_groot_balanced","auto");
        config.set("stage2","stage2_b2_round_chain","1");
        config.set("workers.1.shared","shared_tune_file","profiles/gpu0.toml");
        config.set("workers.2.shared","shared_tune_file","profiles/gpu1.toml");
        config.set("workers.2.stage2","stage2_giant_backend","coop16");
        std::string error;if(!config.save(error))throw std::runtime_error(error);
        const auto generated = read_text(path);
        require(generated.find("config_version = 4") == 0 &&
                generated.find("[worker.2]") != generated.npos &&
                generated.find("tune_file = \"profiles/gpu1.toml\"") != generated.npos,
                "new GUI configuration does not use the v4 layout");
        ecm_config::TomlFile loaded;if(!loaded.load(path.u8string(),error))throw std::runtime_error(error);
        require(loaded.config_version() == 4, "GUI failed to recognize v4");
        const auto first=ecm_config::read_stage2(ecm_config::preview_entries(loaded.lines(),1));
        const auto second=ecm_config::read_stage2(ecm_config::preview_entries(loaded.lines(),2));
        require(first.baby_backend=="auto" && first.giant_backend=="auto" && second.giant_backend=="coop16" && first.groot_balanced=="auto" && first.b2_round_chain,
                "Stage2 options changed during GUI edit/save/reload");
        require(first.shared_tune_file=="profiles/gpu0.toml" && second.shared_tune_file=="profiles/gpu1.toml","shared worker profile overrides lost");

        const auto order_path = out / "queue-order.toml";
        {std::ofstream f(order_path);f<<
            "config_version = 4\n[shared]\nworker_count=2\nqueue_order = [\n"
            "  \"prpdc\", # keep priority comment\n  \"prp\", \"pminus1\", \"stage2\", \"stage1\",\n]\n"
            "[worker.2]\nqueue_order = [\"stage2\"]\n";}
        ecm_config::TomlFile order;
        if(!order.load(order_path.u8string(),error))throw std::runtime_error(error);
        const auto shared_order=ecm_config::read_stage1(ecm_config::preview_entries(order.lines(),1)).worktodo_priority;
        const auto receiver_order=ecm_config::read_stage2(ecm_config::preview_entries(order.lines(),2)).worktodo_priority;
        auto pick=[](const std::string& lines,ecm_config::QueueOrder priority,int worker=1,int skip=0,
                     WorktodoStage consumer=WorktodoStage::Any){
            std::istringstream input(lines); std::string text; size_t source=0;
            auto result=ecm_queue::read_next_task(input,worker,{priority,skip},consumer,text,&source);
            return result==WorktodoReadResult::Task ? source : size_t(0);
        };
        const std::string lines="ECM2=a\nECMSTAGE2PART=b\nPminus1=c\nPRP=d\nB1=100;PRPDC=e\nPRPDC=f\n"
                                "[Worker #2]\nPRP=x\nECMSTAGE2N=y\n";
        const auto default_entries=ecm_config::preview_entries(loaded.lines(),1);
        const auto default_s1=ecm_config::read_stage1(default_entries).worktodo_priority;
        const auto default_s2=ecm_config::read_stage2(default_entries).worktodo_priority;
        require(default_s1.ranks==receiver_order.ranks && default_s2.ranks==receiver_order.ranks &&
                pick(lines,default_s1)==2 && pick("PRP=a\nECM2=b\n",default_s2)==1 &&
                pick(lines,default_s1,1,2)==1,"missing queue_order must default to [\"stage2\"] and retain fallback");
        require(pick(lines,shared_order)==5 && pick(lines,receiver_order,2)==9 &&
                pick(lines,shared_order,1,1)==2 && pick(lines,receiver_order,2,2)==8 &&
                pick(lines,shared_order,1,0,WorktodoStage::Stage2)==0 &&
                pick(lines,receiver_order,2,0,WorktodoStage::Stage1)==0,"queue worker/consumer or skip mismatch");
        require(pick(lines,0)==1 && pick(lines,2)==2 && pick("ECMSTAGE2=a\nPRPDC=b\n",1)==2,
                "queue presets changed");
        require(pick(lines,ecm_config::parse_queue_order("[\"Pminus1\"]"))==3 &&
                pick(lines,ecm_config::parse_queue_order("[\"prp\"]"))==4 &&
                pick("PRP=a\nECMSTAGE1=b\n",ecm_config::parse_queue_order("[\"stage1\"]"))==2 &&
                pick("PRPDC=a\nECM2=b\n",receiver_order)==1,"task classification or omitted order mismatch");
        for(const auto* bad:{"[]","[\"prp\",\"PRP\"]","[\"invalid\"]","[1]"}){
            bool rejected=false;
            try { (void)order.binding_value("shared","priority",bad); } catch(const std::exception&) {rejected=true;}
            require(rejected,"accepted invalid queue_order");
        }
        order.set("shared","priority",order.binding_value("shared","priority","stage2_first"));
        if(!order.save(error)||!order.load(order_path.u8string(),error))throw std::runtime_error(error);
        require(read_text(order_path).find("# keep priority comment")!=std::string::npos &&
                order.display_value("shared","priority")=="stage2_first","lost preset or comment");
        order.set("shared","priority",order.binding_value("shared","priority","[\"prp\",\"stage1\"]"));
        if(!order.save(error)||!order.load(order_path.u8string(),error))throw std::runtime_error(error);
        require(pick(lines,ecm_config::read_stage2(ecm_config::preview_entries(order.lines(),1)).worktodo_priority)==4,
                "GUI array edit lost on reload");

        const auto mixed = out / "v4-editor.toml";
        const std::string original =
            "# Retain configuration format and comments\nconfig_version = 4\n"
            "[shared]\nqueue_order = \"file_order\"\n"
            "[stage1]\nstage1_gpu_device = 0\n"
            "  handoff_mode  = \"ecm-elf\"  # keep this comment\n"
            "[stage2]\nstage2_gpu_device = 1\n"
            "[worker.2]\nautostart = true\nstage2_gpu_device = 3\n"
            "stage1_gpu_device = 4\n";
        {std::ofstream f(mixed);f<<original;}
        if(!loaded.load(mixed.u8string(),error))throw std::runtime_error(error);
        require(read_text(mixed) == original, "loading v4 rewrote the file");
        require(pick(lines,ecm_config::read_stage2(ecm_config::preview_entries(loaded.lines(),1)).worktodo_priority)==1,
                "explicit file_order must override the Stage2-first default");
        require(loaded.display_value("shared","priority") == "file_order" &&
                loaded.binding_value("shared","priority","stage1_first") == "1",
                "GUI enum edit did not round-trip through stable bindings");
        require(loaded.display_value("workers.2","autostart") == "true",
                "GUI did not display the worker boolean");
        loaded.set("stage1","handoff_mode","off");
        loaded.set("stage1","auto_stage2_worktodo","other#queue.txt");
        loaded.set("workers.2.stage1","device","5");
        if(!loaded.save(error))throw std::runtime_error(error);
        const auto edited = read_text(mixed);
        require(edited.find("  handoff_mode  = \"off\"  # keep this comment") != edited.npos &&
                edited.find("handoff_worktodo_file = \"other#queue.txt\"") != edited.npos &&
                edited.find("handoff.worktodo_file") == edited.npos,
                "GUI did not preserve the existing inline comment");
        if(!loaded.load(mixed.u8string(),error))throw std::runtime_error(error);
        const auto worker1 = ecm_config::preview_entries(loaded.lines(),1);
        const auto worker2 = ecm_config::preview_entries(loaded.lines(),2);
        require(ecm_config::read_stage1(worker1).device == 0 &&
                ecm_config::read_stage1(worker2).device == 5 &&
                ecm_config::read_stage2(worker2).device == 3,
                "GUI merged identically named Stage1 and Stage2 keys");
        const auto root_worker = out / "v2-root-worker.toml";
        {std::ofstream f(root_worker);f<<"config_version=2\n[worker]\n2.autostart=false\n";}
        require(!loaded.load(root_worker.u8string(),error),"GUI accepted a legacy workflow version");
        const auto future=out/"future-compute.toml";
        {std::ofstream f(future);f<<"config_version=4\n[shared]\nworker_count=2\n[stage1]\nfuture_stage1=true\ncurve=\"future\"\n"
            "[stage2]\nfuture_stage2=7\ngiant_backend=\"future\"\n";}
        if(!loaded.load(future.u8string(),error))throw std::runtime_error("GUI rejected another executable's parameters: "+error);
        const auto invalid=out/"wrong-table.toml";
        {std::ofstream f(invalid);f<<"config_version=4\n[stage1]\nstage2_gpu_device=1\n";}
        require(!loaded.load(invalid.u8string(),error),"GUI accepted a key in the wrong v4 table");
        std::vector<ecm_config::TomlLine> strict;
        bool rejected=false;
        try { ecm_config::read_toml(invalid.u8string(),strict,ecm_config::TomlReadMode::Stage1); }
        catch(const std::exception& e) { rejected=std::string(e.what()).find("stage2_gpu_device")!=std::string::npos; }
        require(rejected,"Stage1 must reject a misplaced key in its own table");
        require(loaded.load(future.u8string(),error),"future config reload failed");
        const auto preview=ecmgui::preview_stage2(ecm_config::preview_entries(loaded.lines(),2));
        require(!preview.has_giant_backend && preview.giant_backend==ecm_config::Stage2Values{}.giant_backend,
                "invalid compute enum did not leave the generated default for GUI preview");
        loaded.set_int("shared","workflow_worker_count",3);require(loaded.save(error),"GUI save failed");
        std::ifstream saved(future);const std::string body((std::istreambuf_iterator<char>(saved)),{});
        require(body.find("future_stage1=true")!=body.npos && body.find("giant_backend=\"future\"")!=body.npos &&
                body.find("future_stage2=7")!=body.npos,"GUI save removed or rewrote deferred parameters");
        const auto own=out/"invalid-owned.toml";
        for(const auto* input:{"[shared]\nworker_count=-1\n","[gui]\nwindow_width=\"future\"\n","[worker.2]\nfuture_owned_key=true\n"}) {
            {std::ofstream f(own);f<<"config_version=4\n"<<input;}
            require(!loaded.load(own.u8string(),error) && error.find("INPUT[config]")!=error.npos,
                    "GUI silently defaulted an invalid shared/owned field");
        }
        std::cout<<"GUI identity and current Stage2 configuration: PASS; compute_started=0\n";
    } catch(const std::exception& error) {std::cerr<<error.what()<<'\n';return 1;}
}
