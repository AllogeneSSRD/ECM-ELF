#include "log_parse.h"
#include "io/json.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

// Replay actual worker pipe output through the same pure status/hit projection
// used by WorkerProc. Only this test writes the projected metadata as JSONL.
int main(int argc,char **argv) {
    try {
        if(argc!=5)throw std::runtime_error("usage: edwards_gui_metadata_probe STAGE LOG OUTPUT_JSON EXPECTED_MODEL");
        const std::string stage=argv[1],model=argv[4];
        if(stage!="stage1" && stage!="stage2")throw std::runtime_error("invalid stage");
        if(std::filesystem::exists(argv[3]))throw std::runtime_error("use a fresh output JSON file");
        std::ifstream input(argv[2]);if(!input)throw std::runtime_error("cannot read worker log");
        std::ofstream output(argv[3]);
        output.exceptions(std::ios::failbit | std::ios::badbit);
        namespace json = ecm_results::json;
        ecmgui::Stage2Status state;unsigned count=0;
        auto add=[&](const ecmgui::HitInfo &hit) {
            if(hit.curve_model!="ed" && hit.curve_model!="mont")throw std::runtime_error("missing curve identity");
            if(model!="mixed" && hit.curve_model!=model)throw std::runtime_error("wrong curve identity");
            if((hit.curve_model=="ed" && hit.param!=-1) || (hit.curve_model=="mont" && hit.param<0))
                throw std::runtime_error("wrong Montgomery PARAM presence");
            if(!hit.has_sigma || hit.save.empty())throw std::runtime_error("missing sigma or save");
            auto record = json::parse("{}");
            record.set("factor", json::Value::string(hit.factor));
            record.set("curve", json::Value::number(std::to_string(hit.curve)));
            record.set("sigma", json::Value::number(std::to_string(hit.sigma)));
            record.set("save", json::Value::string(hit.save));
            if (hit.param >= 0) record.set("param", json::Value::number(std::to_string(hit.param)));
            record.set("curve_model", json::Value::string(hit.curve_model));
            record.set("execution_target", json::Value::string(hit.execution_target));
            output << record.dump() << '\n';
            ++count;
        };
        std::string line;
        while(std::getline(input,line)) {
            const auto parsed=ecmgui::parse_line(line);
            if(stage=="stage1") {
                if(parsed.is_hit && !parsed.hit.curve_model.empty())add(parsed.hit);
            } else if(parsed.stage2.kind!=ecmgui::Stage2Event::Kind::None) {
                state.apply(parsed.stage2);
                for(const auto &factor:parsed.stage2.factors)add(state.factor_hit(factor));
            }
        }
        if(!count)throw std::runtime_error("no worker factors were replayed");
        output.close();
        std::cout<<"PASS worker pipe -> GUI status -> test metadata JSONL: hits="<<count<<'\n';return 0;
    }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
