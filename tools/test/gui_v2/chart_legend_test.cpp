// Real ImGui chart layout, without a renderer, GPU load or telemetry overrides.
#include "../../../src/ecm/application/gui_v2/ui/chart.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
namespace ecmgui_v2::ui {
Palette palette(bool){return {};}
float secondary_font_size(float n){return n-2;}
float primary_font_size(float n){return n+1;}
const char* text(const char* key,bool){return key;}
}
int main(int argc,char** argv){
    const bool expect_jump=argc>1&&std::strcmp(argv[1],"--expect-jump")==0;
    ImGui::CreateContext();auto& io=ImGui::GetIO();io.IniFilename=nullptr;io.DisplaySize={1600,900};io.DeltaTime=1.f/60;
    io.Fonts->AddFontDefault();unsigned char* pixels;int w,h;io.Fonts->GetTexDataAsRGBA32(&pixels,&w,&h);
    using namespace ecmgui_v2::ui;
    std::vector<ChartSeries> activity{{"Engine utilization",{},{{1,60}}},{"Resident memory",{},{{0,525},{2,620}}}};
    activity[1].right_axis=true;
    const auto activity_bounds=chart_bounds(activity);
    if(activity_bounds.xmin!=0||activity_bounds.xmax!=2||activity_bounds.ymax>=100)return 3;
    int cases=0,jumps=0;
    for(float size:{15.f,24.f}){
        ImGui::GetStyle().FontSizeBase=size;
        const std::vector<std::vector<const char*>> readings{
            {"0 / 100%","9 / 100%","99 / 100%","100 / 100%","-- / 100%"},
            {"0 MHz","999 MHz","9999 MHz","10000 MHz","-- MHz"},
            {"0.0 / 999 W","99.9 / 999 W","999.9 / 999 W","2997.0 / 999 W","-- / 999 W"},
            {"0.0 MiB","99.9 MiB","999.9 MiB","1550.5 MiB","-- MiB"}};
        for(size_t metric=0;metric<readings.size();++metric){
        const auto& values=readings[metric];
        for(int width=190;width<=900;++width){
            ecmgui_v2::ui::ChartMetrics previous;bool first=true;
            for(const char* value:values){
                ImGui::NewFrame();ImGui::SetNextWindowPos({0,0});ImGui::SetNextWindowSize({float(width),600});
                ImGui::Begin("legend-test",nullptr,ImGuiWindowFlags_NoSavedSettings|ImGuiWindowFlags_NoScrollbar);
                std::vector<ecmgui_v2::ui::ChartSeries> series{{"GPU load",{},{{0,0},{1,100}}},{"Memory occupied",{},{{0,0},{1,100}}}};
                series[0].readout=value;series[1].readout="100.0 / 100%";
                if(metric==1||metric==2){series[0].label=metric==1?"Core frequency":"Power";series[1].label=metric==1?"Memory frequency":"Power reserve";
                    series[0].readout_capacity=series[1].readout_capacity=metric==1?"99999 MHz":"2997.0 / 999 W";series[1].readout=value;}
                ecmgui_v2::ui::ChartMetrics m;ecmgui_v2::ui::ChartFormat format;
                format.compact=true;format.legend_controls=false;format.show_x_ticks=false;format.show_y_ticks=false;format.percent_y=metric==0;format.metrics=&m;
                if(metric==3){
                    series=activity;
                    series[0].readout="60.0 / 100%";
                    series[1].readout=value;
                    series[1].readout_capacity="99999.9 MiB";
                    format.percent_y=format.show_y_ticks=true;
                    format.right_axis=ChartYAxis{512,640,"%.0f MiB","%.1f MiB"};
                }
                ecmgui_v2::ui::chart("usage",series,"time","%",false,100,64,format);
                ImGui::End();ImGui::Render();++cases;
                if(!first&&(std::abs(previous.height-m.height)>.01||previous.header_rows!=m.header_rows)){
                    ++jumps;if(!expect_jump){std::fprintf(stderr,"Jump at font=%.0f width=%d value=%s: %.2f -> %.2f, rows %d -> %d\n",size,width,value,previous.height,m.height,previous.header_rows,m.header_rows);return 1;}
                }
                previous=m;first=false;
            }
        }
        }
    }
    ImGui::DestroyContext();std::printf("{\"cases\":%d,\"jumps\":%d,\"expected_failure\":%s}\n",cases,jumps,expect_jump?"true":"false");
    return expect_jump?(jumps?0:2):0;
}
