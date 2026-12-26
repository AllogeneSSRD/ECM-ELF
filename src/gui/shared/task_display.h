#pragma once
#include "bound_display.h"
#include "../../io/prp_assignment.h"
#include <cctype>
#include <limits>
#include <string>
#include <vector>

namespace ecmgui {
struct TaskDisplay {
    bool valid=false,has_aid=false,has_factors=false;
    bool from_save=false,partial_save=false,stage2_save=false;
    unsigned long long curves=0;
    unsigned long long mersenne_bits=0;
    std::string number;
    bool pm1=false,prp=false,dc=false;
    bool iterations() const { return pm1 || prp; }
    std::string prp_name() const {
        return std::string(has_factors?"PRP-CF":"PRP")+(dc?" DC":"");
    }
    std::string b1,b2;
};
// Presentation only: never return the raw assignment, AID, factor values or path.
inline TaskDisplay task_display(const std::string &line) {
    TaskDisplay out;
    if (ecm_prpcf::is_assignment(line)) {
        ecm_prpcf::Assignment a;
        std::string error;
        if (!ecm_prpcf::parse_assignment(line,a,error)) return out;
        out.valid=out.prp=true;
        out.dc=a.dc;
        out.has_aid=!a.aid.empty();
        out.has_factors=!a.factors.empty();
        out.mersenne_bits=a.p;
        out.number="M"+std::to_string(a.p);
        return out;
    }
    const auto eq=line.find('=');if(eq==line.npos)return out;
    auto trim=[](std::string s) {
        const auto a=s.find_first_not_of(" \t\r\n"),b=s.find_last_not_of(" \t\r\n");
        return a==s.npos?std::string{}:s.substr(a,b-a+1);
    };
    auto keyword=trim(line.substr(0,eq));
    for(char &c:keyword)c=static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if(keyword=="ECMSTAGE2PART"){out.partial_save=true;keyword="ECMSTAGE2";}
    out.stage2_save=keyword=="ECMSTAGE2";
    if(keyword!="ECM" && keyword!="ECM2" && keyword!="ECMSTAGE1" && keyword!="ECMSTAGE2" && keyword!="ECMSTAGE2N" && keyword!="PMINUS1")return out;
    std::vector<std::string> values;std::vector<bool> quoted;
    std::string value;bool in_quote=false,had_quote=false;
    for(size_t i=eq+1;i<=line.size();++i) {
        const char c=i<line.size()?line[i]:',';
        if(c=='"') {
            if(in_quote && i+1<line.size() && line[i+1]=='"'){value+='"';++i;continue;}
            in_quote=!in_quote;had_quote=true;
        } else if(c==',' && !in_quote) {
            values.push_back(trim(value));quoted.push_back(had_quote);value.clear();had_quote=false;
        } else value+=c;
    }
    if(in_quote || values.empty())return out;
    const auto count=[](const std::string& text) {
        unsigned long long value=0;
        if(text.empty())return value;
        for(unsigned char c:text) {
            if(c<'0'||c>'9'||value>(std::numeric_limits<unsigned long long>::max()-(c-'0'))/10)return 0ull;
            value=value*10+c-'0';
        }
        return value;
    };
    auto numeric=[](const std::string &s) {
        if(s.empty() || s.size()>64)return false;
        bool digit=false;
        for(unsigned char c:s) {
            digit|=std::isdigit(c)!=0;
            if(!std::isdigit(c) && c!='+' && c!='-' && c!='.' && c!='e' && c!='E')return false;
        }
        return digit;
    };
    size_t offset=0;
    const bool hex_aid=values[0].size()==32 && values[0].find_first_not_of("0123456789abcdefABCDEF")==values[0].npos;
    if(keyword=="PMINUS1") {
        offset=(hex_aid || values[0].empty() || values[0]=="N/A" || values[0]=="n/a") ? 1 : 0;
        if(offset<values.size() && ecm_queue::valid_fft_field(values[offset]))++offset;
        if(values.size()<offset+6 || values[offset]!="1" || values[offset+1]!="2" || values[offset+3]!="-1" ||
           !count(values[offset+2]) || !numeric(values[offset+4]) || !numeric(values[offset+5]))return out;
        out.valid=out.pm1=true;
        out.has_aid=hex_aid;
        out.has_factors=values.size()>offset+6 && quoted.back() && !values.back().empty();
        out.number="M"+values[offset+2];
        out.mersenne_bits=count(values[offset+2]);
        out.b1=values[offset+4];
        out.b2=values[offset+5];
        return out;
    }
    if(keyword=="ECMSTAGE2N") {
        if(values[0].empty()||values[0]=="N/A"||hex_aid||(values.size()>1&&!numeric(values[1])))offset=1;
        if(offset>=values.size()||values[offset].empty())return out;
        out.valid=out.from_save=true;out.number="N";
        out.has_aid=offset&&values[0]!="N/A"&&!values[0].empty();
        out.has_factors=values.size()>offset+1&&quoted.back()&&!values.back().empty();
        if(values.size()-out.has_factors>offset+3)out.curves=count(values[offset+3]);
        return out;
    }
    if((!numeric(values[0]) || hex_aid || quoted[0]) && !ecm_queue::fft_field(values[0])) {out.has_aid=!values[0].empty() && values[0]!="N/A";++offset;}
    if(offset<values.size() && ecm_queue::valid_fft_field(values[offset]))++offset;
    // A numeric AID in an ECMSTAGE2 row is distinguishable by the save position.
    if((keyword=="ECMSTAGE1" || keyword=="ECMSTAGE2") && offset==0 && values.size()>5 && numeric(values[4]) && !numeric(values[5])) {
        out.has_aid=true;offset=1;
    }
    if(values.size()<offset+5)return TaskDisplay{};
    for(size_t i=offset;i<offset+4;++i)if(!numeric(values[i]))return TaskDisplay{};
    if(values[offset+2].find_first_not_of("0123456789")!=values[offset+2].npos)return TaskDisplay{};
    if(values[offset]=="1" && values[offset+1]=="2" && values[offset+3]=="-1") {
        out.number="M"+values[offset+2];
        out.mersenne_bits=count(values[offset+2]);
    }
    else out.number=values[offset]+"*"+values[offset+1]+"^"+values[offset+2]+
        (values[offset+3].front()=='-' || values[offset+3].front()=='+'?"":"+")+values[offset+3];
    const bool saved=keyword=="ECMSTAGE2"||(keyword=="ECMSTAGE1"&&!numeric(values[offset+4]));
    if(!saved && !quoted[offset+4] && numeric(values[offset+4]))out.b1=values[offset+4];
    if(keyword=="ECM2" && values.size()>offset+5 && !quoted[offset+5] && numeric(values[offset+5]))
        out.b2=values[offset+5];
    const size_t curve_column=offset+(saved?7:keyword=="ECMSTAGE1"?5:6);
    out.has_factors=values.size()>offset+5 && quoted.back() && !values.back().empty();
    out.curves=values.size()-out.has_factors>curve_column?count(values[curve_column]):saved?0:100;
    out.valid=true;return out;
}
inline std::string task_caption(const std::string &line,const std::string &factor_label,
                               const std::string &aid_label,const std::string &unavailable) {
    const auto d=task_display(line);if(!d.valid)return unavailable;
    const auto number=d.prp?d.prp_name()+" "+d.number:d.pm1?"P-1 "+d.number+"  B1="+format_bound(d.b1)+"  B2="+format_bound(d.b2):d.number;
    return number+(d.has_factors?" / "+factor_label:"")+(d.has_aid?"  |  "+aid_label:"");
}
} // namespace ecmgui
