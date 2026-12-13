#pragma once
#include "gwpoly.h"
#include "ecm/platform/fingerprint.h"
#include "io/tune_file.h"

#include <cmath>
#include <ctime>
#include <iomanip>
#include <locale>
#include <sstream>

namespace ecm_cpu_tune::component_cache {
// These are short-lived local prices, never evidence of a completed curve.
inline std::string encode(const std::string& key,const ecm_gw_stage2_costs& c) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out<<std::setprecision(17)<<key<<' '<<std::time(nullptr)<<' '<<c.samples<<'\n'
       <<c.setup<<' '<<c.serial_mul<<' '<<c.stream_mul<<' '<<c.inverse<<' '<<c.gcd<<'\n';
    for(unsigned i=0;i<c.samples;++i) {
        const auto& p=c.poly[i];
        out<<p.degree<<' '<<p.circular_length<<' '<<p.tree<<' '<<p.truncated<<' '<<p.fold<<' '
           <<p.circular<<' '<<p.circular_tail<<' '<<p.circular_prepared<<' '<<p.prepare<<'\n';
    }
    const auto body=out.str();
    return ecm_stage2::sha256_text(body)+"\n"+body;
}

inline bool read(const std::filesystem::path& file,const std::string& key,ecm_gw_stage2_costs& costs) {
    const auto bytes=ecm_io::read_tune_file(file);
    if(!bytes || bytes->size()<66 || bytes->size()>8192 || (*bytes)[64]!='\n')return false;
    const auto body=bytes->substr(65);
    if(ecm_stage2::sha256_text(body)!=bytes->substr(0,64))return false;
    std::istringstream in(body);
    in.imbue(std::locale::classic());
    std::string identity;
    std::time_t stamp;
    const auto now=std::time(nullptr);
    ecm_gw_stage2_costs c{};
    if(!(in>>identity>>stamp>>c.samples) || identity!=key || stamp>now || stamp<now-300 ||
        !c.samples || c.samples>ECM_GW_COST_SAMPLES)return false;
    if(!(in>>c.setup>>c.serial_mul>>c.stream_mul>>c.inverse>>c.gcd) ||
       !(c.serial_mul>0 && c.stream_mul>0) || c.setup<0 || c.inverse<0 || c.gcd<0)return false;
    for(unsigned i=0;i<c.samples;++i) {
        auto& p=c.poly[i];
        if(!(in>>p.degree>>p.circular_length>>p.tree>>p.truncated>>p.fold
               >>p.circular>>p.circular_tail>>p.circular_prepared>>p.prepare))return false;
        if(!p.degree || p.tree<0 || p.truncated<0 || p.fold<0 || p.circular<0 ||
           p.circular_tail<0 || p.circular_prepared<0 || p.prepare<0)return false;
    }
    if(!(in>>std::ws).eof())return false;
    costs=c;
    return true;
}

// Lock only the dedicated probe file. A second worker waits for the first
// calibration without holding the production profile's publication lock.
template<class Measure>
bool get(const std::filesystem::path& profile,const std::string& layout,
         const std::string& workload,bool writable,ecm_gw_stage2_costs& costs,Measure measure) {
    bool attempted=false,measuring=false;
    try {
        const auto slot=ecm_stage2::sha256_text(layout).substr(0,16);
        const auto key=ecm_stage2::sha256_text(layout+"\n"+workload);
        const auto file=profile.parent_path()/"cache"/"tune"/
            (profile.stem().u8string()+".cpu-components."+slot+".cache");
        if(read(file,key,costs))return true;
        if(writable) {
            std::filesystem::create_directories(file.parent_path());
            ecm_io::FileLock lock(file.u8string());
            if(read(file,key,costs))return true;
            attempted=measuring=true;
            measure();
            measuring=false;
            if(costs.samples && costs.samples<=ECM_GW_COST_SAMPLES)
                ecm_io::write_atomic(file,encode(key,costs));
        }
    } catch(const std::exception&) {
        if(measuring)throw;
        // A read-only directory, busy lock or failed publication cannot
        // invalidate a local measurement or prevent planning.
    }
    if(!attempted)measure();
    return false;
}
} // namespace ecm_cpu_tune::component_cache
