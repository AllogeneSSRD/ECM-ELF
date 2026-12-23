#pragma once
#include "ecm/platform/calendar_time.h"
#include "ecm/platform/program_version.h"

#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

// Both stages read and write this schema. Keep the existing names for profile
// consumers, with no dependency on the planner, cost model or device headers.
namespace ecm_stage2::tune {
using Fields=std::map<std::string,std::string>;
inline const std::string &required(const Fields &f,const char *key) {
    auto i=f.find(key);if(i==f.end())throw std::runtime_error(std::string("missing ECM tune field: ")+key);return i->second;
}

namespace portable {
constexpr unsigned format=18;
inline constexpr const char *parallel_columns[]={
    "condition","scope","target_bits","b1","b2","d","required_free_bytes","carrier_exponent","phase_mask","workers","curves",
    "repeats","mean_wall_seconds","mean_middle_seconds","middle_stddev_seconds","program_version","updated_at"
};
inline constexpr unsigned length_unit_format=21;
inline constexpr unsigned stage1_probe_format=24;
inline constexpr unsigned stage1_param_probe_format=25;
inline constexpr unsigned numeric_ntt_type_format=26;
inline constexpr unsigned pm1_prpll_batch_format=27;
inline constexpr unsigned crt_interval_format=28;
inline constexpr unsigned edwards_interval_format=29;
inline constexpr unsigned model_format=30;
inline constexpr unsigned long long length_k=1024;
inline bool supported_format(unsigned long long value){return value>=8 && value<=model_format;}
inline constexpr const char *matrix_column_order[]={
#define ECM_STAGE2_TUNE_COLUMN(name) #name,
#define ECM_STAGE2_TUNE_NTT_COLUMN(name)
#include "tune_columns.def"
#undef ECM_STAGE2_TUNE_COLUMN
#undef ECM_STAGE2_TUNE_NTT_COLUMN
};
inline constexpr const char *ntt_matrix_column_order[]={
#define ECM_STAGE2_TUNE_COLUMN(name)
#define ECM_STAGE2_TUNE_NTT_COLUMN(name) #name,
#include "tune_columns.def"
#undef ECM_STAGE2_TUNE_COLUMN
#undef ECM_STAGE2_TUNE_NTT_COLUMN
};
enum class MatrixSortKind {integer,optional_integer,string,optional_string};
struct MatrixSortKey {const char *name;MatrixSortKind kind;};
inline constexpr MatrixSortKey ecm_row_order[]={
#define ECM_STAGE2_TUNE_ECM_ROW(name,kind) {#name,MatrixSortKind::kind},
#define ECM_STAGE2_TUNE_NTT_ROW(name,kind)
#include "tune_rows.def"
#undef ECM_STAGE2_TUNE_ECM_ROW
#undef ECM_STAGE2_TUNE_NTT_ROW
};
inline constexpr MatrixSortKey ntt_row_order[]={
#define ECM_STAGE2_TUNE_ECM_ROW(name,kind)
#define ECM_STAGE2_TUNE_NTT_ROW(name,kind) {#name,MatrixSortKind::kind},
#include "tune_rows.def"
#undef ECM_STAGE2_TUNE_ECM_ROW
#undef ECM_STAGE2_TUNE_NTT_ROW
};
struct UnsupportedFormat:std::runtime_error {
    explicit UnsupportedFormat(const std::string &location={}):
        std::runtime_error(location+"unsupported tune format; regenerate this development profile"){}
};
inline std::string numeric(double x) {
    if(!std::isfinite(x) || x<0)throw std::runtime_error("invalid portable tune number");
    std::ostringstream s;s<<std::setprecision(17)<<x;return s.str();
}
inline std::string quoted(const std::string &s) {
    std::string out="\"";for(char c:s) {
        if(static_cast<unsigned char>(c)<32)throw std::runtime_error("control character in portable tune string");
        if(c=='"' || c=='\\')out+='\\';out+=c;
    }return out+'"';
}
inline std::string text(const Fields &f,const char *key) {
    const auto &s=required(f,key);
    if(s.size()<2 || s.front()!='"' || s.back()!='"')throw std::runtime_error("expected portable tune string");
    std::string out;for(size_t i=1;i<s.size()-1;++i) {
        if(s[i]=='\\'){if(++i>=s.size()-1 || (s[i]!='\\' && s[i]!='"'))throw std::runtime_error("unsupported tune escape");}
        out+=s[i];
    }return out;
}
inline std::string utc_updated_at(unsigned long long nanoseconds) {
    const auto seconds=std::time_t(nanoseconds/1000000000);std::tm utc{};
    if (!ecm_platform::utc_time(seconds, utc)) throw std::runtime_error("invalid measurement time");
    std::ostringstream out;out<<std::put_time(&utc,"%Y-%m-%dT%H:%M:%S")<<'.'
        <<std::setfill('0')<<std::setw(9)<<nanoseconds%1000000000<<'Z';return out.str();
}
inline void stamp_provenance(Fields &s,unsigned long long completed_ns=0) {
    if(!completed_ns)completed_ns=static_cast<unsigned long long>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
    s["program_version"]=ecm_stage2::tune::portable::quoted(ecm_program::version);
    s["updated_at"]=ecm_stage2::tune::portable::quoted(utc_updated_at(completed_ns));
}
inline std::string updated_at(const Fields &s) {return s.count("updated_at")?text(s,"updated_at"):std::string{};}
inline void validate_provenance(const Fields &s) {
    if(s.count("program_version") && text(s,"program_version").size()>256)throw std::runtime_error("invalid source version");
    const auto time=updated_at(s);if(time.empty())return;
    const std::string pattern="0000-00-00T00:00:00.000000000Z";
    if(time.size()!=pattern.size())throw std::runtime_error("updated_at requires UTC nanosecond format");
    for(size_t i=0;i<time.size();++i)if(pattern[i]=='0'?time[i]<'0' || time[i]>'9':time[i]!=pattern[i])
        throw std::runtime_error("invalid updated_at UTC timestamp");
    std::tm parsed{};std::istringstream in(time.substr(0,19));in>>std::get_time(&parsed,"%Y-%m-%dT%H:%M:%S");
    if(in.fail())throw std::runtime_error("invalid updated_at calendar time");
}
inline void merge_provenance(Fields &to,const Fields &from) {
    // Unknown legacy times stay unknown. Reading or formatting is not a measurement.
    if(updated_at(from)>updated_at(to) ||
       (updated_at(from)==updated_at(to) && !to.count("program_version"))) {
        for(const char *key:{"program_version","updated_at"}) {
            if(from.count(key))to[key]=from.at(key);else to.erase(key);
        }
    }
}
} // namespace portable
} // namespace ecm_stage2::tune
