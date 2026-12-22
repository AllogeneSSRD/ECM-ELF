#pragma once
#include "ecm/platform/calendar_time.h"
#include "tune_ecm.h"
#include "tune_condition.h"
#include "tune_device.h"
#include "../../tune/cpu_tune_section.h"
#include "../../tune/tune_comments.h"
#include "../../tune/tune_matrix_text.h"
#include "tune_ntt_profile.h"
#include "ecm/stage2/probability.h"
#include "common/stage2/planning/stage1_cost.h"
#include "../giant_tree.h"
#include <chrono>
#include <array>
#include <charconv>
#include <ctime>
#include <optional>
#include <set>
#include <sstream>
#include <string_view>
#include <tuple>
#include "ecm/platform/program_version.h"
#include "ecm/stage1/ntt_sizes.h"
#include "ecm/stage1/ntt_edwards_limits.h"
#include "ecm/stage1/edwards_crt_sizes.h"
#include "ecm/stage1/prpll_length.h"
#include "ecm/stage1/prpll_uses.h"
#include "ecm/stage1/ntt_uses.h"

namespace ecm_stage2 { namespace tune { namespace portable {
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
inline constexpr Word length_k=1024;
inline bool supported_format(Word value){return value>=8 && value<=model_format;}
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
inline Word optional_uint(const Fields &f,const char *key,Word fallback=0){return f.count(key)?uint(f,key):fallback;}
inline double optional_real(const Fields &f,const char *key,double fallback=0){return f.count(key)?real(f,key):fallback;}
// Keep historical packing variants distinct for storage without requiring a bpw annotation.
inline Word recorded_ntt_bpw(const Fields &row) {
    const auto cell=row.find("bpw");
    if(cell==row.end())return 0;
    const auto& value=cell->second;
    const auto last=value.data()+value.size();
    Word bpw=0;
    const auto [end,error]=std::from_chars(value.data(),last,bpw);
    return error==std::errc{} && end==last ? bpw : 0;
}
inline void normalize_length(Fields& row) {
    const auto cell=row.find("length");
    if (cell==row.end() || cell->second.empty() || cell->second.front()!='"') return;
    const auto length=text(row,"length");
    if (length.size()<2 || (length.back()!='K' && length.back()!='k'))
        throw std::runtime_error("invalid tune length unit");
    Word units{};
    const auto last=length.data()+length.size()-1;
    const auto [end,error]=std::from_chars(length.data(),last,units);
    if (error!=std::errc{} || end!=last || !units || units>UINT64_MAX/length_k)
        throw std::runtime_error("invalid tune length in K");
    cell->second=std::to_string(units*length_k);
}
inline bool length_has_k(Word length) {return length>=length_k && length%length_k==0;}
template<size_t N> inline bool matrix_row_less(const Fields &a,const Fields &b,const MatrixSortKey (&keys)[N],
                                              std::string_view omitted={}) {
    for(const auto &key:keys) {
        if(omitted==key.name)continue;
        if(key.kind==MatrixSortKind::optional_string && (!a.count(key.name) || !b.count(key.name))) {
            if(a.count(key.name)!=b.count(key.name))return !a.count(key.name);
        } else if(key.kind==MatrixSortKind::string || key.kind==MatrixSortKind::optional_string) {
            const auto x=text(a,key.name),y=text(b,key.name);if(x!=y)return x<y;
        } else if(std::string_view(key.name)=="bpw") {
            const auto x=recorded_ntt_bpw(a),y=recorded_ntt_bpw(b);if(x!=y)return x<y;
        } else {
            const auto x=key.kind==MatrixSortKind::optional_integer?optional_uint(a,key.name):uint(a,key.name);
            const auto y=key.kind==MatrixSortKind::optional_integer?optional_uint(b,key.name):uint(b,key.name);
            if(x!=y)return x<y;
        }
    }
    return false;
}
inline std::string utc_updated_at(Word nanoseconds) {
    const auto seconds=std::time_t(nanoseconds/1000000000);std::tm utc{};
    if (!ecm_platform::utc_time(seconds, utc)) throw std::runtime_error("invalid measurement time");
    std::ostringstream out;out<<std::put_time(&utc,"%Y-%m-%dT%H:%M:%S")<<'.'
        <<std::setfill('0')<<std::setw(9)<<nanoseconds%1000000000<<'Z';return out.str();
}
inline void stamp_provenance(Fields &s,Word completed_ns=0) {
    if(!completed_ns)completed_ns=Word(std::chrono::duration_cast<std::chrono::nanoseconds>(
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
inline Word ntt_option(const Fields &f,const char *key) {
    const auto at=f.find(key);if(at==f.end())return 0;
    return at->second=="true"?1:at->second=="false"?0:uint(f,key);
}
inline constexpr const char *stage2_ntt_type="stage2_convolution";
inline constexpr const char *linear_ntt_type="stage1_linear";
inline constexpr const char *weighted_ntt_type="stage1_weighted";
inline constexpr const char *edwards_prpll_ntt_type="stage1_prpll";
inline constexpr const char *crt13_ntt_type="stage1_crt13", *crt20_ntt_type="stage1_crt20", *crt21_ntt_type="stage1_crt21";
inline constexpr std::array<std::pair<const char*,const char*>,5> stage1_ntt_types{{
    {"0",linear_ntt_type},{"1",weighted_ntt_type},{"13",crt13_ntt_type},{"20",crt20_ntt_type},{"21",crt21_ntt_type}
}};

inline unsigned edwards_prpll_type(const Fields& row) {
    const auto& type=required(row,"ntt_type");
    if (type=="71" || type=="\"71\"" || type==quoted(edwards_prpll_ntt_type)) return 71;
    if (type=="74" || type=="\"74\"") return 74;
    return 0;
}
inline unsigned edwards_crt_type(const Fields &s) {
    const auto type=text(s,"ntt_type");
    return type==crt13_ntt_type ? 13 : type==crt20_ntt_type ? 20 : type==crt21_ntt_type ? 21 : 0;
}
inline constexpr const char *stage1_graph_ntt_kind="stage1_graph_replay";
inline constexpr const char *stratified_naf_kind="stage1_naf_stratified";
inline bool is_stratified_naf(const Fields &s) {
    return s.count("benchmark_kind") && text(s,"benchmark_kind")==stratified_naf_kind;
}
inline constexpr const char *stage1_runtime_ntt_kind="stage1_runtime";
inline bool is_runtime_stage1_ntt(const Fields &s) {
    return s.count("benchmark_kind") && text(s,"benchmark_kind")==stage1_runtime_ntt_kind;
}
inline bool is_stage1_ntt(const Fields &s) {
    if(!s.count("ntt_type"))return false;
    const auto type=text(s,"ntt_type");
    return type==linear_ntt_type || type==weighted_ntt_type || edwards_crt_type(s);
}
inline unsigned crt_min_exp(const Fields& row) {
    using namespace ecm_stage1;
    const unsigned type=edwards_crt_type(row), length=unsigned(uint(row,"length"));
    const bool shared=type==20 && row.count("uses") &&
        parse_ntt_uses(text(row,"uses"))[NttUse::CrtDoubleShared]==1;
    const unsigned lower=edwards_crt_min_exp(type,length);
    return shared || type==21 ? std::max(lower,edwards_crt_max_exp(20,length,0,true)+1) : lower;
}

// The continuous lower bound of the measured Edwards arithmetic tier.
// Shape, packing, radix and memory checks still run at dispatch.
inline unsigned stage1_min_exp(const Fields& row) {
    using namespace ecm_stage1;
    if (edwards_crt_type(row)) return crt_min_exp(row);
    if (text(row,"ntt_type")==linear_ntt_type) return stage1_ntt_min_exponent;
    const auto n=unsigned(uint(row,"length")), p=unsigned(uint(row,"reference_bits"));
    const auto base=std::max(stage1_ntt_min_exponent,n);
    if (n<64 || !optional_uint(row,"naf_window")) return base;
    const auto limits=edwards_ntt_limits(n);
    return p<=limits.four ? base : p<=limits.two ? limits.four+1 : limits.two+1;
}

inline void validate_stage1_ntt(const Fields &s, bool pm1=false, bool model_row=false) {
    validate_provenance(s);
    const auto n=uint(s,"length"), batch=uint(s,"batch");
    const Word log=ecm_stage1::stage1_ntt_length_log(unsigned(n));
    const auto tile=uint(s,"tile"), radix=uint(s,"max_radix_bits");
    const auto crt=edwards_crt_type(s);
    const bool published=s.count("quality")!=0;
    if (s.count("origin")!=s.count("quality") ||
        (!crt && (published || s.count("min_exp")) && (pm1 || !is_stratified_naf(s))) ||
        (s.count("history_candidate") && (uint(s,"history_candidate")!=1 || published ||
            !s.count("batch_scope") || s.count("batch_search") || s.count("batch_roles") || !s.count("sample_target_ms"))))
        throw std::runtime_error("invalid Stage1 CRT record kind");
    const auto width=optional_uint(s,"reference_bits");
    const auto flow=optional_uint(s,"dataflow");
    using ecm_stage1::NttUse;
    using ecm_stage1::NttUses;
    const auto recipe=s.count("uses") ? ecm_stage1::parse_ntt_uses(text(s,"uses")) : NttUses{};
    const auto shared=recipe[NttUse::CrtDoubleShared];
    const auto dual_stream=recipe[NttUse::CrtDualStream];
    const auto async_stream=recipe[NttUse::CrtDualStreamAsync];
    const auto signed_graph=recipe[NttUse::CrtSignedGraph];
    if (crt==20 || signed_graph != NttUses::automatic || shared != NttUses::automatic || dual_stream != NttUses::automatic ||
        async_stream != NttUses::automatic) {
        NttUses crt_recipe;
        crt_recipe[NttUse::MixedThree]=recipe[NttUse::MixedThree];
        crt_recipe[NttUse::CrtDoubleShared]=shared;
        crt_recipe[NttUse::CrtDualStream]=dual_stream;
        crt_recipe[NttUse::CrtDualStreamAsync]=async_stream;
        crt_recipe[NttUse::CrtSignedGraph]=signed_graph;
        if (crt!=20 || (dual_stream==1 && batch<2) ||
            (signed_graph>0 && !ecm_stage1::crt_signed_graph_available(
                unsigned(uint(s,"naf_window")),unsigned(uint(s,"graph_bits")),signed_graph)) ||
            (async_stream!=NttUses::automatic && dual_stream!=1) || recipe.values!=crt_recipe.values)
            throw std::runtime_error("invalid Type20 Stage1 NTT uses or batch");
    }
    if (crt) {
        using namespace ecm_stage1;
        const auto packing=edwards_crt_packing(crt,unsigned(width),unsigned(n));
        const auto cap=uint(s,"max_exp");
        if (pm1 || text(s,"curve")!="edwards" || uint(s,"naf_window")<2 || uint(s,"naf_window")>12 ||
            n>UINT32_MAX || width>UINT32_MAX || !packing || packing->length!=n ||
            (flow && (flow!=crt_edwards_fusion_dataflow || !packing->fused)) ||
            (shared==1 && (flow || !edwards_crt_double_shared_eligible(unsigned(width),unsigned(n)))) ||
            cap<width || cap>UINT32_MAX ||
            (!is_stratified_naf(s) && !is_runtime_stage1_ntt(s)))
            throw std::runtime_error("invalid Edwards CRT Stage1 NTT packing");
    }
    if (published || s.count("min_exp")) {
        if (!n || n>ecm_stage1::stage1_ntt_max_length || width>UINT32_MAX ||
            !s.count("min_exp") || uint(s,"min_exp")!=stage1_min_exp(s) ||
            width<uint(s,"min_exp") || width>uint(s,"max_exp"))
            throw std::runtime_error("invalid Edwards Stage1 NTT min_exp");
        if (published && (!is_stratified_naf(s) || text(s,"curve")!="edwards" ||
            uint(s,"naf_window")<2 || uint(s,"naf_window")>12 ||
            optional_uint(s,"peak_bytes",uint(s,"ntt_memory_bytes"))<uint(s,"ntt_memory_bytes") ||
            (text(s,"quality")!="coarse" && text(s,"quality")!="fine") ||
            (text(s,"origin")!="probe" && text(s,"origin")!="search" && text(s,"origin")!="fixed") ||
            uint(s,"b1")<2 || uint(s,"b1")>5000000000ull || s.count("sample_target_ms") ||
            s.count("batch_scope") || s.count("batch_search") || s.count("batch_roles")))
            throw std::runtime_error("invalid Edwards production record");
    }
    if (crt) {
        using namespace ecm_stage1;
        const auto cap=uint(s,"max_exp");
        // Weighted rows can cover a higher digit width than the measurement. The
        // advertised cap must be a whole digit-width limit or the pipeline ceiling.
        const bool weighted=is_edwards_weighted_crt(crt);
        const auto bpw_limit=weighted ? unsigned((cap+n-1)/n) : 0;
        auto max_exp=edwards_crt_max_exp(crt,unsigned(n),bpw_limit,flow!=0);
        if (crt==20 && recipe[NttUse::MixedThree]==1)
            max_exp=std::min(max_exp,crt20_mixed_max_exp(unsigned(n),bpw_limit));
        if (weighted ? cap!=max_exp : cap>max_exp)
            throw std::runtime_error("invalid Edwards CRT Stage1 NTT max_exp");
    }
    const bool mixed=n<=(pm1 ? ecm_stage1::pm1_ntt_mixed_limit : ecm_stage1::stage1_ntt_mixed_limit) &&
                     ecm_stage1::stage1_ntt_radix5(unsigned(n));
    const bool weighted_only=mixed || ecm_stage1::stage1_ntt_radix3(unsigned(n));
    const Word max_length=pm1 ? ecm_stage1::pm1_ntt_max_length : ecm_stage1::stage1_ntt_max_length;
    if(!is_stage1_ntt(s) || (!crt && (log<1 || n>max_length ||
       optional_uint(s,"log2_length",log)!=log ||
       (weighted_only ? text(s,"ntt_type")!=weighted_ntt_type : n!=(Word(1)<<log)))))
        throw std::runtime_error("invalid Stage1 NTT length");
    const Word radix2_log=crt ? ecm_stage1::stage1_ntt_length_log(unsigned(n % 3 ? n : n / 3)) :
        ecm_stage1::stage1_ntt_length_log(ecm_stage1::stage1_ntt_radix2_length(unsigned(n)));
    const auto pm1_bpw=pm1 ? uint(s,"bpw") : 0;
    if(!batch || batch>ecm_stage1::stage1_ntt_max_curves || (pm1 && (!pm1_bpw || pm1_bpw>31)) ||
       (tile==0)!=(radix2_log==0) ||
       tile>std::min(radix2_log,Word(12)) || (crt ? radix!=0 : !radix || radix>4) ||
       !uint(s,"passes_forward") || uint(s,"passes_forward")>radix2_log+mixed ||
       uint(s,"graph_bits")>64 || uint(s,"warp_tail")>1 || (!published && !uint(s,"repeats")) ||
       !(real(s,"iter_per_s")>0) || !uint(s,"ntt_memory_bytes") ||
       optional_uint(s,"naf_memory_bytes")>uint(s,"ntt_memory_bytes") ||
       (!published && (uint(s,"ntt_memory_bytes")>uint(s,"peak_bytes") ||
           ((!model_row || s.count("budget_bytes")) && uint(s,"peak_bytes")>uint(s,"budget_bytes")))) ||
       text(s,"forward").empty() || text(s,"inverse").empty())
        throw std::runtime_error("invalid Stage1 NTT measurement");
    if(is_runtime_stage1_ntt(s)) {
        const auto curve=text(s,"curve");
        const auto bits=uint(s,"reference_bits"), window=uint(s,"naf_window"), valid=optional_uint(s,"valid_curves",batch);
        const auto target=optional_uint(s,"target_bits",bits);
        const auto lcm=optional_uint(s,"lcm_multiplier",curve=="edwards" ? 48 : 1);
        if((curve!="edwards" && curve!="mont0") ||
           bits<ecm_stage1::stage1_ntt_min_exponent || bits>ecm_stage1::stage1_ntt_max_exponent ||
           target<2 || target>bits ||
           (curve=="edwards" ? lcm!=48 : lcm!=1 && lcm!=12) ||
           uint(s,"b1")<2 || (window && (curve!="edwards" || window<2 || window>12)) ||
           !valid || valid>batch || !(real(s,"curves_per_s")>0) ||
           uint(s,"dataflow")>UINT32_MAX || uint(s,"repeats")>1000000000)
            throw std::runtime_error("invalid Stage1 NTT production measurement");
    }
    if(pm1) {
        const auto steps=uint(s,"timed_steps");
        const double ms=real(s,"median_ms");
        const auto bits=uint(s,"reference_bits"), phase=uint(s,"sample_phase");
        if(!steps || !uint(s,"sample_target_ms") || !(ms>0) || phase<1 || phase>2 ||
           uint(s,"b1")<2 || uint(s,"b1")>5000000000ull ||
           bits<ecm_stage1::stage1_ntt_min_exponent || bits>uint(s,"max_exp") ||
           uint(s,"max_exp")>ecm_stage1::ntt_max_exp(unsigned(n),text(s,"ntt_type")==weighted_ntt_type,true,true) ||
           uint(s,"dataflow")>UINT32_MAX || uint(s,"repeats")>ecm_stage1::ntt_max_repeats ||
           std::abs(real(s,"iter_per_s")*ms/(1000.*batch*steps)-1)>1e-9)
            throw std::runtime_error("invalid P-1 iteration timing");
        return;
    }
    if(s.count("sample_target_ms")) {
        const auto window=uint(s,"naf_window"), width=optional_uint(s,"reference_bits");
        const auto steps=uint(s,"timed_steps"), block=uint(s,"block_steps"), target=uint(s,"sample_target_ms");
        const auto curve=text(s,"curve");
        const auto ms=real(s,"median_ms");
        const auto groups=uint(s,"repeats");
        const bool stratified=is_stratified_naf(s);
        const bool grouped=stratified || (s.count("benchmark_kind") && text(s,"benchmark_kind")==stage1_graph_ntt_kind);
        const auto pool=optional_uint(s,"sample_pool_steps",block);
        if (s.count("sample_pool_steps") && (!grouped || block>pool || (!stratified && pool!=64)))
            throw std::runtime_error("invalid Stage1 tune sample pool");
        double group_ms=ms;
        if(stratified) {
            constexpr Word max_columns=ecm_stage1::naf_tune_span*ecm_stage1::naf_tune_strata;
            const auto columns=uint(s,"naf_columns");
            if(!window || !groups || columns>UINT32_MAX || pool!=std::min(columns,max_columns) ||
               uint(s,"sample_nonzero")>block || !(real(s,"total_device_ms")>0))
                throw std::runtime_error("invalid stratified NAF sample");
            group_ms=real(s,"total_device_ms")/groups;
        }
        if(!block || (!stratified && block>64) || !steps || steps>UINT32_MAX || steps%block || (!grouped && steps>64*block) ||
           (width && (width<ecm_stage1::stage1_ntt_min_exponent || width>ecm_stage1::stage1_ntt_max_exponent ||
                      uint(s,"segments")!=(width+8191)/8192)) || (grouped ? !target || target>UINT32_MAX : target!=20 && target!=50) ||
           (s.count("sample_phase") ? !grouped || groups>ecm_stage1::ntt_max_repeats ||
                uint(s,"sample_phase")<1 || uint(s,"sample_phase")>2 :
                grouped ? groups!=3 && groups!=5 : groups!=(target==20 ? 3u : 5u)) ||
           !uint(s,"carry_bits") || uint(s,"carry_bits")>64 ||
           uint(s,"uniform_digits")>1 || uint(s,"dataflow")>UINT32_MAX ||
           (window && (curve!="edwards" || window<2 || window>12)) || uint(s,"b1")<2 ||
           (curve!="edwards" && curve!="mont0") || !(ms>0) ||
           std::abs(real(s,"iter_per_s")*group_ms/(1000.*batch*steps)-1)>1e-9 ||
           real(s,"stddev_seconds")<0)
            throw std::runtime_error("invalid Stage1 tune window");
    }
    if(s.count("batch_scope") || s.count("batch_search") || s.count("batch_roles")) {
        const auto roles=optional_uint(s,"batch_roles",0);
        if(!s.count("sample_target_ms") || !s.count("batch_scope") || text(s,"batch_scope").empty() ||
           roles>15 || ((roles&1) && batch!=1) ||
           (s.count("capacity_iter_per_s") && !(real(s,"capacity_iter_per_s")>0)))
            throw std::runtime_error("invalid Stage1 batch selection");
    }
}
// Search coverage is bookkeeping, separate from the provenance of the peak.
// Each (phase, group count) remembers the longest group target actually tested.
using GroupCoverage = std::map<std::pair<unsigned,unsigned>,unsigned>;
inline GroupCoverage group_coverage(const Fields& row) {
    GroupCoverage out;
    if(!row.count("sample_target_ms"))return out;
    if(row.count("tested_groups")) {
        std::istringstream in(text(row,"tested_groups"));
        unsigned phase,groups,ms;
        char slash,colon;
        while(in>>phase>>slash>>groups>>colon>>ms) {
            if(slash!='/' || colon!=':' || phase<1 || phase>2 || !groups ||
               groups>ecm_stage1::ntt_max_repeats || !ms)throw std::runtime_error("invalid Stage1 test coverage");
            out[{phase,groups}]=ms;
            if(in.eof())break;
            if(in.get()!=',')throw std::runtime_error("invalid Stage1 test coverage separator");
        }
        if(!in.eof() || in.fail())throw std::runtime_error("invalid Stage1 test coverage");
    }
    const unsigned groups=unsigned(uint(row,"repeats"));
    const auto phase=unsigned(optional_uint(row,"sample_phase",groups==5 ? 2 : 1));
    auto& target=out[{phase,groups}];
    target=std::max(target,unsigned(uint(row,"sample_target_ms")));
    return out;
}
inline unsigned tested_ms(const Fields& row,unsigned phase,unsigned groups) {
    if(!row.count("tested_groups") && row.count("sample_target_ms"))
        return optional_uint(row,"sample_phase",uint(row,"repeats")==5 ? 2 : 1)==phase &&
            uint(row,"repeats")==groups ? unsigned(uint(row,"sample_target_ms")) : 0;
    const auto coverage=group_coverage(row);
    const auto at=coverage.find({phase,groups});
    return at==coverage.end() ? 0 : at->second;
}
inline bool tested_fine(const Fields& row) {
    if(!row.count("tested_groups"))return optional_uint(row,"sample_phase",optional_uint(row,"repeats")==5 ? 2 : 1)==2;
    const auto coverage=group_coverage(row);
    return !coverage.empty() && coverage.rbegin()->first.first==2;
}
inline bool stage1_dominates(const Fields& a,const Fields& b) {
    return a.count("naf_memory_bytes")==b.count("naf_memory_bytes") &&
        uint(a,"ntt_memory_bytes")<=uint(b,"ntt_memory_bytes") &&
        optional_uint(a,"naf_memory_bytes")<=optional_uint(b,"naf_memory_bytes") &&
        real(a,"iter_per_s")>=real(b,"iter_per_s");
}
inline std::optional<std::array<unsigned,3>> stage1_release(const Fields& row) {
    if(!row.count("program_version") || !row.count("naf_memory_bytes"))return {};
    const auto version=text(row,"program_version");
    std::array<unsigned,3> numbers{};
    auto begin=version.data();
    const auto end=begin+version.size();
    for(size_t i=0;i<numbers.size();++i) {
        const auto result=std::from_chars(begin,end,numbers[i]);
        if(result.ec!=std::errc{})return {};
        if(i+1==numbers.size()) {
            if(result.ptr!=end)return {};
        } else {
            if(result.ptr==end || *result.ptr!='.')return {};
            begin=result.ptr+1;
        }
    }
    return numbers;
}
inline int stage1_release_order(const Fields& a,const Fields& b) {
    if(!a.count("naf_memory_bytes") || !b.count("naf_memory_bytes"))return 0;
    const auto left=stage1_release(a),right=stage1_release(b);
    if(left==right)return 0;
    return left>right ? 1 : -1;
}
inline bool stage1_supersedes(const Fields& a,const Fields& b) {
    if(const int order=stage1_release_order(a,b))return order>0;
    // Search coverage survives merging, but the published rate must come
    // from the fine run even when the recipe has no explicit USE settings.
    if(a.count("sample_phase") && b.count("sample_phase")) {
        const auto left = uint(a,"sample_phase"), right = uint(b,"sample_phase");
        if(left != right)
            return left > right && uint(a,"ntt_memory_bytes") <= uint(b,"ntt_memory_bytes") &&
                   optional_uint(a,"naf_memory_bytes") <= optional_uint(b,"naf_memory_bytes");
    }
    return stage1_dominates(a,b);
}
inline bool stage1_paired(const Fields& row) {
    return row.count("batch_scope") && text(row,"batch_scope").rfind("paired-v1/",0)==0;
}
inline bool separate_stage1_searches(const Fields& a,const Fields& b) {
    if (stage1_paired(a) != stage1_paired(b)) return true;
    if (a.count("quality") || b.count("quality")) return a!=b;
    if (a.count("history_candidate")!=b.count("history_candidate")) return true;
    if (a.count("history_candidate") && (a.at("batch_scope")!=b.at("batch_scope") ||
        optional_uint(a,"sample_phase")!=optional_uint(b,"sample_phase"))) return true;
    const bool runtime=is_runtime_stage1_ntt(a);
    if (runtime!=is_runtime_stage1_ntt(b)) return true;
    // Legacy Goldilocks observations can share a cap across arithmetic tiers.
    if (runtime && text(a,"ntt_type")==weighted_ntt_type && text(b,"ntt_type")==weighted_ntt_type &&
        stage1_min_exp(a)!=stage1_min_exp(b)) return true;
    if (edwards_crt_type(a) && edwards_crt_type(b) &&
        ((!runtime && optional_uint(a,"reference_bits")!=optional_uint(b,"reference_bits")) ||
         optional_uint(a,"b1")!=optional_uint(b,"b1"))) return true;
    return a.count("batch_search") && b.count("batch_search") &&
           a.at("batch_scope")!=b.at("batch_scope");
}

inline void merge_stage1_history(Fields& old,const Fields& sample,bool observation) {
    if(optional_uint(sample,"explicit_batch"))old["explicit_batch"]="1";
    // A different release can change allocation and timing. Only user intent
    // survives replacing an old release's measurement.
    if(stage1_release_order(old,sample))return;
    const auto observations=[](const Fields& r) {
        return optional_uint(r,"runtime_observations",is_runtime_stage1_ntt(r) ? uint(r,"repeats") : 0);
    };
    const Word a=observations(old), b=observations(sample);
    if(a || b)old["runtime_observations"]=std::to_string(observation ? std::min<Word>(1000000000,a+b) : std::max(a,b));
    if(!old.count("sample_target_ms") || !sample.count("sample_target_ms"))return;
    auto coverage=group_coverage(old);
    for(const auto& entry:group_coverage(sample))
        coverage[entry.first]=std::max(coverage[entry.first],entry.second);
    const bool pinned=optional_uint(old,"explicit_batch") || optional_uint(sample,"explicit_batch");
    const Fields& membership=sample.count("batch_scope") ? sample : old;
    Fields bookkeeping;
    for(const char* k:{"batch_scope","batch_search","batch_roles","capacity_iter_per_s"})
        if(membership.count(k))bookkeeping[k]=membership.at(k);
    if(old.count("batch_scope") && sample.count("batch_scope") && old.at("batch_scope")==sample.at("batch_scope") &&
       old.find("batch_search")!=old.end() && sample.count("batch_search") && old.at("batch_search")==sample.at("batch_search"))
        bookkeeping["batch_roles"]=std::to_string(optional_uint(old,"batch_roles") | optional_uint(sample,"batch_roles"));
    for(const char* k:{"batch_scope","batch_search","batch_roles","capacity_iter_per_s"})old.erase(k);
    old.insert(bookkeeping.begin(),bookkeeping.end());
    if(pinned)old["explicit_batch"]="1";
    if(coverage.size()>1 || (!coverage.empty() && coverage.begin()->second>optional_uint(old,"sample_target_ms"))) {
        std::ostringstream out;
        for(const auto& entry:coverage) {
            if(out.tellp()>0)out<<',';
            out<<entry.first.first<<'/'<<entry.first.second<<':'<<entry.second;
        }
        old["tested_groups"]=quoted(out.str());
    }
}

inline bool stage1_auto_graph(const Fields& row) {
    if(!row.count("batch_scope") || !row.count("batch_search"))return false;
    const auto scope=text(row,"batch_scope");
    std::istringstream options(scope.substr(0,scope.find(':')));
    std::array<std::string,7> fields;
    for(auto& field:fields)if(!std::getline(options,field,'/'))return false;
    // scope stores curve, NAF, profile, tile, outer, Graph and warp tail.
    return options.eof() && fields[2]=="0" && fields[5]=="-1";
}

inline bool compact_stage1_graphs(std::vector<Fields>& rows) {
    const auto less=[&](size_t a,size_t b) {
        for(const auto* key:{"batch_scope","batch_search","benchmark_kind"}) {
            const auto left=rows[a].find(key),right=rows[b].find(key);
            if((left==rows[a].end())!=(right==rows[b].end()))return left==rows[a].end();
            if(left!=rows[a].end() && left->second!=right->second)return left->second<right->second;
        }
        return matrix_row_less(rows[a],rows[b],ntt_row_order,"graph_bits");
    };
    std::map<size_t,std::vector<size_t>,decltype(less)> groups(less);
    for(size_t i=0;i<rows.size();++i)if(stage1_auto_graph(rows[i]))groups[i].push_back(i);
    std::vector<bool> removed(rows.size());
    size_t count=0;
    for(const auto& entry:groups) {
        const auto& indices=entry.second;
        if(indices.size()<2)continue;
        for(const auto i:indices) {
            const auto& row=rows[i];
            if(optional_uint(row,"batch_roles") || optional_uint(row,"explicit_batch"))continue;
            const auto graph=uint(row,"graph_bits");
            const auto coverage=group_coverage(row);
            for(const auto j:indices) {
                const auto& peer=rows[j];
                const auto other_graph=uint(peer,"graph_bits");
                if(graph==other_graph || !stage1_dominates(peer,row))continue;
                if(!std::all_of(coverage.begin(),coverage.end(),[&](const auto& sample){
                    return tested_ms(peer,sample.first.first,sample.first.second)>=sample.second;
                }))continue;
                // Break exact ties without removing both interchangeable Graphs.
                if(graph<other_graph && stage1_dominates(row,peer) && group_coverage(peer)==coverage)continue;
                removed[i]=true;
                ++count;
                break;
            }
        }
    }
    if(!count)return false;
    size_t index=0;
    rows.erase(std::remove_if(rows.begin(),rows.end(),[&](const Fields&){return removed[index++];}),rows.end());
    return true;
}

inline void keep_stage1_winners(std::vector<Fields>& rows) {
    using Key = std::tuple<Word,Word,Word,Word,Word,Word,std::string,std::string,std::string,std::string,std::string>;
    std::map<Key,size_t> winners;
    std::vector<bool> removed(rows.size());
    const auto score=[](const Fields& row) {
        return std::make_tuple(tested_fine(row), real(row,"iter_per_s"),
                               UINT64_MAX-uint(row,"peak_bytes"),UINT64_MAX-uint(row,"ntt_memory_bytes"));
    };
    for(size_t i=0;i<rows.size();++i) {
        auto& row=rows[i];
        if(is_runtime_stage1_ntt(row) || row.count("quality") || row.count("prpll_build_kernel") || edwards_crt_type(row))continue;
        const auto type=text(row,"ntt_type");
        const auto field=[&](const char* key) { return row.count(key) ? text(row,key) : std::string{}; };
        // Weighted digit widths follow p/length. Linear packing can be fixed
        // independently, so retain its winner at each tested digit width.
        const auto scope=field("batch_scope");
        const bool scoped=stage1_paired(row) || row.count("curve") || scope.rfind("pm1-fixed/",0)==0;
        const Key key{uint(row,"condition"),uint(row,"length"),uint(row,"max_exp"),uint(row,"batch"),
                      type==linear_ntt_type ? recorded_ntt_bpw(row) : 0,optional_uint(row,"naf_window"),
                      type,field("curve"),field("benchmark_kind"),
                      scoped ? scope : "",scoped ? field("batch_search") : ""};
        const auto [at,inserted]=winners.emplace(key,i);
        if(inserted)continue;
        const auto other=at->second;
        const auto winner=score(row)>score(rows[other]) ? i : other;
        const auto loser=winner==i ? other : i;
        auto& retained=rows[winner];
        const auto roles=optional_uint(row,"batch_roles") | optional_uint(rows[other],"batch_roles");
        if(roles)retained["batch_roles"]=std::to_string(roles);
        if(!retained.count("capacity_iter_per_s") && rows[loser].count("capacity_iter_per_s"))
            retained["capacity_iter_per_s"]=rows[loser].at("capacity_iter_per_s");
        if(optional_uint(row,"explicit_batch") || optional_uint(rows[other],"explicit_batch"))
            retained["explicit_batch"]="1";
        removed[loser]=true;
        at->second=winner;
    }
    size_t i=0;
    rows.erase(std::remove_if(rows.begin(),rows.end(),[&](const Fields&){return removed[i++];}),rows.end());
}
inline bool measured(const Fields &sample){return required(sample,"source")=="\"measured\"";}
inline bool runtime_observation(const Fields &sample) {
    return sample.count("benchmark_kind") && text(sample,"benchmark_kind")=="runtime_save";
}
inline double average(const std::vector<double> &values) {
    double mean=0;size_t n=0;for(double x:values)mean+=(x-mean)/double(++n);return mean;
}
inline double deviation(const std::vector<double> &values) {
    double mean=0,m2=0;size_t n=0;
    for(double x:values){const double delta=x-mean;mean+=delta/double(++n);m2+=delta*(x-mean);}
    return n>1?std::sqrt(std::max(0.,m2/double(n-1))):0;
}
inline void validate_ntt_summary(const Fields &s) {
    validate_provenance(s);
    const auto n=uint(s,"length"),b=uint(s,"batch");
    if(n<8 || n>(1ull<<27) || (n&(n-1)) || !b || b>65535 || uint(s,"bad") ||
       text(s,"source")!="measured" || text(s,"status")!="measured" ||
       text(s,"unit")!="field_convolution" || text(s,"reference_kind")!="gmp_3x3_distinct_constant_v1" ||
       uint(s,"verified_words_per_sample")!=n*b || !uint(s,"repeats") || uint(s,"repeats")>1000000000 ||
       !(real(s,"mean_seconds")>0))throw std::runtime_error("unchecked portable NTT summary");
    Word log=0;for(auto x=n;x>1;x>>=1)++log;
    const double seconds=real(s,"mean_seconds");
    auto close=[](double a,double b){return std::abs(a-b)<=1e-9*std::max(std::abs(a),std::abs(b));};
    if(uint(s,"log2_length")!=log || !close(real(s,"conv_iter_per_s"),b/seconds) ||
       !close(real(s,"batch_iter_per_s"),1/seconds))throw std::runtime_error("inconsistent portable NTT summary");
    if(s.count("iter_per_s") && !close(real(s,"iter_per_s"),b/seconds))
        throw std::runtime_error("inconsistent NTT convolution throughput");
    if(s.count("passes_forward") && (!uint(s,"passes_forward") || uint(s,"passes_forward")>log+1))
        throw std::runtime_error("invalid NTT forward pass count");
    if(s.count("tile") && s.count("max_radix_bits") && uint(s,"tile")<=log && uint(s,"max_radix_bits")) {
        const auto remaining=log-uint(s,"tile"),radix=uint(s,"max_radix_bits");
        const auto passes=remaining/radix+(remaining%radix!=0)+(uint(s,"tile")!=0);
        if(s.count("passes_forward") && uint(s,"passes_forward")!=passes)
            throw std::runtime_error("inconsistent NTT forward pass count");
    }
    const auto sd=real(s,"stddev_seconds");uint(s,"condition");
    if(uint(s,"repeats")==1 && sd!=0)throw std::runtime_error("single NTT observation has dispersion");
    for(const auto &f:s)if(!f.second.empty() && f.second.front()=='[')
        throw std::runtime_error("portable NTT contains sampling arrays");
}
inline void strip_ntt_auxiliary_timing(Fields &s) {
    for(const char *key:{"setup_seconds","warmup_seconds","verification_seconds"})s.erase(key);
}
inline bool sample_groot_layout(const Fields &s) {
    if(s.count("groot_balanced"))return uint(s,"groot_balanced")!=0;
    const auto bits=optional_uint(s,"arithmetic_bits",optional_uint(s,"carrier_exponent")?uint(s,"carrier_exponent"):uint(s,"target_bits"));
    const auto d=uint(s,"d");if(d<6)throw std::runtime_error("invalid layout D");
    return legacy_groot_layout((bits+63)/64,uint(s,"b2")/d+2,cost::phi(d)/2);
}
inline std::string runtime_group(const Fields &s) {
    std::string key=path_key(s);
    for(const char *field:{"condition","target_bits","arithmetic_bits","carrier_exponent","modulus_kind",
                          "b1","b2","d","fold_resident","frontier_resident","execution_path"})
        key+=std::string(field)+'='+required(s,field)+';';
    if(s.count("b2_min"))key+="b2_min="+std::to_string(optional_uint(s,"b2_min"))+';';
    for(const char *field:{"giant_chunk_points","giant_chain_min","giant_force_ladder"}) {
        const auto at=s.find(field);key+=std::string(field)+'='+(at==s.end()?"absent":at->second)+';';
    }
    key+="baby_coop="+std::to_string(optional_uint(s,"baby_coop"))+";giant_coop="+std::to_string(optional_uint(s,"giant_coop"))+";seed_coop="+std::to_string(optional_uint(s,"seed_coop"))+";";
    for(const char *field:{"reduce_coop","reduce_threads","reduce_kernel"})key+=std::string(field)+"="+std::to_string(optional_uint(s,field))+";";
    key+="tail_balance="+std::to_string(optional_uint(s,"giant_tail_balance"))+";chain_block="+std::to_string(optional_uint(s,"giant_chain_block",64))+";";
    return key+"groot_balanced="+(sample_groot_layout(s)?"1;":"0;")+"groot_subtree="+std::to_string(optional_uint(s,"groot_subtree"))+';';
}
inline std::string scope(const Fields &s) {
    // Formal calibration and production timing remain distinct populations.
    if(runtime_observation(s))return "runtime;"+runtime_group(s);
    std::string key="formal;"+path_key(s);
    if(s.count("b2_min"))key+="b2_min="+std::to_string(optional_uint(s,"b2_min"))+';';
    for(const char *field:{"condition","target_bits","arithmetic_bits","carrier_exponent","modulus_kind",
                          "b1","b2","d","fold_resident","frontier_resident","execution_path"}) {
        const auto &value=required(s,field);key+=std::to_string(value.size())+":"+value;
    }
    for(const char *field:{"giant_chunk_points","giant_chain_min","giant_force_ladder"})
        key+=std::string(field)+'='+std::to_string(optional_uint(s,field, std::string(field)=="giant_chain_min"?32768:0))+';';
    key+="baby_coop="+std::to_string(optional_uint(s,"baby_coop"))+";giant_coop="+std::to_string(optional_uint(s,"giant_coop"))+";seed_coop="+std::to_string(optional_uint(s,"seed_coop"))+";";
    for(const char *field:{"reduce_coop","reduce_threads","reduce_kernel"})key+=std::string(field)+"="+std::to_string(optional_uint(s,field))+";";
    key+="tail_balance="+std::to_string(optional_uint(s,"giant_tail_balance"))+";chain_block="+std::to_string(optional_uint(s,"giant_chain_block",64))+";";
    return key+"groot_balanced="+(sample_groot_layout(s)?"1;":"0;")+"groot_subtree="+std::to_string(optional_uint(s,"groot_subtree"))+';';
}
inline void validate(const Fields &s) {
    const auto reduce=optional_uint(s,"reduce_coop"),threads=optional_uint(s,"reduce_threads"),kernel=optional_uint(s,"reduce_kernel");
    if((reduce!=0 && reduce!=32 && reduce!=255) || (reduce==32 &&
        ((threads!=64 && threads!=96 && threads!=128) || (kernel<1 || kernel>4))) || (reduce!=32 && (threads || kernel)))
        throw std::runtime_error("invalid S4 arithmetic backend");
    if(reduce==32 && (uint(s,"arithmetic_bits")<=8192 || text(s,"modulus_kind")=="mersenne"))throw std::runtime_error("unsupported cooperative S4 sample");
    const auto baby=optional_uint(s,"baby_coop"),giant=optional_uint(s,"giant_coop"),seed=optional_uint(s,"seed_coop");
    if((baby!=0 && baby!=32 && baby!=255) || (giant!=0 && giant!=16 && giant!=32 && giant!=255) || (seed!=0 && seed!=32 && seed!=255))
        throw std::runtime_error("invalid point arithmetic backend");
    if(optional_uint(s,"giant_tail_balance")>1 || (optional_uint(s,"giant_chain_block",64)!=32 && optional_uint(s,"giant_chain_block",64)!=64))throw std::runtime_error("invalid point policy");
    if(optional_uint(s,"groot_balanced")>1)throw std::runtime_error("invalid G-root layout");
    if(optional_uint(s,"groot_subtree")>1)throw std::runtime_error("invalid G-tree subtree mode");
    validate_provenance(s);
    const auto bits=uint(s,"target_bits"),arithmetic=uint(s,"arithmetic_bits"),carrier=uint(s,"carrier_exponent");
    if(optional_uint(s,"groot_subtree") && (arithmetic>72*64 || text(s,"modulus_kind")!="mersenne"))
        throw std::runtime_error("unsupported G-tree subtree sample");
    if(((baby && baby!=255) || (giant && giant!=255) || (seed && seed!=255)) && arithmetic<=8192)
        throw std::runtime_error("cooperative point sample has unsupported arithmetic width");
    if(s.count("point_check_seconds") && !(real(s,"point_check_seconds")>=0))
        throw std::runtime_error("invalid point startup check time");
    const auto b1=uint(s,"b1"),b2=uint(s,"b2"),d=uint(s,"d");
    const auto b2_min=optional_uint(s,"b2_min");
    if(bits<2 || bits>16384 || arithmetic<bits || arithmetic>16384 || (carrier && carrier!=arithmetic) ||
       (!carrier && bits!=arithmetic) || b1<2 || b2<=b1 || b2>Word(INT64_MAX)-8192 ||
       (b2_min && (b2_min<b1 || b2_min>=b2)) ||
       d<6 || d%2 || d>200000000 || uint(s,"p")!=cost::phi(d)/2 ||
       uint(s,"fold_resident")>1 || uint(s,"frontier_resident")>1 ||
       !(real(s,"mean_seconds")>0) || uint(s,"repeats")>1000000000)
        throw std::runtime_error("invalid portable ECM sample shape/cost");
    const auto kind=text(s,"modulus_kind"),source=text(s,"source");
    if((kind!="generic" && kind!="mersenne") || (carrier && kind!="mersenne") ||
       (source!="measured" && source!="model" && source!="calibrated" && source!="interpolated" && source!="extrapolated"))
        throw std::runtime_error("unsupported portable ECM source/arithmetic");
    if(measured(s) && (!uint(s,"repeats") ||
       (s.count("verified")?uint(s,"verified")!=1:
        (uint(s,"clean")!=1 || uint(s,"bad") || uint(s,"hits") || !uint(s,"selftest_cases") || !uint(s,"checked")))))
        throw std::runtime_error("portable measurement lacks completed arithmetic evidence");
    if(runtime_observation(s) && !measured(s))
        throw std::runtime_error("invalid runtime aggregate count");
    if(s.count("required_free_bytes") && !uint(s,"required_free_bytes"))
        throw std::runtime_error("invalid Stage2 memory requirement");
    if(optional_uint(s,"runtime_probe")>1)throw std::runtime_error("invalid runtime probe marker");
    const auto spread=real(s,"stddev_seconds");
    if(uint(s,"repeats")==1 && spread!=0)throw std::runtime_error("single observation has nonzero standard deviation");
    uint(s,"condition");text(s,"execution_path");
    for(const auto &field:s)if(!field.second.empty() && field.second.front()=='[')
        throw std::runtime_error("portable summaries must not contain sampling arrays");
    if(optional_uint(s,"validation_count"))real(s,"validation_max_relative_error");
    else if(s.count("validation_max_relative_error"))throw std::runtime_error("portable error without independent validation");
    if(s.count("measured_model_ratio") || s.count("predicted_seconds") || s.count("prediction_model") || s.count("prediction_basis")) {
        const auto predicted=real(s,"predicted_seconds"),ratio=real(s,"measured_model_ratio");
        const auto basis=text(s,"prediction_basis");text(s,"prediction_model");
        if(!measured(s) || !(predicted>0 && ratio>0) ||
           (basis!="before_measurement" && basis!="leave_one_out") ||
           std::abs(ratio-real(s,"mean_seconds")/predicted)>1e-9*std::max(1.,ratio))
            throw std::runtime_error("inconsistent measured/model time ratio");
    }
}
struct Ignore {
    bool gpu=true,driver=true,cuda=true,backend=true,memory=false,environment=true;
    static Ignore parse(const std::string &list) {
        Ignore out;out.gpu=out.driver=out.cuda=out.backend=out.environment=false;
        std::set<std::string> seen;std::istringstream in(list);std::string item;
        while(std::getline(in,item,',')) {
            item=stage1_cost::trim(item);if(item.empty() || !seen.insert(item).second)throw std::runtime_error("invalid tune ignore list");
            if(item=="gpu")out.gpu=true;else if(item=="driver")out.driver=true;else if(item=="cuda")out.cuda=true;
            else if(item=="backend")out.backend=true;else if(item=="memory")out.memory=true;
            else if(item=="environment")out.environment=true;else throw std::runtime_error("unknown tune ignore item: "+item);
        }return out;
    }
};
inline bool matches(const Fields &old,const Fields &current,const Ignore &ignore) {
    if(old.empty())return false;
    if(old.count("device") || current.count("device")) {
        const auto model=device_model(old);
        return !model.empty() && model==device_model(current);
    }
    auto same=[&](const char *key){auto a=old.find(key),b=current.find(key);return a!=old.end() && b!=current.end() && a->second==b->second;};
    // Actual point arithmetic is a row/Shape identity, independent of the
    // requested environment policy in legacy condition tables.
    // S4 cost populations cannot cross arithmetic policies. Missing means the
    // scalar legacy baseline; NTT tables erase this separate policy below.
    // Actual reduction mode and variant are row/Shape identities.
    if(old.count("env_s4_weighted")!=current.count("env_s4_weighted") ||
       (old.count("env_s4_weighted") && !same("env_s4_weighted")))return false;
    const auto half_inverse=[](const Fields &fields) {
        const auto it=fields.find("env_s4_half_inverse");
        return fields.count("env_s4_weighted") && it!=fields.end() && it->second=="1";
    };
    if(half_inverse(old)!=half_inverse(current))return false;
    if(!ignore.gpu && (!same("uuid_hex") || !same("sm_major") || !same("sm_minor")))return false;
    if(!ignore.driver && !same("cuda_driver"))return false;
    if(!ignore.cuda && !same("cuda_runtime"))return false;
    if(!ignore.backend && (!same("gl_fixed_mode") || !same("outer_unroll_u") || !same("add_sub_mask")))return false;
    if(!ignore.environment) {
        // The request permits borrowing; the row/Shape records whether it
        // actually happened. Old profiles also stored this redundant request
        // in their environment. Do not split unchanged schedules on that flag.
        auto relevant=[](const std::string &key) {
            return key.compare(0,4,"env_")==0 && key!="env_giant_tail_balance" &&
                key!="env_s4_coop_reduce" && key!="env_s4_coop_tpb" && key!="env_s4_coop_kernel" && key!="env_baby_coop" && key!="env_giant_coop" && key!="env_giant_seed_coop";
        };
        for(const auto &f:old)if(relevant(f.first) && !same(f.first.c_str()))return false;
        for(const auto &f:current)if(relevant(f.first) && !same(f.first.c_str()))return false;
    }
    // Memory equality is checked against each actual candidate's execution_path,
    // not raw batch/arena/fold budget numbers stored in the condition.
    return true;
}
inline bool ntt_matches(const Fields& old,const Fields& current,const Ignore &ignore) {
    return matches(convolution_condition(old),convolution_condition(current),ignore);
}
// Restricted TOML arrays contain scalar table cells, never trial samples.
inline std::vector<std::string> scalar_array(const std::string &input) {
    auto result=read_matrix_row(input);
    for(const auto& value:result)fields("{\"v\":"+value+"}");
    return result;
}
inline std::string compact_literal(const std::string &value) {
    if(value.empty() || value.front()=='[')throw std::runtime_error("cannot persist trial arrays");
    if(value.front()=='"' || value=="true" || value=="false" || value.find_first_of(".eE")==value.npos)return value;
    const auto number=real(Fields{{"v",value}},"v");char buffer[64];
    const auto written=std::to_chars(buffer,buffer+sizeof(buffer),number);
    if(written.ec!=std::errc{})throw std::runtime_error("cannot format tune cell");
    return std::string(buffer,written.ptr);
}

inline Fields compact_sample(Fields s) {
    if(!s.count("groot_balanced"))s["groot_balanced"]=sample_groot_layout(s)?"1":"0";
    if(!s.count("groot_subtree"))s["groot_subtree"]="0";
    if(!s.count("giant_tail_balance"))s["giant_tail_balance"]="0";
    if(!s.count("giant_chain_block"))s["giant_chain_block"]="64";
    validate(s);
    if(measured(s)) {
        s["verified"]="1";
        if(!optional_uint(s,"runtime_probe",1))s["preferred_order"]=std::to_string(optional_uint(s,"runtime_completed_ns"));
    }
    static const std::set<std::string> keep={
        "point_square","resident_products","s4_mode","s4_slices",
        "condition","target_bits","arithmetic_bits","carrier_exponent","modulus_kind","b1","b2","b2_min","d","p",
        "fold_resident","frontier_resident","execution_path","giant_chunk_points","giant_chain_min","giant_force_ladder","groot_balanced","groot_subtree","giant_tail_balance","giant_chain_block","baby_coop","giant_coop","seed_coop","reduce_coop","reduce_threads","reduce_kernel",
        "source","benchmark_kind","program_version","updated_at","verified","repeats","mean_seconds","stddev_seconds",
        "required_free_bytes","preferred_order","validation_count","validation_max_relative_error",
        "phase_shape_seconds","phase_setup_seconds","phase_baby_seconds","phase_ftree_seconds","phase_main_setup_seconds",
        "phase_inverse_setup_seconds","phase_giant_loop_seconds","phase_descent_seconds","phase_accum_seconds","phase_finalize_seconds",
        "giant_seconds","gtrees_seconds","fold_seconds","point_check_seconds","model_relative_error_allowance"};
    for(auto i=s.begin();i!=s.end();)if(!keep.count(i->first))i=s.erase(i);else ++i;
    return s;
}
// Merge sufficient statistics, preserving slow observations and sample variance.
inline bool combine(Fields &old,const Fields &sample,Word limit=1000000000) {
    const auto n=uint(old,"repeats"),m=uint(sample,"repeats");
    if(n>=limit || m>limit-n)return false;
    const double a=real(old,"mean_seconds"),b=real(sample,"mean_seconds"),delta=b-a;
    const double x=real(old,"stddev_seconds"),y=real(sample,"stddev_seconds");
    const double m2=double(n-1)*x*x+double(m-1)*y*y+delta*delta*double(n)*double(m)/double(n+m);
    if(sample.count("point_check_seconds") && !old.count("point_check_seconds"))old["point_check_seconds"]="0";
    for(auto &f:old)if(f.first!="stddev_seconds" && f.first.size()>=8 &&
        f.first.compare(f.first.size()-8,8,"_seconds")==0 && sample.count(f.first))
        f.second=numeric(real(old,f.first.c_str())+(real(sample,f.first.c_str())-real(old,f.first.c_str()))*double(m)/double(n+m));
    old["mean_seconds"]=numeric(a+delta*double(m)/double(n+m));
    old["stddev_seconds"]=numeric(std::sqrt(std::max(0.,m2/double(n+m-1))));old["repeats"]=std::to_string(n+m);
    if(sample.count("required_free_bytes"))
        old["required_free_bytes"]=std::to_string(std::max(optional_uint(old,"required_free_bytes"),uint(sample,"required_free_bytes")));
    const auto order=std::max(optional_uint(old,"preferred_order"),optional_uint(sample,"preferred_order"));
    if(order)old["preferred_order"]=std::to_string(order);
    const auto checks=optional_uint(old,"validation_count")+optional_uint(sample,"validation_count");
    if(checks){old["validation_count"]=std::to_string(checks);old["validation_max_relative_error"]=numeric(std::max(optional_real(old,"validation_max_relative_error"),optional_real(sample,"validation_max_relative_error")));}
    merge_provenance(old,sample);
    return true;
}
// Independent runs are combined at their source. Imported summaries can overlap.
inline bool prefer_snapshot(Fields &old,const Fields &sample) {
    const auto n=uint(old,"repeats"),m=uint(sample,"repeats");
    const auto memory=std::max(optional_uint(old,"required_free_bytes"),optional_uint(sample,"required_free_bytes"));
    const auto order=std::max(optional_uint(old,"preferred_order"),optional_uint(sample,"preferred_order"));
    bool changed=m>n || (m==n && updated_at(sample)>updated_at(old));
    if(changed)old=sample;
    if(memory>optional_uint(old,"required_free_bytes")){
        old["required_free_bytes"]=std::to_string(memory);changed=true;
    }
    if(order>optional_uint(old,"preferred_order")){
        old["preferred_order"]=std::to_string(order);changed=true;
    }
    return changed;
}
inline void hydrate(Fields &s,const Fields &condition,bool ntt=false) {
    if(!s.count("program_version") && condition.count("program_version"))s["program_version"]=condition.at("program_version");
    if(ntt) {
        const auto n=uint(s,"length"),b=uint(s,"batch");Word log=0;for(auto x=n;x>1;x>>=1)++log;
        if(s.count("log2_length") && uint(s,"log2_length")!=log)
            throw std::runtime_error("inconsistent NTT length logarithm");
        s["log2_length"]=std::to_string(log);s["source"]=s["status"]="\"measured\"";s["unit"]="\"field_convolution\"";
        s["reference_kind"]="\"gmp_3x3_distinct_constant_v1\"";s["verified_words_per_sample"]=std::to_string(n*b);s["bad"]="0";
        if(!s.count("mean_seconds"))s["mean_seconds"]=numeric(b/real(s,"iter_per_s"));
        if(s.count("batch_iter_per_s") && std::abs(real(s,"batch_iter_per_s")-1/real(s,"mean_seconds"))>
            1e-9*std::max(real(s,"batch_iter_per_s"),1/real(s,"mean_seconds")))
            throw std::runtime_error("inconsistent NTT batch throughput");
        s["conv_iter_per_s"]=numeric(b/real(s,"mean_seconds"));s["batch_iter_per_s"]=numeric(1/real(s,"mean_seconds"));
        if(s.count("iter_per_s") && std::abs(real(s,"iter_per_s")-b/real(s,"mean_seconds"))>
            1e-9*std::max(real(s,"iter_per_s"),b/real(s,"mean_seconds")))
            throw std::runtime_error("inconsistent NTT convolution throughput");
        if(!s.count("iter_per_s"))s["iter_per_s"]=s["conv_iter_per_s"];
        if(!s.count("passes_forward") && s.count("tile") && s.count("max_radix_bits") &&
            uint(s,"tile")<=log && uint(s,"max_radix_bits")) {
            const auto remaining=log-uint(s,"tile"),radix=uint(s,"max_radix_bits");
            s["passes_forward"]=std::to_string(remaining/radix+(remaining%radix!=0)+(uint(s,"tile")!=0));
        }
    } else {
        // Legacy opt-in snapshots describe a request, not an observed device
        // route. Keep these rows as unknown rather than assigning false costs.
        for(const char *key:{"baby_coop","giant_coop"})if(!s.count(key)) {
            const auto env=std::string("env_")+key;
            const auto bits=optional_uint(s,"arithmetic_bits",optional_uint(s,"carrier_exponent")?uint(s,"carrier_exponent"):uint(s,"target_bits"));
            s[key]=optional_uint(condition,env.c_str()) && bits>8192 && bits<=16384?"255":"0";
        }
        if(!s.count("seed_coop"))s["seed_coop"]=optional_uint(condition,"env_giant_seed_coop")?"255":"0";
        if(!s.count("reduce_coop")) {
            const auto bits=optional_uint(s,"arithmetic_bits",optional_uint(s,"carrier_exponent")?uint(s,"carrier_exponent"):uint(s,"target_bits"));
            const bool possible=bits>8192 && bits<=16384 && (text(s,"modulus_kind")!="mersenne" || !optional_uint(condition,"env_s4_mersenne",1));
            s["reduce_coop"]=optional_uint(condition,"env_s4_coop_reduce") && possible?"255":"0";
        }
        if(!s.count("reduce_threads"))s["reduce_threads"]="0";
        if(!s.count("reduce_kernel"))s["reduce_kernel"]="0";
        const auto d=uint(s,"d");if(d<6 || d>200000000 || d%2)throw std::runtime_error("invalid tune D");
        const Fields derived={{"arithmetic_bits",std::to_string(optional_uint(s,"carrier_exponent")?uint(s,"carrier_exponent"):uint(s,"target_bits"))},
            {"p",std::to_string(cost::phi(uint(s,"d"))/2)},
            {"execution_path",ecm_stage2::tune::portable::quoted(uint(s,"fold_resident")?(uint(s,"frontier_resident")?"resident":"host_frontier"):"host_fold_frontier")}};
        for(const auto &f:derived){if(s.count(f.first) && s.at(f.first)!=f.second)throw std::runtime_error("inconsistent derived tune field");s[f.first]=f.second;}
        if(!s.count("groot_balanced"))s["groot_balanced"]=sample_groot_layout(s)?"1":"0";
        if(!s.count("groot_subtree"))s["groot_subtree"]="0";
        if(!s.count("giant_tail_balance"))s["giant_tail_balance"]="0";
        if(!s.count("giant_chain_block"))s["giant_chain_block"]="64";
    }
}
struct Profile {
    static constexpr size_t max_conditions=256;
    Fields metadata;
    TuneComments comments;
    std::map<Word,Fields> conditions;
    std::vector<Fields> samples,ntt,stage1_ntt,edwards_prpll,pm1_stage1,parallel,stage1_probes;
    bool stage1_compacted=false;
    // The CPU Stage2 worker owns these rows. CUDA never uses them as evidence.
    std::string cpu_stage2_tables;
    Word revision=0;
    // Local receipts are never part of the portable matrix. Without a receipt
    // a copied timing is useful for selection, not for pooling sample variance.
    std::map<std::string,std::string> sources;
    void note_source(const Fields& row) {
        const auto& f=conditions.at(uint(row,"condition"));
        if (!f.count("uuid_hex") || !row.count("updated_at")) return;
        const auto stamp=updated_at(row);
        if (!stamp.empty()) sources[stamp]=text(f,"uuid_hex");
    }
    bool same_source(const Fields& a,const Fields& b) const {
        if (!model_file()) return true;
        const auto x=sources.find(updated_at(a)),y=sources.find(updated_at(b));
        return x!=sources.end() && y!=sources.end() && x->second==y->second;
    }
    bool model_file() const { return metadata.count("device") && metadata.count("sm"); }
    bool model_row(const Fields& row) const {
        // An import can stage model rows before the destination gets its header.
        return model_file() || conditions.at(uint(row,"condition")).count("device");
    }
    bool accepts(const Fields& row,const Fields& current,const Ignore& ignore,bool pair=false) const {
        const auto& identity=conditions.at(uint(row,"condition"));
        return matches(identity,current,ignore) && (!model_file() || path_matches(row,current,pair));
    }
    // Live calibration may temporarily intern request settings, but all stored
    // rows reference the sole model. Never serialize those transient handles.
    void bind_path(Fields& row,bool pair=false) const {
        if (!model_file()) return;
        const auto& context=conditions.at(uint(row,"condition"));
        if (!context.count("device")) {
            auto path=execution_path(row,context,pair);
            row.insert(path.begin(),path.end());
        }
        row["condition"]="0";
    }
    Word condition(Fields fields) {
        fields=compact_condition(std::move(fields));
        if (model_file()) {
            if (device_model(fields)!=conditions.at(0))
                throw std::runtime_error("GPU model differs from tune profile; choose a separate tune file");
            if (fields.count("device") || fields.size()==1) return 0;
        }
        for(const auto &old:conditions)if(old.second==fields)return old.first;
        const bool empty_default=conditions.count(0) && conditions.at(0).empty();
        if(conditions.size()>=max_conditions+empty_default)throw std::runtime_error("too many portable tune conditions");
        const Word id=conditions.empty()?0:conditions.rbegin()->first+1;conditions.emplace(id,fields);return id;
    }
    void update_stage1_probe(Fields row) {
        const auto id=uint(row,"condition"),bits=uint(row,"operand_bits"),batch=uint(row,"batch");
        const auto torsion=uint(row,"scalar_multiplier");
        const auto param=optional_uint(row,"montgomery_param");
        if(!conditions.count(id) || bits<2 || bits>16384 || !batch || batch>512 ||
           (param!=0 && param!=2 && param!=3) ||
           (torsion!=1 && torsion!=12) || uint(row,"probe_b1")<2 ||
           !(real(row,"iter_per_s")>0))
            throw std::runtime_error("invalid Stage1 Auto B2 tune row");
        for(auto &old:stage1_probes) {
            if(uint(old,"condition")!=id || uint(old,"operand_bits")!=bits ||
               uint(old,"batch")!=batch || uint(old,"scalar_multiplier")!=torsion ||
               optional_uint(old,"montgomery_param")!=param)continue;
            if(real(row,"iter_per_s")>real(old,"iter_per_s"))old=std::move(row);
            return;
        }
        stage1_probes.push_back(std::move(row));
    }
    bool update(Fields sample,Word runtime_limit=10,bool fresh=true) {
        if(!conditions.count(uint(sample,"condition")))throw std::runtime_error("unknown measurement condition");
        hydrate(sample,conditions.at(uint(sample,"condition")));
        if (fresh && measured(sample)) note_source(sample);
        bind_path(sample);
        sample=compact_sample(std::move(sample));
        const auto key=scope(sample);
        if(runtime_observation(sample)) {
            if(runtime_limit<1 || runtime_limit>1000)throw std::runtime_error("runtime sample limit must be 1..1000");
        }
        for(auto &old:samples)if(scope(old)==key) {
            if(measured(old) && !measured(sample))return false;
            if(measured(old) && measured(sample)) {
                const Word limit=runtime_observation(sample)?std::max(runtime_limit,uint(old,"repeats")):1000000000;
                if (fresh && !same_source(old,sample)) {
                    if (uint(sample,"repeats")>limit) return false;
                    old=std::move(sample);
                } else if(fresh?!combine(old,sample,limit):!prefer_snapshot(old,sample))return false;
            } else {if(old==sample)return false;old=std::move(sample);}
            ++revision;return true;
        }
        if(fresh && runtime_observation(sample) && uint(sample,"repeats")>runtime_limit)return false;
        samples.push_back(std::move(sample));++revision;return true;
    }
    bool update_ntt(Fields sample,bool fresh=true) {
        validate_ntt_summary(sample);
        strip_ntt_auxiliary_timing(sample);
        if(!conditions.count(uint(sample,"condition")))throw std::runtime_error("unknown NTT measurement condition");
        if (fresh) note_source(sample);
        const auto& context=conditions.at(uint(sample,"condition"));
        hydrate(sample,context,true);
        sample["condition"]=model_file()?"0":std::to_string(condition(convolution_condition(context)));
        sample["verified"]="1";
        sample["ntt_type"]=quoted(stage2_ntt_type);
        for(auto &old:ntt)if(uint(old,"condition")==uint(sample,"condition") &&
            uint(old,"length")==uint(sample,"length") && uint(old,"batch")==uint(sample,"batch")) {
            bool same=true;
            for(const char *k:{"tile","max_radix_bits","coop_outer","warp_tail","compact_scratch"})
                if(ntt_option(old,k)!=ntt_option(sample,k))same=false;
            if(!same)continue;
            if(old==sample)return false;
            if (fresh && !same_source(old,sample)) {
                old=std::move(sample);++revision;return true;
            }
            const auto n=uint(old,"repeats"),m=uint(sample,"repeats");
            if(fresh) {
                if(n+m>1000000000)return false;
                const auto a=real(old,"mean_seconds"),delta=real(sample,"mean_seconds")-a;
                const auto x=real(old,"stddev_seconds"),y=real(sample,"stddev_seconds");
                const auto m2=(n-1)*x*x+(m-1)*y*y+delta*delta*double(n)*m/(n+m);
                old["mean_seconds"]=numeric(a+delta*double(m)/(n+m));
                old["stddev_seconds"]=numeric(std::sqrt(m2/(n+m-1)));
                old["repeats"]=std::to_string(n+m);
                old.erase("iter_per_s");old.erase("batch_iter_per_s");
                merge_provenance(old,sample);
                hydrate(old,conditions.at(uint(old,"condition")),true);
            } else {
                // Imported summaries can overlap. Keep the newest aggregate.
                if(updated_at(old)>updated_at(sample) ||
                   (updated_at(old)==updated_at(sample) && n>=m))return false;
                old=std::move(sample);
            }
            ++revision;return true;
        }
        ntt.push_back(std::move(sample));++revision;return true;
    }
    struct Stage1DecisionLess {
        bool operator()(const Fields& a,const Fields& b) const {
            return matrix_row_less(a,b,ntt_row_order);
        }
    };
    using Stage1RowIndex = std::map<Fields,std::vector<size_t>,Stage1DecisionLess>;

    const Fields& update_pm1(Fields sample, double* previous_best=nullptr) {
        const auto type=optional_uint(sample,"pm1_type",1);
        if (!conditions.count(uint(sample,"condition")) ||
            text(sample,"ntt_type")!=(type==0 ? linear_ntt_type : weighted_ntt_type) ||
            sample.count("naf_window") || sample.count("curve") || sample.count("naf_memory_bytes"))
            throw std::runtime_error("invalid P-1 tuning condition or arithmetic");
        if (type==71 || type==74) {
            if (auto uses=sample.find("prpll_uses"); uses!=sample.end()) {
                const auto normalized=ecm_stage1::normalize_prpll_uses(text(sample,"prpll_uses"));
                if (normalized.empty()) sample.erase(uses);
                else uses->second=quoted(normalized);
            }
            validate_provenance(sample);
            const auto bits=uint(sample,"reference_bits"), cap=uint(sample,"max_exp");
            const auto bound=uint(sample,"b1"), peak=uint(sample,"peak_bytes");
            const auto batch=uint(sample,"batch");
            if (bits<ecm_stage1::stage1_ntt_min_exponent || bits>cap || cap>ecm_stage1::pm1_ntt_max_exponent ||
                uint(sample,"length")>ecm_stage1::pm1_ntt_max_length ||
                !ecm_stage1::pm1_prpll_supported_length(unsigned(uint(sample,"length"))) ||
                !batch || batch>ecm_stage1::stage1_ntt_max_curves || uint(sample,"graph_bits")>4 || uint(sample,"l2_persist")>1 ||
                bound<2 || bound>5000000000ull || !peak || text(sample,"prpll_build_kernel").empty() ||
                !(real(sample,"iter_per_s")>0))
                throw std::runtime_error("invalid PRPLL P-1 tune row");
            if (batch>1 || sample.count("timed_steps")) {
                const auto steps=uint(sample,"timed_steps"), repeats=uint(sample,"repeats");
                const auto ms=real(sample,"median_ms");
                if (!steps || !repeats || repeats>ecm_stage1::ntt_max_repeats || !(ms>0) ||
                    std::abs(real(sample,"iter_per_s")*ms/(1000.*batch*steps)-1)>1e-8)
                    throw std::runtime_error("invalid PRPLL P-1 batch timing");
            }
            for (auto& old:pm1_stage1) {
                if (optional_uint(old,"pm1_type",1)==type && uint(old,"condition")==uint(sample,"condition") &&
                    uint(old,"reference_bits")==bits && uint(old,"length")==uint(sample,"length") && uint(old,"batch")==batch) {
                    old=std::move(sample);
                    return old;
                }
            }
            pm1_stage1.push_back(std::move(sample));
            return pm1_stage1.back();
        }
        if (type>1) throw std::runtime_error("invalid P-1 tuning backend");
        validate_stage1_ntt(sample,true,model_row(sample));
        if(sample.count("tested_groups")) group_coverage(sample);
        if(previous_best) *previous_best=0;
        for(auto& old:pm1_stage1) {
            if(optional_uint(old,"pm1_type",1)!=type ||
               uint(old,"ntt_memory_bytes")!=uint(sample,"ntt_memory_bytes") ||
               matrix_row_less(old,sample,ntt_row_order) || matrix_row_less(sample,old,ntt_row_order)) continue;
            const auto old_rate=real(old,"iter_per_s"), rate=real(sample,"iter_per_s");
            if(previous_best) *previous_best=old_rate;
            const bool same_work=uint(old,"reference_bits")==uint(sample,"reference_bits") &&
                                 uint(old,"b1")==uint(sample,"b1");
            const bool fine_old=uint(old,"sample_phase")==2, fine_sample=uint(sample,"sample_phase")==2;
            const bool prefer=fine_old!=fine_sample ? fine_sample :
                rate>old_rate || (rate==old_rate && uint(sample,"peak_bytes")<uint(old,"peak_bytes"));
            if(prefer) old.swap(sample);
            if(same_work) merge_stage1_history(old,sample,false);
            return old;
        }
        pm1_stage1.push_back(std::move(sample));
        return pm1_stage1.back();
    }
    void update_edwards_prpll(Fields sample) {
        validate_provenance(sample);
        const auto condition_id=uint(sample,"condition"), bits=uint(sample,"reference_bits");
        const auto cap=uint(sample,"max_exp"), len=uint(sample,"length"), window=uint(sample,"naf_window");
        const auto batch=uint(sample,"batch");
        const auto b1=uint(sample,"b1"), steps=uint(sample,"timed_steps");
        const auto ms=real(sample,"median_ms");
        const auto key=text(sample,"prpll_build_kernel"), fft=text(sample,"fft");
        const auto type=edwards_prpll_type(sample);
        if (!conditions.count(condition_id) || !type ||
            text(sample,"curve")!="edwards" || !batch || batch>ecm_stage1::stage1_ntt_max_curves || window<2 || window>12 ||
            bits<ecm_stage1::prpll_short_carry_min_exponent || bits>cap || cap>ecm_stage1::pm1_ntt_max_exponent ||
            len>ecm_stage1::pm1_ntt_max_length || !ecm_stage1::pm1_prpll_supported_length(unsigned(len)) ||
            key.size()!=16 || key.find_first_not_of("0123456789abcdef")!=key.npos || fft.rfind(type==71 ? "1:" : "4:",0)!=0 ||
            uint(sample,"graph_bits")>1 || uint(sample,"l2_persist")>1 ||
            !uint(sample,"ntt_memory_bytes") || b1<2 || b1>5000000000ull || !steps || !(ms>0) ||
            !uint(sample,"sample_target_ms") || !uint(sample,"repeats") ||
            uint(sample,"repeats")>ecm_stage1::ntt_max_repeats ||
            std::abs(real(sample,"iter_per_s")*ms/(1000.*steps)-1)>1e-8)
            throw std::runtime_error("invalid Edwards PRPLL tune row");
        if (auto uses=sample.find("prpll_uses"); uses!=sample.end()) {
            const auto normalized=ecm_stage1::normalize_prpll_uses(text(sample,"prpll_uses"));
            if (normalized.empty()) sample.erase(uses);
            else uses->second=quoted(normalized);
        }
        sample["ntt_type"]=quoted(std::to_string(type));
        for (auto& old : edwards_prpll) {
            if (uint(old,"condition")==condition_id && uint(old,"reference_bits")==bits &&
                uint(old,"naf_window")==window && uint(old,"batch")==batch && edwards_prpll_type(old)==type) {
                old=std::move(sample);
                return;
            }
        }
        edwards_prpll.push_back(std::move(sample));
    }

    void update_stage1_ntt(Fields sample,bool observation=false,Stage1RowIndex* index=nullptr) {
        if (auto uses = sample.find("uses"); uses != sample.end()) {
            using namespace ecm_stage1;
            auto recipe = parse_ntt_uses(text(sample,"uses"));
            if (edwards_crt_type(sample) == 20 && recipe[NttUse::CrtDoubleShared] == 0)
                recipe[NttUse::CrtDoubleShared] = NttUses::automatic;
            if (recipe.empty()) sample.erase(uses);
            else {
                if ((edwards_crt_type(sample) != 20 && text(sample,"ntt_type") != weighted_ntt_type) ||
                    text(sample,"curve") != "edwards" ||
                    !optional_uint(sample,"naf_window"))
                    throw std::runtime_error("uses requires a weighted Edwards Stage1 NTT row");
                uses->second = quoted(recipe.text());
            }
        }
        if (!sample.count("ntt_memory_bytes") && sample.count("owned_bytes"))
            sample["ntt_memory_bytes"] = sample.at("owned_bytes");
        sample.erase("owned_bytes");
        sample.erase("budget_limit_bytes");
        sample.erase("naf_memory_mb");
        if(is_runtime_stage1_ntt(sample)) {
            if(sample.count("arithmetic_bits"))sample["reference_bits"]=sample.at("arithmetic_bits");
            sample.erase("bpw");
        }
        validate_stage1_ntt(sample,false,model_row(sample));
        for(const char* field:{"arithmetic_bits","target_bits","lcm_multiplier","valid_curves"})
            sample.erase(field);
        if(!conditions.count(uint(sample,"condition")))throw std::runtime_error("unknown Stage1 NTT condition");
        sample.erase("log2_length");
        const auto n=unsigned(uint(sample,"length"));
        const bool weighted=text(sample,"ntt_type")==weighted_ntt_type;
        const bool native=optional_uint(sample,"naf_window")!=0;
        const auto bound=ecm_stage1::ntt_max_exp(n,weighted,native);
        const auto conservative=ecm_stage1::ntt_max_exp(n,weighted,false);
        // Before the 5M extension, 65536-point weighted and both 131072-point
        // families stopped at 1M (the weighted 131072 plan could be forced).
        // Keep that cap on the measurement; max_exp is part of its matrix key.
        constexpr Word old_cap=1048576;
        const bool old_family=n==131072 || (weighted && n==65536);
        if(!sample.count("max_exp")) {
            const bool old_format=metadata.count("format") && uint(metadata,"format")<17;
            sample["max_exp"]=std::to_string(old_format && old_family ? old_cap : bound);
        }
        const auto limit=uint(sample,"max_exp");
        const bool historical=old_family && limit==old_cap &&
            optional_uint(sample,"reference_bits")<=old_cap;
        if(!edwards_crt_type(sample) && limit!=bound && limit!=conservative && !historical) {
            const auto ref = optional_uint(sample,"reference_bits");
            // 0.90.5 could record a short-period exception as a singleton.
            // Discard only that obsolete sample, never widen its coverage.
            if (weighted && native && ref == limit && ref >= n && ref <= bound &&
                limit != ecm_stage1::edwards_tune_max_exp(unsigned(ref),n)) {
                const auto caps = ecm_stage1::edwards_ntt_limits(n);
                constexpr auto order = ecm_stage1::goldilocks_order;
                const auto u = ecm_stage1::weighted_coefficient_bound(unsigned(ref),n,order);
                if (u && ((ref > caps.four && *u <= (order-1)/4) ||
                          (ref > caps.two && *u <= (order-1)/2))) return;
            }
            if (!weighted || !native || ref < n || ref > limit || ref > bound ||
                limit != ecm_stage1::edwards_tune_max_exp(unsigned(ref),n))
                throw std::runtime_error("invalid Stage1 NTT max_exp");
        }
        // During bulk load, look only at rows sharing this decision. Empty
        // slots are removed after loading so surviving rows keep input order.
        if(index) {
            auto& positions=(*index)[sample];
            for(auto i:positions) {
                auto& old=stage1_ntt[i];
                if(separate_stage1_searches(old,sample) || !stage1_supersedes(old,sample))continue;
                merge_stage1_history(old,sample,observation);
                return;
            }
            positions.erase(std::remove_if(positions.begin(),positions.end(),[&](size_t i){
                auto& old=stage1_ntt[i];
                if(separate_stage1_searches(old,sample) || !stage1_supersedes(sample,old))return false;
                merge_stage1_history(sample,old,observation);
                old.clear();
                return true;
            }),positions.end());
            positions.push_back(stage1_ntt.size());
            stage1_ntt.push_back(std::move(sample));
            return;
        }
        const auto same=[&](const Fields& old) {
            return !separate_stage1_searches(old,sample) &&
                   !matrix_row_less(old,sample,ntt_row_order) && !matrix_row_less(sample,old,ntt_row_order);
        };
        // Compare recorded requirements independently. Legacy rows with an unknown
        // dictionary footprint are only comparable to other such rows.
        for(auto& old:stage1_ntt) {
            if(!same(old) || !stage1_supersedes(old,sample))continue;
            merge_stage1_history(old,sample,observation);
            return;
        }
        stage1_ntt.erase(std::remove_if(stage1_ntt.begin(),stage1_ntt.end(),[&](const Fields& old) {
            if(!same(old) || !stage1_supersedes(sample,old))return false;
            merge_stage1_history(sample,old,observation);
            return true;
        }),stage1_ntt.end());
        stage1_ntt.push_back(std::move(sample));
    }
    void update_parallel(Fields sample,bool fresh) {
        const auto key=text(sample,"scope");
        const auto width=uint(sample,"target_bits"),workers=uint(sample,"workers");
        const auto n=uint(sample,"repeats"),mask=uint(sample,"phase_mask");
        const auto wall=real(sample,"mean_wall_seconds"),middle=real(sample,"mean_middle_seconds");
        const auto sd=real(sample,"middle_stddev_seconds");
        if(sample.count("required_free_bytes") && !uint(sample,"required_free_bytes"))
            throw std::runtime_error("invalid Stage2 queue memory requirement");
        const bool valid_mask=workers==1?mask==0:mask<=127;
        if(key.size()!=64 || key.find_first_not_of("0123456789abcdef")!=key.npos ||
           !conditions.count(uint(sample,"condition")) || width<2 || width>16384 ||
           uint(sample,"b1")<2 || uint(sample,"b2")<=uint(sample,"b1") || uint(sample,"d")<6 ||
           uint(sample,"carrier_exponent")>16384 || uint(sample,"curves")<2 ||
           workers<1 || workers>2 || !valid_mask ||
           !n || n>1000000000 || !(middle>0 && wall>=middle && sd>=0))
            throw std::runtime_error("invalid Stage2 parallel measurement");
        validate_provenance(sample);
        if(fresh) note_source(sample);
        bind_path(sample,true);
        const auto same=[&](const Fields &old) {
            if (path_key(old)!=path_key(sample)) return false;
            for(const char *k:{"condition","scope","workers","phase_mask","curves"})
                if(required(old,k)!=required(sample,k))return false;
            return true;
        };
        const auto at=std::find_if(parallel.begin(),parallel.end(),same);
        if(at==parallel.end()){parallel.push_back(std::move(sample));return;}
        auto &old=*at;
        if(!fresh) {
            prefer_snapshot(old,sample);
            return;
        }
        if(!same_source(old,sample)){old=std::move(sample);return;}
        const auto m=uint(old,"repeats");
        if(m+n>1000000000)return;
        if(sample.count("required_free_bytes"))
            old["required_free_bytes"]=std::to_string(std::max(optional_uint(old,"required_free_bytes"),uint(sample,"required_free_bytes")));
        const auto previous=real(old,"mean_middle_seconds"),delta=middle-previous;
        const auto old_sd=real(old,"middle_stddev_seconds");
        const auto m2=(m-1)*old_sd*old_sd+(n-1)*sd*sd+delta*delta*double(m)*n/(m+n);
        old["mean_middle_seconds"]=numeric(previous+delta*double(n)/(m+n));
        old["middle_stddev_seconds"]=numeric(std::sqrt(m2/(m+n-1)));
        const auto previous_wall=real(old,"mean_wall_seconds");
        old["mean_wall_seconds"]=numeric(previous_wall+(wall-previous_wall)*double(n)/(m+n));
        old["repeats"]=std::to_string(m+n);
        merge_provenance(old,sample);
    }
    // Only migrate unambiguous, locally identified GPU data. Keep mixed
    // or unresolved legacy profiles readable without claiming their origin.
    std::set<Word> referenced_conditions() const {
        std::set<Word> used;
        for (const auto* table:{&samples,&ntt,&stage1_ntt,&edwards_prpll,&pm1_stage1,&parallel,&stage1_probes})
            for (const auto& row:*table) used.insert(uint(row,"condition"));
        return used;
    }
    bool to_model() {
        if (model_file()) return true;
        const auto used=referenced_conditions();
        const bool imported_model=std::any_of(used.begin(),used.end(),[&](Word id) {
            return conditions.at(id).count("device");
        });
        Fields identity;
        for (const auto& [id,context]:conditions) {
            if (!used.empty() && !used.count(id)) continue;
            const auto model=device_model(context);
            if (model.empty() || (!identity.empty() && identity!=model)) {
                if (imported_model) throw std::runtime_error("cannot merge different or unresolved GPU models");
                return false;
            }
            identity=model;
        }
        if (identity.empty()) return false;
        Profile out;
        out.metadata=metadata;
        out.metadata["format"]=std::to_string(model_format);
        out.metadata["device"]=identity.at("device"); out.metadata["sm"]=identity.at("sm");
        out.conditions[0]=identity;
        out.comments=comments;out.cpu_stage2_tables=cpu_stage2_tables;out.revision=revision;
        out.stage1_compacted=stage1_compacted;
        for(const auto* table:{&samples,&ntt,&parallel})
            for(const auto& r:*table) note_source(r);
        out.sources=sources;
        auto project=[&](Fields row,bool engine=false,bool pair=false) {
            if (engine || pair) {
                const auto path=execution_path(row,conditions.at(uint(row,"condition")),pair);
                row.insert(path.begin(),path.end());
            }
            row["condition"]="0";
            return row;
        };
        for (const auto& r:samples) out.update(project(r,true),10,false);
        for (const auto& r:parallel) out.update_parallel(project(r,false,true),false);
        for (const auto& r:ntt) out.update_ntt(project(r),false);
        for (const auto& r:stage1_probes) out.update_stage1_probe(project(r));
        for (const auto& r:pm1_stage1) out.update_pm1(project(r));
        for (const auto& r:edwards_prpll) out.update_edwards_prpll(project(r));
        Stage1RowIndex index;
        for (const auto& r:stage1_ntt) out.update_stage1_ntt(project(r),false,&index);
        auto& rows=out.stage1_ntt;
        rows.erase(std::remove_if(rows.begin(),rows.end(),[](const Fields& r){return r.empty();}),rows.end());
        *this=std::move(out);
        return true;
    }
    std::string production_bytes(bool winners=false) const {
        if (model_file()) return serialize(winners);
        auto copy=*this;
        copy.to_model();
        return copy.serialize(winners);
    }
    static Profile load(const std::filesystem::path &path,bool retain_cpu_only=false) {
        std::error_code error;const auto bytes=std::filesystem::file_size(path,error);
        if(error || bytes>64*1048576)throw std::runtime_error(path.u8string()+": tune summary missing or exceeds 64MiB");
        std::ifstream in(path,std::ios::binary);
        if(!in)throw std::runtime_error(path.u8string()+": cannot open tune summary");
        return parse(in,retain_cpu_only,path);
    }
    static Profile parse(const std::string &bytes,bool retain_cpu_only=false,const std::filesystem::path &path={}) {
        std::istringstream in(bytes);
        return parse(in,retain_cpu_only,path);
    }
    static Profile parse(std::istream &in,bool retain_cpu_only=false,const std::filesystem::path &path={}) {
        size_t line_number=0;
        std::map<size_t,std::string> headers;
        const auto location=[&]() {
            auto message=path.empty()?std::string("tune profile"):path.u8string();
            if(line_number)message+=":"+std::to_string(line_number);
            const auto next=headers.upper_bound(line_number);
            if(next!=headers.begin())message+=" "+std::prev(next)->second;
            return message+": ";
        };
        try {
            return parse_content(in,retain_cpu_only,line_number,headers);
        } catch(const UnsupportedFormat &) {
            // Stage2 uses this exception type to retain CPU sections during regeneration.
            throw UnsupportedFormat(location());
        } catch(const std::exception &error) {
            throw std::runtime_error(location()+error.what());
        }
    }
private:
    static Profile parse_content(std::istream &in,bool retain_cpu_only,size_t &line_number,
                                 std::map<size_t,std::string> &headers) {
        Profile out;Fields *table=nullptr;std::string line;
        Fields common;std::vector<std::string> columns;bool parameter_table=false,ntt_table=false,parallel_table=false,legacy_ntt=false,rows=false;
        Word table_key=0;std::set<std::string> sections;bool first=true;
        bool cpu_table=false,pm1_table=false,stage1_probe_table=false;
        size_t matrix_line=0,profile_line=0;
        // Validation after the full file is read still needs the original row location.
        std::map<const std::vector<Fields>*,std::vector<size_t>> row_lines;
        auto append=[&](std::vector<Fields> &records,Fields &&record) {
            row_lines[&records].push_back(line_number);
            records.push_back(std::move(record));
        };
        auto locate=[&](const std::vector<Fields> &records,const Fields &record) {
            line_number=row_lines.at(&records).at(&record-records.data());
        };
        auto finish=[&]() {
            if(rows) {
                line_number=matrix_line;
                throw std::runtime_error("incomplete tune matrix: missing closing ']'");
            }
            if(parameter_table && !matrix_line) {
                line_number=headers.rbegin()->first;
                throw std::runtime_error("incomplete tune parameter table: missing matrix");
            }
            parameter_table=false;common.clear();columns.clear();matrix_line=0;
        };
        while(std::getline(in,line)) {
            ++line_number;
            if(first && line.compare(0,3,"\xef\xbb\xbf")==0)line.erase(0,3);first=false;
            const auto trimmed=stage1_cost::trim(line);
            if(!rows && (is_cpu_tune_section(trimmed) || has_tune_header(trimmed,gwnum_fft_section) ||
                         has_tune_header(trimmed,polymult_section) ||
                         has_tune_header(trimmed,cpu_stage1_section) || has_tune_header(trimmed,opencl_stage1_section) ||
                         has_tune_header(trimmed,opencl_param3_section))) {
                finish();
                table=nullptr;
                cpu_table=true;
                out.cpu_stage2_tables+=line+'\n';
                continue;
            }
            if(cpu_table && !is_tune_section(trimmed)) {
                out.cpu_stage2_tables+=line+'\n';
                continue;
            }
            cpu_table=false;
            out.comments.observe(line);
            if(retain_cpu_only)continue;
            line=trimmed;if(line.empty() || line[0]=='#')continue;
            if(rows) {
                if(line=="]") {
                    // A header with no measurements is a deliberately cleared cache.
                    if(columns.empty())throw std::runtime_error("incomplete tune matrix: missing column header");
                    rows=false;continue;
                }
                // A new section before the terminator belongs to the next table.
                if(is_tune_section(line) && line.back()==']' && line.find(',')==line.npos &&
                   line!="[true]" && line!="[false]")finish();
                if(line.back()==',')line.pop_back();
                auto values=scalar_array(line);
                if(columns.empty()) {
                    std::set<std::string> names;
                    for(const auto &atom:values) {
                        const auto name=text(Fields{{"v",atom}},"v");
                        fields("{\""+name+"\":0}");
                        if(!names.insert(name).second)throw std::runtime_error("duplicate tune column: "+name);
                        columns.push_back(name);
                    }
                    if(columns.empty() || columns.size()>256)
                        throw std::runtime_error("invalid tune matrix header: expected 1 to 256 columns");
                    continue;
                }
                if(values.size()!=columns.size())throw std::runtime_error("tune row/column size mismatch: expected "+
                    std::to_string(columns.size())+", got "+std::to_string(values.size()));
                Fields record=common;
                for(size_t i=0;i<columns.size();++i)if(values[i]!="\"\"" && !record.emplace(columns[i],values[i]).second)
                    throw std::runtime_error("tune column duplicates a common field: "+columns[i]);
                if(pm1_table || ntt_table)normalize_length(record);
                if (pm1_table || (ntt_table && !legacy_ntt)) {
                    auto kind_it=record.find("ntt_type");
                    if(kind_it==record.end())throw std::runtime_error("missing ECM tune field: ntt_type");
                    auto& kind=kind_it->second;
                    if (pm1_table) {
                        const auto type = optional_uint(record,"pm1_type",1);
                        if (kind == std::to_string(type)) kind = quoted(type==0 ? linear_ntt_type : weighted_ntt_type);
                    } else {
                        for (const auto& [number,name] : stage1_ntt_types)
                            if (kind==number) kind=quoted(name);
                    }
                }
                if(stage1_probe_table)append(out.stage1_probes,std::move(record));
                else if(pm1_table)append(out.pm1_stage1,std::move(record));
                else if(parallel_table)append(out.parallel,std::move(record));
                else if(ntt_table) {
                    if(legacy_ntt && uint(record,"condition")!=table_key)
                        throw std::runtime_error("NTT table condition/count mismatch");
                    if(!legacy_ntt && edwards_prpll_type(record))
                        append(out.edwards_prpll,std::move(record));
                    else if(!legacy_ntt && is_stage1_ntt(record))append(out.stage1_ntt,std::move(record));
                    else {
                        if(!legacy_ntt && text(record,"ntt_type")!=stage2_ntt_type)
                            throw std::runtime_error("unknown NTT type");
                        if(!legacy_ntt)record["verified"]="1";
                        append(out.ntt,std::move(record));
                    }
                } else {
                    if(uint(record,"target_bits")!=table_key)
                        throw std::runtime_error("width table target/count mismatch");
                    append(out.samples,std::move(record));
                }
                continue;
            }
            if(line[0]=='[') {
                finish();headers.emplace(line_number,line);
                if(line.back()!=']')throw std::runtime_error("invalid tune table");
                const auto section=line.substr(1,line.size()-2);
                if(!sections.insert(section).second)throw std::runtime_error("duplicate tune table");
                parallel_table=section=="stage2_parallel";
                pm1_table=section=="pm1.stage1";
                stage1_probe_table=section=="stage1_auto_b2";
                if(section=="profile"){profile_line=line_number;table=&out.metadata;}
                else if(section.compare(0,10,"condition.")==0) {
                    if(out.conditions.size()>max_conditions)throw std::runtime_error("too many tune conditions");
                    table=&out.conditions[cost::integer(section.substr(10))];
                } else if(stage1_probe_table || pm1_table || parallel_table || section=="ntt" || section.compare(0,6,"width.")==0 || section.compare(0,4,"ntt.")==0) {
                    legacy_ntt=section.compare(0,4,"ntt.")==0;
                    ntt_table=section=="ntt" || legacy_ntt;
                    if(legacy_ntt && optional_uint(out.metadata,"format",format)>=14)
                        throw std::runtime_error("NTT rows belong in one [ntt] table");
                    const bool width_table=section.compare(0,6,"width.")==0;
                    table_key=width_table || legacy_ntt?cost::integer(section.substr(ntt_table?4u:6u)):0;
                    if(width_table && (table_key<2 || table_key>16384))throw std::runtime_error("invalid width knot");
                    parameter_table=true;table=&common;
                    if(width_table || legacy_ntt)common[ntt_table?"condition":"target_bits"]=std::to_string(table_key);
                } else throw std::runtime_error("unsupported tune table; regenerate this development profile");
            } else {
                const auto eq=line.find('=');if(!table || eq==line.npos)throw std::runtime_error("invalid tune row");
                const auto key=stage1_cost::trim(line.substr(0,eq));
                auto value=stage1_cost::trim(line.substr(eq+1));
                if(parameter_table && key=="matrix") {
                    if(matrix_line)throw std::runtime_error("duplicate tune matrix");
                    if(value!="[")throw std::runtime_error("invalid tune matrix: expected '[' on its own after '='");
                    matrix_line=line_number;rows=true;continue;
                }
                if(parameter_table && matrix_line)throw std::runtime_error("common field after tune rows");
                if(!value.empty() && value.front()=='[')throw std::runtime_error("sampling arrays are not tune summaries");
                const auto parsed=fields("{\""+key+"\":"+value+"}");
                if(!table->emplace(key,parsed.at(key)).second)throw std::runtime_error("duplicate tune field");
                if(table==&out.metadata && key=="format" && !supported_format(uint(out.metadata,"format")))
                    throw UnsupportedFormat();
            }
        }
        finish();
        if(retain_cpu_only && in.eof())return out;
        if(in.eof() && sections.empty())
            return out;
        line_number=profile_line;
        if(!in.eof())throw std::runtime_error("cannot read tune profile");
        if(!profile_line)throw std::runtime_error("missing [profile] section");
        if(!supported_format(uint(out.metadata,"format")) || required(out.metadata,"unit")!="\"full_stage2\"")
            throw std::runtime_error("invalid tune header: expected unit \"full_stage2\"");
        if (uint(out.metadata,"format")==model_format) {
            if (!out.conditions.empty()) throw std::runtime_error("format 30 forbids condition tables");
            const auto name=model_name(text(out.metadata,"device"));
            const auto sm=uint(out.metadata,"sm");
            if (sm<10 || sm>999) throw std::runtime_error("invalid tune SM");
            out.metadata["device"]=ecm_stage2::tune::portable::quoted(name);
            out.conditions[0]=device_model(out.metadata);
            for (auto* rows:{&out.samples,&out.parallel,&out.ntt,&out.stage1_ntt,&out.stage1_probes,
                            &out.edwards_prpll,&out.pm1_stage1}) for (auto& row:*rows) {
                if (!row.emplace("condition","0").second)
                    throw std::runtime_error("format 30 forbids condition columns");
                if (rows!=&out.samples && rows!=&out.parallel && !path_key(row).empty())
                    throw std::runtime_error("Stage2 path on unrelated tune row");
                if (optional_uint(row,"point_square")>1 || optional_uint(row,"resident_products")>1 ||
                    optional_uint(row,"s4_mode")>2) throw std::runtime_error("invalid Stage2 arithmetic path");
                if (row.count("s4_slices")) text(row,"s4_slices");
            }
        } else if (out.metadata.count("device") || out.metadata.count("sm"))
            throw std::runtime_error("GPU model header requires tune format 30");
        if(out.conditions.size()>max_conditions && (!out.conditions.count(0) || !out.conditions.at(0).empty()))
            throw std::runtime_error("too many tune conditions");
        if(!out.conditions.count(0)) {
            for(const auto *records:{&out.samples,&out.ntt,&out.stage1_ntt,&out.edwards_prpll,
                                     &out.pm1_stage1,&out.parallel,&out.stage1_probes}) {
                if(std::any_of(records->begin(),records->end(),[&](const Fields &row) {
                    locate(*records,row);
                    return !out.conditions.count(uint(row,"condition"));
                })) {
                    // Retain orphaned rows without assigning them another device's identity.
                    out.conditions.try_emplace(0);
                    break;
                }
            }
        }
        line_number=profile_line;
        if(out.conditions.empty())throw std::runtime_error("invalid tune header: missing condition section");
        const auto source_condition=[&](const Fields &row) {
            const auto id=uint(row,"condition");
            return out.conditions.count(id)?id:Word{0};
        };
        // Detect duplicate input scopes before conditions are remapped and merged.
        std::set<std::string> scopes;
        for(auto &s:out.samples) {
            locate(out.samples,s);
            hydrate(s,out.conditions.at(source_condition(s)));s=compact_sample(std::move(s));
            out.revision=std::max(out.revision,optional_uint(s,"preferred_order"));if(!scopes.insert(scope(s)).second)
                throw std::runtime_error("duplicate tune measurement scope");
        }
        std::set<std::array<Word,8>> ntt_scopes;
        for(auto &s:out.ntt) {
            locate(out.ntt,s);
            if(optional_uint(s,"verified")!=1)throw std::runtime_error("unchecked NTT summary");
            hydrate(s,out.conditions.at(source_condition(s)),true);validate_ntt_summary(s);
            strip_ntt_auxiliary_timing(s);
            if(!ntt_scopes.insert({uint(s,"condition"),uint(s,"length"),uint(s,"batch"),ntt_option(s,"tile"),ntt_option(s,"max_radix_bits"),
                ntt_option(s,"coop_outer"),ntt_option(s,"warp_tail"),ntt_option(s,"compact_scratch")}).second)
                throw std::runtime_error("duplicate tune NTT scope");
        }
        // Legacy format-8 conditions included a program version. Transfer it
        // to rows, then merge conditions that now describe the same hardware.
        Profile normalized;normalized.metadata=out.metadata;std::map<Word,Word> remap;
        if (out.model_file()) normalized.conditions[0]=out.conditions.at(0);
        normalized.comments=std::move(out.comments);
        normalized.cpu_stage2_tables=std::move(out.cpu_stage2_tables);
        // Project before interning. Even a full legacy table can contain
        // hundreds of policies that collapse to just one GPU or NTT key.
        std::set<Word> full,field,stage1;
        for (const auto* table:{&out.samples,&out.parallel})
            for (const auto& row:*table) full.insert(source_condition(row));
        for (const auto& row:out.ntt) field.insert(source_condition(row));
        for (const auto* table:{&out.stage1_ntt,&out.stage1_probes,&out.pm1_stage1,&out.edwards_prpll})
            for (const auto& row:*table) stage1.insert(source_condition(row));
        std::map<Word,Word> field_ids,stage1_ids;
        for (const auto& [id,fields]:out.conditions) {
            if (full.count(id)) remap[id]=normalized.condition(fields);
            if (field.count(id)) field_ids[id]=normalized.condition(convolution_condition(fields));
            if (stage1.count(id)) {
                // A missing device must never inherit a known GPU's identity.
                const bool known=fields.count("uuid_hex") && !text(fields,"uuid_hex").empty();
                stage1_ids[id]=normalized.condition(known ? Fields{{"uuid_hex",fields.at("uuid_hex")}} : fields);
            }
            if (!full.count(id) && !field.count(id) && !stage1.count(id)) {
                if (full.empty() && field.empty() && stage1.empty()) normalized.condition(fields);
                continue;
            }
            const auto current=full.count(id) ? remap.at(id) : field.count(id) ? field_ids.at(id) : stage1_ids.at(id);
            normalized.comments.rename_section("[condition."+std::to_string(id)+"]","[condition."+std::to_string(current)+"]");
        }
        const auto remap_condition=[&](Fields &row) {
            row["condition"]=std::to_string(remap.at(source_condition(row)));
        };
        std::map<std::string,size_t> merged;
        for(const auto &record:out.samples) {
            locate(out.samples,record);
            auto s=record;
            remap_condition(s);const auto key=scope(s);
            const auto at=merged.find(key);
            if(at==merged.end()){merged[key]=normalized.samples.size();normalized.samples.push_back(std::move(s));}
            else {
                auto &old=normalized.samples[at->second];
                if(measured(old) && measured(s))prefer_snapshot(old,s);
                else if(!measured(old))old=std::move(s);
            }
        }
        for(const auto &record:out.ntt) {
            locate(out.ntt,record);
            auto s=record;
            s["condition"]=std::to_string(field_ids.at(source_condition(s)));
            normalized.update_ntt(std::move(s),false);
        }
        const auto remap_stage1=[&](Fields& row) {
            row["condition"]=std::to_string(stage1_ids.at(source_condition(row)));
        };
        for(auto &row:out.stage1_probes) {
            locate(out.stage1_probes,row);
            if(uint(out.metadata,"format")<stage1_probe_format)
                throw std::runtime_error("Stage1 Auto B2 rows require tune format 24");
            if(optional_uint(row,"montgomery_param") && uint(out.metadata,"format")<stage1_param_probe_format)
                throw std::runtime_error("parameterized Stage1 Auto B2 rows require tune format 25");
            remap_stage1(row);
            normalized.update_stage1_probe(std::move(row));
        }
        Stage1RowIndex stage1_index;
        for (auto& row : out.pm1_stage1) {
            locate(out.pm1_stage1,row);
            const auto type=optional_uint(row,"pm1_type",1);
            if ((type==71 || type==74) && (!row.count("fft") || !row.count("prpll_build_kernel")))
                continue;
            remap_stage1(row);
            normalized.update_pm1(std::move(row));
        }
        for (auto& row : out.edwards_prpll) {
            locate(out.edwards_prpll,row);
            remap_stage1(row);
            normalized.update_edwards_prpll(std::move(row));
        }
        for(auto& s:out.stage1_ntt) {
            locate(out.stage1_ntt,s);
            remap_stage1(s);
            if(uint(out.metadata,"format")<17 && s.count("sample_target_ms") && !s.count("batch_scope"))
                s["explicit_batch"]="1";
            normalized.update_stage1_ntt(std::move(s),false,&stage1_index);
        }
        auto& stage1_rows=normalized.stage1_ntt;
        stage1_rows.erase(std::remove_if(stage1_rows.begin(),stage1_rows.end(),
            [](const Fields& row){return row.empty();}),stage1_rows.end());
        normalized.stage1_compacted=stage1_rows.size()!=out.stage1_ntt.size();
        for(const auto &record:out.parallel) {
            locate(out.parallel,record);
            auto s=record;remap_condition(s);normalized.update_parallel(std::move(s),false);
        }
        normalized.revision=out.revision;return normalized;
    }
public:
    std::string serialize(bool stage1_winners=false,bool include_comments=true)const {
        if(conditions.empty() && metadata.empty() && !cpu_stage2_tables.empty())
            return include_comments ? comments.restore(cpu_stage2_tables) : cpu_stage2_tables;
        const auto has_scaled_length=[](const std::vector<Fields>& rows) {
            return std::any_of(rows.begin(),rows.end(),[](const Fields& row) {return length_has_k(optional_uint(row,"length"));});
        };
        const bool scaled_length=has_scaled_length(stage1_ntt) || has_scaled_length(pm1_stage1) || has_scaled_length(ntt);
        std::ostringstream out;
        if (!include_comments || comments.empty()) out<<"# Stage2 mean timings; identical parameters share one repeated measurement row.\n";
        const bool parameterized=std::any_of(stage1_probes.begin(),stage1_probes.end(),[](const Fields &row){
            return optional_uint(row,"montgomery_param")!=0;
        });
        const bool numeric_types = !stage1_ntt.empty() || !edwards_prpll.empty() || !pm1_stage1.empty();
        const bool prpll_batch=std::any_of(pm1_stage1.begin(),pm1_stage1.end(),[](const Fields& row) {
            return row.count("prpll_build_kernel") && uint(row,"batch")>1;
        });
        const bool intervals=std::any_of(stage1_ntt.begin(),stage1_ntt.end(),[](const Fields& row) {
            return row.count("min_exp") || row.count("history_candidate");
        });
        const bool gold_intervals=intervals && std::any_of(stage1_ntt.begin(),stage1_ntt.end(),[](const Fields& row) {
            return row.count("min_exp") && !edwards_crt_type(row);
        });
        out<<"[profile]\nformat = "<<(model_file() ? model_format : gold_intervals ? edwards_interval_format : intervals ? crt_interval_format : prpll_batch ? pm1_prpll_batch_format : numeric_types ? numeric_ntt_type_format : parameterized ? stage1_param_probe_format :
            !stage1_probes.empty() ? stage1_probe_format : scaled_length ? length_unit_format : !ntt.empty() ? format :
            samples.empty() && parallel.empty() ? 14 : 16)<<"\nunit = \"full_stage2\"\n";
        if(model_file())out<<"device = "<<metadata.at("device")<<'\n'<<"sm = "<<metadata.at("sm")<<'\n';
        if(metadata.count("error_limit"))out<<"error_limit = "<<compact_literal(metadata.at("error_limit"))<<'\n';
        const auto used=referenced_conditions();
        if (!model_file() && !used.empty() && used.size()<conditions.size()) {
            Profile compact=*this;
            compact.conditions.clear();
            std::map<Word,Word> ids;
            for (const auto id:used) {
                const auto key=compact.condition(conditions.at(id));
                ids[id]=key;
                compact.comments.rename_section("[condition."+std::to_string(id)+"]","[condition."+std::to_string(key)+"]");
            }
            for (auto *table:{&compact.samples,&compact.ntt,&compact.stage1_ntt,&compact.edwards_prpll,
                              &compact.pm1_stage1,&compact.parallel,&compact.stage1_probes})
                for (auto& row:*table) row["condition"]=std::to_string(ids.at(uint(row,"condition")));
            return compact.serialize(stage1_winners,include_comments);
        }
        if (!model_file()) for(const auto &c:conditions) {
            out<<"\n[condition."<<c.first<<"]\n";
            for(const auto &f:c.second)if(f.first!="program_version" && f.first!="updated_at")out<<f.first<<" = "<<compact_literal(f.second)<<'\n';
        }
        auto emit=[&](const std::string &section,std::vector<Fields> rows,bool ntt) {
            const bool pair=section=="stage2_parallel";
            const bool stage1_probe=section=="stage1_auto_b2";
            std::set<std::string> names;
            const std::set<std::string> omitted={"target_bits","p","arithmetic_bits","execution_path"};
            for(const auto &s:rows)for(const auto &f:s)if(!omitted.count(f.first))names.insert(f.first);
            names.insert("program_version");names.insert("updated_at");
            std::vector<std::string> columns;
            if(pair) {
                columns.assign(std::begin(parallel_columns),std::end(parallel_columns));
                for(const auto* key:path_columns)if(names.count(key))columns.emplace_back(key);
                names.clear();
            } else if(ntt) {
                for(const char* column:ntt_matrix_column_order)
                    if(std::any_of(rows.begin(),rows.end(),[&](const Fields& r){return r.count(column)!=0;}))
                        columns.push_back(column);
                names.clear();
            } else for(const char *k:matrix_column_order)if(names.erase(k))columns.push_back(k);
            columns.insert(columns.end(),names.begin(),names.end());
            if (model_file()) {
                // A recorded ceiling is not the memory needed by the plan.
                for(const auto key:{"condition","budget_bytes"})
                    columns.erase(std::remove(columns.begin(),columns.end(),key),columns.end());
                for(const auto& r:rows) if(uint(r,"condition")!=0)
                    throw std::runtime_error("unresolved tune row in model profile");
            }
            std::stable_sort(rows.begin(),rows.end(),[&](const Fields &a,const Fields &b){
                if(stage1_probe) {
                    if(optional_uint(a,"montgomery_param")!=optional_uint(b,"montgomery_param"))
                        return optional_uint(a,"montgomery_param")<optional_uint(b,"montgomery_param");
                    for(const char *k:{"condition","operand_bits","scalar_multiplier","batch"})
                        if(uint(a,k)!=uint(b,k))return uint(a,k)<uint(b,k);
                    return false;
                }
                if(pair) {
                    for(const char *k:{"condition","target_bits","b2","d","workers","curves","phase_mask"})
                        if(uint(a,k)!=uint(b,k))return uint(a,k)<uint(b,k);
                    return text(a,"scope")<text(b,"scope");
                }
                return ntt?matrix_row_less(a,b,ntt_row_order):matrix_row_less(a,b,ecm_row_order);
            });
            std::vector<std::vector<std::string>> matrix(1);
            for(const auto &c:columns)matrix[0].push_back(ecm_stage2::tune::portable::quoted(c));
            for(const auto &s:rows) {
                std::vector<std::string> row;
                for(const auto &c:columns) {
                    const auto at=s.find(c);
                    if (at==s.end()) row.push_back("\"\"");
                    else if (ntt && c=="ntt_type") {
                        if (section=="pm1.stage1") row.push_back(std::to_string(optional_uint(s,"pm1_type",1)));
                        else if (const auto type=edwards_prpll_type(s)) row.push_back(std::to_string(type));
                        else {
                            const auto name=text(s,"ntt_type");
                            const auto known=std::find_if(stage1_ntt_types.begin(),stage1_ntt_types.end(),
                                [&](const auto& entry) { return name==entry.second; });
                            row.push_back(known==stage1_ntt_types.end() ? at->second : known->first);
                        }
                    } else if (ntt && c=="length" && length_has_k(uint(s,"length")))
                        row.push_back(quoted(std::to_string(uint(s,"length")/length_k)+"K"));
                    else row.push_back(compact_literal(at->second));
                }
                matrix.push_back(std::move(row));
            }
            out<<"\n["<<section<<"]\n";
            write_aligned_matrix(out,matrix);
        };
        std::map<Word,std::vector<Fields>> groups;
        for(const auto &s:samples){auto row=compact_sample(s);groups[uint(s,"target_bits")].push_back(std::move(row));}
        for(auto &g:groups)emit("width."+std::to_string(g.first),std::move(g.second),false);
        auto ntt_rows=stage1_ntt;
        if(stage1_winners)keep_stage1_winners(ntt_rows);
        else compact_stage1_graphs(ntt_rows);
        ntt_rows.insert(ntt_rows.end(), edwards_prpll.begin(), edwards_prpll.end());
        for(auto s:ntt){
            hydrate(s,conditions.at(uint(s,"condition")),true);validate_ntt_summary(s);
            s["ntt_type"]=quoted(stage2_ntt_type);ntt_rows.push_back(std::move(s));
        }
        if(!ntt_rows.empty())emit("ntt",std::move(ntt_rows),true);
        if(!pm1_stage1.empty()) {
            auto rows=pm1_stage1;
            if(stage1_winners)keep_stage1_winners(rows);
            emit("pm1.stage1",std::move(rows),true);
        }
        if(!parallel.empty())emit("stage2_parallel",parallel,false);
        if(!stage1_probes.empty())emit("stage1_auto_b2",stage1_probes,false);
        if(!cpu_stage2_tables.empty())out<<'\n'<<cpu_stage2_tables;
        return include_comments ? comments.restore(out.str()) : out.str();
    }
};
class Budget {
    std::chrono::steady_clock::time_point start;
    double seconds;
public:
    explicit Budget(double value):start(std::chrono::steady_clock::now()),seconds(value) {
        if(!std::isfinite(value) || value<=0)throw std::runtime_error("invalid tune budget");
    }
    double elapsed()const{return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();}
    double remaining()const{return std::max(0.,seconds-elapsed());}
    bool expired()const{return elapsed()>=seconds;}
};
} } }
