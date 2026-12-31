#include "log_parse.h"
#include "ecm/stage1/iteration_progress.h"
#include "ecm/stage1/prp_proof_progress.h"
#include "ecm/stage1/ntt_shape_text.h"

#include <array>
#include <cctype>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string_view>
#include <utility>

namespace ecmgui {
namespace {

bool is_digit(char c) { return c >= '0' && c <= '9'; }

// Reads the number at `p` (digits, optional decimal part) and advances `p` past it.
bool read_double(const char *&p, double &out) {
    const char *start = p;
    while (is_digit(*p)) ++p;
    if (*p == '.') {
        ++p;
        while (is_digit(*p)) ++p;
    }
    return ecm_log::number({start, static_cast<std::size_t>(p - start)}, out);
}

bool read_u64(const char *&p, unsigned long long &out) {
    const char *start = p;
    while (is_digit(*p)) ++p;
    return ecm_log::number({start, static_cast<std::size_t>(p - start)}, out);
}

const char *find_str(const char *hay, const char *needle) {
    return std::strstr(hay, needle);
}

// "…( 42.3 s/curve )" style: "(~%.2f s/curve)"
bool read_s_per_curve(const std::string &plain, double &out) {
    const std::size_t p = plain.find("s/curve");
    if (p == std::string::npos) return false;
    std::size_t q = plain.rfind('(', p);
    if (q == std::string::npos) return false;
    const char *c = plain.c_str() + q + 1;
    while (*c == ' ' || *c == '~') ++c;
    double value = 0;
    if (!read_double(c, value)) return false;
    while (*c == ' ') ++c;
    if (c != plain.c_str() + p) return false;
    out = value;
    return true;
}

// "elapsed 51.0s" and "ETA 69.0s" / "remaining 69.0s"
bool read_after(const std::string &plain, const char *key, double &out) {
    const std::size_t p = plain.find(key);
    if (p == std::string::npos) return false;
    const char *c = plain.c_str() + p + std::strlen(key);
    while (*c == ' ' || *c == ':' || *c == '=') ++c;
    double value = 0;
    if (!ecm_log::seconds(ecm_log::token(c), value, true) || value < 0) return false;
    out = value;
    return true;
}

bool starts_with(const std::string &s, const char *prefix) {
    const std::size_t n = std::strlen(prefix);
    return s.size() >= n && s.compare(0, n, prefix) == 0;
}

bool contains(const std::string &s, const char *needle) {
    return s.find(needle) != std::string::npos;
}

void normalize_stage1_ntt_shape(Stage1Execution& execution, const char* key) {
    const auto shape = execution.details.find(key);
    if (shape == execution.details.end()) return;

    std::string_view rest(shape->second);
    const bool slash = rest.find('/') != rest.npos;
    const char delimiter = slash ? '/' : ':';
    const auto count = std::count(rest.begin(), rest.end(), delimiter) + 1;
    if (slash ? (count < 5 || count > 7) : (count != 5 && count != 7)) return;

    std::array<std::string_view, 7> fields{};
    for (auto& field : fields) {
        const auto end = rest.find(delimiter);
        field = rest.substr(0, end);
        if (field.empty()) return;
        if (end == rest.npos) break;
        rest.remove_prefix(end + 1);
    }
    using Code = ecm_stage1::NttPfaCode;
    const auto type = fields[0];
    if (!slash && count == 5) {
        // PRPLL also has five fields but uses a different shape notation.
        unsigned id = 0;
        const auto last = type.data() + type.size();
        const auto parsed = std::from_chars(type.data(), last, id);
        if (parsed.ec != std::errc{} || parsed.ptr != last ||
            (id != 0 && id != 1 && id != 12 && id != 13 && id != 20)) return;
        const auto pfa = fields[4];
        if (pfa.size() != 1 || std::string_view("0123?").find(pfa.front()) == pfa.npos) return;
        auto compact = ecm_stage1::ntt_shape_text(id, fields[2], static_cast<Code>(pfa.front()));
        if (!compact.empty()) shape->second = std::move(compact);
        return;
    }

    const bool weighted = type == (slash ? "weighted" : "1");
    if (!weighted && type != (slash ? "linear" : "0")) return;
    const auto forward = fields[slash ? 3 : 5];
    auto pfa = forward.find("r5") != forward.npos ? Code::Unknown : Code::None;
    if (slash) {
        if (fields[1].size() < 2 || fields[1].front() != 't' ||
            fields[2].size() < 2 || fields[2].front() != 'w') return;
        execution.details.try_emplace("ntt_warp_tail", fields[2].substr(1));
        const auto layout = fields[5];
        if (layout == "twiddle") pfa = Code::None;
        else if (layout == "pfa-direct") pfa = Code::Direct;
        else if (layout == "pfa-coalesced") pfa = Code::Coalesced;
        else if (layout == "pfa-coalesced+outer") pfa = Code::FusedOuter;
    } else {
        // Older colon records included outer_max, graph and warp before the pass sequences.
        execution.details.try_emplace("ntt_graph_bits", fields[3]);
        execution.details.try_emplace("ntt_warp_tail", fields[4]);
    }
    auto compact = ecm_stage1::ntt_shape_text(weighted ? 1 : 0, forward, pfa);
    if (!compact.empty()) shape->second = std::move(compact);
    execution.details.try_emplace("ntt_type", weighted ? "weighted" : "linear");
}

bool parse_stage1_execution(const std::string& line, Stage1Execution& out) {
    constexpr std::string_view prefix = "Stage1 execution:";
    if (line.compare(0, prefix.size(), prefix) != 0)
        return false;
    Stage1Execution parsed;
    std::istringstream fields(line.substr(prefix.size()));
    while (fields >> std::ws && fields.peek() != EOF) {
        std::string key, value;
        for (auto ch = fields.peek(); ch != EOF && ch != '=' && !std::isspace(ch); ch = fields.peek())
            key += static_cast<char>(fields.get());
        if (fields.get() != '=' || fields.peek() == EOF || std::isspace(fields.peek()))
            continue;
        if (!(fields >> std::quoted(value)))
            break;
        if (key.empty() || value.empty())
            continue;
        if (key == "curve")
            parsed.curve = std::move(value);
        else if (key == "param")
            parsed.param = std::move(value);
        else if (key == "backend")
            parsed.backend = std::move(value);
        else
            parsed.details.emplace(key, std::move(value));
    }
    if (!parsed.valid() ||
        !((parsed.curve == "ed" && parsed.param == "e") ||
          (parsed.curve == "mont" && (parsed.param == "m0" || parsed.param == "m2" || parsed.param == "m3"))))
        return false;
    if (parsed.backend == "ntt") normalize_stage1_ntt_shape(parsed, "ntt_shape");
    out = std::move(parsed);
    return true;
}

bool parse_stage1_ntt(const std::string& line, Stage1NttEvent& out) {
    using Kind = Stage1NttEvent::Kind;
    if (starts_with(line,"stage1_ntt_batch:")) out.kind=Kind::Batch;
    else if (starts_with(line,"stage1_ntt_batch_resume:")) out.kind=Kind::Resume;
    else if (starts_with(line,"stage1_ntt_batch_complete:")) out.kind=Kind::BatchComplete;
    else if (starts_with(line,"stage1_ntt_plan:")) out.kind=Kind::Plan;
    else if (starts_with(line,"stage1_ntt_progress:")) out.kind=Kind::Progress;
    else if (starts_with(line,"stage1_ntt_timing:")) out.kind=Kind::Timing;
    else return false;
    const auto field = [&](const char* key) {
        const auto pos = line.find(key);
        return pos == line.npos ? std::string_view{} :
            ecm_log::token(std::string_view(line).substr(pos + std::strlen(key)));
    };
    const auto optional = [&](const char* key, auto& value) {
        return line.find(key) == line.npos || ecm_log::number(field(key), value);
    };
    out.columns = line.find(" columns=") != line.npos;
    const auto units = field(out.columns ? " columns=" : " bits=");
    if (!optional(" offset=", out.offset) || !optional(" total=", out.total) ||
        !optional(" curves=", out.curves) || !optional(" completed=", out.offset) ||
        !optional(" resume=", out.resume) ||
        (out.kind == Kind::Progress && !ecm_log::pair(units, out.cursor, out.units)) ||
        ((out.kind == Kind::Plan || out.kind == Kind::Timing) && !ecm_log::number(units, out.cursor))) {
        out = {};
        return false;
    }
    if (out.kind==Kind::Plan) {out.units=out.cursor;out.cursor=out.resume;}
    if (out.kind==Kind::Timing) {
        double ms = 0;
        if (ecm_log::number(field(" wall_ms="), ms) && ms >= 0) out.seconds = ms / 1000.;
    } else if (out.kind != Kind::Progress) read_after(line," elapsed=",out.seconds);
    if (out.kind==Kind::Progress) {
        double rate = 0;
        if (!optional(" iter_per_s=", rate) || rate < 0 ||
            !optional(" elapsed=", out.seconds) || (line.find(" elapsed=") != line.npos && out.seconds < 0) ||
            !optional(" eta=", out.batch_eta_s) || !ecm_log::valid_eta(out.batch_eta_s)) {
            out = {};
            return false;
        }
        if (line.find(" iter_per_s=") != line.npos) out.iter_per_s = rate;
    }
    const bool valid=out.kind==Kind::Progress?out.units&&out.cursor<=out.units:
        out.kind==Kind::Plan?out.curves&&out.units&&out.resume<=out.units:
        out.kind==Kind::Batch?out.total && out.curves && out.offset <= out.total &&
            out.curves <= UINT64_MAX - out.offset:
        out.kind==Kind::Timing?out.seconds>=0:out.total>0 && out.offset<=out.total;
    if(!valid){out={};return false;}
    return true;
}

// ---- `p95_add:` notice fields -------------------------------------------------------
// "… worker=3 added=1 file=\"D:\\p95 dir\\worktodo.add\" note=\"free text\"" -- every
// value except a number is quoted, so a path with spaces or a free-text reason cannot be
// mistaken for another key (the driver escapes `"` and `\` inside the value).
bool kv_pos(const std::string &s, const char *key, std::size_t &val_start) {
    const std::string pat = std::string(" ") + key + "=";
    const std::size_t pos = s.find(pat);
    if (pos == std::string::npos) return false;
    val_start = pos + pat.size();
    return true;
}

bool read_kv_token(const std::string& s, const char* key, std::string& out) {
    std::size_t start = 0;
    if (!kv_pos(s, key, start)) return false;
    const auto end=s.find_first_of(" \t",start);
    if (end==start || start==s.size()) return false;
    out=s.substr(start,end-start);
    return true;
}

template<class T>
bool read_kv_int(const std::string &s, const char *key, T &out) {
    std::size_t start = 0;
    return kv_pos(s, key, start) &&
           ecm_log::number(ecm_log::token(std::string_view(s).substr(start)), out);
}

bool read_kv_str(const std::string &s, const char *key, std::string &out, std::size_t* end=nullptr) {
    std::size_t v = 0;
    if (!kv_pos(s, key, v)) return false;
    if (v >= s.size() || s[v] != '"') return false;
    std::string text;
    for (std::size_t i = v + 1; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '\\' && i + 1 < s.size() && (s[i + 1] == '"' || s[i + 1] == '\\')) {
            // \" -> a quote in the text, \\ -> one backslash (see p95_quote in
            // ecm_driver.cpp). Any other \x stays as it is, so a Windows path with single
            // backslashes needs no doubling and reads normally in the log pane.
            text += s[i + 1];
            ++i;
            continue;
        }
        if (c == '"') {
            if(end)*end=i+1;
            out=std::move(text);
            return true;
        }
        text += c;
    }
    return false;                            // unterminated: keep the caller's default
}

// One `p95_add:` line -> a notice. Returns false when the line is not one.
bool parse_p95_notice(const std::string &p, P95Notice &out) {
    if (!starts_with(p, "p95_add:")) return false;
    const std::string rest = p.substr(8);

    out.valid = true;
    if (starts_with(rest, " ok")) out.level = P95Notice::Level::Ok;
    else if (starts_with(rest, " warn")) out.level = P95Notice::Level::Warn;
    else if (starts_with(rest, " pending")) out.level = P95Notice::Level::Pending;
    else out.level = P95Notice::Level::Ready;

    long long n = 0;
    read_kv_int(rest, "worker", out.worker);
    if (read_kv_int(rest, "added", n)) out.added = n;
    if (read_kv_int(rest, "pending_delivered", n)) out.pending_delivered = n;
    if (read_kv_int(rest, "lines", n)) out.lines = n;
    if (read_kv_int(rest, "pending", n)) out.pending_at_start = n;
    read_kv_str(rest, "file", out.file);
    read_kv_str(rest, "note", out.note);
    read_kv_str(rest, "error", out.error);
    return true;
}

bool parse_pm1_stage2(const std::string& line,ParsedLine& out) {
    // The optional quoted GWNUM description is the final field and may
    // contain spaces, commas and key=value pairs of its own.
    const auto desc=starts_with(line,"pm1_stage2_plan:")?line.find(" fft_description="):line.npos;
    ecm_log::Row row(std::string_view(line).substr(0,desc));
    const auto tag=row.take(),number=row.take();
    Pm1Stage2Event e;
    if(number.size()<2 || number.front()!='M' || !ecm_log::number(number.substr(1),e.exponent) || !e.exponent)return false;
    const auto elapsed=[&]{
        const auto text=row.value("elapsed");
        return !text.empty() && text.back()=='s' && ecm_log::number(text.substr(0,text.size()-1),e.elapsed) &&
            e.elapsed>=0;
    };
    const auto geometry=[&]{
        return row.read("D",e.d) && ecm_log::pair(row.value("poly"),e.poly1,e.poly2,'x');
    };
    std::string_view factor;
    if(tag=="pm1_stage2_start:"){
        if(!row.read("B1",e.b1)||!e.b1||!row.read("B2",e.b2)||!e.b2||!row.read("C_done",e.current_b2))return false;
        e.phase="read";
    }else if(tag=="pm1_stage2_plan:"){
        if(!geometry()||!e.d||!e.poly1||!e.poly2)return false;
        const auto range=row.value("B2");
        const auto pos=range.find("..");
        if(pos==range.npos||!ecm_log::number(range.substr(0,pos),e.start_b2)||
           !ecm_log::number(range.substr(pos+2),e.b2)||e.b2<=e.start_b2||
           !row.read("sections",e.total)||!e.total||!row.read("mem_mib",e.memory)||e.memory<0||
           !row.optional("start",e.done)||e.done>e.total||!row.optional("threads",e.threads)||
           !row.optional("budget_mib",e.budget))return false;
        if(row.has("fft_length")){
            if(!row.read("fft_length",e.fft)||!e.fft)return false;
            if(row.has("polymult_isa")){
                const auto isa=row.value("polymult_isa");
                if(isa.empty() || isa.size()>=16 ||
                   isa.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")!=isa.npos)return false;
                e.polymult_isa=isa;
            }
        }
        if(desc!=line.npos){
            std::size_t end=0;
            if(!e.fft || line.size()-desc>540 || !read_kv_str(line,"fft_description",e.fft_description,&end) ||
               e.fft_description.empty() || e.fft_description.size()>=256 ||
               line.find_first_not_of(" \t",end)!=line.npos)return false;
        }
        e.phase="plan";
    }else if(tag=="pm1_stage2_phase:"){
        e.phase=row.value("phase");
        if((e.phase!="lucas"&&e.phase!="tree"&&e.phase!="chirp"&&e.phase!="gcd")||!elapsed())return false;
    }else if(tag=="pm1_stage2_progress:"){
        if(!ecm_log::pair(row.value("section"),e.done,e.total)||!e.total||e.done>e.total)return false;
        const auto pct=row.take();
        double percent=0;
        unsigned checkpoint=0;
        if(pct.empty()||pct.back()!='%'||!ecm_log::number(pct.substr(0,pct.size()-1),percent)||
           std::abs(percent-100.*e.done/e.total)>.00501||
           !ecm_log::pair(row.value("B2"),e.current_b2,e.b2)||!e.b2||!elapsed()||
           !row.optional("checkpoint",checkpoint)||checkpoint>1)return false;
        e.checkpoint=checkpoint!=0;
        e.phase="main";
    }else if(tag=="pm1_stage2_stopped:"){
        if(!row.read("B1",e.b1)||!row.read("B2_progress",e.current_b2)||
           !ecm_log::pair(row.value("sections"),e.done,e.total)||e.done>e.total)return false;
        e.phase="stopped";
    }else if(tag=="pm1_stage2_complete:"){
        if(!row.read("B1",e.b1)||!row.read("B2",e.current_b2)||!geometry()||!row.read("fft",e.fft)||
           !row.read("init_s",e.init_s)||e.init_s<0||!row.read("main_s",e.main_s)||e.main_s<0||
           !row.read("gcd_s",e.gcd_s)||e.gcd_s<0||!row.read("maxerr",e.maxerr)||e.maxerr<0)return false;
        const auto result=row.value("result");
        if(result.substr(0,7)=="factor="){
            factor=result.substr(7);
            unsigned stage=0;
            if(factor.empty()||factor.size()>65536||factor.find_first_not_of("0123456789")!=factor.npos||
               !row.read("stage",stage)||(stage!=1&&stage!=2))return false;
            e.result="factor";
        }else if(result=="NF"||result=="already_covered"||result=="gcd=target")e.result=result;
        else return false;
        e.phase="complete";
    }else return false;
    if(!row.empty())return false;
    if(!factor.empty()){
        out.is_hit=true;
        out.hit.factor=out.factor=factor;
        out.hit.curve_model="P-1";
        out.hit.execution_target="cpu";
        out.hit.task_key="M"+std::to_string(e.exponent)+" B1="+std::to_string(e.b1);
    }
    out.kind=e.phase=="main"&&!e.checkpoint?LogKind::Progress:LogKind::Event;
    out.pm1_stage2=std::move(e);
    return true;
}

bool parse_stage2(const std::string &line,Stage2Event &e) {
    using Kind=Stage2Event::Kind;
    auto integer=[&](const char *key,unsigned long long &value) {
        return read_kv_int(line, key, value);
    };
    auto curve = [&] {
        ecm_log::Row row(line);
        row.take();
        if (!ecm_log::pair(row.take(), e.done, e.total) || !e.done || e.done > e.total) return false;
        std::size_t pos = 0;
        e.has_completed = kv_pos(line, "completed", pos);
        return (!kv_pos(line, "record", pos) || integer("record", e.record)) &&
               (!kv_pos(line, "sigma", pos) || integer("sigma", e.sigma)) &&
               (!kv_pos(line, "B1", pos) || integer("B1", e.b1)) &&
               (!e.has_completed || (integer("completed", e.completed) && e.completed <= e.total));
    };
    if(starts_with(line,"stage2_short_calibration:")) {
        e.kind=Kind::Phase;e.phase="calibration";
    } else if(starts_with(line,"stage2_short_calibration_done:")) {
        e.kind=Kind::Phase;e.phase="starting";
    } else if(starts_with(line,"stage2_plan:")) {
        e.kind=Kind::Plan;integer("available",e.total);integer("completed",e.done);integer("B2",e.b2);integer("D",e.d);
        const auto a=line.find("save="),b=line.find(" requested=");
        if(a!=line.npos && b!=line.npos && b>a+5)e.save=line.substr(a+5,b-a-5);
    } else if(starts_with(line,"stage2_queue:")) {
        unsigned long long workers=0,t_c=0,m_c=0;integer("workers",workers);
        if(workers<1||workers>1024)return false;
        e.kind=Kind::Queue;e.workers=static_cast<unsigned>(workers);integer("completed",e.completed);
        if(integer("threads_per_curve",t_c))e.threads_per_curve=static_cast<unsigned>(t_c);
        if(integer("memory_mib_per_curve",m_c))e.memory_mib_per_curve=m_c;
    } else if(starts_with(line,"stage2_curve_schedule:")) {
        e.kind=Kind::Schedule;
        read_kv_token(line,"backend",e.backend);
        read_kv_token(line,"mode",e.schedule_mode);
        read_kv_token(line,"reason",e.schedule_reason);
        integer("memory_mib_per_curve",e.memory_mib_per_curve);
    } else if(starts_with(line,"curve_start:") || starts_with(line,"curve_prepare:")) {
        const bool prepare=starts_with(line,"curve_prepare:");
        if (!curve()) return false;
        e.kind=prepare?Kind::CurvePrepare:Kind::CurveStart;
    } else if(starts_with(line,"stage2_queue_gpu_free:") || starts_with(line,"stage2_curve_failed:")) {
        integer("curve",e.curve);if(!e.curve)return false;
        e.kind=starts_with(line,"stage2_queue_gpu_free:")?Kind::GpuFree:Kind::CurveFailed;
    } else if(starts_with(line,"stage2_modulus:")) {
        e.kind=Kind::Modulus;
        integer("carrier_bits",e.bits);
        long long exponent=0;
        if(read_kv_int(line,"carrier_exponent",exponent) && exponent>=0) {
            e.carrier_exponent=static_cast<unsigned long long>(exponent);
            e.carrier_known=true;
        }
    } else if(starts_with(line,"real_shape:") || starts_with(line,"stage2_real:") ||
              starts_with(line,"stage2_execution_plan:")) {
        e.kind=Kind::Shape;integer("B1",e.b1);integer("B2",e.b2);integer("D",e.d);integer("P",e.p);
        integer("fft_length",e.fft_length);integer("ntt_length",e.ntt_length);
        if(e.fft_length && !e.ntt_length) {
            std::string value;
            if(read_kv_str(line,"fft_description",value) && value.size()<256)
                e.fft_description=value;
            if(read_kv_token(line,"polymult_isa",value) && value.size()<16 &&
               value.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")==value.npos)
                e.polymult_isa=value;
        }
        if(!e.p){const char *key=" P=phi(D)/2=";const auto a=line.find(key);if(a!=line.npos){const char *value=line.c_str()+a+std::strlen(key);read_u64(value,e.p);}}
        integer("S_bits",e.bits);if(!e.bits)integer("N_bits",e.bits);
        if(!e.bits)integer("arithmetic_bits",e.bits);
    } else if(starts_with(line,"stage2_execution_estimate:")) {
        e.kind=Kind::Estimate;
        const auto positive=[&](const char* key) {
            std::size_t at=0;
            if(!kv_pos(line,key,at))return 0.;
            double value = 0;
            return ecm_log::number(ecm_log::token(std::string_view(line).substr(at)), value) && value > 0 ? value : 0.;
        };
        e.estimated_stage1=positive("stage1_s_per_curve");
        e.estimated_stage2=positive("stage2_s_per_curve");
        if(e.estimated_stage1>0 && e.estimated_stage2>0)
            e.runtime_ratio=e.estimated_stage2/e.estimated_stage1;
    } else if(starts_with(line,"stage2_memory:") || starts_with(line,"stage2_execution_memory:")) {
        e.kind=Kind::Memory;
    } else if(starts_with(line,"stage2_phase:")) {
        e.kind=Kind::Phase;const auto a=line.find(':')+1,b=line.find(" previous=");
        e.phase=line.substr(a,(b==line.npos?line.size():b)-a);
        while(!e.phase.empty() && e.phase.front()==' ')e.phase.erase(e.phase.begin());
        read_after(line,"elapsed=",e.elapsed);
    } else if(starts_with(line,"batched_progress:")) {
        ecm_log::Row row(line);
        row.take();
        if (!ecm_log::pair(row.value("batch"), e.batch, e.batches) ||
            !e.batches || e.batch > e.batches) return false;
        e.kind=Kind::Batch;read_after(line,"t=",e.elapsed);read_after(line,"left=",e.left);
    } else if(starts_with(line,"stage2_full_wall:")) {
        e.kind=Kind::FullWall;read_after(line,"total=",e.seconds);
    } else if(starts_with(line,"stage2_result:")) {
        e.kind=Kind::Result;integer("record",e.record);read_after(line,"seconds=",e.seconds);
        integer("B1",e.b1);read_kv_str(line,"save",e.save);
        if(const char *at=find_str(line.c_str()," sigma=")){at+=7;read_u64(at,e.sigma);}
        const auto a=line.find("\"factors\":[");
        if(a!=line.npos) {
            const auto end=line.find(']',a+11);size_t at=a+11;
            while(end!=line.npos && at<end) {
                const auto q=line.find('"',at);if(q==line.npos || q>=end)break;
                const auto r=line.find('"',q+1);if(r==line.npos || r>=end)break;
                const auto factor=line.substr(q+1,r-q-1);
                if(!factor.empty() && factor.find_first_not_of("0123456789")==factor.npos)e.factors.push_back(factor);
                at=r+1;
            }
        }
    } else if(starts_with(line,"curve_done:")) {
        if (!curve()) return false;
        e.kind=Kind::CurveDone;read_after(line,"wall=",e.seconds);
        read_after(line,"eta=",e.eta);
        read_after(line," active=",e.active_seconds);
        read_after(line," queue_s_per_curve=",e.queue_s_per_curve);
    } else if(starts_with(line,"task_done:") || starts_with(line,"stage2_part_done:")) {
        e.kind=Kind::TaskDone;integer("completed",e.done);
    } else if(starts_with(line,"stage2_complete:") || starts_with(line,"stage2_stopped:"))e.kind=Kind::Complete;
    if(e.kind==Kind::CurveStart || e.kind==Kind::CurvePrepare || e.kind==Kind::Result) {
        std::size_t start=0;
        if(kv_pos(line,"curve_model",start)) {
            const auto end=line.find_first_of(" \t\r\n",start);
            e.curve_model=line.substr(start,end==line.npos?line.npos:end-start);
        }
        if(e.kind!=Kind::Result && e.curve_model.empty())e.curve_model="mont";
        if(e.curve_model=="mont") {
            e.param=0;long long value=0;
            if(read_kv_int(line,"param",value) && value>=0 && value<=3)e.param=static_cast<int>(value);
        }
    }
    std::size_t backend_at=0;
    if((e.kind==Kind::Shape || e.kind==Kind::Batch) && kv_pos(line,"backend",backend_at))
        e.backend=line.substr(backend_at,line.find_first_of(" \t\r\n",backend_at)-backend_at);
    if(e.kind==Kind::Memory || e.kind==Kind::Batch) {
        using Scope=Stage2Memory::Scope;
        std::string scope;
        std::size_t at=0;
        if(kv_pos(line,"scope",at))scope=line.substr(at,line.find_first_of(" \t\r\n",at)-at);
        e.memory.scope=scope=="ram"?Scope::Ram:scope=="cuda_arena"?Scope::CudaArena:
            scope=="opencl_buffers"?Scope::OpenClBuffers:Scope::None;
        if(e.memory.scope!=Scope::None) {
            unsigned long long bytes=0;
            if(integer("used_bytes",bytes))e.memory.used_bytes=bytes;
            if(integer("budget_bytes",bytes))e.memory.budget_bytes=bytes;
            else if(starts_with(line,"stage2_execution_memory:")) {
                double mib=0;
                if(read_after(line," budget_mib=",mib) && mib>0 && mib<=1048576)
                    e.memory.budget_bytes=static_cast<unsigned long long>(std::round(mib*1048576.));
            }
        }
    }
    return e.kind!=Kind::None;
}

} // namespace

void Stage1NttStatus::start(unsigned long long requested) {
    *this=Stage1NttStatus{};total=requested;
}
double Stage1NttStatus::batch_fraction() const {
    return units?std::clamp(double(cursor)/double(units),0.,1.):0.;
}
bool Stage1NttStatus::apply(const Stage1NttEvent& e, double now_seconds) {
    using Kind=Stage1NttEvent::Kind;
    if(e.kind==Kind::None)return false;
    valid=true;
    if(e.kind==Kind::Batch || e.kind==Kind::Resume) {
        batched=true;completed=e.offset;first=e.offset;curves=e.curves;
        total=std::max(e.total,first+curves);active=e.kind==Kind::Batch;
        cursor=units=resume=sample_cursor=0;elapsed=0;sample_clock=-1;iter_per_s=0;batch_eta_s=-1;
    } else if(e.kind==Kind::Plan) {
        if(!batched){first=completed=0;curves=total?total:e.curves;total=curves;}
        active=true;units=e.units;cursor=resume=sample_cursor=std::min(e.resume,units);
        elapsed=0;sample_clock=-1;iter_per_s=0;batch_eta_s=-1;
    } else if(e.kind==Kind::Progress) {
        const double rate=e.iter_per_s.value_or(0);
        iter_per_s=std::isfinite(rate)&&rate>0?rate:0;
        batch_eta_s=std::isfinite(e.batch_eta_s)&&e.batch_eta_s>=0?e.batch_eta_s:-1;
        if(e.units)units=e.units;
        cursor=std::min(e.cursor,units);
        if(e.seconds>=0 && std::isfinite(e.seconds)) {
            elapsed=e.seconds;sample_cursor=resume;
        } else if(now_seconds>=0) {
            // Older workers have no elapsed field. Measure from the first
            // observed scalar cursor, excluding all work before that sample.
            if(sample_clock<0){sample_clock=now_seconds;sample_cursor=cursor;}
            elapsed=std::max(0.,now_seconds-sample_clock);
        }
        if(e.iter_per_s && !sampled_s_per_curve)sampled_s_per_curve=0;
        if(iter_per_s>0 && units && curves) {
            const double seconds_per_curve=double(units)/curves/iter_per_s;
            if(std::isfinite(seconds_per_curve)&&seconds_per_curve>0) {
                sampled_s_per_curve=seconds_per_curve;
                return true;
            }
        }
    } else if(e.kind==Kind::Timing) {
        cursor=resume+std::min(e.cursor,units-resume);
        if(units && e.seconds>0 && std::isfinite(e.seconds)) {
            measured_seconds+=e.seconds;
            measured_curves+=double(curves)*double(cursor-resume)/double(units);
        }
        elapsed=0;sample_cursor=cursor;
        if(!batched && units && cursor==units){completed=curves;active=false;}
    } else if(e.kind==Kind::BatchComplete) {
        completed=e.offset;total=std::max(total,std::max(e.total,completed));
        cursor=units;active=false;batch_eta_s=0;
    }
    return false;
}
ProgressInfo Stage1NttStatus::progress() const {
    ProgressInfo out;if(!valid || !total)return out;
    out.iter_per_s=iter_per_s;out.valid=out.gpu=true;out.curves_done=completed;out.curves_total=total;
    const double done=std::min(double(total),double(completed)+(active?curves*batch_fraction():0.));
    out.pct=100.*done/double(total);
    const double work=measured_curves+(units&&elapsed>0&&cursor>=sample_cursor?double(curves)*double(cursor-sample_cursor)/double(units):0.);
    const double seconds=measured_seconds+elapsed;
    out.elapsed_s=seconds;
    const double task_average=work>0 && seconds>0 ? seconds/work : 0;
    out.s_per_curve=sampled_s_per_curve.value_or(task_average);
    if(task_average>0)out.eta_s=(double(total)-done)*task_average;
    // Only completed curves belong in the integer counter; pct includes partial batches.
    return out;
}

void Stage2Curve::apply(const Stage2Event &e) {
    using Kind=Stage2Event::Kind;valid=true;
    const auto clear_transform=[&] {
        fft_length=ntt_length=0;
        fft_description.clear();
        polymult_isa.clear();
    };
    if(!e.backend.empty() && e.backend!=backend) {
        p=0;
        clear_transform();
    }
    if(e.kind==Kind::CurveStart || e.kind==Kind::CurvePrepare) {
        total=e.total;current=std::min(e.done,total);
        record=e.record;sigma=e.sigma;b1=e.b1;engine_seconds=0;batch=batches=0;batch_left=0;elapsed=0;phase="read";
        carrier_exponent=0;carrier_known=false;backend.clear();p=0;
        clear_transform();
        estimated_stage1=estimated_stage2=runtime_ratio=0;
        memory={};
        curve_model=e.curve_model.empty()?"mont":e.curve_model;param=curve_model=="mont"?e.param:-1;
        admitted=e.kind==Kind::CurveStart;
    } else if(e.kind==Kind::Modulus) {
        if(e.bits)bits=e.bits;
        if(e.carrier_known){carrier_exponent=e.carrier_exponent;carrier_known=true;}
    } else if(e.kind==Kind::Shape) {
        if(e.fft_length||e.ntt_length){
            if(e.fft_length!=fft_length || e.ntt_length!=ntt_length)clear_transform();
            fft_length=e.fft_length;ntt_length=e.ntt_length;
            if(!e.fft_description.empty())fft_description=e.fft_description;
            if(!e.polymult_isa.empty())polymult_isa=e.polymult_isa;
        }
        if(e.b1)b1=e.b1;if(e.b2)b2=e.b2;if(e.d)d=e.d;if(e.p)p=e.p;if(e.bits)bits=e.bits;
    } else if(e.kind==Kind::Estimate) {
        estimated_stage1=e.estimated_stage1;estimated_stage2=e.estimated_stage2;runtime_ratio=e.runtime_ratio;
    } else if(e.kind==Kind::Phase) {
        phase=e.phase;elapsed=e.elapsed;batch=batches=0;batch_left=0;
    } else if(e.kind==Kind::Batch) {
        batch=e.batch;batches=e.batches;batch_left=e.left;
    } else if(e.kind==Kind::Result) {
        if(e.record)record=e.record;if(e.sigma)sigma=e.sigma;if(e.b1)b1=e.b1;if(!e.save.empty())save=e.save;
        if(!e.curve_model.empty()){curve_model=e.curve_model;param=curve_model=="mont"?e.param:-1;}
    } else if(e.kind==Kind::FullWall)engine_seconds=e.seconds;
    else if(e.kind==Kind::GpuFree)gpu_free=true;
    if(!e.backend.empty())backend=e.backend;
    if(e.memory.scope!=Stage2Memory::Scope::None) {
        if(memory.scope!=e.memory.scope)memory={};
        memory.scope=e.memory.scope;
        if(e.memory.used_bytes)memory.used_bytes=e.memory.used_bytes;
        if(e.memory.budget_bytes)memory.budget_bytes=e.memory.budget_bytes;
    }
}
std::string format_stage2_estimate(const Stage2Curve& curve) {
    const auto value=[](double seconds) {
        if(!(seconds>0) || !std::isfinite(seconds))return std::string("--");
        char number[32];
        std::snprintf(number,sizeof(number),seconds<0.1?"%.3g":"%.2f",seconds);
        return std::string(number);
    };
    const auto backend=curve.backend.empty()?std::string{}:curve.backend+"  |  ";
    char ratio[32]="--";
    if(curve.runtime_ratio>0 && std::isfinite(curve.runtime_ratio))
        std::snprintf(ratio,sizeof(ratio),"%.3fx",curve.runtime_ratio);
    return backend+"Estimated stage1 time = "+value(curve.estimated_stage1)+" sec, stage2 time = "+
        value(curve.estimated_stage2)+" sec, runtime ratio: "+ratio;
}
const Stage2Curve& Stage2Status::curve_for(unsigned long long position)const {
    const auto it=curves.find(position);
    return it==curves.end()?static_cast<const Stage2Curve&>(*this):it->second;
}
std::vector<const Stage2Curve*> Stage2Status::visible_curves()const {
    std::vector<const Stage2Curve*> out;
    for(bool released:{false,true})
        for(const auto &entry:curves)
            if(entry.second.admitted && entry.second.gpu_free==released && out.size()<workers)
                out.push_back(&entry.second);
    if(out.empty())out.push_back(this);
    return out;
}
void Stage2Status::apply(const Stage2Event &e) {
    using Kind=Stage2Event::Kind;valid=true;
    if(e.kind==Kind::Plan) {
        *this=Stage2Status{};valid=true;total=e.total;done=std::min(e.done,total);current=done;
        planned_b2=b2=e.b2;planned_d=d=e.d;save=e.save;phase="starting";
        return;
    }
    if(e.kind==Kind::Queue){
        queue_events=true;workers=e.workers;done=std::min(e.completed,total);queue_eta=-1;
        if(e.threads_per_curve)threads_per_curve=e.threads_per_curve;
        if(e.memory_mib_per_curve)memory_mib_per_curve=e.memory_mib_per_curve;
        return;
    }
    if(e.kind==Kind::Schedule){
        if(!e.schedule_mode.empty())schedule_mode=e.schedule_mode;
        if(!e.schedule_reason.empty())schedule_reason=e.schedule_reason;
        if(e.memory_mib_per_curve)memory_mib_per_curve=e.memory_mib_per_curve;
        return;
    }
    if(e.kind==Kind::TaskDone||e.kind==Kind::Complete){
        if(e.kind==Kind::TaskDone)done=queue_events?std::min(e.done,total):total;
        phase=e.kind==Kind::TaskDone?"task_done":"complete";curves.clear();queue_eta=done==total?0:-1;
        return;
    }
    if(e.kind==Kind::CurveStart||e.kind==Kind::CurvePrepare){
        if(queue_events){
            auto [it,inserted]=curves.try_emplace(e.done);
            auto& curve=it->second;
            if(inserted){curve.b2=planned_b2;curve.d=planned_d;curve.save=save;curve.apply(e);}
            if(e.kind==Kind::CurveStart){curve.admitted=true;curve.workers=workers;}
        }else{
            Stage2Curve::apply(e);done=e.has_completed?std::min(e.completed,total):current?current-1:0;
        }
    }else if(e.kind==Kind::CurveDone){
        const auto it=curves.find(e.done);
        Stage2Curve finished=it==curves.end()?static_cast<const Stage2Curve&>(*this):it->second;
        if(it!=curves.end())curves.erase(it);
        finished.current=e.done;finished.record=e.record;finished.batch=finished.batches=0;
        finished.batch_left=0;finished.phase="curve_done";finished.workers=workers;
        static_cast<Stage2Curve&>(*this)=std::move(finished);
        total=e.total;done=std::min(e.has_completed?e.completed:e.done,total);queue_eta=e.eta;
        // Older parallel workers only report wall times that can include locks.
        // When a parallel queue reports queue_s_per_curve, store that effective
        // per-curve throughput directly so topology transitions (e.g. 2x1T -> 1x2T)
        // keep the main rate, history chart, and ETA on the exact same basis.
        const auto seconds=e.queue_s_per_curve>0 ? e.queue_s_per_curve :
            e.active_seconds>=0 ? e.active_seconds :
            workers>1 ? 0 : engine_seconds>0 ? engine_seconds : e.seconds;
        last_curve_seconds=seconds>0&&std::isfinite(seconds)?seconds:0;
        if(last_curve_seconds>0){seconds_sum+=seconds;++measured_curves;}
        if(queue_events && queue_eta<0 && measured_curves>0){
            const auto rem=total>done?total-done:0;
            queue_eta=rem?(seconds_sum/measured_curves)*static_cast<double>(rem):0;
        }
    }else if(e.kind==Kind::CurveFailed){
        curves.erase(e.curve);phase="failed";queue_eta=-1;
    }else if(!queue_events)Stage2Curve::apply(e);
    else {
        const auto it=e.curve?curves.find(e.curve):curves.find(current);
        if(it!=curves.end())it->second.apply(e);
        else if(!e.curve)Stage2Curve::apply(e);
    }
    if(queue_events){
        const auto* visible=visible_curves().front();
        if(visible!=this){const auto mode=workers;static_cast<Stage2Curve&>(*this)=*visible;workers=mode;}
    }
}
ProgressInfo Stage2Status::progress(bool average)const {
    ProgressInfo out;out.valid=valid && total>0;out.gpu=true;
    out.curves_done=done;out.curves_total=total;out.pct=total?100.*done/total:0;out.elapsed_s=elapsed;
    out.bits=bits;
    out.s_per_curve=average?(measured_curves?seconds_sum/measured_curves:0):last_curve_seconds;
    out.eta_s=queue_events?queue_eta:(total>done?total-done:0)*out.s_per_curve;return out;
}
HitInfo Stage2Curve::factor_hit(const std::string &factor)const {
    HitInfo hit;hit.factor=factor;hit.curve=static_cast<int>(record);
    hit.sigma=sigma;hit.has_sigma=sigma!=0;hit.param=param;
    hit.save=save;hit.curve_model=curve_model;hit.execution_target="gpu";
    return hit;
}

std::string strip_ansi(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c == 0x1B) {
            const unsigned char n = (i + 1 < s.size()) ? static_cast<unsigned char>(s[i + 1]) : 0;
            if (n == '[') {
                // CSI: parameter bytes then a final byte in 0x40..0x7E.
                std::size_t j = i + 2;
                while (j < s.size()) {
                    const unsigned char b = static_cast<unsigned char>(s[j]);
                    ++j;
                    if (b >= 0x40 && b <= 0x7E) break;
                }
                i = j;
                continue;
            }
            if (n == ']') {
                // OSC: terminated by BEL or ST.
                std::size_t j = i + 2;
                while (j < s.size() && !(s[j] == 0x07 ||
                                         (s[j] == 0x1B && j + 1 < s.size() && s[j + 1] == '\\'))) {
                    ++j;
                }
                i = (j < s.size() && s[j] == 0x1B) ? j + 2 : j + 1;
                continue;
            }
            i += 2;                       // two-byte escape
            continue;
        }
        out.push_back(s[i]);
        ++i;
    }
    return out;
}

void split_timestamp(const std::string &s, std::string &timestamp, std::string &plain) {
    timestamp.clear();
    plain = s;
    std::size_t offset = 0;
    if (starts_with(s, "[Worker #")) {
        const auto end = s.find("] ", 9);
        if (end == std::string::npos || end == 9 ||
            !std::all_of(s.begin() + 9, s.begin() + end, is_digit)) return;
        offset = end + 2;
    }
    const auto rest = std::string_view(s).substr(offset);
    // "[YYYY-MM-DD HH:MM:SS] "
    if (rest.empty() || rest.front() != '[') {
        if (offset) plain = rest;
        return;
    }
    if (rest.size() < 21) return;
    for (int i = 1; i <= 4; ++i) {
        if (!is_digit(rest[static_cast<std::size_t>(i)])) return;
    }
    if (rest[5] != '-' || rest[8] != '-' || rest[11] != ' ' || rest[14] != ':' || rest[17] != ':' ||
        rest[20] != ']') {
        return;
    }
    for (int i : {6, 7, 9, 10, 12, 13, 15, 16, 18, 19}) {
        if (!is_digit(rest[static_cast<std::size_t>(i)])) return;
    }
    timestamp = rest.substr(1, 19);
    std::size_t p = 21;
    if (p < rest.size() && rest[p] == ' ') ++p;
    plain = rest.substr(p);
}

void apply_iteration_event(std::vector<ProgressInfo>& active, const ProgressInfo& event) {
    if (event.batch<2 || !event.proof_exponent) return;
    const auto match = std::find_if(active.begin(),active.end(),[&](const auto& row) {
        return event.lane ? row.lane==event.lane : row.proof_exponent==event.proof_exponent;
    });
    if (event.retired) {
        if (match!=active.end() && match->proof_exponent==event.proof_exponent) active.erase(match);
    } else if (!event.valid && event.lane) {
        if (match!=active.end()) active.erase(match);
        active.push_back(event);
    } else if (match!=active.end() && match->proof_exponent==event.proof_exponent &&
               match->batch==event.batch && match->prp==event.prp) {
        auto current=event;
        current.lane=match->lane;
        current.prp_dc=match->prp_dc;
        current.prp_cf=match->prp_cf;
        *match=std::move(current);
    }
    // Use a common throughput for every active task, including the instant
    // another slot moves from the main chain into proof generation or leaves.
    double throughput=0;
    for (const auto& row:active)
        if (row.pm1_phase!="b1" && row.pm1_done<row.pm1_total && row.proof_phase.empty() &&
            std::isfinite(row.iter_per_s))
            throughput+=std::max(0.,row.iter_per_s);
    for (auto& row:active) {
        if (row.pm1_phase=="b1") {
            row.throughput=0;
            row.s_per_curve=0;
            continue;
        }
        row.throughput=throughput;
        row.s_per_curve=throughput>0 && row.proof_phase.empty() ? row.pm1_total/throughput : 0;
    }
}

std::optional<Stage2Device> parse_stage2_device(const std::string& line) {
    ecm_log::Row row(line);
    const auto type = row.take();
    Stage2Device result;
    if (type == "stage2_algorithm:") {
        unsigned bits = 0;
        if (!row.read("bits", bits) || !bits) return {};
        const auto name = row.value("selected");
        if (name.empty() || name.size() > 31 || !row.read("device", result.device) || !row.empty()) return {};
        result.backend = name;
    } else if (type == "stage2_plan:") {
        // The save path may contain spaces and tokens such as " device=2".
        const auto start = line.find(" requested=");
        if (start == line.npos && line.find(" save=") != line.npos) return {};
        const auto pos = line.find(" device=", start == line.npos ? 0 : start);
        if (pos == line.npos || !ecm_log::number(ecm_log::token(std::string_view(line).substr(pos + 8)),
                                                 result.device)) return {};
    } else return {};
    if (result.device < -1) return {};
    return result;
}

// Optional tail on CPU progress lines. A malformed tail must not discard task progress.
static bool parse_cpu_batch(std::string_view tail, unsigned long long total, CpuBatchProgress& batch) {
    ecm_log::Row row(tail);
    auto ids=row.value("batch_curves");
    double pct=0,eta=-1;
    if (ids.empty() || !row.read("batch_pct",pct) || pct<0 || pct>100) return false;
    if (!row.empty() && (!row.read("batch_eta",eta) || eta<0 || !row.empty())) return false;
    std::vector<unsigned> curves;
    for (;;) {
        unsigned id=0;
        const auto comma=ids.find(',');
        if (curves.size()>=64 || !ecm_log::number(ids.substr(0,comma),id) ||
            !id || id>total) return false;
        curves.push_back(id);
        if (comma==ids.npos) break;
        ids.remove_prefix(comma+1);
    }
    std::sort(curves.begin(),curves.end());
    if (std::adjacent_find(curves.begin(),curves.end())!=curves.end()) return false;
    batch = {std::move(curves), pct, eta};
    return true;
}

static void parse_cpu_batches(std::string_view tail, ProgressInfo& progress) {
    std::vector<CpuBatchProgress> batches;
    CpuBatchProgress active;
    double latest = 0;
    bool known = true;
    for (;;) {
        const auto next = tail.find(" batch_curves=");
        if (batches.size() >= 1024) return;
        auto& batch = batches.emplace_back();
        if (!parse_cpu_batch(tail.substr(0,next), progress.curves_total, batch)) return;
        active.curves.insert(active.curves.end(), batch.curves.begin(), batch.curves.end());
        active.pct += batch.pct * batch.curves.size();
        known = known && batch.eta >= 0;
        latest = std::max(latest, batch.eta);
        if (next == tail.npos) break;
        tail.remove_prefix(next + 1);
    }
    auto& ids = active.curves;
    std::sort(ids.begin(),ids.end());
    if (std::adjacent_find(ids.begin(),ids.end()) != ids.end()) return;
    std::sort(batches.begin(),batches.end(),[](const auto& a,const auto& b){
        return a.curves.front() < b.curves.front();
    });
    active.pct /= ids.size();
    active.eta = known ? latest : -1;
    progress.cpu_active = std::move(active);
    progress.cpu_batches = std::move(batches);
}

void Pm1Stage2Status::apply(const Pm1Stage2Event& e) {
    // A process can dispatch P-1 Stage2 and Stage1 in succession. An empty
    // event marks a new task boundary, including retries of the same M.
    if(!e.exponent || e.phase=="read" || e.exponent!=exponent ||
       (e.phase=="plan" && phase!="read"))*this={};
    if(!e.exponent)return;
    exponent=e.exponent;
    if(e.phase=="read" || e.phase=="plan"){
        const auto previous_b1=b1,previous_b2=current_b2;
        static_cast<Pm1Stage2Event&>(*this)=e;
        if(e.phase=="plan"){b1=previous_b1;current_b2=previous_b2;}
        return;
    }
    if(phase=="complete" || phase=="stopped")return;
    if(e.phase=="main"){
        if((total && total!=e.total)||e.done<done||e.elapsed<elapsed||phase=="gcd")return;
        // The first main-loop report includes restored sections and setup time.
        // Neither contributes to this run's measured seconds per section.
        if(baseline_s<0){
            baseline_s=e.elapsed;baseline_done=e.done;
        }else if(e.done>done && e.elapsed>baseline_s && e.elapsed>elapsed){
            const double sample=(e.elapsed-elapsed)/(e.done-done);
            if(sample<=INT32_MAX){
                history.push_back(static_cast<float>(sample));
                if(history.size()>180)history.erase(history.begin());
            }
            seconds_per_section=(e.elapsed-baseline_s)/(e.done-baseline_done);
            eta=seconds_per_section*(e.total-e.done);
            if(!ecm_log::valid_eta(eta))eta=-1;
        }
        if(e.checkpoint){checkpoint=true;checkpoint_done=e.done;}
        total=e.total;done=e.done;current_b2=e.current_b2;b2=e.b2;
        if(done==total)eta=-1;
    }else if(e.phase=="stopped"){
        done=e.done;total=e.total;current_b2=e.current_b2;b1=e.b1;eta=-1;
    }else if(e.phase=="complete"){
        done=total;b1=e.b1;current_b2=e.current_b2;
        if(!b2)b2=current_b2;
        d=e.d;poly1=e.poly1;poly2=e.poly2;
        if(e.fft && e.fft!=fft){
            fft=e.fft;fft_description.clear();polymult_isa.clear();
        }
        init_s=e.init_s;main_s=e.main_s;gcd_s=e.gcd_s;maxerr=e.maxerr;
        result=e.result;eta=-1;
    }else if(e.phase=="gcd")eta=-1;
    elapsed=std::max(elapsed,e.elapsed);
    if(e.phase=="complete" && phase=="gcd")elapsed+=e.gcd_s;
    phase=e.phase;
}

ParsedLine parse_line(const std::string &line) {
    ParsedLine out;
    out.text = strip_ansi(line);
    std::string_view row_text(out.text);
    if (!ecm_log::single_line(row_text)) return out;
    out.text.resize(row_text.size());
    split_timestamp(out.text, out.timestamp, out.plain);
    const std::string &p = out.plain;
    if(p=="pm1_stage2_task_done:"){
        out.kind=LogKind::Event;
        out.task_completed=true;
        return out;
    }
    if(starts_with(p,"pm1_stage2_")){
        parse_pm1_stage2(p,out);
        return out;
    }
    if(starts_with(p,"P-1 Stage2 ") && contains(p,"worktodo retained")){
        out.kind=LogKind::Error;
        return out;
    }
    const auto batch_selection = [&] {
        if (p.find(" policy=")==p.npos) return;
        for (const auto* key:{"policy","batch","reason","penalty","max_latency_factor","peak_pct","threshold_pct","rejected",
                              "step_us","effective_lanes","efficiency_pct","latency_factor","score","iter_per_s"}) {
            std::string value;
            if (read_kv_token(p,key,value)) out.stage1.details[std::string("selection_")+key]=std::move(value);
        }
    };
    const bool param3_selection=starts_with(p,"stage1_param3_batch_selection:");
    if (param3_selection || starts_with(p,"stage1_ntt_batch_selection:")) {
        batch_selection();
        if (!out.stage1.details.empty()) {
            out.stage1.backend=param3_selection ? "opencl" : "ntt";
            out.kind=LogKind::Event;
        }
        return out;
    }
    const bool pm1_pool=starts_with(p,"pm1_stage1_pool:");
    if (pm1_pool || starts_with(p,"pm1_stage1_batch:")) {
        long long length=0,batch=0,active=0;
        if (read_kv_int(p,"batch",batch) && batch>0 &&
            (pm1_pool ? read_kv_int(p,"active",active) && active>=0 && active<=batch
                      : read_kv_int(p,"length",length) && length>0)) {
            out.stage1.backend="ntt";
            out.stage1.details["batch"]=std::to_string(batch);
            if (pm1_pool) {
                out.stage1.details["active"]=std::to_string(active);
                const auto pos=p.find(" task=");
                if (pos!=p.npos) out.pm1_focus=p.substr(pos+6);
            } else {
                out.stage1.details["method"]="pm1";
                out.stage1.details["length"]=std::to_string(length);
                batch_selection();
            }
            const auto pos=p.find(" B2=");
            if (pos!=p.npos) {
                const auto start=pos+4, end=p.find_first_not_of("0123456789",start);
                if (end!=start) out.stage1.details["B2"]=p.substr(start,end-start);
            }
            out.kind=LogKind::Event;
        }
        return out;
    }
    if (starts_with(p,"iteration_lane:")) {
        ecm_log::Row row(p);
        row.take();
        const auto state = row.take();
        const bool end = state == "end";
        unsigned lane = 0, batch = 0, exponent = 0, cf = 0;
        if ((!end && state != "start") || !row.read("lane", lane) || !row.read("batch", batch) ||
            !lane || lane > batch || batch > 512 || !row.read("p", exponent) ||
            exponent < 3 || exponent > INT32_MAX) return out;
        const auto kind = end ? std::string_view{} : row.value("kind");
        if (!end && kind != "pm1" && kind != "prp" && kind != "prpdc") return out;
        if (!end && kind != "pm1" && (!row.optional("cf", cf) || cf > 1)) return out;
        if (!row.empty()) return out;
        auto& pr=out.progress;
        pr.proof_exponent=exponent;
        pr.lane=lane;
        pr.batch=batch;
        pr.retired=end;
        pr.pm1=kind == "pm1";
        pr.prp=!end && !pr.pm1;
        pr.prp_dc=kind == "prpdc";
        pr.prp_cf=pr.prp && cf==1;
        pr.eta_s=-1;
        return out;
    }
    if (starts_with(p,"PRP M") || starts_with(p,"verifying proof:")) {
        out.kind=LogKind::Event;
        return out;
    }
    if (starts_with(p,"prp_proof:")) {
        ecm_prpcf::ProofSample sample;
        if (!sample.parse(p)) return out;
        auto& pr=out.progress;
        pr.valid=pr.prp=true;
        pr.gpu=sample.backend=="cuda" || sample.backend=="opencl";
        pr.proof_exponent=sample.p;
        pr.batch=sample.batch;
        pr.factor_bits=sample.factor_bits;
        pr.prepare_eta=sample.prep_eta;
        pr.proof_phase=sample.phase;
        pr.proof_level=sample.level;
        pr.proof_power=sample.power;
        pr.level_done=sample.level_done;
        pr.level_total=sample.level_total;
        pr.resumed_levels=sample.resumed;
        pr.fold_eta=sample.fold_eta;
        pr.pm1_done=sample.done;
        pr.pm1_total=sample.total;
        pr.pct=100.*sample.done/sample.total;
        pr.elapsed_s=sample.elapsed;
        pr.eta_s=sample.eta;
        out.kind=LogKind::Progress;
        return out;
    }
    if (starts_with(p,"pm1_b1_progress:")) {
        ecm_log::Row row(p);
        row.take();
        uint64_t done=0,total=0;
        if (!ecm_log::pair(row.value("done"),done,total) || !total || done>total) return out;
        if (!row.empty() && row.peek().back()=='%') {
            auto text=row.take();
            text.remove_suffix(1);
            double percent=0;
            if (!ecm_log::number(text,percent) || percent<0 || percent>100) return out;
        }
        double elapsed=0,eta=-1;
        if (row.has("elapsed") &&
            (!ecm_log::seconds(row.value("elapsed"),elapsed,true) || elapsed<0)) return out;
        if (row.has("ETA")) {
            const auto value=row.value("ETA");
            if (value!="--" && (!ecm_log::seconds(value,eta,true) || !ecm_log::valid_eta(eta)))
                return out;
        }
        unsigned long long old_b1=0,target_b1=0;
        if (!row.optional("old_B1",old_b1) || !row.optional("target_B1",target_b1)) return out;
        unsigned lane=0,batch=0,exponent=0;
        ecm_log::IterationSegment segment;
        if (!row.read("lane",lane) || !row.read("batch",batch) || !batch || batch>512 ||
            !lane || lane>batch || !row.read("p",exponent) || exponent<3 || exponent>INT32_MAX ||
            !ecm_log::read_segment(row,segment) ||
            (segment.count && (segment.from!=old_b1 || segment.to!=target_b1))) return out;
        auto& pr=out.progress;
        pr.valid=pr.gpu=pr.pm1=true;
        pr.pm1_done=done;
        pr.pm1_total=total;
        pr.pct=100.*done/total;
        pr.pm1_old_b1=old_b1;
        pr.pm1_target_b1=target_b1;
        pr.pm1_phase="b1";
        pr.elapsed_s=elapsed;
        pr.eta_s=eta;
        if (segment.count) {
            pr.pm1_segment=segment;
            pr.pm1_segment_eta=eta;
            pr.pm1_target_b1=segment.target;
            pr.pct=segment.percent;
            pr.eta_s=segment.eta;
        }
        pr.lane=lane;
        pr.batch=batch;
        pr.proof_exponent=exponent;
        out.kind=LogKind::Progress;
        return out;
    }
    if (starts_with(p,"pm1_stage1_progress:") || starts_with(p,"prp_progress:")) {
        const auto sample = ecm_log::iteration_progress(p);
        if (!sample) return out;
        auto& pr = out.progress;
        pr.valid = pr.gpu = true;
        pr.prp = sample->prp;
        pr.pm1 = !pr.prp;
        pr.pm1_done = sample->done;
        pr.pm1_total = sample->total;
        pr.pct = sample->total ? 100. * sample->done / sample->total : 100.;
        pr.pm1_first_known = sample->first_known;
        pr.pm1_first_total = sample->first;
        pr.pm1_old_b1 = sample->old_b1;
        pr.pm1_target_b1 = sample->target_b1;
        pr.pm1_phase = sample->phase;
        pr.iter_per_s = sample->rate;
        pr.s_per_curve = sample->seconds_per_curve;
        pr.lane = sample->lane;
        pr.batch = sample->batch;
        pr.proof_exponent = sample->p;
        pr.throughput = sample->throughput;
        pr.elapsed_s = sample->elapsed;
        pr.eta_s = sample->eta;
        if (sample->segment.count) {
            pr.pm1_segment=sample->segment;
            pr.pm1_segment_eta=sample->eta;
            pr.pct=sample->segment.percent;
            pr.eta_s=sample->segment.eta;
        }
        out.kind=LogKind::Progress;
        return out;
    }
    if (starts_with(p,"stage1_ntt_memory: owned_bytes=")) {
        // This is a finished batch's device report, not current process RAM.
        std::string_view rest(p);
        rest.remove_prefix(sizeof("stage1_ntt_memory: ")-1);
        Stage1Execution sample;
        for (const auto key:{"owned_bytes","observed_bytes","budget_bytes"}) {
            const std::string prefix=std::string(key)+"=";
            if (rest.substr(0,prefix.size())!=prefix) return out;
            rest.remove_prefix(prefix.size());
            unsigned long long n=0;
            const auto field=rest.substr(0,rest.find(' '));
            const auto result=std::from_chars(field.data(),field.data()+field.size(),n);
            if (result.ec!=std::errc{} || result.ptr!=field.data()+field.size()) return out;
            sample.details.emplace(key,std::to_string(n));
            rest.remove_prefix(field.size());
            if (!rest.empty()) rest.remove_prefix(1);
        }
        if (rest.empty()) {
            sample.backend="ntt";
            out.stage1=std::move(sample);
        }
        return out;
    }
    if (starts_with(p,"cpu_stage1_fft:")) {
        unsigned long long length=0;
        std::string description;
        if (read_kv_int(p,"fft_length",length) && length && length<=UINT32_MAX &&
            read_kv_str(p,"fft_description",description) && description.size()<256) {
            out.stage1.backend="cpu";
            out.stage1.details["fft_length"]=std::to_string(length);
            out.stage1.details["fft_description"]=std::move(description);
        }
        return out;
    }
    if (starts_with(p,"ibdwt plan      : M")) {
        std::string_view rest(p);
        rest.remove_prefix(sizeof("ibdwt plan      : M")-1);
        const auto read=[&](std::string_view suffix,unsigned long long& value) {
            const auto result=std::from_chars(rest.data(),rest.data()+rest.size(),value);
            if (result.ec!=std::errc{} || !value) return false;
            rest.remove_prefix(static_cast<size_t>(result.ptr-rest.data()));
            if (rest.substr(0,suffix.size())!=suffix) return false;
            rest.remove_prefix(suffix.size());
            return true;
        };
        unsigned long long exponent=0,length=0,odd=0;
        if (read(" FFT=",exponent) && read(" (odd_m=",length) && read(") ",odd) && length%odd==0) {
            out.stage1.backend="cpu";
            out.stage1.details["fft_length"]=std::to_string(length);
            out.stage1.details["fft_shape"]=std::to_string(odd)+"×"+std::to_string(length/odd);
            out.stage1.details["ibdwt_p"]=std::to_string(exponent);
            unsigned long long lanes=0;
            if (read("x(",lanes) && lanes<=UINT32_MAX) {
                const auto end=rest.find(')');
                if (end>0 && end<=32 && rest.substr(0,end).find_first_not_of(
                        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")==rest.npos) {
                    out.stage1.details["ibdwt_lanes"]=std::to_string(lanes);
                    out.stage1.details["ibdwt_isa"]=std::string(rest.substr(0,end));
                    out.stage1.details["cpu_impl"]="simd_ibdwt";
                }
            }
        }
        return out;
    }
    if (starts_with(p,"pm1_stage1_ntt:")) {
        out.stage1.backend="ntt";
        out.stage1.details["method"]="pm1";
        std::string platform;
        if (read_kv_token(p,"backend",platform)) out.stage1.details["platform"]=platform;
        for (const auto* key:{"length","bpw","shape","graph"}) {
            std::string value;
            if (read_kv_token(p,key,value)) out.stage1.details[key]=std::move(value);
        }
        for (const auto* key:{"uses","prpll_uses"}) {
            std::string value;
            read_kv_str(p,key,value);
            out.stage1.details[key]=std::move(value);
        }
        normalize_stage1_ntt_shape(out.stage1, "shape");
        out.kind=LogKind::Event;
        return out;
    }
    if (starts_with(p,"handoff_rebalance: from=")) {
        out.kind=LogKind::Event;
        return out;
    }
    if (starts_with(p,"P-1 Stage1 ") || starts_with(p,"P-1 verified ")) {
        out.kind=LogKind::Event;
        if (starts_with(p,"P-1 Stage1 complete ")) {
            const auto pos=p.find(" result=");
            if (pos!=p.npos) {
                const auto begin=pos+8, end=p.find(' ',begin);
                const auto factor=p.substr(begin,end-begin);
                if (!factor.empty() && factor.find_first_not_of("0123456789")==factor.npos) {
                    out.is_hit=true;
                    out.factor=out.hit.factor=factor;
                    out.hit.execution_target="gpu";
                    out.hit.curve_model="P-1";
                    constexpr auto start = std::string_view("P-1 Stage1 complete ").size();
                    const auto end_of_task = std::min(pos, p.find(" lane=", start));
                    out.hit.task_key=p.substr(start,end_of_task-start);
                }
            }
        }
        return out;
    }
    if (starts_with(p, "stage1_handoff:")) {
        long long bits = 0, worker = 0;
        if (read_kv_int(p, "bits", bits) && bits > 0 &&
            read_kv_int(p, "worker", worker) && worker >= 0 && worker <= 1000000) {
            out.handoff = {static_cast<std::size_t>(bits), static_cast<int>(worker)};
            out.kind = LogKind::Event;
            return out;
        }
    }
    if(starts_with(p,"stage1_task_done:")) {
        long long processed=0;
        if(read_kv_int(p,"processed",processed) && processed>0){
            out.kind=LogKind::Event;
            out.task_completed=true;
            out.tasks_processed=processed;
            return out;
        }
    }
    if (parse_stage1_ntt(p, out.stage1_ntt)) {
        out.kind=out.stage1_ntt.kind==Stage1NttEvent::Kind::Progress?LogKind::Progress:LogKind::Raw;
        return out;
    }
    if (parse_stage1_execution(p, out.stage1)) {
        out.kind = LogKind::Event;
        return out;
    }
    if(starts_with(p,"CPU Stage1: P/E threads=") || starts_with(p,"CPU Stage2: P/E threads=")) {
        CpuThreadLayout layout;
        layout.stage2=starts_with(p,"CPU Stage2:");
        const auto list = [](std::string_view text, unsigned& a, unsigned& b) {
            return text.size() >= 5 && text.front() == '[' && text.back() == ']' &&
                   ecm_log::pair(text.substr(1, text.size() - 2), a, b, ',');
        };
        ecm_log::Row row(std::string_view(p).substr(sizeof("CPU Stage2: P/E ") - 1));
        if (list(row.value("threads"), layout.p, layout.e) && row.take() == "SMT" &&
            list(row.value("extra"), layout.smt_p, layout.smt_e) && row.empty() &&
            layout.smt_p<=layout.p && layout.smt_e<=layout.e) {
            out.cpu_layout=layout;
            out.kind=LogKind::Event;
            return out;
        }
    }
    if(starts_with(p,"ECM-ELF ")) {
        const std::size_t end=p.find(' ',8);
        const std::string version=p.substr(8,end==p.npos?p.npos:end-8);
        int dots=0;bool valid=!version.empty() && version.size()<=32;
        for(char c:version) {
            if(c=='.')++dots;
            else if(!is_digit(c))valid=false;
        }
        if(valid && dots==2) {
            out.application_version="ECM-ELF "+version;
            out.kind=LogKind::Event;
            return out;
        }
    }
    const auto tagged=starts_with(p,"[curve ")?p.find("] ",7):p.npos;
    const auto payload=tagged==p.npos?std::string{}:p.substr(tagged+2);
    if(parse_stage2(tagged==p.npos?p:payload,out.stage2)) {
        if (tagged != p.npos) {
            const auto tag = std::string_view(p).substr(7, tagged - 7);
            auto& curve = out.stage2.curve;
            unsigned long long total = 0;
            if ((!ecm_log::number(tag, curve) && (!ecm_log::pair(tag, curve, total) || curve > total)) ||
                !curve) {
                out.stage2 = {};
                return out;
            }
        }
        out.queue_done=starts_with(p,"stage2_complete:");
        const auto kind=out.stage2.kind;
        out.task_completed=kind==Stage2Event::Kind::TaskDone;
        const bool detail=kind==Stage2Event::Kind::Modulus || kind==Stage2Event::Kind::Shape || kind==Stage2Event::Kind::Estimate ||
            kind==Stage2Event::Kind::Memory || kind==Stage2Event::Kind::Batch ||
            kind==Stage2Event::Kind::FullWall || kind==Stage2Event::Kind::CurvePrepare || kind==Stage2Event::Kind::GpuFree;
        out.kind=out.queue_done?LogKind::QueueDone:kind==Stage2Event::Kind::CurveFailed?LogKind::Error:detail?LogKind::Raw:LogKind::Event;
        return out;
    }

    // ---- hit ---------------------------------------------------------------
    if (starts_with(p, "factor[")) {
        const std::size_t eq = p.find('=');
        if (eq != std::string::npos) {
            const std::string v = p.substr(eq + 1);
            // "factor[i]=<decimal>" possibly followed by the D3 fields
            // " curve=… sigma=… param=… curve_model=… execution_target=… save=…".
            std::size_t end = 0;
            while (end < v.size() && is_digit(v[end])) ++end;
            if (end > 0 && (end == v.size() || v[end] == ' ' || v[end] == '\t')) {
                out.factor = v.substr(0, end);
                out.is_hit = true;
                out.hit.factor = out.factor;
                const char *c = p.c_str();
                int value = 0;
                if (read_kv_int(p, "curve", value) && value >= 0) out.hit.curve = value;
                out.hit.has_sigma = read_kv_int(p, "sigma", out.hit.sigma);
                if (read_kv_int(p, "param", value) && value >= 0 && value <= 3) out.hit.param = value;
                if (const char *q = find_str(c, " curve_model=")) {
                    const char *r = q + 13;
                    while (*r != '\0' && *r != ' ') out.hit.curve_model.push_back(*r++);
                }
                if (const char *q = find_str(c, " execution_target=")) {
                    const char *r = q + 18;
                    while (*r != '\0' && *r != ' ') out.hit.execution_target.push_back(*r++);
                }
                if (const char *q = find_str(c, " save=")) {
                    const char *r = q + 6;
                    while (*r != '\0' && *r != ' ' && *r != '\r') out.hit.save.push_back(*r++);
                }
            }
        }
    }
    if (contains(p, "FACTOR FOUND") || contains(p, "-> factor found") ||
        contains(p, "found in Step 1")) {
        out.is_hit = true;
    }

    // ---- queue finished ----------------------------------------------------
    if (contains(p, "queue done")) {
        out.queue_done = true;
        const std::size_t comma = p.find(',');
        if (comma != std::string::npos) {
            const char *c = p.c_str() + comma + 1;
            while (*c == ' ') ++c;
            unsigned long long n = 0;
            if (read_u64(c, n) && n <= INT64_MAX) out.tasks_processed = static_cast<long long>(n);
        }
    }

    // ---- "this driver does not know --worker" ------------------------------
    // A driver built before D1/D2 pushes the unknown `--worker N` into its positional
    // list, so it never reaches run_queue_manager(): it prints the single-run banner
    // ("mode: cpu-stub, gpucurves=0") and then "No input number on stdin", because the
    // queue-mode task line is not there either. The GUI restarts it, the breaker trips
    // after 3 tries, and without this flag the user only sees "worker keeps restarting"
    // (measured on a release build, 2026-09-28).
    // NOTE: recorded here and turned into an Error at the very end -- the classification
    // chain below ends with `out.kind = LogKind::Raw`, so setting it here would be lost.
    if (contains(p, "No input number on stdin")) out.old_driver = true;

    // ---- p95_add: notices (Prime95 handoff, docs/usage/GUI.md 18) ----------
    // Classified as an Event so the notice also reaches the log pane; the notice strip
    // (App::draw_p95_notice) aggregates the fields.
    {
        P95Notice notice;
        if (parse_p95_notice(p, notice)) {
            out.p95 = notice;
            out.kind = LogKind::Event;
            return out;
        }
    }

    // ---- progress ----------------------------------------------------------
    const bool gpu_progress = starts_with(p, "GPU: [");
    const bool cpu_progress = starts_with(p, "stage1: [");
    if (gpu_progress || cpu_progress) {
        ProgressInfo pr;
        pr.valid = true;
        pr.gpu = gpu_progress;
        const char *c = p.c_str();
        const char *pct = find_str(c, "%");
        if (!pct) return out;
        {
            // walk back to the number before '%'
            const char *q = pct;
            while (q > c && (is_digit(*(q - 1)) || *(q - 1) == '.')) --q;
            double v = 0.0;
            const char *r = q;
            if (q == c || *(q - 1) != ' ' || !read_double(r, v) || r != pct || v > 100) return out;
            pr.pct = v;

            // The counts follow the percentage: "42.3/100" on the CPU form and
            // "123456, +789 bits" on the GPU form (both after two spaces).
            q = pct + 1;
            while (*q == ' ') ++q;
            if (is_digit(*q)) {
                if (!read_u64(q, pr.curves_done)) return out;
                if (*q == '.') {
                    ++q;
                    if (!is_digit(*q)) return out;
                    while (is_digit(*q)) ++q;
                }
                if (*q == '/') {
                    ++q;
                    if (!read_u64(q, pr.curves_total) || pr.curves_done > pr.curves_total) return out;
                }
                if (*q && *q != ',' && *q != ' ') return out;
            }
        }
        const char *bits = find_str(c, "bits");
        if (bits != nullptr) {
            const char *q = bits;
            while (q > c && *(q - 1) == ' ') --q;      // "+789 bits": skip the space
            while (q > c && is_digit(*(q - 1))) --q;
            unsigned long long b = 0;
            const char *r = q;
            if (!read_u64(r, b)) return out;
            pr.bits = b;
        }
        const char *columns = find_str(c, "columns");
        if(columns != nullptr) {
            const char *q=columns;
            while(q>c && *(q-1)==' ')--q;
            while(q>c && is_digit(*(q-1)))--q;
            if (!read_u64(q,pr.columns)) return out;
        }
        if (contains(p, " iter_per_s=") && !read_after(p," iter_per_s=",pr.iter_per_s)) return out;
        read_s_per_curve(p, pr.s_per_curve);
        read_after(p, "elapsed", pr.elapsed_s);
        if (!read_after(p, "ETA", pr.eta_s)) {
            if (!read_after(p, "remaining", pr.eta_s) && cpu_progress) pr.eta_s = -1;
        }
        if (cpu_progress && pr.curves_total) {
            const auto work=p.find(" equivalent=");
            if (work!=p.npos) {
                double value = 0;
                if (ecm_log::number(ecm_log::token(p.c_str()+work+12),value) &&
                    std::isfinite(value) && value >= pr.curves_done && value <= pr.curves_total)
                    pr.equivalent_curves = value;
            }
            const auto pos=p.find(" batch_curves=");
            if (pos!=p.npos) parse_cpu_batches(std::string_view(p).substr(pos+1),pr);
        }
        out.progress = pr;
        out.kind = LogKind::Progress;
        return out;
    }

    // ---- events / errors ---------------------------------------------------
    const bool is_error = starts_with(p, "INPUT[") || starts_with(p, "ERROR") || starts_with(p, "# ERROR") ||
                          starts_with(p, "FATAL") || contains(p, "error:") ||
                          contains(p, "warning:") || starts_with(p,"WARNING:") || starts_with(p,"ecm_cuda_stage2:") || starts_with(p,"ecm_stage2:") || starts_with(p,"CPU Stage2:");
    if (is_error) {
        out.kind = LogKind::Error;
        return out;
    }
    if (starts_with(p, "START:")) {
        out.kind = LogKind::Event;
        out.start_line = p.substr(6);
        while (!out.start_line.empty() && out.start_line.front() == ' ') {
            out.start_line.erase(out.start_line.begin());
        }
        return out;
    }
    if (out.is_hit || starts_with(p, "Checkpoint") || starts_with(p, "Resuming") ||
        contains(p, "===== ECM queue manager") || starts_with(p, "worker :") ||
        // queue-manager startup banner (ecm_driver.cpp:3140-3166): one line per knob,
        // worth keeping in the log pane when a run is started or restarted.
        starts_with(p, "config :") || starts_with(p, "worktodo :") ||
        starts_with(p, "finished :") || starts_with(p, "log_file :") ||
        starts_with(p, "saves :") || starts_with(p, "curve model :") ||
        starts_with(p, "execution target :") ||
        starts_with(p, "gpu backend :") || starts_with(p, "note:") ||
        contains(p, "raise -gpucurves") || contains(p, "needs >= 2 resident")) {
        out.kind = LogKind::Event;
        return out;
    }
    if (out.queue_done) {
        out.kind = LogKind::QueueDone;
        return out;
    }
    out.kind = LogKind::Raw;
    if (out.old_driver) out.kind = LogKind::Error;   // "old driver" must reach the log pane
    return out;
}

// ---------------------------------------------------------------------------
// LineSplitter
// ---------------------------------------------------------------------------

void LineSplitter::push(const char *data, std::size_t len) {
    if (data != nullptr && len > 0) buffer_.append(data, len);
}

bool LineSplitter::next(std::string &line) {
    for (std::size_t i = 0; i < buffer_.size(); ++i) {
        const char c = buffer_[i];
        if (c == '\n' || c == '\r') {
            line = buffer_.substr(0, i);
            std::size_t skip = i + 1;
            // "\r\n" counts as one break
            if (c == '\r' && skip < buffer_.size() && buffer_[skip] == '\n') ++skip;
            buffer_.erase(0, skip);
            return true;
        }
    }
    return false;
}

// Shown by the GUI when `ParsedLine::old_driver` is set: the fix is on the driver side,
// and saying so saves the user from hunting through worker/GPU configuration.
const char *const kOldDriverHint =
    "this worker executable does not understand '--worker' (it prints "
    "\"No input number on stdin\"): it is older than the D1/D2 driver changes -- rebuild "
    "ecm_cuda from the current source, or point [GUI] exe= at a current build";

} // namespace ecmgui
