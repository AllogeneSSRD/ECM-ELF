#include "io/files.h"
#include "io/stage2_bounds.h"
#include "io/tune_file.h"
// Standalone CPU Edwards continuation. This target's <ecm.h> is libecm's API.
#include <ecm.h>
#include "ecm/io/save.h"
#include "ecm/io/results.h"
#include "common/curve/edwards.h"
#include "common/curve/edwards_init.h"
#include "ecm/platform/cpu_isa.h"
#include "ecm/platform/stop.h"
#include "io/generated/ecm_config_generated.h"
#include "ecm/platform/program_version.h"
#include <chrono>
#include <cstdio>
#include <charconv>
#include <cmath>
#include <ctime>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <optional>
#include <exception>
#include <functional>
#include <sstream>
#include <thread>
#include <omp.h>
#include "cpu/stage2/eds.h"
#include "cpu/stage2/gwpoly.h"
#include "cpu/stage2/giant_range.h"
#include "cpu/stage2/component_cost.h"
#include "cpu/stage2/component_cache.h"
#include "cpu/stage2/runtime_tune.h"
#include "cpu/stage1/edwards/ecm_edwards_cpu.h"
#include "process.h"
#include "pm1_driver.h"
#include "queue_paths.h"
#include "launch.h"
#include "preplan.h"
#include "common/stage2/planning/auto_b2.h"
#include "common/stage2/planning/cpu_auto_b2.h"
#include "common/tune/cpu_stage1_runtime.h"
#include "cpu_info.h"
#include "common/stage2/run_plan.h"
#include "common/stage2/time_adjustment.h"
#include "platform/compute_log.h"
#include "platform/host_memory.h"
#include "ecm/platform/fingerprint.h"
#include "cpu/stage2/thread_layout.h"
#include "cpu/stage2/polymult_tune.h"
#include "cpu/gwnum/gwnum_fft_tune.h"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

#ifndef ECM_BUILD_ID
#define ECM_BUILD_ID ecm_program::version
#endif
#ifndef ECM_LIBECM_NTT_THRESHOLD
#define ECM_LIBECM_NTT_THRESHOLD 30
#endif
namespace {
using namespace ecm_edwards;
namespace fs=std::filesystem;
std::string quote(const std::string &s) {return ecm_results::quoted(s);}
std::string number(const mpz_t x) {return ecm_results::decimal(x);}
uint64_t decimal(const std::string& text) {
    uint64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (text.empty() || parsed.ec != std::errc() || parsed.ptr != text.data() + text.size())
        throw std::runtime_error("expected unsigned decimal integer: " + text);
    return value;
}
void set64(mpz_t x,uint64_t n) {mpz_import(x,1,1,sizeof n,0,0,&n);}
struct Options {
    std::string save,pm1_save,checkpoint_save,results="results_cpu_stage2.jsonl",submission,ini,backend="auto",user,computer,aid;
    std::optional<uint64_t> dispatch_row;
    std::vector<std::string> known;uint64_t b2=0,skip=0,count=UINT64_MAX,exponent=0,memory=4096,threads=1;
    uint64_t b2_min=0;
    uint32_t pm1_compress=2,pm1_ckpt_seconds=600;
    bool pm1_skip_stage1_gcd=false;
    std::string worktodo,log,cpu_affinity,cpu_isa;
    fs::path tune_profile, fft_profile;
    std::string tune_command;
    std::vector<ecm_pm::Sample> polymult;
    std::vector<ecm_gw_fft_layout> fft_layouts;
    std::optional<ecm_cpu_tune::ThreadLayout> thread_layout;
    bool tune_runtime=true,round_b2=false;
    bool adjust_enabled=true;
    double ratio_adjust=1, cost_weight=1, time_ratio_min=0, time_ratio_max=0, tune_error=0.08;
    std::map<ecm_cpu_tune::Backend,double> learned_time_ratios;
    uint64_t round_limit=ecm_gwpoly::max_b2;
    ecm_cpu_tune::SamplingPolicy tune_policy;
    unsigned tune_candidate_limit=5;
    int eds_lanes=ecm_gwpoly::eds_lanes_auto;
    uint64_t fixed_eds_length=0;
    bool tune_dense_d=true;
    int f_tree_splits=ecm_gwpoly::automatic_tree;
    int log_level=-1;
    uint64_t curve_workers=0; // 0 = auto, >=1 = explicit concurrent curve workers
    bool explicit_tune_cli=false;
    bool quiet_banner=false;
    bool gui=false,once=false,explicit_results=false,explicit_submission=false;
    bool dry=false,gw_selftest=false,gw_check=false;uint64_t d=0;uintptr_t stop_handle=0;int worker=1;
};
std::atomic<bool> g_parallel_abort{false};

class ScopedThreadPolymult {
    ecm_pm::Exchange exchange=nullptr;
    ecm_pm::Rules previous{};
    uint64_t applied=0;
public:
    explicit ScopedThreadPolymult(const std::vector<ecm_pm::Sample>& rules) {
        if(rules.empty() || ecm_gwpoly::load_error())return;
        const auto install=ecm_gwpoly::polymult_exchange();
        if(!install)return;
        exchange=install;
        previous=exchange({rules.data(),uint32_t(rules.size()),&applied});
    }
    ScopedThreadPolymult(const ScopedThreadPolymult&)=delete;
    ~ScopedThreadPolymult(){
        if(exchange)exchange(previous);
    }
};

class ScopedThreadAffinity {
#if defined(_WIN32)
    GROUP_AFFINITY previous_{};
#elif defined(__linux__)
    cpu_set_t previous_{};
#endif
    bool bound_=false;
public:
    ScopedThreadAffinity(const ScopedThreadAffinity&)=delete;
    ScopedThreadAffinity& operator=(const ScopedThreadAffinity&)=delete;
    explicit ScopedThreadAffinity(const std::vector<unsigned>& cpus) {
        if(cpus.empty())return;
#if defined(_WIN32)
        const WORD group=static_cast<WORD>(cpus.front()/64);
        GROUP_AFFINITY selected{};
        selected.Group=group;
        for(unsigned cpu:cpus) {
            if(static_cast<WORD>(cpu/64)!=group || cpu%64>=sizeof(KAFFINITY)*8)return;
            selected.Mask|=KAFFINITY(1)<<(cpu%64);
        }
        if(group<GetActiveProcessorGroupCount() && selected.Mask)
            bound_=SetThreadGroupAffinity(GetCurrentThread(),&selected,&previous_)!=0;
#elif defined(__linux__)
        cpu_set_t mask;
        CPU_ZERO(&mask);
        if(!sched_getaffinity(0,sizeof(previous_),&previous_)) {
            for(unsigned cpu:cpus)if(cpu<CPU_SETSIZE)CPU_SET(cpu,&mask);
            bound_=sched_setaffinity(0,sizeof(mask),&mask)==0;
        }
#endif
    }
    ~ScopedThreadAffinity() {
        if(!bound_)return;
#if defined(_WIN32)
        SetThreadGroupAffinity(GetCurrentThread(),&previous_,nullptr);
#elif defined(__linux__)
        sched_setaffinity(0,sizeof(previous_),&previous_);
#endif
    }
};

std::optional<ecm_cpu_tune::ThreadLayout> build_slot_layout(const std::vector<unsigned>& cpus) {
    if(cpus.empty())return std::nullopt;
    ecm_cpu_tune::ThreadLayout layout;
    if(const auto pool=ecm_platform::cpu_pool_layout(cpus)) {
        layout.threads[0]=pool->threads[0];
        layout.threads[1]=pool->threads[1];
        layout.smt_extra[0]=pool->smt_extra[0];
        layout.smt_extra[1]=pool->smt_extra[1];
    } else {
        layout.threads[0]=static_cast<unsigned>(cpus.size());
    }
    for(unsigned cpu:cpus)
        layout.logical_cpus+=(layout.logical_cpus.empty()?"":",")+std::to_string(cpu);
    return layout;
}
// Rules belong to the worker, not to the process or a later queue task.
// Keep the caller's view alive until the last synchronous DLL call returns.
class PolymultSession {
    ecm_pm::Exchange exchange=nullptr;
    ecm_pm::Rules previous{};
    uint64_t applied=0;
public:
    explicit PolymultSession(Options& o) {
        if(!o.thread_layout || o.fft_profile.empty() || ecm_gwpoly::load_error())return;
        const auto install=ecm_gwpoly::polymult_exchange();
        if(!install)return;
        try {
            o.polymult=ecm_pm_tune::select(o.fft_profile,ecm_gwpoly::identity(),ecm_gwpoly::cpu(),*o.thread_layout);
        } catch(const std::exception& e){std::cerr<<"cpu-polymult: using defaults: "<<e.what()<<'\n';}
        exchange=install;
        previous=exchange({o.polymult.data(),uint32_t(o.polymult.size()),&applied});
    }
    PolymultSession(const PolymultSession&)=delete;
    ~PolymultSession(){
        if(exchange)exchange(previous);
        if(applied)std::cout<<"cpu-polymult: kernel_overrides="<<applied<<'\n';
    }
};

// Keep whole-curve measurements and component probes isolated when the
// selected kernels change. Timing-only rows do not invalidate observations.
std::string arithmetic_version(const Options& o,mpz_srcptr n){
    std::string version=ecm_gwpoly::version();
    std::ostringstream choices;
    for(const auto& row:o.polymult){
        const auto& k=row.shape;
        if(row.policy!=ecm_pm::standard && bool(k.mersenne)==bool(o.exponent) &&
           k.bits==(o.exponent?o.exponent:mpz_sizeinbase(n,2)))
            choices<<k.bits<<'/'<<k.kind<<'/'<<k.size<<'/'<<k.source<<'/'<<k.layout<<'/'<<k.isa<<'/'<<row.policy<<'\n';
    }
    if(choices.tellp()>0)version+="/pm-"+ecm_stage2::sha256_text(choices.str()).substr(0,16);
    return version;
}

bool is_eds(const std::string& backend) {return backend=="eds" || backend=="eds-gw";}

int eds_interleave(std::string_view value) {
    if(value=="auto")return ecm_gwpoly::eds_lanes_auto;
    if(value=="0")return 0;
    if(value=="1")return ecm_gwpoly::eds_lanes_enabled;
    int lanes=0;
    const auto res=std::from_chars(value.data(),value.data()+value.size(),lanes,10);
    if(res.ec==std::errc{} && res.ptr==value.data()+value.size() && ecm_gwpoly::valid_eds_lanes(lanes))
        return lanes;
    throw std::runtime_error("EDS interleaving must be auto, 0, 1, or a valid lane count (64..2048)");
}

void check_tune_path(const Options &o,std::initializer_list<fs::path> resources) {
    if(o.tune_profile.empty())return;
    const auto canonical=[](const fs::path &path) {
        std::error_code error;
        const auto resolved=fs::weakly_canonical(fs::absolute(path),error);
        return error?fs::absolute(path).lexically_normal():resolved;
    };
    const auto profile=canonical(o.tune_profile).u8string();
    const fs::path files[]={fs::u8path(profile),fs::u8path(profile+".publish.tmp"),fs::u8path(profile+".publish.lock")};
    const auto equal=[](const std::string &a,const std::string &b) {
        return !ecm_io::file_identity_less(a,b) && !ecm_io::file_identity_less(b,a);
    };
    const auto conflict=[] {throw std::runtime_error("tune profile conflicts with a CPU Stage2 input or output");};
    for(const auto &path:resources) {
        if(path.empty())continue;
        const auto resource=canonical(path).u8string();
        for(const auto &file:files) {
            std::error_code error;
            const auto writer=file.u8string();
            if(fs::equivalent(file,path,error) || equal(writer,resource) ||
               equal(writer,resource+".publish.lock") || equal(writer,resource+".edit.lock") ||
               equal(writer,resource+".lock") || equal(writer,resource+".publish.tmp"))conflict();
        }
    }
}
Options options(int argc,char **argv,const ecm_stage2::LaunchConfig& launch) {
    Options o;
    o.worker=launch.worker;
    const auto& ini=launch.path;
    o.ini=ini.u8string();
    const auto entries=ecm_config::cli_entries(launch.lines,o.worker,true);
    const auto settings=ecm_config::read_stage2(entries);
    o.threads=settings.cpu_threads;o.memory=settings.cpu_memory_mib;o.backend=settings.cpu_backend;
    o.curve_workers=settings.cpu_curve_workers;
    o.eds_lanes=eds_interleave(settings.cpu_eds_interleave);
    bool explicit_memory=std::any_of(entries.begin(),entries.end(),[](const auto& e){
        return e.first=="stage2_cpu_memory_mib";
    });
    o.tune_runtime=settings.tune_runtime;o.round_b2=settings.b2_round_chain;
    o.adjust_enabled=settings.adjust_enabled;
    o.cost_weight=settings.cpu_cost_weight>0?settings.cpu_cost_weight:1.;
    o.ratio_adjust=settings.ratio_adjust;
    o.time_ratio_min=settings.auto_ratio_min;o.time_ratio_max=settings.auto_ratio_max;
    o.tune_error=settings.tune_error;
    if(o.time_ratio_max && o.time_ratio_min>o.time_ratio_max)
        throw std::runtime_error("minimum Stage2 time ratio exceeds maximum");
    bool explicit_rounding=settings.has_b2_round_chain;
    o.tune_policy={settings.cpu_tune_repeat_min,settings.cpu_tune_repeat_max,settings.cpu_tune_time_gap};
    o.tune_candidate_limit=static_cast<unsigned>(settings.cpu_tune_candidates);
    o.tune_dense_d=settings.cpu_tune_dense_d;
    const auto &tune_name=settings.tune_profile.empty()?settings.shared_tune_file:settings.tune_profile;
    if(!tune_name.empty())o.tune_profile=s2prod::absolute_from(fs::u8path(o.ini).parent_path(),tune_name);
    o.cpu_affinity=settings.shared_cpu_affinity;
    o.cpu_isa=settings.shared_cpu_isa;
    o.user=settings.result_user;o.computer=settings.result_computer;
    if(settings.has_submission && settings.submission.empty())throw std::runtime_error("empty submission path");
    const auto filename=settings.has_submission?settings.submission:ecm_config::worker_file(settings.submission,o.worker);
    o.submission=(ini.parent_path()/fs::u8path(filename)).u8string();
    bool show_version=false;
    for(int i=1;i<argc;++i) {
        std::string key=argv[i];
        if(key=="--version") {
            show_version=true;
            continue;
        }
        if(key=="--help" || key=="-h") {
            std::cout<<"CPU Edwards Stage2\n[--hardware cpu|auto] [--config FILE] [--worker N] [--worktodo FILE] [--once] [--stage2-stop-handle HANDLE]\n--save FILE --b2 [B2min-]B2 [--backend auto|ntt|plain|gwpoly|eds|eds-gw] [--memory-mib MIB]\n"
                "[--threads 1] [--curve-workers auto|1..N] [--cpu-isa SPEC] [--b2-round-chain 0|1] [--results INTERNAL.jsonl] [--submission results.json.txt] [--config FILE] [--worker N]\n"
                "[--skip N] [--curves N] [--dry-run] [--d D (gwpoly, eds, eds-gw)] [--eds-length L (eds-gw with --save --d --b2)] [--gw-check] [--selftest-gwpoly]\n"
                "[-tune cpu_polymult[,bits=17807][,threads=4][,b1=44000000,b2=100000000000-1000000000000,preview=1 | ,eds=102400x34560,tree=16384][,repeat=3][,memory_mib=4060]]\n"
                "[-tune gwnum[,length=1152K:192K][,threads=1:2:4:8][,time=0.25][,repeat=2][,exp=P|A-B]]\n"
                "[-tune refresh [--tune-profile FILE] [--memory-mib MIB]]\n"
                "[--f-tree-splits auto|segmented|compact|compact-full|0..63 (with --d)] [--cpu-tune-candidates 1..16] [--cpu-tune-dense-d 0|1]\n"
                "[--eds-interleave auto|0|1]\n"
                "[--tune-runtime 0|1] [--tune-profile FILE] [--tune-min-repeats N] [--tune-runtime-samples N]\n"
                "[--exponent P] [--known-factor DECIMAL (repeatable)] [--user NAME] [--computer NAME] [--aid HEX32]\n"
                "B2 limit: libecm=1000000000000, gwpoly=1000000000000000, eds/eds-gw<2^61\n"
                "eds and eds-gw compare saved curves and write internal JSONL with padded-wheel coverage.\n"
                "Default arithmetic budget: 4096 MiB per CPU Stage2 worker (capped by runtime free host RAM).\n";
            std::cout<<"--version shows loaded GW build and CPU; auto selects available gwpoly or libecm\n";

            std::exit(0);
        }
        if(key=="--gui-events"){o.gui=true;continue;}
        if(key=="--once"){o.once=true;continue;}
        if(key=="--dry-run"){o.dry=true;continue;}
        if(key=="--pm1-skip-stage1-gcd"){o.pm1_skip_stage1_gcd=true;continue;}
        if(key=="--selftest-gwpoly"){o.gw_selftest=true;continue;}
        if(key=="--gw-check"){o.gw_check=true;continue;}
        if(++i>=argc)throw std::runtime_error("missing value for "+key);std::string value=argv[i];
        if(key=="--save")o.save=value;
        else if(key=="--pm1-save")o.pm1_save=value;
        else if(key=="--pm1-compress"){
            const auto mode=decimal(value);
            if(mode>2)throw std::runtime_error("--pm1-compress must be 0, 1, or 2");
            o.pm1_compress=static_cast<uint32_t>(mode);
        }
        else if(key=="--pm1-ckpt-seconds"){
            o.pm1_ckpt_seconds=static_cast<uint32_t>(std::min<uint64_t>(decimal(value),86400ull));
        }
        else if(key=="--results"){o.results=value;o.explicit_results=true;}
        else if(key=="--worktodo")o.worktodo=value;
        else if(key=="--log")o.log=value;
        else if(key=="--log-level")o.log_level=stage2_log::parse(value);
        else if(key=="--submission"){o.submission=value;o.explicit_submission=true;}
        else if(key=="--config" || key=="--worker")continue;
        else if(key=="--hardware" || key=="--target") {
            const auto target=ecm_config::lower(value);
            if(target=="npu")throw std::runtime_error("NPU hardware is available for Stage1 only");
            if(target!="cpu" && target!="auto")throw std::runtime_error("This CPU worker requires --hardware cpu or auto");
        }
        else if(key=="--backend")o.backend=value;
        else if(key=="--b2"){
            const auto bounds=ecm_stage2::parse_bounds(value,"--b2");
            o.b2=bounds.upper;o.b2_min=bounds.lower;
        }
        else if(key=="--memory-mib"){o.memory=decimal(value);explicit_memory=true;}
        else if(key=="--threads")o.threads=decimal(value);
        else if(key=="--curve-workers"){
            if(value=="auto")o.curve_workers=0;
            else {
                const auto workers=decimal(value);
                if(!workers || workers>1024)throw std::runtime_error("--curve-workers must be auto or in 1..1024");
                o.curve_workers=workers;
            }
        }
        else if(key=="--cpu-isa" || key=="--queue-cpu-isa"){
            ecm_platform::validate_cpu_isa_spec(value);
            o.cpu_isa=value;
        }
        else if(key=="--skip" || key=="--skip-curves")o.skip=decimal(value);else if(key=="--curves")o.count=decimal(value);
        else if(key=="--stage2-dispatch-row")o.dispatch_row=decimal(value);
        else if(key=="--b2-round-chain"){
            const auto mode=decimal(value);
            if(mode>1)throw std::runtime_error("b2-round-chain must be 0 or 1");
            o.round_b2=mode!=0;explicit_rounding=true;
        }
        else if(key=="--d")o.d=decimal(value);
        else if(key=="--eds-interleave")o.eds_lanes=eds_interleave(value);
        else if(key=="--eds-length"){
            o.fixed_eds_length=decimal(value);
            if(!o.fixed_eds_length || o.fixed_eds_length>ecm_gwpoly::eds_max_length)
                throw std::runtime_error("Invalid --eds-length");
        }
        else if(key=="--f-tree-splits"){
            if(value=="auto")o.f_tree_splits=ecm_gwpoly::automatic_tree;
            else if(value=="segmented")o.f_tree_splits=ecm_gwpoly::segmented_tree;
            else if(value=="compact")o.f_tree_splits=ecm_gwpoly::compact_tree;
            else if(value=="compact-full")o.f_tree_splits=ecm_gwpoly::compact_full_tree;
            else{
                const auto splits=decimal(value);
                if(splits>63)throw std::runtime_error("F-tree splits must be in 0..63");
                o.f_tree_splits=static_cast<int>(splits);
            }
        }
        else if(key=="--cpu-tune-candidates"){
            const auto limit=decimal(value);
            if(!limit || limit>ecm_gwpoly::max_tune_candidates)throw std::runtime_error("CPU tune candidates must be in 1..16");
            o.tune_candidate_limit=static_cast<unsigned>(limit);
            o.explicit_tune_cli=true;
        }
        else if(key=="--cpu-tune-dense-d"){
            const auto mode=decimal(value);
            if(mode>1)throw std::runtime_error("CPU tune dense D must be 0 or 1");
            o.tune_dense_d=mode!=0;
        }
        else if(key=="--tune-profile"){
            o.tune_profile=value.empty()?fs::path{}:s2prod::absolute_from(fs::current_path(),value);
            o.explicit_tune_cli=!value.empty();
        }
        else if(key=="-tune" || key=="--tune"){
            if(!o.tune_command.empty() || (value!="refresh" && !ecm_pm_tune::is_command(value) && !ecm_gw_fft_tune::is_command(value)))
                throw std::runtime_error("Expected a single -tune gwnum, cpu_polymult or refresh command");
            o.tune_command=value;
        }
        else if(key=="--tune-runtime"){
            const auto mode=decimal(value);
            if(mode>1)throw std::runtime_error("tune-runtime must be 0 or 1");
            o.tune_runtime=mode!=0;
        }
        else if(key=="--tune-min-repeats")o.tune_policy.repeat_min=decimal(value);
        else if(key=="--tune-runtime-samples")o.tune_policy.repeat_max=decimal(value);
        else if(key=="--exponent")o.exponent=decimal(value);else if(key=="--known-factor")o.known.push_back(value);
        else if(key=="--user")o.user=value;else if(key=="--computer")o.computer=value;else if(key=="--aid")o.aid=value;
        else if((key=="--stop-handle" || key=="--stage2-stop-handle"))o.stop_handle=decimal(value);
        else throw std::runtime_error("unknown option: "+key);
    }
    ecm_platform::apply_worker_cpu_isa(o.cpu_isa, !show_version && argc > 1);
    if(show_version) {
        std::cout << ecm_program::name << ' ' << ecm_program::version << " CPU Stage2 " << ECM_BUILD_ID << '\n';
        if (const char* error = ecm_gwpoly::load_error()) std::cout << error << '\n';
        else std::cout << ecm_gwpoly::identity() << " GWNUM=" << ecm_gwpoly::version()
                       << " CPU=" << ecm_gwpoly::cpu() << '\n';
        std::exit(0);
    }
    if(!o.pm1_save.empty()){
        if(!o.save.empty() || !o.worktodo.empty() || !o.tune_command.empty() || o.gw_selftest)
            throw std::runtime_error("--pm1-save cannot be combined with --save, --worktodo, -tune, or --selftest-gwpoly");
        if(!o.exponent)throw std::runtime_error("--pm1-save requires --exponent P");
        if(!o.b2)throw std::runtime_error("--pm1-save requires explicit --b2 [B2start-]B2 (automatic B2 is not enabled)");
        if(!o.threads || o.threads>1024 || !o.memory || o.memory>1048576)
            throw std::runtime_error("invalid --threads or --memory-mib for --pm1-save");
        o.fft_profile=o.tune_profile;
        if(o.log_level<0)o.log_level=settings.log_level>=0?settings.log_level:stage2_log::phases;
        return o;
    }
    if(o.fixed_eds_length){
        if(o.backend!="eds-gw" || !o.d || o.save.empty() || !o.b2 || !o.tune_command.empty() ||
           o.dry || o.gw_selftest || (o.round_b2 && explicit_rounding))
            throw std::runtime_error("--eds-length requires --backend eds-gw, --save, --b2, --d and no rounding");
        o.round_b2=false;
    }
    if(!o.tune_command.empty()){
        if(!o.save.empty() || !o.worktodo.empty() || o.b2 || o.gw_check || o.gw_selftest || o.dry)
            throw std::runtime_error("-tune is a separate CPU Stage2 mode");
        check_tune_path(o,{fs::u8path(o.ini),fs::u8path(o.results),fs::u8path(o.submission),s2prod::executable(),
                          s2prod::executable().parent_path()/"gwnum.dll"});
        if(o.tune_command=="refresh"){
            if(!explicit_memory)o.memory=ecm_gwpoly::eds_default_memory_mib;
            if(!o.memory || o.memory>1048576)throw std::runtime_error("--memory-mib must be in 1..1048576");
        }
        return o;
    }
    uint64_t max_b2=1000000000000ull;
    if ((o.backend=="gwpoly" || o.gw_selftest) && ecm_gwpoly::load_error())
        throw std::runtime_error(ecm_gwpoly::load_error());
    if(o.backend=="gwpoly")max_b2=ecm_gwpoly::max_b2;
    else if(o.backend=="auto" && !ecm_gwpoly::load_error())
        max_b2=ecm_gwpoly::eds_load_error()?ecm_gwpoly::max_b2:ecm_gwpoly::eds_max_b2;
    if(o.backend=="eds-gw") {
        if(const auto error=ecm_gwpoly::eds_load_error())throw std::runtime_error(error);
        if(o.eds_lanes!=ecm_gwpoly::eds_lanes_auto && !ecm_gwpoly::eds_lane_plans_available())
            throw std::runtime_error("Explicit EDS-GW interleaving requires a newer gwnum.dll");
        if(!explicit_memory)o.memory=ecm_gwpoly::eds_default_memory_mib;
    }
    if(is_eds(o.backend)) {
        max_b2=ecm_gwpoly::eds_max_b2;
        if(o.backend=="eds" && o.save.empty())throw std::runtime_error("EDS comparison requires --save");
        if(o.d && (o.d<6 || o.d%4!=2 || o.d>INT32_MAX))
            throw std::runtime_error("EDS D must be twice an odd squarefree integer and fit int32");
    }
    if((!o.gw_selftest && (!o.save.empty() && !o.b2)) || o.b2>max_b2 || !o.count || !o.threads || o.threads>1024 || !o.memory || o.memory>1048576 ||
       (o.backend!="auto" && o.backend!="ntt" && o.backend!="plain" && o.backend!="gwpoly" && !is_eds(o.backend)))throw std::runtime_error("invalid options; see --help");
    o.round_limit=settings.auto_b2 && settings.auto_max?std::min(max_b2,settings.auto_max):max_b2;
    const bool can_round=o.backend=="eds-gw"?ecm_gwpoly::eds_lane_plans_available():
        (o.backend=="gwpoly" || o.backend=="auto") && ecm_gwpoly::stage2_abi()>=4;
    if(o.round_b2 && !can_round){
        if(explicit_rounding && !o.gw_selftest)
            throw std::runtime_error("CPU B2 rounding requires GWNUM Stage2 ABI 4 or EDS-GW tune plan support");
        o.round_b2=false;
    }
    if(o.d && o.backend!="gwpoly" && !is_eds(o.backend))throw std::runtime_error("--d requires --backend gwpoly, eds, or eds-gw");
    if(o.gw_check && o.backend!="gwpoly" && o.backend!="eds-gw")
        throw std::runtime_error("--gw-check requires --backend gwpoly or eds-gw");
    if(o.f_tree_splits!=ecm_gwpoly::automatic_tree && (is_eds(o.backend) || !o.d || ecm_gwpoly::stage2_abi()<5))
        throw std::runtime_error("--f-tree-splits requires --d and GWNUM Stage2 ABI 5");
    if(!o.tune_policy.repeat_max || o.tune_policy.repeat_max>1000 || !o.tune_policy.repeat_min || o.tune_policy.repeat_min>1000)
        throw std::runtime_error("tune repeats and sample limit must be in 1..1000");
    if(o.tune_policy.repeat_min>o.tune_policy.repeat_max)
        throw std::runtime_error("cpu_tune_repeat_min must not exceed cpu_tune_repeat_max");
    if(!o.aid.empty() && (o.aid.size()!=32 || o.aid.find_first_not_of("0123456789abcdefABCDEF")!=o.aid.npos))throw std::runtime_error("AID must contain 32 hex digits");
    if(o.exponent>1000000000 || (!o.known.empty() && !o.exponent))throw std::runtime_error("known factors require --exponent (max 1000000000)");
    if(!o.save.empty() && !o.gw_selftest && std::filesystem::absolute(o.save).lexically_normal()==std::filesystem::absolute(o.results).lexically_normal())throw std::runtime_error("results must not overwrite save");
    std::error_code error;
    if(!o.save.empty() && std::filesystem::equivalent(o.save,o.results,error))throw std::runtime_error("results alias the input save");
    if(o.submission.empty())throw std::runtime_error("empty submission path");
    const auto same=[](const std::string &a,const std::string &b){if(a.empty() || b.empty())return false;std::error_code e;return std::filesystem::absolute(a).lexically_normal()==std::filesystem::absolute(b).lexically_normal() || std::filesystem::equivalent(a,b,e);};
    if(same(o.save,o.submission) || same(o.results,o.submission))throw std::runtime_error("submission path conflicts with save/internal results");
    if(!o.save.empty() && !o.worktodo.empty())throw std::runtime_error("--worktodo conflicts with --save");
    if(o.save.empty() && (o.skip || o.count!=UINT64_MAX || o.exponent || !o.known.empty() || !o.aid.empty()))
        throw std::runtime_error("queue curve selection and target identity come from worktodo");
    o.fft_profile=o.tune_profile;
    if((o.d && o.backend!="eds-gw") || o.dry || o.gw_check || o.gw_selftest ||
       o.backend=="eds" || o.backend=="ntt" || o.backend=="plain" || ecm_gwpoly::load_error())o.tune_profile.clear();
    if(o.log_level<0)o.log_level=settings.log_level>=0?settings.log_level:stage2_log::phases;
    check_tune_path(o,{fs::u8path(o.ini),fs::u8path(o.save),fs::u8path(o.results),
                      fs::u8path(o.submission),fs::u8path(o.log),s2prod::executable()});
    return o;
}
void validate_target(const Options &o,const SavedCurve &r) {
    if(o.b2<=r.b1)throw std::runtime_error("B2 must exceed every selected B1");
    if(!o.exponent)return;
    Integer m,n,f;mpz_set_ui(m.v,1);mpz_mul_2exp(m.v,m.v,static_cast<mp_bitcnt_t>(o.exponent));mpz_sub_ui(m.v,m.v,1);
    for(const auto &v:o.known) {
        if(v.find_first_not_of("0123456789")!=v.npos || mpz_set_str(f.v,v.c_str(),10) || mpz_cmp_ui(f.v,1)<=0 || !mpz_divisible_p(m.v,f.v))throw std::runtime_error("invalid known factor for target");
        mpz_divexact(m.v,m.v,f.v);
    }
    mpz_set_str(n.v,r.n.c_str(),16);
    if(mpz_cmp(m.v,n.v))throw std::runtime_error("exponent/known-factors do not match saved N");
}
int stopped(){
    s2prod::poll_inherited_stop();
    return s2prod::stop_requests || ecm_stage1_stop_requested() || g_parallel_abort.load(std::memory_order_relaxed);
}
struct Params {ecm_params p;Params(){ecm_init(p);}~Params(){ecm_clear(p);}};
struct Details {uint64_t d=0,poly_size=0,fft_length=0,checked_values=0;std::string fft_description,polymult_isa;double init=0,main=0,maxerr=0;ecm_eds_stats eds{};uint64_t eds_fft_count=0;ecm_gw_eds_execution eds_execution;};
std::string result(const Options &o,const SavedCurve &r,const mpz_t n,const mpz_t f,int stage,double seconds,const Details &details,uint64_t requested_b2) {
    ecm_results::Submission common;common.exponent=o.exponent;common.sigma=r.sigma;common.b1=r.b1;common.b2=o.b2;
    common.b2_min=o.b2_min;
    common.stage=stage;common.known=o.known;common.user=o.user;common.computer=o.computer;common.aid=o.aid;
    if(stage)common.factors.push_back(number(f));
    if(stage!=1){common.d=details.d;common.poly_size=details.poly_size;}
    auto text=ecm_results::internal_json(common,n,details.fft_length,ECM_BUILD_ID);text.resize(text.size()-2);
    std::ostringstream out;out<<text
       <<",\"stage2-engine\":{\"name\":"<<quote(o.backend=="eds-gw"?"gwnum-eds-bgs":o.backend=="eds"?"eds-bgs":o.backend=="gwpoly"?"gwnum-polymult":"libecm")<<",\"version\":"<<quote(
           o.backend=="eds"?"gchilders-29c6976926b2":(o.backend=="gwpoly" || o.backend=="eds-gw")?ecm_gwpoly::version():ecm_version())<<",\"backend\":"<<quote(o.backend)
       <<",\"seconds\":"<<std::setprecision(9)<<seconds<<",\"save-line\":"<<r.line
       <<",\"coverage\":"<<quote(is_eds(o.backend)?"eds-padded-wheel":o.b2>requested_b2?"rounded-B2":"requested-B2");
    if(details.eds.d)out<<",\"phi-D\":"<<details.eds.phi<<",\"ntt-length\":"<<details.eds.ntt_length
                         <<",\"rns-primes\":"<<details.eds.rns_primes<<",\"wheel-max-offset\":"<<details.eds.wheel_max_offset
                         <<",\"giant-first\":"<<details.eds.giant_first<<",\"giant-last\":"<<details.eds.giant_last
                         <<",\"planned-bytes\":"<<details.eds.planned_bytes;
    if(o.backend=="eds-gw")out<<",\"polymult-length\":"<<details.eds.polymult_length
        <<",\"mulmods\":"<<details.eds.mulmods<<",\"seed-mulmods\":"<<details.eds.seed_mulmods
        <<",\"inversions\":"<<details.eds.inversions<<",\"spectrum-reuses\":"<<details.eds.spectrum_reuses
        <<",\"fft-count\":"<<details.eds_fft_count;
    if(details.eds_execution.lanes>=0)out<<",\"eds-lanes\":"<<details.eds_execution.lanes
        <<",\"eds-cache\":"<<details.eds_execution.cache;
    if(o.round_b2)out<<",\"requested-B2\":"<<requested_b2<<",\"actual-B2\":"<<o.b2;
    if(details.fft_length)out<<",\"gw-build\":"<<quote(ecm_gwpoly::identity())<<",\"fft-description\":"<<quote(details.fft_description)<<",\"polymult-isa\":"<<quote(details.polymult_isa)<<",\"fft-length\":"<<details.fft_length<<",\"init-seconds\":"<<details.init
        <<",\"main-seconds\":"<<details.main<<",\"max-roundoff\":"<<details.maxerr<<",\"checked-values\":"<<details.checked_values;
    out<<"}}";
    return out.str();
}

// In queue mode the first stop drains an admitted curve, matching the GPU owner.
int abort_queue_curve(){s2prod::poll_inherited_stop();return s2prod::stop_requests>1 || g_parallel_abort.load(std::memory_order_relaxed);}
struct TuneObservation {
    std::optional<ecm_cpu_tune::Key> key;
    ecm_cpu_tune::Candidate plan;
    double seconds = 0;
    double stage1_seconds = 0, raw_forecast = 0, adjustment = 0;
    bool fixed_plan = false;
    uint32_t stage1_threads = 0;
};

struct AutoB2Measurements {
    std::vector<ecm_cpu_tune::MeasuredTiming> tree, eds;
    bool operator==(const AutoB2Measurements& other) const {return tree==other.tree && eds==other.eds;}
};

struct AutoB2Feedback {
    std::string tune_digest;
    AutoB2Measurements measured;
    std::optional<TuneObservation> trial;
    bool exploration_checked = false;
    bool verified = false;
};
// Keep the most recent exact geometry probe. Scope changes are common between
// worktodo assignments and uncommon between curves in the same save.
struct TunePlans {
    std::string modulus;
    uint64_t b1=0,b2=0,exponent=0,round_limit=0;
    std::vector<ecm_cpu_tune::Candidate> candidates;
    std::string eds_modulus;
    uint64_t eds_lower=0,eds_upper=0,eds_exponent=0,eds_round_limit=0;
    uint64_t eds_wheel=0,eds_length=0;
    int eds_lanes=ecm_gwpoly::eds_lanes_auto;
    std::vector<ecm_cpu_tune::Candidate> eds_candidates;
    const std::vector<ecm_cpu_tune::Candidate>& get_eds(const SavedCurve& r,mpz_srcptr n,
        uint64_t lower,uint64_t bound,const ecm_gwpoly::Options& gw,uint64_t round_cap=0) {
        if(eds_modulus!=r.n || eds_lower!=lower || eds_upper!=bound || eds_exponent!=gw.exponent ||
           eds_round_limit!=round_cap || eds_wheel!=gw.d || eds_length!=gw.eds_length || eds_lanes!=gw.eds_lanes) {
            std::vector<ecm_cpu_tune::Candidate> next;
            if(!round_cap || bound<=round_cap)for(auto eds:ecm_gwpoly::eds_tune_candidates(n,lower,bound,gw)) {
                auto actual=bound;
                const auto rounded=round_cap?ecm_gwpoly::eds_full_block_b2(lower,bound,
                    eds.base.d,eds.base.poly_size,eds.length,round_cap):bound;
                if(rounded>bound) {
                    // A full tail can change the allocation and spectrum policy.
                    auto exact=gw;
                    exact.d=eds.base.d;exact.eds_length=eds.length;exact.tune_candidate_limit=1;
                    exact.eds_lanes=static_cast<int>(eds.lanes);
                    try {
                        const auto confirmed=ecm_gwpoly::eds_tune_candidates(n,lower,rounded,exact);
                        if(!confirmed.empty() && confirmed.front().length==eds.length &&
                           confirmed.front().base.d==eds.base.d &&
                           confirmed.front().lanes==eds.lanes) {
                            actual=rounded;
                            eds=confirmed.front();
                        }
                    } catch(const std::runtime_error&) {
                        if(gw.stop && gw.stop())throw;
                    }
                }
                const auto& p=eds.base;
                next.push_back({p.d,p.poly_size,p.fft_length,p.fft_exponent,p.max_exponent,0,
                    p.planned_mib,p.fft_layout,p.polymult_isa,actual,ecm_cpu_tune::Backend::eds_gw,
                    eds.length,eds.lanes,eds.cache});
            }
            eds_modulus=r.n;eds_lower=lower;eds_upper=bound;eds_exponent=gw.exponent;
            eds_round_limit=round_cap;
            eds_wheel=gw.d;eds_length=gw.eds_length;eds_lanes=gw.eds_lanes;
            eds_candidates=std::move(next);
        }
        return eds_candidates;
    }
    const std::vector<ecm_cpu_tune::Candidate>& get(const SavedCurve &r,mpz_srcptr n,uint64_t bound,
                                                   const ecm_gwpoly::Options &gw,const Options &options) {
        const auto lower=options.b2_min?options.b2_min:r.b1;
        const auto limit=options.round_b2?options.round_limit:0;
        if(modulus!=r.n || b1!=lower || b2!=bound || exponent!=gw.exponent || round_limit!=limit) {
            const auto confirm=[&](ecm_gwpoly::TuneCandidate p,const ecm_gwpoly::Options& mode)
                ->std::optional<ecm_cpu_tune::Candidate> {
                const auto actual=options.round_b2?ecm_gwpoly::full_block_b2(lower,bound,p.d,p.poly_size,options.round_limit):bound;
                if(!actual)return {};
                if(actual!=bound) {
                    // Filling the final G block can also enable F/R preparation.
                    // Record the allocation plan used at the actual endpoint.
                    auto exact=mode;
                    exact.d=p.d;
                    if(ecm_gwpoly::stage2_abi()>=5)exact.f_tree_splits=static_cast<int>(p.f_tree_splits);
                    exact.tune_candidate_limit=1;
                    try {
                        const auto confirmed=ecm_gwpoly::tune_candidates(n,lower,actual,exact);
                        if(confirmed.empty() || confirmed.front().d!=p.d ||
                           confirmed.front().poly_size!=p.poly_size ||
                           confirmed.front().f_tree_splits!=p.f_tree_splits)return {};
                        p=confirmed.front();
                    } catch(const std::runtime_error &) {
                        if(gw.stop && gw.stop())throw;
                        return {};
                    }
                }
                return ecm_cpu_tune::Candidate{p.d,p.poly_size,p.fft_length,p.fft_exponent,
                    p.max_exponent,p.f_tree_splits,p.planned_mib,p.fft_layout,p.polymult_isa,actual};
            };
            std::vector<ecm_cpu_tune::Candidate> next;
            for(const auto& p:ecm_gwpoly::tune_candidates(n,lower,bound,gw))
                if(auto candidate=confirm(p,gw))next.push_back(std::move(*candidate));
            if(gw.tune_candidate_limit>1 && !next.empty() &&
               !ecm_cpu_tune::fft_identity(next.front().fft_layout).empty()){
                // Keep the default FFT plan in the whole-curve comparison.
                // Its existing observations remain useful even after adding
                // a coefficient benchmark or selecting a different layout.
                auto baseline=gw;
                baseline.fft_layouts.clear();
                baseline.tune_candidate_limit=1;
                std::optional<ecm_cpu_tune::Candidate> candidate;
                try {
                    const auto standard=ecm_gwpoly::tune_candidates(n,lower,bound,baseline);
                    if(!standard.empty())candidate=confirm(standard.front(),baseline);
                }catch(const std::runtime_error&){if(gw.stop && gw.stop())throw;}
                if(candidate){
                    const auto duplicate=std::find_if(next.begin(),next.end(),[&](const auto& plan){
                        return plan.d==candidate->d && plan.f_tree_splits==candidate->f_tree_splits &&
                               plan.actual_b2==candidate->actual_b2 && plan.fft_layout==candidate->fft_layout;
                    });
                    if(duplicate==next.end()){
                        next.insert(next.begin()+1,std::move(*candidate));
                        if(next.size()>gw.tune_candidate_limit)next.pop_back();
                    }
                }
            }
            modulus=r.n;
            candidates=std::move(next);
            b1=lower;b2=bound;exponent=gw.exponent;
            round_limit=limit;
        }
        return candidates;
    }
    void reject(const ecm_cpu_tune::Candidate& rejected) {
        auto& plans=rejected.backend==ecm_cpu_tune::Backend::eds_gw?eds_candidates:candidates;
        plans.erase(std::remove_if(plans.begin(),plans.end(),[&](const auto &p){
            return p.d==rejected.d && p.f_tree_splits==rejected.f_tree_splits &&
                   p.fft_layout==rejected.fft_layout && p.eds_length==rejected.eds_length &&
                   p.eds_lanes==rejected.eds_lanes && p.eds_cache==rejected.eds_cache;
        }),plans.end());
    }
};

ecm_gwpoly::Options arithmetic_options(const Options& o,int (*cancel)()) {
    ecm_gwpoly::Options gw;
    gw.threads=static_cast<unsigned>(o.threads);gw.memory_mib=o.memory;
    gw.exponent=o.exponent;gw.d=o.d;gw.stop=cancel;gw.check=o.gw_check;
    gw.fft_layouts=o.fft_layouts;gw.f_tree_splits=o.f_tree_splits;
    gw.tune_candidate_limit=o.tune_candidate_limit;gw.dense_d=o.tune_dense_d;
    gw.eds_lanes=o.eds_lanes;
    gw.eds_length=o.fixed_eds_length;
    return gw;
}

bool profile_available(const Options& o) {
    std::error_code error;
    return o.thread_layout && !o.tune_profile.empty() &&
           (o.tune_runtime || fs::is_regular_file(o.tune_profile,error));
}

ecm_cpu_tune::Key tune_key(const Options& o,mpz_srcptr n,uint64_t lower,uint64_t bound,unsigned curve_workers=1) {
    return {ecm_cpu_tune::cpu_identity(ecm_gwpoly::cpu()),arithmetic_version(o,n),*o.thread_layout,
            std::max(1u,curve_workers),o.exponent!=0,o.exponent?o.exponent:mpz_sizeinbase(n,2),lower,bound};
}

std::optional<TuneObservation> choose_cpu_backend(const Options& o,const SavedCurve& r,mpz_srcptr n,
    uint64_t lower,int (*cancel)(),TunePlans& tune) {
    if(!ecm_gwpoly::eds_lane_plans_available() || !profile_available(o))return {};
    const auto gw=arithmetic_options(o,cancel);
    std::vector<ecm_cpu_tune::Candidate> tree, eds;
    try {tree=tune.get(r,n,o.b2,gw,o);}
    catch(const std::runtime_error&) {if(cancel())throw;}
    const auto bound=tree.empty()?o.b2:tree.front().actual_b2;
    try {eds=tune.get_eds(r,n,lower,bound,gw);}
    catch(const std::runtime_error&) {if(cancel())throw;}
    if(eds.empty())return {};
    auto key=tune_key(o,n,lower,bound);
    std::vector<ecm_cpu_tune::Candidate> plans;
    for(size_t i=0;i<std::max(tree.size(),eds.size());++i) {
        if(i<tree.size() && tree[i].actual_b2==bound)plans.push_back(tree[i]);
        if(i<eds.size())plans.push_back(eds[i]);
    }
    double measured=0;
    const auto index=ecm_cpu_tune::select(o.tune_profile,key,plans,o.tune_policy,o.tune_runtime,&measured);
    key.b2=bound;
    return TuneObservation{std::move(key),plans[index.value_or(0)],measured};
}
std::string ram_sample(uint64_t budget_mib) {
    auto fields="scope=ram budget_bytes="+std::to_string(budget_mib*1048576);
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS_EX memory{};
    memory.cb=sizeof(memory);
    if(K32GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory),sizeof(memory)))
        fields+=" used_bytes="+std::to_string(memory.PrivateUsage);
#endif
    return fields;
}

struct CurveProgress {
    const s2prod::QueueReport &report;
    const SavedCurve &curve;
    uint64_t b2;
    size_t bits;
    bool batches;
    uint64_t memory_mib;
    bool phases=false,show_plan=false;
    ecm_stage2::RunPlan plan;
    const ecm_gw_stage2_stats* transform=nullptr;
    const ecm_eds_stats* eds_stats=nullptr;
    const ecm_gw_eds_execution* eds_execution=nullptr;
    double phase_start=0;
    std::exception_ptr error;

    static void receive(void *context,const ecm_gw_stage2_progress *event) noexcept {
        auto &stream=*static_cast<CurveProgress*>(context);
        if(stream.error)return;
        try { stream.emit(*event); }
        catch(...) { stream.error=std::current_exception(); }
    }

    void emit(const ecm_gw_stage2_progress &e) {
        const bool eds=std::string_view(plan.backend)=="eds-gw" || std::string_view(plan.backend)=="eds";
        if(show_plan && e.kind==ECM_GW_BABY) {
            plan.d=e.d;
            if(!eds)plan.p=e.poly_size;
            if(eds_stats) {
                plan.eds_length=eds_stats->polymult_length;
                if(eds_execution)plan.eds_lanes=eds_execution->lanes;
                if(eds_stats->planned_bytes>0)
                    plan.required_bytes=static_cast<uint64_t>(eds_stats->planned_bytes);
            }
            ecm_stage2::report_run_plan(plan,[&](const std::string &line){report(line,false);});
        }
        std::ostringstream out;
        if(e.kind==ECM_GW_BABY && (phases || (show_plan && transform && transform->fft_length))) {
            out<<"stage2_real: B1="<<curve.b1<<" B2="<<b2<<" D="<<e.d;
            if(!eds)out<<" P="<<e.poly_size;
            out<<" N_bits="<<bits<<" backend="<<plan.backend;
            if(transform && transform->fft_length) {
                out<<" fft_length="<<transform->fft_length;
                if(transform->polymult_isa[0])out<<" polymult_isa="<<transform->polymult_isa;
                if(transform->fft_description[0])out<<" fft_description="<<std::quoted(transform->fft_description);
            }
            report(out.str(),false);
            out.str("");
        }
        if(!phases)return;
        if(e.kind==ECM_GW_BATCH) {
            if(!batches || !e.batch || e.batch>e.batches)return;
            const double time=std::max(0.,e.elapsed-phase_start);
            out<<"batched_progress: batch="<<e.batch<<'/'<<e.batches<<" t="<<time
               <<" s left="<<time*(e.batches-e.batch)/e.batch<<" s backend="<<plan.backend<<" "<<ram_sample(memory_mib);
        } else {
            const char *phase=nullptr;
            switch(e.kind) {
            case ECM_GW_PLAN: phase="Plan Stage2"; break;
            case ECM_GW_BABY: phase=eds?"Build EDS home window":"Generate and normalize baby points"; break;
            case ECM_GW_FTREE: phase="Build baby-point F tree"; break;
            case ECM_GW_INVERSE: phase="Prepare polynomial inverse"; break;
            case ECM_GW_GIANT: phase=eds?"EDS giant steps":"Giant points, G tree and fold"; break;
            case ECM_GW_DESCENT: phase="Normalize fold and descend F tree"; break;
            case ECM_GW_GCD: phase=eds?"EDS final GCD":"Accumulate leaf product and GCD"; break;
            case ECM_GW_REPLAY: phase="Plan Stage2 (full-range replay)"; break;
            }
            if(!phase)return;
            out<<"stage2_phase: "<<phase<<" previous="<<std::max(0.,e.elapsed-phase_start)
               <<" s elapsed="<<e.elapsed<<" s";
            phase_start=e.elapsed;
        }
        report(out.str(),false);
        if(e.kind!=ECM_GW_BATCH)report("stage2_memory: "+ram_sample(memory_mib),false);
    }
};

void persist_tune(const Options &o,const std::optional<TuneObservation> &pending) {
    if(!pending || !pending->key)return;
    try {
        ecm_cpu_tune::observe(o.tune_profile,*pending->key,pending->plan,pending->seconds,o.tune_policy.repeat_max);
    } catch(const std::exception &error) {
        std::cerr<<"cpu-stage2-tune: cannot save observation: "<<error.what()<<'\n';
    }
}
bool calculate(const Options &o,const SavedCurve &r,bool queued,
               ecm_results::Submission &report,
               std::string &json,double &elapsed,TunePlans &tune,std::optional<TuneObservation> &pending,
               const s2prod::QueueReport &log,const std::optional<TuneObservation>& prepared={}) {
    const auto cancel=queued?abort_queue_curve:stopped;
    if(cancel())return false;
    Integer n,x,d,px,py,a24,f;
    mpz_set_str(n.v,r.n.c_str(),16);mpz_set_str(x.v,r.x.c_str(),16);
    auto selected=o;
    const auto lower=o.b2_min?o.b2_min:r.b1;
    auto auto_choice=prepared;
    if(auto_choice) {
        selected.backend=auto_choice->plan.backend==ecm_cpu_tune::Backend::eds_gw?"eds-gw":"gwpoly";
    } else if(selected.backend=="auto"){
        selected.backend=ecm_gwpoly::load_error() ? (mpz_size(n.v)<=ECM_LIBECM_NTT_THRESHOLD?"ntt":"plain") : "gwpoly";
        if(selected.backend=="gwpoly" && !r.factor) {
            if(o.b2>ecm_gwpoly::max_b2 && !ecm_gwpoly::eds_load_error()) {
                selected.backend="eds-gw";
            } else {
                try {
                    auto_choice=choose_cpu_backend(o,r,n.v,lower,cancel,tune);
                    if(auto_choice && auto_choice->plan.backend==ecm_cpu_tune::Backend::eds_gw)selected.backend="eds-gw";
                } catch(const std::exception& error) {
                    if(cancel())return false;
                    std::cerr<<"cpu-stage2-tune: using default backend: "<<error.what()<<'\n';
                }
            }
        }
    }
    const bool verbose=!queued || stage2_log::enabled(stage2_log::curve);
    if(verbose && !o.quiet_banner) {
        std::ostringstream banner;
        banner << "selected=" << selected.backend;
        if(selected.backend=="gwpoly" || selected.backend=="eds-gw")banner<<" "<<ecm_gwpoly::identity()<<" GWNUM="<<ecm_gwpoly::version()<<" CPU="<<ecm_gwpoly::cpu();
        banner<<'\n';
        std::cout << banner.str() << std::flush;
        if(auto_choice)log("cpu-stage2-tune: backend="+selected.backend+
            " B2="+std::to_string(auto_choice->plan.actual_b2)+
            " source="+(prepared?"auto-b2":auto_choice->seconds>0?"measured":o.tune_runtime?"trial":"model"),false);
    }
    int stage=0;Details details;const auto begin=std::chrono::steady_clock::now();
    if(r.factor){mpz_set(f.v,x.v);stage=1;}
    else {
        const auto bits=mpz_sizeinbase(n.v,2);
        const auto carrier=static_cast<mp_bitcnt_t>(o.exponent>bits?o.exponent:0);
        const bool fold=std::max<uint64_t>(carrier,bits)>=8192 && (carrier || mpz_scan0(n.v,0)==bits);
        bool used_gwnum=false;
        auto setup=[&]{
            if(!fold)return construct(d.v,px.v,py.v,a24.v,f.v,r.sigma,n.v);
            ecm_edwards::MersenneConstruction construction(n.v,carrier,/*cache_sigma_prefix=*/false);
            if(selected.backend=="gwpoly" && construction.bits>=(1u<<20)) {
                GwnumInitialization initializer(n.v,static_cast<unsigned>(construction.bits));
                return initialize(d.v,px.v,py.v,a24.v,f.v,r.sigma,n.v,&construction,
                                  initializer,nullptr,nullptr,&used_gwnum);
            }
            return construct(d.v,px.v,py.v,a24.v,f.v,r.sigma,n.v,&construction);
        }();
        if(stage2_log::enabled(stage2_log::debug))
            log("cpu_stage2_curve_setup: seconds="+std::to_string(
                    std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count())+
                " mersenne_fold="+(fold?"1":"0")+" gwnum="+(used_gwnum?"1":"0"),false);
        if(setup==Setup::Degenerate)
            throw std::runtime_error("degenerate Edwards curve in save record "+std::to_string(r.line));
        if(queued && setup==Setup::Ready) {
            mpz_gcd(f.v,x.v,n.v);
            if(mpz_cmp_ui(f.v,1)>0)setup=Setup::Factor;
        }
        if(setup==Setup::Factor)stage=1;
        else {
            const bool show_plan=o.gui || stage2_log::enabled(stage2_log::curve);
            ecm_stage2::RunPlan run_plan;
            run_plan.backend=selected.backend.c_str();run_plan.curve="edwards-am";run_plan.memory_scope="ram";
            run_plan.sigma=r.sigma;run_plan.b1=r.b1;run_plan.b2_min=lower;run_plan.requested_b2=o.b2;
            if(prepared) {
                run_plan.stage1_seconds=prepared->stage1_seconds;
                run_plan.stage2_time_multiplier=prepared->adjustment;
            }
            run_plan.d=o.d;run_plan.threads=unsigned(o.threads);run_plan.budget_bytes=o.memory*1048576;
            const auto emit_plan=[&](const ecm_stage2::RunPlan &plan) {
                if(show_plan)ecm_stage2::report_run_plan(plan,[&](const std::string &line){log(line,false);});
            };
            if(selected.backend=="gwpoly"){
                auto gw=arithmetic_options(o,cancel);
                const auto abi=ecm_gwpoly::stage2_abi();
                const bool use_profile=abi>=4 && profile_available(o);
                gw.tune_candidate_limit=use_profile?o.tune_candidate_limit:1;
                CurveProgress progress{log,r,o.b2,mpz_sizeinbase(n.v,2),o.gui || stage2_log::enabled(stage2_log::batches),o.memory};
                progress.phases=o.gui || stage2_log::enabled(stage2_log::phases);
                progress.show_plan=show_plan;
                progress.plan=run_plan;
                progress.plan.b2=o.b2;
                progress.plan.arithmetic_bits=gw.exponent?gw.exponent:bits;
                if(abi>=3 && (progress.phases || progress.show_plan)) {
                    gw.progress=CurveProgress::receive;
                    gw.progress_context=&progress;
                }
                ecm_gwpoly::Stats stats{};
                progress.transform=&stats;
                std::optional<TuneObservation> observation;
                const auto apply_plan=[&](const ecm_cpu_tune::Candidate &plan) {
                    gw.d=plan.d;selected.b2=plan.actual_b2;progress.b2=selected.b2;
                    progress.plan.b2=selected.b2;progress.plan.d=plan.d;
                    progress.plan.required_bytes=uint64_t(plan.planned_mib*1048576.);
                    if(abi>=5)gw.f_tree_splits=static_cast<int>(plan.f_tree_splits);
                    if(ecm_cpu_tune::fft_identity(plan.fft_layout).empty())gw.fft_layouts.clear();
                    else gw.fft_layouts=o.fft_layouts;
                    if(o.round_b2)log("gwpoly-bounds: requested_B2="+std::to_string(o.b2)+
                        " actual_B2="+std::to_string(selected.b2)+" D="+std::to_string(gw.d)+
                        " P="+std::to_string(plan.poly_size),false);
                };
                if(auto_choice) {
                    observation=auto_choice;
                    apply_plan(observation->plan);
                    progress.plan.stage2_seconds=observation->seconds;
                }
                if(!auto_choice && o.round_b2 && tune.get(r,n.v,o.b2,gw,o).empty())
                    throw std::runtime_error("No admitted whole G block endpoint within CPU B2 limit "+std::to_string(o.round_limit));
                if(use_profile && !auto_choice) {
                    try {
                        const auto &plans=tune.get(r,n.v,o.b2,gw,o);
                        if(!plans.empty()) {
                            auto key=tune_key(o,n.v,lower,o.b2);
                            const auto index=ecm_cpu_tune::select(o.tune_profile,key,plans,o.tune_policy,o.tune_runtime,
                                &progress.plan.stage2_seconds);
                            if(index) {
                                const auto &plan=plans[*index];
                                key.b2=plan.actual_b2;
                                observation=TuneObservation{std::move(key),plan};
                                apply_plan(plan);
                                if(verbose)log("gwpoly-tune: D="+std::to_string(plan.d)+" P="+std::to_string(plan.poly_size)+
                                    " FFT="+std::to_string(plan.fft_length)+(o.tune_runtime?" runtime":" read-only")+
                                    " f_tree_splits="+std::to_string(plan.f_tree_splits),false);
                            }
                        }
                    } catch(const std::exception &error) {
                        if(cancel())return false;
                        std::cerr<<"gwpoly-tune: using automatic D: "<<error.what()<<'\n';
                    }
                }
                if(cancel())return false;
                if(o.round_b2 && !observation)apply_plan(tune.candidates.front());
                if(abi<3)emit_plan(progress.plan);
                const auto trial_start=std::chrono::steady_clock::now();
                try {
                    if(ecm_gwpoly::stage2(f.v,n.v,x.v,a24.v,lower,selected.b2,gw,stats))stage=2;
                } catch(const std::exception &error) {
                    if(cancel())return false;
                    if(!observation && gw.fft_layouts.empty())throw;
                    const auto rejected=std::move(observation);
                    observation.reset();
                    if(rejected)tune.reject(rejected->plan);
                    progress.plan.stage2_seconds=0;
                    progress.plan.required_bytes=0;
                    const bool tuned_fft=!gw.fft_layouts.empty();
                    if(tuned_fft){
                        std::cerr<<"gwnum_fft: retrying with the default FFT: "<<error.what()<<'\n';
                        gw.fft_layouts.clear();
                    }else{
                        std::cerr<<"gwpoly-tune: D="<<gw.d<<" failed, retrying automatic D: "<<error.what()<<'\n';
                    }
                    gw.d=o.d;gw.f_tree_splits=o.f_tree_splits;
                    if(o.round_b2){
                        // Auto B2 preflight has its own search cache. Rebuild
                        // alternatives for this curve if execution used its plan.
                        TunePlans fallback;
                        const bool fresh=tuned_fft || prepared.has_value();
                        if(prepared)gw.tune_candidate_limit=std::max(2u,gw.tune_candidate_limit);
                        const auto& plans=(fresh?fallback:tune).get(r,n.v,o.b2,gw,o);
                        const auto next=std::find_if(plans.begin(),plans.end(),[&](const auto& p){
                            return !rejected || p.d!=rejected->plan.d || p.actual_b2!=rejected->plan.actual_b2 ||
                                p.f_tree_splits!=rejected->plan.f_tree_splits || p.fft_layout!=rejected->plan.fft_layout;
                        });
                        if(next==plans.end())throw;
                        apply_plan(*next);
                    }
                    stats={};
                    progress.plan.d=gw.d;
                    if(abi<3)emit_plan(progress.plan);
                    try {if(ecm_gwpoly::stage2(f.v,n.v,x.v,a24.v,lower,selected.b2,gw,stats))stage=2;}
                    catch(...){if(cancel())return false;throw;}
                }
                if(progress.error)std::rethrow_exception(progress.error);
                if(o.round_b2 && !stage && (stats.d!=gw.d || !stats.poly_size ||
                   stats.giants%stats.poly_size || stats.giants/stats.poly_size!=stats.blocks))
                    throw std::runtime_error("GWNUM returned an incomplete rounded G block geometry");
                const double trial_seconds=std::chrono::duration<double>(
                    std::chrono::steady_clock::now()-trial_start).count();
                if((o.tune_runtime || (prepared && o.adjust_enabled)) && !stage && observation &&
                   stats.d==observation->plan.d && stats.poly_size==observation->plan.poly_size &&
                   stats.fft_length==observation->plan.fft_length &&
                   stats.fft_description==observation->plan.fft_layout &&
                   stats.polymult_isa==observation->plan.isa &&
                   stats.estimated_memory_mib==observation->plan.planned_mib) {
                    observation->seconds=trial_seconds;
                    pending=std::move(observation);
                }
                details.fft_description=stats.fft_description;details.polymult_isa=stats.polymult_isa;
                details.d=stats.d;details.poly_size=stats.poly_size;details.fft_length=stats.fft_length;
                details.init=stats.init_seconds;details.main=stats.main_seconds;details.maxerr=stats.max_roundoff;details.checked_values=stats.checked_values;
                if(verbose)std::cout<<"gwpoly: D="<<stats.d<<" P="<<stats.poly_size<<" fft_length="<<stats.fft_length
                         <<" fft=\""<<stats.fft_description<<"\" polymult_isa="<<stats.polymult_isa<<" blocks="<<stats.blocks<<" giants="<<stats.giants<<" polymults="<<stats.polymults
                         <<" init="<<stats.init_seconds<<" main="<<stats.main_seconds<<" maxerr="<<stats.max_roundoff
                         <<" checked_values="<<stats.checked_values<<" planned_mib="<<stats.estimated_memory_mib
                         <<" points="<<stats.point_seconds<<" trees="<<stats.tree_seconds<<" folds="<<stats.fold_seconds
                         <<" descent="<<stats.descent_seconds<<std::endl;
            }else if(selected.backend=="eds-gw") {
                auto gw=arithmetic_options(o,cancel);
                const bool eds_round=o.round_b2 && (prepared || o.backend=="eds-gw");
                const bool use_profile=!o.fixed_eds_length && profile_available(o);
                std::optional<TuneObservation> observation=auto_choice;
                const bool tune_prepared=prepared && !prepared->fixed_plan && use_profile;
                if((!observation || tune_prepared) && ecm_gwpoly::eds_lane_plans_available() && (o.round_b2 || use_profile)) {
                    try {
                        const auto bound=tune_prepared?prepared->plan.actual_b2:o.b2;
                        auto search=gw;
                        if(tune_prepared && eds_round && bound!=o.b2) {
                            // At an already rounded endpoint compare lanes on the admitted shape.
                            search.d=prepared->plan.d;
                            search.eds_length=prepared->plan.eds_length;
                        }
                        auto plans=tune.get_eds(r,n.v,lower,bound,search,!tune_prepared && o.round_b2?o.round_limit:0);
                        if(o.round_b2 && !plans.empty()) {
                            const auto common=plans.front().actual_b2;
                            plans.erase(std::remove_if(plans.begin(),plans.end(),[common](const auto& p){
                                return p.actual_b2!=common;
                            }),plans.end());
                        }
                        std::optional<ecm_cpu_tune::Key> key;
                        std::optional<size_t> index;
                        double measured=0;
                        if(use_profile){
                            key=tune_key(o,n.v,lower,bound);
                            index=ecm_cpu_tune::select(o.tune_profile,*key,plans,o.tune_policy,o.tune_runtime,&measured);
                        }
                        if(o.round_b2 && !index && !observation) {
                            if(plans.empty())throw std::runtime_error("No admitted EDS-GW endpoint within the B2 limit");
                            index=0;
                        }
                        if(index){
                            const auto& plan=plans[*index];
                            if(key)key->b2=plan.actual_b2;
                            const bool same=observation && observation->plan.d==plan.d &&
                                observation->plan.eds_length==plan.eds_length && observation->plan.eds_lanes==plan.eds_lanes &&
                                observation->plan.eds_cache==plan.eds_cache && observation->plan.fft_layout==plan.fft_layout &&
                                observation->plan.actual_b2==plan.actual_b2;
                            if(!same)observation=TuneObservation{std::move(key),plan,measured};
                            if(measured>0) {
                                // A lane-specific timing replaces the planner's forecast.
                                const double scale=prepared && !o.adjust_enabled?o.ratio_adjust:1.;
                                observation->seconds=measured*scale;
                                if(prepared)run_plan.stage2_time_multiplier=scale;
                            }
                        }
                    } catch(const std::exception& error) {
                        if(cancel())return false;
                        if(o.round_b2 && !observation)throw;
                        std::cerr<<"eds-gw-tune: using automatic D: "<<error.what()<<'\n';
                    }
                }
                if(cancel())return false;
                if(observation) {
                    const auto& plan=observation->plan;
                    gw.d=plan.d;gw.eds_length=plan.eds_length;selected.b2=plan.actual_b2;
                    gw.eds_lanes=static_cast<int>(plan.eds_lanes);
                    if(ecm_cpu_tune::fft_identity(plan.fft_layout).empty())gw.fft_layouts.clear();
                    run_plan.d=plan.d;
                    run_plan.eds_length=plan.eds_length;
                    run_plan.eds_lanes=gw.eds_lanes;
                    run_plan.required_bytes=static_cast<uint64_t>(plan.planned_mib*1048576.);
                    run_plan.stage2_seconds=observation->seconds;
                    if(verbose)log("eds-gw-tune: D="+std::to_string(plan.d)+" L="+std::to_string(plan.eds_length)+
                                   " FFT="+std::to_string(plan.fft_length)+" lanes="+std::to_string(plan.eds_lanes)+
                                   (o.tune_runtime?" runtime":" read-only"),false);
                }
                if(o.fixed_eds_length)run_plan.eds_length=o.fixed_eds_length;
                bool had_eds_checkpoint=false;
                const std::string& ckpt_save_base=!o.checkpoint_save.empty()?o.checkpoint_save:o.save;
                if(!ckpt_save_base.empty() && !o.dry && !o.gw_selftest) {
                    gw.checkpoint_path=ckpt_save_base+".eds_r"+std::to_string(r.line)+".ckpt";
                    gw.checkpoint_seconds=600;
                    // With mid-curve checkpointing enabled, honor the first graceful stop
                    // request in queue/GUI mode so multi-hour EDS-GW curves save and exit promptly.
                    gw.stop=stopped;
                    if(const char* env_sec=std::getenv("ECM_EDS_CHECKPOINT_SECONDS"); env_sec && env_sec[0]) {
                        uint32_t sec=0;
                        const auto len=std::strlen(env_sec);
                        const auto parsed=std::from_chars(env_sec,env_sec+len,sec,10);
                        if(parsed.ec==std::errc{} && parsed.ptr==env_sec+len) gw.checkpoint_seconds=sec;
                    }
                    std::error_code ckpt_ec;
                    had_eds_checkpoint=fs::is_regular_file(fs::u8path(gw.checkpoint_path),ckpt_ec);
                    // If a matching mid-curve checkpoint exists and D is not fixed by CLI,
                    // pin gw.d to the checkpoint's D so resume can skip completed blocks.
                    if(had_eds_checkpoint && !o.d) {
                        std::ifstream in(fs::u8path(gw.checkpoint_path),std::ios::binary);
                        std::string line;
                        uint64_t ck_lo=0,ck_hi=0,ck_d=0;
                        bool hdr_ok=false;
                        while(std::getline(in,line)) {
                            if(!line.empty() && line.back()=='\r') line.pop_back();
                            if(!hdr_ok) { if(line!="ECM_EDS_S2_CKPT_V1") break; hdr_ok=true; continue; }
                            const auto eq=line.find('=');
                            if(eq==std::string::npos) continue;
                            const std::string_view k(line.data(),eq), v(line.data()+eq+1,line.size()-eq-1);
                            auto parse_u64=[](std::string_view sv,uint64_t& dst){
                                uint64_t val=0;
                                const auto res=std::from_chars(sv.data(),sv.data()+sv.size(),val,10);
                                if(res.ec==std::errc{} && res.ptr==sv.data()+sv.size()){dst=val;return true;}
                                return false;
                            };
                            if(k=="LOWER") parse_u64(v,ck_lo);
                            else if(k=="UPPER") parse_u64(v,ck_hi);
                            else if(k=="D") { parse_u64(v,ck_d); break; }
                        }
                        if(hdr_ok && ck_lo==lower && ck_hi==selected.b2 && ck_d>=6 && ck_d%4==2 && ck_d<=INT32_MAX) {
                            gw.d=ck_d;
                            gw.eds_length=0;
                            run_plan.d=ck_d;
                        }
                    }
                }
                run_plan.b2=selected.b2;
                run_plan.arithmetic_bits=gw.exponent?gw.exponent:bits;
                ecm_gw_eds_stats stats{};
                CurveProgress progress{log,r,selected.b2,bits,o.gui || stage2_log::enabled(stage2_log::batches),o.memory};
                progress.plan=run_plan;
                progress.eds_stats=&stats.eds;
                progress.transform=&stats.gw;
                progress.eds_execution=&details.eds_execution;
                progress.phases=o.gui || stage2_log::enabled(stage2_log::phases);
                progress.show_plan=show_plan;
                if(ecm_gwpoly::eds_progress_available() && (progress.show_plan || progress.phases)) {
                    gw.progress=CurveProgress::receive;
                    gw.progress_context=&progress;
                } else emit_plan(run_plan);
                const auto run_eds=[&] {
                    const auto rc=ecm_gwpoly::eds_stage2(f.v,n.v,x.v,a24.v,lower,selected.b2,gw,stats,&details.eds_execution);
                    if(rc==ECM_EDS_ERROR)throw std::runtime_error("GWNUM EDS-BGS failed; no result for current curve");
                    return rc;
                };
                const auto trial_start=std::chrono::steady_clock::now();
                ecm_eds_result rc;
                try {rc=run_eds();}
                catch(const std::exception& error) {
                    if(cancel())return false;
                    if(!observation)throw;
                    tune.reject(observation->plan);
                    observation.reset();
                    if(o.backend=="auto" && selected.b2<=ecm_gwpoly::max_b2) {
                        auto fallback=o;fallback.backend="gwpoly";
                        std::cerr<<"cpu-stage2-tune: retrying with gwpoly: "<<error.what()<<'\n';
                        return calculate(fallback,r,queued,report,json,elapsed,tune,pending,log);
                    }
                    if(selected.b2!=o.b2)throw;
                    std::cerr<<"eds-gw-tune: retrying with automatic plan: "<<error.what()<<'\n';
                    gw.d=o.d;gw.eds_length=0;gw.eds_lanes=o.eds_lanes;gw.fft_layouts.clear();
                    stats={};
                    try {rc=run_eds();}
                    catch(...) {if(cancel())return false;throw;}
                }
                if(rc==ECM_EDS_STOPPED || cancel())return false;
                if(progress.error)std::rethrow_exception(progress.error);
                if(rc==ECM_EDS_FACTOR)stage=2;
                const auto& execution=details.eds_execution;
                if(!stage && observation &&
                   (execution.lanes!=static_cast<int>(observation->plan.eds_lanes) || execution.cache!=observation->plan.eds_cache))
                    throw std::runtime_error("EDS-GW execution did not retain the admitted recurrence plan");
                if(!stage && eds_round && selected.b2!=o.b2) {
                    if(stats.eds.d!=gw.d || stats.eds.phi!=observation->plan.poly_size ||
                       stats.eds.polymult_length!=gw.eds_length)
                        throw std::runtime_error("EDS-GW execution did not retain the admitted rounded plan");
                    const auto first=std::max(stats.eds.giant_first,static_cast<int64_t>(stats.eds.phi/2+1));
                    const auto count=std::max<int64_t>(0,stats.eds.giant_last-first+1);
                    if(!count || count%(stats.eds.polymult_length-stats.eds.phi+1))
                        throw std::runtime_error("EDS-GW execution did not fill the final middle-product block");
                }
                if((o.tune_runtime || (prepared && o.adjust_enabled)) && !stage && observation && !had_eds_checkpoint) {
                    const auto& plan=observation->plan;
                    if(stats.eds.d==plan.d && stats.eds.phi==plan.poly_size &&
                       stats.eds.polymult_length==plan.eds_length && stats.gw.fft_length==plan.fft_length &&
                       stats.gw.fft_description==plan.fft_layout && stats.gw.polymult_isa==plan.isa &&
                       stats.gw.estimated_memory_mib==plan.planned_mib) {
                        observation->seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-trial_start).count();
                        pending=std::move(observation);
                    }
                }
                details.eds=stats.eds;details.d=stats.eds.d;
                details.fft_length=stats.gw.fft_length;details.fft_description=stats.gw.fft_description;
                details.polymult_isa=stats.gw.polymult_isa;details.maxerr=stats.gw.max_roundoff;
                details.init=stats.gw.init_seconds;details.main=stats.gw.main_seconds;
                details.eds_fft_count=stats.fft_count;details.checked_values=stats.gw.checked_values;
            }else if(selected.backend=="eds") {
                run_plan.b2=selected.b2;
                run_plan.arithmetic_bits=bits;
                CurveProgress progress{log,r,selected.b2,bits,o.gui || stage2_log::enabled(stage2_log::batches),o.memory};
                progress.plan=run_plan;
                progress.eds_stats=&details.eds;
                progress.phases=o.gui || stage2_log::enabled(stage2_log::phases);
                progress.show_plan=show_plan;
                const auto rc=ecm_eds_run_progress(f.v,n.v,x.v,a24.v,lower,o.b2,o.d,o.memory,
                    static_cast<unsigned>(o.threads),cancel,&details.eds,
                    progress.show_plan || progress.phases?CurveProgress::receive:nullptr,&progress);
                if(rc==ECM_EDS_STOPPED)return false;
                if(progress.error)std::rethrow_exception(progress.error);
                if(rc==ECM_EDS_ERROR)throw std::runtime_error("EDS-BGS failed; no result for current curve");
                if(rc==ECM_EDS_FACTOR)stage=2;
                details.d=details.eds.d;
            }else {
                Params params;auto p=params.p;p->sigma_is_A=1;
                mpz_mul_ui(p->sigma,a24.v,4);mpz_sub_ui(p->sigma,p->sigma,2);mpz_mod(p->sigma,p->sigma,n.v);
                mpz_set(p->x,x.v);p->B1done=static_cast<double>(r.b1);set64(p->B2,o.b2);
                if(o.b2_min)set64(p->B2min,o.b2_min);
                p->maxmem=static_cast<double>(o.memory)*1048576.0;p->use_ntt=selected.backend=="ntt";p->S=1;p->verbose=verbose?2:0;p->stop_asap=cancel;
                emit_plan(run_plan);
                if(o.gui || stage2_log::enabled(stage2_log::phases))log("stage2_memory: "+ram_sample(o.memory),false);
                const int rc=ecm_factor(f.v,n.v,static_cast<double>(r.b1),p);
                if(cancel())return false; // libecm may return NF on interruption.
                if(rc<0)throw std::runtime_error("libecm failed; no result published for current curve");
                if((rc==0 || rc==ECM_FACTOR_FOUND_STEP2) &&
                   (p->B1done!=static_cast<double>(r.b1) || mpz_cmp(p->x,x.v)))
                    throw std::runtime_error("libecm changed the completed Stage1 point");
                if(rc>0)stage=rc==ECM_FACTOR_FOUND_STEP2?2:1;
            }
        }
    }
    if(stage && (mpz_cmp_ui(f.v,1)<=0 || mpz_cmp(f.v,n.v)>=0 || !mpz_divisible_p(n.v,f.v)))throw std::runtime_error("saturated or invalid factor; no NF published");
    elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    json=result(selected,r,n.v,f.v,stage,elapsed,details,o.b2);
    report.exponent=o.exponent;report.sigma=r.sigma;report.b1=r.b1;report.b2=selected.b2;
    report.b2_min=selected.b2_min;
    report.stage=stage;report.known=o.known;report.user=o.user;report.computer=o.computer;report.aid=o.aid;
    // The public geometry fields describe a product tree. Keep the EDS
    // wheel, degree and coefficient FFT in the internal engine record.
    if(!is_eds(selected.backend)){
        report.d=details.d;report.poly_size=details.poly_size;report.stage2_fft_length=details.fft_length;
    }
    if(stage)report.factors.push_back(number(f.v));
    return true;
}

uint64_t cpu_backend_b2_limit(const Options& cpu) {
    if(is_eds(cpu.backend))return ecm_gwpoly::eds_max_b2;
    if(cpu.backend=="auto" && !ecm_gwpoly::load_error() && !ecm_gwpoly::eds_load_error())
        return ecm_gwpoly::eds_max_b2;
    const bool gw=cpu.backend=="gwpoly" || (cpu.backend=="auto" && !ecm_gwpoly::load_error());
    return gw?ecm_gwpoly::max_b2:1000000000000ull;
}

struct ForecastWork {
    double init=0, main=0;
    double total()const {return init+main;}
};

ForecastWork gw_forecast_work(uint64_t d,uint64_t p,bool split,uint64_t b1,uint64_t b2) {
    if(!d || !p)return {};
    const double levels=std::ceil(std::log2(double(p)));
    const auto giants=ecm_gwpoly::giant_range(b1,(b2+d/2)/d,d,p).size();
    return {(split?8.0:6.0)*p*levels+p*(levels+8),double(giants)*(levels+8)};
}

ForecastWork eds_forecast_work(const ecm_cpu_tune::Candidate& plan,uint64_t b1) {
    const auto d=plan.d,phi=plan.poly_size,length=plan.eds_length;
    if(!d || !phi || length<phi)return {};
    const auto range=ecm_gwpoly::eds_shift_range(b1,plan.actual_b2,d,phi);
    const auto giants=range.size();
    if(!giants)return {131.*phi,0};
    const auto block=length-phi+1,full=giants/block,tail=giants%block;
    const auto transform=[](uint64_t n){return .65*n*std::log2(double(n))/4.;};
    // A fixed spectrum prices the partial block as another prepared
    // transform. Other tails use the shorter unprepared convolution.
    const bool fixed_tail=tail && plan.eds_cache &&
        ecm_gwpoly::reuse_source_rows(phi,giants,length,plan.eds_lanes);
    const auto spectra=plan.eds_cache && full>=2?(2.*(full+fixed_tail)+1.)/3.:double(full);
    const auto waves=plan.eds_lanes?4.*plan.eds_lanes:64.;
    const auto skip=ecm_gwpoly::eds_table_skip(phi,plan.eds_lanes,range.first==phi/2+1);
    const auto terms=giants+2.*phi-skip;
    const auto copied=ecm_gwpoly::eds_table_copies(phi,skip,plan.eds_cache);
    const auto sequence=13.*terms+16.*std::ceil((terms-1)/waves)+(skip?4.*(phi-1-copied):0.);
    return {131.*phi,sequence+(full+(tail!=0))*(3.*phi+2500.)+
            spectra*transform(length)+(tail && !fixed_tail?transform(phi+tail-1):0.)};
}

struct CurveSchedule {
    uint64_t curve_workers=1;
    uint64_t threads_per_curve=1;
    uint64_t memory_per_curve=0;
    std::string backend;
    std::optional<ecm_cpu_tune::Candidate> slot_plan;
    std::string reason;
    uint64_t wave_limit=0; // Non-zero limits one wave for topology exploration.
};

CurveSchedule choose_curve_schedule(const Options& o,const s2prod::Record& record,uint64_t remaining,
                                    const std::optional<TuneObservation>& prepared,int (*cancel)(),
                                    TunePlans& tune) {
    CurveSchedule serial{1,o.threads,o.memory,o.backend,std::nullopt,"serial"};
    if(o.threads<2) { serial.reason="threads_lt_2"; return serial; }
    if(remaining<2) { serial.reason="single_curve_remaining"; return serial; }
    if(o.curve_workers==1) { serial.reason="explicit_1"; return serial; }
    if(o.dry) { serial.reason="dry_run"; return serial; }
    if(o.gw_check) { serial.reason="gw_check"; return serial; }
    if(o.gw_selftest) { serial.reason="gw_selftest"; return serial; }
    if(o.explicit_tune_cli && o.tune_runtime) { serial.reason="explicit_tune_runtime"; return serial; }
    if(o.backend=="eds" || o.backend=="ntt" || o.backend=="plain") {
        serial.reason="backend_no_curve_pool";
        return serial;
    }
    if(ecm_gwpoly::load_error()) { serial.reason="no_gwnum"; return serial; }

    Integer n;
    mpz_set_str(n.v,record.n.c_str(),16);
    SavedCurve row{record.n,record.x,record.sigma,record.b1,record.index,record.factor};
    const auto lower=o.b2_min?o.b2_min:record.b1;

    std::string target_backend;
    if(prepared) {
        target_backend=prepared->plan.backend==ecm_cpu_tune::Backend::eds_gw?"eds-gw":"gwpoly";
    } else if(o.backend=="eds-gw" || o.backend=="gwpoly") {
        target_backend=o.backend;
    } else if(o.backend=="auto") {
        target_backend="gwpoly";
        if(!record.factor) {
            try {
                if(const auto choice=choose_cpu_backend(o,row,n.v,lower,cancel,tune)) {
                    if(choice->plan.backend==ecm_cpu_tune::Backend::eds_gw)target_backend="eds-gw";
                }
            } catch(const std::exception&) {
                if(cancel()) { serial.reason="cancelled"; return serial; }
            }
        }
    } else {
        serial.reason="unsupported_backend";
        return serial;
    }
    serial.backend=target_backend;
    if(target_backend=="eds-gw" && !ecm_gwpoly::eds_lane_plans_available()) {
        serial.reason="no_eds_lane_plans";
        return serial;
    }
    if(target_backend=="gwpoly" && ecm_gwpoly::stage2_abi()<4) {
        serial.reason="old_gwpoly_abi";
        return serial;
    }

    const auto probe_plans=[&](uint64_t threads,uint64_t memory_mib,uint64_t bound,bool round_b2)
        -> std::vector<ecm_cpu_tune::Candidate> {
        Options sub=o;
        sub.backend=target_backend;
        sub.threads=threads;
        sub.memory=memory_mib;
        sub.b2=bound;
        sub.round_b2=round_b2;
        // Request enough candidates so eds-gw can emit its cached_challenger
        // (eds_cache=1) and gwpoly can compare full vs segmented F-tree layouts.
        const unsigned limit=target_backend=="eds-gw"
            ? std::max<unsigned>(3u,o.tune_candidate_limit)
            : std::max<unsigned>(2u,o.tune_candidate_limit);
        sub.tune_candidate_limit=limit;
        auto gw=arithmetic_options(sub,cancel);
        gw.tune_candidate_limit=limit;
        TunePlans local_probe;
        try {
            if(target_backend=="eds-gw") {
                const auto round_cap=round_b2?sub.round_limit:0;
                return local_probe.get_eds(row,n.v,lower,bound,gw,round_cap);
            }
            return local_probe.get(row,n.v,bound,gw,sub);
        } catch(const std::exception&) {
            if(cancel())return {};
        }
        return {};
    };

    const auto pick_best_plan=[&](const std::vector<ecm_cpu_tune::Candidate>& plans,bool prefer_cache,
                                  unsigned cw_for_tune) -> std::optional<ecm_cpu_tune::Candidate> {
        if(plans.empty())return std::nullopt;
        if(profile_available(o)) {
            try {
                const auto key=tune_key(o,n.v,lower,plans.front().actual_b2,cw_for_tune);
                if(const auto idx=ecm_cpu_tune::select(o.tune_profile,key,plans,o.tune_policy,o.tune_runtime))
                    return plans[*idx];
            } catch(const std::exception&) {}
        }
        if(target_backend=="eds-gw") {
            auto best_it=plans.end();
            double best_score=std::numeric_limits<double>::infinity();
            auto consider=[&](bool require_cache) {
                for(auto it=plans.begin();it!=plans.end();++it) {
                    if(require_cache && !it->eds_cache)continue;
                    const double w=eds_forecast_work(*it,lower).total();
                    if(w>0 && w<best_score) { best_score=w; best_it=it; }
                }
            };
            if(prefer_cache)consider(true);
            if(best_it==plans.end())consider(false);
            return best_it!=plans.end()?*best_it:plans.front();
        }
        auto best_it=plans.end();
        double best_score=std::numeric_limits<double>::infinity();
        for(auto it=plans.begin();it!=plans.end();++it) {
            const double w=gw_forecast_work(it->d,it->poly_size,it->f_tree_splits!=0,lower,it->actual_b2).total();
            if(w>0 && w<best_score) { best_score=w; best_it=it; }
        }
        return best_it!=plans.end()?*best_it:plans.front();
    };

    const auto probe_plan=[&](uint64_t threads,uint64_t memory_mib,uint64_t bound,bool round_b2,
                              bool prefer_cache,unsigned cw_for_tune=1)
        -> std::optional<ecm_cpu_tune::Candidate> {
        return pick_best_plan(probe_plans(threads,memory_mib,bound,round_b2),prefer_cache,cw_for_tune);
    };

    const uint64_t bound=prepared?prepared->plan.actual_b2:o.b2;
    const bool round_b2=prepared?false:o.round_b2;

    if(o.curve_workers>=2) {
        const uint64_t C=std::min<uint64_t>({o.curve_workers,o.threads,remaining});
        const uint64_t t_c=std::max<uint64_t>(1,o.threads/C);
        const uint64_t m_c=std::max<uint64_t>(1,o.memory/C);
        auto cand=probe_plan(t_c,m_c,bound,round_b2,prepared?prepared->plan.eds_cache!=0:true,
                             static_cast<unsigned>(C));
        return {C,t_c,m_c,target_backend,std::move(cand),"explicit_workers",0};
    }

    // Automatic budget-aware split: compare split-budget preflight plans against
    // the full-budget 1xT baseline, and when runtime tuning is enabled allow
    // multi-curve waves to measure and continuously update the fastest topology.
    std::optional<ecm_cpu_tune::Candidate> base_plan;
    if(prepared)base_plan=prepared->plan;
    else base_plan=probe_plan(o.threads,o.memory,bound,round_b2,true,1);
    if(!base_plan) {
        serial.reason="no_base_plan";
        return serial;
    }

    const double base_work=target_backend=="eds-gw"
        ? eds_forecast_work(*base_plan,lower).total()
        : gw_forecast_work(base_plan->d,base_plan->poly_size,base_plan->f_tree_splits!=0,lower,base_plan->actual_b2).total();

    struct AdmittedTopo {
        uint64_t C=1, t_c=1, m_c=0;
        ecm_cpu_tune::Candidate plan;
        std::string static_reason;
    };
    std::vector<AdmittedTopo> admitted;
    const uint64_t max_c=std::min<uint64_t>(o.threads,remaining);
    uint64_t diag_best_c=0;
    double diag_best_ratio=std::numeric_limits<double>::infinity();
    bool diag_lost_feature=false;
    for(uint64_t C=max_c;C>=2;--C) {
        const uint64_t t_c=o.threads/C;
        if(!t_c)continue;
        // Require full core utilization (C divides T), except for a single-wave
        // tail batch (C == remaining < T) where one wave still uses >= 75% cores.
        const bool divides_threads=(o.threads%C)==0;
        const bool single_wave_tail=(C==remaining && C<o.threads && C*t_c*4>=o.threads*3);
        if(!divides_threads && !single_wave_tail)continue;
        const uint64_t m_c=o.memory/C;
        if(!m_c)continue;
        const bool prefer_cache=target_backend=="eds-gw" && base_plan->eds_cache!=0;
        const auto cand=probe_plan(t_c,m_c,bound,round_b2,prefer_cache,static_cast<unsigned>(C));
        if(!cand)continue;
        if(target_backend=="eds-gw") {
            const bool exact=cand->d==base_plan->d && cand->eds_length==base_plan->eds_length &&
                             cand->eds_cache==base_plan->eds_cache;
            const bool lost_cache=base_plan->eds_cache && !cand->eds_cache;
            const double cand_work=eds_forecast_work(*cand,lower).total();
            const double ratio=(base_work>0 && cand_work>0)?(cand_work/base_work):99.0;
            const double limit_ratio=lost_cache?(C>=4?1.12:1.06):(C>=4?1.25:1.18);
            if(exact || (base_work>0 && cand_work>0 && ratio<=limit_ratio)) {
                admitted.push_back({C,t_c,m_c,*cand,exact?"auto_exact":"auto_work_ok"});
                continue;
            }
            if(ratio<diag_best_ratio) {
                diag_best_ratio=ratio; diag_best_c=C; diag_lost_feature=lost_cache;
            }
        } else {
            const bool exact=cand->d==base_plan->d && cand->poly_size==base_plan->poly_size &&
                             cand->f_tree_splits==base_plan->f_tree_splits;
            const bool lost_full_tree=(base_plan->f_tree_splits==0 && cand->f_tree_splits!=0);
            const double cand_work=gw_forecast_work(cand->d,cand->poly_size,cand->f_tree_splits!=0,lower,cand->actual_b2).total();
            const double ratio=(base_work>0 && cand_work>0)?(cand_work/base_work):99.0;
            const double limit_ratio=lost_full_tree?(C>=4?1.10:1.04):(C>=4?1.20:1.12);
            if(exact || (base_work>0 && cand_work>0 && ratio<=limit_ratio)) {
                admitted.push_back({C,t_c,m_c,*cand,exact?"auto_exact":"auto_work_ok"});
                continue;
            }
            if(ratio<diag_best_ratio) {
                diag_best_ratio=ratio; diag_best_c=C; diag_lost_feature=lost_full_tree;
            }
        }
    }
    if(!admitted.empty()) {
        // Always include the 1xT baseline as a topology contender when measuring.
        admitted.push_back({1,o.threads,o.memory,*base_plan,"auto_serial_baseline"});
        if(profile_available(o)) {
            const auto target_b2=base_plan->actual_b2;
            const auto key=tune_key(o,n.v,lower,target_b2,1);
            std::vector<ecm_cpu_tune::TopologyQuery> queries;
            queries.reserve(admitted.size());
            for(const auto& topo:admitted) {
                queries.push_back({static_cast<unsigned>(topo.C),topo.plan,static_cast<double>(topo.m_c)});
            }
            std::vector<ecm_cpu_tune::TopologyTiming> measured;
            try {
                measured=ecm_cpu_tune::query_topologies(o.tune_profile,key,queries,
                                                        o.tune_policy.repeat_min,o.tune_runtime);
            } catch(const std::exception&) {}

            const auto find_timing=[&](uint64_t cw) -> const ecm_cpu_tune::TopologyTiming* {
                for(const auto& item:measured)
                    if(item.curve_workers==cw)return &item;
                return nullptr;
            };

            const AdmittedTopo* fastest=nullptr;
            double fastest_sec=std::numeric_limits<double>::infinity();
            const AdmittedTopo* unvisited_topo=nullptr;
            uint64_t fewest_any=o.tune_policy.repeat_min;
            const AdmittedTopo* under_sampled_plan=nullptr;
            uint64_t fewest_exact=o.tune_policy.repeat_min;

            for(const auto& topo:admitted) {
                const auto* t=find_timing(topo.C);
                const uint64_t reps=t?t->repeats:0;
                const uint64_t any_reps=t?t->any_repeats:0;
                if(o.tune_runtime && remaining>=topo.C) {
                    if(any_reps<fewest_any) {
                        fewest_any=any_reps;
                        unvisited_topo=&topo;
                    }
                    if(reps<fewest_exact) {
                        fewest_exact=reps;
                        under_sampled_plan=&topo;
                    }
                }
                if(reps>=o.tune_policy.repeat_min && t && t->best_seconds>0 && t->best_seconds<fastest_sec) {
                    fastest_sec=t->best_seconds;
                    fastest=&topo;
                }
            }
            if(const auto* explore_topo=unvisited_topo?unvisited_topo:under_sampled_plan) {
                return {explore_topo->C,explore_topo->t_c,explore_topo->m_c,target_backend,
                        explore_topo->plan,"auto_tune_explore",explore_topo->C};
            }
            if(fastest) {
                if(o.tune_runtime) {
                    const AdmittedTopo* close_trial=nullptr;
                    uint64_t close_fewest=o.tune_policy.repeat_max;
                    for(const auto& topo:admitted) {
                        if(topo.C==fastest->C || remaining<topo.C)continue;
                        const auto* t=find_timing(topo.C);
                        if(!t || !o.tune_policy.close(fastest_sec,t->best_seconds))continue;
                        if(t->repeats<close_fewest) {
                            close_fewest=t->repeats;
                            close_trial=&topo;
                        }
                    }
                    const auto* fast_t=find_timing(fastest->C);
                    if(close_trial && fast_t && fast_t->repeats<o.tune_policy.repeat_max &&
                       fast_t->repeats<=close_fewest && remaining>=fastest->C) {
                        return {fastest->C,fastest->t_c,fastest->m_c,target_backend,
                                fastest->plan,"auto_tune_close",fastest->C};
                    }
                    if(close_trial) {
                        return {close_trial->C,close_trial->t_c,close_trial->m_c,target_backend,
                                close_trial->plan,"auto_tune_close",close_trial->C};
                    }
                }
                return {fastest->C,fastest->t_c,fastest->m_c,target_backend,
                        fastest->plan,"auto_measured_best",0};
            }
        }
        // No measured topology winner yet (or tuning disabled): pick highest admitted C.
        const auto& top=admitted.front();
        return {top.C,top.t_c,top.m_c,target_backend,top.plan,top.static_reason,0};
    }
    if(diag_best_c) {
        char buf[160];
        std::snprintf(buf,sizeof(buf),"split_work_exceeded(best_C=%llu,ratio=%.2f%s)",
                      static_cast<unsigned long long>(diag_best_c),diag_best_ratio,
                      diag_lost_feature?(target_backend=="eds-gw"?",lost_cache":",lost_full_tree"):"");
        serial.reason=buf;
    } else {
        serial.reason="no_admitted_split_plan";
    }
    return serial;
}

uint64_t resolve_queue_b2(const Options&,s2prod::Options&,const s2prod::Record&,
    ecm_stage2::preplan::CpuAutoBounds,std::optional<TuneObservation>&,const ecm_stage2::LaunchConfig&,
    const fs::path& stage1_profile,const s2prod::QueueReport&,AutoB2Feedback&,uint64_t current_request=0,
    bool can_sample=false);
const char* cpu_backend_name(ecm_cpu_tune::Backend);

int run_tasks(const Options &cpu,const ecm_stage2::LaunchConfig& launch) {
    const auto& lines=launch.lines;
    s2prod::Options o;
    const bool queued=cpu.save.empty();
    o.worker=cpu.worker;o.worktodo=cpu.worktodo;o.b2=cpu.b2;o.d=cpu.d;
    o.b2_min=cpu.b2_min;
    o.save=cpu.save;o.skip=cpu.skip;o.curves=cpu.count==UINT64_MAX?0:cpu.count;
    o.results=cpu.explicit_results||!queued?cpu.results:"";o.submission=cpu.submission;o.log=cpu.log;
    o.tune_profile=cpu.tune_profile.u8string();
    if(cpu.explicit_submission)o.portable_cli.insert("--submission");
    o.submission_exponent=cpu.exponent;o.submission_known=cpu.known;o.submission_aid=cpu.aid;
    o.dry=cpu.dry;o.once=cpu.once;o.gui_events=cpu.gui;o.parallel=s2prod::ParallelMode::serial;
    o.dispatch_row=cpu.dispatch_row;
    const auto settings=ecm_config::read_stage2(ecm_config::cli_entries(lines,cpu.worker,true));
    EcmQueueConfig cfg;
    std::vector<const char*> inherited={"finished"};
    if(settings.save_dir.empty())inherited.push_back("tmp_dir");
    ecm_queue_config_project(lines,cpu.ini,cpu.worker,cfg,inherited);
    const bool shared=ecm_config::toml_document_version(lines)>=3;
    const auto paths=s2prod::task_paths(o,s2prod::fs::current_path(),cpu.ini,settings,cfg,shared);
    check_tune_path(cpu,{paths.worktodo,paths.finished,paths.results,paths.log,paths.legacy_progress,
                        fs::u8path(paths.worktodo.u8string()+".owner.lock"),
                        fs::u8path(paths.worktodo.u8string()+".gui-control.lock"),
                        // Reserve the old marker path against tune-file writes during upgrades.
                        fs::u8path(paths.worktodo.u8string()+".worker"+std::to_string(cpu.worker)+".stage2.lock")});
    TunePlans tune;
    if(cpu.stop_handle && !s2prod::set_inherited_stop(cpu.stop_handle))
        throw std::runtime_error("invalid inherited Stage2 stop event");
    if(!queued || stage2_log::enabled(stage2_log::curve))std::cout<<"CPU Edwards Stage2 backend="<<cpu.backend<<" threads="<<cpu.threads
             <<" memory_mib="<<cpu.memory<<" libecm="<<ecm_version()<<std::endl;
    s2prod::TaskEngine engine;
    engine.name="CPU Stage2";
    engine.input_max_bits=0;
    engine.edwards_preparation=s2prod::EdwardsPreparation::ValidateOnly;
    engine.direct_comparison=is_eds(cpu.backend) && !queued;
    engine.validate=[&](const s2prod::Record &r,uint64_t b2) {
        if(!r.edwards)throw std::runtime_error("CPU Stage2 requires Edwards saves; set hardware = \"gpu\" for Montgomery");
        if(b2>cpu_backend_b2_limit(cpu))
            throw std::runtime_error("requested B2 exceeds the CPU backend limit");
        if(!queued)validate_target(cpu,{r.n,r.x,r.sigma,r.b1,r.index,r.factor});
    };
    if (settings.handoff_mode_pm1 == "ecm-elf") {
        const auto ini_dir = launch.path.parent_path();
        const auto sync_dir = cfg.p95_sync_dir.empty() ? fs::path{} : s2prod::absolute_from(ini_dir, cfg.p95_sync_dir);
        engine.run_pm1 = [&, ini_dir, sync_dir](const std::string& task_line, const s2prod::TaskPaths& tp,
                                                int worker_id, const s2prod::QueueReport& report) -> int {
            ecm_pm1_stage2::QueueTaskRequest req;
            req.raw_line = task_line;
            req.ini_dir = ini_dir;
            req.saves_dir = tp.tmp;
            req.sync_dir = sync_dir;
            req.worktodo = tp.worktodo;
            req.finished = tp.finished;
            req.submission = fs::u8path(cpu.submission);
            req.worker = worker_id;
            req.threads = static_cast<unsigned>(cpu.threads);
            req.memory_mib = cpu.memory;
            req.b2_ratio = settings.b2_ratio;
            req.checkpoint_seconds = cpu.pm1_ckpt_seconds;
            req.prp_cf_auto = settings.prp_cf_auto;
            req.dry_run = cpu.dry;
            req.user = cpu.user;
            req.computer = cpu.computer;
            req.fft_layouts = cpu.fft_layouts;
            req.stop = stopped;
            req.report = report;
            return static_cast<int>(ecm_pm1_stage2::run_pm1_queue_task(req));
        };
    }
    std::optional<TuneObservation> auto_plan;
    AutoB2Feedback auto_feedback;
    std::optional<std::tuple<std::string,uint64_t,uint64_t,uint64_t>> auto_scope;
    auto auto_options=cpu;
    std::map<ecm_cpu_tune::Backend,ecm_stage2::Stage2TimeAdjustment> time_adjustments;
    uint64_t auto_request=0,auto_limit=0;
    const auto stage1_profile=settings.stage1_tune_file.empty()?cpu.tune_profile:
        s2prod::absolute_from(launch.path.parent_path(),settings.stage1_tune_file);
    if(queued)engine.resolve_b2=[&](s2prod::Options& task,const s2prod::Record& record,const s2prod::QueueReport& report) {
        // A handoff or queue retry can revisit this geometry after publishing a result.
        const auto scope=std::tie(record.n,record.b1,task.b2_min,task.submission_exponent);
        if(!auto_scope || *auto_scope!=scope) {
            time_adjustments.clear();
            auto_options.learned_time_ratios.clear();
            auto_scope.reset();
            auto_plan.reset();
            auto_feedback={};
            auto_request=resolve_queue_b2(auto_options,task,record,
                {settings.auto_min,settings.auto_max},auto_plan,launch,stage1_profile,report,auto_feedback);
            if(!auto_request)return uint64_t{0};
            auto_scope=scope;
            auto_limit=task.auto_max;
        }
        task.auto_max=auto_limit;
        if(auto_plan)task.d=auto_plan->plan.d;
        return auto_request;
    };
    engine.run=[&](const s2prod::CurveQueue &queue,s2prod::Options &task,uint64_t b2,uint64_t) {
        check_tune_path(cpu,{queue.save,queue.progress,queue.results,queue.log});
        auto selected=cpu;
        selected.save=queue.save.string();selected.b2=b2;selected.b2_min=task.b2_min;selected.exponent=task.submission_exponent;
        if(task.auto_max)selected.round_limit=task.auto_max;
        const bool automatic=task.auto_max!=0;
        selected.known=task.submission_known;selected.aid=task.submission_aid;
        const bool events=task.gui_events || stage2_log::enabled(stage2_log::curve);
        auto &state=queue.state;
        const auto completed_count=[&] {
            return state.done+std::count_if(state.reserved.begin(),state.reserved.end(),
                [](const auto &entry){return entry.completed;});
        };
        const auto run_serial_one=[&](uint64_t position,std::optional<TuneObservation> prepared,uint64_t curve_b2) -> bool {
            const auto &record=queue.plan[position];
            (void)s2prod::saved_record_line(queue.save, record.offset, record.index, record.hash);
            auto curve_opt=selected;
            curve_opt.b2=curve_b2;
            curve_opt.checkpoint_save=queue.save.u8string();
            const auto ordinal=std::to_string(queue.ordinal(position))+"/"+std::to_string(queue.task_total);
            const auto identity=" record="+std::to_string(record.index)+" sigma="+std::to_string(record.sigma);
            if(events)queue.report("curve_start: "+ordinal+identity+" B1="+std::to_string(record.b1)+
                " curve_model=ed completed="+std::to_string(queue.restored+completed_count()),false);
            Integer n;
            mpz_set_str(n.v,record.n.c_str(),16);
            SavedCurve row{record.n,record.x,record.sigma,record.b1,record.index,record.factor};
            std::string json;ecm_results::Submission report;double elapsed=0;
            std::optional<TuneObservation> pending;
            if(!calculate(curve_opt,row,queued,report,json,elapsed,tune,pending,queue.report,prepared))return false;
            const auto outcome=engine.direct_comparison ? std::string{} :
                s2prod::checkpoint_outcome(record,report.b2,ecm_results::submission_json(report,n.v),report.b2_min);
            if(!engine.direct_comparison) {
                const auto rel=position-state.done;
                while(state.reserved.size()<=rel)state.reserved.push_back({state.done+state.reserved.size()});
            }
            queue.commit(position,outcome);
            ++queue.completed;
            if(!queue.results.empty())try {
                ecm_results::append_text_record(queue.results,json);
            } catch(const std::exception &e) {
                queue.report("WARNING: optional CPU Stage2 JSONL write failed: "+std::string(e.what()),true);
            }
            if(curve_opt.tune_runtime)persist_tune(curve_opt,pending);
            if(automatic && curve_opt.adjust_enabled && pending && pending->raw_forecast>0) {
                const auto& plan=pending->plan;
                const auto key=std::to_string(plan.actual_b2)+"/"+std::to_string(plan.d)+"/"+
                    std::to_string(plan.poly_size)+"/"+std::to_string(plan.f_tree_splits)+"/"+
                    std::to_string(plan.eds_length)+"/"+std::to_string(plan.eds_lanes)+"/"+
                    std::to_string(plan.eds_cache)+"/"+plan.fft_layout;
                auto& adjustment=time_adjustments[plan.backend];
                if(adjustment.observe(key,pending->seconds,pending->raw_forecast,
                                     curve_opt.tune_policy.repeat_min,curve_opt.tune_error)) {
                    auto_options.learned_time_ratios[plan.backend]=adjustment.multiplier();
                    // The multiplier can update the estimate of the admitted plan in place.
                    if(auto_plan && auto_plan->raw_forecast>0 && auto_plan->plan.backend==plan.backend) {
                        auto_plan->adjustment=adjustment.multiplier();
                        auto_plan->seconds=auto_plan->raw_forecast*auto_plan->adjustment;
                    }
                    queue.report("stage2_time_adjust: backend="+std::string(cpu_backend_name(plan.backend))+
                                 " adjustment_ratio="+std::to_string(adjustment.multiplier()),false);
                    s2prod::persist_time_adjustment(paths.ini,cpu.worker,adjustment.multiplier(),queue.report);
                }
            }
            if(!queued)std::cout<<"completed save-line="<<row.line<<" sigma="<<row.sigma
                <<" status="<<(report.stage?"F":"NF")<<" seconds="<<elapsed<<std::endl;
            if(events)queue.report("stage2_result:"+identity+" B1="+std::to_string(record.b1)+" curve_model=ed seconds="+
                std::to_string(elapsed)+" "+json,false);
            if(events)queue.report("curve_done: "+ordinal+identity+" completed="+std::to_string(queue.restored+completed_count())+
                " wall="+std::to_string(elapsed)+" active="+std::to_string(elapsed),false);
            return true;
        };

        std::string last_schedule_note;
        uint64_t reported_queue_workers=1, reported_queue_tc=0, reported_queue_mc=0;
        const auto report_queue_mode=[&](uint64_t cw,uint64_t tc,uint64_t mc) {
            if(!events)return;
            if(cw<=1 && reported_queue_workers<=1)return;
            if(cw==reported_queue_workers && tc==reported_queue_tc && mc==reported_queue_mc)return;
            reported_queue_workers=cw;
            reported_queue_tc=tc;
            reported_queue_mc=mc;
            queue.report("stage2_queue: workers="+std::to_string(cw)+
                " threads_per_curve="+std::to_string(tc)+
                " memory_mib_per_curve="+std::to_string(mc)+
                " completed="+std::to_string(queue.restored+completed_count()),false);
        };
        const auto report_schedule=[&](const std::string& backend_name,uint64_t cw,uint64_t tc,uint64_t mc,
                                       const std::string& reason) {
            if(selected.threads<2)return;
            if(!events && queued)return;
            const std::string note="stage2_curve_schedule: backend="+backend_name+
                " mode="+std::to_string(cw)+"x"+std::to_string(tc)+"T"+
                " memory_mib_per_curve="+std::to_string(mc)+
                " reason="+reason;
            if(note==last_schedule_note)return;
            last_schedule_note=note;
            queue.report(note,false);
        };

        while(state.done<queue.plan.size()) {
            if(stopped() || (queue.cancelled && queue.cancelled()))return false;
            const auto position=state.done;
            const auto &record=queue.plan[position];
            std::optional<TuneObservation> prepared;
            bool trial_active=false;
            if(automatic && auto_plan && auto_plan->key) {
                const bool can_sample=selected.tune_runtime && queue.plan.size()-position>1;
                auto_request=resolve_queue_b2(auto_options,task,record,{settings.auto_min,settings.auto_max},
                    auto_plan,launch,stage1_profile,queue.report,auto_feedback,auto_request,can_sample);
                if(!auto_request)return false;
                selected.b2=auto_request;
                prepared=auto_plan;
                if(auto_feedback.trial) {
                    selected.b2=auto_feedback.trial->plan.actual_b2;
                    prepared=std::move(auto_feedback.trial);
                    auto_feedback.trial.reset();
                    trial_active=true;
                }
                task.d=auto_plan->plan.d;
            } else if(automatic) {
                prepared=auto_plan;
            }

            // Drain any recovered in-flight reservation or single Auto-B2 trial serially.
            if(!state.reserved.empty() || trial_active) {
                report_schedule(prepared?cpu_backend_name(prepared->plan.backend):selected.backend,
                                1,selected.threads,selected.memory,
                                trial_active?"auto_b2_trial":"reserved_recovery");
                report_queue_mode(1,selected.threads,selected.memory);
                uint64_t next_pos=position;
                while(next_pos<queue.plan.size() && next_pos-state.done<state.reserved.size() &&
                      state.reserved[next_pos-state.done].completed)++next_pos;
                if(next_pos>=queue.plan.size())break;
                if(!run_serial_one(next_pos,std::move(prepared),selected.b2))return false;
                continue;
            }

            // Group consecutive records sharing (N, B1) so a single preflight schedule applies cleanly.
            size_t batch_end=static_cast<size_t>(position)+1;
            while(batch_end<queue.plan.size() &&
                  queue.plan[batch_end].n==record.n && queue.plan[batch_end].b1==record.b1)
                ++batch_end;
            const uint64_t batch_remaining=batch_end-position;

            const auto cancel_fn=queued?abort_queue_curve:stopped;
            const auto schedule=choose_curve_schedule(selected,record,batch_remaining,prepared,cancel_fn,tune);
            report_schedule(schedule.backend,schedule.curve_workers,schedule.threads_per_curve,
                            schedule.memory_per_curve,schedule.reason);
            if(schedule.curve_workers<=1) {
                report_queue_mode(1,selected.threads,selected.memory);
                if(!run_serial_one(position,std::move(prepared),selected.b2))return false;
                continue;
            }

            // Run batch [position, wave_end) concurrently across schedule.curve_workers slots.
            const uint64_t workers=schedule.curve_workers;
            const uint64_t t_c=schedule.threads_per_curve;
            const uint64_t m_c=schedule.memory_per_curve;
            const size_t wave_end=schedule.wave_limit
                ? std::min<size_t>(batch_end, static_cast<size_t>(position + schedule.wave_limit))
                : batch_end;
            const bool full_load_wave=(wave_end - static_cast<size_t>(position)) >= workers;
            const bool record_concurrent_tune=full_load_wave && selected.tune_runtime &&
                profile_available(selected) && schedule.slot_plan.has_value();
            Integer wave_modulus;
            if(record_concurrent_tune) mpz_set_str(wave_modulus.v, record.n.c_str(), 16);
            const uint64_t wave_lower=selected.b2_min?selected.b2_min:record.b1;
            std::vector<unsigned> pool_cpus;
            if(selected.thread_layout && !selected.thread_layout->logical_cpus.empty())
                pool_cpus=ecm_config::affinity_indices(selected.thread_layout->logical_cpus);

            if(!queued || stage2_log::enabled(stage2_log::curve)) {
                std::ostringstream banner;
                banner<<"selected="<<schedule.backend<<" "<<ecm_gwpoly::identity()
                      <<" GWNUM="<<ecm_gwpoly::version()<<" CPU="<<ecm_gwpoly::cpu()
                      <<" curve_workers="<<workers<<" threads_per_curve="<<t_c
                      <<" memory_mib_per_curve="<<m_c<<'\n';
                std::cout<<banner.str()<<std::flush;
            }
            report_queue_mode(workers,t_c,m_c);

            std::optional<TuneObservation> slot_prepared;
            if(schedule.slot_plan) {
                TuneObservation obs;
                obs.plan=*schedule.slot_plan;
                obs.fixed_plan=true;
                if(prepared) {
                    obs.stage1_seconds=prepared->stage1_seconds;
                    obs.adjustment=prepared->adjustment;
                }
                slot_prepared=std::move(obs);
            }

            struct AbortReset {
                ~AbortReset(){g_parallel_abort.store(false,std::memory_order_relaxed);}
            } abort_reset;
            g_parallel_abort.store(false,std::memory_order_relaxed);

            struct CompletedDirect {
                SavedCurve row;
                ecm_results::Submission report;
                std::string json;
                double elapsed=0;
            };

            std::mutex coord_mutex, io_mutex;
            std::condition_variable coord_cv;
            uint64_t next_pos=position;
            const uint64_t max_window=workers*2;
            std::map<uint64_t,CompletedDirect> direct_buffer;
            std::exception_ptr fatal_error;
            bool interrupted=false;

            const auto safe_report=[&](const std::string& line,bool is_err) {
                std::lock_guard<std::mutex> lock(io_mutex);
                queue.report(line,is_err);
            };

            auto worker_fn=[&](uint64_t slot_idx) {
                std::vector<unsigned> slot_cpus;
                if(pool_cpus.size()>=(slot_idx+1)*t_c) {
                    slot_cpus.assign(pool_cpus.begin()+static_cast<std::ptrdiff_t>(slot_idx*t_c),
                                     pool_cpus.begin()+static_cast<std::ptrdiff_t>((slot_idx+1)*t_c));
                }
                ScopedThreadAffinity affinity_guard(slot_cpus);
                Options slot_opt=selected;
                slot_opt.backend=schedule.backend;
                slot_opt.threads=t_c;
                slot_opt.memory=m_c;
                slot_opt.checkpoint_save=queue.save.u8string();
                slot_opt.tune_runtime=false;
                slot_opt.quiet_banner=true;
                if(prepared) {
                    slot_opt.b2=prepared->plan.actual_b2;
                    slot_opt.round_b2=false;
                }
                if(!slot_cpus.empty())slot_opt.thread_layout=build_slot_layout(slot_cpus);
                ScopedThreadPolymult pm_guard(slot_opt.polymult);
                struct ScopedEdsCacheGuard {
                    ~ScopedEdsCacheGuard() { ecm_gwpoly::eds_clear_thread_cache(); }
                } eds_cache_guard;
                TunePlans local_tune;

                for(;;) {
                    uint64_t pos=0;
                    s2prod::Record rec;
                    {
                        std::unique_lock<std::mutex> lock(coord_mutex);
                        coord_cv.wait(lock,[&] {
                            if(fatal_error || interrupted || stopped() || next_pos>=wave_end)return true;
                            if(engine.direct_comparison)return true;
                            return next_pos-state.done<max_window;
                        });
                        if(fatal_error || interrupted || stopped() || next_pos>=wave_end)return;
                        if(queue.cancelled && queue.cancelled()) {
                            interrupted=true;
                            coord_cv.notify_all();
                            return;
                        }
                        pos=next_pos++;
                        rec=queue.plan[pos];
                        try {
                            (void)s2prod::saved_record_line(queue.save,rec.offset,rec.index,rec.hash);
                        } catch(...) {
                            fatal_error=std::current_exception();
                            g_parallel_abort.store(true,std::memory_order_relaxed);
                            coord_cv.notify_all();
                            return;
                        }
                        if(!engine.direct_comparison) {
                            const auto rel=pos-state.done;
                            while(state.reserved.size()<=rel)state.reserved.push_back({state.done+state.reserved.size()});
                        }
                        if(events) {
                            const auto ordinal=std::to_string(queue.ordinal(pos))+"/"+std::to_string(queue.task_total);
                            const auto identity=" record="+std::to_string(rec.index)+" sigma="+std::to_string(rec.sigma);
                            safe_report("curve_start: "+ordinal+identity+" B1="+std::to_string(rec.b1)+
                                " curve_model=ed completed="+std::to_string(queue.restored+completed_count()),false);
                        }
                    }

                    const auto curve_prefix="[curve "+std::to_string(queue.ordinal(pos))+"] ";
                    const s2prod::QueueReport slot_log=[&](const std::string& line,bool is_err) {
                        if(events && line.rfind("[curve ",0)!=0 &&
                           (line.rfind("stage2_phase:",0)==0 || line.rfind("stage2_real:",0)==0 ||
                            line.rfind("stage2_execution_plan:",0)==0 || line.rfind("stage2_execution_memory:",0)==0 ||
                            line.rfind("stage2_execution_estimate:",0)==0 || line.rfind("stage2_modulus:",0)==0 ||
                            line.rfind("stage2_full_wall:",0)==0 || line.rfind("batched_progress:",0)==0 ||
                            line.rfind("stage2_memory:",0)==0)) {
                            safe_report(curve_prefix+line,is_err);
                        } else {
                            safe_report(line,is_err);
                        }
                    };

                    SavedCurve row{rec.n,rec.x,rec.sigma,rec.b1,rec.index,rec.factor};
                    std::string json;
                    ecm_results::Submission report;
                    double elapsed=0;
                    std::optional<TuneObservation> pending;
                    bool ok=false;
                    try {
                        ok=calculate(slot_opt,row,queued,report,json,elapsed,local_tune,pending,slot_log,slot_prepared);
                    } catch(...) {
                        std::lock_guard<std::mutex> lock(coord_mutex);
                        if(!fatal_error)fatal_error=std::current_exception();
                        g_parallel_abort.store(true,std::memory_order_relaxed);
                        coord_cv.notify_all();
                        return;
                    }

                    std::lock_guard<std::mutex> lock(coord_mutex);
                    if(!ok) {
                        interrupted=true;
                        coord_cv.notify_all();
                        return;
                    }
                    // Continuously persist full-load NF observations under the coordinator lock.
                    // Record effective per-curve throughput (elapsed / workers) alongside slot wall time.
                    if(record_concurrent_tune && !report.stage && elapsed>0 &&
                       (wave_end - pos >= workers || pos - position < (wave_end - position) - (wave_end - position) % workers)) {
                        try {
                            auto key=tune_key(selected,wave_modulus.v,wave_lower,schedule.slot_plan->actual_b2,
                                              static_cast<unsigned>(workers));
                            const double effective_seconds=elapsed/static_cast<double>(workers);
                            ecm_cpu_tune::observe(selected.tune_profile,key,*schedule.slot_plan,
                                                  effective_seconds,selected.tune_policy.repeat_max,elapsed);
                        } catch(const std::exception& error) {
                            safe_report("cpu-stage2-tune: cannot save concurrent observation: "+std::string(error.what()),true);
                        }
                    }
                    try {
                        if(engine.direct_comparison) {
                            direct_buffer.emplace(pos,CompletedDirect{std::move(row),std::move(report),std::move(json),elapsed});
                            while(true) {
                                const auto it=direct_buffer.find(state.done);
                                if(it==direct_buffer.end())break;
                                const auto done_pos=it->first;
                                const auto& done_rec=queue.plan[done_pos];
                                const auto item=std::move(it->second);
                                direct_buffer.erase(it);
                                queue.commit(done_pos,{});
                                ++queue.completed;
                                if(!queue.results.empty())try {
                                    ecm_results::append_text_record(queue.results,item.json);
                                } catch(const std::exception &e) {
                                    safe_report("WARNING: optional CPU Stage2 JSONL write failed: "+std::string(e.what()),true);
                                }
                                if(!queued) {
                                    std::lock_guard<std::mutex> iolock(io_mutex);
                                    std::cout<<"completed save-line="<<item.row.line<<" sigma="<<item.row.sigma
                                             <<" status="<<(item.report.stage?"F":"NF")<<" seconds="<<item.elapsed<<std::endl;
                                }
                                if(events) {
                                    const auto ordinal=std::to_string(queue.ordinal(done_pos))+"/"+std::to_string(queue.task_total);
                                    const auto identity=" record="+std::to_string(done_rec.index)+" sigma="+std::to_string(done_rec.sigma);
                                    const uint64_t done_now=queue.restored+completed_count();
                                    const uint64_t rem=queue.task_total>done_now?queue.task_total-done_now:0;
                                    const double eff_s=item.elapsed/static_cast<double>(workers);
                                    const double eta_s=rem?(item.elapsed*static_cast<double>(rem)/static_cast<double>(std::min<uint64_t>(workers,rem))):0.;
                                    safe_report("stage2_result:"+identity+" B1="+std::to_string(done_rec.b1)+
                                        " curve_model=ed seconds="+std::to_string(item.elapsed)+" "+item.json,false);
                                    safe_report("curve_done: "+ordinal+identity+" completed="+
                                        std::to_string(done_now)+
                                        " eta="+std::to_string(eta_s)+
                                        " wall="+std::to_string(item.elapsed)+" active="+std::to_string(item.elapsed)+
                                        " queue_s_per_curve="+std::to_string(eff_s),false);
                                }
                            }
                        } else {
                            Integer n;
                            mpz_set_str(n.v,rec.n.c_str(),16);
                            const auto outcome=s2prod::checkpoint_outcome(rec,report.b2,ecm_results::submission_json(report,n.v),report.b2_min);
                            queue.commit(pos,outcome);
                            ++queue.completed;
                            if(!queue.results.empty())try {
                                ecm_results::append_text_record(queue.results,json);
                            } catch(const std::exception &e) {
                                safe_report("WARNING: optional CPU Stage2 JSONL write failed: "+std::string(e.what()),true);
                            }
                            if(!queued) {
                                std::lock_guard<std::mutex> iolock(io_mutex);
                                std::cout<<"completed save-line="<<row.line<<" sigma="<<row.sigma
                                         <<" status="<<(report.stage?"F":"NF")<<" seconds="<<elapsed<<std::endl;
                            }
                            if(events) {
                                const auto ordinal=std::to_string(queue.ordinal(pos))+"/"+std::to_string(queue.task_total);
                                const auto identity=" record="+std::to_string(rec.index)+" sigma="+std::to_string(rec.sigma);
                                const uint64_t done_now=queue.restored+completed_count();
                                const uint64_t rem=queue.task_total>done_now?queue.task_total-done_now:0;
                                const double eff_s=elapsed/static_cast<double>(workers);
                                const double eta_s=rem?(elapsed*static_cast<double>(rem)/static_cast<double>(std::min<uint64_t>(workers,rem))):0.;
                                safe_report("stage2_result:"+identity+" B1="+std::to_string(rec.b1)+
                                    " curve_model=ed seconds="+std::to_string(elapsed)+" "+json,false);
                                safe_report("curve_done: "+ordinal+identity+" completed="+
                                    std::to_string(done_now)+
                                    " eta="+std::to_string(eta_s)+
                                    " wall="+std::to_string(elapsed)+" active="+std::to_string(elapsed)+
                                    " queue_s_per_curve="+std::to_string(eff_s),false);
                            }
                        }
                    } catch(...) {
                        if(!fatal_error)fatal_error=std::current_exception();
                        g_parallel_abort.store(true,std::memory_order_relaxed);
                        coord_cv.notify_all();
                        return;
                    }
                    coord_cv.notify_all();
                }
            };

            std::vector<std::thread> pool;
            pool.reserve(static_cast<size_t>(workers));
            for(uint64_t w=0;w<workers;++w)pool.emplace_back(worker_fn,w);
            for(auto& th:pool)if(th.joinable())th.join();

            if(fatal_error)std::rethrow_exception(fatal_error);
            if(interrupted || stopped() || (queue.cancelled && queue.cancelled()))return false;
        }
        return true;
    };
    return s2prod::run_task_queue(engine,o,paths,{queued?cfg.b2_ratio:0,cfg.worktodo_priority,cfg.worktodo_skip,cfg.finished,shared,settings.prp_cf_auto,&lines},
                                  {settings.b2,0,0});
}
}
namespace {
using ForecastClock = std::chrono::steady_clock;

using ecm_stage2::preplan::CpuAutoBounds;

CpuAutoBounds cpu_auto_window(uint64_t b1,CpuAutoBounds configured,uint64_t engine_limit,
                              uint64_t memory_mib=0,uint64_t modulus_bits=0) {
    constexpr uint64_t hard_ratio=ecm_config::limits::stage2_b2_ratio_maximum;
    const uint64_t ratio=configured.maximum?hard_ratio:
        ecm_stage2::cpu_auto::memory_linked_b2_ratio_cap(memory_mib,modulus_bits,hard_ratio);
    const auto cap=std::min<uint64_t>(engine_limit,configured.maximum?configured.maximum:
        ecm_stage2::tune::portable::default_auto_b2_max);
    const auto high=b1>cap/ratio?cap:b1*ratio;
    if(b1>=high || (!configured.minimum && b1>high/100))
        throw std::runtime_error("empty CPU Auto B2 search interval");
    const auto low=configured.minimum?std::max(b1+1,configured.minimum):100*b1;
    if(low>high)throw std::runtime_error("empty CPU Auto B2 search interval");
    return {low,high};
}

struct Stage1Reference {
    double seconds_per_step=0;
    const char* source="unavailable";
};

Stage1Reference cpu_stage1_reference(mpz_srcptr n) {
    Integer scalar,f,z;
    const auto probe_b1=std::clamp<unsigned long>(8000000/mpz_sizeinbase(n,2),12,1000);
    mpz_set_ui(scalar.v,1);
    for(unsigned i=2;i<=probe_b1;++i)mpz_lcm_ui(scalar.v,scalar.v,i);
    mpz_mul_ui(scalar.v,scalar.v,48);
    struct Sample {
        ForecastClock::time_point start, end, deadline;
        uint32_t first=0, last=0;
    } sample;
    const auto start=ForecastClock::now();
    sample.deadline=start+std::chrono::milliseconds(250);
    const auto progress=[](void* context,const edwards_checkpoint_t* point) {
        auto& sample=*static_cast<Sample*>(context);
        sample.end=ForecastClock::now();
        sample.last=point->bitnum;
        if(!sample.first) {
            sample.start=sample.end;
            sample.first=sample.last;
        }
        return !stopped() && sample.end<sample.deadline?1:0;
    };
    for(uint64_t sigma=26;sigma<30 && !stopped() && ForecastClock::now()<sample.deadline;++sigma) {
        sample.first=sample.last=0;
        const auto begin=ForecastClock::now();
        const auto outcome=edwards_stage1_curve_progress(f.v,nullptr,z.v,n,sigma,scalar.v,16,nullptr,progress,&sample,nullptr,6);
        if(sample.last>sample.first)
            return {std::chrono::duration<double>(sample.end-sample.start).count()/(sample.last-sample.first),
                    "cpu-edwards-projection"};
        // The wide GMP scalar fallback completes the short scalar in one call.
        if(!sample.first && outcome==0 && mpz_sgn(z.v))
            return {std::chrono::duration<double>(ForecastClock::now()-begin).count()/mpz_sizeinbase(scalar.v,2),
                    "cpu-edwards-projection"};
    }
    if(stopped())return {};

    // Curve setup can find a factor before a ladder is timed. In that case
    // measure the arithmetic on the full modulus, preserving its width.
    const auto bits=mpz_sizeinbase(n,2);
    Integer value,multiplier,product;
    gmp_randstate_t random;
    gmp_randinit_mt(random);
    gmp_randseed_ui(random,26);
    mpz_urandomb(value.v,random,bits-1);
    mpz_urandomb(multiplier.v,random,bits-1);
    gmp_randclear(random);
    const auto begin=ForecastClock::now();
    const auto deadline=begin+std::chrono::milliseconds(30);
    uint64_t pairs=0;
    do {
        mpz_mul(product.v,value.v,value.v);
        mpz_mod(value.v,product.v,n);
        mpz_mul(product.v,value.v,multiplier.v);
        mpz_mod(value.v,product.v,n);
        ++pairs;
    }while(!stopped() && ForecastClock::now()<deadline);
    // Edwards doubling uses four squares and four products. A dense
    // double-and-add scalar adds about five products per bit on average.
    const double pairs_per_step=bits>10240?6.5:5.;
    return {pairs_per_step*std::chrono::duration<double>(ForecastClock::now()-begin).count()/pairs,
            "cpu-edwards-arithmetic-projection"};
}

using CpuBackend=ecm_cpu_tune::Backend;
constexpr auto tree_backend=CpuBackend::gwpoly, eds_backend=CpuBackend::eds_gw;
const char* cpu_backend_name(CpuBackend backend) {return backend==eds_backend?"eds-gw":"gwpoly";}

struct CpuAutoChoice {
    uint64_t requested=0;
    ecm_cpu_tune::Candidate plan;
    double seconds=0, expected_total=0, score=-1, raw_forecast=0, adjustment=1;
    bool measured=false, anchored=false, knee_applied=false;
    uint64_t repeats=0;
    unsigned polymult_hits=0;
};

struct CpuAutoSelection {
    CpuAutoChoice tree, eds, incumbent, unqualified;
    std::string unavailable;

    const CpuAutoChoice& winner()const {
        if(!tree.requested)return eds;
        if(!eds.requested)return tree;
        // Work units have a different scale in the two backends.
        if(!(tree.seconds>0 && eds.seconds>0))return eds.seconds>0?eds:tree;
        return eds.score>tree.score?eds:tree;
    }
};

class CpuAutoPlanner {
public:
    CpuAutoPlanner(Options& options,mpz_srcptr modulus,bool independent_eds_wheel,
                   std::optional<ecm_cpu_tune::AutoTimingProfile> timing_profile={})
        : o(options),n(modulus),gw(arithmetic_options(o,stopped)),eds(gw) {
        gw.tune_candidate_limit=eds.tune_candidate_limit=1;
        if(independent_eds_wheel)eds.d=0;
        if(timing_profile)times=std::move(*timing_profile);
        else if(o.thread_layout && !o.tune_profile.empty())try {
            times=ecm_cpu_tune::auto_timings(o.tune_profile,o.tune_policy.repeat_min);
        } catch(const std::exception& error) {std::cerr<<"CPU Auto B2 tune: "<<error.what()<<'\n';}
    }

    double stage1_reference(uint64_t b1,const char*& source) {
        if(!stage1_step)stage1_step=cpu_stage1_reference(n);
        source=stage1_step->source;
        return stage1_step->seconds_per_step*ecm_stage2::tune::portable::auto_stage1_scalar_steps(b1,48)/o.threads;
    }

    double gwnum_stage1_reference(const SavedCurve& curve,CpuAutoBounds bounds,bool allow_eds,bool allow_tree,
                                  const char*& source) {
        if(!allow_eds && !allow_tree)return 0;
        const auto backend=allow_eds?eds_backend:tree_backend;
        const auto bits=uint64_t(mpz_sizeinbase(n,2));
        const auto window=cpu_auto_window(curve.b1,bounds,
            backend==eds_backend?(uint64_t{1}<<61)-1:ecm_gwpoly::max_b2,o.memory,bits);
        const auto lower=o.b2_min?o.b2_min:curve.b1;
        const auto probe_b2=std::max(window.minimum,lower+1);
        if(probe_b2>window.maximum)return 0;
        try {
            const auto round_limit=o.round_b2?window.maximum:0;
            const auto& choices=backend==eds_backend?plans.get_eds(curve,n,lower,probe_b2,eds,round_limit):
                                                     plans.get(curve,n,probe_b2,gw,o);
            if(choices.empty())return 0;
            unsigned hits=0;
            component_seconds(lower,choices.front(),hits);
            const auto found=prices.find(std::make_pair(choices.front().fft_layout,choices.front().isa));
            if(found==prices.end() || !found->second.samples)return 0;
            const double seconds=ecm_stage2::cpu_auto::gwnum_edwards_stage1_seconds(
                curve.b1,found->second.serial_mul,found->second.stream_mul,o.threads);
            if(seconds>0) {
                source="gwnum-fft-ref";
                return seconds;
            }
        } catch(const std::runtime_error&) {if(stopped())throw;}
        return 0;
    }

    double resolve_stage1_seconds(const SavedCurve& curve,CpuAutoBounds bounds,uint64_t exponent,
                                  const std::vector<std::string>& tune_snapshots,
                                  bool allow_eds,bool allow_tree,bool allow_gw_probe,const char*& source,
                                  uint32_t* stage1_threads=nullptr) {
        const auto bits=uint64_t(mpz_sizeinbase(n,2));
        const auto cpu=get_cpu_name();
        for(const auto& bytes:tune_snapshots) {
            if(bytes.empty())continue;
            try {
                const auto est=ecm_cpu_stage1_runtime::estimate_seconds(bytes,cpu,"edwards",bits,exponent,curve.b1);
                if(est.seconds>0) {
                    source=est.exact?"cpu-stage1-tune":"cpu-stage1-tune-projected";
                    if(stage1_threads)*stage1_threads=est.threads?est.threads:1u;
                    return est.seconds;
                }
            } catch(const std::exception& error) {
                std::cerr<<"CPU Auto B2 cpu_stage1_runtime: "<<error.what()<<'\n';
            }
        }
        if(exponent && allow_gw_probe) {
            const double gw_ref=gwnum_stage1_reference(curve,bounds,allow_eds,allow_tree,source);
            if(gw_ref>0) {
                if(stage1_threads)*stage1_threads=static_cast<uint32_t>(std::max<uint64_t>(1,o.threads));
                return gw_ref;
            }
        }
        if(stage1_threads)*stage1_threads=static_cast<uint32_t>(std::max<uint64_t>(1,o.threads));
        return stage1_reference(curve.b1,source);
    }

    AutoB2Measurements measurements(const SavedCurve& curve,CpuAutoBounds bounds,bool tree,bool use_eds)const {
        if(!times.endpoints)return {};
        const auto lower=o.b2_min?o.b2_min:curve.b1;
        const auto key=tune_key(o,n,lower,0);
        const auto bits=uint64_t(mpz_sizeinbase(n,2));
        const auto collect=[&](CpuBackend backend,bool enabled) {
            if(enabled)try {
                const auto window=cpu_auto_window(curve.b1,bounds,
                    backend==eds_backend?(uint64_t{1}<<61)-1:ecm_gwpoly::max_b2,o.memory,bits);
                return times.endpoints(key,backend,std::max(window.minimum,lower+1),window.maximum);
            } catch(const std::runtime_error&) {} // search reports the invalid bounds for this backend
            return std::vector<ecm_cpu_tune::MeasuredTiming>{};
        };
        return {collect(tree_backend,tree),collect(eds_backend,use_eds)};
    }

    CpuAutoChoice candidate(const SavedCurve& curve,uint64_t b2,CpuBackend backend) {
        const auto round_limit=o.round_b2?o.round_limit:0;
        const auto key=std::make_tuple(backend,curve.b1,b2,round_limit);
        if(const auto found=candidates.find(key);found!=candidates.end())return found->second;
        const auto lower=o.b2_min?o.b2_min:curve.b1;
        const auto& choices=backend==eds_backend?plans.get_eds(curve,n,lower,b2,eds,round_limit):plans.get(curve,n,b2,gw,o);
        if(choices.empty())return candidates.emplace(key,CpuAutoChoice{}).first->second;
        CpuAutoChoice choice{b2,choices.front()};
        if(times.lookup) {
            const auto tune=tune_key(o,n,lower,choice.plan.actual_b2);
            const auto timings=times.lookup(tune,choice.plan,o.memory);
            if(timings.repeats>=o.tune_policy.repeat_min)choice.seconds=timings.exact;
            choice.measured=choice.seconds>0;
            if(!choice.measured) {
                const auto target=work(curve,choice.plan).total();
                double weight_sum=0;
                for(const auto& side:timings.nearby)for(const auto& sample:side) {
                    try {
                        const auto confirmed=confirm_endpoint(curve,sample.plan,lower,o.round_limit);
                        if(!confirmed)continue;
                        const auto timing=times.lookup(tune,*confirmed,o.memory);
                        if(timing.repeats<o.tune_policy.repeat_min || !(timing.exact>0))continue;
                        const auto reference=work(curve,*confirmed).total();
                        if(!(reference>0))continue;
                        const double weight=1./(.125+sample.distance);
                        choice.seconds+=weight*timing.exact*target/reference;
                        weight_sum+=weight;
                        break;
                    } catch(const std::runtime_error&) {if(stopped())throw;}
                }
                if(weight_sum>0 && choice.seconds>0) {
                    choice.seconds/=weight_sum;
                    choice.anchored=true;
                }
            }
        }
        if(!(choice.seconds>0))choice.seconds=component_seconds(lower,choice.plan,choice.polymult_hits);
        apply_time_multiplier(choice);
        return candidates.emplace(key,std::move(choice)).first->second;
    }

    CpuAutoSelection choose(const SavedCurve& curve,CpuAutoBounds bounds,double factor_bits,double stage1,
        bool search_tree,bool search_eds,const AutoB2Measurements& measured,const TuneObservation* current=nullptr,
        uint32_t stage1_threads=0) {
        CpuAutoSelection result;
        bool measurements_only=true;
        const auto try_search=[&](CpuAutoChoice& choice,CpuBackend backend,
                                   const std::vector<ecm_cpu_tune::MeasuredTiming>& measured) {
            if(stopped())return;
            try {choice=search(curve,bounds,factor_bits,stage1,stage1_threads,backend,result.unavailable,
                               measured,current,result.incumbent,result.unqualified,measurements_only);}
            catch(const std::runtime_error& error) {result.unavailable=error.what();}
        };
        // Compare qualified endpoints across both backends before running
        // any noisy probes. Feedback never starts a new component search.
        if(times.lookup) {
            if(search_tree)try_search(result.tree,tree_backend,measured.tree);
            if(search_eds)try_search(result.eds,eds_backend,measured.eds);
        }
        if(!current && !result.winner().requested) {
            measurements_only=false;
            if(search_tree)try_search(result.tree,tree_backend,{});
            if(search_eds)try_search(result.eds,eds_backend,{});
        }
        return result;
    }

    double probe_seconds()const {return calibration_seconds;}
    unsigned cache_hits()const {return cached_layouts;}
    uint64_t probe_overrides()const {return calibration_overrides;}
    unsigned probe_layouts()const {
        return static_cast<unsigned>(std::count_if(prices.begin(),prices.end(),
            [](const auto& entry){return entry.second.samples!=0;}))-cached_layouts;
    }

private:
    void apply_time_multiplier(CpuAutoChoice& choice)const {
        const bool empirical=choice.measured || choice.anchored;
        if(!empirical)choice.raw_forecast=choice.seconds;
        // A manual multiplier scales every forecast exactly once. Automatic
        // calibration only corrects the component model, never its timing anchors.
        choice.adjustment=o.ratio_adjust;
        if(o.adjust_enabled) {
            const auto learned=o.learned_time_ratios.find(choice.plan.backend);
            choice.adjustment=empirical?1.:ecm_stage2::stage2_time_multiplier(o.ratio_adjust,
                learned==o.learned_time_ratios.end()?0:learned->second,false);
        }
        choice.seconds*=choice.adjustment;
        if(!std::isfinite(choice.seconds))
            throw std::runtime_error("adjusted CPU Stage2 estimate exceeds the supported time range");
    }

    std::optional<ecm_cpu_tune::Candidate> confirm_endpoint(const SavedCurve& curve,
        const ecm_cpu_tune::Candidate& plan,uint64_t lower,uint64_t limit) {
        const bool is_eds=plan.backend==eds_backend;
        auto exact=is_eds?eds:gw;
        if(exact.d && exact.d!=plan.d)return {};
        exact.d=plan.d;
        if(ecm_cpu_tune::fft_identity(plan.fft_layout).empty())exact.fft_layouts.clear();
        if(is_eds) {
            exact.eds_length=plan.eds_length;
            if((exact.eds_lanes>=0 && exact.eds_lanes!=static_cast<int>(plan.eds_lanes)) ||
               (exact.eds_lanes==ecm_gwpoly::eds_lanes_enabled && !plan.eds_lanes))return {};
            exact.eds_lanes=static_cast<int>(plan.eds_lanes);
        } else {
            if(exact.f_tree_splits>=0 && exact.f_tree_splits!=static_cast<int>(plan.f_tree_splits))return {};
            if(exact.f_tree_splits==ecm_gwpoly::automatic_tree && ecm_gwpoly::stage2_abi()>=5)
                exact.f_tree_splits=static_cast<int>(plan.f_tree_splits);
        }
        const auto bound=plan.actual_b2;
        const auto round_cap=o.round_b2?limit:0;
        const auto key=std::make_tuple(plan.backend,lower,bound,round_cap,exact.d,exact.eds_length,
                                      exact.eds_lanes,exact.f_tree_splits,exact.fft_layouts.empty());
        if(const auto found=confirmed_endpoints.find(key);found!=confirmed_endpoints.end())return found->second;
        TunePlans check;
        const auto& admitted=is_eds?check.get_eds(curve,n,lower,bound,exact,round_cap):
                                    check.get(curve,n,bound,exact,o);
        std::optional<ecm_cpu_tune::Candidate> confirmed;
        if(!admitted.empty() && admitted.front().actual_b2==bound)confirmed=admitted.front();
        return confirmed_endpoints.emplace(key,std::move(confirmed)).first->second;
    }

    double component_seconds(uint64_t lower,const ecm_cpu_tune::Candidate& plan,unsigned& hits) {
        using namespace ecm_gwpoly;
        const auto key=std::make_pair(plan.fft_layout,plan.isa);
        auto [position,inserted]=prices.try_emplace(key);
        auto& costs=position->second;
        const auto remaining=1450-static_cast<int>(1000*calibration_seconds);
        TuneCandidate geometry{plan.d,plan.poly_size,plan.fft_length,plan.fft_exponent,
            plan.max_exponent,plan.f_tree_splits,plan.planned_mib,{},{}};
        if(inserted && remaining>25 && !stopped()){
            std::snprintf(geometry.fft_layout,sizeof(geometry.fft_layout),"%s",plan.fft_layout.c_str());
            std::snprintf(geometry.polymult_isa,sizeof(geometry.polymult_isa),"%s",plan.isa.c_str());
            auto probe=plan.backend==eds_backend?eds:gw;
            probe.d=plan.d;
            probe.eds_length=plan.eds_length;
            const auto measure=[&] {
                if(stopped())return;
                // Calibration runs both backends' small kernels even for
                // an EDS-only job. Count those separately from curve work.
                struct ProbeScope {
                    ecm_pm::Exchange install;
                    ecm_pm::Rules previous;
                    ~ProbeScope(){if(install)install(previous);}
                };
                const auto install=o.polymult.empty()?nullptr:polymult_exchange();
                ProbeScope scope{install,install?install({o.polymult.data(),uint32_t(o.polymult.size()),
                                                          &calibration_overrides}):ecm_pm::Rules{}};
                const auto start=ForecastClock::now();
                if(!measure_costs(n,lower,plan.actual_b2,probe,geometry,static_cast<uint32_t>(remaining),costs))
                    costs={};
                calibration_seconds+=std::chrono::duration<double>(ForecastClock::now()-start).count();
            };
            if(o.thread_layout && !o.tune_profile.empty()) {
                const auto& layout=*o.thread_layout;
                std::ostringstream slot,workload;
                slot<<"v1/"<<ecm_gwpoly::cpu()<<'/'<<ecm_gwpoly::identity()<<'/'
                    <<layout.threads[0]<<'/'<<layout.threads[1]<<'/'<<layout.smt_extra[0]<<'/'
                    <<layout.smt_extra[1]<<'/'<<arithmetic_version(o,n)<<'/'<<plan.fft_length<<'/'<<plan.fft_layout<<'/'<<plan.isa;
                workload<<o.exponent<<'/'<<mpz_sizeinbase(n,2)<<'/'<<lower<<'/'<<plan.actual_b2
                        <<'/'<<plan.d<<'/'<<plan.poly_size<<'/'<<plan.f_tree_splits<<'/'<<plan.eds_length;
                if(ecm_cpu_tune::component_cache::get(o.tune_profile,slot.str(),workload.str(),
                        o.tune_runtime,costs,measure))++cached_layouts;
            } else measure();
        }
        if(!costs.samples)return 0.;
        const component_cost::Matrix matrix{&o.polymult,o.exponent?o.exponent:mpz_sizeinbase(n,2),
            plan.fft_length,bool(o.exponent),plan.fft_layout,plan.isa,&hits};
        if(plan.backend==eds_backend)
            return component_cost::eds(costs,lower,plan.actual_b2,plan.d,plan.poly_size,
                                       plan.eds_length,plan.eds_lanes,plan.eds_cache!=0,eds.threads,matrix);
        return component_cost::gw(costs,lower,plan.actual_b2,geometry,gw.threads,gw.memory_mib,matrix);
    }

    ForecastWork work(const SavedCurve& curve,const ecm_cpu_tune::Candidate& plan)const {
        const auto lower=o.b2_min?o.b2_min:curve.b1;
        return plan.backend==eds_backend?
            eds_forecast_work(plan,lower):
            gw_forecast_work(plan.d,plan.poly_size,plan.f_tree_splits!=0,lower,plan.actual_b2);
    }

    CpuAutoChoice search(const SavedCurve& curve,CpuAutoBounds bounds,double factor_bits,double stage1,
        uint32_t stage1_threads,CpuBackend backend,std::string& unavailable,
        const std::vector<ecm_cpu_tune::MeasuredTiming>& measured,
        const TuneObservation* current,CpuAutoChoice& incumbent,CpuAutoChoice& unqualified,
        bool measurements_only) {
        using namespace ecm_stage2;
        const auto bits=uint64_t(mpz_sizeinbase(n,2));
        const auto window=cpu_auto_window(curve.b1,bounds,
            backend==eds_backend?(uint64_t{1}<<61)-1:ecm_gwpoly::max_b2,o.memory,bits);
        const auto minimum=std::max(window.minimum,o.b2_min+1);
        if(minimum>window.maximum)throw std::runtime_error("empty CPU Auto B2 search interval");
        o.round_limit=window.maximum;
        const double delta=preplan::smoothness(preplan::edwards_param);
        const double p1=probability::success(double(curve.b1),double(curve.b1),factor_bits,delta);
        const double span=std::log(double(window.maximum)/minimum);
        // When both Stage 1 and Stage 2 run on CPU, align their costs by core-seconds:
        // T1 * N1_threads vs w * T2 * N2_threads. Heterogeneous GPU Stage 1 keeps core_scale = 1.
        const double core_scale=(stage1_threads>0 && o.threads>0)?
            (double(o.threads)/double(stage1_threads)):1.0;
        const double effective_weight=o.cost_weight*core_scale;
        constexpr int steps=8;
        CpuAutoChoice best;
        uint64_t nearest=0;
        double nearest_distance=std::numeric_limits<double>::infinity();
        const auto score=[&](CpuAutoChoice& point,const CpuAutoChoice& reference,bool admitted=false,
                             bool record_nearest=true) {
            if(!point.requested || point.plan.actual_b2>window.maximum)return false;
            if(!admitted && stage1>0 && (o.time_ratio_min>0 || o.time_ratio_max>0)) {
                const auto ratio=(point.seconds*core_scale)/stage1;
                if(!(ratio>0) || ratio<o.time_ratio_min || (o.time_ratio_max>0 && ratio>o.time_ratio_max)) {
                    if(record_nearest) {
                        unavailable="no admitted CPU Auto B2 plan within the Stage2/Stage1 time range";
                        const double edge=ratio<o.time_ratio_min?o.time_ratio_min:o.time_ratio_max;
                        if(ratio>0 && edge>0) {
                            const auto distance=std::abs(std::log(ratio)-std::log(edge));
                            if(distance<nearest_distance){nearest=point.requested;nearest_distance=distance;}
                        }
                    }
                    return false;
                }
            }
            const auto p=probability::success(double(curve.b1),double(point.plan.actual_b2),factor_bits,delta);
            if(stage1>0 && point.seconds>0) {
                const double guard=cpu_auto::cold_extrapolation_guard(
                    curve.b1,point.plan.actual_b2,point.measured || point.anchored);
                const double weighted=stage1+effective_weight*point.seconds*guard;
                if(!std::isfinite(weighted))return false;
                if(p>0)point.expected_total=weighted/p;
                point.score=p/weighted;
            } else {
                const auto cost=point.seconds>0?point.seconds:work(curve,point.plan).total();
                if(!(cost>0))return false;
                point.score=std::max(0.,p-p1)/cost;
            }
            if(admitted && reference.requested) {
                const bool ready=point.repeats>=o.tune_policy.repeat_min;
                const bool reference_ready=reference.repeats>=o.tune_policy.repeat_min;
                if(ready!=reference_ready)return ready;
            }
            const bool timed=point.seconds>0, best_timed=reference.seconds>0;
            return timed!=best_timed?timed:point.score>reference.score;
        };

        const auto lower=o.b2_min?o.b2_min:curve.b1;
        const bool same_backend=current && current->plan.backend==backend;
        if(times.lookup) {
            const auto key=tune_key(o,n,lower,minimum);
            const auto measured_choice=[&](const ecm_cpu_tune::Candidate& plan,double seconds,uint64_t repeats) {
                CpuAutoChoice point{plan.actual_b2,plan,seconds};
                point.measured=true;
                point.repeats=repeats;
                apply_time_multiplier(point);
                return point;
            };
            // The admitted execution plan needs no new preflight. Other
            // measured shapes at this B2 may provide a better baseline.
            if(same_backend) {
                const auto timing=times.lookup(key,current->plan,o.memory);
                if(timing.exact>0) {
                    auto point=measured_choice(current->plan,timing.exact,timing.repeats);
                    if(score(point,incumbent,true))incumbent=std::move(point);
                }
            }
            for(const auto& sample:measured) {
                if(stopped())break;
                const bool ready=sample.repeats>=o.tune_policy.repeat_min;
                if(!current && !ready)continue;
                const bool running=same_backend && sample.plan.actual_b2==current->plan.actual_b2;
                if(running && current->fixed_plan)continue;
                auto& reference=running?incumbent:ready?best:unqualified;
                auto point=measured_choice(sample.plan,sample.seconds,sample.repeats);
                if(!score(point,reference,running,false))continue;
                try {
                    const auto confirmed=confirm_endpoint(curve,sample.plan,lower,window.maximum);
                    if(!confirmed)continue;
                    const auto timing=times.lookup(key,*confirmed,o.memory);
                    if(!(timing.exact>0))continue;
                    const bool confirmed_ready=timing.repeats>=o.tune_policy.repeat_min;
                    if(!current && !confirmed_ready)continue;
                    auto& admitted=running?incumbent:confirmed_ready?best:unqualified;
                    point=measured_choice(*confirmed,timing.exact,timing.repeats);
                    if(score(point,admitted,running))admitted=std::move(point);
                } catch(const std::runtime_error& error) {unavailable=error.what();}
            }
        }
        if(measurements_only)return best;

        std::vector<uint64_t> tested;
        std::vector<CpuAutoChoice> evaluated;
        const auto test=[&](uint64_t b2){
            if(stopped() || std::find(tested.begin(),tested.end(),b2)!=tested.end())return;
            tested.push_back(b2);
            try {
                auto point=candidate(curve,b2,backend);
                const bool improved=score(point,best);
                if(point.expected_total>0)evaluated.push_back(point);
                if(improved)best=std::move(point);
            } catch(const std::runtime_error& error) {unavailable=error.what();}
        };
        for(int i=0;i<=steps;++i)
            test(i==0?minimum:i==steps?window.maximum:uint64_t(minimum*std::exp(span*i/steps)));
        for(int level=1;(best.requested || nearest) && span>0 && level<=2;++level) {
            const auto center=best.requested?best.requested:nearest;
            const double offset=std::exp(span/(steps*(1<<level)));
            test(std::max(minimum,uint64_t(center/offset)));
            test(std::min(window.maximum,uint64_t(center*offset)));
        }
        // A log grid can land just past a convolution boundary. Try the
        // adjacent full blocks of the leading EDS wheel. Replan both points
        // normally: D, L, memory admission and even cache policy can change.
        if(backend==eds_backend && best.requested && !best.measured && span>0) {
            const auto plan=best.plan;
            const auto range=ecm_gwpoly::eds_shift_range(lower,plan.actual_b2,plan.d,plan.poly_size);
            const auto block=plan.eds_length-plan.poly_size+1;
            const auto count=range.size();
            if(count) {
                const auto end=range.last-count%block;
                const auto try_end=[&](uint64_t last) {
                    if(last<range.first || last==range.last)return;
                    const auto offset=last*plan.d+plan.d/2;
                    if(offset>range.zmax && offset-range.zmax>=minimum && offset-range.zmax<=window.maximum)
                        test(offset-range.zmax);
                };
                if(count>block)try_end(count%block?end:end-block);
                try_end(end+block);
            }
        }
        if(!current && stage1>0 && best.requested && best.expected_total>0 && evaluated.size()>1) {
            const size_t knee=cpu_auto::select_knee_index(
                evaluated,
                [](const CpuAutoChoice& c){return c.plan.actual_b2;},
                [](const CpuAutoChoice& c){return c.expected_total;});
            if(knee<evaluated.size() && evaluated[knee].plan.actual_b2<best.plan.actual_b2) {
                best=evaluated[knee];
                best.knee_applied=true;
            }
        }
        return best;
    }

    Options& o;
    mpz_srcptr n;
    ecm_gwpoly::Options gw,eds;
    TunePlans plans;
    ecm_cpu_tune::AutoTimingProfile times;
    std::map<std::tuple<CpuBackend,uint64_t,uint64_t,uint64_t>,CpuAutoChoice> candidates;
    std::map<std::tuple<CpuBackend,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,int,int,bool>,
             std::optional<ecm_cpu_tune::Candidate>> confirmed_endpoints;
    std::map<std::pair<std::string,std::string>,ecm_gw_stage2_costs> prices;
    double calibration_seconds=0;
    uint64_t calibration_overrides=0;
    unsigned cached_layouts=0;
    std::optional<Stage1Reference> stage1_step;
};

uint64_t resolve_queue_b2(const Options& cpu,s2prod::Options& task,const s2prod::Record& record,
    CpuAutoBounds configured,std::optional<TuneObservation>& prepared,const ecm_stage2::LaunchConfig& launch,
    const fs::path& stage1_profile,const s2prod::QueueReport& report,AutoB2Feedback& feedback,
    uint64_t current_request,bool can_sample) {
    const bool first_sampling_check=can_sample && !feedback.exploration_checked;
    feedback.exploration_checked=can_sample;
    ecm_cpu_tune::AutoTimingProfile timings;
    std::string cpu_tune_bytes;
    if(cpu.thread_layout && !cpu.tune_profile.empty())try {
        cpu_tune_bytes=ecm_io::read_tune_file(cpu.tune_profile).value_or("");
        auto digest=ecm_stage2::sha256_text(cpu_tune_bytes);
        if(current_request && !first_sampling_check && digest==feedback.tune_digest)return current_request;
        feedback.tune_digest=std::move(digest);
        timings=ecm_cpu_tune::parse_auto_timings(cpu_tune_bytes,cpu.tune_policy.repeat_min);
    } catch(const std::exception& error) {
        std::cerr<<"CPU Auto B2 tune: "<<error.what()<<'\n';
        if(current_request)return current_request;
    }
    const bool tree=(cpu.backend=="gwpoly" || cpu.backend=="auto") && ecm_gwpoly::stage2_abi()>=4;
    const bool eds=(cpu.backend=="eds-gw" || cpu.backend=="auto") && ecm_gwpoly::eds_lane_plans_available();
    const auto limit=eds?(uint64_t{1}<<61)-1:cpu_backend_b2_limit(cpu);

    auto o=cpu;
    o.exponent=task.submission_exponent;
    o.b2_min=task.b2_min;
    const SavedCurve curve{record.n,record.x,record.sigma,record.b1,record.index,record.factor};
    Integer n;
    mpz_set_str(n.v,record.n.c_str(),16);
    const auto bits=uint64_t(mpz_sizeinbase(n.v,2));
    const auto window=cpu_auto_window(record.b1,configured,limit,cpu.memory,bits);
    task.auto_max=window.maximum;
    // Older sidecars and libecm cannot preflight native plans.
    if((!tree && !eds) || cpu.dry)return window.minimum;

    const auto lower=o.b2_min?o.b2_min:record.b1;
    std::optional<ecm_cpu_tune::Key> key;
    if(o.thread_layout && !o.tune_profile.empty())key=tune_key(o,n.v,lower,0);
    CpuAutoPlanner planner(o,n.v,cpu.backend=="auto" && !cpu.d,std::move(timings));
    auto measured=planner.measurements(curve,window,tree,eds);
    if(current_request && !first_sampling_check && measured==feedback.measured)return current_request;
    feedback.measured=std::move(measured);
    const auto target=ecm_stage2::probability::recommended_factor_bits(double(record.b1),unsigned(bits));
    const char* stage1_source=current_request?"initial-plan":"edwards-tune";
    double stage1=current_request?prepared->stage1_seconds:0;
    uint32_t stage1_threads=current_request?prepared->stage1_threads:0;
    const auto exponent=o.exponent?o.exponent:mpz_scan0(n.v,0)==bits?bits:0;
#ifdef ECM_STAGE2_COMBINED
    if(!current_request)try {
        if(exponent && exponent<=std::numeric_limits<unsigned>::max())
            stage1=ecm_stage2::preplan::edwards_stage1_seconds(launch,stage1_profile,unsigned(exponent),record.b1);
    } catch(const std::exception& error) {std::cerr<<"CPU Auto B2 Stage 1 tune: "<<error.what()<<'\n';}
#else
    (void)launch;
    (void)stage1_profile;
#endif
    if(!(stage1>0)) {
        std::vector<std::string> snapshots;
        if(!stage1_profile.empty() && stage1_profile!=cpu.tune_profile) {
            try {
                if(auto bytes=ecm_io::read_tune_file(stage1_profile))snapshots.push_back(std::move(*bytes));
            } catch(const std::exception&) {}
        }
        if(!cpu_tune_bytes.empty())snapshots.push_back(cpu_tune_bytes);
        else if(!cpu.tune_profile.empty()) {
            try {
                if(auto bytes=ecm_io::read_tune_file(cpu.tune_profile))snapshots.push_back(std::move(*bytes));
            } catch(const std::exception&) {}
        }
        const auto has_qualified=[&](const std::vector<ecm_cpu_tune::MeasuredTiming>& rows) {
            return std::any_of(rows.begin(),rows.end(),[&](const auto& row){
                return row.repeats>=cpu.tune_policy.repeat_min;
            });
        };
        const bool allow_gw_probe=window.minimum<window.maximum &&
            !has_qualified(feedback.measured.tree) && !has_qualified(feedback.measured.eds);
        stage1=planner.resolve_stage1_seconds(curve,window,exponent,snapshots,eds,tree,allow_gw_probe,
                                              stage1_source,&stage1_threads);
    }
    const auto selection=planner.choose(curve,window,target,stage1,tree,eds,feedback.measured,
                                        current_request?&*prepared:nullptr,stage1_threads);
    if(stopped())return 0;
    const auto& challenger=selection.winner();
    const auto& incumbent=selection.incumbent;
    const auto& policy=cpu.tune_policy;
    if(current_request && (!incumbent.requested || incumbent.repeats<policy.repeat_min))return current_request;
    const bool close=current_request && cpu.tune_runtime &&
        policy.close(incumbent.expected_total,challenger.expected_total) &&
        std::min(incumbent.repeats,challenger.repeats)<policy.repeat_max;
    if(can_sample) {
        const auto& incomplete=selection.unqualified;
        const double compared=challenger.score>incumbent.score?challenger.expected_total:incumbent.expected_total;
        const bool sample_incomplete=incomplete.requested && (incomplete.expected_total<compared ||
            policy.close(incomplete.expected_total,compared));
        const bool sample_close=close && challenger.repeats<incumbent.repeats;
        if(sample_incomplete || sample_close) {
            const auto& trial=sample_incomplete?incomplete:challenger;
            auto trial_key=key;
            trial_key->b2=trial.plan.actual_b2;
            feedback.trial=TuneObservation{std::move(trial_key),trial.plan,trial.seconds,stage1,0,trial.adjustment,true,stage1_threads};
            if(cpu.gui || stage2_log::enabled(stage2_log::curve))
                report("cpu-auto-b2-sample: backend="+std::string(cpu_backend_name(trial.plan.backend))+
                    " B2="+std::to_string(trial.plan.actual_b2)+" repeats="+std::to_string(trial.repeats)+
                    " reason="+(sample_incomplete?"minimum":"close"),false);
            return current_request;
        }
    }
    const double required_gain=.01*incumbent.expected_total;
    const bool switching=current_request && !close && challenger.expected_total>0 &&
        incumbent.expected_total-challenger.expected_total>required_gain;
    const auto& best=current_request && !switching?incumbent:challenger;
    if(!best.requested)throw std::runtime_error(selection.unavailable.empty()?"no admitted CPU Auto B2 plan":selection.unavailable);
    if(current_request && !switching && feedback.verified) {
        if(prepared->fixed_plan || prepared->plan.backend==tree_backend) {
            prepared->seconds=incumbent.seconds;
            prepared->adjustment=incumbent.adjustment;
        }
        return current_request;
    }
    if(current_request && (cpu.gui || stage2_log::enabled(stage2_log::curve))) {
        std::ostringstream message;
        message<<"cpu-auto-b2-feedback: previous_backend="<<cpu_backend_name(incumbent.plan.backend)
               <<" previous_B2="<<incumbent.plan.actual_b2<<" measured_seconds="<<incumbent.seconds/incumbent.adjustment
               <<" backend="<<cpu_backend_name(best.plan.backend)<<" B2="<<best.plan.actual_b2
               <<" decision="<<(switching?"switch":"keep")<<" incumbent_ET_seconds="<<incumbent.expected_total
               <<" challenger_ET_seconds="<<challenger.expected_total<<" required_ET_gain_seconds="<<required_gain;
        report(message.str(),false);
    }
    if(current_request)feedback.verified=true;
    if(current_request && !switching) {
        // A measured B2 can stay in place while EDS still tries unseen lanes.
        if(prepared->plan.backend==tree_backend) {
            prepared->seconds=incumbent.seconds;
            prepared->adjustment=incumbent.adjustment;
        }
        return current_request;
    }
    const auto request=best.requested;
    if(key)key->b2=best.plan.actual_b2;
    prepared=TuneObservation{std::move(key),best.plan,best.seconds,
                             stage1,best.raw_forecast,best.adjustment,current_request!=0 || best.measured,stage1_threads};
    const double core_scale=(stage1_threads>0 && o.threads>0)?(double(o.threads)/double(stage1_threads)):1.0;
    if(cpu.gui || stage2_log::enabled(stage2_log::curve)) {
        std::ostringstream message;
        message<<"cpu-auto-b2: backend="<<cpu_backend_name(best.plan.backend)<<" B2="<<best.plan.actual_b2
               <<" D="<<best.plan.d;
        if(best.plan.backend==eds_backend)message<<" L="<<best.plan.eds_length;
        else message<<" P="<<best.plan.poly_size;
        message<<" requested_B2="<<request
               <<" search_min="<<std::max(window.minimum,lower+1)<<" search_max="<<window.maximum
               <<" target_bits="<<target<<" stage2_seconds="<<best.seconds<<" adjustment_ratio="<<best.adjustment
               <<" cost_weight="<<o.cost_weight
               <<" stage1_threads="<<stage1_threads<<" effective_cost_weight="<<(o.cost_weight*core_scale)
               <<" stage2_source="<<(best.measured?"measured":best.anchored?"tune-nearby":best.seconds>0?"component-probe":"work-model")
               <<" gwpoly_B2="<<(best.plan.backend==tree_backend?best.plan.actual_b2:selection.tree.plan.actual_b2)
               <<" eds-gw_B2="<<(best.plan.backend==eds_backend?best.plan.actual_b2:selection.eds.plan.actual_b2)
               <<" gwpoly_stage2_seconds="<<(best.plan.backend==tree_backend?best.seconds:selection.tree.seconds)
               <<" eds-gw_stage2_seconds="<<(best.plan.backend==eds_backend?best.seconds:selection.eds.seconds)
               <<" component_probe_seconds="<<planner.probe_seconds()<<" component_probe_layouts="<<planner.probe_layouts()
               <<" component_cache_hits="<<planner.cache_hits()<<" polymult_hits="<<best.polymult_hits
               <<" probe_overrides="<<planner.probe_overrides()
               <<" stage1_seconds="<<stage1<<" stage1_source="<<stage1_source
               <<" knee_applied="<<(best.knee_applied?1:0)<<" gwpoly_ET_seconds="
               <<(best.plan.backend==tree_backend?best.expected_total:selection.tree.expected_total)
               <<" eds-gw_ET_seconds="<<(best.plan.backend==eds_backend?best.expected_total:selection.eds.expected_total);
        if(stage1>0 && best.seconds>0)message<<" runtime_ratio="<<best.seconds/stage1;
        report(message.str(),false);
    }
    return request;
}
}

ecm_stage2::preplan::CpuForecast ecm_stage2::preplan::forecast_gw(
    const LaunchConfig& launch,mpz_srcptr n,unsigned exponent,
    const std::vector<TierBounds>& bounds,CpuAutoBounds auto_bounds,const std::map<uint64_t,double>& stage1,
    uint64_t memory_mib,uint64_t threads,const fs::path& tune_file) {
    auto o=options(1,nullptr,launch);
    if(memory_mib)o.memory=memory_mib;
    if(threads)o.threads=threads;
    if(!tune_file.empty())o.fft_profile=o.tune_profile=tune_file;
    o.b2_min=0;
    o.exponent=exponent;
    const char* unavailable=ecm_gwpoly::load_error();
    if(!unavailable && ecm_gwpoly::stage2_abi()<4)unavailable="GWNUM preflight requires Stage2 ABI 4 or later";
    CpuForecast results{o.memory,o.threads,{}};
    if(!unavailable) {
        o.thread_layout=ecm_cpu_tune::bind_worker(o.cpu_affinity,o.threads,false);
        results.threads=o.threads;
        if(o.thread_layout && !o.fft_profile.empty() && ecm_gwpoly::stage2_abi()>=6)
            if(const auto api=ecm_gwpoly::fft_api()) {
                try {o.fft_layouts=ecm_gw_fft_tune::select(o.fft_profile,*api,*o.thread_layout,unsigned(o.threads));}
                catch(const std::exception& error) {std::cerr<<"preplan GWNUM FFT: "<<error.what()<<'\n';}
            }
    }
    PolymultSession session(o);
    const bool can_eds=ecm_gwpoly::eds_lane_plans_available();
    CpuAutoPlanner planner(o,n,true);
    SavedCurve curve; // The local plan cache only sees this one modulus.
    for(const auto& bound:bounds) {
        auto& row=results.rows.emplace_back();
        if(!bound.b1) row.unavailable="no standard B1 for this tier";
        else if(bound.b2 && bound.b2<=bound.b1)row.unavailable="requested B2 must exceed B1";
        else if(bound.b2>(can_eds?ecm_gwpoly::eds_max_b2:ecm_gwpoly::max_b2))
            row.unavailable=can_eds?"EDS-GW B2 limit = 2^61-1":"GWNUM B2 limit = 1e15";
        else if(unavailable)row.unavailable=unavailable;
        else try {
            curve.b1=bound.b1;
            o.round_limit=can_eds?ecm_gwpoly::eds_max_b2:ecm_gwpoly::max_b2;
            if(const auto t1=stage1.find(bound.b1);t1!=stage1.end()) {
                row.stage1_seconds=t1->second;
                row.stage1_source="edwards-tune";
            }
            CpuAutoChoice selected,tree,eds;
            if(bound.b2) {
                if(bound.b2>ecm_gwpoly::max_b2) {
                    selected=eds=planner.candidate(curve,bound.b2,eds_backend);
                    if(!selected.requested) {
                        row.unavailable="no admitted EDS-GW plan";
                        continue;
                    }
                } else {
                    selected=tree=planner.candidate(curve,bound.b2,tree_backend);
                    if(!selected.requested) {
                        row.unavailable=o.round_b2?"no admitted whole G block within the GWNUM B2 limit":"no admitted GWNUM plan";
                        continue;
                    }
                }
            } else {
                if(!(row.stage1_seconds>0)) {
                    std::vector<std::string> snapshots;
                    if(!o.tune_profile.empty()) {
                        try {
                            if(auto bytes=ecm_io::read_tune_file(o.tune_profile))snapshots.push_back(std::move(*bytes));
                        } catch(const std::exception&) {}
                    }
                    const auto resolved_exp=exponent?uint64_t(exponent):
                        (mpz_scan0(n,0)==mpz_sizeinbase(n,2)?uint64_t(mpz_sizeinbase(n,2)):0ull);
                    const auto preplan_measured=planner.measurements(curve,auto_bounds,true,can_eds);
                    const auto has_qualified=[&](const std::vector<ecm_cpu_tune::MeasuredTiming>& rows) {
                        return std::any_of(rows.begin(),rows.end(),[&](const auto& item){
                            return item.repeats>=o.tune_policy.repeat_min;
                        });
                    };
                    const bool allow_gw_probe=(!auto_bounds.minimum || !auto_bounds.maximum ||
                        auto_bounds.minimum<auto_bounds.maximum) &&
                        !has_qualified(preplan_measured.tree) && !has_qualified(preplan_measured.eds);
                    uint32_t preplan_s1_threads=0;
                    row.stage1_seconds=planner.resolve_stage1_seconds(
                        curve,auto_bounds,resolved_exp,snapshots,can_eds,true,allow_gw_probe,row.stage1_source,
                        &preplan_s1_threads);
                    const auto compared=planner.choose(curve,auto_bounds,bound.factor_bits,row.stage1_seconds,true,can_eds,
                                                       planner.measurements(curve,auto_bounds,true,can_eds),nullptr,
                                                       preplan_s1_threads);
                    selected=compared.winner();
                    row.gw_auto={compared.tree.plan.actual_b2,compared.tree.expected_total};
                    row.eds_auto={compared.eds.plan.actual_b2,compared.eds.expected_total};
                    if(!selected.requested) {
                        row.unavailable=compared.unavailable.empty()?"no admitted CPU Auto B2 plan":compared.unavailable;
                        continue;
                    }
                    if(selected.plan.backend==eds_backend)eds=selected;
                    else tree=selected;
                } else {
                    const auto compared=planner.choose(curve,auto_bounds,bound.factor_bits,row.stage1_seconds,true,can_eds,
                                                       planner.measurements(curve,auto_bounds,true,can_eds));
                    selected=compared.winner();
                    row.gw_auto={compared.tree.plan.actual_b2,compared.tree.expected_total};
                    row.eds_auto={compared.eds.plan.actual_b2,compared.eds.expected_total};
                    if(!selected.requested) {
                        row.unavailable=compared.unavailable.empty()?"no admitted CPU Auto B2 plan":compared.unavailable;
                        continue;
                    }
                    if(selected.plan.backend==eds_backend)eds=selected;
                    else tree=selected;
                }
            }
            row.effective_b2=selected.plan.actual_b2;
            row.backend=cpu_backend_name(selected.plan.backend);
            row.seconds=selected.seconds;
            row.measured=selected.measured;
            // Compare both backends at the winning endpoint as well. A short
            // final G tree is legal when EDS chose a different endpoint.
            if(!tree.requested && row.effective_b2<=ecm_gwpoly::max_b2) {
                const auto round=o.round_b2;
                o.round_b2=false;
                try {tree=planner.candidate(curve,row.effective_b2,tree_backend);}
                catch(const std::runtime_error&) {}
                o.round_b2=round;
            }
            if(can_eds && !eds.requested) {
                const auto round=o.round_b2;
                o.round_b2=false;
                try {eds=planner.candidate(curve,row.effective_b2,eds_backend);}
                catch(const std::runtime_error&) {}
                o.round_b2=round;
            }
            row.memory_mib=tree.plan.planned_mib;
            row.eds_memory_mib=eds.plan.planned_mib;
            row.gw_seconds=tree.seconds;
            row.gw_measured=tree.measured;
            row.eds_seconds=eds.seconds;
            row.eds_measured=eds.measured;
        }catch(const std::exception& error){row.unavailable=error.what();}
    }
    return results;
}

int ecm_stage2::run_cpu_stage2(int argc,char **argv,const ecm_stage2::LaunchConfig* launch) {
    try {
        for(int i=1;i<argc;++i)if(std::string(argv[i])=="--gui-queue-protocol"){
            std::cout<<"ECM_QUEUE_OWNER=1\n";return 0;
        }
        LaunchConfig standalone;
        if (!launch) {
            std::string config;
            int worker = 1;
            for(int i=1;i<argc;++i) {
                const std::string key=argv[i];
                if(key!="--config" && key!="--worker")continue;
                if(++i>=argc)throw std::runtime_error("missing value for "+key);
                if(key=="--config")config=argv[i];
                else worker=launch_worker(argv[i]);
            }
            standalone=read_launch_config(config,worker,s2prod::executable());
            launch=&standalone;
        }
        auto o=options(argc,argv,*launch);
        if(o.tune_command=="refresh"){
            const auto result=ecm_cpu_tune::refresh(o.tune_profile,o.memory,stopped);
            std::cout<<"CPU Stage2 tune refresh | "<<o.tune_profile.u8string()<<'\n'
                     <<"Scanned "<<result.scanned<<" rows, merged "<<result.merged<<" duplicates, verified "
                     <<result.verified<<" plans, updated "<<result.updated<<" ceilings (budget "<<o.memory<<" MiB)\n";
            if(result.memory_updated)std::cout<<"Updated "<<result.memory_updated<<" CPU workspace estimates\n";
            if(result.missing_inputs || result.unmatched_plans)
                std::cout<<"Unverified: "<<result.missing_inputs<<" without matching CPU, GWNUM or Mersenne input, "
                         <<result.unmatched_plans<<" without matching plan within budget\n";
            return 0;
        }
        if(ecm_pm_tune::is_command(o.tune_command))return ecm_pm_tune::run(o.tune_command,s2prod::executable().parent_path(),o.tune_profile,o.cpu_affinity);
        if(!o.tune_command.empty())return ecm_gw_fft_tune::run(o.tune_command,s2prod::executable().parent_path(),o.tune_profile,o.cpu_affinity);
        stage2_log::level=o.log_level;
        if((o.backend=="gwpoly" || o.backend=="auto") && !ecm_gwpoly::load_error() && !o.dry &&
           !o.gw_selftest) {
            const auto abi=ecm_gwpoly::stage2_abi();
            if(abi<4 && !o.tune_profile.empty())
                std::cerr<<"gwpoly-tune: gwnum.dll Stage2 ABI "<<abi
                         <<" cannot tune; rebuild the DLL with -Stage2 (ABI 4).\n";
            if(abi==4 && !o.tune_profile.empty())
                std::cerr<<"gwpoly-tune: loaded ABI 4; joint D/F-tree and dense D search require ABI 5.\n";
            if(abi<3 && (o.gui || stage2_log::enabled(stage2_log::phases)))
                std::cerr<<"gwpoly-progress: gwnum.dll Stage2 ABI "<<abi
                         <<" cannot stream progress; rebuild the DLL with -Stage2 (ABI 3).\n";
        }
        if (!o.dry) {
            if (const auto usable = ecm_platform::usable_host_memory_bytes()) {
                const uint64_t usable_mib = std::max<uint64_t>(1, *usable / ecm_platform::kHostMemMiB);
                if (o.memory > usable_mib) {
                    std::cerr << "WARNING: CPU Stage2 memory budget capped from " << o.memory
                              << " MiB to " << usable_mib << " MiB based on available host RAM\n";
                    o.memory = usable_mib;
                }
            }
            o.thread_layout=ecm_cpu_tune::bind_worker(o.cpu_affinity,o.threads);
        }
        if(o.thread_layout && !o.fft_profile.empty() && ecm_gwpoly::stage2_abi()>=6){
            if(const auto api=ecm_gwpoly::fft_api()){
                try {o.fft_layouts=ecm_gw_fft_tune::select(o.fft_profile,*api,*o.thread_layout,static_cast<unsigned>(o.threads));}
                catch(const std::exception& error){std::cerr<<"gwnum_fft: using default layouts: "<<error.what()<<'\n';}
            }
        }
        if(o.gw_selftest){ecm_gwpoly::selftest(static_cast<unsigned>(o.threads));return 0;}
        if(!o.pm1_save.empty()) {
            if(o.stop_handle && !s2prod::set_inherited_stop(o.stop_handle))
                throw std::runtime_error("invalid inherited Stage2 stop event");
            ecm_pm1_stage2::RunOptions pm1;
            pm1.p = static_cast<unsigned>(o.exponent);
            pm1.b2 = o.b2;
            pm1.b2_start = o.b2_min;
            pm1.known_factors = o.known;
            pm1.save_path = fs::u8path(o.pm1_save);
            pm1.threads = static_cast<unsigned>(o.threads);
            pm1.memory_mib = o.memory;
            pm1.forced_d = o.d;
            pm1.compress_mode = o.pm1_compress;
            pm1.checkpoint_seconds = o.pm1_ckpt_seconds;
            pm1.dry_run = o.dry;
            pm1.gw_check = o.gw_check;
            pm1.skip_stage1_gcd = o.pm1_skip_stage1_gcd;
            pm1.fft_layouts = o.fft_layouts;
            pm1.stop = stopped;
            pm1.on_progress = [&](const ecm_gw_pm1_progress_v1& ev) {
                if (ev.phase == 0) {
                    std::cout << "pm1_stage2_plan: M" << pm1.p
                              << " D=" << ev.d << " poly=" << ev.poly1_size << "x" << ev.poly2_size
                              << " B2=" << ev.b2_start << ".." << ev.target_b2
                              << " sections=" << ev.total_d_sections
                              << " mem_mib=" << std::fixed << std::setprecision(1) << ev.estimated_memory_mib
                              << std::endl;
                } else if (ev.phase == 4) {
                    const double pct = ev.total_d_sections
                        ? 100.0 * double(ev.completed_d_sections) / double(ev.total_d_sections) : 100.0;
                    std::cout << "pm1_stage2_progress: M" << pm1.p
                              << " section=" << ev.completed_d_sections << "/" << ev.total_d_sections
                              << " " << std::fixed << std::setprecision(2) << pct << "%"
                              << " B2=" << ev.current_b2 << "/" << ev.target_b2
                              << " elapsed=" << std::setprecision(2) << ev.elapsed_seconds << "s"
                              << (ev.is_checkpoint ? " checkpoint=1" : "")
                              << std::endl;
                }
            };
            const auto res = ecm_pm1_stage2::run_pm1_stage2(pm1);
            if (o.dry) {
                const auto& p = res.stats.plan;
                std::cout << "pm1_stage2_dry_run: M" << pm1.p
                          << " B1=" << res.actual_b1 << " B2=" << p.b2_start << ".." << p.b2_end
                          << " D=" << p.d << " poly=" << p.poly1_size << "x" << p.poly2_size
                          << " L=" << p.outpoly_size << " points=" << p.num_points
                          << " sections=" << p.start_d_section << ".." << p.num_d_sections
                          << " fft=" << p.fft_length << " (" << p.fft_description << ")"
                          << " isa=" << p.polymult_isa
                          << " mem_mib=" << std::fixed << std::setprecision(1) << p.estimated_memory_mib
                          << " required_missing=" << p.required_missing
                          << std::endl;
                return 0;
            }
            if (!res.completed) {
                std::cout << "pm1_stage2_stopped: M" << pm1.p
                          << " B1=" << res.actual_b1 << " B2_progress=" << res.actual_b2
                          << " sections=" << res.stats.completed_d_sections << "/" << res.stats.plan.num_d_sections
                          << std::endl;
                return 0;
            }
            std::cout << "pm1_stage2_complete: M" << pm1.p
                      << " B1=" << res.actual_b1 << " B2=" << res.actual_b2
                      << " D=" << res.stats.plan.d
                      << " poly=" << res.stats.plan.poly1_size << "x" << res.stats.plan.poly2_size
                      << " fft=" << res.stats.plan.fft_length
                      << " init_s=" << std::fixed << std::setprecision(3) << res.stats.init_seconds
                      << " main_s=" << res.stats.main_seconds
                      << " gcd_s=" << res.gcd_seconds
                      << " maxerr=" << std::setprecision(6) << res.stats.max_roundoff
                      << " result=" << (res.already_covered ? "already_covered"
                                      : res.whole_target ? "gcd=target"
                                      : res.factor.empty() ? "NF"
                                      : ("factor=" + res.factor + " stage=" + std::to_string(res.factor_stage)))
                      << std::endl;
            return 0;
        }
        omp_set_num_threads(static_cast<int>(o.threads));
        PolymultSession session(o);
        struct ScopedEdsCacheGuard {
            ~ScopedEdsCacheGuard() { ecm_gwpoly::eds_clear_thread_cache(); }
        } eds_cache_guard;
        return run_tasks(o,*launch);
    }catch(const std::exception &e){std::cerr<<"CPU Stage2: "<<e.what()<<'\n';try{s2prod::append_fatal_log(e.what());}catch(...){}return 1;}
}

#ifndef ECM_STAGE2_COMBINED
#ifdef _WIN32
// The GUI also supports existing CPU-only executables.
extern "C" __declspec(dllexport) void ecm_cpu_stage2_worker() {}
#endif

int main(int argc,char **argv) {
    ecm_gw_fft_tune::CommandLine tune_arguments(argc, argv);
    return ecm_stage2::run_cpu_stage2(argc,argv);
}
#endif
