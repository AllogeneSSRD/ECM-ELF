#include "gwpoly.h"
#include "ecm/platform/cpu_isa.h"
#ifdef _WIN32
#include <windows.h>
#endif
#include <algorithm>
#include <atomic>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace ecm_gwpoly {
namespace {
using SetCpuIsaMask = uint32_t (*)(uint32_t);
std::atomic<SetCpuIsaMask> g_gwpoly_set_cpu_isa_mask{nullptr};

void sync_gwpoly_cpu_isa(uint32_t allowed_mask) {
    if (const auto fn = g_gwpoly_set_cpu_isa_mask.load(std::memory_order_acquire))
        (void)fn(allowed_mask);
}

struct Plugin {
#ifdef _WIN32
    HMODULE module{};
#endif
    const ecm_gw_stage2_api* api{};
    const ecm_gw_stage2_api_v2* api_v2{};
    const ecm_gw_stage2_api_v3* api_v3{};
    const ecm_gw_stage2_api_v4* api_v4{};
    const ecm_gw_stage2_api_v5* api_v5{};
    const ecm_gw_stage2_api_v6* api_v6{};
    const ecm_gw_fft_api* fft{};
    ecm_pm::Exchange exchange{};
    ecm_gw_stage2_measure_fn measure{};
    ecm_gw_eds_run_fn eds{};
    ecm_gw_eds_search_fn eds_search{};
    ecm_gw_eds_run_plan_fn eds_run_plan{};
    ecm_gw_eds_run_progress_fn eds_run_progress{};
    ecm_gw_eds_search_lanes_fn eds_search_lanes{};
    ecm_gw_eds_run_lanes_fn eds_run_lanes{};
    ecm_gw_eds_run_checkpoint_fn eds_run_checkpoint{};
    ecm_gw_eds_clear_thread_cache_fn eds_clear_cache{};
    ecm_gw_pm1_plan_fn pm1_plan{};
    ecm_gw_pm1_run_fn pm1_run{};
    std::string error;
#ifdef _WIN32
    Plugin() {
        wchar_t executable[32768];
        const auto size = GetModuleFileNameW(nullptr, executable, 32768);
        if (!size || size == 32768) { error = "Cannot locate CPU worker"; return; }
        auto path = std::filesystem::path(executable).parent_path() / L"gwnum.dll";
        module = LoadLibraryExW(path.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!module) { error = "Cannot load adjacent gwnum.dll, Windows error " + std::to_string(GetLastError()); return; }
        if (const auto set_isa = reinterpret_cast<SetCpuIsaMask>(
                GetProcAddress(module, ECM_GWNUM_SET_CPU_ISA_MASK_SYMBOL))) {
            g_gwpoly_set_cpu_isa_mask.store(set_isa, std::memory_order_release);
            ecm_platform::register_cpu_isa_observer(sync_gwpoly_cpu_isa);
        }
        eds = reinterpret_cast<ecm_gw_eds_run_fn>(GetProcAddress(module, "ecm_gw_eds_run_v1"));
        eds_search=reinterpret_cast<ecm_gw_eds_search_fn>(GetProcAddress(module,"ecm_gw_eds_search_v2"));
        eds_run_plan=reinterpret_cast<ecm_gw_eds_run_plan_fn>(GetProcAddress(module,"ecm_gw_eds_run_plan_v2"));
        eds_run_progress=reinterpret_cast<ecm_gw_eds_run_progress_fn>(GetProcAddress(module,"ecm_gw_eds_run_progress_v3"));
        eds_search_lanes=reinterpret_cast<ecm_gw_eds_search_lanes_fn>(GetProcAddress(module,"ecm_gw_eds_search_lanes_v3"));
        eds_run_lanes=reinterpret_cast<ecm_gw_eds_run_lanes_fn>(GetProcAddress(module,"ecm_gw_eds_run_lanes_v4"));
        eds_run_checkpoint=reinterpret_cast<ecm_gw_eds_run_checkpoint_fn>(GetProcAddress(module,"ecm_gw_eds_run_checkpoint_v5"));
        eds_clear_cache=reinterpret_cast<ecm_gw_eds_clear_thread_cache_fn>(GetProcAddress(module,"ecm_gw_eds_clear_thread_cache_v1"));
        pm1_plan=reinterpret_cast<ecm_gw_pm1_plan_fn>(GetProcAddress(module,"ecm_gw_pm1_plan_v1"));
        pm1_run=reinterpret_cast<ecm_gw_pm1_run_fn>(GetProcAddress(module,"ecm_gw_pm1_run_v1"));
        exchange=reinterpret_cast<ecm_pm::Exchange>(GetProcAddress(module,"ecm_gw_polymult_exchange_v1"));
        measure=reinterpret_cast<ecm_gw_stage2_measure_fn>(GetProcAddress(module,"ecm_gw_stage2_measure_v1"));
        auto get = reinterpret_cast<ecm_gw_stage2_get_api_fn>(GetProcAddress(module, "ecm_gw_stage2_get_api"));
        auto table = get ? get(1) : nullptr;
        if (!table || table->abi != 1 || table->size < sizeof(*table) || !table->version ||
            !table->build || !table->cpu || !table->run || !table->selftest) {
            error = "gwnum.dll lacks compatible Stage2 ABI 1"; return;
        }
        api = table;
        const auto header = get(2);
        if (header && header->abi == 2 && header->size >= sizeof(ecm_gw_stage2_api_v2)) {
            auto v2 = reinterpret_cast<const ecm_gw_stage2_api_v2*>(header);
            if (v2->run_with_phases && v2->tune_candidates) api_v2 = v2;
        }
        const auto streamed = get(3);
        if (api_v2 && streamed && streamed->abi == 3 && streamed->size >= sizeof(ecm_gw_stage2_api_v3)) {
            const auto v3 = reinterpret_cast<const ecm_gw_stage2_api_v3*>(streamed);
            if (v3->run_with_progress) api_v3 = v3;
        }
        const auto planned = get(4);
        if (api_v3 && planned && planned->abi == 4 && planned->size >= sizeof(ecm_gw_stage2_api_v4)) {
            const auto v4 = reinterpret_cast<const ecm_gw_stage2_api_v4*>(planned);
            if (v4->tune_plans) api_v4 = v4;
        }
        const auto tunable = get(5);
        if (api_v4 && tunable && tunable->abi == 5 && tunable->size >= sizeof(ecm_gw_stage2_api_v5)) {
            const auto v5 = reinterpret_cast<const ecm_gw_stage2_api_v5*>(tunable);
            if (v5->run_plan && v5->search_plans) api_v5 = v5;
        }
        const auto fft_plans = get(6);
        if (api_v5 && fft_plans && fft_plans->abi == 6 && fft_plans->size >= sizeof(ecm_gw_stage2_api_v6)) {
            const auto v6 = reinterpret_cast<const ecm_gw_stage2_api_v6*>(fft_plans);
            if (v6->run_fft_plan && v6->search_fft_plans) api_v6 = v6;
        }
        const auto get_fft = reinterpret_cast<ecm_gw_fft_get_api_fn>(GetProcAddress(module, "ecm_gw_fft_get_api"));
        const auto bench = get_fft ? get_fft(1) : nullptr;
        if (bench && bench->abi == 1 && bench->size >= sizeof(*bench) && bench->build && bench->cpu) fft = bench;
    }
    ~Plugin() {
        if (eds_clear_cache) eds_clear_cache();
        g_gwpoly_set_cpu_isa_mask.store(nullptr, std::memory_order_release);
        if (module) FreeLibrary(module);
    }
#else
    Plugin() : error("The GWNUM Stage2 plugin is available on Windows") {}
#endif
};
const Plugin& plugin() { static const Plugin instance; return instance; }
const ecm_gw_stage2_api& api() {
    if (!plugin().api) throw std::runtime_error(plugin().error);
    return *plugin().api;
}
uint32_t word_count(mpz_srcptr n) {
    const size_t words = (mpz_sizeinbase(n, 2) + 31) / 32;
    if (words > UINT32_MAX || mpz_cmp_ui(n,2)<=0) throw std::invalid_argument("Invalid Stage2 modulus");
    return static_cast<uint32_t>(words);
}
std::vector<uint32_t> encode(mpz_srcptr z, uint32_t words) {
    std::vector<uint32_t> result(words);
    mpz_export(result.data(), nullptr, -1, sizeof(uint32_t), 0, 0, z);
    return result;
}
}
const char* load_error() {
    if (!ecm_platform::cpu_isa_allows(ecm_platform::kCpuIsaSse2))
        return "GWNUM Stage2 requires SSE2, which is disabled by cpu_isa";
    return plugin().api ? nullptr : plugin().error.c_str();
}
const char* eds_load_error() {
    if (const auto missing=load_error()) return missing;
    return plugin().eds ? nullptr : "gwnum.dll lacks the GWNUM EDS-BGS v1 entry point";
}
const char* pm1_load_error() {
    if (const auto missing=load_error()) return missing;
    return (plugin().pm1_plan && plugin().pm1_run) ? nullptr : "gwnum.dll lacks the GWNUM P-1 Stage2 v1 entry points";
}
bool eds_tuning_available() { return !eds_load_error() && plugin().eds_search && plugin().eds_run_plan; }
bool eds_lane_plans_available() { return eds_tuning_available() && plugin().eds_search_lanes && plugin().eds_run_lanes; }
bool eds_progress_available() { return !eds_load_error() && plugin().eds_run_progress; }

bool measure_costs(mpz_srcptr n,uint64_t lower,uint64_t upper,const Options& o,
                   const TuneCandidate& plan,uint32_t milliseconds,ecm_gw_stage2_costs& costs) {
    if(!plugin().measure)return false;
    const auto words=word_count(n);
    const auto modulus=encode(n,words);
    const ecm_gw_stage2_request_v6 request{{{words,o.threads,0,lower,upper,plan.d,o.exponent,
        o.memory_mib,modulus.data(),nullptr,nullptr,o.stop},static_cast<int32_t>(plan.f_tree_splits),1,0},
        o.fft_layouts.data(),static_cast<uint32_t>(o.fft_layouts.size())};
    char error[256]{};
    return plugin().measure(&request,&plan,o.eds_length,milliseconds,&costs,error,sizeof(error))==0;
}

std::vector<ecm_gw_eds_tune_plan> eds_tune_candidates(mpz_srcptr n,uint64_t b1,uint64_t b2,const Options& o) {
    if(o.eds_lanes!=eds_lanes_auto && !eds_lane_plans_available())
        throw std::runtime_error("Explicit EDS-GW interleaving requires a newer gwnum.dll");
    if(!eds_tuning_available())return {};
    const auto words=word_count(n);
    auto modulus=encode(n,words);
    const unsigned limit=o.tune_candidate_limit?o.tune_candidate_limit:3;
    if(limit>max_tune_candidates)throw std::invalid_argument("Invalid GWNUM EDS candidate limit");
    const ecm_gw_stage2_request_v6 request{{{words,o.threads,unsigned(o.check),b1,b2,o.d,o.exponent,o.memory_mib,
        modulus.data(),nullptr,nullptr,o.stop},automatic_tree,limit,0},o.fft_layouts.data(),
        static_cast<uint32_t>(o.fft_layouts.size())};
    std::vector<ecm_gw_eds_tune_plan> plans(limit);
    char error[512]{};
    const int count=eds_lane_plans_available()?
        plugin().eds_search_lanes(&request,o.eds_lanes,o.eds_length,plans.data(),limit,error,sizeof(error)):
        plugin().eds_search(&request,plans.data(),limit,error,sizeof(error));
    if(count<0)throw std::runtime_error(error[0]?error:"GWNUM EDS planning failed");
    if(static_cast<unsigned>(count)>limit)throw std::runtime_error("Invalid GWNUM EDS candidate count");
    plans.resize(count);
    return plans;
}

ecm_eds_result eds_stage2(mpz_ptr factor, mpz_srcptr n, mpz_srcptr x, mpz_srcptr a24,
                         uint64_t lower, uint64_t upper, const Options& o, ecm_gw_eds_stats& stats,
                         ecm_gw_eds_execution* actual) {
    if (const auto missing=eds_load_error()) throw std::runtime_error(missing);
    if(o.eds_lanes!=eds_lanes_auto && !eds_lane_plans_available())
        throw std::runtime_error("Explicit EDS-GW interleaving requires a newer gwnum.dll");
    if(actual)*actual={};
    if (mpz_sgn(x)<0 || mpz_cmp(x,n)>=0 || mpz_sgn(a24)<0 || mpz_cmp(a24,n)>=0)
        throw std::invalid_argument("Invalid GWNUM EDS input");
    const auto words=word_count(n);
    auto modulus=encode(n,words), point=encode(x,words), curve=encode(a24,words);
    std::vector<uint32_t> output(words);
    const uint32_t flags=unsigned(o.check) | (o.quiet && eds_progress_available()?ECM_GW_QUIET:0);
    const ecm_gw_stage2_request request{words,o.threads,flags,lower,upper,o.d,o.exponent,
        o.memory_mib,modulus.data(),point.data(),curve.data(),o.stop};
    char error[512]{};
    int rc;
    if(plugin().eds_run_checkpoint && !o.checkpoint_path.empty()) {
        const ecm_gw_stage2_request_v6 planned{{request,automatic_tree,0,0},o.fft_layouts.data(),
                                               static_cast<uint32_t>(o.fft_layouts.size())};
        rc=plugin().eds_run_checkpoint(&planned,o.eds_lanes,o.eds_length,
                                       o.checkpoint_path.c_str(),o.checkpoint_seconds,
                                       output.data(),&stats,actual,
                                       o.progress,o.progress_context,error,sizeof(error));
    } else if(eds_lane_plans_available()) {
        const ecm_gw_stage2_request_v6 planned{{request,automatic_tree,0,0},o.fft_layouts.data(),
                                               static_cast<uint32_t>(o.fft_layouts.size())};
        rc=plugin().eds_run_lanes(&planned,o.eds_lanes,o.eds_length,output.data(),&stats,actual,
                                 o.progress,o.progress_context,error,sizeof(error));
    } else if(plugin().eds_run_progress && o.progress) {
        const ecm_gw_stage2_request_v6 planned{{request,automatic_tree,0,0},o.fft_layouts.data(),
                                               static_cast<uint32_t>(o.fft_layouts.size())};
        rc=plugin().eds_run_progress(&planned,o.eds_length,output.data(),&stats,o.progress,o.progress_context,
                                      error,sizeof(error));
    } else if(plugin().eds_run_plan && (o.eds_length || !o.fft_layouts.empty())) {
        const ecm_gw_stage2_request_v6 planned{{request,automatic_tree,0,0},o.fft_layouts.data(),
                                               static_cast<uint32_t>(o.fft_layouts.size())};
        rc=plugin().eds_run_plan(&planned,o.eds_length,output.data(),&stats,error,sizeof(error));
    } else {
        if(o.eds_length)throw std::runtime_error("This gwnum.dll cannot execute an EDS tune plan");
        rc=plugin().eds(&request,output.data(),&stats,error,sizeof(error));
    }
    if (rc<0) throw std::runtime_error(error[0]?error:"GWNUM EDS calculation failed");
    if (rc==ECM_EDS_FACTOR) mpz_import(factor,words,-1,4,0,0,output.data());
    if (rc>ECM_EDS_STOPPED) throw std::runtime_error("Invalid GWNUM EDS result");
    return static_cast<ecm_eds_result>(rc);
}
void eds_clear_thread_cache() noexcept {
    if (plugin().eds_clear_cache) plugin().eds_clear_cache();
}
void pm1_plan(const ecm_gw_pm1_request_v1& request, ecm_gw_pm1_plan_v1_data& plan) {
    if (const auto missing = pm1_load_error()) throw std::runtime_error(missing);
    char error[512]{};
    const int rc = plugin().pm1_plan(&request, &plan, error, sizeof(error));
    if (rc < 0) throw std::runtime_error(error[0] ? error : "GWNUM P-1 Stage2 planning failed");
}
int pm1_stage2(const ecm_gw_pm1_request_v1& request, uint32_t* gg_out, ecm_gw_pm1_stats_v1& stats,
               ecm_gw_pm1_progress_fn progress, ecm_gw_pm1_checkpoint_fn checkpoint, void* ctx) {
    if (const auto missing = pm1_load_error()) throw std::runtime_error(missing);
    char error[512]{};
    const int rc = plugin().pm1_run(&request, gg_out, &stats, progress, checkpoint, ctx, error, sizeof(error));
    if (rc < 0) throw std::runtime_error(error[0] ? error : "GWNUM P-1 Stage2 execution failed");
    return rc;
}
ecm_pm::Exchange polymult_exchange(){return plugin().exchange;}
unsigned stage2_abi() { return plugin().api_v6 ? 6 : plugin().api_v5 ? 5 : plugin().api_v4 ? 4 : plugin().api_v3 ? 3 : plugin().api_v2 ? 2 : plugin().api ? 1 : 0; }
const ecm_gw_fft_api* fft_api() { return plugin().fft; }
const char* version() { return api().version; }
const char* cpu() { return api().cpu; }
const char* identity() { return api().build; }

void selftest(unsigned threads) {
    char error[512]{};
    if (api().selftest(threads, error, sizeof(error)) < 0) throw std::runtime_error(error);
}

bool stage2(mpz_t factor, const mpz_t n, const mpz_t x, const mpz_t a24,
            uint64_t b1, uint64_t b2, const Options& o, Stats& stats) {
    const auto words = word_count(n);
    if (mpz_sgn(x)<0 || mpz_cmp(x,n)>=0 || mpz_sgn(a24)<0 || mpz_cmp(a24,n)>=0)
        throw std::invalid_argument("Invalid Stage2 input");
    auto modulus = encode(n,words), point = encode(x,words), curve = encode(a24,words);
    std::vector<uint32_t> output(words);
    const uint32_t flags=unsigned(o.check) | (o.quiet && eds_progress_available()?ECM_GW_QUIET:0);
    ecm_gw_stage2_request request{words, o.threads, flags,
        b1,b2,o.d,o.exponent,o.memory_mib,modulus.data(),point.data(),curve.data(),o.stop};
    stats = {};
    char error[512]{};
    auto v2 = plugin().api_v2;
    int rc;
    if (const auto v6 = plugin().api_v6; v6 && !o.fft_layouts.empty()) {
        const ecm_gw_stage2_request_v6 planned{{request,o.f_tree_splits,0,0},o.fft_layouts.data(),
                                               static_cast<uint32_t>(o.fft_layouts.size())};
        rc = v6->run_fft_plan(&planned,output.data(),&stats,&stats.phases,
                              o.progress,o.progress_context,error,sizeof(error));
    } else if (const auto v5 = plugin().api_v5) {
        const ecm_gw_stage2_request_v5 planned{request,o.f_tree_splits,0,0};
        rc = v5->run_plan(&planned,output.data(),&stats,&stats.phases,
                          o.progress,o.progress_context,error,sizeof(error));
    } else if (o.f_tree_splits != automatic_tree) {
        throw std::runtime_error("Explicit F-tree layouts require GWNUM Stage2 ABI 5");
    } else if (const auto v3 = plugin().api_v3)
        rc = v3->run_with_progress(&request,output.data(),&stats,&stats.phases,
                                   o.progress,o.progress_context,error,sizeof(error));
    else if (v2)
        rc = v2->run_with_phases(&request,output.data(),&stats,&stats.phases,error,sizeof(error));
    else
        rc = api().run(&request,output.data(),&stats,error,sizeof(error));
    if (rc < 0) throw std::runtime_error(error);
    if (rc == 1) mpz_import(factor, words, -1, sizeof(uint32_t), 0, 0, output.data());
    return rc == 1;
}

std::vector<TuneCandidate> tune_candidates(mpz_srcptr n, uint64_t b1, uint64_t b2, const Options& o) {
    const auto v4 = plugin().api_v4;
    if (!v4) return {};
    const auto words = word_count(n);
    auto modulus = encode(n,words);
    ecm_gw_stage2_request request{words,o.threads,0,b1,b2,o.d,o.exponent,o.memory_mib,
                                  modulus.data(),nullptr,nullptr,o.stop};
    const auto v5 = plugin().api_v5;
    const unsigned limit = o.tune_candidate_limit ? o.tune_candidate_limit : 3;
    if (limit > max_tune_candidates) throw std::invalid_argument("Invalid GWNUM Stage2 candidate limit");
    std::vector<TuneCandidate> candidates(v5 ? limit : (std::min)(limit,3u));
    char error[512]{};
    const auto capacity = static_cast<uint32_t>(candidates.size());
    const ecm_gw_stage2_request_v5 search{request,o.f_tree_splits,o.tune_candidate_limit,o.dense_d};
    int count;
    if (const auto v6 = plugin().api_v6; v6 && !o.fft_layouts.empty()) {
        const ecm_gw_stage2_request_v6 tuned{search,o.fft_layouts.data(),static_cast<uint32_t>(o.fft_layouts.size())};
        count = v6->search_fft_plans(&tuned,candidates.data(),capacity,error,sizeof(error));
    } else count = v5 ? v5->search_plans(&search,candidates.data(),capacity,error,sizeof(error))
                     : v4->tune_plans(&request,candidates.data(),capacity,error,sizeof(error));
    if (count < 0) throw std::runtime_error(error);
    if (static_cast<size_t>(count) > candidates.size())
        throw std::runtime_error("Invalid GWNUM Stage2 candidate count");
    candidates.resize(count);
    return candidates;
}
}
