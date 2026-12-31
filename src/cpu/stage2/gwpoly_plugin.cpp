#include "gwpoly.h"
#include "ecm/integer.h"
#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace {
template<class Function>
int guarded(char* error, uint32_t capacity, Function action) noexcept {
    try { return action(); }
    catch (const std::exception& e) { if (capacity && error) std::snprintf(error, capacity, "%s", e.what()); }
    catch (...) { if (capacity && error) std::snprintf(error, capacity, "GWNUM Stage2 failure"); }
    return -1;
}

ecm_gwpoly::Options options(const ecm_gw_stage2_request& request) {
    ecm_gwpoly::Options result;
    result.d = request.d;
    result.threads = request.threads;
    result.memory_mib = request.memory_mib;
    result.exponent = request.exponent;
    result.check = (request.check & ECM_GW_CHECK_ARITHMETIC) != 0;
    result.quiet = (request.check & ECM_GW_QUIET) != 0;
    result.stop = request.stop;
    return result;
}

void apply_fft_preferences(ecm_gwpoly::Options& settings, const ecm_gw_stage2_request_v6* request) {
    if (!request || !request->fft_layout_count) return;
    if (!request->fft_layouts) throw std::invalid_argument("Invalid GWNUM FFT preferences");
    settings.fft_layouts.assign(request->fft_layouts, request->fft_layouts + request->fft_layout_count);
}

int run_stage2(const ecm_gw_stage2_request* r, uint32_t* factor,
               ecm_gw_stage2_stats* stats, ecm_gw_stage2_phases* phases,
               ecm_gw_stage2_progress_fn progress, void* context,
               char* error, uint32_t capacity, int splits, const ecm_gw_stage2_request_v6* fft=nullptr) noexcept {
    return guarded(error, capacity, [&] {
        if (!r || !stats || !factor || !r->words || !r->n || !r->x || !r->a24)
            throw std::invalid_argument("Invalid Stage2 buffers");
        ecm_edwards::Integer n, x, a24, f;
        auto import = [&](mpz_ptr z, const uint32_t* words) {
            mpz_import(z, r->words, -1, sizeof(uint32_t), 0, 0, words);
        };
        import(n.v, r->n);
        import(x.v, r->x);
        import(a24.v, r->a24);
        if (mpz_cmp_ui(n.v, 2) <= 0 || mpz_cmp(x.v, n.v) >= 0 || mpz_cmp(a24.v, n.v) >= 0)
            throw std::invalid_argument("Invalid Stage2 residues");
        ecm_gwpoly::Stats observations{};
        auto settings=options(*r);
        settings.f_tree_splits=splits;
        apply_fft_preferences(settings,fft);
        // Publish the actual layout before the caller formats the first phase.
        // Keep the existing callback and statistics ABI for older hosts.
        struct Relay {
            ecm_gw_stage2_progress_fn callback;
            void* context;
            ecm_gw_stage2_stats* output;
            const ecm_gwpoly::Stats& current;
        } relay{progress,context,stats,observations};
        if (progress) {
            settings.progress_context=&relay;
            settings.progress=[](void* opaque,const ecm_gw_stage2_progress* event) {
                const auto& r=*static_cast<const Relay*>(opaque);
                if (event && event->kind==ECM_GW_BABY) *r.output=r.current;
                r.callback(r.context,event);
            };
        }
        const bool found = ecm_gwpoly::stage2(f.v,n.v,x.v,a24.v,r->b1,r->b2,settings,observations);
        *stats = observations;
        if (phases) *phases = observations.phases;
        if (!found) return 0;
        std::fill_n(factor, r->words, 0u);
        mpz_export(factor, nullptr, -1, sizeof(uint32_t), 0, 0, f.v);
        return 1;
    });
}

int run_fft_plan(const ecm_gw_stage2_request_v6* r, uint32_t* factor,
                 ecm_gw_stage2_stats* stats, ecm_gw_stage2_phases* phases,
                 ecm_gw_stage2_progress_fn progress, void* context, char* error, uint32_t capacity) noexcept {
    return run_stage2(r?&r->base.base:nullptr,factor,stats,phases,progress,context,error,capacity,
                      r?r->base.f_tree_splits:ecm_gwpoly::automatic_tree,r);
}

int run_with_progress(const ecm_gw_stage2_request* r, uint32_t* factor,
                      ecm_gw_stage2_stats* stats, ecm_gw_stage2_phases* phases,
                      ecm_gw_stage2_progress_fn progress, void* context,
                      char* error, uint32_t capacity) noexcept {
    return run_stage2(r,factor,stats,phases,progress,context,error,capacity,ecm_gwpoly::automatic_tree);
}

int run_plan(const ecm_gw_stage2_request_v5* r, uint32_t* factor,
             ecm_gw_stage2_stats* stats, ecm_gw_stage2_phases* phases,
             ecm_gw_stage2_progress_fn progress, void* context,
             char* error, uint32_t capacity) noexcept {
    return run_stage2(r?&r->base:nullptr,factor,stats,phases,progress,context,error,capacity,
                      r?r->f_tree_splits:ecm_gwpoly::automatic_tree);
}

int run_with_phases(const ecm_gw_stage2_request* r, uint32_t* factor,
                    ecm_gw_stage2_stats* stats, ecm_gw_stage2_phases* phases,
                    char* error, uint32_t capacity) noexcept {
    return run_with_progress(r,factor,stats,phases,nullptr,nullptr,error,capacity);
}

int run(const ecm_gw_stage2_request* r, uint32_t* factor, ecm_gw_stage2_stats* stats,
        char* error, uint32_t capacity) noexcept {
    return run_with_phases(r, factor, stats, nullptr, error, capacity);
}

template<class Plan, class Convert>
int probe(const ecm_gw_stage2_request* r, Plan* output, uint32_t count,
          char* error, uint32_t capacity, Convert convert,
          const ecm_gw_stage2_request_v5* search=nullptr, const ecm_gw_stage2_request_v6* fft=nullptr) noexcept {
    return guarded(error, capacity, [&] {
        if (!r || !r->words || !r->n || !output || !count)
            throw std::invalid_argument("Invalid Stage2 planning buffers");
        ecm_edwards::Integer n;
        mpz_import(n.v, r->words, -1, sizeof(uint32_t), 0, 0, r->n);
        if (mpz_cmp_ui(n.v, 2) <= 0) throw std::invalid_argument("Invalid Stage2 modulus");
        auto settings=options(*r);
        apply_fft_preferences(settings,fft);
        if (search) {
            settings.f_tree_splits=search->f_tree_splits;
            settings.tune_candidate_limit=std::min(count,search->tune_candidates);
            settings.dense_d=search->dense_d!=0;
        }
        const auto candidates = ecm_gwpoly::tune_candidates(n.v, r->b1, r->b2, settings);
        const auto copied = std::min<size_t>(candidates.size(), count);
        for (std::size_t i = 0; i < copied; ++i) output[i] = convert(candidates[i]);
        return static_cast<int>(copied);
    });
}

int tune_candidates(const ecm_gw_stage2_request* r, ecm_gw_stage2_tune_candidate* output,
                    uint32_t count, char* error, uint32_t capacity) noexcept {
    return probe(r,output,count,error,capacity,[](const auto& plan) {
        return ecm_gw_stage2_tune_candidate{plan.d,plan.poly_size,plan.fft_length};
    });
}

int tune_plans(const ecm_gw_stage2_request* r, ecm_gw_stage2_tune_plan* output,
               uint32_t count, char* error, uint32_t capacity) noexcept {
    return probe(r,output,count,error,capacity,[](const auto& plan) { return plan; });
}

int search_plans(const ecm_gw_stage2_request_v5* r, ecm_gw_stage2_tune_plan* output,
                 uint32_t count, char* error, uint32_t capacity) noexcept {
    return probe(r?&r->base:nullptr,output,count,error,capacity,[](const auto& plan) { return plan; },r);
}

int search_fft_plans(const ecm_gw_stage2_request_v6* r, ecm_gw_stage2_tune_plan* output,
                     uint32_t count, char* error, uint32_t capacity) noexcept {
    return probe(r?&r->base.base:nullptr,output,count,error,capacity,[](const auto& plan) { return plan; },r?&r->base:nullptr,r);
}

int selftest(uint32_t threads, char* error, uint32_t capacity) noexcept {
    return guarded(error, capacity, [&] { ecm_gwpoly::selftest(threads); return 0; });
}
}

static int run_eds(
    const ecm_gw_stage2_request* request, uint32_t* factor, ecm_gw_eds_stats* stats,
    char* error, uint32_t capacity,const ecm_gw_stage2_request_v6* fft,uint64_t length,
    ecm_gw_stage2_progress_fn progress=nullptr,void* context=nullptr,
    int32_t lanes=ecm_gwpoly::eds_lanes_auto,ecm_gw_eds_execution* actual=nullptr,
    const char* checkpoint_path=nullptr,uint32_t checkpoint_seconds=600) noexcept {
    return guarded(error,capacity,[&] {
        if (!request || !stats || !factor || !request->words ||
            !request->n || !request->x || !request->a24)
            throw std::invalid_argument("Invalid GWNUM EDS buffers");
        ecm_edwards::Integer n,x,a24,f;
        mpz_import(n.v,request->words,-1,4,0,0,request->n);
        mpz_import(x.v,request->words,-1,4,0,0,request->x);
        mpz_import(a24.v,request->words,-1,4,0,0,request->a24);
        auto settings=options(*request);
        apply_fft_preferences(settings,fft);
        settings.eds_length=length;
        settings.eds_lanes=lanes;
        settings.progress=progress;
        settings.progress_context=context;
        if (checkpoint_path && checkpoint_path[0]) {
            settings.checkpoint_path=checkpoint_path;
            settings.checkpoint_seconds=checkpoint_seconds;
        }
        const auto result=ecm_gwpoly::eds_stage2(f.v,n.v,x.v,a24.v,request->b1,request->b2,settings,*stats,actual);
        if (result==ECM_EDS_ERROR) throw std::runtime_error("GWNUM EDS calculation failed");
        if (result==ECM_EDS_FACTOR) {
            std::fill_n(factor,request->words,0u);
            mpz_export(factor,nullptr,-1,4,0,0,f.v);
        }
        return result;
    });
}

extern "C" __declspec(dllexport) int ecm_gw_eds_run_v1(
    const ecm_gw_stage2_request* request,uint32_t* factor,ecm_gw_eds_stats* stats,
    char* error,uint32_t capacity) noexcept {
    return run_eds(request,factor,stats,error,capacity,nullptr,0);
}

extern "C" __declspec(dllexport) int ecm_gw_eds_run_plan_v2(
    const ecm_gw_stage2_request_v6* request,uint64_t length,uint32_t* factor,
    ecm_gw_eds_stats* stats,char* error,uint32_t capacity) noexcept {
    return run_eds(request?&request->base.base:nullptr,factor,stats,error,capacity,request,length);
}

extern "C" __declspec(dllexport) int ecm_gw_eds_run_progress_v3(
    const ecm_gw_stage2_request_v6* request,uint64_t length,uint32_t* factor,
    ecm_gw_eds_stats* stats,ecm_gw_stage2_progress_fn progress,void* context,
    char* error,uint32_t capacity) noexcept {
    return run_eds(request?&request->base.base:nullptr,factor,stats,error,capacity,request,length,progress,context);
}

extern "C" __declspec(dllexport) int ecm_gw_eds_run_lanes_v4(
    const ecm_gw_stage2_request_v6* request,int32_t lanes,uint64_t length,uint32_t* factor,
    ecm_gw_eds_stats* stats,ecm_gw_eds_execution* actual,ecm_gw_stage2_progress_fn progress,void* context,
    char* error,uint32_t capacity) noexcept {
    return run_eds(request?&request->base.base:nullptr,factor,stats,error,capacity,request,length,progress,context,lanes,actual);
}

extern "C" __declspec(dllexport) int ecm_gw_eds_run_checkpoint_v5(
    const ecm_gw_stage2_request_v6* request,int32_t lanes,uint64_t length,
    const char* checkpoint_path,uint32_t checkpoint_seconds,uint32_t* factor,
    ecm_gw_eds_stats* stats,ecm_gw_eds_execution* actual,ecm_gw_stage2_progress_fn progress,void* context,
    char* error,uint32_t capacity) noexcept {
    return run_eds(request?&request->base.base:nullptr,factor,stats,error,capacity,request,length,progress,context,
                   lanes,actual,checkpoint_path,checkpoint_seconds);
}

extern "C" __declspec(dllexport) void ecm_gw_eds_clear_thread_cache_v1() noexcept {
    ecm_gwpoly::eds_clear_thread_cache();
}

extern "C" __declspec(dllexport) int ecm_gw_pm1_plan_v1(
    const ecm_gw_pm1_request_v1* request, ecm_gw_pm1_plan_v1_data* plan,
    char* error, uint32_t capacity) noexcept {
    return guarded(error, capacity, [&] {
        if (!request || !plan) throw std::invalid_argument("Invalid GWNUM P-1 planning buffers");
        ecm_gwpoly::pm1_plan(*request, *plan);
        return 0;
    });
}

extern "C" __declspec(dllexport) int ecm_gw_pm1_run_v1(
    const ecm_gw_pm1_request_v1* request, uint32_t* gg_out, ecm_gw_pm1_stats_v1* stats,
    ecm_gw_pm1_progress_fn progress, ecm_gw_pm1_checkpoint_fn checkpoint, void* ctx,
    char* error, uint32_t capacity) noexcept {
    return guarded(error, capacity, [&] {
        if (!request || !gg_out || !stats) throw std::invalid_argument("Invalid GWNUM P-1 run buffers");
        return ecm_gwpoly::pm1_stage2(*request, gg_out, *stats, progress, checkpoint, ctx);
    });
}

static int search_eds(
    const ecm_gw_stage2_request_v6* request,ecm_gw_eds_tune_plan* output,
    uint32_t count,char* error,uint32_t capacity,int32_t lanes,uint64_t length,bool explore_lanes) noexcept {
    return guarded(error,capacity,[&] {
        if(!request || !output || !count)throw std::invalid_argument("Invalid GWNUM EDS planning buffers");
        const auto& r=request->base.base;
        if(!r.words || !r.n)throw std::invalid_argument("Invalid GWNUM EDS modulus buffer");
        ecm_edwards::Integer n;
        mpz_import(n.v,r.words,-1,4,0,0,r.n);
        auto settings=options(r);
        apply_fft_preferences(settings,request);
        settings.eds_lanes=lanes;
        settings.eds_length=length;
        settings.eds_explore_lanes=explore_lanes;
        settings.tune_candidate_limit=std::min(count,request->base.tune_candidates);
        const auto plans=ecm_gwpoly::eds_tune_candidates(n.v,r.b1,r.b2,settings);
        const auto size=std::min<size_t>(plans.size(),count);
        std::copy_n(plans.begin(),size,output);
        return static_cast<int>(size);
    });
}

extern "C" __declspec(dllexport) int ecm_gw_eds_search_v2(
    const ecm_gw_stage2_request_v6* request,ecm_gw_eds_tune_plan* output,
    uint32_t count,char* error,uint32_t capacity) noexcept {
    return search_eds(request,output,count,error,capacity,ecm_gwpoly::eds_lanes_auto,0,false);
}

extern "C" __declspec(dllexport) int ecm_gw_eds_search_lanes_v3(
    const ecm_gw_stage2_request_v6* request,int32_t lanes,uint64_t length,ecm_gw_eds_tune_plan* output,
    uint32_t count,char* error,uint32_t capacity) noexcept {
    return search_eds(request,output,count,error,capacity,lanes,length,true);
}

extern "C" __declspec(dllexport) int ecm_gw_polymult_auto_v1(
    const ecm_pm::Request* request,const ecm_pm::Bounds* bounds,ecm_pm::Geometry* plan,
    ecm_pm::Sample* samples,uint32_t count,char* error,uint32_t capacity) noexcept {
    return guarded(error,capacity,[&]{
        if(!request || !bounds || !plan)throw std::invalid_argument("Invalid polymult planning buffers");
        return ecm_gwpoly::benchmark_polymult(*request,samples,count,bounds,plan);
    });
}

extern "C" __declspec(dllexport) int ecm_gw_polymult_measure_v1(
    const ecm_pm::Request* request, ecm_pm::Sample* samples, uint32_t count, char* error, uint32_t capacity) noexcept {
    return guarded(error,capacity,[&]{
        if(!request || !samples)throw std::invalid_argument("Invalid polymult buffers");
        return ecm_gwpoly::benchmark_polymult(*request,samples,count);
    });
}

extern "C" __declspec(dllexport) int ecm_gw_stage2_measure_v1(
    const ecm_gw_stage2_request_v6* r,const ecm_gw_stage2_tune_plan* plan,
    uint64_t eds_length,uint32_t milliseconds,ecm_gw_stage2_costs* costs,
    char* error,uint32_t capacity) noexcept {
    return guarded(error,capacity,[&] {
        if(!r || !plan || !costs || !r->base.base.words || !r->base.base.n)
            throw std::invalid_argument("Invalid Stage2 component probe buffers");
        const auto& base=r->base.base;
        ecm_edwards::Integer n;
        mpz_import(n.v,base.words,-1,sizeof(uint32_t),0,0,base.n);
        auto settings=options(base);
        settings.f_tree_splits=r->base.f_tree_splits;
        settings.eds_length=eds_length;
        apply_fft_preferences(settings,r);
        return ecm_gwpoly::measure_costs(n.v,base.b1,base.b2,settings,*plan,milliseconds,*costs)?0:1;
    });
}

extern "C" __declspec(dllexport) const ecm_gw_stage2_api* ecm_gw_stage2_get_api(uint32_t abi) noexcept {
    static const ecm_gw_stage2_api api{1, sizeof(api), ecm_gwpoly::version(),
                                       ECM_GW_BUILD, ecm_gwpoly::cpu(), run, selftest};
    static const ecm_gw_stage2_api_v2 v2{{2, sizeof(v2), api.version, api.build, api.cpu, run, selftest},
                                        run_with_phases, tune_candidates};
    static const ecm_gw_stage2_api_v3 v3{
        {{3, sizeof(v3), api.version, api.build, api.cpu, run, selftest},
         run_with_phases, tune_candidates}, run_with_progress};
    static const ecm_gw_stage2_api_v4 v4{
        {{{4, sizeof(v4), api.version, api.build, api.cpu, run, selftest},
          run_with_phases, tune_candidates}, run_with_progress}, tune_plans};
    static const ecm_gw_stage2_api_v5 v5{
        {{{{5, sizeof(v5), api.version, api.build, api.cpu, run, selftest},
           run_with_phases, tune_candidates}, run_with_progress}, tune_plans}, run_plan, search_plans};
    static const ecm_gw_stage2_api_v6 v6{
        {{{{{6, sizeof(v6), api.version, api.build, api.cpu, run, selftest},
            run_with_phases, tune_candidates}, run_with_progress}, tune_plans}, run_plan, search_plans},
        run_fft_plan, search_fft_plans};
    if (abi == 6) return &v6.base.base.base.base.base;
    if (abi == 5) return &v5.base.base.base.base;
    if (abi == 4) return &v4.base.base.base;
    if (abi == 3) return &v3.base.base;
    if (abi == 1) return &api;
    if (abi == 2) return &v2.base;
    return nullptr;
}
