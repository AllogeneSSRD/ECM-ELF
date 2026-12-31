#include "gwpoly.h"
#include "giant_range.h"
#include "../../common/curve/edwards.h"
extern "C" {
#include <cpuid.h>
#include <gwnum.h>
#include <polymult.h>
}
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include "../gwnum/gwnum_fft_layout.h"
#include "../gwnum/gwnum_isa_mask.h"

namespace ecm_gwpoly {
namespace {
using ecm_edwards::Integer;
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
#ifdef ECM_GWPOLY_TIMELINE
void log_window(const char *phase,Clock::time_point start,Clock::time_point end){
    using Ns=std::chrono::nanoseconds;
    std::printf("gwpoly-window: phase=%s begin_ns=%lld end_ns=%lld\n",phase,
                static_cast<long long>(std::chrono::duration_cast<Ns>(start.time_since_epoch()).count()),
                static_cast<long long>(std::chrono::duration_cast<Ns>(end.time_since_epoch()).count()));
}
#endif
struct GiantTimings {
    double stepping=0,normalization=0,inverse=0;
    uint64_t inversions=0;
    void merge(const GiantTimings &other){
        stepping+=other.stepping;
        normalization+=other.normalization;
        inverse+=other.inverse;
        inversions+=other.inversions;
    }
};
struct Hit {};
struct ProjectiveReplay {};
struct Saturated : std::runtime_error {using std::runtime_error::runtime_error;};
struct Context;
struct Array {
    gwhandle *gw=nullptr;gwnum *v=nullptr;size_t size=0;bool owned=true;
    Array()=default;
    Array(gwhandle &h,size_t count):gw(&h),size(count){
        if(count && !(v=gwalloc_array(&h,count)))throw std::bad_alloc();
    }
    Array(gwhandle &h,gwnum *data,size_t count):gw(&h),v(data),size(count),owned(false){}
    ~Array(){if(v && owned)gwfree_array(gw,v);}
    Array(const Array &)=delete;Array &operator=(const Array &)=delete;
    Array(Array &&a) noexcept:gw(a.gw),v(a.v),size(a.size),owned(a.owned){a.v=nullptr;a.size=0;}
    Array &operator=(Array &&a) noexcept {if(v && owned)gwfree_array(gw,v);gw=a.gw;v=a.v;size=a.size;owned=a.owned;a.v=nullptr;a.size=0;return *this;}
    gwnum operator[](size_t i)const{return v[i];}
};
using View=std::vector<gwnum>;
View view(const Array &a){return View(a.v,a.v+a.size);}
View reverse(const Array &a){View v=view(a);std::reverse(v.begin(),v.end());return v;}
struct PreparedFold {
    Array f,reciprocal;
};
// The owning worker installs an immutable view for the synchronous call.
// Child contexts on independent tree jobs deliberately keep the stock plan.
thread_local ecm_pm::Rules pm_rules{};
extern "C" __declspec(dllexport) ecm_pm::Rules ecm_gw_polymult_exchange_v1(ecm_pm::Rules next) noexcept {
    return std::exchange(pm_rules,next);
}

struct PolymultScope {
    pmhandle& pm;
    uint32_t two;
    uint64_t team, writes;
    PolymultScope(pmhandle& handle,ecm_pm::Policy policy,size_t length)
        :pm(handle),two(pm.two_pass_start),team(pm.mt_ffts_start),writes(pm.strided_writes_end) {
        if(policy==ecm_pm::toggle_writes)pm.strided_writes_end=length<writes?0:UINT64_MAX;
        if(policy==ecm_pm::shared_fft){pm.two_pass_start=0;pm.mt_ffts_start=1;}
    }
    ~PolymultScope(){pm.two_pass_start=two;pm.mt_ffts_start=team;pm.strided_writes_end=writes;}
};

struct Context {
    struct WorkerPool;
    gwhandle gw{};pmhandle pm{};bool ready=false,pmready=false;
    bool is_worker=false;
    const Options &o;Stats &stats;mpz_srcptr n;mpz_ptr factor;
    std::vector<uint32_t> binary;
    double pack_seconds=0,unpack_seconds=0;
    GiantTimings giant_timing;
    using PlanKey=std::tuple<size_t,size_t,size_t,size_t,int,unsigned,bool,ecm_pm::Policy>;
    std::map<PlanKey,void *> plans;
    std::unique_ptr<WorkerPool> pool;
    Context(const mpz_t modulus,mpz_t f,const Options &opt,Stats &s,size_t max_poly,
            bool preflight=false,size_t max_short_poly=0)
        :o(opt),stats(s),n(modulus),factor(f){
        try {
        ecm_gwnum_isa::ensure_cpu_detected();
        int available_flags=ecm_gwnum_isa::effective_cpu_flags(CPU_FLAGS);
#ifdef ECM_GWPOLY_TEST_NO_AVX512
        // Qualification build: exercise the normal dispatch under an AVX2/FMA3 ceiling.
        available_flags &= ~(CPU_AVX512F | CPU_AVX512PF | CPU_AVX512DQ | CPU_AVX512VL);
#endif
        if ((available_flags & CPU_SSE2) == 0)
            throw std::runtime_error(ecm_gwnum_isa::kSse2DisabledMessage);
        if(o.exponent){Integer m;mpz_set_ui(m.v,1);mpz_mul_2exp(m.v,m.v,o.exponent);mpz_sub_ui(m.v,m.v,1);
            if(!mpz_divisible_p(m.v,n))throw std::runtime_error("GW carrier does not contain actual N");}
        const auto margin=polymult_safety_margin((max_short_poly?max_short_poly:max_poly)+1,max_poly+1)+0.25f;
        const auto setup=[&](unsigned extra,const ecm_gw_fft_layout* layout=nullptr){
            std::lock_guard<std::mutex> lock(ecm_gwnum_isa::gw_setup_mutex());
            gwinit(&gw);ready=true;
            gw.cpu_flags &= available_flags;
            gwset_using_polymult(&gw);gwset_num_threads(&gw,1);gwclear_use_benchmarks(&gw);
            // Select against unreserved capacity. Reserving the polynomial
            // margin subtracts it from EXTRA_BITS; testing it again afterwards
            // would count the same requirement twice.
            gwset_polymult_safety_margin(&gw,0.0f);
            gwset_larger_fftlen_count(&gw,extra);gwset_will_error_check(&gw);
            if(layout){
                gwset_minimum_fftlen(&gw,static_cast<unsigned long>(layout->length));
                gw.bench_pick_nth_fft=layout->ordinal;
            }
            if(o.exponent)return gwsetup(&gw,1.0,2,static_cast<unsigned long>(o.exponent),-1);
            size_t count=0;binary.resize((mpz_sizeinbase(n,2)+31)/32);
            mpz_export(binary.data(),&count,-1,4,0,0,n);
            return gwsetup_general_mod(&gw,binary.data(),static_cast<uint32_t>(count));
        };
        const auto done_gw=[&]{
            std::lock_guard<std::mutex> lock(ecm_gwnum_isa::gw_setup_mutex());
            gwdone(&gw);ready=false;
        };
        unsigned extra=0;
        for(;extra<16;++extra){
            const auto rc=setup(extra);
            if(rc)throw std::runtime_error("GWNUM setup failed: "+std::to_string(rc));
            if(gw_passes_safety_margin(&gw,margin))break;
            done_gw();
        }
        if(!ready)throw std::runtime_error("No safe CPU polynomial FFT length");
        unsigned tuned_ordinal=0;
        if(o.exponent && !gw.ZERO_PADDED_FFT && !gw.GENERAL_MMGW_MOD){
            const auto chosen=std::find_if(o.fft_layouts.begin(),o.fft_layouts.end(),[&](const auto& layout){
                return layout.length==gw.FFTLEN && layout.ordinal && layout.ordinal<=256;
            });
            if(chosen!=o.fft_layouts.end()){
                done_gw();
                if(!setup(0,&*chosen) && !gw.bench_pick_nth_fft && !gw.ZERO_PADDED_FFT && !gw.GENERAL_MMGW_MOD &&
                   gw_same_fft_layout(gw_fft_layout(gw,chosen->ordinal),*chosen) && gw_passes_safety_margin(&gw,margin)){
                    tuned_ordinal=chosen->ordinal;
                }else{
                    done_gw();
                    if(setup(extra) || !gw_passes_safety_margin(&gw,margin))
                        throw std::runtime_error("Cannot restore the default GWNUM coefficient FFT");
                }
            }
        }
        gwerror_checking(&gw,1);
        gwset_polymult_safety_margin(&gw,margin);
        stats.fft_length=gwfftlen(&gw);
        gwfft_description(&gw,stats.fft_description);
#ifdef ECM_GW_FFT_BUILD
        if(tuned_ordinal){
            const auto size=std::strlen(stats.fft_description);
            std::snprintf(stats.fft_description+size,sizeof(stats.fft_description)-size,
                          ", tune_impl=%s/%u",ECM_GW_FFT_BUILD,tuned_ordinal);
        }
#else
        (void)tuned_ordinal;
#endif
        const int planned_flags = (gw.cpu_flags & CPU_AVX) && (available_flags & CPU_AVX512F)
                                 ? available_flags : gw.cpu_flags;
        set_polymult_isa(planned_flags);
        if(preflight)return;
        binary.resize((static_cast<size_t>(gw.bit_length)+31)/32+8);
        gwuser_init_FFT1(&gw);
        polymult_init(&pm,&gw);pmready=true;
        polymult_set_cpu_flags(&pm,available_flags);polymult_set_max_num_threads(&pm,o.threads);
        polymult_default_tuning(&pm,std::max(256,CPU_L2_CACHE_SIZE),std::max(6144,CPU_L3_CACHE_SIZE));
        // polymult launches its own internal tasks. A naked launch_helpers call
        // instead dispatches the caller's user callback, which we do not set.
        set_polymult_isa(pm.cpu_flags);
        }catch(...){
            if(pmready)polymult_done(&pm);
            if(ready){
                std::lock_guard<std::mutex> lock(ecm_gwnum_isa::gw_setup_mutex());
                gwdone(&gw);
            }
            throw;
        }
    }
    void set_polymult_isa(int flags) {
        // Match the upstream HELPER_POLYMULT_LINE dispatch.
        const char* isa = (flags & CPU_AVX512F) ? "AVX-512" : (flags & CPU_FMA3) ? "FMA3" :
                          (flags & CPU_AVX) ? "AVX" : "SSE2";
        std::snprintf(stats.polymult_isa,sizeof(stats.polymult_isa),"%s",isa);
    }
    ~Context();
    WorkerPool& ensure_pool();
    Context(Context &parent,mpz_t f,Stats &s)
        :is_worker(true),o(parent.o),stats(s),n(parent.n),factor(f),binary(parent.binary.size()){
        {
            std::lock_guard<std::mutex> lock(ecm_gwnum_isa::gw_setup_mutex());
            if(gwclone(&gw,&parent.gw))throw std::runtime_error("Cannot clone GWNUM arithmetic context");
            ready=true;
        }
        stats.fft_length=parent.stats.fft_length;
        polymult_init(&pm,&gw);pmready=true;
        polymult_set_cpu_flags(&pm,parent.pm.cpu_flags);polymult_set_max_num_threads(&pm,1);
        polymult_default_tuning(&pm,std::max(256,CPU_L2_CACHE_SIZE),std::max(6144,CPU_L3_CACHE_SIZE));
    }
    void poll(){if(o.stop && o.stop())throw std::runtime_error("CPU Stage2 interrupted");}
    void check(const char *operation="point arithmetic"){
        poll();stats.max_roundoff=std::max(stats.max_roundoff,gw_get_maxerr(&gw));
        const auto error=gw_test_for_error(&gw);
        if(error || stats.max_roundoff>0.40)throw std::runtime_error(std::string("GWNUM arithmetic/roundoff error in ")+operation+
            "; flags="+std::to_string(error)+" maxerr="+std::to_string(stats.max_roundoff)+
            " fft="+std::to_string(stats.fft_length)+"; no NF result");
    }
    void put(const mpz_t z,gwnum out){
        size_t count=0;mpz_export(binary.data(),&count,-1,4,0,0,z);
        if(!count)u64togw(&gw,0,out);else binarytogw(&gw,binary.data(),static_cast<uint32_t>(count),out);
    }
    void get(mpz_t z,gwnum in){
        Array tmp(gw,1);gwunfft(&gw,in,tmp[0]);
        const auto len=gwtobinary(&gw,tmp[0],binary.data(),static_cast<uint32_t>(binary.size()));
        if(len<0)throw std::runtime_error("GWNUM conversion error");
        mpz_import(z,static_cast<size_t>(len),-1,4,0,0,binary.data());mpz_mod(z,z,n);
    }
    void mul(gwnum a,gwnum b,gwnum out){gwmul3(&gw,a,b,out,GWMUL_PRESERVE_S1|GWMUL_PRESERVE_S2);}
    Array constant(uint64_t x){Array a(gw,1);u64togw(&gw,x,a[0]);return a;}
    Array copy(const Array &a){Array b(gw,a.size);for(size_t i=0;i<a.size;++i)gwcopy(&gw,a[i],b[i]);return b;}
    Array preprocess(gwnum *coefficients,size_t count,size_t degree,int options){
        polymult_set_num_threads(&pm,pm.max_num_threads);
        auto *prepared=polymult_preprocess(&pm,coefficients,count,degree,degree,options);
        if(!prepared)throw std::bad_alloc();
        Array result(gw,prepared,count);result.owned=true;
        check("prepare fixed fold polynomial");
        return result;
    }
    const ecm_pm::Sample* sample(ecm_pm::Kind kind,size_t size,size_t source)const {
        for(uint32_t i=0;i<pm_rules.count;++i){
            const auto& row=pm_rules.rows[i];
            const auto& k=row.shape;
            if(k.kind==kind && k.size==size && k.source==source && k.threads==o.threads &&
               bool(k.mersenne)==bool(o.exponent) && k.bits==(o.exponent?o.exponent:mpz_sizeinbase(n,2)) &&
               row.fft_length==stats.fft_length && !std::strncmp(k.layout,stats.fft_description,256) &&
               !std::strncmp(k.isa,stats.polymult_isa,16))return &row;
        }
        return nullptr;
    }
    ecm_pm::Policy policy(ecm_pm::Kind kind,size_t size,size_t source)const {
        using namespace ecm_pm;
        if(!pm_rules.count || pm.num_threads!=o.threads)return standard;
        const auto* row=sample(kind,size,source);
        if(!row || row->policy==standard)return standard;
        // Shared FFTs replace private line buffers. Check the largest
        // possible monic transform, including both implicit coefficients.
        if(row->policy==shared_fft && (kind<monic || size<8192 || o.threads<2 ||
           polymult_fft_size(2*size+2)>=std::min(pm.mt_ffts_start,pm.mt_ffts_end)))return standard;
        if(pm_rules.applied)++*pm_rules.applied;
        return row->policy;
    }
    bool prefer_uncached(size_t length,size_t phi,uint64_t blocks)const {
        const auto* raw=sample(ecm_pm::raw,length,phi);
        const auto* cached=sample(ecm_pm::prepared,length,phi);
        // A tail cannot use this spectrum. Require non-overlapping timings
        // with a 5% lead before relinquishing an admitted cache.
        return raw && cached && blocks>=2 &&
               blocks*raw->max_seconds<.95*(cached->prepare+blocks*cached->min_seconds);
    }
    void product(gwnum *a,size_t a_size,gwnum *b,size_t b_size,gwnum *out,
                 size_t first,size_t count,int operation,gwnum *subtract_from=nullptr,bool prepared_first=false,
                 bool line_parallel=false,ecm_pm::Policy fold_policy=ecm_pm::standard){
        ++stats.polymults;
        polymult_set_num_threads(&pm,a_size+b_size<64 && !line_parallel?1:pm.max_num_threads);
        // GWNUM 31.6's SIMD FMA writer reads the zero-padding words even on
        // unpadded FFTs. Our addends live in GW arrays, whose pointer table
        // must cover that read at the first coefficient. FFT(1) can instead
        // be a separately allocated number in the scaled and MMGW layouts.
        const bool separate_subtract=subtract_from && (gw.GENERAL_MMGW_MOD ||
            (!gw.ZERO_PADDED_FFT && (gw.k!=1.0 || count*sizeof(gwnum)<GW_LARGE_HEADER_SIZE)));
        if(separate_subtract)operation &= ~POLYMULT_FNMADD;
        const int base_options=(operation & POLYMULT_NO_UNFFT) ? operation : operation|POLYMULT_NEXTFFT;
        const auto choice=a_size>=1024 && a_size==b_size && !first && count==a_size &&
            operation==POLYMULT_MULLO && !prepared_first && !subtract_from?
            policy(ecm_pm::low,a_size,a_size):fold_policy;
        std::optional<PolymultScope> scope;
        if(choice!=ecm_pm::standard)scope.emplace(pm,choice,2*a_size);
        auto &plan=plans[{a_size,b_size,count,first,base_options,pm.num_threads,prepared_first,choice}];
        int options=base_options|POLYMULT_SAVE_PLAN;
        if(plan){pm.plan=plan;options|=POLYMULT_USE_PLAN;}
        polymult2(&pm,a,a_size,b,b_size,out,count,separate_subtract?nullptr:subtract_from,0,first,options);
        plan=pm.plan;
        if(separate_subtract){
            for(size_t i=0;i<count;++i)
                gwsub3o(&gw,subtract_from[i],out[i],out[i],GWADD_FORCE_NORMALIZE);
        }
        check("polynomial convolution");
    }
    Array convolution(View a,View b,size_t first,size_t count,const Array *subtract_from=nullptr){
        if(a.empty() || b.empty() || !count)throw std::runtime_error("Empty polynomial multiplication");
        Array out(gw,count);
        const int operation=POLYMULT_MULMID|(subtract_from?POLYMULT_FNMADD:0);
        product(a.data(),a.size(),b.data(),b.size(),out.v,first,count,operation,
                subtract_from?subtract_from->v:nullptr);
        return out;
    }
    void monic_coefficients(gwnum *a,size_t a_degree,gwnum *b,size_t b_degree,gwnum *out,bool defer,
                            bool negate_monic=false,bool line_parallel=false){
        const size_t degree=a_degree+b_degree;
        ++stats.polymults;
        polymult_set_num_threads(&pm,degree<64 && !line_parallel?1:pm.max_num_threads);
        const int monic=negate_monic?POLYMULT_INVEC1_MONIC_NEGATE|POLYMULT_INVEC2_MONIC_NEGATE:
            POLYMULT_INVEC1_MONIC|POLYMULT_INVEC2_MONIC;
        const int base_options=monic|(defer?POLYMULT_NO_UNFFT:POLYMULT_NEXTFFT);
        const auto choice=a_degree>=1024 && a_degree==b_degree && !defer && !negate_monic?
            policy(ecm_pm::monic,a_degree,a_degree):ecm_pm::standard;
        std::optional<PolymultScope> scope;
        if(choice!=ecm_pm::standard)scope.emplace(pm,choice,degree);
        auto &plan=plans[{a_degree,b_degree,degree,0,base_options,static_cast<unsigned>(pm.num_threads),false,choice}];
        int options=base_options|POLYMULT_SAVE_PLAN;
        if(plan){pm.plan=plan;options|=POLYMULT_USE_PLAN;}
        polymult(&pm,a,a_degree,b,b_degree,out,degree,options);
        plan=pm.plan;
        check("monic polynomial product");
    }
    void monic_product(const Array &a,const Array &b,Array &out,bool defer=false){
        monic_coefficients(a.v,a.size-1,b.v,b.size-1,out.v,defer);
        u64togw(&gw,1,out[a.size+b.size-2]);
    }
    Array convolution(const Array &a,const Array &b){return convolution(view(a),view(b),0,a.size+b.size-1);}
    Array scaled_remainder(const Array &h,const Array &inv){
        // rev_P(H) starts with P-|H| zero coefficients. Truncation leaves
        // only |H| useful outputs; write them directly in descent order.
        Array scaled(gw,inv.size);
        auto input=reverse(h);
        View output(scaled.v,scaled.v+h.size);
        std::reverse(output.begin(),output.end());
        product(input.data(),h.size,inv.v,h.size,output.data(),0,h.size,POLYMULT_MULLO);
        for(size_t i=h.size;i<scaled.size;++i)u64togw(&gw,0,scaled[i]);
        return scaled;
    }
    Array scaled_prepared_remainder(Array h,const Array &reciprocal){
        // For full H, the high half of H * rev(inv) gives the same
        // coefficients in descent order. The reciprocal's leading one
        // is implicit, just as in a full-block quotient.
        product(reciprocal.v,h.size-1,h.v,h.size,h.v,0,h.size,
                    POLYMULT_INVEC1_MONIC|POLYMULT_MULHI,nullptr,true);
        return h;
    }
    void scaled_children(Array &parent,const Array &left,const Array &right,size_t a,size_t b){
        // Both circular products use the same transformed parent. Wrapped
        // coefficients lie below each requested high interval. Like the
        // upstream F descent the outputs may occupy the parent's own row.
        constexpr int child=POLYMULT_INVEC2_MONIC|POLYMULT_CIRCULAR|POLYMULT_MULHI;
        polymult_arg args[2]={{right.v,b,parent.v,a,nullptr,parent.size,0,child},
                              {left.v,a,parent.v+a,b,nullptr,parent.size,0,child}};
        polymult_set_num_threads(&pm,parent.size+std::max(a,b)<64?1:pm.max_num_threads);
        // Negative tag distinguishes these two-product plans from product().
        auto &plan=plans[{a,b,parent.size,0,-1,pm.num_threads,false,ecm_pm::standard}];
        int options=POLYMULT_NEXTFFT|POLYMULT_SAVE_PLAN;
        if(plan){pm.plan=plan;options|=POLYMULT_USE_PLAN;}
        polymult_several(&pm,parent.v,parent.size,args,2,options);
        plan=pm.plan;stats.polymults+=2;check("scaled polynomial descent");
    }
    Array inverse(View f,size_t count){
        // F*g = 1 + X^known * error (mod X^(known+extra)). The existing
        // inverse stays in place; only -g*error mod X^extra is appended.
        Array g(gw,count);u64togw(&gw,1,g[0]);
        for(size_t known=1;known<count;){
            const auto extra=std::min(known,count-known);
            Array error(gw,extra);
            product(f.data(),std::min(f.size(),known+extra),g.v,known,
                    error.v,known,extra,POLYMULT_MULMID);
            product(g.v,extra,error.v,extra,g.v+known,0,extra,POLYMULT_MULLO|POLYMULT_INVEC2_NEGATE);
            known+=extra;
        }
        return g;
    }
    Array remainder(const Array &t,const Array &f,const Array &inv){
        const size_t degree=f.size-1;
        if(t.size<=degree)return copy(t);
        const size_t k=t.size-degree;auto rt=reverse(t);rt.resize(k);auto rv=view(inv);rv.resize(k);
        auto qr=convolution(rt,rv,0,k);auto q=reverse(qr);
        // The monic term of F contributes only at degree and above.
        return convolution(q,View(f.v,f.v+degree),0,degree,&t);
    }

    bool supports_deferred_h_fold() const {
        return o.exponent && gw.k==1.0 && !gw.GENERAL_MOD && !gw.GENERAL_MMGW_MOD &&
            !gw.ZERO_PADDED_FFT && !gw.NEGACYCLIC_FFT;
    }
    bool use_deferred_h_fold(size_t degree) const {
        if(!supports_deferred_h_fold() || degree*sizeof(gwnum)<GW_LARGE_HEADER_SIZE)return false;
        // A low remainder coefficient sums products from both H*G and Q*F.
        const auto required=polymult_safety_margin(2*(degree+1),2*(degree+1))+0.25f;
        return gw.EXTRA_BITS/2.0f+gw.polymult_safety_margin>required;
    }
    void fold(Array &h,Array &workspace,size_t g_degree,const Array &f,View &reciprocal,bool defer_low,
              View *projective=nullptr,const PreparedFold *prepared=nullptr){
        const size_t degree=workspace.size-1;
        auto *g=projective?projective->data():workspace.v;
        if(!h.size){
            if(g_degree<degree){
                h=copy(Array(gw,g,g_degree+1));
            }else{
                h=Array(gw,degree);
                // Equal degrees make the quotient the leading coefficient of G.
                for(size_t i=0;i<degree;++i){
                    if(projective){
                        mul(f[i],g[g_degree],h[i]);
                        gwsub3o(&gw,g[i],h[i],h[i],GWADD_FORCE_NORMALIZE);
                    }else gwsub3o(&gw,g[i],f[i],h[i],GWADD_FORCE_NORMALIZE);
                }
                check("first polynomial fold");
            }
            return;
        }

        auto fold_policy=ecm_pm::standard;
        if(degree>=1024 && pm_rules.count && !projective && !defer_low && !prepared && g_degree==degree){
            polymult_set_num_threads(&pm,pm.max_num_threads);
            fold_policy=policy(ecm_pm::fold,degree,degree);
        }
        // Use the two existing buffers for the low and high parts of H*G.
        // Even for a short G block, workspace has degree+1 allocated slots.
        View coefficients(degree+g_degree);
        std::copy_n(workspace.v,degree,coefficients.begin());
        std::copy_n(h.v,g_degree,coefficients.begin()+degree);
        // On a cyclic k=1 transform the low products already have the
        // Fourier scaling expected of the next FNMADD addend. Reserve
        // enough headroom to subtract two sums of coefficient products.
        if(o.check)std::printf("gwpoly-fold: deferred_low=%d\n",defer_low);
        product(g,g_degree+unsigned(projective!=nullptr),h.v,degree,coefficients.data(),0,degree+g_degree,
                     (projective?0:POLYMULT_INVEC1_MONIC)|(defer_low?POLYMULT_NO_UNFFT:0),nullptr,false,false,fold_policy);
        if(defer_low){
            poly_unfft_fft_coefficients(&pm,h.v,g_degree);
            check("polynomial quotient input normalization");
        }

        // Q is the high g_degree coefficients of the product of the high
        // block and the reversed truncated reciprocal. Its leading one is
        // implicit. When g_degree=1 the high block already equals Q.
        const bool prepared_block=prepared && prepared->f.size && g_degree==degree;
        if(prepared_block)
            product(prepared->reciprocal.v,degree-1,h.v,degree,
                    h.v,0,degree,POLYMULT_INVEC1_MONIC|POLYMULT_MULHI,nullptr,true);
        else if(g_degree>1)
            product(h.v,g_degree,reciprocal.data()+degree-g_degree,g_degree-1,
                         h.v,0,g_degree,POLYMULT_INVEC2_MONIC|POLYMULT_MULHI,nullptr,false,false,fold_policy);
        // Only the low coefficients of F can contribute here. Keep the
        // low H*G block intact as the FMA input and overwrite the quotient.
        if(prepared_block)
            product(prepared->f.v,degree,h.v,degree,h.v,0,degree,
                    POLYMULT_MULLO|POLYMULT_FNMADD,workspace.v,true);
        else
            product(h.v,g_degree,f.v,degree,h.v,0,degree,
                    POLYMULT_MULLO|POLYMULT_FNMADD,workspace.v,false,false,fold_policy);
    }
    void divisor(gwnum z){
        Integer v;get(v.v,z);mpz_gcd(factor,v.v,n);
        if(mpz_cmp_ui(factor,1)>0 && mpz_cmp(factor,n)<0)throw Hit{};
    }
};
struct Tree {
    size_t lo,hi;Array polynomial;
    std::unique_ptr<Tree> left,right;
    std::vector<Array> rows;
    explicit Tree(size_t a,size_t b):lo(a),hi(b){}
};
std::unique_ptr<Tree> retained_ftree(Context &,const Array &,size_t,size_t,bool need_root=true,std::vector<Array> rows={});
void descend_retained(Context &c,const Tree &t,Array &values);
void descend_split(Context &c,const Tree &t,Array &values,gwnum scratch){
    const auto a=t.left->hi-t.left->lo,b=t.right->hi-t.right->lo;
    Array s(c.gw,values.v+t.lo,a+b);
    if(a==1 && b==1){
        // High coefficient of S*(X-r) mod X^2-1 equals S0-r*S1.
        // Hold the first result until both overlapping inputs have been read.
        gwmuladd4(&c.gw,s[1],t.right->polynomial[0],s[0],scratch,GWMUL_FFT_S13);
        gwmuladd4(&c.gw,s[1],t.left->polynomial[0],s[0],values[t.lo+1],0);
        gwcopy(&c.gw,scratch,values[t.lo]);
        c.check("scaled leaf pair");
        return;
    }
    c.scaled_children(s,t.left->polynomial,t.right->polynomial,a,b);
}
void descend_node(Context &c,const Tree &t,Array &values,const Array *roots,gwnum scratch,double &rebuild_seconds,std::vector<Array> *sibling_rows=nullptr){
    if(!t.left){
        if(t.hi-t.lo==1)return;
        if(!roots)throw std::logic_error("Missing roots for F subtree rebuild");
        // The parent remainder is already available. Only F polynomials
        // strictly below this checkpoint are consumed by descent.
        const auto start=Clock::now();
        auto segment=retained_ftree(c,*roots,t.lo,t.hi,false,
                                    sibling_rows ? std::move(*sibling_rows) : std::vector<Array>{});
        rebuild_seconds+=seconds(start);
        if(c.o.threads>1 && !c.is_worker)descend_retained(c,*segment,values);
        else descend_node(c,*segment,values,roots,scratch,rebuild_seconds);
        if(sibling_rows)*sibling_rows=std::move(segment->rows);
        return;
    }
    descend_split(c,t,values,scratch);
    // Equally sized checkpoint siblings rebuild the same row layout.
    // Release the spare before returning to their parent's caller.
    std::vector<Array> spare;
    auto *reuse=(roots && t.left->hi-t.left->lo==t.right->hi-t.right->lo && !t.left->left && !t.right->left) ? &spare : nullptr;
    descend_node(c,*t.left,values,roots,scratch,rebuild_seconds,reuse);
    descend_node(c,*t.right,values,roots,scratch,rebuild_seconds,reuse);
}
double descend(Context &c,const Tree &t,Array &values,const Array *roots=nullptr){
    if(!roots && c.o.threads>1 && !c.is_worker){
        descend_retained(c,t,values);
        return 0;
    }
    Array scratch(c.gw,1);
    double rebuild_seconds=0;
    descend_node(c,t,values,roots,scratch[0],rebuild_seconds);
    return rebuild_seconds;
}
void denominator_product(Context &c,gwnum *x,gwnum *z,size_t count,gwnum product){
    // Multiply each numerator by the preceding denominators while their
    // product is live. Keep the denominator values for factor recovery.
    auto &gw=c.gw;
    gwcopy(&gw,z[0],product);
    for(size_t i=1;i<count;++i){
        gwmul3(&gw,product,x[i],x[i],GWMUL_FFT_S1|GWMUL_STARTNEXTFFT);
        gwmul3(&gw,product,z[i],product,GWMUL_FFT_S2|GWMUL_STARTNEXTFFT);
    }
}
void apply_denominator_inverse(Context &c,gwnum *x,gwnum *z,size_t count,gwnum inverse){
    auto &gw=c.gw;
    for(size_t i=count-1;i>0;--i){
        gwmul3(&gw,inverse,x[i],x[i],GWMUL_FFT_S1);
        gwmul3(&gw,inverse,z[i],inverse,GWMUL_STARTNEXTFFT);
    }
    gwmul3(&gw,inverse,x[0],x[0],0);
    c.check("batch point normalization");
}

// Skip whole groups of units before resolving a failing product in leaf order.
// A saturated group may contain proper factors in either half.
void recover_product_factor(Context &c,gwnum *values,size_t count){
    constexpr size_t group_size=32;
    Array product(c.gw,1);
    Integer value,gcd;
    const auto search=[&](const auto &self,gwnum *first,size_t size)->void {
        if(size==1){c.divisor(first[0]);return;}
        gwcopy(&c.gw,first[0],product[0]);
        for(size_t i=1;i<size;++i)c.mul(product[0],first[i],product[0]);
        c.check("factor recovery product");
        c.get(value.v,product[0]);
        mpz_gcd(gcd.v,value.v,c.n);
        if(mpz_cmp_ui(gcd.v,1)==0)return;
        const auto middle=size/2;
        self(self,first,middle);
        self(self,first+middle,size-middle);
    };
    for(size_t offset=0;offset<count;offset+=group_size){
        c.poll();
        search(search,values+offset,std::min(group_size,count-offset));
    }
}

void invert_denominator_product(Context &c,mpz_ptr result,mpz_srcptr product,gwnum *z,size_t count,
                                GiantTimings *timing){
    const auto start=timing?Clock::now():Clock::time_point{};
    const bool invertible=mpz_invert(result,product,c.n)!=0;
    if(timing){
        timing->inverse+=seconds(start);
        ++timing->inversions;
    }
    if(!invertible){
        recover_product_factor(c,z,count);
        throw Saturated("Saturated point denominator; no NF result");
    }
}
Array invert_lane_products(Context &c,const Array &products,gwnum *z,size_t count,bool negate,
                           GiantTimings *timing=nullptr){
    const auto start=Clock::now();
    const auto previous_inverse_time=timing?timing->inverse:0.0;
    // Prefix products can stay in the GW carrier, which is a multiple of N.
    // Only the complete product has to be converted for inversion modulo N.
    Array prefixes(c.gw,products.size),remaining(c.gw,1);
    gwcopy(&c.gw,products[0],prefixes[0]);
    for(size_t i=1;i<products.size;++i)c.mul(prefixes[i-1],products[i],prefixes[i]);
    c.check("giant lane denominator products");
    Integer product,inverse;
    c.get(product.v,prefixes[products.size-1]);
    invert_denominator_product(c,inverse.v,product.v,z,count,timing);
    if(negate)mpz_sub(inverse.v,c.n,inverse.v);
    c.put(inverse.v,remaining[0]);
    for(size_t i=products.size-1;i>0;--i){
        c.mul(prefixes[i-1],remaining[0],prefixes[i]);
        c.mul(products[i],remaining[0],remaining[0]);
    }
    gwcopy(&c.gw,remaining[0],prefixes[0]);
    c.check("giant lane denominator inverses");
    if(timing)timing->normalization+=seconds(start)-(timing->inverse-previous_inverse_time);
    return prefixes;
}
struct Point {gwnum x,z;};
struct Points {
    Context &c;Array work;
    explicit Points(Context &context):c(context),work(c.gw,12){}
    void copy(Point a,Point b){gwcopy(&c.gw,a.x,b.x);gwcopy(&c.gw,a.z,b.z);}
    void dbl(Point p,Point out,gwnum a24){
        auto &h=c.gw;auto &t=work;
        gwaddsub4o(&h,p.x,p.z,t[0],t[1],GWADD_MUL_INPUT);
        c.mul(t[0],t[0],t[2]);c.mul(t[1],t[1],t[3]);
        gwsub3o(&h,t[2],t[3],t[4],GWADD_MUL_INPUT);
        c.mul(t[4],a24,t[5]);gwadd3o(&h,t[3],t[5],t[6],GWADD_MUL_INPUT);
        c.mul(t[2],t[3],out.x);c.mul(t[4],t[6],out.z);
    }
    void add(Point p,Point q,Point difference,Point out){
        auto &h=c.gw;auto &t=work;
        gwaddsub4o(&h,p.x,p.z,t[0],t[1],GWADD_MUL_INPUT);
        gwaddsub4o(&h,q.x,q.z,t[2],t[3],GWADD_MUL_INPUT);
        c.mul(t[0],t[3],t[4]);c.mul(t[1],t[2],t[5]);
        gwaddsub4o(&h,t[4],t[5],t[6],t[7],GWADD_SQUARE_INPUT);
        c.mul(t[6],t[6],t[8]);c.mul(t[7],t[7],t[9]);
        c.mul(t[8],difference.z,t[10]);c.mul(t[9],difference.x,t[11]);
        gwcopy(&h,t[10],out.x);gwcopy(&h,t[11],out.z);
    }
    void add_fused(Point p,Point q,Point difference,Point out){
        auto &gw=c.gw;
        // These inputs belong to this worker and may keep their forward FFTs.
        // The two squares omit the same factor of four in the projective output.
        gwmulmulsub5(&gw,p.x,q.z,p.z,q.x,out.z,GWMUL_FFT_S1234|GWMUL_STARTNEXTFFT);
        gwmulmulsub5(&gw,p.x,q.x,p.z,q.z,out.x,GWMUL_STARTNEXTFFT);
        gwsquare2(&gw,out.z,out.z,GWMUL_STARTNEXTFFT);
        gwsquare2(&gw,out.x,out.x,GWMUL_STARTNEXTFFT);
        gwmul3(&gw,out.z,difference.x,out.z,GWMUL_FFT_S2|GWMUL_STARTNEXTFFT);
        gwmul3(&gw,out.x,difference.z,out.x,GWMUL_FFT_S2|GWMUL_STARTNEXTFFT);
    }
    void ladder(Point p,uint64_t k,Point out,gwnum a24,Point* successor=nullptr){
        if(!k){
            u64togw(&c.gw,1,out.x);u64togw(&c.gw,0,out.z);
            if(successor)copy(p,*successor);
            return;
        }
        Array storage(c.gw,6);Point a{storage[0],storage[1]},b{storage[2],storage[3]},t{storage[4],storage[5]};
        copy(p,a);dbl(p,b,a24);
        uint64_t bit=1;while(bit<=k/2)bit<<=1;
        for(bit>>=1;bit;bit>>=1){
            if(k&bit){add(a,b,p,t);dbl(b,b,a24);copy(t,a);}
            else {add(a,b,p,t);dbl(a,a,a24);copy(t,b);}
        }
        copy(a,out);
        if(successor)copy(b,*successor);
    }
    static void normalize(Context &c,gwnum *x,gwnum *z,size_t count,bool negate=false,GiantTimings *timing=nullptr){
        const auto start=timing?Clock::now():Clock::time_point{};
        const auto previous_inverse_time=timing?timing->inverse:0.0;
        Array prefix(c.gw,1);
        denominator_product(c,x,z,count,prefix[0]);
        Integer product,inv;c.get(product.v,prefix[0]);
        invert_denominator_product(c,inv.v,product.v,z,count,timing);
        // Giant leaves use X - x/z. Negate the shared inverse once per batch.
        if(negate)mpz_sub(inv.v,c.n,inv.v);
        c.put(inv.v,prefix[0]);
        apply_denominator_inverse(c,x,z,count,prefix[0]);
        if(timing)timing->normalization+=seconds(start)-(timing->inverse-previous_inverse_time);
    }
};
struct Context::WorkerPool {
    struct Worker {
        Integer factor;Stats stats{};Context context;std::exception_ptr error;
        explicit Worker(Context &p):context(p,factor.v,stats){}
    };
    Context &parent;
    size_t max_workers=1;
    std::vector<std::unique_ptr<Worker>> workers;
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::function<void(Context&, size_t)> task;
    size_t active_workers=0;
    size_t remaining=0;
    uint64_t generation=0;
    bool stopping=false;

    explicit WorkerPool(Context &p, size_t n):parent(p),max_workers(std::max<size_t>(1,n)){
        workers.reserve(max_workers);
        for(size_t i=0;i<max_workers;++i)workers.push_back(std::make_unique<Worker>(parent));
        threads.reserve(max_workers-1);
        try {
            for(size_t i=1;i<max_workers;++i){
                threads.emplace_back([this,i]{loop(i);});
            }
        } catch(...) {
            shutdown();
            throw;
        }
    }
    void loop(size_t id){
        uint64_t seen=0;
        for(;;){
            std::unique_lock<std::mutex> lock(mutex);
            cv_work.wait(lock,[&]{return stopping || generation!=seen;});
            if(stopping)return;
            seen=generation;
            const bool run=id<active_workers;
            lock.unlock();
            if(run){
                try{task(workers[id]->context,id);}
                catch(...){workers[id]->error=std::current_exception();}
                lock.lock();
                if(--remaining==0)cv_done.notify_one();
            }
        }
    }
    void shutdown(){
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping=true;
        }
        cv_work.notify_all();
        for(auto &t:threads)if(t.joinable())t.join();
        threads.clear();
        for(auto &w:workers){
            if(w){
                if(parent.gw.GENERAL_MMGW_MOD)
                    parent.stats.max_roundoff=std::max(parent.stats.max_roundoff,gw_get_maxerr(&w->context.gw));
                gwclone_merge_stats(&parent.gw,&w->context.gw);
            }
        }
        workers.clear();
    }
    ~WorkerPool(){shutdown();}

    template<class Fn> void dispatch(size_t count, Fn &&fn){
        const size_t n=std::min(count,max_workers);
        for(size_t i=0;i<n;++i){
            workers[i]->error=nullptr;
            workers[i]->stats.polymults=0;
            workers[i]->context.giant_timing={};
        }
        if(n>1){
            {
                std::lock_guard<std::mutex> lock(mutex);
                task=[&](Context &w, size_t idx){fn(w,idx);};
                active_workers=n;
                remaining=n-1;
                ++generation;
            }
            cv_work.notify_all();
        }
        try{fn(workers[0]->context,0);}
        catch(...){workers[0]->error=std::current_exception();}
        if(n>1){
            std::unique_lock<std::mutex> lock(mutex);
            cv_done.wait(lock,[&]{return remaining==0;});
            task=nullptr;
        }
        Worker *hit=nullptr;
        std::exception_ptr saturated,failure;
        for(size_t i=0;i<n;++i){
            auto &worker=workers[i];
            parent.stats.max_roundoff=std::max(parent.stats.max_roundoff,gw_get_maxerr(&worker->context.gw));
            if(const auto err=gw_test_for_error(&worker->context.gw); err && !failure){
                failure=std::make_exception_ptr(std::runtime_error(
                    std::string("GWNUM arithmetic error in parallel worker; flags=")+std::to_string(err)));
            }
            parent.stats.polymults+=std::exchange(worker->stats.polymults,0);
            parent.giant_timing.merge(std::exchange(worker->context.giant_timing,{}));
            if(!worker->error)continue;
            try{std::rethrow_exception(worker->error);}
            catch(const Hit &){if(!hit)hit=worker.get();}
            catch(const Saturated &){if(!saturated)saturated=worker->error;}
            catch(...){if(!failure)failure=worker->error;}
        }
        if(failure)std::rethrow_exception(failure);
        parent.check("parallel worker merge");
        if(hit){mpz_set(parent.factor,hit->factor.v);throw Hit{};}
        if(saturated)std::rethrow_exception(saturated);
    }
};

Context::~Context(){
    pool.reset();
    if(pmready)polymult_done(&pm);
    for(auto &plan:plans)std::free(plan.second);
    if(ready){
        std::lock_guard<std::mutex> lock(ecm_gwnum_isa::gw_setup_mutex());
        gwdone(&gw);
    }
}
Context::WorkerPool& Context::ensure_pool(){
    if(!pool)pool=std::make_unique<WorkerPool>(*this,std::max<size_t>(1,o.threads));
    return *pool;
}

size_t point_workers(const Context &c,size_t count,size_t min_chunk){
    if(c.is_worker || c.o.threads<=1)return 1;
    return std::min<size_t>(c.o.threads,std::max<size_t>(1,count/min_chunk));
}
template<class Function> void parallel_points(Context &parent,size_t count,Function function,size_t min_chunk=256){
    const size_t threads=point_workers(parent,count,min_chunk);
    if(threads==1){
        function(parent,0,count);
        parent.check("point worker");
        return;
    }
    parent.ensure_pool().dispatch(threads,[&](Context &worker,size_t i){
        function(worker,count*i/threads,count*(i+1)/threads);
    });
}
constexpr size_t batched_tree_jobs=128;
constexpr size_t parallel_tree_min_fft=12288;
template<class Function> void tree_jobs(Context &c,size_t count,Function function,bool line_parallel=false){
    // Select the number of workers from the row's work. With a persistent
    // worker pool, cross-node parallelism beats threaded short polymults
    // whenever there is at least one node per thread.
    if(line_parallel || c.is_worker || c.o.threads<=1)function(c,0,count);
    else if(count>=c.o.threads)parallel_points(c,count,function,1);
    else function(c,0,count);
}
bool gtree_parallel_lines(const Context &c,size_t jobs,size_t width){
    // Sparse levels leave workers idle. Reuse the root polymult pool for one
    // product at a time, including a short sibling whose degree normally
    // falls below the threaded cutoff.
    return c.stats.fft_length>=262144 && width>=16 && jobs>1 && jobs<c.o.threads &&
           (jobs<=3 || jobs<=c.o.threads/2);
}
View projective_gtree(Context &c,const Array &x,const Array &z){
    const auto count=x.size;
    View row(2*count);
    for(size_t i=0;i<count;++i){row[2*i]=x[i];row[2*i+1]=z[i];}
    const auto merge=[&](Context &worker,size_t start,size_t width,size_t last,bool line_parallel=false){
        const auto middle=start+width;
        const auto right=std::min(width,last-middle);
        worker.product(row.data()+2*start,width+1,row.data()+2*middle,right+1,
                       row.data()+2*start,0,width+right+1,0,nullptr,false,line_parallel);
    };
    size_t first_width=1;
    if(count>=2 && (c.gw.cpu_flags & (CPU_AVX512F|CPU_FMA3))){
        // (a+bT)(d+eT). One fused multiply-add computes the middle
        // coefficient; the two endpoint products can overwrite their inputs.
        const auto pairs=[&](Context &worker,gwnum middle,size_t first,size_t last){
            const auto temporary=middle;
            for(size_t offset=first;offset+1<last;offset+=2){
                auto *v=row.data()+2*offset;
                gwmulmuladd5(&worker.gw,v[0],v[3],v[1],v[2],middle,
                             GWMUL_FFT_S1234|GWMUL_STARTNEXTFFT);
                gwmul3(&worker.gw,v[0],v[2],v[0],GWMUL_STARTNEXTFFT);
                gwmul3(&worker.gw,v[1],v[3],v[2],GWMUL_STARTNEXTFFT);
                // The left linear coefficient is dead after these products.
                std::swap(middle,v[1]);
            }
            if(first+1<last){
                // Return the first result to the tile's input storage so
                // every coefficient outlives the worker's temporary.
                gwcopy(&worker.gw,temporary,middle);
                row[2*first+1]=middle;
            }
        };
        // Reuse the same worker contexts and polymult plans for the lower
        // levels. Power-of-two tiles keep the original pairing and tail.
        size_t tile=2;
        if(c.stats.fft_length>=1048576 && c.o.threads>1){
            while(tile<32 && count/(2*tile)>=c.o.threads)tile*=2;
        }
        const auto tiles=tile==2?count/2:(count+tile-1)/tile;
        tree_jobs(c,tiles,[&](Context &worker,size_t begin,size_t end){
            Array middle(worker.gw,1);
            for(size_t i=begin;i<end;++i){
                const auto first=i*tile,last=std::min(count,first+tile);
                pairs(worker,middle[0],first,last);
                for(size_t width=2;width<last-first;width*=2)
                    for(size_t offset=first;offset+width<last;offset+=2*width)
                        merge(worker,offset,width,last);
            }
            worker.check("projective G tree tiles");
        });
        first_width=tile;
    }
    for(size_t width=first_width;width<count;width*=2){
        const auto jobs=(count+width-1)/(2*width);
        const bool line_parallel=gtree_parallel_lines(c,jobs,width);
        tree_jobs(c,jobs,[&](Context &worker,size_t begin,size_t end){
            for(size_t i=begin;i<end;++i)merge(worker,2*width*i,width,count,line_parallel);
        },line_parallel);
    }
    row.resize(count+1);
    return row;
}
void descend_retained(Context &c,const Tree &t,Array &values){
    if(!t.left)return;
    std::vector<const Tree*> level{&t},next;
    // Use threaded polymults on the very top sparse levels; as soon as we have
    // enough disjoint subtrees to saturate every worker, hand whole subtrees to
    // the persistent worker pool for cache-hot DFS with zero level barriers.
    const bool pow2_threads=(c.o.threads & (c.o.threads-1))==0;
    const size_t target_subtrees=c.o.threads<=1?1:(pow2_threads?c.o.threads:2*c.o.threads);
    Array top_scratch(c.gw,1);
    while(!level.empty()){
        if(!c.is_worker && c.o.threads>1 && level.size()>=target_subtrees){
            std::atomic<size_t> cursor{0};
            const size_t total=level.size();
            c.ensure_pool().dispatch(std::min(total,static_cast<size_t>(c.o.threads)),[&](Context &worker,size_t){
                Array scratch(worker.gw,1);
                double dummy_rebuild=0;
                for(;;){
                    const size_t i=cursor.fetch_add(1,std::memory_order_relaxed);
                    if(i>=total)break;
                    descend_node(worker,*level[i],values,nullptr,scratch[0],dummy_rebuild);
                }
            });
            return;
        }
        for(const auto *node:level)descend_split(c,*node,values,top_scratch[0]);
        next.clear();
        for(const auto *node:level){
            if(node->left->left)next.push_back(node->left.get());
            if(node->right->left)next.push_back(node->right.get());
        }
        level.swap(next);
    }
}
void tree_layout(size_t lo,size_t hi,size_t depth,std::vector<size_t> &sizes){
    if(sizes.size()<=depth)sizes.resize(depth+1);
    sizes[depth]+=hi-lo;
    if(hi-lo>1){const auto mid=lo+(hi-lo)/2;tree_layout(lo,mid,depth+1,sizes);tree_layout(mid,hi,depth+1,sizes);}
}
std::unique_ptr<Tree> tree_skeleton(Context &c,size_t lo,size_t hi,size_t depth,std::vector<Array> &rows,
                                    std::vector<size_t> &offsets,std::vector<std::vector<Tree *>> &levels){
    auto t=std::make_unique<Tree>(lo,hi);
    if(rows[depth].size){
        const auto count=depth==0?rows[0].size:hi-lo;
        t->polynomial=Array(c.gw,rows[depth].v+offsets[depth],count);
        offsets[depth]+=count;
    }
    levels[depth].push_back(t.get());
    if(hi-lo>1){const auto mid=lo+(hi-lo)/2;
        t->left=tree_skeleton(c,lo,mid,depth+1,rows,offsets,levels);
        t->right=tree_skeleton(c,mid,hi,depth+1,rows,offsets,levels);}
    return t;
}
std::unique_ptr<Tree> product_tree(Context &c,const Array &roots,size_t lo,size_t hi,Array *workspace=nullptr,bool negative_roots=false){
    const size_t count=hi-lo, row_size=count+1;
    if(workspace && workspace->size<row_size)
        throw std::runtime_error("G tree workspace too small");
    auto t=std::make_unique<Tree>(lo,hi);
    t->polynomial=workspace?Array(c.gw,workspace->v,row_size):Array(c.gw,row_size);
    gwnum *row=t->polynomial.v;
    // (X-x)(X-y) = X^2 - (x+y)X + xy.
    const bool in_place=roots.v+lo==row;
    auto pair_roots=[&](Context &worker,Array &sum,size_t first,size_t last){
        for(size_t offset=first;offset<last;offset+=2){
            const auto x=roots[lo+offset];
            if(offset+1==count){
                if(!in_place)gwcopy(&worker.gw,x,row[offset]);
                if(!negative_roots)gwsmallmul(&worker.gw,-1,row[offset]);
            }else if(negative_roots){
                // Keep the sum before overwriting either signed affine input.
                const auto y=roots[lo+offset+1];
                gwadd3o(&worker.gw,x,y,sum[0],GWADD_FORCE_NORMALIZE);
                gwmul3(&worker.gw,x,y,row[offset],GWMUL_STARTNEXTFFT);
                gwfft(&worker.gw,sum[0],row[offset+1]);
                if(!(offset&255))worker.check("G leaf pairs");
            }else if(in_place){
                worker.monic_coefficients(row+offset,1,row+offset+1,1,row+offset,false,true);
            }else{
                const auto y=roots[lo+offset+1];
                worker.mul(x,y,row[offset]);
                gwadd3o(&worker.gw,x,y,row[offset+1],GWADD_FORCE_NORMALIZE);
                gwsmallmul(&worker.gw,-1,row[offset+1]);
            }
        }
    };
    const auto merge=[&](Context &worker,size_t offset,size_t width,size_t last,bool defer,bool line_parallel=false){
        if(last-offset<=width)return;
        const size_t right=std::min(width,last-offset-width);
        worker.monic_coefficients(row+offset+width,right,row+offset,width,row+offset,defer,false,line_parallel);
    };

    // Finish the lower levels of each signed G tile while its coefficients
    // are cache-local. Whole-curve tests qualified blocks through 20160
    // roots; larger blocks keep batched level normalization.
    constexpr size_t max_tiled_roots=20160;
    size_t tile=2;
    constexpr size_t wide_tile_roots=32;
    const bool serial_tiles=negative_roots && c.o.threads==1 && count<=max_tiled_roots;
    const bool cache_local_merges=serial_tiles && c.stats.fft_length<=4096 &&
        CPU_L2_CACHE_SIZE>=1024 && (c.gw.cpu_flags & CPU_AVX512F);
    // Multi-threaded cache-local tiling: let each persistent worker finish an
    // L2-resident tile of linear pairs and lower merges without level barriers.
    const bool parallel_tiles=negative_roots && !c.is_worker && c.o.threads>1 &&
        ((c.stats.fft_length>=65536 && count/wide_tile_roots>=c.o.threads && (count+3)/4<batched_tree_jobs) ||
         (c.stats.fft_length<65536 && count>=4*c.o.threads));
    if(serial_tiles){
        const auto bytes_per_root=gwnum_size(&c.gw)+64;
        const size_t max_tile=cache_local_merges?64:32;
        const size_t cache_budget=cache_local_merges?512*1024:256*1024;
        while(tile<max_tile && 2*tile*bytes_per_root<=cache_budget)tile*=2;
    }
    if(parallel_tiles){
        if(c.stats.fft_length>=65536){
            tile=wide_tile_roots;
        }else{
            const auto bytes_per_root=gwnum_size(&c.gw)+64;
            const size_t cache_budget=std::max<size_t>(256*1024,static_cast<size_t>(CPU_L2_CACHE_SIZE)*512);
            const size_t max_tile=std::min<size_t>(64,count/c.o.threads);
            while(tile*2<=max_tile && 2*(tile*2)*bytes_per_root<=cache_budget)tile*=2;
            if(tile<4 && count>=4*c.o.threads)tile=4;
        }
    }
    if(negative_roots && c.o.check)
        std::printf("gwpoly-gtree: roots=%zu tile=%zu\n",count,tile);
    if(tile==2){
        tree_jobs(c,(count+1)/2,[&](Context &worker,size_t begin,size_t end){
            Array sum(worker.gw,negative_roots?1:0);
            pair_roots(worker,sum,2*begin,std::min(count,2*end));
            worker.check("linear factor pairs");
        });
    }else if(parallel_tiles && c.stats.fft_length<65536){
        // Build disjoint power-of-two subtrees bottom-up via cache-oblivious
        // post-order recursion inside each persistent worker. This eliminates
        // per-level barriers and keeps intermediate G rows hot in L2/L3 until
        // only the top sparse levels (< threads) remain.
        const size_t target_subtrees=2*c.o.threads;
        const auto bytes_per_root=gwnum_size(&c.gw)+64;
        const size_t block_budget=std::max<size_t>(4*1024*1024,static_cast<size_t>(CPU_L3_CACHE_SIZE)*256);
        size_t block=tile;
        while(block*2<count && (count+block*2-1)/(block*2)>=target_subtrees &&
              (block*2)*bytes_per_root<=block_budget)block*=2;
        const auto blocks=(count+block-1)/block;
        auto build_block=[&](auto &&self,Context &worker,Array &sum,size_t first,size_t last)->void{
            const size_t n=last-first;
            if(n<=tile){
                pair_roots(worker,sum,first,last);
                for(size_t width=2;width<n;width*=2)
                    for(size_t offset=first;offset+width<last;offset+=2*width)
                        merge(worker,offset,width,last,false);
                worker.check("G tree tile");
                return;
            }
            size_t half=tile;
            while(half*2<n)half*=2;
            self(self,worker,sum,first,first+half);
            self(self,worker,sum,first+half,last);
            merge(worker,first,half,last,false);
        };
        std::atomic<size_t> cursor{0};
        c.ensure_pool().dispatch(std::min(blocks,static_cast<size_t>(c.o.threads)),[&](Context &worker,size_t){
            Array sum(worker.gw,1);
            for(;;){
                const size_t i=cursor.fetch_add(1,std::memory_order_relaxed);
                if(i>=blocks)break;
                const size_t first=i*block,last=std::min(count,first+block);
                build_block(build_block,worker,sum,first,last);
            }
        });
        tile=block;
    }else{
        const auto build_tiles=[&](Context &worker,size_t begin,size_t end){
            Array sum(worker.gw,1);
            for(size_t i=begin;i<end;++i){
                const auto first=i*tile,last=std::min(count,first+tile);
                pair_roots(worker,sum,first,last);
                for(size_t width=2;width<last-first;width*=2)
                    for(size_t offset=first;offset+width<last;offset+=2*width)
                        merge(worker,offset,width,last,false);
                worker.check("G tree tile");
            }
        };
        const auto tiles=(count+tile-1)/tile;
        if(parallel_tiles)parallel_points(c,tiles,build_tiles,1);
        else build_tiles(c,0,tiles);
    }
    // Every node stores only the coefficients below its leading one. Left,
    // right and result can share a range of the packed row.
    for(size_t width=tile;width<count;width*=2){
        const size_t stride=2*width,jobs=(count+stride-1)/stride;
        // A single worker can normalize each small product while its
        // coefficients are hot. Wide coefficient and multiworker levels
        // still batch the transforms over a row when not already tiled.
        const bool defer=jobs>=batched_tree_jobs && !cache_local_merges && !parallel_tiles;
        const bool line_parallel=negative_roots && gtree_parallel_lines(c,jobs,width);
        tree_jobs(c,jobs,[&](Context &worker,size_t begin,size_t end){
            for(size_t j=begin;j<end;++j)merge(worker,j*stride,width,count,defer,line_parallel);
        },line_parallel);
        if(defer){
            polymult_set_num_threads(&c.pm,c.pm.max_num_threads);
            poly_unfft_fft_coefficients(&c.pm,row,count);
            c.check("G tree coefficient normalization");
        }
    }
    u64togw(&c.gw,1,row[count]);
    return t;
}
std::unique_ptr<Tree> retained_ftree(Context &c,const Array &roots,size_t lo,size_t hi,bool need_root,std::vector<Array> rows){
    if(rows.empty()){
        std::vector<size_t> sizes;tree_layout(lo,hi,0,sizes);
        // Every internal row stores just the low coefficients of its monic nodes.
        sizes[0]=need_root?hi-lo+1:0;
        for(auto size:sizes)rows.emplace_back(c.gw,size);
    }
    std::vector<size_t> offsets(rows.size());std::vector<std::vector<Tree *>> levels(rows.size());
    auto t=tree_skeleton(c,lo,hi,0,rows,offsets,levels);t->rows=std::move(rows);
    const size_t first_row=need_root?0:1;
    // Build disjoint subtrees bottom-up inside each persistent worker to keep
    // intermediate F rows cache-hot and avoid per-level synchronization.
    size_t split_depth=levels.size();
    if(!c.is_worker && c.o.threads>1 && levels.size()>first_row+1){
        const bool pow2_threads=(c.o.threads & (c.o.threads-1))==0;
        const size_t target_subtrees=pow2_threads?c.o.threads:2*c.o.threads;
        for(size_t d=first_row+1;d<levels.size();++d){
            if(levels[d].size()>=target_subtrees){split_depth=d;break;}
        }
    }
    if(split_depth<levels.size()){
        auto &subtrees=levels[split_depth];
        auto build_sub=[&](auto &&self,Context &worker,Tree &node)->void{
            if(node.left){
                self(self,worker,*node.left);
                self(self,worker,*node.right);
                worker.monic_coefficients(node.left->polynomial.v,node.left->hi-node.left->lo,
                    node.right->polynomial.v,node.right->hi-node.right->lo,node.polynomial.v,false);
            }else{
                gwcopy(&worker.gw,roots[node.lo],node.polynomial[0]);
                gwsmallmul(&worker.gw,-1,node.polynomial[0]);
            }
        };
        std::atomic<size_t> cursor{0};
        const size_t total=subtrees.size();
        c.ensure_pool().dispatch(std::min(total,static_cast<size_t>(c.o.threads)),[&](Context &worker,size_t){
            for(;;){
                const size_t i=cursor.fetch_add(1,std::memory_order_relaxed);
                if(i>=total)break;
                build_sub(build_sub,worker,*subtrees[i]);
            }
        });
        for(size_t depth=split_depth;depth>first_row;){
            --depth;
            auto &nodes=levels[depth];
            tree_jobs(c,nodes.size(),[&](Context &worker,size_t begin,size_t end){for(size_t i=begin;i<end;++i){
                auto &node=*nodes[i];
                if(node.left)worker.monic_coefficients(node.left->polynomial.v,node.left->hi-node.left->lo,
                    node.right->polynomial.v,node.right->hi-node.right->lo,node.polynomial.v,false);
                else {gwcopy(&worker.gw,roots[node.lo],node.polynomial[0]);gwsmallmul(&worker.gw,-1,node.polynomial[0]);}
            }});
        }
    }else{
        for(size_t depth=levels.size();depth>first_row;){
            --depth;
            auto &nodes=levels[depth];
            tree_jobs(c,nodes.size(),[&](Context &worker,size_t begin,size_t end){for(size_t i=begin;i<end;++i){
                auto &node=*nodes[i];
                if(node.left)worker.monic_coefficients(node.left->polynomial.v,node.left->hi-node.left->lo,
                    node.right->polynomial.v,node.right->hi-node.right->lo,node.polynomial.v,nodes.size()>=batched_tree_jobs);
                else {gwcopy(&worker.gw,roots[node.lo],node.polynomial[0]);gwsmallmul(&worker.gw,-1,node.polynomial[0]);}
            }});
            if(nodes.size()>=batched_tree_jobs){
                polymult_set_num_threads(&c.pm,c.pm.max_num_threads);
                poly_unfft_fft_coefficients(&c.pm,t->rows[depth].v,t->rows[depth].size);c.check("F tree coefficient normalization");
            }
        }
    }
    if(need_root)u64togw(&c.gw,1,t->polynomial[hi-lo]);
    return t;
}
template<class Function>
void for_each_wheel_prime(uint64_t wheel, Function visit) {
    for (uint64_t prime = 2; prime <= wheel / prime; ++prime) {
        if (wheel % prime != 0) continue;
        visit(prime);
        do {
            wheel /= prime;
        } while (wheel % prime == 0);
    }
    if (wheel > 1) visit(wheel);
}

uint64_t phi(uint64_t wheel) {
    uint64_t result = wheel;
    for_each_wheel_prime(wheel, [&](uint64_t prime) { result -= result / prime; });
    return result;
}
std::unique_ptr<Tree> partial_ftree(Context &c,const Array &roots,size_t lo,size_t hi,unsigned splits){
    auto t=std::make_unique<Tree>(lo,hi);
    if(!splits || hi-lo==1){
        auto segment=product_tree(c,roots,lo,hi);
        t->polynomial=std::move(segment->polynomial);
    }else{
        const auto mid=lo+(hi-lo)/2;
        t->left=partial_ftree(c,roots,lo,mid,splits-1);
        t->right=partial_ftree(c,roots,mid,hi,splits-1);
        t->polynomial=Array(c.gw,hi-lo+1);
        c.monic_product(t->left->polynomial,t->right->polynomial,t->polynomial);
    }
    return t;
}
// Keep two top checkpoint levels. Each non-root polynomial and the baby
// roots are stored as binary residues, without their implicit leading one.
constexpr unsigned compact_depth=2;
constexpr size_t compact_conversion_chunk=32;
using PackedFTree=std::array<std::vector<uint32_t>,1u<<(compact_depth+1)>;
size_t compact_words(const Context& c) {
    return c.supports_deferred_h_fold() ? (static_cast<size_t>(c.gw.bit_length)+31)/32+8 : 0;
}
std::vector<uint32_t> pack_values(Context& c,const Array& values,size_t count,size_t words) {
    const auto start=Clock::now();
    std::vector<uint32_t> packed(count*words);
    // Each worker owns its conversion scratch and writes a disjoint limb range.
    parallel_points(c,count,[&](Context& worker,size_t begin,size_t end){
        Array scratch(worker.gw,1);
        for(size_t i=begin;i<end;++i){
            gwunfft(&worker.gw,values[i],scratch[0]);
            if(gwtobinary(&worker.gw,scratch[0],packed.data()+i*words,static_cast<uint32_t>(words))<0)
                throw std::runtime_error("Cannot pack CPU Stage2 coefficient");
            if(!(i&63))worker.check("pack F coefficients");
        }
    },c.stats.fft_length>=1048576?8:compact_conversion_chunk);
    c.pack_seconds+=seconds(start);
    return packed;
}
Array unpack_values(Context& c,const std::vector<uint32_t>& packed,size_t lo,size_t count,size_t words) {
    const auto start=Clock::now();
    Array values(c.gw,count);
    parallel_points(c,count,[&](Context& worker,size_t begin,size_t end){
        for(size_t i=begin;i<end;++i){
            binarytogw(&worker.gw,packed.data()+(lo+i)*words,static_cast<uint32_t>(words),values[i]);
            if(!(i&63))worker.check("unpack F coefficients");
        }
    },c.stats.fft_length>=1048576?8:compact_conversion_chunk);
    c.unpack_seconds+=seconds(start);
    return values;
}
Array build_compact_ftree(Context& c,const Array& roots,size_t lo,size_t hi,
                          PackedFTree& packed,size_t node,size_t words) {
    if(node>=(1u<<compact_depth)){
        auto tree=product_tree(c,roots,lo,hi);
        return std::move(tree->polynomial);
    }
    const auto mid=lo+(hi-lo)/2;
    auto left=build_compact_ftree(c,roots,lo,mid,packed,2*node,words);
    auto right=build_compact_ftree(c,roots,mid,hi,packed,2*node+1,words);
    Array out(c.gw,hi-lo+1);
    c.monic_product(left,right,out);
    packed[2*node]=pack_values(c,left,mid-lo,words);
    packed[2*node+1]=pack_values(c,right,hi-mid,words);
    return out;
}
void descend_compact(Context& c,const PackedFTree& packed,size_t node,size_t lo,size_t hi,
                     Array& values,gwnum scratch,size_t words,double& rebuild_seconds,
                     std::vector<Array>* sibling_rows=nullptr) {
    const auto start=Clock::now();
    Array part(c.gw,values.v+lo,hi-lo);
    if(node>=(1u<<compact_depth)){
        auto roots=unpack_values(c,packed[0],lo,hi-lo,words);
        auto segment=retained_ftree(c,roots,0,hi-lo,false,
                                    sibling_rows ? std::move(*sibling_rows) : std::vector<Array>{});
        rebuild_seconds+=seconds(start);
        if(c.o.threads>1 && !c.is_worker)descend_retained(c,*segment,part);
        else descend_node(c,*segment,part,nullptr,scratch,rebuild_seconds);
        if(sibling_rows)*sibling_rows=std::move(segment->rows);
        return;
    }
    const auto mid=lo+(hi-lo)/2;
    {
        auto left=unpack_values(c,packed[2*node],0,mid-lo,words);
        auto right=unpack_values(c,packed[2*node+1],0,hi-mid,words);
        rebuild_seconds+=seconds(start);
        c.scaled_children(part,left,right,mid-lo,hi-mid);
    }
    std::vector<Array> spare;
    auto* reuse=2*node>=(1u<<compact_depth) && mid-lo==hi-mid ? &spare : nullptr;
    descend_compact(c,packed,2*node,lo,mid,values,scratch,words,rebuild_seconds,reuse);
    descend_compact(c,packed,2*node+1,mid,hi,values,scratch,words,rebuild_seconds,reuse);
}
struct FTreePlan {
    bool rebuild;
    double bytes;
    unsigned splits;
    bool compact() const {return splits==compact_tree || splits==compact_full_tree;}
    size_t giant_batch(size_t count) const {return splits==compact_tree?(count+1)/2:count;}
};
enum class FoldPreprocess { none,copy,replace };
struct ProjectiveGiantPlan {
    bool enabled=false;
    size_t seed_lanes=0;
    double reserved_mib=0;
    FoldPreprocess preprocess_fold=FoldPreprocess::none;
};
size_t projective_seed_lanes(size_t p,unsigned threads,double available_slots){
    auto lanes=std::min<size_t>(threads,p/16);
    while(lanes && (p%lanes || available_slots<3+4*lanes))--lanes;
    return lanes;
}
ProjectiveGiantPlan projective_giant_plan(Context &c,const FTreePlan &plan,uint64_t b1,uint64_t b2,
                                          bool allow_suffix=true){
    const auto p=c.stats.poly_size;
    if(c.stats.fft_length<1048576 || !c.supports_deferred_h_fold() || plan.giant_batch(p)!=p)return {};
    const double slot=(gwnum_size(&c.gw)+64)*1.06/1048576.0;
    const double available=c.o.memory_mib-plan.bytes/1048576.0;
    if(available<slot)return {};
    const auto d=c.stats.d;
    const auto count=giant_range(b1,(b2+d/2)/d,d,p,allow_suffix).size();
    const auto lanes=projective_seed_lanes(p,c.o.threads,available/slot);
    const double chain_mib=(lanes?3+4*lanes:1)*slot;
    const auto prepared_mib=(2*p-1)*slot;
    if(plan.compact() && count>=4*p){
        if(available>=chain_mib+prepared_mib)
            return {true,lanes,chain_mib+prepared_mib,FoldPreprocess::copy};
        // The transposed arrays replace F and inverse rows. In a
        // full-block run no later quotient needs a raw reciprocal slice.
        // During replacement the other main rows have not yet been
        // allocated or the denominator row has already been released.
        if(count%p==0)return {true,lanes,chain_mib,FoldPreprocess::replace};
    }
    return {true,lanes,chain_mib,FoldPreprocess::none};
}
FTreePlan ftree_plan(size_t p,double bytes,double budget,unsigned threads,int requested=automatic_tree,
                     size_t packed_bytes=0){
    const auto levels=static_cast<unsigned>(std::ceil(std::log2(double(p))));
    // Each layer has at most P coefficients plus one monic term per node.
    // Allow four FFT vectors per worker (two inputs, monic adjustment and
    // pass scratch), plus twiddles and GW clone/point workspace.
    const double scratch=polymult_fft_size(2*p+2)*(4.0*128+sizeof(double))*threads;
    const auto estimate=[&](double slots){
        return (slots+256+48.0*threads)*bytes*1.06+scratch;
    };
    const double full_rows=(levels+3.0)*p;
    const double limit=budget*1048576;
    FTreePlan best{false,estimate(full_rows+4.0*p+8),0};
    const auto compact_plan=[&](unsigned layout){
        FTreePlan compact{true,std::numeric_limits<double>::infinity(),layout};
        // The checkpoint layout also fits useful smaller wheels when a
        // single native GW value is several MiB.
        const size_t minimum_degree=bytes>=8*1048576?32:128;
        if(!packed_bytes || p<minimum_degree)return compact;
        const size_t chunk=(p+3)/4;
        // Build: full baby row, both sibling polynomials and their parent.
        // Main: F, reciprocal, H, G and the chosen batch of denominators.
        // Descent: in-place values and one rebuilt segment with its roots.
        const double peak=std::max({3.0*p+8,4.0*p+compact.giant_batch(p)+8,
            p+chunk*(std::ceil(std::log2(double(chunk)))+1)+8});
        // Wide whole batches reuse the main rows and need up to 29 explicit
        // slots per point lane. Keep two lanes' worth of space at minimum
        // for shared point storage and GWNUM scratch in the serial path.
        // The projective chain and fixed fold copies are budgeted separately.
        const bool native_wide=layout==compact_full_tree && p<=120 &&
                               bytes>=8*1048576 && bytes<=10*1048576;
        const double work_slots=native_wide?32.0*std::max(2u,threads):128+48.0*threads;
        compact.bytes=(peak+work_slots)*bytes*1.06 +
                      (compact_depth+1.0)*p*packed_bytes + scratch;
        return compact;
    };
    if(requested==compact_tree || requested==compact_full_tree)return compact_plan(requested);
    if(requested==0 || (requested==automatic_tree && best.bytes<=limit))return best;
    if(requested==automatic_tree && threads>=3 && bytes>=512*1024 && packed_bytes){
        // Two retained levels rebuild the same quarters as the compact tree,
        // with native coefficients available in place when the budget allows.
        if(p>=128){
            const auto quarters=ftree_plan(p,bytes,budget,threads,2,packed_bytes);
            if(quarters.bytes<=limit)return quarters;
        }
        const auto compact=compact_plan(compact_full_tree);
        if(compact.bytes<=limit)return compact;
    }
    if(requested>=static_cast<int>(levels))return {true,std::numeric_limits<double>::infinity(),0};
    if(requested!=automatic_tree)best={true,std::numeric_limits<double>::infinity(),0};
    // Keep the deepest affordable top rows. Lower segments are rebuilt
    // individually, after all giant and reciprocal buffers are released.
    const auto first=requested>0?static_cast<unsigned>(requested):1u;
    const auto end=requested>0?first+1:levels;
    for(unsigned splits=first;splits<end;++splits){
        const size_t segments=size_t(1)<<splits,chunk=(p+segments-1)/segments;
        const double retained=(splits+2.0)*p+2*segments; // includes the baby roots
        const double init=retained+2.0*p+8; // inverse and truncated Newton error
        const double main=retained+4.0*p+8; // inverse, H, G, giant denominators
        // The scaled root row becomes the leaf output. Keep two rows of GW allocation headroom.
        const double descent=retained+3.0*p+chunk*(std::ceil(std::log2(double(chunk)))+3);
        const double peak=estimate(std::max({init,main,descent}));
        if(peak<=limit || (best.bytes>limit && peak<best.bytes))best={true,peak,splits};
    }
    if(best.bytes>limit && requested<0 && packed_bytes){
        // Pack the F checkpoints for wheels whose native layouts exceed the budget.
        // A whole G block avoids restarting point lanes and batch inversion halfway.
        const auto compact_full=compact_plan(compact_full_tree);
        if(compact_full.bytes<=limit)return compact_full;
        const auto compact=compact_plan(compact_tree);
        if(compact.bytes<=limit)return compact;
    }
    return best;
}
const std::vector<uint64_t>& wheel_choices(){
    static const auto choices=[] {
        // Smooth wheels including repeated odd factors.
        std::vector<uint64_t> wheels;
        for(uint64_t wheel:{30ull,210ull,2310ull,30030ull,510510ull})
            for(uint64_t k:{1ull,2ull,3ull,4ull,5ull,6ull,7ull,8ull,9ull,11ull,13ull,15ull,21ull,27ull,35ull,45ull,63ull,81ull})
                if(wheel*k<=20000000 && std::find(wheels.begin(),wheels.end(),wheel*k)==wheels.end())
                    wheels.push_back(wheel*k);
        // Intermediate geometries verified on wide cofactors.
        wheels.push_back(10920);
        wheels.push_back(43890);
        wheels.push_back(3990);
        return wheels;
    }();
    return choices;
}
const std::vector<uint64_t>& dense_wheel_choices(){
    static const auto choices=[] {
        auto wheels=wheel_choices();
        constexpr std::array<uint64_t,6> primes{2,3,5,7,11,13};
        const auto add=[&](auto &self,uint64_t d,size_t first)->void {
            wheels.push_back(d);
            for(size_t i=first;i<primes.size();++i)
                if(d<=20000000/primes[i])self(self,d*primes[i],i);
        };
        add(add,30,0);
        std::sort(wheels.begin(),wheels.end());
        wheels.erase(std::unique(wheels.begin(),wheels.end()),wheels.end());
        return wheels;
    }();
    return choices;
}
double wide_wheel_cost(uint64_t p,const GiantRange &range,const FTreePlan &plan,
                       double bytes,double budget_mib,unsigned threads){
    const auto levels=std::ceil(std::log2(double(p)));
    const auto giants=range.size();
    const auto blocks=(giants+p-1)/p;
    // Baby F, its reciprocal and descent are paid once. Projective whole
    // blocks pay much less per block than half blocks that invert twice.
    const bool whole=plan.giant_batch(p)==p;
    const auto block_work=whole?16.0:640.0;
    double giant_work=double(giants);
    if(whole && threads>4){
        const auto available_slots=(budget_mib*1048576-plan.bytes)/(bytes*1.06);
        const auto lanes=projective_seed_lanes(p,threads,available_slots);
        // The giant-count term also covers G-tree and fold work. Apply
        // lane scaling only to the estimated point-recurrence share.
        if(lanes>4 && range.first>=2*lanes)giant_work*=0.60+0.40*4.0/lanes;
    }
    return (plan.rebuild?22.0:19.0)*p*levels+(giant_work+p+block_work*blocks)*(levels+8);
}
bool use_wide_wheel_cost(double bytes,unsigned threads,size_t packed_bytes){
    return packed_bytes && bytes>=8*1048576 && threads>=3 && threads<=8;
}
double wheel_plan_cost(uint64_t d,uint64_t p,uint64_t b1,uint64_t b2,const FTreePlan &plan,
                       double bytes,uint64_t budget,unsigned threads,bool wide){
    if(wide)return wide_wheel_cost(p,giant_range(b1,(b2+d/2)/d,d,p),plan,bytes,budget,threads);
    const double levels=std::ceil(std::log2(double(p)));
    double giants=double(b2)/d;
    if(plan.compact() || (bytes>=sizeof(double)*parallel_tree_min_fft && threads>=3)){
        const auto count=giant_range(b1,(b2+d/2)/d,d,p).size();
        // Wide batches pay for a GMP inverse plus fresh point seeds and folds.
        // At million-point lengths a half block needs two full-size inversions,
        // while the projective whole block needs neither.
        const auto batch=plan.giant_batch(p);
        const auto block_cost=bytes<512*1024?256.0:plan.compact() && batch!=p?640.0:160.0;
        giants=double(count)+block_cost*((count+batch-1)/batch);
    }
    // Each retained checkpoint coefficient is converted once in each direction.
    const auto conversions=plan.compact()?2.0*(compact_depth+1)*p:0.;
    return (plan.rebuild?8:6)*p*levels+(giants+p)*(levels+8)+conversions;
}
double wheel_cost(uint64_t d,uint64_t b1,uint64_t b2,double bytes,uint64_t budget,unsigned threads,int splits,
                  size_t packed_bytes){
    const auto p=phi(d)/2;
    const auto plan=ftree_plan(static_cast<size_t>(p),bytes,budget,threads,splits,packed_bytes);
    if(plan.bytes>double(budget)*1048576)return std::numeric_limits<double>::infinity();
    return wheel_plan_cost(d,p,b1,b2,plan,bytes,budget,threads,use_wide_wheel_cost(bytes,threads,packed_bytes));
}
uint64_t choose_d(uint64_t b1,uint64_t b2,uint64_t forced,double bytes,uint64_t budget,unsigned threads,int splits,
                  size_t packed_bytes){
    if(forced && std::isfinite(wheel_cost(forced,b1,b2,bytes,budget,threads,splits,packed_bytes)))return forced;
    double best=std::numeric_limits<double>::infinity();
    uint64_t result=0;
    const auto consider=[&](uint64_t d){
        const auto cost=wheel_cost(d,b1,b2,bytes,budget,threads,automatic_tree,packed_bytes);
        if(cost<best){best=cost;result=d;}
    };
    if(!forced){
        for(auto d:wheel_choices())consider(d);
        if(packed_bytes){
            consider(3570);
            if(bytes>=8*1048576)consider(660);
        }
        if(!result)for(uint64_t d:{18,12,6})consider(d);
    }
    if(!result)throw std::runtime_error("No CPU polynomial plan within memory budget");
    return result;
}

uint64_t fft_exponent_ceiling(const gwhandle& gw, double margin) {
    const auto upper = [margin](const gwhandle& fft) {
        // For base two the rational-word discount can add half a bit per
        // FFT word. Use that upper envelope here. The actual modulus always
        // goes through GWNUM's distribution-dependent safety test.
        const double bpw = fft.fft_max_bits_per_word - fft.safety_margin - margin + 0.5;
        return static_cast<uint64_t>(std::max(0.0, bpw) * fft.FFTLEN /
                                     (fft.ZERO_PADDED_FFT ? 2 : 1));
    };
    if (gw.GENERAL_MMGW_MOD)
        return std::min(upper(*gw.cyclic_gwdata), upper(*gw.negacyclic_gwdata));
    return upper(gw);
}
std::unique_ptr<Context> prepare_plan(mpz_srcptr n,mpz_ptr factor,uint64_t b1,uint64_t b2,
                                      const Options &o,Stats &stats,FTreePlan &fplan,bool preflight=false){
    if(!o.threads || b2<=b1 || b2>max_b2)throw std::runtime_error("Invalid GW polynomial bounds/threads");
    if(o.d && (o.d<6 || o.d%2 || o.d>20000000))throw std::runtime_error("Invalid CPU polynomial wheel D");
    if(o.f_tree_splits!=automatic_tree && (!o.d || o.f_tree_splits<segmented_tree || o.f_tree_splits>=64))
        throw std::runtime_error("A fixed F-tree layout requires a fixed D and valid split count");
    uint64_t degree=phi(o.d?o.d:30)/2;
    // A larger FFT can change which wheels fit the coefficient budget.
    for(unsigned attempt=0;attempt<6;++attempt){
        auto owner=std::make_unique<Context>(n,factor,o,stats,degree,preflight);
        owner->poll();
        const double bytes=double(gwnum_size(&owner->gw)+64);
        const auto candidate=choose_d(b1,b2,o.d,bytes,o.memory_mib,o.threads,o.f_tree_splits,
                                      compact_words(*owner)*sizeof(uint32_t));
        degree=phi(candidate)/2;
        const auto required=polymult_safety_margin(degree+1,degree+1)+0.25f;
        if(owner->gw.EXTRA_BITS/2.0f+owner->gw.polymult_safety_margin<=required)continue;
        // A memory re-plan can settle on a smaller D than the wheel that
        // selected this FFT. Build the shortest safe FFT for the settled D,
        // exactly as for a forced wheel. Keep the wheel fixed to avoid a cycle.
        if(required<owner->gw.polymult_safety_margin){
            owner.reset();
            owner=std::make_unique<Context>(n,factor,o,stats,degree,preflight);
            owner->poll();
        }
        gwset_polymult_safety_margin(&owner->gw,required);
        stats.d=candidate;
        stats.poly_size=degree;
        fplan=ftree_plan(static_cast<size_t>(degree),double(gwnum_size(&owner->gw)+64),o.memory_mib,o.threads,
                         o.f_tree_splits,compact_words(*owner)*sizeof(uint32_t));
        stats.estimated_memory_mib=fplan.bytes/1048576.0;
        if(stats.estimated_memory_mib>o.memory_mib)
            throw std::runtime_error("Actual GWNUM layout exceeds planned memory budget; choose a smaller D");
        stats.estimated_memory_mib+=projective_giant_plan(*owner,fplan,b1,b2).reserved_mib;
        return owner;
    }
    throw std::runtime_error("CPU polynomial FFT/memory planning did not converge");
}
}

const char* cpu() {
    static std::mutex cpu_mutex;
    static char description[256]{};
    const auto refresh = [](uint32_t) {
        std::lock_guard<std::mutex> lock(cpu_mutex);
        ecm_gwnum_isa::ensure_cpu_detected();
        int flags = ecm_gwnum_isa::effective_cpu_flags(CPU_FLAGS);
#ifdef ECM_GWPOLY_TEST_NO_AVX512
        flags &= ~(CPU_AVX512F | CPU_AVX512PF | CPU_AVX512DQ | CPU_AVX512VL);
#endif
        std::string name(CPU_BRAND);
        const auto last = name.find_last_not_of(' ');
        if (last != std::string::npos) name.erase(last + 1);
        else name.clear();
        name += " supported:";
        if (flags & CPU_SSE2) name += " SSE2";
        if (flags & CPU_AVX) name += " AVX";
        if (flags & CPU_FMA3) name += " FMA3";
        if (flags & CPU_AVX2) name += " AVX2";
        if (flags & CPU_AVX512F) name += " AVX-512F";
        std::snprintf(description, sizeof(description), "%s", name.c_str());
    };
    static const bool registered = [&] {
        ecm_platform::register_cpu_isa_observer(refresh);
        return true;
    }();
    (void)registered;
    refresh(ecm_platform::current_cpu_isa_allowed_mask());
    return description;
}
const char* identity(){return "static gwpoly";}
const char* load_error(){
    return ecm_gwnum_isa::sse2_allowed() ? nullptr : ecm_gwnum_isa::kSse2DisabledMessage;
}
unsigned stage2_abi(){return 5;}
const ecm_gw_fft_api* fft_api(){return nullptr;}
const char *version(){return GWNUM_VERSION;}
std::vector<TuneCandidate> tune_candidates(mpz_srcptr n,uint64_t b1,uint64_t b2,const Options &o){
    if(o.tune_candidate_limit>max_tune_candidates)throw std::invalid_argument("Invalid CPU Stage2 candidate limit");
    Integer unused_factor;
    Stats automatic{};
    FTreePlan tree_plan{};
    auto owner=prepare_plan(n,unused_factor.v,b1,b2,o,automatic,tree_plan,true);
    const double bytes=double(gwnum_size(&owner->gw)+64);
    const auto packed_bytes=compact_words(*owner)*sizeof(uint32_t);
    const auto width = o.exponent ? o.exponent : mpz_sizeinbase(n, 2);
    const auto describe = [&](const Stats& stats, const gwhandle& gw) {
        const auto exponent = std::max<uint64_t>(width, gw.n);
        const double margin = polymult_safety_margin(stats.poly_size+1,stats.poly_size+1)+0.25;
        TuneCandidate plan{stats.d, stats.poly_size, stats.fft_length, exponent,
                           std::max(exponent, fft_exponent_ceiling(gw, margin)),
                           tree_plan.splits, stats.estimated_memory_mib, {}, {}};
        std::snprintf(plan.fft_layout, sizeof(plan.fft_layout), "%s", stats.fft_description);
        std::snprintf(plan.polymult_isa, sizeof(plan.polymult_isa), "%s", stats.polymult_isa);
        return plan;
    };
    std::vector<TuneCandidate> candidates{describe(automatic,owner->gw)};
    if(o.d || o.tune_candidate_limit==1)return candidates;
    const bool wide_rank=use_wide_wheel_cost(bytes,o.threads,packed_bytes);
    constexpr double max_score_ratio=1.5;
    const auto score_plan=[&](uint64_t d,uint64_t p,const FTreePlan &plan){
        return wide_wheel_cost(p,giant_range(b1,(b2+d/2)/d,d,p),plan,bytes,o.memory_mib,o.threads);
    };
    const double baseline_score=wide_rank?score_plan(automatic.d,automatic.poly_size,tree_plan):0;
    owner.reset();

    Options forced=o;
    auto inspect=[&](uint64_t d,int splits=automatic_tree) {
        forced.d=d;
        forced.f_tree_splits=splits;
        Stats candidate{};
        auto context=prepare_plan(n,unused_factor.v,b1,b2,forced,candidate,tree_plan,true);
        return describe(candidate,context->gw);
    };
    auto add=[&](uint64_t d,int splits=automatic_tree) {
        try {
            auto plan=inspect(d,splits);
            // The forced segmented search may admit a half batch even when
            // this D ranked well with a whole batch. Score the admitted layout.
            if(wide_rank && plan.fft_length>=automatic.fft_length &&
               score_plan(plan.d,plan.poly_size,tree_plan)>max_score_ratio*baseline_score)
                return false;
            candidates.push_back(plan);
            return true;
        }
        catch(const std::runtime_error&){
            if(o.stop && o.stop())throw;
            // The required coefficient FFT or F tree may fail admission.
            return false;
        }
    };
    if(o.tune_candidate_limit){
        struct Ranked {uint64_t d,blocks;double score;bool segmented,whole;};
        const auto giant_count=[&](uint64_t d,uint64_t p) {
            return giant_range(b1,(b2+d/2)/d,d,p).size();
        };
        const auto rank=[&](uint64_t d,uint64_t p,const FTreePlan &plan) {
            const auto range=giant_range(b1,(b2+d/2)/d,d,p);
            const auto giants=range.size();
            const auto levels=std::ceil(std::log2(double(p)));
            const auto score=wide_rank || plan.compact()
                ?wheel_plan_cost(d,p,b1,b2,plan,bytes,o.memory_mib,o.threads,wide_rank)
                :(plan.rebuild?8:6)*p*levels+(double(giants)+p)*(levels+8);
            return Ranked{d,(giants+p-1)/p,score,plan.rebuild,plan.giant_batch(p)==p};
        };
        std::vector<Ranked> ranked;
        for(const auto d:o.dense_d?dense_wheel_choices():wheel_choices()){
            if(d==automatic.d)continue;
            const auto p=phi(d)/2;
            const auto plan=ftree_plan(static_cast<size_t>(p),bytes,o.memory_mib,o.threads,
                                       automatic_tree,packed_bytes);
            if(plan.bytes>double(o.memory_mib)*1048576)continue;
            ranked.push_back(rank(d,p,plan));
        }
        std::sort(ranked.begin(),ranked.end(),[](const auto &a,const auto &b){
            return std::tie(a.score,a.d)<std::tie(b.score,b.d);
        });
        const auto baseline=candidates.front();
        if(baseline.f_tree_splits==0){
            // Test a layout that releases substantial memory. At the full
            // budget a very deep segmented tree can be nearly as large as full.
            const auto reduced=0.65*baseline.planned_mib;
            const auto slim=ftree_plan(baseline.poly_size,bytes,reduced,o.threads,segmented_tree);
            if(slim.bytes<=reduced*1048576)add(baseline.d,static_cast<int>(slim.splits));
        }
        if(baseline.f_tree_splits==compact_tree && candidates.size()<o.tune_candidate_limit){
            // Give the tuner a full-batch alternative to two normalization passes.
            const auto reference=rank(baseline.d,baseline.poly_size,{true,0,baseline.f_tree_splits});
            for(const auto &plan:ranked){
                if(plan.score>max_score_ratio*reference.score)break;
                if(plan.whole && add(plan.d))break;
            }
        }else if(wide_rank && candidates.size()<o.tune_candidate_limit){
            // Fixed cost is only an estimate. Keep one competitive whole
            // layout with fewer G blocks so a higher fixed score cannot hide it.
            const auto blocks=(giant_count(baseline.d,baseline.poly_size)+baseline.poly_size-1)/baseline.poly_size;
            const Ranked *alternative=nullptr;
            for(const auto &plan:ranked){
                if(plan.score>max_score_ratio*baseline_score)break;
                if(!plan.whole || plan.d<=baseline.d || plan.blocks>=blocks)continue;
                if(!alternative || std::tie(plan.blocks,plan.score)<std::tie(alternative->blocks,alternative->score))
                    alternative=&plan;
            }
            if(alternative)add(alternative->d);
        }else if(candidates.size()<o.tune_candidate_limit){
            // Reserve a larger segmented geometry in the general search.
            const auto reference=rank(baseline.d,baseline.poly_size,
                                      {baseline.f_tree_splits!=0,0,baseline.f_tree_splits});
            unsigned attempts=0;
            for(const auto &plan:ranked){
                // Fewer blocks alone do not justify a much more expensive tree.
                if(plan.score>max_score_ratio*reference.score)break;
                if(!plan.segmented || plan.d<=reference.d || plan.blocks>=reference.blocks)continue;
                if(add(plan.d,segmented_tree) || ++attempts==4)break;
            }
        }
        const size_t attempts=std::min<size_t>(3*o.tune_candidate_limit,ranked.size());
        for(size_t i=0;i<attempts && candidates.size()<o.tune_candidate_limit;++i){
            const auto d=ranked[i].d;
            if(std::none_of(candidates.begin(),candidates.end(),[&](const auto &plan){return plan.d==d;}))add(d);
        }
        return candidates;
    }
    std::vector<std::pair<double,uint64_t>> ranked;
    for(auto d:wheel_choices()){
        if(d==automatic.d)continue;
        const auto cost=wheel_cost(d,b1,b2,bytes,o.memory_mib,o.threads,automatic_tree,packed_bytes);
        if(std::isfinite(cost))ranked.emplace_back(cost,d);
    }
    std::sort(ranked.begin(),ranked.end());
    const auto attempts=std::min<size_t>(4,ranked.size());
    for(size_t i=0;i<attempts && candidates.size()<3;++i){
        add(ranked[i].second);
    }
    return candidates;
}
static bool stage2_range(mpz_t factor,const mpz_t n,const mpz_t x,const mpz_t a24,
            uint64_t b1,uint64_t b2,const Options &o,Stats &stats,bool allow_suffix,bool &shortened,
            bool allow_projective=false){
    stats={};const auto begin=Clock::now();
    const auto progress=[&](ecm_gw_stage2_progress_kind kind,uint64_t batch=0,uint64_t batches=0) {
        if(o.progress) {
            const ecm_gw_stage2_progress event{static_cast<uint32_t>(kind),batch,batches,stats.d,stats.poly_size,seconds(begin)};
            o.progress(o.progress_context,&event);
        }
    };
    progress(allow_suffix?ECM_GW_PLAN:ECM_GW_REPLAY);
    FTreePlan fplan{};
    auto owner=prepare_plan(n,factor,b1,b2,o,stats,fplan);
    auto &c=*owner;
    const auto d=stats.d,p=stats.poly_size;
    const auto projective_layout=allow_projective?projective_giant_plan(c,fplan,b1,b2,allow_suffix):ProjectiveGiantPlan{};
    const bool projective=projective_layout.enabled;
    const bool wide_two_threads=o.threads==2 && stats.fft_length>=65536;
    // A compact half-block repeats one seed ladder per lane. Three lanes
    // avoid extra ladders and cache pressure when four threads are available.
    const auto giant_lane_limit=fplan.splits==compact_tree && o.threads==4?3u:o.threads;
    if(!o.quiet)std::printf("gwpoly-plan: ftree=%s bytes_per_value=%zu retained_splits=%u\n",
                fplan.compact()?"compact":fplan.rebuild?"segmented":"full",
                static_cast<size_t>(gwnum_size(&c.gw))+64,fplan.compact()?compact_depth:fplan.splits);
    if(fplan.compact() && !o.quiet)
        std::printf("gwpoly-giant: denominator_batch=%zu lane_limit=%u\n",fplan.giant_batch(p),giant_lane_limit);
    bool main_started=false;auto main_begin=begin;
    try {
        progress(ECM_GW_BABY);
        Points points(c);Array storage(c.gw,14);Point q{storage[0],storage[1]},step{storage[2],storage[3]},
            prev{storage[4],storage[5]},cur{storage[6],storage[7]},next{storage[8],storage[9]},base{storage[10],storage[11]};
        c.put(x,q.x);u64togw(&c.gw,1,q.z);c.put(a24,storage[12]);
        Array roots(c.gw,p);
        {
            const auto t=Clock::now();Array z(c.gw,p);
            // Shorter wide slices can fill eight lanes from 64 roots, while
            // all lanes still share a single inverse.
            const size_t baby_chunk=stats.fft_length>=1048576?(o.threads>4 && p>=64?8:16):
                                    stats.fft_length>=65536?64:256;
            // A stride dividing D needs only classes coprime to that stride.
            // Leave short slices on the two-step chain to avoid extra ladders.
            const auto stride=p/o.threads>=512 ? std::gcd(d,uint64_t{30}) : uint64_t{2};
            if(stride==2)points.dbl(q,step,storage[12]);
            else points.ladder(q,stride,step,storage[12]);
            std::vector<uint64_t> residues;residues.reserve(p);
            std::array<std::vector<size_t>,30> lanes;
            for(uint64_t j=1;j<=d/2;j+=2)if(std::gcd(j,d)==1){
                if(stride>2)lanes[j%stride].push_back(residues.size());
                residues.push_back(j);
            }
            if(residues.size()!=p)throw std::runtime_error("Baby wheel size differs");
            const auto workers=point_workers(c,p,baby_chunk);
            if(o.check){
                std::printf("gwpoly-baby: stride=%llu\n",static_cast<unsigned long long>(stride));
                std::printf("gwpoly-baby: lanes=%zu\n",workers);
            }
            const bool shared_inverse=stats.fft_length>=1048576 && workers>1;
            Array products(c.gw,shared_inverse?workers:0);
            const auto each_lane=[&](auto job){
                parallel_points(c,workers,[&](Context &worker,size_t lane,size_t){
                    job(worker,lane,lane*p/workers,(lane+1)*p/workers);
                },1);
            };
            each_lane([&](Context &worker,size_t lane,size_t lo,size_t hi){
                // GW add/subtract may transform source operands in place to
                // reconcile their FFT states. Each worker owns its constants.
                Points ops(worker);Array work(worker.gw,11);Point a{work[0],work[1]},b{work[2],work[3]},v{work[4],work[5]},
                    local_q{work[6],work[7]},local_step{work[8],work[9]};
                ops.copy(q,local_q);ops.copy(step,local_step);gwcopy(&worker.gw,storage[12],work[10]);
                const bool fused=worker.o.exponent && (worker.gw.cpu_flags & (CPU_AVX512F|CPU_FMA3));
                if(stride>2){
                    const std::array<Point,3> scratch{a,b,v};
                    size_t added=0;
                    for(const auto &lane:lanes){
                        auto index=std::lower_bound(lane.begin(),lane.end(),lo);
                        const auto end=std::lower_bound(index,lane.end(),hi);
                        if(index==end)continue;
                        worker.check("baby wheel chain");
                        const auto first=residues[*index],last=residues[*(end-1)];
                        Point previous=scratch[0],current{roots[*index],z[*index]};
                        ops.ladder(local_q,first,current,work[10]);
                        if(first==last)continue;
                        // The Montgomery x-coordinate does not depend on sign.
                        ops.ladder(local_q,first>stride ? first-stride : stride-first,previous,work[10]);
                        ++index;
                        // The two preceding points may still occupy scratch
                        // slots. Rotate through three to keep the output distinct.
                        size_t scratch_index=1;
                        for(uint64_t j=first+stride;index!=end;j+=stride){
                            Point next;
                            if(j==residues[*index]){
                                next={roots[*index],z[*index]};
                                ++index;
                            }else{
                                next=scratch[scratch_index];
                                scratch_index=(scratch_index+1)%scratch.size();
                            }
                            if(fused)ops.add_fused(current,local_step,previous,next);
                            else ops.add(current,local_step,previous,next);
                            previous=current;
                            current=next;
                            if(!(++added&127))worker.check("baby wheel chain");
                        }
                    }
                }else{
                    const auto first=residues[lo],last=residues[hi-1];
                    if(first==1){
                        ops.copy(local_q,a);ops.copy(local_q,b);
                    }else{
                        // Ladder returns [first-1]Q and [first]Q. Adding -Q
                        // to the first uses the second as the difference.
                        ops.ladder(local_q,first-1,v,work[10],&b);
                        if(fused)ops.add_fused(v,local_q,b,a);
                        else ops.add(v,local_q,b,a);
                    }
                    size_t index=lo;
                    for(uint64_t j=first;j<=last;j+=2){
                        if(std::gcd(j,d)==1){gwcopy(&worker.gw,b.x,roots[index]);gwcopy(&worker.gw,b.z,z[index++]);}
                        if(j==last)break;
                        if(j==1)ops.add(local_step,local_q,local_q,v);
                        else if(fused)ops.add_fused(b,local_step,a,v);
                        else ops.add(b,local_step,a,v);
                        std::swap(a,b);std::swap(b,v);
                        if((j&255)==1)worker.check();
                    }
                }
                if(shared_inverse)denominator_product(worker,roots.v+lo,z.v+lo,hi-lo,products[lane]);
                else Points::normalize(worker,roots.v+lo,z.v+lo,hi-lo);
            });
            if(shared_inverse){
                auto inverses=invert_lane_products(c,products,z.v,p,false);
                each_lane([&](Context &worker,size_t lane,size_t lo,size_t hi){
                    apply_denominator_inverse(worker,roots.v+lo,z.v+lo,hi-lo,inverses[lane]);
                });
            }
            if(o.check){
                each_lane([&](Context &worker,size_t,size_t lo,size_t hi){
                    // Check the retained roots against independent ladders,
                    // including the boundaries of each lane in this slice.
                    Points ops(worker);
                    Array work(worker.gw,5);
                    Point local_q{work[0],work[1]},point{work[2],work[3]};
                    ops.copy(q,local_q);
                    gwcopy(&worker.gw,storage[12],work[4]);
                    Integer root,ref_x,ref_z;
                    const auto verify=[&](size_t sample){
                        ops.ladder(local_q,residues[sample],point,work[4]);
                        worker.get(root.v,roots[sample]);worker.get(ref_x.v,point.x);worker.get(ref_z.v,point.z);
                        mpz_mul(root.v,root.v,ref_z.v);mpz_mod(root.v,root.v,worker.n);
                        if(mpz_cmp(root.v,ref_x.v))throw std::runtime_error("Baby point differs from direct ladder");
                    };
                    if(stride==2){
                        for(const size_t sample:{lo,lo+(hi-lo)/2,hi-1})verify(sample);
                    }else{
                        for(const auto &lane:lanes){
                            const auto first=std::lower_bound(lane.begin(),lane.end(),lo);
                            const auto end=std::lower_bound(first,lane.end(),hi);
                            if(first!=end){
                                verify(*first);
                                verify(first[(end-first)/2]);
                                verify(end[-1]);
                            }
                        }
                    }
                });
            }
            stats.point_seconds+=seconds(t);
        }
        const double baby_seconds=stats.point_seconds;
        progress(ECM_GW_FTREE);
        auto init_tree_begin=Clock::now();
        PackedFTree packed;
        const auto words=compact_words(c);
        std::unique_ptr<Tree> ftree;
        if(fplan.compact()){
            ftree=std::make_unique<Tree>(0,p);
            ftree->polynomial=build_compact_ftree(c,roots,0,p,packed,1,words);
            packed[0]=pack_values(c,roots,p,words);
        }else{
            ftree=fplan.rebuild?partial_ftree(c,roots,0,p,fplan.splits):retained_ftree(c,roots,0,p);
        }
        struct Probe {Integer root,product;size_t index;};
        std::array<Probe,3> probes;
        std::optional<ecm_edwards::MersenneConstruction> probe_modulus;
        if(o.check){
            if(o.exponent && mpz_sizeinbase(n,2)==o.exponent)
                probe_modulus.emplace(n);
            for(size_t i=0;i<probes.size();++i){
                auto &probe=probes[i];probe.index=std::min<size_t>(p-1,i*(p/2));
                c.get(probe.root.v,roots[probe.index]);
                mpz_set_ui(probe.product.v,1);
            }
        }
        if(!fplan.rebuild || fplan.compact())roots=Array();
        progress(ECM_GW_INVERSE);
        const auto inverse_begin=Clock::now();
        auto inv=c.inverse(reverse(ftree->polynomial),p);
        const double inverse_seconds=seconds(inverse_begin);
        const double init_tree_seconds=seconds(init_tree_begin);
        stats.tree_seconds+=init_tree_seconds;
        points.ladder(q,d,base,storage[12]);
        c.check("giant base ladder");
        const auto [original_first,first,last]=giant_range(b1,(b2+d/2)/d,d,p,allow_suffix);
        shortened=first>original_first;
        if(shortened && !o.quiet)std::printf("gwpoly-range: original_first=%llu first=%llu last=%llu\n",
                                 (unsigned long long)original_first,(unsigned long long)first,(unsigned long long)last);
        // Successful baby normalization proved every Z([j]Q) with gcd(j,D)=1
        // invertible modulo the target N. Only prime divisors of D are missing
        // from that proof in the small-prime interval.
        const uint64_t small_end = std::min(b2, d / 2);
        if (b1 < small_end) {
            for_each_wheel_prime(d, [&](uint64_t prime) {
                if (prime <= b1 || prime > small_end) return;
                points.ladder(q, prime, next, storage[12]);
                c.divisor(next.z);
                c.check("small-prime ladder");
            });
        }
        const auto g_row_size=p+1;
        Array g_workspace(c.gw,g_row_size);
        Array denominators=projective?c.constant(1):Array{};
        const auto seed_lanes=first>=2*projective_layout.seed_lanes?projective_layout.seed_lanes:0;
        Array chain(c.gw,seed_lanes?4*seed_lanes+2:0);
        if(seed_lanes)points.ladder(base,seed_lanes,{chain[0],chain[1]},storage[12]);
        if(projective && !o.quiet)std::printf("gwpoly-giant: projective=1 seed_lanes=%zu\n",seed_lanes);
        auto reciprocal=reverse(inv);
        PreparedFold prepared;
        const auto fold_preprocess=projective_layout.preprocess_fold;
        const bool replace_fold=fold_preprocess==FoldPreprocess::replace;
        double prepare_seconds=0;
        if(fold_preprocess!=FoldPreprocess::none){
            const auto started=Clock::now();
            if(!replace_fold)prepared.f=c.preprocess(ftree->polynomial.v,p,p,POLYMULT_MULLO);
            prepared.reciprocal=c.preprocess(reciprocal.data(),p-1,p,POLYMULT_INVEC1_MONIC|POLYMULT_MULHI);
            prepare_seconds=seconds(started);
            if(replace_fold){
                reciprocal.clear();
                inv=Array();
            }else std::printf("gwpoly-fold-preprocess: seconds=%.6f\n",prepare_seconds);
        }
        stats.init_seconds=seconds(begin);main_begin=Clock::now();main_started=true;
        Array h;
        // Wide AVX-512 coefficients benefit from avoiding a normalization
        // pass, including compact plans on two threads.
        const bool narrow_single_fold=o.threads==1 && p>=4096 &&
            stats.fft_length>=896 && stats.fft_length<=1024;
        const bool defer_low=(o.threads==1 || (wide_two_threads && fplan.compact())) &&
                             (c.pm.cpu_flags & CPU_AVX512F) &&
                             (stats.fft_length>=15360 || narrow_single_fold) && c.use_deferred_h_fold(p);
        progress(ECM_GW_GIANT);
        const uint64_t batches=first<=last?1+(last-first)/p:0;
        const bool share_giant_seed=seed_lanes && seed_lanes<=6 && batches && last-first+1>=seed_lanes;
        // Reuse the denominator row across projective batches just like the
        // G workspace. A short final batch exposes only the cells it writes.
        Array projective_z_workspace(c.gw,projective && batches?std::min<uint64_t>(p,last-first+1):0);
        // With large coefficient FFTs even a short giant chain amortizes the
        // ladder and worker startup. Keep the smaller FFTs' existing threshold.
        const size_t giant_chunk=stats.fft_length>=1048576?16:fplan.compact()?32:stats.fft_length>=65536?64:256;
        auto last_report=main_begin;
        for(uint64_t pos=first;pos<=last;){
            c.poll();const size_t count=static_cast<size_t>(std::min<uint64_t>(p,last-pos+1));
            auto part_begin=Clock::now();
            if(pos==first && share_giant_seed){
                // Seed all strides from the consecutive points around first.
                // The lower half is each lane's predecessor, the upper half
                // is its current point. Later batches use these same slots.
                const auto seed_slot=[&](size_t index){
                    auto *saved=chain.v+2+4*(index%seed_lanes)+(index<seed_lanes?2:0);
                    return Point{saved[0],saved[1]};
                };
                auto successor=seed_slot(1);
                points.ladder(base,first-seed_lanes,seed_slot(0),storage[12],&successor);
                const bool fused=o.exponent && (c.gw.cpu_flags & (CPU_AVX512F|CPU_FMA3));
                for(size_t i=2;i<2*seed_lanes;++i){
                    if(fused)points.add_fused(seed_slot(i-1),base,seed_slot(i-2),seed_slot(i));
                    else points.add(seed_slot(i-1),base,seed_slot(i-2),seed_slot(i));
                }
                c.check("giant shared seeds");
            }
            Array gx(c.gw,g_workspace.v,count);
            Array projective_z(c.gw,projective_z_workspace.v,projective?count:0);
            const auto generate=[&](size_t offset,size_t length) {
                Array gz=projective?Array(c.gw,projective_z.v,length):Array(c.gw,length);
                const auto step=[&](Context &worker,size_t begin,size_t end,bool interleaved=false){
                    Points ops(worker);
                    Array work(worker.gw,5);
                    Point previous{work[0],work[1]}, local_base{work[2],work[3]};
                    Point current{gx[offset+begin],gz[begin]};
                    auto a24=work[4];
                    ops.copy(interleaved?Point{chain[0],chain[1]}:base,local_base);
                    gwcopy(&worker.gw,storage[12],a24);
                    const auto step_begin=Clock::now();
                    const bool use_fused=worker.o.exponent &&
                        (worker.gw.cpu_flags & (CPU_AVX512F|CPU_FMA3));
                    const auto advance=[&](Point a,Point b,Point target){
                        if(use_fused)ops.add_fused(a,local_base,b,target);
                        else ops.add(a,local_base,b,target);
                    };
                    const auto stride=interleaved?seed_lanes:1;
                    if(interleaved){
                        auto *saved=chain.v+2+4*begin;
                        if(pos!=first){
                            ops.copy({saved[0],saved[1]},previous);
                            advance(previous,{saved[2],saved[3]},current);
                        }else if(share_giant_seed){
                            ops.copy({saved[0],saved[1]},current);
                            ops.copy({saved[2],saved[3]},previous);
                        }else{
                            ops.copy(base,previous);
                            ops.ladder(previous,pos+begin,current,a24);
                            ops.ladder(previous,pos+begin-stride,previous,a24);
                        }
                    }else ops.ladder(local_base,pos+offset+begin-1,previous,a24,&current);
                    for(size_t i=begin+stride;i<end;i+=stride){
                        Point next{gx[offset+i],gz[i]};
                        if(pos+offset+i==2)ops.dbl(local_base,next,a24);
                        else advance(current,previous,next);
                        previous=current;
                        current=next;
                        if(!((offset+i)&127))worker.check();
                    }
                    if(interleaved && count==p){
                        auto *saved=chain.v+2+4*begin;
                        ops.copy(current,{saved[0],saved[1]});
                        ops.copy(previous,{saved[2],saved[3]});
                    }
                    worker.giant_timing.stepping+=seconds(step_begin);
                };
                const auto verify=[&](Context &worker,size_t begin,size_t end){
                    if(!o.check)return;
                    // Compare both ends with [iD]Q computed independently.
                    Points ops(worker);
                    Array work(worker.gw,5);
                    Point reference{work[0],work[1]},local_q{work[2],work[3]};
                    ops.copy(q,local_q);
                    gwcopy(&worker.gw,storage[12],work[4]);
                    Integer negative,ref_x,ref_z,denominator;
                    for(const size_t sample:{offset+begin,offset+end-1}){
                        ops.ladder(local_q,d*(pos+sample),reference,work[4]);
                        worker.get(negative.v,gx[sample]);
                        worker.get(ref_x.v,reference.x);
                        worker.get(ref_z.v,reference.z);
                        if(projective){
                            worker.get(denominator.v,gz[sample-offset]);
                            mpz_mul(ref_x.v,ref_x.v,denominator.v);
                        }
                        mpz_addmul(ref_x.v,negative.v,ref_z.v);
                        if(!mpz_divisible_p(ref_x.v,n))
                            throw std::runtime_error("Giant point differs from direct ladder");
                    }
                };
                if(projective){
                    const auto negate=[&](Context &worker,size_t begin,size_t end,size_t stride){
                        auto zero=worker.constant(0);
                        gwfft(&worker.gw,zero[0],zero[0]);
                        for(size_t i=begin;i<end;i+=stride)
                            gwsub3o(&worker.gw,zero[0],gx[offset+i],gx[offset+i],GWADD_GUARANTEED_OK);
                    };
                    if(seed_lanes){
                        parallel_points(c,std::min(seed_lanes,length),[&](Context &worker,size_t lane,size_t){
                            step(worker,lane,length,true);
                            negate(worker,lane,length,seed_lanes);
                            if(o.check){
                                const auto last=lane+(length-1-lane)/seed_lanes*seed_lanes;
                                verify(worker,lane,lane+1);
                                if(last!=lane)verify(worker,last,last+1);
                            }
                        },1);
                    }else parallel_points(c,length,[&](Context &worker,size_t begin,size_t end){
                        step(worker,begin,end);
                        negate(worker,begin,end,1);
                        verify(worker,begin,end);
                    },giant_chunk);
                    return;
                }
                const auto workers=std::min<size_t>(point_workers(c,length,giant_chunk),giant_lane_limit);
                if(workers==1 || (!fplan.compact() && stats.fft_length<65536)){
                    parallel_points(c,length,[&](Context &worker,size_t begin,size_t end){
                        step(worker,begin,end);
                        Points::normalize(worker,gx.v+offset+begin,gz.v+begin,end-begin,true,&worker.giant_timing);
                        verify(worker,begin,end);
                    },giant_chunk);
                    return;
                }
                // Keep the normal point partition and denominator capacity.
                // Join forward scans before sharing one GMP inverse across the lanes.
                Array products(c.gw,workers);
                parallel_points(c,workers,[&](Context &worker,size_t index,size_t){
                    const auto begin=index*length/workers,end=(index+1)*length/workers;
                    step(worker,begin,end);
                    const auto start=Clock::now();
                    denominator_product(worker,gx.v+offset+begin,gz.v+begin,end-begin,products[index]);
                    worker.giant_timing.normalization+=seconds(start);
                },1);
                auto inverses=invert_lane_products(c,products,gz.v,length,true,&c.giant_timing);
                parallel_points(c,workers,[&](Context &worker,size_t index,size_t){
                    const auto begin=index*length/workers,end=(index+1)*length/workers;
                    const auto start=Clock::now();
                    apply_denominator_inverse(worker,gx.v+offset+begin,gz.v+begin,end-begin,inverses[index]);
                    worker.giant_timing.normalization+=seconds(start);
                    verify(worker,begin,end);
                },1);
            };
            const auto first_wave=fplan.giant_batch(count);
            generate(0,first_wave);
            if(first_wave<count)generate(first_wave,count-first_wave);
            const auto point_end=Clock::now();
            stats.point_seconds+=std::chrono::duration<double>(point_end-part_begin).count();
#ifdef ECM_GWPOLY_TIMELINE
            log_window("giant",part_begin,point_end);
#endif
            if(o.check){
                Integer negative_giant,difference,denominator;
                for(size_t i=0;i<count;++i){
                    c.get(negative_giant.v,gx[i]);
                    if(projective)c.get(denominator.v,projective_z[i]);
                    for(auto &probe:probes){
                        if(projective)mpz_mul(difference.v,probe.root.v,denominator.v);
                        else mpz_set(difference.v,probe.root.v);
                        mpz_add(difference.v,difference.v,negative_giant.v);
                        mpz_mul(probe.product.v,probe.product.v,difference.v);
                        if(probe_modulus)probe_modulus->reduce(probe.product.v);
                        else mpz_mod(probe.product.v,probe.product.v,n);
                    }
                }
            }
            part_begin=Clock::now();
            View projective_g;
            if(projective){
                projective_g=projective_gtree(c,gx,projective_z);
                c.mul(denominators[0],projective_g.back(),denominators[0]);
            }else (void)product_tree(c,gx,0,count,&g_workspace,true);
            stats.tree_seconds+=seconds(part_begin);
            part_begin=Clock::now();
            c.fold(h,g_workspace,count,ftree->polynomial,reciprocal,defer_low,projective?&projective_g:nullptr,
                   prepared.f.size?&prepared:nullptr);
            if(replace_fold && !stats.blocks){
                // The first fold needs F's coefficients with a scalar
                // quotient. Release Z before transposing that last raw
                // row, then restore the denominator workspace for reuse.
                projective_z_workspace=Array();
                const auto started=Clock::now();
                prepared.f=c.preprocess(ftree->polynomial.v,p,p,POLYMULT_MULLO);
                ftree->polynomial=Array();
                std::printf("gwpoly-fold-preprocess: seconds=%.6f mode=replace\n",
                            prepare_seconds+seconds(started));
                projective_z_workspace=Array(c.gw,p);
            }
            const auto fold_end=Clock::now();
            stats.fold_seconds+=std::chrono::duration<double>(fold_end-part_begin).count();
#ifdef ECM_GWPOLY_TIMELINE
            log_window("fold",part_begin,fold_end);
#endif
            pos+=count;++stats.blocks;stats.giants+=count;
            if(o.progress && (stats.blocks==1 || stats.blocks==batches || seconds(last_report)>=1.0)) {
                progress(ECM_GW_BATCH,stats.blocks,batches);
                last_report=Clock::now();
            }
        }
        // Release main-loop rows before scaling the accumulated remainder.
        g_workspace=Array();
        projective_z_workspace=Array();
        chain=Array();
        prepared.f=Array();
        if(!replace_fold)prepared.reciprocal=Array();
        if(fplan.compact())ftree.reset();
        if(!h.size)h=c.constant(1);
        progress(ECM_GW_DESCENT);
        auto descent_begin=Clock::now();
        // Scaled remainder: s=rev(H)*inv(rev(F)) mod X^P. Each child takes
        // middle coefficients of s*rev(sibling F), requiring no node inverses.
        // Parent and child coefficients occupy the same interval of this row.
        Array values=replace_fold?c.scaled_prepared_remainder(std::move(h),prepared.reciprocal)
                                 :c.scaled_remainder(h,inv);
        h=Array();inv=Array();prepared.reciprocal=Array();
        const double scale_seconds=seconds(descent_begin);
        double rebuild_seconds=0;
        if(fplan.compact()){
            Array scratch(c.gw,1);
            descend_compact(c,packed,1,0,p,values,scratch[0],words,rebuild_seconds);
        }else{
            rebuild_seconds=descend(c,*ftree,values,fplan.rebuild?&roots:nullptr);
        }
        ftree.reset();roots=Array();
        stats.descent_seconds=seconds(descent_begin);
        if(o.check){Integer got;for(auto &probe:probes){
            c.get(got.v,values[probe.index]);if(mpz_cmp(got.v,probe.product.v))throw std::runtime_error("Stage2 polynomial differs from direct GMP products");
            ++stats.checked_values;
        }}
        progress(ECM_GW_GCD);
        const auto leaf_begin=Clock::now();
        // Include the projective scale in the same GCD. Any non-unit reruns
        // the affine path to preserve its factor selection and saturation rules.
        Array product=projective?std::move(denominators):c.constant(1);
        const auto leaf_workers=projective?point_workers(c,p,16):1;
        if(leaf_workers>1){
            Array products(c.gw,leaf_workers);
            parallel_points(c,leaf_workers,[&](Context &worker,size_t lane,size_t){
                const auto begin=p*lane/leaf_workers,end=p*(lane+1)/leaf_workers;
                gwcopy(&worker.gw,values[begin],products[lane]);
                for(size_t i=begin+1;i<end;++i)worker.mul(products[lane],values[i],products[lane]);
            },1);
            for(size_t i=0;i<leaf_workers;++i)c.mul(product[0],products[i],product[0]);
        }else for(size_t i=0;i<p;++i)c.mul(product[0],values[i],product[0]);
        c.check();Integer gcd;c.get(gcd.v,product[0]);mpz_gcd(gcd.v,gcd.v,n);
        stats.main_seconds=seconds(main_begin);
        stats.phases={baby_seconds,init_tree_seconds-inverse_seconds,inverse_seconds,stats.point_seconds-baby_seconds,
                      stats.tree_seconds-init_tree_seconds,stats.fold_seconds,scale_seconds,
                      stats.descent_seconds-scale_seconds,seconds(leaf_begin)};
        const auto &phases=stats.phases;
        if(!o.quiet){
            std::printf("gwpoly-descent: ftree_rebuild_seconds=%.6f\n",rebuild_seconds);
            if(fplan.compact())
                std::printf("gwpoly-ftree-conversion: pack_seconds=%.6f unpack_seconds=%.6f\n",
                            c.pack_seconds,c.unpack_seconds);
            std::printf("gwpoly-giant-timing: step_worker_seconds=%.6f normalize_worker_seconds=%.6f "
                        "inverse_worker_seconds=%.6f inversions=%llu\n",c.giant_timing.stepping,
                        c.giant_timing.normalization,c.giant_timing.inverse,
                        static_cast<unsigned long long>(c.giant_timing.inversions));
            std::printf("gwpoly-phases: baby=%.6f ftree=%.6f reciprocal=%.6f giant=%.6f gtree=%.6f fold=%.6f scale=%.6f descent=%.6f leaf_gcd=%.6f\n",
                        phases.baby_seconds,phases.ftree_seconds,phases.reciprocal_seconds,phases.giant_seconds,
                        phases.gtree_seconds,phases.fold_seconds,phases.scale_seconds,phases.descent_seconds,phases.leaf_gcd_seconds);
        }
        if(mpz_cmp_ui(gcd.v,1)==0)return false;
        if(projective)throw ProjectiveReplay{};
        if(mpz_cmp(gcd.v,n)<0){mpz_set(factor,gcd.v);return true;}
        recover_product_factor(c,values.v,p);
        throw Saturated("Saturated Stage2 polynomial GCD; no NF result");
    }catch(const Hit &){if(main_started)stats.main_seconds=seconds(main_begin);else stats.init_seconds=seconds(begin);c.check();return true;}
}

bool stage2(mpz_t factor,const mpz_t n,const mpz_t x,const mpz_t a24,
            uint64_t b1,uint64_t b2,const Options &o,Stats &stats){
    bool shortened=false;
    bool allow_projective=true;
    for(;;){
        try{
            const bool hit=stage2_range(factor,n,x,a24,b1,b2,o,stats,true,shortened,allow_projective);
            if(!shortened || !hit)return hit;
        }catch(const ProjectiveReplay&){
            allow_projective=false;
            shortened=false;
            if(!o.quiet)std::printf("gwpoly-giant: replay affine after a non-unit product\n");
            continue;
        }catch(const Saturated&){
            if(!shortened)throw;
        }
        break;
    }
    // A suffix preserves zero support but can group factors differently.
    // Release the probe's resources and replay the original grid before
    // reporting any non-unit or factor. Arithmetic/stop errors propagate.
    if(!o.quiet)std::printf("gwpoly-range: replay original grid\n");
    mpz_set_ui(factor,0);
    return stage2_range(factor,n,x,a24,b1,b2,o,stats,false,shortened);
}

static void selftest_polynomials(unsigned threads,unsigned long exponent);

void selftest(unsigned threads){
    // Independently enumerate discarded witnesses on small grids, including
    // non-unit giant denominators and both sides of the half-D boundary.
    for(uint64_t d:{6,10,30,42,210}){
        const auto p=phi(d)/2;
        for(uint64_t last=1;last<=100;++last){
            for(uint64_t original:{uint64_t(1),1+last/4}){
                const auto b1=original*d+d/2, requested=last*d, limit=200*d;
                const auto range=giant_range(b1,last,d,p);
                const auto suffix=range.first;
                if(requested>b1){
                    auto end=last;
                    while(giant_range(b1,end,d,p).size()%p)++end;
                    const auto actual=full_block_b2(b1,requested,d,p,limit);
                    if(actual<requested || (actual+d/2)/d!=end ||
                       full_block_b2(b1,actual,d,p,limit)!=actual ||
                       (giant_range(b1,end,d,p).size()+p-1)/p!=(range.size()+p-1)/p)
                        throw std::runtime_error("Invalid rounded G block geometry");
                    if(end!=last && full_block_b2(b1,requested,d,p,end*d-d/2-1)!=0)
                        throw std::runtime_error("Rounded B2 exceeds limit");
                }
                for(uint64_t i=original;i<suffix;++i){
                    for(uint64_t t=i*d-d/2+1;t<i*d+d/2;++t){
                        if(t!=i*d && std::gcd(t,d)!=1)continue;
                        bool covered=false;
                        for(uint64_t multiple=t;multiple<=(last*d+d/2);multiple+=t){
                            const auto centre=(multiple+d/2)/d;
                            const bool valid=t==i*d ? multiple%d==0 : std::gcd(multiple,d)==1;
                            if(centre>=suffix && centre<=last && valid){covered=true;break;}
                        }
                        if(!covered)throw std::runtime_error("Missing relocated giant witness");
                    }
                }
            }
        }
    }
    selftest_polynomials(threads,0);
    // (2^{697}-1) is composite and all denominators 2..510 are units.
    selftest_polynomials(threads,697);
}

static void selftest_polynomials(unsigned threads,unsigned long exponent){
    Integer n,f,x,y,z;
    if(exponent){
        mpz_set_ui(n.v,1);mpz_mul_2exp(n.v,n.v,exponent);mpz_sub_ui(n.v,n.v,1);
    }else{
        mpz_set_ui(n.v,1000003);mpz_mul_ui(n.v,n.v,1000033);
    }
    Options o;o.threads=threads;o.exponent=exponent;
    Stats stats{};
    Context c(n.v,f.v,o,stats,exponent?1024:512);
    if(!exponent){
        // Each lane has a different divisor. Their product is zero modulo N,
        // but recovery must still report a proper divisor from a denominator.
        Array products(c.gw,2);
        u64togw(&c.gw,1000003,products[0]);
        u64togw(&c.gw,1000033,products[1]);
        bool recovered=false;
        try{(void)invert_lane_products(c,products,products.v,products.size,true);}
        catch(const Hit &){recovered=mpz_cmp_ui(f.v,1000003)==0;}
        if(!recovered)throw std::runtime_error("Shared denominator inverse lost a proper divisor");
        mpz_set_ui(f.v,0);

        if(threads>=2){
            const auto normalize_lanes=[&](bool fail_first_lane){
                parallel_points(c,2,[&](Context &worker,size_t lo,size_t){
                    if(lo==0 && fail_first_lane)throw std::runtime_error("selftest point worker failure");
                    Array lane(worker.gw,2);
                    u64togw(&worker.gw,1,lane[0]);
                    u64togw(&worker.gw,lo==0?0:1000003,lane[1]);
                    Points::normalize(worker,lane.v,lane.v+1,1);
                },1);
            };
            recovered=false;
            try{normalize_lanes(false);}
            catch(const Hit &){recovered=mpz_cmp_ui(f.v,1000003)==0;}
            if(!recovered)throw std::runtime_error("Saturated denominator lane masked a proper divisor");
            mpz_set_ui(f.v,0);

            bool worker_failed=false;
            try{normalize_lanes(true);}
            catch(const std::runtime_error &error){worker_failed=std::strcmp(error.what(),"selftest point worker failure")==0;}
            if(!worker_failed || mpz_sgn(f.v)!=0)
                throw std::runtime_error("Parallel factor recovery masked a point worker failure");
        }
    }
    if(c.supports_deferred_h_fold() && !c.use_deferred_h_fold(509))
        throw std::runtime_error("Self-test carrier lacks margin for deferred H fold");
    // At 509 roots a lone tail crosses the 128-job batched normalization boundary.
    for(size_t count:{1u,2u,3u,4u,5u,8u,17u,32u,65u,129u,257u,509u}){
        Array roots(c.gw,count);std::vector<uint64_t> expected_roots(count);
        for(size_t i=0;i<count;++i){expected_roots[i]=7919*(i+1)+17;u64togw(&c.gw,expected_roots[i],roots[i]);}
        auto t=retained_ftree(c,roots,0,count);auto rf=reverse(t->polynomial);
        auto inv=c.inverse(rf,count);
        Array h(c.gw,count);for(size_t i=0;i<count;++i)u64togw(&c.gw,103*(i+3),h[i]);
        auto partial=partial_ftree(c,roots,0,count,3);
        // Odd subtrees and the implicit leading ones must survive packing.
        PackedFTree packed;
        Array compact_inverse;
        const auto words=c.binary.size();
        if(exponent && count==129){
            auto root=build_compact_ftree(c,roots,0,count,packed,1,words);
            packed[0]=pack_values(c,roots,count,words);
            compact_inverse=c.inverse(reverse(root),count);
        }
        for(size_t terms:{count,(count+1)/2}){
            auto out=c.scaled_remainder(Array(c.gw,h.v,terms),inv);
            auto rebuilt=c.copy(out);
            descend(c,*t,out);
            descend(c,*partial,rebuilt,&roots);
            Array compact;
            if(compact_inverse.size){
                compact=c.scaled_remainder(Array(c.gw,h.v,terms),compact_inverse);
                Array scratch(c.gw,1);
                double unpack_seconds=0;
                descend_compact(c,packed,1,0,count,compact,scratch[0],words,unpack_seconds);
            }
            for(size_t i=0;i<count;++i){
                mpz_set_ui(y.v,0);for(size_t k=terms;k-->0;){mpz_mul_ui(y.v,y.v,expected_roots[i]);mpz_add_ui(y.v,y.v,103*(k+3));mpz_mod(y.v,y.v,n.v);}
                c.get(x.v,out[i]);if(mpz_cmp(x.v,y.v))throw std::runtime_error("Scaled polynomial descent differs from GMP Horner");
                c.get(x.v,rebuilt[i]);if(mpz_cmp(x.v,y.v))throw std::runtime_error("Rebuilt F subtree differs from GMP Horner");
                if(compact.size){
                    c.get(x.v,compact[i]);
                    if(mpz_cmp(x.v,y.v))throw std::runtime_error("Compact F subtree differs from GMP Horner");
                }
            }
        }
        auto product=c.convolution(h,t->polynomial);auto rem=c.remainder(product,t->polynomial,inv);
        for(size_t i=0;i<rem.size;++i){c.get(x.v,rem[i]);if(mpz_sgn(x.v))throw std::runtime_error("Polynomial remainder differs from exact multiple");}
        // Nonzero remainders across several folds, including packed G workspaces.
        Array accumulator,workspace(c.gw,count+1);
        Array projective_accumulator;
        Integer projective_scale;
        mpz_set_ui(projective_scale.v,1);
        auto reciprocal=reverse(inv);
        PreparedFold prepared;
        if(exponent && count==65){
            prepared.f=c.preprocess(t->polynomial.v,count,count,POLYMULT_MULLO);
            prepared.reciprocal=c.preprocess(reciprocal.data(),count-1,count,POLYMULT_INVEC1_MONIC|POLYMULT_MULHI);
        }
        std::vector<std::unique_ptr<Integer>> expected;
        for(size_t i=0;i<count;++i){
            auto value=std::make_unique<Integer>();mpz_set_ui(value->v,1);
            expected.push_back(std::move(value));
        }
        for(unsigned block=0;block<4;++block){
            const size_t leaves=block<2?count:block==2?(count+1)/2:1;
            const bool signed_block=block!=1;
            if(signed_block){
                Array denominators(c.gw,leaves);
                for(size_t j=0;j<leaves;++j){
                    const auto affine=1237*(j+5)+97*block;
                    u64togw(&c.gw,(j+2)*affine,workspace[j]);
                    u64togw(&c.gw,j+2,denominators[j]);
                }
                Points::normalize(c,workspace.v,denominators.v,leaves,true);
            }else{
                for(size_t j=0;j<leaves;++j)u64togw(&c.gw,1237*(j+5)+97*block,roots[j]);
            }
            auto g=product_tree(c,signed_block?workspace:roots,0,leaves,&workspace,signed_block);
            c.fold(accumulator,workspace,g->polynomial.size-1,t->polynomial,reciprocal,c.use_deferred_h_fold(count));
            auto out=c.scaled_remainder(accumulator,inv);
            descend(c,*t,out);
            Array projective_out;
            if(count<=65){
                Array denominators(c.gw,leaves);
                for(size_t j=0;j<leaves;++j){
                    u64togw(&c.gw,(j+2)*(1237*(j+5)+97*block),workspace[j]);
                    gwsmallmul(&c.gw,-1,workspace[j]);
                    u64togw(&c.gw,j+2,denominators[j]);
                    mpz_mul_ui(projective_scale.v,projective_scale.v,j+2);
                    mpz_mod(projective_scale.v,projective_scale.v,n.v);
                }
                auto coefficients=projective_gtree(c,Array(c.gw,workspace.v,leaves),denominators);
                c.fold(projective_accumulator,workspace,leaves,t->polynomial,reciprocal,false,&coefficients,
                       prepared.f.size?&prepared:nullptr);
                projective_out=prepared.reciprocal.size
                    ?c.scaled_prepared_remainder(c.copy(projective_accumulator),prepared.reciprocal)
                    :c.scaled_remainder(projective_accumulator,inv);
                descend(c,*t,projective_out);
            }
            for(size_t i=0;i<count;++i){
                for(size_t j=0;j<leaves;++j){mpz_set_ui(z.v,expected_roots[i]);mpz_sub_ui(z.v,z.v,1237*(j+5)+97*block);mpz_mul(expected[i]->v,expected[i]->v,z.v);mpz_mod(expected[i]->v,expected[i]->v,n.v);}
                c.get(x.v,out[i]);if(mpz_cmp(x.v,expected[i]->v))throw std::runtime_error("Polynomial fold differs from direct GMP products");
                if(projective_out.size){
                    mpz_mul(y.v,expected[i]->v,projective_scale.v);
                    mpz_mod(y.v,y.v,n.v);
                    c.get(x.v,projective_out[i]);
                    if(mpz_cmp(x.v,y.v))throw std::runtime_error("Projective polynomial fold differs from direct GMP products");
                }
            }
        }
    }
    c.check();
    if(exponent)
        std::printf("gwpoly selftest: M%lu Newton/remainder/scaled-Horner PASS; threads=%u deferred_low=%d maxerr=%.9g\n",
                    exponent,threads,c.use_deferred_h_fold(509),stats.max_roundoff);
    else
        std::printf("gwpoly selftest: composite-ring Newton/remainder/scaled-Horner PASS; threads=%u maxerr=%.9g\n",
                    threads,stats.max_roundoff);
}
}

#include "eds_gw_core.inc"
#include "pm1_gw_core.inc"
#include "polymult_probe.inc"

namespace ecm_gwpoly {
bool measure_costs(mpz_srcptr n,uint64_t lower,uint64_t upper,const Options& o,
                   const TuneCandidate& plan,uint32_t milliseconds,ecm_gw_stage2_costs& costs) {
    if(mpz_cmp_ui(n,2)<=0 || !o.threads || !milliseconds || !plan.poly_size || !plan.fft_length)
        return false;
    const auto begin=Clock::now();
    const auto deadline=begin+std::chrono::milliseconds(milliseconds);
    const auto scratch_limit=std::min<uint64_t>(256,o.memory_mib/8)*1048576;
    const auto expired=[&]{return Clock::now()>=deadline || (o.stop && o.stop());};
    Integer factor;
    Stats stats{};
    std::unique_ptr<Context> owner;
    std::optional<EdsWorkspace> workspace;
    if(o.eds_length) {
        workspace.emplace(n,factor.v,lower,upper,o);
    } else {
        owner=std::make_unique<Context>(n,factor.v,o,stats,static_cast<size_t>(plan.poly_size));
    }
    auto& c=workspace?*workspace->context:*owner;
    const auto& layout=workspace?workspace->gwstats:stats;
    if(layout.fft_length!=plan.fft_length || std::strncmp(layout.fft_description,plan.fft_layout,256) ||
       std::strncmp(layout.polymult_isa,plan.polymult_isa,16))return false;
    costs={};
    costs.setup=seconds(begin);
    const auto slot=uint64_t(gwnum_size(&c.gw))+64;
    const auto fixed=uint64_t(gwmemused(&c.gw))+(24ull*o.threads+16)*slot;
    if(fixed>=scratch_limit || expired())return false;
    const auto free_bytes=scratch_limit-fixed;

    // Warm a dependent multiplication chain before pricing it. The same
    // FFT flags are used by the Stage 2 recurrence and product accumulators.
    {
        auto a=c.constant(181), b=c.constant(262147);
        const auto mul=[&]{gwmul3(&c.gw,a[0],b[0],a[0],GWMUL_FFT_S2|GWMUL_STARTNEXTFFT);};
        mul();
        for(unsigned trial=0;trial<3 && !expired();++trial) {
            const auto start=Clock::now();
            uint64_t count=0;
            do {
                for(unsigned i=0;i<8;++i)mul();
                count+=8;
            }while(seconds(start)<.006 && !expired());
            const auto price=seconds(start)/count;
            if(!costs.serial_mul || price<costs.serial_mul)costs.serial_mul=price;
        }
    }
    if(!costs.serial_mul)return false;
    {
        // Every helper reads and writes disjoint coefficients. Include the
        // output row in the working set, as in a recurrence or normalization
        // pass; a single hot accumulator hides that traffic at wide FFTs.
        const auto llc=uint64_t(std::max(8192,CPU_L3_CACHE_SIZE))*1024;
        const auto slots=static_cast<size_t>(std::min(free_bytes/2,2*llc)/(3*slot));
        if(slots>=o.threads && !expired()) {
            Array lhs(c.gw,slots), rhs(c.gw,slots), output(c.gw,slots);
            for(size_t i=0;i<slots;++i) {
                if(i%128==0 && expired())return false;
                u64togw(&c.gw,1933+i,lhs[i]);
                u64togw(&c.gw,262147+37*i,rhs[i]);
                u64togw(&c.gw,0,output[i]);
                gwfft(&c.gw,lhs[i],lhs[i]);
                gwfft(&c.gw,rhs[i],rhs[i]);
            }
            constexpr unsigned passes=3;
            std::vector<double> worker_seconds(o.threads);
            parallel_points(c,o.threads,[&](Context& worker,size_t i,size_t) {
                const auto first=i*slots/o.threads,last=(i+1)*slots/o.threads;
                const auto sweep=[&] {
                    for(size_t k=first;k<last;++k){
                        gwmul3(&worker.gw,lhs[k],rhs[k],output[k],GWMUL_STARTNEXTFFT);
                        // The next recurrence or polynomial level consumes
                        // this coefficient in the FFT domain.
                        gwfft(&worker.gw,output[k],output[k]);
                    }
                };
                sweep();
                const auto start=Clock::now();
                for(unsigned pass=0;pass<passes;++pass)sweep();
                worker_seconds[i]=seconds(start);
            },1);
            // The wall time comes from the slowest slice. Context creation
            // and helper startup are outside the per-coefficient interval.
            costs.stream_mul=*std::max_element(worker_seconds.begin(),worker_seconds.end())/(slots*passes);
        }
    }
    if(!costs.stream_mul)costs.stream_mul=costs.serial_mul;
    {
        Integer input,value,result;
        gmp_randstate_t random;
        gmp_randinit_mt(random);
        gmp_randseed_ui(random,2026);
        mpz_urandomm(input.v,random,n);
        gmp_randclear(random);
        auto residue=c.constant(0);
        c.put(input.v,residue[0]);
        gwfft(&c.gw,residue[0],residue[0]);
        const auto inverse_start=Clock::now();
        unsigned trials=0;
        do {
            c.get(value.v,residue[0]);
            if(!mpz_invert(result.v,value.v,n))mpz_set_ui(result.v,1);
            c.put(result.v,residue[0]);
            gwfft(&c.gw,residue[0],residue[0]);
            ++trials;
        }while(trials<32 && seconds(inverse_start)<.008 && !expired());
        costs.inverse=seconds(inverse_start)/trials;
        const auto gcd_start=Clock::now();
        trials=0;
        do {
            c.get(value.v,residue[0]);
            mpz_gcd(result.v,value.v,n);
            ++trials;
        }while(trials<32 && seconds(gcd_start)<.008 && !expired());
        costs.gcd=seconds(gcd_start)/trials;
    }
    // Keep one last shape between the regular anchors when the next anchor
    // would cross the scratch limit. FFT interpolation uses the actual
    // coefficient layout even at the largest admitted polynomial size.
    const auto fits=[&](size_t degree) {
        const size_t length=polymult_fft_size(2*degree);
        polymult_set_num_threads(&c.pm,c.pm.max_num_threads);
        const auto scratch=std::max(polymult_mem_required(&c.pm,length,length,POLYMULT_CIRCULAR),
                                    polymult_mem_required(&c.pm,degree,degree,0));
        const auto spectrum_bytes=length>=256?length*c.pm.num_lines*2.*sizeof(double)*
            ((c.pm.cpu_flags&CPU_AVX512F)?8:(c.pm.cpu_flags&CPU_AVX)?4:2):0.;
        return (degree+2*length+32)*double(slot)+spectrum_bytes+sizeof(double)*double(scratch)<=free_bytes;
    };
    size_t previous=0;
    for(size_t anchor:{2,8,32,128,512,2048,8192,32768}) {
        if(expired())break;
        size_t degree=anchor;
        if(!fits(degree)){
            if(!previous || !fits(degree/2))break;
            degree/=2;
        }
        const size_t length=polymult_fft_size(2*degree);
        Array a(c.gw,degree), b(c.gw,length), out(c.gw,length+1);
        for(size_t i=0;i<degree;++i)u64togw(&c.gw,113+37*i,a[i]);
        for(size_t i=0;i<length;++i)u64togw(&c.gw,197+41*i,b[i]);
        const auto price=[&](auto operation) {
            if(expired())return 0.;
            operation();
            if(expired())return 0.;
            const auto start=Clock::now();
            unsigned count=0;
            do {operation();++count;}while(count<48 && seconds(start)<.003 && !expired());
            return seconds(start)/count;
        };
        // Preserve each observed operation if a later variant runs out of
        // time. Missing variants can use earlier lengths on the same FFT.
        auto& sample=costs.poly[costs.samples];
        sample.degree=degree;
        sample.circular_length=length;
        sample.tree=price([&]{c.monic_coefficients(a.v,degree,b.v,degree,out.v,false);});
        if(!sample.tree)break;
        ++costs.samples;
        sample.truncated=price([&]{c.product(a.v,degree,b.v,degree,out.v,0,degree,POLYMULT_MULLO);});
        if(!sample.truncated || expired())break;
        Array h(c.gw,a.v,degree), f(c.gw,b.v,degree), g(c.gw,out.v,degree+1);
        View reciprocal(b.v+degree,b.v+2*degree);
        u64togw(&c.gw,1,g[degree]);
        sample.fold=price([&]{c.fold(h,g,degree,f,reciprocal,false);});
        if(!sample.fold || expired())break;
        const auto count=length-degree+1;
        gwarray spectrum=nullptr;
        size_t spectrum_length=0;
        gw_eds_core::eds_modulus mod{n,double(slot)};
        mod.context=&c;
        sample.circular=price([&]{gw_eds_core::gw_middle(&mod,out.v,a.v,&spectrum,&spectrum_length,
                                                         degree,b.v,count,length,false);});
        if(!sample.circular || expired())break;
        sample.circular_tail=price([&]{gw_eds_core::gw_middle(&mod,out.v,a.v,&spectrum,&spectrum_length,
                                                              degree,b.v,std::max<size_t>(1,count/4),length,false);});
        if(!sample.circular_tail || expired())break;
        if(length>=256){
            polymult_set_num_threads(&c.pm,c.pm.max_num_threads);
            const auto start=Clock::now();
            auto prepared=polymult_preprocess(&c.pm,a.v,degree,length,length,POLYMULT_CIRCULAR|POLYMULT_PRE_FFT);
            if(!prepared)throw std::bad_alloc();
            Array spectrum_owner(c.gw,prepared,degree);
            spectrum_owner.owned=true;
            spectrum=prepared;
            spectrum_length=length;
            sample.prepare=seconds(start);
            sample.circular_prepared=price([&]{gw_eds_core::gw_middle(&mod,out.v,a.v,&spectrum,&spectrum_length,
                                                                    degree,b.v,count,length,true);});
            if(!sample.circular_prepared)break;
        }
        previous=degree;
        if(degree!=anchor)break;
    }
    if(!(o.stop && o.stop()))c.check("Stage 2 component probe");
    return costs.samples && costs.poly[0].fold && costs.poly[0].circular_tail && !(o.stop && o.stop());
}
}
