// Built in gwpoly.cpp so both CPU Stage 2 engines share the same GWNUM context.
namespace ecm_gwpoly {
namespace gw_eds_core {
using mpres_t = gwnum[1];
using eds_ref = gwnum*;
using spv_size_t = size_t;
constexpr size_t helper_scratch_size = 4;

struct eds_modulus {
    mpz_srcptr orig_modulus;
    double residue_bytes;
    double spectrum_bytes = 0;
    size_t final_lanes = 0;
    int preferred_lanes = eds_lanes_auto;
    bool final_cache = false;
    bool tile_last_home = false;
    size_t preferred_length = 0;
    std::vector<std::pair<double, int64_t>>* ranked_wheels = nullptr;
    unsigned planned_threads = 1;
    Context* context = nullptr;
    gwhandle* arithmetic = nullptr;
    bool speculative = false;
    const void* plan = nullptr;
    gwnum scratch = nullptr, zero = nullptr;
    gwarray helper_scratch = nullptr;
    Integer value;
    std::vector<uint32_t> binary;
    size_t parallel_chains = 0, parallel_vectors = 0, chain_replays = 0;
    double chain_seconds = 0, vector_seconds = 0;
    uint64_t poly_calls = 0;
};
using mpmod_t = eds_modulus*;
struct curve { mpres_t x, y, A; };

static mpres_t* gw_vector(mpmod_t m, size_t n) {
    auto v = gwalloc_array(m->arithmetic, std::max<size_t>(1,n));
    if (!v) throw std::bad_alloc();
    return reinterpret_cast<mpres_t*>(v);
}
static void mpres_init(eds_ref r, mpmod_t m) {
    *r = gwalloc(m->arithmetic);
    if (!*r) throw std::bad_alloc();
}
static void mpres_clear(eds_ref r, mpmod_t m) { gwfree(m->arithmetic,*r); }
static void mpres_set(eds_ref r, const gwnum* a, mpmod_t m) {
    if (r!=a) gwcopy(m->arithmetic,*a,*r);
}
static void mpres_set_ui(eds_ref r, uint64_t a, mpmod_t m) { u64togw(m->arithmetic,a,*r); }
static void mpres_set_z(eds_ref r, mpz_srcptr a, mpmod_t m) {
    size_t count=0;
    mpz_export(m->binary.data(),&count,-1,4,0,0,a);
    if (count) binarytogw(m->arithmetic,m->binary.data(),static_cast<uint32_t>(count),*r);
    else u64togw(m->arithmetic,0,*r);
}
static void residue_swap(eds_ref a, eds_ref b) { std::swap(*a,*b); }

static constexpr int keep_pair = GWMUL_FFT_S12 | GWMUL_STARTNEXTFFT;
static void mpres_mul(eds_ref r, eds_ref a, eds_ref b, mpmod_t m) {
    gwmul3(m->arithmetic,*a,*b,*r,keep_pair);
}
static void mpres_mul_read(eds_ref r, eds_ref a, eds_ref b, mpmod_t m) {
    gwmul3(m->arithmetic,*a,*b,*r,GWMUL_PRESERVE_S1|GWMUL_PRESERVE_S2|GWMUL_STARTNEXTFFT);
}
static void mpres_sqr(eds_ref r, eds_ref a, mpmod_t m) {
    gwsquare2(m->arithmetic,*a,*r,GWMUL_FFT_S1|GWMUL_STARTNEXTFFT);
}
static void gw_diff_prod(mpmod_t m, eds_ref r, eds_ref a, eds_ref b, eds_ref c, eds_ref d) {
    gwmulmulsub5(m->arithmetic,*a,*b,*c,*d,*r,GWMUL_FFT_S1234|GWMUL_STARTNEXTFFT);
}
static void mpres_add(eds_ref r, eds_ref a, eds_ref b, mpmod_t m) {
    auto& gw=*m->arithmetic;
    gwfft(&gw,*a,*a);
    if (a!=b) gwfft(&gw,*b,*b);
    gwadd3o(&gw,*a,*b,*r,a==b?GWADD_SQUARE_INPUT|GWADD_NON_RANDOM_DATA:GWADD_MUL_INPUT);
}
static void mpres_sub(eds_ref r, eds_ref a, eds_ref b, mpmod_t m) {
    auto& gw=*m->arithmetic;
    gwfft(&gw,*a,*a);
    if (a!=b) gwfft(&gw,*b,*b);
    gwsub3o(&gw,*a,*b,*r,GWADD_MUL_INPUT);
}
static void mpres_neg(eds_ref r, eds_ref a, mpmod_t m) {
    mpres_sub(r,&m->zero,a,m);
}
static void mpres_mul_ui(eds_ref r, eds_ref a, unsigned long b, mpmod_t m) {
    auto& gw=*m->arithmetic;
    gwunfft(&gw,*a,*r);
    gwsmallmul(&gw,static_cast<double>(b),*r);
}
static void export_residue(mpmod_t m, const gwnum* a) {
    gwunfft(m->arithmetic,*a,m->scratch);
    const auto len=gwtobinary(m->arithmetic,m->scratch,m->binary.data(),static_cast<uint32_t>(m->binary.size()));
    if (len<0) throw std::runtime_error("GWNUM EDS residue conversion failed");
    mpz_import(m->value.v,static_cast<size_t>(len),-1,4,0,0,m->binary.data());
    mpz_mod(m->value.v,m->value.v,m->orig_modulus);
}
static int mpres_invert(eds_ref r, const gwnum* a, mpmod_t m) {
    export_residue(m,a);
    if (!mpz_invert(m->value.v,m->value.v,m->orig_modulus)) return 0;
    mpres_set_z(r,m->value.v,m);
    return 1;
}
static void mpres_gcd(mpz_ptr out, eds_ref a, mpmod_t m) {
    export_residue(m,a);
    mpz_gcd(out,m->value.v,m->orig_modulus);
}
static void gcd_cofactor(mpmod_t m, mpz_ptr out, eds_ref a, mpz_srcptr live) {
    export_residue(m,a);
    mpz_gcd(out,m->value.v,live);
}

// The circular wrap at length L can affect only the n-1 discarded low coefficients.
static bool gw_middle(mpmod_t m, gwarray out, gwarray source, gwarray* prepared,
                      size_t* prepared_length, size_t n, gwarray kernel,
                      size_t count, size_t length, bool cache, bool fixed_spectrum=false, bool defer_unfft=false) {
    auto& c=*m->context;
    if(fixed_spectrum && (!cache || !*prepared || *prepared_length!=length ||
                          n+count-1>length || (c.o.check && !source)))
        throw std::logic_error("Invalid EDS fixed spectrum");
    const auto kernel_size=fixed_spectrum?length:n+count-1;
    const bool circular=n+kernel_size-1>length;
    const int wrap=circular?POLYMULT_CIRCULAR:0;
    const bool full=cache && circular && kernel_size==length && length>=256;
    polymult_set_num_threads(&c.pm,length>=256?c.pm.max_num_threads:1);
    std::optional<PolymultScope> scope;
    if(length>=1024 && kernel_size==length){
        const auto choice=c.policy(full?ecm_pm::prepared:ecm_pm::raw,length,n);
        if(choice!=ecm_pm::standard)scope.emplace(c.pm,choice,length);
    }
    const bool reuse=full && *prepared && *prepared_length==length;
    if (full && !reuse) {
        gwfree_array(&c.gw,*prepared);
        *prepared=polymult_preprocess(&c.pm,source,n,kernel_size,length,
                                      POLYMULT_CIRCULAR|POLYMULT_PRE_FFT);
        if (!*prepared) throw std::bad_alloc();
        *prepared_length=length;
    }
    // The last progression writes its output over the dead kernel prefix.
    // Form both GMP references while every input is still intact.
    Integer expected[2];
    const size_t checks=c.o.check?std::min<size_t>(2,count):0;
    for (size_t edge=0;edge<checks;++edge) {
        Integer a;
        const size_t i=edge?count-1:0;
        for (size_t j=0;j<n;++j) {
            export_residue(m,source+j);
            mpz_set(a.v,m->value.v);
            export_residue(m,kernel+i+n-1-j);
            mpz_addmul(expected[edge].v,a.v,m->value.v);
        }
        mpz_mod(expected[edge].v,expected[edge].v,m->orig_modulus);
    }
    polymult2(&c.pm,full?*prepared:source,n,kernel,kernel_size,out,count,nullptr,
              circular?length:0,n-1,wrap|POLYMULT_MULMID|(defer_unfft?POLYMULT_NO_UNFFT:POLYMULT_NEXTFFT));
    ++m->poly_calls;
    for (size_t edge=0;edge<checks;++edge) {
        const auto i=edge?count-1:0;
        if (defer_unfft) gwunfft(&c.gw,out[i],out[i]);
        export_residue(m,out+i);
        if (mpz_cmp(expected[edge].v,m->value.v)!=0)
            throw std::runtime_error("GWNUM EDS middle coefficient disagrees with GMP");
        ++c.stats.checked_values;
    }
    if (gw_test_for_error(&c.gw) || gw_get_maxerr(&c.gw)>0.40)
        throw std::runtime_error("GWNUM EDS polynomial arithmetic failed roundoff checking");
    return reuse;
}
static long cputime() {
    return static_cast<long>(std::chrono::duration_cast<std::chrono::milliseconds>(
        Clock::now().time_since_epoch()).count() % (1u<<30));
}
static long realtime() { return cputime(); }
static long elltime(long a,long b) { return (b-a+(1u<<30)) % (1u<<30); }
enum { OUTPUT_ERROR, OUTPUT_NORMAL, OUTPUT_VERBOSE };
static thread_local bool quiet_output=false;
template<typename... Args>
static void outputf(int level, const char* format, Args... args) {
    if(quiet_output && level!=OUTPUT_ERROR)return;
    auto* stream=level==OUTPUT_ERROR?stderr:stdout;
    gmp_fprintf(stream,format,args...);
    std::fflush(stream);
}

// The C core owns its coefficient arrays through GWNUM. Track its small C
// allocations as well so a failed GWNUM allocation cannot strand pointer tables.
class PointerTables {
    std::vector<void*> tables;
public:
    ~PointerTables() { for (auto p:tables) std::free(p); }
    void* make(size_t size, bool clear=false) {
        void* p=clear?std::calloc(1,size):std::malloc(size);
        if (!p) throw std::bad_alloc();
        try { tables.push_back(p); } catch (...) { std::free(p); throw; }
        return p;
    }
    void release(void* p) {
        if (!p) return;
        auto position=std::find(tables.begin(),tables.end(),p);
        if (position!=tables.end()) tables.erase(position);
        std::free(p);
    }
};
static thread_local PointerTables* tables;

struct ActiveTables {
    PointerTables* previous;
    explicit ActiveTables(PointerTables* active):previous(tables){tables=active;}
    ~ActiveTables(){tables=previous;}
};

struct eds_s;
template<class Function>
static int run_ranges(eds_s*, size_t, size_t, bool, const Function&);

#define ECM_EDS_GW_CORE
#define ECM_NO_FACTOR_FOUND 0
#define ECM_ERROR -1
#define ECM_FACTOR_FOUND_STEP2 2
#define MIN(a,b) ((a)<(b)?(a):(b))
#define MAX(a,b) ((a)>(b)?(a):(b))
#define ASSERT_ALWAYS(cond) do { if (!(cond)) throw std::logic_error("GWNUM EDS invariant: " #cond); } while (0)
#define residue_gcd(E,f,a,n) gcd_cofactor((E)->mod,f,a,n)
#define malloc(size) tables->make(size)
#define calloc(n,size) tables->make((n)*(size),true)
#define free(p) tables->release(p)
#include "eds.c"
#undef free
#undef calloc
#undef malloc
#undef ASSERT_ALWAYS
#undef residue_gcd
#undef ECM_EDS_GW_CORE

// The same helpers and per-thread GWNUM clones serve polynomial and scalar work.
// A helper can start late or service several chunks. Claim chunks explicitly.
template<class Function>
static int run_ranges(eds_t* parent, size_t count, size_t min_chunk, bool chains,
                      const Function& function) {
    auto& pm=parent->mod->context->pm;
    const size_t chunks=std::min<size_t>(pm.max_num_threads,count/min_chunk);
    if (chunks<2) return function(parent,0,count,0);
    struct Result {
        int code=EDS_OK;
        unsigned long long muls=0, inversions=0;
        std::exception_ptr error;
    };
    std::vector<Result> results(chunks);
    struct Work {
        eds_t& parent;
        const Function& function;
        size_t count;
        std::vector<Result>& results;
        bool chains;
        std::atomic<size_t> next{0};
        void execute(gwhandle& gw) noexcept {
            for (;;) {
                const auto i=next.fetch_add(1,std::memory_order_relaxed);
                if (i>=results.size()) return;
                auto& result=results[i];
                try {
                    PointerTables workspace;
                    ActiveTables active(&workspace);
                    eds_modulus modulus{parent.N,parent.mod->residue_bytes};
                    modulus.arithmetic=&gw;
                    // The parent's zero is fully FFTed before any helpers run.
                    modulus.zero=parent.mod->zero;
                    modulus.speculative=chains;
                    if (chains) modulus.binary.resize(parent.mod->binary.size());
                    auto local=parent.mod->helper_scratch+i*helper_scratch_size;
                    if (chains) modulus.scratch=local[3];
                    eds_t worker{};
                    worker.mod=&modulus;
                    worker.N=parent.N;
                    worker.nthr=1;
                    worker.stop=parent.stop;
                    worker.IF=parent.IF;
                    worker.nIF=parent.nIF;
                    worker.t0[0]=local[0]; worker.t1[0]=local[1]; worker.t2[0]=local[2];
                    result.code=function(&worker,count*i/results.size(),
                                         count*(i+1)/results.size(),i);
                    result.muls=worker.nmul;
                    result.inversions=worker.ninv;
                } catch (...) {
                    result.error=std::current_exception();
                }
            }
        }
    } work{*parent,function,count,results,chains};
    const auto started=Clock::now();
    polymult_set_num_threads(&pm,static_cast<unsigned>(chunks));
    pm.helper_callback=[](int,gwhandle* gw,void* data) {
        static_cast<Work*>(data)->execute(*gw);
    };
    pm.helper_callback_data=&work;
    polymult_launch_helpers(&pm);
    pm.helper_callback=nullptr;
    pm.helper_callback_data=nullptr;
    if (chains) {
        ++parent->mod->parallel_chains;
        parent->mod->chain_seconds+=seconds(started);
    } else {
        ++parent->mod->parallel_vectors;
        parent->mod->vector_seconds+=seconds(started);
    }
    int code=EDS_OK;
    for (const auto& item:results) {
        if (item.error) std::rethrow_exception(item.error);
        parent->nmul+=item.muls;
        parent->ninv+=item.inversions;
        if (item.code==EDS_STOP || code==EDS_OK) code=item.code;
    }
    if (code==EDS_STOP) parent->status=EDS_STOP;
    return code;
}

static bool convert_point(mpz_ptr factor, mpz_srcptr n, mpz_srcptr u, mpz_srcptr a24,
                          Integer& x, Integer& y, Integer& a) {
    Integer g, inverse, tmp;
    mpz_mul_ui(a.v,a24,4);
    mpz_sub_ui(a.v,a.v,2);
    mpz_add(g.v,u,a.v);
    mpz_mul(g.v,g.v,u);
    mpz_add_ui(g.v,g.v,1);
    mpz_mul(g.v,g.v,u);
    mpz_mod(g.v,g.v,n);
    mpz_mul_ui(tmp.v,g.v,3);
    mpz_mul(tmp.v,tmp.v,g.v);
    if (!mpz_invert(inverse.v,tmp.v,n)) {
        mpz_gcd(factor,tmp.v,n);
        return false;
    }
    mpz_mul_ui(x.v,u,3);
    mpz_add(x.v,x.v,a.v);
    mpz_mul(x.v,x.v,g.v);
    mpz_mul(x.v,x.v,inverse.v);
    mpz_mod(x.v,x.v,n);
    mpz_mul(a.v,a.v,a.v);
    mpz_ui_sub(a.v,3,a.v);
    mpz_mul(a.v,a.v,inverse.v);
    mpz_mod(a.v,a.v,n);
    mpz_mul_ui(y.v,g.v,3);
    mpz_mul(y.v,y.v,inverse.v);
    mpz_mod(y.v,y.v,n);
    return true;
}
} // namespace gw_eds_core

const char* eds_load_error() { return nullptr; }
bool eds_tuning_available() { return true; }
bool eds_lane_plans_available() { return true; }
bool eds_progress_available() { return true; }

namespace {
void validate_eds(mpz_srcptr n,uint64_t lower,uint64_t upper,const Options& o) {
    if(lower<2 || lower>=upper || upper>=(uint64_t{1}<<61) || o.d>INT32_MAX || o.d==1 ||
       o.eds_length>(1u<<19) || !o.memory_mib || !o.threads || o.threads>1024 ||
       (!valid_eds_lanes(o.eds_lanes) && o.eds_lanes!=eds_lanes_auto && o.eds_lanes!=eds_lanes_enabled) ||
       mpz_cmp_ui(n,3)<=0 || mpz_even_p(n) || o.exponent>1000000000)
        throw std::invalid_argument("Invalid GWNUM EDS input");
}

// GWNUM 31.6 derives its FFT cutoffs from a vector size in doubles
// and cache capacities in bytes. Keep small transforms on the stock
// path. For large AVX-512 convolutions compare like units instead.
static void tune_eds_polymult(pmhandle& pm) {
    if (!(pm.cpu_flags & CPU_AVX512F)) return;
    constexpr uint32_t floor = 49152;
    pm.two_pass_start=std::min(pm.two_pass_start,std::max<uint32_t>(floor,pm.two_pass_start/sizeof(double)));
    pm.mt_ffts_start=std::min(pm.mt_ffts_start,std::max<uint64_t>(floor+1,pm.mt_ffts_start/sizeof(double)));
}

uint64_t max_polymult_scratch(pmhandle& pm,size_t cap) {
    // A shorter transform can use a private buffer per helper while a
    // longer transform shares a buffer. Budget the peak across lengths.
    uint64_t peak=0;
    for(size_t length=gw_eds_core::middle_length(1);length<=cap;
        length=gw_eds_core::middle_length(length+1))
        peak=std::max(peak,polymult_mem_required(&pm,length,length,POLYMULT_CIRCULAR));
    return peak;
}

struct EdsWorkspace {
    gw_eds_core::eds_modulus mod;
    gw_eds_core::eds_plan_t plan{};
    Stats gwstats{};
    Integer lo,hi;
    std::unique_ptr<Context> context;
    double budget, fixed=0;

    EdsWorkspace(mpz_srcptr n,mpz_ptr factor,uint64_t lower,uint64_t upper,const Options& o,
                 std::vector<std::pair<double,int64_t>>* wheels=nullptr)
        : mod{n,static_cast<double>(o.exponent?o.exponent:mpz_sizeinbase(n,2))*(o.exponent?0.45:0.70)+256},
          budget(static_cast<double>(o.memory_mib)*1048576.0) {
        using namespace gw_eds_core;
        set_u64(lo.v,lower);
        set_u64(hi.v,upper);
        mod.preferred_length=static_cast<size_t>(o.eds_length);
        mod.preferred_lanes=o.eds_lanes;
        mod.ranked_wheels=wheels;
        mod.planned_threads=o.threads;
        // The first pass bounds the coefficient FFT safety margin. Replan using
        // the library's actual coefficient and scratch sizes before allocating.
        const auto d=static_cast<long>(o.d);
        // With both D and L pinned there is no search. The provisional
        // bytes per residue can exceed the real allocation. Validate geometry
        // here, then enforce the full byte limit in fit_layout below.
        const bool pinned=d>1 && mod.preferred_length;
        if (eds_plan(&plan,&mod,lo.v,hi.v,d,pinned?0:budget,1ul<<19,0,0,0))
            throw std::runtime_error("GWNUM EDS has no candidate within the memory budget");
        mod.ranked_wheels=nullptr;
        const auto cap=std::max(plan.l,plan.lb);
        // A Toeplitz product sums at most phi(D) terms per coefficient.
        // Bound the shorter operand separately from the transform size.
        const auto phi_cap=pinned?static_cast<unsigned long>(plan.phi):static_cast<unsigned long>(std::min<double>(cap,
            std::max<double>(plan.phi,budget/mod.residue_bytes/7.0)));
        context=std::make_unique<Context>(n,factor,o,gwstats,cap,false,phi_cap);
        if (!fit_layout(*context,d,cap,phi_cap,mod.preferred_length))
            throw std::runtime_error("GWNUM EDS has no plan within the memory budget");

        // The first layout reserves capacity for other wheels that can win
        // the memory-based replan. The selected wheel needs only its own
        // coefficient count and polynomial FFT length.
        const auto exact_cap=std::max(plan.l,plan.lb);
        const auto exact_phi=static_cast<unsigned long>(plan.phi);
        if (exact_cap<cap || exact_phi<phi_cap) {
            Stats exact_stats{};
            Context preflight(n,factor,o,exact_stats,exact_cap,true,exact_phi);
            if (exact_stats.fft_length<gwstats.fft_length) {
                const auto original_stats=gwstats;
                auto exact=std::make_unique<Context>(n,factor,o,gwstats,exact_cap,false,exact_phi);
                if (fit_layout(*exact,static_cast<long>(plan.D),exact_cap,exact_phi,plan.l))
                    context=std::move(exact);
                else
                    gwstats=original_stats;
            }
        }
        mod.plan=&plan;
    }

    bool fit_layout(Context& ctx,long d,size_t cap,unsigned long phi_cap,size_t length) {
        gw_eds_core::eds_modulus layout{mod.orig_modulus,
            static_cast<double>(gwnum_size(&ctx.gw))+sizeof(gwnum)};
        layout.context=&ctx;
        layout.preferred_length=length;
        layout.preferred_lanes=mod.preferred_lanes;
        layout.planned_threads=ctx.o.threads;
        const int flags=ctx.pm.cpu_flags;
        const unsigned lanes=(flags&CPU_AVX512F)?8:(flags&CPU_AVX)?4:(flags&CPU_SSE2)?2:1;
        layout.spectrum_bytes=static_cast<double>(ctx.pm.num_lines)*lanes*2*sizeof(double);
        tune_eds_polymult(ctx.pm);
        const auto scratch=max_polymult_scratch(ctx.pm,cap);
        // In 31.6 the FFT term in the scratch estimate counts doubles.
        const auto threads=ctx.o.threads;
        const auto overhead=static_cast<double>(gwmemused(&ctx.gw))+sizeof(double)*static_cast<double>(scratch)
                            +(threads>1?24.0*threads*layout.residue_bytes:0.0);
        if (overhead>=budget || eds_plan(&plan,&layout,lo.v,hi.v,d,budget-overhead,
                                        static_cast<unsigned long>(cap),0,phi_cap,0))
            return false;
        fixed=overhead;
        mod.context=&ctx;
        mod.arithmetic=&ctx.gw;
        mod.binary.resize(ctx.binary.size());
        mod.residue_bytes=layout.residue_bytes;
        mod.spectrum_bytes=layout.spectrum_bytes;
        return true;
    }

    // Offer one cached challenger at the same D and lane count. The
    // transform estimate orders trials only. The existing whole-curve
    // selector compares elapsed time including recurrence and reduction.
    uint64_t cached_challenger() const {
        using namespace gw_eds_core;
        if(plan.cache || !plan.lanes || plan.l<49152 || context->o.check)return 0;
        const auto terms=plan.m1+1-std::max(plan.m0,plan.kn);
        const auto phi=uint64_t(plan.phi);
        if(terms<2*int64_t(plan.l-phi+1))return 0;
        const auto shifts=uint64_t(terms);
        const auto work=[&](uint64_t length,bool cached){
            const auto block=length-phi+1,blocks=(shifts+block-1)/block;
            return (cached?2.*blocks+1.:3.*blocks)*length*std::log2(double(length));
        };
        double best=work(plan.l,false);
        uint64_t winner=0;
        for(auto length=middle_length(2*phi);length<plan.l;length=middle_length(length+1)){
            if(!reuse_source_rows(phi,shifts,length,unsigned(plan.lanes)))continue;
            const double rows=640.+length+phi+1.+final_progression::workspace_rows*plan.lanes;
            if(fixed+rows*mod.residue_bytes+length*mod.spectrum_bytes>budget)continue;
            const auto score=work(length,true);
            if(score<best){best=score;winner=length;}
        }
        return winner;
    }

    ecm_gw_eds_tune_plan describe(uint64_t bits) const {
        const auto& fft = context->gw;
        const auto ceiling = std::max(bits, fft_exponent_ceiling(fft, fft.polymult_safety_margin));
        ecm_gw_eds_tune_plan candidate{{uint64_t(plan.D),uint64_t(plan.phi),gwstats.fft_length,
            bits,ceiling,0,(plan.mem+fixed)/1048576.0,{},{}},plan.l,uint32_t(plan.lanes),plan.cache};
        std::snprintf(candidate.base.fft_layout,sizeof(candidate.base.fft_layout),"%s",gwstats.fft_description);
        std::snprintf(candidate.base.polymult_isa,sizeof(candidate.base.polymult_isa),"%s",gwstats.polymult_isa);
        return candidate;
    }
};
}

std::vector<ecm_gw_eds_tune_plan> eds_tune_candidates(mpz_srcptr n,uint64_t lower,uint64_t upper,const Options& o) {
    validate_eds(n,lower,upper,o);
    const unsigned limit=o.tune_candidate_limit?o.tune_candidate_limit:3;
    if(limit>max_tune_candidates)throw std::invalid_argument("Invalid GWNUM EDS candidate limit");
    const auto stopped=[&]{return o.stop && o.stop();};
    if(stopped())return {};
    Integer factor;
    std::vector<std::pair<double,int64_t>> wheels;
    uint64_t baseline_d, baseline_length, challenger=0;
    int baseline_lanes;
    {
        EdsWorkspace baseline(n,factor.v,lower,upper,o,limit>1 && !o.d?&wheels:nullptr);
        if(limit>1 && !o.eds_length)challenger=baseline.cached_challenger();
        baseline_d=baseline.plan.D;
        baseline_length=baseline.plan.l;
        baseline_lanes=static_cast<int>(baseline.plan.lanes);
    }
    std::sort(wheels.begin(),wheels.end());
    std::vector<ecm_gw_eds_tune_plan> result;
    const uint64_t bits=o.exponent?o.exponent:mpz_sizeinbase(n,2);
    const auto try_plan=[&](const Options& trial,bool require_cache=false) {
        if(result.size()>=limit || stopped())return;
        try {
            auto exact=trial;
            if(!exact.eds_length || (o.eds_explore_lanes && exact.eds_lanes<0)) {
                const EdsWorkspace initial(n,factor.v,lower,upper,trial);
                exact.d=initial.plan.D;
                exact.eds_length=initial.plan.l;
                if(o.eds_explore_lanes)exact.eds_lanes=static_cast<int>(initial.plan.lanes);
            }
            // Recheck the exact length and recurrence before emitting a candidate.
            const auto candidate=EdsWorkspace(n,factor.v,lower,upper,exact).describe(bits);
            if(require_cache && !candidate.cache)return;
            if(std::none_of(result.begin(),result.end(),[&](const auto& other) {
                return other.base.d==candidate.base.d && other.length==candidate.length &&
                       other.lanes==candidate.lanes && other.cache==candidate.cache &&
                       std::string_view(other.base.fft_layout)==candidate.base.fft_layout;
            }))result.push_back(candidate);
        } catch(const std::runtime_error&) { if(stopped())throw; }
    };
    // Recheck the actual automatic winner. A second search with just D
    // pinned can select a different length and lose a feasible endpoint.
    auto trial=o;
    trial.d=baseline_d;
    auto first=trial;
    first.eds_length=baseline_length;
    first.eds_lanes=baseline_lanes;
    try_plan(first);
    if(result.empty() && !o.eds_length)try_plan(trial);
    if(!result.empty() && limit>1) {
        const auto length=result.front().length;
        const auto lanes=result.front().lanes;
        if(challenger && !result.front().cache && length==baseline_length){
            auto alternate=first;
            alternate.eds_length=challenger;
            try_plan(alternate,true);
        }
        const auto lane_plan=[&](int width) {
            if(width==static_cast<int>(lanes) || (width==0 && o.eds_lanes==eds_lanes_enabled))return;
            auto alternate=o;
            alternate.d=baseline_d;
            alternate.eds_length=length;
            alternate.eds_lanes=width;
            const auto before=result.size();
            try_plan(alternate);
            if(result.size()==before && (alternate.d!=o.d || alternate.eds_length!=o.eds_length)) {
                alternate.d=o.d;
                alternate.eds_length=o.eds_length;
                try_plan(alternate);
            }
        };
        const bool compare_lanes=o.eds_explore_lanes && o.eds_lanes<0;
        if(compare_lanes)lane_plan(lanes && o.eds_lanes==eds_lanes_auto?0:lanes==64?128:64);
        if(!o.eds_length) {
            trial.eds_length=gw_eds_core::middle_length(length+std::max<uint64_t>(1,length/4));
            try_plan(trial);
        }
        if(compare_lanes) {
            const auto preferred=gw_eds_core::preferred_final_lanes(mpz_sizeinbase(n,2),
                result.front().base.poly_size,(upper-lower)/baseline_d,o.threads);
            lane_plan(preferred && preferred!=lanes?static_cast<int>(preferred):lanes>=256?128:256);
        }
        trial.eds_length=o.eds_length;
        for(size_t i=0;i<wheels.size() && i<limit*3 && result.size()<limit && !stopped();++i) {
            trial.d=static_cast<uint64_t>(wheels[i].second);
            if(trial.d!=baseline_d)try_plan(trial);
        }
        trial.d=baseline_d;
        if(!o.eds_length) {
            trial.eds_length=gw_eds_core::middle_length(length*3/4);
            if(trial.eds_length!=length)try_plan(trial);
        }
        if(compare_lanes)for(int width:{64,128,256,512,0})lane_plan(width);
    }
    return result;
}

ecm_eds_result eds_stage2(mpz_ptr factor, mpz_srcptr n, mpz_srcptr u, mpz_srcptr a24,
                         uint64_t lower, uint64_t upper, const Options& o, ecm_gw_eds_stats& stats,
                         ecm_gw_eds_execution* actual) {
    using namespace gw_eds_core;
    struct OutputScope {
        bool previous;
        ~OutputScope() { quiet_output=previous; }
    } output{quiet_output};
    quiet_output=o.quiet;
    stats={};
    mpz_set_ui(factor,0);
    validate_eds(n,lower,upper,o);
    if(mpz_sgn(u)<0 || mpz_cmp(u,n)>=0 || mpz_sgn(a24)<0 || mpz_cmp(a24,n)>=0)
        throw std::invalid_argument("Invalid GWNUM EDS point");
    if(o.stop && o.stop())return ECM_EDS_STOPPED;
    const auto start=Clock::now();
    Integer x,y,a;
    if(!convert_point(factor,n,u,a24,x,y,a))return ECM_EDS_FACTOR;
    EdsWorkspace execution(n,factor,lower,upper,o);
    if(actual)*actual={static_cast<int32_t>(execution.plan.lanes),execution.plan.cache};
    auto& ctx=*execution.context;
    auto& mod=execution.mod;
    auto& gwstats=execution.gwstats;
    auto values=Array(ctx.gw,5);
    // Helper launches are synchronous. The same disjoint slots can serve
    // each vector pass without allocating and freeing coefficient pages.
    const auto helper_count=ctx.pm.max_num_threads;
    Array helper_scratch(ctx.gw,helper_count>1?helper_scratch_size*helper_count:0);
    mod.helper_scratch=helper_scratch.v;
    mod.scratch=values[3];
    mod.zero=values[4];
    u64togw(&ctx.gw,0,mod.zero);
    gwfft(&ctx.gw,mod.zero,mod.zero);
    ctx.put(x.v,values[0]); ctx.put(y.v,values[1]); ctx.put(a.v,values[2]);
    curve point{{values[0]},{values[1]},{values[2]}};
    gwstats.init_seconds=seconds(start);
    const auto main=Clock::now();
    PointerTables workspace;
    ActiveTables active(&workspace);
    // Make the selected GW layout visible to the synchronous progress callback.
    stats.gw=gwstats;
    const auto result=gw_eds_core::eds_stage2(factor,&point,&mod,execution.lo.v,execution.hi.v,
        static_cast<long>(o.d),execution.budget,o.threads,o.stop,&stats.eds,execution.fixed,o.progress,o.progress_context);
    if (result==EDS_STOP || (o.stop && o.stop())) return ECM_EDS_STOPPED;
    ctx.check("EDS-BGS");
    gwstats.main_seconds=seconds(main);
    outputf(OUTPUT_VERBOSE,
            "EDS GWNUM helpers: %zu chain groups in %.6fs, %zu vector passes in %.6fs, %zu serial replays\n",
            mod.parallel_chains,mod.chain_seconds,mod.parallel_vectors,mod.vector_seconds,mod.chain_replays);
    gwstats.d=stats.eds.d;
    gwstats.poly_size=stats.eds.phi;
    gwstats.polymults=mod.poly_calls;
    gwstats.estimated_memory_mib=stats.eds.planned_bytes/1048576.0;
    stats.gw=gwstats;
    stats.fft_count=gw_get_fft_count(&ctx.gw);
    if (result>0) return ECM_EDS_FACTOR;
    return result==ECM_NO_FACTOR_FOUND?ECM_EDS_COMPLETE:ECM_EDS_ERROR;
}
} // namespace ecm_gwpoly

#undef MIN
#undef MAX
#undef ECM_NO_FACTOR_FOUND
#undef ECM_ERROR
#undef ECM_FACTOR_FOUND_STEP2
