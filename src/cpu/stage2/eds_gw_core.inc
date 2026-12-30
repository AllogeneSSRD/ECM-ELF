// Built in gwpoly.cpp so both CPU Stage 2 engines share the same GWNUM context.
namespace ecm_gwpoly {
namespace gw_eds_core {
using mpres_t = gwnum[1];
using eds_ref = gwnum*;
using spv_size_t = size_t;
constexpr size_t helper_scratch_size = 6;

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
    std::vector<std::vector<uint32_t>> helper_binary;
    size_t parallel_chains = 0, parallel_vectors = 0, chain_replays = 0;
    double chain_seconds = 0, vector_seconds = 0;
    uint64_t poly_calls = 0;
    std::string checkpoint_path;
    uint32_t checkpoint_seconds = 600;
    mpz_srcptr orig_u = nullptr, orig_a24 = nullptr;
    uint64_t lower_bound = 0, upper_bound = 0, ckpt_exponent = 0;
    bool resumed_from_checkpoint = false;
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

static uint64_t eds_ckpt_fnv1a(std::string_view data) noexcept {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : data) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

static std::string eds_mpz_hex(mpz_srcptr v) {
    std::string s(mpz_sizeinbase(v, 16) + 2, '\0');
    mpz_get_str(s.data(), 16, v);
    s.resize(std::strlen(s.c_str()));
    return s;
}

static bool eds_parse_u64_dec(std::string_view sv, uint64_t& out) noexcept {
    if (sv.empty()) return false;
    uint64_t v = 0;
    const auto* end = sv.data() + sv.size();
    const auto res = std::from_chars(sv.data(), end, v, 10);
    if (res.ec != std::errc{} || res.ptr != end) return false;
    out = v;
    return true;
}

static bool eds_parse_i64_dec(std::string_view sv, int64_t& out) noexcept {
    if (sv.empty()) return false;
    int64_t v = 0;
    const auto* end = sv.data() + sv.size();
    const auto res = std::from_chars(sv.data(), end, v, 10);
    if (res.ec != std::errc{} || res.ptr != end) return false;
    out = v;
    return true;
}

static bool eds_parse_u64_hex(std::string_view sv, uint64_t& out) noexcept {
    if (sv.empty()) return false;
    uint64_t v = 0;
    const auto* end = sv.data() + sv.size();
    const auto res = std::from_chars(sv.data(), end, v, 16);
    if (res.ec != std::errc{} || res.ptr != end) return false;
    out = v;
    return true;
}

static bool eds_checkpoint_write(mpmod_t m, int64_t D, int64_t phi, int64_t ms, int64_t me,
                                 int64_t next_s0, eds_ref acc, int dead_n,
                                 mpz_srcptr dead_found, mpz_srcptr dead_R) {
    if (!m || m->checkpoint_path.empty() || !m->orig_u || !m->orig_a24) return false;
    export_residue(m, acc);
    std::string body;
    body.reserve(16384);
    body += "ECM_EDS_S2_CKPT_V1\n";
    body += "EXPONENT=" + std::to_string(m->ckpt_exponent) + "\n";
    body += "LOWER=" + std::to_string(m->lower_bound) + "\n";
    body += "UPPER=" + std::to_string(m->upper_bound) + "\n";
    body += "D=" + std::to_string(D) + "\n";
    body += "PHI=" + std::to_string(phi) + "\n";
    body += "MS=" + std::to_string(ms) + "\n";
    body += "ME=" + std::to_string(me) + "\n";
    body += "NEXT_S0=" + std::to_string(next_s0) + "\n";
    body += "DEAD_N=" + std::to_string(dead_n) + "\n";
    body += "N=" + eds_mpz_hex(m->orig_modulus) + "\n";
    body += "X=" + eds_mpz_hex(m->orig_u) + "\n";
    body += "A24=" + eds_mpz_hex(m->orig_a24) + "\n";
    body += "ACC=" + eds_mpz_hex(m->value.v) + "\n";
    body += "DEAD_FOUND=" + eds_mpz_hex(dead_found) + "\n";
    body += "DEAD_R=" + eds_mpz_hex(dead_R) + "\n";
    char csum[32];
    std::snprintf(csum, sizeof(csum), "CHECKSUM=%016llx\n",
                  static_cast<unsigned long long>(eds_ckpt_fnv1a(body)));
    body += csum;
    const auto target = std::filesystem::u8path(m->checkpoint_path);
    const auto tmp = std::filesystem::u8path(m->checkpoint_path + ".tmp");
    try {
        if (target.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(target.parent_path(), ec);
        }
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        out.write(body.data(), static_cast<std::streamsize>(body.size()));
        out.flush();
        if (!out.good()) return false;
        out.close();
#ifdef _WIN32
        if (!MoveFileExW(tmp.c_str(), target.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return false;
        }
#else
        std::error_code ec;
        std::filesystem::rename(tmp, target, ec);
        if (ec) {
            std::filesystem::remove(tmp, ec);
            return false;
        }
#endif
        return true;
    } catch (...) {
        return false;
    }
}

static bool eds_checkpoint_read(mpmod_t m, int64_t D, int64_t phi, int64_t ms, int64_t me,
                                int64_t& next_s0_out, mpz_ptr acc_out, int& dead_n_out,
                                mpz_ptr dead_found_out, mpz_ptr dead_R_out) {
    if (!m || m->checkpoint_path.empty() || !m->orig_u || !m->orig_a24) return false;
    const auto target = std::filesystem::u8path(m->checkpoint_path);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(target, ec)) return false;
    std::ifstream in(target, std::ios::binary);
    if (!in) return false;
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (content.empty()) return false;
    const auto pos = content.rfind("CHECKSUM=");
    if (pos == std::string::npos || pos == 0) return false;
    std::string_view payload(content.data(), pos);
    std::string_view csum_line(content.data() + pos + 9, content.size() - pos - 9);
    while (!csum_line.empty() && (csum_line.back() == '\n' || csum_line.back() == '\r'))
        csum_line.remove_suffix(1);
    uint64_t expected_csum = 0;
    if (!eds_parse_u64_hex(csum_line, expected_csum) || expected_csum != eds_ckpt_fnv1a(payload))
        return false;

    uint64_t lower = 0, upper = 0;
    int64_t fD = 0, fphi = 0, fms = 0, fme = 0, fnext = 0, fdead_n = -1;
    std::string_view s_n, s_x, s_a24, s_acc, s_df, s_dr;
    bool saw_header = false;
    size_t off = 0;
    while (off < payload.size()) {
        size_t nl = payload.find('\n', off);
        if (nl == std::string_view::npos) nl = payload.size();
        std::string_view line = payload.substr(off, nl - off);
        off = nl + 1;
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.empty()) continue;
        if (!saw_header) {
            if (line != "ECM_EDS_S2_CKPT_V1") return false;
            saw_header = true;
            continue;
        }
        const size_t eq = line.find('=');
        if (eq == std::string_view::npos) return false;
        const std::string_view k = line.substr(0, eq), v = line.substr(eq + 1);
        if (k == "LOWER") { if (!eds_parse_u64_dec(v, lower)) return false; }
        else if (k == "UPPER") { if (!eds_parse_u64_dec(v, upper)) return false; }
        else if (k == "D") { if (!eds_parse_i64_dec(v, fD)) return false; }
        else if (k == "PHI") { if (!eds_parse_i64_dec(v, fphi)) return false; }
        else if (k == "MS") { if (!eds_parse_i64_dec(v, fms)) return false; }
        else if (k == "ME") { if (!eds_parse_i64_dec(v, fme)) return false; }
        else if (k == "NEXT_S0") { if (!eds_parse_i64_dec(v, fnext)) return false; }
        else if (k == "DEAD_N") { if (!eds_parse_i64_dec(v, fdead_n)) return false; }
        else if (k == "N") s_n = v;
        else if (k == "X") s_x = v;
        else if (k == "A24") s_a24 = v;
        else if (k == "ACC") s_acc = v;
        else if (k == "DEAD_FOUND") s_df = v;
        else if (k == "DEAD_R") s_dr = v;
    }
    if (!saw_header || lower != m->lower_bound || upper != m->upper_bound ||
        fD != D || fphi != phi || fms != ms || fme != me ||
        fnext <= ms || fnext >= me || fdead_n < 0 || fdead_n > 1000000 ||
        s_n.empty() || s_x.empty() || s_a24.empty() || s_acc.empty() ||
        s_df.empty() || s_dr.empty())
        return false;
    Integer pn, px, pa, prod;
    if (mpz_set_str(pn.v, std::string(s_n).c_str(), 16) != 0 || mpz_cmp(pn.v, m->orig_modulus) != 0)
        return false;
    if (mpz_set_str(px.v, std::string(s_x).c_str(), 16) != 0 || mpz_cmp(px.v, m->orig_u) != 0)
        return false;
    if (mpz_set_str(pa.v, std::string(s_a24).c_str(), 16) != 0 || mpz_cmp(pa.v, m->orig_a24) != 0)
        return false;
    if (mpz_set_str(acc_out, std::string(s_acc).c_str(), 16) != 0 ||
        mpz_sgn(acc_out) < 0 || mpz_cmp(acc_out, m->orig_modulus) >= 0)
        return false;
    if (mpz_set_str(dead_found_out, std::string(s_df).c_str(), 16) != 0 ||
        mpz_set_str(dead_R_out, std::string(s_dr).c_str(), 16) != 0)
        return false;
    mpz_mul(prod.v, dead_found_out, dead_R_out);
    if (mpz_cmp(prod.v, m->orig_modulus) != 0) return false;
    next_s0_out = fnext;
    dead_n_out = static_cast<int>(fdead_n);
    return true;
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
        throw std::runtime_error("GWNUM EDS polynomial arithmetic failed roundoff checking; flags=" +
            std::to_string(gw_test_for_error(&c.gw)) + " maxerr=" + std::to_string(gw_get_maxerr(&c.gw)));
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
        unsigned long long muls=0, inversions=0, singles=0, mul_singles=0;
        std::exception_ptr error;
    };
    std::array<Result,64> stack_results{};
    std::vector<Result> heap_results;
    Result* results_ptr=stack_results.data();
    if (chunks>stack_results.size()) {
        heap_results.resize(chunks);
        results_ptr=heap_results.data();
    }
    struct Work {
        eds_t& parent;
        const Function& function;
        size_t count;
        Result* results;
        size_t chunks;
        bool chains;
        std::atomic<size_t> next{0};
        void execute(gwhandle& gw) noexcept {
            for (;;) {
                const auto i=next.fetch_add(1,std::memory_order_relaxed);
                if (i>=chunks) return;
                auto& result=results[i];
                try {
                    PointerTables workspace;
                    ActiveTables active(&workspace);
                    eds_modulus modulus{parent.N,parent.mod->residue_bytes};
                    modulus.arithmetic=&gw;
                    const bool borrowed_bin=chains && i<parent.mod->helper_binary.size();
                    if (borrowed_bin) modulus.binary.swap(parent.mod->helper_binary[i]);
                    else if (chains) modulus.binary.resize(parent.mod->binary.size());
                    struct BinaryRestore {
                        bool active;
                        std::vector<uint32_t>& dst;
                        std::vector<uint32_t>* src;
                        ~BinaryRestore() { if (active && src) dst.swap(*src); }
                    } bin_guard{borrowed_bin, modulus.binary,
                                borrowed_bin ? &parent.mod->helper_binary[i] : nullptr};
                    auto local=parent.mod->helper_scratch+i*helper_scratch_size;
                    // Each helper owns a private FFTed zero slot so GENERAL_MMGW_MOD
                    // operations can never race on shared zero header state.
                    modulus.zero=local[5];
                    modulus.speculative=chains;
                    if (chains) modulus.scratch=local[4];
                    eds_t worker{};
                    worker.mod=&modulus;
                    worker.N=parent.N;
                    worker.nthr=1;
                    worker.stop=parent.stop;
                    worker.IF=parent.IF;
                    worker.nIF=parent.nIF;
                    worker.t0[0]=local[0]; worker.t1[0]=local[1]; worker.t2[0]=local[2]; worker.t3[0]=local[3];
                    result.code=function(&worker,count*i/chunks,
                                         count*(i+1)/chunks,i);
                    result.muls=worker.nmul;
                    result.inversions=worker.ninv;
                    result.singles=worker.nsingle;
                    result.mul_singles=worker.nmul_single;
                } catch (...) {
                    result.error=std::current_exception();
                }
            }
        }
    } work{*parent,function,count,results_ptr,chunks,chains};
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
    for (size_t idx=0; idx<chunks; ++idx) {
        const auto& item=results_ptr[idx];
        if (item.error) std::rethrow_exception(item.error);
        parent->nmul+=item.muls;
        parent->ninv+=item.inversions;
        parent->nsingle+=item.singles;
        parent->nmul_single+=item.mul_singles;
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
struct EdsContextKey {
    std::vector<uint32_t> modulus_words;
    uint64_t exponent = 0;
    unsigned threads = 0;
    int isa_flags = 0;
    size_t cap = 0;
    size_t phi_cap = 0;
    std::vector<ecm_gw_fft_layout> fft_layouts;
    bool same_base(const EdsContextKey& other) const {
        if (exponent != other.exponent || threads != other.threads || isa_flags != other.isa_flags ||
            modulus_words != other.modulus_words || fft_layouts.size() != other.fft_layouts.size())
            return false;
        for (size_t i = 0; i < fft_layouts.size(); ++i)
            if (!gw_same_fft_layout(fft_layouts[i], other.fft_layouts[i])) return false;
        return true;
    }
};

struct EdsPlanKey {
    uint64_t lower = 0;
    uint64_t upper = 0;
    uint64_t d_opt = 0;
    uint64_t eds_length = 0;
    int eds_lanes = eds_lanes_auto;
    uint64_t memory_mib = 0;
    bool check = false;
    uint32_t pm_rules_count = 0;
    const ecm_pm::Sample* pm_rules_rows = nullptr;
    bool operator==(const EdsPlanKey& o) const {
        return lower == o.lower && upper == o.upper && d_opt == o.d_opt &&
               eds_length == o.eds_length && eds_lanes == o.eds_lanes &&
               memory_mib == o.memory_mib && check == o.check &&
               pm_rules_count == o.pm_rules_count && pm_rules_rows == o.pm_rules_rows;
    }
};

struct CachedEdsContext {
    EdsContextKey key;
    EdsPlanKey plan_key;
    bool has_plan = false;
    gw_eds_core::eds_plan_t cached_plan{};
    double cached_fixed = 0;
    double cached_residue_bytes = 0;
    double cached_spectrum_bytes = 0;
    size_t entry_cap = 0;
    size_t entry_phi_cap = 0;
    bool shrunk_to_exact = false;
    std::unique_ptr<Options> owned_o;
    std::unique_ptr<Stats> owned_stats;
    std::unique_ptr<Integer> owned_n;
    std::unique_ptr<Integer> owned_factor;
    Stats base_stats{};
    std::unique_ptr<Context> ctx;
};

static thread_local std::unique_ptr<CachedEdsContext> g_eds_ctx_cache;

static EdsPlanKey make_eds_plan_key(uint64_t lower, uint64_t upper, const Options& o) {
    return {lower, upper, o.d, o.eds_length, o.eds_lanes, o.memory_mib, o.check,
            pm_rules.count, pm_rules.rows};
}

static EdsContextKey make_eds_context_key(mpz_srcptr n, const Options& o, size_t cap, size_t phi_cap) {
    EdsContextKey key;
    const size_t words = (mpz_sizeinbase(n, 2) + 31) / 32;
    key.modulus_words.resize(words);
    size_t count = 0;
    mpz_export(key.modulus_words.data(), &count, -1, sizeof(uint32_t), 0, 0, n);
    key.modulus_words.resize(count);
    key.exponent = o.exponent;
    key.threads = o.threads;
    ecm_gwnum_isa::ensure_cpu_detected();
    key.isa_flags = ecm_gwnum_isa::effective_cpu_flags(CPU_FLAGS);
#ifdef ECM_GWPOLY_TEST_NO_AVX512
    key.isa_flags &= ~(CPU_AVX512F | CPU_AVX512PF | CPU_AVX512DQ | CPU_AVX512VL);
#endif
    key.cap = cap;
    key.phi_cap = phi_cap;
    key.fft_layouts = o.fft_layouts;
    return key;
}

static void tune_eds_polymult(pmhandle& pm);

static std::unique_ptr<CachedEdsContext> create_cached_eds_context(
    mpz_srcptr n, const Options& o, const EdsContextKey& key,
    size_t entry_cap, size_t entry_phi_cap, bool shrunk) {
    auto entry = std::make_unique<CachedEdsContext>();
    entry->key = key;
    entry->entry_cap = entry_cap;
    entry->entry_phi_cap = entry_phi_cap;
    entry->shrunk_to_exact = shrunk;
    entry->owned_o = std::make_unique<Options>(o);
    entry->owned_stats = std::make_unique<Stats>();
    entry->owned_n = std::make_unique<Integer>();
    mpz_set(entry->owned_n->v, n);
    entry->owned_factor = std::make_unique<Integer>();
    entry->ctx = std::make_unique<Context>(
        entry->owned_n->v, entry->owned_factor->v, *entry->owned_o, *entry->owned_stats,
        key.cap, false, key.phi_cap);
    tune_eds_polymult(entry->ctx->pm);
    entry->base_stats = *entry->owned_stats;
    return entry;
}

static void reset_reused_eds_context(CachedEdsContext& entry, const Options& o) {
    *entry.owned_o = o;
    *entry.owned_stats = entry.base_stats;
    auto& ctx = *entry.ctx;
    gw_clear_error(&ctx.gw);
    gw_clear_maxerr(&ctx.gw);
    gw_clear_fft_count(&ctx.gw);
    ctx.pack_seconds = 0;
    ctx.unpack_seconds = 0;
    ctx.giant_timing = {};
    if (ctx.pm.thread_ids != nullptr && ctx.pm.max_num_threads > 1) {
        polymult_set_num_threads(&ctx.pm, ctx.pm.max_num_threads);
        ctx.pm.helper_callback = [](int, gwhandle* gw, void*) {
            if (!gw) return;
            gw_clear_error(gw);
            gw_clear_maxerr(gw);
            gw_clear_fft_count(gw);
        };
        ctx.pm.helper_callback_data = nullptr;
        polymult_launch_helpers(&ctx.pm);
        ctx.pm.helper_callback = nullptr;
        ctx.pm.helper_callback_data = nullptr;
    }
}

void validate_eds(mpz_srcptr n,uint64_t lower,uint64_t upper,const Options& o) {
    if(lower<2 || lower>=upper || upper>eds_max_b2 || o.d>INT32_MAX || o.d==1 ||
       o.eds_length>eds_max_length || !o.memory_mib || !o.threads || o.threads>1024 ||
       (!valid_eds_lanes(o.eds_lanes) && o.eds_lanes!=eds_lanes_auto && o.eds_lanes!=eds_lanes_enabled) ||
       mpz_cmp_ui(n,3)<=0 || mpz_even_p(n) || o.exponent>1000000000)
        throw std::invalid_argument("Invalid GWNUM EDS input");
}

// GWNUM 31.6 derives its FFT cutoffs from a vector size in doubles
// and cache capacities in bytes (missing /sizeof(double) across all SIMD
// tiers, including AVX-512 and FMA3/AVX2). Divide by sizeof(double) so
// pass-2 fits in L2 cache; for multi-threaded plans also keep mt_ffts_end
// unbounded so large polynomial lengths share one FFT scratch buffer
// instead of multiplying scratch RAM by num_threads.
static void tune_eds_polymult(pmhandle& pm) {
    if (!(pm.cpu_flags & (CPU_AVX512F | CPU_FMA3 | CPU_AVX | CPU_SSE2))) return;
    if (pm.max_num_threads > 1) {
        constexpr uint32_t floor = 8192;
        pm.two_pass_start=std::min(pm.two_pass_start,std::max<uint32_t>(floor,pm.two_pass_start/sizeof(double)));
        pm.max_pass2_size=std::min(pm.max_pass2_size,std::max<uint32_t>(2048,pm.max_pass2_size/sizeof(double)));
        pm.mt_ffts_start=std::min(pm.mt_ffts_start,std::max<uint64_t>(floor+1,pm.mt_ffts_start/sizeof(double)));
        pm.mt_ffts_end=UINT64_MAX;
    } else {
        constexpr uint32_t floor = 49152;
        pm.two_pass_start=std::min(pm.two_pass_start,std::max<uint32_t>(floor,pm.two_pass_start/sizeof(double)));
        pm.max_pass2_size=std::min(pm.max_pass2_size,std::max<uint32_t>(2048,pm.max_pass2_size/sizeof(double)));
        pm.mt_ffts_start=std::min(pm.mt_ffts_start,std::max<uint64_t>(floor+1,pm.mt_ffts_start/sizeof(double)));
    }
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
    std::unique_ptr<Context> owned_context;
    std::unique_ptr<CachedEdsContext> cached_entry;
    Context* context = nullptr;
    double budget, fixed=0;

    EdsWorkspace(mpz_srcptr n,mpz_ptr factor,uint64_t lower,uint64_t upper,const Options& o,
                 std::vector<std::pair<double,int64_t>>* wheels=nullptr,bool allow_cache=false)
        : mod{n,static_cast<double>(o.exponent?o.exponent:mpz_sizeinbase(n,2))*(o.exponent?0.45:0.70)+256},
          budget(static_cast<double>(o.memory_mib)*1048576.0) {
        using namespace gw_eds_core;
        set_u64(lo.v,lower);
        set_u64(hi.v,upper);
        mod.preferred_length=static_cast<size_t>(o.eds_length);
        mod.preferred_lanes=o.eds_lanes;
        mod.ranked_wheels=wheels;
        mod.planned_threads=o.threads;

        // Fast path: reuse both the verified EDS plan and live GWNUM/polymult context
        // across consecutive curves with identical geometry and budget.
        if (allow_cache && !wheels && g_eds_ctx_cache && g_eds_ctx_cache->ctx && g_eds_ctx_cache->has_plan) {
            const auto base_key = make_eds_context_key(n, o, 0, 0);
            const auto pkey = make_eds_plan_key(lower, upper, o);
            if (g_eds_ctx_cache->key.same_base(base_key) && g_eds_ctx_cache->plan_key == pkey) {
                cached_entry = std::move(g_eds_ctx_cache);
                reset_reused_eds_context(*cached_entry, o);
                context = cached_entry->ctx.get();
                gwstats = *cached_entry->owned_stats;
                plan = cached_entry->cached_plan;
                fixed = cached_entry->cached_fixed;
                mod.context = context;
                mod.arithmetic = &context->gw;
                mod.binary.resize(context->binary.size());
                mod.residue_bytes = cached_entry->cached_residue_bytes;
                mod.spectrum_bytes = cached_entry->cached_spectrum_bytes;
                mod.plan = &plan;
                return;
            }
        }

        // The first pass bounds the coefficient FFT safety margin. Replan using
        // the library's actual coefficient and scratch sizes before allocating.
        const auto d=static_cast<long>(o.d);
        // With both D and L pinned there is no search. The provisional
        // bytes per residue can exceed the real allocation. Validate geometry
        // here, then enforce the full byte limit in fit_layout below.
        const bool pinned=d>1 && mod.preferred_length;
        // Provide a provisional spectrum size estimate during the initial pass so
        // large-memory plans account for cached spectra before context creation.
        if (mod.spectrum_bytes <= 0) mod.spectrum_bytes = mod.residue_bytes;
        if (eds_plan(&plan,&mod,lo.v,hi.v,d,pinned?0:budget,static_cast<unsigned long>(eds_max_length),0,0,0))
            throw std::runtime_error("GWNUM EDS has no candidate within the memory budget");
        mod.ranked_wheels=nullptr;
        const auto cap=std::max(plan.l,plan.lb);
        // A Toeplitz product sums at most phi(D) terms per coefficient.
        // Bound the shorter operand separately from the transform size.
        const auto phi_cap=pinned?static_cast<unsigned long>(plan.phi):static_cast<unsigned long>(std::min<double>(cap,
            std::max<double>(plan.phi,budget/mod.residue_bytes/7.0)));

        bool reused_shrunk = false;
        if (allow_cache) {
            const auto req_key = make_eds_context_key(n, o, cap, phi_cap);
            if (g_eds_ctx_cache && g_eds_ctx_cache->ctx && g_eds_ctx_cache->key.same_base(req_key)) {
                const bool exact_match = (g_eds_ctx_cache->key.cap == cap && g_eds_ctx_cache->key.phi_cap == phi_cap);
                const bool shrunk_match = (g_eds_ctx_cache->shrunk_to_exact &&
                                           g_eds_ctx_cache->entry_cap == cap &&
                                           g_eds_ctx_cache->entry_phi_cap == phi_cap);
                if (exact_match || shrunk_match) {
                    auto candidate = std::move(g_eds_ctx_cache);
                    reset_reused_eds_context(*candidate, o);
                    if (fit_layout(*candidate->ctx, d, candidate->key.cap,
                                   static_cast<unsigned long>(candidate->key.phi_cap), mod.preferred_length) &&
                        std::max(plan.l, plan.lb) <= candidate->key.cap &&
                        plan.phi <= candidate->key.phi_cap) {
                        cached_entry = std::move(candidate);
                        context = cached_entry->ctx.get();
                        gwstats = *cached_entry->owned_stats;
                        reused_shrunk = shrunk_match;
                    }
                }
            }
            if (!context) {
                cached_entry = create_cached_eds_context(n, o, req_key, cap, phi_cap, false);
                context = cached_entry->ctx.get();
                gwstats = *cached_entry->owned_stats;
                if (!fit_layout(*context, d, cap, phi_cap, mod.preferred_length))
                    throw std::runtime_error("GWNUM EDS has no plan within the memory budget");
            }
        } else {
            owned_context=std::make_unique<Context>(n,factor,o,gwstats,cap,false,phi_cap);
            tune_eds_polymult(owned_context->pm);
            context=owned_context.get();
            if (!fit_layout(*context,d,cap,phi_cap,mod.preferred_length))
                throw std::runtime_error("GWNUM EDS has no plan within the memory budget");
        }

        // The first layout reserves capacity for other wheels that can win
        // the memory-based replan. The selected wheel needs only its own
        // coefficient count and polynomial FFT length.
        const auto exact_cap=std::max(plan.l,plan.lb);
        const auto exact_phi=static_cast<unsigned long>(plan.phi);
        if (!reused_shrunk && (exact_cap<cap || exact_phi<phi_cap)) {
            Stats exact_stats{};
            Context preflight(n,factor,o,exact_stats,exact_cap,true,exact_phi);
            if (exact_stats.fft_length<gwstats.fft_length) {
                const auto original_stats=gwstats;
                if (allow_cache) {
                    const auto exact_key = make_eds_context_key(n, o, exact_cap, exact_phi);
                    auto exact_entry = create_cached_eds_context(n, o, exact_key, cap, phi_cap, true);
                    if (fit_layout(*exact_entry->ctx, static_cast<long>(plan.D), exact_cap, exact_phi, plan.l)) {
                        cached_entry = std::move(exact_entry);
                        context = cached_entry->ctx.get();
                        gwstats = *cached_entry->owned_stats;
                    } else {
                        gwstats = original_stats;
                    }
                } else {
                    auto exact=std::make_unique<Context>(n,factor,o,gwstats,exact_cap,false,exact_phi);
                    tune_eds_polymult(exact->pm);
                    if (fit_layout(*exact,static_cast<long>(plan.D),exact_cap,exact_phi,plan.l)) {
                        owned_context=std::move(exact);
                        context=owned_context.get();
                    } else {
                        gwstats=original_stats;
                    }
                }
            }
        }
        if (cached_entry) {
            cached_entry->plan_key = make_eds_plan_key(lower, upper, o);
            cached_entry->cached_plan = plan;
            cached_entry->cached_fixed = fixed;
            cached_entry->cached_residue_bytes = mod.residue_bytes;
            cached_entry->cached_spectrum_bytes = mod.spectrum_bytes;
            cached_entry->has_plan = true;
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
        const auto threads=ctx.o.threads;
        const double base_overhead=static_cast<double>(gwmemused(&ctx.gw))
                                   +(threads>1?24.0*threads*layout.residue_bytes:0.0);
        // When L is not pinned, a provisional cap from the scratch-free initial
        // pass can demand more polymult scratch than the total memory budget.
        // Step down the transform length cap until the full working set fits.
        size_t try_cap=cap;
        for (;;) {
            const auto scratch=max_polymult_scratch(ctx.pm,try_cap);
            // In 31.6 the FFT term in the scratch estimate counts doubles.
            const auto overhead=base_overhead+sizeof(double)*static_cast<double>(scratch);
            if (overhead<budget && !eds_plan(&plan,&layout,lo.v,hi.v,d,budget-overhead,
                                             static_cast<unsigned long>(try_cap),0,phi_cap,0)) {
                fixed=overhead;
                mod.context=&ctx;
                mod.arithmetic=&ctx.gw;
                mod.binary.resize(ctx.binary.size());
                mod.residue_bytes=layout.residue_bytes;
                mod.spectrum_bytes=layout.spectrum_bytes;
                return true;
            }
            if (length || try_cap<=64) return false;
            const size_t smaller=gw_eds_core::middle_length(std::max<size_t>(4, try_cap*3/4));
            try_cap=(smaller<try_cap)?smaller:(try_cap/2);
        }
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
        if(compare_lanes) {
            if(o.threads>=32)lane_plan(2048);
            if(o.threads>=16)lane_plan(1024);
            for(int width:{64,128,256,512,0})lane_plan(width);
        }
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
    EdsWorkspace execution(n,factor,lower,upper,o,nullptr,true);
    if(actual)*actual={static_cast<int32_t>(execution.plan.lanes),execution.plan.cache};
    auto& ctx=*execution.context;
    auto& mod=execution.mod;
    mod.checkpoint_path=o.checkpoint_path;
    mod.checkpoint_seconds=o.checkpoint_seconds;
    mod.orig_u=u;
    mod.orig_a24=a24;
    mod.lower_bound=lower;
    mod.upper_bound=upper;
    mod.ckpt_exponent=o.exponent;
    mod.resumed_from_checkpoint=false;
    auto& gwstats=execution.gwstats;
    int result=ECM_ERROR;
    {
        auto values=Array(ctx.gw,5);
        // Helper launches are synchronous. The same disjoint slots can serve
        // each vector pass without allocating and freeing coefficient pages.
        const auto helper_count=ctx.pm.max_num_threads;
        Array helper_scratch(ctx.gw,helper_count>1?helper_scratch_size*helper_count:0);
        mod.helper_scratch=helper_scratch.v;
        if (helper_count>1) {
            mod.helper_binary.resize(helper_count);
            for (auto& hb : mod.helper_binary) hb.resize(mod.binary.size());
        }
        mod.scratch=values[3];
        mod.zero=values[4];
        u64togw(&ctx.gw,0,mod.zero);
        gwfft(&ctx.gw,mod.zero,mod.zero);
        if (helper_count>1) {
            for (unsigned h=0; h<helper_count; ++h)
                gwcopy(&ctx.gw, mod.zero, helper_scratch[h*helper_scratch_size+5]);
        }
        ctx.put(x.v,values[0]); ctx.put(y.v,values[1]); ctx.put(a.v,values[2]);
        curve point{{values[0]},{values[1]},{values[2]}};
        gwstats.init_seconds=seconds(start);
        const auto main=Clock::now();
        PointerTables workspace;
        ActiveTables active(&workspace);
        // Make the selected GW layout visible to the synchronous progress callback.
        stats.gw=gwstats;
        result=gw_eds_core::eds_stage2(factor,&point,&mod,execution.lo.v,execution.hi.v,
            static_cast<long>(o.d),execution.budget,o.threads,o.stop,&stats.eds,execution.fixed,o.progress,o.progress_context);
        if (result==EDS_STOP || (o.stop && o.stop())) return ECM_EDS_STOPPED;
        ctx.check("EDS-BGS");
        gwstats.main_seconds=seconds(main);
        outputf(OUTPUT_VERBOSE,
                "EDS GWNUM helpers: %zu chain groups in %.6fs, %zu vector passes in %.6fs, %zu serial replays\n",
                mod.parallel_chains,mod.chain_seconds,mod.parallel_vectors,mod.vector_seconds,mod.chain_replays);
        gwstats.max_roundoff=std::max(gwstats.max_roundoff,ctx.stats.max_roundoff);
        gwstats.checked_values=ctx.stats.checked_values;
        gwstats.d=stats.eds.d;
        gwstats.poly_size=stats.eds.phi;
        gwstats.polymults=mod.poly_calls;
        gwstats.estimated_memory_mib=stats.eds.planned_bytes/1048576.0;
        stats.gw=gwstats;
        stats.fft_count=gw_get_fft_count(&ctx.gw);
    }
    // All gwalloc_array buffers above are now released; return healthy context to thread-local cache.
    if (execution.cached_entry && result != ECM_ERROR &&
        gw_test_for_error(&ctx.gw) == 0 && gw_get_maxerr(&ctx.gw) <= 0.40) {
        g_eds_ctx_cache = std::move(execution.cached_entry);
    }
    if (!o.checkpoint_path.empty() && (result > 0 || result == ECM_NO_FACTOR_FOUND)) {
        std::error_code ec;
        std::filesystem::remove(std::filesystem::u8path(o.checkpoint_path), ec);
    }
    if (result>0) return ECM_EDS_FACTOR;
    return result==ECM_NO_FACTOR_FOUND?ECM_EDS_COMPLETE:ECM_EDS_ERROR;
}

void eds_clear_thread_cache() noexcept {
    g_eds_ctx_cache.reset();
}
} // namespace ecm_gwpoly

#undef MIN
#undef MAX
#undef ECM_NO_FACTOR_FOUND
#undef ECM_ERROR
#undef ECM_FACTOR_FOUND_STEP2
