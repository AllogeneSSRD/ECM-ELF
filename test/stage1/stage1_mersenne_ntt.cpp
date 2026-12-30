// End-to-end Suyama PARAM0 Stage1 driver and independent GMP oracle.
#include "../../src/cuda/stage1/ntt/ladder.h"
#include "../../src/cuda/stage1/ntt/dictionary_layout.h"
#include "../../src/cuda/stage1/ntt/pm1.h"
#include "../../src/common/stage1/ntt/dictionary.h"
#include "ecm/platform/program_version.h"
#include "ecm/stage1/ntt_sizes.h"
#include "ecm/stage1/scalar.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
struct Z {
    mpz_t v;
    Z() { mpz_init(v); }
    ~Z() { mpz_clear(v); }
    Z(const Z&)=delete;
};
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); }
std::string digits(mpz_srcptr z, int base) {
    std::string result(mpz_sizeinbase(z,base)+2,'\0');
    mpz_get_str(result.data(),base,z);
    result.resize(std::strlen(result.c_str()));
    return result;
}

void point_step(std::array<Z,6>& state, unsigned bit, mpz_srcptr n) {
    auto& xd=state[bit*2].v; auto& zd=state[bit*2+1].v;
    auto& xa=state[(1-bit)*2].v; auto& za=state[(1-bit)*2+1].v;
    Z a,b,c,d,aa,bb,e,da,cb,t;
    mpz_add(a.v,xd,zd); mpz_sub(b.v,xd,zd);
    mpz_add(c.v,xa,za); mpz_sub(d.v,xa,za);
    mpz_mul(da.v,d.v,a.v); mpz_mod(da.v,da.v,n);
    mpz_mul(cb.v,c.v,b.v); mpz_mod(cb.v,cb.v,n);
    mpz_add(t.v,da.v,cb.v); mpz_mul(t.v,t.v,t.v); mpz_mod(xa,t.v,n);
    mpz_sub(t.v,da.v,cb.v); mpz_mul(t.v,t.v,t.v); mpz_mod(t.v,t.v,n);
    mpz_mul(t.v,t.v,state[5].v); mpz_mod(za,t.v,n);
    mpz_mul(aa.v,a.v,a.v); mpz_mod(aa.v,aa.v,n);
    mpz_mul(bb.v,b.v,b.v); mpz_mod(bb.v,bb.v,n);
    mpz_mul(t.v,aa.v,bb.v); mpz_mod(xd,t.v,n);
    mpz_sub(e.v,aa.v,bb.v); mpz_mod(e.v,e.v,n);
    mpz_mul(t.v,state[4].v,e.v); mpz_add(t.v,t.v,bb.v); mpz_mod(t.v,t.v,n);
    mpz_mul(t.v,t.v,e.v); mpz_mod(zd,t.v,n);
}

bool inverse(mpz_ptr out, mpz_srcptr value, mpz_srcptr n, uint64_t sigma) {
    if (mpz_invert(out,value,n)) return true;
    mpz_gcd(out,value,n);
    if (mpz_cmp_ui(out,1)>0 && mpz_cmp(out,n)<0)
        std::printf("stage1_curve: sigma=%llu status=construction_factor factor=%s\n",
                    (unsigned long long)sigma,digits(out,10).c_str());
    else std::printf("stage1_curve: sigma=%llu status=degenerate_construction\n",(unsigned long long)sigma);
    return false;
}

bool init(std::array<Z,6>& s, uint64_t seed, mpz_srcptr n) {
    Z u,v,sigma,t,a,b,aa,bb,e,den,inv;
    mpz_import(sigma.v,1,1,sizeof(seed),0,0,&seed);
    mpz_mul(u.v,sigma.v,sigma.v); mpz_sub_ui(u.v,u.v,5);
    mpz_mul_ui(v.v,sigma.v,4);
    mpz_powm_ui(s[0].v,u.v,3,n); mpz_powm_ui(s[1].v,v.v,3,n);
    mpz_mul(den.v,s[0].v,v.v); mpz_mul_ui(den.v,den.v,16);
    if (!inverse(inv.v,den.v,n,seed)) return false;
    mpz_sub(t.v,v.v,u.v); mpz_powm_ui(s[4].v,t.v,3,n);
    mpz_mul_ui(t.v,u.v,3); mpz_add(t.v,t.v,v.v);
    mpz_mul(s[4].v,s[4].v,t.v); mpz_mul(s[4].v,s[4].v,inv.v); mpz_mod(s[4].v,s[4].v,n);
    mpz_sub_ui(t.v,s[4].v,1); mpz_mul(t.v,t.v,s[4].v);
    if (!inverse(inv.v,t.v,n,seed) || !inverse(inv.v,s[1].v,n,seed)) return false;
    mpz_mul(s[5].v,s[0].v,inv.v); mpz_mod(s[5].v,s[5].v,n);
    mpz_add(a.v,s[0].v,s[1].v); mpz_sub(b.v,s[0].v,s[1].v);
    mpz_mul(aa.v,a.v,a.v); mpz_mod(aa.v,aa.v,n);
    mpz_mul(bb.v,b.v,b.v); mpz_mod(bb.v,bb.v,n);
    mpz_sub(e.v,aa.v,bb.v);
    mpz_mul(s[2].v,aa.v,bb.v); mpz_mod(s[2].v,s[2].v,n);
    mpz_mul(t.v,s[4].v,e.v); mpz_add(t.v,t.v,bb.v);
    mpz_mul(s[3].v,e.v,t.v); mpz_mod(s[3].v,s[3].v,n);
    return true;
}

uint64_t num(const char* s, uint64_t lo, uint64_t hi) {
    size_t end=0;
    const std::string arg(s);
    if (arg.empty() || arg.find_first_not_of("0123456789")!=std::string::npos)
        throw std::invalid_argument("expected unsigned decimal input");
    const auto x=std::stoull(arg,&end);
    if (x<lo || x>hi) throw std::invalid_argument("numeric argument out of range");
    return x;
}
void values(const char* name, const std::vector<double>& ms) {
    std::printf(" %s=",name);
    for (size_t i=0;i<ms.size();++i) std::printf("%s%.6f",i?",":"",ms[i]);
}

auto run_ladder(int device, unsigned p, unsigned curves, const std::vector<uint32_t>& initial,
                const std::vector<uint8_t>& bits, unsigned window, unsigned samples, bool weighted,
                unsigned length, unsigned tile = 0, unsigned dataflow = 0, unsigned resume = 0,
                bool square = false) {
    if (!length && !dataflow && !resume && !square)
        return ecm_mersenne_ntt::ladder(device,p,curves,initial,bits,window,samples,weighted);
    std::vector<uint32_t> packed((bits.size()+31)/32);
    for (size_t i=0; i<bits.size(); ++i) {
        const size_t bit=bits.size()-1-i;
        packed[bit/32] |= uint32_t(bits[i]) << (bit%32);
    }
    ecm_stage1::Stage1NttOptions options;
    options.length=length; options.tile=tile; options.window=window; options.convolution = weighted ? ecm_stage1::NttConvolution::Weighted : ecm_stage1::NttConvolution::Linear;
    ecm_mersenne_ntt::Control control;
    control.experimental_dataflow=dataflow;
    control.resume=resume;
    control.modular_square_probe=square;
    return ecm_mersenne_ntt::ladder(device,p,curves,initial,packed,unsigned(bits.size()),options,control,samples);
}

int check_carries(int device, unsigned p, bool weighted, unsigned length, unsigned dataflow, bool square) {
    // Deliberately non-curve states: stress the arithmetic independently of
    // Suyama's distribution (M-1+1, overflowing top limb, equal differences).
    constexpr unsigned count=4;
    const unsigned words=(p+31)/32;
    const size_t stride=size_t(words)*count;
    Z n;
    mpz_setbit(n.v,p); mpz_sub_ui(n.v,n.v,1);
    std::array<std::array<Z,6>,count> states;
    std::vector<uint32_t> input(6*stride);
    for (unsigned curve=0;curve<count;++curve) {
        for (unsigned slot=0;slot<6;++slot) {
            auto* z=states[curve][slot].v;
            if (curve==0) mpz_sub_ui(z,n.v,1);
            if (curve==1) { if (slot%2) mpz_set_ui(z,1); else mpz_sub_ui(z,n.v,1); }
            if (curve==2) { mpz_setbit(z,p-1); mpz_add_ui(z,z,slot); }
            if (curve==3) mpz_set_ui(z,slot%2);
            mpz_export(input.data()+slot*stride+curve*words,nullptr,-1,4,0,0,z);
        }
    }
    const std::vector<uint8_t> bits={0,1,0,0,1,1,1,0,0};
    const auto graph=run_ladder(device,p,count,input,bits,4,2,weighted,length,0,dataflow,0,square);
    const auto direct=run_ladder(device,p,count,input,bits,0,1,weighted,length,0,dataflow,0,square);
    if ((dataflow & ecm_mersenne_ntt::SegmentedCarry) &&
        (!(graph.dataflow & ecm_mersenne_ntt::SegmentedCarry) ||
         !(direct.dataflow & ecm_mersenne_ntt::SegmentedCarry)))
        throw std::runtime_error("Requested segmented carry was not exercised");
    if (graph.points!=direct.points) throw std::runtime_error("Graph/direct carry check differed");
    if (dataflow) {
        constexpr unsigned split=4;
        const std::vector<uint8_t> prefix(bits.begin(),bits.begin()+split);
        for (bool experimental_first : {false,true}) {
            const auto partial=run_ladder(device,p,count,input,prefix,4,1,weighted,length,0,
                                          experimental_first ? dataflow : 0,0,square);
            auto restarted=input;
            std::copy(partial.points.begin(),partial.points.end(),restarted.begin());
            const auto resumed=run_ladder(device,p,count,restarted,bits,4,1,weighted,length,0,
                                          experimental_first ? 0 : dataflow,split,square);
            if (resumed.points!=graph.points) throw std::runtime_error("cross-dataflow resume differed");
        }
    }
    for (unsigned curve=0;curve<count;++curve) {
        for (auto bit:bits) {
            if (square) {
                auto& x = states[curve][0].v;
                mpz_mul(x,x,x);
                mpz_mod(x,x,n.v);
            } else point_step(states[curve],bit,n.v);
        }
        Z got;
        for (unsigned slot=0;slot<4;++slot) {
            mpz_import(got.v,words,-1,4,0,0,graph.points.data()+slot*stride+curve*words);
            if (mpz_cmp(got.v,states[curve][slot].v)) throw std::runtime_error("GMP carry check differed");
        }
    }
    std::printf("stage1_ntt_%s: p=%u device=%d curves=%u bits=%zu bad=0 length=%u\n",
                square ? "squares" : "carries",p,device,count,bits.size(),graph.length);
    if (dataflow) std::printf("stage1_ntt_dataflow: requested=%u actual=%u\n",dataflow,graph.dataflow);
    return 0;
}

// The current CLI limits total memory. Exercise the independent byte limit at its native API.
void check_dictionary_budgets() {
    using namespace ecm_mersenne_ntt;
    const auto require = [](bool ok, const char* message) {
        if (!ok)
            throw std::runtime_error(message);
    };
    const auto check = [&](unsigned p, unsigned curves, unsigned window, size_t spectra, size_t extra,
                           size_t limit, bool fits, bool fallback) {
        const unsigned words = (p + 31) / 32;
        const size_t stride = size_t(curves) * words;
        const size_t entries = size_t(1) << (window - 2);
        Z n, x, y, d, a24, factor;
        mpz_setbit(n.v, p);
        mpz_sub_ui(n.v, n.v, 1);
        require(ecm_edwards::construct(d.v, x.v, y.v, a24.v, factor.v, 26, n.v) == ecm_edwards::Setup::Ready,
                "dictionary fixture seed");
        std::vector<uint32_t> seed(3 * stride);
        for (unsigned i = 0; i < curves; ++i) {
            auto* lane = seed.data() + size_t(i) * words;
            mpz_export(lane, nullptr, -1, sizeof(uint32_t), 0, 0, x.v);
            mpz_export(lane + stride, nullptr, -1, sizeof(uint32_t), 0, 0, y.v);
            mpz_export(lane + 2 * stride, nullptr, -1, sizeof(uint32_t), 0, 0, d.v);
        }
        const std::vector<int16_t> digits{1, 0, 0, 0, 1};
        EdwardsNaf naf{window, digits, seed, 0, true};
        ecm_stage1::Stage1NttOptions options;
        options.convolution = ecm_stage1::NttConvolution::Weighted;
        options.length = 2560;
        const auto run = [&] { return edwards_naf(0, p, curves, seed, naf, options, Control{}); };
        std::printf("dictionary budget p=%u window=%u curves=%u limit=%zu\n", p, window, curves, limit);
        const auto ref = run();
        require(!ref.stopped && ref.completed_bits == digits.size() && ref.points.size() == 3 * stride,
                "incomplete dictionary reference");
        require(ref.dictionary_built_on_gpu && ref.dictionary_spectra_bytes == spectra &&
                    ref.dictionary_workspace_bytes == extra, "unlimited dictionary layout");
        naf.dictionary_budget = limit;
        bool accepted = false;
        try {
            const auto candidate = run();
            accepted = true;
            require(candidate.points == ref.points, "bounded dictionary endpoint");
        } catch (const BudgetError& error) {
            require(std::string(error.what()) == "Edwards NTT dictionary exceeds its VRAM budget",
                    "unexpected budget rejection");
        }
        require(accepted == fits, "dictionary admission");
        if (fallback) {
            naf.host_fallback = [&](Run& status) {
                std::vector<uint32_t> table(4 * entries * stride);
                status.dictionary_status.assign(curves, 0);
                status.dictionary_factors.assign(stride, 0);
                for (unsigned i = 0; i < curves; ++i)
                    require(ecm_edwards::ntt::affine_dictionary(table, curves, i, words, window, x.v, y.v, d.v,
                                                               n.v, factor.v) == ecm_edwards::Setup::Ready,
                            "host dictionary fallback");
                return table;
            };
            const auto host = run();
            require(!host.dictionary_built_on_gpu && host.dictionary_spectra_bytes == spectra &&
                        !host.dictionary_workspace_bytes &&
                        host.dictionary_fallback_host_bytes == 4 * entries * stride * sizeof(uint32_t) &&
                        host.points == ref.points, "host fallback layout or endpoint");
        }
        std::puts("PASS dictionary budget");
    };
    check(64553, 2, 6, 1966080, 0, 2000000, true, false);
    check(65521, 2, 6, 2621440, 0, 2000000, false, false);
    check(65521, 1, 6, 1310720, 0, 2000000, true, false);
    check(65521, 6, 3, 983040, 393216, 1000000, false, true);
    check(64553, 8, 4, 1966080, 1033216, 2000000, false, false);
    const auto words = (64553 + 31) / 32;
    const auto mib = (1u << 20) / sizeof(uint32_t);
    require(host_dictionary_capacity(mib, 4, words, 8) == 0 &&
                host_dictionary_capacity(2 * mib, 4, words, 8) >= 1, "host fallback capacity");
}
} // namespace

int main(int argc,char** argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--check-dictionary-budgets")) {
        try {
            check_dictionary_budgets();
            return 0;
        } catch (const std::exception& error) {
            std::fprintf(stderr, "dictionary budget: %s\n", error.what());
            return 1;
        }
    }
    if (argc == 4 && !std::strcmp(argv[1], "--check-pm1")) {
        using namespace ecm_mersenne_ntt;
        const unsigned p = unsigned(num(argv[2],ecm_stage1::stage1_ntt_min_exponent,ecm_stage1::stage1_ntt_max_exponent));
        ecm_stage1::Stage1NttOptions options;
        options.length = unsigned(num(argv[3],0,ecm_stage1::stage1_ntt_max_length));
        options.window = 0;
        const std::vector<uint32_t> exponent{0xA237F51Eu,0xFFABCD23u,0x7CBu};
        Z e, m, three, reference, got;
        mpz_import(e.v,exponent.size(),-1,4,0,0,exponent.data());
        mpz_set_ui(three.v,3);
        mpz_setbit(m.v,p);
        mpz_sub_ui(m.v,m.v,1);
        const auto bits = mpz_sizeinbase(e.v,2);
        const auto check = [&](const Pm1Progress& progress) {
            mpz_fdiv_q_2exp(reference.v,e.v,bits-progress.k);
            mpz_powm(reference.v,three.v,reference.v,m.v);
            mpz_import(got.v,progress.residue.size(),-1,4,0,0,progress.residue.data());
            if (progress.errors || mpz_cmp(reference.v,got.v))
                throw std::runtime_error("P-1 NTT verified residue differs from GMP");
        };
        Pm1Progress seed;
        seed.residue.resize((p+31)/32);
        seed.residue[0]=3;
        auto partial = pm1_stage1(0,p,exponent,seed,options,[](const auto& v){ return v.k < 37; });
        if (partial.k >= bits) throw std::runtime_error("P-1 checkpoint did not stop");
        check(partial);
        options.window=16;
        auto end = pm1_stage1(0,p,exponent,partial,options,{});
        if (end.k != bits) throw std::runtime_error("P-1 checkpoint did not resume");
        check(end);
        std::printf("P-1 GMP/direct/Graph resume OK p=%u length=%u bits=%zu\n",p,options.length,bits);
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--check-auxiliary")) {
        using namespace ecm_edwards;
        constexpr unsigned p = 8192, words = p/32;
        Z n, gcd, cofactor, d, x, y, a24, factor, rd, rx, ry, ra24, rf;
        mpz_setbit(n.v,p);
        mpz_sub_ui(n.v,n.v,1);
        mpz_divexact_ui(cofactor.v,n.v,3);
        const std::vector<uint64_t> sigmas{1,2,3,4,26,27,UINT64_MAX};
        for (bool weighted : {false,true}) {
            ecm_stage1::Stage1NttOptions options;
            options.convolution = weighted ? ecm_stage1::NttConvolution::Weighted : ecm_stage1::NttConvolution::Linear;
            const auto points = ecm_mersenne_ntt::auxiliary_points(0,p,sigmas,options);
            unsigned accepted=0, replayed=0;
            for (mpz_srcptr target : {n.v,cofactor.v}) {
                MersenneConstruction scratch(target,p);
                for (size_t lane=0; lane<sigmas.size(); ++lane) {
                    MersenneConstruction::Jacobian point;
                    mpz_ptr coords[] = {point.x.v,point.y.v,point.z.v};
                    for (size_t slot=0; slot<3; ++slot) {
                        const auto* src = points.data()+(slot*sigmas.size()+lane)*words;
                        mpz_import(coords[slot],words,-1,sizeof(uint32_t),0,0,src);
                        mpz_mod(coords[slot],coords[slot],target);
                    }
                    mpz_gcd(gcd.v,point.z.v,target);
                    const bool use = mpz_cmp_ui(gcd.v,1)==0;
                    if (use) {
                        ++accepted;
                        if (sigmas[lane] <= UINT64_MAX/2) {
                            // In [2k]Q, the point just before processing the final zero is [k]Q.
                            MersenneConstruction oracle(target,p);
                            construct(rd.v,rx.v,ry.v,ra24.v,rf.v,2*sigmas[lane],target,&oracle);
                            const auto& at = oracle.before_bit[0];
                            if (mpz_cmp(point.x.v,at.x.v) || mpz_cmp(point.y.v,at.y.v) ||
                                mpz_cmp(point.z.v,at.z.v)) return 1;
                        }
                    } else ++replayed;
                    const auto expected = construct(rd.v,rx.v,ry.v,ra24.v,rf.v,sigmas[lane],target);
                    const auto actual = construct(d.v,x.v,y.v,a24.v,factor.v,sigmas[lane],target,
                                                  &scratch,use ? &point : nullptr);
                    if (actual!=expected || mpz_cmp(factor.v,rf.v) ||
                        (actual==Setup::Ready && (mpz_cmp(x.v,rx.v) || mpz_cmp(y.v,ry.v) ||
                                                 mpz_cmp(d.v,rd.v) || mpz_cmp(a24.v,ra24.v)))) return 1;
                }
            }
            if (!accepted || !replayed) return 1;
        }
        std::puts("PASS GPU auxiliary scalar multiplication and CPU replay");
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--check-affine-dictionary")) {
        using namespace ecm_mersenne_ntt;
        constexpr unsigned p = 8191, words = (p + 31) / 32;
        Z n, x, y, d, a24, factor;
        mpz_setbit(n.v,p);
        mpz_sub_ui(n.v,n.v,1);
        if (ecm_edwards::construct(d.v,x.v,y.v,a24.v,factor.v,26,n.v) != ecm_edwards::Setup::Ready)
            return 1;
        std::vector<uint32_t> seed(3 * words);
        mpz_export(seed.data(),nullptr,-1,sizeof(uint32_t),0,0,x.v);
        mpz_export(seed.data()+words,nullptr,-1,sizeof(uint32_t),0,0,y.v);
        mpz_export(seed.data()+2*words,nullptr,-1,sizeof(uint32_t),0,0,d.v);
        const std::vector<int16_t> sample{1};
        for (unsigned window : {6u,8u,10u}) {
            std::vector<uint32_t> expected((1u << window) * words), actual(expected.size());
            if (ecm_edwards::ntt::affine_dictionary(expected,1,0,words,window,x.v,y.v,d.v,n.v,factor.v)
                    != ecm_edwards::Setup::Ready) return 1;
            EdwardsNaf naf{window,sample,seed,0,true};
            naf.affine_output = &actual;
            for (bool weighted : {false,true}) {
                std::fill(actual.begin(),actual.end(),UINT32_MAX);
                ecm_stage1::Stage1NttOptions options;
                options.convolution = weighted ? ecm_stage1::NttConvolution::Weighted : ecm_stage1::NttConvolution::Linear;
                const auto run = edwards_naf(0,p,1,seed,naf,options,Control{});
                if (run.dictionary_status != std::vector<uint8_t>{0} || actual != expected) {
                    std::fprintf(stderr,"affine dictionary mismatch: window=%u weighted=%d\n",window,weighted);
                    return 1;
                }
            }
        }
        mpz_set_ui(x.v,1); mpz_set_ui(y.v,0); mpz_set_ui(d.v,2);
        std::vector<uint32_t> expected((1u << 10) * words), direct(expected.size(),UINT32_MAX);
        if (ecm_edwards::ntt::affine_dictionary(expected,1,0,words,10,x.v,y.v,d.v,n.v,factor.v)
                != ecm_edwards::Setup::Ready) return 1;
        ecm_edwards::ntt::order_four_calibration_dictionary(direct,words,n.v);
        if (direct != expected) return 1;
        std::puts("PASS canonical GPU dictionaries match GMP for NAF6/8/10, linear and weighted");
        return 0;
    }
    if (argc == 2 && !std::strcmp(argv[1], "--check-size-table")) {
        using namespace ecm_mersenne_ntt;
        for (const auto& size : ecm_stage1::ntt_sizes) {
            for (const auto bound : {WeightedBound::Conservative, WeightedBound::UnsignedProducts,
                                     WeightedBound::Pm1}) {
                ecm_stage1::Stage1NttOptions options;
                options.convolution = ecm_stage1::NttConvolution::Weighted;
                options.length = size.length;
                const auto cap = bound == WeightedBound::Pm1 ? size.pm1 :
                                 bound == WeightedBound::UnsignedProducts ? size.edwards : size.weighted;
                if (!cap) continue;
                if (resolve_packing(cap, options, true, bound).length != size.length) return 1;
                if (cap == ecm_stage1::stage1_ntt_max_exponent) continue;
                try { resolve_packing(cap + 1, options, true, bound); return 1; }
                catch (const std::invalid_argument&) {}
            }
        }
        for (const auto& item : {std::array<unsigned,3>{124,4,8}, {66050,2560,4096}, {497680,20480,32768}}) {
            ecm_stage1::Stage1NttOptions options;
            options.convolution = ecm_stage1::NttConvolution::Weighted;
            const auto bound = WeightedBound::UnsignedProducts;
            if (resolve_packing(item[0], options, true, bound).length != item[2]) return 1;
            options.length = item[1];
            try { resolve_packing(item[0], options, true, bound); return 1; }
            catch (const std::invalid_argument&) {}
        }
        std::puts("PASS continuous weighted bounds and isolated exponent rejection");
        return 0;
    }
    const bool weighted = argc > 1 && std::strcmp(argv[1], "--weighted") == 0;
    if (weighted) { ++argv; --argc; }
    unsigned length=0;
    if (argc > 2 && !std::strcmp(argv[1],"--length")) {
        try { length=unsigned(num(argv[2],2,ecm_stage1::stage1_ntt_max_length)); }
        catch (const std::exception& e) { std::fprintf(stderr,"stage1_ntt: %s\n",e.what()); return 2; }
        argv+=2; argc-=2;
    }
    unsigned dataflow=0;
    if (argc > 2 && !std::strcmp(argv[1],"--dataflow")) {
        try { dataflow=unsigned(num(argv[2],0,ecm_mersenne_ntt::experimental_dataflow_limit)); }
        catch (const std::exception& e) { std::fprintf(stderr,"stage1_ntt: %s\n",e.what()); return 2; }
        argv+=2; argc-=2;
    }
    const bool square = argc==4 && !std::strcmp(argv[1],"--check-squares");
    if (argc==4 && (square || !std::strcmp(argv[1],"--check-carries"))) {
        try { return check_carries(int(num(argv[2],0,63)),
            unsigned(num(argv[3],ecm_stage1::stage1_ntt_min_exponent,ecm_stage1::stage1_ntt_max_exponent)),
            weighted,length,dataflow,square); }
        catch (const std::exception& e) { std::fprintf(stderr,"stage1_ntt: %s\n",e.what()); return 2; }
    }
    if (argc<9 || argc>10) {
        std::fprintf(stderr,"stage1_mersenne_ntt [--weighted] [--length N] [--dataflow MASK] device p B1 sigma curves samples tile window [print-x]\n"
                            "or use the same options with --check-carries|--check-squares device p\n"
                            "M=2^p-1, PARAM0, LCM, 1..%u curves, window=0 direct or 1..64 Graph\n",
                            ecm_stage1::stage1_ntt_max_curves);
        return 2;
    }
    try {
        const int device=int(num(argv[1],0,63));
        const unsigned p=unsigned(num(argv[2],ecm_stage1::stage1_ntt_min_exponent,ecm_stage1::stage1_ntt_max_exponent)),
                       b1=unsigned(num(argv[3],2,1000000));
        const uint64_t sigma=num(argv[4],6,UINT64_MAX);
        const unsigned curves=unsigned(num(argv[5],1,ecm_stage1::stage1_ntt_max_curves));
        const unsigned samples=unsigned(num(argv[6],1,20));
        const unsigned tile=unsigned(num(argv[7],1,12)), window=unsigned(num(argv[8],0,64));
        if (sigma>UINT64_MAX-(curves-1) || (argc==10 && std::strcmp(argv[9],"print-x")))
            throw std::invalid_argument("invalid sigma range or output option");
        _putenv_s("NTT_FUSE_T",std::to_string(tile).c_str());
        _putenv_s("NTT_FUSE_WARP_TAIL","1");
        _putenv_s("NTT_FUSE_M","4");
        _putenv_s("NTT_FUSE_COOP_OUTER","0");
        const auto setup=Clock::now();
        Z n, scalar;
        mpz_setbit(n.v,p); mpz_sub_ui(n.v,n.v,1);
        if (!ecm_build_lcm_exponent(scalar.v,b1,1)) throw std::runtime_error("LCM failed");
        std::vector<uint8_t> bits;
        for (size_t i=mpz_sizeinbase(scalar.v,2)-1;i--;) bits.push_back(uint8_t(mpz_tstbit(scalar.v,i)));
        const unsigned words=(p+31)/32;
        const size_t stride=size_t(words)*curves;
        std::vector<uint32_t> initial(6*stride);
        std::vector<uint64_t> active;
        for (unsigned lane=0;lane<curves;++lane) {
            std::array<Z,6> s;
            if (!init(s,sigma+lane,n.v)) continue;
            for (unsigned slot=0;slot<6;++slot)
                mpz_export(initial.data()+slot*stride+active.size()*words,nullptr,-1,4,0,0,s[slot].v);
            active.push_back(sigma+lane);
        }
        if (active.empty()) return 0;
        const size_t used=active.size()*words;
        std::vector<uint32_t> compact(6*used);
        for (unsigned j=0;j<6;++j) std::copy_n(initial.data()+j*stride,used,compact.data()+j*used);
        const double host_setup=seconds(setup);
        const auto run=run_ladder(device,p,unsigned(active.size()),compact,bits,window,samples,weighted,length,tile,dataflow);
        double oracle_seconds=0;
        for (size_t lane=0;lane<active.size();++lane) {
            std::array<Z,6> s;
            for (unsigned j=0;j<6;++j) mpz_import(s[j].v,words,-1,4,0,0,compact.data()+j*used+lane*words);
            const auto begin=Clock::now();
            for (auto bit:bits) point_step(s,bit,n.v);
            oracle_seconds+=seconds(begin);
            Z got,g,x;
            for (unsigned j=0;j<4;++j) {
                mpz_import(got.v,words,-1,4,0,0,run.points.data()+j*used+lane*words);
                if (mpz_cmp(got.v,s[j].v)) {
                    std::fprintf(stderr,"endpoint mismatch: lane=%zu slot=%u\n",lane,j);
                    return 3;
                }
            }
            mpz_gcd(g.v,s[1].v,n.v);
            const auto seed=(unsigned long long)active[lane];
            if (mpz_cmp(g.v,n.v)==0) std::printf("stage1_curve: sigma=%llu status=gcd_n\n",seed);
            else if (mpz_cmp_ui(g.v,1)>0) std::printf("stage1_curve: sigma=%llu status=factor factor=%s\n",seed,digits(g.v,10).c_str());
            else {
                std::printf("stage1_curve: sigma=%llu status=no_factor",seed);
                if (argc==10) {
                    if (!mpz_invert(x.v,s[1].v,n.v)) throw std::runtime_error("nonunit endpoint");
                    mpz_mul(x.v,x.v,s[0].v); mpz_mod(x.v,x.v,n.v); std::printf(" x=0x%s",digits(x.v,16).c_str());
                }
                std::puts("");
            }
        }
        std::printf("stage1_ntt: version=%s device=%d p=%u b1=%u requested_curves=%u curves=%zu bits=%zu"
                    " length=%u bpw=%u passes=%u tile=%u window=%u bad=0"
                    " host_setup_s=%.9f gpu_setup_s=%.9f readback_s=%.9f gmp_oracle_s=%.9f",
                    ecm_program::version,device,p,b1,curves,active.size(),bits.size(),run.length,run.digit_bits,
                    run.passes,run.tile,window,host_setup,run.setup_seconds,run.readback_seconds,oracle_seconds);
        values("event_ms",run.device_ms); values("wall_ms",run.wall_ms); std::puts("");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr,"stage1_ntt: %s\n",e.what()); return 2; }
}
