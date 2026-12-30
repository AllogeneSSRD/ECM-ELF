// Included by gwpoly.cpp. Exercise the production operations and their
// normal safety margins. Only the explicit CPU tune command enters here.
namespace ecm_gwpoly {
int benchmark_polymult(const ecm_pm::Request& r,ecm_pm::Sample* out,uint32_t capacity,
                       const ecm_pm::Bounds* bounds,ecm_pm::Geometry* plan) {
    using namespace ecm_pm;
    const bool eds=r.kind==raw || r.kind==prepared;
    const size_t s=r.size,h=r.source;
    if(r.bits<1024 || r.bits>1048576 || !r.threads || r.threads>256 ||
       r.repeats<3 || r.repeats>31 || !(r.repeats&1) || !r.memory_mib || r.memory_mib>1048576 ||
       r.kind>fold || r.mersenne>1 || (r.layout_count && !r.layouts) ||
       (bounds && (bounds->b1<2 || bounds->b2<=bounds->b1 || bounds->b2>(eds?eds_max_b2:max_b2))))
        throw std::invalid_argument("Invalid CPU polymult workload");
    if(out && (capacity<3 || s<1024 || s>eds_max_length || !h || h>s ||
       (eds?(h<2 || polymult_fft_size(s)!=s):h!=s)))
        throw std::invalid_argument("Invalid CPU polymult shape or unsupported circular length");
    Options o;
    o.exponent=r.mersenne?r.bits:0;
    o.threads=r.threads;
    o.memory_mib=r.memory_mib;
    if(r.layout_count)o.fft_layouts.assign(r.layouts,r.layouts+r.layout_count);
    Integer n,factor;
    if(r.mersenne){
        mpz_setbit(n.v,r.bits);mpz_sub_ui(n.v,n.v,1);
        if(bounds && bounds->known){
            const char* start=bounds->known;
            for(;;){
                auto end=std::strchr(start,':');
                auto text=std::string(start,end?size_t(end-start):std::strlen(start));
                if(text.empty() || text.find_first_not_of("0123456789")!=std::string::npos ||
                   mpz_set_str(factor.v,text.c_str(),10) || mpz_cmp_ui(factor.v,2)<0 ||
                   !mpz_divisible_p(n.v,factor.v))
                    throw std::invalid_argument("Invalid known Mersenne factor");
                mpz_divexact(n.v,n.v,factor.v);
                if(!end)break;
                start=end+1;
            }
            if(mpz_cmp_ui(n.v,2)<=0)throw std::invalid_argument("Invalid Mersenne cofactor");
            mpz_set_ui(factor.v,0);
        }
    }else{
        gmp_randstate_t random;
        gmp_randinit_mt(random);gmp_randseed_ui(random,202612);
        mpz_urandomb(n.v,random,r.bits);mpz_setbit(n.v,r.bits-1);mpz_setbit(n.v,0);
        gmp_randclear(random);
    }

    Stats tree_stats{};
    FTreePlan tree{};
    std::optional<EdsWorkspace> workspace;
    std::unique_ptr<Context> owner;
    if(bounds){
        o.d=bounds->d;
        if(eds){
            validate_eds(n.v,bounds->b1,bounds->b2,o);
            // Recheck the pinned winner with the same safety margin as
            // the production candidate, including its actual FFT layout.
            {
                const EdsWorkspace initial(n.v,factor.v,bounds->b1,bounds->b2,o);
                o.d=initial.plan.D;
                o.eds_length=initial.plan.l;
                o.eds_lanes=static_cast<int>(initial.plan.lanes);
            }
            workspace.emplace(n.v,factor.v,bounds->b1,bounds->b2,o);
            const auto& p=workspace->plan;
            const auto terms=std::max<int64_t>(0,p.m1+1-std::max(p.m0,p.kn));
            *plan={uint64_t(p.D),uint64_t(p.phi),p.l,uint64_t(terms),0,uint32_t(p.lanes),
                   uint32_t(p.cache),(p.mem+workspace->fixed)/1048576.};
            if(out && (p.l!=s || uint64_t(p.phi)!=h))
                throw std::runtime_error("EDS geometry changed after preflight");
        }else{
            owner=prepare_plan(n.v,factor.v,bounds->b1,bounds->b2,o,tree_stats,tree,!out);
            const auto d=tree_stats.d,p=tree_stats.poly_size;
            const auto terms=giant_range(bounds->b1,(bounds->b2+d/2)/d,d,p).size();
            *plan={d,p,0,terms,0,0,0,tree_stats.estimated_memory_mib};
            if(out && s>p)throw std::runtime_error("Tree degree exceeds production plan");
        }
    }else{
        owner=std::make_unique<Context>(n.v,factor.v,o,tree_stats,s,false,h);
        if(eds)tune_eds_polymult(owner->pm);
    }
    auto& c=workspace?*workspace->context:*owner;
    auto& stats=c.stats;
    if(plan){
        plan->fft_length=uint32_t(stats.fft_length);
        std::snprintf(plan->layout,sizeof(plan->layout),"%s",stats.fft_description);
        std::snprintf(plan->isa,sizeof(plan->isa),"%s",stats.polymult_isa);
    }
    if(!out)return 0;
    polymult_set_num_threads(&c.pm,r.threads);
    const uint64_t slot=gwnum_size(&c.gw)+64;
    const auto scratch=eds?polymult_mem_required(&c.pm,s,s,POLYMULT_CIRCULAR):
        polymult_mem_required(&c.pm,s+1,s+1,POLYMULT_INVEC1_MONIC|POLYMULT_INVEC2_MONIC);
    const auto spectrum=r.kind==prepared?s*c.pm.num_lines*2.*sizeof(double)*
        ((c.pm.cpu_flags&CPU_AVX512F)?8:(c.pm.cpu_flags&CPU_AVX)?4:2):0.;
    const auto slots=eds?h+s:r.kind==low?3*s:4*s;
    const double bytes=gwmemused(&c.gw)+(slots+1024+24*r.threads)*double(slot)+
        spectrum+double(scratch)*sizeof(double)+s*32.;
    if(bytes>r.memory_mib*1048576.)
        throw std::runtime_error("CPU polymult exceeds memory_mib, estimated MiB="+
                                 std::to_string(uint64_t(std::ceil(bytes/1048576.))));

    // Carrier arithmetic must exercise full-width residues even for a cofactor.
    Integer a[256],b[256],constant,carrier;
    if(o.exponent){mpz_setbit(carrier.v,o.exponent);mpz_sub_ui(carrier.v,carrier.v,1);}
    else mpz_set(carrier.v,n.v);
    gmp_randstate_t rng;
    gmp_randinit_mt(rng);gmp_randseed_ui(rng,202612);
    for(auto& x:a)mpz_urandomm(x.v,rng,carrier.v);
    for(auto& x:b)mpz_urandomm(x.v,rng,carrier.v);
    mpz_urandomm(constant.v,rng,carrier.v);
    gmp_randclear(rng);

    Array x(c.gw,h),y(c.gw,s+1),z(c.gw,eds?0:r.kind==low?s:2*s),seeds(c.gw,512);
    for(unsigned i=0;i<512;++i){
        c.put(i<256?a[i].v:b[i-256].v,seeds[i]);
        gwfft(&c.gw,seeds[i],seeds[i]);
    }
    // A short repeating block concentrates energy in a few Fourier bins.
    // Use independent deterministic permutations with a bounded seed bank.
    const auto index=[](uint64_t i,unsigned offset){
        uint64_t v=i+uint64_t(offset+1)*0x9e3779b97f4a7c15ULL;
        v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;
        v=(v^(v>>27))*0x94d049bb133111ebULL;
        return unsigned((v^(v>>31))&255);
    };
    const auto fill=[&](Array& v,size_t len,unsigned offset){
        for(size_t i=0;i<len;++i)gwcopy(&c.gw,seeds[offset+index(i,offset)],v[i]);
    };
    fill(x,h,0);fill(y,s,256);
    Array f(c.gw,z.v,r.kind==fold?s:0);
    View reciprocal;
    if(r.kind==fold){
        // F=X^s+C has reversed inverse 1 modulo X^s.
        for(size_t i=0;i<2*s;++i)u64togw(&c.gw,0,z[i]);
        c.put(constant.v,z[0]);u64togw(&c.gw,1,z[2*s-1]);
        reciprocal.assign(z.v+s,z.v+2*s);
        u64togw(&c.gw,1,y[s]);
    }
    // Group the independent GMP dot products by the first operand.
    const auto coefficient=[&](mpz_ptr v,size_t k){
        Integer sums[256];
        const auto first=k>=s?k-s+1:0,last=std::min(h,k+1);
        for(size_t i=first;i<last;++i){
            auto sum=sums[index(i,0)].v;
            mpz_add(sum,sum,b[index(k-i,256)].v);
        }
        for(unsigned i=0;i<256;++i)mpz_addmul(v,sums[i].v,a[i].v);
        if(k>=s && !eds){
            mpz_add(v,v,a[index(k-s,0)].v);
            if(r.kind==monic)mpz_add(v,v,b[index(k-s,256)].v);
        }
    };
    const size_t count=eds?s-h+1:r.kind==monic?2*s:s;
    const size_t positions[]={0,count/2,count-1};
    Integer refs[3];
    for(unsigned j=0;j<3;++j){
        auto ref=refs[j].v;
        const auto i=positions[j];
        coefficient(ref,eds?h-1+i:i);
        if(r.kind==fold){
            Integer hi;coefficient(hi.v,s+i);
            mpz_submul(ref,constant.v,hi.v);
        }
        mpz_mod(ref,ref,n.v);
    }
    const auto verify=[&]{
        for(unsigned j=0;j<3;++j){
            Integer value;
            const auto i=positions[j];
            c.get(value.v,eds?y[i]:r.kind==fold?x[i]:z[i]);
            if(mpz_cmp(refs[j].v,value.v))throw std::runtime_error("CPU polymult disagrees with GMP at "+std::to_string(i));
        }
        c.check("CPU polymult benchmark");
    };

    gw_eds_core::eds_modulus mod{n.v,double(slot)};
    mod.context=&c;
    std::vector<Policy> policies{standard};
    if(r.kind!=fold)policies.push_back(toggle_writes);
    if(!eds && s>=8192 && r.threads>1 &&
       polymult_fft_size(2*s+2)<std::min(c.pm.mt_ffts_start,c.pm.mt_ffts_end))policies.push_back(shared_fft);
    struct Restore {
        Rules previous=ecm_gw_polymult_exchange_v1({});
        ~Restore(){ecm_gw_polymult_exchange_v1(previous);}
    } restore;
    std::vector<double> times[3],preps[3];
    for(size_t i=0;i<policies.size();++i){
        auto& row=out[i];
        row={};
        row.shape={r.bits,r.mersenne,r.threads,r.kind,r.size,r.source};
        std::snprintf(row.shape.layout,sizeof(row.shape.layout),"%s",stats.fft_description);
        std::snprintf(row.shape.isa,sizeof(row.shape.isa),"%s",stats.polymult_isa);
        row.fft_length=static_cast<uint32_t>(stats.fft_length);
        row.planned_mib=static_cast<uint32_t>(std::ceil(bytes/1048576.));
        row.policy=policies[i];
    }
    // Warm every policy, then reverse order on alternating passes.
    for(unsigned pass=0;pass<=r.repeats;++pass)for(size_t j=0;j<policies.size();++j){
        const auto i=pass%2?j:policies.size()-1-j;
        ecm_gw_polymult_exchange_v1({out+i,1,nullptr});
        if(eds || r.kind==fold)fill(y,s,256);
        if(r.kind==fold)fill(x,h,0);
        Array owner;
        size_t length=0;
        gwarray spectrum_data=nullptr;
        if(r.kind==prepared){
            auto start=Clock::now();
            spectrum_data=polymult_preprocess(&c.pm,x.v,h,s,s,POLYMULT_CIRCULAR|POLYMULT_PRE_FFT);
            if(!spectrum_data)throw std::bad_alloc();
            owner=Array(c.gw,spectrum_data,h);owner.owned=true;
            if(pass)preps[i].push_back(seconds(start));
            length=s;
        }
        auto start=Clock::now();
        if(eds)gw_eds_core::gw_middle(&mod,y.v,x.v,&spectrum_data,&length,h,y.v,count,s,r.kind==prepared);
        else if(r.kind==monic)c.monic_coefficients(x.v,s,y.v,s,z.v,false);
        else if(r.kind==low)c.product(x.v,s,y.v,s,z.v,0,s,POLYMULT_MULLO);
        else c.fold(x,y,s,f,reciprocal,false);
        if(pass)times[i].push_back(seconds(start));
        verify();
    }
    for(size_t i=0;i<policies.size();++i){
        std::sort(times[i].begin(),times[i].end());
        std::sort(preps[i].begin(),preps[i].end());
        auto& row=out[i];
        row.seconds=times[i][r.repeats/2];
        row.min_seconds=times[i].front();row.max_seconds=times[i].back();
        row.prepare=preps[i].empty()?0:preps[i][r.repeats/2];
        row.roundoff=stats.max_roundoff;
        row.baseline=out[0].seconds;
    }
    return static_cast<int>(policies.size());
}
}
