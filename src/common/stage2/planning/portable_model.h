#pragma once
#include "tune_portable.h"
#include "tune_search.h"
#include "tune_components.h"
#include "../point_backend.h"
#include "../reduce_backend.h"
#include "../relocation.h"

namespace ecm_stage2 { namespace tune { namespace portable {
struct Shape {
    unsigned target_bits=0,arithmetic_bits=0,carrier=0;
    Word b1=0,b2=0,d=0,batch_bytes=64ull<<20,chunk_max=0;
    Word b2_min=0;
    Word giant_points()const {return giant_range(b2,d,false,b2_min).points;}
    unsigned buffers=3;bool physical=false,fold=true,frontier=true,mersenne=false;
    bool short_batch_tune=false;
    Word short_batch_hash=0;
    Word giant_chunk=0,chain_min=32768;bool force_ladder=false;
    bool groot_balanced=false,tail_balance=false;Word chain_block=64;
    bool groot_subtree=false;
    unsigned baby_coop=0,giant_coop=0,seed_coop=0,reduce_coop=0,reduce_threads=0,reduce_kernel=0;
    bool same_reduce_backend(const Shape &s)const {return reduce_coop==s.reduce_coop && reduce_threads==s.reduce_threads && reduce_kernel==s.reduce_kernel;}
    void canonicalize_reduce_policy() {
        if(!reduce_coop || !cooperative_reduce_width(arithmetic_bits,mersenne))reduce_coop=reduce_threads=reduce_kernel=0;
    }
    bool same_point_backend(const Shape &other)const {return baby_coop==other.baby_coop && giant_coop==other.giant_coop && seed_coop==other.seed_coop;}
    void canonicalize_point_policy() {
        const Word p=d_catalog::degree(d);
        if(tail_balance && d && p && giant_chunk)
            tail_balance=!force_ladder && giant_tail_borrow(giant_points(),giant_chunk,p,chain_min,true)!=0;
    }
    using Key=std::array<Word,29>;
    Key key()const {
        return {target_bits,arithmetic_bits,carrier,b1,b2,d,batch_bytes,chunk_max,buffers,
            Word(physical),Word(fold),Word(frontier),Word(mersenne),Word(short_batch_tune),
            short_batch_hash,giant_chunk,chain_min,Word(force_ladder),Word(groot_balanced),Word(tail_balance),chain_block,baby_coop,giant_coop,seed_coop,reduce_coop,reduce_threads,reduce_kernel,b2_min,Word(groot_subtree)};
    }
};
struct Work {
    std::array<double,RequestPhaseCount> ntt{},reduce{},transfer{},calls{};
    std::array<Word,RequestPhaseCount> largest_phase_ntt{};
    double baby=0,giant=0,accum=0;
    Word p=0,points=0,largest_ntt=0;bool exact_topology=true;
};
// A cost estimate, not an arithmetic, memory, or primality check. NTT values
// outside the measured (length,batch) cells are explicitly extrapolated.
template<class Query,class NttCost> bool work(const Shape &s,Query query,NttCost ntt_cost,Work &out,
        const ShortNttBatchPolicy *short_ntt=nullptr) {
    out=Work{};
    if(s.reduce_coop==255 || (s.reduce_coop && (!cooperative_reduce_width(s.arithmetic_bits,s.mersenne) || !valid_reduce_variant(s.reduce_threads,s.reduce_kernel))))return false;
    if(s.baby_coop==point_backend_unknown || s.giant_coop==point_backend_unknown || s.seed_coop==point_backend_unknown)return false;
    if((s.baby_coop || s.giant_coop || s.seed_coop) && !cooperative_point_width(s.arithmetic_bits))return false;
    if(s.target_bits<2 || s.arithmetic_bits<s.target_bits || s.arithmetic_bits>max_input_bits ||
       s.b1<2 || s.b2<=s.b1 || s.d<6 || s.d%2 || !s.batch_bytes)return false;
    out.p=d_catalog::degree(s.d);out.points=s.giant_points();
    if(!out.points)return false;
    RequestProgram program;if(!request_program(out.p,std::max(out.points,out.p+1),program,
        s.groot_balanced))return false;
    if(out.points<=out.p) {
        // G=1 has a local root division/inverse. Use a conservative full-degree
        // cost surrogate, without claiming the resident request topology.
        out.exact_topology=false;
        for(auto &block:program.blocks)for(auto &r:block.requests)
            if(r.phase==RequestFold)r.pairs=0;
    }
    const double words=(s.arithmetic_bits+63)/64.,target_words=(s.target_bits+63)/64.;
    // Generic long division scales with dependent limb MACs; Mersenne folding
    // scales with input words. Coefficients are anchored to full-engine phases.
    const double reduction=s.mersenne?words:words*words;
    for(const auto &block:program.blocks)for(const auto &r:block.requests) {
        if(!r.pairs)continue;
        Word n=0,slots=0;const Word operand=std::max(r.ma,r.mb);
        // The native packing query owns its supported length limit. The NTT
        // benchmark grid's 2^27 ceiling is not a production geometry limit.
        if(!query(operand,s.arithmetic_bits,&n,&slots) || n<8 || (n&(n-1)) || slots!=2*operand-1)return false;
        out.largest_ntt=std::max(out.largest_ntt,n);
        out.largest_phase_ntt[r.phase]=std::max(out.largest_phase_ntt[r.phase],n);
        Word c=planned_chunk_slices(n,slots,r.pairs,s.batch_bytes,s.physical?s.buffers:3,s.physical,
            s.chunk_max,s.short_batch_tune?short_ntt:nullptr);
        for(auto batch:{std::make_pair(c,r.pairs/c),std::make_pair(r.pairs%c,Word(r.pairs%c!=0))})if(batch.second) {
            const double calls=double(batch.second)*block.repeat;
            out.ntt[r.phase]+=calls*ntt_cost(n,batch.first);
            out.calls[r.phase]+=calls;
        }
        const double pairs=double(r.pairs)*block.repeat;
        out.reduce[r.phase]+=pairs*r.count*reduction;
        const bool host=r.input==RequestHost || (r.phase==RequestFold && !s.fold) ||
            (r.phase==RequestDescent && !s.frontier);
        if(host)out.transfer[r.phase]+=pairs*(r.ma+r.mb+r.count)*words*8;
    }
    out.baby=out.p*words*words*std::log2(double(s.d));
    GiantWork legacy;GiantPointWork route;
    // Keep qualified default D predictions unchanged. The seed-aware prior is
    // opt-in with the new point policies until a full matrix qualifies it.
    if(!s.tail_balance && s.chain_block==64 && s.giant_chunk &&
       giant_work(out.points,s.d,s.giant_chunk,s.chain_min,s.force_ladder,legacy))
        out.giant=words*words*(6.*legacy.chain_points+12.*legacy.ladder_steps);
    else if(s.giant_chunk && giant_point_work(out.points,s.d,s.giant_chunk,s.chain_min,s.force_ladder,s.chain_block,out.p,s.tail_balance,route))
        out.giant=words*words*route.modmuls();
    else out.giant=out.points*words*words*12.*std::log2(double(s.b2));
    out.accum=out.p*target_words*target_words;
    return true;
}
// Coarse regions, not an identity for all requests or a memory admission proof.
struct NttInterval {
    std::array<Word,9> key{};
    bool operator<(const NttInterval &other)const{return key<other.key;}
};
inline NttInterval interval(const Shape &s,const Work &w) {
    Word levels=0,pad=1;while(pad<w.p){pad*=2;++levels;}
    GiantWork giant;Word route=0;
    if(s.giant_chunk && giant_work(w.points,s.d,s.giant_chunk,s.chain_min,s.force_ladder,giant,w.p,s.tail_balance))
        route=giant.chain_points?(giant.ladder_steps?2:1):3;
    return {{w.largest_phase_ntt[RequestFold],w.largest_phase_ntt[RequestInverse],
        w.largest_phase_ntt[RequestFtree],levels,Word(s.fold),Word(s.frontier),route,
        w.largest_phase_ntt[RequestDescent],w.largest_phase_ntt[RequestGtrees]}};
}
inline double relative_work(const Work &a,const Work &b) {
    auto ratio=[](double x,double y){return y>0?x/y:1.;};
    auto poly=[&](unsigned ph){return .55*ratio(a.ntt[ph],b.ntt[ph])+
        .40*ratio(a.reduce[ph],b.reduce[ph])+.03*ratio(a.transfer[ph],b.transfer[ph])+
        .02*ratio(a.calls[ph],b.calls[ph]);};
    return .44*poly(RequestGtrees)+.19*poly(RequestFold)+.12*ratio(a.giant,b.giant)+
        .07*ratio(a.baby,b.baby)+.05*poly(RequestFtree)+.05*poly(RequestInverse)+
        .06*poly(RequestDescent)+.02*ratio(a.accum,b.accum);
}
struct Estimate {
    double seconds=0,stddev=0,relative_error=0.25,rank=0;
    Word anchors=0;bool validated=false,exact=false,extrapolated=false;
    const Fields *anchor=nullptr;
    const char *model="portable_components_v2";
};
struct RuntimeStatistics {
    Word count=0,preferred_order=0;
    double seconds=0,stddev=0;
    double point_check_seconds=0;
    double comparison_seconds()const {return seconds+point_check_seconds;}
    LocalSearch::Timing timing()const {return {seconds,stddev};}
};
class Estimator {
public:
    using Query=std::function<bool(Word,int,Word*,Word*)>;
    const Profile &profile;const Fields condition;const Ignore ignore;Query query;
    std::map<std::pair<Word,Word>,double> ntt;
    ShortNttBatchPolicy short_ntt;
    // Each estimator requires an immutable profile and NTT policy while ranking.
    // New observations/conditions require a fresh estimator, never stale ranks.
    mutable std::map<Shape::Key,std::pair<bool,Work>> work_cache;
    std::set<const Fields*> profile_samples;
    mutable std::map<const Fields*,Shape> sample_shapes;
    mutable std::map<const Fields*,bool> compatible_rows;
    const bool memoize_costs;
    const Word minimum_repeats;
    mutable Word ntt_cost_evaluations=0,ntt_cost_hits=0;
    mutable std::map<std::pair<Word,Word>,double> ntt_cost_cache;
    mutable std::map<Shape::Key,RuntimeStatistics> runtime_cache;
    std::vector<const Fields*> runtime_samples;
    struct Fit {bool valid=false;B2Features coefficients{};double error=0;Word low=0,high=0;};
    mutable std::map<std::array<Word,21>,Fit> fit_cache;
    Estimator(const Profile &p,Fields current,Ignore ign,Query q,bool memoize=true,Word minimum=2):profile(p),condition(std::move(current)),ignore(ign),query(std::move(q)),memoize_costs(memoize),minimum_repeats(minimum) {
        if(!minimum || minimum>1000)throw std::runtime_error("tune minimum repeats must be 1..1000");
        for(const auto &s:p.samples) {
            profile_samples.insert(&s);
            if(runtime_observation(s) && measured(s) &&
                p.accepts(s,condition,Ignore::parse("")))runtime_samples.push_back(&s);
        }
        for(const auto &s:p.ntt)if(ntt_matches(p.conditions.at(uint(s,"condition")),condition,ignore)) {
            const auto key=ntt_scope(s);const double v=real(s,"mean_seconds");
            auto i=ntt.find(key);if(i==ntt.end() || v<i->second)ntt[key]=v;
            short_ntt.observe(key.first,key.second,v);
        }
    }
    double ntt_cost(Word n,Word batch)const {
        const auto key=std::make_pair(n,batch);
        if(memoize_costs)if(const auto at=ntt_cost_cache.find(key);at!=ntt_cost_cache.end()) {
            ++ntt_cost_hits;return at->second;
        }
        ++ntt_cost_evaluations;
        const double result=resolve_ntt_cost(n,batch);
        if(memoize_costs)ntt_cost_cache.emplace(key,result);
        return result;
    }
    // Tables and profile are immutable for this estimator's lifetime. Reuse the
    // original double, not a rounded rank or an assumed linear batch cost.
    double resolve_ntt_cost(Word n,Word batch)const {
        auto exact=ntt.find({n,batch});if(exact!=ntt.end())return exact->second;
        if(const double short_cost=short_ntt.cost(n,batch))return short_cost;
        double distance=std::numeric_limits<double>::infinity(),result=0;
        for(const auto &a:ntt) {
            const double d=std::abs(std::log2(double(n)/a.first.first))+0.5*std::abs(std::log2(double(batch)/a.first.second));
            if(d<distance){distance=d;result=a.second*double(batch)/a.first.second*
                double(n)/a.first.first*std::log2(double(n))/std::log2(double(a.first.first));}
        }
        // Relative work units only when component data is absent. A full-engine
        // anchor still determines seconds; this value is never called measured.
        return result>0?result:double(n)*batch*std::log2(double(n));
    }
    bool cached_work(const Shape &s,Work &out)const {
        const auto key=s.key();
        auto at=work_cache.find(key);
        if(at==work_cache.end()) {Work w;const bool ok=work(s,query,[&](Word n,Word b){return ntt_cost(n,b);},w,&short_ntt);
            at=work_cache.emplace(key,std::make_pair(ok,std::move(w))).first;}
        out=at->second.second;return at->second.first;
    }
    Shape shape(const Fields &s)const {
        const auto old=sample_shapes.find(&s);if(old!=sample_shapes.end())return old->second;
        Shape x;x.target_bits=unsigned(uint(s,"target_bits"));x.arithmetic_bits=unsigned(uint(s,"arithmetic_bits"));
        x.carrier=unsigned(uint(s,"carrier_exponent"));x.b1=uint(s,"b1");x.b2=uint(s,"b2");x.d=uint(s,"d");
        x.b2_min=optional_uint(s,"b2_min");
        x.fold=uint(s,"fold_resident")!=0;x.frontier=uint(s,"frontier_resident")!=0;x.mersenne=text(s,"modulus_kind")=="mersenne";
        x.giant_chunk=optional_uint(s,"giant_chunk_points");x.chain_min=optional_uint(s,"giant_chain_min",32768);
        x.force_ladder=optional_uint(s,"giant_force_ladder")!=0;
        x.tail_balance=optional_uint(s,"giant_tail_balance")!=0;x.chain_block=optional_uint(s,"giant_chain_block",64);
        x.groot_balanced=sample_groot_layout(s);
        x.groot_subtree=optional_uint(s,"groot_subtree")!=0;
        x.reduce_coop=unsigned(optional_uint(s,"reduce_coop"));x.reduce_threads=unsigned(optional_uint(s,"reduce_threads"));x.reduce_kernel=unsigned(optional_uint(s,"reduce_kernel"));
        x.baby_coop=unsigned(optional_uint(s,"baby_coop"));x.giant_coop=unsigned(optional_uint(s,"giant_coop"));x.seed_coop=unsigned(optional_uint(s,"seed_coop"));
        const auto &c=profile.model_file()?condition:profile.conditions.at(uint(s,"condition"));
        x.batch_bytes=optional_uint(c,"env_s4_batch_mb",64)*1048576;
        x.buffers=optional_uint(c,"env_workspace_reuse_bq")?2:3;
        x.physical=optional_uint(c,"env_s4_workspace_budget")!=0;x.chunk_max=optional_uint(c,"env_s4_chunk_max");
        x.short_batch_tune=optional_uint(c,"env_s4_short_batch_tune")!=0;
        x.short_batch_hash=optional_uint(c,"env_s4_short_batch_hash");
        // Temporary Fields objects can reuse the same stack address. Cache
        // only records owned by this estimator's immutable profile.
        if(profile_samples.count(&s))sample_shapes.emplace(&s,x);return x;
    }
    Word s4_coop_tiles(const Shape &x)const {
        // Include the high division word: W=160/192/224/256 adds a warp tile.
        return x.reduce_coop==32 && !x.mersenne && x.arithmetic_bits>8192?
            ((x.arithmetic_bits+63)/64+1+31)/32:0;
    }
    bool eligible(const Fields &s,const Shape &x,bool allow_unknown=false)const {
        if(optional_uint(s,"b2_min")!=x.b2_min)return false;
        if(optional_uint(s,"baby_coop")!=x.baby_coop || optional_uint(s,"giant_coop")!=x.giant_coop || optional_uint(s,"seed_coop")!=x.seed_coop)return false;
        if(optional_uint(s,"giant_tail_balance")!=Word(x.tail_balance) || optional_uint(s,"giant_chain_block",64)!=x.chain_block)return false;
        if(!measured(s))return false;
        auto at=compatible_rows.find(&s);
        if (at==compatible_rows.end()) at=compatible_rows.emplace(&s,profile.accepts(s,condition,ignore)).first;
        if (!at->second) {
            // Legacy rows with missing point/product evidence can anchor a
            // rough estimate, never an observation or a calibrated fit.
            if (!allow_unknown || !profile.model_file() || !ignore.environment) return false;
            auto known=condition;
            if (!s.count("point_square")) known.erase("env_point_square");
            if (!s.count("resident_products")) known.erase("env_stage2_resident_products");
            if (!profile.accepts(s,known,ignore)) return false;
        }
        const auto a=shape(s);
        if(!a.same_reduce_backend(x) || a.mersenne!=x.mersenne || s4_coop_tiles(a)!=s4_coop_tiles(x))return false;
        if(point_backend_capacity(a.arithmetic_bits,a.baby_coop)!=point_backend_capacity(x.arithmetic_bits,x.baby_coop) ||
           point_backend_capacity(a.arithmetic_bits,a.giant_coop)!=point_backend_capacity(x.arithmetic_bits,x.giant_coop) ||
           point_backend_capacity(a.arithmetic_bits,a.seed_coop)!=point_backend_capacity(x.arithmetic_bits,x.seed_coop))return false;
        if(!ignore.memory && (a.fold!=x.fold || a.frontier!=x.frontier))return false;
        return true;
    }
    RuntimeStatistics runtime_statistics(const Shape &x,bool complete_parameters=false)const {
        auto key=x.key();if(!complete_parameters)key[3]=0;
        if(memoize_costs)if(const auto at=runtime_cache.find(key);at!=runtime_cache.end())return at->second;
        RuntimeStatistics out;
        double m2=0;
        for(const auto sample:runtime_samples) {const auto &s=*sample;
            const auto a=shape(s);auto left=a.key(),right=x.key();if(!complete_parameters)left[3]=right[3]=0;
            if(left!=right)continue;
            const auto n=uint(s,"repeats");const double delta=real(s,"mean_seconds")-out.seconds;
            const double sd=real(s,"stddev_seconds");
            out.point_check_seconds+=(optional_real(s,"point_check_seconds")-out.point_check_seconds)*double(n)/double(out.count+n);
            m2+=double(n-1)*sd*sd+delta*delta*double(out.count)*double(n)/double(out.count+n);
            out.seconds+=delta*double(n)/double(out.count+n);out.count+=n;
            out.preferred_order=std::max(out.preferred_order,optional_uint(s,"preferred_order"));
        }
        out.stddev=out.count>1?std::sqrt(std::max(0.,m2/double(out.count-1))):0;
        if(memoize_costs)runtime_cache.emplace(key,out);return out;
    }
    bool fitted(const Shape &x,const Work &target,double &seconds,double &error,const Fields *omit=nullptr)const {
        // eligible() selects a separate timing population for each actual
        // point policy, so its fitted coefficients must use the same identity.
        const std::array<Word,21> key={x.target_bits,x.arithmetic_bits,Word(x.mersenne),Word(bool(x.carrier)),
            Word(x.physical),x.batch_bytes,x.buffers,x.chunk_max,Word(x.fold),Word(x.frontier),
            x.short_batch_hash,Word(x.short_batch_tune),Word(x.tail_balance),x.chain_block,
            Word(reinterpret_cast<std::uintptr_t>(omit)),x.baby_coop,x.giant_coop,x.seed_coop,x.reduce_coop,x.reduce_threads,x.reduce_kernel};
        auto encode=[](const Work &w) {
            double ntt=0,reduce=0;
            for(unsigned ph=0;ph<RequestPhaseCount;++ph){ntt+=w.ntt[ph];reduce+=w.reduce[ph];}
            return B2Features{1.,ntt,reduce,w.baby+w.giant+w.accum};
        };
        auto dot=[](const B2Features &a,const B2Features &b){double s=0;for(unsigned j=0;j<4;++j)s+=a[j]*b[j];return s;};
        auto at=fit_cache.find(key);
        if(at==fit_cache.end()) {
            Fit fit;fit.low=UINT64_MAX;
            std::vector<B2Features> features;std::vector<double> times;
            std::set<Word> ds,bounds;
            for(const auto &s:profile.samples)if(&s!=omit && eligible(s,x)) {
                const auto a=shape(s);
                if(a.target_bits!=x.target_bits || a.arithmetic_bits!=x.arithmetic_bits ||
                   a.physical!=x.physical || a.batch_bytes!=x.batch_bytes || a.buffers!=x.buffers ||
                   a.chunk_max!=x.chunk_max || a.fold!=x.fold || a.frontier!=x.frontier ||
                   a.short_batch_hash!=x.short_batch_hash ||
                   a.short_batch_tune!=x.short_batch_tune || d_catalog::degree(a.d)<512)continue;
                Work w;if(!cached_work(a,w) || !w.exact_topology)continue;
                features.push_back(encode(w));times.push_back(real(s,"mean_seconds"));
                ds.insert(a.d);bounds.insert(a.b2);fit.low=std::min(fit.low,w.p);fit.high=std::max(fit.high,w.p);
            }
            // Qualification is unchanged: independent leave-one-out errors,
            // six curves, three D, two B2; never substitute training residuals.
            if(features.size()>=6 && features.size()<=128 && ds.size()>=3 && bounds.size()>=2) {
                bool ok=true;B2Features coefficients{};
                for(size_t i=0;i<features.size();++i) {
                    if(!fit_route_cost(features,times,i,4,coefficients)){ok=false;break;}
                    fit.error=std::max(fit.error,std::abs(dot(features[i],coefficients)-times[i])/times[i]);
                }
                const double limit=optional_real(profile.metadata,"error_limit",.08);
                if(ok && limit>0 && limit<=1 && fit.error<=limit &&
                   fit_route_cost(features,times,features.size(),4,fit.coefficients))fit.valid=true;
            }
            at=fit_cache.emplace(key,fit).first;
        }
        const auto &fit=at->second;
        if(!fit.valid || target.p<fit.low/2 || target.p>2*fit.high)return false;
        error=fit.error;seconds=dot(encode(target),fit.coefficients);
        return seconds>0 && std::isfinite(seconds);
    }
    double scaled(const Fields &a,const Shape &x,const Work &w)const {
        auto before=shape(a);
        if(before.short_batch_hash!=x.short_batch_hash)before.short_batch_tune=false;
        Work old;if(!cached_work(before,old))return 0;
        auto ratio=[](double x,double y){return y>0?x/y:1.;};
        auto phase=[&](const char *key,double scale){return optional_real(a,key)*scale;};
        double seconds=phase("phase_shape_seconds",1)+phase("phase_setup_seconds",ratio(double(x.arithmetic_bits),uint(a,"arithmetic_bits")))+
            phase("phase_baby_seconds",ratio(w.baby,old.baby))+phase("phase_accum_seconds",ratio(w.accum,old.accum))+
            phase("phase_finalize_seconds",1)+phase("phase_main_setup_seconds",1);
        auto poly_ratio=[&](unsigned ph) {
            // Separate operation/transfer features; sparse anchors cannot identify
            // every coefficient. Use an explicitly estimated positive mixture.
            // Sparse launch-bound probes do not identify the large-transform
            // arithmetic rate. Do not scale their fixed launch latency with
            // coefficient work; use an explicit conservative model instead.
            return .55*ratio(w.ntt[ph],old.ntt[ph])+.40*ratio(w.reduce[ph],old.reduce[ph])+
                .03*ratio(w.transfer[ph],old.transfer[ph])+.02*ratio(w.calls[ph],old.calls[ph]);
        };
        seconds+=phase("phase_ftree_seconds",poly_ratio(RequestFtree))+
            phase("phase_inverse_setup_seconds",poly_ratio(RequestInverse))+
            phase("phase_descent_seconds",poly_ratio(RequestDescent));
        const double giant=optional_real(a,"giant_seconds"),trees=optional_real(a,"gtrees_seconds"),fold=optional_real(a,"fold_seconds");
        const double nested=giant+trees+fold;
        const double loop_scale=nested>0?(giant*ratio(w.giant,old.giant)+trees*poly_ratio(RequestGtrees)+fold*poly_ratio(RequestFold))/nested:
            poly_ratio(RequestGtrees);
        seconds+=phase("phase_giant_loop_seconds",loop_scale);
        if(!(seconds>0)) {
            double before=old.baby+old.giant+old.accum,after=w.baby+w.giant+w.accum;
            for(unsigned ph=0;ph<RequestPhaseCount;++ph){before+=old.ntt[ph]+old.reduce[ph];after+=w.ntt[ph]+w.reduce[ph];}
            seconds=real(a,"mean_seconds")*ratio(after,before);
        }
        return seconds;
    }
    bool predict(const Shape &x,Estimate &out,const Fields *omit=nullptr)const {
        out=Estimate{};Work w;if(!cached_work(x,w))return false;
        double nearest=std::numeric_limits<double>::infinity();
        for(const auto &s:profile.samples)if(&s!=omit && eligible(s,x)) {
            const auto a=shape(s);const double distance=2*std::abs(std::log2(double(x.arithmetic_bits)/a.arithmetic_bits))+
                std::abs(std::log2(double(w.p)/d_catalog::degree(a.d)))+
                .25*std::abs(std::log2(double(x.b2)/a.b2));
            ++out.anchors;
            if(distance<nearest) {nearest=distance;out.anchor=&s;}
        }
        if(!out.anchor && profile.model_file() && ignore.environment) {
            for(const auto& row:profile.samples) if(&row!=omit && eligible(row,x,true)) {
                const auto a=shape(row);
                const double distance=2*std::abs(std::log2(double(x.arithmetic_bits)/a.arithmetic_bits))+
                    std::abs(std::log2(double(w.p)/d_catalog::degree(a.d)))+
                    .25*std::abs(std::log2(double(x.b2)/a.b2));
                ++out.anchors;
                if(distance<nearest){nearest=distance;out.anchor=&row;}
            }
        }
        if(!out.anchor)return false;
        const auto &a=*out.anchor;const auto sh=shape(a);
        out.exact=!runtime_observation(a) && uint(a,"repeats")>=minimum_repeats && x.target_bits==sh.target_bits && x.arithmetic_bits==sh.arithmetic_bits && x.d==sh.d &&
            x.b2==sh.b2 && x.batch_bytes==sh.batch_bytes && x.buffers==sh.buffers &&
            x.physical==sh.physical && x.chunk_max==sh.chunk_max && x.giant_chunk==sh.giant_chunk &&
            x.chain_min==sh.chain_min && x.force_ladder==sh.force_ladder && x.groot_balanced==sh.groot_balanced && x.groot_subtree==sh.groot_subtree && x.tail_balance==sh.tail_balance && x.chain_block==sh.chain_block &&
            x.fold==sh.fold && x.frontier==sh.frontier &&
            x.short_batch_tune==sh.short_batch_tune && x.short_batch_hash==sh.short_batch_hash &&
            profile.accepts(a,condition,Ignore::parse(""));
        out.seconds=out.exact?real(a,"mean_seconds"):scaled(a,x,w);
        double fit_error=0,fit_seconds=0;bool fit=false;
        if(!out.exact && fitted(x,w,fit_seconds,fit_error,omit)) {
            fit=true;out.seconds=fit_seconds;out.model="portable_nonnegative_v1";
        }
        if(!out.exact) {
            std::vector<const Fields*> same;
            for(const auto &s:profile.samples)if(&s!=omit && eligible(s,x)) {
                const auto sh=shape(s);
                if(sh.target_bits==x.target_bits && sh.arithmetic_bits==x.arithmetic_bits && sh.d==x.d &&
                   sh.batch_bytes==x.batch_bytes && sh.buffers==x.buffers && sh.chunk_max==x.chunk_max &&
                   sh.physical==x.physical && sh.giant_chunk==x.giant_chunk && sh.chain_min==x.chain_min &&
                   sh.force_ladder==x.force_ladder && sh.groot_balanced==x.groot_balanced && sh.groot_subtree==x.groot_subtree && sh.tail_balance==x.tail_balance && sh.chain_block==x.chain_block && sh.fold==x.fold && sh.frontier==x.frontier &&
                   sh.short_batch_tune==x.short_batch_tune && sh.short_batch_hash==x.short_batch_hash)same.push_back(&s);
            }
            std::sort(same.begin(),same.end(),[](const Fields *a,const Fields *b){return uint(*a,"b2")<uint(*b,"b2");});
            const Fields *lo=nullptr,*hi=nullptr;
            for(auto s:same){if(uint(*s,"b2")<=x.b2)lo=s;if(uint(*s,"b2")>=x.b2 && !hi)hi=s;}
            // Interpolate only inside observed B2 points on this actual arithmetic
            // and tree shape. Outside, retain the route/component extrapolation.
            if(lo && hi && lo!=hi && uint(*hi,"b2")>uint(*lo,"b2")) {
                const double f=double(x.b2-uint(*lo,"b2"))/double(uint(*hi,"b2")-uint(*lo,"b2"));
                out.seconds=real(*lo,"mean_seconds")+(real(*hi,"mean_seconds")-real(*lo,"mean_seconds"))*f;
                out.model="same_shape_b2_interpolation_v1";
                out.stddev=std::max(real(*lo,"stddev_seconds"),real(*hi,"stddev_seconds"));
            }
        }
        out.stddev=std::max(out.stddev,real(a,"stddev_seconds")*out.seconds/real(a,"mean_seconds"));
        out.validated=out.exact && optional_uint(a,"validation_count")>0;
        out.relative_error=fit?fit_error:out.validated?optional_real(a,"validation_max_relative_error"):.25;
        out.extrapolated=nearest>0 || !w.exact_topology;
        if(!out.exact && !fit)out.relative_error=std::max(out.relative_error,.08+.05*nearest);
        out.rank=out.seconds*(1+out.relative_error)+2*out.stddev;
        return out.seconds>0 && std::isfinite(out.rank);
    }
    // Production D replacement requires measurements at this width/B2/path.
    // B1 is deliberately absent: it is not a tune eligibility dimension.
    const Fields *observed(const Shape &x,const Fields *omit=nullptr)const {
        const Fields *best=nullptr;
        for(const auto &s:profile.samples)if(&s!=omit && eligible(s,x)) {
            // A single production curve calibrates a width region. It does not
            // establish an exact paired benchmark with zero dispersion.
            if(runtime_observation(s) || uint(s,"repeats")<minimum_repeats)continue;
            const auto a=shape(s);
            if(a.target_bits!=x.target_bits || a.arithmetic_bits!=x.arithmetic_bits || a.carrier!=x.carrier || a.d!=x.d ||
               a.b2!=x.b2 || a.batch_bytes!=x.batch_bytes || a.physical!=x.physical ||
               a.buffers!=x.buffers || a.chunk_max!=x.chunk_max || a.giant_chunk!=x.giant_chunk ||
               a.force_ladder!=x.force_ladder || a.chain_min!=x.chain_min || a.groot_balanced!=x.groot_balanced || a.groot_subtree!=x.groot_subtree || a.tail_balance!=x.tail_balance || a.chain_block!=x.chain_block ||
               a.fold!=x.fold || a.frontier!=x.frontier || a.short_batch_tune!=x.short_batch_tune ||
               a.short_batch_hash!=x.short_batch_hash)continue;
            if(!best || real(s,"mean_seconds")<real(*best,"mean_seconds"))best=&s;
        }
        return best;
    }
};
} } }
