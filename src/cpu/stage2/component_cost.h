#pragma once

#include "gwpoly.h"
#include "giant_range.h"
#include <cmath>
#include <string_view>

namespace ecm_gwpoly {
namespace component_cost {

// Interpolate inside a sampled range. Beyond it, scale by the operand length
// and approximate FFT work. An unsampled variant has no price.
inline double poly(const ecm_gw_stage2_costs& costs,uint64_t size,
                   double ecm_gw_cost_sample::*member,bool circular=false) {
    if(!size)return 0;
    const ecm_gw_cost_sample* previous=nullptr;
    const auto length=[&](const auto& sample){return circular?sample.circular_length:sample.degree;};
    for(uint32_t i=0;i<costs.samples;++i){
        const auto& sample=costs.poly[i];
        if(!(sample.*member>0))continue;
        const auto width=length(sample);
        if(width>=size){
            if(!previous)return sample.*member;
            const auto weight=std::log(double(size)/length(*previous))/std::log(double(width)/length(*previous));
            return previous->*member*std::pow((sample.*member)/(previous->*member),weight);
        }
        previous=&sample;
    }
    if(!previous)return 0;
    const auto width=double(length(*previous));
    return previous->*member*(size/width)*std::log2(double(size)+1)/std::log2(width+1);
}

// Large bench samples are absolute prices, in seconds. Only price the
// measured operation at its exact shape. Keep the small-probe curve intact
// on either side, especially across a GWNUM pass or threading transition.
struct Matrix {
    const std::vector<ecm_pm::Sample>* rows=nullptr;
    uint64_t bits=0,fft=0;
    bool native=false;
    std::string_view layout,isa;
    unsigned* hits=nullptr;

    const ecm_pm::Sample* find(ecm_pm::Kind kind,uint64_t size,uint64_t source)const {
        if(!rows || size<1024)return nullptr;
        for(const auto& row:*rows){
            const auto& s=row.shape;
            if(s.kind==kind && s.size==size && s.source==source && bool(s.mersenne)==native &&
               s.bits==bits && row.fft_length==fft && s.layout==layout && s.isa==isa){
                if(hits)++*hits;
                return &row;
            }
        }
        return nullptr;
    }
};

inline double tree(const ecm_gw_stage2_costs& costs,uint64_t size,uint64_t fft,unsigned threads,
                   bool projective=false,bool descent=false,const Matrix& matrix={}) {
    double estimate=0;
    const auto parallel=std::clamp(costs.serial_mul/costs.stream_mul,1.,double(threads));
    for(uint64_t width=1;width<size;width*=2){
        const auto pairs=size/(2*width), remainder=size%(2*width);
        const auto jobs=pairs+(remainder>width);
        const auto leaf=width==1;
        // Small nodes use independent GWNUM contexts when there are enough
        // jobs. The measured larger shapes already include line workers.
        const auto lanes=width>=32?1.:std::min<double>(parallel,
            fft>=12288?std::max<uint64_t>(1,jobs/(fft>=1048576?1:4)):(jobs>=128?threads:1));
        if(leaf) {
            estimate+=jobs*(descent?2.:projective?3.:1.5)*costs.serial_mul/lanes;
        }else{
            const auto kind=descent?&ecm_gw_cost_sample::truncated:&ecm_gw_cost_sample::tree;
            const auto sample=matrix.find(descent?ecm_pm::low:ecm_pm::monic,width,width);
            // Unbalanced merges and paired descent products cannot replay
            // a balanced monic (or single low-product) kernel.
            const double base=sample?sample->baseline:poly(costs,width,kind);
            const double shape=sample && !descent && !projective?sample->seconds:base;
            const double tail=remainder>width?double(remainder)/(2*width):0;
            estimate+=(pairs*shape+tail*base)*(descent?2.:projective?1.18:1.)/lanes;
        }
    }
    return estimate;
}

inline double gw(const ecm_gw_stage2_costs& costs,uint64_t lower,uint64_t upper,
                 const TuneCandidate& plan,unsigned threads,uint64_t memory_mib,const Matrix& matrix={}) {
    const auto d=plan.d,p=plan.poly_size,fft=plan.fft_length;
    const auto giants=giant_range(lower,(upper+d/2)/d,d,p).size();
    const auto full=giants/p, tail=giants%p;
    const bool compact=plan.f_tree_splits==compact_tree || plan.f_tree_splits==compact_full_tree;
    const bool projective=fft>=1048576 && plan.fft_exponent && plan.f_tree_splits!=compact_tree &&
                          plan.planned_mib<memory_mib;
    const auto f_tree=tree(costs,p,fft,threads,false,false,matrix);
    const auto g_tree=[&](uint64_t count){return tree(costs,count,fft,threads,projective,false,matrix);};
    const auto low=[&](uint64_t size,bool exact=false){
        if(auto sample=matrix.find(ecm_pm::low,size,size))return exact?sample->seconds:sample->baseline;
        return poly(costs,size,&ecm_gw_cost_sample::truncated);
    };
    double reciprocal=0;
    for(uint64_t known=1;known<p;known*=2)reciprocal+=low(known)+low(std::min(known,p-known));
    const auto fold=[&](uint64_t count){
        if(!count)return 0.;
        const auto sample=matrix.find(ecm_pm::fold,p,p);
        const bool replay=count==p && !projective && threads>1 && fft<15360;
        const auto full=sample?(replay?sample->seconds:sample->baseline):poly(costs,p,&ecm_gw_cost_sample::fold);
        return full*(.5+.5*double(count)/p);
    };
    const auto folded=full?double(full-1)*fold(p)+fold(tail):0.;
    const auto batches=full+uint64_t(tail!=0);
    const auto inversions=projective?0.:(plan.f_tree_splits==compact_tree?2.:1.)*batches;
    const double baby=8.*p*costs.stream_mul+costs.inverse;
    const double giant=((projective?4.5:8.5)*giants)*costs.stream_mul+
        10.*std::log2(double(d)+1)*batches*costs.serial_mul+inversions*costs.inverse;
    const auto rebuild=compact?f_tree:plan.f_tree_splits?f_tree*.85:0.;
    return costs.setup+baby+f_tree+reciprocal+giant+full*g_tree(p)+g_tree(tail)+folded+
           p*costs.stream_mul+low(p,true)+tree(costs,p,fft,threads,false,true,matrix)+rebuild+costs.gcd;
}

// For each odd prime in the squarefree EDS wheel, the home decomposition
// contributes the prime factors of (prime-1), sorted as in build_home.
inline std::vector<uint64_t> home_factors(uint64_t d) {
    std::vector<uint64_t> factors;
    const auto append=[&](uint64_t value){
        for(uint64_t p=2;p<=value/p;++p)
            for(;value%p==0;value/=p)factors.push_back(p);
        if(value>1)factors.push_back(value);
    };
    auto odd=d/2;
    for(uint64_t p=3;p<=odd/p;p+=2){
        if(odd%p==0){append(p-1);odd/=p;}
    }
    if(odd>1)append(odd-1);
    std::sort(factors.rbegin(),factors.rend());
    return factors;
}

// On the GWNUM path prog_chains makes four coarse progressions with 48
// chains at most, then fills all chain interiors in lock step. Price one
// inverse on the critical path per wave even when helpers invert separately.
struct EdsProgressionCost {
    const ecm_gw_stage2_costs& prices;
    unsigned threads;

    // run_ranges partitions whole chunks. A small vector is serial even
    // on a large team. Do not price it at the full streaming throughput.
    double vector_price(uint64_t count,uint64_t chunk=256)const {
        const auto helpers=std::min<uint64_t>(threads,count/chunk);
        return helpers<2?prices.serial_mul:std::min(prices.serial_mul,prices.stream_mul*threads/helpers);
    }

    double prefix(uint64_t count)const {
        const auto groups=std::min<uint64_t>(threads,count/512);
        if(groups<3)return count*prices.serial_mul;
        return 2.*count*vector_price(count,512)+groups*prices.serial_mul;
    }

    double operator()(uint64_t length,uint64_t inverse_count,double seed)const {
        if(!length)return 0.;
        if(length<8)
            return length*seed+(inverse_count?3.*(inverse_count-1)*prices.serial_mul+prices.inverse:0.);
        if(length<64){
            const auto terms=length-4;
            // Projective update (7 or 8 products), normalize (1), batch
            // inverse prefix/suffix (3). The first/final update omits work.
            return 4.*seed+(12.*terms-7.+3.*inverse_count)*prices.serial_mul+
                (1.+(inverse_count!=0))*prices.inverse;
        }
        const auto span=std::max<uint64_t>(16,(length+47)/48);
        const auto chains=(length+span-1)/span;
        const auto last=length-(chains-1)*span;
        const auto seed_terms=4*(chains-1)+std::min<uint64_t>(4,last);
        const auto interior=length-seed_terms;
        double start=0;
        const auto common=std::min<uint64_t>(4,last);
        start+=common*(*this)(chains,0,seed);
        if(common<4)start+=(4-common)*(*this)(chains-1,0,seed);
        const auto helpers=std::min<uint64_t>(threads,chains/4);
        const auto rate=length>=384 && helpers>=2
            ?std::min(prices.serial_mul,prices.stream_mul*threads/helpers):prices.serial_mul;
        const auto waves=(span-1)/4;
        const auto terminal=std::min(inverse_count,seed_terms);
        return start+(8.*interior+3.*terminal)*rate+(waves+(terminal!=0))*prices.inverse;
    }
};

inline double eds(const ecm_gw_stage2_costs& costs,uint64_t lower,uint64_t upper,
                  uint64_t d,uint64_t phi,uint64_t length,unsigned lanes,bool cache,unsigned threads,const Matrix& matrix={}) {
    const auto middle=[&](uint64_t l,bool reuse){
        return poly(costs,l,reuse?&ecm_gw_cost_sample::circular_prepared:&ecm_gw_cost_sample::circular,true);
    };
    const auto range=eds_shift_range(lower,upper,d,phi);
    const auto shifts=range.size();
    const auto block=length-phi+1,full=shifts/block,tail=shifts%block;
    const auto prepared=cache && full>=2?matrix.find(ecm_pm::prepared,length,phi):nullptr;
    const auto raw=full && !(cache && full>=2)?matrix.find(ecm_pm::raw,length,phi):nullptr;
    const auto reused=prepared?prepared->seconds:cache && full>=2?middle(length,true):0.;
    const auto prepare=prepared?prepared->prepare:reused?poly(costs,length,&ecm_gw_cost_sample::prepare,true):0.;
    // Without a prepared measurement, price complete blocks at their raw
    // cost so a missing sample cannot exclude an admitted execution plan.
    const auto full_price=full?(prepare?reused:raw?raw->seconds:middle(length,false)):0.;

    const EdsProgressionCost progression{costs,threads};
    // Each binary seed level can reuse part of the preceding window. The
    // exact prefix overlap depends on the indices, so weight by index depth.
    const auto seed=[&](double index){return 18.*std::log2(index+1.)*costs.serial_mul;};
    // get_coef caches each distinct stride. A new stride evaluates
    // psi_s, psi_2s and psi_3s, then inverts and scales once.
    std::vector<uint64_t> strides;
    const auto progression_cost=[&](uint64_t count,uint64_t inverses,double depth) {
        if(count>=8) {
            strides.push_back(d);
            if(count>=64) {
                const auto span=std::max<uint64_t>(16,(count+47)/48);
                if((count+span-1)/span>=8)strides.push_back(span*d);
            }
        }
        return progression(count,inverses,depth);
    };
    const auto home_start=[](uint64_t count){return 1-static_cast<int64_t>((count+1)/2);};
    double home=progression_cost(phi-1,phi-1,seed(double(d)*phi))+progression.prefix(phi);
    uint64_t n=1;
    for(const auto f:home_factors(d)){
        const bool first_level=n==1;
        const auto next=n*f;
        const auto reflected=next+1+(next%2==0);
        const auto last=std::max(home_start(next)+static_cast<int64_t>(next)-1,-1-home_start(next));
        const auto centered=static_cast<uint64_t>(std::max<int64_t>(0,last-home_start(n)-static_cast<int64_t>(n)+1));
        const auto seed_price=seed(double(d)*next);
        const auto shift_cost=[&](uint64_t count){
            if(!count)return 0.;
            if(first_level)return progression_cost(count,0,seed_price);
            const auto kernel=n+count-1;
            const auto sequences=n%2
                ?progression_cost(kernel,kernel,seed_price)+progression_cost(kernel,0,seed_price)
                :progression_cost(kernel+n,kernel,seed_price);
            const auto products=kernel*progression.vector_price(kernel)+n*progression.vector_price(n)+
                (n%2?2.:1.)*count*progression.vector_price(count)+progression.prefix(count);
            return sequences+middle(kernel,false)+products;
        };
        home+=(f/2)*shift_cost(reflected)+(f%2)*shift_cost(first_level?next:centered);
        // Fixed source scaling and reflected products are shared at each level.
        if(!first_level)home+=seed(double(d)*n)+costs.inverse+3.*n*costs.stream_mul;
        home+=(double(next)*(f/2)+double(next/2))*costs.stream_mul;
        n=next;
    }

    // The first requested giant can be negative. Mirror the floor
    // division and the left boundary of the home window in eds_total_cost.
    const auto offset=range.zmax+d/2;
    const auto first=std::max(home_start(phi),lower>=offset?int64_t((lower-offset)/d)
                                                         :-int64_t((offset-lower+d-1)/d));
    const auto last=int64_t(std::min(range.last,phi/2));
    if(last>first){
        const auto count=uint64_t(last-first+1);
        home+=(count-1)*progression.vector_price(count);
    }
    double final_arithmetic=0;
    if(shifts){
        // Kernel terms after the first block reuse the final phi-1 entries.
        // Kernel entries and output products have different dispatch
        // thresholds. A partial block can lose helpers independently.
        final_arithmetic=(shifts+4.*phi)*costs.stream_mul+
            full*block*progression.vector_price(block)+tail*progression.vector_price(tail);
        const auto initial=std::min(shifts,block)+2*phi-1;
        if(lanes){
            const auto row=4*lanes;
            const auto skip=eds_table_skip(phi,lanes,range.first==phi/2+1);
            const auto terms=shifts+2*phi-1-skip;
            // The portable plan has no live byte count. Price recovery
            // conservatively even when the original rows may fit.
            if(skip){
                const auto copied=eds_table_copies(phi,skip,cache);
                if(copied)home+=progression.prefix(phi/2)+progression.prefix(phi-phi/2+1)-progression.prefix(phi);
                const auto recovered=phi-1-copied;
                const auto workers=std::max<uint64_t>(1,std::min<uint64_t>(threads,recovered/eds_table_batch));
                final_arithmetic+=4.*recovered*progression.vector_price(recovered,eds_table_batch)
                    +std::ceil(double(recovered)/(eds_table_batch*workers))*costs.inverse;
            }else{
                final_arithmetic+=progression_cost(row,0,seed(std::max<double>(lower,double(d)*phi)));
            }
            strides.push_back(lanes*d);
            final_arithmetic+=(5.*std::max(0.,double(terms)-row)+3.*terms)*progression.vector_price(lanes,16);
            final_arithmetic+=double((terms+row-1)/row)*costs.inverse;
        }else{
            const auto depth=seed(std::max<double>(lower,double(d)*phi));
            final_arithmetic+=progression_cost(initial,initial,depth);
            const auto remaining=full?full-1:0;
            const auto far_depth=seed(double(upper));
            if(remaining)final_arithmetic+=remaining*progression_cost(block,block,far_depth);
            if(full && tail)final_arithmetic+=progression_cost(tail,tail,far_depth);
        }
    }
    std::sort(strides.begin(),strides.end());
    const auto distinct=std::unique(strides.begin(),strides.end());
    for(auto it=strides.begin();it!=distinct;++it)
        home+=3.*seed(double(*it))+costs.inverse+3.*costs.serial_mul;

    // The final partial kernel uses the shortest supported circular
    // transform. Estimate from its minimum length before radix rounding.
    double tail_price=0;
    if(tail && cache && reuse_source_rows(phi,shifts,length,lanes))tail_price=full_price;
    else if(tail){
        const auto tail_length=phi+tail-1;
        const auto small=poly(costs,tail_length,&ecm_gw_cost_sample::circular_tail,true);
        const auto tail_raw=middle(tail_length,false);
        const auto weight=std::clamp((double(tail)/tail_length-.25)/.75,0.,1.);
        tail_price=small+(tail_raw-small)*weight;
    }
    return costs.setup+home+final_arithmetic+prepare+full*full_price+tail_price+costs.gcd;
}

}
}
