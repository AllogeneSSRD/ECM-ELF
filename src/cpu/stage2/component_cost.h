#pragma once

#include "gwpoly.h"
#include "giant_range.h"
#include <cmath>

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

inline double tree(const ecm_gw_stage2_costs& costs,uint64_t size,uint64_t fft,unsigned threads,
                   bool projective=false,bool descent=false) {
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
            const double shape=poly(costs,width,kind);
            const double tail=remainder>width?double(remainder)/(2*width):0;
            estimate+=(pairs+tail)*shape*(descent?2.:projective?1.18:1.)/lanes;
        }
    }
    return estimate;
}

inline double gw(const ecm_gw_stage2_costs& costs,uint64_t lower,uint64_t upper,
                 const TuneCandidate& plan,unsigned threads,uint64_t memory_mib) {
    const auto d=plan.d,p=plan.poly_size,fft=plan.fft_length;
    const auto giants=giant_range(lower,(upper+d/2)/d,d,p).size();
    const auto full=giants/p, tail=giants%p;
    const bool compact=plan.f_tree_splits==compact_tree || plan.f_tree_splits==compact_full_tree;
    const bool projective=fft>=1048576 && plan.fft_exponent && plan.f_tree_splits!=compact_tree &&
                          plan.planned_mib<memory_mib;
    const auto f_tree=tree(costs,p,fft,threads);
    const auto g_tree=[&](uint64_t count){return tree(costs,count,fft,threads,projective);};
    const auto low=[&](uint64_t size){return poly(costs,size,&ecm_gw_cost_sample::truncated);};
    double reciprocal=0;
    for(uint64_t known=1;known<p;known*=2)reciprocal+=low(known)+low(std::min(known,p-known));
    const auto fold=[&](uint64_t count){
        if(!count)return 0.;
        const auto full=poly(costs,p,&ecm_gw_cost_sample::fold);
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
           p*costs.stream_mul+low(p)+tree(costs,p,fft,threads,false,true)+rebuild+costs.gcd;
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
                  uint64_t d,uint64_t phi,uint64_t length,unsigned lanes,bool cache,unsigned threads) {
    const auto middle=[&](uint64_t l,bool reuse){
        return poly(costs,l,reuse?&ecm_gw_cost_sample::circular_prepared:&ecm_gw_cost_sample::circular,true);
    };
    const auto shifts=eds_shift_range(lower,upper,d,phi).size();
    const auto block=length-phi+1,full=shifts/block,tail=shifts%block;
    const auto reused=cache && full>=2?middle(length,true):0.;
    const auto prepare=reused?poly(costs,length,&ecm_gw_cost_sample::prepare,true):0.;
    // Without a prepared measurement, price complete blocks at their raw
    // cost so a missing sample cannot exclude an admitted execution plan.
    const auto full_price=full?(prepare?reused:middle(length,false)):0.;

    const EdsProgressionCost progression{costs,threads};
    // Each binary seed level can reuse part of the preceding window. The
    // exact prefix overlap depends on the indices, so weight by index depth.
    const auto seed=[&](double index){return 18.*std::log2(index+1.)*costs.serial_mul;};
    const auto home_start=[](uint64_t count){return 1-static_cast<int64_t>((count+1)/2);};
    double home=progression(phi-1,phi-1,seed(double(d)*phi))+double(phi)*costs.serial_mul;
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
            if(first_level)return progression(count,0,seed_price);
            const auto kernel=n+count-1;
            const auto sequences=n%2
                ?progression(kernel,kernel,seed_price)+progression(kernel,0,seed_price)
                :progression(kernel+n,kernel,seed_price);
            const auto products=(double(kernel)+3.*count)*costs.stream_mul;
            return sequences+middle(kernel,false)+products;
        };
        home+=(f/2)*shift_cost(reflected)+(f%2)*shift_cost(first_level?next:centered);
        // Fixed source scaling and reflected products are shared at each level.
        if(!first_level)home+=seed(double(d)*n)+costs.inverse+3.*n*costs.stream_mul;
        home+=(double(next)*(f/2)+double(next/2))*costs.stream_mul;
        n=next;
    }

    double final_arithmetic=0;
    if(shifts){
        // Kernel terms after the first block reuse the final phi-1 entries.
        final_arithmetic=(2.*shifts+4.*phi)*costs.stream_mul;
        const auto initial=std::min(shifts,block)+2*phi-1;
        if(lanes){
            const auto row=4*lanes;
            const auto terms=shifts+2*phi-1;
            const auto depth=seed(std::max<double>(lower,double(d)*phi));
            // start() fills four rows with one progression and gets one
            // stride coefficient pair for the whole interleaved stream.
            final_arithmetic+=progression(row,0,depth)+3.*depth+costs.inverse;
            final_arithmetic+=(5.*std::max(0.,double(terms)-row)+3.*terms)*costs.stream_mul;
            final_arithmetic+=double((terms+row-1)/row)*costs.inverse;
        }else{
            const auto depth=seed(std::max<double>(lower,double(d)*phi));
            final_arithmetic+=progression(initial,initial,depth);
            const auto remaining=full?full-1:0;
            const auto far_depth=seed(double(upper));
            if(remaining)final_arithmetic+=remaining*progression(block,block,far_depth);
            if(full && tail)final_arithmetic+=progression(tail,tail,far_depth);
        }
    }
    // A tail processes fewer outputs. When the whole linear product fits,
    // polymult also uses a shorter transform inside the admitted workspace.
    double tail_price=0;
    if(tail){
        const auto tail_length=std::min(length,2*phi+tail-2);
        const auto small=poly(costs,tail_length,&ecm_gw_cost_sample::circular_tail,true);
        const auto raw=middle(tail_length,false);
        const auto weight=std::clamp((double(tail)/block-.25)/.75,0.,1.);
        tail_price=small+(raw-small)*weight;
    }
    return costs.setup+home+final_arithmetic+prepare+full*full_price+tail_price+costs.gcd;
}

}
}
