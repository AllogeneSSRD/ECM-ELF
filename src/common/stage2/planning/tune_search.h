#pragma once
#include "d_catalog.h"
#include "d_search.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

namespace ecm_stage2 { namespace tune { namespace portable {
constexpr Word default_b2_max=2600000000000ull;
struct Grid {std::vector<unsigned> widths;std::vector<Word> ds,b2s;unsigned repeats=2,basins=2;};
inline std::vector<size_t> neighbors(size_t center,size_t count) {
    if(center>=count)throw std::runtime_error("invalid tune neighborhood");
    std::vector<size_t> result;
    for(size_t i=center?center-1:0;i<=std::min(center+1,count-1);++i)result.push_back(i);
    return result;
}
// Discrete descent: measure the starting cell and its immediate neighbors.
// Move only on a significant measured improvement, then expose one new neighbor.
// Invalid candidates close the local direction; budget deferrals are unfinished.
struct LocalSearch {
    struct Timing {double seconds=0,stddev=0;};
    size_t center,count;std::map<size_t,Timing> tested;std::set<size_t> rejected,deferred;
    explicit LocalSearch(size_t start,size_t size):center(start),count(size) {
        if(start>=size)throw std::runtime_error("invalid local search start");
    }
    static bool improves(Timing a,Timing b) {
        return d_search_improves(a.seconds,a.stddev,b.seconds,b.stddev);
    }
    size_t next() {
        if(!tested.count(center) && !rejected.count(center) && !deferred.count(center))return center;
        for(;;) {
            const auto adjacent=neighbors(center,count);
            for(auto i:adjacent)if(!tested.count(i) && !rejected.count(i) && !deferred.count(i))return i;
            if(!tested.count(center))return count;
            auto winner=center;
            for(auto i:adjacent)if(tested.count(i) && improves(tested.at(i),tested.at(winner)))winner=i;
            if(winner==center)return count;
            center=winner;
        }
    }
    bool complete() {return next()==count && deferred.empty();}
};
inline Grid grid(unsigned level,Word upper=default_b2_max) {
    if(level<1 || level>10 || upper<2 || upper>Word(INT64_MAX)-8192)
        throw std::runtime_error("invalid portable tune grid");
    const unsigned widths[]={3,4,5,5,5,8,8,10,15,15};
    const unsigned steps[]={4096,3072,2048,2048,2048,1536,1536,1024,1024,1024};
    const unsigned basins[]={2,2,3,3,3,4,4,5,6,6};
    const unsigned bounds[]={3,3,4,4,6,6,6,8,8,8};
    const unsigned ratios[]={10,10,10,10,5,5,5,5,5,5};
    const unsigned repeats[]={2,2,2,2,3,3,3,3,5,5};
    const auto i=level-1;Grid out;out.widths.push_back(512);out.repeats=repeats[i];
    out.basins=basins[i];
    for(unsigned n=1;n<=widths[i];++n)out.widths.push_back(n*steps[i]);
    for(const auto &entry:d_catalog::entries())out.ds.push_back(entry.d);
    out.b2s.push_back(upper);
    for(unsigned n=1;n<bounds[i];++n)out.b2s.push_back(std::max(Word(2),out.b2s.back()/ratios[i]));
    std::sort(out.b2s.begin(),out.b2s.end());
    out.b2s.erase(std::unique(out.b2s.begin(),out.b2s.end()),out.b2s.end());return out;
}
} } } // namespace ecm_stage2::tune::portable
