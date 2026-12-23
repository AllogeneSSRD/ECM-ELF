#include "common/stage1/ntt/adaptive_tune.h"
#include "common/stage1/ntt/tune_spec.h"
#include <iostream>
#include <limits>
#include <set>
#include <stdexcept>

using namespace ecm_stage1;

// Read a complete batch/rate table on stdin to compare sparse and full selection.
static int replay(double beta, double cap) {
    NttBatchRates all, sparse;
    Stage1NttOptions settings;
    settings.batch_policy={NttBatchPolicy::Balanced,beta,cap};
    unsigned b;
    double r;
    while (std::cin >> b >> r) all.add(b,r);
    if (all.rows.empty() || all.rows.size()>stage1_ntt_max_curves || all.rows.size()!=all.rows.rbegin()->first) return 2;
    const unsigned n=unsigned(all.rows.size());
    for (b=1;b<n;b*=2) sparse.add(b,all.rows.at(b));
    sparse.add(n,all.rows.at(n));
    const auto before=choose_ntt_batch(sparse,settings);
    NttBatchSearch search;
    while ((b=search.next(sparse,settings))) sparse.add(b,all.rows.at(b));
    const auto after=choose_ntt_batch(sparse,settings), best=choose_ntt_batch(all,settings);
    std::cout << "anchors=" << before.batch << " adaptive=" << after.batch << " best=" << best.batch
              << " widths=" << sparse.rows.size() << " score_pct=" << 100*after.score/best.score << '\n';
    return 0;
}

int main(int argc,char** argv) {
    if (argc==3) return replay(std::stod(argv[1]),std::stod(argv[2]));
    unsigned checks = 0;
    auto check = [&](bool ok) {
        if (!ok) throw std::runtime_error("failed check " + std::to_string(checks+1));
        ++checks;
    };
    NttBatchRates samples;
    samples.add(0,20);
    samples.add(1,-1);
    samples.add(2,std::numeric_limits<double>::infinity());
    samples.add(4,std::numeric_limits<double>::quiet_NaN());
    Stage1NttOptions ntt;
    check(!choose_ntt_batch(samples,ntt).batch);
    samples.add(1,1000);
    samples.add(256,218000);
    samples.add(512,300000);
    samples.add(512,294000);
    samples.add(768,308000);
    samples.add(1024,310000);
    samples.add(2048,311000);
    auto pick = [&] { return choose_ntt_batch(samples,ntt,2048); };
    check(pick().batch==2048);
    check(choose_ntt_batch(samples,ntt).batch==512);
    auto& policy=ntt.batch_policy;
    policy.mode=NttBatchPolicy::Balanced;
    check(pick().batch==512);
    const auto info=pick().details(ntt);
    check(info.find("effective_lanes=300 ")!=info.npos);
    check(info.find("efficiency_pct=58.59375 ")!=info.npos);
    check(info.find("latency_factor=1.706667")!=info.npos);
    policy.penalty=0;
    check(pick().batch==2048);
    policy.penalty=1;
    check(pick().batch==1);
    policy.mode=NttBatchPolicy::Throughput;
    policy.max_latency_factor=1.5;
    check(pick().batch==256 && pick().rejected==4);
    policy.max_latency_factor=512./300;
    check(pick().batch==512);
    samples.add(1024,700000);
    check(pick().batch==1024); // A later width can qualify after an earlier rejection.
    samples.rows.erase(1);
    check(pick().batch==1 && !pick().rate);
    policy.max_latency_factor=0;
    check(pick().batch==1024 && !pick().single);
    policy.mode=NttBatchPolicy::Latency;
    check(pick().batch==256);
    samples.add(2,2000);
    samples.add(4,4000);
    check(pick().batch==4);
    samples.add(1,950);
    check(pick().details(ntt).find("latency_factor=0.95")!=info.npos);
    samples.add(8,4000);
    policy.mode=NttBatchPolicy::Throughput;
    policy.max_latency_factor=1;
    check(pick().batch==4);
    NttBatchRates measured;
    measured.add(1,1000,{3,0.01});
    measured.add(16,13000,{1,0});
    measured.add(32,19000,{3,0.12});
    measured.add(64,36000,{2,0.01});
    measured.add(128,40000,{3,0.03});
    check(measured.evidence(16).find("confidence=single ")!=info.npos);
    check(measured.evidence(32).find("confidence=noisy ")!=info.npos);
    check(measured.evidence(64).find("confidence=limited ")!=info.npos);
    check(measured.evidence(128).find("single_confidence=stable")!=info.npos);
    measured.add(128,10000,{1,0});
    check(measured.evidence(128).find("confidence=stable")!=info.npos);
    policy.mode=NttBatchPolicy::Balanced;
    policy.penalty=0.1;
    policy.max_latency_factor=1.5;
    NttBatchSearch search;
    check(search.next(measured,ntt)==24);
    measured.add(24,16400);
    check(search.next(measured,ntt)==28);
    measured.add(28,18000);
    check(search.next(measured,ntt)==26);
    measured.add(26,17000);
    check(search.next(measured,ntt)==25);
    measured.add(25,16500);
    check(choose_ntt_batch(measured,ntt).batch==24);
    // Disconnected feasible regions: below-cap again at a larger width.
    measured.add(64,50000);
    NttBatchSearch disconnected;
    check(disconnected.next(measured,ntt)==96);
    check(disconnected.next(measured,ntt)==48); // 96 was unavailable.
    measured.rows.erase(1);
    check(!disconnected.next(measured,ntt));
    policy.max_latency_factor=0;
    policy.mode=NttBatchPolicy::Target;
    check(!disconnected.next(measured,ntt));
    policy.mode=NttBatchPolicy::Balanced;
    NttBatchRates endpoints;
    endpoints.add(1,1000);
    endpoints.add(512,300000);
    NttBatchSearch bounded;
    unsigned count=0;
    while (auto b=bounded.next(endpoints,ntt)) {
        check(!endpoints.rows.count(b) && b>1 && b<512);
        ++count;
        endpoints.add(b,600*b);
    }
    check(count>0 && count<=NttBatchSearch::max_probes);
    double sample=900;
    unsigned calls=0;
    const auto stabilize=[&](unsigned b,NttTiming t,bool stop=false) {
        return stabilize_ntt_sample(sample,b,policy,t,[&] { return ++calls==1 ? 100. : 110.; },
                                    [](double r) { return r; },[&] { return stop; });
    };
    check(stabilize(16,{3,0.05})==0);
    check(stabilize(16,{3,0.06})==2 && sample==110);
    check(stabilize(16,{3,0.06},true)==0);
    policy.max_latency_factor=1.5;
    check(stabilize(1,{1,0})==0);
    check(stabilize(1,{3,0.001})==2);
    // Relative gap: the current winner already has two neighboring samples.
    policy.max_latency_factor=0;
    policy.penalty=1;
    NttBatchRates tiny;
    for (auto b : {1u,2u,4u,5u,6u}) tiny.add(b,(b==5 ? 1000 : 980)*b);
    NttBatchSearch local;
    check(local.next(tiny,ntt)==3);
    unsigned repeats=0;
    double spread=0;
    sample=40;
    check(stabilize_ntt_sample(sample,1,policy,{3,0.01},[&]{return ++repeats==1 ? 100. : 105.;},
        [](double r){return r;},[]{return false;},&spread)==2);
    check(sample==100 && std::abs(spread-0.65)<1e-10);
    check(NttTiming{3,-1}.confidence()==std::string("unknown"));
    check(NttTiming{3,0.001,spread}.confidence()==std::string("noisy"));
    NttTuneGrid grid;
    parse_ntt_tune_spec("ntt,penalty=0.15,latency=1.5,find=95",grid);
    check(grid.batch_policy=="balanced" && grid.penalty==0.15 && grid.latency==1.5 && grid.find_percent==95);
    NttTuneGrid wide, boundary;
    parse_ntt_tune_spec("pm1,type=74,exp=150000083,batch=1",wide);
    parse_ntt_tune_spec("pm1,type=71,length=8192K",boundary);
    check(wide.exp.first==150000083 && boundary.length.first==8388608);
    NttTuneGrid edwards, hybrid;
    parse_ntt_tune_spec("ntt,type=71,exp=150000083",edwards);
    parse_ntt_tune_spec("ntt,length=8192K,type=74",hybrid);
    check(edwards.exp.first==150000083 && hybrid.length.first==8388608);
    std::set<unsigned> lengths;
    for_each_prpll_shape(0,[&](unsigned w,unsigned m,unsigned h,unsigned) {
        check(prpll_supported_middle(m) && prpll_supported_length(2*w*m*h));
        lengths.insert(2*w*m*h);
    });
    check(lengths.size()==22);
    for (unsigned n: lengths) {
        const auto bounds=prpll_bounds(71, n);
        check(bounds.contains(prpll_sample(n)));
        check(!bounds.contains(bounds.min-1) && !bounds.contains(bounds.max+1));
        check(2*((bounds.max+n-1)/n)+stage1_ntt_length_log(n-1)+1+5<=90);
    }
    check(prpll_bounds(71, 8388608).max==260046848);
    check(!prpll_width_supported(71,260046847,7168*1024,0));
    check(!prpll_supported_length(128*1024*13));
    for (auto type : {71u,74u}) {
        check(prpll_width_supported(type,260046847,0,0));
        check(prpll_width_supported(type,260046848,8388608,0));
        check(prpll_width_supported(type,150000083,0,0));
        check(!prpll_width_supported(type,150000083,1048576,0));
        check(!prpll_width_supported(type,260046849,0,0));
        check(prpll_width_supported(type,20000003,1179648,0));
        check(prpll_tune_range(type,8388608,150000083,260046848));
        check(!prpll_tune_range(type,8388608,150000083,260046849));
        check(!prpll_tune_range(type,0,150000083,260046848));
    }
    for (const char* spec:{"policy=x","penalty=-1","penalty=1.1","latency=0.1","latency=nan",
                           "ntt,type=71,exp=260046849","ntt,type=74,exp=260046849",
                           "pm1,length=8193K","pm1,exp=260046849","ntt,type=1,exp=150000083","ntt,length=8192K,type=21",
                           "penalty=inf","policy=latency,penalty=0","latency=2x","policy=target,policy=balanced"}) {
        NttTuneGrid invalid;
        bool rejected=false;
        try { parse_ntt_tune_spec(spec,invalid); } catch (const std::invalid_argument&) { rejected=true; }
        check(rejected);
    }
    std::cout << "PASS " << checks << " NTT batch checks\n";
}
