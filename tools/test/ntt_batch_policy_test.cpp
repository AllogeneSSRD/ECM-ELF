#include "common/stage1/ntt/batch_policy.h"
#include "common/stage1/ntt/tune_spec.h"
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace ecm_stage1;

int main() {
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
    NttTuneGrid grid;
    parse_ntt_tune_spec("ntt,penalty=0.15,latency=1.5,find=95",grid);
    check(grid.batch_policy=="balanced" && grid.penalty==0.15 && grid.latency==1.5 && grid.find_percent==95);
    for (const char* spec:{"policy=x","penalty=-1","penalty=1.1","latency=0.1","latency=nan",
                           "penalty=inf","policy=latency,penalty=0","latency=2x","policy=target,policy=balanced"}) {
        NttTuneGrid invalid;
        bool rejected=false;
        try { parse_ntt_tune_spec(spec,invalid); } catch (const std::invalid_argument&) { rejected=true; }
        check(rejected);
    }
    std::cout << "PASS " << checks << " NTT batch checks\n";
}
