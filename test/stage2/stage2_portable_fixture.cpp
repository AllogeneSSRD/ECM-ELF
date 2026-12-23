#include "../../src/common/stage2/planning/portable_model.h"
#include "../../src/common/stage2/planning/auto_b2.h"
#include "../../src/common/stage2/planning/tune_search.h"
#include "../../src/cpu/stage2/thread_layout.h"
#include <iostream>
int main(int argc,char **argv) {
    try {
        namespace p=ecm_stage2::tune::portable;
        std::cout<<std::setprecision(17);
        if(argc==2 && std::string(argv[1])=="--columns") {
            std::cout<<'[';bool first=true;for(const auto *column:p::matrix_column_order){if(!first)std::cout<<',';first=false;std::cout<<p::quoted(column);}std::cout<<']';
        } else if(argc==2 && std::string(argv[1])=="--ntt-columns") {
            std::cout<<'[';bool first=true;for(const auto *column:p::ntt_matrix_column_order){if(!first)std::cout<<',';first=false;std::cout<<p::quoted(column);}std::cout<<']';
        } else if(argc==2 && std::string(argv[1])=="--stage1-observation-merge") {
            using ecm_stage2::tune::Fields;
            struct Layout {
                const char *type, *length, *cap, *bits, *radix, *flow;
            };
            const Layout layouts[] = {
                {p::linear_ntt_type,"512","7140","5000","4","0"},
                {p::weighted_ntt_type,"256","7040","5000","4","0"},
                {p::crt13_ntt_type,"512","5000","4000","0","0"},
                {p::crt20_ntt_type,"256","6894","6500","0","0"},
                {p::crt21_ntt_type,"256","6676","6640","0","32768"},
            };
            for (const auto& layout : layouts) {
                p::Profile input;
                const auto condition=std::to_string(input.condition({{"uuid_hex",p::quoted("fixture")}}));
                Fields slower{{"condition",condition},{"curve",p::quoted("edwards")},
                    {"benchmark_kind",p::quoted(p::stage1_runtime_ntt_kind)},{"ntt_type",p::quoted(layout.type)},
                    {"length",layout.length},{"max_exp",layout.cap},{"reference_bits",layout.bits},
                    {"batch","2"},{"naf_window","6"},{"b1","128"},{"dataflow",layout.flow},
                    {"bpw","24"},{"tile","8"},{"max_radix_bits",layout.radix},{"warp_tail","0"},
                    {"graph_bits","16"},{"forward",p::quoted("8")},{"inverse",p::quoted("8")},{"passes_forward","1"},
                    {"repeats","1"},{"ntt_memory_bytes","4096"},{"naf_memory_bytes","128"},
                    {"peak_bytes","8192"},{"budget_bytes","16384"},
                    {"iter_per_s","90"},{"curves_per_s","1"}};
                auto faster=slower;
                faster["reference_bits"]=std::to_string(std::stoul(layout.bits)+1);
                faster["bpw"]="25";
                faster["iter_per_s"]="100";
                input.stage1_ntt={faster,slower};
                const auto verify=[&](const p::Profile& profile) {
                    if (profile.stage1_ntt.size()!=1 || profile.stage1_ntt.front().count("bpw") ||
                        profile.stage1_ntt.front().at("reference_bits")!=faster.at("reference_bits") ||
                        profile.stage1_ntt.front().at("iter_per_s")!=faster.at("iter_per_s"))
                        throw std::runtime_error(std::string("Stage1 runtime observation merge: ")+layout.type);
                };
                verify(p::Profile::parse(input.serialize()));
                input.stage1_ntt.clear();
                input.update_stage1_ntt(slower,true);
                input.update_stage1_ntt(faster,true);
                verify(input);
                if (input.stage1_ntt.front().at("runtime_observations")!="2")
                    throw std::runtime_error("Stage1 runtime observation count");
                if (std::string_view(layout.type)==p::weighted_ntt_type) {
                    // Legacy observations can advertise the full cap at both arithmetic tiers.
                    const auto limit=ecm_stage1::edwards_ntt_limits(256).four;
                    slower["reference_bits"]=std::to_string(limit);
                    faster["reference_bits"]=std::to_string(limit+1);
                    input.stage1_ntt={slower,faster};
                    if (p::Profile::parse(input.serialize()).stage1_ntt.size()!=2)
                        throw std::runtime_error("Stage1 runtime observation arithmetic tier");
                }
            }
            std::cout<<"true";
        } else if(argc==2 && std::string(argv[1])=="--cpu-thread-layout") {
            using namespace ecm_cpu_tune;
            std::vector<LogicalCpu> topology;
            for (unsigned core=0;core<16;++core)
                for (unsigned smt=0;smt<2;++smt)
                    topology.push_back({2*core+smt,core,core<8?1u:0u});
            const auto require=[](bool ok){if(!ok)throw std::runtime_error("CPU thread layout assertion");};
            ThreadLayout layout;
            for(const auto &ids:{std::vector<unsigned>{1,3},std::vector<unsigned>{5,7}}) {
                require(choose_cpus(topology,ids,2,1,layout)==ids);
                require(layout.threads==ThreadCounts{2,0} && layout.smt_extra==ThreadCounts{});
            }
            require(choose_cpus(topology,{},32,1,layout).size()==16);
            require(layout.threads==ThreadCounts{8,8} && layout.smt_extra==ThreadCounts{});
            choose_cpus(topology,{0,1,16,17},4,1,layout);
            require(layout.threads==ThreadCounts{2,2} && layout.smt_extra==ThreadCounts{1,1});
            choose_cpus(topology,{1,17},2,1,layout);
            require(layout.threads==ThreadCounts{1,1} && layout.smt_extra==ThreadCounts{});
            choose_cpus({{16,8,0},{17,8,0}},{},2,1,layout);
            require(layout.threads==ThreadCounts{0,1} && layout.smt_extra==ThreadCounts{});
            std::cout<<"true";
        } else if(argc==2 && std::string(argv[1])=="--auto-b2-time-range") {
            const auto require=[](bool ok){if(!ok)throw std::runtime_error("Auto B2 time range assertion");};
            const p::AutoTimeRange range{20.,.5,1.};
            require(range.violation(14,17)==0);
            require(range.violation(18,23)>0);
            require(range.violation(9,15)>0);
            require(range.violation(10,20)==0);
            require(p::auto_stage1_ladder_steps(10,false)==11);
            require(p::auto_stage1_ladder_steps(10,true)==14);

            p::Profile profile;
            const auto device=std::to_string(profile.condition({{"uuid_hex",p::quoted("abc")}}));
            const auto other=std::to_string(profile.condition({{"uuid_hex",p::quoted("def")}}));
            auto observe=[&](const std::string &id,const char *batch,const char *rate) {
                profile.update_stage1_probe({{"condition",id},{"operand_bits","521"},{"scalar_multiplier","1"},
                    {"probe_b1","10"},{"batch",batch},{"iter_per_s",rate}});
            };
            observe(device,"64","200");
            observe(device,"128","320");
            observe(device,"128","250");
            observe(other,"256","5000");
            const auto saved=p::Profile::parse(profile.serialize());
            const auto best=p::auto_stage1_probe_cost(saved,"abc",521,10,false,512);
            require(saved.stage1_probes.size()==3 && best.batch==128 && best.seconds==11./320.);
            require(p::auto_stage1_probe_cost(saved,"abc",521,10,false,64).batch==64);
            require(!p::auto_stage1_probe_cost(saved,"abc",521,10,true,512).batch);
            require(!p::auto_stage1_probe_cost(saved,"abc",127,10,false,512).batch);
            profile.update_stage1_probe({{"condition",device},{"operand_bits","521"},{"scalar_multiplier","1"},
                {"probe_b1","10"},{"batch","128"},{"iter_per_s","500"},{"montgomery_param","2"}});
            const auto mixed=p::Profile::parse(profile.serialize());
            require(p::optional_uint(mixed.metadata,"format")==25 && mixed.stage1_probes.size()==4);
            require(p::auto_stage1_probe_cost(mixed,"abc",521,10,false,512).seconds==11./320.);
            require(p::auto_stage1_probe_cost(mixed,"abc",521,10,false,512,2).seconds==11./500.);
            require(!p::auto_stage1_probe_cost(mixed,"abc",521,10,false,512,3).batch);

            profile.stage1_ntt.push_back({{"condition",device},{"curve",p::quoted("edwards")},
                {"benchmark_kind",p::quoted("stage1_runtime")},{"ntt_type",p::quoted("stage1_weighted")},
                {"reference_bits","12479"},{"max_exp","13824"},{"batch","300"},{"naf_window","12"},
                {"b1","44000000"},{"peak_bytes","6900000000"},{"iter_per_s","2600000"},{"curves_per_s","0.04"}});
            const auto estimate=p::auto_stage1_cost(profile,"abc",12037,3000000,false,512,8000000000ull,true,true);
            require(estimate.batch==300 && estimate.seconds>1.6 && estimate.seconds<2.3 &&
                estimate.source_bits==12479 && estimate.source_b1==44000000);
            require(!p::auto_stage1_cost(profile,"def",12037,3000000,false,512,8000000000ull,true,true).batch);
            require(!p::auto_stage1_cost(profile,"abc",12037,3000000,false,512,5000000000ull,true,true).batch);
            require(!p::auto_stage1_cost(profile,"abc",12037,3000000,false,512,8000000000ull,false,true).batch);
            require(!p::auto_stage1_cost(profile,"abc",12500,3000000,false,512,8000000000ull,true,true).batch);
            std::cout<<"true";
        } else if(argc==2 && std::string(argv[1])=="--short-batch") {
            ecm_stage2::ShortNttBatchPolicy policy;
            const auto n=1ull<<19;
            policy.observe(n,1,.000359424);policy.observe(n,4,.00114688);policy.observe(n,16,.00620544);
            auto require=[](bool ok){if(!ok)throw std::runtime_error("short batch policy assertion");};
            require(policy.select(n,64,16)==4);
            require(policy.select(n,64,1)==1);
            require(policy.select(n,64,3)==3);
            require(policy.select(n,64,4)==4);
            require(policy.select(1ull<<20,64,16)==16);
            require(policy.select(n,0,16)==16);
            require(policy.cost(n,0)==0 && policy.cost(n,2)>.000359424 && policy.cost(n,2)<.00114688);
            require(std::abs(policy.cost(n,32)-2*.00620544)<1e-15);
            for(unsigned pairs=1;pairs<=128;++pairs)for(unsigned limit=1;limit<=pairs;++limit) {
                auto chosen=policy.select(n,pairs,limit);
                require(chosen>=1 && chosen<=limit);
                if(chosen!=limit) {
                    auto total=[&](unsigned b){return (pairs/b)*policy.cost(n,b)+policy.cost(n,pairs%b);};
                    require(total(chosen)<.9*total(limit));
                }
            }
            require(ecm_stage2::planned_chunk_slices(n,1,64,1,3,true,0,&policy)==1);
            std::cout<<"true";
        } else if(argc==2 && std::string(argv[1])=="--local-search") {
            auto require=[](bool ok){if(!ok)throw std::runtime_error("local search assertion");};
            p::LocalSearch valley(4,12);const double costs[]={20,18,12,8,9,11,14,16,18,20,22,24};
            std::set<size_t> visits;
            for(size_t i;(i=valley.next())<12;){require(visits.insert(i).second);valley.tested[i]={costs[i],0};}
            require(valley.center==3 && visits==std::set<size_t>({2,3,4,5}));
            p::LocalSearch noisy(2,5);noisy.tested[1]={9.9,.2};noisy.tested[2]={10,.2};noisy.tested[3]={11,0};
            require(noisy.next()==5 && noisy.center==2);
            p::LocalSearch edge(0,3);require(edge.next()==0);edge.rejected.insert(0);
            require(edge.next()==1);edge.rejected.insert(1);require(edge.next()==3);
            std::cout<<"true";
        } else if(argc==4 && std::string(argv[1])=="--neighbors") {
            auto indices=p::neighbors(std::stoul(argv[2]),std::stoul(argv[3]));
            std::cout<<'[';for(size_t i=0;i<indices.size();++i){if(i)std::cout<<',';std::cout<<indices[i];}std::cout<<']';
        } else if(argc==3 && std::string(argv[1])=="--grid") {
            const auto g=p::grid(std::stoul(argv[2]));
            auto list=[](const auto &v){for(size_t i=0;i<v.size();++i){if(i)std::cout<<',';std::cout<<v[i];}};
            std::cout<<"{\"widths\":[";list(g.widths);std::cout<<"],\"ds\":[";list(g.ds);
            std::cout<<"],\"b2s\":[";list(g.b2s);std::cout<<"],\"repeats\":"<<g.repeats<<"}\n";
        } else if(argc==3 && std::string(argv[1])=="--roundtrip") {
            std::cout<<p::Profile::load(argv[2]).serialize();
        } else if(argc==3 && std::string(argv[1])=="--exact-shape") {
            const auto profile=p::Profile::load(argv[2]);
            p::Estimator model(profile,profile.conditions.begin()->second,p::Ignore{},
                [](ecm_stage2::Word m,int bits,ecm_stage2::Word *n,ecm_stage2::Word *slots){
                    *slots=2*m-1;*n=8;while(*n<*slots*ecm_stage2::Word((bits+7)/8))*n*=2;return true;});
            auto shape=model.shape(profile.samples.front());p::Estimate e;
            shape.b1=1000;
            if(!model.predict(shape,e) || !e.exact)throw std::runtime_error("B1 blocked an exact shape");
            ++shape.buffers;
            if(!model.predict(shape,e) || e.exact)throw std::runtime_error("different buffers marked exact");
            shape=model.shape(profile.samples.front());++shape.giant_chunk;
            if(!model.predict(shape,e) || e.exact)throw std::runtime_error("different giant route marked exact");
            std::cout<<"true";
        } else if(argc==3 && std::string(argv[1])=="--fit-model") {
            auto profile=p::Profile::load(argv[2]);const auto seed=profile.samples.front();profile.samples.clear();
            auto query=[](ecm_stage2::Word m,int bits,ecm_stage2::Word *n,ecm_stage2::Word *slots){
                *slots=2*m-1;*n=8;while(*n<*slots*ecm_stage2::Word((bits+7)/8))*n*=2;return true;};
            auto cost=[](ecm_stage2::Word n,ecm_stage2::Word b){return double(n)*b*std::log2(double(n));};
            auto seconds=[](const p::Work &w){double ntt=0,reduce=0;
                for(unsigned ph=0;ph<ecm_stage2::RequestPhaseCount;++ph){ntt+=w.ntt[ph];reduce+=w.reduce[ph];}
                return .2+1e-10*ntt+1e-9*reduce+1e-10*(w.baby+w.giant+w.accum);};
            p::Estimator empty(profile,profile.conditions.begin()->second,p::Ignore{},query);
            for(auto d:{30030ull,60060ull,120120ull})for(auto b:{2600000000ull,26000000000ull,260000000000ull}) {
                auto sample=seed;sample["d"]=std::to_string(d);sample["p"]=std::to_string(ecm_stage2::cost::phi(d)/2);
                sample["b2"]=std::to_string(b);sample["stddev_seconds"]="0";
                p::Work w;if(!p::work(empty.shape(sample),query,cost,w))throw std::runtime_error("fit fixture shape");
                sample["mean_seconds"]=p::numeric(seconds(w));profile.update(sample);
            }
            p::Estimator model(profile,profile.conditions.begin()->second,p::Ignore{},query);
            auto target=model.shape(seed);target.d=90090;target.b2=26000000000;
            p::Estimate prediction;p::Work w;
            if(!p::work(target,query,cost,w) || !model.predict(target,prediction) ||
               std::string(prediction.model)!="portable_nonnegative_v1" ||
               std::abs(prediction.seconds-seconds(w))>1e-5*seconds(w) || prediction.relative_error>1e-5)
                throw std::runtime_error("qualified nonnegative model did not recover fixed cost");
            // A qualified fit for the original policy cannot authorize an
            // unmeasured borrowed schedule or a different finite chain.
            auto unmeasured=target;unmeasured.tail_balance=!target.tail_balance;
            p::Work other;double alternative=0,uncertainty=0;
            if(!p::work(unmeasured,query,cost,other) || model.fitted(unmeasured,other,alternative,uncertainty))
                throw std::runtime_error("unmeasured point policy inherited a qualified fit");
            unmeasured=target;unmeasured.chain_block=target.chain_block==64?32:64;
            if(!p::work(unmeasured,query,cost,other) || model.fitted(unmeasured,other,alternative,uncertainty))
                throw std::runtime_error("unmeasured chain inherited a qualified fit");
            profile.samples[4]["mean_seconds"]=p::numeric(2*ecm_stage2::tune::real(profile.samples[4],"mean_seconds"));
            p::Estimator damaged(profile,profile.conditions.begin()->second,p::Ignore{},query);
            double value=0,error=0;if(damaged.fitted(target,w,value,error))throw std::runtime_error("bad holdout model qualified");
            std::cout<<"true";
        } else if(argc==4 && (std::string(argv[1])=="--update" || std::string(argv[1])=="--merge")) {
            auto old=p::Profile::load(argv[2]);const auto added=p::Profile::load(argv[3]);
            const bool fresh=std::string(argv[1])=="--update";
            for(auto s:added.samples){s["condition"]=std::to_string(old.condition(added.conditions.at(ecm_stage2::tune::uint(s,"condition"))));old.update(std::move(s),10,fresh);}
            std::cout<<old.serialize();
        } else if(argc==5 && std::string(argv[1])=="--matches") {
            const auto a=p::Profile::load(argv[2]),b=p::Profile::load(argv[3]);
            std::cout<<(p::matches(a.conditions.begin()->second,b.conditions.begin()->second,p::Ignore::parse(argv[4]))?"true":"false");
        } else if(argc==6 && std::string(argv[1])=="--csv") {
            const auto pred=ecm_stage2::stage1_cost::Table::load(argv[2]).predict(
                std::stoul(argv[3]),std::stod(argv[4]),std::stod(argv[5]));
            std::cout<<"{\"seconds\":"<<pred.seconds<<",\"container_bits\":"<<pred.shape.bits
                <<",\"tpi\":"<<pred.shape.tpi<<",\"source\":\""<<pred.source
                <<"\",\"crosses_tpi\":"<<(pred.crosses_tpi?"true":"false")<<"}\n";
        } else if(argc==6 && std::string(argv[1])=="--predict") {
            const auto profile=p::Profile::load(argv[2]);
            auto condition=profile.conditions.begin()->second;
            p::Estimator model(profile,condition,p::Ignore{},[](ecm_stage2::Word m,int bits,ecm_stage2::Word *n,ecm_stage2::Word *slots){
                *slots=2*m-1;*n=8;while(*n<*slots*ecm_stage2::Word((bits+7)/8))*n*=2;return true;});
            auto shape=model.shape(profile.samples.front());shape.target_bits=std::stoul(argv[3]);shape.arithmetic_bits=shape.target_bits;
            shape.b1=std::stoull(argv[4]);shape.b2=std::stoull(argv[5]);p::Estimate e;
            if(!model.predict(shape,e))throw std::runtime_error("no portable prediction");
            std::cout<<"{\"seconds\":"<<e.seconds<<",\"rank\":"<<e.rank<<",\"anchors\":"<<e.anchors
                <<",\"validated\":"<<(e.validated?"true":"false")<<"}\n";
        } else throw std::runtime_error("invalid fixture arguments");
    } catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
