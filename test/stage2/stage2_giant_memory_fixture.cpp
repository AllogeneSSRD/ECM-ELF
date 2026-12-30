// Runner inserts the production S3 allocator. All allocations are opaque CPU
// tokens. Arithmetic and kernel launches are stubbed, never tested by this file.
#include "../../src/common/stage2/planning/giant_memory.h"
#include "../../src/common/stage2/planning/giant_state.h"
#include <iostream>
#include <map>
#include <string>
#include <stdexcept>
#include <cstdint>
#include <cstdlib>
using namespace ecm_stage2;
static std::map<void *,Word> heap;
static Word live=0,peak=0,checks=0;static uintptr_t address=4096;
struct Event {bool allocation;Word bytes,total;};
static std::vector<Event> events;
static Word event_checks=0,timeline_cases=0;
static void check(bool v) {++checks;if(!v)throw std::runtime_error("check "+std::to_string(checks));}
template<class T>static int cudaMalloc(T **p,size_t bytes) {
    *p=reinterpret_cast<T *>(address);address+=4096;
    heap[*p]=bytes;live+=bytes;peak=std::max(peak,live);events.push_back({true,(Word)bytes,live});return 0;
}
static int cudaFree(void *p) {
    if(!p)return 0;auto it=heap.find(p);check(it!=heap.end());const Word bytes=it->second;
    live-=bytes;heap.erase(it);events.push_back({false,bytes,live});return 0;
}
template<class... T>static int cudaMemcpy(T...){return 0;}
namespace stage2_wait {
template<class... T>int copy(T... args){return cudaMemcpy(args...);}
}
struct EcmCudaLaunch { unsigned grid, block; };
template<class... T>static void ecm_launch_s2g_coop_ladder_kernel(EcmCudaLaunch,T...){}
static int seed_coop_tpi(){return 0;}
static int point_mersenne_bits(const struct LadderCtx &){return 0;}
static int cudaGetLastError(){return 0;}
static constexpr int cudaMemcpyHostToDevice=0,cudaMemcpyDeviceToHost=1;
#define CK(x) do{check((x)==0);}while(0)
#define S2G_DISPATCH(...) do{}while(0)
using mpz_t=int[1];using mpz_srcptr=const int *;
template<class... T>static void mpz_inits(T...){}
template<class... T>static void mpz_clears(T...){}
template<class... T>static void mpz_set_ui(T...){}
template<class... T>static void mpz_mul(T...){}
template<class... T>static void mpz_mod(T...){}
template<class... T>static void mpz_gcd(T...){}
template<class... T>static int mpz_cmp_ui(T...){return 0;}
template<class... T>static void words_to_mpz(T...){}
template<class... T>static void mpz_to_words(T...){}
static double now_s(){return 0;}
static bool compact_products=true;
static bool s3_compact_products_requested(){return compact_products;}
struct LadderCtx {
    size_t nw;Word ninv=0;std::vector<Word> hn,hqx,hqz,ha24,hmone;
    explicit LadderCtx(size_t w):nw(w),hn(w),hqx(w),hqz(w),ha24(w),hmone(w){}
};
struct {Word base_gpu_builds=0,base_d2h_bytes=0,base_builds=0,base_nonunits=0,base_cooperative_tpi=0;
    double base_build_seconds=0;} g_giant_seed;

// @NATIVE_S3@

static void workspace_check(const S3Workspace &ws) {
    Word bytes=0;check(giant_workspace_bytes(ws.C->nw,ws.pt_cap,ws.val_cap,ws.prod_cap,
        ws.segfix_cap,ws.giant_base!=nullptr,bytes));
#ifndef S3_TEST_LEGACY_SOURCE
    bytes+=8*(ws.js_cap-ws.pt_cap);
    if(!ws.dqx)bytes-=32*ws.C->nw;
#endif
    if(ws.bytes!=bytes)throw std::runtime_error("S3 bytes counter includes released capacities");
    check(ws.bytes==bytes);check(live==bytes);
}
static void one(Word p,Word n,Word w,Word q,GiantMemoryPolicy policy) {
#ifdef S3_TEST_LEGACY_SOURCE
    policy.compact_points=false;
#endif
    compact_products=policy.compact_products;
    check(heap.empty());live=peak=0;events.clear();
    GiantMemoryPlan plan;check(giant_memory_plan(p,n,w,q,policy,plan));
    GiantMemoryState timeline({p,n,w,q,policy});std::vector<Event> predicted;
    timeline.observe=[&](const GiantMemoryEvent &e){predicted.push_back({e.allocation,e.bytes,e.total});};
    check(timeline.init());
    while(timeline.consumed_points<n) {
        check(timeline.chunk_begin());
        while(timeline.chunk_remaining)check(timeline.tree_done(std::min(p,timeline.chunk_remaining)));
    }
    check(timeline.accumulate());
    LadderCtx ctx{size_t(w)};
    {
        S3Workspace ws;ws.init(ctx);ws.need_pts(size_t(policy.initial_points));workspace_check(ws);
        check(live==plan.initial_bytes);
        Word offset=0;
        for(size_t index=0;index<plan.chunks.size();++index) {
            const auto &c=plan.chunks[index];
            for(Word rep=0;rep<c.repeat;++rep) {
                const Word points=std::min(q,n-offset);
                const bool chain=!policy.force_ladder && points>=policy.chain_min;
                const Word block=policy.short_block && points<policy.short_max && policy.short_block<policy.chain_block?
                    policy.short_block:policy.chain_block;
                const Word chains=points/block+(points%block!=0),seeds=chain?2*chains+1:points;
                const Word reserve=!policy.compact_points && chain && policy.wide_tail_chain && points<32768?
                    std::max(seeds,std::min(points,8192ull)):seeds;
                ws.need_pts(size_t(reserve));
                if(chain && policy.seed_device && policy.seed_pair)ws.need_giant_base(1,nullptr);
                const Word ns=points/policy.segment+(points%policy.segment!=0);
                const bool resident=policy.resident_requested && policy.resident_eligible && policy.exact_segments &&
                    16*points*w<=policy.resident_limit_bytes;
                std::vector<void *> temporary,legacy,groups;
                auto alloc=[&](std::vector<void *> &v,Word bytes){void *ptr=nullptr;CK(cudaMalloc(&ptr,size_t(bytes)));v.push_back(ptr);};
                if(chain && !policy.seed_device) {
                    for(int k=0;k<4;++k)alloc(legacy,chains*w*8);
                    for(int k=0;k<2;++k)alloc(legacy,w*8);
                }
                if(chain){alloc(temporary,points*w*8);alloc(temporary,points*w*8);}
                if(chain || resident) {
                    alloc(temporary,ns*w*8);
                    if(policy.exact_segments)ws.need_segfix(size_t(policy.segment));
                }
                check(chain==c.chain && seeds==c.seeds && resident==c.resident);
                check(live==c.prepare_bytes);
                // Native chain frees nonresident segment products before legacy
                // seeds; resident destructor frees coordinates/segments before groups.
                if(!resident && (chain || resident)) {CK(cudaFree(temporary.back()));temporary.pop_back();}
                for(auto ptr:legacy)CK(cudaFree(ptr));
                if(!resident){for(auto ptr:temporary)CK(cudaFree(ptr));temporary.clear();}
                else {
                    const Word ng=ns/policy.group+(ns%policy.group!=0);
                    alloc(groups,ng*w*8);alloc(groups,(policy.group+1)*w*8);
                }
                check(live==c.tree_bytes);
                for(auto ptr:temporary)CK(cudaFree(ptr));
                for(auto ptr:groups)CK(cudaFree(ptr));
                workspace_check(ws);check(live==c.workspace_bytes);
                offset+=points;
            }
        }
        check(offset==n && ws.pt_cap==plan.final_point_capacity);
#ifndef S3_TEST_LEGACY_SOURCE
        const auto point_bytes=ws.bytes;
        check(ws.release_points()==point_bytes-8*w && ws.bytes==8*w && ws.dn);
        check(!ws.dx && !ws.dz && !ws.djs && !ws.giant_base && !ws.dsegfix && !ws.pt_cap && !ws.js_cap);
#endif
        check(live==plan.after_giant_bytes);
        ws.need_vals(size_t(p));workspace_check(ws);
#ifndef S3_TEST_LEGACY_SOURCE
        ws.need_products(size_t(policy.compact_products?(p+policy.accumulation_block-1)/policy.accumulation_block:p));
#endif
        workspace_check(ws);check(live==plan.accumulation_bytes);
        check(peak==plan.peak_bytes);
        check(events.size()==predicted.size());
        for(size_t i=0;i<events.size();++i) {
            check(events[i].allocation==predicted[i].allocation && events[i].bytes==predicted[i].bytes &&
                  events[i].total==predicted[i].total);++event_checks;
        }
        check(timeline.live==live && timeline.peak==peak);++timeline_cases;
        check(timeline.close() && !timeline.live);
        // Reinitialize the point phase before testing lease growth again.
#ifndef S3_TEST_LEGACY_SOURCE
        ws.release();ws.init(ctx);
#endif
        ws.need_pts(size_t(ws.pt_cap+1));workspace_check(ws);
        ws.need_vals(size_t(p+1));workspace_check(ws);
#ifndef S3_TEST_LEGACY_SOURCE
        ws.need_products(size_t(ws.prod_cap+1));workspace_check(ws);
        ws.need_vals(size_t(ws.val_cap+2));workspace_check(ws);
#endif
        ws.need_pts(1);ws.need_vals(1);workspace_check(ws);
    }
    check(heap.empty() && !live);
}
int main(int argc,char **argv) {
    try {
        if(argc==7) {
            GiantMemoryPlan p;GiantMemoryPolicy v;v.initial_points=std::strtoull(argv[5],nullptr,10);
            v.compact_products=std::atoi(argv[6])!=0;v.compact_points=false;
            check(giant_memory_plan(std::strtoull(argv[1],nullptr,10),std::strtoull(argv[2],nullptr,10),
                std::strtoull(argv[3],nullptr,10),std::strtoull(argv[4],nullptr,10),v,p));
            Word giant_peak=0;for(const auto &c:p.chunks)giant_peak=std::max(giant_peak,std::max(c.prepare_bytes,c.tree_bytes));
            std::cout<<"{\"initial\":"<<p.initial_bytes<<",\"after_giant\":"<<p.after_giant_bytes
                <<",\"accumulation\":"<<p.accumulation_bytes<<",\"peak\":"<<p.peak_bytes
                <<",\"giant_peak\":"<<giant_peak<<",\"point_capacity\":"<<p.final_point_capacity<<"}\n";return 0;
        }
        for(Word w=1;w<=256;++w) {
            const Word resident_min=w<=64?32768:w<=128?4096:8192;
            check(giant_chain_minimum(w,32768)==resident_min);
            check(giant_chain_minimum(w,32768,16*32767*w-1)==32768);
            check(giant_chain_minimum(w,32768,16*32767*w)==resident_min);
            check(giant_chain_minimum(w,0)==0);
            check(giant_chain_minimum(w,1024)==1024);
        }
        for(Word w:{64ull,65ull,128ull,129ull,256ull})for(Word n:{4095ull,4096ull,8191ull,8192ull,32767ull,32768ull}) {
            GiantMemoryPolicy policy;policy.chain_min=giant_chain_minimum(w,32768);
            GiantMemoryPlan route;check(giant_memory_plan(1,n,w,n,policy,route));
            check(route.chunks.size()==1 && route.chunks[0].chain==(n>=policy.chain_min));
            policy.force_ladder=true;check(giant_memory_plan(1,n,w,n,policy,route));
            check(!route.chunks[0].chain);
        }
        for(unsigned flags=0;flags<128;++flags)for(Word w:{1ull,7ull,126ull,256ull})
        for(Word p:{1ull,17ull,64ull,8192ull}) {
            GiantMemoryPolicy v;v.chain_min=128;v.chain_block=64;
            v.force_ladder=flags&1;v.seed_device=flags&2;v.exact_segments=flags&4;
            v.resident_requested=flags&8;v.resident_eligible=flags&16;
            v.short_block=(flags&32)?4:0;v.short_max=129;v.initial_points=flags%7;
            v.resident_limit_bytes=16*p*w;
            v.compact_products=flags&64;
            one(p,3*p+1,w,2*p,v);
        }
        GiantMemoryPolicy wide;wide.chain_min=8192;wide.wide_tail_chain=true;
        one(240,8192,129,12000,wide);one(240,32767,256,34560,wide);
        one(2880,149940,256,69120,wide);
        wide.chain_min=4096;
        one(5760,253440+5767,67,253440,wide);
#ifndef S3_TEST_LEGACY_SOURCE
        {
            LadderCtx ctx{782};
            S3Workspace ws;ws.init(ctx);ws.need_pts(257);
            const auto before=ws.bytes;
            const auto *x=ws.dx,*z=ws.dz;
            ws.need_indices(8192);
            check(ws.dx==x && ws.dz==z && ws.pt_cap==257 && ws.js_cap==8192);
            check(ws.bytes-before==8*(8192-257));
            workspace_check(ws);
            check(ws.release_points()==before+8*(8192-257)-8*ctx.nw);
            workspace_check(ws);
            // Tail replay can request points after the main loop returns its buffers.
            const auto* modulus = ws.dn;
            check(modulus && !ws.dqx && !ws.dqz && !ws.da24 && !ws.dmone);
            ws.need_vals(31);
            ws.need_products(3);
            const auto* values = ws.dvals;
            const auto* products = ws.dprod;
            const auto retained = ws.bytes;
            for (unsigned pass = 0; pass < 2; ++pass) {
                ws.need_pts(5);
                if (!ws.dqx || !ws.dqz || !ws.da24 || !ws.dmone)
                    throw std::runtime_error("tail replay lost point inputs after release_points");
                check(ws.dn == modulus && ws.dvals == values && ws.dprod == products);
                check(ws.dx && ws.dz && ws.djs && ws.pt_cap == 5 && ws.js_cap == 5);
                workspace_check(ws);
                const auto allocations = events.size();
                ws.need_pts(3);
                check(events.size() == allocations);
                check(ws.release_points() == 8 * ((4 + 2 * 5) * ctx.nw + 5));
                check(ws.bytes == retained);
                workspace_check(ws);
            }
        }
#endif
        GiantMemoryPolicy v;v.initial_points=1;
        one(126720,1882177,126,253440,v);
        one(126720,253440+32000,126,253440,v); // chain -> ladder tail retains larger seed cap
        v.seed_device=false;one(126720,1882177,126,126720,v);
        GiantMemoryPlan huge;v.seed_device=true;
        check(giant_memory_plan(1,9000000000000000000ull,1,32768,v,huge));check(huge.chunks.size()<=2);
        check(!giant_memory_plan(0,1,1,1,v,huge));check(!giant_memory_plan(1,1,0,1,v,huge));
        check(giant_memory_plan(1,1,1024,1,v,huge));
        check(!giant_memory_plan(1,1,max_words+1,1,v,huge));check(!giant_memory_plan(17,20,1,18,v,huge));
        check(!giant_memory_plan(1,~Word(0),256,~Word(0),v,huge));
        v.segment=0;check(!giant_memory_plan(1,1,1,1,v,huge));
        std::cout<<"{\"checks\":"<<checks<<",\"timeline_cases\":"<<timeline_cases
            <<",\"allocation_event_checks\":"<<event_checks<<",\"bad\":0,\"gpu_calls\":0}\n";return 0;
    } catch(const std::exception &e) {std::cerr<<e.what()<<'\n';return 1;}
}
