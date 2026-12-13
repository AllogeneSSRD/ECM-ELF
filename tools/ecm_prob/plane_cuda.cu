// Isolated type20 zero-column study. The driver generates a private header copy.
#include <cuda_runtime.h>
#include <cstdio>
#include <fstream>
#include <vector>
#include <algorithm>
#include <random>
#include <stdexcept>
#include <string>
#include "plane_probe.cuh"

namespace ntt = ecm_mersenne_ntt;
namespace k = ntt::crt32;
using F = k::Dual;
using V = F::value;
using Shape = k::layout::Shape;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T> struct Buffer {
    T* p;
    explicit Buffer(size_t n):p(nullptr) { if(n)check(cudaMalloc(&p,sizeof(T)*n)); }
    explicit Buffer(const std::vector<T>& v):Buffer(v.size()) {
        if(p)check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&)=delete;
    ~Buffer(){cudaFree(p);}
};

template<bool Cubic>
void benchmark(unsigned p,unsigned length,unsigned batch) {
    const unsigned width=Cubic?length/3:length;
    unsigned lg=0;
    while((1u<<lg)<width) ++lg;
    if ((1u<<lg)!=width || (Cubic && length!=3*width)) throw std::runtime_error("length");
    auto plan=ecm_stage1::edwards_crt_packing(20,p,length,0);
    if (!plan || plan->length!=length || p/length<6 || plan->bound>(F::modulus-1)/8)
        throw std::runtime_error("unsafe length");
    Shape shape{p,(p+31)/32,batch,length,plan->bpw,plan->digits};
    const auto geo=ntt::weighted_geometry(p,length);
    std::vector<V> a,b;
    k::weighted_pair_weights<F>(shape,geo,a,b);
    Buffer<V> fw(a),iw(b),ft(k::twiddle<F>(width,false,true)),it(k::twiddle<F>(width,true,true));
    Buffer<V> fc(k::cubic_table<F>(width,Cubic,false)),ic(k::cubic_table<F>(width,Cubic,true));
    Buffer<ntt::WeightedDigit> digits(geo.digits);
    Buffer<ntt::WeightedLimb> limbs(geo.limbs);
    k::Tables<F> tables{fw.p,iw.p,ft.p,it.p,fc.p,ic.p,digits.p,
        {nullptr,nullptr,digits.p,limbs.p,geo.wraps},width,lg};
    const size_t stride=size_t(shape.words)*batch;
    Buffer<V> bias(length);
    std::vector<uint32_t> all(shape.words,UINT32_MAX);
    all.back()>>=(32-p%32)%32;
    Buffer<uint32_t> ones(all);
    cudaStream_t st;
    check(cudaStreamCreate(&st));
    constexpr unsigned threads=256;
    const size_t sm=sizeof(V)*length,im=sm+sizeof(k::U)*shape.words;
    auto fw0=k::forward<F,false,Cubic,true,false,true>;
    auto fw1=k::forward<F,false,Cubic,true,false,true,true,false,0,threads,true>;
    k::forward<F,false,Cubic,true><<<1,threads,sm,st>>>(bias.p,ones.p,shape,tables,{});
    k::square_bias<F><<<1,threads,0,st>>>(bias.p,length);
    check(cudaStreamSynchronize(st));
    auto am=k::inverse<F,false,Cubic,true,true>;
    auto prod=k::inverse<F,false,Cubic,false,true,false,true>;
    const decltype(am) layers[]={
        k::inverse<F,false,Cubic,true,true,false,false,false,threads,false,false,0,true,false,1>,
        k::inverse<F,false,Cubic,true,true,false,false,false,threads,false,false,0,true,false,2>,
        k::inverse<F,false,Cubic,true,true,false,false,false,threads,false,false,0,true,false,3>,
        k::inverse<F,false,Cubic,true,true,false,false,false,threads,false,false,0,true,false,4>};
#ifdef PROBE_NAF
#include "plane_naf.cuh"
#else
    Buffer<uint32_t> state(3*stride),scratch(4*stride);
    Buffer<V> sp(4*size_t(length)*batch);
    std::mt19937 rng(p);
    std::vector<uint32_t> buf(3*stride);
    for(auto& x:buf)x=rng();
    for(unsigned i=1;i<=3*batch;i++)buf[i*shape.words-1]&=all.back();
    auto dump=[&](const char* name) {
        std::ofstream file(name,std::ios::binary);
        file.write(reinterpret_cast<const char*>(buf.data()),buf.size()*4);
        if(!file)throw std::runtime_error("failed to save probe");
    };
    dump("input.bin");
    const bool uns=plan->bound<=(F::modulus-1)/15;
    const int modes=uns?3:2;
    const char* names[]={"am","signed","unsigned"};
    cudaGraphExec_t execs[3]{};
    constexpr int steps=8, reps=16;
    for(int mode=0;mode<modes;++mode){
        const auto ff=mode==1?fw1:fw0;
        const int offset=mode==1?2:0;
        std::ifstream file("input.bin",std::ios::binary);
        file.read(reinterpret_cast<char*>(buf.data()),buf.size()*4);
        check(cudaMemcpy(state.p,buf.data(),buf.size()*4,cudaMemcpyHostToDevice));
        check(cudaStreamBeginCapture(st,cudaStreamCaptureModeGlobal));
        for(int i=0;i<steps;++i){
            ff<<<3*batch,threads,sm,st>>>(sp.p,state.p,shape,tables,{{0,1,2}});
            if(!mode){
                am<<<dim3(batch,4),threads,im,st>>>(scratch.p,sp.p,bias.p,shape,tables,{},{},{});
                ff<<<4*batch,threads,sm,st>>>(sp.p,scratch.p,shape,tables,{{0,1,2,3}});
                prod<<<dim3(batch,3),threads,im,st>>>(state.p,sp.p,sp.p,shape,tables,{{0,2,1}},{{1,3,2}},{});
            }else{
                auto first=layers[offset],last=layers[offset+1];
                first<<<dim3(batch,3),threads,im,st>>>(scratch.p,sp.p,bias.p,shape,tables,{},{},{});
                ff<<<3*batch,threads,sm,st>>>(sp.p,scratch.p,shape,tables,{{0,1,2}});
                last<<<dim3(batch,3),threads,im,st>>>(state.p,sp.p,bias.p,shape,tables,{},{},{});
            }
        }
        cudaGraph_t g;
        check(cudaStreamEndCapture(st,&g));
        check(cudaGraphInstantiate(&execs[mode],g,nullptr,nullptr,0));
        check(cudaGraphDestroy(g));
        check(cudaGraphLaunch(execs[mode],st));
        check(cudaStreamSynchronize(st));
        check(cudaMemcpy(buf.data(),state.p,buf.size()*4,cudaMemcpyDeviceToHost));
        dump(names[mode]);
    }
    cudaEvent_t begin,end;
    check(cudaEventCreate(&begin));check(cudaEventCreate(&end));
    for(int r=-6;r<24;r++)for(int i=0;i<modes;i++){
        int mode=((r+6)+(r%2==0?i:modes-i-1))%modes;
        check(cudaEventRecord(begin,st));
        for(int j=0;j<reps;j++)check(cudaGraphLaunch(execs[mode],st));
        check(cudaEventRecord(end,st));
        check(cudaEventSynchronize(end));
        float ms;
        check(cudaEventElapsedTime(&ms,begin,end));
        if(r>=0)printf("%u,%u,%u,%d,%s,%.6f\n",p,length,batch,r,names[mode],ms);
    }
    check(cudaEventDestroy(end));check(cudaEventDestroy(begin));
    for(int i=0;i<modes;i++)check(cudaGraphExecDestroy(execs[i]));
#endif
    check(cudaStreamDestroy(st));
}

int main(int argc,char** argv){
    try {
        if(argc!=5)return 1;
        check(cudaSetDevice(atoi(argv[1])));
        unsigned p=atoi(argv[2]),length=atoi(argv[3]),batch=atoi(argv[4]);
        if(length%3==0)benchmark<true>(p,length,batch);
        else benchmark<false>(p,length,batch);
    }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 2;}
}
