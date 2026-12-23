#include "opencl/ntt/mersenne.h"
#include <gmp.h>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
namespace ntt=ecm_opencl::ntt;
using Word=ntt::Word;

struct Integer {
    mpz_t value;
    Integer() {mpz_init(value);}
    ~Integer() {mpz_clear(value);}
    Integer(const Integer &)=delete;
    Integer &operator=(const Integer &)=delete;
};

void set(Integer &z,const Word *words,std::size_t size) {
    mpz_import(z.value,size,-1,sizeof(*words),0,32,words);
}

void check(ntt::Runtime &runtime,unsigned type,unsigned exponent,unsigned length,
           unsigned tile,std::size_t group,bool split,bool wide,bool radix5_pfa=false,bool edwards=false) {
    constexpr std::size_t batch=4;
    ntt::MersenneOptions options;
    options.exponent=exponent;
    options.length=length;
    options.type=type;
    options.pm1=wide;
    options.radix5_pfa=radix5_pfa;
    options.batch=batch;
    options.transform.work_group=group;
    options.transform.tile_bits=tile;
    options.transform.split_multiply=split;
    ntt::MersennePlan plan(runtime,options);
    const auto &shape=plan.shape();
    const std::size_t limbs=shape.limbs, stride=limbs+3, slot=batch*stride;
    constexpr std::size_t offset=2;
    constexpr Word marker=0x8000000000000000ULL;
    auto state=runtime.allocate(offset+3*slot);
    const ntt::MersenneView a{state,offset,stride},b{state,offset+slot,stride},out{state,offset+2*slot,stride};
    std::vector<Word> initial(state.words(),marker),result(state.words());
    const Word mask=(Word(1)<<((exponent-1)%32+1))-1;
    std::mt19937_64 random(8796+exponent);
    for (std::size_t row=0; row<batch; ++row) {
        auto *x=initial.data()+a.offset+row*stride;
        auto *y=initial.data()+b.offset+row*stride;
        for (std::size_t i=0; i<limbs; ++i) {
            x[i]=row==0 ? 0 : row==1 ? 0xffffffffULL : std::uint32_t(random());
            y[i]=row==1 ? 0xffffffffULL : row==2 ? x[i] : std::uint32_t(random());
        }
        x[limbs-1]&=mask;
        y[limbs-1]&=mask;
        if (row==1) {x[0]-=1; y[0]-=2;}
    }
    Integer mod,x,y,z,got;
    mpz_setbit(mod.value,exponent);
    mpz_sub_ui(mod.value,mod.value,1);
    using Op=void (ntt::MersennePlan::*)(ntt::MersenneView,ntt::MersenneView,ntt::MersenneView,std::size_t);
    using Expected=void (*)(mpz_ptr,mpz_srcptr,mpz_srcptr);
    struct Case {const char *name; Op device; Expected gmp; ntt::MersenneView rhs, dest;};
    const std::array<Case,6> cases{{
        {"add",&ntt::MersennePlan::add,mpz_add,b,out},
        {"subtract",&ntt::MersennePlan::subtract,mpz_sub,b,out},
        {"multiply",&ntt::MersennePlan::multiply,mpz_mul,b,out},
        {"square",&ntt::MersennePlan::multiply,mpz_mul,a,out},
        {"in-place multiply",&ntt::MersennePlan::multiply,mpz_mul,b,a},
        {"in-place subtract",&ntt::MersennePlan::subtract,mpz_sub,b,a},
    }};
    for (const auto &[name,operation,expected,rhs,dest]:cases) {
        runtime.upload(state,initial.data(),initial.size());
        (plan.*operation)(dest,a,rhs,batch);
        runtime.download(state,result.data(),result.size());
        for (std::size_t row=0; row<batch; ++row) {
            const auto zoffset=dest.offset+row*stride;
            set(x,initial.data()+a.offset+row*stride,limbs);
            set(y,initial.data()+rhs.offset+row*stride,limbs);
            expected(z.value,x.value,y.value);
            mpz_mod(z.value,z.value,mod.value);
            set(got,result.data()+zoffset,limbs);
            if (mpz_cmp(got.value,z.value))
                throw std::runtime_error(std::string(name)+" differs at type="+std::to_string(type)+
                                         " exponent="+std::to_string(exponent)+" row="+std::to_string(row));
            for (std::size_t i=0; i<limbs; ++i)
                if (result[zoffset+i]>>32) throw std::runtime_error("non-canonical residue limb");
            for (std::size_t i=limbs; i<stride; ++i)
                if (result[zoffset+i]!=marker) throw std::runtime_error("write outside of the residue view");
        }
    }
    runtime.upload(state,initial.data(),initial.size());
    const auto prepared=plan.prepare(b,batch);
    plan.multiply(out,a,prepared,batch);
    runtime.download(state,result.data(),result.size());
    for (std::size_t row=0; row<batch; ++row) {
        set(x,initial.data()+a.offset+row*stride,limbs);
        set(y,initial.data()+b.offset+row*stride,limbs);
        mpz_mul(z.value,x.value,y.value);
        mpz_mod(z.value,z.value,mod.value);
        set(got,result.data()+out.offset+row*stride,limbs);
        if (mpz_cmp(got.value,z.value)) throw std::runtime_error("prepared spectrum product differs");
    }
    if (edwards) {
        auto points=runtime.allocate(7*slot);
        std::vector<Word> coordinates(points.words(),marker), actual(points.words());
        std::array<ntt::MersenneView,3> xyz;
        std::array<ntt::MersenneView,4> output;
        for (std::size_t j=0;j<xyz.size();++j) {
            xyz[j]={points,j*slot,stride};
            for (std::size_t row=0;row<batch;++row) {
                const auto source=(j+row)%2 ? a.offset : b.offset;
                std::copy_n(initial.data()+source+row*stride,limbs,coordinates.data()+xyz[j].offset+row*stride);
            }
        }
        for (std::size_t j=0;j<output.size();++j) output[j]={points,(3+j)*slot,stride};
        runtime.upload(points,coordinates.data(),coordinates.size());
        if (!plan.multiply_group({{output[0],xyz[0],xyz[1]},{output[1],xyz[2],xyz[2]}},batch))
            throw std::runtime_error("requested grouped multiplication is unavailable");
        runtime.download(points,actual.data(),actual.size());
        for (std::size_t row=0;row<batch;++row) {
            set(x,coordinates.data()+xyz[0].offset+row*stride,limbs);
            set(y,coordinates.data()+xyz[1].offset+row*stride,limbs);
            set(z,coordinates.data()+xyz[2].offset+row*stride,limbs);
            mpz_mul(x.value,x.value,y.value);
            mpz_mul(z.value,z.value,z.value);
            for (std::size_t j=0;j<2;++j) {
                const auto expected=j==0 ? x.value : z.value;
                mpz_mod(expected,expected,mod.value);
                set(got,actual.data()+output[j].offset+row*stride,limbs);
                if (mpz_cmp(got.value,expected)) throw std::runtime_error("grouped multiplication differs");
            }
        }
        if (!plan.fuses_product() || !plan.edwards_double(output,xyz,batch))
            throw std::runtime_error("requested work-group fused Edwards kernels are unavailable");
        runtime.download(points,actual.data(),actual.size());
        Integer xx,yy,zz,expected;
        for (std::size_t row=0;row<batch;++row) {
            set(x,coordinates.data()+xyz[0].offset+row*stride,limbs);
            set(y,coordinates.data()+xyz[1].offset+row*stride,limbs);
            set(z,coordinates.data()+xyz[2].offset+row*stride,limbs);
            mpz_mul(xx.value,x.value,x.value); mpz_mul(yy.value,y.value,y.value); mpz_mul(zz.value,z.value,z.value);
            for (std::size_t j=0;j<output.size();++j) {
                if (j==0) {
                    mpz_mul(expected.value,x.value,y.value);
                    mpz_mul_2exp(expected.value,expected.value,1);
                } else if (j==2) {
                    mpz_sub(expected.value,xx.value,yy.value);
                } else {
                    mpz_add(expected.value,xx.value,yy.value);
                    if (j==3) {
                        mpz_sub(expected.value,expected.value,zz.value);
                        mpz_sub(expected.value,expected.value,zz.value);
                    }
                }
                mpz_mod(expected.value,expected.value,mod.value);
                set(got,actual.data()+output[j].offset+row*stride,limbs);
                if (mpz_cmp(got.value,expected.value))
                    throw std::runtime_error("fused Edwards doubling differs at slot="+std::to_string(j)+
                                             " type="+std::to_string(type)+" length="+std::to_string(length));
            }
        }
        // The no-T kernel preserves the fourth slot. The T variant writes all
        // four results and is used at nonzero NAF columns.
        Integer e,g,h,f;
        for (bool need_t:{false,true}) {
            runtime.upload(points,coordinates.data(),coordinates.size());
            if (!plan.edwards_point_double(output,xyz,batch,need_t))
                throw std::runtime_error("requested complete Edwards doubling is unavailable");
            runtime.download(points,actual.data(),actual.size());
            for (std::size_t row=0;row<batch;++row) {
                set(x,coordinates.data()+xyz[0].offset+row*stride,limbs);
                set(y,coordinates.data()+xyz[1].offset+row*stride,limbs);
                set(z,coordinates.data()+xyz[2].offset+row*stride,limbs);
                mpz_mul(xx.value,x.value,x.value); mpz_mul(yy.value,y.value,y.value); mpz_mul(zz.value,z.value,z.value);
                mpz_mul(e.value,x.value,y.value); mpz_mul_2exp(e.value,e.value,1);
                mpz_add(g.value,xx.value,yy.value); mpz_sub(h.value,xx.value,yy.value);
                mpz_sub(f.value,g.value,zz.value); mpz_sub(f.value,f.value,zz.value);
                const std::array<mpz_srcptr,4> left{e.value,g.value,f.value,e.value};
                const std::array<mpz_srcptr,4> right{f.value,h.value,g.value,h.value};
                for (std::size_t j=0;j<(need_t?4u:3u);++j) {
                    mpz_mul(expected.value,left[j],right[j]);
                    mpz_mod(expected.value,expected.value,mod.value);
                    set(got,actual.data()+output[j].offset+row*stride,limbs);
                    if (mpz_cmp(got.value,expected.value))
                        throw std::runtime_error("complete Edwards doubling differs at slot="+std::to_string(j)+
                                                 " type="+std::to_string(type)+" length="+std::to_string(length));
                }
                if (!need_t && actual[output[3].offset+row*stride]!=marker)
                    throw std::runtime_error("no-T Edwards kernel wrote the fourth coordinate");
            }
        }
    }
    std::cout<<"opencl_stage1_ntt_verified: type="<<type<<" exponent="<<exponent
             <<" length="<<shape.length<<" radix="<<shape.radix<<" radix5_pfa="<<shape.radix5_pfa
             <<" fused_product="<<plan.fuses_product()<<" fused_edwards="<<edwards
             <<" lifted_edwards="<<plan.lifts_edwards()
             <<" batch="<<batch<<'\n';
}
void check_global_group(ntt::Runtime &runtime,unsigned exponent,unsigned length,bool pfa) {
    constexpr std::size_t batch=2;
    ntt::MersenneOptions options;
    options.exponent=exponent;
    options.length=length;
    options.batch=3*batch;
    options.radix5_pfa=pfa;
    options.fused_product=false;
    ntt::MersennePlan plan(runtime,options);
    const std::size_t limbs=plan.shape().limbs,stride=limbs+3,slot=batch*stride;
    auto buffer=runtime.allocate(6*slot);
    std::array<ntt::MersenneView,6> views;
    for (std::size_t i=0;i<views.size();++i) views[i]={buffer,i*slot,stride};
    const Word mask=(Word(1)<<((exponent-1)%32+1))-1;
    std::mt19937_64 random(9781+exponent);
    std::vector<Word> inputs(buffer.words()),actual(buffer.words());
    for (std::size_t i=0;i<3;++i) for (std::size_t row=0;row<batch;++row) {
        auto *data=inputs.data()+views[i].offset+row*stride;
        for (std::size_t k=0;k<limbs;++k) data[k]=std::uint32_t(random());
        data[limbs-1]&=mask;
    }
    Integer modulus,a,b,product,result;
    mpz_setbit(modulus.value,exponent);
    mpz_sub_ui(modulus.value,modulus.value,1);
    for (bool square:{false,true}) {
        runtime.upload(buffer,inputs.data(),inputs.size());
        const auto &rhs=square ? views[0] : views[1];
        if (plan.multiply_group({{views[3],views[0],rhs},{views[5],views[2],views[2]}},batch))
            throw std::runtime_error("global grouped multiplication accepted noncontiguous output");
        if (!plan.multiply_group({{views[3],views[0],rhs},{views[4],views[1],views[1]},{views[5],views[2],views[2]}},batch))
            throw std::runtime_error("requested global group was not admitted");
        runtime.download(buffer,actual.data(),actual.size());
        for (std::size_t i=0;i<3;++i) for (std::size_t row=0;row<batch;++row) {
            set(a,inputs.data()+views[i].offset+row*stride,limbs);
            const auto &right=i==0 ? rhs : views[i];
            set(b,inputs.data()+right.offset+row*stride,limbs);
            mpz_mul(product.value,a.value,b.value);
            mpz_mod(product.value,product.value,modulus.value);
            set(result,actual.data()+views[3+i].offset+row*stride,limbs);
            if (mpz_cmp(product.value,result.value)) throw std::runtime_error("global grouped product differs");
        }
    }
    std::cout<<"opencl_stage1_ntt_group_verified: exponent="<<exponent<<" length="<<length<<" radix5_pfa="<<pfa<<'\n';
}
} // namespace

int main(int argc,char **argv) {
    try {
        ntt::Options options;
        if (argc>1) options.device=std::stoull(argv[1]);
        if (argc>2) options.resource_root=argv[2];
        ntt::Runtime runtime(options);
        check(runtime,0,32,8,3,32,false,false);
        check(runtime,1,32,2,3,32,false,false);
        check(runtime,1,33,2,3,32,true,false);
        check(runtime,1,1025,64,6,32,false,false);
        check(runtime,1,521,32,5,32,false,false,false,true);
        check(runtime,0,4253,512,4,64,false,false);
        check(runtime,1,19937,768,8,128,false,false);
        check(runtime,1,19938,768,7,128,false,false);
        check(runtime,1,19939,768,6,128,true,false);
        check(runtime,1,53249,2560,7,128,false,false);
        check(runtime,1,53249,2560,7,128,false,false,true);
        check(runtime,1,65537,2560,9,128,false,false);
        check(runtime,1,65537,2560,9,128,false,false,true);
        check(runtime,1,106497,5120,7,128,false,false,true);
        check(runtime,1,212993,10240,7,128,false,false,true);
        check(runtime,1,425985,20480,7,128,false,false,true);
        check(runtime,13,6912,512,8,128,false,false);
        check(runtime,13,127,512,9,128,false,false,false,true);
        check(runtime,20,5017,192,6,64,false,false);
        check(runtime,20,5003,192,6,64,false,false,false,true);
        check(runtime,20,5017,192,6,64,false,false,false,true);
        check(runtime,20,5208,192,6,64,false,false,false,true);
        check(runtime,20,19937,1024,10,128,false,false,false,true);
        check(runtime,21,25601,1024,9,128,false,false);
        check(runtime,12,128,4,3,32,false,true);
        check(runtime,12,193,4,3,32,false,true);
        check(runtime,12,42301,768,6,128,false,true);
        check_global_group(runtime,65537,2560,true);
        check_global_group(runtime,524287,32768,false);
        if (argc>3 && std::string(argv[3])=="--wide") {
            check(runtime,1,6000001,393216,10,128,false,true);
            check(runtime,12,6000001,196608,10,128,false,true);
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr<<"opencl_stage1_ntt_failed: "<<e.what()<<'\n';
        return 1;
    }
}
