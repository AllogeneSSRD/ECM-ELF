#include "../../src/cuda/stage1/ntt/crt32.cuh"
#include "../../src/common/curve/edwards.h"
#include "ecm/integer.h"
#include "ecm/stage1/scalar.h"
#include <charconv>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace ecm_mersenne_ntt::crt32;
using ecm_edwards::Integer;

void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

unsigned number(std::string_view s) {
    unsigned value = 0;
    const auto end = s.data() + s.size();
    const auto r = std::from_chars(s.data(),end,value);
    if (r.ec != std::errc{} || r.ptr != end) throw std::invalid_argument("expected unsigned number");
    return value;
}

template<class T>
struct Device {
    T* data = nullptr;
    explicit Device(size_t n) { if (n) check(cudaMalloc(&data,n*sizeof(T))); }
    explicit Device(const std::vector<T>& v) : Device(v.size()) {
        if (!v.empty()) check(cudaMemcpy(data,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    ~Device() { cudaFree(data); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

// Produce independent canonical rows, with deterministic dense and edge cases.
std::vector<uint32_t> make_input(layout::Shape shape, unsigned rows, unsigned variant, unsigned phase) {
    std::vector<uint32_t> out(size_t(rows) * shape.words);
    const uint32_t mask = UINT32_MAX >> ((32 - shape.p%32) % 32);
    uint32_t seed = 0x9e3779b9u + variant;
    for (unsigned i = 0; i < rows; ++i) {
        auto* row = out.data() + size_t(i)*shape.words;
        if (variant == UINT32_MAX) {
            row[0] = 1 + i % 3;
            continue;
        }
        const unsigned scenario = (phase + i) % 4;
        if (scenario == 1) {
            std::fill_n(row,shape.words,UINT32_MAX);
            row[0] -= 1 + i;
        } else if (scenario == 2) row[0] = i & 1;
        else {
            for (unsigned w = 0; w < shape.words; ++w) {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                row[w] = seed;
            }
            row[0] &= UINT32_MAX - 1;
        }
        row[shape.words-1] &= mask;
    }
    return out;
}

void verify(layout::Shape shape, const std::vector<uint32_t>& input,
            const std::vector<uint32_t>& output, bool fused, bool linear) {
    Integer mod, x, y, z, expected, actual, xx, yy, zz;
    mpz_setbit(mod.v,shape.p);
    mpz_sub_ui(mod.v,mod.v,1);
    auto read = [&](Integer& v, const std::vector<uint32_t>& records, unsigned i) {
        mpz_import(v.v,shape.words,-1,sizeof(uint32_t),0,0,records.data()+size_t(i)*shape.words);
    };
    auto compare = [&](unsigned curve, unsigned op) {
        if (!linear) mpz_mod(expected.v,expected.v,mod.v);
        const auto words = linear ? (2*shape.p + 31)/32 : shape.words;
        mpz_import(actual.v,words,-1,sizeof(uint32_t),0,0,output.data()+size_t(op*shape.curves+curve)*words);
        if (mpz_cmp(expected.v,actual.v))
            throw std::runtime_error("GMP mismatch at curve " + std::to_string(curve) +
                                     " output " + std::to_string(op) +
                                     " expected low word " + std::to_string(mpz_get_ui(expected.v)) +
                                     " actual low word " + std::to_string(mpz_get_ui(actual.v)));
    };
    for (unsigned i = 0; i < shape.curves; ++i) {
        read(x,input,i);
        read(y,input,shape.curves+i);
        mpz_mul(expected.v,x.v,y.v);
        if (fused) mpz_mul_2exp(expected.v,expected.v,1);
        compare(i,0);
        if (!fused) continue;
        read(z,input,2*shape.curves+i);
        mpz_mul(xx.v,x.v,x.v);
        mpz_mul(yy.v,y.v,y.v);
        mpz_mul(zz.v,z.v,z.v);
        mpz_mul_2exp(zz.v,zz.v,1);
        mpz_add(expected.v,xx.v,yy.v);
        mpz_sub(expected.v,expected.v,zz.v);
        compare(i,1);
        mpz_add(expected.v,xx.v,yy.v);
        compare(i,2);
        mpz_sub(expected.v,xx.v,yy.v);
        compare(i,3);
    }
}

// One zero column from the production Type20 fused path. Phase
// graphs replay one kernel on fixed inputs. Only the full graph chains points.
template<unsigned Length, unsigned BlockThreads>
void run_double(layout::Shape shape, Tables<Dual> tables, unsigned replays, unsigned seed) {
    const auto batch = shape.curves;
    const size_t stride = size_t(shape.words)*batch;
    const size_t smem = Length*sizeof(uint2), inverse_smem = smem + shape.words*sizeof(U);
    const auto host = make_input(shape,3*batch,seed,seed%4);
    Device<uint32_t> state(host), factors(4*stride);
    Device<uint2> spectrum(4ull*batch*Length), bias(Length);
    std::vector<uint32_t> maximum(shape.words,UINT32_MAX);
    maximum.back() >>= (32-shape.p%32)%32;
    const Device<uint32_t> all_max(maximum);
    cudaStream_t stream;
    cudaEvent_t start,stop;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    check(cudaStreamSynchronize(nullptr));
    forward<Dual,false,(Length % 3 == 0),true><<<1,BlockThreads,smem,stream>>>(bias.data,all_max.data,shape,tables);
    square_bias<Dual><<<1,threads,0,stream>>>(bias.data,Length);
    const auto step = [&](unsigned phase) {
        const auto transform = forward<Dual,false,(Length % 3 == 0),true,false,true,true,true,
                                       (Length == 768 || Length == 1024 ? Length : 0),BlockThreads>;
        if (!phase || phase == 1)
            transform<<<dim3(batch,3),BlockThreads,smem,stream>>>(spectrum.data,state.data,shape,tables,{{0,1,2}});
        if (!phase || phase == 2)
            inverse<Dual,false,(Length % 3 == 0),true,true,false,false,false,BlockThreads,false,false,Length>
                <<<dim3(batch,4),BlockThreads,inverse_smem,stream>>>(factors.data,spectrum.data,bias.data,shape,tables);
        if (!phase || phase == 3)
            transform<<<dim3(batch,4),BlockThreads,smem,stream>>>(spectrum.data,factors.data,shape,tables,{{0,1,2,3}});
        if (!phase || phase == 4)
            inverse<Dual,false,(Length % 3 == 0),false,true,false,true,false,BlockThreads,false,false,Length>
                <<<dim3(batch,3),BlockThreads,inverse_smem,stream>>>(state.data,spectrum.data,spectrum.data,shape,tables,
                                                             {{0,2,1}},{{1,3,2}});
    };
    step(0);
    check(cudaStreamSynchronize(stream));
    std::vector<uint32_t> first(4*stride), xyz(3*stride);
    check(cudaMemcpy(first.data(),factors.data,first.size()*4,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(xyz.data(),state.data,xyz.size()*4,cudaMemcpyDeviceToHost));
    verify(shape,host,first,true,false);
    std::vector<uint32_t> pair(2*stride);
    for (unsigned row = 0; row < 3; ++row) {
        constexpr unsigned left[] = {0,2,1}, right[] = {1,3,2};
        std::copy_n(first.data()+left[row]*stride,stride,pair.data());
        std::copy_n(first.data()+right[row]*stride,stride,pair.data()+stride);
        verify(shape,pair,{xyz.begin()+row*stride,xyz.begin()+(row+1)*stride},false,false);
    }
    constexpr unsigned columns = 16;
    const char* labels[] = {"double","xyz_forward","efgh_inverse","efgh_forward","xyz_inverse"};
    for (unsigned phase : {1u,2u,3u,4u,0u}) {
        if (!phase) check(cudaMemcpyAsync(state.data,host.data(),host.size()*4,cudaMemcpyHostToDevice,stream));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        for (unsigned i=0; i<columns; ++i) step(phase);
        check(cudaStreamEndCapture(stream,&graph));
        check(cudaGraphInstantiate(&exec,graph,0));
        check(cudaGraphLaunch(exec,stream));
        check(cudaEventRecord(start,stream));
        for (unsigned i=0; i<replays; ++i) check(cudaGraphLaunch(exec,stream));
        check(cudaEventRecord(stop,stream));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms,start,stop));
        std::printf("type20 p=%u batch=%u length=%u threads=%u phase=%s columns=%u us_per_column=%.6f\n",
                    shape.p,batch,Length,BlockThreads,labels[phase],columns*replays,1000.0*ms/(columns*replays));
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    check(cudaStreamDestroy(stream));
}

void edwards_add(mpz_t* out,const mpz_t* p,const mpz_t* q,mpz_srcptr d,mpz_srcptr modulus) {
    Integer a,b,c,z,e,f,g,h,tmp;
    const auto mul = [&](mpz_ptr v,mpz_srcptr x,mpz_srcptr y) {
        mpz_mul(v,x,y);
        mpz_mod(v,v,modulus);
    };
    mul(a.v,p[0],q[0]); mul(b.v,p[1],q[1]); mul(c.v,p[3],q[3]); mul(c.v,c.v,d);
    mul(z.v,p[2],q[2]);
    mpz_add(e.v,p[0],p[1]); mpz_add(tmp.v,q[0],q[1]);
    mul(e.v,e.v,tmp.v); mpz_sub(e.v,e.v,a.v); mpz_sub(e.v,e.v,b.v);
    mpz_sub(f.v,z.v,c.v); mpz_add(g.v,z.v,c.v); mpz_sub(h.v,b.v,a.v);
    mul(out[0],e.v,f.v); mul(out[1],g.v,h.v);
    mul(out[2],f.v,g.v); mul(out[3],e.v,h.v);
}

template<class F, bool Warp, bool Cubic, bool Radix4>
void run_naf(layout::Shape shape,Tables<F> tables,unsigned replays,std::string_view mode,
             const char* endpoints) {
    using V = typename F::value;
    constexpr unsigned window = 6, entries = 1u << (window-2), b1 = 256, sigma = 26;
    const size_t stride = size_t(shape.curves)*shape.words;
    const size_t plane = size_t(shape.curves)*shape.length;
    const size_t transform_smem = shape.length*sizeof(V), inverse_smem = transform_smem+shape.words*sizeof(U);
    Integer n,scalar;
    mpz_setbit(n.v,shape.p);
    mpz_sub_ui(n.v,n.v,1);
    if (!ecm_build_lcm_exponent(scalar.v,b1,48)) throw std::runtime_error("could not build Stage1 exponent");
    const EcmEdwardsNaf naf(scalar.v,window);
    std::vector<uint32_t> affine(2*entries*4*stride);
    ecm_edwards::Array expected(4*shape.curves);
    ecm_edwards::MersenneConstruction construction(n.v);
    for (unsigned curve = 0; curve < shape.curves; ++curve) {
        Integer d,a24,factor,inv,x,y,t,sum;
        ecm_edwards::Array base(4), double_base(4), odd(4), binary(4);
        const uint64_t seed = sigma + curve;
        if (ecm_edwards::construct(d.v,base[0],base[1],a24.v,factor.v,seed,n.v,&construction) !=
            ecm_edwards::Setup::Ready)
            throw std::runtime_error("unsuitable NAF curve sigma " + std::to_string(seed));
        mpz_set_ui(base[2],1);
        mpz_mul(base[3],base[0],base[1]);
        mpz_mod(base[3],base[3],n.v);
        for (unsigned j=0; j<4; ++j) mpz_set(odd[j],base[j]);
        edwards_add(double_base.data(),base.data(),base.data(),d.v,n.v);
        for (unsigned index = 0; index < entries; ++index) {
            if (!mpz_invert(inv.v,odd[2],n.v)) throw std::runtime_error("nonunit NAF dictionary denominator");
            mpz_mul(x.v,odd[0],inv.v); mpz_mod(x.v,x.v,n.v);
            mpz_mul(y.v,odd[1],inv.v); mpz_mod(y.v,y.v,n.v);
            for (unsigned sign = 0; sign < 2; ++sign) {
                if (sign && mpz_sgn(x.v)) mpz_sub(x.v,n.v,x.v);
                mpz_mul(t.v,x.v,y.v); mpz_mul(t.v,t.v,d.v); mpz_mod(t.v,t.v,n.v);
                mpz_add(sum.v,x.v,y.v); mpz_mod(sum.v,sum.v,n.v);
                const mpz_srcptr coordinates[] = {x.v,y.v,t.v,sum.v};
                for (unsigned j = 0; j < 4; ++j) {
                    auto* dst = affine.data()+(size_t(2*index+sign)*4+j)*stride+curve*shape.words;
                    mpz_export(dst,nullptr,-1,sizeof(uint32_t),0,0,coordinates[j]);
                }
            }
            if (index+1 < entries) edwards_add(odd.data(),odd.data(),double_base.data(),d.v,n.v);
        }
        mpz_set_ui(binary[1],1); mpz_set_ui(binary[2],1);
        for (size_t bit = mpz_sizeinbase(scalar.v,2); bit-- > 0;) {
            edwards_add(binary.data(),binary.data(),binary.data(),d.v,n.v);
            if (mpz_tstbit(scalar.v,bit)) edwards_add(binary.data(),binary.data(),base.data(),d.v,n.v);
        }
        if (!mpz_invert(inv.v,binary[2],n.v)) throw std::runtime_error("nonunit GMP endpoint");
        for (unsigned j = 0; j < 2; ++j) {
            mpz_mul(expected[4*curve+j],binary[j],inv.v);
            mpz_mod(expected[4*curve+j],expected[4*curve+j],n.v);
        }
    }
    Device<uint32_t> state(5*stride), products(4*stride), efg(4*stride);
    Device<V> spectrum(4*plane), dictionary(2*entries*4*plane), bias(shape.length);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    cudaEvent_t start,stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    {
        const Device<uint32_t> uploaded(affine);
        std::vector<uint32_t> all_max(shape.words,UINT32_MAX);
        all_max.back() >>= (32-shape.p%32)%32;
        const Device<uint32_t> all_max_device(all_max);
        check(cudaStreamSynchronize(nullptr));
        check(cudaEventRecord(start,stream));
        forward<F,Warp,Cubic,Radix4><<<2*entries*4*shape.curves,threads,transform_smem,stream>>>(
            dictionary.data,uploaded.data,shape,tables);
        forward<F,Warp,Cubic,Radix4><<<1,threads,transform_smem,stream>>>(
            bias.data,all_max_device.data,shape,tables);
        square_bias<F><<<1,threads,0,stream>>>(bias.data,shape.length);
        check(cudaEventRecord(stop,stream));
        check(cudaEventSynchronize(stop));
    }
    float dictionary_ms;
    check(cudaEventElapsedTime(&dictionary_ms,start,stop));
    const auto transform = [&](const uint32_t* input,unsigned count,layout::Indices indices) {
        forward<F,Warp,Cubic,Radix4,false,true><<<count*shape.curves,threads,transform_smem,stream>>>(
            spectrum.data,input,shape,tables,indices);
    };
    const auto multiply = [&](uint32_t* dst,const V* rhs,unsigned count,layout::Indices a,layout::Indices b) {
        inverse<F,Warp,Cubic,false,Radix4,false,true><<<dim3(shape.curves,count),threads,inverse_smem,stream>>>(
            dst,spectrum.data,rhs,shape,tables,a,b);
    };
    const auto finish_point = [&](unsigned count) {
        transform(efg.data,4,{{0,1,2,3}});
        multiply(state.data,spectrum.data,count,{{0,2,1,0}},{{1,3,2,3}});
    };
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    naf_identity<<<unsigned((4*stride+threads-1)/threads),threads,0,stream>>>(state.data,shape);
    for (unsigned column = naf.bits; column-- > 0;) {
        const int digit = naf.digit(column);
        transform(state.data,3,{{0,1,2}});
        inverse<F,Warp,Cubic,true,Radix4><<<dim3(shape.curves,4),threads,inverse_smem,stream>>>(
            efg.data,spectrum.data,bias.data,shape,tables);
        finish_point(digit ? 4 : 3);
        if (!digit) continue;
        point_sums<<<shape.curves,threads,0,stream>>>(state.data+4*stride,state.data,state.data,
                                                    shape,{{0}},{{1}},0);
        transform(state.data,4,{{0,1,3,4}});
        const unsigned index = unsigned(std::abs(digit)) - 1 + unsigned(digit < 0);
        multiply(products.data,dictionary.data+4*plane*index,4,{{0,1,2,3}},{{0,1,2,3}});
        point_sums<<<shape.curves,threads,0,stream>>>(state.data+4*stride,products.data,products.data,
                                                    shape,{{3}},{{0}},1);
        mixed_factors<<<dim3(shape.curves,4),threads,0,stream>>>(efg.data,state.data,products.data,shape);
        finish_point(3);
    }
    check(cudaStreamEndCapture(stream,&graph));
    check(cudaGraphInstantiate(&executable,graph,0));
    check(cudaGraphLaunch(executable,stream));
    check(cudaStreamSynchronize(stream));
    check(cudaEventRecord(start,stream));
    for (unsigned j=0; j<replays; ++j) check(cudaGraphLaunch(executable,stream));
    check(cudaEventRecord(stop,stream));
    check(cudaEventSynchronize(stop));
    float ms;
    check(cudaEventElapsedTime(&ms,start,stop));
    check(cudaGraphExecDestroy(executable)); check(cudaGraphDestroy(graph));
    check(cudaEventDestroy(start)); check(cudaEventDestroy(stop)); check(cudaStreamDestroy(stream));
    std::vector<uint32_t> output(3*stride);
    check(cudaMemcpy(output.data(),state.data,output.size()*sizeof(uint32_t),cudaMemcpyDeviceToHost));
    std::ofstream report;
    if (endpoints) {
        report.open(endpoints);
        if (!report) throw std::runtime_error("could not write NAF endpoints");
    }
    Integer z,inv,actual,denominator;
    for (unsigned curve=0; curve<shape.curves; ++curve) {
        const auto read = [&](unsigned j,mpz_ptr dst) {
            mpz_import(dst,shape.words,-1,sizeof(uint32_t),0,0,output.data()+j*stride+curve*shape.words);
        };
        read(2,z.v);
        if (!mpz_invert(inv.v,z.v,n.v)) throw std::runtime_error("nonunit CUDA endpoint");
        for (unsigned j=0; j<2; ++j) {
            read(j,actual.v);
            mpz_mul(actual.v,actual.v,inv.v); mpz_mod(actual.v,actual.v,n.v);
            if (mpz_cmp(actual.v,expected[4*curve+j]))
                throw std::runtime_error("NAF GMP mismatch at sigma " + std::to_string(sigma+curve));
        }
        if (endpoints) {
            mpz_ui_sub(denominator.v,1,actual.v);
            if (!mpz_invert(inv.v,denominator.v,n.v))
                throw std::runtime_error("nonunit Edwards-to-Montgomery endpoint denominator");
            mpz_add_ui(actual.v,actual.v,1);
            mpz_mul(actual.v,actual.v,inv.v);
            mpz_mod(actual.v,actual.v,n.v);
            report << sigma+curve << "\t" << ecm_edwards::hex(actual.v) << '\n';
        }
    }
    std::printf("mode=%.*s p=%u length=%u batch=%u op=naf iterations=%u milliseconds=%.6f "
                "us_per_batch=%.6f gmp_outputs=%u bpw=%u b1=%u window=%u columns=%u additions=%u "
                "dictionary_bytes=%llu dictionary_ms=%.6f\n",
        int(mode.size()),mode.data(),shape.p,shape.length,shape.curves,replays*naf.bits,double(ms),
        1000.0*ms/(replays*naf.bits),2*shape.curves,shape.bpw,b1,window,naf.bits,naf.additions,
        U(2*entries*4*plane*sizeof(V)),double(dictionary_ms));
}

template<class F, bool Warp, bool Cubic, bool Fused, bool Radix4 = false, bool Linear = false, bool Naf = false>
void run(layout::Shape shape, unsigned iterations, std::string_view mode, unsigned seed,
         const char* endpoints = nullptr) {
    using V = typename F::value;
    constexpr bool packed61 = std::is_same_v<F,Mersenne61>;
    U bound;
    if constexpr (Linear) {
        const U high = (U(1) << shape.bpw) - 1;
        bound = shape.digits * high * high;
    } else {
        const auto envelope = stage1::weighted_unsigned_bound(shape.p,shape.length);
        if (!envelope || *envelope > (F::modulus - 1)/(Fused ? 4 : 1))
            throw std::invalid_argument("coefficient bound exceeds modulus product");
        bound = *envelope;
    }
    const unsigned width = packed61 ? shape.length/2 : Cubic ? shape.length/3 : shape.length;
    unsigned log_width = 0;
    for (unsigned n = width; n > 1; n /= 2) ++log_width;
    const unsigned output_words = Linear ? (2*shape.p + 31)/32 : shape.words;
    const auto geometry = [&] {
        if constexpr (Linear) return linear_geometry(shape,output_words);
        else if constexpr (std::is_same_v<F,Gold>) return stage1::weighted_tables(shape.p,shape.length,1);
        else return stage1::weighted_geometry(shape.p,shape.length);
    }();
    std::vector<V> forward_weight, inverse_weight;
    if constexpr (Linear) {
        forward_weight.assign(shape.length,F::encode(F::encode(F::literal(1))));
        inverse_weight.assign(shape.length,F::reciprocal(F::literal(shape.length)));
    } else if constexpr (std::is_same_v<F,Mersenne61>) {
        unsigned exponent = 0;
        while (U(shape.length)*exponent%61 != shape.p%61) ++exponent;
        const U scale = gf61::pow61(width,gf61::m61-2);
        for (unsigned j = 0; j < shape.length; j += 2) {
            const auto inverse_shift = [&](unsigned i) {
                return (U(exponent)*i + 61 - geometry.digits[i].bit%61)%61;
            };
            const U a = inverse_shift(j), b = inverse_shift(j+1);
            forward_weight.push_back({(61-a)%61,(61-b)%61});
            inverse_weight.push_back({gf61::mul61(scale,1ull<<a),gf61::mul61(scale,1ull<<b)});
        }
    } else if constexpr (std::is_same_v<F,Gold>) {
        const U inv = F::reciprocal(shape.length);
        for (unsigned j = 0; j < shape.length; ++j) {
            forward_weight.push_back(geometry.digits[j].weight);
            inverse_weight.push_back(F::times(geometry.inverse[j],inv));
        }
    } else {
        weighted_pair_weights<F>(shape,geometry,forward_weight,inverse_weight);
    }
    const Device<V> fw(forward_weight), iw(inverse_weight);
    const Device<V> ft(twiddle<F>(width,false,Radix4)), it(twiddle<F>(width,true,Radix4));
    const auto outer = [&] {
        if constexpr (std::is_same_v<F,Mersenne61>) return gf61::roots61(width);
        else return cubic_table<F>(width,Cubic,false);
    }();
    const Device<V> fc(outer), ic(cubic_table<F>(width,Cubic,true));
    const Device<stage1::WeightedDigit> digits(geometry.digits);
    const Device<stage1::WeightedLimb> limbs(geometry.limbs);
    const Tables<F> tables{fw.data,iw.data,ft.data,it.data,fc.data,ic.data,digits.data,
                          {nullptr,nullptr,digits.data,limbs.data,geometry.wraps},width,log_width};
    if constexpr (std::is_same_v<F,Dual> && Fused && !Linear && Radix4) {
        if (mode == "type20") {
            switch (shape.length) {
            case 512:
                if (shape.curves >= 128) return run_double<512,128>(shape,tables,iterations,seed);
                return run_double<512,256>(shape,tables,iterations,seed);
            case 768: return run_double<768,256>(shape,tables,iterations,seed);
            case 1024: return run_double<1024,256>(shape,tables,iterations,seed);
            case 1536: return run_double<1536,256>(shape,tables,iterations,seed);
            case 2048: return run_double<2048,256>(shape,tables,iterations,seed);
            default: throw std::invalid_argument("unsupported Type20 double length");
            }
        }
    }
    if constexpr (Naf) {
        run_naf<F,Warp,Cubic,Radix4>(shape,tables,iterations,mode,endpoints);
        return;
    }
    constexpr unsigned inputs = Fused ? 3 : 2, outputs = Fused ? 4 : 1;
    const auto host = make_input(shape,inputs * shape.curves,seed,seed%4);
    const Device<uint32_t> input(host);
    const unsigned row = packed61 ? width : shape.length;
    const Device<V> spectrum(size_t(inputs)*shape.curves*row), bias(Fused ? row : 0);
    const Device<uint32_t> result(size_t(outputs)*shape.curves*output_words);
    const size_t transform_smem = row * sizeof(V);
    const size_t inverse_smem = transform_smem + output_words * sizeof(U);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(cudaDeviceSynchronize());
    if constexpr (std::is_same_v<F,Mersenne61>) {
        if (inverse_smem > 45056)
            check(cudaFuncSetAttribute(inverse61<Fused>,cudaFuncAttributeMaxDynamicSharedMemorySize,int(inverse_smem)));
    } else {
        if (transform_smem > 45056)
            check(cudaFuncSetAttribute(forward<F,Warp,Cubic,Radix4,Linear>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,int(transform_smem)));
        if (inverse_smem > 45056)
            check(cudaFuncSetAttribute(inverse<F,Warp,Cubic,Fused,Radix4,Linear>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize,int(inverse_smem)));
    }
    if constexpr (Fused) {
        std::vector<uint32_t> all_max(shape.words,UINT32_MAX);
        all_max.back() >>= (32 - shape.p%32) % 32;
        const Device<uint32_t> d(all_max);
        if constexpr (std::is_same_v<F,Mersenne61>) {
            forward61<<<1,threads,transform_smem,stream>>>(spectrum.data,d.data,shape,tables);
            square_bias61<<<1,threads,0,stream>>>(bias.data,spectrum.data,fc.data,width,log_width);
        } else {
            forward<F,Warp,Cubic,Radix4><<<1,threads,transform_smem,stream>>>(bias.data,d.data,shape,tables);
            square_bias<F><<<1,threads,0,stream>>>(bias.data,shape.length);
        }
        check(cudaStreamSynchronize(stream));
    }
    auto launch = [&] {
        if constexpr (std::is_same_v<F,Mersenne61>) {
            forward61<<<inputs*shape.curves,threads,transform_smem,stream>>>(spectrum.data,input.data,shape,tables);
            inverse61<Fused><<<dim3(shape.curves,outputs),threads,inverse_smem,stream>>>(
                result.data,spectrum.data,bias.data,shape,tables);
        } else {
            forward<F,Warp,Cubic,Radix4,Linear><<<inputs*shape.curves,threads,transform_smem,stream>>>(
                spectrum.data,input.data,shape,tables);
            inverse<F,Warp,Cubic,Fused,Radix4,Linear><<<dim3(shape.curves,outputs),threads,inverse_smem,stream>>>(
                result.data,spectrum.data,bias.data,shape,tables);
        }
    };
    launch();
    check(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    constexpr unsigned repeats = 8;
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    for (unsigned i = 0; i < repeats; ++i) launch();
    check(cudaStreamEndCapture(stream,&graph));
    check(cudaGraphInstantiate(&executable,graph,0));
    check(cudaGraphLaunch(executable,stream));
    check(cudaStreamSynchronize(stream));
    cudaEvent_t first,last;
    check(cudaEventCreate(&first));
    check(cudaEventCreate(&last));
    check(cudaEventRecord(first,stream));
    for (unsigned i = 0; i < iterations; ++i) check(cudaGraphLaunch(executable,stream));
    check(cudaEventRecord(last,stream));
    check(cudaEventSynchronize(last));
    float elapsed;
    check(cudaEventElapsedTime(&elapsed,first,last));
    check(cudaEventDestroy(last));
    check(cudaEventDestroy(first));
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
    std::vector<uint32_t> out(size_t(outputs)*shape.curves*output_words);
    check(cudaMemcpy(out.data(),result.data,out.size()*sizeof(uint32_t),cudaMemcpyDeviceToHost));
    verify(shape,host,out,Fused,Linear);
    std::printf("mode=%.*s p=%u length=%u batch=%u op=%s iterations=%u milliseconds=%.6f "
                "us_per_batch=%.6f gmp_outputs=%u coefficient_bound=%llu bpw=%u\n",
        int(mode.size()),mode.data(),shape.p,shape.length,shape.curves,Fused?"edwards":Linear?"linear":"mul",
        iterations*repeats,double(elapsed),1000.0*elapsed/(iterations*repeats),outputs*shape.curves,bound,shape.bpw);
}

template<bool Fused>
void dispatch(layout::Shape shape, unsigned iterations, std::string_view mode, unsigned seed, bool cubic) {
    if (mode == "crt") {
        if (cubic) run<Dual,false,true,Fused>(shape,iterations,mode,seed);
        else run<Dual,false,false,Fused>(shape,iterations,mode,seed);
    } else if (mode == "crt-warp") {
        if (cubic) run<Dual,true,true,Fused>(shape,iterations,mode,seed);
        else run<Dual,true,false,Fused>(shape,iterations,mode,seed);
    } else if (mode == "crt-radix4") {
        if (cubic) run<Dual,false,true,Fused,true>(shape,iterations,mode,seed);
        else run<Dual,false,false,Fused,true>(shape,iterations,mode,seed);
    } else if (mode == "q1") {
        if (12288 % shape.length) throw std::invalid_argument("q1 weighted root unavailable");
        if (cubic) run<SingleQ1,false,true,Fused,true>(shape,iterations,mode,seed);
        else run<SingleQ1,false,false,Fused,true>(shape,iterations,mode,seed);
    } else if (mode == "m61" && !cubic) {
        run<Mersenne61,false,false,Fused,true>(shape,iterations,mode,seed);
    } else if (!cubic && mode == "gold")
        run<Gold,true,false,Fused>(shape,iterations,mode,seed);
    else if (!cubic && mode == "gold-radix2")
        run<Gold,false,false,Fused>(shape,iterations,mode,seed);
    else throw std::invalid_argument("unsupported mode or Goldilocks mixed shape");
}

template<class F, bool NativeGold>
void dispatch_linear(unsigned p, unsigned length, unsigned batch, unsigned iterations,
                     std::string_view mode, unsigned seed) {
    constexpr unsigned max_length = sizeof(typename F::value)==sizeof(uint32_t) ? 16384 : 4096;
    for (unsigned b = 31; b; --b) {
        const unsigned d = (p+b-1)/b;
        const U high = (U(1) << b) - 1;
        if (high * high > (F::modulus - 1)/d) continue;
        unsigned n = length ? length : 128;
        if (!length) while (n < 2*d - 1) n *= 2;
        if (n < 2*d - 1 || n > max_length) continue;
        run<F,NativeGold,false,false,!NativeGold,true>({p,(p+31)/32,batch,n,b,d},iterations,mode,seed);
        return;
    }
    throw std::invalid_argument("linear convolution coefficients or padding exceed the requested geometry");
}
} // namespace

int main(int argc,char** argv) try {
    if (argc != 9 && !(argc == 10 && std::string_view(argv[6]) == "naf")) throw std::invalid_argument(
        "usage: probe DEVICE BITS LENGTH BATCH MODE mul|edwards|linear|naf|double GRAPH_REPLAYS SEED [NAF_ENDPOINTS_FILE]");
    const unsigned p = number(argv[2]), length = number(argv[3]), batch = number(argv[4]);
    const unsigned iterations = number(argv[7]);
    const std::string_view mode(argv[5]), op(argv[6]);
    const bool cubic = length % 3 == 0;
    const unsigned width = cubic ? length / 3 : length;
    if (p < 5000 || (op != "double" && p > 50000) || !batch || batch > 4096 || !iterations || iterations > 100000)
        throw std::invalid_argument("unsupported probe geometry");
    check(cudaSetDevice(int(number(argv[1]))));
    if (op == "linear") {
        if (length && (length < 128 || length > 16384 || (length & (length-1))))
            throw std::invalid_argument("invalid linear length");
        const auto seed = number(argv[8]);
        if (mode == "gold") dispatch_linear<Gold,true>(p,length,batch,iterations,mode,seed);
        else if (mode == "baby-koala") dispatch_linear<BabyKoala,false>(p,length,batch,iterations,mode,seed);
        else if (mode == "koala-teddy") dispatch_linear<KoalaTeddy,false>(p,length,batch,iterations,mode,seed);
        else if (mode == "baby") dispatch_linear<Baby,false>(p,length,batch,iterations,mode,seed);
        else throw std::invalid_argument("expected linear mode gold, baby, baby-koala or koala-teddy");
        return 0;
    }
    if (width < (cubic ? 64u : 128u) || length > (mode == "q1" ? 12288u : 4096u) || (width & (width-1)) ||
        length > p || p > 31*length)
        throw std::invalid_argument("unsupported probe geometry");
    const layout::Shape shape{p,(p+31)/32,batch,length,(p+length-1)/length,length};
    if (op == "double") {
        if (mode != "type20" || length < 512 || length > 2048 || p > ecm_stage1::edwards_crt_max_exp(20,length,0,true))
            throw std::invalid_argument("double requires type20 and a fused packing of 512 to 2048 points");
        if (cubic) run<Dual,false,true,true,true>(shape,iterations,mode,number(argv[8]));
        else run<Dual,false,false,true,true>(shape,iterations,mode,number(argv[8]));
    } else if (op == "naf") {
        const char* endpoints = argc == 10 ? argv[9] : nullptr;
        if (batch > 64 || length > 2048 || iterations > 16)
            throw std::invalid_argument("NAF probe supports at most 64 curves, 2048 points, and 16 replays");
        if (mode == "gold" && !cubic) run<Gold,true,false,true,false,false,true>(shape,iterations,mode,0,endpoints);
        else if (mode == "crt-radix4") {
            if (cubic) run<Dual,false,true,true,true,false,true>(shape,iterations,mode,0,endpoints);
            else run<Dual,false,false,true,true,false,true>(shape,iterations,mode,0,endpoints);
        } else throw std::invalid_argument("expected NAF mode gold or crt-radix4");
    } else if (op == "edwards") dispatch<true>(shape,iterations,mode,number(argv[8]),cubic);
    else if (op == "mul") dispatch<false>(shape,iterations,mode,number(argv[8]),cubic);
    else throw std::invalid_argument("expected mul, edwards, linear, naf or double");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr,"%s\n",error.what());
    return 1;
}
