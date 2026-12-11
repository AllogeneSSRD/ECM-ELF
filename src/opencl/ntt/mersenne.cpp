#include "mersenne.h"
#include "field.h"
#include "native.h"
#ifdef ECM_OPENCL_PRPLL
#include "prpll.h"
#endif
#include "ecm/stage1/ntt_sizes.h"
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <limits>
#include <utility>

namespace ecm_opencl::ntt {
namespace {
unsigned radix(unsigned length) {
    if (ecm_stage1::stage1_ntt_power_of_two(length)) return 1;
    if (length%3==0 && ecm_stage1::stage1_ntt_power_of_two(length/3)) return 3;
    if (ecm_stage1::stage1_ntt_supported_radix5(length)) return 5;
    throw std::invalid_argument("unsupported OpenCL Stage1 NTT length");
}
Word linear_bound(unsigned length, unsigned bits) {
    const Word mask=(Word(1)<<bits)-1;
    return length>(modulus-1)/mask/mask ? 0 : length*mask*mask;
}
std::size_t multiply_size(std::size_t a, std::size_t b) {
    if (b && a>std::numeric_limits<std::size_t>::max()/b)
        throw std::overflow_error("OpenCL Stage1 buffer size overflow");
    return a*b;
}
std::string read_source(const std::filesystem::path &path) {
    std::ifstream in(path,std::ios::binary);
    if (!in) throw std::runtime_error("cannot read OpenCL Stage1 source "+path.string());
    return {std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};
}
void checked(cl_int status, const char *where) {
    if (status!=CL_SUCCESS)
        throw std::runtime_error(std::string(where)+": OpenCL error "+std::to_string(status));
}
template<class... Args>
void arguments(cl_kernel kernel, const Args &...args) {
    cl_uint index=0;
    (checked(clSetKernelArg(kernel,index++,sizeof(args),&args),"Stage1 NTT argument"),...);
}
unsigned bit_length(Word n) {
    unsigned bits=0;
    for (;n;n>>=1) ++bits;
    return bits;
}

inline constexpr Word m61=(Word(1)<<61)-1;
Word reduce61(Word a) {
    const auto x=(a&m61)+(a>>61);
    return x>=m61 ? x-m61 : x;
}
Word mul61(Word a, Word b) {
    const Word lo=a*b, hi=product_high(a,b);
    return reduce61((lo&m61)+(lo>>61)+(hi<<3));
}
Word pow61(Word a, Word n) {
    Word r=1;
    for (;n;n>>=1,a=mul61(a,a)) if (n&1) r=mul61(r,a);
    return r;
}
Word add61(Word a, Word b) {
    const Word x=a+b;
    return x>=m61 ? x-m61 : x;
}
Word sub61(Word a, Word b) {return a-b+(a<b ? m61 : 0);}
using M61Pair=std::array<Word,2>;
M61Pair times61(M61Pair a, M61Pair b) {
    const Word ac=mul61(a[0],b[0]), bd=mul61(a[1],b[1]);
    const Word cross=mul61(add61(a[0],a[1]),add61(b[0],b[1]));
    return {sub61(ac,bd),sub61(sub61(cross,ac),bd)};
}
M61Pair pow61(M61Pair a, Word n) {
    M61Pair r={1,0};
    for (;n;n>>=1,a=times61(a,a)) if (n&1) r=times61(r,a);
    return r;
}
} // namespace

MersenneShape mersenne_shape(const MersenneOptions &options) {
#ifdef ECM_OPENCL_PRPLL
    if (options.type==71 || options.type==74) return prpll_shape(options);
#endif
    const unsigned exponent=options.exponent;
    const unsigned maximum=options.pm1 ? ecm_stage1::pm1_ntt_max_exponent : ecm_stage1::stage1_ntt_max_exponent;
    if (exponent<ecm_stage1::stage1_ntt_min_exponent || exponent>maximum)
        throw std::invalid_argument("OpenCL Stage1 NTT exponent is out of range");
    MersenneShape result;
    result.exponent=exponent;
    result.limbs=(exponent+31)/32;
    result.type=options.type;
    if (ecm_stage1::edwards_crt_modulus(options.type)) {
        const auto pack=ecm_stage1::edwards_crt_packing(options.type,exponent,options.length,options.digit_bits);
        if (!pack) throw std::invalid_argument("unsafe OpenCL CRT NTT length or digit width");
        result.length=pack->length;
        result.digit_bits=pack->bpw;
        result.digits=pack->digits;
        result.coefficient_bound=pack->bound;
    } else if (options.type==0) {
        if (options.digit_bits && (options.digit_bits<16 || options.digit_bits>31))
            throw std::invalid_argument("OpenCL linear NTT digit width must be in 16..31");
        const unsigned initial=options.digit_bits ? options.digit_bits : 31;
        const unsigned last=options.digit_bits ? options.digit_bits : 16;
        for (unsigned bits=initial; bits>=last; --bits) {
            const unsigned digits=(exponent+bits-1)/bits;
            const Word bound=linear_bound(digits,bits);
            if (!bound || (options.length && options.length<2*digits+1)) continue;
            result.digit_bits=bits;
            result.digits=digits;
            result.coefficient_bound=bound;
            break;
        }
        if (!result.digit_bits) throw std::invalid_argument("unsafe OpenCL linear NTT length or digit width");
        unsigned length=options.length;
        if (!length) for (length=2;length<2*result.digits+1;length*=2) {}
        if (!ecm_stage1::stage1_ntt_power_of_two(length) || length>ecm_stage1::stage1_ntt_max_length)
            throw std::invalid_argument("OpenCL linear NTT requires a supported power-of-two length");
        result.length=length;
    } else if (options.type==12) {
        if (!options.pm1 || exponent<128)
            throw std::invalid_argument("OpenCL NTT type 12 requires a P-1 exponent of 128 to 20971520");
        auto accept=[&](unsigned length) {
            if (length<4 || length>exponent || length>ecm_stage1::pm1_ntt_max_length ||
                !(ecm_stage1::stage1_ntt_power_of_two(length) || ecm_stage1::stage1_ntt_radix3(length)))
                return false;
            const unsigned bits=(exponent+length-1)/length;
            const unsigned coefficient_bits=2*bits+1+ecm_stage1::stage1_ntt_length_log(length-1)+1;
            if (coefficient_bits>124 || (options.digit_bits && bits>options.digit_bits)) return false;
            result.length=result.digits=length;
            result.digit_bits=bits;
            result.coefficient_bits=coefficient_bits;
            return true;
        };
        if (options.length) accept(options.length);
        else for (unsigned width=4; width<=ecm_stage1::pm1_ntt_max_length; width*=2)
            if (accept(width) || accept(width+width/2)) break;
        if (!result.length) throw std::invalid_argument("unsafe OpenCL type 12 NTT length or digit width");
    } else if (options.type==1) {
        auto try_length=[&](unsigned length) {
            if (length<2 || length>exponent ||
                exponent>ecm_stage1::ntt_max_exp(length,true,options.tight_weighted_bound,options.pm1))
                return false;
            const unsigned bits=(exponent+length-1)/length;
            if (bits>31 || (options.digit_bits && bits>options.digit_bits)) return false;
            const auto bound=ecm_stage1::weighted_coefficient_bound(exponent,length,modulus);
            if (!bound || (!options.tight_weighted_bound && !linear_bound(2*length,bits))) return false;
            result.length=length;
            result.digit_bits=bits;
            result.digits=length;
            result.coefficient_bound=*bound;
            return true;
        };
        if (options.length) try_length(options.length);
        else {
            const unsigned maximum_length=options.pm1 ? ecm_stage1::pm1_ntt_max_length : ecm_stage1::stage1_ntt_max_length;
            for (unsigned width=2;!result.length && width<=maximum_length;width*=2) {
                const unsigned cubic=3*(width/4), radix5=5*(width/8);
                if (options.pm1 && exponent>ecm_stage1::stage1_ntt_max_exponent &&
                    ecm_stage1::stage1_ntt_radix3(cubic) && try_length(cubic)) break;
                if (radix5<=ecm_stage1::stage1_ntt_mixed_limit &&
                    ecm_stage1::stage1_ntt_supported_radix5(radix5) && try_length(radix5)) break;
                try_length(width);
            }
        }
        if (!result.length) throw std::invalid_argument("unsafe OpenCL weighted NTT length or digit width");
    } else {
        throw std::invalid_argument("unsupported OpenCL Stage1 NTT type "+std::to_string(options.type));
    }
    result.radix=radix(result.length);
    result.radix5_pfa=options.radix5_pfa && result.radix==5;
    if (!result.coefficient_bits) result.coefficient_bits=bit_length(result.coefficient_bound);
    return result;
}

struct MersenneState {
    Runtime runtime;
    MersenneShape shape;
    std::unique_ptr<Plan> transform;
#ifdef ECM_OPENCL_PRPLL
    std::unique_ptr<PrpllPlan> prpll;
#endif
    Buffer a, b, geometry, weights, inverse_weights, outer_roots, sums, headers, edwards_bias, local_spans;
    Buffer local_inverse_weights, tile_inverse_weights;
    Buffer prime_a, prime_b, prime_root, prime_weight, prime_inverse;
    cl_program program=nullptr;
    cl_kernel pack=nullptr, outer=nullptr, cubic_product=nullptr, gather=nullptr, product_local=nullptr;
    cl_kernel edwards_local=nullptr, square_bias=nullptr, product_group=nullptr, pack_group=nullptr;
    cl_kernel normalize=nullptr, reduce_short=nullptr, reduce_segmented=nullptr, addsub=nullptr, finish_carry=nullptr;
    cl_kernel prime_global=nullptr, prime_global4=nullptr, prime_tile=nullptr, prime_product=nullptr;
    unsigned width=0, cubic_shift=0, segments=0, tail_bits=0, coefficient_bits=0;
    unsigned prime_tile_size=0;
    unsigned fused_pack=0;
    bool lift_type20=false, fused_edwards_point=false;
    Word inverse_gold=0, prime_radix3_delta=0;
    std::size_t group=0, batch=0, carry_cache=0;

    MersenneState(Runtime &r, MersenneShape s):runtime(r),shape(std::move(s)) {}
    ~MersenneState() {
        try {runtime.finish();} catch (...) {}
        for (auto kernel:{pack,pack_group,outer,cubic_product,gather,product_local,product_group,edwards_local,square_bias,
                          normalize,reduce_short,reduce_segmented,addsub,finish_carry,
                          prime_global,prime_global4,prime_tile,prime_product})
            if (kernel) clReleaseKernel(kernel);
        if (program) clReleaseProgram(program);
    }
    void upload(Buffer &buffer, const std::vector<Word> &values) {
        buffer=runtime.allocate(values.size());
        runtime.upload(buffer,values.data(),values.size());
    }
    cl_kernel kernel(const char *name,bool optional=false) {
        cl_int status=0;
        const auto value=clCreateKernel(program,name,&status);
        checked(status,name);
        try {
            std::size_t limit=0;
            cl_ulong local=0;
            const auto device=NativeAccess::device(runtime);
            checked(clGetKernelWorkGroupInfo(value,device,CL_KERNEL_WORK_GROUP_SIZE,sizeof(limit),&limit,nullptr),name);
            checked(clGetKernelWorkGroupInfo(value,device,CL_KERNEL_LOCAL_MEM_SIZE,sizeof(local),&local,nullptr),name);
            if (group>limit || local>runtime.device().local_bytes) {
                if (optional) {
                    clReleaseKernel(value);
                    return nullptr;
                }
                throw std::runtime_error(std::string(name)+": Stage1 work-group exceeds kernel resource limit");
            }
        } catch (...) {
            clReleaseKernel(value);
            throw;
        }
        return value;
    }
    void launch(cl_kernel kernel, std::size_t items, std::size_t rows) {
        const auto items_rounded=(items+group-1)/group*group;
        const std::size_t global[]={items_rounded,rows}, local[]={group,1};
        checked(clEnqueueNDRangeKernel(NativeAccess::queue(runtime),kernel,2,nullptr,global,local,0,nullptr,nullptr),
                "Stage1 NTT launch");
    }
};

namespace {
void create_weights(MersenneState &state, const TransformField &field, bool cubic, bool point_tile) {
    const auto &s=state.shape;
    const Word one=field.literal(1);
    if (!s.weighted()) {
        state.upload(state.geometry,{0});
        state.upload(state.weights,{field.encode(field.encode(one))});
        state.upload(state.inverse_weights,{one});
        state.local_inverse_weights=state.inverse_weights;
        return;
    }
    const Word two=field.literal(2);
    const unsigned small=s.exponent/s.length;
    Word base;
    if (field.p) {
        constexpr unsigned weight_length=12288;
        if (weight_length%s.length) throw std::logic_error("unsupported CRT weight length");
        base=field.inverse(field.power(TransformField::pair(field.ap,field.aq),Word(weight_length/s.length)*s.exponent));
    } else {
        constexpr Word h=(modulus-1)/192;
        const unsigned root_length=cubic ? state.width : s.length;
        const unsigned power=cubic ? (192-((s.exponent+root_length*state.cubic_shift)/3)%192) : s.exponent;
        if (h%root_length) throw std::logic_error("unsupported Goldilocks weight length");
        const Word target=field.power(two,power), generator=field.power(7,h);
        Word r=1, index=0;
        for (; index<192 && r!=target; ++index) r=field.times(r,generator);
        if (index==192) throw std::logic_error("missing Goldilocks weight root");
        base=field.power(7,(h/root_length)*index);
        if (!cubic) base=field.inverse(base);
    }
    const Word step0=field.times(field.power(two,small),base), step1=field.times(step0,two);
    const Word forward_steps[]={step0,step1}, inverse_steps[]={field.inverse(step0),field.inverse(step1)};
    const Word wrap=field.power(two,state.cubic_shift), inverse_wrap=field.inverse(wrap);
    Word w=one, iw=one;
    std::vector<Word> geometry(s.length), forward(s.length), inverse(s.length);
    const auto start=[&](unsigned j) {return unsigned((Word(s.exponent)*j+s.length-1)/s.length);};
    for (unsigned j=0; j<s.length; ++j) {
        const unsigned position=start(j), width=start(j+1)-position;
        geometry[j]=position|(Word(width)<<32);
        forward[j]=field.encode(field.encode(w));
        inverse[j]=iw;
        w=field.times(w,forward_steps[width-small]);
        iw=field.times(iw,inverse_steps[width-small]);
        if (cubic && j%3==2) {
            w=field.times(w,wrap);
            iw=field.times(iw,inverse_wrap);
        }
    }
    state.upload(state.geometry,geometry);
    state.upload(state.weights,forward);
    state.upload(state.inverse_weights,inverse);
    state.local_inverse_weights=state.inverse_weights;
    if (s.type==1 && (state.product_local || state.product_group || state.edwards_local)) {
        // The local inverse is unnormalized. Its deweight table can absorb
        // the radix-2 scale and the inverse PFA's scale in one multiplication.
        const auto normalization=field.inverse(s.radix5_pfa ? s.length : state.width);
        for (auto &value:inverse) value=field.times(value,normalization);
        state.upload(state.local_inverse_weights,inverse);
    }
    if (point_tile && s.length <= 384 && ((s.type==1 && s.radix==1) || s.type==20 || s.type==21)) {
        if (s.type==1 && (state.product_local || state.product_group || state.edwards_local)) {
            state.tile_inverse_weights=state.local_inverse_weights;
        } else {
            const auto normalization=field.inverse(field.literal(state.width));
            for (auto &value:inverse) value=field.times(value,normalization);
            state.upload(state.tile_inverse_weights,inverse);
        }
    }
}

void create_outer_roots(MersenneState &state, const TransformField &field) {
    const auto &s=state.shape;
    const unsigned width=state.width, r=s.radix;
    const Word one=field.literal(1), omega=field.root(s.length);
    const Word inverse=field.inverse(omega), scale=field.inverse(field.literal(r));
    if (s.radix5_pfa) {
        const auto add=[](Word a,Word b) {
            const Word sum=a+b;
            return sum<a || sum>=modulus ? sum-modulus : sum;
        };
        const auto sub=[](Word a,Word b) {return a>=b ? a-b : a+(modulus-b);};
        constexpr Word half=modulus/2+1;
        std::vector<Word> table;
        for (auto root:{field.power(omega,width),field.power(inverse,width)}) {
            const Word w2=gold_product(root,root), w3=gold_product(w2,root), w4=gold_product(w3,root);
            const Word a=gold_product(add(root,w4),half), b=gold_product(add(w2,w3),half);
            const Word c=gold_product(sub(root,w4),half), d=gold_product(sub(w2,w3),half);
            table.insert(table.end(),{b,sub(a,b),c,sub(d,c),add(c,d),table.empty() ? one : scale});
        }
        state.upload(state.outer_roots,table);
        return;
    }
    const auto stride=s.length+r;
    std::vector<Word> table(2*stride);
    for (unsigned direction=0; direction<2; ++direction) {
        auto *row=table.data()+direction*stride;
        const Word root=direction ? inverse : omega, unit=field.power(root,width);
        Word w=one;
        for (unsigned t=0; t<r; ++t) {
            row[t]=field.encode(w);
            w=field.times(w,unit);
        }
        Word column=one;
        for (unsigned j=0; j<width; ++j) {
            w=direction ? scale : one;
            for (unsigned t=0; t<r; ++t) {
                row[r+j*r+t]=field.encode(w);
                w=field.times(w,column);
            }
            column=field.times(column,root);
        }
    }
    state.upload(state.outer_roots,table);
}

void create_m61_tables(MersenneState &p) {
    const auto &s=p.shape;
    const auto width=p.width/2;
    // Deweighting also normalizes the inverse half-length NTT and the PFA planes.
    const Word one=1, scale=pow61(s.length/2,m61-2);
    p.inverse_gold=pow61(reduce61(modulus),m61-2);
    if (s.radix==3) {
        for (Word base=2;base<64;++base) {
            const Word root=pow61(base,(m61-1)/3);
            if (root==1) continue;
            const Word difference=root+m61-mul61(root,root);
            const Word delta=difference>=m61 ? difference-m61 : difference;
            p.prime_radix3_delta=(delta+(delta&1)*m61)/2;
            break;
        }
        if (!p.prime_radix3_delta) throw std::runtime_error("M61 radix-3 root unavailable");
    }
    unsigned rate=0;
    while ((Word(s.length)*rate)%61!=s.exponent%61) ++rate;
    std::vector<Word> forward(s.length), inverse(s.length);
    for (unsigned j=0; j<s.length; ++j) {
        const Word position=(Word(s.exponent)*j+s.length-1)/s.length;
        const unsigned e=unsigned((position%61+61-(Word(rate)*j)%61)%61);
        forward[j]=e;
        inverse[j]=mul61(scale,one<<((61-e)%61));
    }
    M61Pair generator;
    for (unsigned y=1;;++y) {
        generator=pow61(M61Pair{2,y},m61-1);
        if (pow61(generator,Word(1)<<60)==M61Pair{m61-1,0}) break;
        if (y==63) throw std::runtime_error("M61 norm-one root unavailable");
    }
    const auto root=pow61(generator,(Word(1)<<61)/width);
    M61Pair value={1,0};
    std::vector<Word> roots(width);
    for (unsigned i=0; i<width/2; ++i) {
        roots[2*i]=value[0];
        roots[2*i+1]=value[1];
        value=times61(value,root);
    }
    p.upload(p.prime_root,roots);
    p.upload(p.prime_weight,forward);
    p.upload(p.prime_inverse,inverse);
}

void create_local_spans(MersenneState &p) {
    const auto &s=p.shape;
    const bool weighted=s.weighted();
    const unsigned wraps=weighted && s.exponent>=64 ? 2 : 3;
    const unsigned coefficient_bits=std::min(64u,p.coefficient_bits+(p.edwards_local ? 2 : 0));
    const unsigned reach=coefficient_bits-1;
    const unsigned support=weighted ? s.length : 2*s.digits-1;
    const auto lower=[&](unsigned bit) {
        if (!weighted) return std::min(support,(bit+s.digit_bits-1)/s.digit_bits);
        if (!bit) return 0u;
        return bit>=s.exponent ? s.length : unsigned(Word(bit-1)*s.length/s.exponent)+1;
    };
    std::vector<Word> spans;
    spans.reserve(std::size_t(wraps)*s.limbs);
    for (unsigned i=0;i<s.limbs;++i) {
        const unsigned bit=32*i,width=std::min(32u,s.exponent-bit);
        for (unsigned wrap=0;wrap<wraps;++wrap) {
            const unsigned low=bit+wrap*s.exponent;
            const unsigned first=lower(low>reach ? low-reach : 0);
            spans.push_back(first|(Word(lower(low+width))<<32));
        }
    }
    p.upload(p.local_spans,spans);
}
} // namespace

MersennePlan::MersennePlan(Runtime &runtime, const MersenneOptions &options)
    :state_(std::make_shared<MersenneState>(runtime,mersenne_shape(options))) {
    auto &p=*state_;
    const auto &s=p.shape;
    const bool prpll=s.type==71 || s.type==74, crt61=s.type==12;
    const bool cubic=(s.type==1 || crt61) && s.radix==3;
    auto transform=options.transform;
    p.batch=options.batch;
    p.group=std::min<std::size_t>(transform.work_group,256);
    if (!p.batch || !p.group || (p.group&(p.group-1)) || p.group>runtime.device().max_work_group)
        throw std::invalid_argument("invalid OpenCL Stage1 batch or work-group");
    p.width=s.length/s.radix;
    transform.log2_length=ecm_stage1::stage1_ntt_length_log(p.width);
    const auto tile_layers=std::min(transform.tile_bits,transform.log2_length);
    const bool fused_product=options.fused_product && !prpll && !crt61 &&
        tile_layers==transform.log2_length && s.limbs<=s.length &&
        2ull*s.length*sizeof(Word)+p.group*sizeof(cl_uint)<=runtime.device().local_bytes;
    const bool grouped_global=options.grouped_global && !fused_product && !prpll && !crt61 && p.batch>1;
    const auto crt_modulus=ecm_stage1::edwards_crt_modulus(s.type);
    const Word field_modulus=crt_modulus ? crt_modulus : modulus;
    const bool ordinary_edwards=s.coefficient_bound<=(field_modulus-1)/4;
    const bool shared_type20=options.crt_double_shared && s.type==20 && !ordinary_edwards;
    const bool fused_edwards=options.fused_edwards && fused_product && !options.pm1 && !cubic &&
        (ordinary_edwards || shared_type20) &&
        5ull*s.length*sizeof(Word)+p.group*sizeof(cl_uint)<=runtime.device().local_bytes;
    p.lift_type20=fused_edwards && shared_type20 && s.coefficient_bound>(field_modulus-1)/2;
    p.fused_edwards_point=fused_edwards && options.fused_edwards_point;
    if (options.fused_pack && !prpll && !crt61 && (s.radix==1 || cubic) && tile_layers<=12) {
        const unsigned tile_width=1u<<tile_layers;
        p.fused_pack=p.width==tile_width ? 3 : transform.radix4 && p.width>=4*tile_width ? 2 : 1;
    }
    p.tail_bits=(s.exponent-1)%32+1;
    p.segments=unsigned((s.limbs+p.group-1)/p.group);
    p.coefficient_bits=options.tight_weighted_bound || crt61 ? s.coefficient_bits : 64;
    if (options.fused_carry && !prpll && !crt61 && s.length>64) {
        const unsigned step=s.weighted() ? s.exponent/s.length : s.digit_bits;
        const auto bits=32*(p.group+1)+p.coefficient_bits;
        const auto cache=std::min<std::size_t>((bits+step-1)/step+1,s.length)*sizeof(Word);
        if (cache+p.group*(sizeof(Word)+sizeof(cl_uint))<=runtime.device().local_bytes) p.carry_cache=cache;
    }
    p.headers=runtime.allocate(multiply_size(p.segments,p.batch));
    const TransformField field(prpll || crt61 ? 0 : s.type);
    const auto root=std::filesystem::path(NativeAccess::resource_root(runtime));
    auto source=read_source(root/"goldilocks.clh");
    if (p.fused_pack || fused_product) source+="\n#line 1 \"transform.cl\"\n"+read_source(root/"transform.cl");
    if (crt61) source+="\n#line 1 \"m61.clh\"\n"+read_source(root/"m61.clh");
    source+="\n#line 1 \"mersenne.cl\"\n"+read_source(root/"mersenne.cl");
    const auto flags="-cl-std=CL1.2 -DECM_NTT_SPLIT_MUL="+std::to_string(transform.split_multiply)+
        " -DECM_MERSENNE_GROUP="+std::to_string(p.group)+
        " -DECM_MERSENNE_RADIX="+std::to_string(s.radix)+
        " -DECM_MERSENNE_PFA5="+std::to_string(s.radix5_pfa)+
        " -DECM_MERSENNE_WEIGHTED="+std::to_string(s.weighted())+
        " -DECM_MERSENNE_CUBIC="+std::to_string(cubic)+
        " -DECM_MERSENNE_FUSED_PACK="+std::to_string(p.fused_pack)+
        " -DECM_MERSENNE_FUSED_PRODUCT="+std::to_string(fused_product)+
        " -DECM_MERSENNE_GROUPED_GLOBAL="+std::to_string(grouped_global)+
        " -DECM_MERSENNE_EDWARDS_LOCAL="+std::to_string(fused_edwards)+
        " -DECM_MERSENNE_EDWARDS_POINT="+std::to_string(p.fused_edwards_point)+
        " -DECM_MERSENNE_SHARED_TYPE20="+std::to_string(shared_type20)+
        " -DECM_MERSENNE_LIFT_TYPE20="+std::to_string(p.lift_type20)+
        " -DECM_MERSENNE_FUSED_CARRY="+std::to_string(p.carry_cache!=0)+
        " -DECM_NTT_HELPERS_ONLY -DECM_NTT_TILE_BITS="+std::to_string(tile_layers)+
        " -DECM_NTT_RADIX4="+std::to_string(transform.radix4)+
        " -DECM_MERSENNE_CRT61="+std::to_string(crt61)+field.build_options(p.width);
    if ((fused_edwards || p.carry_cache) && p.group >= 32 && NativeAccess::supports_warp32(runtime)) {
        try {
            p.program=NativeAccess::program(runtime,source,flags+" -DECM_MERSENNE_WARP_CARRY=1");
        } catch (const std::runtime_error &) {
            // Keep the portable carry if this driver rejects NVIDIA inline PTX.
        }
    }
    if (!p.program) p.program=NativeAccess::program(runtime,source,flags);
    if (fused_product) {
        p.product_local=p.kernel("ecm_mersenne_product_local",true);
        p.product_group=p.kernel("ecm_mersenne_product_group",true);
    }
    if (grouped_global) p.pack_group=p.kernel("ecm_mersenne_pack_group",true);
    if (fused_edwards) p.edwards_local=p.kernel("ecm_mersenne_edwards_local",true);
    if (p.edwards_local) p.square_bias=p.kernel("ecm_mersenne_square_bias");
    p.addsub=p.kernel("ecm_mersenne_addsub");
    if (p.segments>1) p.finish_carry=p.kernel("ecm_mersenne_finish");
#ifdef ECM_OPENCL_PRPLL
    if (prpll) {
        p.prpll=std::make_unique<PrpllPlan>(runtime,options,s);
        return;
    }
#endif
    transform.field_type=crt61 ? 1 : s.type;
    p.transform=std::make_unique<Plan>(runtime,transform);
    p.a=runtime.allocate(multiply_size(s.length,p.batch));
    p.b=runtime.allocate(multiply_size(s.length,p.batch));
    if (crt61) {
        p.prime_a=runtime.allocate(multiply_size(s.length,p.batch));
        p.prime_b=runtime.allocate(multiply_size(s.length,p.batch));
        p.prime_tile_size=std::min(p.width/2,1u<<p.transform->tile_bits());
        while (p.prime_tile_size*2*sizeof(Word)>runtime.device().local_bytes) p.prime_tile_size/=2;
        if (p.prime_tile_size<2) throw std::runtime_error("M61 transform exceeds device local memory");
        p.prime_global=p.kernel("ecm_m61_global");
        if (transform.radix4) p.prime_global4=p.kernel("ecm_m61_global4",true);
        p.prime_tile=p.kernel("ecm_m61_tile");
        p.prime_product=p.kernel("ecm_m61_product");
        create_m61_tables(p);
    }
    if (p.carry_cache) {
        p.reduce_segmented=p.kernel("ecm_mersenne_reduce_segmented");
        checked(clSetKernelArg(p.reduce_segmented,15,p.carry_cache,nullptr),"fused Stage1 carry cache");
    } else if (p.segments>1) {
        p.sums=runtime.allocate(multiply_size(s.limbs,p.batch));
        p.gather=p.kernel("ecm_mersenne_sums");
        p.normalize=p.kernel("ecm_mersenne_normalize");
    } else {
        p.reduce_short=p.kernel("ecm_mersenne_reduce_short");
    }
    p.pack=p.kernel(p.fused_pack ? "ecm_mersenne_pack_transform" : "ecm_mersenne_pack");
    if (cubic) {
        p.cubic_shift=ecm_stage1::stage1_ntt_cubic_twist(s.exponent,p.width);
        p.cubic_product=p.kernel("ecm_mersenne_cubic_product");
    } else if (s.radix>1) {
        p.outer=p.kernel("ecm_mersenne_outer");
        create_outer_roots(p,field);
    }
    create_weights(p,field,cubic,options.point_tile);
    if (p.product_local || p.product_group || p.edwards_local) create_local_spans(p);
}

const MersenneShape &MersennePlan::shape() const {return state_->shape;}
PrpllPlan* MersennePlan::prpll_plan() const {
#ifdef ECM_OPENCL_PRPLL
    return state_->prpll.get();
#else
    return nullptr;
#endif
}

namespace {
bool same_view(const MersenneView &a, const MersenneView &b) {
    return NativeAccess::same_owner(a.buffer,b.buffer) && a.offset==b.offset && a.stride==b.stride;
}
void validate(MersenneState &p, MersenneView &view, std::size_t batch) {
    if (!batch || batch>p.batch) throw std::invalid_argument("OpenCL Stage1 batch exceeds workspace");
    if (!view.stride) view.stride=p.shape.limbs;
    if (view.stride<p.shape.limbs) throw std::invalid_argument("overlapping OpenCL Stage1 rows");
    const auto last=multiply_size(batch-1,view.stride);
    if (last>std::numeric_limits<std::size_t>::max()-p.shape.limbs)
        throw std::overflow_error("OpenCL Stage1 span overflow");
    NativeAccess::span(p.runtime,view.buffer,last+p.shape.limbs,view.offset);
}
bool safe_alias(const MersenneView &out, const MersenneView &in, std::size_t batch, unsigned limbs) {
    if (!NativeAccess::same_owner(out.buffer,in.buffer) || same_view(out,in)) return true;
    std::size_t a=0,b=0;
    while (a<batch && b<batch) {
        const auto x=out.offset+a*out.stride, y=in.offset+b*in.stride;
        if (x+limbs<=y) ++a;
        else if (y+limbs<=x) ++b;
        else return false;
    }
    return true;
}
void finish(MersenneState &p, const MersenneView &out, std::size_t batch) {
    if (p.segments==1) return;
    const auto k=p.finish_carry;
    arguments(k,NativeAccess::memory(out.buffer),Word(out.offset),Word(out.stride),
              NativeAccess::memory(p.headers),p.shape.limbs,p.tail_bits,p.segments);
    p.launch(k,p.shape.limbs,batch);
}
void addsub(MersenneState &p, MersenneView out, MersenneView a, MersenneView b,
            std::size_t batch, unsigned subtract) {
    validate(p,out,batch); validate(p,a,batch); validate(p,b,batch);
    if (!safe_alias(out,a,batch,p.shape.limbs) || !safe_alias(out,b,batch,p.shape.limbs))
        throw std::invalid_argument("partially overlapping OpenCL Stage1 modular views");
    arguments(p.addsub,NativeAccess::memory(out.buffer),Word(out.offset),Word(out.stride),
              NativeAccess::memory(a.buffer),Word(a.offset),Word(a.stride),
              NativeAccess::memory(b.buffer),Word(b.offset),Word(b.stride),subtract,
              NativeAccess::memory(p.headers),p.shape.limbs,p.tail_bits,p.segments);
    p.launch(p.addsub,p.shape.limbs,batch);
    finish(p,out,batch);
}
void outer(MersenneState &p, const Buffer &data, std::size_t batch, unsigned inverse) {
    if (!p.outer) return;
    arguments(p.outer,NativeAccess::memory(data),p.width,inverse,NativeAccess::memory(p.outer_roots));
    p.launch(p.outer,p.width,batch);
}
void transform61(MersenneState &p, const Buffer &data, std::size_t rows, unsigned inverse) {
    const auto values=NativeAccess::memory(data), roots=NativeAccess::memory(p.prime_root);
    const unsigned tile=p.prime_tile_size, width=p.width/2;
    auto global=[&](cl_kernel kernel,unsigned span,unsigned radix) {
        arguments(kernel,values,roots,width,span,inverse);
        p.launch(kernel,width/radix,rows);
    };
    if (!inverse) {
        for (unsigned span=width/2;span>=tile;) {
            if (p.prime_global4 && span>=2*tile) {
                global(p.prime_global4,span/2,4);
                span/=4;
            } else {
                global(p.prime_global,span,2);
                span/=2;
            }
        }
    }
    arguments(p.prime_tile,values,roots,width,tile,inverse);
    checked(clSetKernelArg(p.prime_tile,5,tile*2*sizeof(Word),nullptr),"M61 tile local memory");
    p.launch(p.prime_tile,width/tile*p.group,rows);
    if (inverse) {
        for (unsigned span=tile;span<width;) {
            if (p.prime_global4 && span<=width/4) {
                global(p.prime_global4,span,4);
                span*=4;
            } else {
                global(p.prime_global,span,2);
                span*=2;
            }
        }
    }
}
void forward(MersenneState &p, const MersenneView &in, const Buffer &dest, const Buffer &prime, std::size_t batch) {
    const auto &s=p.shape;
    const auto rows=batch*s.radix;
    if (p.fused_pack) {
        arguments(p.pack,NativeAccess::memory(dest),NativeAccess::memory(in.buffer),Word(in.offset),Word(in.stride),
                  p.width,s.digits,s.digit_bits,s.exponent,NativeAccess::memory(p.geometry),NativeAccess::memory(p.weights));
        NativeAccess::bind_roots(*p.transform,p.pack,10);
        p.launch(p.pack,p.fused_pack==3 ? p.group : p.width>>p.fused_pack,rows);
        if (p.fused_pack!=3) NativeAccess::forward(*p.transform,dest,rows,p.fused_pack);
        return;
    }
    arguments(p.pack,NativeAccess::memory(dest),NativeAccess::memory(in.buffer),Word(in.offset),Word(in.stride),
              s.length,s.digits,s.digit_bits,s.exponent,NativeAccess::memory(p.geometry),NativeAccess::memory(p.weights));
    if (p.prime_product) {
        const auto m=NativeAccess::memory(prime), w=NativeAccess::memory(p.prime_weight);
        checked(clSetKernelArg(p.pack,10,sizeof(m),&m),"M61 pack output");
        checked(clSetKernelArg(p.pack,11,sizeof(w),&w),"M61 pack weights");
    }
    p.launch(p.pack,p.prime_product ? s.length/2 : s.length,batch);
    outer(p,dest,batch,0);
    NativeAccess::forward(*p.transform,dest,rows);
    if (p.prime_product) transform61(p,prime,rows,0);
}
void set_crt61_reduce(MersenneState &p, cl_kernel kernel, cl_uint first) {
    if (!p.prime_product) return;
    const auto prime=NativeAccess::memory(p.prime_a), weights=NativeAccess::memory(p.prime_inverse);
    checked(clSetKernelArg(kernel,first,sizeof(prime),&prime),"M61 reduce input");
    checked(clSetKernelArg(kernel,first+1,sizeof(weights),&weights),"M61 reduce weights");
    checked(clSetKernelArg(kernel,first+2,sizeof(p.inverse_gold),&p.inverse_gold),"M61 CRT inverse");
}
void reduce(MersenneState &p, const MersenneView &out, std::size_t batch) {
    const auto &s=p.shape;
    const auto dest=NativeAccess::memory(out.buffer), source=NativeAccess::memory(p.a);
    const auto geometry=NativeAccess::memory(p.geometry), weights=NativeAccess::memory(p.inverse_weights);
    const auto headers=NativeAccess::memory(p.headers);
    if (p.reduce_segmented) {
        arguments(p.reduce_segmented,dest,Word(out.offset),Word(out.stride),source,geometry,weights,headers,
                  s.exponent,s.length,s.digits,s.digit_bits,p.coefficient_bits,s.limbs,p.tail_bits,p.segments);
        p.launch(p.reduce_segmented,s.limbs,batch);
        finish(p,out,batch);
    } else if (p.segments==1) {
        arguments(p.reduce_short,dest,Word(out.offset),Word(out.stride),source,geometry,weights,headers,
                  s.exponent,s.length,s.digits,s.digit_bits,p.coefficient_bits,s.limbs,p.tail_bits);
        set_crt61_reduce(p,p.reduce_short,14);
        p.launch(p.reduce_short,s.limbs,batch);
    } else {
        const auto sums=NativeAccess::memory(p.sums);
        arguments(p.gather,sums,source,geometry,weights,s.exponent,s.length,s.digits,s.digit_bits,p.coefficient_bits,s.limbs);
        set_crt61_reduce(p,p.gather,10);
        p.launch(p.gather,s.limbs,batch);
        arguments(p.normalize,dest,Word(out.offset),Word(out.stride),sums,headers,s.limbs,p.tail_bits,p.segments);
        p.launch(p.normalize,s.limbs,batch);
        finish(p,out,batch);
    }
}
void product(MersenneState &p, const MersenneView &out, const Buffer &other, const Buffer &prime_other,
             std::size_t batch, bool square) {
    const auto rows=batch*p.shape.radix;
    if (p.cubic_product) {
        arguments(p.cubic_product,NativeAccess::memory(p.a),NativeAccess::memory(other),p.width,p.cubic_shift,unsigned(square));
        p.launch(p.cubic_product,p.width,batch);
        NativeAccess::inverse(*p.transform,p.a,rows);
    } else {
        NativeAccess::inverse(*p.transform,p.a,rows,&other);
    }
    if (p.prime_product) {
        arguments(p.prime_product,NativeAccess::memory(p.prime_a),NativeAccess::memory(prime_other),
                  NativeAccess::memory(p.prime_root),p.width/2,unsigned(square),p.prime_radix3_delta);
        p.launch(p.prime_product,p.width/4+1,batch);
        transform61(p,p.prime_a,rows,1);
    }
    outer(p,p.a,batch,1);
    reduce(p,out,batch);
}
void product_local(MersenneState &p,const MersenneView &out,const MersenneView &a,const MersenneView &b,
                   std::size_t batch,unsigned mode) {
    const auto &s=p.shape;
    const auto kernel=p.product_local;
    arguments(kernel,NativeAccess::memory(out.buffer),Word(out.offset),Word(out.stride),
              NativeAccess::memory(a.buffer),Word(a.offset),Word(a.stride),
              NativeAccess::memory(b.buffer),Word(b.offset),Word(b.stride),mode,
              s.exponent,s.digits,s.digit_bits,NativeAccess::memory(p.local_spans),s.limbs,p.tail_bits,
              NativeAccess::memory(p.geometry),NativeAccess::memory(p.weights),NativeAccess::memory(p.local_inverse_weights),
              NativeAccess::memory(p.outer ? p.outer_roots : p.geometry),
              NativeAccess::inverse_scale(*p.transform));
    NativeAccess::bind_roots(*p.transform,kernel,21);
    p.launch(kernel,p.group,batch);
}
} // namespace

void MersennePlan::add(MersenneView out,MersenneView a,MersenneView b,std::size_t batch) {
    addsub(*state_,out,a,b,batch,0);
}
void MersennePlan::subtract(MersenneView out,MersenneView a,MersenneView b,std::size_t batch) {
    addsub(*state_,out,a,b,batch,1);
}
void MersennePlan::multiply(MersenneView out,MersenneView a,MersenneView b,std::size_t batch) {
    auto &p=*state_;
    validate(p,out,batch); validate(p,a,batch); validate(p,b,batch);
    const bool square=same_view(a,b);
#ifdef ECM_OPENCL_PRPLL
    if (p.prpll) {
        if (square) p.prpll->square(out,a,batch);
        else p.prpll->multiply(out,a,b,batch);
        return;
    }
#endif
    if (p.product_local && safe_alias(out,a,batch,p.shape.limbs) && safe_alias(out,b,batch,p.shape.limbs)) {
        product_local(p,out,a,b,batch,unsigned(square));
        return;
    }
    forward(p,a,p.a,p.prime_a,batch);
    if (!square) forward(p,b,p.b,p.prime_b,batch);
    product(p,out,square ? p.a : p.b,square ? p.prime_a : p.prime_b,batch,square);
}
void MersennePlan::square(MersenneView out,MersenneView a,std::size_t batch) {
    multiply(out,a,a,batch);
}

bool MersennePlan::multiply_group(std::initializer_list<MersenneProduct> products,std::size_t batch) {
    auto &p=*state_;
    const auto &s=p.shape;
    if ((!p.product_group && !p.pack_group) || products.size()<2 || products.size()>4) return false;
    const auto &slab=products.begin()->out.buffer;
    std::array<MersenneProduct,4> group;
    std::copy(products.begin(),products.end(),group.begin());
    cl_ulong4 out_offset{},out_stride{},a_offset{},a_stride{},b_offset{},b_stride{};
    cl_uint4 mode{};
    bool square=true;
    for (std::size_t i=0;i<products.size();++i) {
        auto &[out,a,b]=group[i];
        for (auto *v:{&out,&a,&b}) {
            if (!NativeAccess::same_owner(slab,v->buffer)) return false;
            validate(p,*v,batch);
        }
        if (!safe_alias(out,a,batch,s.limbs) || !safe_alias(out,b,batch,s.limbs)) return false;
        out_offset.s[i]=out.offset; out_stride.s[i]=out.stride;
        a_offset.s[i]=a.offset; a_stride.s[i]=a.stride;
        b_offset.s[i]=b.offset; b_stride.s[i]=b.stride;
        mode.s[i]=unsigned(same_view(a,b));
        square&=mode.s[i]!=0;
    }
    const auto rows=multiply_size(batch,products.size());
    if (!p.product_group) {
        if (rows>p.batch) return false;
        auto output=group.front().out;
        for (std::size_t i=1;i<products.size();++i) {
            if (out_stride.s[i]!=output.stride || out_offset.s[i]<output.offset) return false;
            const auto displacement=out_offset.s[i]-output.offset;
            if (displacement%output.stride || displacement/output.stride!=i*batch) return false;
        }
        validate(p,output,rows);
        arguments(p.pack_group,NativeAccess::memory(p.a),NativeAccess::memory(p.b),NativeAccess::memory(slab),
                  a_offset,a_stride,b_offset,b_stride,Word(batch),s.length,s.digits,s.digit_bits,s.exponent,
                  unsigned(square),NativeAccess::memory(p.geometry),NativeAccess::memory(p.weights));
        p.launch(p.pack_group,s.length,rows);
        outer(p,p.a,rows,0);
        NativeAccess::forward(*p.transform,p.a,rows*s.radix);
        if (!square) {
            outer(p,p.b,rows,0);
            NativeAccess::forward(*p.transform,p.b,rows*s.radix);
        }
        product(p,output,square ? p.a : p.b,{},rows,square);
        return true;
    }
    for (std::size_t i=0;i<products.size();++i) {
        const auto &out=group[i].out;
        for (std::size_t j=0;j<products.size();++j) {
            if (i==j) continue;
            const auto &[other,a,b]=group[j];
            for (const auto *v:{&other,&a,&b})
                if (same_view(out,*v) || !safe_alias(out,*v,batch,s.limbs)) return false;
        }
    }
    const auto k=p.product_group;
    arguments(k,NativeAccess::memory(slab),out_offset,out_stride,a_offset,a_stride,b_offset,b_stride,mode,Word(batch),
              s.exponent,s.digits,s.digit_bits,NativeAccess::memory(p.local_spans),s.limbs,p.tail_bits,
              NativeAccess::memory(p.geometry),NativeAccess::memory(p.weights),NativeAccess::memory(p.local_inverse_weights),
              NativeAccess::memory(p.outer ? p.outer_roots : p.geometry),NativeAccess::inverse_scale(*p.transform));
    NativeAccess::bind_roots(*p.transform,k,20);
    p.launch(k,p.group,rows);
    return true;
}

bool MersennePlan::supports_prepared() const {
#ifdef ECM_OPENCL_PRPLL
    if (state_->prpll) return true;
#endif
    return bool(state_->transform);
}
bool MersennePlan::fuses_product() const {return state_->product_local!=nullptr;}
bool MersennePlan::fuses_edwards() const {return state_->edwards_local!=nullptr;}
bool MersennePlan::groups_edwards_doubling() const {
    return fuses_edwards() && state_->fused_edwards_point && !shape().weighted();
}
bool MersennePlan::lifts_edwards() const {return fuses_edwards() && state_->lift_type20;}
MersenneTileTables MersennePlan::tile_tables() const {
    const auto &p=*state_;
    if (p.shape.type==12) return {};
    return {p.transform.get(),p.geometry,p.weights,p.inverse_weights,p.tile_inverse_weights,p.outer_roots};
}

MersennePrepared MersennePlan::prepare(MersenneView source,std::size_t batch) {
    auto &p=*state_;
    if (!supports_prepared()) throw std::invalid_argument("OpenCL NTT type has no prepared spectrum");
    validate(p,source,batch);
    MersennePrepared result;
    result.owner_=state_;
    result.batch_=batch;
#ifdef ECM_OPENCL_PRPLL
    if (p.prpll) {
        result.prpll_=p.prpll->prepare(source,batch);
        return result;
    }
#endif
    const auto words=multiply_size(p.shape.length,batch);
    result.spectrum_=p.runtime.allocate(words);
    if (p.prime_product) result.prime_=p.runtime.allocate(words);
    forward(p,source,result.spectrum_,result.prime_,batch);
    return result;
}

void MersennePlan::multiply(MersenneView out,MersenneView a,const MersennePrepared &b,std::size_t batch) {
    auto &p=*state_;
    if (b.owner_!=state_ || b.batch_!=batch)
        throw std::invalid_argument("OpenCL prepared spectrum belongs to another plan or batch");
    validate(p,out,batch); validate(p,a,batch);
#ifdef ECM_OPENCL_PRPLL
    if (p.prpll) {
        p.prpll->multiply(out,a,*b.prpll_,batch);
        return;
    }
#endif
    if (p.product_local && safe_alias(out,a,batch,p.shape.limbs)) {
        product_local(p,out,a,{b.spectrum_,0,p.shape.length},batch,2);
        return;
    }
    forward(p,a,p.a,p.prime_a,batch);
    product(p,out,b.spectrum_,b.prime_,batch,false);
}

void MersennePlan::begin_guard() {
#ifdef ECM_OPENCL_PRPLL
    if (state_->prpll && state_->shape.type==74) state_->prpll->begin_guard();
#endif
}

void MersennePlan::check_guard() {
#ifdef ECM_OPENCL_PRPLL
    if (state_->prpll && state_->shape.type==74) state_->prpll->check_guard();
#endif
}

void MersennePlan::square_repeat(MersenneView out,MersenneView a,std::size_t batch,unsigned count) {
    if (!count) throw std::invalid_argument("OpenCL repeated square requires at least one iteration");
#ifdef ECM_OPENCL_PRPLL
    auto &p=*state_;
    if (p.prpll && count>1) {
        validate(p,out,batch);
        validate(p,a,batch);
        p.prpll->square_repeat(out,a,batch,count);
        return;
    }
#endif
    square(out,a,batch);
    for (unsigned i=1;i<count;++i) square(out,out,batch);
}

bool MersennePlan::edwards_double(const std::array<MersenneView,4> &out,
                                 const std::array<MersenneView,3> &xyz,std::size_t batch) {
    return edwards_execute(out,xyz,batch,0,1);
}

bool MersennePlan::edwards_point_double(const std::array<MersenneView,4> &out,
                                       const std::array<MersenneView,3> &xyz,std::size_t batch,bool need_t,unsigned rounds) {
    return state_->fused_edwards_point && rounds && (rounds == 1 || (!need_t && groups_edwards_doubling())) &&
        edwards_execute(out,xyz,batch,need_t ? 4 : 3,rounds);
}

bool MersennePlan::edwards_execute(const std::array<MersenneView,4> &out,
                                  const std::array<MersenneView,3> &xyz,std::size_t batch,unsigned point_outputs,
                                  unsigned rounds) {
    auto &p=*state_;
    if (!p.edwards_local) return false;
    auto dest=out;
    auto src=xyz;
    const auto end=dest.begin()+(point_outputs==3 ? 3 : 4);
    for (auto i=dest.begin();i!=end;++i) validate(p,*i,batch);
    if (point_outputs==3) dest[3]=dest[2];
    for (auto &v:src) validate(p,v,batch);
    for (auto i=dest.begin();i!=end;++i) {
        for (const auto &v:src)
            if (!safe_alias(*i,v,batch,p.shape.limbs) || (p.lift_type20 && same_view(*i,v))) return false;
        for (auto j=dest.begin();j!=i;++j)
            if (same_view(*i,*j) || !safe_alias(*i,*j,batch,p.shape.limbs)) return false;
    }
    if (!p.edwards_bias.words()) {
        Buffer bias,residue;
        try {
            bias=p.runtime.allocate(p.shape.length);
            residue=p.runtime.allocate(p.shape.limbs);
        } catch (const BudgetError &) {
            clReleaseKernel(p.edwards_local);
            p.edwards_local=nullptr;
            return false;
        }
        std::vector<Word> modulus_words(p.shape.limbs,0xffffffffULL);
        modulus_words.back()=(Word(1)<<p.tail_bits)-1;
        p.runtime.upload(residue,modulus_words.data(),modulus_words.size());
        forward(p,{residue,0,p.shape.limbs},bias,{},1);
        arguments(p.square_bias,NativeAccess::memory(bias),p.shape.length);
        p.launch(p.square_bias,p.shape.length,1);
        p.edwards_bias=std::move(bias);
    }
    const auto &s=p.shape;
    const auto mem=[](const MersenneView &v) {return NativeAccess::memory(v.buffer);};
    const auto k=p.edwards_local;
    arguments(k,mem(dest[0]),Word(dest[0].offset),Word(dest[0].stride),
              mem(dest[1]),Word(dest[1].offset),Word(dest[1].stride),
              mem(dest[2]),Word(dest[2].offset),Word(dest[2].stride),
              mem(dest[3]),Word(dest[3].offset),Word(dest[3].stride),
              mem(src[0]),Word(src[0].offset),Word(src[0].stride),
              mem(src[1]),Word(src[1].offset),Word(src[1].stride),
              mem(src[2]),Word(src[2].offset),Word(src[2].stride),
              NativeAccess::memory(p.edwards_bias),s.exponent,s.digits,s.digit_bits,
              NativeAccess::memory(p.local_spans),s.limbs,p.tail_bits,
              NativeAccess::memory(p.geometry),NativeAccess::memory(p.weights),NativeAccess::memory(p.local_inverse_weights),
              NativeAccess::memory(p.outer ? p.outer_roots : p.geometry),NativeAccess::inverse_scale(*p.transform));
    NativeAccess::bind_roots(*p.transform,k,33);
    checked(clSetKernelArg(k,38,sizeof(point_outputs),&point_outputs),"Stage1 Edwards output selection");
    checked(clSetKernelArg(k,39,sizeof(rounds),&rounds),"Stage1 Edwards doubling count");
    p.launch(k,p.group,batch);
    return true;
}

} // namespace ecm_opencl::ntt
