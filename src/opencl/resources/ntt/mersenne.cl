// Stage 1 residues are stored as consecutive little-endian 32-bit limbs.
// The upper half of a ulong is free for carry metadata during reduction.
static inline uint ecm_mersenne_cubic_digit(uint plane, uint column, uint width) {
    return column + width*((plane+3-column%3)*(width%3)%3);
}
static inline ulong ecm_mersenne_extract(__global const ulong *input, uint start, uint width) {
    const uint limb=start>>5, shift=start&31;
    ulong word=(uint)input[limb];
    if (shift+width>32) word|=(ulong)(uint)input[limb+1]<<32;
    word>>=shift;
    if (shift+width>64) word|=(ulong)(uint)input[limb+2]<<(64-shift);
    return word&((1ul<<width)-1);
}
static inline ulong ecm_mersenne_digit(__global const ulong *input, uint j, uint digits, uint digit_bits,
    uint exponent, __global const ulong *geometry) {
    if (j>=digits) return 0;
    const ulong g=ECM_MERSENNE_WEIGHTED ? geometry[j] : (ulong)j*digit_bits;
    const uint start=(uint)g;
    const uint width=ECM_MERSENNE_WEIGHTED ? (uint)(g>>32) : min(digit_bits,exponent-start);
    return ecm_mersenne_extract(input,start,width);
}
static inline ulong ecm_mersenne_encode(ulong digit, uint j, uint digits, __global const ulong *weights) {
#if ECM_MERSENNE_WEIGHTED || defined(ECM_NTT_P)
    if (j<digits) return ecm_field_mul(ecm_field_digit(digit),weights[ECM_MERSENNE_WEIGHTED ? j : 0]);
#endif
    return digit;
}

// Some OpenCL 1.2 compilers only accept named components of vector arguments.
static inline ulong ecm_mersenne_lane(ulong4 value, uint lane) {
    return lane < 2 ? (lane == 0 ? value.x : value.y) : (lane == 2 ? value.z : value.w);
}

__kernel void ecm_mersenne_pack(__global ulong *packed, __global const ulong *input,
    ulong offset, ulong stride, uint length, uint digits, uint digit_bits, uint exponent,
    __global const ulong *geometry, __global const ulong *weights
#if ECM_MERSENNE_CRT61
    , __global ulong2 *prime, __global const ulong *prime_weights
#endif
) {
    const uint i=get_global_id(0);
#if ECM_MERSENNE_CRT61
    if (i>=length/2) return;
    const uint width=length/ECM_MERSENNE_RADIX, plane=(2*i)/width, column=(2*i)%width;
    const uint even=ECM_MERSENNE_CUBIC ? ecm_mersenne_cubic_digit(plane,column,width) : 2*i;
    const uint odd=ECM_MERSENNE_CUBIC ? ecm_mersenne_cubic_digit(plane,column+1,width) : 2*i+1;
    const ulong row=get_global_id(1), at=row*length+2*i;
    const __global ulong *source=input+offset+row*stride;
    const ulong x=ecm_mersenne_digit(source,even,digits,digit_bits,exponent,geometry);
    const ulong y=ecm_mersenne_digit(source,odd,digits,digit_bits,exponent,geometry);
    prime[at/2]=(ulong2)(ecm_m61_rotate(x,prime_weights[even]),ecm_m61_rotate(y,prime_weights[odd]));
    packed[at]=ecm_mersenne_encode(x,even,digits,weights);
    packed[at+1]=ecm_mersenne_encode(y,odd,digits,weights);
#else
    if (i>=length) return;
    const uint j=ECM_MERSENNE_CUBIC
        ? ecm_mersenne_cubic_digit(i/(length/3),i%(length/3),length/3) : i;
    const ulong row=get_global_id(1);
    const ulong digit=ecm_mersenne_digit(input+offset+row*stride,j,digits,digit_bits,exponent,geometry);
    packed[row*length+i]=ecm_mersenne_encode(digit,j,digits,weights);
#endif
}

#if ECM_MERSENNE_GROUPED_GLOBAL
__kernel void ecm_mersenne_pack_group(__global ulong *left,__global ulong *right,__global const ulong *state,
    ulong4 ao,ulong4 ast,ulong4 bo,ulong4 bst,ulong batch,
    uint length,uint digits,uint digit_bits,uint exponent,uint square,
    __global const ulong *geometry,__global const ulong *weights) {
    const uint i=get_global_id(0);
    if (i>=length) return;
    const uint row_index=get_global_id(1), row=row_index%(uint)batch;
    const uint op=row_index/(uint)batch;
    const uint j=ECM_MERSENNE_CUBIC
        ? ecm_mersenne_cubic_digit(i/(length/3),i%(length/3),length/3) : i;
    const ulong a=ecm_mersenne_digit(
        state+ecm_mersenne_lane(ao,op)+row*ecm_mersenne_lane(ast,op),j,digits,digit_bits,exponent,geometry);
    left[row_index*length+i]=ecm_mersenne_encode(a,j,digits,weights);
    if (!square) {
        const ulong b=ecm_mersenne_digit(
            state+ecm_mersenne_lane(bo,op)+row*ecm_mersenne_lane(bst,op),j,digits,digit_bits,exponent,geometry);
        right[row_index*length+i]=ecm_mersenne_encode(b,j,digits,weights);
    }
}
#endif

#if ECM_MERSENNE_FUSED_PACK || ECM_MERSENNE_FUSED_PRODUCT
static inline ulong ecm_mersenne_load_forward(__global const ulong *input, uint column, uint plane,
    uint width, uint digits, uint digit_bits, uint exponent, __global const ulong *geometry,
    __global const ulong *weights) {
    const uint j=ECM_MERSENNE_CUBIC ? ecm_mersenne_cubic_digit(plane,column,width) : column;
    const ulong digit=ecm_mersenne_digit(input,j,digits,digit_bits,exponent,geometry);
    return ecm_mersenne_encode(digit,j,digits,weights);
}
#endif

#if ECM_MERSENNE_FUSED_PACK
#if ECM_MERSENNE_FUSED_PACK == 3
__kernel void ecm_mersenne_pack_transform(__global ulong *packed, __global const ulong *input,
    ulong offset, ulong stride, uint width, uint digits, uint digit_bits, uint exponent,
    __global const ulong *geometry, __global const ulong *weights,
    __global const ulong *low, __global const ulong *high,
    uint low_bits, ulong low_count, ulong high_count) {
    __local ulong values[ECM_NTT_TILE];
    const uint lane=get_local_id(0), lanes=get_local_size(0);
    const ulong row=get_group_id(1);
    const uint plane=row%ECM_MERSENNE_RADIX;
    input+=offset+(row/ECM_MERSENNE_RADIX)*stride;
    for (uint i=lane; i<ECM_NTT_TILE; i+=lanes)
        values[i]=ecm_mersenne_load_forward(input,i,plane,width,digits,digit_bits,exponent,geometry,weights);
    barrier(CLK_LOCAL_MEM_FENCE);
    ecm_ntt_local(values,width,0,low,high,low_bits,low_count,high_count);
    for (uint i=lane; i<ECM_NTT_TILE; i+=lanes) packed[row*width+i]=values[i];
}
#else
__kernel void ecm_mersenne_pack_transform(__global ulong *packed, __global const ulong *input,
    ulong offset, ulong stride, uint width, uint digits, uint digit_bits, uint exponent,
    __global const ulong *geometry, __global const ulong *weights,
    __global const ulong *low, __global const ulong *high,
    uint low_bits, ulong low_count, ulong high_count) {
    const uint j=get_global_id(0), step=width>>ECM_MERSENNE_FUSED_PACK;
    if (j>=step) return;
    const ulong row=get_global_id(1);
    const uint plane=row%ECM_MERSENNE_RADIX;
    input+=offset+(row/ECM_MERSENNE_RADIX)*stride;
    packed+=row*width+j;
    const ulong a=ecm_mersenne_load_forward(input,j,plane,width,digits,digit_bits,exponent,geometry,weights);
    const ulong b=ecm_mersenne_load_forward(input,j+step,plane,width,digits,digit_bits,exponent,geometry,weights);
#if ECM_MERSENNE_FUSED_PACK == 2
    const ulong c=ecm_mersenne_load_forward(input,j+2*step,plane,width,digits,digit_bits,exponent,geometry,weights);
    const ulong d=ecm_mersenne_load_forward(input,j+3*step,plane,width,digits,digit_bits,exponent,geometry,weights);
    const ulong4 out=ecm_ntt_quad((ulong4)(a,b,c,d),j,width,0,low,high,low_bits,low_count,high_count);
    packed[0]=out.x; packed[step]=out.y; packed[2*step]=out.z; packed[3*step]=out.w;
#else
    const ulong w=j ? ecm_ntt_root(low,high,j,0,low_bits,low_count,high_count) : 0;
    const ulong2 out=ecm_ntt_pair(a,b,w,0,j);
    packed[0]=out.x; packed[step]=out.y;
#endif
}
#endif
#endif

#if ECM_MERSENNE_RADIX > 1 && !ECM_MERSENNE_CUBIC
#if ECM_MERSENNE_PFA5
static inline uint ecm_mersenne_radix5_plane(uint plane, uint rotation) {
    const uint shifted=plane+rotation;
    return shifted<5 ? shifted : shifted-5;
}
static inline uint ecm_mersenne_radix5_rotation(uint j,uint width) {
    const uint w=width%5;
    return j*(5-w*w*w%5)%5;
}
static inline void ecm_mersenne_radix5_dft(ulong *x,__global const ulong *constants) {
    const ulong s1=ecm_gl_add(x[1],x[4]), s2=ecm_gl_add(x[2],x[3]);
    const ulong d1=ecm_gl_sub(x[1],x[4]), d2=ecm_gl_sub(x[2],x[3]);
    const ulong sum=ecm_gl_add(s1,s2);
    const ulong even=ecm_gl_add(x[0],ecm_gl_mul(constants[0],sum));
    const ulong u=ecm_gl_add(even,ecm_gl_mul(constants[1],s1));
    const ulong v=ecm_gl_add(even,ecm_gl_mul(constants[1],s2));
    const ulong odd=ecm_gl_mul(constants[2],ecm_gl_add(d1,d2));
    const ulong y=ecm_gl_add(odd,ecm_gl_mul(constants[3],d2));
    const ulong z=ecm_gl_sub(ecm_gl_mul(constants[4],d1),odd);
    x[0]=ecm_gl_add(x[0],sum);
    x[1]=ecm_gl_add(u,y); x[2]=ecm_gl_add(v,z);
    x[3]=ecm_gl_sub(v,z); x[4]=ecm_gl_sub(u,y);
}
#endif
__kernel void ecm_mersenne_outer(__global ulong *data, uint width, uint inverse,
    __global const ulong *outer_roots) {
    const uint j=get_global_id(0);
    if (j>=width) return;
    const uint radix=ECM_MERSENNE_RADIX;
    const ulong stride=(ulong)radix*width;
    const ulong base=get_global_id(1)*stride+j;
#if ECM_MERSENNE_PFA5
    // The plane index is adjusted by -column times the inverse of width modulo 5.
    // This identifies
    // the two CRT coordinates of n independently. Its inverse restores
    // ordinary digit positions before the weighted carry reads them.
    const uint rotation=ecm_mersenne_radix5_rotation(j,width);
    const __global ulong *constants=outer_roots+6*inverse;
    ulong x[5];
    #pragma unroll
    for (uint t=0;t<5;++t) {
        const uint plane=inverse ? t : ecm_mersenne_radix5_plane(t,rotation);
        x[t]=data[base+plane*width];
    }
    ecm_mersenne_radix5_dft(x,constants);
    #pragma unroll
    for (uint t=0;t<5;++t) {
        const uint plane=inverse ? ecm_mersenne_radix5_plane(t,rotation) : t;
        data[base+plane*width]=inverse ? ecm_gl_mul(x[t],constants[5]) : x[t];
    }
#else
    const __global ulong *roots=outer_roots+inverse*(stride+radix);
    const __global ulong *twiddles=roots+radix+j*radix;
    ulong values[ECM_MERSENNE_RADIX];
    #pragma unroll
    for (uint t=0; t<radix; ++t) {
        const ulong v=data[base+t*width];
        values[t]=inverse ? ecm_field_mul(v,twiddles[t]) : v;
    }
    #pragma unroll
    for (uint t=0; t<radix; ++t) {
        ulong sum=values[0];
        #pragma unroll
        for (uint s=1; s<radix; ++s) {
            const uint power=t*s%radix;
            const ulong v=power ? ecm_field_mul(values[s],roots[power]) : values[s];
            sum=ecm_field_add(sum,v);
        }
        data[base+t*width]=!inverse && t && j ? ecm_field_mul(sum,twiddles[t]) : sum;
    }
#endif
}
#endif

#if ECM_MERSENNE_CUBIC
static inline ulong ecm_mersenne_scale_cubic(ulong v, uint shift) {
    if (shift) v=ecm_gl_add(v,v);
    if (shift==2) v=ecm_gl_add(v,v);
    return v;
}
static inline ulong ecm_mersenne_cross(ulong a, ulong b, ulong c, ulong d, ulong ac, ulong bd) {
    return ecm_gl_sub(ecm_gl_mul(ecm_gl_add(a,b),ecm_gl_add(c,d)),ecm_gl_add(ac,bd));
}
static inline ulong3 ecm_mersenne_cubic_mul(ulong3 left,ulong3 right,uint shift,uint square) {
    const ulong x=left.x,y=left.y,z=left.z;
    ulong xx, yy, zz, xy, yz, middle;
    if (square) {
        xx=ecm_gl_mul(x,x);
        zz=ecm_gl_mul(z,z);
        xy=ecm_gl_mul(x,ecm_gl_add(y,y));
        yz=ecm_gl_mul(z,ecm_gl_add(y,y));
        const ulong d=ecm_gl_add(ecm_gl_sub(x,y),z);
        middle=ecm_gl_sub(ecm_gl_add(ecm_gl_add(xy,yz),ecm_gl_mul(d,d)),ecm_gl_add(xx,zz));
    } else {
        const ulong a=right.x,b=right.y,c=right.z;
        xx=ecm_gl_mul(x,a);
        yy=ecm_gl_mul(y,b);
        zz=ecm_gl_mul(z,c);
        xy=ecm_mersenne_cross(x,y,a,b,xx,yy);
        yz=ecm_mersenne_cross(y,z,b,c,yy,zz);
        middle=ecm_gl_add(ecm_mersenne_cross(x,z,a,c,xx,zz),yy);
    }
    return (ulong3)(ecm_gl_add(xx,ecm_mersenne_scale_cubic(yz,shift)),
                    ecm_gl_add(xy,ecm_mersenne_scale_cubic(zz,shift)),middle);
}
__kernel void ecm_mersenne_cubic_product(__global ulong *data, __global const ulong *other,
    uint width, uint shift, uint square) {
    const uint j=get_global_id(0);
    if (j>=width) return;
    const ulong i=get_global_id(1)*(3ul*width)+j;
    const ulong3 left=(ulong3)(data[i],data[i+width],data[i+2*width]);
    const ulong3 right=square ? left : (ulong3)(other[i],other[i+width],other[i+2*width]);
    const ulong3 value=ecm_mersenne_cubic_mul(left,right,shift,square);
    data[i]=value.x; data[i+width]=value.y; data[i+2*width]=value.z;
}
#endif

static inline uint ecm_mersenne_lower(uint bit, uint length, uint exponent) {
    if (bit==0) return 0;
    return bit>=exponent ? length : ecm_ntt_div_word((ulong)(bit-1)*length,exponent)+1;
}
static inline ulong ecm_mersenne_mask(uint width) { return (1ul<<width)-1; }
static inline ulong ecm_mersenne_coefficient(__global const ulong *source, __global const ulong *weights,
                                      uint j, uint length) {
    const uint index=ECM_MERSENNE_CUBIC ? (j%3)*(length/3)+(j&(length/3-1)) : j;
    const ulong value=source[index];
#if ECM_MERSENNE_WEIGHTED || defined(ECM_NTT_P)
    return ecm_field_integer(ecm_field_mul(value,weights[ECM_MERSENNE_WEIGHTED ? j : 0]));
#else
    return value;
#endif
}
#if ECM_MERSENNE_CRT61
static inline ulong2 ecm_mersenne_crt61(__global const ulong *source, __global const ulong *weights,
    __global const ulong2 *prime, __global const ulong *prime_weights, ulong inverse_gold, uint j, uint length) {
    const uint index=ECM_MERSENNE_CUBIC ? (j%3)*(length/3)+(j&(length/3-1)) : j;
    const ulong g=ecm_mersenne_coefficient(source,weights,j,length);
    const ulong2 pair=prime[index/2];
    const ulong m=ecm_m61_mul(index&1 ? pair.y : pair.x,prime_weights[j]);
    const ulong t=ecm_m61_mul(ecm_m61_sub(m,ecm_m61_reduce(g)),inverse_gold);
    const ulong low=ECM_GL_Q*t+g;
    return (ulong2)(low,ecm_gl_product_hi(ECM_GL_Q,t)+(low<g));
}
static inline ulong ecm_mersenne_wide_slice(ulong2 value, int shift) {
    if (shift>=0) return value.x<<shift;
    const uint offset=(uint)-shift;
    if (offset>=64) return value.y>>(offset-64);
    return (value.x>>offset)|(value.y<<(64-offset));
}
#endif

static inline ulong ecm_mersenne_sum(__global const ulong *source, __global const ulong *geometry,
    __global const ulong *weights, uint exponent, uint length, uint digits, uint digit_bits,
    uint coefficient_bits, uint i, __local const ulong *cache, uint cache_first
#if ECM_MERSENNE_CRT61
    , __global const ulong2 *prime, __global const ulong *prime_weights, ulong inverse_gold
#endif
) {
    const uint bit=32*i, width=min(32u,exponent-bit);
    const ulong mask=ecm_mersenne_mask(width);
    ulong sum=0;
#if ECM_MERSENNE_WEIGHTED && !ECM_MERSENNE_CRT61
    const uint wraps=3;
#else
    const uint wraps=2;
#endif
    for (uint wrap=0; wrap<wraps; ++wrap) {
        const uint lo=bit+wrap*exponent, reach=coefficient_bits-1;
        uint first, end;
        const uint from=lo>reach ? lo-reach : 0;
        if (ECM_MERSENNE_WEIGHTED) {
            first=ecm_mersenne_lower(from,length,exponent);
            end=ecm_mersenne_lower(lo+width,length,exponent);
        } else {
            first=(from+digit_bits-1)/digit_bits;
            end=min(2*digits-1,(lo+width+digit_bits-1)/digit_bits);
        }
        for (uint j=first; j<end; ++j) {
            const uint start=ECM_MERSENNE_WEIGHTED ? (uint)geometry[j] : j*digit_bits;
#if ECM_MERSENNE_CRT61
            const ulong2 value=ecm_mersenne_crt61(source,weights,prime,prime_weights,inverse_gold,j,length);
            sum+=ecm_mersenne_wide_slice(value,(int)start-(int)lo)&mask;
#else
            const ulong value=!source || (!wrap && cache)
                ? cache[j-cache_first] : ecm_mersenne_coefficient(source,weights,j,length);
            sum+=(start<=lo ? value>>(lo-start) : value<<(start-lo))&mask;
#endif
        }
    }
    return sum;
}

__kernel void ecm_mersenne_sums(__global ulong *sums, __global const ulong *source,
    __global const ulong *geometry, __global const ulong *weights, uint exponent, uint length,
    uint digits, uint digit_bits, uint coefficient_bits, uint limbs
#if ECM_MERSENNE_CRT61
    , __global const ulong2 *prime, __global const ulong *prime_weights, ulong inverse_gold
#endif
) {
    const uint i=get_global_id(0);
    if (i>=limbs) return;
    const ulong row=get_global_id(1);
    sums[row*limbs+i]=ecm_mersenne_sum(source+row*length,geometry,weights,exponent,length,
                                    digits,digit_bits,coefficient_bits,i,0,0
#if ECM_MERSENNE_CRT61
                                    ,prime+row*(length/2),prime_weights,inverse_gold
#endif
    );
}

static inline ulong ecm_mersenne_transfer(ulong own, ulong previous, ulong last, ulong before_last,
    uint i, uint limbs, uint tail_bits) {
    const ulong tail_mask=ecm_mersenne_mask(tail_bits);
    const ulong tail=(last&tail_mask)+(limbs==1 ? last>>tail_bits : before_last>>32);
    const ulong value=i==limbs-1 ? tail&tail_mask : (uint)own+(i ? previous>>32 : last>>tail_bits);
    return value+(i==0 ? tail>>tail_bits : 0);
}

static inline uint2 ecm_mersenne_carry_sources(__local uint *scan, uint own) {
    const uint lane=get_local_id(0), lanes=get_local_size(0);
#if ECM_MERSENNE_WARP_CARRY
    const uint warp=lane>>5, rank=lane&31;
    uint events, generators;
    __asm volatile("{ .reg .pred valid, generated;"
                   " setp.ne.u32 valid, %2, 0;"
                   " setp.ne.u32 generated, %3, 0;"
                   " vote.sync.ballot.b32 %0, valid, 0xffffffff;"
                   " vote.sync.ballot.b32 %1, generated, 0xffffffff; }"
                   : "=r"(events), "=r"(generators) : "r"(own), "r"(own&1u));
    const uint lower=events&((1u<<rank)-1);
    const uint prev_rank=31-clz(lower|1u), last_rank=31-clz(events|1u);
    uint prior=lower ? 2*(32*warp+prev_rank+1)+((generators>>prev_rank)&1u) : 0;
    uint final=events ? 2*(32*warp+last_rank+1)+((generators>>last_rank)&1u) : 0;
#if ECM_MERSENNE_GROUP > 32
    if (rank==31) scan[warp]=final;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint w=warp; w && !prior;) prior=scan[--w];
    final=0;
    for (uint w=lanes>>5; w && !final;) final=scan[--w];
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
    return (uint2)(prior,final);
#else
    scan[lane]=own;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint step=1; step<lanes; step*=2) {
        const uint left=lane>=step ? scan[lane-step] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        own=max(own,left);
        scan[lane]=own;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return (uint2)(lane ? scan[lane-1] : 0,scan[lanes-1]);
#endif
}

// Last nonpropagating lane supplies the incoming one-bit carry. An
// all-propagating ring represents the modulus, so take carry one to emit zero.
static inline void ecm_mersenne_scan(__global ulong *out, __global ulong *headers, __local uint *scan,
    ulong value, ulong mask, uint i, uint limbs, uint segments, ulong row) {
    const uint lane=get_local_id(0), active=i<limbs;
    const uint own=active && value!=mask ? 2*(lane+1)+(value>mask) : 0;
    const uint2 sources=ecm_mersenne_carry_sources(scan,own);
    const uint prior=sources.x, last=sources.y;
    if (segments==1) {
        const uint carry=prior ? prior&1u : last ? last&1u : 1u;
        if (active) out[i]=(value+carry)&mask;
    } else {
        if (active) out[i]=((value+(prior&1u))&mask)|((ulong)(prior==0)<<32);
        if (lane==0) headers[row*segments+get_group_id(0)]=last ? 1+(last&1u) : 0;
    }
}

#if ECM_MERSENNE_FUSED_PRODUCT
#define ECM_MERSENNE_TILE_LEN (ECM_NTT_TILE*ECM_MERSENNE_RADIX)
static inline ulong ecm_mersenne_local_inverse_scale(ulong v,ulong inverse_scale) {
#if ECM_MERSENNE_WEIGHTED && !defined(ECM_NTT_P)
    return v; // Included in the local inverse digit weights.
#else
    return ecm_field_mul(v,inverse_scale);
#endif
}
static inline void ecm_mersenne_local_outer(__local ulong *values, uint sets, uint inverse,
    __global const ulong *roots_table,__global const ulong *inverse_weights) {
#if ECM_MERSENNE_RADIX > 1 && !ECM_MERSENNE_CUBIC
    const uint width=ECM_NTT_TILE, radix=ECM_MERSENNE_RADIX;
#if ECM_MERSENNE_PFA5
    const __global ulong *constants=roots_table+6*inverse;
#else
    const __global ulong *roots=roots_table+inverse*(ECM_MERSENNE_TILE_LEN+radix);
#endif
    const uint lane=get_local_id(0), lanes=get_local_size(0);
    for (uint idx=lane;idx<sets*width;idx+=lanes) {
        const uint j=idx&(width-1);
        __local ulong *plane=values+radix*(idx-j);
#if ECM_MERSENNE_PFA5
        const uint rotation=ecm_mersenne_radix5_rotation(j,width);
        ulong x[5];
        #pragma unroll
        for (uint t=0;t<5;++t) {
            const uint at=inverse ? t : ecm_mersenne_radix5_plane(t,rotation);
            x[t]=plane[j+at*width];
        }
        ecm_mersenne_radix5_dft(x,constants);
        #pragma unroll
        for (uint t=0;t<5;++t) {
            const uint at=inverse ? ecm_mersenne_radix5_plane(t,rotation) : t;
            const uint digit=j+at*width;
            plane[digit]=inverse ? ecm_gl_mul(x[t],inverse_weights[digit]) : x[t];
        }
#else
        const __global ulong *twiddles=roots+radix+j*radix;
        ulong v[ECM_MERSENNE_RADIX];
        #pragma unroll
        for (uint t=0;t<radix;++t) {
            const ulong x=plane[j+t*width];
            v[t]=inverse ? ecm_field_mul(x,twiddles[t]) : x;
        }
        #pragma unroll
        for (uint t=0;t<radix;++t) {
            ulong y=v[0];
            #pragma unroll
            for (uint r=1;r<radix;++r) {
                const uint k=t*r%radix;
                y=ecm_field_add(y,k ? ecm_field_mul(v[r],roots[k]) : v[r]);
            }
            plane[t*width+j]=!inverse && j ? ecm_field_mul(y,twiddles[t]) : y;
        }
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
}

static inline void ecm_mersenne_local_transform(__local ulong *values,uint sets,uint inverse,
    __global const ulong *outer,__global const ulong *inverse_weights,
    __global const ulong *low, __global const ulong *high,
    uint low_bits,ulong low_count,ulong high_count) {
    if (!inverse) ecm_mersenne_local_outer(values,sets,0,outer,0);
    ecm_ntt_local_planes(values,ECM_NTT_TILE,sets*ECM_MERSENNE_RADIX,inverse,
                         !ECM_MERSENNE_WEIGHTED && inverse,low,high,low_bits,low_count,high_count);
    if (inverse) ecm_mersenne_local_outer(values,sets,1,outer,inverse_weights);
}

static inline void ecm_mersenne_local_carry(__global ulong *out,__local ulong *local_out,
    __local const ulong *sums,__local uint *scan,uint limbs,uint tail_bits) {
    const uint lane=get_local_id(0), lanes=get_local_size(0);
    const uint chunk=(limbs+lanes-1)/lanes, begin=lane*chunk, end=min(limbs,begin+chunk);
    const ulong last=sums[limbs-1], before_last=limbs>1 ? sums[limbs-2] : 0;
    uint own=0;
    for (uint i=begin;i<end;++i) {
        const ulong mask=ecm_mersenne_mask(i==limbs-1 ? tail_bits : 32);
        const ulong value=ecm_mersenne_transfer(sums[i],i ? sums[i-1] : 0,last,before_last,i,limbs,tail_bits);
        if (value!=mask) own=2*(lane+1)+(value>mask);
    }
    const uint2 sources=ecm_mersenne_carry_sources(scan,own);
    const uint prior=sources.x, final=sources.y;
    uint carry=prior ? prior&1u : final ? final&1u : 1u;
    for (uint i=begin;i<end;++i) {
        const ulong mask=ecm_mersenne_mask(i==limbs-1 ? tail_bits : 32);
        const ulong value=ecm_mersenne_transfer(sums[i],i ? sums[i-1] : 0,last,before_last,i,limbs,tail_bits);
        const ulong actual=value+carry;
        if (out) out[i]=actual&mask;
        if (local_out) local_out[i]=actual&mask;
        carry=actual>mask;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

static inline ulong ecm_mersenne_local_sum(__local const ulong *coefficients,
    __global const ulong *geometry,__global const ulong *spans,uint exponent,uint digit_bits,uint i) {
    const uint bit=32*i, width=min(32u,exponent-bit);
    // The biased linear four-product combination can exceed two full
    // modulus widths, even when each unsigned coefficient fits its field.
    const uint wraps=ECM_MERSENNE_WEIGHTED && exponent>=64 ? 2 : 3;
    const ulong mask=ecm_mersenne_mask(width);
    ulong total=0;
    for (uint wrap=0;wrap<wraps;++wrap) {
        const uint lo=bit+wrap*exponent;
        const ulong span=spans[wraps*i+wrap];
        for (uint j=(uint)span;j<(uint)(span>>32);++j) {
            const uint start=ECM_MERSENNE_WEIGHTED ? (uint)geometry[j] : j*digit_bits;
            const ulong v=coefficients[j];
            total+=(start<=lo ? v>>(lo-start) : v<<(start-lo))&mask;
        }
    }
    return total;
}

static inline void ecm_mersenne_local_reduce(__global ulong *out,__local ulong *local_out,
    __local ulong *values,__local ulong *sums,__local uint *scan,__global const ulong *geometry,
    __global const ulong *weights,__global const ulong *spans,uint exponent,uint digit_bits,uint limbs,uint tail_bits,
    __global const ulong *x,__global const ulong *y,uint lift) {
    const uint lane=get_local_id(0), lanes=get_local_size(0);
#if ECM_MERSENNE_CUBIC
    for (uint j=lane;j<ECM_MERSENNE_TILE_LEN;j+=lanes) {
        const uint at=(j%3)*ECM_NTT_TILE+(j&(ECM_NTT_TILE-1));
        sums[j]=ecm_gl_mul(values[at],weights[j]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint i=lane;i<limbs;i+=lanes)
        values[i]=ecm_mersenne_local_sum(sums,geometry,spans,exponent,digit_bits,i);
    barrier(CLK_LOCAL_MEM_FENCE);
    ecm_mersenne_local_carry(out,local_out,values,scan,limbs,tail_bits);
#else
#if ECM_MERSENNE_WEIGHTED && !ECM_MERSENNE_PFA5
    for (uint j=lane;j<ECM_MERSENNE_TILE_LEN;j+=lanes) {
        ulong v=ecm_field_integer(ecm_field_mul(values[j],weights[j]));
#if ECM_MERSENNE_LIFT_TYPE20
        if (lift) {
            // Off-diagonal pairs in X² and Y² have even multiplicity. A
            // diagonal contributes to parity only at digit weight one.
            uint parity=0;
            if (lift>1 && !(j&1)) {
                const uint at=(uint)geometry[j];
                const uint first=(uint)geometry[j/2], second=(uint)geometry[(j+ECM_MERSENNE_TILE_LEN)/2];
                if (2*first==at) parity^=(uint)((x[first>>5]^y[first>>5])>>(first&31))^(lift==3);
                if (2*second==at+exponent) parity^=(uint)((x[second>>5]^y[second>>5])>>(second&31))^(lift==3);
            }
            if ((v^parity)&1) v+=(ulong)ECM_NTT_P*ECM_NTT_Q;
        }
#endif
        values[j]=v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
    for (uint i=lane;i<limbs;i+=lanes)
        sums[i]=ecm_mersenne_local_sum(values,geometry,spans,exponent,digit_bits,i);
    barrier(CLK_LOCAL_MEM_FENCE);
    ecm_mersenne_local_carry(out,local_out,sums,scan,limbs,tail_bits);
#endif
}

static inline void ecm_mersenne_product_tile(__global ulong *out,
    __global const ulong *a, __global const ulong *b,uint mode,
    __local ulong *left,__local ulong *right,__local uint *scan,
    uint exponent, uint digits, uint digit_bits, __global const ulong *spans, uint limbs, uint tail_bits,
    __global const ulong *geometry, __global const ulong *weights, __global const ulong *inverse_weights,
    __global const ulong *outer,ulong inverse_scale, __global const ulong *low, __global const ulong *high,
    uint low_bits, ulong low_count, ulong high_count) {
    const uint lane=get_local_id(0), lanes=get_local_size(0);
    for (uint j=lane;j<ECM_MERSENNE_TILE_LEN;j+=lanes) {
        const uint column=ECM_MERSENNE_CUBIC ? j&(ECM_NTT_TILE-1) : j;
        const uint plane=ECM_MERSENNE_CUBIC ? j/ECM_NTT_TILE : 0;
        left[j]=ecm_mersenne_load_forward(a,column,plane,ECM_NTT_TILE,digits,digit_bits,exponent,geometry,weights);
        if (mode==0)
            right[j]=ecm_mersenne_load_forward(b,column,plane,ECM_NTT_TILE,digits,digit_bits,exponent,geometry,weights);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    ecm_mersenne_local_transform(left,mode==0 ? 2 : 1,0,outer,0,low,high,low_bits,low_count,high_count);
#if ECM_MERSENNE_CUBIC
    const uint width=ECM_NTT_TILE, shift=(3-(exponent%3)*(width%3)%3)%3;
    for (uint j=lane;j<width;j+=lanes) {
        const ulong3 a3=(ulong3)(left[j],left[j+width],left[j+2*width]);
        const ulong3 b3= mode==0 ? (ulong3)(right[j],right[j+width],right[j+2*width]) :
                        mode==1 ? a3 : (ulong3)(b[j],b[j+width],b[j+2*width]);
        const ulong3 point=ecm_mersenne_cubic_mul(a3,b3,shift,mode==1);
        left[j]=ecm_mersenne_local_inverse_scale(point.x,inverse_scale);
        left[j+width]=ecm_mersenne_local_inverse_scale(point.y,inverse_scale);
        left[j+2*width]=ecm_mersenne_local_inverse_scale(point.z,inverse_scale);
    }
#else
    for (uint j=lane;j<ECM_MERSENNE_TILE_LEN;j+=lanes) {
        const ulong item=left[j];
        const ulong rhs=mode==0 ? right[j] : mode==1 ? item : b[j];
        left[j]=ecm_mersenne_local_inverse_scale(ecm_field_mul(item,rhs),inverse_scale);
    }
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
    ecm_mersenne_local_transform(left,1,1,outer,inverse_weights,low,high,low_bits,low_count,high_count);
    ecm_mersenne_local_reduce(out,0,left,right,scan,geometry,inverse_weights,spans,
                             exponent,digit_bits,limbs,tail_bits,0,0,0);
}

__kernel void ecm_mersenne_product_local(__global ulong *out, ulong out_offset, ulong out_stride,
    __global const ulong *a, ulong a_offset, ulong a_stride,
    __global const ulong *b, ulong b_offset, ulong b_stride,uint mode,
    uint exponent,uint digits,uint digit_bits,__global const ulong *spans,uint limbs,uint tail_bits,
    __global const ulong *geometry,__global const ulong *weights,__global const ulong *inverse_weights,
    __global const ulong *outer,ulong inverse_scale,__global const ulong *low,__global const ulong *high,
    uint low_bits,ulong low_count,ulong high_count) {
    __local ulong fields[2*ECM_MERSENNE_TILE_LEN];
    __local uint scan[ECM_MERSENNE_GROUP];
    const ulong row=get_group_id(1);
    ecm_mersenne_product_tile(out+out_offset+row*out_stride,a+a_offset+row*a_stride,b+b_offset+row*b_stride,
                              mode,fields,fields+ECM_MERSENNE_TILE_LEN,scan,exponent,digits,digit_bits,spans,limbs,tail_bits,
                              geometry,weights,inverse_weights,outer,inverse_scale,low,high,low_bits,low_count,high_count);
}

__kernel void ecm_mersenne_product_group(__global ulong *slab,
    ulong4 offsets,ulong4 strides,ulong4 ao,ulong4 as,ulong4 bo,ulong4 bs,uint4 modes,ulong batch,
    uint exponent,uint digits,uint digit_bits,__global const ulong *spans,uint limbs,uint tail_bits,
    __global const ulong *geometry,__global const ulong *weights,__global const ulong *inverse_weights,
    __global const ulong *outer,ulong inverse_scale,__global const ulong *low,__global const ulong *high,
    uint low_bits,ulong low_count,ulong high_count) {
    __local ulong fields[2*ECM_MERSENNE_TILE_LEN];
    __local uint scan[ECM_MERSENNE_GROUP];
    const uint index=get_group_id(1), row=index%(uint)batch;
    const uint op=index/(uint)batch;
    const uint mode=op<2 ? (op==0 ? modes.x : modes.y) : (op==2 ? modes.z : modes.w);
    ecm_mersenne_product_tile(slab+ecm_mersenne_lane(offsets,op)+row*ecm_mersenne_lane(strides,op),
                              slab+ecm_mersenne_lane(ao,op)+row*ecm_mersenne_lane(as,op),
                              slab+ecm_mersenne_lane(bo,op)+row*ecm_mersenne_lane(bs,op),
                              mode,
                              fields,fields+ECM_MERSENNE_TILE_LEN,scan,exponent,digits,digit_bits,spans,limbs,tail_bits,
                              geometry,weights,inverse_weights,outer,inverse_scale,low,high,low_bits,low_count,high_count);
}

#if ECM_MERSENNE_EDWARDS_LOCAL
#if ECM_MERSENNE_EDWARDS_POINT
static inline void ecm_mersenne_pack_local_in_place(__local ulong *words,uint digits,uint digit_bits,uint exponent,
    __global const ulong *geometry,__global const ulong *weights) {
    const uint lane=get_local_id(0);
    const uint per_lane=(ECM_MERSENNE_TILE_LEN+ECM_MERSENNE_GROUP-1)/ECM_MERSENNE_GROUP;
    ulong packed[(ECM_MERSENNE_TILE_LEN+ECM_MERSENNE_GROUP-1)/ECM_MERSENNE_GROUP];
    for (uint k=0;k<per_lane;++k) {
        const uint j=lane+k*ECM_MERSENNE_GROUP;
        ulong value=0;
        if (j<digits) {
            const ulong g=ECM_MERSENNE_WEIGHTED ? geometry[j] : (ulong)j*digit_bits;
            const uint start=(uint)g, limb=start>>5, shift=start&31;
            const uint width=ECM_MERSENNE_WEIGHTED ? (uint)(g>>32) : min(digit_bits,exponent-start);
            ulong window=(uint)words[limb];
            if (shift+width>32) window|=(ulong)(uint)words[limb+1]<<32;
            value=ecm_mersenne_encode((window>>shift)&ecm_mersenne_mask(width),j,digits,weights);
        }
        packed[k]=value;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint k=0;k<per_lane;++k) {
        const uint j=lane+k*ECM_MERSENNE_GROUP;
        if (j<ECM_MERSENNE_TILE_LEN) words[j]=packed[k];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}
#endif

__kernel void ecm_mersenne_square_bias(__global ulong *bias, uint length) {
    const size_t i=get_global_id(0);
    if (i<length) {
        const ulong value=bias[i];
        bias[i]=ecm_field_mul(value,value);
    }
}

__kernel void ecm_mersenne_edwards_local(
    __global ulong *e,ulong e_offset,ulong e_stride,
    __global ulong *g,ulong g_offset,ulong g_stride,
    __global ulong *h,ulong h_offset,ulong h_stride,
    __global ulong *f,ulong f_offset,ulong f_stride,
    __global const ulong *x,ulong x_offset,ulong x_stride,
    __global const ulong *y,ulong y_offset,ulong y_stride,
    __global const ulong *z,ulong z_offset,ulong z_stride,
    __global const ulong *bias,
    uint exponent,uint digits,uint digit_bits,__global const ulong *spans,uint limbs,uint tail_bits,
    __global const ulong *geometry,__global const ulong *weights,__global const ulong *inverse_weights,
    __global const ulong *outer,ulong inverse_scale,__global const ulong *low,__global const ulong *high,
    uint low_bits,ulong low_count,ulong high_count,uint point_outputs,uint rounds) {
    __local ulong fields[4*ECM_MERSENNE_TILE_LEN];
    __local ulong *first=fields, *second=fields+ECM_MERSENNE_TILE_LEN;
    __local ulong *third=fields+2*ECM_MERSENNE_TILE_LEN, *fourth=fields+3*ECM_MERSENNE_TILE_LEN;
    __local ulong sums[ECM_MERSENNE_TILE_LEN];
    __local uint scan[ECM_MERSENNE_GROUP];
    const uint lane=get_local_id(0), lanes=get_local_size(0);
    const uint points=ECM_MERSENNE_EDWARDS_POINT ? point_outputs : 0;
    const ulong row=get_group_id(1);
    x+=x_offset+row*x_stride; y+=y_offset+row*y_stride; z+=z_offset+row*z_stride;
    for (uint j=lane;j<ECM_MERSENNE_TILE_LEN;j+=lanes) {
        first[j]=ecm_mersenne_load_forward(x,j,0,ECM_MERSENNE_TILE_LEN,digits,digit_bits,exponent,geometry,weights);
        second[j]=ecm_mersenne_load_forward(y,j,0,ECM_MERSENNE_TILE_LEN,digits,digit_bits,exponent,geometry,weights);
        third[j]=ecm_mersenne_load_forward(z,j,0,ECM_MERSENNE_TILE_LEN,digits,digit_bits,exponent,geometry,weights);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    e+=e_offset+row*e_stride; g+=g_offset+row*g_stride;
    h+=h_offset+row*h_stride; f+=f_offset+row*f_stride;
    const uint count=ECM_MERSENNE_EDWARDS_POINT && !ECM_MERSENNE_WEIGHTED ? rounds : 1;
    for (uint round=0;round<count;++round) {
        const bool last=round+1==count;
#if ECM_MERSENNE_EDWARDS_POINT && !ECM_MERSENNE_WEIGHTED
        if (round) {
            for (uint op=0;op<3;++op)
                ecm_mersenne_pack_local_in_place(fields+op*ECM_MERSENNE_TILE_LEN,digits,digit_bits,exponent,geometry,weights);
        }
#endif
        ecm_mersenne_local_transform(first,3,0,outer,0,low,high,low_bits,low_count,high_count);
        for (uint j=lane;j<ECM_MERSENNE_TILE_LEN;j+=lanes) {
            const ulong a=first[j], b=second[j], c=third[j], mm=bias[j];
            const ulong aa=ecm_field_mul(a,a), bb=ecm_field_mul(b,b), cc=ecm_field_mul(c,c);
            const ulong ab=ecm_field_mul(a,b), gg=ecm_field_add(aa,bb);
            const ulong d=ecm_field_sub(mm,cc);
            first[j]=ecm_mersenne_local_inverse_scale(ecm_field_add(ab,ab),inverse_scale);
            second[j]=ecm_mersenne_local_inverse_scale(gg,inverse_scale);
            third[j]=ecm_mersenne_local_inverse_scale(ecm_field_add(aa,ecm_field_sub(mm,bb)),inverse_scale);
#if ECM_MERSENNE_SHARED_TYPE20
            fourth[j]=ecm_mersenne_local_inverse_scale(cc,inverse_scale);
#else
            fourth[j]=ecm_mersenne_local_inverse_scale(ecm_field_add(gg,ecm_field_add(d,d)),inverse_scale);
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        ecm_mersenne_local_transform(first,4,1,outer,inverse_weights,low,high,low_bits,low_count,high_count);
        for (uint op=0;op<4;++op) {
            __local ulong *values=op==0 ? first : op==1 ? second : op==2 ? third : fourth;
            __global ulong *out=op==0 ? e : op==1 ? g : op==2 ? h : f;
#if ECM_MERSENNE_SHARED_TYPE20
            __local ulong *kept=op==1 ? first : op==3 ? second : 0;
            const uint lift=ECM_MERSENNE_LIFT_TYPE20 && op<3 ? op+1 : 0;
            if (op==3) out=0;
#else
            __local ulong *kept=0;
            const uint lift=0;
#endif
            if (points) {
                out=0;
                kept=values;
            }
            ecm_mersenne_local_reduce(out,kept,values,sums,scan,geometry,inverse_weights,spans,
                                     exponent,digit_bits,limbs,tail_bits,x,y,lift);
        }
#if ECM_MERSENNE_SHARED_TYPE20
        // The transformed F uses Z² alone so every transform needs at most
        // twice the single-product coefficient capacity. Form F in the ring.
        for (uint i=lane;i<limbs;i+=lanes) {
            const ulong mask=ecm_mersenne_mask(i==limbs-1 ? tail_bits : 32);
            sums[i]=points ? second[i]+2*(mask-fourth[i]) : first[i]+2*(mask-second[i]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        ecm_mersenne_local_carry(points?0:f,points?fourth:0,sums,scan,limbs,tail_bits);
#endif
#if ECM_MERSENNE_EDWARDS_POINT
        if (points) {
            for (uint op=0;op<4;++op)
                ecm_mersenne_pack_local_in_place(fields+op*ECM_MERSENNE_TILE_LEN,digits,digit_bits,exponent,geometry,weights);
            ecm_mersenne_local_transform(first,4,0,outer,0,low,high,low_bits,low_count,high_count);
            for (uint j=lane;j<ECM_MERSENNE_TILE_LEN;j+=lanes) {
                const ulong ej=first[j],gj=second[j],hj=third[j],fj=fourth[j];
                first[j]=ecm_mersenne_local_inverse_scale(ecm_field_mul(ej,fj),inverse_scale);
                second[j]=ecm_mersenne_local_inverse_scale(ecm_field_mul(gj,hj),inverse_scale);
                third[j]=ecm_mersenne_local_inverse_scale(ecm_field_mul(fj,gj),inverse_scale);
                if (points==4) fourth[j]=ecm_mersenne_local_inverse_scale(ecm_field_mul(ej,hj),inverse_scale);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            ecm_mersenne_local_transform(first,points,1,outer,inverse_weights,low,high,low_bits,low_count,high_count);
            for (uint op=0;op<points;++op) {
                __local ulong *values=fields+op*ECM_MERSENNE_TILE_LEN;
                __global ulong *out=op==0 ? e : op==1 ? g : op==2 ? h : f;
                ecm_mersenne_local_reduce(last ? out : 0,last ? 0 : values,values,sums,scan,geometry,inverse_weights,spans,
                                         exponent,digit_bits,limbs,tail_bits,0,0,0);
            }
        }
#endif
    }
}
#endif
#endif

__kernel void ecm_mersenne_normalize(__global ulong *out, ulong offset, ulong stride,
    __global const ulong *sums, __global ulong *headers, uint limbs, uint tail_bits, uint segments) {
    __local uint scan[ECM_MERSENNE_GROUP];
    const uint i=get_global_id(0);
    const ulong row=get_group_id(1);
    sums+=row*limbs;
    const ulong mask=ecm_mersenne_mask(i==limbs-1 ? tail_bits : 32);
    const ulong value=i<limbs ? ecm_mersenne_transfer(sums[i],i ? sums[i-1] : 0,
        sums[limbs-1],limbs>1 ? sums[limbs-2] : 0,i,limbs,tail_bits) : 0;
    ecm_mersenne_scan(out+offset+row*stride,headers,scan,value,mask,i,limbs,segments,row);
}

__kernel void ecm_mersenne_reduce_short(__global ulong *out, ulong offset, ulong stride,
    __global const ulong *source, __global const ulong *geometry, __global const ulong *weights,
    __global ulong *headers, uint exponent, uint length, uint digits, uint digit_bits,
    uint coefficient_bits, uint limbs, uint tail_bits
#if ECM_MERSENNE_CRT61
    , __global const ulong2 *prime, __global const ulong *prime_weights, ulong inverse_gold
#endif
) {
    __local ulong sums[ECM_MERSENNE_GROUP];
    __local uint scan[ECM_MERSENNE_GROUP];
    const uint i=get_local_id(0);
    const ulong row=get_group_id(1);
    if (i<limbs) sums[i]=ecm_mersenne_sum(source+row*length,geometry,weights,exponent,length,
                                         digits,digit_bits,coefficient_bits,i,0,0
#if ECM_MERSENNE_CRT61
                                         ,prime+row*(length/2),prime_weights,inverse_gold
#endif
    );
    barrier(CLK_LOCAL_MEM_FENCE);
    const ulong mask=ecm_mersenne_mask(i==limbs-1 ? tail_bits : 32);
    const ulong value=i<limbs ? ecm_mersenne_transfer(sums[i],i ? sums[i-1] : 0,
        sums[limbs-1],limbs>1 ? sums[limbs-2] : 0,i,limbs,tail_bits) : 0;
    ecm_mersenne_scan(out+offset+row*stride,headers,scan,value,mask,i,limbs,1,row);
}

#if ECM_MERSENNE_FUSED_CARRY
__kernel void ecm_mersenne_reduce_segmented(__global ulong *out, ulong offset, ulong stride,
    __global const ulong *source, __global const ulong *geometry, __global const ulong *weights,
    __global ulong *headers, uint exponent, uint length, uint digits, uint digit_bits,
    uint coefficient_bits, uint limbs, uint tail_bits, uint segments, __local ulong *cache) {
    __local ulong sums[ECM_MERSENNE_GROUP];
    __local uint scan[ECM_MERSENNE_GROUP];
    const uint i=get_global_id(0), lane=get_local_id(0), lanes=get_local_size(0), begin=i-lane;
    const uint prior=begin ? begin-1 : 0, end_word=min(limbs,begin+lanes);
    const uint reach=coefficient_bits-1, start_bit=prior*32;
    const uint from=start_bit>reach ? start_bit-reach : 0;
    const uint to=min(exponent,end_word*32);
    const uint begin_digit=ECM_MERSENNE_WEIGHTED
        ? ecm_mersenne_lower(from,length,exponent) : (from+digit_bits-1)/digit_bits;
    const uint end_digit=ECM_MERSENNE_WEIGHTED
        ? ecm_mersenne_lower(to,length,exponent) : min(2*digits-1,(to+digit_bits-1)/digit_bits);
    const ulong row=get_group_id(1);
    source+=row*length;
    for (uint j=begin_digit+lane; j<end_digit; j+=lanes)
        cache[j-begin_digit]=ecm_mersenne_coefficient(source,weights,j,length);
    barrier(CLK_LOCAL_MEM_FENCE);
    if (i<limbs)
        sums[lane]=ecm_mersenne_sum(source,geometry,weights,exponent,length,
                                  digits,digit_bits,coefficient_bits,i,cache,begin_digit);
    barrier(CLK_LOCAL_MEM_FENCE);
    const ulong mask=ecm_mersenne_mask(i==limbs-1 ? tail_bits : 32);
    ulong value=0;
    if (i==0) {
        const ulong last=segments==1 ? sums[limbs-1] :
            ecm_mersenne_sum(source,geometry,weights,exponent,length,digits,digit_bits,coefficient_bits,limbs-1,0,0);
        ulong before_last=0;
        if (limbs>1)
            before_last=segments==1 ? sums[limbs-2] :
                ecm_mersenne_sum(source,geometry,weights,exponent,length,digits,digit_bits,coefficient_bits,limbs-2,0,0);
        value=ecm_mersenne_transfer(sums[0],0,last,before_last,0,limbs,tail_bits);
    } else if (i<limbs) {
        const ulong previous=lane ? sums[lane-1] :
            ecm_mersenne_sum(source,geometry,weights,exponent,length,digits,digit_bits,coefficient_bits,i-1,cache,begin_digit);
        value=(sums[lane]&mask)+(previous>>32);
        if (i==limbs-1) value&=mask;
    }
    ecm_mersenne_scan(out+offset+row*stride,headers,scan,value,mask,i,limbs,segments,row);
}
#endif

__kernel void ecm_mersenne_addsub(__global ulong *out, ulong offset, ulong stride,
    __global const ulong *a, ulong a_offset, ulong a_stride,
    __global const ulong *b, ulong b_offset, ulong b_stride, uint subtract,
    __global ulong *headers, uint limbs, uint tail_bits, uint segments) {
    __local uint scan[ECM_MERSENNE_GROUP];
    const uint i=get_global_id(0);
    const ulong row=get_group_id(1);
    const ulong mask=ecm_mersenne_mask(i==limbs-1 ? tail_bits : 32);
    ulong value=0;
    if (i<limbs) {
        const ulong left=(uint)a[a_offset+row*a_stride+i], right=(uint)b[b_offset+row*b_stride+i];
        value=left+(subtract ? mask-right : right);
    }
    ecm_mersenne_scan(out+offset+row*stride,headers,scan,value,mask,i,limbs,segments,row);
}

__kernel void ecm_mersenne_finish(__global ulong *out, ulong offset, ulong stride,
    __global const ulong *headers, uint limbs, uint tail_bits, uint segments) {
    __local uint choices[ECM_MERSENNE_GROUP];
    const uint lane=get_local_id(0), lanes=get_local_size(0), segment=get_group_id(0);
    const ulong row=get_group_id(1);
    uint nearest=2*segments+1;
    for (uint delta=lane; delta<segments; delta+=lanes) {
        const uint j=(segment+segments-1-delta)%segments;
        const uint header=(uint)headers[row*segments+j];
        if (header) { nearest=2*delta+header-1; break; }
    }
    choices[lane]=nearest;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint step=lanes/2; step; step/=2) {
        if (lane<step) choices[lane]=min(choices[lane],choices[lane+step]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const uint i=get_global_id(0);
    if (i<limbs) {
        const ulong mask=ecm_mersenne_mask(i==limbs-1 ? tail_bits : 32);
        __global ulong *dest=out+offset+row*stride+i;
        const ulong value=*dest;
        *dest=(value+((value>>32)&choices[0]&1))&mask;
    }
}
