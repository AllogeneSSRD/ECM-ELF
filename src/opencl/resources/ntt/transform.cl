// Forward DIF: natural input -> bit-reversed spectrum.
// Inverse DIT: that spectrum -> natural output. No permutation buffer.
// Kernels use a real second NDRange dimension for independent batch members.
#ifndef ECM_NTT_TILE_BITS
#define ECM_NTT_TILE_BITS 8
#endif
#define ECM_NTT_TILE ((ulong)1 << ECM_NTT_TILE_BITS)
#ifndef ECM_NTT_RADIX4
#define ECM_NTT_RADIX4 1
#endif

static inline ulong ecm_ntt_root(__global const ulong *low, __global const ulong *high,
                         ulong exponent, uint inverse, uint low_bits,
                         ulong low_count, ulong high_count) {
#if ECM_NTT_FULL_ROOTS
    return low[(ulong)inverse*low_count + exponent];
#else
    const ulong a = low[(ulong)inverse*low_count + (exponent & (low_count-1))];
    const ulong index = exponent >> low_bits;
    return index ? ecm_field_mul(a,high[(ulong)inverse*high_count + index]) : a;
#endif
}

static inline ulong2 ecm_ntt_pair(ulong u, ulong v, ulong w, uint inverse, ulong j) {
    if (inverse) {
        const ulong t = j ? ecm_field_mul(v,w) : v;
        return (ulong2)(ecm_field_add(u,t), ecm_field_sub(u,t));
    }
    const ulong d = ecm_field_sub(u,v);
    return (ulong2)(ecm_field_add(u,v), j ? ecm_field_mul(d,w) : d);
}

static inline ulong ecm_ntt_imaginary(ulong value, ulong n, uint inverse,
    __global const ulong *low, __global const ulong *high,
    uint low_bits, ulong low_count, ulong high_count) {
#ifdef ECM_NTT_P
    const ulong root=inverse ? ECM_NTT_INVERSE_QUARTER_TURN : ECM_NTT_QUARTER_TURN;
    return ecm_field_mul(value,root);
#else
    // For every 2-power root generated from 7, its quarter-turn is 2^48.
    const ulong rotated=ecm_gl_reduce(value<<48,value>>16);
    return inverse ? ecm_gl_sub(0,rotated) : rotated;
#endif
}

static inline ulong4 ecm_ntt_quad(ulong4 x, ulong j, ulong n, uint inverse,
                            __global const ulong *low, __global const ulong *high,
                            uint low_bits, ulong low_count, ulong high_count) {
    ulong w1=0,w2=0,w3=0;
    if (j) {
        w1=ecm_ntt_root(low,high,j,inverse,low_bits,low_count,high_count);
        w2=ecm_ntt_root(low,high,2*j,inverse,low_bits,low_count,high_count);
        const ulong k=3*j;
        w3=ecm_ntt_root(low,high,k & (n/2-1),inverse,low_bits,low_count,high_count);
        if (k>=n/2) w3=ecm_field_sub(0,w3);
    }
    if (inverse) {
        if (j) {
            x.y=ecm_field_mul(x.y,w2);
            x.z=ecm_field_mul(x.z,w1);
            x.w=ecm_field_mul(x.w,w3);
        }
        const ulong a=ecm_field_add(x.x,x.y), b=ecm_field_sub(x.x,x.y);
        const ulong c=ecm_field_add(x.z,x.w);
        const ulong d=ecm_ntt_imaginary(ecm_field_sub(x.z,x.w),n,inverse,low,high,low_bits,low_count,high_count);
        return (ulong4)(ecm_field_add(a,c),ecm_field_add(b,d),ecm_field_sub(a,c),ecm_field_sub(b,d));
    }
    const ulong a=ecm_field_add(x.x,x.z), b=ecm_field_add(x.y,x.w);
    const ulong c=ecm_field_sub(x.x,x.z);
    const ulong d=ecm_ntt_imaginary(ecm_field_sub(x.y,x.w),n,inverse,low,high,low_bits,low_count,high_count);
    ulong4 y=(ulong4)(ecm_field_add(a,b),ecm_field_sub(a,b),ecm_field_add(c,d),ecm_field_sub(c,d));
    if (j) {
        y.y=ecm_field_mul(y.y,w2);
        y.z=ecm_field_mul(y.z,w1);
        y.w=ecm_field_mul(y.w,w3);
    }
    return y;
}

static inline ulong ecm_ntt_local_result(ulong value,uint decode) {
#ifdef ECM_NTT_P
    if (decode) return ecm_field_integer(ecm_field_mul(value,ecm_field_digit(1)));
#endif
    return value;
}

static inline void ecm_ntt_local_planes(__local ulong *values, ulong n, uint planes, uint inverse,uint decode,
                         __global const ulong *low, __global const ulong *high,
                         uint low_bits, ulong low_count, ulong high_count) {
    const ulong lane=get_local_id(0), lanes=get_local_size(0);
    for (uint layers=0; layers<ECM_NTT_TILE_BITS;) {
        const uint pair=ECM_NTT_RADIX4 && layers+1<ECM_NTT_TILE_BITS;
        const uint radix_bits=pair ? 2 : 1;
        const uint stride_bits=inverse ? layers : ECM_NTT_TILE_BITS-layers-radix_bits;
        const ulong stride=(ulong)1<<stride_bits;
        const ulong root_step=n>>(stride_bits+radix_bits);
        const uint final=decode && layers+radix_bits==ECM_NTT_TILE_BITS;
        if (pair) {
            for (ulong tid=lane; tid<planes*(ECM_NTT_TILE/4); tid+=lanes) {
                const ulong j=tid & (stride-1), i=4*(tid-j)+j;
                const ulong4 x=(ulong4)(values[i],values[i+stride],values[i+2*stride],values[i+3*stride]);
                const ulong4 y=ecm_ntt_quad(x,j*root_step,n,inverse,low,high,low_bits,low_count,high_count);
                values[i]=ecm_ntt_local_result(y.x,final);
                values[i+stride]=ecm_ntt_local_result(y.y,final);
                values[i+2*stride]=ecm_ntt_local_result(y.z,final);
                values[i+3*stride]=ecm_ntt_local_result(y.w,final);
            }
        } else {
            for (ulong tid=lane; tid<planes*(ECM_NTT_TILE/2); tid+=lanes) {
                const ulong j=tid & (stride-1), i=2*(tid-j)+j;
                const ulong w=j ? ecm_ntt_root(low,high,j*root_step,inverse,
                                               low_bits,low_count,high_count) : 0;
                const ulong2 y=ecm_ntt_pair(values[i],values[i+stride],w,inverse,j);
                values[i]=ecm_ntt_local_result(y.x,final);
                values[i+stride]=ecm_ntt_local_result(y.y,final);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        layers+=radix_bits;
    }
}

static inline void ecm_ntt_local(__local ulong *values, ulong n, uint inverse,
                         __global const ulong *low, __global const ulong *high,
                         uint low_bits, ulong low_count, ulong high_count) {
    ecm_ntt_local_planes(values,n,1,inverse,0,low,high,low_bits,low_count,high_count);
}

#ifndef ECM_NTT_HELPERS_ONLY
__kernel void ecm_ntt_global(__global ulong *data, ulong offset, ulong stride,
                            ulong n, ulong span_half, uint inverse,
                            __global const ulong *low, __global const ulong *high,
                            uint low_bits, ulong low_count, ulong high_count) {
    const ulong tid = (ulong)get_global_id(0);
    if (tid >= n/2) return;
    const ulong j = tid % span_half;
    const ulong i = (tid/span_half)*(2*span_half) + j;
    const ulong base = offset + (ulong)get_global_id(1)*stride;
    const ulong w = j ? ecm_ntt_root(low,high,j*(n/(2*span_half)),inverse,
                                      low_bits,low_count,high_count) : 0;
    const ulong2 result=ecm_ntt_pair(data[base+i],data[base+i+span_half],w,inverse,j);
    data[base+i]=result.x; data[base+i+span_half]=result.y;
}

__kernel void ecm_ntt_global4(__global ulong *data, ulong offset, ulong stride,
                             ulong n, ulong quarter, uint inverse,
                             __global const ulong *low, __global const ulong *high,
                             uint low_bits, ulong low_count, ulong high_count) {
    const ulong tid=get_global_id(0);
    if (tid>=n/4) return;
    const ulong j=tid & (quarter-1);
    const ulong base=offset+(ulong)get_global_id(1)*stride+4*(tid-j)+j;
    const ulong4 x=(ulong4)(data[base],data[base+quarter],data[base+2*quarter],data[base+3*quarter]);
    const ulong4 y=ecm_ntt_quad(x,j*(n/(4*quarter)),n,inverse,low,high,low_bits,low_count,high_count);
    data[base]=y.x; data[base+quarter]=y.y; data[base+2*quarter]=y.z; data[base+3*quarter]=y.w;
}

__kernel void ecm_ntt_tile(__global ulong *data, __global const ulong *other,
                          ulong offset, ulong stride, ulong n, uint inverse,
                          uint product, ulong scale,
                          __global const ulong *low, __global const ulong *high,
                          uint low_bits, ulong low_count, ulong high_count) {
    __local ulong values[ECM_NTT_TILE];
    const ulong lane = (ulong)get_local_id(0), lanes = (ulong)get_local_size(0);
    const ulong base = offset + (ulong)get_group_id(1)*stride
                        + (ulong)get_group_id(0)*ECM_NTT_TILE;
    for (ulong i=lane; i<ECM_NTT_TILE; i+=lanes) {
        ulong v = data[base+i];
        if (inverse) {
            if (product) v = ecm_field_mul(v,other[base+i]);
            v = ecm_field_mul(v,scale);
        }
        values[i] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    ecm_ntt_local(values,n,inverse,low,high,low_bits,low_count,high_count);
    for (ulong i=lane; i<ECM_NTT_TILE; i+=lanes) data[base+i] = values[i];
}
#endif
