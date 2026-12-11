// Batched linear coordinate operations on canonical Mersenne residues.
// Each term encodes the source slot, sign and optional factor of two. All
// destination slots of a layer are disjoint from its source slots.
static inline ulong point_term(__global const ulong *state, ulong curve, ulong plane,
    uint word, ulong mask, uint term) {
    if (!term) return 0;
    const ulong slot=(term&65535u)-1;
    const ulong value=(uint)state[slot*plane+curve+word];
    return ((term&65536u) ? mask-value : value)<<((term>>17)&1u);
}

static inline ulong point_raw(__global const ulong *state, ulong curve, ulong plane,
    uint word, uint limbs, uint tail_bits, uint4 op) {
    const uint bits=word==limbs-1 ? tail_bits : 32;
    const ulong mask=(1ul<<bits)-1;
    return point_term(state,curve,plane,word,mask,op.y)
         + point_term(state,curve,plane,word,mask,op.z)
         + point_term(state,curve,plane,word,mask,op.w);
}

static inline uint4 point_operation(uint index, uint4 a, uint4 b, uint4 c, uint4 d) {
    switch (index) {
    case 0: return a;
    case 1: return b;
    case 2: return c;
    default: return d;
    }
}

// Each work-group owns a segment for a wide residue or packs multiple short
// residues. First peel off the carry implied by every raw limb, then resolve
// the remaining one-bit cyclic transfer by the last nonpropagating limb.
__kernel void ecm_ntt_point_linear(__global ulong *state, __global ulong *headers,
    uint limbs, uint tail_bits, uint batch, uint operations, uint lanes, uint segments,
    uint4 a, uint4 b, uint4 c, uint4 d) {
    __local ulong raw[ECM_POINT_GROUP];
    __local uint scan[ECM_POINT_GROUP];
    const uint local_index=get_local_id(0), lane=local_index&(lanes-1);
    const uint tile=(uint)(get_global_id(0)) / lanes;
    const uint row=tile/segments;
    const uint segment=tile%segments, word=segment*lanes+lane;
    const uint operation=row/batch;
    const ulong curve=(row%batch)*limbs, plane=(ulong)batch*limbs;
    const uint4 op=point_operation(operation,a,b,c,d);
    const int active=operation<operations && word<limbs;
    const ulong tail_mask=(1ul<<tail_bits)-1;
    const ulong mask=word==limbs-1 ? tail_mask : 0xfffffffful;
    raw[local_index]=active ? point_raw(state,curve,plane,word,limbs,tail_bits,op) : 0;
    barrier(CLK_LOCAL_MEM_FENCE);
    ulong value=0;
    if (active) {
        ulong previous;
        if (lane) previous=raw[local_index-1];
        else if (word) previous=point_raw(state,curve,plane,word-1,limbs,tail_bits,op);
        else {
            const ulong last=segments==1 ? raw[local_index+limbs-1]
                : point_raw(state,curve,plane,limbs-1,limbs,tail_bits,op);
            const ulong before_last=limbs==1 ? 0 : segments==1 ? raw[local_index+limbs-2]
                : point_raw(state,curve,plane,limbs-2,limbs,tail_bits,op);
            const ulong tail=(last&tail_mask)+(limbs==1 ? last>>tail_bits : before_last>>32);
            previous=last>>tail_bits;
            value=tail>>tail_bits;
        }
        value+=((raw[local_index]&mask)+(lane || word ? previous>>32 : previous))&
            (word==limbs-1 ? mask : ~0ul);
    }
    uint own=active && value!=mask ? 2*(lane+1)+(value>mask) : 0;
    scan[local_index]=own;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride=1; stride<lanes; stride*=2) {
        const uint left=lane>=stride ? scan[local_index-stride] : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        own=max(own,left);
        scan[local_index]=own;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const uint prior=lane ? scan[local_index-1] : 0;
    const uint last=scan[local_index-lane+lanes-1];
    if (active) {
        const uint carry=segments==1 ? (prior ? prior&1u : last ? last&1u : 1u) : prior&1u;
        const ulong marker=(ulong)(segments>1 && prior==0)<<32;
        state[(ulong)op.x*plane+curve+word]=((value+carry)&mask)|marker;
    }
    if (segments>1 && !lane) headers[row*segments+segment]=last ? 1+(last&1u) : 0;
}

__kernel void ecm_ntt_point_linear_finish(__global ulong *state, __global const ulong *headers,
    uint limbs, uint tail_bits, uint batch, uint segments, uint4 a, uint4 b, uint4 c, uint4 d) {
    __local uint choices[ECM_POINT_GROUP];
    const uint lane=get_local_id(0), lanes=get_local_size(0);
    const uint group=get_group_id(0), row=group/segments;
    const uint segment=group%segments;
    uint nearest=2*segments+1;
    for (uint delta=lane; delta<segments; delta+=lanes) {
        const uint i=(segment+segments-1-delta)%segments;
        const uint header=(uint)headers[row*segments+i];
        if (header) { nearest=2*delta+header-1; break; }
    }
    choices[lane]=nearest;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint step=lanes/2; step; step/=2) {
        if (lane<step) choices[lane]=min(choices[lane],choices[lane+step]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const uint word=segment*lanes+lane;
    if (word<limbs) {
        const uint4 op=point_operation(row/batch,a,b,c,d);
        const ulong offset=((ulong)op.x*batch+row%batch)*limbs+word;
        const ulong mask=(1ul<<(word==limbs-1 ? tail_bits : 32))-1;
        const ulong value=state[offset];
        state[offset]=(value+((value>>32)&choices[0]&1))&mask;
    }
}
