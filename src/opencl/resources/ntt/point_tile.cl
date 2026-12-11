// A curve occupies one work-group. Its coordinates stay in weighted digit
// order in local memory across the whole NAF slice.
#define POINT_WIDTH (1u << ECM_NTT_TILE_BITS)
#define POINT_N (POINT_WIDTH * ECM_POINT_RADIX)
#define POINT_LIMBS ((ECM_POINT_BITS + 31) / 32)

static inline uint point_start(uint i) {
    return (ECM_POINT_BITS * i + POINT_N - 1) / POINT_N;
}

static inline uint point_width(uint i) { return point_start(i + 1) - point_start(i); }
static inline uint point_mask(uint i) { return (1u << point_width(i)) - 1; }
static inline uint point_previous(uint i) { return i ? i - 1 : POINT_N - 1; }

static inline uint point_extract(__global const ulong *words, uint i) {
    const uint start = point_start(i), limb = start >> 5, shift = start & 31;
    ulong value = (uint)words[limb];
    if (shift + point_width(i) > 32) value |= (ulong)(uint)words[limb + 1] << 32;
    return (uint)(value >> shift) & point_mask(i);
}

static inline void point_load(__local uint *digits, __global const ulong *words) {
    for (uint i = get_local_id(0); i < POINT_N; i += get_local_size(0))
        digits[i] = point_extract(words, i);
    barrier(CLK_LOCAL_MEM_FENCE);
}

static inline void point_store(__global ulong *words, __local const uint *digits, uint zero) {
    for (uint limb = get_local_id(0); limb < POINT_LIMBS; limb += get_local_size(0)) {
        const uint start = 32 * limb, end = min(start + 32, (uint)ECM_POINT_BITS);
        uint value = 0;
        if (!zero) {
            uint i = (start * POINT_N) / ECM_POINT_BITS;
            while (point_start(i + 1) <= start) ++i;
            for (; point_start(i) < end; ++i) {
                const int shift = (int)point_start(i) - (int)start;
                value |= shift >= 0 ? digits[i] << shift : digits[i] >> -shift;
            }
        }
        words[limb] = value;
    }
}

// Each sum is the contribution to one digit. First distribute its integer
// carry to the next digit, then resolve the remaining one-bit cyclic carries.
// All-ones digits are a valid redundant zero until exporting the slice.
static inline void point_carry(__local uint *out, __local ulong *sums, __local uint *carry) {
    const uint lane = get_local_id(0), lanes = get_local_size(0);
    for (uint i = lane; i < POINT_N; i += lanes) {
        const uint prior = point_previous(i);
        carry[i] = (uint)(sums[i] & point_mask(i)) + (uint)(sums[prior] >> point_width(prior));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint i = lane; i < POINT_N; i += lanes) {
        uint from = point_previous(i);
        while (from != i && carry[from] == point_mask(from))
            from = point_previous(from);
        out[i] = (carry[i] + (carry[from] > point_mask(from))) & point_mask(i);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

static inline void point_add(__local uint *out, __local const uint *a, __local const uint *b, uint subtract,
                             __local ulong *sums, __local uint *carry) {
    for (uint i = get_local_id(0); i < POINT_N; i += get_local_size(0))
        sums[i] = a[i] + (subtract ? (b[i] ^ point_mask(i)) : b[i]);
    barrier(CLK_LOCAL_MEM_FENCE);
    point_carry(out, sums, carry);
}

static inline void point_coefficients(__local uint *out, __local const ulong *coefficients,
                                      __local ulong *sums, __local uint *carry) {
    for (uint i = get_local_id(0); i < POINT_N; i += get_local_size(0)) {
        const uint mask = point_mask(i);
        ulong sum = coefficients[i] & mask;
        uint prev = point_previous(i);
        for (uint shift = point_width(prev); shift < ECM_POINT_COEFFICIENT_BITS; shift += point_width(prev)) {
            sum += (coefficients[prev] >> shift) & mask;
            prev = point_previous(prev);
        }
        sums[i] = sum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    point_carry(out, sums, carry);
}

static inline void point_outer(__local ulong *values, uint packs, uint inverse, __global const ulong *outer) {
#if ECM_POINT_RADIX == 3
    const __global ulong *roots = outer + inverse * (POINT_N + 3);
    for (uint index = get_local_id(0); index < packs * POINT_WIDTH; index += get_local_size(0)) {
        const uint j = index & (POINT_WIDTH - 1);
        __local ulong *row = values + (index / POINT_WIDTH) * POINT_N + j;
        const __global ulong *w = roots + 3 + 3*j;
        ulong a = row[0], b = row[POINT_WIDTH], c = row[2*POINT_WIDTH];
        if (inverse) {
            a = ecm_field_mul(a, w[0]);
            b = ecm_field_mul(b, w[1]);
            c = ecm_field_mul(c, w[2]);
        }
        row[0] = ecm_field_add(a, ecm_field_add(b, c));
        // The nontrivial cube roots satisfy omega^2 = -1 - omega.
        const ulong difference = ecm_field_mul(ecm_field_sub(b, c), roots[1]);
        const ulong y = ecm_field_add(ecm_field_sub(a, c), difference);
        const ulong z = ecm_field_sub(ecm_field_sub(a, b), difference);
        row[POINT_WIDTH] = !inverse && j ? ecm_field_mul(y, w[1]) : y;
        row[2*POINT_WIDTH] = !inverse && j ? ecm_field_mul(z, w[2]) : z;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
}

static inline void point_transform(__local ulong *values, uint packs, uint inverse,
                                   __global const ulong *outer, __global const ulong *low,
                                   __global const ulong *high, uint low_bits, ulong low_count, ulong high_count) {
    if (!inverse) point_outer(values, packs, 0, outer);
    ecm_ntt_local_planes(values, POINT_WIDTH, packs * ECM_POINT_RADIX, inverse, 0,
                          low, high, low_bits, low_count, high_count);
    if (inverse) point_outer(values, packs, 1, outer);
}

static inline ulong point_weight(uint digit, uint i, __global const ulong *weights) {
    return ecm_field_mul(ecm_field_digit(digit), weights[i]);
}

static inline ulong point_inverse_scale(ulong value, ulong scale) {
#if ECM_POINT_SCALED_INVERSE
    return value;
#else
    return ecm_field_mul(value, scale);
#endif
}

static inline void point_collect(__local uint *out, __local ulong *field, __local ulong *sums,
                                 __local uint *carry, __global const ulong *inverse_weights) {
    for (uint i = get_local_id(0); i < POINT_N; i += get_local_size(0))
        field[i] = ecm_field_integer(ecm_field_mul(field[i], inverse_weights[i]));
    barrier(CLK_LOCAL_MEM_FENCE);
    point_coefficients(out, field, sums, carry);
}

static inline void point_mul(__local uint *out, __local const uint *a, __local const uint *b,
                             __local ulong *left,
                             __local ulong *sums, __local uint *carry,
                             __global const ulong *weights, __global const ulong *inverse_weights,
                             __global const ulong *outer, __global const ulong *low, __global const ulong *high,
                             uint low_bits, ulong low_count, ulong high_count, ulong scale) {
    const uint lane = get_local_id(0), lanes = get_local_size(0), square = a == b;
    __local ulong *right = left + POINT_N;
    for (uint i = lane; i < POINT_N; i += lanes) {
        left[i] = point_weight(a[i], i, weights);
        if (!square) right[i] = point_weight(b[i], i, weights);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    point_transform(left, square ? 1 : 2, 0, outer, low, high, low_bits, low_count, high_count);
    for (uint i = lane; i < POINT_N; i += lanes)
        left[i] = point_inverse_scale(ecm_field_mul(left[i], square ? left[i] : right[i]), scale);
    barrier(CLK_LOCAL_MEM_FENCE);
    point_transform(left, 1, 1, outer, low, high, low_bits, low_count, high_count);
    point_collect(out, left, sums, carry, inverse_weights);
}

#define POINT_ADD(a, b, c) point_add(a,b,c,0,sums,carry)
#define POINT_SUB(a, b, c) point_add(a,b,c,1,sums,carry)
#define POINT_MUL(a, b, c) point_mul(a,b,c,fields,sums,carry,weights,inverse_weights,outer,low,high,low_bits,low_count,high_count,scale)
#define POINT_TRANSFORM(n, direction) point_transform(fields,n,direction,outer,low,high,low_bits,low_count,high_count)
#define POINT_COLLECT(out, n) point_collect(out,fields+(n)*POINT_N,sums,carry,inverse_weights)

static inline void point_coordinates(__local uint *x, __local uint *y, __local uint *z,
    __local uint *t, __local const uint *e, __local const uint *f,
    __local const uint *g, __local const uint *h, uint compute_t,
    __local ulong *fields, __local ulong *sums, __local uint *carry,
    __global const ulong *weights, __global const ulong *inverse_weights, __global const ulong *outer,
    __global const ulong *low, __global const ulong *high, uint low_bits, ulong low_count, ulong high_count,
    ulong scale) {
    const uint lane = get_local_id(0), lanes = get_local_size(0);
    for (uint i = lane; i < POINT_N; i += lanes) {
        fields[i] = point_weight(e[i], i, weights);
        fields[i + POINT_N] = point_weight(f[i], i, weights);
        fields[i + 2*POINT_N] = point_weight(g[i], i, weights);
        fields[i + 3*POINT_N] = point_weight(h[i], i, weights);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    POINT_TRANSFORM(4, 0);
    for (uint i = lane; i < POINT_N; i += lanes) {
        const ulong ee = fields[i], ff = fields[i + POINT_N];
        const ulong gg = fields[i + 2*POINT_N], hh = fields[i + 3*POINT_N];
        fields[i] = point_inverse_scale(ecm_field_mul(ee, ff), scale);
        fields[i + POINT_N] = point_inverse_scale(ecm_field_mul(gg, hh), scale);
        fields[i + 2*POINT_N] = point_inverse_scale(ecm_field_mul(ff, gg), scale);
        if (compute_t) fields[i + 3*POINT_N] = point_inverse_scale(ecm_field_mul(ee, hh), scale);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    POINT_TRANSFORM(3 + compute_t, 1);
    POINT_COLLECT(x, 0);
    POINT_COLLECT(y, 1);
    POINT_COLLECT(z, 2);
    if (compute_t) POINT_COLLECT(t, 3);
}

#define POINT_COORDINATES(need_t) point_coordinates(x,y,z,t,e,f,g,h,need_t,fields,sums,carry, \
    weights,inverse_weights,outer,low,high,low_bits,low_count,high_count,scale)

#if !defined(ECM_POINT_WARP_ONLY) && !defined(ECM_POINT_MONTGOMERY)
__kernel void ecm_edwards_tile(__global ulong *state, ulong bank, ulong batch,
                               __global const short *columns, uint first, uint count,
                               __global const ulong *weights, __global const ulong *inverse_weights,
                               __global const ulong *outer, __global const ulong *low, __global const ulong *high,
                               uint low_bits, ulong low_count, ulong high_count, ulong scale) {
    __local uint values[12 * POINT_N];
    __local uint carry[POINT_N];
    __local ulong fields[4 * POINT_N], sums[POINT_N];
#if ECM_POINT_FUSE_DOUBLE
    __local ulong bias[POINT_N];
#endif
    const uint lane = get_local_id(0), lanes = get_local_size(0);
    const ulong plane = batch * POINT_LIMBS;
    const ulong curve = get_group_id(0);
    state += curve * POINT_LIMBS;
    __global ulong *coords = state + bank * plane;
    __local uint *x = values, *y = x + POINT_N, *z = y + POINT_N;
    __local uint *a = z + POINT_N, *b = a + POINT_N, *c = b + POINT_N;
    __local uint *e = c + POINT_N, *f = e + POINT_N, *g = f + POINT_N, *h = g + POINT_N;
    __local uint *t = h + POINT_N, *fixed = t + POINT_N;
    point_load(x, coords);
    point_load(y, coords + plane);
    point_load(z, coords + 2 * plane);
#if ECM_POINT_FUSE_DOUBLE
    for (uint i = lane; i < POINT_N; i += lanes) bias[i] = point_weight(point_mask(i), i, weights);
    barrier(CLK_LOCAL_MEM_FENCE);
    point_transform(bias, 1, 0, outer, low, high, low_bits, low_count, high_count);
    for (uint i = lane; i < POINT_N; i += lanes) bias[i] = ecm_field_mul(bias[i], bias[i]);
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
    for (uint column = first; column < first + count; ++column) {
        const int digit = columns[column];
        for (uint i = lane; i < POINT_N; i += lanes) {
            fields[i] = point_weight(x[i], i, weights);
            fields[i + POINT_N] = point_weight(y[i], i, weights);
            fields[i + 2*POINT_N] = point_weight(z[i], i, weights);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        POINT_TRANSFORM(3, 0);
        for (uint i = lane; i < POINT_N; i += lanes) {
            const ulong xx = fields[i], yy = fields[i + POINT_N], zz = fields[i + 2*POINT_N];
            const ulong xx2 = ecm_field_mul(xx, xx), yy2 = ecm_field_mul(yy, yy);
            const ulong zz2 = ecm_field_mul(zz, zz), xy = ecm_field_mul(xx, yy);
#if ECM_POINT_FUSE_DOUBLE
            const ulong sum = ecm_field_add(xx2, yy2);
            const ulong zneg = ecm_field_sub(bias[i], zz2);
            fields[i] = point_inverse_scale(ecm_field_add(xy, xy), scale);
            fields[i + POINT_N] = point_inverse_scale(sum, scale);
            fields[i + 2*POINT_N] = point_inverse_scale(ecm_field_add(xx2, ecm_field_sub(bias[i], yy2)), scale);
            fields[i + 3*POINT_N] = point_inverse_scale(ecm_field_add(sum, ecm_field_add(zneg, zneg)), scale);
#else
            fields[i] = point_inverse_scale(xx2, scale);
            fields[i + POINT_N] = point_inverse_scale(yy2, scale);
            fields[i + 2*POINT_N] = point_inverse_scale(zz2, scale);
            fields[i + 3*POINT_N] = point_inverse_scale(xy, scale);
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        POINT_TRANSFORM(4, 1);
#if ECM_POINT_FUSE_DOUBLE
        POINT_COLLECT(e, 0);
        POINT_COLLECT(g, 1);
        POINT_COLLECT(h, 2);
        POINT_COLLECT(f, 3);
#else
        POINT_COLLECT(a, 0);
        POINT_COLLECT(b, 1);
        POINT_COLLECT(c, 2);
        POINT_COLLECT(e, 3);
        POINT_ADD(e, e, e);
        POINT_ADD(g, a, b);
        POINT_SUB(h, a, b);
        POINT_ADD(c, c, c);
        POINT_SUB(f, g, c);
#endif
        POINT_COORDINATES(digit != 0);
        if (digit) {
            const ulong entry = 3 + 4 * ((uint)abs(digit) / 2);
            __global const ulong *table = state + entry * plane;
            if (digit < 0) POINT_SUB(e, y, x);
            else POINT_ADD(e, x, y);
            point_load(fixed, table);
            POINT_MUL(a, x, fixed);
            point_load(fixed, table + plane);
            POINT_MUL(b, y, fixed);
            point_load(fixed, table + 2 * plane);
            POINT_MUL(c, t, fixed);
            point_load(fixed, table + 3 * plane);
            POINT_MUL(e, e, fixed);
            if (digit < 0) {
                POINT_SUB(e, b, e);
                POINT_SUB(e, e, a);
                POINT_ADD(f, z, c);
                POINT_SUB(g, z, c);
                POINT_ADD(h, b, a);
            } else {
                POINT_SUB(e, e, a);
                POINT_SUB(e, e, b);
                POINT_SUB(f, z, c);
                POINT_ADD(g, z, c);
                POINT_SUB(h, b, a);
            }
            POINT_COORDINATES(0);
        }
    }
    for (uint slot = 0; slot < 3; ++slot) {
        const __local uint *digits = values + slot * POINT_N;
        uint zero = 1;
        for (uint i = 0; i < POINT_N; ++i) zero &= digits[i] == point_mask(i);
        point_store(coords + slot * plane, digits, zero);
    }
}
#endif
