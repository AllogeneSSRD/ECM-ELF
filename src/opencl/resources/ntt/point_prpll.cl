// SPDX-License-Identifier: GPL-3.0-only
// A native word holds a signed digit and can include a small deferred carry.
// Center each output and incorporate the preceding digit's carry modulo 2^p-1.
#define INDEX_BITS 20u
#define INDEX_MASK ((1u << INDEX_BITS) - 1u)
#define WIDTH_MASK 63u

static long balanced(long value, long prior, uint placement) {
    const uint width = (placement >> INDEX_BITS) & WIDTH_MASK;
    const uint prior_width = placement >> (INDEX_BITS + 6u);
    const long midpoint = 1L << (width - 1u);
    const long prior_midpoint = 1L << (prior_width - 1u);
    return ((value + midpoint) & (2L * midpoint - 1L)) - midpoint +
           ((prior + prior_midpoint) >> prior_width);
}

__kernel void ecm_prpll_coordinate_add(__global long* output, __global const long* x,
                                      __global const long* y, __global const ulong* layout, int sign) {
    const uint i = get_global_id(0);
    const uint placement = (uint)layout[i];
    const uint prior = placement & INDEX_MASK;
    output[i] = balanced(y[i] + sign * x[i], y[prior] + sign * x[prior], placement);
}

__kernel void ecm_prpll_double_sums(__global long* e, __global long* f, __global long* g, __global long* h,
    __global const long* xx, __global const long* yy, __global const long* zz, __global const long* xy,
    __global const ulong* layout) {
    const uint i = get_global_id(0);
    const uint placement = (uint)layout[i];
    const uint prior = placement & INDEX_MASK;
    const long sum = xx[i] + yy[i], previous_sum = xx[prior] + yy[prior];
    e[i] = balanced(2L * xy[i], 2L * xy[prior], placement);
    f[i] = balanced(sum - 2L * zz[i], previous_sum - 2L * zz[prior], placement);
    g[i] = balanced(sum, previous_sum, placement);
    h[i] = balanced(xx[i] - yy[i], xx[prior] - yy[prior], placement);
}

__kernel void ecm_prpll_add_sums(__global long* e, __global long* f, __global long* g, __global long* h,
    __global const long* a, __global const long* b, __global const long* c, __global const long* cross,
    __global const long* z, __global const ulong* layout, int sign) {
    const uint i = get_global_id(0);
    const uint placement = (uint)layout[i];
    const uint prior = placement & INDEX_MASK;
    const long signed_c = sign * c[i], previous_c = sign * c[prior];
    e[i] = balanced(sign * (cross[i] - b[i]) - a[i], sign * (cross[prior] - b[prior]) - a[prior], placement);
    f[i] = balanced(z[i] - signed_c, z[prior] - previous_c, placement);
    g[i] = balanced(z[i] + signed_c, z[prior] + previous_c, placement);
    h[i] = balanced(b[i] - sign * a[i], b[prior] - sign * a[prior], placement);
}
