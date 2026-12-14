// Finely integrated operand scanning for the private PARAM3 ladder.
// Each product and its reduction share one traversal. Each carry stays
// below W=2^32, so (W-1)^2 + 2(W-1) fits exactly in a ulong.
static inline void mont_mul_fios(uint *out, const uint *a, const uint *b,
                                 const uint *n, uint np0, uint limbs) {
    uint t[MAX_LIMBS] = {0};
    // If T < 3n and b < 2n, then (T + a_i*b + m*n)/W < 3n.
    // The ladder's six spare bits guarantee this always fits in MAX_LIMBS.
    #pragma unroll 1
    for (uint i = 0; i < MAX_LIMBS; ++i) {
        const uint ai = a[i];
        ulong ab = (ulong)ai * b[0] + t[0];
        const uint m = (uint)ab * np0;
        ulong mn = (ulong)m * n[0] + (uint)ab;
        #pragma unroll
        for (uint j = 1; j < MAX_LIMBS; ++j) {
            ab = (ulong)ai * b[j] + t[j] + (ab >> 32);
            mn = (ulong)m * n[j] + (uint)ab + (mn >> 32);
            t[j - 1] = (uint)mn;
        }
        t[MAX_LIMBS - 1] = (uint)((ab >> 32) + (mn >> 32));
    }
    // REDC(a*b) < n + 4n^2/R < 2n. Both inputs have been consumed.
    ulong borrow = 0;
    #pragma unroll
    for (uint i = 0; i < MAX_LIMBS; ++i) {
        const ulong diff = (ulong)t[i] - n[i] - borrow;
        out[i] = (uint)diff;
        borrow = diff >> 63;
    }
    #pragma unroll
    for (uint i = 0; i < MAX_LIMBS; ++i)
        out[i] = borrow ? t[i] : out[i];
}

static inline void mont_sqr_fios(uint *out, const uint *a, const uint *n, uint np0, uint limbs) {
    mont_mul_fios(out, a, a, n, np0, limbs);
}
