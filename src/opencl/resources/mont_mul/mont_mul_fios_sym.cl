// Row i of a^2 contains the diagonal and twice the remaining suffix.
// The low carry into that suffix belongs to the diagonal, so clear it.
// For a < 2N the row multiplicand is < 4N, hence T stays below 5N.
static inline void mont_sqr_fios_sym(uint *out, const uint *a, const uint *n, uint np0, uint limbs) {
    uint t[MAX_LIMBS] = {0};
    #pragma unroll
    for (uint i = 0; i < MAX_LIMBS; ++i) {
        const uint ai = a[i];
        ulong ab = i ? t[0] : (ulong)ai * ai;
        const uint m = (uint)ab * np0;
        ulong mn = (ulong)m * n[0] + (uint)ab;
        #pragma unroll
        for (uint j = 1; j < MAX_LIMBS; ++j) {
            if (j < i) {
                mn = (ulong)m * n[j] + t[j] + (mn >> 32);
            } else {
                const uint word = j == i ? ai : (a[j] << 1) | (j > i + 1 ? a[j-1] >> 31 : 0u);
                ab = (ulong)ai * word + t[j] + (ab >> 32);
                mn = (ulong)m * n[j] + (uint)ab + (mn >> 32);
            }
            t[j-1] = (uint)mn;
        }
        t[MAX_LIMBS-1] = (uint)((ab >> 32) + (mn >> 32));
    }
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
