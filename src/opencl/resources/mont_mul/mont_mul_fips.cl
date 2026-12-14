// Single-thread PARAM3 FIPS. Scan a*b + q*n one column at a time.
// Keep low and high halves independent in portable OpenCL. For L <= 16,
// at most 2L products (counting multiplicity) fit comfortably in each sum.
typedef struct { ulong lo, hi; } param3_column;

static inline void param3_mac(param3_column *s, uint a, uint b, uint ptx) {
#if ECM_FIPS_MUL_PTX || ECM_FIPS_SQR_PTX
    if (ptx) {
        uint lo = (uint)s->lo, mid = (uint)s->hi, hi = (uint)(s->hi >> 32);
        __asm volatile("{ .reg .u32 tmp;\n\t"
                       "mad.lo.cc.u32 tmp, %3, %4, %0;\n\t"
                       "madc.hi.cc.u32 %1, %3, %4, %1;\n\t"
                       "addc.u32 %2, %2, 0;\n\t"
                       "mov.u32 %0, tmp; }"
                       : "+r"(lo), "+r"(mid), "+r"(hi) : "r"(a), "r"(b));
        s->lo = lo;
        s->hi = ((ulong)hi << 32) | mid;
        return;
    }
#endif
    s->lo += a * b;
    s->hi += mul_hi(a, b);
}

static inline void param3_fips(uint *out, const uint *a, const uint *b,
                               const uint *n, uint np0, uint square, uint ptx) {
    uint q[MAX_LIMBS];
    ulong carry = 0;
    #pragma unroll
    for (uint i = 0; i < 2 * MAX_LIMBS; ++i) {
        const uint first = i < MAX_LIMBS ? 0 : i - MAX_LIMBS + 1;
        const uint end = min(i + 1, (uint)MAX_LIMBS);
        param3_column s = {0, 0};
        // Double the off-diagonal subtotal once, before adding the diagonal,
        // incoming carry and reduction products. No per-product doubling.
        #pragma unroll
        for (uint j = first; j < (square ? (i + 1) / 2 : end); ++j)
            param3_mac(&s, a[j], b[i - j], ptx);
        if (square) {
            s.lo *= 2;
            s.hi *= 2;
            if (!(i & 1)) param3_mac(&s, a[i / 2], a[i / 2], 0);
        }
        s.lo += (uint)carry;
        s.hi += carry >> 32;
        if (ptx) {
            s.hi += s.lo >> 32;
            s.lo = (uint)s.lo;
        }
        #pragma unroll
        for (uint j = first; j < min(i, (uint)MAX_LIMBS); ++j)
            param3_mac(&s, q[j], n[i - j], ptx);
        if (i < MAX_LIMBS) {
            q[i] = (uint)s.lo * np0;
            param3_mac(&s, q[i], n[0], ptx);
        } else {
            // q[i-L] has made its last contribution. Reuse it for the result.
            q[i - MAX_LIMBS] = (uint)s.lo;
        }
        carry = s.hi + (s.lo >> 32);
    }
    // a,b < 2n and n < R/64 imply REDC(a*b) < 2n < R. One subtraction
    // suffices. Defer all writes until the last input read (in-place calls).
    uint d[MAX_LIMBS];
    ulong borrow = 0;
    #pragma unroll
    for (uint i = 0; i < MAX_LIMBS; ++i) {
        const ulong diff = (ulong)q[i] - n[i] - borrow;
        d[i] = (uint)diff;
        borrow = diff >> 63;
    }
    #pragma unroll
    for (uint i = 0; i < MAX_LIMBS; ++i)
        out[i] = borrow ? q[i] : d[i];
}

static inline void mont_mul_fips(uint *out, const uint *a, const uint *b,
                                 const uint *n, uint np0, uint limbs) {
#ifdef ECM_FIPS_MUL_PTX
    param3_fips(out, a, b, n, np0, 0, 1);
#else
    param3_fips(out, a, b, n, np0, 0, 0);
#endif
}

static inline void mont_sqr_fips(uint *out, const uint *a, const uint *n, uint np0, uint limbs) {
#ifdef ECM_FIPS_SQR_PTX
    param3_fips(out, a, a, n, np0, 1, 1);
#else
    param3_fips(out, a, a, n, np0, 1, 0);
#endif
}
