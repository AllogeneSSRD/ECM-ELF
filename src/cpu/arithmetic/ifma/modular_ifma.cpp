/* ---------------------------------------------------------------------------
 * modular_ifma.cpp — see modular_ifma.h for the data layout contract.
 *
 * Algorithm: word-level CIOS (Coarsely Integrated Operand Scanning) in radix
 * 2^52, with the 8 lanes being 8 independent curves, so the interleaved
 * multiply/reduce dependency of CIOS is *not* a serialization problem here:
 * every lane walks the same column index i in lockstep and each lane's
 * reduction digit depends only on its own column i.
 *
 * Why CIOS and not SOS: SOS needs 5n^2 madds (a*b, then m = t*Np mod B^n, then
 * m*N) while CIOS needs 4n^2 + 3n, and the reduction digit m_i = t_i * np0
 * mod B costs a single madd per row instead of a whole low product.
 *
 * Per row i the accumulator window is columns [i, i+n], i.e. exactly the
 * columns that row i multiplies into and that the reduction of digit i adds
 * into.  Both are fused into one sweep, so every column is read once and
 * written once per row (~1 load + 0.25 store per madd at 4n madds/row), and
 * every column's new value depends only on pre-row values -> the j loop is
 * fully independent across iterations and pipelines freely.
 *
 * The pending carry out of the previously reduced column lives in the `cy`
 * register (never stored back), which is what keeps the window sliding by one
 * column per row with no shifting of the accumulator.
 *
 * madds per batch mont_mul = n*(4n+3).
 * ------------------------------------------------------------------------- */

#include "modular_ifma.h"

/* MSVC's /arch:AVX512 is a single "AVX512" level and does not define
   __AVX512IFMA__ even though it does accept the vpmadd52 intrinsics, so only
   the GCC/Clang path can assert on the IFMA macro. */
#if !defined(__AVX512F__)
#error "modular_ifma.cpp must be compiled with AVX512 (/arch:AVX512 or -mavx512f)"
#endif
#if !defined(__AVX512IFMA__) && !defined(_MSC_VER)
#error "modular_ifma.cpp must be compiled with AVX512-IFMA (-mavx512ifma)"
#endif

#include <immintrin.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Private product kernels share the IFMA compilation flags of this file.
namespace ecm_ifma_karatsuba {

inline constexpr size_t max_limbs = 316;
inline constexpr size_t split_min_limbs = 12;
inline constexpr uint64_t limb_mask = (uint64_t{1} << 52) - 1;

inline constexpr unsigned mul_depth(size_t n)
{
    return n >= 82 && n <= max_limbs ? 2 : 0;
}

inline constexpr unsigned sqr_depth(size_t n)
{
    return n >= 158 && n <= max_limbs ? 2 : 0;
}

inline size_t workspace_columns(size_t n, unsigned depth)
{
    size_t cols = 0;
    while (depth-- && n >= split_min_limbs) {
        n = (n + 1) / 2 + 1;  // The middle product is the widest child.
        cols += 4 * n;         // Two n-limb inputs plus the 2n-limb product.
    }
    return cols;
}

static inline __m512i load(const uint64_t *p) { return _mm512_load_si512(p); }
static inline void store(uint64_t *p, __m512i v) { _mm512_store_si512(p, v); }

/* Schoolbook product of two `len`-limb operands into t[0 .. 2*len-1], which must be
   zeroed.  Two rows per iteration and one b-vector feeding four madds -- the same
   shape as the production kernel, so the base case is not handicapped. */
static void prod_rows(uint64_t *t, const uint64_t *a, const uint64_t *b, size_t len,
                      __m512i zero)
{
    size_t i = 0;
    for (; i + 1 < len; i += 2) {
        const __m512i a0 = load(a + 8 * i), a1 = load(a + 8 * (i + 1));
        const __m512i b0 = load(b);
        __m512i h0 = _mm512_madd52hi_epu64(zero, a0, b0);
        __m512i h1 = _mm512_madd52hi_epu64(zero, a1, b0);
        store(t + 8 * i, _mm512_madd52lo_epu64(load(t + 8 * i), a0, b0));
        store(t + 8 * (i + 1), _mm512_madd52lo_epu64(load(t + 8 * (i + 1)), a1, b0));
        for (size_t r = 1; r < len; r++) {
            const __m512i br = load(b + 8 * r);
            __m512i c0 = _mm512_add_epi64(load(t + 8 * (i + r)), h0);
            store(t + 8 * (i + r), _mm512_madd52lo_epu64(c0, a0, br));
            h0 = _mm512_madd52hi_epu64(zero, a0, br);
            __m512i c1 = _mm512_add_epi64(load(t + 8 * (i + 1 + r)), h1);
            store(t + 8 * (i + 1 + r), _mm512_madd52lo_epu64(c1, a1, br));
            h1 = _mm512_madd52hi_epu64(zero, a1, br);
        }
        store(t + 8 * (i + len), _mm512_add_epi64(load(t + 8 * (i + len)), h0));
        store(t + 8 * (i + 1 + len), _mm512_add_epi64(load(t + 8 * (i + 1 + len)), h1));
    }
    if (i < len) {
        const __m512i ai = load(a + 8 * i);
        const __m512i b0 = load(b);
        __m512i hi = _mm512_madd52hi_epu64(zero, ai, b0);
        store(t + 8 * i, _mm512_madd52lo_epu64(load(t + 8 * i), ai, b0));
        for (size_t r = 1; r < len; r++) {
            const __m512i br = load(b + 8 * r);
            const __m512i acc = _mm512_add_epi64(load(t + 8 * (i + r)), hi);
            store(t + 8 * (i + r), _mm512_madd52lo_epu64(acc, ai, br));
            hi = _mm512_madd52hi_epu64(zero, ai, br);
        }
        store(t + 8 * (i + len), _mm512_add_epi64(load(t + 8 * (i + len)), hi));
    }
}

// The same triangular accumulation as the production square, with the
// double and diagonal left in redundant columns for Karatsuba assembly.
static void square_rows(uint64_t *t, const uint64_t *a, size_t n, __m512i zero)
{
    /* ---- off-diagonal (strict upper triangle) --------------------------- */
    size_t i = 0;
    for (; i + 1 < n; i += 2) {
        const __m512i a0 = _mm512_load_si512((const __m512i *)(a + 8 * i));
        const __m512i a1 = _mm512_load_si512((const __m512i *)(a + 8 * (i + 1)));
        {   /* row i, j = i+1 -> columns 2i+1 (lo), 2i+2 (hi) */
            const __m512i aj = _mm512_load_si512((const __m512i *)(a + 8 * (i + 1)));
            _mm512_store_si512((__m512i *)(t + 8 * (2 * i + 1)),
                _mm512_madd52lo_epu64(
                    _mm512_load_si512((const __m512i *)(t + 8 * (2 * i + 1))), a0, aj));
            _mm512_store_si512((__m512i *)(t + 8 * (2 * i + 2)),
                _mm512_madd52hi_epu64(
                    _mm512_load_si512((const __m512i *)(t + 8 * (2 * i + 2))), a0, aj));
        }
        __m512i h0 = zero, h1 = zero;
        for (size_t j = i + 2; j < n; j++) {
            const __m512i aj = _mm512_load_si512((const __m512i *)(a + 8 * j));
            __m512i c0 = _mm512_add_epi64(
                _mm512_load_si512((const __m512i *)(t + 8 * (i + j))), h0);
            _mm512_store_si512((__m512i *)(t + 8 * (i + j)),
                               _mm512_madd52lo_epu64(c0, a0, aj));
            h0 = _mm512_madd52hi_epu64(zero, a0, aj);
            __m512i c1 = _mm512_add_epi64(
                _mm512_load_si512((const __m512i *)(t + 8 * (i + 1 + j))), h1);
            _mm512_store_si512((__m512i *)(t + 8 * (i + 1 + j)),
                               _mm512_madd52lo_epu64(c1, a1, aj));
            h1 = _mm512_madd52hi_epu64(zero, a1, aj);
        }
        _mm512_store_si512((__m512i *)(t + 8 * (i + n)),
            _mm512_add_epi64(_mm512_load_si512((const __m512i *)(t + 8 * (i + n))), h0));
        _mm512_store_si512((__m512i *)(t + 8 * (i + 1 + n)),
            _mm512_add_epi64(_mm512_load_si512((const __m512i *)(t + 8 * (i + 1 + n))), h1));
    }
    for (size_t i = 0; i < n; ++i) {
        const __m512i a_i = load(a + 8 * i);
        uint64_t *lo = t + 16 * i;
        uint64_t *hi = lo + 8;
        store(lo, _mm512_madd52lo_epu64(_mm512_slli_epi64(load(lo), 1), a_i, a_i));
        store(hi, _mm512_madd52hi_epu64(_mm512_slli_epi64(load(hi), 1), a_i, a_i));
    }
}

struct Scratch {
    uint64_t *next;

    uint64_t *take(size_t cols)
    {
        uint64_t *p = next;
        next += 8 * cols;
        return p;
    }
};

static void add_halves(uint64_t *out, const uint64_t *a, size_t h, size_t m,
                       __m512i mask, __m512i zero)
{
    __m512i carry = zero;
    for (size_t i = 0; i < h; ++i) {
        const __m512i hi = i < m ? load(a + 8 * (i + h)) : zero;
        const __m512i s = _mm512_add_epi64(_mm512_add_epi64(load(a + 8 * i), hi), carry);
        store(out + 8 * i, _mm512_and_si512(s, mask));
        carry = _mm512_srli_epi64(s, 52);
    }
    store(out + 8 * h, carry);
}

// Write 2n redundant product columns. A split writes a0*b0 and a1*b1
// directly into the final low/high regions, preserving their unequal sizes.
// Each recursion reuses the same storage after its children return.
template<bool square>
static void product(uint64_t *out, const uint64_t *a, const uint64_t *b, size_t n, unsigned depth,
                    Scratch scratch, __m512i mask, __m512i zero)
{
    if (depth == 0 || n < split_min_limbs) {
        memset(out, 0, 2 * n * 64);
        if constexpr (square) square_rows(out, a, n, zero);
        else prod_rows(out, a, b, n, zero);
        return;
    }
    const size_t h = (n + 1) / 2;
    const size_t m = n - h;
    uint64_t *low = out;
    uint64_t *high = out + 16 * h;
    product<square>(low, a, b, h, depth - 1, scratch, mask, zero);
    product<square>(high, a + 8 * h, b + 8 * h, m, depth - 1, scratch, mask, zero);

    uint64_t *middle = scratch.take(2 * (h + 1));
    uint64_t *sa = scratch.take(h + 1);
    add_halves(sa, a, h, m, mask, zero);
    uint64_t *sb = sa;
    if constexpr (!square) {
        sb = scratch.take(h + 1);
        add_halves(sb, b, h, m, mask, zero);
    }
    product<square>(middle, sa, sb, h + 1, depth - 1, scratch, mask, zero);

    // Subtract before adding back to out: the shifted middle term overlaps
    // both halves, and they are still needed for the complete cross term.
    for (size_t i = 0; i < 2 * m; ++i) {
        const __m512i parts = _mm512_add_epi64(load(low + 8 * i), load(high + 8 * i));
        store(middle + 8 * i, _mm512_sub_epi64(load(middle + 8 * i), parts));
    }
    for (size_t i = 2 * m; i < 2 * h; ++i)
        store(middle + 8 * i, _mm512_sub_epi64(load(middle + 8 * i), load(low + 8 * i)));
    // n >= 12 makes h + 2(h + 1) <= 2n for both parities.
    for (size_t i = 0; i < 2 * (h + 1); ++i)
        store(out + 8 * (h + i), _mm512_add_epi64(load(out + 8 * (h + i)), load(middle + 8 * i)));
}

template<bool square>
static __m512i normalized_product(uint64_t *t, const uint64_t *a, const uint64_t *b,
                                  size_t n, uint64_t *scratch, unsigned depth)
{
    const __m512i zero = _mm512_setzero_si512();
    const __m512i mask = _mm512_set1_epi64(static_cast<long long>(limb_mask));
    product<square>(t, a, b, n, depth, Scratch{scratch}, mask, zero);

    // Individual redundant columns can be negative, even though the exact
    // product is nonnegative. Arithmetic shift propagates a signed carry.
    // For n <= 316, leaves at depth 2 have at most 81 limbs. Each column has
    // fewer than 162 radix parts. A split sums two terms and subtracts two
    // terms, so the first level stays within ±324 radix parts and the
    // second within ±1296. The signed carry also fits in a 64-bit lane.
    __m512i carry = zero;
    for (size_t i = 0; i < 2 * n; ++i) {
        const __m512i v = _mm512_add_epi64(load(t + 8 * i), carry);
        store(t + 8 * i, _mm512_and_si512(v, mask));
        carry = _mm512_srai_epi64(v, 52);
    }
    return carry;
}

template<bool square>
inline uint64_t madd_count(size_t n, unsigned depth)
{
    if (!depth || n < split_min_limbs)
        return square ? n * (n + 1) : 2 * n * n;
    const size_t h = (n + 1) / 2;
    return madd_count<square>(h, depth - 1)
        + madd_count<square>(n - h, depth - 1)
        + madd_count<square>(h + 1, depth - 1);
}

} // namespace ecm_ifma_karatsuba

#define IFMA_MASK52 0x000FFFFFFFFFFFFFULL

static void *ifma_alloc(size_t bytes)
{
    return _mm_malloc(bytes ? bytes : 64, 64);
}

static void ifma_free(void *p)
{
    if (p) _mm_free(p);
}

/* ---- mpz <-> 52-bit limbs (cold: setup and result extraction) ------------
 * mpz_get_ui() returns `unsigned long`, which is only 32 bits on Windows x64,
 * so it silently truncates a 64-bit limb.  Every limb here is >= 2^32 in
 * practice, so it must go through mpz_export().  (This exact mistake made the
 * modulus, the Montgomery one and every input lose their top 32 bits.)
 * ------------------------------------------------------------------------ */
#define IFMA_EXTRACT_CHUNK 64   /* bits pulled out of the mpz per step */

static uint64_t mpz_low_word(const mpz_t v, unsigned bits)
{
    mpz_t w;
    unsigned char buf[8];
    size_t count = 0;
    uint64_t word = 0;

    mpz_init(w);
    mpz_fdiv_r_2exp(w, v, bits);
    memset(buf, 0, sizeof(buf));
    mpz_export(buf, &count, -1, sizeof(uint64_t), 0, 0, w);
    if (count > 0) memcpy(&word, buf, sizeof(word));
    mpz_clear(w);
    return word;
}

static void mpz_extract_limbs52(uint64_t *dst, size_t n, const mpz_t v)
{
    mpz_t t;
    mpz_init_set(t, v);
    for (size_t i = 0; i < n; i++) {
        dst[i] = mpz_low_word(t, 52) & IFMA_MASK52;
        mpz_fdiv_q_2exp(t, t, 52);
    }
    mpz_clear(t);
}

/* limb (52 bits) -> mpz: mpz_add_ui() also takes unsigned long, so feed it two
   26-bit halves instead of one truncated 52-bit value.  The two 26-bit shifts
   add up to the single 52-bit shift the caller expects. */
static void mpz_add_limb52(mpz_t out, uint64_t limb)
{
    mpz_mul_2exp(out, out, 26);
    mpz_add_ui(out, out, (unsigned long)((limb >> 26) & 0x3FFFFFFu));
    mpz_mul_2exp(out, out, 26);
    mpz_add_ui(out, out, (unsigned long)(limb & 0x3FFFFFFu));
}

int ifma_ctx_init(ifma_ctx_t *c, const mpz_t N)
{
    return ifma_ctx_init_ex(c, N, IFMA_FIELD_AUTO);
}

/* N = 2^k - 1 ?  Returns k (>= 64) on success, 0 otherwise.  Requires N odd */
static size_t mersenne_k(const mpz_t N)
{
    mpz_t t;
    size_t k = 0;
    mpz_init(t);
    mpz_add_ui(t, N, 1);
    if (mpz_popcount(t) == 1) {
        const mp_bitcnt_t b = mpz_scan1(t, 0);
        if (b >= 64) k = (size_t)b;
    }
    mpz_clear(t);
    return k;
}

int ifma_ctx_init_ex(ifma_ctx_t *c, const mpz_t N, int field_mode)
{
    memset(c, 0, sizeof(*c));
    c->ok = 0;
    c->requested = field_mode;
    c->mode = IFMA_FIELD_MONT;
    if (mpz_sgn(N) <= 0 || mpz_even_p(N)) return -1;
    if (mpz_cmp_ui(N, 1) <= 0) return -2;

    const size_t bits = mpz_sizeinbase(N, 2);
    const size_t n = (bits + 51) / 52;

    if (field_mode == IFMA_FIELD_MERS || field_mode == IFMA_FIELD_AUTO) {
        const size_t k = mersenne_k(N);
        if (k) {
            c->mode = IFMA_FIELD_MERS;
            c->k = k;
            c->shift = (unsigned)(52 * n - k);      /* in [0,52) by n = ceil(k/52) */
        } else if (field_mode == IFMA_FIELD_MERS) {
            return -4;                              /* caller demanded it */
        }
    }

    /* c->N is initialized before c->n is published, so ifma_ctx_clear() is
       always safe to call on a half-built context. */
    mpz_init_set(c->N, N);
    c->n = n;

    c->nb = (uint64_t *)ifma_alloc(8 * n * sizeof(uint64_t));
    c->one = (uint64_t *)ifma_alloc(8 * n * sizeof(uint64_t));
    size_t scratch_columns = 2 * n + 2;
    if (c->mode == IFMA_FIELD_MERS) {
        c->mul_depth = ecm_ifma_karatsuba::mul_depth(n);
        c->sqr_depth = ecm_ifma_karatsuba::sqr_depth(n);
        const unsigned depth = c->mul_depth > c->sqr_depth ? c->mul_depth : c->sqr_depth;
        scratch_columns += ecm_ifma_karatsuba::workspace_columns(n, depth);
    }
    c->scratch = (uint64_t *)ifma_alloc(8 * scratch_columns * sizeof(uint64_t));
    if (!c->nb || !c->one || !c->scratch) {
        ifma_ctx_clear(c);
        return -3;
    }

    /* Broadcast modulus: N is identical in all 8 lanes. */
    {
        uint64_t *limbs = (uint64_t *)calloc(n, sizeof(uint64_t));
        if (!limbs) { ifma_ctx_clear(c); return -3; }
        mpz_extract_limbs52(limbs, n, N);
        for (size_t j = 0; j < n; j++)
            for (unsigned k = 0; k < IFMA_LANES; k++)
                c->nb[8 * j + k] = limbs[j];
        free(limbs);
    }

    if (c->mode == IFMA_FIELD_MERS) {
        /* Plain domain: the identity element is 1, not R mod N, and no
           Montgomery inverse is needed at all. */
        memset(c->one, 0, 8 * n * sizeof(uint64_t));
        for (unsigned lane = 0; lane < IFMA_LANES; lane++) c->one[lane] = 1;
    } else {
        /* np0 = -N^-1 mod 2^52 (Newton iteration doubles the correct bit count
           each step; N is odd so N itself is correct mod 8 to start with). */
        {
            uint64_t inv = c->nb[0];
            for (int k = 0; k < 6; k++) inv *= (uint64_t)2 - inv * c->nb[0];
            c->np0 = (0ULL - inv) & IFMA_MASK52;
        }

        /* one = R mod N, broadcast into all lanes. */
        {
            mpz_t r, v;
            mpz_inits(r, v, NULL);
            mpz_set_ui(r, 1);
            mpz_mul_2exp(r, r, 52 * (unsigned long)n);
            mpz_mod(v, r, N);
            uint64_t *limbs = (uint64_t *)calloc(n, sizeof(uint64_t));
            if (!limbs) { mpz_clears(r, v, NULL); ifma_ctx_clear(c); return -3; }
            mpz_extract_limbs52(limbs, n, v);
            for (size_t j = 0; j < n; j++)
                for (unsigned k = 0; k < IFMA_LANES; k++)
                    c->one[8 * j + k] = limbs[j];
            free(limbs);
            mpz_clears(r, v, NULL);
        }
    }

    memset(c->scratch, 0, 8 * (2 * n + 2) * sizeof(uint64_t));
    c->ok = 1;
    return 0;
}

const char *ifma_field_name(const ifma_ctx_t *c)
{
    static char buf[96];
    if (c->mode == IFMA_FIELD_MERS) {
        snprintf(buf, sizeof(buf), "mersenne (2^k=1, k=%zu, n52=%zu, fold<<%u)",
                 c->k, c->n, c->shift);
        return buf;
    }
    return "montgomery (R=2^52n)";
}

void ifma_ctx_clear(ifma_ctx_t *c)
{
    ifma_free(c->nb);
    ifma_free(c->one);
    ifma_free(c->scratch);
    if (c->n) mpz_clear(c->N);
    memset(c, 0, sizeof(*c));
}

void ifma_set_zero(uint64_t *e, const ifma_ctx_t *c)
{
    memset(e, 0, 8 * c->n * sizeof(uint64_t));
}

void ifma_set_one(uint64_t *e, const ifma_ctx_t *c)
{
    memcpy(e, c->one, 8 * c->n * sizeof(uint64_t));
}

/* ---- mpz <-> SoA helpers (cold: used for setup and result extraction) ---- */

static void ifma_limbs_to_lane(uint64_t *e, unsigned lane, const mpz_t v, const ifma_ctx_t *c)
{
    uint64_t *limbs = (uint64_t *)calloc(c->n, sizeof(uint64_t));
    if (!limbs) return;
    mpz_extract_limbs52(limbs, c->n, v);
    for (size_t i = 0; i < c->n; i++) e[8 * i + lane] = limbs[i];
    free(limbs);
}

static void ifma_lane_to_limbs(mpz_t out, const uint64_t *e, unsigned lane, const ifma_ctx_t *c)
{
    mpz_set_ui(out, 0);
    for (size_t i = c->n; i-- > 0; )
        mpz_add_limb52(out, e[8 * i + lane] & IFMA_MASK52);
}

void ifma_from_mpz_lane(uint64_t *e, unsigned lane, const mpz_t v, const ifma_ctx_t *c)
{
    mpz_t t, r;
    mpz_inits(t, r, NULL);
    mpz_mod(t, v, c->N);
    if (c->mode == IFMA_FIELD_MERS) {   /* plain domain: no R */
        ifma_limbs_to_lane(e, lane, t, c);
        mpz_clears(t, r, NULL);
        return;
    }
    mpz_set_ui(r, 1);
    mpz_mul_2exp(r, r, 52 * (unsigned long)c->n);
    mpz_mod(r, r, c->N);            /* R mod N */
    mpz_mul(t, t, r);
    mpz_mod(t, t, c->N);            /* v*R mod N */
    ifma_limbs_to_lane(e, lane, t, c);
    mpz_clears(t, r, NULL);
}

void ifma_from_u64_lane(uint64_t *e, unsigned lane, uint64_t v, const ifma_ctx_t *c)
{
    mpz_t t;
    mpz_init_set_ui(t, v);
    ifma_from_mpz_lane(e, lane, t, c);
    mpz_clear(t);
}

void ifma_to_mpz_lane(mpz_t out, const uint64_t *e, unsigned lane, const ifma_ctx_t *c)
{
    if (c->mode == IFMA_FIELD_MERS) {   /* plain domain: already an integer */
        ifma_lane_to_limbs(out, e, lane, c);
        mpz_mod(out, out, c->N);
        return;
    }
    mpz_t v, r, rinv;
    mpz_inits(v, r, rinv, NULL);
    ifma_lane_to_limbs(v, e, lane, c);
    mpz_set_ui(r, 1);
    mpz_mul_2exp(r, r, 52 * (unsigned long)c->n);
    mpz_invert(rinv, r, c->N);      /* R^-1 mod N (GCD is 1: N is odd) */
    mpz_mul(v, v, rinv);
    mpz_mod(out, v, c->N);
    mpz_clears(v, r, rinv, NULL);
}

uint64_t ifma_madd_count(const ifma_ctx_t *c)
{
    if (c->mode == IFMA_FIELD_MERS)
        return ecm_ifma_karatsuba::madd_count<false>(c->n, c->mul_depth);
    return (uint64_t)c->n * (4 * (uint64_t)c->n + 3);
}

/* madds per square: the fold domain exploits symmetry (n(n-1)/2 products x 2
   madds + 2n for the diagonal); Montgomery CIOS cannot, so it is the same as a
   mul there.  Reporting only. */
uint64_t ifma_sqr_madd_count(const ifma_ctx_t *c)
{
    if (c->mode == IFMA_FIELD_MERS)
        return ecm_ifma_karatsuba::madd_count<true>(c->n, c->sqr_depth);
    return ifma_madd_count(c);
}

/* ---------------------------------------------------------------------------
 * The kernel.
 * ------------------------------------------------------------------------- */
static void ifma_cios(uint64_t *out, const uint64_t *a, const uint64_t *b,
                      const ifma_ctx_t *c)
{
    const size_t n = c->n;
    uint64_t *t = c->scratch;
    const uint64_t *nb = c->nb;

    const __m512i mask = _mm512_set1_epi64((long long)IFMA_MASK52);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i np0v = _mm512_set1_epi64((long long)c->np0);

    /* Column i (and the extra top column) must start at zero; only the columns
       touched below are cleared, i.e. all of them. */
    for (size_t k = 0; k < 2 * n + 2; k++)
        _mm512_store_si512((__m512i *)(t + 8 * k), zero);

    __m512i cy = zero;  /* pending carry out of the last reduced column */

    for (size_t i = 0; i < n; i++) {
        const __m512i ai = _mm512_load_si512((const __m512i *)(a + 8 * i));
        const __m512i b0 = _mm512_load_si512((const __m512i *)(b));
        const __m512i nb0 = _mm512_load_si512((const __m512i *)(nb));

        /* --- column i: exact low digit, then the reduction digit m --- */
        __m512i v = _mm512_add_epi64(_mm512_load_si512((const __m512i *)(t + 8 * i)), cy);
        v = _mm512_madd52lo_epu64(v, ai, b0);              /* + lo(a_i*b_0)  */
        __m512i digit = _mm512_and_si512(v, mask);
        __m512i m = _mm512_madd52lo_epu64(zero, digit, np0v);  /* m_i (low 52) */
        __m512i lo0 = _mm512_madd52lo_epu64(zero, m, nb0);     /* lo(m_i*N_0)  */
        /* carry out of column i = (v + lo0 + hi0*B) >> 52, and v+lo0 is an
           exact multiple of B, so its own >> 52 is a single bit. */
        __m512i c1 = _mm512_srli_epi64(v, 52);
        __m512i c2 = _mm512_srli_epi64(_mm512_add_epi64(digit, lo0), 52);
        cy = _mm512_add_epi64(c1, c2);

        /* --- column i+1: high parts of j = 0 --- */
        __m512i acc = _mm512_load_si512((const __m512i *)(t + 8 * (i + 1)));
        acc = _mm512_madd52hi_epu64(acc, ai, b0);
        acc = _mm512_madd52hi_epu64(acc, m, nb0);

        /* --- columns i+1 .. i+n --- */
        for (size_t j = 1; j < n; j++) {
            const __m512i bj = _mm512_load_si512((const __m512i *)(b + 8 * j));
            const __m512i nbj = _mm512_load_si512((const __m512i *)(nb + 8 * j));
            /* low parts -> column i+j */
            acc = _mm512_madd52lo_epu64(acc, ai, bj);
            acc = _mm512_madd52lo_epu64(acc, m, nbj);
            _mm512_store_si512((__m512i *)(t + 8 * (i + j)), acc);
            /* high parts -> column i+j+1 */
            acc = _mm512_load_si512((const __m512i *)(t + 8 * (i + j + 1)));
            acc = _mm512_madd52hi_epu64(acc, ai, bj);
            acc = _mm512_madd52hi_epu64(acc, m, nbj);
        }
        _mm512_store_si512((__m512i *)(t + 8 * (i + n)), acc);
    }

    /* --- result = columns n .. 2n-1 (plus the pending carry), normalized --- */
    __m512i cb = cy;                 /* the carry out of column n-1 */
    for (size_t k = n; k < 2 * n; k++) {
        __m512i x = _mm512_add_epi64(_mm512_load_si512((const __m512i *)(t + 8 * k)), cb);
        cb = _mm512_srli_epi64(x, 52);
        _mm512_store_si512((__m512i *)(t + 8 * k), _mm512_and_si512(x, mask));
    }
    const __m512i top = cb;          /* 0 or 1: r may be >= 2^(52n) */

    /* --- conditional subtraction of N over n+1 limbs --- */
    __m512i borrow = zero;
    for (size_t k = 0; k < n; k++) {
        __m512i rk = _mm512_load_si512((const __m512i *)(t + 8 * (n + k)));
        __m512i nk = _mm512_load_si512((const __m512i *)(nb + 8 * k));
        __mmask8 b1 = _mm512_cmplt_epu64_mask(rk, nk);
        __m512i d = _mm512_sub_epi64(rk, nk);
        __mmask8 b2 = _mm512_cmplt_epu64_mask(d, borrow);
        d = _mm512_sub_epi64(d, borrow);
        borrow = _mm512_maskz_set1_epi64((__mmask8)(b1 | b2), 1);
        /* Mask before storing: a limb that borrows wraps modulo 2^64, so its
           *low 52 bits* are the correct limb but bits 52..63 keep the borrow as
           garbage.  Every mpz-level check masks limbs (and ifma_to_mpz_lane
           additionally applies mpz_mod), so the dirt is invisible there and
           only breaks consumers that assume canonical limbs — which is every
           soa_* helper.  Borrows are the norm here because N = 2^k-1 has
           maximal limbs, so this fired on most reductions at k=4003 (n=77,
           sh=1) and corrupted the point ops while all mpz tests passed. */
        _mm512_store_si512((__m512i *)(out + 8 * k), _mm512_and_si512(d, mask));
    }
    /* r >= N  <=>  top >= borrow (N has no limb n) */
    const __mmask8 need_sub = _mm512_cmpge_epu64_mask(top, borrow);

    /* keep the original where no subtraction was needed */
    for (size_t k = 0; k < n; k++) {
        __m512i orig = _mm512_load_si512((const __m512i *)(t + 8 * (n + k)));
        __m512i sub = _mm512_load_si512((const __m512i *)(out + 8 * k));
        _mm512_store_si512((__m512i *)(out + 8 * k),
                           _mm512_mask_blend_epi64(need_sub, orig, sub));
    }
}

/* ---------------------------------------------------------------------------
 * Mersenne kernel: N = 2^k - 1, so 2^k = 1 (mod N).
 *
 * Schoolbook multiplication accumulates 2n-1 low/high 52-bit parts at most
 * per column. Wide products periodically drain carry before a lane can wrap.
 * A full carry pass normalizes the product. Then split the product at bit k
 * and add the two halves with carry in a single sweep.
 * ------------------------------------------------------------------------- */

/* 52-bit normalization of columns [from,to): returns the carry out of to-1. */
static inline __m512i ifma_carry_pass(uint64_t *t, size_t from, size_t to,
                                      __m512i carry, __m512i mask)
{
    for (size_t k = from; k < to; k++) {
        const __m512i v = _mm512_add_epi64(_mm512_load_si512((const __m512i *)(t + 8 * k)), carry);
        carry = _mm512_srli_epi64(v, 52);
        _mm512_store_si512((__m512i *)(t + 8 * k), _mm512_and_si512(v, mask));
    }
    return carry;
}

static constexpr size_t max_lazy_rows = 2048;
static constexpr size_t carry_row_interval = 1024;

static inline void ifma_carry_wide_rows(uint64_t* t, size_t n, size_t rows, __m512i zero, __m512i mask)
{
    // Each row adds at most two 52-bit parts to any column. The partial
    // product is nonnegative and below 2^(104*n), so the top carry is zero.
    if (n > max_lazy_rows && rows % carry_row_interval == 0)
        ifma_carry_pass(t, 0, 2 * n, zero, mask);
}

/* shared tail of both fold kernels (defined after ifma_mersenne_mul) */
static void ifma_mersenne_finish(uint64_t *out, uint64_t *t, const ifma_ctx_t *c,
                                 __m512i init_carry);
/* Fold the normalized product at bit p and write the canonical residue. */
static void ifma_mersenne_fold_top(uint64_t *out, const uint64_t *t, const ifma_ctx_t *c,
                                  __m512i top);

static void ifma_mersenne_mul(uint64_t *out, const uint64_t *a, const uint64_t *b,
                              const ifma_ctx_t *c)
{
    const size_t n = c->n;
    const unsigned sh = c->shift;
    const __m512i mask = _mm512_set1_epi64((long long)IFMA_MASK52);
    const __m512i zero = _mm512_setzero_si512();
    uint64_t *t = c->scratch;             /* 8*(2n+2) words = 2n+2 columns */

    for (size_t k = 0; k < 2 * n + 2; k++)
        _mm512_store_si512((__m512i *)(t + 8 * k), zero);

    /* ---- 1. product: columns [i, i+n] per row, 2n madds per row ----------
       Two rows are processed per iteration.  A single row reaches only
       ~0.67 madd/cycle at n52=58: each column then costs one load, one store
       and one add for its two madds, i.e. as much memory traffic as madd work
       (measured with tools/bench/mers_loop_bench.cpp).  Fusing two rows keeps
       one b-vector for four madds and both rows' columns are independent, so
       the loop runs at 1.0 madd/cycle = the hardware roof. */
    size_t i = 0;
    for (; i + 1 < n; i += 2) {
        const __m512i a0 = _mm512_load_si512((const __m512i *)(a + 8 * i));
        const __m512i a1 = _mm512_load_si512((const __m512i *)(a + 8 * (i + 1)));
        const __m512i b0 = _mm512_load_si512((const __m512i *)b);
        __m512i h0 = _mm512_madd52hi_epu64(zero, a0, b0);
        __m512i h1 = _mm512_madd52hi_epu64(zero, a1, b0);
        _mm512_store_si512((__m512i *)(t + 8 * i),
            _mm512_madd52lo_epu64(_mm512_load_si512((const __m512i *)(t + 8 * i)), a0, b0));
        _mm512_store_si512((__m512i *)(t + 8 * (i + 1)),
            _mm512_madd52lo_epu64(_mm512_load_si512((const __m512i *)(t + 8 * (i + 1))), a1, b0));
        for (size_t r = 1; r < n; r++) {
            const __m512i br = _mm512_load_si512((const __m512i *)(b + 8 * r));
            __m512i c0 = _mm512_add_epi64(
                _mm512_load_si512((const __m512i *)(t + 8 * (i + r))), h0);
            _mm512_store_si512((__m512i *)(t + 8 * (i + r)),
                               _mm512_madd52lo_epu64(c0, a0, br));
            h0 = _mm512_madd52hi_epu64(zero, a0, br);
            __m512i c1 = _mm512_add_epi64(
                _mm512_load_si512((const __m512i *)(t + 8 * (i + 1 + r))), h1);
            _mm512_store_si512((__m512i *)(t + 8 * (i + 1 + r)),
                               _mm512_madd52lo_epu64(c1, a1, br));
            h1 = _mm512_madd52hi_epu64(zero, a1, br);
        }
        _mm512_store_si512((__m512i *)(t + 8 * (i + n)),
            _mm512_add_epi64(_mm512_load_si512((const __m512i *)(t + 8 * (i + n))), h0));
        _mm512_store_si512((__m512i *)(t + 8 * (i + 1 + n)),
            _mm512_add_epi64(_mm512_load_si512((const __m512i *)(t + 8 * (i + 1 + n))), h1));
        ifma_carry_wide_rows(t, n, i + 2, zero, mask);
    }
    if (i < n) {                                    /* odd n: one row left */
        const __m512i ai = _mm512_load_si512((const __m512i *)(a + 8 * i));
        const __m512i b0 = _mm512_load_si512((const __m512i *)b);
        __m512i hi = _mm512_madd52hi_epu64(zero, ai, b0);
        _mm512_store_si512((__m512i *)(t + 8 * i),
            _mm512_madd52lo_epu64(_mm512_load_si512((const __m512i *)(t + 8 * i)), ai, b0));
        for (size_t r = 1; r < n; r++) {
            const __m512i br = _mm512_load_si512((const __m512i *)(b + 8 * r));
            const __m512i acc = _mm512_add_epi64(
                _mm512_load_si512((const __m512i *)(t + 8 * (i + r))), hi);
            _mm512_store_si512((__m512i *)(t + 8 * (i + r)),
                               _mm512_madd52lo_epu64(acc, ai, br));
            hi = _mm512_madd52hi_epu64(zero, ai, br);
        }
        _mm512_store_si512((__m512i *)(t + 8 * (i + n)),
            _mm512_add_epi64(_mm512_load_si512((const __m512i *)(t + 8 * (i + n))), hi));
    }

    ifma_mersenne_finish(out, t, c, zero);
}

/* ---------------------------------------------------------------------------
 * Normalize the 2n product columns before folding. The fused square pass
 * already produces normalized columns and enters the fold directly.
 * ------------------------------------------------------------------------- */
static void ifma_mersenne_finish(uint64_t *out, uint64_t *t, const ifma_ctx_t *c,
                                 __m512i init_carry)
{
    const __m512i mask = _mm512_set1_epi64((long long)IFMA_MASK52);

    /* ---- 2. normalize the 2n product columns ---------------------------- */
    const __m512i top = ifma_carry_pass(t, 0, 2 * c->n, init_carry, mask);
    ifma_mersenne_fold_top(out, t, c, top);
}

// t contains the canonical radix-2^52 digits of a product strictly below 2^(2p).
static void ifma_mersenne_fold_top(uint64_t *out, const uint64_t *t, const ifma_ctx_t *c,
                                     __m512i top)
{
    assert(!_mm512_test_epi64_mask(top, top));
    (void)top;
    const size_t n = c->n;
    const unsigned shift = c->shift;
    const unsigned tail = 52 - shift;
    const auto mask = _mm512_set1_epi64(IFMA_MASK52);
    const auto top_mask = _mm512_set1_epi64(IFMA_MASK52 >> shift);
    auto carry = _mm512_setzero_si512();
    __mmask8 is_modulus = 0xff;
    auto high_lower = _mm512_load_si512(t + 8 * (n - 1));
    for (size_t i = 0; i + 1 < n; ++i) {
        const auto high_upper = _mm512_load_si512(t + 8 * (n + i));
        const auto high = _mm512_and_si512(mask, _mm512_or_si512(
            _mm512_srli_epi64(high_lower, tail), _mm512_slli_epi64(high_upper, shift)));
        const auto low = _mm512_load_si512(t + 8 * i);
        const auto sum = _mm512_add_epi64(_mm512_add_epi64(low, high), carry);
        carry = _mm512_srli_epi64(sum, 52);
        const auto digit = _mm512_and_si512(sum, mask);
        is_modulus &= _mm512_cmpeq_epi64_mask(digit, mask);
        _mm512_store_si512(out + 8 * i, digit);
        high_lower = high_upper;
    }

    const auto high_upper = _mm512_load_si512(t + 8 * (2 * n - 1));
    const auto high = _mm512_and_si512(top_mask, _mm512_or_si512(
        _mm512_srli_epi64(high_lower, tail), _mm512_slli_epi64(high_upper, shift)));
    const auto low = _mm512_and_si512(top_mask, _mm512_load_si512(t + 8 * (n - 1)));
    const auto sum = _mm512_add_epi64(_mm512_add_epi64(low, high), carry);
    auto wrap = _mm512_srli_epi64(sum, tail);
    const auto digit = _mm512_and_si512(sum, top_mask);
    is_modulus &= _mm512_cmpeq_epi64_mask(digit, top_mask);
    _mm512_store_si512(out + 8 * (n - 1), digit);

    // Wrap the carry at p. The low part is <= N-2 in these lanes.
    for (size_t i = 0; _mm512_test_epi64_mask(wrap, wrap); ++i) {
        const auto v = _mm512_add_epi64(_mm512_load_si512(out + 8 * i), wrap);
        _mm512_store_si512(out + 8 * i, _mm512_and_si512(v, mask));
        wrap = _mm512_srli_epi64(v, 52);
    }
    if (is_modulus)
        for (size_t i = 0; i < n; ++i)
            _mm512_store_si512(out + 8 * i,
                _mm512_maskz_mov_epi64(~is_modulus, _mm512_load_si512(out + 8 * i)));
}

void ifma_mont_mul(uint64_t *out, const uint64_t *a, const uint64_t *b, const ifma_ctx_t *c)
{
    if (c->mode != IFMA_FIELD_MERS) {
        ifma_cios(out, a, b, c);
    } else if (!c->mul_depth) {
        ifma_mersenne_mul(out, a, b, c);
    } else {
        uint64_t *workspace = c->scratch + 8 * (2 * c->n + 2);
        const __m512i top = ecm_ifma_karatsuba::normalized_product<false>(
            c->scratch, a, b, c->n, workspace, c->mul_depth);
        ifma_mersenne_fold_top(out, c->scratch, c, top);
    }
}

/* ---------------------------------------------------------------------------
 * out = a^2 in the fold domain.
 *
 * A square only needs the strict upper triangle of the limb products:
 *   a^2 = 2 * sum_{i<j} a_i a_j B^(i+j)  +  sum_i a_i^2 B^(2i)
 * so the product phase costs n(n-1) madds (2 per product, n(n-1)/2 products)
 * plus 2n for the diagonal, instead of 2n^2 for a general mul — the doubling is
 * a cheap pass over the columns (~3 ops each) rather than more madds.
 *
 * Rows are fused in pairs like the mul kernel so one a_j load feeds four madds;
 * the first off-diagonal term of row i (j = i+1) is handled separately because
 * the fused loop starts at j = i+2.  Odd n needs no leftover row: its j range
 * is empty.  The diagonal must be added AFTER the doubling.
 * ------------------------------------------------------------------------- */
static void ifma_mersenne_sqr(uint64_t *out, const uint64_t *a, const ifma_ctx_t *c)
{
    const size_t n = c->n;
    const __m512i mask = _mm512_set1_epi64((long long)IFMA_MASK52);
    const __m512i zero = _mm512_setzero_si512();
    uint64_t *t = c->scratch;

    for (size_t k = 0; k < 2 * n + 2; k++)
        _mm512_store_si512((__m512i *)(t + 8 * k), zero);

    /* ---- off-diagonal (strict upper triangle) --------------------------- */
    size_t i = 0;
    for (; i + 1 < n; i += 2) {
        const __m512i a0 = _mm512_load_si512((const __m512i *)(a + 8 * i));
        const __m512i a1 = _mm512_load_si512((const __m512i *)(a + 8 * (i + 1)));
        {   /* row i, j = i+1 -> columns 2i+1 (lo), 2i+2 (hi) */
            const __m512i aj = _mm512_load_si512((const __m512i *)(a + 8 * (i + 1)));
            _mm512_store_si512((__m512i *)(t + 8 * (2 * i + 1)),
                _mm512_madd52lo_epu64(
                    _mm512_load_si512((const __m512i *)(t + 8 * (2 * i + 1))), a0, aj));
            _mm512_store_si512((__m512i *)(t + 8 * (2 * i + 2)),
                _mm512_madd52hi_epu64(
                    _mm512_load_si512((const __m512i *)(t + 8 * (2 * i + 2))), a0, aj));
        }
        __m512i h0 = zero, h1 = zero;
        for (size_t j = i + 2; j < n; j++) {
            const __m512i aj = _mm512_load_si512((const __m512i *)(a + 8 * j));
            __m512i c0 = _mm512_add_epi64(
                _mm512_load_si512((const __m512i *)(t + 8 * (i + j))), h0);
            _mm512_store_si512((__m512i *)(t + 8 * (i + j)),
                               _mm512_madd52lo_epu64(c0, a0, aj));
            h0 = _mm512_madd52hi_epu64(zero, a0, aj);
            __m512i c1 = _mm512_add_epi64(
                _mm512_load_si512((const __m512i *)(t + 8 * (i + 1 + j))), h1);
            _mm512_store_si512((__m512i *)(t + 8 * (i + 1 + j)),
                               _mm512_madd52lo_epu64(c1, a1, aj));
            h1 = _mm512_madd52hi_epu64(zero, a1, aj);
        }
        _mm512_store_si512((__m512i *)(t + 8 * (i + n)),
            _mm512_add_epi64(_mm512_load_si512((const __m512i *)(t + 8 * (i + n))), h0));
        _mm512_store_si512((__m512i *)(t + 8 * (i + 1 + n)),
            _mm512_add_epi64(_mm512_load_si512((const __m512i *)(t + 8 * (i + 1 + n))), h1));
        ifma_carry_wide_rows(t, n, i + 2, zero, mask);
    }

    if (n > max_lazy_rows) ifma_carry_pass(t, 0, 2 * n, zero, mask);

    /* ---- double the off-diagonal part, add the diagonal, normalize -------
       One pass instead of three.  The doubling must not touch the diagonal, so the
       diagonal is added per column here rather than in a separate loop: column 2q
       takes lo(a_q^2) and column 2q+1 takes hi(a_q^2), and both are known before
       the column is reached (a_q sits at index q <= k/2).  Because the pass also
       normalizes, the carry chain ends with the carry out of column 2n-1 -- i.e.
       exactly the `top` digit the tail wants -- so ifma_mersenne_fold_top() is
       called directly and the tail's own normalize pass is skipped.

       The doubled triangle and diagonal contain at most 2n-1 low/high
       parts per column. Wider triangles are normalized before doubling.
       Unrolled by two columns to keep the lo/hi selection out of the loop body;
       2n is even, so there is no tail. */
    __m512i cy = zero;
    for (size_t k = 0; k < 2 * n; k += 2) {
        const __m512i aq = _mm512_load_si512((const __m512i *)(a + 8 * (k >> 1)));
        const __m512i sq_lo = _mm512_madd52lo_epu64(zero, aq, aq);
        const __m512i sq_hi = _mm512_madd52hi_epu64(zero, aq, aq);
        {   /* column k: 2*t[k] + carry + lo(a_q^2) */
            const __m512i v = _mm512_add_epi64(_mm512_add_epi64(
                _mm512_slli_epi64(_mm512_load_si512((const __m512i *)(t + 8 * k)), 1), cy), sq_lo);
            cy = _mm512_srli_epi64(v, 52);
            _mm512_store_si512((__m512i *)(t + 8 * k), _mm512_and_si512(v, mask));
        }
        {   /* column k+1: 2*t[k+1] + carry + hi(a_q^2) */
            const __m512i v = _mm512_add_epi64(_mm512_add_epi64(
                _mm512_slli_epi64(_mm512_load_si512((const __m512i *)(t + 8 * (k + 1))), 1), cy), sq_hi);
            cy = _mm512_srli_epi64(v, 52);
            _mm512_store_si512((__m512i *)(t + 8 * (k + 1)), _mm512_and_si512(v, mask));
        }
    }

    ifma_mersenne_fold_top(out, t, c, cy);
}

void ifma_mont_sqr(uint64_t *out, const uint64_t *a, const ifma_ctx_t *c)
{
    if (c->mode != IFMA_FIELD_MERS) {
        ifma_cios(out, a, a, c);
    } else if (!c->sqr_depth) {
        ifma_mersenne_sqr(out, a, c);
    } else {
        uint64_t *workspace = c->scratch + 8 * (2 * c->n + 2);
        const __m512i top = ecm_ifma_karatsuba::normalized_product<true>(
            c->scratch, a, a, c->n, workspace, c->sqr_depth);
        ifma_mersenne_fold_top(out, c->scratch, c, top);
    }
}
