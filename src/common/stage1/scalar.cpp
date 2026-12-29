/* ecm_stage1_exp.cpp -- see ecm_stage1_exp.h for the contract and the history.
 *
 * HOW s = torsion * lcm(1..B1) IS BUILT  (all three choices are measured decisions)
 *
 *  1. Sieve: odds-only and SEGMENTED (2^19 odds = 512 KiB of flags per segment, hot in L2).
 *     The original full `std::vector<char> sieve(B1+1)` was 260 MB at B1 = 260e6.  Measured
 *     with -DECM_EXP_TIMING: the segmented marking itself is only ~0.13 s, so this is about
 *     memory/cache behaviour, not about the marking count (~257M marks).
 *
 *  2. Product: primes are folded into a SMALL BLOCK accumulator (`mpz_mul_ui` on a value of
 *     at most EXP_BLOCK_BITS bits), and a finished block is folded into a binary-counter
 *     product tree.  Multiplying every prime power straight into the tree costs a GMP call
 *     chain (set_ui/mul_2exp/add_ui/cmp/mul) per prime: measured 0.55 us per prime, i.e.
 *     7.8 s of the 14.2 s at B1 = 260e6.  With the block accumulator the per-prime work is a
 *     single in-place `mpz_mul_ui` on <= 2048 bits, which is ~10-20 ns.
 *
 *     `highest_power()` is only needed for p <= sqrt(B1) (2,001 primes at 260e6); every larger
 *     prime contributes p itself, so the per-prime 64-bit division disappears from the hot loop.
 *
 *  3. Combine: the counter's occupied slots are reduced PAIRWISE.  A sequential combine from
 *     the largest slot first (the obvious loop) still costs ~6.3 s at B1 = 260e6 because it
 *     multiplies the growing 47 MB accumulator by each remaining slot; pairwise keeps every
 *     multiply between operands of comparable size.
 *
 * The reference implementation (PrMers, PrMers-main/src/modes/RunEcmTwistedEdwards.cpp
 * "Building K", lines ~1399-1532) does the same three things: odds-only segmented primes, a
 * fixed-size chunk accumulator, and a pairwise chunk reduction.
 *
 * Exactness is unaffected: multiplication is exact and commutative, so the result is the SAME
 * integer; only the order changes.  test/stage1/stage1_exp_check.cpp verifies that against the
 * naive loop and against p-adic valuations, and bench_lcm.cpp compares builders bit for bit.
 */
#include "ecm/stage1/scalar.h"
#include "platform/host_memory.h"

#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef ECM_EXP_TIMING
/* Diagnostic: compile with -DECM_EXP_TIMING and call ecm_exp_timing_report(). */
#include <chrono>
#include <cstdio>
static double g_t_base = 0.0, g_t_mark = 0.0, g_t_block = 0.0, g_t_fold = 0.0, g_t_final = 0.0;
static unsigned long long g_primes = 0, g_marks = 0, g_folds = 0;
void ecm_exp_timing_report(void)
{
    printf("   [timing] base-primes=%.3f mark=%.3f block=%.3f fold=%.3f final=%.3f s"
           "  (primes=%llu marks=%llu folds=%llu)\n",
           g_t_base, g_t_mark, g_t_block, g_t_fold, g_t_final, g_primes, g_marks, g_folds);
}
#define EXP_CLOCK_NOW() std::chrono::steady_clock::now()
#define EXP_SECS(a, b) std::chrono::duration<double>((b) - (a)).count()
#else
#define EXP_CLOCK_NOW() 0
#define EXP_SECS(a, b) 0.0
#endif

/* mpz_set_ui()/mpz_mul_ui() take `unsigned long`, which is 32 bits on Windows, so a 64-bit
   value must be assembled from its halves (same trap as mont_set_sigma: sigma = 2^62 silently
   became 0 through mpz_set_ui). */
static void set_u64(mpz_t r, uint64_t v)
{
    mpz_set_ui(r, (unsigned long)(v >> 32));
    mpz_mul_2exp(r, r, 32);
    mpz_add_ui(r, r, (unsigned long)(v & 0xFFFFFFFFull));
}

/* Binary counter height: one slot per bit of the folded-block count.  With 2048-bit blocks a
   B1 of 5e9 needs ~1.8e6 blocks, i.e. 21 slots; 40 leaves a wide margin. */
#define EXP_SLOTS 40

/* Block accumulator size, in 32-bit limbs.  The hot operation is "multiply the block by one
   prime power", which happens once per prime (14.2M times at B1 = 260e6), so the block must be
   SMALL: cost is O(limbs) per prime plus one tree fold per (32*limbs*~1.39) primes.
   Measured trade-off at B1 = 260e6 (see the table in ECM_CGBN_OPTIMIZATION / the header):
     8 limbs (256 bits) -> 0.14 s multiply + ~1.05 s folds
    16 limbs (512 bits) -> 0.27 s        + ~0.52 s folds   <- used
    64 limbs (2048 bits) -> 1.08 s       + ~0.13 s folds  */
#define EXP_BLOCK_LIMBS 16u

/* Odd numbers per sieve segment: 2^19 odds = 512 KiB of flags (1 MiB of integers). */
#define EXP_SEGMENT_ODDS (1u << 19)

namespace {

/* Hand-rolled little-endian 32-bit limb accumulator.
   GMP's mpz_mul_ui() allocates a temporary limb array and copies the result back on EVERY call
   (measured ~600 ns per prime here, 8.5 s of the 11.1 s build at B1 = 260e6); multiplying in
   place costs L*~1.2 ns.  32-bit limbs are deliberate: MSVC has no __int128, and a 32x32->64
   product is exactly what the loop needs. */
struct BlockAcc {
    uint32_t limb[EXP_BLOCK_LIMBS];
    unsigned n;                       /* used limbs; n == 0 means "1" */

    void reset() { n = 0; }

    /* True when multiplying by another 32-bit value may not fit: the caller must flush first.
       (An earlier version dropped the top carry limb instead, which silently LOST prime powers:
       measured 1,437,860 bits instead of 1,442,099 at B1 = 1e6.) */
    bool needs_flush() const { return n + 1u >= EXP_BLOCK_LIMBS; }
    bool needs_flush_u64() const { return n + 2u >= EXP_BLOCK_LIMBS; }

    void mul_u32(uint32_t v)
    {
        if (v <= 1) return;
        if (n == 0) { limb[0] = v; n = 1; return; }    /* 1 * v = v (n == 0 encodes 1) */
        uint64_t carry = 0;
        for (unsigned i = 0; i < n; ++i) {
            const uint64_t t = (uint64_t)limb[i] * (uint64_t)v + carry;
            limb[i] = (uint32_t)t;
            carry = t >> 32;
        }
        if (carry) limb[n++] = (uint32_t)carry;        /* guaranteed to fit by needs_flush() */
    }

    void mul_u64(uint64_t v)
    {
        if (v <= 0xFFFFFFFFull) { mul_u32((uint32_t)v); return; }
        const uint32_t lo = (uint32_t)v;
        const uint32_t hi = (uint32_t)(v >> 32);
        if (n == 0) { limb[0] = lo; limb[1] = hi; n = 2; return; }
        uint32_t out[EXP_BLOCK_LIMBS];
        uint64_t carry = 0;
        for (unsigned i = 0; i < n; ++i) {
            const uint64_t t = (uint64_t)limb[i] * (uint64_t)lo + carry;
            out[i] = (uint32_t)t;
            carry = t >> 32;
        }
        out[n] = (uint32_t)carry;
        out[n + 1] = 0;
        carry = 0;
        for (unsigned i = 0; i < n; ++i) {
            const uint64_t t = (uint64_t)limb[i] * (uint64_t)hi + (uint64_t)out[i + 1] + carry;
            out[i + 1] = (uint32_t)t;
            carry = t >> 32;
        }
        unsigned new_n = n + 1;
        if (carry) {
            out[n + 1] = (uint32_t)carry;
            new_n = n + 2;
        } else {
            while (new_n > 0 && out[new_n - 1] == 0) --new_n;
        }
        memcpy(limb, out, new_n * sizeof(uint32_t));
        n = new_n;
    }

    /* out = current value (1 when empty) */
    void export_to(mpz_t out) const
    {
        if (n == 0) { mpz_set_ui(out, 1); return; }
        mpz_import(out, (size_t)n, -1, sizeof(uint32_t), 0, 0, limb);
    }
};

struct ProductTree {
    mpz_t slot[EXP_SLOTS];

    void init()
    {
        for (unsigned j = 0; j < EXP_SLOTS; ++j) mpz_init_set_ui(slot[j], 1);
    }
    void clear()
    {
        for (unsigned j = 0; j < EXP_SLOTS; ++j) mpz_clear(slot[j]);
    }
    /* Fold one finished block into the counter: carry it up until an empty slot accepts it.
       The carry MUST go through a temporary (product of the slots it passes) and then land in
       the first empty slot.  An earlier version multiplied slot[j] into slot[j+1] as it walked
       up, which destroys the "slot j holds 2^j blocks" invariant: the values then grow by
       merging ever-larger slots and the build becomes quadratic (observed as a >10 minute run
       at B1 = 260e6 -- do not "optimise" this into an in-place carry again). */
    void add(const mpz_t block)
    {
        if (mpz_cmp_ui(block, 1) == 0) return;
        mpz_t carry;
        mpz_init_set(carry, block);
        unsigned j = 0;
        while (j + 1 < EXP_SLOTS && mpz_cmp_ui(slot[j], 1) != 0) {
            mpz_mul(carry, carry, slot[j]);
            mpz_set_ui(slot[j], 1);
            ++j;
        }
        mpz_set(slot[j], carry);
        mpz_clear(carry);
    }
    /* Rare path (B1 > 4.29e9 only): fold a prime power that does not fit a uint32 multiplier. */
    void add_u64(uint64_t v)
    {
        mpz_t t;
        mpz_init(t);
        set_u64(t, v);
        add(t);
        mpz_clear(t);
    }
    /* Pairwise reduction of the occupied slots: never multiply a huge accumulator by a much
       smaller slot in sequence (that is what cost 6.3 s). */
    bool finish_into(mpz_t s, const EcmExponentCancel& cancel = {})
    {
        std::vector<unsigned> occ;
        for (unsigned j = 0; j < EXP_SLOTS; ++j) {
            if (mpz_cmp_ui(slot[j], 1) != 0) occ.push_back(j);
        }
        if (occ.empty()) return true;
        while (occ.size() > 1) {
            std::vector<unsigned> next;
            for (size_t i = 0; i + 1 < occ.size(); i += 2) {
                if (cancel && cancel()) return false;
                mpz_mul(slot[occ[i]], slot[occ[i]], slot[occ[i + 1]]);
                mpz_set_ui(slot[occ[i + 1]], 1);
                mpz_realloc2(slot[occ[i + 1]], 64);
                next.push_back(occ[i]);
            }
            if (occ.size() & 1u) next.push_back(occ.back());
            occ.swap(next);
        }
        if (cancel && cancel()) return false;
        mpz_mul(s, s, slot[occ[0]]);
        mpz_set_ui(slot[occ[0]], 1);
        mpz_realloc2(slot[occ[0]], 64);
        return true;
    }
};

static uint64_t isqrt_u64(uint64_t n)
{
    uint64_t r = 0;
    uint64_t bit = 1ull << 62;
    while (bit > n) bit >>= 2;
    while (bit) {
        if (n >= r + bit) {
            n -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return r;
}

/* Highest power of p that is <= B1 (the prime power that belongs in lcm(1..B1)). */
static uint64_t highest_power(uint64_t p, uint64_t B1)
{
    uint64_t pp = p;
    while (pp <= B1 / p) pp *= p;
    return pp;
}

/* Bit length of a nonzero uint64. */
static unsigned bitlen_u64(uint64_t v)
{
    unsigned n = 0;
    while (v) { ++n; v >>= 1; }
    return n;
}

} /* namespace */

static uint64_t lcm_host_budget_bytes()
{
    uint64_t budget = std::numeric_limits<uint64_t>::max();
    if (const auto usable = ecm_platform::usable_host_memory_bytes(256ull * ecm_platform::kHostMemMiB))
        budget = *usable;
    if (const char* env = std::getenv("ECM_EXP_HOST_LIMIT_MIB"); env && *env) {
        uint64_t mib = 0;
        const std::string_view text(env);
        const auto parsed = std::from_chars(text.data(), text.data() + text.size(), mib);
        if (parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() &&
            mib <= std::numeric_limits<uint64_t>::max() / ecm_platform::kHostMemMiB)
            budget = (std::min)(budget, mib * ecm_platform::kHostMemMiB);
    }
    return budget;
}

static bool check_lcm_build_admission(uint64_t B1, uint64_t completed, unsigned threads, std::string* error)
{
    const uint64_t span = B1 > completed ? (B1 - completed) : 0;
    const uint64_t est_bits = ecm_stage1::estimated_lcm_bits(span);
    // GMP __mpz_struct::_mp_size is a signed 32-bit int (limb count).
    const uint64_t gmp_max_bits = uint64_t(std::numeric_limits<int>::max() - 1024) * uint64_t(GMP_NUMB_BITS);
    if (est_bits >= gmp_max_bits) {
        if (error) {
            char buf[256];
            std::snprintf(buf, sizeof buf,
                          "full B1 interval (%llu -> %llu) exceeds GMP mpz_t size limit (~%.2f Gbits); "
                          "set [stage1] pm1_stage0_max_b1 (e.g. 2000000000)",
                          (unsigned long long)completed, (unsigned long long)B1,
                          double(est_bits) / 1e9);
            *error = buf;
        }
        return false;
    }
    const uint64_t peak = ecm_stage1::estimated_lcm_build_peak_bytes(B1, completed, threads);
    const uint64_t budget = lcm_host_budget_bytes();
    if (peak > budget) {
        if (error) {
            char buf[256];
            const double gib = 1024.0 * 1024.0 * 1024.0;
            std::snprintf(buf, sizeof buf,
                          "insufficient host memory for B1 interval (%llu -> %llu): "
                          "estimated peak %.2f GiB exceeds usable %.2f GiB; "
                          "set [stage1] pm1_stage0_max_b1 (e.g. 2000000000)",
                          (unsigned long long)completed, (unsigned long long)B1,
                          double(peak) / gib, double(budget) / gib);
            *error = buf;
        }
        return false;
    }
    return true;
}

static std::mutex g_build_slots_mutex;
static unsigned g_active_extra_workers = 0;

struct BuildSlotGuard {
    unsigned acquired = 0;
    BuildSlotGuard(unsigned wanted_extra, unsigned cap_total) {
        if (!wanted_extra || cap_total <= 1) return;
        std::lock_guard<std::mutex> lock(g_build_slots_mutex);
        const unsigned max_extra = cap_total - 1;
        if (g_active_extra_workers < max_extra) {
            acquired = (std::min)(wanted_extra, max_extra - g_active_extra_workers);
            g_active_extra_workers += acquired;
        }
    }
    ~BuildSlotGuard() {
        if (!acquired) return;
        std::lock_guard<std::mutex> lock(g_build_slots_mutex);
        g_active_extra_workers -= acquired;
    }
    BuildSlotGuard(const BuildSlotGuard&) = delete;
    BuildSlotGuard& operator=(const BuildSlotGuard&) = delete;
};

static unsigned floor_pow2(unsigned n)
{
    unsigned p = 1;
    while ((p << 1) <= n) p <<= 1;
    return p;
}

static unsigned choose_build_threads(uint64_t B1, uint64_t completed, unsigned requested, uint64_t budget)
{
    const uint64_t span = B1 > completed ? (B1 - completed) : 0;
    if (span < 20000000ull || requested == 1)
        return 1;
    const unsigned hw = (std::max)(1u, std::thread::hardware_concurrency());
    unsigned target = 1;
    if (requested > 0) {
        target = (std::min)(requested, (std::max)(hw, 1u));
    } else {
        // Prefer power-of-2 up to 16 (measured 3.02x on 24-thread Ryzen AI 9 HX 370),
        // keeping balanced merge tree optimal.
        target = floor_pow2((std::min)(hw, 16u));
        if (span < 100000000ull && target > 8)
            target = 8;
    }
    // Step down threads if memory budget is tight so full B1 build still succeeds.
    while (target > 1 && ecm_stage1::estimated_lcm_build_peak_bytes(B1, completed, target) > budget) {
        target = (target > 2) ? floor_pow2(target - 1) : 1;
    }
    return (std::max)(1u, target);
}

static bool build_subrange_into(mpz_t out, uint64_t sub_lo, uint64_t sub_hi,
                                uint64_t global_b1, uint64_t completed, uint64_t root,
                                const std::vector<uint64_t>& base_primes,
                                bool include_prefix_powers,
                                std::atomic<uint64_t>& shared_done,
                                uint64_t total_span,
                                std::mutex& progress_mutex,
                                const EcmExponentProgress& progress,
                                const EcmExponentCancel& cancel,
                                std::atomic<bool>& aborted)
{
    mpz_set_ui(out, 1);
    ProductTree tree;
    tree.init();
    BlockAcc block;
    block.reset();
    mpz_t scratch;
    mpz_init2(scratch, EXP_BLOCK_LIMBS * 32u + 64u);
    bool ok = true;

    struct Folder {
        static void flush(BlockAcc* b, ProductTree* t, mpz_t sc) {
            if (b->n == 0) return;
            b->export_to(sc);
            t->add(sc);
            b->reset();
#ifdef ECM_EXP_TIMING
            ++g_folds;
#endif
        }
    };

    do {
        if (include_prefix_powers) {
            const uint64_t pp2 = highest_power(2, global_b1) / (completed >= 2 ? highest_power(2, completed) : 1);
            if (pp2 <= UINT32_MAX) {
                block.mul_u32(static_cast<uint32_t>(pp2));
            } else {
                block.mul_u64(pp2);
            }
            for (const auto p : base_primes) {
                if (p > completed) break;
                const auto extra = highest_power(p, global_b1) / highest_power(p, completed);
                if (extra == 1) continue;
                if (extra <= UINT32_MAX) {
                    if (block.needs_flush()) Folder::flush(&block, &tree, scratch);
                    block.mul_u32(uint32_t(extra));
                } else {
                    if (block.needs_flush_u64()) Folder::flush(&block, &tree, scratch);
                    block.mul_u64(extra);
                }
            }
        }

        if (sub_lo > sub_hi) break;
        std::vector<char> seg;
        try {
            seg.assign(EXP_SEGMENT_ODDS, 1);
        } catch (...) {
            ok = false;
            aborted.store(true, std::memory_order_relaxed);
            break;
        }

        uint64_t lo = (sub_lo < 3) ? 3ull : (sub_lo | 1ull);
        while (lo <= sub_hi) {
            if (aborted.load(std::memory_order_relaxed) || (cancel && cancel())) {
                ok = false;
                aborted.store(true, std::memory_order_relaxed);
                break;
            }
            const uint64_t span = (uint64_t)(EXP_SEGMENT_ODDS - 1u) * 2ull;
            uint64_t hi = lo + span;
            if (hi > sub_hi) hi = sub_hi;
            if ((hi & 1ull) == 0) hi -= 1;
            if (hi < lo) break;
            const size_t cnt = (size_t)((hi - lo) / 2ull) + 1u;
            memset(&seg[0], 1, cnt);

            for (size_t i = 0; i < base_primes.size(); ++i) {
                const uint64_t p = base_primes[i];
                uint64_t start = p * p;
                if (start > hi) break;
                if (start < lo) {
                    start = ((lo + p - 1ull) / p) * p;
                    if ((start & 1ull) == 0) start += p;
                }
                for (uint64_t q = start; q <= hi; q += 2ull * p) {
                    seg[(size_t)((q - lo) / 2ull)] = 0;
                }
            }

            for (size_t i = 0; i < cnt; ++i) {
                if (!seg[i]) continue;
                const uint64_t p = lo + 2ull * (uint64_t)i;
                const uint64_t pp = (p <= root) ? highest_power(p, global_b1) : p;
                if (pp <= 0xFFFFFFFFull) {
                    if (block.needs_flush()) Folder::flush(&block, &tree, scratch);
                    block.mul_u32((uint32_t)pp);
                } else {
                    if (block.needs_flush_u64()) Folder::flush(&block, &tree, scratch);
                    block.mul_u64(pp);
                }
            }

            const uint64_t seg_work = (hi - lo) + 2ull;
            const uint64_t cur_done = (std::min)(total_span, shared_done.fetch_add(seg_work, std::memory_order_relaxed) + seg_work);
            if (progress && total_span) {
                std::lock_guard<std::mutex> lock(progress_mutex);
                progress(cur_done, total_span);
            }

            if (hi >= sub_hi) break;
            lo = hi + 2ull;
        }
    } while (false);

    if (ok) {
        Folder::flush(&block, &tree, scratch);
        ok = tree.finish_into(out, [&]() {
            return aborted.load(std::memory_order_relaxed) || (cancel && cancel());
        });
        if (!ok) aborted.store(true, std::memory_order_relaxed);
    }

    mpz_clear(scratch);
    tree.clear();
    return ok;
}

static bool build_lcm_interval(mpz_t s, uint64_t B1, uint64_t torsion, uint64_t completed,
                               const EcmExponentProgress& progress,
                               const EcmExponentCancel& cancel,
                               unsigned threads,
                               std::string* error)
{
    mpz_set_ui(s, torsion ? (unsigned long)torsion : 1);
    if (B1 < 2) return true;
    if (B1 > ecm_stage1::max_b1 || completed > B1) {
        if (error) *error = "B1 out of range";
        return false;
    }
    if (cancel && cancel()) {
        if (error) *error = "cancelled";
        return false;
    }
    const uint64_t budget = lcm_host_budget_bytes();
    const unsigned desired_threads = choose_build_threads(B1, completed, threads, budget);
    if (!check_lcm_build_admission(B1, completed, desired_threads, error))
        return false;
    const uint64_t total = B1 - completed;
    if (progress && total) progress(0, total);

    const uint64_t root = isqrt_u64(B1);
    if (root < 3) {
        ProductTree tree;
        tree.init();
        BlockAcc block;
        block.reset();
        mpz_t scratch;
        mpz_init2(scratch, EXP_BLOCK_LIMBS * 32u + 64u);
        const uint64_t pp2 = highest_power(2, B1) / (completed >= 2 ? highest_power(2, completed) : 1);
        block.mul_u64(pp2);
        for (uint64_t p = 3; p <= B1; p += 2) {
            const uint64_t pp = highest_power(p, B1) / (p <= completed ? highest_power(p, completed) : 1);
            if (block.needs_flush_u64()) { block.export_to(scratch); tree.add(scratch); block.reset(); }
            block.mul_u64(pp);
        }
        if (block.n) { block.export_to(scratch); tree.add(scratch); block.reset(); }
        const bool ok = tree.finish_into(s, cancel);
        mpz_clear(scratch);
        tree.clear();
        if (ok && progress && total) progress(total, total);
        return ok;
    }

    std::vector<char> base;
    try {
        base.assign((size_t)root + 1u, 1);
    } catch (...) {
        if (error) *error = "cannot allocate base sieve";
        return false;
    }
    base[0] = base[1] = 0;
    for (uint64_t p = 2; p * p <= root; ++p) {
        if (!base[(size_t)p]) continue;
        for (uint64_t q = p * p; q <= root; q += p) base[(size_t)q] = 0;
    }
    std::vector<uint64_t> base_primes;
    for (uint64_t p = 3; p <= root; p += 2) {
        if (base[(size_t)p]) base_primes.push_back(p);
    }
    base.clear();
    base.shrink_to_fit();

    if (cancel && cancel()) {
        if (error) *error = "cancelled";
        return false;
    }

    const unsigned global_cap = threads > 0 ? threads : floor_pow2((std::min)((std::max)(1u, std::thread::hardware_concurrency()), 16u));
    BuildSlotGuard slots(desired_threads > 1 ? desired_threads - 1 : 0, global_cap);
    const unsigned actual_threads = 1u + slots.acquired;

    std::atomic<uint64_t> shared_done{0};
    std::atomic<bool> aborted{false};
    std::mutex progress_mutex;

    const uint64_t range_start = (std::max<uint64_t>)(3ull, (completed + 1ull) | 1ull);
    if (actual_threads == 1) {
        mpz_t part;
        mpz_init_set_ui(part, 1);
        const bool ok = build_subrange_into(part, range_start, B1, B1, completed, root,
                                            base_primes, true, shared_done, total,
                                            progress_mutex, progress, cancel, aborted);
        if (ok) {
            mpz_mul(s, s, part);
            if (progress && total) progress(total, total);
        } else {
            mpz_set_ui(s, torsion ? (unsigned long)torsion : 1);
            if (error && error->empty()) *error = (cancel && cancel()) ? "cancelled" : "build failed";
        }
        mpz_clear(part);
        return ok;
    }

    const unsigned chunks = actual_threads;
    std::vector<mpz_t> parts(chunks);
    for (unsigned i = 0; i < chunks; ++i) mpz_init_set_ui(parts[i], 1);

    const uint64_t range_len = (B1 >= range_start) ? (B1 - range_start + 1ull) : 0;
    std::vector<std::thread> workers;
    workers.reserve(chunks - 1);
    auto run_chunk = [&](unsigned i) {
        uint64_t lo = range_start + (range_len * i) / chunks;
        uint64_t hi = (i + 1 == chunks) ? B1 : (range_start + (range_len * (i + 1)) / chunks - 1ull);
        if (i == 0) lo = range_start;
        build_subrange_into(parts[i], lo, hi, B1, completed, root,
                            base_primes, i == 0, shared_done, total,
                            progress_mutex, progress, cancel, aborted);
    };
    for (unsigned i = 1; i < chunks; ++i)
        workers.emplace_back(run_chunk, i);
    run_chunk(0);
    for (auto& w : workers) w.join();

    bool ok = !aborted.load(std::memory_order_relaxed) && !(cancel && cancel());
    // Free base primes before the large final multiplications.
    base_primes.clear();
    base_primes.shrink_to_fit();

    // Parallel balanced merge with immediate release of consumed right-hand operands.
    size_t active = chunks;
    while (ok && active > 1) {
        if (cancel && cancel()) { ok = false; break; }
        const size_t pairs = active / 2;
        if (pairs > 1) {
            std::vector<std::thread> mergers;
            mergers.reserve(pairs - 1);
            auto merge_pair = [&](size_t i) {
                if (aborted.load(std::memory_order_relaxed) || (cancel && cancel())) {
                    aborted.store(true, std::memory_order_relaxed);
                    return;
                }
                mpz_mul(parts[2 * i], parts[2 * i], parts[2 * i + 1]);
                mpz_set_ui(parts[2 * i + 1], 1);
                mpz_realloc2(parts[2 * i + 1], 64);
            };
            for (size_t i = 1; i < pairs; ++i)
                mergers.emplace_back(merge_pair, i);
            merge_pair(0);
            for (auto& m : mergers) m.join();
            if (aborted.load(std::memory_order_relaxed) || (cancel && cancel())) { ok = false; break; }
        } else {
            mpz_mul(parts[0], parts[0], parts[1]);
            mpz_set_ui(parts[1], 1);
            mpz_realloc2(parts[1], 64);
        }
        for (size_t i = 0; i < pairs; ++i)
            if (i != 2 * i) mpz_swap(parts[i], parts[2 * i]);
        if (active & 1u) mpz_swap(parts[pairs], parts[active - 1]);
        active = pairs + (active & 1u);
    }

    if (ok) {
        if (mpz_cmp_ui(s, 1) == 0) {
            mpz_swap(s, parts[0]);
        } else {
            mpz_mul(s, s, parts[0]);
        }
        if (progress && total) progress(total, total);
    } else {
        mpz_set_ui(s, torsion ? (unsigned long)torsion : 1);
        if (error && error->empty()) *error = (cancel && cancel()) ? "cancelled" : "build failed";
    }
    for (unsigned i = 0; i < chunks; ++i) mpz_clear(parts[i]);
    return ok;
}

bool ecm_build_lcm_exponent(mpz_t s, uint64_t B1, uint64_t torsion,
                            const EcmExponentProgress& progress,
                            const EcmExponentCancel& cancel,
                            unsigned threads,
                            std::string* error) {
    return build_lcm_interval(s,B1,torsion,0,progress,cancel,threads,error);
}

bool ecm_build_lcm_extension(mpz_t s, uint64_t old_b1, uint64_t new_b1,
                             const EcmExponentProgress& progress,
                             const EcmExponentCancel& cancel,
                             unsigned threads,
                             std::string* error) {
    return old_b1>=2 && old_b1<=new_b1 && build_lcm_interval(s,new_b1,1,old_b1,progress,cancel,threads,error);
}

uint32_t EcmEdwardsNaf::read(const std::vector<uint32_t> &words,uint64_t bit,unsigned width) {
    const size_t i=size_t(bit/32);const unsigned offset=unsigned(bit%32);
    uint64_t value=i<words.size()?words[i]:0;
    if(offset && i+1<words.size())value|=uint64_t(words[i+1])<<32;
    return uint32_t(value>>offset)&((1u<<width)-1);
}
EcmEdwardsNaf::EcmEdwardsNaf(const mpz_t scalar,unsigned w):window(w) {
    if(w<2 || w>12 || mpz_sgn(scalar)<=0 || mpz_sizeinbase(scalar,2)>=UINT32_MAX)
        throw std::runtime_error("invalid GPU Edwards NAF scalar/window (2..12)");
    const uint64_t length=mpz_sizeinbase(scalar,2);
    std::vector<uint32_t> words(size_t((length+31)/32),0);size_t used=0;
    mpz_export(words.data(),&used,-1,4,0,0,scalar);
    // Extra word permits a top carry and a code crossing the last limb.
    nonzero.resize(size_t((length+32)/32)+1,0);codes.resize(nonzero.size(),0);
    uint32_t carry=0;
    for(uint64_t i=0;i<length || carry;) {
        const auto low=read(words,i,1)+carry;
        if(!(low&1u)){carry=low>>1;++i;continue;}
        const auto value=read(words,i,w)+carry;
        const bool negative=value>=(1u<<(w-1));
        const auto magnitude=negative?(1u<<w)-value:value;
        const auto code=((magnitude-1)/2)|(uint32_t(negative)<<(w-2));
        nonzero[size_t(i/32)]|=1u<<(i%32);
        const uint64_t packed=uint64_t(code)<<(i%32);
        codes[size_t(i/32)]|=uint32_t(packed);
        codes[size_t(i/32)+1]|=uint32_t(packed>>32);
        bits=uint32_t(i+1);++additions;carry=negative;i+=w;
    }
}
int EcmEdwardsNaf::digit(uint32_t bit) const {
    if(!read(nonzero,bit,1))return 0;
    const auto code=read(codes,bit,window-1);
    const int value=int(2*(code&((1u<<(window-2))-1))+1);
    return (code>>(window-2))?-value:value;
}
