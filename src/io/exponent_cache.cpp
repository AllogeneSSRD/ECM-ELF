/* ecm_stage1_exp_cache.cpp -- see the header for the contract and the validation rules. */
#include "io/exponent_cache.h"
#include "ecm/stage1/scalar.h" /* ecm_build_lcm_exponent(), the thing being cached */

#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include <chrono>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <sys/stat.h>

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif
#else
#include <unistd.h>
#endif

using Clock = std::chrono::steady_clock;

static double secs_since(const Clock::time_point& t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

const uint64_t ECM_EXP_CACHE_MIN_B1 = 1000000ull; /* below this a build is ~10 ms */

namespace {
std::atomic<uint64_t> next_temp{0};
}

namespace {

struct ExponentValue {
    mpz_t value;

    ExponentValue() { mpz_init(value); }
    ~ExponentValue() { mpz_clear(value); }
    ExponentValue(const ExponentValue&) = delete;
    ExponentValue& operator=(const ExponentValue&) = delete;
};

struct ExponentJobKey {
    uint8_t kind; /* 0 = s = torsion * lcm(1..B1), 1 = lcm(1..B1) / lcm(1..old_b1) */
    uint64_t old_b1;
    uint64_t new_b1;
    uint64_t torsion;
    std::string path;

    bool operator<(const ExponentJobKey& other) const {
        if (kind != other.kind)
            return kind < other.kind;
        if (old_b1 != other.old_b1)
            return old_b1 < other.old_b1;
        if (new_b1 != other.new_b1)
            return new_b1 < other.new_b1;
        if (torsion != other.torsion)
            return torsion < other.torsion;
        return path < other.path;
    }
};

/* All lanes asking for the same exponent share one build. Waiters sample the
 * builder's progress and then copy its completed mpz_t. Entries stay in the
 * map as weak references only while some caller still owns the value. */
struct ExponentJob {
    std::mutex mutex;
    std::condition_variable changed;
    bool complete = false;
    bool ok = false;
    uint64_t done = 0;
    uint64_t total = 0;
    std::string error;
    std::shared_ptr<ExponentValue> value;
};

std::mutex g_exponent_jobs_mutex;
std::map<ExponentJobKey, std::weak_ptr<ExponentJob>> g_exponent_jobs;

std::shared_ptr<ExponentJob> acquire_exponent_job(const ExponentJobKey& key, bool& builder) {
    std::lock_guard<std::mutex> lock(g_exponent_jobs_mutex);
    const auto found = g_exponent_jobs.find(key);
    if (found != g_exponent_jobs.end()) {
        if (auto existing = found->second.lock()) {
            builder = false;
            return existing;
        }
        g_exponent_jobs.erase(found);
    }
    if (g_exponent_jobs.size() >= 64) {
        for (auto it = g_exponent_jobs.begin(); it != g_exponent_jobs.end();) {
            if (it->second.expired())
                it = g_exponent_jobs.erase(it);
            else
                ++it;
        }
    }
    auto job = std::make_shared<ExponentJob>();
    g_exponent_jobs.emplace(key, job);
    builder = true;
    return job;
}

void set_job_progress(const std::shared_ptr<ExponentJob>& job, uint64_t done, uint64_t total) {
    std::lock_guard<std::mutex> lock(job->mutex);
    job->done = done;
    job->total = total;
}

void finish_job(const std::shared_ptr<ExponentJob>& job, bool ok,
                std::shared_ptr<ExponentValue> value, std::string error) {
    {
        std::lock_guard<std::mutex> lock(job->mutex);
        job->ok = ok;
        job->value = std::move(value);
        job->error = std::move(error);
        job->complete = true;
    }
    job->changed.notify_all();
}

const char EXP_CACHE_MAGIC[8] = {'E', 'C', 'M', 'E', 'X', 'P', 'C', '1'};
const uint32_t EXP_CACHE_VERSION = 1u;
const uint32_t EXP_CACHE_SEMANTICS = 1u;           /* 1 = torsion * lcm(1..B1) */
const uint32_t EXP_CACHE_SEMANTICS_EXTENSION = 2u; /* 2 = lcm(1..B1) / lcm(1..old_b1) */

/* Fixed 64-byte header, little-endian. */
#pragma pack(push, 1)

struct ExpCacheHeader {
    char magic[8];
    uint32_t version;
    uint32_t semantics;
    uint64_t B1;
    uint64_t torsion;
    uint64_t nbits;
    uint64_t nwords; /* 8-byte words in the payload */
    uint64_t hash;   /* FNV-1a 64 over header (minus this field) + payload */
    uint64_t csum;   /* additive checksum over the payload words */
};

#pragma pack(pop)

/* Create the parent directory of `path` if needed: --exp-cache may point at a directory
   that does not exist yet, and a failed fopen() must not silently disable caching. */
static void ensure_parent_dir(const std::string& path) {
    const size_t sep = path.find_last_of("/\\");
    if (sep == std::string::npos)
        return;
    std::string dir = path.substr(0, sep);
    if (dir.empty())
        return;
#ifdef _WIN32
    for (size_t i = 1; i <= dir.size(); ++i) {
        if (i == dir.size() || dir[i] == '/' || dir[i] == '\\') {
            CreateDirectoryA(dir.substr(0, i).c_str(), nullptr);
        }
    }
#else
    for (size_t i = 1; i <= dir.size(); ++i) {
        if (i == dir.size() || dir[i] == '/') {
            mkdir(dir.substr(0, i).c_str(), 0755);
        }
    }
#endif
}

static uint64_t fnv1a64(const void* data, size_t len, uint64_t h) {
    const unsigned char* p = (const unsigned char*)data;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static uint64_t payload_hash(const uint64_t* w, size_t n) {
    return fnv1a64(w, n * sizeof(uint64_t), 1469598103934665603ull);
}

static uint64_t payload_csum(const uint64_t* w, size_t n) {
    uint64_t s = 0;
    for (size_t i = 0; i < n; ++i)
        s += w[i];
    return s;
}

/* Header fields that must be hashed (everything before the hash field). */
static const size_t EXP_CACHE_HASHED_HEADER_BYTES = offsetof(ExpCacheHeader, hash);

static unsigned bitlen_u64(uint64_t v) {
    unsigned n = 0;
    while (v) {
        ++n;
        v >>= 1;
    }
    return n;
}

static uint64_t mul_mod_u64(uint64_t a, uint64_t b, uint64_t mod) {
#if defined(__SIZEOF_INT128__)
    return (uint64_t)(((__uint128_t)a * b) % mod);
#elif defined(_MSC_VER) && defined(_M_X64)
    uint64_t hi = 0;
    const uint64_t lo = _umul128(a, b, &hi);
    uint64_t rem = 0;
    _udiv128(hi % mod, lo, mod, &rem);
    return rem;
#else
    uint64_t res = 0;
    a %= mod;
    while (b) {
        if (b & 1ull)
            res = (res >= mod - a) ? (res - (mod - a)) : (res + a);
        a = (a >= mod - a) ? (a - (mod - a)) : (a + a);
        b >>= 1;
    }
    return res;
#endif
}

/* Deterministic Miller-Rabin for 64-bit values (bases below are a proven set). */
static bool is_prime_u64(uint64_t n) {
    if (n < 2)
        return false;
    /* NOTE: do not name this small -- <windows.h> (rpcndr.h) defines the macro
       small as char, so uint64_t small[] turns into uint64_t char[]. */
    static const uint64_t mr_bases[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (size_t i = 0; i < sizeof(mr_bases) / sizeof(mr_bases[0]); ++i) {
        if (n % mr_bases[i] == 0)
            return n == mr_bases[i];
    }
    uint64_t d = n - 1;
    unsigned s = 0;
    while ((d & 1ull) == 0) {
        d >>= 1;
        ++s;
    }
    for (size_t i = 0; i < sizeof(mr_bases) / sizeof(mr_bases[0]); ++i) {
        uint64_t x = mr_bases[i] % n, r = 1;
        uint64_t e = d;
        while (e) { /* modular exponentiation mod n */
            if (e & 1ull)
                r = mul_mod_u64(r, x, n);
            x = mul_mod_u64(x, x, n);
            e >>= 1;
        }
        if (r == 1 || r == n - 1)
            continue;
        bool composite = true;
        for (unsigned k = 1; k < s; ++k) {
            r = mul_mod_u64(r, r, n);
            if (r == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite)
            return false;
    }
    return true;
}

static uint64_t highest_power(uint64_t p, uint64_t B1) {
    uint64_t pp = p;
    while (pp <= B1 / p)
        pp *= p;
    return pp;
}

static void mul_u64_into(mpz_t acc, uint64_t v) {
    /* mpz_mul_ui takes unsigned long (32-bit on Windows): split large factors. */
    if (v <= 0xFFFFFFFFull) {
        mpz_mul_ui(acc, acc, (unsigned long)v);
    } else {
        mpz_t t;
        mpz_init(t);
        mpz_set_ui(t, (unsigned long)(v >> 32));
        mpz_mul_2exp(t, t, 32);
        mpz_add_ui(t, t, (unsigned long)(v & 0xFFFFFFFFull));
        mpz_mul(acc, acc, t);
        mpz_clear(t);
    }
}

} /* namespace */

bool ecm_exp_semantic_check(const mpz_t s, uint64_t B1, std::string* why) {
    if (B1 < 3)
        return true;

    mpz_t m;
    mpz_init_set_ui(m, 1);

    /* (a) the first 32 primes <= B1 (or every prime <= B1 when B1 is small) */
    unsigned got = 0;
    for (uint64_t p = 2; p <= B1 && got < 32; ++p) {
        if (!is_prime_u64(p))
            continue;
        mul_u64_into(m, highest_power(p, B1));
        ++got;
    }
    if (!mpz_divisible_p(s, m)) {
        if (why)
            *why = "not divisible by the first primes <= B1";
        mpz_clear(m);
        return false;
    }

    /* (b) the 32 primes just below B1: this is the part that proves the payload matches THIS
       B1 (a cache built for a smaller B1 cannot be divisible by them). */
    mpz_set_ui(m, 1);
    got = 0;
    for (uint64_t p = (B1 & 1ull) ? B1 - 2 : B1 - 1; p >= 3 && got < 32; p -= 2) {
        if (!is_prime_u64(p))
            continue;
        mul_u64_into(m, p);
        ++got;
    }
    if (!mpz_divisible_p(s, m)) {
        if (why)
            *why = "not divisible by the primes just below B1";
        mpz_clear(m);
        return false;
    }
    mpz_clear(m);
    return true;
}

std::string ecm_exp_cache_path(const std::string& dir, uint64_t B1, uint64_t torsion) {
    char name[128];
    snprintf(name, sizeof name, "ecm_B1_%llu_t%llu_v%u.bin", (unsigned long long)B1,
             (unsigned long long)(torsion ? torsion : 1u), (unsigned)EXP_CACHE_VERSION);
    if (dir.empty())
        return std::string(name);
    if (dir[dir.size() - 1] == '/' || dir[dir.size() - 1] == '\\')
        return dir + name;
    return dir + "/" + name;
}

bool ecm_exp_cache_load(const std::string& path, mpz_t s, uint64_t B1, uint64_t torsion,
                        std::string* why) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        if (why)
            *why = "no cache file";
        return false;
    }
    ExpCacheHeader h;
    if (fread(&h, 1, sizeof h, f) != sizeof h) {
        fclose(f);
        if (why)
            *why = "header truncated";
        return false;
    }
    if (memcmp(h.magic, EXP_CACHE_MAGIC, sizeof h.magic) != 0) {
        fclose(f);
        if (why)
            *why = "bad magic";
        return false;
    }
    if (h.version != EXP_CACHE_VERSION || h.semantics != EXP_CACHE_SEMANTICS) {
        fclose(f);
        if (why)
            *why = "format/semantics version mismatch";
        return false;
    }
    if (h.B1 != B1 || h.torsion != (torsion ? torsion : 1u)) {
        fclose(f);
        if (why)
            *why = "cached parameters differ (B1/torsion)";
        return false;
    }
    if (h.nwords == 0 || h.nbits == 0) {
        fclose(f);
        if (why)
            *why = "empty payload";
        return false;
    }
    /* lcm(1..B1) has 1.4427*B1 bits; allow a small band, plus room for the torsion factor. */
    const double est = 1.4426950408889634 * (double)B1;
    if ((double)h.nbits < est * 0.99 || (double)h.nbits > est * 1.01 + 96.0) {
        fclose(f);
        if (why)
            *why = "bit length implausible for this B1";
        return false;
    }
    // Validate the advertised allocation against both the bit count and the
    // opened file, before trusting a possibly damaged cache header.
    const uint64_t words = h.nbits / 64 + (h.nbits % 64 != 0);
#ifdef _WIN32
    struct _stat64 info{};
    const bool sized = _fstat64(_fileno(f), &info) == 0;
#else
    struct stat info{};
    const bool sized = fstat(fileno(f), &info) == 0;
#endif
    if (h.nwords != words || h.nwords > (std::numeric_limits<size_t>::max)() / 8 || !sized ||
        info.st_size < 0 || uint64_t(info.st_size) < sizeof(h) ||
        h.nwords != (uint64_t(info.st_size) - sizeof(h)) / 8 ||
        (uint64_t(info.st_size) - sizeof(h)) % 8 != 0) {
        fclose(f);
        if (why)
            *why = "payload length does not match header/file size";
        return false;
    }
    std::vector<uint64_t> w((size_t)h.nwords);
    const size_t got = fread(&w[0], sizeof(uint64_t), (size_t)h.nwords, f);
    if (got != (size_t)h.nwords) {
        fclose(f);
        if (why)
            *why = "payload truncated";
        return false;
    }
    fclose(f);

    uint64_t hh = fnv1a64(&h, EXP_CACHE_HASHED_HEADER_BYTES, 1469598103934665603ull);
    hh = fnv1a64(&w[0], (size_t)h.nwords * sizeof(uint64_t), hh);
    if (hh != h.hash) {
        if (why)
            *why = "payload/header checksum mismatch";
        return false;
    }
    if (payload_csum(&w[0], (size_t)h.nwords) != h.csum) {
        if (why)
            *why = "payload additive checksum mismatch";
        return false;
    }

    mpz_import(s, (size_t)h.nwords, -1, sizeof(uint64_t), 0, 0, &w[0]);
    if ((uint64_t)mpz_sizeinbase(s, 2) != h.nbits) {
        if (why)
            *why = "bit length does not match the payload";
        return false;
    }
    if (!ecm_exp_semantic_check(s, B1, why))
        return false;
    return true;
}

static bool write_exp_cache_file(const std::string& path, const mpz_t s, uint32_t semantics,
                                 uint64_t header_b1, uint64_t header_torsion, std::string* why) {
    if (mpz_sgn(s) <= 0) {
        if (why)
            *why = "cannot export non-positive value";
        return false;
    }
    const uint64_t nbits = (uint64_t)mpz_sizeinbase(s, 2);
    const uint64_t count_u64 = (nbits + 63ull) / 64ull;
    if (count_u64 == 0) {
        if (why)
            *why = "cannot export empty value";
        return false;
    }

    const uint64_t* limbs_ro = nullptr;
    uint64_t* exported = nullptr;
    size_t count = 0;
#if defined(GMP_NUMB_BITS) && defined(GMP_NAIL_BITS) && (GMP_NUMB_BITS == 64) && (GMP_NAIL_BITS == 0)
    static_assert(sizeof(mp_limb_t) == sizeof(uint64_t), "expected 64-bit GMP limb");
    count = mpz_size(s);
    limbs_ro = reinterpret_cast<const uint64_t*>(mpz_limbs_read(s));
#else
    exported = (uint64_t*)mpz_export(nullptr, &count, -1, sizeof(uint64_t), 0, 0, s);
    limbs_ro = exported;
#endif
    if (!limbs_ro || count == 0) {
        if (exported)
            free(exported);
        if (why)
            *why = "cannot export the value";
        return false;
    }

    ExpCacheHeader h;
    memset(&h, 0, sizeof h);
    memcpy(h.magic, EXP_CACHE_MAGIC, sizeof h.magic);
    h.version = EXP_CACHE_VERSION;
    h.semantics = semantics;
    h.B1 = header_b1;
    h.torsion = header_torsion;
    h.nbits = nbits;
    h.nwords = (uint64_t)count;
    h.hash = fnv1a64(&h, EXP_CACHE_HASHED_HEADER_BYTES, 1469598103934665603ull);
    h.hash = fnv1a64(limbs_ro, count * sizeof(uint64_t), h.hash);
    h.csum = payload_csum(limbs_ro, count);

    // Writers must not truncate or rename one another's temporary files, even
    // when another executable version is using the same cache directory.
#ifdef _WIN32
    const auto process = GetCurrentProcessId();
#else
    const auto process = getpid();
#endif
    const std::string tmp =
        path + ".tmp." + std::to_string(process) + "." + std::to_string(next_temp.fetch_add(1));
    ensure_parent_dir(path);
    FILE* f = fopen(tmp.c_str(), "wb");
    if (!f) {
        if (exported)
            free(exported);
        if (why)
            *why = "cannot open the cache file for writing";
        return false;
    }
    bool ok = fwrite(&h, 1, sizeof h, f) == sizeof h;
    const size_t chunk_words = 1u << 19; // 4 MiB chunks
    for (size_t off = 0; ok && off < count; off += chunk_words) {
        const size_t n = (std::min)(chunk_words, count - off);
        if (fwrite(limbs_ro + off, sizeof(uint64_t), n, f) != n)
            ok = false;
    }
    ok = fclose(f) == 0 && ok;
    if (exported)
        free(exported);
    if (!ok) {
        remove(tmp.c_str());
        if (why)
            *why = "write failed";
        return false;
    }
    /* Atomic replace: rename() overwrites on POSIX; on Windows use MoveFileEx. */
#ifdef _WIN32
    if (!MoveFileExA(tmp.c_str(), path.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        remove(tmp.c_str());
        if (why)
            *why = "cannot rename the cache file into place";
        return false;
    }
#else
    if (rename(tmp.c_str(), path.c_str()) != 0) {
        remove(tmp.c_str());
        if (why)
            *why = "cannot rename the cache file into place";
        return false;
    }
#endif
    return true;
}

bool ecm_exp_cache_save(const std::string& path, const mpz_t s, uint64_t B1, uint64_t torsion,
                        std::string* why) {
    return write_exp_cache_file(path, s, EXP_CACHE_SEMANTICS, B1, torsion ? torsion : 1u, why);
}

namespace {

template <class Load, class Build, class Save>
bool build_shared_exponent(mpz_t s, const ExponentJobKey& key, const std::string& path,
                           const EcmExponentProgress& progress, const EcmExponentCancel& cancel,
                           std::string* detail, Load&& load, Build&& build, Save&& save) {
    char buf[256];
    const Clock::time_point t0 = Clock::now();
    bool builder = false;
    auto job = acquire_exponent_job(key, builder);

    if (!builder) {
        uint64_t seen_done = 0, seen_total = 0;
        bool reported = false;
        for (;;) {
            if (cancel && cancel()) {
                if (detail)
                    *detail = "cancelled";
                return false;
            }
            uint64_t done = 0, total = 0;
            bool complete = false;
            bool ok = false;
            {
                std::unique_lock<std::mutex> lock(job->mutex);
                if (!job->complete)
                    job->changed.wait_for(lock, std::chrono::milliseconds(100),
                                          [&] { return job->complete; });
                done = job->done;
                total = job->total;
                complete = job->complete;
                ok = job->ok;
            }
            if (total && (!reported || done != seen_done || total != seen_total)) {
                seen_done = done;
                seen_total = total;
                reported = true;
                if (progress)
                    progress(done, total);
            }
            if (!complete)
                continue;
            if (!ok) {
                if (detail)
                    *detail = job->error.empty() ? "build failed" : job->error;
                return false;
            }
            mpz_set(s, job->value->value);
            if (detail) {
                snprintf(buf, sizeof buf, "shared in-process %s (%.2f s)",
                         path.empty() ? "build" : "exponent", secs_since(t0));
                *detail = buf;
            }
            return true;
        }
    }

    std::shared_ptr<ExponentValue> value;
    std::string error;
    std::string rejected;
    std::exception_ptr failure;
    bool ok = false;
    bool cache_hit = false;
    bool saved = true;
    try {
        value = std::make_shared<ExponentValue>();
        if (!path.empty() && load(path, value->value, &rejected)) {
            ok = true;
            cache_hit = true;
        } else {
            const auto update = [&](uint64_t done, uint64_t total) {
                set_job_progress(job, done, total);
                if (progress)
                    progress(done, total);
            };
            ok = build(value->value, update, &error);
            if (ok && cancel && cancel()) {
                ok = false;
                error = "cancelled";
            }
            if (ok && !path.empty()) {
                std::string why;
                saved = save(path, value->value, &why);
            }
        }
    } catch (...) {
        ok = false;
        error = "build failed";
        failure = std::current_exception();
    }

    const double secs = secs_since(t0);
    if (!ok) {
        if (error.empty())
            error = "build failed";
        finish_job(job, false, nullptr, error);
        if (detail)
            *detail = error;
        if (failure)
            std::rethrow_exception(failure);
        return false;
    }
    finish_job(job, true, value, {});
    mpz_set(s, value->value);
    if (detail) {
        if (cache_hit) {
            const size_t sep = path.find_last_of("/\\");
            const char* name = (sep == std::string::npos) ? path.c_str() : path.c_str() + sep + 1;
            snprintf(buf, sizeof buf, "cache hit (%.2f s, %s)", secs, name);
            *detail = buf;
        } else if (path.empty()) {
            snprintf(buf, sizeof buf, "built in %.2f s (cache off)", secs);
            *detail = buf;
        } else {
            snprintf(buf, sizeof buf, "built in %.2f s (cache %s; previous entry rejected: %s)",
                     secs, saved ? "written" : "write failed", rejected.c_str());
            *detail = buf;
        }
    }
    return true;
}

} /* namespace */

bool ecm_build_lcm_exponent_cached(mpz_t s, uint64_t B1, uint64_t torsion,
                                   const std::string& cache_dir, std::string* detail,
                                   const EcmExponentProgress& progress,
                                   const EcmExponentCancel& cancel,
                                   unsigned threads) {
    const std::string path = (cache_dir.empty() || B1 < ECM_EXP_CACHE_MIN_B1)
                                 ? std::string()
                                 : ecm_exp_cache_path(cache_dir, B1, torsion);
    const uint64_t normalized_torsion = torsion ? torsion : 1u;
    const ExponentJobKey key{0, 0, B1, normalized_torsion, path};
    return build_shared_exponent(
        s, key, path, progress, cancel, detail,
        [&](const std::string& file, mpz_t value, std::string* why) {
            return ecm_exp_cache_load(file, value, B1, torsion, why);
        },
        [&](mpz_t value, const EcmExponentProgress& report, std::string* err) {
            return ecm_build_lcm_exponent(value, B1, torsion, report, cancel, threads, err);
        },
        [&](const std::string& file, const mpz_t value, std::string* werr) {
            return ecm_exp_cache_save(file, value, B1, torsion, werr);
        });
}

bool ecm_exp_extension_semantic_check(const mpz_t s, uint64_t old_b1, uint64_t new_b1,
                                      std::string* why) {
    if (old_b1 < 2 || old_b1 > new_b1) {
        if (why)
            *why = "invalid extension interval";
        return false;
    }
    if (old_b1 == new_b1)
        return mpz_cmp_ui(s, 1) == 0;

    mpz_t m;
    mpz_init_set_ui(m, 1);

    /* (a) First up to 16 primes in (old_b1, new_b1]. */
    unsigned got = 0;
    uint64_t p = old_b1 + 1;
    if (p == 2 && p <= new_b1) {
        mul_u64_into(m, highest_power(2, new_b1) / highest_power(2, old_b1));
        ++got;
        p = 3;
    } else if ((p & 1ull) == 0) {
        ++p;
    }
    for (; p <= new_b1 && got < 16; p += 2) {
        if (!is_prime_u64(p))
            continue;
        mul_u64_into(m, p);
        ++got;
    }
    if (!mpz_divisible_p(s, m)) {
        if (why)
            *why = "not divisible by the first primes in (old_b1, new_b1]";
        mpz_clear(m);
        return false;
    }

    /* (b) Last up to 16 primes in (old_b1, new_b1]. */
    mpz_set_ui(m, 1);
    got = 0;
    uint64_t q = (new_b1 & 1ull) ? new_b1 : new_b1 - 1;
    for (; q > old_b1 && got < 16; q = (q >= 2 ? q - 2 : 0)) {
        if (!is_prime_u64(q))
            continue;
        mul_u64_into(m, q);
        ++got;
        if (q < 2)
            break;
    }
    if (!mpz_divisible_p(s, m)) {
        if (why)
            *why = "not divisible by the primes just below new_b1";
        mpz_clear(m);
        return false;
    }

    /* (c) Newly crossed prime powers for small primes <= old_b1. */
    mpz_set_ui(m, 1);
    static const uint64_t small_primes[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31};
    for (uint64_t sp : small_primes) {
        if (sp > old_b1)
            break;
        const uint64_t extra = highest_power(sp, new_b1) / highest_power(sp, old_b1);
        if (extra > 1)
            mul_u64_into(m, extra);
    }
    if (!mpz_divisible_p(s, m)) {
        if (why)
            *why = "not divisible by newly crossed prime powers";
        mpz_clear(m);
        return false;
    }

    mpz_clear(m);
    return true;
}

std::string ecm_exp_extension_cache_path(const std::string& dir, uint64_t old_b1, uint64_t new_b1) {
    char name[160];
    snprintf(name, sizeof name, "ecm_B1_%llu_to_%llu_v%u.bin", (unsigned long long)old_b1,
             (unsigned long long)new_b1, (unsigned)EXP_CACHE_VERSION);
    if (dir.empty())
        return std::string(name);
    if (dir[dir.size() - 1] == '/' || dir[dir.size() - 1] == '\\')
        return dir + name;
    return dir + "/" + name;
}

bool ecm_exp_extension_cache_load(const std::string& path, mpz_t s, uint64_t old_b1,
                                  uint64_t new_b1, std::string* why) {
    if (old_b1 < 2 || old_b1 >= new_b1) {
        if (why)
            *why = "invalid extension interval";
        return false;
    }
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) {
        if (why)
            *why = "no cache file";
        return false;
    }
    ExpCacheHeader h;
    if (fread(&h, 1, sizeof h, f) != sizeof h) {
        fclose(f);
        if (why)
            *why = "header truncated";
        return false;
    }
    if (memcmp(h.magic, EXP_CACHE_MAGIC, sizeof h.magic) != 0) {
        fclose(f);
        if (why)
            *why = "bad magic";
        return false;
    }
    if (h.version != EXP_CACHE_VERSION || h.semantics != EXP_CACHE_SEMANTICS_EXTENSION) {
        fclose(f);
        if (why)
            *why = "format/semantics version mismatch";
        return false;
    }
    if (h.B1 != new_b1 || h.torsion != old_b1) {
        fclose(f);
        if (why)
            *why = "cached parameters differ (old_b1/new_b1)";
        return false;
    }
    if (h.nwords == 0 || h.nbits == 0) {
        fclose(f);
        if (why)
            *why = "empty payload";
        return false;
    }
    const uint64_t span = new_b1 - old_b1;
    if (span >= 1000000ull) {
        const double est = 1.4426950408889634 * (double)span;
        if ((double)h.nbits < est * 0.95 || (double)h.nbits > est * 1.05 + 256.0) {
            fclose(f);
            if (why)
                *why = "bit length implausible for this B1 interval";
            return false;
        }
    }
    const uint64_t words = h.nbits / 64 + (h.nbits % 64 != 0);
#ifdef _WIN32
    struct _stat64 info{};
    const bool sized = _fstat64(_fileno(f), &info) == 0;
#else
    struct stat info{};
    const bool sized = fstat(fileno(f), &info) == 0;
#endif
    if (h.nwords != words || h.nwords > (std::numeric_limits<size_t>::max)() / 8 || !sized ||
        info.st_size < 0 || uint64_t(info.st_size) < sizeof(h) ||
        h.nwords != (uint64_t(info.st_size) - sizeof(h)) / 8 ||
        (uint64_t(info.st_size) - sizeof(h)) % 8 != 0) {
        fclose(f);
        if (why)
            *why = "payload length does not match header/file size";
        return false;
    }
    std::vector<uint64_t> w((size_t)h.nwords);
    const size_t got = fread(&w[0], sizeof(uint64_t), (size_t)h.nwords, f);
    if (got != (size_t)h.nwords) {
        fclose(f);
        if (why)
            *why = "payload truncated";
        return false;
    }
    fclose(f);

    uint64_t hh = fnv1a64(&h, EXP_CACHE_HASHED_HEADER_BYTES, 1469598103934665603ull);
    hh = fnv1a64(&w[0], (size_t)h.nwords * sizeof(uint64_t), hh);
    if (hh != h.hash) {
        if (why)
            *why = "payload/header checksum mismatch";
        return false;
    }
    if (payload_csum(&w[0], (size_t)h.nwords) != h.csum) {
        if (why)
            *why = "payload additive checksum mismatch";
        return false;
    }

    mpz_import(s, (size_t)h.nwords, -1, sizeof(uint64_t), 0, 0, &w[0]);
    if ((uint64_t)mpz_sizeinbase(s, 2) != h.nbits) {
        if (why)
            *why = "bit length does not match the payload";
        return false;
    }
    if (!ecm_exp_extension_semantic_check(s, old_b1, new_b1, why))
        return false;
    return true;
}

bool ecm_exp_extension_cache_save(const std::string& path, const mpz_t s, uint64_t old_b1,
                                  uint64_t new_b1, std::string* why) {
    return write_exp_cache_file(path, s, EXP_CACHE_SEMANTICS_EXTENSION, new_b1, old_b1, why);
}

bool ecm_build_lcm_extension_cached(mpz_t s, uint64_t old_b1, uint64_t new_b1,
                                    const std::string& cache_dir, std::string* detail,
                                    const EcmExponentProgress& progress,
                                    const EcmExponentCancel& cancel,
                                    unsigned threads) {
    const uint64_t span = (new_b1 >= old_b1) ? (new_b1 - old_b1) : 0;
    const std::string path = (cache_dir.empty() || span < ECM_EXP_CACHE_MIN_B1)
                                 ? std::string()
                                 : ecm_exp_extension_cache_path(cache_dir, old_b1, new_b1);
    const ExponentJobKey key{1, old_b1, new_b1, 1, path};
    return build_shared_exponent(
        s, key, path, progress, cancel, detail,
        [&](const std::string& file, mpz_t value, std::string* why) {
            return ecm_exp_extension_cache_load(file, value, old_b1, new_b1, why);
        },
        [&](mpz_t value, const EcmExponentProgress& report, std::string* err) {
            return ecm_build_lcm_extension(value, old_b1, new_b1, report, cancel, threads, err);
        },
        [&](const std::string& file, const mpz_t value, std::string* werr) {
            return ecm_exp_extension_cache_save(file, value, old_b1, new_b1, werr);
        });
}

namespace {

static uint64_t mul_add_u64(uint64_t word, uint64_t mult, uint64_t carry, uint64_t& next_carry) {
#if defined(__SIZEOF_INT128__)
    const unsigned __int128 t = (unsigned __int128)word * mult + carry;
    next_carry = (uint64_t)(t >> 64);
    return (uint64_t)t;
#elif defined(_MSC_VER) && defined(_M_X64)
    uint64_t hi = 0;
    uint64_t lo = _umul128(word, mult, &hi);
    lo += carry;
    if (lo < carry)
        ++hi;
    next_carry = hi;
    return lo;
#else
    const uint64_t a0 = word & 0xFFFFFFFFull, a1 = word >> 32;
    const uint64_t b0 = mult & 0xFFFFFFFFull, b1 = mult >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFull) + (p10 & 0xFFFFFFFFull);
    uint64_t lo = (p00 & 0xFFFFFFFFull) | (mid << 32);
    uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    lo += carry;
    if (lo < carry)
        ++hi;
    next_carry = hi;
    return lo;
#endif
}

static bool seek_file_u64(FILE* f, uint64_t offset) {
#ifdef _WIN32
    return _fseeki64(f, static_cast<__int64>(offset), SEEK_SET) == 0;
#else
    return fseeko(f, static_cast<off_t>(offset), SEEK_SET) == 0;
#endif
}

static bool open_streamed_impl(EcmStreamedExponent& out, const std::string& file,
                               uint32_t expected_semantics, uint64_t expected_b1,
                               uint64_t expected_torsion, uint64_t mult, size_t window_bytes,
                               std::string* why) {
    if (mult == 0) {
        if (why)
            *why = "invalid zero multiplier";
        return false;
    }
    FILE* f = fopen(file.c_str(), "rb");
    if (!f) {
        if (why)
            *why = "no cache file";
        return false;
    }
    ExpCacheHeader h;
    if (fread(&h, 1, sizeof h, f) != sizeof h) {
        fclose(f);
        if (why)
            *why = "header truncated";
        return false;
    }
    if (memcmp(h.magic, EXP_CACHE_MAGIC, sizeof h.magic) != 0 || h.version != EXP_CACHE_VERSION ||
        h.semantics != expected_semantics || h.B1 != expected_b1 || h.torsion != expected_torsion ||
        h.nwords == 0 || h.nbits == 0) {
        fclose(f);
        if (why)
            *why = "header mismatch";
        return false;
    }
    const uint64_t words = h.nbits / 64 + (h.nbits % 64 != 0);
#ifdef _WIN32
    struct _stat64 info{};
    const bool sized = _fstat64(_fileno(f), &info) == 0;
#else
    struct stat info{};
    const bool sized = fstat(fileno(f), &info) == 0;
#endif
    if (h.nwords != words || !sized || info.st_size < 0 || uint64_t(info.st_size) < sizeof(h) ||
        h.nwords != (uint64_t(info.st_size) - sizeof(h)) / 8 ||
        (uint64_t(info.st_size) - sizeof(h)) % 8 != 0) {
        fclose(f);
        if (why)
            *why = "payload length mismatch";
        return false;
    }

    const uint64_t stride_words = (std::max<uint64_t>)(1024ull, uint64_t(window_bytes) / sizeof(uint64_t));
    const size_t num_windows = size_t((h.nwords + stride_words - 1ull) / stride_words);
    std::vector<uint64_t> carries(num_windows, 0);

    uint64_t hh = fnv1a64(&h, EXP_CACHE_HASHED_HEADER_BYTES, 1469598103934665603ull);
    uint64_t csum = 0;
    uint64_t carry = 0;
    uint64_t last_nonzero_word_idx = 0;
    uint64_t last_nonzero_word_val = 0;

    const size_t buf_words = 1u << 19; // 4 MiB streaming buffer
    std::vector<uint64_t> buf(buf_words);
    uint64_t word_idx = 0;
    while (word_idx < h.nwords) {
        const size_t want = size_t((std::min<uint64_t>)(buf_words, h.nwords - word_idx));
        if (fread(buf.data(), sizeof(uint64_t), want, f) != want) {
            fclose(f);
            if (why)
                *why = "payload truncated";
            return false;
        }
        hh = fnv1a64(buf.data(), want * sizeof(uint64_t), hh);
        for (size_t i = 0; i < want; ++i, ++word_idx) {
            const uint64_t w = buf[i];
            csum += w;
            if ((word_idx % stride_words) == 0)
                carries[size_t(word_idx / stride_words)] = carry;
            const uint64_t prod = (mult == 1) ? w : mul_add_u64(w, mult, carry, carry);
            if (prod) {
                last_nonzero_word_idx = word_idx;
                last_nonzero_word_val = prod;
            }
        }
    }
    fclose(f);

    if (hh != h.hash || csum != h.csum) {
        if (why)
            *why = "streaming checksum mismatch";
        return false;
    }

    uint64_t top_idx = last_nonzero_word_idx;
    uint64_t top_val = last_nonzero_word_val;
    if (carry) {
        top_idx = h.nwords;
        top_val = carry;
    }
    if (!top_val) {
        if (why)
            *why = "zero scaled exponent";
        return false;
    }
    out.path = file;
    out.payload_offset = sizeof(ExpCacheHeader);
    out.nwords = h.nwords;
    out.multiplier = mult;
    out.stride_words = stride_words;
    out.top_carry = carry;
    out.total_bits = top_idx * 64ull + bitlen_u64(top_val);
    out.window_carries = std::move(carries);
    return true;
}

} /* namespace */

bool EcmStreamedExponent::open_base(const std::string& file, uint64_t B1, uint64_t torsion,
                                    uint64_t mult, size_t window_bytes, std::string* why) {
    return open_streamed_impl(*this, file, EXP_CACHE_SEMANTICS, B1, torsion ? torsion : 1u, mult,
                              window_bytes, why);
}

bool EcmStreamedExponent::open_extension(const std::string& file, uint64_t old_b1, uint64_t new_b1,
                                         size_t window_bytes, std::string* why) {
    return open_streamed_impl(*this, file, EXP_CACHE_SEMANTICS_EXTENSION, new_b1, old_b1, 1,
                              window_bytes, why);
}

bool EcmStreamedExponent::extract_msb_window(uint64_t global_k, uint64_t count_bits,
                                             std::vector<uint32_t>& out_words,
                                             std::string* why) const {
    if (global_k < 1 || global_k >= total_bits || count_bits == 0 ||
        global_k + count_bits > total_bits) {
        if (why)
            *why = "window bit range out of bounds";
        return false;
    }
    const uint64_t high_bit = total_bits - global_k;
    const uint64_t low_bit = high_bit - count_bits;
    const uint64_t w_lo = low_bit / 64ull;
    const uint64_t w_hi = (high_bit + 63ull) / 64ull; // exclusive, may be nwords + 1
    const uint64_t win_idx = w_lo / stride_words;
    const uint64_t start_word = win_idx * stride_words;
    const uint64_t disk_end = (std::min)(w_hi, nwords);
    const uint64_t disk_count = disk_end > start_word ? (disk_end - start_word) : 0;

    std::vector<uint64_t> prod(size_t(w_hi - start_word), 0);
    if (disk_count > 0) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) {
            if (why)
                *why = "cannot reopen exponent cache file";
            return false;
        }
        if (!seek_file_u64(f, payload_offset + start_word * sizeof(uint64_t)) ||
            fread(prod.data(), sizeof(uint64_t), size_t(disk_count), f) != size_t(disk_count)) {
            fclose(f);
            if (why)
                *why = "failed to read exponent window";
            return false;
        }
        fclose(f);
    }

    uint64_t carry = window_carries[size_t(win_idx)];
    if (multiplier != 1) {
        for (uint64_t i = 0; i < disk_count; ++i)
            prod[size_t(i)] = mul_add_u64(prod[size_t(i)], multiplier, carry, carry);
        if (w_hi > nwords)
            prod[size_t(nwords - start_word)] = top_carry;
    }

    const uint64_t out_total_bits = count_bits + 1ull; // +1 synthetic leading 1 bit
    const size_t out_u32 = size_t((out_total_bits + 31ull) / 32ull);
    out_words.assign(out_u32, 0u);

    const unsigned bit_shift = unsigned(low_bit % 64ull);
    const uint64_t num_data_u64 = (count_bits + 63ull) / 64ull;
    const size_t base_off = size_t(w_lo - start_word);
    for (uint64_t j = 0; j < num_data_u64; ++j) {
        uint64_t val = prod[base_off + size_t(j)] >> bit_shift;
        if (bit_shift && (base_off + size_t(j) + 1) < prod.size())
            val |= prod[base_off + size_t(j) + 1] << (64u - bit_shift);
        // Mask bits above count_bits on the final word
        const uint64_t word_bit_start = j * 64ull;
        if (word_bit_start + 64ull > count_bits) {
            const unsigned keep = unsigned(count_bits - word_bit_start);
            if (keep < 64u)
                val &= (1ull << keep) - 1ull;
        }
        const size_t u32_idx = size_t(j * 2ull);
        if (u32_idx < out_words.size())
            out_words[u32_idx] = uint32_t(val & 0xFFFFFFFFull);
        if (u32_idx + 1 < out_words.size())
            out_words[u32_idx + 1] = uint32_t(val >> 32);
    }

    // Prepend synthetic leading 1 bit at index `count_bits` so replay() consumes exactly
    // [0..count_bits-1] in MSB-first order while keeping Base = 3 fast path intact.
    out_words[size_t(count_bits / 32ull)] |= (1u << unsigned(count_bits % 32ull));
    while (!out_words.empty() && out_words.back() == 0)
        out_words.pop_back();
    return !out_words.empty();
}
