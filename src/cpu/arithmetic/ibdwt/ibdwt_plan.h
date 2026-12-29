#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <gmp.h>
#include <new>
#include <optional>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace ecm_cpu::ibdwt {

constexpr uint32_t kMinExponent = 13;
constexpr uint32_t kMaxExponent = 65536;
constexpr size_t kMaxDwtLen = 262144;
constexpr size_t kCacheLineAlign = 64;

enum class SimdIsa : uint8_t {
    None = 0,
    Avx2 = 1,
    Avx512 = 2,
};

struct SimdDwtShape {
    size_t n = 0;      // Total real DWT words: N = 2 * half
    size_t half = 0;   // Complex length: half = odd_m * pow2_m
    size_t odd_m = 0;  // 1, 3, 5, 7, or 9
    size_t pow2_m = 0; // Power of 2 >= 4
};

// 64-byte aligned RAII buffer for SIMD arenas and precomputed tables.
template <typename T>
class AlignedBuffer {
public:
    AlignedBuffer() = default;
    explicit AlignedBuffer(size_t count) { allocate(count); }
    ~AlignedBuffer() { reset(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            reset();
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    bool allocate(size_t count) {
        reset();
        if (count == 0) return true;
        if (count > SIZE_MAX / sizeof(T)) return false;
        const size_t align = alignof(T) > kCacheLineAlign ? alignof(T) : kCacheLineAlign;
        size_t bytes = count * sizeof(T);
        // Round up to alignment multiple for POSIX aligned_alloc compatibility.
        const size_t rem = bytes % align;
        if (rem != 0) {
            if (bytes > SIZE_MAX - (align - rem)) return false;
            bytes += align - rem;
        }
        void* p = nullptr;
#ifdef _WIN32
        p = _aligned_malloc(bytes, align);
#else
        if (posix_memalign(&p, align, bytes) != 0) p = nullptr;
#endif
        if (!p) return false;
        std::memset(p, 0, bytes);
        data_ = static_cast<T*>(p);
        size_ = count;
        return true;
    }

    void reset() noexcept {
        if (data_) {
#ifdef _WIN32
            _aligned_free(data_);
#else
            std::free(data_);
#endif
            data_ = nullptr;
            size_ = 0;
        }
    }

    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }

    T& operator[](size_t i) noexcept { return data_[i]; }
    const T& operator[](size_t i) const noexcept { return data_[i]; }

private:
    T* data_ = nullptr;
    size_t size_ = 0;
};

struct DoublePair {
    double first = 0.0;
    double second = 0.0;
};

struct NormTap {
    double sc0 = 0.0;
    double sc1 = 0.0;
    double inv0 = 0.0;
    double neg0 = 0.0;
    double inv1 = 0.0;
    double neg1 = 0.0;
};

using Radix4Twiddle = std::array<DoublePair, 3>;

struct DwtScalarPlan {
    uint32_t p = 0;
    SimdDwtShape shape{};
    size_t base_w = 0;
    double b0 = 0.0;
    double b1 = 0.0;
    std::vector<uint8_t> widths_flag;          // len = n (0 -> base_w, 1 -> base_w + 1)
    std::vector<DoublePair> weights_col;       // len = half
    std::vector<uint32_t> col_input_idx;       // len = half (when odd_m > 1)
    std::vector<uint32_t> col_inv_odd_idx;     // len = pow2_m (col = (t * inv(odd_m)) % pow2_m, odd_m > 1)
    std::vector<double> norm_scales;           // len = n (4-band when odd_m=1, odd_m-band when odd_m>1)
    std::vector<double> norm_scales_x2;        // len = n (4-band when odd_m=1, odd_m-band when odd_m>1)
    std::vector<DoublePair> norm_inv_neg;      // len = n (interleaved: inv_base, neg_base)
    std::vector<NormTap> norm_taps;            // len = half (packed sc0,sc1,inv0,neg0,inv1,neg1)
    std::vector<NormTap> norm_taps_x2;         // len = half (packed 2x scale variant)
    std::array<std::pair<uint8_t, uint8_t>, 9> bnd_wide_flag{};
    size_t mid_idx = 0;
    std::vector<std::pair<uint32_t, uint32_t>> bin_idx; // len = half/2 - 1 (lo_idx, hi_idx)
    std::vector<DoublePair> bin_tws;                    // len = half/2 - 1 (-cos, -sin)
    std::array<Radix4Twiddle, 8> tw_r4_32{};
    std::vector<std::vector<Radix4Twiddle>> tw_r4_stages;

    static DwtScalarPlan build(uint32_t exponent, SimdDwtShape shape);
};

// Select the smallest eligible smooth DWT shape (ODD_M in {1, 3, 5, 7, 9}) for M_p = 2^p - 1,
// optionally advancing `larger_fft_steps` slots along the ladder for roundoff recovery.
std::optional<SimdDwtShape> select_dwt_shape(uint32_t p, float safety_margin = 0.0f,
                                             size_t larger_fft_steps = 0);

// Return the supported [min_exp, max_exp] range for a given FFT length on the DWT ladder.
std::pair<uint32_t, uint32_t> dwt_shape_exp_range(size_t fft_len, float safety_margin = 0.0f);

// Estimate worker-side memory footprint in bytes for Edwards Stage 1 batching.
uint64_t estimate_edwards_worker_bytes(uint32_t p, int window, uint32_t lanes,
                                       float safety_margin = 0.0f, size_t larger_fft_steps = 0);

// Convert an mpz integer modulo M_p = 2^p - 1 into n balanced signed word digits
// in [-base/2, base/2], storing them into `out_digits` (length = plan.shape.n).
void import_balanced_digits(const DwtScalarPlan& plan, mpz_srcptr value, mpz_srcptr ring_mod,
                            int64_t* out_digits);

// Reconstruct an mpz integer modulo M_p = 2^p - 1 from n balanced signed word digits.
void export_balanced_digits(const DwtScalarPlan& plan, const int64_t* digits, mpz_srcptr ring_mod,
                            mpz_ptr out);

// Build M_p = 2^p - 1 into `out`.
void make_mersenne_modulus(uint32_t p, mpz_ptr out);

} // namespace ecm_cpu::ibdwt
