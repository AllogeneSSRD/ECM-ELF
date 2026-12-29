#pragma once

#include "eds_types.h"

#include <gmp.h>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace stage2_type20 { class BabyProducts; }

namespace ecm_cuda_eds {

// Host-side orchestration context for CUDA EDS-BGS primitives (Phase M1+).
// Designed for single-curve high occupancy while keeping the `curves` dimension
// ready for future small-width multi-curve batching.
class GpuEdsContext {
public:
    GpuEdsContext();
    ~GpuEdsContext();

    GpuEdsContext(const GpuEdsContext&) = delete;
    GpuEdsContext& operator=(const GpuEdsContext&) = delete;

    // Initialize for target modulus N, optional Mersenne carrier exponent p
    // (0 for ordinary modulus N; >0 requires N | 2^p - 1 and p <= 16384),
    // and curve batch count (default 1).
    bool init(mpz_srcptr target_n, unsigned carrier_exponent = 0, uint64_t curves = 1);
    void release();

    // Upload Weierstrass points (x[c], y[c], a[c]) (canonical mod N) and compute
    // b, psi_2..psi_5, 1/(2y). Returns 0 on success, 1 if non-unit found (factor set),
    // -1 on error.
    int setup_curves(const mpz_t* x, const mpz_t* y, const mpz_t* a, mpz_ptr factor_out = nullptr);

    // Compute OUT[c * nk + j] = psi_{ks[j]} on the GPU (device buffer, Montgomery form).
    void compute_psi(const std::vector<int64_t>& ks, EdsOpd out);

    // Compute progression s(j) = psi_{e + j*step} for j in [0, len) into d_out
    // (stride out_sc per curve) and optionally 1/s(j) into d_inv (stride inv_sc).
    // If d_precomputed_st != nullptr (for ch <= 96), uses those 4*ch starting values directly
    // without calling compute_psi.
    // Returns 0 on success, 1 if non-unit found (factor_out set), -1 on invalid range.
    int compute_prog(unsigned long long* d_out, uint64_t out_sc,
                     unsigned long long* d_inv, uint64_t inv_sc,
                     int64_t e, int64_t step, size_t len, mpz_ptr factor_out = nullptr,
                     const unsigned long long* d_precomputed_st = nullptr);

    // Helper for pre-batching psi_single starts across multiple progressions:
    // returns number of chains `ch` (and sets `lc`), and if ch <= 96 appends 4*ch indices to `ks`.
    // Returns 0 if len <= 4 or ch > 96 (caller should let compute_prog handle it normally).
    uint64_t plan_direct_prog_starts(int64_t e, int64_t step, size_t len,
                                     std::vector<int64_t>& ks) const;

    // Batch-generate fine-chain starting points for same-length progressions (curves == 1)
    // via a single batched coarse-progression recurrence + single batch_invert.
    int compute_batched_coarse_starts(unsigned long long* d_out_st,
                                      const std::vector<int64_t>& e_starts,
                                      int64_t step, size_t len, uint64_t& out_ch,
                                      mpz_ptr factor_out = nullptr);

    // Compute R_k table: d_IF[c * nmax + k] = 1 / prod_{d=1..k} psi_{d*D} (IF[0] = 1).
    int compute_IF(unsigned long long* d_IF, int64_t D, size_t nmax, mpz_ptr factor_out = nullptr);

    // In-place batched inversion over `count` contiguous elements in d_vals.
    // Returns 0 on success, 1 if non-unit found mod target_N (factor_out set), -1 on error.
    int batch_invert(unsigned long long* d_vals, uint64_t count, mpz_ptr factor_out = nullptr);

    // In-place parallel prefix product along each curve: v[c, i] = prod_{0..i} v[c, j].
    void prefix_product(EdsOpd v, uint64_t len);

    // Product of `len` elements per curve into d_out (stride 1 per curve).
    void product_vec(unsigned long long* d_out, EdsOpd v, uint64_t len);

    // Host/device conversion helpers (canonical mod N <-> Montgomery mod M).
    void upload_mpz(unsigned long long* d_dst, const mpz_t* h_src, size_t count) const;
    void download_mpz(mpz_t* h_dst, const unsigned long long* d_src, size_t count,
                      bool reduce_to_target = true) const;

    unsigned long long* alloc_elements(uint64_t count) const;
    void free_elements(unsigned long long* ptr) const;

    struct ProfileStats {
        double psi_ms = 0.0;
        double rec_ms = 0.0;
        double inv_ms = 0.0;
        double vop_ms = 0.0;
        uint64_t psi_calls = 0;
        uint64_t rec_calls = 0;
        uint64_t inv_calls = 0;
    };
    void set_profiling(bool enable) { profiling_ = enable; }
    const ProfileStats& profile() const { return prof_; }

    int nw() const { return mod_dev_.nw; }
    int cap() const { return cap_; }
    uint64_t curves() const { return curves_; }
    unsigned carrier_exponent() const { return carrier_exponent_; }
    const EdsModulusDev& mod_dev() const { return mod_dev_; }
    const unsigned long long* d_cv() const { return d_cv_; }
    const unsigned long long* d_raw_one() const { return d_raw_one_; }
    mpz_srcptr target_n() const { return target_n_; }
    mpz_srcptr arith_m() const { return arith_m_; }
    mpz_srcptr mont_rinv_m() const { return mont_rinv_m_; }

private:
    struct CoefEntry {
        unsigned long long* d_A = nullptr;
        unsigned long long* d_B = nullptr;
    };

    int get_coef(int64_t step, const unsigned long long** out_A,
                 const unsigned long long** out_B, mpz_ptr factor_out);
    void clear_coef_cache();

    void mpz_to_mont_limbs(unsigned long long* dst, mpz_srcptr v) const;
    void mont_limbs_to_mpz(mpz_ptr dst, const unsigned long long* src,
                           bool reduce_to_target) const;

    mpz_t target_n_;
    mpz_t arith_m_;
    mpz_t mont_r_;
    mpz_t mont_rinv_m_;
    mpz_t mont_r_mod_n_;
    bool mpz_inited_ = false;

    unsigned carrier_exponent_ = 0;
    int cap_ = 0;
    uint64_t curves_ = 0;
    EdsModulusDev mod_dev_{};

    unsigned long long* d_mod_ = nullptr;
    unsigned long long* d_one_ = nullptr;
    unsigned long long* d_raw_one_ = nullptr;
    unsigned long long* d_cv_ = nullptr;

    // Persistent scratch buffers to eliminate per-call cudaMalloc/cudaFree overhead.
    unsigned long long* d_inv_tree_ = nullptr;
    uint64_t inv_tree_cap_ = 0;
    unsigned long long* d_prog_num_ = nullptr;
    unsigned long long* d_prog_den_ = nullptr;
    unsigned long long* d_prog_q_ = nullptr;
    unsigned long long* d_prog_st_ = nullptr;
    uint64_t prog_buf_cap_ = 0;
    uint64_t prog_st_cap_ = 0;
    int64_t* d_ks_buf_ = nullptr;
    size_t ks_buf_cap_ = 0;

    std::shared_ptr<stage2_type20::BabyProducts> type20_plan_;
    size_t type20_plan_pairs_ = 0;

    unsigned long long* ensure_inv_tree(uint64_t need_elems);
    void ensure_prog_bufs(uint64_t need_padded, uint64_t need_st, bool need_q);
    int64_t* ensure_ks_buf(size_t need_ks);

    std::unordered_map<int64_t, CoefEntry> coef_cache_;
    bool profiling_ = false;
    ProfileStats prof_{};
};

}  // namespace ecm_cuda_eds
