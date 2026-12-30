#include "device_context.h"
#include "../type20_baby.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ecm_cuda_eds {

namespace {

inline void ck(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

unsigned long long compute_ninv64(unsigned long long m0) {
    unsigned long long inv = 1;
    for (int i = 0; i < 6; ++i) inv *= 2ull - m0 * inv;
    return ~inv + 1ull;  // -m0^{-1} mod 2^64
}

bool progression_hits_zero(int64_t e, int64_t step, size_t len) {
    if (len == 0) return false;
    if (e == 0) return true;
    if (step == 0) return false;
    // Check if there exists 0 <= j < len with e + j * step == 0 without overflow.
    if (step > 0) {
        if (e > 0) return false;
        const uint64_t neg_e = static_cast<uint64_t>(-(e + 1)) + 1ull;
        const uint64_t us = static_cast<uint64_t>(step);
        return (neg_e % us == 0) && (neg_e / us < len);
    } else {
        if (e < 0) return false;
        const uint64_t ue = static_cast<uint64_t>(e);
        const uint64_t neg_s = static_cast<uint64_t>(-(step + 1)) + 1ull;
        return (ue % neg_s == 0) && (ue / neg_s < len);
    }
}

uint64_t choose_chain_count(uint64_t curves, size_t len, int nw) {
    if (len <= 4) return 1;
    // Account for CGBN cooperative TPI (4..32 threads per chain) so we fill
    // the GPU (~6144 threads) in a single wave without under-occupying SMs.
    const uint64_t tpi = (nw <= 8) ? 4 : (nw <= 32) ? 8 : (nw <= 64) ? 16 : 32;
    const uint64_t target_threads = 6144;
    uint64_t ch = (target_threads + curves * tpi - 1) / (curves * tpi);
    if (ch < 1) ch = 1;
    const uint64_t min_lc = (len >= 2048) ? 32 : 16;
    const uint64_t max_ch = static_cast<uint64_t>(len) / min_lc;
    if (max_ch <= 1) return 1;
    if (ch > max_ch) ch = max_ch;
    return ch;
}

}  // namespace

GpuEdsContext::GpuEdsContext() {
    mpz_inits(target_n_, arith_m_, mont_r_, mont_rinv_m_, mont_r_mod_n_, nullptr);
    mpz_inited_ = true;
}

GpuEdsContext::~GpuEdsContext() {
    release();
    if (mpz_inited_) {
        mpz_clears(target_n_, arith_m_, mont_r_, mont_rinv_m_, mont_r_mod_n_, nullptr);
        mpz_inited_ = false;
    }
}

void GpuEdsContext::clear_coef_cache() {
    for (auto& kv : coef_cache_) {
        if (kv.second.d_A) cudaFree(kv.second.d_A);
        if (kv.second.d_B) cudaFree(kv.second.d_B);
    }
    coef_cache_.clear();
}

void GpuEdsContext::release() {
    clear_coef_cache();
    if (d_cv_) {
        cudaFree(d_cv_);
        d_cv_ = nullptr;
    }
    if (d_one_) {
        cudaFree(d_one_);
        d_one_ = nullptr;
    }
    if (d_raw_one_) {
        cudaFree(d_raw_one_);
        d_raw_one_ = nullptr;
    }
    if (d_mod_) {
        cudaFree(d_mod_);
        d_mod_ = nullptr;
    }
    if (d_inv_tree_) {
        cudaFree(d_inv_tree_);
        d_inv_tree_ = nullptr;
        inv_tree_cap_ = 0;
    }
    if (d_prog_num_) { cudaFree(d_prog_num_); d_prog_num_ = nullptr; }
    if (d_prog_den_) { cudaFree(d_prog_den_); d_prog_den_ = nullptr; }
    if (d_prog_q_)   { cudaFree(d_prog_q_);   d_prog_q_ = nullptr; }
    if (d_prog_st_)  { cudaFree(d_prog_st_);  d_prog_st_ = nullptr; }
    prog_buf_cap_ = 0;
    prog_st_cap_ = 0;
    if (d_ks_buf_) {
        cudaFree(d_ks_buf_);
        d_ks_buf_ = nullptr;
        ks_buf_cap_ = 0;
    }
    type20_plan_.reset();
    type20_plan_pairs_ = 0;
    mod_dev_ = {};
    cap_ = 0;
    curves_ = 0;
    carrier_exponent_ = 0;
}

bool GpuEdsContext::init(mpz_srcptr target_n, unsigned carrier_exponent, uint64_t curves) {
    release();
    if (curves == 0 || mpz_cmp_ui(target_n, 3) <= 0 || mpz_even_p(target_n)) return false;

    mpz_set(target_n_, target_n);
    carrier_exponent_ = carrier_exponent;
    if (carrier_exponent > 0) {
        if (carrier_exponent > 16384) return false;
        mpz_set_ui(arith_m_, 1);
        mpz_mul_2exp(arith_m_, arith_m_, carrier_exponent);
        mpz_sub_ui(arith_m_, arith_m_, 1);
        // Verify N | (2^p - 1)
        mpz_t rem;
        mpz_init(rem);
        mpz_mod(rem, arith_m_, target_n_);
        const bool divides = (mpz_sgn(rem) == 0);
        mpz_clear(rem);
        if (!divides) return false;
    } else {
        mpz_set(arith_m_, target_n_);
    }

    const size_t bits = mpz_sizeinbase(arith_m_, 2);
    const int nw = static_cast<int>((bits + 63) / 64);
    const int cap = select_limb_capacity(nw);
    if (cap == 0) return false;

    cap_ = cap;
    curves_ = curves;
    mod_dev_.nw = nw;
    mod_dev_.mersenne_bits = static_cast<int>(carrier_exponent_);

    mpz_set_ui(mont_r_, 1);
    mpz_mul_2exp(mont_r_, mont_r_, static_cast<mp_bitcnt_t>(nw) * 64);
    mpz_mod(mont_r_mod_n_, mont_r_, target_n_);
    if (!mpz_invert(mont_rinv_m_, mont_r_, arith_m_)) return false;

    std::vector<unsigned long long> h_mod(nw, 0);
    std::vector<unsigned long long> h_one(nw, 0);
    size_t written = 0;
    mpz_export(h_mod.data(), &written, -1, sizeof(unsigned long long), 0, 0, arith_m_);

    mpz_t one_m;
    mpz_init(one_m);
    mpz_mod(one_m, mont_r_, arith_m_);
    written = 0;
    mpz_export(h_one.data(), &written, -1, sizeof(unsigned long long), 0, 0, one_m);
    mpz_clear(one_m);

    d_mod_ = alloc_elements(1);
    d_one_ = alloc_elements(1);
    d_raw_one_ = alloc_elements(1);
    d_cv_ = alloc_elements(curves_ * EC_COUNT);

    std::vector<unsigned long long> h_raw_one(nw, 0);
    h_raw_one[0] = 1ull;

    ck(cudaMemcpy(d_mod_, h_mod.data(), static_cast<size_t>(nw) * sizeof(unsigned long long),
                  cudaMemcpyHostToDevice),
       "cudaMemcpy d_mod");
    ck(cudaMemcpy(d_one_, h_one.data(), static_cast<size_t>(nw) * sizeof(unsigned long long),
                  cudaMemcpyHostToDevice),
       "cudaMemcpy d_one");
    ck(cudaMemcpy(d_raw_one_, h_raw_one.data(), static_cast<size_t>(nw) * sizeof(unsigned long long),
                  cudaMemcpyHostToDevice),
       "cudaMemcpy d_raw_one");

    mod_dev_.mod = d_mod_;
    mod_dev_.one = d_one_;
    mod_dev_.ninv = compute_ninv64(h_mod[0]);
    return true;
}

unsigned long long* GpuEdsContext::alloc_elements(uint64_t count) const {
    if (count == 0) count = 1;
    unsigned long long* ptr = nullptr;
    const size_t bytes =
        static_cast<size_t>(count) * static_cast<size_t>(mod_dev_.nw) * sizeof(unsigned long long);
    ck(cudaMalloc(&ptr, bytes), "cudaMalloc GpuEdsContext");
    return ptr;
}

void GpuEdsContext::free_elements(unsigned long long* ptr) const {
    if (ptr) cudaFree(ptr);
}

unsigned long long* GpuEdsContext::ensure_inv_tree(uint64_t need_elems) {
    if (need_elems > inv_tree_cap_) {
        if (d_inv_tree_) cudaFree(d_inv_tree_);
        d_inv_tree_ = alloc_elements(need_elems);
        inv_tree_cap_ = need_elems;
    }
    return d_inv_tree_;
}

void GpuEdsContext::ensure_prog_bufs(uint64_t need_padded, uint64_t need_st, bool need_q) {
    if (need_padded > prog_buf_cap_) {
        if (d_prog_num_) cudaFree(d_prog_num_);
        if (d_prog_den_) cudaFree(d_prog_den_);
        if (d_prog_q_)   { cudaFree(d_prog_q_); d_prog_q_ = nullptr; }
        d_prog_num_ = alloc_elements(need_padded);
        d_prog_den_ = alloc_elements(need_padded);
        prog_buf_cap_ = need_padded;
    }
    if (need_q && !d_prog_q_) {
        d_prog_q_ = alloc_elements(prog_buf_cap_);
    }
    if (need_st > prog_st_cap_) {
        if (d_prog_st_) cudaFree(d_prog_st_);
        d_prog_st_ = alloc_elements(need_st);
        prog_st_cap_ = need_st;
    }
}

int64_t* GpuEdsContext::ensure_ks_buf(size_t need_ks) {
    if (need_ks > ks_buf_cap_) {
        if (d_ks_buf_) cudaFree(d_ks_buf_);
        ck(cudaMalloc(&d_ks_buf_, need_ks * sizeof(int64_t)), "cudaMalloc d_ks_buf");
        ks_buf_cap_ = need_ks;
    }
    return d_ks_buf_;
}

void GpuEdsContext::mpz_to_mont_limbs(unsigned long long* dst, mpz_srcptr v) const {
    mpz_t tmp;
    mpz_init(tmp);
    mpz_mod(tmp, v, arith_m_);
    mpz_mul_2exp(tmp, tmp, static_cast<mp_bitcnt_t>(mod_dev_.nw) * 64);
    mpz_mod(tmp, tmp, arith_m_);
    std::memset(dst, 0, static_cast<size_t>(mod_dev_.nw) * sizeof(unsigned long long));
    if (mpz_sgn(tmp) != 0) {
        size_t written = 0;
        mpz_export(dst, &written, -1, sizeof(unsigned long long), 0, 0, tmp);
    }
    mpz_clear(tmp);
}

void GpuEdsContext::mont_limbs_to_mpz(mpz_ptr dst, const unsigned long long* src,
                                      bool reduce_to_target) const {
    mpz_import(dst, static_cast<size_t>(mod_dev_.nw), -1, sizeof(unsigned long long), 0, 0, src);
    mpz_mul(dst, dst, mont_rinv_m_);
    mpz_mod(dst, dst, arith_m_);
    if (reduce_to_target && carrier_exponent_ > 0) {
        mpz_mod(dst, dst, target_n_);
    }
}

void GpuEdsContext::upload_mpz(unsigned long long* d_dst, const mpz_t* h_src, size_t count) const {
    if (count == 0) return;
    const size_t nw = static_cast<size_t>(mod_dev_.nw);
    std::vector<unsigned long long> buf(count * nw, 0);
    for (size_t i = 0; i < count; ++i) {
        mpz_to_mont_limbs(buf.data() + i * nw, h_src[i]);
    }
    ck(cudaMemcpy(d_dst, buf.data(), buf.size() * sizeof(unsigned long long),
                  cudaMemcpyHostToDevice),
       "cudaMemcpy upload_mpz");
}

void GpuEdsContext::download_mpz(mpz_t* h_dst, const unsigned long long* d_src, size_t count,
                                 bool reduce_to_target) const {
    if (count == 0) return;
    const size_t nw = static_cast<size_t>(mod_dev_.nw);
    std::vector<unsigned long long> buf(count * nw, 0);
    ck(cudaMemcpy(buf.data(), d_src, buf.size() * sizeof(unsigned long long),
                  cudaMemcpyDeviceToHost),
       "cudaMemcpy download_mpz");
    for (size_t i = 0; i < count; ++i) {
        mont_limbs_to_mpz(h_dst[i], buf.data() + i * nw, reduce_to_target);
    }
}

int GpuEdsContext::batch_invert(unsigned long long* d_vals, uint64_t count, mpz_ptr factor_out) {
    if (count == 0) return 0;
    std::chrono::steady_clock::time_point t_prof0;
    if (profiling_) {
        cudaDeviceSynchronize();
        t_prof0 = std::chrono::steady_clock::now();
    }
    auto finish_prof = [&]() {
        if (profiling_) {
            cudaDeviceSynchronize();
            prof_.inv_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_prof0).count();
            ++prof_.inv_calls;
        }
    };
    if (count == 1) {
        mpz_t v, inv;
        mpz_inits(v, inv, nullptr);
        download_mpz(&v, d_vals, 1, true);
        if (!mpz_invert(inv, v, target_n_)) {
            if (factor_out) mpz_gcd(factor_out, v, target_n_);
            mpz_clears(v, inv, nullptr);
            finish_prof();
            return 1;
        }
        upload_mpz(d_vals, &inv, 1);
        mpz_clears(v, inv, nullptr);
        finish_prof();
        return 0;
    }

    // Segmented bottom-of-tree batch inversion for large arrays (count >= 256):
    // Compresses leaf count by 16x before entering the binary product tree,
    // cutting 4 tree levels (8 kernel launches) and ~75% of tree global memory traffic.
    const size_t nw = static_cast<size_t>(mod_dev_.nw);
    const uint64_t seg = 16;
    const bool use_seg = (count >= 256);
    const uint64_t nseg = use_seg ? ((count + seg - 1) / seg) : count;
    const uint64_t need_tree = use_seg ? (count + 2 * nseg + 64) : (count + 64);
    unsigned long long* d_tree_base = ensure_inv_tree(need_tree);

    unsigned long long* d_pre = nullptr;
    unsigned long long* d_tree_leaves = d_vals;
    uint64_t tree_offset = 0;
    if (use_seg) {
        d_pre = d_tree_base;
        d_tree_leaves = d_tree_base + count * nw;
        tree_offset = count + nseg;
        launch_eds_seg_inv_up(cap_, mod_dev_, count, seg, d_vals, d_pre, d_tree_leaves);
    }

    std::vector<uint64_t> level_sizes;
    std::vector<unsigned long long*> level_ptrs;
    level_sizes.push_back(nseg);
    level_ptrs.push_back(d_tree_leaves);

    static const unsigned type20_min_bits = []() -> unsigned {
        if (const char* env = std::getenv("ECM_EDS_TYPE20_MIN_BITS"); env && *env) {
            const long v = std::strtol(env, nullptr, 10);
            return (v <= 0) ? 0u : static_cast<unsigned>(v);
        }
        // Cold-start prior: p >= 9600 Mersenne carrier (not hard-coded to 10K; overridable).
        return 9600u;
    }();
    const bool allow_type20 = (type20_min_bits > 0 && carrier_exponent_ >= type20_min_bits);

    uint64_t cur = nseg;
    uint64_t offset = tree_offset;
    while (cur > 1) {
        const uint64_t next = (cur + 1) / 2;
        unsigned long long* d_next = d_tree_base + offset * nw;
        const uint64_t pairs = cur / 2;
        bool used_type20 = false;
        if (allow_type20 && pairs >= 256) {
            if (!type20_plan_ || type20_plan_pairs_ < static_cast<size_t>(pairs)) {
                auto p = stage2_type20::create_baby_products(
                    carrier_exponent_, static_cast<size_t>(pairs), 256ull << 20);
                if (p) {
                    type20_plan_ = std::move(p);
                    type20_plan_pairs_ = static_cast<size_t>(pairs);
                }
            }
            if (type20_plan_ && type20_plan_pairs_ >= static_cast<size_t>(pairs)) {
                stage2_type20::multiply_baby_pairs(
                    *type20_plan_, level_ptrs.back(), static_cast<size_t>(2 * pairs), d_next);
                if (cur & 1ull) {
                    cudaMemcpy(d_next + pairs * nw, level_ptrs.back() + (cur - 1) * nw,
                               nw * sizeof(unsigned long long), cudaMemcpyDeviceToDevice);
                }
                used_type20 = true;
            }
        }
        if (!used_type20) {
            launch_eds_tree(cap_, mod_dev_, TR_UP, next, level_ptrs.back(), cur, nullptr, d_next);
        }
        level_sizes.push_back(next);
        level_ptrs.push_back(d_next);
        offset += next;
        cur = next;
    }

    // Invert the single root on host modulo target_N.
    const auto t_inv0 = std::chrono::steady_clock::now();
    if (profiling_) cudaDeviceSynchronize();
    mpz_t root_v, root_inv;
    mpz_inits(root_v, root_inv, nullptr);
    download_mpz(&root_v, level_ptrs.back(), 1, true);
    int status = 0;
    if (!mpz_invert(root_inv, root_v, target_n_)) {
        if (factor_out) mpz_gcd(factor_out, root_v, target_n_);
        status = 1;
    } else {
        upload_mpz(level_ptrs.back(), &root_inv, 1);
        for (size_t lvl = level_ptrs.size() - 1; lvl > 0; --lvl) {
            launch_eds_tree(cap_, mod_dev_, TR_DOWN, level_sizes[lvl], level_ptrs[lvl],
                            level_sizes[lvl - 1], level_ptrs[lvl - 1], nullptr);
        }
        if (use_seg) {
            launch_eds_seg_inv_down(cap_, mod_dev_, count, seg, d_vals, d_pre, d_tree_leaves);
        }
    }
    mpz_clears(root_v, root_inv, nullptr);
    finish_prof();
    return status;
}

int GpuEdsContext::setup_curves(const mpz_t* x, const mpz_t* y, const mpz_t* a,
                                mpz_ptr factor_out) {
    clear_coef_cache();
    const size_t nw = static_cast<size_t>(mod_dev_.nw);
    std::vector<unsigned long long> h_cv(static_cast<size_t>(curves_) * EC_COUNT * nw, 0);
    for (uint64_t c = 0; c < curves_; ++c) {
        mpz_to_mont_limbs(h_cv.data() + (c * EC_COUNT + EC_X) * nw, x[c]);
        mpz_to_mont_limbs(h_cv.data() + (c * EC_COUNT + EC_Y) * nw, y[c]);
        mpz_to_mont_limbs(h_cv.data() + (c * EC_COUNT + EC_A) * nw, a[c]);
    }
    ck(cudaMemcpy(d_cv_, h_cv.data(), h_cv.size() * sizeof(unsigned long long),
                  cudaMemcpyHostToDevice),
       "cudaMemcpy setup_curves");

    launch_eds_setup(cap_, mod_dev_, curves_, d_cv_);

    // Copy psi_2 for all curves into contiguous buffer, batch invert, and scatter to EC_IP2.
    unsigned long long* d_p2 = alloc_elements(curves_);
    launch_eds_vop(cap_, mod_dev_, VO_COPY, curves_, 1,
                   make_opd(d_p2, 1, 1),
                   make_opd(d_cv_ + static_cast<size_t>(EC_P2) * nw, EC_COUNT, 1),
                   EdsOpd{});
    const int inv_st = batch_invert(d_p2, curves_, factor_out);
    if (inv_st == 0) {
        launch_eds_vop(cap_, mod_dev_, VO_COPY, curves_, 1,
                       make_opd(d_cv_ + static_cast<size_t>(EC_IP2) * nw, EC_COUNT, 1),
                       make_opd(d_p2, 1, 1),
                       EdsOpd{});
    }
    free_elements(d_p2);
    return inv_st;
}

void GpuEdsContext::compute_psi(const std::vector<int64_t>& ks, EdsOpd out) {
    if (ks.empty()) return;
    std::chrono::steady_clock::time_point t0;
    if (profiling_) {
        cudaDeviceSynchronize();
        t0 = std::chrono::steady_clock::now();
    }
    int64_t* d_ks = ensure_ks_buf(ks.size());
    ck(cudaMemcpy(d_ks, ks.data(), ks.size() * sizeof(int64_t), cudaMemcpyHostToDevice),
       "cudaMemcpy d_ks");
    launch_eds_psi(cap_, mod_dev_, curves_, ks.size(), d_ks, d_cv_, out);
    if (profiling_) {
        cudaDeviceSynchronize();
        prof_.psi_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        ++prof_.psi_calls;
    }
}

int GpuEdsContext::get_coef(int64_t step, const unsigned long long** out_A,
                            const unsigned long long** out_B, mpz_ptr factor_out) {
    auto it = coef_cache_.find(step);
    if (it != coef_cache_.end()) {
        *out_A = it->second.d_A;
        *out_B = it->second.d_B;
        return 0;
    }

    unsigned long long* d_psi = alloc_elements(curves_ * 3);
    const std::vector<int64_t> ks = {step, 2 * step, 3 * step};
    compute_psi(ks, make_opd(d_psi, 3, 1));

    unsigned long long* d_s1 = alloc_elements(curves_);
    launch_eds_vop(cap_, mod_dev_, VO_COPY, curves_, 1,
                   make_opd(d_s1, 1, 1), make_opd(d_psi, 3, 1), EdsOpd{});
    const int st = batch_invert(d_s1, curves_, factor_out);
    if (st != 0) {
        free_elements(d_s1);
        free_elements(d_psi);
        return st;
    }

    unsigned long long* d_A = alloc_elements(curves_);
    unsigned long long* d_B = alloc_elements(curves_);
    const size_t nw = static_cast<size_t>(mod_dev_.nw);

    // A = (psi_{2s} / psi_s)^2
    launch_eds_vop(cap_, mod_dev_, VO_MUL, curves_, 1,
                   make_opd(d_A, 1, 1),
                   make_opd(d_psi + 1 * nw, 3, 1),
                   make_opd(d_s1, 1, 1));
    launch_eds_vop(cap_, mod_dev_, VO_SQR, curves_, 1,
                   make_opd(d_A, 1, 1), make_opd(d_A, 1, 1), EdsOpd{});

    // B = psi_{3s} / psi_s
    launch_eds_vop(cap_, mod_dev_, VO_MUL, curves_, 1,
                   make_opd(d_B, 1, 1),
                   make_opd(d_psi + 2 * nw, 3, 1),
                   make_opd(d_s1, 1, 1));

    free_elements(d_s1);
    free_elements(d_psi);

    coef_cache_[step] = CoefEntry{d_A, d_B};
    *out_A = d_A;
    *out_B = d_B;
    return 0;
}

uint64_t GpuEdsContext::plan_direct_prog_starts(int64_t e, int64_t step, size_t len,
                                                std::vector<int64_t>& ks) const {
    if (len <= 4 || progression_hits_zero(e, step, len)) return 0;
    const uint64_t ch = choose_chain_count(curves_, len, mod_dev_.nw);
    if (ch > 96) return 0;
    const uint64_t lc = (static_cast<uint64_t>(len) + ch - 1) / ch;
    const size_t base = ks.size();
    ks.resize(base + static_cast<size_t>(ch * 4), 1);
    for (uint64_t h = 0; h < ch; ++h) {
        for (uint64_t r = 0; r < 4; ++r) {
            const uint64_t idx = h * lc + r;
            if (idx < len) ks[base + static_cast<size_t>(h * 4 + r)] = e + static_cast<int64_t>(idx) * step;
        }
    }
    return ch;
}

int GpuEdsContext::compute_batched_coarse_starts(unsigned long long* d_out_st,
                                                 const std::vector<int64_t>& e_starts,
                                                 int64_t step, size_t len, uint64_t& out_ch,
                                                 mpz_ptr factor_out) {
    out_ch = 0;
    if (curves_ != 1 || e_starts.empty() || len <= 4) return 0;
    const uint64_t ch = choose_chain_count(1, len, mod_dev_.nw);
    if (ch <= 4 || ch > 512) return 0;
    const uint64_t lc = (static_cast<uint64_t>(len) + ch - 1) / ch;
    const int64_t coarse_step = static_cast<int64_t>(lc) * step;

    const unsigned long long* d_Ac = nullptr;
    const unsigned long long* d_Bc = nullptr;
    int st = get_coef(coarse_step, &d_Ac, &d_Bc, factor_out);
    if (st != 0) return st;

    const uint64_t B = static_cast<uint64_t>(e_starts.size());
    // Target ~64..96 total coarse chains across all B blocks to saturate SMs while
    // minimizing expensive psi_single calls (each psi_single ~= 125 rec steps).
    const uint64_t ideal_seg = (64ull + (B * 4ull) - 1ull) / (B * 4ull);
    uint64_t seg = 1;
    uint64_t best_diff = UINT64_MAX;
    for (uint64_t cand : {1ull, 2ull, 3ull, 4ull, 6ull, 8ull}) {
        if ((ch % cand) != 0) continue;
        if (ch / cand < 8) continue;
        const uint64_t diff = (cand >= ideal_seg) ? (cand - ideal_seg) : (ideal_seg - cand);
        if (diff < best_diff) {
            best_diff = diff;
            seg = cand;
        }
    }
    const uint64_t sub_lc = ch / seg;
    const uint64_t total_c_ch = B * seg * 4;
    const uint64_t c_padded = total_c_ch * sub_lc;

    std::vector<int64_t> ks_c(static_cast<size_t>(total_c_ch * 4), 1);
    for (uint64_t b = 0; b < B; ++b) {
        const int64_t e0 = e_starts[static_cast<size_t>(b)];
        for (uint64_t s = 0; s < seg; ++s) {
            for (uint64_t r = 0; r < 4; ++r) {
                const uint64_t c_h = (b * seg + s) * 4 + r;
                for (uint64_t k = 0; k < 4; ++k) {
                    const uint64_t h_idx = s * sub_lc + k;
                    if (h_idx < ch) {
                        const uint64_t f_idx = h_idx * lc + r;
                        if (f_idx < len) {
                            ks_c[static_cast<size_t>(c_h * 4 + k)] = e0 + static_cast<int64_t>(f_idx) * step;
                        }
                    }
                }
            }
        }
    }

    unsigned long long* d_c_st = alloc_elements(total_c_ch * 4);
    unsigned long long* d_c_num = alloc_elements(c_padded);
    unsigned long long* d_c_den = alloc_elements(c_padded);
    compute_psi(ks_c, make_opd(d_c_st, total_c_ch * 4, 1));

    std::chrono::steady_clock::time_point t_rec0;
    if (profiling_) {
        cudaDeviceSynchronize();
        t_rec0 = std::chrono::steady_clock::now();
    }
    launch_eds_rec(cap_, mod_dev_, 1, total_c_ch, sub_lc, c_padded,
                   d_Ac, d_Bc, d_c_st, total_c_ch * 4, d_c_num, d_c_den, nullptr);
    if (profiling_) {
        cudaDeviceSynchronize();
        prof_.rec_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_rec0).count();
        ++prof_.rec_calls;
    }
    free_elements(d_c_st);

    st = batch_invert(d_c_den, c_padded, factor_out);
    if (st == 0) {
        const size_t nw = static_cast<size_t>(mod_dev_.nw);
        const uint64_t total_fine_ch = B * ch;
        const uint64_t out_sc = total_fine_ch * 4;
        for (uint64_t r = 0; r < 4; ++r) {
            launch_eds_vop(cap_, mod_dev_, VO_MUL, 1, total_fine_ch,
                           make_opd(d_out_st + r * nw, out_sc, 4),
                           make_opd(d_c_num + r * nw, c_padded, 4, sub_lc, B * seg),
                           make_opd(d_c_den + r * nw, c_padded, 4, sub_lc, B * seg));
        }
        out_ch = ch;
    }
    free_elements(d_c_num);
    free_elements(d_c_den);
    return st;
}

int GpuEdsContext::compute_prog(unsigned long long* d_out, uint64_t out_sc,
                                unsigned long long* d_inv, uint64_t inv_sc,
                                int64_t e, int64_t step, size_t len, mpz_ptr factor_out,
                                const unsigned long long* d_precomputed_st) {
    if (len == 0) return 0;
    if (progression_hits_zero(e, step, len)) return -1;

    if (len <= 4) {
        std::vector<int64_t> ks(len);
        for (size_t i = 0; i < len; ++i) ks[i] = e + static_cast<int64_t>(i) * step;
        compute_psi(ks, make_opd(d_out, out_sc, 1));
        if (d_inv != nullptr) {
            unsigned long long* d_tmp = alloc_elements(curves_ * len);
            launch_eds_vop(cap_, mod_dev_, VO_COPY, curves_, len,
                           make_opd(d_tmp, len, 1), make_opd(d_out, out_sc, 1), EdsOpd{});
            const int st = batch_invert(d_tmp, curves_ * len, factor_out);
            if (st == 0) {
                launch_eds_vop(cap_, mod_dev_, VO_COPY, curves_, len,
                               make_opd(d_inv, inv_sc, 1), make_opd(d_tmp, len, 1), EdsOpd{});
            }
            free_elements(d_tmp);
            return st;
        }
        return 0;
    }

    const unsigned long long* d_A = nullptr;
    const unsigned long long* d_B = nullptr;
    int st = get_coef(step, &d_A, &d_B, factor_out);
    if (st != 0) return st;

    const uint64_t ch = choose_chain_count(curves_, len, mod_dev_.nw);
    const uint64_t lc = (static_cast<uint64_t>(len) + ch - 1) / ch;
    const uint64_t st_sc = ch * 4;
    const uint64_t padded = ch * lc;
    ensure_prog_bufs(curves_ * padded, curves_ * st_sc, d_inv != nullptr);
    const unsigned long long* d_st_use = d_prog_st_;

    // Direct parallel psi_single fills all SMs in ~1-2 waves when ch <= 96.
    // Above ch = 96, use parallel coarse sub-chains of <= 24 terms each.
    if (d_precomputed_st != nullptr) {
        d_st_use = d_precomputed_st;
    } else if (ch <= 96) {
        std::vector<int64_t> ks(static_cast<size_t>(st_sc), 1);
        for (uint64_t h = 0; h < ch; ++h) {
            for (uint64_t r = 0; r < 4; ++r) {
                const uint64_t idx = h * lc + r;
                if (idx < len) ks[h * 4 + r] = e + static_cast<int64_t>(idx) * step;
            }
        }
        compute_psi(ks, make_opd(d_prog_st_, st_sc, 1));
    } else {
        // Split each of the 4 coarse progressions (length ch, step lc*step) into `seg` parallel
        // sub-chains (each of length ~16..32) to balance psi_single count vs SM occupancy.
        const int64_t coarse_step = static_cast<int64_t>(lc) * step;
        const unsigned long long* d_Ac = nullptr;
        const unsigned long long* d_Bc = nullptr;
        st = get_coef(coarse_step, &d_Ac, &d_Bc, factor_out);
        if (st != 0) return st;

        const uint64_t seg = (ch + 23) / 24;
        const uint64_t sub_lc = (ch + seg - 1) / seg;
        const uint64_t total_c_ch = 4 * seg;
        const uint64_t c_padded = total_c_ch * sub_lc;
        // Order chains as c_h = s * 4 + r (s in [0, seg), r in [0, 4)).
        // Term t of chain (s*4 + r) lands at interleaved index t * (4*seg) + s*4 + r,
        // which represents fine chain h = s * sub_lc + t, starting slot r!
        std::vector<int64_t> ks_c(static_cast<size_t>(total_c_ch * 4), 1);
        for (uint64_t s = 0; s < seg; ++s) {
            for (uint64_t r = 0; r < 4; ++r) {
                const uint64_t c_h = s * 4 + r;
                for (uint64_t k = 0; k < 4; ++k) {
                    const uint64_t h_idx = s * sub_lc + k;
                    if (h_idx < ch) {
                        const uint64_t f_idx = h_idx * lc + r;
                        if (f_idx < len) ks_c[c_h * 4 + k] = e + static_cast<int64_t>(f_idx) * step;
                    }
                }
            }
        }
        unsigned long long* d_c_st = alloc_elements(curves_ * total_c_ch * 4);
        unsigned long long* d_c_num = alloc_elements(curves_ * c_padded);
        unsigned long long* d_c_den = alloc_elements(curves_ * c_padded);
        compute_psi(ks_c, make_opd(d_c_st, total_c_ch * 4, 1));
        launch_eds_rec(cap_, mod_dev_, curves_, total_c_ch, sub_lc, c_padded,
                       d_Ac, d_Bc, d_c_st, total_c_ch * 4, d_c_num, d_c_den, nullptr);
        free_elements(d_c_st);
        st = batch_invert(d_c_den, curves_ * c_padded, factor_out);
        if (st == 0) {
            // De-interleave from (t * total_c_ch + s * 4 + r) into d_st[(s * sub_lc + t) * 4 + r]:
            // Notice: for segment s, term t, slot r:
            //   dest index i = (s * sub_lc + t) * 4 + r = s * (sub_lc * 4) + (t * 4 + r).
            //   src  index   = t * (seg * 4) + s * 4 + r.
            // Using lc = sub_lc * 4, ch = seg on 4-element groups? Even simpler:
            // Write directly for each r=0..3 with stride 4 via eds_vop (4 tiny launches, zero sync)!
            const size_t nw = static_cast<size_t>(mod_dev_.nw);
            for (uint64_t r = 0; r < 4; ++r) {
                launch_eds_vop(cap_, mod_dev_, VO_MUL, curves_, ch,
                               make_opd(d_prog_st_ + r * nw, st_sc, 4),
                               make_opd(d_c_num + r * nw, c_padded, 4, sub_lc, seg),
                               make_opd(d_c_den + r * nw, c_padded, 4, sub_lc, seg));
            }
        }
        free_elements(d_c_num);
        free_elements(d_c_den);
        if (st != 0) return st;
    }

    unsigned long long* d_num = d_prog_num_;
    unsigned long long* d_den = d_prog_den_;
    unsigned long long* d_q = (d_inv != nullptr) ? d_prog_q_ : nullptr;

    std::chrono::steady_clock::time_point t_rec0;
    if (profiling_) {
        cudaDeviceSynchronize();
        t_rec0 = std::chrono::steady_clock::now();
    }
    launch_eds_rec(cap_, mod_dev_, curves_, ch, lc, static_cast<uint64_t>(len),
                   d_A, d_B, d_st_use, st_sc, d_num, d_den, d_q);
    if (profiling_) {
        cudaDeviceSynchronize();
        prof_.rec_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_rec0).count();
        ++prof_.rec_calls;
    }

    if (d_inv != nullptr) {
        // Single-tree inversion of q = num * den, then fused split & de-interleave!
        st = batch_invert(d_q, curves_ * padded, factor_out);
        if (st == 0) {
            launch_eds_inv_split(cap_, mod_dev_, curves_, static_cast<uint64_t>(len),
                                 make_opd(d_out, out_sc, 1),
                                 make_opd(d_inv, inv_sc, 1),
                                 make_opd(d_num, padded, 1, lc, ch),
                                 make_opd(d_den, padded, 1, lc, ch),
                                 make_opd(d_q, padded, 1, lc, ch));
        }
    } else {
        st = batch_invert(d_den, curves_ * padded, factor_out);
        if (st == 0) {
            launch_eds_vop(cap_, mod_dev_, VO_MUL, curves_, static_cast<uint64_t>(len),
                           make_opd(d_out, out_sc, 1),
                           make_opd(d_num, padded, 1, lc, ch),
                           make_opd(d_den, padded, 1, lc, ch));
        }
    }
    return st;
}

void GpuEdsContext::prefix_product(EdsOpd v, uint64_t len) {
    if (len <= 1) return;
    // Choose chunk count for high GPU parallelism even when curves == 1.
    const uint64_t target_chunks = 256;
    uint64_t ch = (target_chunks + curves_ - 1) / curves_;
    uint64_t lch = (len + ch - 1) / ch;
    if (lch < 16) {
        lch = 16;
        ch = (len + lch - 1) / lch;
    }
    if (ch <= 1) {
        unsigned long long* d_tot = alloc_elements(curves_);
        launch_eds_scan(cap_, mod_dev_, 0, curves_, 1, len, len, v, d_tot);
        free_elements(d_tot);
        return;
    }

    unsigned long long* d_tot = alloc_elements(curves_ * ch);
    launch_eds_scan(cap_, mod_dev_, 0, curves_, ch, lch, len, v, d_tot);
    // Recursively prefix-product the chunk totals (length ch).
    prefix_product(make_opd(d_tot, ch, 1), ch);
    launch_eds_scan(cap_, mod_dev_, 1, curves_, ch, lch, len, v, d_tot);
    free_elements(d_tot);
}

void GpuEdsContext::product_vec(unsigned long long* d_out, EdsOpd v, uint64_t len) {
    if (len == 0) {
        launch_eds_vop(cap_, mod_dev_, VO_SET1, curves_, 1, make_opd(d_out, 1, 1), EdsOpd{}, EdsOpd{});
        return;
    }
    if (len == 1) {
        launch_eds_vop(cap_, mod_dev_, VO_COPY, curves_, 1, make_opd(d_out, 1, 1), v, EdsOpd{});
        return;
    }
    // Copy to contiguous work buffer and reduce via product tree per curve.
    unsigned long long* d_cur = alloc_elements(curves_ * len);
    launch_eds_vop(cap_, mod_dev_, VO_COPY, curves_, len, make_opd(d_cur, len, 1), v, EdsOpd{});
    if (curves_ == 1) {
        uint64_t cur = len;
        while (cur > 1) {
            const uint64_t next = (cur + 1) / 2;
            unsigned long long* d_next = alloc_elements(next);
            launch_eds_tree(cap_, mod_dev_, TR_UP, next, d_cur, cur, nullptr, d_next);
            free_elements(d_cur);
            d_cur = d_next;
            cur = next;
        }
        launch_eds_vop(cap_, mod_dev_, VO_COPY, 1, 1, make_opd(d_out, 1, 1), make_opd(d_cur, 1, 1), EdsOpd{});
        free_elements(d_cur);
    } else {
        prefix_product(make_opd(d_cur, len, 1), len);
        const size_t nw = static_cast<size_t>(mod_dev_.nw);
        launch_eds_vop(cap_, mod_dev_, VO_COPY, curves_, 1,
                       make_opd(d_out, 1, 1),
                       make_opd(d_cur + (len - 1) * nw, len, 1),
                       EdsOpd{});
        free_elements(d_cur);
    }
}

int GpuEdsContext::compute_IF(unsigned long long* d_IF, int64_t D, size_t nmax,
                              mpz_ptr factor_out) {
    if (nmax == 0) return 0;
    launch_eds_vop(cap_, mod_dev_, VO_SET1, curves_, 1, make_opd(d_IF, nmax, 1), EdsOpd{}, EdsOpd{});
    if (nmax == 1) return 0;

    unsigned long long* d_seq = alloc_elements(curves_ * (nmax - 1));
    unsigned long long* d_inv = alloc_elements(curves_ * (nmax - 1));
    const int st = compute_prog(d_seq, nmax - 1, d_inv, nmax - 1, D, D, nmax - 1, factor_out);
    free_elements(d_seq);
    if (st != 0) {
        free_elements(d_inv);
        return st;
    }

    const size_t nw = static_cast<size_t>(mod_dev_.nw);
    launch_eds_vop(cap_, mod_dev_, VO_COPY, curves_, nmax - 1,
                   make_opd(d_IF + 1 * nw, nmax, 1),
                   make_opd(d_inv, nmax - 1, 1),
                   EdsOpd{});
    free_elements(d_inv);

    prefix_product(make_opd(d_IF, nmax, 1), nmax);
    return 0;
}

}  // namespace ecm_cuda_eds
